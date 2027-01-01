# Architecture

This document describes how `neutrino-linux` is put together: the native
pipeline and dataflow, fused GPU stages, KV layouts (including the compressed
K4/V2 format), every compute shader, threading, the C ABI, and the Python
frontend/HTTP server. The model geometry and reverse-engineered math are in
[`spec.md`](spec.md); measured results are in [`benchmarks.json`](benchmarks.json)
and [`verification.md`](verification.md). See the [README](../README.md) for
build and usage instructions.

---

## 1. System overview

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ tools/neutrino.py  (Python 3.11+; dependencies in .venv)               │
│                                                                         │
│  argparse CLI ── chat / bench / serve                                   │
│  NeutrinoTokenizer (tokenizers + Jinja2 chat_template.jinja)            │
│  Generator (sampler, streaming parser, stop filter, loop guards)        │
│  ThreadingHTTPServer (OpenAI routes, SSE, auth, CORS, metrics, queue)   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ ctypes + C ABI (libneutrino_ffi.so)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ src/ffi.cpp  — opaque N2Engine handle: FV51Weights + EngineCPU +        │
│                optional VulkanBackend; mode 0 CPU / 1 require Vulkan /  │
│                2 auto (try Vulkan, fall back to CPU)                    │
└───────────────────┬───────────────────────────────┬─────────────────────┘
                    ▼                               ▼
┌──────────────────────────────────┐  ┌──────────────────────────────────┐
│ src/fv51_weights.{hpp,cpp}       │  │ src/engine_cpu.{hpp,cpp}         │
│  mmap("FV51MAC1"), manifest JSON │  │  48-pass schedule, residual      │
│  1,149 tensors, dtypes, shapes   │  │  blocks, KV caches/states,       │
│  codebook expansion, LM-head     │  │  attention, router/experts       │
│  inverse permutation             │  │  CPU NEON math (kernels_cpu)     │
└──────────────────────────────────┘  │  optional Vulkan graph/batched   │
                                      │  acceleration (vulkan_backend)   │
                                      └──────────────────────────────────┘
                                                     │
                                                     ▼
                                      ┌──────────────────────────────────┐
                                      │ src/vulkan_backend.{hpp,cpp}     │
                                      │  Vulkan Aurora compute backend:  │
                                      │  4.62 GB weights in 4 chunks,    │
                                      │  mapped scratch, KV + state      │
                                      │  buffers, one command buffer     │
                                      │  per token (48 passes + head)    │
                                      └──────────────────────────────────┘
```

Two binaries/consumers sit on this core:

- `build/neutrino_cpu` (`src/main_cpu.cpp`) — low-level CLI taking token IDs,
  printing per-token timings/top logits or running benchmark steps.
- `build/libneutrino_ffi.so` (`src/ffi.cpp`) — the shared library used by
  `tools/neutrino.py` for `chat`, `bench`, and `serve`.

The model assets are `assets/tokenizer/` (`tokenizer.json` unchanged,
`chat_template.jinja` and `config.json` modified; see [`NOTICE`](../NOTICE))
and the user-supplied, gitignored `models/neutrino-2-mac.weights`.

---

## 2. Model geometry and execution schedule

The checkpoint is `FermionResearch/Neutrino-2` in `FV51MAC1` format:
4,841,920,896 bytes, 1,149 tensor entries, `head.inv_perm` and expanded
codebooks. Key geometry (details in [`spec.md`](spec.md)):

| Property | Value |
|---|---|
| Hidden size | 2304 |
| Physical layers | 24 (`L00..L23`) |
| Loop core | `L06..L17`, 3 passes (`core_start=6`, `core_end=18`) |
| Total compute passes | **48** = 6 pre-loop + 3 × 12 core + 6 tail |
| Attention | 24 Q heads / 8 KV heads (3:1 GQA), head dim 128, no RoPE; relative bias + attention sinks |
| Attention classes | 20 physical local layers (40 passes, sliding window 1024); 4 physical global layers (`L05`, `L11`, `L17`, `L23`; 8 passes) |
| Block attention residual | boundary every 6 layers (`L00`, `L06`, `L12`, `L18`), normalized values |
| Message gates | 12 core-layer messages × 4 query vectors (rank 64), applied in loop iterations 1 and 2 |
| MoE | 128 routed experts, top-8, intermediate 1152, `route_scale=8`, gate bias |
| Other | causal depthwise sconv kernel 4; R51 (FWHT) rotations; log scaling floor 8192/alpha 0.1 on global layers; final logit softcap 30 |

### Pass schedule

`EngineCPU::step` (and the GPU graph's `step`) walks 48 pass slots. Physical
layer mapping is `0..5` (pre-loop), `6..17` × 3 (loop), `18..23` (tail); local
passes keep only a sliding window while global passes see the whole context.

```text
slot 0..5     phys L00..L05   pre-loop, no message gate
slot 6..17    phys L06..L17   loop iteration 0, no message gate
slot 18..23   phys L18..L23   tail, no message gate
slot 24..35   phys L06..L17   loop iteration 1, message gates
slot 36..47   phys L06..L17   loop iteration 2, message gates
```

The slot lookup in `EngineCPU` is `slot_to_phys()`; each slot owns its own KV
cache and sconv state, so loop iterations do not overwrite each other.

Before loop iterations 1 and 2, 12 messages are computed from the previous
iteration's residual blocks (`bs_buf[2]` and the end-of-core `partial`), the
pre-loop residual is restored, and the core layers run again with message
gates applied to the three attention input rows and the MLP input row. Tail
layers run on the final loop residual. The final residual enters block
attention residual with `final_query`, then final RMSNorm and R51.

### Per-layer dataflow

```text
residual blocks + partial
  └─ block_attn_res (query = attn_in_query; 1 query local / 3 queries global)
       └─ [message gate if loop iter ≥ 1]
            └─ RMSNorm ─▶ R51 (sign + Q mix + FWHT256) profile
                 ├─ Q / og / rel / K / V quantized matvecs (+ EoRA-B for Q in core)
                 ├─ Q/rel head norm clips, relative bias, sink, EoRA-A for Q
                 ├─ K/V causal sconv (dynamic in core) ─▶ KV store (fp16 or K4/V2)
                 ├─ GQA attention (windowed local or full global) + sink + ogate
                 ├─ FWHT128 + sg_o_in + H8Q3 head mix
                 └─ O projection (NF4) + EoRA-A + post-attn sconv
                      └─ add to partial, or capture boundary block in bs_buf
  └─ block_attn_res (query = mlp_in_query; [message gate if loop iter ≥ 1])
       └─ RMSNorm ─▶ R51 profile ─▶ router scores (sigmoid + bias) ─▶ top-8
       └─ MoE for 8 selected experts:
            GU (hybrid-VQ) ─▶ SwiGLU (softcaps 4/25, ×100) ─▶ R51_128
            ─▶ DN (hybrid-VQ) ─▶ weighted sum ─▶ post-MLP sconv ─▶ add to partial
```

All accumulation is fp32 (CPU and Vulkan); reference rounding points
(RMSNorm→fp16 for gates/router, fp16-rounded gate pre-activations, fp16
`u_o`, etc.) are reproduced in both backends. See `spec.md` §3.6 and
[`compressed_kv.md`](compressed_kv.md).

### Embedding and LM head

- **Embedding** (`decode_embed_and_norm`): four token tiers selected by
  `embed.tier_of_tok` / `row_of_tok`: tier 0 NF4 g128, tier 1 NF3 g128,
  tier 2 hybrid `vocab_lut_i8` (r=7), tier 3 direct fp16/f32 rows. Tiers 0–2
  apply the embedding Q/FWHT-256/sign mix; all tiers RMSNorm into 2304 floats.
- **LM head** (200,058 rows): tier 1 `t1` 32,768 rows NF4 g128; tier 2 `t2`
  65,536 rows NF3 g128; tier 3 `t3` 101,696 rows hybrid `vocab_cb128k` (r=8)
  evaluated as four 576-column slice partials and summed; tier 0 `t0` 58 rows
  fp16 dot with the **unrotated** normalized hidden. Logits are mapped from
  raw slots back to real vocabulary IDs via the inverted `head.inv_perm`, then
  softcapped `30 * tanh(x / 30)`.

On CPU these use `kernels_cpu` NF4/NF5/NF3 and expanded-LUT hybrid matvecs
over a `ThreadPool`. On Vulkan the graph uses `g_matvec_nf4`,
`g_matvec_nf3` (plus `g_matvec_nf5` for NF5 K/V weights), `g_head_t3`, and
`g_head_t0`; host code sums the tier-3 slices and performs permutation/softcap
over 4 threads.

---

## 3. Weight loading and packing

`FV51Weights::load` (in `src/fv51_weights.cpp`):

1. `open` + `fstat` + `mmap(PROT_READ, MAP_PRIVATE)`; checks the `FV51MAC1`
   magic (8 bytes), header length, JSON manifest, and payload offset (4 MiB).
2. Parses the manifest into `ModelConfig` and a tensor directory (`entries`,
   1,149 entries; dtypes `<f4`, `<f2`, `<u4`, `|u1`, `|i1`); validates every
   span against the file size.
3. Parses per-layer weights into `LayerWeights` views (attention/MLP
   quantized payload + scales, EoRA A/B factors for core layers, router,
   message gates, sconv weights/state projections, R51 signs/Q, embedding
   and head metadata).
4. Expands codebooks: `cb32` (4 × 1024 `half4` entries selected from
   `exp_cb128k` at offsets 0/4096/8192/12288), `vocab_cb128k` (16,384 ×
   `half4`), and a pre-expanded 65,536 × `float4` hybrid LUT for the CPU path.
5. Inverts `head.inv_perm` into `head_fwd_perm` (raw slot → real vocab ID).

`VulkanBackend::init` uploads the quantized tensor payloads and scales once
into four storage-buffer chunks totaling **4.62 GB** (the device's
`maxStorageBufferRange` is ~2 GiB, so large tensors are split across chunks;
reported as `4 weight chunks 4.62 GB uploaded, maxAlloc=137.44 GB`).
Small weights, norms, rotations, router/message-gate matrices, EoRA factors,
attention/sconv parameters, codebooks, and activations are copied into a
single persistently mapped **scratch** buffer. The conv state buffer is
`48 passes × 19,968 floats` ≈ 3 MiB.

---

## 4. KV cache and compressed KV

### Slot layout

Every one of the 48 pass slots has an independent cache:

| Passes | Count | Capacity | Layout |
|---|---:|---:|---|
| Local (`L00..L04`, `L06..L10`, `L12..L16`, `L18..L22` × passes) | 40 | 1152 slots | fp16 K/V ring per pass; attention window is 1024 |
| Global (`L05`, `L11`, `L17`, `L23` × passes) | 8 | `max_seq` (`--ctx`) | Vulkan: compressed K4/V2 by default; CPU: fp16 K/V |

The local ring is fixed at ~180 MiB (40 × 1152 × 1024 dims × 2 bytes × K+V).
Each pass also carries causal-conv states for K, V, output, and MLP sconv
(`k_state`, `v_state`, `o_state`, `m_state`; 3 taps × dims in fp32).

### Compressed global KV (`docs/compressed_kv.md`)

By default on Vulkan, global passes store a simplified per-token K4/V2 cache
instead of fp16:

- **800 bytes/token/pass** = 512 B K payload (8 KV heads × 128 dims × 4 bit)
  + 256 B V payload (8 heads × 128 dims × 2 bit) + 32 B scales (per-head fp16
  std for K and V).
- 8 global passes × 800 B = **6,400 B per context token**; at ctx 131,072 the
  total KV buffer is 980 MiB (global ~800 MiB + local ring ~180 MiB); 32K →
  380 MiB, 65K → 580 MiB.
- **Store** (`g_attn_prep`): after sconv, K gets a per-head L2 clip and V a
  per-head RMSNorm; both vectors take a normalized 128-point Walsh–Hadamard
  transform; fp16 std scales are stored; K coefficients are quantized with
  LM4 centroids/thresholds (scaled by K std) and V with LM2 (scaled by V std);
  codes pack 2 nibbles/byte for K and 4 codes/byte for V.
- **Attention** (`g_attn_chunk`): Q is Hadamard-transformed once in
  `g_attn_prep`, scores are computed in the rotated domain against
  dequantized K, and V is accumulated in the rotated domain. `g_attn_merge`
  applies the inverse Hadamard to merged V before the o-gate sigmoid and the
  usual `o_mid` rotation.
- `N2_KV_MODE=fp16` / `NEUTRINO_KV_MODE=fp16` / `--kv-mode fp16` (or
  `kv_mode = "fp16"` in config) switches global passes to fp16 for A/B
  quality checks. It is **not** a byte-compatible Fermion `k4v2`/`k3v2`
  implementation and fp16 global KV does not fit 131K on a 14 GiB machine.

Quality summary (canonical values in `docs/benchmarks.json`): vs the
fp32/fp16-KV CPU reference, full-graph compressed KV keeps the top-1 greedy
token on test-graph steps (token 0 / 9707 / 13: cosine 0.9995108 / 0.9987567 /
0.9994454, max logit diff 1.349 / 2.172 / 1.737) and on parity fixtures
(`prompt_2plus2` cosine 0.9938741, `embedding_tiers` 0.99746551); fp16 A/B
reaches max diff 0.013–0.21 and cosine 0.999989–0.9999999.

### Prompt-state cache

`Generator` (Python) remembers the prompt-end state across turns:

- `EngineCPU::save_state` / `restore_state` (exposed as `n2_save_state` /
  `n2_restore_state`) snapshot the **40 local fp16 KV rings** (~180 MiB), the
  **48-pass recurrent state** (`k_state`/`v_state`/`o_state`/`m_state`,
  ~3.7 MiB), and the position. Global KV slots below the snapshot position
  are not copied: they stay in the shared global buffer and new suffix tokens
  overwrite only positions at or above the snapshot position.
- The graph versions copy from the mapped host-visible buffers after the
  prompt fence has completed; restore writes the host-coherent buffers before
  the next submission (the Vulkan host-write ordering rules provide the
  device visibility). A device-lost error refuses save/restore.
- `Generator` also keeps the final prompt logits (~0.8 MB). If the next
  request has exactly the same prompt tokens, it restores the snapshot and
  skips both prompt processing and the final head step. Otherwise, if the new
  prompt starts with the saved prompt, it restores the snapshot and processes
  only the suffix. If the live engine already holds a longer prefix (including
  generated tokens), that cheaper `previous_turn` path is used first.
- Stats report `cached_tokens`, `prefill_new_tokens`, and `cache_source`
  (`cold`, `previous_turn`, or `prompt_state`).

---

## 5. Vulkan graph and fused stages

The Vulkan graph is built once in `VulkanBackend::graph_init`:

- **Descriptors**: per weight chunk, binding 0 = weight chunk, 1 = scratch,
  2 = KV buffer, 3 = state buffer, 4 = KV alias, 5 = scratch alias
  (`uvec2` alias used by `g_hyb_multi` for 64-bit codebook loads). Push
  constants carry up to 128 bytes of offsets/flags.
- **Scratch**: all activations, norms, rotations, router matrices, message
  gates, EoRA factors, codebooks, attention partials, and LM-head raw logits
  live in one mapped buffer (136 / 140 / 146 MiB measured at 32K / 65K / 131K).
- **Command recording**: `step()` copies the CPU-computed embedding into
  scratch, records all 48 passes and (when logits are requested) the LM head
  into one command buffer, submits once, then waits on a fence. Prompt tokens
  that discard logits skip the whole LM head (~13% faster prompt-step GPU time
  in `bench_graph`). A busy-poll keeps latency low on unified memory; builds
  bound the spin with a 120 s fence timeout, latch device errors, avoid waits
  after device loss, and report device loss explicitly (see
  [`troubleshooting.md`](troubleshooting.md)).
  Barriers are emitted only at real data dependencies; independent dispatches
  are batched (`hold_barrier` + one barrier).
- **Host work**: embedding decode/norm and final logit tier-3 reduction,
  permutation, and softcap (4 host threads). Measured parity of all Vulkan
  matvecs vs CPU is strict (max diff ~1e-6; e.g. attention/projections
  ≤ 4.65e-6, MoE ≤ 6.6e-7, head ≤ 4.1e-6 in `docs/verification.md` §2).

### Fused stages in the graph

| Stage | Shaders / dispatch | What is fused |
|---|---|---|
| Attention input | `g_block_mg_rot` (+ `g_router_top8` later) | block-attention residual (+ optional message gate) + RMSNorm + R51 (+ parallel router scoring/top-8 for MLP) |
| Q/KV projections | `g_matvec_nf4` / `g_matvec_nf5`, `g_lora_b` | EoRA-B `u_q` computed alongside Q/og/rel/K/V projections before one barrier; K/V use NF5 on core layers |
| Attention prep | `g_attn_prep` (workgroups 0..23 Q/rel/sink + EoRA-A + rel bias; 24..31 K/V sconv + store/compress) | Q/rel/sink norm clips, Q rotation for compressed KV, EoRA-A Q add, relative bias, K/V causal sconv, fp16 or K4/V2 store, conv state update |
| Attention | `g_attn_chunk`, `g_attn_merge` | chunked online-softmax attention over 128-token chunks with sink/ogate, EoRA-B `u_o` + `g_o_h8q3` in parallel, inverse Hadamard for compressed V in merge |
| Output projection | `g_oproj_fused` | NF4 O projection + EoRA-A + post-attention sconv + residual add or boundary capture |
| MLP input + router | `g_block_mg_rot`, `g_router_top8` | block residual (+ message gate) + RMSNorm + R51 + router sigmoid/bias + parallel top-8 (no message gate: grid.y=9) or fused single-workgroup path (with message gate) |
| MoE | `g_hyb_multi` (GU), `g_swiglu_r51_dn`, `g_hyb_multi` (DN), `g_reduce_sconv_resid` | all 8 experts in one GU dispatch and one DN dispatch with per-expert `r`/offset from GPU metadata; SwiGLU + R51_128; weighted reduce + post-MLP sconv + residual |
| LM head | `g_block_mg_rot`, `g_matvec_nf4`, `g_matvec_nf3`, `g_head_t3`, `g_head_t0` | final block residual + RMSNorm + R51, then all four head tiers in one barrier group |

The graph compiles all 28 `g_*` shaders into pipelines at `graph_init`. The
hot path dispatches the fused stages above; standalone helpers (`g_rmsnorm`,
`g_r51`, `g_eora_add`, `g_qkv_prep_heads`, `g_rel_bias`, `g_kv_sconv_store`,
`g_oproj_sconv`, `g_message_gate_up/down`, `g_router_scores`) remain
available for individual-stage benchmarking/fallback paths (for example
`GP_ROUTER` is dispatched only when the benchmark flag `bench_f & 1024` is
set), and implement the same formulas as the fused shaders. The pre-graph
Vulkan path uses the standalone `matvec_nf4/nf5/nf3/hyb/hyb32` pipelines for
host-orchestrated batched matvecs.

---

## 6. Shader catalog (`src/shaders/*.comp`)

All 33 GLSL compute shaders are compiled at build time with
`glslc --target-env=vulkan1.3 -O -mfmt=c` into embedded SPIR-V headers;
`matvec_hyb32.comp` is compiled five times (`HYB_R=4..8`).

| Shader | Role |
|---|---|
| `g_block_mg_rot.comp` | Fused block-attn-residual (+ message gate) + RMSNorm + R51 (+ router scores/top-8); used for both attention and MLP inputs and the final head norm |
| `g_block_attn_res.comp` | Block attention residual for 1/3/48 query vectors (graph and helper paths); candidates = captured boundary blocks + partial |
| `g_rmsnorm.comp` | Standalone RMSNorm (fp32 in scratch) |
| `g_r51.comp` | Standalone R51 rotation: sign × Q mix × FWHT256, fp16-rounded output |
| `g_attn_prep.comp` | Fused attention prep: Q/rel/sink norm clips, rel bias, EoRA-A q add, K/V causal sconv, KV store/compress (K4/V2), conv state update |
| `g_qkv_prep_heads.comp` | Standalone per-head Q/rel norm clips + Q-ready/rel-ready + sink |
| `g_rel_bias.comp` | Standalone relative-position bias projection |
| `g_kv_sconv_store.comp` | Standalone K/V sconv + fp16 KV store |
| `g_attn_chunk.comp` | One workgroup per (query head, 128-token chunk): chunk max, sumexp, partial weighted V; packed K/V loads; unrolled compressed-KV extraction |
| `g_attn_merge.comp` | Merge attention chunks with sink/ogate, FWHT128 + `sg_o_in` → `o_mid`; inverse Hadamard for compressed V before o-gate |
| `g_o_h8q3.comp` | Per-head-dim FWHT8 across heads + 3×3 Q head mix (`o_mid` → rotated O input) |
| `g_lora_b.comp` | EoRA B matvec (`u = B·x`, optional fp16 round) |
| `g_eora_add.comp` | EoRA A rank accumulation into output |
| `g_oproj_fused.comp` | Fused NF4 O projection + EoRA-A + post-attention sconv + residual/boundary slot capture |
| `g_oproj_sconv.comp` | Standalone O residual + sconv + boundary update |
| `g_message_gate_down.comp` | Message-gate down projection (rank 64) |
| `g_message_gate_up.comp` | Message-gate forget/message up projections + gated combine |
| `g_router_scores.comp` | Standalone 128-expert router sigmoid scores (fp16-rounded) |
| `g_router_top8.comp` | Parallel top-8 selection and normalized routing weights (preserves tie order) |
| `g_matvec_nf4.comp` | Graph NF4 g128 matvec (weights in chunk, x/out in scratch) |
| `g_matvec_nf5.comp` | Graph NF5 g64 matvec (K/V on loop layers) |
| `g_matvec_nf3.comp` | Graph NF3 g128 matvec (LM head tier 2) |
| `g_hyb_multi.comp` | Multi-expert hybrid-VQ matvec; selects per-expert r/offset from GPU metadata and reads 32 KiB cb32 LUT via `uvec2` alias |
| `g_swiglu_r51_dn.comp` | SwiGLU from 4 GU slice partials (softcap 4/25, ×100) + R51_128 → fp16-rounded DN input |
| `g_reduce_sconv_resid.comp` | Weighted sum of 8 expert DN outputs + post-MLP causal sconv + residual add |
| `g_head_t3.comp` | Hybrid `vocab_cb128k` LM-head tier 3: one thread per output row of one 576-column slice (4 slices, summed on host) |
| `g_head_t0.comp` | 58-row fp16 tier-0 LM head against unrotated normalized hidden |
| `g_copy.comp` | Scratch-to-scratch copy (pre-loop residual save/restore) |
| `matvec_nf4.comp`, `matvec_nf5.comp`, `matvec_nf3.comp` | Standalone batched NF4/NF5/NF3 matvecs used by the pre-graph Vulkan path |
| `matvec_hyb.comp` | Standalone hybrid-VQ matvec (8 rows × 4 code splits per workgroup) |
| `matvec_hyb32.comp` | Hybrid-VQ MoE matvec with cb32 codebook in shared memory; compiled per bit-rate R=4..8 (one thread per output row of a 576-column slice) |

---

## 7. Threading, scheduling, and FFI

### Native threads

- **CPU engine**: `EngineCPU` owns a persistent fork/join `ThreadPool`
  (`--threads`, default 4 in the Python CLI, 8 in `neutrino_cpu`). Matvecs
  partition contiguous output-row ranges across workers; small vector ops run
  on the calling thread. The pool is also used for LM-head work in the
  non-graph CPU/Hybrid path.
- **Vulkan graph**: model math is recorded on the calling thread (command
  recording ~0.2 ms/token in the original measurements); execution is on the
  Aurora queue. Final logit softcap/scatter for tiers 1/2/3 uses the main
  thread plus 3 `std::thread` workers (4 slices). Embedding lookup happens on
  the calling thread before submission.
- **Vulkan initialization order**: `n2_create_backend` loads weights, then
  initializes Vulkan (including weight chunks) **before** `EngineCPU::init`
  allocates CPU KV vectors/states so large contexts (e.g. 32K) do not
  fragment unified memory (recorded in `docs/verification.md` §5).
- **Fallback ladder**: `--backend cpu` skips Vulkan; `--backend vulkan`
  fails if Vulkan initialization fails; `--backend auto` falls back to CPU if
  Vulkan initialization fails. If Vulkan initializes but `graph_init` fails,
  the engine uses the pre-graph host-orchestrated Vulkan batched-matvec path
  (CPU orchestrates layers, GPU runs large matvecs) rather than crashing.

### C ABI (`src/ffi.cpp`)

`N2Engine` is an opaque handle bundling `FV51Weights`, an optional
`VulkanBackend`, and `EngineCPU`. Exported symbols:

| Symbol | Purpose |
|---|---|
| `n2_create(weights, max_seq, threads, errbuf, errlen)` | Create CPU engine (legacy helper) |
| `n2_create_backend(weights, max_seq, threads, use_vulkan, errbuf, errlen)` | Create engine; `use_vulkan`: `0` CPU, `1` require Vulkan, `2` try Vulkan then fall back to CPU |
| `n2_destroy(handle)` | Destroy engine and free weight mappings/GPU resources |
| `n2_reset(handle)` | Reset position and clear KV/conv states (also resets compressed KV graph) |
| `n2_pos(handle)`, `n2_max_seq(handle)` | Current position and configured context length |
| `n2_kv_bytes(handle)` | KV buffer size in bytes for the active path |
| `n2_backend(handle)` | `0` CPU, `1` Vulkan (`-1` for null handle) |
| `n2_backend_info(handle)` | Human-readable backend string (device name, chunks uploaded, etc.) |
| `n2_step(handle, token_id, logits)` | Run one token; writes 200,058 fp32 logits (or pass `nullptr` to skip logits); returns 0 on success |
| `n2_last_error(handle)` | Last error string |

Errors from `n2_step` (context overflow, fence timeout/device lost, GPU failure)
are surfaced through `n2_last_error` and turned into Python exceptions by
`NativeEngine.step`. The Python side resets the engine at the start of every
generation (`generate_stream` calls `engine.reset()`), so requests do not
share KV state.

---

## 8. Python frontend and HTTP server (`tools/neutrino.py`)

Dependencies: `tokenizers` (Rust tokenizer), `jinja2` (chat template),
`numpy` (logits math/sampling); standard library `ctypes`, `http.server`,
`tomllib`, `threading`.

### Generation pipeline

1. **Prompt render** — `NeutrinoTokenizer` loads `assets/tokenizer/` once,
   strips generation blocks from the Jinja template (with `raise_exception`
   and deterministic `tojson`), normalizes messages (`developer` → `system`,
   injects default identity when no system message identifies Neutrino-2),
   converts assistant `tool_calls` arguments to objects, renders with
   `reasoning_effort` / `enable_thinking` / `tools`, and encodes without
   special-token duplication. Effort maps to `_EFFORT` values
   (`none=0.0`, `minimal=0.1`, `low=0.2`, `medium=0.45`, `high=0.8`,
   `xhigh/max=0.95`).
2. **Prefill** — `Generator.generate_stream` holds `self._lock` for the whole
   generation, resets the engine, steps through prompt token IDs, and only
   requests logits on the last prompt token.
3. **Decode loop** — samples with `sample_logits` (greedy if
   `temperature <= 1e-5`; otherwise `float64` softmax, top-p nucleus with
   `numpy.random.default_rng(seed)`), steps the engine with the chosen token,
   checks stop conditions, EOS IDs (`200006`, `200011`), repetition guards,
   thinking-budget nudge, and cancellation between steps.
4. **Streaming output** — `IncrementalDecoder` holds incomplete UTF-8
   sequences across byte-level tokens; `IncrementalParser` holds special
   marker prefixes and emits `reasoning` / `content` / `tool_call` events
   once complete; `StopFilter` applies stop strings with a hold-back buffer
   so partial stop matches never leak; `RepeatGuard` breaks repeated 8-gram
   (thinking) and 16-gram (content) blocks. Events are yielded live:
   `{"type":"delta","field":"reasoning_content"|"content","text":...}`,
   `{"type":"tool_call",...}`, optional `raw_delta`, and a final
   `{"type":"done","result":GenResult,"stats":{...}}`.
5. **Thinking budget** — `default_thinking_budget(max_tokens, effort)` scales
   with output budget; when exhausted (or on the early 8-gram repeat guard),
   a `Time to summarize and give the final answer.` nudge plus end-thinking /
   content markers is queued; `enable_thinking=false` disables thinking.
6. **Result** — `GenResult` carries content, reasoning, raw text, generated
   IDs, finish reason (`stop|length|tool_calls`), token counts/timings,
   thinking budget/forced-summary flags, and tool calls.

### Configuration resolution

`resolve_settings()` in `tools/neutrino.py` implements
**CLI flag > environment variable > TOML file > default** via `_pick`.
The config path comes from `--config`, else `NEUTRINO_CONFIG`, else
`~/.config/neutrino/config.toml` (missing default ignored; explicit missing
path is a `ConfigError`). `[server]` keys are loaded first and top-level keys
override them; unknown keys are rejected. Invalid settings raise `ConfigError`,
printed as `neutrino: error: ...` with exit status 2. `--kv-mode` /
`NEUTRINO_KV_MODE` / TOML `kv_mode` maps to the native `N2_KV_MODE`
environment variable before engine creation, and `NEUTRINO_ROOT` can override
the repo root for default assets/weights/lib. See [`api.md`](api.md) for the
full option/config reference.

### HTTP server

`NeutrinoHTTPServer` subclasses `ThreadingHTTPServer` (one thread per
connection). Key concurrency pieces:

- **Single generation slot**: `gate = threading.Semaphore(1)`. Requests are
  fully validated, rendered, and tokenized (including context length check)
  *before* trying to acquire the gate; waiters time out after
  `queue_timeout`, returning 429 `queue_timeout` + `Retry-After: 1`.
  `queue_timeout=0` fails immediately when busy.
- **Validation budget**: prompt input text is checked against
  `(max_seq - 1) * max_token_bytes` before Jinja/tokenization (400
  `context_length_exceeded` when oversized), and body read/parse/validation/
  tokenization holds one of `min(max_request_threads, 4)` validation slots;
  raw body/text buffers are released promptly after JSON decoding.
- **Queued disconnect**: gate waiters poll the socket (~0.2 s), free their
  handler slot with status 499 on a closed client, and use one `100 Continue`
  interim probe when FIN arrives so valid half-closed readers are not dropped.
- **Request thread cap**: `request_slots = BoundedSemaphore(max_request_threads)`
  (default 32, CLI `--max-request-threads`, config `max_request_threads`,
  `1..512`). When no handler slot is free, the server replies immediately with
  HTTP 503 JSON `{"error": {..., "code": "too_many_requests"}}` and closes the
  connection; this protects the process from unbounded handler threads
  independently of the generation queue.
- **Cancellation**: for streaming requests, a monitor thread watches the
  client socket; a read-side FIN is tolerated as a possible TCP half-close,
  while reset or SSE write failure sets the request cancel flag, the generator
  closes between steps, and both engine lock and queue slot are released in
  `finally`. Server-side cancellation while the client is still connected emits
  a sanitized terminal SSE `error` event (`code: "cancelled"`) before ending
  the stream. A full close during a long silent non-streaming prefill is only
  noticed on the next write/response (documented TCP limitation).
- **Endpoints**: `/health`, `/v1/health`, `/metrics` (no auth); `/v1/models`,
  `/models`, `/v1/models/neutrino-2`; `/v1/chat/completions` and
  `/chat/completions`; `/v1/completions` and `/completions`;
  `/v1/responses` and `/responses` (non-streaming JSON or Responses-style
  named SSE events); `/`; `OPTIONS` CORS preflight. SSE event order and error
  envelopes are documented in [`api.md`](api.md).
- **Auth/CORS/logging/metrics**: optional Bearer/`X-API-Key` check on
  `/v1/*` except health/metrics; foreign `Origin` and unknown `Host` refused
  unless allowed; `X-Request-ID` echo/generation; stderr request log (plain or
  `--log-json` one JSON object per line); thread-safe `Metrics` rendered as
  Prometheus 0.0.4 text. Graceful shutdown handles `SIGINT`/`SIGTERM` by
  cancelling active generations, stopping the serving loop, waiting for the
  engine lock, and destroying the engine.

The frontend never binds to 8080/8090 by default (default `127.0.0.1:8000`);
those ports are avoided deliberately on the reference machine.

---

## 9. Relationships between docs

- [`spec.md`](spec.md) — reverse-engineered `FV51MAC1` container, geometry,
  quantization layouts, and reference compute graph.
- [`compressed_kv.md`](compressed_kv.md) — runtime K4/V2 format and how it
  differs from Fermion's reference `k4v2`/`k3v2`.
- [`draft_head.md`](draft_head.md) — reverse-engineering notes for the
  unimplemented `Neutrino-2-Draft` speculative head.
- [`api.md`](api.md) — OpenAI-compatible HTTP API, config keys, systemd unit.
- [`troubleshooting.md`](troubleshooting.md) — common failures and fixes.
- [`benchmarks.json`](benchmarks.json) / [`verification.md`](verification.md) —
  measured numbers and captured evidence.

---

## 10. Size, duplication, and allowlist rationale

The offline repository scanner (advisory) flags four files over its
1,500-line budget and structurally repeated blocks in quantization/test code. These are deliberate and tracked in
[`BULLSHIT_ALLOW.md`](BULLSHIT_ALLOW.md) (owner, reason, expiry 2027-06-30):

- **`tools/neutrino.py` (~3.1k lines):** one self-contained frontend file holds
  the tokenizer/template, sampler, streaming parser, request validation,
  OpenAI HTTP/SSE server (auth, CORS/Host, framing limits, queue, cancellation,
  config), CLI and systemd-facing entrypoint. `scripts/install_local.sh` copies
  this single file; splitting it into modules would add packaging/import
  churn with no runtime benefit.
- **`src/vulkan_backend.cpp` (~2.0k lines):** one translation unit owns the
  Vulkan device/capability setup, descriptor-set and pipeline cache, full
  48-pass GPU graph, compressed/fp16 KV store, prompt snapshot and the legacy
  per-op fallback path. Splitting graph state across files would expose opaque
  Vulkan lifetimes and is not worth the risk for a low-severity line-budget
  heuristic.
- **`tests/test_deep.py` / `tests/test_harness.py` (~1.6k/1.7k lines):**
  explicit scenario tables and assertions for validation, HTTP hardening,
  prompt cache, loader robustness and fake-engine API/CLI behavior. They are
  intentionally verbose and independent of the implementation; compressing or
  merging checks could silently drop coverage, and the entrypoints, report
  JSON schema and CI invocations are stable contracts.
- **`src/kernels_cpu.cpp` repeated blocks:** the NF4/NF5/NF3 row kernels share
  the same outer row/tile/group loop scaffold but each has a distinct
  decoding body (NEON and scalar branches). The scaffold is repeated (~10
  distinct 5-line blocks) to keep each quant kernel inlined and auditable;
  templating the hot loops risks codegen/perf changes for minimal LOC gain, so
  no <20-line safe dedupe exists.
- **GLSL repeated blocks (`g_attn_chunk`, `g_matvec_nf3`, `matvec_nf3`):**
  shared helpers (`ld16/load16`, FWHT/hash helpers, common defines) were
  deduplicated into `src/shaders/common.glsl` and `src/shaders/load16.glsl`.
  Remaining scanner hits are per-shader `#include`/layout/push-constant
  preambles and deliberate NF3/NF4/NF5 matvec variant structure that must stay
  separate specializations for SPIR-V/register budgeting.
- **`tests/test_kernels.cpp` repeated blocks:** independent reference
  implementations and randomized fixtures for NF4/NF5/NF3 intentionally repeat
  the same loop shape per format so each numerical reference is standalone;
  abstracting them would obscure parity debugging and save little.

New real issues (claims, hygiene, dead code) are still expected to be fixed
rather than allowlisted; allowlist entries are reviewed at expiry.
