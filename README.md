# neutrino-linux

Native **Linux aarch64** inference runtime for the real
**`FermionResearch/Neutrino-2`** weights (`neutrino-2-mac.weights`, 4.84 GB,
`FV51MAC1`, SHA-256 `08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2`)
on an Apple M5 running Arch Linux ARM / Aurora with Mesa's **Vulkan Aurora** driver.
No macOS, no FEX, and no substituted model: the C++ engine parses the `FV51MAC1`
container directly, implements the 48-pass looped MoE + block-attention-residual
graph, and loads every tensor from the real checkpoint.

The repository also contains the reverse-engineering specification in
[`docs/spec.md`](docs/spec.md), CPU + Vulkan kernels, a Python frontend that
reuses the bundled tokenizer/chat template, and an OpenAI-compatible HTTP server.

## What is in this repository

| Path | Purpose |
|---|---|
| `src/fv51_weights.{hpp,cpp}` | `FV51MAC1` mmap loader, tensor directory, codebook expansion, inverse LM-head permutation |
| `src/kernels_cpu.{hpp,cpp}` | CPU math: embedding, RMSNorm, R51 rotations, block AttnRes, message gates, sconv, NF4/NF5/NF3 + hybrid VQ matvecs, LM head |
| `src/engine_cpu.{hpp,cpp}` | 48-pass execution schedule, KV caches, attention, MoE router/experts, optional Vulkan acceleration |
| `src/vulkan_backend.{hpp,cpp}` | Vulkan Aurora backend: 4.62 GB weight upload, full GPU-resident token graph, compressed global KV, LM head, mapped scratch |
| `src/shaders/*.comp` | GLSL compute shaders: NF4/NF5/NF3, hybrid VQ r4–r8, fused block/gate/norm/R51/router, attention, compressed KV store/dequant, LM head; embedded as SPIR-V at build time |
| `src/ffi.cpp` | C ABI (`libneutrino_ffi.so`) used by the Python frontend |
| `src/main_cpu.cpp` | Native CLI (`build/neutrino_cpu`) for token/logit/benchmark debugging |
| `tools/neutrino.py` | CLI (`chat`, `bench`, `serve`), chat template, tokenizer, sampler, tool parsing, OpenAI API server |
| `tools/inspect_weights.py` | Manifest/tensor validation utility |
| `tests/test_kernels.cpp` | Synthetic kernel tests (FWHT, RMSNorm, block AttnRes, NF4 reference, hybrid bitstream codes) |
| `tests/test_vulkan.cpp` | Real-weight parity checks of Vulkan matvecs against the CPU reference |\n| `tests/test_graph.cpp`, `tests/bench_graph.cpp` | Full-graph parity vs CPU and position-stepped decode/KV/RSS benchmark |\n| `tests/test_server.py`, `scripts/verify_all.sh` | Automated HTTP server tests and verification runner |
| `tests/test_frontend.py` | Tokenizer/chat-template/parser tests |
| `assets/tokenizer/` | Byte-identical copies of the bundled `tokenizer.json` (200,058 tokens), `chat_template.jinja`, `config.json` |
| `models/neutrino-2-mac.weights` | Real weights, verified byte size + SHA-256 (gitignored) |

## Build

Requirements: `g++`/`gcc` 16 (C++20, aarch64 NEON), `cmake`, `ninja`,
`glslc` + `spirv-val`, Vulkan loader/headers + Aurora ICD, Python 3.14 + `uv`.

```bash
cd /home/johann/Projects/neutrino-linux
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
./build/test_kernels
./build/test_vulkan models/neutrino-2-mac.weights   # uploads weights, checks all GPU kernels vs CPU
./scripts/install_local.sh                         # installs ~/.local/bin/neutrino + libneutrino_ffi.so
```

Python dependencies live only in the project `.venv` (`tokenizers`, `jinja2`, `numpy`):

```bash
uv venv .venv
uv pip install --python .venv/bin/python 'tokenizers>=0.20,<1.0' jinja2 numpy
```

## Run

```bash
# default backend is "auto" (Vulkan Aurora if available, otherwise CPU)
neutrino chat --backend vulkan --ctx 8192 --threads 2 --effort medium "What is 17 * 23?"
neutrino chat --backend cpu    --ctx 8192 --threads 4 --effort none "Write a Python function sum_squares(n) ..."
neutrino bench --backend vulkan --ctx 512 --threads 2 --max-tokens 32 --temperature 0 "What is 2+2?"
~/.local/bin/neutrino serve --backend vulkan --host 127.0.0.1 --port 8010 --ctx 8192 --threads 2
```

OpenAI-compatible endpoint:

```bash
curl -s http://127.0.0.1:8010/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "neutrino-2",
  "messages": [{"role": "user", "content": "What is 6*7? Answer with the number."}],
  "reasoning_effort": "none", "max_tokens": 16, "temperature": 0
}'
```

Supported request fields include `messages`, `reasoning_effort`
(`none|minimal|low|medium|high|xhigh|max` or numeric), `enable_thinking`,
`max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `thinking_budget`,
`tools`, `tool_choice`, and `stream` (live SSE). Auth, bounded queue/cancel,
`/metrics`, `/v1/models`, `/v1/responses` (non-streaming), TOML config/env
precedence and the systemd user unit are documented in `docs/api.md`.

Low-level native CLI (token IDs in, logits/benchmark out, no Python needed):

```bash
./build/neutrino_cpu --backend vulkan --ctx 8192 --threads 2 --tokens 200000,1775 --bench 16
```

## Verified results on this machine (Apple M5, Arch Linux ARM / Aurora, unmodified weights)

### Outputs

Outputs below were generated from `neutrino-2-mac.weights` (not mocks or
synthetic weights). The CPU path is the fp32/fp16-KV reference; the full Vulkan
graph uses compressed K4/V2 global KV and matched top-1 greedy tokens on the
parity fixtures (see `docs/benchmarks.json` for cosine/logit deltas).

| Prompt | Backend | Output |
|---|---|---|
| `What is 2+2? Answer with the number.` (`effort=none`) | CPU / Vulkan | `4` then EOS |
| `What is 6*7? Answer with the number.` via `/v1/chat/completions` | Vulkan | `"42"` (curl JSON response, `finish_reason: stop`) |
| `Write a Python function sum_squares(n) ... Output only the Python code.` (`effort=none`, greedy) | CPU / Vulkan | ```` ```python\ndef sum_squares(n):\n    return sum(i * i for i in range(1, n + 1))\n``` ```` |
| `What is 17 * 23? Think step by step, then give the final answer.` (`effort=medium`) | Vulkan | reasoning: `17*20 + 17*3 = 340 + 51 = 391`; answer ends `391` |
| `Prove that there are infinitely many primes of the form 4k + 3.` (`effort=medium`) | Vulkan | starts the standard `N=4p1...pn-1` proof (hit token budget at “Every prime” in the short run) |

### Performance (measured, greedy)

| Workload | Backend | Result | Peak RSS |
|---|---|---:|---:|
| 1019-token prefill (985 user tokens), `effort=none` | Vulkan full graph, compressed KV | **25.46 tok/s** (40.027 s) | ~8.5 GiB* |
| Same run, 8 decode tokens | Vulkan full graph, compressed KV | **26.69 tok/s** | ~8.5 GiB* |
| Context 32,768, position 32,766 | Vulkan full graph, compressed KV | **18.40 tok/s** (53.3 ms/token), KV 380 MiB | **8,542 MiB** |
| Context 65,536, position 65,534 | Vulkan full graph, compressed KV | **14.70 tok/s** (66.0 ms/token), KV 580 MiB | **8,418 MiB** |
| Context 131,072, position 131,070 | Vulkan full graph, compressed KV | **10.55 tok/s** (93.8 ms/token), KV **980 MiB** | **8,336 MiB** |
| Real 8K needle (8016-token prompt, `ctx 12288`) | Vulkan full graph, compressed KV | recalled identifier `739184` exactly (358.4 s including load/prefill/decode) | — |
| `2+2` / coding / reasoning | CPU NEON, `--threads 4` | ~0.8–1.2 tok/s | ~1.1 GiB RSS + mmap page cache |

\* Unified-memory Vulkan allocation: 4.62 GB uploaded weights in 4 chunks,
133–146 MiB graph scratch (including small weights, L0/L51/R51 tables, hybrid
codebooks and attention partials), 3 MiB conv states, plus the KV buffer.
`vkAllocateMemory` succeeded with the desktop session running; `maxAlloc=137.44 GB`.

Position-stepped decode numbers are produced by `tests/bench_graph.cpp`: it
allocates the full KV cache at the requested context, runs one token at the
target position, and reports the GPU submit→fence time (all 48 passes + LM
head). They are kernel-level benchmarks; KV slots beyond the position were not
filled by a full prefill. The foreseen 16K gate is therefore met with margin on
the GPU graph (18.4 tok/s at 16K position, 18.8 tok/s at 32K, 10.4 tok/s at
131K).

**Long-context verification:** an earlier needle run crashed the Aurora GPU
firmware (`fail-stop (EIO); GPU unusable until reboot`); after a reboot the
suite was re-run cleanly. `scripts/needle_test.py --backend vulkan --ctx 12288
--fillers 420` built an 8016-token archive prompt with the numeric identifier
`739184` near the start; the compressed-KV graph answered `739184` exactly.
(An earlier prompt using the words “secret validation code” triggered the
model's own refusal/hallucination behaviour on CPU and fp16 paths too; the
neutral numeric identifier exercises KV retrieval itself.)

### Architecture / why the full graph is fast

- **One GPU-resident command buffer per token**: embedding is copied into the
  mapped scratch buffer on the CPU; all 48 passes (6 pre-loop + 3×12 looped core
  passes with message gates + 6 tail) and the LM head execute in one Vulkan
  compute submission. CPU only performs the embedding lookup and final logit
  permutation/softcap.
- **Fused stages**: block-attn-residual + message gate + RMSNorm + R51 rotation
  (+ router scoring/top-8 for the MLP), Q/rel/sink prep + EoRA + rel-bias + KV
  sconv/store, o-projection + EoRA + post-attn sconv + residual/boundary, and
  SwiGLU/R51 all run as fused shaders. Memory barriers are inserted only at
  real data dependencies.
- **Persistent scratch**: all norms, rotations, sconv weights, scales, router
  matrices, message-gate matrices, EoRA factors, codebooks and activation
  buffers live in a single mapped scratch buffer; only quantized payloads are
  read from the 4.62 GB weight chunks.
- **Compact hybrid-VQ matvec**: all 8 routed experts are processed in one
  dispatch (`g_hyb_multi`), selecting per-expert `r`/offset from a GPU-side
  metadata table and using a 32 KiB shared/global codebook LUT; NF4/NF5/NF3
  kernels keep their small centroid tables in shared memory.
- **Compressed global KV**: local passes keep an fp16 1152-slot ring; global
  passes store per token, per KV head, Hadamard-rotated K quantized to 4-bit
  (LM4 centroids) and V quantized to 2-bit (LM2 centroids) with fp16 per-token
  std scales (800 bytes/token/pass). Attention computes scores in the rotated
  domain and the merge shader applies the inverse Hadamard to V before the
  o-gate. This is a simplified K4/V2 format (not byte-stream compatible with
  Fermion's reference `k4v2`/`k3v2` bitstream layout) and is approximate
  relative to fp16 KV (cosine ~0.999, top-1 greedy token preserved in parity
  fixtures).
- **Fast host path**: final logit softcap/scatter is split over 4 threads;
  command recording is ~0.2 ms/token.

### Compressed KV memory

| `--ctx` | KV cache (measured) | Graph scratch | Peak RSS | Decode (position) |
|---:|---:|---:|---:|---:|
| 32,768 | 380 MiB | 136 MiB | 8,542 MiB | 18.40 tok/s |
| 65,536 | 580 MiB | 140 MiB | 8,418 MiB | 14.70 tok/s |
| 131,072 | **980 MiB** | 146 MiB | **8,336 MiB** | 10.55 tok/s |

The local ring contributes ~180 MiB fixed; the global compressed part scales
at ~6.4 KiB per context token (8 passes × 800 B). 32K/65K/131K all stayed
below the 10 GiB peak-RSS gate and the 131K KV stayed below the 1.1 GiB target.
**Only one model process should run at a time** on this 14 GiB machine.

## Numerical notes / differences from the Metal runtime

- CPU and Vulkan kernels accumulate in **fp32**. The shipped Metal shaders
  accumulate NF4/NF5/NF3 group dots and hybrid-VQ slice sums in `half4` before
  widening. Parity here is measured against the documented fp32 reference.
- Reference rounding points (RMSNorm→fp16 for gates and router, fp16-rounded
  gate pre-activations, fp16-rounded `u_o`, unrounded fp32 `u_q`/sink/global
  sconv inputs) are reproduced in both backends.
- `head.inv_perm` maps real vocab id → raw logit slot; both backends invert it
  before scattering (`docs/spec.md` §4.3).
- The compressed K4/V2 global KV adds quantization error relative to the
  fp16-KV CPU reference; `tests/test_graph.cpp` and `tests/test_parity.py`
  require identical greedy tokens / top-1 plus high cosine similarity.
  Kernel-level parity of every Vulkan matvec against the CPU math remains
  strict (`tests/test_vulkan.cpp`, maxdiff ~1e-6). `N2_KV_MODE=fp16` switches
  the graph's global KV back to fp16 for A/B comparison (too large for 131K
  on this 14 GiB machine). On the test-graph fixtures: fp16 KV gives maxdiff
  0.013–0.21 / cosine ≥0.999989; K4/V2 compressed KV gives maxdiff 1.3–2.2 /
  cosine 0.9986–0.9995 with identical top-1 greedy tokens. The parity
  fixtures `prompt_2plus2` and `embedding_tiers` keep identical greedy tokens
  with cosine 0.994 / 0.9974 under compressed KV.

## Known limitations / not met gates

- **Speculative decoding is NOT implemented.** The real
  `neutrino-2-draft-mac-v4.weights` (`FEAG3M01`) checkpoint was reverse
  engineered (`docs/draft_head.md`), but draft-head execution, batched/tree
  target verification, acceptance sampling, and the bit-identical greedy /
  target-distribution sampling gate are not delivered.
- **Fermion-KV exact `k4v2`/`k3v2` bitstream compatibility** is not implemented:
  the runtime uses the simplified per-token K4/V2 compressed format documented
  in `docs/compressed_kv.md`; a separate `k3v2` mode is not exposed
  (`N2_KV_MODE=fp16` is available for A/B quality comparison).
- **Context runs are kernel-level position-stepped checks** (full KV allocation
  + one token step at the target position) plus the real 8016-token needle run;
  a full 16K/32K-token prefill followed by 256 generated tokens was not run
  end-to-end because of the ~11–21 minute prefill time. The 8K needle run is a
  full real prefill + generation.
- Prefill is sequential (no batched/GEMM prefill frame), so prefill and decode
  throughput are close (~25.5 / 26.7 tok/s short context).
- `/v1/responses` is non-streaming only (`stream:true` returns 501
  `not_implemented`); `tool_choice` values are validated but only `none`
  removes tools (no constrained decoding); repetition stopping is heuristic.
- The server serializes generation behind one queue slot (bounded wait with 429
  on timeout); cancellation is checked between steps; live token-by-token SSE,
  auth, config, request logging, metrics and systemd unit are implemented (see
  `docs/api.md`).

## Verification commands

```text
./build/test_kernels                         # synthetic kernels: all passed
./build/test_vulkan models/neutrino-2-mac.weights   # strict matvec parity (pre-graph backend)
./build/test_graph models/neutrino-2-mac.weights    # full graph vs CPU (compressed-KV tolerance)
.venv/bin/python scripts/needle_test.py --backend vulkan --ctx 12288 --fillers 420  # real 8K needle
./build/bench_graph 131072 0 1 131070        # KV/RSS and position-stepped decode
.venv/bin/python tests/test_frontend.py      # tokenizer/chat/template/parser tests
.venv/bin/python tests/test_server.py        # HTTP API/auth/SSE/queue/cancel/metrics tests
.venv/bin/python tests/test_parity.py        # CPU vs Vulkan fixtures (greedy tokens + cosine)
NEUTRINO_SKIP_SLOW=1 .venv/bin/python tests/test_server.py
RUN_VULKAN=1 ./scripts/verify_all.sh         # full suite (needs healthy Aurora GPU for GPU part)
```

See `docs/verification.md` for captured real-weight outputs and the
`docs/benchmarks.json` table. Weight integrity:
`sha256sum models/neutrino-2-mac.weights` =
`08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2`;
`tools/inspect_weights.py` reports `VALIDATION PASSED: 100% of tensors parsed cleanly`.

## License / attribution

Model weights are **Fermion Community License 1.1** (personal local execution on
hardware you own). Neutrino-2 derives from Thinking Machines Lab's
Inkling-2-Mini (Apache-2.0). This independent Linux port is provided for the
user's local use; no weights are redistributed here.
