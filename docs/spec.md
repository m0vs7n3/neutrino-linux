# FermionResearch/Neutrino-2 (`FV51MAC1`) Format & Compute Graph Specification

Verified directly against `neutrino-2-mac.weights` header manifest (`fermion_v51_mac_v1`, `source_fv51: "v51_qad_r2.fv51"`), unstripped `libfermion_n2.dylib` disassembly, and all 324 disassembled AIR/LLVM IR shaders from `fermion_n2_m32.metallib` (`fermion_research-0.3.28`).

---

## 1. Container Format (`FV51MAC1`)

| Field | Offset | Size | Description |
|---|---:|---:|---|
| `magic` | `0` | `8` | ASCII `"FV51MAC1"` |
| `header_len` | `8` | `8` | Little-endian `uint64` (`123,596` bytes for `neutrino-2-mac.weights`) |
| `manifest` | `16` | `header_len` | UTF-8 JSON object |
| `data` | `4,194,304` | — | Raw tensor payloads (`4,841,920,896` bytes total file size) |

Manifest top-level keys:
- `format`: `"fermion_v51_mac_v1"`
- `source_fv51`: `"v51_qad_r2.fv51"`
- `config`: model config (`text_config`, `vision_config`, `mtp_config`, `quantization_config`, `eos_token_id: 200006`)
- `attn_bits`: map of `L{00..23}.{q,k,v,o,og,rel}` → bit width (`4` for 120 tensors, `5` for `L06..L17.{k,v}` = 24 tensors)
- `head_meta`: `{"n4": 32768, "n3": 65536, "nt": 101696, "n0": 58}` (`sum = 200,058`)
- `embed_meta`: `{"tail_r": 7, "q4_g": 128, "q3_g": 128}`
- `n_side`: `475`
- `entries`: list of `1,149` objects `{name, offset, nbytes, dtype, shape}` where `offset` is an **absolute file byte offset** and `dtype ∈ {"<f4", "<f2", "<u4", "|u1", "|i1"}`.

SHA-256 (`neutrino-2-mac.weights`): `08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2`.

---

## 2. Model Geometry & Loop Schedule

Architecture: `Inkling2LoopForConditionalGeneration` (text backbone; ~26.4B params, looped MoE, no RoPE).

| Parameter | Value |
|---|---:|
| `hidden_size` (`D`) | `2304` (`9 × 256 = 18 × 128`) |
| `num_hidden_layers` (physical) | `24` (`L00..L23`) |
| `loop_config` | `core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=false` |
| Total compute passes | `48` (`6 + 3×12 + 6`) |
| `num_attention_heads` (`Hq`) | `24` |
| `num_key_value_heads` (`Hkv`) | `8` (3:1 GQA) |
| `head_dim` (`Dh`) | `128` (`Q/O = 3072`, `K/V = 1024`) |
| `d_rel` / `rel_extent` | `16` / `1024` (`rel_proj = [16, 1024]`, `rel = 384 = 24 × 16`) |
| `sliding_window_size` (`W`) | `1024` |
| `local_layer_ids` (20 physical, 40 passes) | `{0..4, 6..10, 12..16, 18..22}` |
| Global layer IDs (4 physical, 8 passes) | `{5, 11, 17, 23}` |
| `sconv_kernel_size` | `4` (3-tap saved state + current token) |
| `n_layers_per_attn_res_block` | `6` (`is_boundary = (phys % 6 == 0)`, i.e. `{0, 6, 12, 18}`) |
| `attn_res_normalize_values` | `true` |
| `rms_norm_eps` | `1e-6` |
| `qk_l2_clip_threshold` | `22.627416997969522` (`16√2`) |
| `rel_l2_clip_threshold` | `8.0` |
| `use_value_norm_no_gamma` | `true` |
| `log_scaling_n_floor` / `log_scaling_alpha` | `8192` / `0.1` (global layers only) |
| `n_routed_experts` / `num_experts_per_tok` | `128` / `8` (`n_shared_experts = 0`) |
| `intermediate_size` (`I`) | `1152` (`9 × 128`) |
| `mlp_gate_softcap` / `mlp_up_softcap` | `4.0` / `25.0` |
| `route_scale` / `use_gate_bias` | `8.0` / `true` |
| `unpadded_vocab_size` / `eos_token_id` | `200058` / `200006` |
| `final_logit_softcapping` | `30.0` |

### Exact 48-Pass Execution & State-Slot Schedule

Each pass owns an independent **KV cache slot** (`0..47`) and independent **3-tap sconv state buffers** (`k_sconv[1024×3]`, `v_sconv[1024×3]`, `post_attn_sconv[2304×3]`, `post_mlp_sconv[2304×3]`).

1. **Embed**: `partial = decode_embed_and_norm(tok_id)`, `n_blocks = 0`.
2. **Pre-loop (`phys = 0..5`)**: run with `kv_slot = phys`, `has_mg = false`.
   - Note: `phys = 0` skips pre-attention `block_attn_res` (no `side.layers.0.attention_input.query`) and uses `partial` directly; `phys = 0` has `is_boundary = true` so after `oproj_sconv` it pushes `embed_norm` to `bs_buf[0]` and sets `partial = o_sconv` (`n_blocks = 1`).
3. **Save pre-loop state**: after `L05`, `bs_buf[0] = embed_norm`, `partial` is the running residual sum of `L00..L05`, and `n_blocks = 1`. Copy `partial` to a separate 2304-float buffer `pre_loop_partial` (it is **not** written into `bs_buf[1]` here).
4. **Loop iteration 0 (`phys = 6..17`)**: `kv_slot = phys` (`6..17`), `has_mg = false`.
   - `L06` is a boundary: its o-proj writes the pre-attention `partial` (= `pre_loop_partial`) into `bs_buf[1]` and sets `partial = o_sconv` (`n_blocks = 2`). `L12` is a boundary: it writes its pre-attention `partial` (sum `L06..L11`) into `bs_buf[2]` (`n_blocks = 3`). At the end of `L17`, `bs_buf[0..2] = {embed_norm, pre_loop_partial, L06..L11 sum}` and `partial = L12..L17 sum`.
5. **Loop iteration 1 (`phys = 6..17`)**:
   - Compute `msgs12[12][4][2304]` with `block_attn_res_msgs12` using **only two candidate vectors**: `bs_buf[2]` (`L06..L11` sum of pass 0) and `partial` (`L12..L17` sum of pass 0). In the shader this is `cfg = {count = max(0, n_blocks - 2) = 1, n_q = 4, eps, base = 2}`: `idx < count` reads `bs_buf[base+idx]`, and the last candidate is always `partial`. `bs_buf[0]` and `bs_buf[1]` are **excluded**.
   - Restore `partial = pre_loop_partial`, `n_blocks = 1`.
   - Run `phys = 6..17` with `kv_slot = 24 + (phys - 6)` (`24..35`), `has_mg = true`, message index `k = phys - 6`. As in pass 0, `L06` overwrites `bs_buf[1]` and `L12` overwrites `bs_buf[2]`.
6. **Loop iteration 2 (`phys = 6..17`)**:
   - Compute `msgs12[12][4][2304]` from pass 1's `bs_buf[2]` (`L06..L11` sum) and `partial` (`L12..L17` sum), again with `base = 2, count = 1`.
   - Restore `partial = pre_loop_partial`, `n_blocks = 1`.
   - Run `phys = 6..17` with `kv_slot = 36 + (phys - 6)` (`36..47`), `has_mg = true`, message index `k = phys - 6`.
7. **Tail (`phys = 18..23`)**: run with `kv_slot = phys` (`18..23`), `has_mg = false`. `L18` is a boundary: it writes its pre-attention `partial` (= end of pass 2 `L17`) into `bs_buf[3]` (`n_blocks = 4`).
8. **Final norm & LM head**: `h_final = block_attn_res(bs_buf[0..3], partial, side.final_input.query, n_q=1)` (five candidates: `embed_norm`, `pre_loop_partial`, pass-2 `L06..L11` sum, pass-2 `L12..L17` sum, and `partial = L18..L23` sum) → `rmsnorm_r51_head` → 4-tier LM head → inverse permutation `P^{-1}` → softcap `30 * tanh(x / 30)`.

Boundary capture happens inside the o-projection/sconv step, **before** the layer's MoE sublayer; `n_blocks` is incremented before the same layer's MLP block-attention-residual runs.

---

## 3. Quantization Encodings & Codebooks

### 3.1 Lookup Tables
- **`NF4_F32`** (CPU embed tier 0):
  `[-2.7325895, -2.0690172, -1.6180464, -1.2562312, -0.9423405, -0.6567591, -0.3880483, -0.128395, 0.128395, 0.3880483, 0.6567591, 0.9423405, 1.2562312, 1.6180464, 2.0690172, 2.7325895]`
- **`NF4_H`** (linear weights & LM head t1, fp16-rounded):
  `[-2.73242, -2.06836, -1.61816, -1.25586, -0.942382, -0.656738, -0.387939, -0.128418, 0.128418, 0.387939, 0.656738, 0.942382, 1.25586, 1.61816, 2.06836, 2.73242]`
- **`NF3_F32`** (CPU embed tier 1):
  `[-2.1519456, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519456]`
- **`NF3_H`** (LM head t2, fp16-rounded):
  `[-2.15234, -1.34375, -0.755859, -0.245117, 0.245117, 0.755859, 1.34375, 2.15234]`
- **`NF5_H`** (`L06..L17` K/V weights, fp16-rounded, 32 entries):
  `[-3.26172, -2.69141, -2.31836, -2.02930, -1.78809, -1.57715, -1.38770, -1.21289, -1.04980, -0.895507, -0.748046, -0.605469, -0.467285, -0.331787, -0.198364, -0.065979, 0.065979, 0.198364, 0.331787, 0.467285, 0.605469, 0.748046, 0.895507, 1.04980, 1.21289, 1.38770, 1.57715, 1.78809, 2.02930, 2.31836, 2.69141, 3.26172]`

### 3.2 32-Row-Tiled Linear Quantized Layouts
Let `rb = row / 32`, `r = row % 32`, `n_groups = in_dim / group_size`.

- **NF4 g128** (`attn.{q,og,rel,o}` all layers, `attn.{k,v}` non-loop, `head.t1`):
  - Scale `sc` (`f16`): `sc[(rb * n_groups + g) * 32 + r]`.
  - Payload `pay` (bytes): tile offset `(rb * n_groups + g) * 2048`. Within tile, `4` chunks `c = 0..3` of `32` input cols each (`16` bytes/row, SoA `<4 x u32>` at `chunk * 512 + r * 16`).
  - Within `<4 x u32>` word `w = 0..3` (8 weights): byte `b = 0..3` holds low nibble `weight[2*b]` and high nibble `weight[2*b + 1]`. Total 32 cols/chunk × 4 chunks = 128 cols/group.
- **NF5 g64** (`L06..L17` `attn.{k,v}`):
  - Scale `sc` (`f16`): `sc[(rb * n_groups + g) * 32 + r]`, where `n_groups = 2304 / 64 = 36`.
  - Payload `pay`: tile offset `(rb * n_groups + g) * 1280` bytes.
    - Low 4-bit plane: `0..511` (`<4 x u32>` at `r * 16`), `512..1023` (`<4 x u32>` at `512 + r * 16`), 8 `u32` words total = 64 nibbles (bits `0..3` of each weight).
    - High 1-bit plane: `1024..1279` (`<2 x u32>` at `1024 + r * 8`), 8 bytes total = 64 sign/MSB bits (byte `k` holds bit 4 for the 8 weights of `u32` word `k` in LSB-to-MSB nibble order).
- **NF3 g128** (`head.t2`, 65,536 rows; 32-row tiles, 1,536 bytes/tile = 3 × 512-byte planes):
  - `ng = 18` groups; `rb = row/32`, `r = row%32`.
  - Scale `sc[(rb*18+g)*32 + r]` (f16).
  - Plane 0: `lo[0..3]` = `<4×u32>` at `tile + r*16` (bytes 0..511).
  - Plane 1: `lo[4..7]` = `<4×u32>` at `tile + 512 + r*16` (bytes 512..1023).
  - Plane 2: `hi[0..3]` = `<4×u32>` at `tile + 1024 + r*16` (bytes 1024..1535).
  - For `w = 0..7`: `lv = lo[w]`; `hw = hi[w/2] >> ((w&1)*16)` (16 bits). For `n = 0..7`:
    `nib = (lv >> (4*n)) & 0xF`; `h2 = (hw >> (2*n)) & 0x3`;
    `code_even = (nib & 3) | ((h2 & 1) << 2)`; `code_odd = ((nib >> 2) & 3) | (((h2 >> 1) & 1) << 2)`.
    Weights `16*w + 2*n` and `16*w + 2*n + 1` use `NF3_H[code_even]` / `NF3_H[code_odd]`.
  - Equivalently `sh_nf3[t] = { NF3_H[(t&3)|((t>>2)&4)], NF3_H[((t>>2)&3)|((t>>3)&4)] }` with table index `nib | ((h2 & 3) << 4)`.
### 3.3 Hybrid VQ Codebooks & Hash Permutation
Common 16-bit bijective permutation on code `c ∈ [0, 65535]`:
```cpp
uint16_t h = uint16_t(c ^ (c >> 8));
h = uint16_t(h * 34997u);       // 0x88b5 == (uint16_t)-30539
h = uint16_t(h ^ (h >> 7));
h = uint16_t(h * 56109u);       // 0xdb2d == (uint16_t)-9427
uint16_t p = uint16_t(h ^ (h >> 9));
```

- **`cb32` (4,096 × `half4`)** — used by `moe.gu` and `moe.dn`:
  - Built from `exp_cb128k` (`[16384, 4]` fp16) by copying 4 blocks of 1024 entries from entry offsets `0`, `4096`, `8192`, `12288`.
  - Lookup `hyb_do8_1r_32k(code16)`:
    - `idx = (p & 0x3FFu) | ((p >> 14) << 10)` (12-bit index into `cb32`)
    - `v = cb32[idx]`
    - Negate lane `0` if `h & 0x0400`, lane `1` if `h & 0x0800`, lane `2` if `h & 0x1000`, lane `3` if `h & 0x2000`.
    - (Note: bits `10..15` of `h` and `p` are identical.)
- **`vocab_cb128k` (16,384 × `half4`)** — used by `head.t3`:
  - Lookup `hyb_do8_1r_128k(code16)`:
    - `idx = (p & 0xFFFu) | ((p >> 14) << 12)` (14-bit index into `vocab_cb128k`)
    - `v = vocab_cb128k[idx]`
    - Negate lane `2` if `h & 0x1000`, lane `3` if `h & 0x2000`. (Lanes `0, 1` never negated.)
- **`vocab_lut_i8` expanded (65,536 × `float4`)** — used by `embed` tier 2:
  - For each `c ∈ [0, 65535]`: compute `h, p` above; `row = p & 0x3FFu`, `rot = (h >> 14) & 3u`.
  - Lane `l ∈ {0,1,2,3}`: `v = float(vocab_lut_i8[row * 4 + ((rot + l) & 3)]) / 36.0f`; negate if `h & (1u << (10 + l))`.

### 3.4 Hybrid VQ 32-Row-Tiled Bitstream (`r ∈ {4,5,6,7,8}`)
`L**.moe.meta[e]` = `{r_gu, r_dn, off_gu, off_dn}`.
Each **half-tile** covers `32 rows × 576 input cols` (`144` `float4` = `9` iterations of `16` `code16` entries):
- `moe.gu`: `72` row-blocks (`2304/32`) × `4` quarter-slices (`576` cols each), slice stride `r_gu * 576` bytes.
- `moe.dn`: `72` row-blocks (`2304/32`) × `2` half-slices (`576` cols each), slice stride `r_dn * 576` bytes.
- `head.t3` (`r = 8` fixed): `3178` row-blocks (`101696/32`) × `4` quarter-slices (`576` cols each), slice stride `4608` bytes.

Each code is a **16-bit sliding window** (used directly as `code16` in the 16-bit hash permutation) over a cyclic bit ring of `144*r` bits (18r bytes) per row per slice. The windows advance by `r` bits; each code is **not** an r-bit index. The iteration stores 16r bits per row. Bit order is MSB-first over the little-endian `u32` words in plane order (SoA, plane stride 32 rows). For a row, concatenate the 9 iterations' `2r` bytes as `it0, it1, ..., it8`; then slot `t` (0..143) is the 16-bit window starting at cyclic bit `(144*r - (16-r) + t*r) mod (144*r)`. For r=4/5/6/7 the bits per iteration are always `[u32 x2 (256 B plane)][tail plane(s): r5 ushort(64 B); r6 u32(128 B); r7 u32(128 B)+ushort(64 B)]`; r8 is `<4×u32>` per row (16 B). The seed formula (`prev_init`) implements the cyclic wrap of slot 0.
- `r = 4` (`2304` B/slice): `uint2[9][32]` (8 bytes/row/iter = 64 bits = 16 sliding-window codes at 4-bit stride). Seed = `w[8][row].y`. Window: `fshl(prev, a, 4*k)` for `k=1..3`, `a>>16, a>>12, a>>8, a>>4, a`, then same on `b` with `prev=a`.
- `r = 5` (`2880` B/slice): `uint2[9][32]` + `ushort[9][32]` (10 bytes/row/iter = 80 bits = 16 sliding-window codes at 5-bit stride), tile base stride `320` B/iter (`256` + `64`), the ushort tail plane is interleaved per iteration. Seed = `tail[8][row]`.
- `r = 6` (`3456` B/slice): `uint2[9][32]` + `uint[9][32]` (12 bytes/row/iter = 96 bits = 16 sliding-window codes at 6-bit stride), tile base stride `384` B/iter (`256` + `128`). Seed = `tail[8][row]`.
- `r = 7` (`4032` B/slice): `uint2[9][32]` + `uint[9][32]` + `ushort[9][32]` (14 bytes/row/iter = 112 bits = 16 sliding-window codes at 7-bit stride), tile base stride `448` B/iter (`256` + `128` + `64`). Seed = `tail[8][row]`.
- `r = 8` (`4608` B/slice): `uint4[9][32]` (16 bytes/row/iter = 128 bits = 16 sliding-window codes at 8-bit stride). Seed = `w[8][row].w`. Window: for word `w_k` with previous word `prev`: `fshl(prev, w_k, 8)`, `w_k>>16`, `w_k>>8`, `w_k`.

Output per row: `dot_accum * (8.0f / 9.0f) * float(al[row])`.

### 3.5 Embedding (`decode_embed_and_norm`)
For token `t` (clamped to `0` if `t >= 200058`): `tier = embed.tier_of_tok[t]`, `row = embed.row_of_tok[t]`.
- Tier 0 (`embed.q4_q` `[16384, 1152]`, `embed.q4_sc` `[16384, 18]` f16): 18 groups × 128, NF4_F32 × scale.
- Tier 1 (`embed.q3_q` `[32768, 864]`, `embed.q3_sc` `[32768, 18]` f16): 18 groups × 128, 3 bytes → 8 little-endian 3-bit codes, NF3_F32 × scale.
- Tier 2 (`embed.tail_p` `[150848, 4, 126]`, `embed.tail_al` `[150848]` f16, `r = 7`): 4 slices × 18 chunks × 7 bytes (big-endian 56-bit → 8 7-bit codes = 144 codes/slice), `n_pad = ceil(16/7) = 3` ring-wrapped, sliding 16-bit index into expanded `vocab_lut_i8` (`65536 × float4`), × `tail_al[row]`.
- Tier 3 (`embed.t0_w` `[58, 2304]` f32): direct copy, **skips** `embed.Q`/FWHT-256/`embed.sg`.
- Tiers 0–2 post-decode: `y[b, i] = sum_k Q[k, b] * x[k*256 + i]` (`Q^T`, `b,k ∈ 0..8`), `FWHT-256(y_b) * (1/16)`, `* embed.sg[b*256 + i]`.
- All tiers: RMSNorm with `side.embed_tokens.embed_norm.weight` (`eps = 1e-6`).

### 3.6 Accumulation precision (reference Metal kernels vs this port)

The reference Metal shaders accumulate each NF4/NF5/NF3 group dot in `half4` (`air.fma.v4f16`), then convert to fp32 and multiply by the fp16 group scale. Hybrid VQ accumulates the 144 codes of a slice in two alternating `half4` accumulators before the fp32 lane/slice sum and `(8/9)*al` scale. This Linux port deliberately accumulates in fp32 (both CPU and Vulkan kernels); outputs match the reference architecture to within light rounding and are typically slightly more accurate. Greedy outputs of the CPU and Vulkan backends here agree token-for-token on tested prompts (logit max diff ~1e-3).

---

## 4. Exact Per-Pass Compute Graph (Single-Token Decode)

Helper **R51 rotation** (`n = 2304 = 9×256` uses FWHT-256 with factor `1/16`; the MoE down projection uses `n = 1152 = 9×128` with FWHT-128 and factor `1/√128`):
- `r51_256(x, sg, Q9)`: `z[k, i] = sg[k*256 + i] * x[k*256 + i]`, `y[b, i] = sum_k Q9[b*9 + k] * z[k, i]`, `out[b] = FWHT-256(y[b]) * (1/16)`.
- `r51_128(x, sg, Q9)` (used by `swiglu_r51_dn`): `z[k, i] = sg[k*128 + i] * x[k*128 + i]`, `y[b, i] = sum_k Q9[b*9 + k] * z[k, i]`, `out[b] = FWHT-128(y[b]) * (1/√128)`.

### 4.1 Attention Sublayer (physical layer `L`)
1. **Block AttnRes** (skip for `L == 0`, where `h_in[0] = partial`):
   - `n_q = is_local ? 1 : 3`.
   - `h_in = block_attn_res(bs_buf[0..n_blocks-1], partial, attention_input.query, n_q, eps=1e-6)`.
2. **Message Gate** (if `has_mg`, i.e. loop iterations 1 & 2 on `L06..L17`):
   - Channels `c = 0 (q), 1 (k), 2 (v)`:
     - `hn = fp16(rmsnorm(is_local ? h_in[0] : h_in[c], eps))`
     - `mn = fp16(rmsnorm(msgs12[L-6][c], eps))`
     - `z = fp16(down_proj[c] @ concat(hn, mn))` (`[64]`)
     - `fg = tanh(fp16(forget_gate_proj[c] @ z))`
     - `mg = tanh(fp16(message_gate_proj[c] @ z))`
     - `h_qkv[c] = (1 - fg) * (is_local ? h_in[0] : h_in[c]) + mg * msgs12[L-6][c]`
   - Else `h_qkv[c] = is_local ? h_in[0] : h_in[c]` (for local non-mg, `shared_q = true` so only `c=0` is needed).
3. **Pre-Attn RMSNorm + R51**:
   - `q_norm` uses `input_layernorm.weight` (local) or `q_input_layernorm.weight` (global).
   - If `!shared_q`, `k_norm` / `v_norm` use `k/v_input_layernorm.weight` (global) or `input_layernorm.weight` (local mg).
   - Rotate each needed vector with `L.sg.attn_in` & `L.Q.attn_in` → `x_rot[c]` (fp16).
   - If `is_loop`, compute `u_q = B_q @ fp16(x_norm[0])` (`[32]`, fp32 accumulation, stored as fp32 — unlike `u_o`, **not** fp16-rounded).
4. **QKV / OGate / Rel Projections**:
   - `q_raw   = NF4_g128(L.attn.q,   x_rot[0])` (`[3072]`) + (if `is_loop`: `A_q @ u_q`)
   - `og_raw  = NF4_g128(L.attn.og,  x_rot[0])` (`[3072]`)
   - `rel_raw = NF4_g128(L.attn.rel, x_rot[0])` (`[384]`)
   - `k_raw   = (is_loop ? NF5_g64 : NF4_g128)(L.attn.k, x_rot[shared_q ? 0 : 1])` (`[1024]`)
   - `v_raw   = (is_loop ? NF5_g64 : NF4_g128)(L.attn.v, x_rot[shared_q ? 0 : 2])` (`[1024]`)
5. **QKV Prep & KV Cache Store**:
   - Global `log_sc = (pos + 1 > 8192) ? (1.0f + 0.1f * logf((pos + 1) / 8192.0f)) : 1.0f`; local `log_sc = 1.0f`.
   - For Q head `h = 0..23`: `q = q_raw[h] * q_norm_scale[h]`; `q *= min(1.0f, 22.627417f / (||q||_2 + 1e-6)) * log_sc`.
   - For rel head `h = 0..23`: `r = rel_raw[h] * rel_norm_scale[h]`; `r *= min(1.0f, 8.0f / (||r||_2 + 1e-6)) * log_sc`; `rel_bias[h, d] = dot(r, rel_proj[:, d])` for `d < min(pos + 1, 1024)`.
   - Sink: `sink[h] = dot(x_norm[0], sink_proj[h])` for `h = 0..23` (unrounded fp32 `x_norm`, fp32 `sink_proj`; no fp16 cast).
   - K/V sconv (shift state `(s0,s1,s2) → (s1,s2,cur)` after reading old `(s0,s1,s2)`):
     - **Sliding (static, `[1024, 4]`)**: `out = (s0*w0 + s1*w1 + s2*w2 + cur*w3 + cur) * (1/√5)`.
     - **Global (dynamic, `sw [4,1024]` + `wp [32,2304]`)**: `d[t] = sw[t, c] + dot(x_norm[kv], wp[head*4 + t, :])`; `out = (cur*d0 + s2*d1 + s1*d2 + s0*d3 + cur) * (1/3)`. (**Reversed tap order relative to the static conv**, confirmed by `fv51_pf_kv_sconv_store.ll` and `fv51_qkv_prep_and_store.ll`.)
   - K per KV-head `hkv = 0..7`: L2-clip `22.627417f / (||k||_2 + 1e-6)`, store fp16 in KV cache (`slot = is_sliding ? pos % 1152 : pos`; sliding cache capacity is `sliding_window_size + 128 = 1152`, ring modulo 1152, attention window is still 1024).
   - V per KV-head `hkv = 0..7`: unweighted RMSNorm (`rsqrt(mean(v^2) + 1e-6)`), store fp16 in KV cache.
6. **GQA Attention + Output Gate + O-input Rotation**:
   - Window start `s0 = (is_sliding && (pos + 1) > 1024) ? (pos + 1 - 1024) : 0`.
   - For each Q head `h = 0..23` (`hkv = h / 3`):
     - `score[t] = dot(q[h], k[t, hkv]) / sqrt(128)` + `(dist < 1024 ? rel_bias[h, dist] : 0)` where `dist = pos - t`.
     - Softmax max initialized to `sink[h]`; `exp(sink[h] - m)` is included in **denominator ONLY**.
     - `o_unrot[h] = (sum_t exp(score[t] - m) * v[t, hkv]) / denom * sigmoid(og_raw[h])`.
   - If `is_loop`: `u_o = fp16(B_o @ fp16(o_unrot))` (`[32]`).
   - `o_mid = FWHT-128(o_unrot * L.sg.o_in) * (1/√128)` (per head).
   - **O-input H8Q3 rotation**: for each dim `d = 0..127`, split 24 heads into 3 groups of 8, apply `FWHT-8 * (1/√8)` to each group, mix across the 3 groups with `L.Q.o_in` (`[3, 3]`), store as `o_rot` (fp16).
7. **O-Proj + Post-Attn SConv + Boundary**:
   - `o_raw = NF4_g128(L.attn.o, o_rot)` (`[2304]`) + (if `is_loop`: `A_o @ u_o`).
   - Causal depthwise conv1d (`post_attention_convolution`, `[2304, 4]`): `o_sconv = (s0*w0 + s1*w1 + s2*w2 + o_raw*w3 + o_raw) * (1/√5)`.
   - If `is_boundary`: `bs_buf[n_blocks++] = partial; partial = o_sconv;`. Else: `partial += o_sconv`.

### 4.2 MoE Sublayer (physical layer `L`)
1. **Block AttnRes**: `h_mlp = block_attn_res(bs_buf[0..n_blocks-1], partial, mlp_input.query, n_q=1)`.
2. **Message Gate** (if `has_mg`): channel `3` (`mlp_message_gate`), combining `h_mlp` and `msgs12[L-6][3]`.
3. **Pre-MLP RMSNorm + R51 + Router**:
   - `x_norm = rmsnorm(h_mlp, post_attention_layernorm.weight, eps=1e-6)`.
   - `x_rot = fp16(r51_256(x_norm, L.sg.gu, L.Q.gu))`.
   - For expert `e = 0..127`: `s[e] = sigmoid(fp16(dot(mlp.gate.weight[e], fp16(x_norm))))`; `biased[e] = s[e] + router_bias[L, e]`.
4. **Top-8 Routing**: select 8 experts with highest `biased[e]` (tie-break lower index). Weights: `w[k] = s[idx[k]] * 8.0f / (sum(s[idx[0..7]]) + 1e-20f)`.
5. **Experts (`k = 0..7`, `e = idx[k]`)**:
   - `gu = hyb_cb32(L.moe.gu_pay, L.moe.gu_al, r_gu, off_gu, x_rot)` (`[2304]`: `gate[0..1151]`, `up[1152..2303]`).
   - `act[i] = 100.0f * tanh(gate[i] * 0.25f) * sigmoid(gate[i]) * tanh(up[i] * 0.04f)` (`i = 0..1151`).
   - `h_rot = fp16(r51_128(act, L.sg.dn, L.Q.dn))`.
   - `dn[k] = hyb_cb32(L.moe.dn_pay, L.moe.dn_al, r_dn, off_dn, h_rot)` (`[2304]`).
6. **Reduce + Post-MLP SConv + Residual**:
   - `moe_out = sum_{k=0..7} w[k] * dn[k]`.
   - `mlp_sconv = (s0*w0 + s1*w1 + s2*w2 + moe_out*w3 + moe_out) * (1/√5)` (`post_mlp_convolution`).
   - `partial += mlp_sconv`.

### 4.3 Final Head
1. `h_f = block_attn_res(bs_buf[0..n_blocks-1], partial, side.final_input.query, n_q=1)`.
2. `x_normh = fp16(rmsnorm(h_f, side.norm.weight, eps=1e-6))`, `x_rot = fp16(r51_256(x_norm, head.sg, head.Q))`.
3. Compute raw logits in permuted order:
   - `[0 .. 32767]`: `NF4_g128(head.t1, x_rot)`
   - `[32768 .. 98303]`: `NF3_g128(head.t2, x_rot)`
   - `[98304 .. 199999]`: `hyb_cb128k(head.t3, x_rot)` (`r = 8`)
   - `[200000 .. 200057]`: `f16_dot(head.t0_w, x_normh)` (**unrotated!**)
4. The manifest tensor `head.inv_perm` is a permutation `P` mapping **real vocabulary id → raw logit slot**. `fv51_create_ex` builds the inverse `P^{-1}` and binds it as the shaders' `fwd_perm`; output logits are therefore `logits[P^{-1}[p]] = 30.0f * tanh(raw[p] / 30.0f)`. (Only the first 95 ids and the special tokens are fixed points of `P`; using `P[p]` instead of `P^{-1}[p]` silently corrupts most vocabulary ids.)

---

## 5. Shader Inventory for Milestones 4 & 5

- **Fermion-KV (compressed KV cache)**:
  `fv51_kv_seal_blk`, `fv51_kv_qkv_prep_tiered`, `fv51_attn_splitk_{k4v2,k3v2}[_skip]`, `fv51_attn_fused1_{k4v2,k3v2}[_skip]`, `fv51_attn_merge_nsp_ogate_fwht128`, `fv51_kv_qkv_prep_batch_tiered`, `fv51_kv_attn_splitk_batch_{k4v2,k4v3,k3v2,k3v3,k2v2,k2qjl_v2}`, `fv51_pf_gqa_whiten_{k4v2,k3v2}`.
- **Prefill / Batch**:
  `fv51_router_top8_and_group_batch`, `fv51_swiglu_r51_dn_batch`, `fv51_reduce_sconv_resid_batch`, `fv51_rmsnorm_r51_head_batch`, `fv51_lmhead_t0_ctrl_batch`, `fv51_lmhead_final_argmax_batch`, `fv51_pf_swiglu_r51_dn_1tg`, `fv51_pf_kv_sconv_store_tiered`.
- **EAGLE-3 Speculative Draft (`FEAG3M02` / `FEAG3M01`)**:
  `fv51_e3_*` (60 shaders covering `step0_input`, `stepk_input`, `qkv_nf4`, `qkv_hyb6`, `mlp_gu/dn`, `qknorm_rope_self/dyn`, `attn_splitk/fused_short`, `lm_t1/t0`, `logits_stats_sample`, `conf_head`, `tree_ctrl`, `draft_ctx_kv_store`).
