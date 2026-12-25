# Compressed KV: runtime format vs Fermion reference `k4v2`/`k3v2`

## What this runtime implements

Global passes of the Vulkan graph use a **simplified per-token K4/V2** cache:

- 800 bytes/token/pass: 512 B K payload (8 KV heads × 128 dims × 4 bit),
  256 B V payload (8 KV heads × 128 dims × 2 bit), 32 B per-head scales
  (fp16 std for K and V). 8 global passes × 800 B = 6,400 B/token; local passes
  remain fp16 with a 1152-slot ring (~180 MiB fixed). At ctx 131,072 the total
  KV buffer is 980 MiB.
- Store (`g_attn_prep`): after sconv, per-head K L2 clip and per-head V
  RMSNorm, both vectors are rotated with a normalized 128-point Walsh–Hadamard
  transform; per-token std is computed and stored as fp16; K coefficients are
  quantized with the LM4 centroids/thresholds (scaled by K std), V with LM2
  centroids/thresholds (scaled by V std). Codes are packed 2 nibbles/byte for K
  and 4 codes/byte for V.
- Attention (`g_attn_chunk`): Q is Hadamard-transformed once in `g_attn_prep`;
  scores are computed in the rotated domain against dequantized K; V is
  accumulated in the rotated domain. `g_attn_merge` applies the inverse
  Hadamard to the merged V vector before the o-gate sigmoid, then performs the
  usual `o_mid` rotation.

Quality versus the fp32/fp16-KV CPU reference: full-graph `test_graph` steps
show cosine 0.9988–0.9995 with identical top-1 greedy tokens; parity fixtures
(`prompt_2plus2`, `embedding_tiers`) keep identical greedy tokens with cosine
0.9938 and 0.9973 respectively (`docs/benchmarks.json`).

## Reference Fermion format (for exact future implementation)

The native library uses `fv51_kv_seal_blk` + block-tiered attention:
`k4v2` = global K4/V2 (layer 23 V3), local K3/V2; `k3v2` = global K3/V2,
local K2/V2; `k4v3` global K4/V3; `k2qjl` adds QJL residual signs. Parameters:
local block 64 / 18 ring blocks / tail 256 / sink 0; global block 128 /
`ceil(max_seq/128)` blocks / tail 256 / sink 4; raw sink+tail fp16 buffers.
Sealing computes per-block half-rounded per-dim mean/std for K and V, hashed
sign vectors from `hash(pass_seed*C1 ^ head*C2 ^ lane*C3)`, normalizes
`z=(x-mean)/std`, computes `r=half(sqrt(mean(z^2)+1e-12))`, applies the
separable 128-point Hadamard (`T = H128/sqrt128`), quantizes with LM4/LM3/LM2
codebooks, stores norm-match `tok_sc = half(r / rms(deq))`, and packs 4-token
blocks of 4 tokens with the bit layouts documented in the reverse-engineering
notes. Attention reconstructs `q' = T(q * std * S_main) / sqrt128` and scores
`0.127517431974 * (dot(q,meanK) + k_scale * dot(q',deqK))`, accumulates V in the
transformed domain, and reconstructs `out = l*meanV + stdV*S_main*T(acc)`.

Our runtime's format is **not byte-compatible** with that bitstream and does
not implement block whitening, hash signs, sink/tail tiers, or a separate
`k3v2` mode. It is an approximation chosen to meet the 131K memory budget with
manageable kernel changes.
