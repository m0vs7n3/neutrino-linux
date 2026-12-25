# Neutrino-2-Draft (`FEAG3M01`/`FEAG3M02`) reverse-engineering notes

Status: **specification only — speculative decoding is NOT implemented in this
runtime.** These notes preserve the findings needed to implement it later.

## Checkpoint

`FermionResearch/Neutrino-2-Draft/neutrino-2-draft-mac-v4.weights`
(137,539,456 B, SHA-256 `3e9c7f4f...f40ac69`) has magic `FEAG3M01`
(loader also accepts `FEAG3M02`), 64 KiB-aligned payload after a JSON header.
Config: `arch=eagle3_v2_nf4_g128_v2`, hidden 2304, 3 layers, intermediate 9216,
24 Q / 8 KV heads × 128, vocab 200,058, RMS eps 1e-6, RoPE theta 1e6,
windows `[1024, 8192, 1024]`, `target_layer_ids=[17,29,41,48]`, per-channel
tap fusion, final softcap 30.0, confidence head 128.
Tensors: `vocab_ids[32826]`, `tok_to_sub[200058]`, `nf4_centroids[16]`,
`tap_norm.0..3`, `fuse_ch_weight[4,4,2304]`, `step_bias`, `gate_tgt`,
`gate_rec`, `input_dflare_norm`, `rec_norm`, `norm.weight`, `conf.w0/w2/b0/b2`,
and 3 draft layers (`dflare_norm`, `in_norm`, `post_norm`, `q/k/v_norm`,
`k_norm_ctx`, NF4 g128 `attn.{q,k,v,k_ctx,v_ctx,o}_proj`, `mlp.{gate,up,down}_proj`).
No draft LM head or Markov/RNN tensors: the draft reuses target embeddings,
target `head.t1/t0` (32,826 subset rows via `vocab_ids`) or full target head,
and target `head.sg/Q` R51 rotations.

## Per-step compute

- Target tap ring: `512 positions × 4 taps × 2304 BF16` (9.44 MB), filled at
  target layers 17/29/41 (BF16 store of hidden) and tap 3 = RMSNorm of final
  hidden (`final_norm_tap3_bf16`). Capture is lazy/ring-masked by `pos & 511`.
- Step 0 (`fv51_eagle3_begin`): normalize taps with `tap_norm`, fuse with
  `fuse_ch_weight[3]`, `h = emb + step_bias + gate_tgt * input_dflare_norm *
  rms_inv(fused) * fused`; then RMSNorm with `E0.in_norm` (plain fp16, no
  FWHT rotation for v4).
- Step k (`fv51_eagle3_expand`, W ≤ 4): `h = emb + step_bias + gate_rec *
  rms_inv(parent) * parent * rec_norm`; same E0 norm.
- Draft layers: NF4 g128 matvecs; Q/K per-head L2 normalize with `q_norm`/
  `k_norm`, RoPE half-split pairs theta 1e6; V stored raw; GQA 3:1 attention
  with self KV cache 32 slots per KV head and context KV caches
  (local ring 1024 for layers 0/2, linear 8192 for layer 1, no rel bias/sink/
  log scaling); O projection residual; RMSNorm post-norm + SwiGLU MLP residual.
  After L2: save hidden, RMSNorm with `norm.weight`, R51 with target head.sg/Q
  for `t1` input, prefinal RMSNorm for `t0`.
- Draft context KV append (`encode_e3_append_ctx_kv`): per-layer `dflare_norm`
  after per-channel tap fusion and `k_proj_ctx/v_proj_ctx`, K norm with
  `k_norm_ctx` + RoPE, cached with the layer window/ring rules.
- Draft logits: t1 NF4 32,768 rows + t0 F16 58 rows → raw subset `[32826]`,
  remapped through `vocab_ids`; optional full-vocab path uses target head.
  Logit softcap 30, temperature/top-p, shortlist up to 128 entries.
- Confidence head: stats `[inv_sumexp, entropy_est, top1_prob]`, `conf_p1`
  computes `w2*SiLU(w0·[h_norm|stats]+b0)`, sum → sigmoid `conf.b2`.

## Native API / verification algorithm

Symbols: `fv51_eagle3_begin`, `fv51_eagle3_expand`,
`fv51_eagle3_draft_tree` (m_cap 8), `fv51_eagle3_draft_tree16` (16),
`fv51_eagle3_draft_chain` (chain-only), `fv51_verify_tree`,
`fv51_commit_tree_path`, `fv51_flush_draft_kv_if_needed`.
Verification (from bundled `scheduler.py`) is standard lossless speculative
decoding: greedy accepts matching target argmax along the tree path and emits
one bonus token; probabilistic uses Leviathan/SpecInfer without-replacement
residual sampling per sibling; commit compacts target KV/tap slots and advances
target position. Python fallback tree builder is in `runtime.py::_draft_neural`.

Uncertainties: exact difference between `FEAG3M01`/`FEAG3M02` (no M02 file on
HF); `target_layer_ids` fourth entry 48 is not observed as a raw tap capture;
tap capture during batched verify and exact native `tree_ctrl` thresholds were
not exhaustively re-derived.
