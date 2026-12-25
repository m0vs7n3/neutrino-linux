# Changelog

## 0.2.0 — 2026-12-25

### Added / changed
- Full GPU-resident Vulkan Aurora graph for Neutrino-2 (`FV51MAC1`) running all
  48 passes + LM head in one command buffer per token, with fused shaders for
  block residual/message gates/RMSNorm/R51/router, attention prep/sconv, output
  projection/sconv/residual, SwiGLU/R51 and compact hybrid-VQ MoE.
- Compressed global KV: per-token K4/V2 with Hadamard rotation, LM4/LM2
  centroids and fp16 scales (980 MiB total KV at 131K context); local passes
  keep an fp16 1152-slot ring. `N2_KV_MODE=fp16` / `--kv-mode fp16` available
  for A/B quality comparison.
- Measured performance (Vulkan, Apple M5, Aurora): 25.46 tok/s prefill on a
  1019-token prompt; 26.69 tok/s short decode; 18.4 tok/s at 32K position,
  14.7 tok/s at 65K, 10.55 tok/s at 131K; peak RSS 8.3–8.5 GiB for 32K–131K.
- Real 8K needle test (`scripts/needle_test.py`): 8016-token prompt recalls the
  buried identifier exactly.
- Production OpenAI-compatible server/CLI: live SSE streaming, `/v1/chat/completions`,
  `/v1/completions`, `/v1/responses` (non-streaming), `/v1/models`, `/health`,
  `/metrics`, Bearer auth, bounded queue + 429 timeout, cancellation, CORS,
  request logging, Prometheus counters, TOML config/env/CLI precedence,
  systemd user unit template.
- New tests/harness: `tests/test_graph.cpp`, `tests/bench_graph.cpp`,
  `tests/test_server.py` (16 tests), `tests/test_fuzz.py`,
  `scripts/verify_all.sh`, `scripts/swarm_test.sh`, `tests/test_harness.py`.
- Portable build/install scripts (no hardcoded repo paths), CLI `--kv-mode`,
  LICENSE (MIT for code) + NOTICE, docs (`README`, `docs/architecture.md`,
  `docs/troubleshooting.md`, `docs/api.md`, `docs/start.md` /
  `getting-started` if present, `docs/compressed_kv.md`, `docs/draft_head.md`,
  `docs/verification.md`, `docs/benchmarks.json`).

### Known limitations
- Speculative decoding with the real `Neutrino-2-Draft` checkpoint is not
  implemented (reverse-engineering notes in `docs/draft_head.md`).
- Compressed KV is a simplified per-token K4/V2 format, not byte-compatible
  with Fermion's reference `k4v2`/`k3v2` bitstream; no separate `k3v2` mode.
- Prefill is sequential (no batched prefill frame).
- `/v1/responses` streaming returns 501; tool_choice is validated but not
  enforced with constrained decoding.
