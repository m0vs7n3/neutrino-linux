# Changelog

## Unreleased — repository polish

- Added streaming for `POST /v1/responses` (`stream: true`): OpenAI
  Responses-style named SSE events with sequence numbers, output/content/item
  indices, reasoning summary and tool-call argument events, `response.completed`
  (or `response.incomplete` on max-output-token truncation), usage and
  sanitized `error` events without `[DONE]`; non-streaming response shape is
  unchanged. Fake-engine coverage was added in `tests/test_frontend.py` /
  `tests/test_support.py`, and docs/allowlist/verification metrics were synced.
- Added an original MIT-licensed SVG hero banner (`assets/brand/banner.svg`),
  CI/release/license/model-license badges, and the `docs/README.md`
  documentation map (README stays within its line budget; no Mermaid diagram,
  TL;DR or in-page navigation are present in this tree).
- CLI/UX pass: concise `neutrino: error: ...` startup errors (exit 1, config
  exit 2, tracebacks behind `NEUTRINO_DEBUG=1`), runtime-aware `--help`
  weights/lib defaults and complete config/env epilog, clean
  `inspect_weights.py` errors for invalid files, native `neutrino_cpu`
  `--help`/`--version` plus validated numeric args and required-flag checks
  before weight loading, `chat`/`bench` `--system` and seed reporting (stderr
  and `--json`), `bench --json` metrics, and documented identity
  normalization/override rules.
- Refreshed README to v0.3.0: prompt-state cache, NEON kernels, final-tree
  parity/needle numbers (8K needle 326.8 s), SSE usage placement, memory and
  verification details; fixed stale v0.2.0/SSE/parity text.
- Added community/health files: `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `CITATION.cff`, issue forms, PR template, Dependabot, `.editorconfig`,
  `.gitattributes`, and `docs/README.md`.
- Polished CI: least-privilege permissions, concurrency cancellation,
  `workflow_dispatch`, timeouts, named matrix jobs and test-report artifacts.
- Fixed non-stream `parse_generated` dropping the first call when two tool
  blocks are adjacent (now matches `IncrementalParser`; regression tests in
  `tests/test_frontend.py` and `tests/test_harness.py`).
- Unhandled server exceptions now return a generic `internal server error`
  message; details stay in the server traceback.

## 0.3.0 — 2026-12-25

### Swarm review round 2

- **Prompt-state cache:** `n2_save_state`/`n2_restore_state` snapshot local KV
  rings + per-pass conv states at prompt end; multi-turn prompts that share a
  prompt prefix restore in ~ms instead of re-prefilling. Exact repeated prompts
  reuse saved logits; stats report `cache_source: "prompt_state"`.
- **Faster prompt prefill:** Vulkan graph skips the entire LM head when logits
  are not requested (~13% faster prompt-step GPU time in `bench_graph`).
- **CPU NEON:** NEON implementations of NF4/NF5/NF3 quantized matvec kernels on
  aarch64 (scalar fallback on x86_64), with reference tests for all three.
- **Vulkan robustness:** pipeline cache, per-device capability/queue/memory
  checks with graph-capable ranking, latched device-loss state, bounded fence
  timeout, safe reset/destroy after device loss, clearer graph-init status.
- **Loader hardening:** bounded NUL-terminated header JSON parsing with
  trailing-junk rejection; tensor offsets must start after the header; strict
  dtype, shape/nbytes and duplicate-name validation.
- **Server hardening/compatibility:** duplicate `Content-Length`/TE rejection;
  strict single `Host` + `Origin` rules including `OPTIONS` through the normal
  dispatcher; idle-connection state lock fixes; non-finite logits mark engine
  failed; guaranteed shutdown initiation before 500 is sent; SSE usage now only
  in the top-level `include_usage` chunk; Responses accepts prior
  `output_text`/`refusal` content and validates function-call items; explicit
  400s for unsupported parameters; `tool_choice: "auto"` allowed with no tools;
  Responses response schema fills required fields.
- **Licensing/docs:** canonical MIT text in `LICENSE`; full Fermion Community
  License 1.1 in `MODEL_LICENSE.md`; Apache-2.0 copy in
  `third_party/Apache-2.0.txt`; corrected NOTICE/README for modified bundled
  assets and "Powered by Neutrino, Fermion Research" attribution.
- **Tests/CI:** `tests/test_deep.py` offline regression suite (391 checks:
  validation, HTTP hardening, prompt cache/snapshot, fake-weights loader,
  shader/source sanity) wired into CI, `verify_all.sh`, and `swarm_test.sh`.

### External review fixes (items 1–21)

Applied the tested fixes from the independent review handoff (commit `ce50348`):
- Answer room in default thinking budget; SSE keep-alive comments during long
  prefill; `/v1/completions` stops immediately at `stop` strings; repetition
  guard reports `finish_reason: length`; NaN logits raise an error.
- Request-smuggling fix for unread bodies; strict Host/Origin checks (foreign
  Origin/Host get 403); CORS is off by default (`--cors-origin` to enable;
  `--allowed-host` for extra hostnames); bounded threads close idle connections
  first; graceful stop closes idle keep-alive connections.
- `/health` reports 503 and the server exits 1 after an engine failure so
  systemd restarts it; `/v1/responses` accepts function_call /
  function_call_output / reasoning items; `null` request fields treated as unset;
  unsupported `logprobs`/`response_format` refused with 400.
- Control markers in user/tool text are shielded from tokenization; prompt cache
  reuse across turns (cached_tokens stats); `neutrino_cpu` attaches Vulkan before
  `EngineCPU::init`; `--backend vulkan` fails hard if the GPU graph cannot start
  and `auto` explains the slow-path fallback; software Vulkan drivers refused in
  `auto`; final shader writes have host-read barrier.
- Weights loader validates model shape, tensor sizes, expert table, bounds and
  JSON nesting; safe install (atomic `install -m755`); checksum verified before
  download renamed; harness report writes to `build/test-report.json`.
- CI validates shaders with `spirv-val` and runs on `ubuntu-latest` and
  `ubuntu-24.04-arm`.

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
- Measured performance (Vulkan, Apple M5, Aurora): 25.1–25.5 tok/s prefill on a
  1019-token prompt; ~26.9 tok/s short decode; 19.8–20.3 / 16.6–17.7 /
  13.9–14.0 / 10.0–10.3 tok/s at 16K / 32K / 65K / 131K positions; peak RSS
  below 10 GiB through 131K (see `docs/benchmarks.json`).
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
  `docs/troubleshooting.md`, `docs/api.md`, `docs/compressed_kv.md`,
  `docs/draft_head.md`,
  `docs/verification.md`, `docs/benchmarks.json`).

### Known limitations
- Speculative decoding with the real `Neutrino-2-Draft` checkpoint is not
  implemented (reverse-engineering notes in `docs/draft_head.md`).
- Compressed KV is a simplified per-token K4/V2 format, not byte-compatible
  with Fermion's reference `k4v2`/`k3v2` bitstream; no separate `k3v2` mode.
- Prefill is sequential (no batched prefill frame).
- `/v1/responses` streaming returns 501; tool_choice is validated but not
  enforced with constrained decoding.
