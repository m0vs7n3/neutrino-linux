<p align="center">
  <img src="assets/brand/banner.svg" alt="neutrino-linux — real Neutrino-2 inference, native on Linux" width="100%">
</p>

<p align="center">
  <a href="https://github.com/m0vs7n3/neutrino-linux/actions/workflows/ci.yml"><img src="https://github.com/m0vs7n3/neutrino-linux/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://github.com/m0vs7n3/neutrino-linux/releases/latest"><img src="https://img.shields.io/github/v/release/m0vs7n3/neutrino-linux?style=flat-square&color=22d3ee&label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code%20license-MIT-22c55e?style=flat-square" alt="Code license: MIT"></a>
  <a href="MODEL_LICENSE.md"><img src="https://img.shields.io/badge/model%20license-Fermion%20Community%201.1-8b5cf6?style=flat-square" alt="Model license: Fermion Community License 1.1"></a>
</p>

# neutrino-linux

Native Linux/aarch64 inference for the real `FermionResearch/Neutrino-2`
checkpoint: no macOS, no FEX, no substitutes. A C++20 engine `mmap`s the
4.84 GB `FV51MAC1` file, parses its 1,149-tensor directory and codebooks, and
runs the 48-pass looped MoE + block-attention-residual graph with **Vulkan
Aurora** (all 48 passes + LM head in one command buffer per token, compressed
K4/V2 global KV) or a **CPU NEON** fallback. A Python frontend adds the
tokenizer, chat template, sampler, CLI (`chat`, `bench`, `serve`) and an
OpenAI-compatible HTTP/SSE server.

> **Status: v0.3.0.** Usable end-to-end on real weights. Speculative decoding
> and exact Fermion `k4v2`/`k3v2` bitstream compatibility are **not implemented**;
> see [Limitations](#limitations-and-not-yet-met-gates) and
> [`docs/draft_head.md`](docs/draft_head.md) / [`docs/compressed_kv.md`](docs/compressed_kv.md).

**At a glance:** 25.1 tok/s prefill on a 1K prompt, ~26.9 tok/s short decode,
19.8–20.3 / 16.6–17.7 / 13.9–14.0 / 10.0–10.3 tok/s at 16K / 32K / 65K /
131K positions, 980 MiB KV at 131K, and exact recall of `739184` buried in an
8K-token prompt (326.8 s end-to-end). Canonical data:
[`docs/benchmarks.json`](docs/benchmarks.json); evidence:
[`docs/verification.md`](docs/verification.md).

## Quickstart

Requirements: Linux aarch64 (Apple M5 + Mesa Vulkan Aurora for GPU), C++20,
CMake ≥ 3.20 + Ninja, `glslc`/`spirv-val`, Vulkan loader + headers (required
even for CPU builds), Python 3.11+ with `tokenizers>=0.20,<1.0`, `jinja2`,
`numpy`, and the gitignored weights. Details: [`docs/troubleshooting.md`](docs/troubleshooting.md).

```bash
git clone https://github.com/m0vs7n3/neutrino-linux.git
cd neutrino-linux
python3 -m venv .venv
.venv/bin/pip install 'tokenizers>=0.20,<1.0' jinja2 numpy
./scripts/download_weights.sh          # optional download + SHA-256 check
./scripts/install_local.sh             # optional ~/.local/bin/neutrino launcher

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$(nproc)"
./build/test_kernels                   # synthetic kernels; no GPU/weights needed
```

Check the checkpoint at `models/neutrino-2-mac.weights` (override with `--weights` / `NEUTRINO_WEIGHTS`):

```bash
sha256sum models/neutrino-2-mac.weights
# 08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2 (4841920896 bytes)
.venv/bin/python tools/inspect_weights.py models/neutrino-2-mac.weights
# VALIDATION PASSED: 100% of tensors parsed cleanly.
```

The native engine loads and structurally validates the container (magic,
manifest numbers, tensor dtypes/shapes/bounds/duplicates, embedding tables);
the SHA-256 hash is verified by `scripts/download_weights.sh`,
`tools/inspect_weights.py --verify-sha256`, or the `sha256sum` above. Build
outputs: `build/neutrino_cpu`, `build/libneutrino_ffi.so`, and
`build/{test_kernels,test_vulkan,test_graph,bench_graph}`; without installing
the launcher run `.venv/bin/python tools/neutrino.py`.

## Using the CLI

Common flags (`--backend auto|cpu|vulkan`, `--ctx` default 8192, `--threads`
default 4, `--weights`, `--lib`, `--kv-mode k4v2|fp16`, `--config`) work on
each subcommand. `chat` defaults to effort `medium`; `bench` to effort `none`,
greedy decoding and 32 new tokens. Both accept `--system TEXT`, print the seed
used to stderr, and support `--json` (`bench --json` includes seed and
prefill/decode metrics); `chat` picks a random seed when `--seed` is omitted,
`bench` defaults to seed 0. The chat template injects the Neutrino-2 identity
unless the first system message mentions `Neutrino-2` (`--system "You are
Neutrino-2, ..."` overrides; [`docs/api.md`](docs/api.md)). Expected startup
errors print `neutrino: error: ...` (exit 1; exit 2 for config) without
tracebacks (`NEUTRINO_DEBUG=1` shows them); `--help` works without weights/lib
and shows runtime defaults.

```bash
neutrino chat --backend vulkan --ctx 8192 --threads 2 \
  "What is 17 * 23? Think step by step, then give the final answer."
neutrino chat --backend cpu --effort none --no-thinking "What is 2+2?"
neutrino bench --backend vulkan --ctx 512 --max-tokens 32 --json \
  "What is 2+2? Answer with the number."
neutrino serve --backend vulkan --host 127.0.0.1 --port 8000 --ctx 8192
```

Native low-level CLI: `./build/neutrino_cpu --help` lists `--weights`, `--ctx`
(default 8192), `--threads` (default 8), `--backend auto|cpu|vulkan`,
`--tokens 200000,1775`, `--bench 16`, `--no-logits`, `--version`. Weights
default to `$NEUTRINO_WEIGHTS`, else `$NEUTRINO_ROOT/models/neutrino-2-mac.weights`,
else `./models/neutrino-2-mac.weights`; arguments are validated before load.

## OpenAI-compatible server

`neutrino serve` listens on `127.0.0.1:8000` by default. Endpoints:
`POST /v1/chat/completions`, `POST /v1/completions`, streaming and
non-streaming `POST /v1/responses` (OpenAI Responses SSE events, no `[DONE]`),
`GET /v1/models`, `GET /health` + `/v1/health`, `GET /metrics`, and `GET /`.
Streaming SSE is live token-by-token; tool-call parsing, stop strings, Bearer
auth, CORS/Host checks, a bounded single-generation slot with queue timeout/429,
cancellation, JSON request logs, TOML config and a systemd user unit are
supported. Full schema, exact Responses event set, error envelopes and config
precedence: [`docs/api.md`](docs/api.md).

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","messages":[{"role":"user","content":"What is 6*7?"}],
       "reasoning_effort":"none","max_tokens":16,"temperature":0}'
```

Configuration precedence is CLI flag > environment > TOML
(`~/.config/neutrino/config.toml`, unknown keys rejected) > default. Key env:
`NEUTRINO_WEIGHTS`, `NEUTRINO_LIB`, `NEUTRINO_CONFIG`, `NEUTRINO_HOST`,
`NEUTRINO_PORT`, `NEUTRINO_API_KEY`, `NEUTRINO_KV_MODE`, `NEUTRINO_ROOT`, `NEUTRINO_DEBUG`.

## Architecture and format

Embedding + RMSNorm (CPU) → 6 pre-loop layers → 3 loop iterations × 12 layers
(message gates on iterations 1–2) → 6 tail layers → block-attention residual →
RMSNorm + R51 → LM head tiers (NF4/NF3/hybrid VQ/fp16) → logits.

See [`docs/architecture.md`](docs/architecture.md) (schedule, shaders, KV/cache,
C ABI, HTTP), [`docs/spec.md`](docs/spec.md) (`FV51MAC1` format/math),
[`docs/compressed_kv.md`](docs/compressed_kv.md) (K4/V2), [`docs/draft_head.md`](docs/draft_head.md)
(draft-head notes) and [`CONTRIBUTING.md`](CONTRIBUTING.md) (layout/file roles).

## Performance

Real weights on Apple M5 (G17G C0), Arch Linux ARM, Mesa Vulkan Aurora, 14 GiB
unified memory, final compressed-KV build. Method notes and raw logs:
[`docs/verification.md`](docs/verification.md) (Benchmarks / memory and Parity / GPU tests);
canonical values: [`docs/benchmarks.json`](docs/benchmarks.json).

| Workload | Result | KV / peak RSS |
|---|---:|---|
| 1,019-token prefill (985 user tokens) | 25.10 tok/s (40.601 s) | graph allocation |
| 8-token decode, same run | 26.92 tok/s (0.297 s) | graph allocation |
| Position 16,381 (ctx 16,384) | 19.8–20.3 tok/s | 246 MiB / 7,631–7,748 MiB |
| Position 32,765 (ctx 32,768) | 16.6–17.7 tok/s | 380 MiB / 7,830–8,127 MiB |
| Position 65,533 (ctx 65,536) | 13.9–14.0 tok/s | 580 MiB / 7,810–8,613 MiB |
| Position 131,069 (ctx 131,072) | 10.0–10.3 tok/s | 980 MiB / 8,652–9,365 MiB |
| 8K needle (8,016-token prompt, ctx 12288) | `739184` exact; 326.8 s | — |

32K–131K rows are kernel-level position-stepped timings from `build/bench_graph`
(full KV allocated and zeroed; not full prefills). Run one model process at a
time on 14 GiB. Gates: 1K prefill, 16K decode, 131K KV/RSS and 8K needle are
**MET**; speculative decoding and exact `k4v2`/`k3v2` bitstream remain **NOT MET**.

## Testing and verification

```bash
./scripts/validate_shaders.sh
./build/test_kernels
.venv/bin/python tests/test_frontend.py
.venv/bin/python tests/test_fuzz.py
.venv/bin/python tests/test_security.py
.venv/bin/python tests/test_harness.py --json build/test-report.json
./scripts/deep_test.sh                                  # 391 offline checks
.venv/bin/python -m unittest tests.test_server.FeatureTests
NEUTRINO_SKIP_SLOW=1 .venv/bin/python tests/test_server.py

# Real weights / GPU (serialize; one model process at a time):
./build/test_vulkan models/neutrino-2-mac.weights
./build/test_graph  models/neutrino-2-mac.weights
./build/bench_graph 131072 0 1 131070
.venv/bin/python tests/test_parity.py
.venv/bin/python scripts/needle_test.py --backend vulkan --ctx 12288 --fillers 420
RUN_VULKAN=1 ./scripts/verify_all.sh   # RUN_FULL=1 adds slow real CPU server tests
```

CI runs shader validation, build, kernels, frontend/fuzz/security, the offline
harness and deep suite on x86_64 and ARM64; offline tests use fake engines and
real-weight evidence lives in [`docs/verification.md`](docs/verification.md).
Guidelines/code map: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Limitations and not-yet-met gates

- **Speculative decoding is not implemented.** `Neutrino-2-Draft` (`FEAG3M01`/`FEAG3M02`) is specified in [`docs/draft_head.md`](docs/draft_head.md); `spec_active` is always `false`.
- **No exact Fermion `k4v2`/`k3v2` bitstream compatibility.** The runtime uses the simplified per-token K4/V2 format ([`docs/compressed_kv.md`](docs/compressed_kv.md)); `--kv-mode fp16` / `N2_KV_MODE=fp16` is for A/B comparison and does not fit 131K on 14 GiB.
- **Long-context evidence is position-stepped kernel checks plus a real 8K needle run**; full 16K–131K prefills were not run end-to-end, and prefill is sequential (no batched/GEMM frame).
- **Tool calls are parsed, not forced** with constrained decoding; repetition stopping is heuristic. `/v1/responses` supports both non-streaming JSON and SSE streaming ([`docs/api.md`](docs/api.md)).
- **Single generation slot** behind a bounded queue; **one model process at a time** on 14 GiB; peak RSS is ~7.6–9.4 GiB across 16K–131K contexts. TCP half-close readers are tolerated (see `docs/KNOWN_LIMITS.md`).
- **Aurora firmware incident:** an earlier build crashed GPU firmware on a long prefill; the final suite ran cleanly after reboot ([`docs/troubleshooting.md`](docs/troubleshooting.md)).

## Documentation map

| Document | Contents |
|---|---|
| [`docs/README.md`](docs/README.md) · [`docs/BULLSHIT_ALLOW.md`](docs/BULLSHIT_ALLOW.md) | Documentation index; justified expiring scanner allowlist |
| [`docs/architecture.md`](docs/architecture.md) | Dataflow, schedule, shaders, KV, prompt-state snapshot, C ABI, HTTP pipeline |
| [`docs/api.md`](docs/api.md) | Endpoints, request/response fields, errors, auth/CORS, config, identity normalization, systemd unit |
| [`docs/spec.md`](docs/spec.md) · [`docs/compressed_kv.md`](docs/compressed_kv.md) · [`docs/draft_head.md`](docs/draft_head.md) | `FV51MAC1` format/math, runtime K4/V2, draft-head spec notes |
| [`docs/verification.md`](docs/verification.md) · [`docs/KNOWN_LIMITS.md`](docs/KNOWN_LIMITS.md) · [`docs/benchmarks.json`](docs/benchmarks.json) | Evidence log, honest limits, canonical benchmark data |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Weights, Vulkan/Aurora faults, OOM, config, CLI errors, Python paths, service logs |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | Contribution guide, security policy, community expectations |
| [`CHANGELOG.md`](CHANGELOG.md) · [`NOTICE`](NOTICE) · [`MODEL_LICENSE.md`](MODEL_LICENSE.md) | Release history, attribution, Fermion model license |

## License and attribution

**Powered by Neutrino, Fermion Research.**

- Original source code is **MIT** licensed ([`LICENSE`](LICENSE)). Model weights
  (`neutrino-2-mac.weights`) are **not redistributed here**; they are under the
  **Fermion Community License 1.1** ([`MODEL_LICENSE.md`](MODEL_LICENSE.md)),
  obtained from `FermionResearch/Neutrino-2`; bundled `assets/tokenizer/` materials
  are also under that license, not MIT (modifications in [`NOTICE`](NOTICE)).
- Neutrino-2 derives from Thinking Machines Lab's Inkling-2-Mini (Apache-2.0;
  [`third_party/Apache-2.0.txt`](third_party/Apache-2.0.txt)). Branding
  ([`assets/brand/banner.svg`](assets/brand/banner.svg)) is original MIT art;
  independent project, not affiliated with or endorsed by Fermion Research.
