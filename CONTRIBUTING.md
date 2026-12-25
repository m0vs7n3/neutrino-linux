# Contributing to neutrino-linux

Thanks for helping make a fast, native Linux runtime for Neutrino-2! By
participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

```sh
git clone https://github.com/m0vs7n3/neutrino-linux.git
cd neutrino-linux
python3 -m venv .venv
.venv/bin/pip install 'tokenizers>=0.20,<1.0' jinja2 numpy
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$(nproc)"
```

Model weights are not committed. To run real-weight tests, place
`neutrino-2-mac.weights` at `models/neutrino-2-mac.weights` (or set
`NEUTRINO_WEIGHTS`). Verify:

```sh
sha256sum models/neutrino-2-mac.weights
# 08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2
.venv/bin/python tools/inspect_weights.py
```

## Fast checks (no weights, no GPU)

```sh
./scripts/verify_all.sh
```

This builds everything and runs synthetic kernels, frontend tests, fuzz/error
tests, the fake-engine test harness, the 394-check offline deep suite
(`scripts/deep_test.sh`), and fast server validation tests. CI runs the same
offline checks on x86_64 and aarch64.

## Real-weight checks

Only one model process should run at a time on a 14 GiB unified-memory machine.
On a healthy Aurora/Vulkan GPU:

```sh
RUN_VULKAN=1 ./scripts/verify_all.sh
.venv/bin/python tests/test_parity.py
.venv/bin/python scripts/needle_test.py --backend vulkan --ctx 12288 --fillers 420
```

CPU-only real generation tests take a few minutes:

```sh
RUN_FULL=1 ./scripts/verify_all.sh
```

## Code map

- `src/fv51_weights.*` — FV51MAC1 mmap loader, tensor directory, codebooks.
- `src/kernels_cpu.*` — CPU reference math and quantization kernels.
- `src/engine_cpu.*` — 48-pass schedule, CPU KV cache, CPU/partial fallback.
- `src/vulkan_backend.*` — weight upload, full GPU-resident token graph,
  compressed global KV, FFI-facing step/benchmark methods.
- `src/shaders/*.comp` — GLSL compute kernels (compiled to SPIR-V at build).
- `tools/neutrino.py` — CLI, tokenizer/chat template, sampler, OpenAI-compatible
  HTTP server, config/precedence.
- `tests/` — C++ unit/parity tests, Python frontend/server/fuzz tests,
  fake-engine harness, graph benchmark.
- `docs/` — verified spec (`spec.md`), architecture, API, compressed KV,
  draft reverse-engineering notes, verification log, benchmarks JSON.

## Guidelines

- Keep the CPU engine and C++ kernels as the numerical reference.
- Any change to quantization, attention, KV compression, or the Vulkan graph
  must keep `tests/test_kernels`, `tests/test_frontend`, `tests/test_fuzz`,
  `tests/test_vulkan` (matvec parity) and `tests/test_graph` (greedy top-1,
  compressed-KV tolerance) passing.
- Never commit weights or large binary artifacts.
- Document measured claims with exact commands and numbers; prefer adding
  evidence to `docs/verification.md` and `docs/benchmarks.json`.
- Keep ports 8080/8090 free by default (server default is 8000).
- Be honest in docs about limitations (simplified K4/V2 compressed format,
  no speculative decoding yet).

## Reporting bugs / security

Open a GitHub issue using the issue templates with:
- commit hash, command line, backend (`cpu`/`vulkan`), context size,
- full error text and `dmesg` tail if a GPU/driver fault occurred,
- whether the issue reproduces without model weights (fast tests).
Do not paste API keys or private prompt contents.

For security vulnerabilities, **do not open a public issue** — follow the
[Security policy](SECURITY.md) and report privately via GitHub Security
Advisories.

## Documentation map

See [`docs/README.md`](docs/README.md) for the architecture, API, format spec,
compressed KV, draft-head notes, verification evidence, benchmarks and
troubleshooting guides. Keep measured claims tied to exact commands, and add
supporting evidence to `docs/verification.md` / `docs/benchmarks.json`.
