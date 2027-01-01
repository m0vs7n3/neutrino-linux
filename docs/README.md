# neutrino-linux documentation

Start with the main [README](../README.md) for the pitch, quickstart, CLI,
server and compatibility summary. The documents below go deeper.

| Document | What's inside |
|---|---|
| [Architecture](architecture.md) | End-to-end dataflow, 48-pass schedule, fused Vulkan stages, KV layouts, prompt-state snapshot, compute shaders, C ABI, streaming pipeline |
| [API reference](api.md) | OpenAI-compatible endpoints, request/response schemas, streaming, errors, auth/CORS/host checks, queueing, configuration precedence, CLI options, identity normalization |
| [Format & compute spec](spec.md) | `FV51MAC1` container layout, tensor directory, model geometry, embedding tiers, R51 rotations, block attention residual, MoE routing and compute math |
| [Compressed KV](compressed_kv.md) | Simplified per-token K4/V2 runtime format and how it differs from Fermion's reference `k4v2`/`k3v2` bitstream |
| [Draft head notes](draft_head.md) | `Neutrino-2-Draft` (`FEAG3M01`/`FEAG3M02`) checkpoint notes; speculative decoding is **not implemented** |
| [Known limits](KNOWN_LIMITS.md) | Consolidated honest limits and deferred items across runtime, KV, HTTP API and testing |
| [Bullshit allowlist](BULLSHIT_ALLOW.md) | Justified, expiring allowlist entries for `tools/bullshit_scan.py` |
| [Verification log](verification.md) | Captured real-weight evidence: parity runs, benchmarks, 8K needle tests, review rounds, prompt snapshot smoke, CPU/GPU test suites |
| [Benchmarks JSON](benchmarks.json) | Canonical machine-readable throughput, memory, quality and gate data |
| [Troubleshooting](troubleshooting.md) | Missing/invalid weights, Vulkan/Aurora failures, OOM, config, Python/library paths, service logs |
| [Archived code-size report](archive/PONYTAIL_REPORT.md) | Historical W0 -> final LOC and duplication audit report |
| [Contributing](../CONTRIBUTING.md) | Development setup, fast/real-weight checks, code map, doc and evidence conventions |
| [Security policy](../SECURITY.md) | Supported versions, private vulnerability reporting, security model and scope |
| [Code of Conduct](../CODE_OF_CONDUCT.md) | Community expectations and enforcement contact |
| [Changelog](../CHANGELOG.md) | Release history, including v0.3.0 prompt cache, NEON kernels, Vulkan/HTTP hardening and licensing updates |
| [Model license](../MODEL_LICENSE.md) · [NOTICE](../NOTICE) | Fermion Community License 1.1 for model materials; attribution and third-party notices |
| [Citation](../CITATION.cff) | Citation metadata for research use |
