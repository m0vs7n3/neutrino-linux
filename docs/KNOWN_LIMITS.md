# Known limits and code-size gap — neutrino-linux

This file records the honest limits of the C2 tree. It is intentionally short;
details and evidence live in the linked documents.

## 1. Code-size target gap

Scope and reproduction: product/tooling hand-written source (git-tracked code
extensions plus `Makefile`/`CMakeLists.txt`, excluding generated/vendor/assets/
results/models trees) is counted with the same method documented in
[`docs/archive/PONYTAIL_REPORT.md`](archive/PONYTAIL_REPORT.md), with machine-readable values in
[`docs/stats/ponytail_metrics.json`](stats/ponytail_metrics.json).

- W0 baseline: `17,710 LOC` (commit `f43e41b`).
- C2 final product-source (`f894db5`): `17,187 LOC` in `72` files; the
  `improve/responses-stream` tree (`42e85a5`) added Responses streaming and is
  `17,811 LOC` in `72` files (`624 LOC` added). The security-hardening tree
  (`7d452e4` / base `ad356c9`) is `18,696 LOC` in `72` files (`885 LOC` added
  over `42e85a5`). The current `improve/ux` tree (`0e352fb`, based on
  `ad356c9`) adds CLI/UX fixes and regression tests and is `19,099 LOC` in
  `72` files (`403 LOC` added over `18,696`).
- Current saved vs W0: `-1,389 LOC` (`-7.84%`, i.e. 1,389 LOC above baseline);
  target is `15,054 LOC` (`-15%`), leaving a `4,045 LOC` gap (unchanged
  target).
- Including the mandated 593-LOC audit scanner (`tools/bullshit_scan.py`):
  `19,692 LOC` in `73` files; `-1,982 LOC` (`-11.19%`) saved vs W0, `4,638 LOC`
  above the target.
- Target calculation reference: `15,054 LOC` is 85% of `17,710 LOC`.

Safe cuts applied in the C2 pass (all verified behavior/test-preserving):

- `src/shaders/g_head_t3.comp`: `HEAD4` macro collapse for repeated LUT/FMA
  groups; `glslc -O` output is canonical-equivalent (identical non-constant
  instructions and constant multiset; SPIR-V validated). `validate_shaders.sh`
  passes.
- Shared `slot_to_phys` in `src/kernels_cpu.hpp` (used by CPU engine and Vulkan
  graph); shared `cos_sim` in `tests/test_math.hpp`.
- `tests/test_support.py`: shared SSE chunk/summary helpers, environment
  helpers (`clean_env`, `patched_env`) and HTTP helpers across `test_deep.py`,
  `test_harness.py` and `test_server.py`; removed duplicated helper bodies.
- `tools/neutrino.py`: shared validation/stream/field helpers, chat request
  prelude helper, and response/body error plumbing.
- Earlier C2 lineage (already in `7ca400c`): production/test helper dedupe,
  README condensation, stale-doc/path cleanup, shared GLSL helpers and
  macro/template dedupe.

Why the remaining gap cannot be closed safely: the remaining bulk is the
dense offline assertion suites (`tests/test_deep.py`, `tests/test_harness.py`,
`tests/test_server.py`), explicit validation/HTTP hardening logic, the
single-file frontend (`tools/neutrino.py`), and the full Vulkan graph/fallback
implementation (`src/vulkan_backend.cpp`). Cutting further would mean deleting
or merging distinct tests/assertions, data-driving/rewriting test scenarios,
removing compatibility/fallback behavior, code-golfing production code, or
weakening documented coverage. Those cuts were rejected under the no-test-loss,
no-behavior-change constraint.

## 2. Other honest limits (details linked, not duplicated)

- **Speculative decoding is unimplemented.** `Neutrino-2-Draft` notes only in
  [`docs/draft_head.md`](draft_head.md); `spec_active` is always false. See
  [`docs/architecture.md`](architecture.md) and
  [`docs/verification.md`](verification.md).
- **No exact Fermion `k4v2`/`k3v2` bitstream compatibility.** Runtime uses the
  simplified per-token K4/V2 format in [`docs/compressed_kv.md`](compressed_kv.md).
- **Long-context evidence** is position-stepped kernel checks plus a real 8K
  needle run, not full 16K–131K prefills; prefill is sequential. Evidence:
  [`docs/verification.md`](verification.md) and
  [`docs/benchmarks.json`](benchmarks.json).
- **Tool calls are parsed, not forced** with constrained decoding; repetition
  stopping is heuristic. `/v1/responses` supports non-streaming JSON and
  Responses-style SSE streaming (`stream: true`; see [`docs/api.md`](api.md)).
- **Single generation slot** behind a bounded queue; run only one model process
  at a time on the reference memory budget. See
  [`docs/troubleshooting.md`](troubleshooting.md).
- **TCP half-close limitation:** a peer FIN cannot distinguish a valid
  half-closed reader from a fully closed idle socket without writing data.
  Active streams tolerate FIN (writes/progress keep-alives detect reset), and
  queued waiters probe FIN with one legal `HTTP/1.1 100 Continue` interim
  response to detect EPIPE/RST; a fully closed non-streaming request during a
  long silent prefill is noticed only on the next write/response.
- **Weights are not redistributed**; the checkpoint is governed by the Fermion
  Community License 1.1 ([`MODEL_LICENSE.md`](../MODEL_LICENSE.md),
  [`NOTICE`](../NOTICE)).
- **Historical Aurora firmware incident** and recovery guidance are documented
  in [`docs/troubleshooting.md`](troubleshooting.md); final verification ran
  cleanly after reboot per [`docs/verification.md`](verification.md).
- Overall status and quickstart: [`README.md`](../README.md).
