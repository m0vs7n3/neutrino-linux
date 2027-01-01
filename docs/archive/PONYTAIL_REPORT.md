# Code-size and duplication report — neutrino-linux

## Provenance and method

- Scope: git-tracked hand-written source and documentation in this repository.
  W0 reference commit `f43e41b`; final source commit `0e352fb` on `improve/ux`
  (UX/DX follow-up on base `ad356c9`, on top of C2 `f894db5` with 17,187 LOC
  and security hardening at 18,696 LOC; docs-only commits do not change source
  counts).
- LOC definition: physical lines in git-tracked `.blood`, `.c`, `.h`, `.cpp`,
  `.hpp`, `.m`, `.mm`, `.metal`, `.cu`, `.cuh`, `.comp`, `.inc`, `.glsl`, `.py`,
  `.sh` files plus `Makefile` and `CMakeLists.txt`, excluding generated,
  vendored, asset, result and model trees/files (`assets/`, `third_party/`,
  `models/`, `build/`, `.venv/`, `docs/blood-ref/`, `docs/upstream/`,
  `bench/results/`, `tests/expected/`, `tests/prompts/`).
- Scanner scope: the mandated truth/hygiene gate `tools/bullshit_scan.py`
  (593 LOC, 1 file) is counted separately. The primary table below is
  product/tooling source at the source-polish commit excluding that audit tool;
  the scanner-inclusive row shows the complete final tree for transparency.
- Duplicate/dead/documentation scan: git-tracked files at the same commits. Its
  code LOC metric excludes `.glsl` shader helper templates while the canonical
  count includes them (this repository has 8 `.glsl` LOC); duplicate block
  counts cover the same hand-written blocks.
- W0 baseline and reduction target: 17,710 LOC; a 15 percent reduction target
  is 15,054 LOC.
- Numeric metrics are recorded in `docs/stats/ponytail_metrics.json`.

## Result (W0 -> final)

| Metric | W0 | Final |
|---|---:|---:|
| Hand-written LOC | 17,710 LOC | 19,099 LOC |
| Hand-written LOC incl. scanner (73 files, final tree) | 17,710 LOC | 19,692 LOC (-11.19% saved — gap 4,638 LOC) |
| Source files | 68 | 72 |
| README lines | 768 lines | 219 lines |
| All Markdown lines | 3,534 lines | 3,163 lines |
| Duplicate function groups / raw repeated-body lines | 6 / 27 | 1 / 3 |
| Repeated 5-line windows / upper duplicate lines | 104 / 1,650 | 43 / 520 |
| Dead private symbols | 0 | 0 |
| Documentation duplicate lines / paragraphs | 8 / 0 | 2 / 0 |
| Comment/LOC ratio | 3.4 percent | 3.4 percent |

C2 (`f894db5`) had saved 523 LOC (2.95% of baseline). Responses streaming
(`42e85a5`) added 624 LOC (17,811 total), security hardening (`7d452e4` /
`ad356c9`) added 885 LOC (18,696 total), and the UX/DX follow-up (`0e352fb`)
adds 403 LOC, so the current final tree is 1,389 LOC above the W0 baseline
(-7.84% saved). **GAP against the target**: 4,045 LOC above the 15 percent
target. Including the mandated 593-LOC audit scanner, the final tree is
19,692 LOC (-11.19% saved), 4,638 LOC above target. The repository is honest
about this gap; it is not a claimed success.

Verification evidence retained: 391 offline checks in the deep regression suite
(see `README.md` and `docs/benchmarks.json`), 307 adversarial + 114 HTTP + 8
portability checks in the offline harness (plus 16 fast server tests and shader
validation), and the existing real-weight verification log. No test, feature,
weight format or benchmark result was removed to manufacture line-count savings.

## Largest final files (W0 -> final)

- `tools/neutrino.py`: 3,283 -> 3,658 LOC — single-file CLI/tokenizer/parser,
  validation, OpenAI-compatible HTTP/SSE server (including Responses streaming),
  UX/CLI error handling and config (intentional for the single-file installer).
- `src/vulkan_backend.cpp`: 2,074 -> 2,040 LOC — Vulkan device/pipeline/graph and
  fallback state in one translation unit.
- `tests/test_harness.py`: 1,851 -> 1,869 LOC — fake-engine API/CLI and HTTP
  regression suite with a stable JSON report schema.
- `tests/test_deep.py`: 1,927 -> 1,577 LOC — offline regression and security
  scenarios.
- `src/kernels_cpu.cpp`: 913 -> 926 LOC — CPU NEON/scalar quantization kernels.

The four files above the 1,500-line review threshold are justified in
`docs/architecture.md` section 10 and recorded in `docs/BULLSHIT_ALLOW.md`.

## Accepted changes, remaining cuts and rejected cuts

- Accepted UX/DX follow-up (`0e352fb`): concise Python CLI startup errors,
  runtime-aware `--help` defaults, clean `inspect_weights.py` errors, native
  `neutrino_cpu` help/version/validated args before weight loading, and
  `chat`/`bench` `--system`, seed surfacing and `bench --json` with regression
  tests in `tests/test_harness.py`; documentation and metrics updates in the
  following commit. No model output, parity, weights or existing entrypoint
  behavior changed.
- Accepted security hardening (`7d452e4` / `ad356c9`): load-time manifest and
  embedding validation, prompt-budget checks, hardened download script and
  Responses streaming combined into the public tree; Responses streaming
  (`42e85a5`) and docs/allowlist updates remain included.
- Accepted follow-up (`42e85a5`): OpenAI Responses API `stream: true` named SSE
  implementation in `tools/neutrino.py` with fake-engine regression coverage in
  `tests/test_frontend.py` / `tests/test_support.py`; documentation and
  allowlist updates. No model output, parity, weights or existing entrypoints
  changed.
- Accepted in C2 (`79f7196`): `g_head_t3.comp` `HEAD4` macro collapse (SPIR-V
  canonical-equivalent), shared `slot_to_phys`/`cos_sim` helpers, shared
  SSE/env helpers in `tests/test_support.py`, and shared validation/response
  and chat-prelude helpers in `tools/neutrino.py`; earlier production path
  deduplication, test helper consolidation, README condensation, stale-doc
  fixes, allowlist/rationale updates, and shared GLSL helpers
  (`common.glsl`/`load16.glsl`) remain included.
- No further safe mechanical cuts of material size remain; see
  [`docs/KNOWN_LIMITS.md`](../KNOWN_LIMITS.md) for the gap statement.
- Rejected: data-driving or compressing the offline test assertions to cut lines
  (coverage loss); converting shader unrolling to runtime loops/arrays (GPU
  register/performance risk); removing compatibility wrappers, docs or benchmark
  data; excluding `.glsl` helper templates from canonical LOC; and any
  weight-format or parity-output change.
- Honest gap: closing the current 4,045 LOC gap (4,638 including scanner) would
  require rewriting dense assertion suites or code-golfing production code,
  which was rejected under the no-test-loss constraint.
