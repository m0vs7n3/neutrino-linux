# Code-size and duplication report — neutrino-linux

## Provenance and method

- Scope: git-tracked hand-written source and documentation in this repository.
  W0 reference commit `f43e41b`; final source-polish commit `e78b3c4` (later
  docs/CI-only commits do not change source counts).
- LOC definition: physical lines in git-tracked `.blood`, `.c`, `.h`, `.cpp`,
  `.hpp`, `.m`, `.mm`, `.metal`, `.cu`, `.cuh`, `.comp`, `.inc`, `.glsl`, `.py`,
  `.sh` files plus `Makefile` and `CMakeLists.txt`, excluding generated,
  vendored, asset, result and model trees/files (`assets/`, `third_party/`,
  `models/`, `build/`, `.venv/`, `docs/blood-ref/`, `docs/upstream/`,
  `bench/results/`, `tests/expected/`, `tests/prompts/`).
- Scanner scope: the mandated truth/hygiene gate `tools/bullshit_scan.py`
  (601 LOC, 1 file) is counted separately. The primary table below is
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
| Hand-written LOC | 17,710 LOC | 17,089 LOC |
| Hand-written LOC incl. scanner (72 files, final tree) | 17,710 LOC | 17,690 LOC (0.11% saved — gap 2,636 LOC) |
| Source files | 68 | 71 |
| README lines | 768 lines | 215 lines |
| All Markdown lines | 3,534 lines | 2,678 lines |
| Duplicate function groups / raw repeated-body lines | 6 / 27 | 3 / 9 |
| Repeated 5-line windows / upper duplicate lines | 104 / 1,650 | 46 / 550 |
| Dead private symbols | 0 | 0 |
| Documentation duplicate lines / paragraphs | 8 / 0 | 7 / 0 |
| Comment/LOC ratio | 3.4 percent | 3.5 percent |

Saved 621 LOC (3.51% of baseline). **GAP against the target**: 2,035 LOC above
the 15 percent target. Including the mandated 601-LOC audit scanner, the final
tree is 17,690 LOC (0.11% saved), 2,636 LOC above target. The repository is
honest about this gap; it is not a claimed success.

Verification evidence retained: 391 offline checks in the deep regression suite
(see `README.md` and `docs/benchmarks.json`), plus the existing real-weight
verification log. No test, feature, weight format or benchmark result was
removed to manufacture line-count savings.

## Largest final files (W0 -> final)

- `tools/neutrino.py`: 3,283 -> 3,134 LOC — single-file CLI/tokenizer/parser,
  validation, OpenAI-compatible HTTP/SSE server and config (intentional for the
  self-contained installer layout).
- `src/vulkan_backend.cpp`: 2,074 -> 2,046 LOC — Vulkan device/pipeline/graph and
  fallback state in one translation unit.
- `tests/test_harness.py`: 1,851 -> 1,737 LOC — fake-engine API/CLI and HTTP
  regression suite with a stable JSON report schema.
- `tests/test_deep.py`: 1,927 -> 1,587 LOC — offline regression and security
  scenarios.
- `src/kernels_cpu.cpp`: 913 -> 909 LOC — CPU NEON/scalar quantization kernels.

The four files above the 1,500-line review threshold are justified in
`docs/architecture.md` section 10 and recorded in `docs/BULLSHIT_ALLOW.md`.

## Accepted changes, remaining cuts and rejected cuts

- Accepted: production path deduplication in Vulkan/FFI/CPU Python plumbing,
  shared offline test helpers (`tests/test_support.py`), README condensation
  and stale-doc fixes, allowlist/rationale updates, and shared GLSL helpers
  (`common.glsl`/`load16.glsl`) with macro/helper/template deduplication across
  shader files.
- Remaining safe mechanical cuts (shared request/env/test helpers, duplicate
  `slot_to_phys`/`cos_sim`/`reduce128`, small shader macro collapse) are worth
  under 110 LOC in total and do not close the gap; they are optional follow-ups.
- Rejected: data-driving or compressing the offline test assertions to cut lines
  (coverage loss); converting shader unrolling to runtime loops/arrays (GPU
  register/performance risk); removing compatibility wrappers, docs or benchmark
  data; excluding `.glsl` helper templates from canonical LOC; and any
  weight-format or parity-output change.
- Honest gap: closing 2,035 LOC would require rewriting dense assertion suites
  or code-golfing production code, which was rejected under the no-test-loss
  constraint.
