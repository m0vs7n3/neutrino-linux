# Verification — neutrino-linux (W3 independent run + preserved evidence)

Independent W3 verification of `polish/C` commit `cc0060c` on Linux/aarch64 with the real
`FermionResearch/Neutrino-2` weights (`models/neutrino-2-mac.weights`, 4,841,920,896 bytes,
SHA-256 `08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2`; 1,149 tensors,
FV51MAC1, validated by `tools/inspect_weights.py`). Weights are not redistributed; model
license is Fermion Community License 1.1. W3 measurements are dated 2026-12-28 UTC; timings
depend on hardware/load. Earlier historical evidence remains in git history; this page records
the clean-clone W3 run and keeps the honest limitations.

## Clean-clone build / static checks / scanner (W3)

- CMake/Ninja Release build on a clean clone: PASS (Vulkan loader/glslc/spirv-val present;
  the W3 environment lacked `/usr/include/vulkan`, so CMake was configured with an external
  Vulkan headers include directory from the local toolchain — environment workaround only,
  no repository change). `scripts/validate_shaders.sh`: all shaders compiled and passed spirv-val.
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`.
- `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=19` (17 allowlist sections,
  each with reason/owner/expiry; reviewed: honest not-implemented disclosures, documented
  false positives, justified LOC ceilings and structural repetition).
- `build/test_kernels`: all synthetic kernels passed (`fwht`, `rmsnorm`, `block_attn_res`,
  NF4/NF5/NF3 maxdiff 5.96e-07 / 3.58e-07 / 5.96e-07, hyb codes, KV ring).
- `tests/test_frontend.py`, `tests/test_fuzz.py`, `tests/test_security.py`: PASS.
- `tests/test_harness.py --json build/test-report.json`: 6 passed, 0 failed, 3 skipped (fast suites;
  JSON summary verified: passed=6, failed=0, skipped=3; 276 adversarial Python checks, 114
  HTTP fake-server checks, 8 portability checks).
- `scripts/deep_test.sh`: **391 passed, 0 failed** (openai validation 204, HTTP hardening 116,
  prompt cache 28, weights loader 37, shader/source sanity 6).
- `NEUTRINO_SKIP_SLOW=1 tests/test_server.py`: 16 tests OK (2 skipped).
- `tools/inspect_weights.py`: `VALIDATION PASSED: 100% of tensors parsed cleanly.`
- Vulkan weight upload reported 4 weight chunks, 4.62 GB uploaded, maxAlloc=137.44 GB.
- Clean clone stayed tracked-clean; no generated SPIR-V, build artifacts or weights tracked.

## Parity / GPU tests (W3)

- `tests/test_parity.py`: `PARITY GATE PASSED` — prompt_2plus2 tokens_equal=True maxdiff=3.045
  cos_all=0.99384232; embedding_tiers tokens_equal=True maxdiff=3.609 cos_all=0.99726943
  (finite; GPU compressed K4/V2 global KV vs CPU fp32/fp16-KV reference; cos_all > 0.99 gate).
- `build/test_vulkan WEIGHTS`: exit 0 — attention/oproj/MoE/head tensors finite and matching CPU;
  worst reported maxdiff <= 7.15e-07, cosine 1.000000.
- `build/test_graph WEIGHTS`: `GRAPH PARITY PASS (compressed-KV tolerance)` — step 0/1/2 top-1
  equal; cos 0.9995112 / 0.9987552 / 0.9994455; maxdiff 1.347 / 2.175 / 1.737
  (gates: top-1 equal, cos >= 0.998, maxdiff <= 3.0).
- `scripts/needle_test.py --backend vulkan --ctx 12288 --threads 4 --fillers 420`: 8,016-token
  prompt, answer **`739184`** exact, `pass=True`, elapsed **320.6 s**.

## Benchmarks / memory (W3 measured 2026-12-28 UTC; compare to gates in README)

| Workload | W3 measured | Gate / committed historical |
|---|---|---|
| 1K prefill (1,019 prompt tokens; 82x filler) | **26.65 tok/s** (38.236 s) | gate >=25.0; committed 25.10 tok/s |
| 8-token decode, same run | **26.88 tok/s** (0.298 s) | gate >=26.0; committed 26.92 tok/s |
| `bench_graph 2048 0 10 0` | **26.00 tok/s**; peak RSS 7,222.3 MiB | gate >=24.0; committed 24.83 tok/s (historical RSS 7,791 MiB) |
| Position 16,381 (ctx 16,384) | **21.88 tok/s**; peak RSS 7,349.4 MiB | gate >=19.5; committed 19.76–20.32 |
| Position 32,765 (ctx 32,768) | **19.33 tok/s**; peak RSS 7,190.0 MiB | gate >=16.5; committed 16.58–17.67 |
| Position 65,533 (ctx 65,536) | **15.48 tok/s**; peak RSS 7,069.6 MiB | gate >=13.8; committed 13.88–13.97 |
| Position 131,069 (ctx 131,072) | **10.91 tok/s**; peak RSS 6,486.3 MiB | gate >=10.0; committed 10.00–10.34 |
| KV at 131K | **980 MiB** | gate <=1.1 GiB |
| Peak RSS 16K–131K | **6,486–7,349 MiB** | gate <=10 GiB (committed 7,631–9,365 MiB) |

All decode/position numbers are kernel-level `bench_graph` rows with full KV allocated/zeroed;
they are not full-prompt prefills. 2K/16K/32K/65K/131K context steps show no regression against
the documented floors (all above floor and above the committed 2026-12-25 ranges).

## Server / API (W3)

- Full CPU server suite `tests/test_server.py`: **16 tests in 34.730 s, OK** (includes real
  non-streaming generation and live SSE; fast suite skips only the two slow tests).
- Live Vulkan server e2e (port 18099, `tools/neutrino.py serve --backend vulkan --ctx 8192
  --threads 2 --warmup`): `/health` `status=ok, backend=vulkan, model=neutrino-2,
  context_window=8192`; `/v1/models`; OpenAI non-stream and stream both return `4` for `2+2`,
  SSE ends with `[DONE]`; repeated prompt uses saved prompt state (`cache_source=prompt_state`)
  and returns `4`; `/metrics` 200. PASS.

## Verification runner coverage (heat-aware note)

`scripts/verify_all.sh` was not re-executed in full on top of the individual gates above, to
avoid redundant GPU/CPU heat after the W3 run. Every distinct stage of `verify_all.sh` is covered
by the individual commands/logs above: build, `test_kernels`, frontend, fuzz, security, harness,
deep suite, fast server suite, weight validation, `test_vulkan`, `test_graph`, `bench_graph`
2048/131072; the additional W3 checks (`test_parity.py`, full server suite, live Vulkan server
e2e, all context floors, 8K needle) were run separately. No distinct check was skipped.

## Preserved honest limitations (NOT MET)

- **Speculative decoding is not implemented.** Neutrino-2-Draft (`FEAG3M01`/`FEAG3M02`) is
  specified in `docs/draft_head.md`; `spec_active` is always `false`.
- **No exact Fermion `k4v2`/`k3v2` bitstream compatibility.** Runtime uses the simplified
  per-token K4/V2 format (`docs/compressed_kv.md`); `--kv-mode fp16` / `N2_KV_MODE=fp16` is for
  A/B quality comparison and does not fit 131K on a 14 GiB machine.
- **Long-context evidence is position-stepped kernel checks plus a real 8K needle run**;
  full 16K–131K prefills were not run end-to-end, and prefill is sequential (no batched/GEMM
  frame).
- **Tool calls are parsed, not forced** with constrained decoding; repetition stopping is
  heuristic. `/v1/responses` supports non-streaming and Responses-style SSE streaming
  (`stream: true`).
- **Single generation slot** behind a bounded queue; one model process at a time on 14 GiB;
  peak RSS ~7.6–9.4 GiB across 16K–131K contexts in the committed record.
- **Aurora firmware incident:** an earlier build crashed GPU firmware during a long prefill;
  the final suite ran cleanly after reboot (`docs/troubleshooting.md`); historical evidence
  sections in `docs/verification.md` preserved the incident and pre-reboot caveats.

## C2 follow-up dedupe pass (2026-12-29)

Follow-up on branch `polish/C2` (code through `f894db5`, docs archive `fb93ac4`,
based on `7ca400c`): `bash scripts/validate_shaders.sh` PASS; `test_kernels`,
`test_frontend.py`, `test_fuzz.py`, `test_security.py`, `deep_test.sh`
(391 passed, 0 failed), `test_harness.py` (6 passed, 0 failed, 3 skipped), and
fast `NEUTRINO_SKIP_SLOW=1 tests/test_server.py` (16 tests OK, 2 skipped) PASS.
`python3 tools/bullshit_scan.py . --check` exits 0 with findings=0. Final
product-source hand-written LOC is 17,187 LOC (72 files), saved 523 LOC (2.95%)
from 17,710 LOC W0, leaving 2,133 LOC above the 15% target 15,054 LOC;
including the 593-LOC audit scanner the final tree is 17,780 LOC (73 files;
-0.40% saved; gap 2,726 LOC). Reproduced from
`docs/archive/PONYTAIL_REPORT.md` / `docs/stats/ponytail_metrics.json`; see
`docs/KNOWN_LIMITS.md`.

## Responses API streaming follow-up (2027-01-01)

Branch `improve/responses-stream` on base `origin/master` `c2f8c2d`; implementation and
tests in commit `42e85a5` (docs/metrics in the following commit): `POST /v1/responses`
with `stream: true` now emits named Responses SSE events (`event:` + `data:` JSON with
`sequence_number`) for output items, text content parts/deltas/done, reasoning summary
parts/deltas/done, function-call argument deltas/done, and terminal
`response.completed` (or `response.incomplete` on `max_output_tokens` truncation) with
usage; the stream has no `data: [DONE]`. Mid-stream engine errors emit a sanitized `error`
event without traceback or `[DONE]`. Non-streaming `/v1/responses` keeps its exact
response shape, and validation/tokenization/queue/prompt-cache/cancellation paths are
shared with chat streaming.

Offline verification on this environment (Linux/aarch64, external Release build with the
local Vulkan headers include path; built `libneutrino_ffi.so` copied to gitignored `build/`;
no GPU or slow real-generation tests run):

- `scripts/validate_shaders.sh`: PASS (all shaders compiled and `spirv-val` clean).
- `build/test_kernels`: PASS (all synthetic kernels).
- `tests/test_frontend.py`: PASS, including new fake-engine coverage for Responses SSE
  event order/indices/sequence numbers, text/reasoning/tool-call items, usage and
  non-stream shape, `stop` hold-back, `max_output_tokens` `response.incomplete`, prompt
  cache reuse, single-slot queue 429, mid-stream engine-error sanitization, and disconnect
  cancellation/reconnect cleanup.
- `tests/test_fuzz.py`, `tests/test_security.py`: PASS.
- `tests/test_harness.py --json build/test-report.json`: 6 passed, 0 failed, 3 skipped
  (276 adversarial Python checks, 114 HTTP fake-server checks, 8 portability checks).
- `scripts/deep_test.sh`: **391 passed, 0 failed** (openai validation 204, HTTP hardening
  116, prompt cache 28, weights loader 37, shader/source sanity 6).
- `NEUTRINO_SKIP_SLOW=1 tests/test_server.py`: 16 tests OK, 2 skipped (fast suites; slow
  real-generation tests remain skipped).
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`;
  `python3 tools/bullshit_scan.py . --check`: exits 0 with `findings=0 suppressed=24`
  after removing the stale `/v1/responses` 501 allowlist entry.

Current product-source LOC at source commit `42e85a5`: 17,811 LOC in 72 files (C2
`f894db5` was 17,187; the streaming feature adds 624 LOC), which is 101 LOC above the
17,710 W0 baseline (-0.57% saved) and 2,757 LOC above the 15,054 target. Including the
593-LOC audit scanner the tree is 18,404 LOC in 73 files (-694 LOC, -3.92% saved vs W0;
3,350 LOC above target). Metrics are recorded in `docs/stats/ponytail_metrics.json`.

## Security hardening follow-up (2027-01-01)

Branch `improve/security-hardening` based on `694f6cd` (Responses-stream tip);
implementation and regression tests in commit `7d452e4`, docs/metrics in the
following commit. Changes: load-time validation of `embed.tier_of_tok` /
`embed.row_of_tok` against tier row limits plus defensive decode bounds;
strict finite/integral/range-checked manifest numeric parsing; context-derived
prompt-size budget before Jinja/tokenization, capped concurrent validation
(`min(max_request_threads, 4)`), and prompt raw-body release; queued client
disconnect detection (safe `100 Continue` FIN probe) and half-close-tolerant
active monitor with terminal SSE cancellation event; and hardened
`scripts/download_weights.sh` (`umask 077`, same-directory `mktemp`, cleanup
trap, symlink/non-regular refusal, checksum before atomic rename). No model
math, weights or parity behavior changed.

Offline verification on this environment (Linux/aarch64, external Release
build with local Vulkan headers include path; built `libneutrino_ffi.so` copied
to gitignored `build/`; no GPU or slow real-generation tests run):

- `scripts/validate_shaders.sh`: PASS.
- `build/test_kernels`: PASS (all synthetic kernels).
- `tests/test_frontend.py`: PASS, including new fake-engine checks for
  early prompt-budget rejection before tokenization, validation concurrency
  bound, bounded RSS under concurrent oversized requests, queued-disconnect
  slot release, active/queued half-close handling, and terminal cancellation
  SSE events on chat/completions and `/v1/responses`.
- `tests/test_fuzz.py`: PASS, including embedding table tier/row mutations,
  valid boundary tables accepted, and manifest fixtures (`1e999`, `NaN`,
  `-NaN`, fractional, range-overflow) failing cleanly.
- `tests/test_security.py`: PASS, including download-script symlink/
  non-regular refusal, mode-0600 temp cleanup, checksum-mismatch cleanup and
  checksum-before-rename success path.
- `tests/test_harness.py --json build/test-report.json`: 6 passed, 0 failed,
  3 skipped (276 adversarial Python checks, 114 HTTP fake-server checks,
  8 portability checks; unchanged).
- `scripts/deep_test.sh`: **391 passed, 0 failed** (unchanged; new coverage
  lives in frontend/fuzz/security suites).
- `NEUTRINO_SKIP_SLOW=1 tests/test_server.py`: 16 tests OK, 2 skipped
  (FirstServerTests used a generated sparse fake-weights file at the default
  path because the real 4.84 GB checkpoint is absent in this offline
  environment).
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture
  findings)`; `python3 tools/bullshit_scan.py . --check`: exits 0 with
  `findings=0 suppressed=24`.

Current product-source LOC at code commit `7d452e4`: 18,696 LOC in 72 files
(the Responses-stream tree `42e85a5` was 17,811; security hardening adds 885
LOC, mostly explicit tests), which is 986 LOC above the 17,710 W0 baseline
(-5.57% saved) and 3,642 LOC above the 15,054 target. Including the 593-LOC
audit scanner the tree is 19,289 LOC in 73 files (-1,579 LOC, -8.92% saved vs
W0; 4,235 LOC above target). Metrics are recorded in
`docs/stats/ponytail_metrics.json`.

## UX / DX follow-up (2027-01-01)

Branch `improve/ux` on base `origin/master` `ad356c9`; implementation and
regression tests in commit `0e352fb`, docs/metrics in the following commit.
Changes: expected Python CLI startup errors (missing weights/lib, invalid
weights file, API/value errors) print concise `neutrino: error: ...` messages
and exit 1 without tracebacks (tracebacks remain behind `NEUTRINO_DEBUG=1`;
config errors still exit 2); `inspect_weights.py` reports malformed containers
with `ERROR: ...` and exit 2; `--help` computes runtime weights/lib defaults
from `NEUTRINO_WEIGHTS`/`NEUTRINO_LIB`/`NEUTRINO_ROOT`, works without weights
or the library, and lists all config keys/env vars; native `neutrino_cpu` has
`--help`/`--version`, strict numeric/flag validation and required `--tokens`
or `--bench` checks before weight loading, and resolves weights via
`NEUTRINO_WEIGHTS`, `NEUTRINO_ROOT`, then the cwd-relative backward-compatible
default; `chat`/`bench` gained `--system`, seed reporting to stderr and
`--json` (with `bench --json` metrics), and `bench`/`chat` share message
construction with consistent identity handling. Identity normalization rules
and override behavior are documented in `docs/api.md`; stale CHANGELOG claims
for missing Mermaid/TL;DR/in-page-nav content were corrected. No model output,
parity, weights or default generation behavior changed.

Offline verification on this environment (Linux/aarch64, external Release
build in a separate build directory with the local Vulkan headers include
path; built `libneutrino_ffi.so` and test binaries copied to gitignored
`build/`; a sparse fake-weights file copied to gitignored `models/` for the
fast server suite; no GPU or slow real-generation tests run):

- `scripts/validate_shaders.sh`: PASS (all shaders compiled and `spirv-val` clean).
- `build/test_kernels`: PASS (all synthetic kernels).
- `tests/test_frontend.py`, `tests/test_fuzz.py`, `tests/test_security.py`: PASS.
- `tests/test_harness.py --json build/test-report.json`: 6 passed, 0 failed,
  3 skipped (307 adversarial Python checks, 114 HTTP fake-server checks,
  8 portability checks; new CLI/help/native-CLI/seed/system checks included).
- `scripts/deep_test.sh`: **391 passed, 0 failed** (openai validation 204, HTTP
  hardening 116, prompt cache 28, weights loader 37, shader/source sanity 6;
  unchanged count, all passed).
- `NEUTRINO_SKIP_SLOW=1 tests/test_server.py`: 16 tests OK, 2 skipped.
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture
  findings)`; `python3 tools/bullshit_scan.py . --check`: exits 0 with
  `findings=0 suppressed=24`.

Current product-source LOC at code commit `0e352fb`: 19,099 LOC in 72 files
(the previous `ad356c9` tree was 18,696; this UX follow-up adds 403 LOC,
mostly explicit tests), which is 1,389 LOC above the 17,710 W0 baseline
(-7.84% saved) and 4,045 LOC above the 15,054 target. README is 219 lines;
all Markdown is 3,163 lines. Including the 593-LOC audit scanner the tree is
19,692 LOC in 73 files (-1,982 LOC, -11.19% saved vs W0; 4,638 LOC above
target). Metrics are recorded in `docs/stats/ponytail_metrics.json`.
