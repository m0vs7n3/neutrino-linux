#!/bin/sh
# Offline + optional real-weight verification suite.
# Default runs fast CPU-only tests (no model weights needed for kernel/frontend/fuzz/harness).
# Env flags:
#   RUN_VULKAN=1  real-weight GPU parity + graph benchmarks (healthy Aurora GPU, one model process)
#   RUN_FULL=1    slow real-generation server tests (loads model on CPU)
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
PY="${ROOT}/.venv/bin/python"
if [ ! -x "$PY" ]; then PY="$(command -v python3)"; fi
WEIGHTS="${NEUTRINO_WEIGHTS:-$ROOT/models/neutrino-2-mac.weights}"

cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/build" -j "$JOBS" >/dev/null

echo "== synthetic kernels =="
"$ROOT/build/test_kernels"

echo "== frontend tests =="
"$PY" tests/test_frontend.py

echo "== fuzz/error-handling tests =="
"$PY" tests/test_fuzz.py

echo "== security hardening tests =="
"$PY" tests/test_security.py

if [ -f tests/test_harness.py ]; then
  echo "== test harness (fast, fake-engine) =="
  "$PY" tests/test_harness.py --json build/test-report.json
fi

if [ -f scripts/deep_test.sh ]; then
  echo "== deep offline regression suite =="
  ./scripts/deep_test.sh
fi

echo "== fast server tests =="
NEUTRINO_SKIP_SLOW=1 "$PY" tests/test_server.py

if [ -f "$WEIGHTS" ]; then
  echo "== weights validation =="
  "$PY" tools/inspect_weights.py "$WEIGHTS" | tail -2
else
  echo "(weights not found at $WEIGHTS; skipping inspect_weights)"
fi

if [ "${RUN_VULKAN:-0}" = "1" ]; then
  if [ ! -f "$WEIGHTS" ]; then echo "RUN_VULKAN=1 requires $WEIGHTS" >&2; exit 2; fi
  echo "== kernel parity (real weights) =="
  "$ROOT/build/test_vulkan" "$WEIGHTS"
  echo "== full graph parity (compressed KV tolerance) =="
  "$ROOT/build/test_graph" "$WEIGHTS"
  echo "== graph benchmarks =="
  "$ROOT/build/bench_graph" 2048 0 10 0
  "$ROOT/build/bench_graph" 131072 0 1 131067
else
  echo "(skipping GPU real-weight tests; set RUN_VULKAN=1 on a healthy Aurora GPU)"
fi

if [ "${RUN_FULL:-0}" = "1" ]; then
  echo "== full server tests (real CPU generation) =="
  "$PY" tests/test_server.py
else
  echo "(skipping slow real-generation server tests; set RUN_FULL=1 to run)"
fi

echo "All verification steps completed."
