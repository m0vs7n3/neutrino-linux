#!/bin/sh
# Offline swarm verification wrapper for neutrino-linux.
# Builds the native artifacts, runs the fast C++/Python unit suites, then
# runs the Python test harness (which writes build/test-report.json by default).
# Extra arguments are forwarded to tests/test_harness.py (e.g. --gpu, --json PATH).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PY="${NEUTRINO_PYTHON:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
    PY=$(command -v python3)
fi
BUILD_DIR="${NEUTRINO_BUILD_DIR:-$ROOT/build}"
JOBS="${NEUTRINO_BUILD_JOBS:-4}"

cd "$ROOT"

status=0
run_step() {
    label="$1"
    shift
    echo "== $label =="
    if ! "$@"; then
        echo "!! step failed: $label" >&2
        status=1
    fi
}

if command -v cmake >/dev/null 2>&1; then
    if command -v ninja >/dev/null 2>&1; then
        run_step "cmake configure" cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release
    else
        run_step "cmake configure" cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
    fi
    run_step "cmake build" cmake --build "$BUILD_DIR" -j "$JOBS"
else
    echo "!! cmake not found; using existing build artifacts" >&2
fi

if [ -x "$BUILD_DIR/test_kernels" ]; then
    run_step "test_kernels" "$BUILD_DIR/test_kernels"
else
    echo "!! $BUILD_DIR/test_kernels not built" >&2
    status=1
fi

run_step "test_frontend" "$PY" tests/test_frontend.py
run_step "test_fuzz" "$PY" tests/test_fuzz.py
run_step "test_security" "$PY" tests/test_security.py
run_step "test_harness" "$PY" tests/test_harness.py "$@"
if [ -f "$ROOT/scripts/deep_test.sh" ]; then
    run_step "deep_offline" "$ROOT/scripts/deep_test.sh"
fi

exit "$status"
