#!/bin/sh
# Offline deep QA suite (fake engines, no real weights, no GPU).
# Usage: scripts/deep_test.sh          (add -v to list every passing check)
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [ ! -x "$PY" ]; then PY="$(command -v python3)"; fi
export PYTHONDONTWRITEBYTECODE=1
export NEUTRINO_LIB="${NEUTRINO_LIB:-$ROOT/build/libneutrino_ffi.so}"
exec "$PY" "$ROOT/tests/test_deep.py" "$@"
