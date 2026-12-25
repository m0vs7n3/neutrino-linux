#!/bin/sh
# Runs the offline verification suite. By default skips real-weight GPU tests
# if Vulkan is unavailable/wedged; pass RUN_VULKAN=1 on a healthy Aurora GPU.
set -eu
ROOT="/home/johann/Projects/neutrino-linux"
PY="$ROOT/.venv/bin/python"
cd "$ROOT"

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j 6 >/dev/null

echo "== synthetic kernels =="
./build/test_kernels

echo "== frontend tests =="
"$PY" tests/test_frontend.py

echo "== server tests (fast) =="
NEUTRINO_SKIP_SLOW=1 "$PY" tests/test_server.py

echo "== weights validation =="
"$PY" tools/inspect_weights.py models/neutrino-2-mac.weights | tail -2

if [ "${RUN_VULKAN:-0}" = "1" ]; then
  echo "== kernel parity (real weights) =="
  ./build/test_vulkan models/neutrino-2-mac.weights
  echo "== full graph parity (compressed KV) =="
  ./build/test_graph models/neutrino-2-mac.weights
  echo "== graph benchmarks =="
  ./build/bench_graph 1024 0 10
  ./build/bench_graph 131072 0 1 131070
else
  echo "(skipping GPU tests; set RUN_VULKAN=1 on a healthy Aurora GPU)"
fi

echo "== slow real-generation server tests (CPU) =="
"$PY" tests/test_server.py

echo "All verification steps completed."
