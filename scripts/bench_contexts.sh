#!/bin/sh
# Position-stepped kernel benchmark across contexts with full KV allocation.
# Usage: ./scripts/bench_contexts.sh [contexts...]   (default: 2048 32768 65536 131072)
# Requires real weights at models/neutrino-2-mac.weights or NEUTRINO_WEIGHTS.
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
BIN="$ROOT/build/bench_graph"
if [ ! -x "$BIN" ]; then
  cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$ROOT/build" -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >/dev/null
fi
if [ "$#" -eq 0 ]; then set -- 2048 32768 65536 131072; fi
for ctx in "$@"; do
  echo "=== ctx $ctx ==="
  "$BIN" "$ctx" 0 1 $((ctx - 5))
done
