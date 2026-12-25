#!/bin/sh
# Compile every GLSL compute shader and validate the SPIR-V with spirv-val.
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
TMP="${TMPDIR:-/tmp}/neutrino-shader-check.$$.spv"
trap 'rm -f "$TMP"' EXIT
for f in "$ROOT"/src/shaders/*.comp; do
  base=$(basename "$f")
  if [ "$base" = "matvec_hyb32.comp" ]; then
    for R in 4 5 6 7 8; do
      glslc --target-env=vulkan1.3 -O -DHYB_R=$R "$f" -o "$TMP"
      spirv-val --target-env vulkan1.3 "$TMP"
    done
  else
    glslc --target-env=vulkan1.3 -O "$f" -o "$TMP"
    spirv-val --target-env vulkan1.3 "$TMP"
  fi
done
echo "all shaders compiled and passed spirv-val"
