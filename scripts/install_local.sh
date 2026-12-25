#!/bin/sh
# Build neutrino-linux and install a user-local launcher and shared library.
# Overrides: PREFIX=~/.local JOBS=6 NEUTRINO_PYTHON=/path/to/python
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
PREFIX="${PREFIX:-${HOME}/.local}"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
LIBDIR="${PREFIX}/lib/neutrino-linux"
BINDIR="${PREFIX}/bin"

PYTHON="${NEUTRINO_PYTHON:-${ROOT}/.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python3)"
fi

if ! "$PYTHON" -c "import tokenizers, jinja2, numpy" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON lacks required Python packages (tokenizers, jinja2, numpy)." >&2
  echo "Create a venv first:" >&2
  echo "  python3 -m venv $ROOT/.venv" >&2
  echo "  $ROOT/.venv/bin/pip install 'tokenizers>=0.20,<1.0' jinja2 numpy" >&2
  echo "or set NEUTRINO_PYTHON to a Python interpreter that has them." >&2
  exit 1
fi

cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/build" -j "$JOBS"

mkdir -p "$LIBDIR" "$BINDIR"
# install replaces the file; cp would write into the library of a running server and crash it
install -m755 "$ROOT/build/libneutrino_ffi.so" "$LIBDIR/libneutrino_ffi.so"
# Install a self-contained copy of the frontend and tokenizer assets so the
# launcher keeps working if the source checkout is moved (weights stay wherever
# the user keeps them; override with --weights or NEUTRINO_WEIGHTS).
APPDIR="$LIBDIR/app"
mkdir -p "$APPDIR/tools" "$APPDIR/assets" "$APPDIR/third_party"
cp -f "$ROOT/tools/neutrino.py" "$APPDIR/tools/neutrino.py"
rm -rf "$APPDIR/assets/tokenizer"
cp -R "$ROOT/assets/tokenizer" "$APPDIR/assets/tokenizer"
# Keep the model-material licenses/attribution with the installed tokenizer assets.
for f in LICENSE NOTICE MODEL_LICENSE.md; do
  [ -f "$ROOT/$f" ] && cp -f "$ROOT/$f" "$APPDIR/$f"
done
[ -f "$ROOT/third_party/Apache-2.0.txt" ] && cp -f "$ROOT/third_party/Apache-2.0.txt" "$APPDIR/third_party/Apache-2.0.txt"
cat > "$BINDIR/neutrino" <<LAUNCHER
#!/bin/sh
export NEUTRINO_LIB="\${NEUTRINO_LIB:-$LIBDIR/libneutrino_ffi.so}"
export NEUTRINO_ROOT="\${NEUTRINO_ROOT:-$APPDIR}"
export NEUTRINO_WEIGHTS="\${NEUTRINO_WEIGHTS:-$ROOT/models/neutrino-2-mac.weights}"
exec "$PYTHON" "$APPDIR/tools/neutrino.py" "\$@"
LAUNCHER
chmod +x "$BINDIR/neutrino"
echo "installed: $BINDIR/neutrino -> $LIBDIR/libneutrino_ffi.so"
echo "app:       $APPDIR"
echo "python:    $PYTHON"
echo "weights:   $ROOT/models/neutrino-2-mac.weights (default; override --weights/NEUTRINO_WEIGHTS)"
