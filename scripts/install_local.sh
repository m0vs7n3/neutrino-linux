#!/bin/sh
# Build neutrino-linux and install the user-local launcher/lib.
set -eu
ROOT="/home/johann/Projects/neutrino-linux"
PREFIX="${HOME}/.local"
LIBDIR="${PREFIX}/lib/neutrino-linux"
BINDIR="${PREFIX}/bin"

cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/build" -j 6

mkdir -p "$LIBDIR" "$BINDIR"
cp -f "$ROOT/build/libneutrino_ffi.so" "$LIBDIR/libneutrino_ffi.so"
cat > "$BINDIR/neutrino" <<EOF
#!/bin/sh
export NEUTRINO_LIB="\${NEUTRINO_LIB:-$LIBDIR/libneutrino_ffi.so}"
exec "$ROOT/.venv/bin/python" "$ROOT/tools/neutrino.py" "\$@"
EOF
chmod +x "$BINDIR/neutrino"
echo "installed: $BINDIR/neutrino -> $LIBDIR/libneutrino_ffi.so"
