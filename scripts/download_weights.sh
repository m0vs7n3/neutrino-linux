#!/bin/sh
# Download the real Neutrino-2 macOS/Aurora checkpoint into models/ and verify
# its SHA-256. The weights are NOT covered by this repo's MIT license; by
# downloading you agree to the model license (Fermion Community License 1.1).
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
DEST="${1:-$ROOT/models/neutrino-2-mac.weights}"
URL="${NEUTRINO_WEIGHTS_URL:-https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-mac.weights}"
SHA="08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2"

check() {
  echo "verifying sha256..."
  if command -v sha256sum >/dev/null 2>&1; then
    got="$(sha256sum "$1" | awk '{print $1}')"
  else
    got="$(shasum -a 256 "$1" | awk '{print $1}')"
  fi
  [ "$got" = "$SHA" ] && return 0
  echo "ERROR: sha256 mismatch: $1" >&2
  echo "  expected $SHA" >&2
  echo "  got      $got" >&2
  return 1
}

if [ -f "$DEST" ]; then
  echo "weights already exist: $DEST"
  check "$DEST" || { echo "Remove that file and run this script again." >&2; exit 1; }
else
  mkdir -p "$(dirname -- "$DEST")"
  tmp="${DEST}.part"
  echo "downloading $URL"
  echo "  -> $DEST (~4.84 GB, resumable with -C - if interrupted)"
  curl -fL --retry 3 -C - -o "$tmp" "$URL"
  # The final name appears only after the checksum is right.
  check "$tmp" || { rm -f "$tmp"; exit 1; }
  mv "$tmp" "$DEST"
fi
echo "OK: $DEST"
echo "Next: ./scripts/install_local.sh && ~/.local/bin/neutrino bench --backend vulkan 'What is 2+2?'"
