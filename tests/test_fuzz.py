#!/usr/bin/env python3
"""Fuzz invalid/truncated weight containers; loader must fail cleanly without crashing."""
import ctypes
import os
import struct
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB = os.environ.get("NEUTRINO_LIB", str(ROOT / "build" / "libneutrino_ffi.so"))
REAL = ROOT / "models" / "neutrino-2-mac.weights"


def create(lib, path: str):
    err = ctypes.create_string_buffer(512)
    h = lib.n2_create_backend(path.encode(), 64, 1, 0, err, 512)
    if h:
        lib.n2_destroy(h)
        return None
    return err.value.decode()


def main():
    lib = ctypes.CDLL(LIB)
    lib.n2_create_backend.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.n2_create_backend.restype = ctypes.c_void_p
    lib.n2_destroy.argtypes = [ctypes.c_void_p]
    cases = []
    with tempfile.TemporaryDirectory(prefix="neutrino-fuzz-") as td:
        td = Path(td)
        cases.append(("empty", b""))
        cases.append(("short_magic", b"FV51"))
        cases.append(("bad_magic", b"NOTMAGIC" + b"\0" * 64))
        cases.append(("bad_header_len", b"FV51MAC1" + struct.pack("<Q", 1 << 50)))
        # Truncated copies of the real header + no payload (when weights exist;
        # CI runs without the gitignored 4.8 GB checkpoint).
        if REAL.exists():
            with REAL.open("rb") as f:
                head = f.read(16)
                hlen = struct.unpack("<Q", head[8:16])[0]
                hdr = f.read(hlen)
            cases.append(("header_no_payload", head + hdr))
            cases.append(("header_truncated", head + hdr[: hlen // 2]))
            # Valid header but first tensor offset beyond EOF.
            try:
                import json
                obj = json.loads(hdr.decode())
                obj["entries"][0]["offset"] = 1 << 40
                bad = json.dumps(obj, separators=(",", ":")).encode()
                cases.append(("entry_oob", b"FV51MAC1" + struct.pack("<Q", len(bad)) + bad))
                obj2 = json.loads(hdr.decode())
                obj2["entries"] = {}
                bad2 = json.dumps(obj2, separators=(",", ":")).encode()
                cases.append(("missing_entries_list", b"FV51MAC1" + struct.pack("<Q", len(bad2)) + bad2))
            except Exception as e:
                print("json prep skipped:", e)
        else:
            print("[fuzz] real weights not present; skipping real-header cases")
        for i, (name, data) in enumerate(cases):
            p = td / f"case{i}.weights"
            p.write_bytes(data)
            msg = create(lib, str(p))
            if msg is None:
                print(f"[fuzz] {name}: FAIL (loader accepted invalid file)")
                return 1
            print(f"[fuzz] {name}: clean error: {msg[:90]}")
        # Non-existent path must also be clean.
        msg = create(lib, str(td / "does-not-exist.weights"))
        if msg is None:
            print("[fuzz] missing_file: FAIL")
            return 1
        print(f"[fuzz] missing_file: clean error: {msg[:90]}")
    print("FUZZ TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
