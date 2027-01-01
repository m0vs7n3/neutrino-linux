#!/usr/bin/env python3
"""Fuzz invalid/truncated weight containers; loader must fail cleanly without crashing."""
import ctypes
import json
import os
import struct
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB = os.environ.get("NEUTRINO_LIB", str(ROOT / "build" / "libneutrino_ffi.so"))
REAL = ROOT / "models" / "neutrino-2-mac.weights"
import fake_weights  # noqa: E402

VOCAB = fake_weights.VOCAB


def create(lib, path: str, max_seq: int = 64):
    err = ctypes.create_string_buffer(512)
    h = lib.n2_create_backend(path.encode(), max_seq, 1, 0, err, 512)
    if h:
        lib.n2_destroy(h)
        return None
    return err.value.decode()


def entry(obj, name):
    return next(e for e in obj["entries"] if e["name"] == name)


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

        # Embedding table content fuzzing: loader must validate every tier/row entry.
        table_cases = [
            ("tier_4", {"tier": {0: 4}}, "embed.tier_of_tok"),
            ("tier_255_last", {"tier": {VOCAB - 1: 255}}, "embed.tier_of_tok"),
            ("row_tier0_at_limit", {"tier": {1: 0}, "row": {1: 16384}}, "embed.row_of_tok"),
            ("row_tier1_at_limit", {"tier": {2: 1}, "row": {2: 32768}}, "embed.row_of_tok"),
            ("row_tier2_at_limit", {"tier": {3: 2}, "row": {3: 150848}}, "embed.row_of_tok"),
            ("row_tier3_at_limit", {"tier": {4: 3}, "row": {4: 58}}, "embed.row_of_tok"),
            ("row_tier0_max", {"tier": {5: 0}, "row": {5: 0xFFFFFFFF}}, "embed.row_of_tok"),
        ]
        for name, kw, needle in table_cases:
            p = td / f"{name}.weights"
            fake_weights.write(str(p), **kw)
            msg = create(lib, str(p))
            if msg is None or needle not in msg or "malformed weights" not in msg:
                print(f"[fuzz] {name}: FAIL ({msg})")
                return 1
            print(f"[fuzz] {name}: clean error: {msg[:110]}")
        # Boundary-valid tables must still load (no regression on valid weights).
        p = td / "tables_valid_boundaries.weights"
        fake_weights.write(str(p), tier={0: 0, 1: 1, 2: 2, 3: 3},
                           row={0: 16383, 1: 32767, 2: 150847, 3: 57})
        msg = create(lib, str(p), max_seq=16)
        if msg is not None:
            print(f"[fuzz] valid embedding boundaries: FAIL ({msg})")
            return 1
        print("[fuzz] valid embedding boundaries: accepted")

        # Manifest numeric conversion fuzzing: finite/integral/range checked before use.
        numeric_cases = [
            ("config_1e999", lambda o: o["config"]["text_config"].update(hidden_size="__BAD_NUM__"), b"1e999"),
            ("config_nan", lambda o: o["config"]["text_config"].update(hidden_size="__BAD_NUM__"), b"NaN"),
            ("config_neg_nan", lambda o: o["config"]["text_config"].update(hidden_size="__BAD_NUM__"), b"-NaN"),
            ("config_fractional", lambda o: o["config"]["text_config"].update(hidden_size="__BAD_NUM__"), b"1.5"),
            ("config_overflow_u32", lambda o: o["config"]["text_config"].update(hidden_size="__BAD_NUM__"), b"1e30"),
            ("config_negative", lambda o: o["config"]["text_config"].update(hidden_size="__BAD_NUM__"), b"-1"),
            ("eos_overflow", lambda o: o["config"].update(eos_token_id="__BAD_NUM__"), b"1e999"),
            ("float_1e300", lambda o: o["config"]["text_config"].update(qk_l2_clip_threshold="__BAD_NUM__"), b"1e300"),
            ("offset_1e999", lambda o: entry(o, "head.inv_perm").update(offset="__BAD_NUM__"), b"1e999"),
            ("offset_fractional", lambda o: entry(o, "head.inv_perm").update(offset="__BAD_NUM__"), b"1.5"),
            ("offset_overflow", lambda o: entry(o, "head.inv_perm").update(offset="__BAD_NUM__"), b"1e20"),
            ("offset_negative", lambda o: entry(o, "head.inv_perm").update(offset="__BAD_NUM__"), b"-1"),
            ("nbytes_fractional", lambda o: entry(o, "head.inv_perm").update(nbytes="__BAD_NUM__"), b"1.5"),
            ("nbytes_1e999", lambda o: entry(o, "head.inv_perm").update(nbytes="__BAD_NUM__"), b"1e999"),
            ("shape_fractional", lambda o: entry(o, "head.inv_perm").update(shape=["__BAD_NUM__"]), b"1.5"),
            ("shape_1e999", lambda o: entry(o, "head.inv_perm").update(shape=["__BAD_NUM__"]), b"1e999"),
            ("shape_overflow", lambda o: entry(o, "head.inv_perm").update(shape=["__BAD_NUM__"]), b"1e20"),
        ]
        for name, mutate, token in numeric_cases:
            tmp = td / "base.tmp"
            fake_weights.write(str(tmp))
            hlen = struct.unpack("<Q", tmp.read_bytes()[8:16])[0]
            obj = json.loads(tmp.read_bytes()[16:16 + hlen].decode())
            mutate(obj)
            raw = json.dumps(obj, separators=(",", ":")).encode()
            raw = raw.replace(b'"__BAD_NUM__"', token)
            if len(raw) > hlen:
                raise AssertionError("patched header too large")
            with tmp.open("r+b") as f:
                f.write(b"FV51MAC1" + struct.pack("<Q", hlen))
                f.write(raw + b" " * (hlen - len(raw)))
            msg = create(lib, str(tmp))
            tmp.unlink()
            if msg is None:
                print(f"[fuzz] numeric {name}: FAIL (accepted)")
                return 1
            print(f"[fuzz] numeric {name}: clean error: {msg[:100]}")
    print("FUZZ TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
