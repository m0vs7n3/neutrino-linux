#!/usr/bin/env python3
"""Runs a fixed token fixture on one backend and dumps per-step logits."""
import argparse
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VOCAB = 200058


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cpu", "vulkan"], required=True)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lib_path = os.environ.get("NEUTRINO_LIB", str(ROOT / "build" / "libneutrino_ffi.so"))
    lib = ctypes.CDLL(lib_path)
    lib.n2_create_backend.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
                                      ctypes.c_char_p, ctypes.c_size_t]
    lib.n2_create_backend.restype = ctypes.c_void_p
    lib.n2_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
    lib.n2_step.restype = ctypes.c_int
    lib.n2_last_error.argtypes = [ctypes.c_void_p]
    lib.n2_last_error.restype = ctypes.c_char_p
    lib.n2_destroy.argtypes = [ctypes.c_void_p]

    weights = os.environ.get("NEUTRINO_WEIGHTS", str(ROOT / "models" / "neutrino-2-mac.weights"))
    err = ctypes.create_string_buffer(512)
    mode = 0 if args.backend == "cpu" else 1
    h = lib.n2_create_backend(weights.encode(), args.ctx, args.threads, mode, err, 512)
    if not h:
        raise SystemExit(f"engine create failed: {err.value.decode()}")
    try:
        tokens = [int(x) for x in args.tokens.split(",")]
        logits = np.zeros(VOCAB, dtype=np.float32)
        ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        steps_logits = []
        generated = []
        for i, tok in enumerate(tokens):
            want = i == len(tokens) - 1
            r = lib.n2_step(h, tok, ptr if want else None)
            if r != 0:
                raise SystemExit(f"step failed: {lib.n2_last_error(h).decode()}")
        steps_logits.append(logits.copy())
        for _ in range(args.steps):
            nxt = int(np.argmax(logits))
            generated.append(nxt)
            r = lib.n2_step(h, nxt, ptr)
            if r != 0:
                raise SystemExit(f"decode step failed: {lib.n2_last_error(h).decode()}")
            steps_logits.append(logits.copy())
        np.savez(args.out, logits=np.stack(steps_logits), tokens=np.array(generated, dtype=np.int64))
    finally:
        lib.n2_destroy(h)


if __name__ == "__main__":
    main()
