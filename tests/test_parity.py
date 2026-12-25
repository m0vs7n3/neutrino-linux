#!/usr/bin/env python3
"""CPU vs Vulkan Aurora parity gate on the real neutrino-2-mac.weights."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
FIXTURES = [
    # user message wrapper + "What is 2+2?" content tokens (arbitrary but valid)
    ("prompt_2plus2", "200000,200004,1775,149884,220,17,10,17,30", 4),
    # embedding tier edge tokens: 0 (tier0), 94 (tier1), 95 (tier2), 200000.. (tier3)
    ("embedding_tiers", "200000,200004,0,94,95,199998,200000,1,2,200010", 3),
]


def run(backend: str, tokens: str, steps: int, out: str, threads: int):
    env = os.environ.copy()
    cmd = [PY, str(ROOT / "tests" / "parity_runner.py"), "--backend", backend,
           "--ctx", "256", "--threads", str(threads), "--tokens", tokens,
           "--steps", str(steps), "--out", out]
    subprocess.run(cmd, check=True, env=env)


def main():
    threads_cpu = int(os.environ.get("PARITY_CPU_THREADS", "4"))
    with tempfile.TemporaryDirectory(prefix="neutrino-parity-") as td:
        failed = False
        for name, tokens, steps in FIXTURES:
            cpath = str(Path(td) / f"{name}_cpu.npz")
            vpath = str(Path(td) / f"{name}_vulkan.npz")
            run("cpu", tokens, steps, cpath, threads_cpu)
            run("vulkan", tokens, steps, vpath, 2)
            c = np.load(cpath)
            v = np.load(vpath)
            cl, vl = c["logits"], v["logits"]
            ct, vt = c["tokens"], v["tokens"]
            finite = bool(np.isfinite(cl).all() and np.isfinite(vl).all())
            maxdiff = float(np.max(np.abs(cl - vl)))
            # cosine on the post-prompt logits (step 0) and all steps flattened
            def cos(a, b):
                a = a.astype(np.float64); b = b.astype(np.float64)
                return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
            c0, c1 = cos(cl[0], vl[0]), cos(cl, vl)
            same = bool(np.array_equal(ct, vt))
            # Vulkan runs the full GPU graph with compressed K4/V2 global KV;
            # CPU is the fp32/fp16-KV reference. Require identical greedy tokens
            # and cosine similarity > 0.99 (compressed KV is approximate).
            ok = finite and same and c1 > 0.99
            print(f"[parity] {name}: tokens_equal={same} maxdiff={maxdiff:.3e} "
                  f"cos_step0={c0:.8f} cos_all={c1:.8f} finite={finite} "
                  f"tokens={ct.tolist()} -> {'PASS' if ok else 'FAIL'}")
            if not ok:
                failed = True
        if failed:
            print("PARITY GATE FAILED")
            return 1
    print("PARITY GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
