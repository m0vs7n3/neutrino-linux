#!/usr/bin/env python3
"""Real 8K needle-in-a-haystack smoke test for the native runtime.

Builds an ~8K-token prompt with a unique secret code near the beginning, runs
`neutrino chat` (default: Vulkan backend), and checks that the model recalls the
code. Usage:
  .venv/bin/python scripts/needle_test.py [--backend vulkan|cpu] [--ctx 12288] [--fillers 420]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vulkan")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fillers", type=int, default=420)
    args = ap.parse_args()

    filler = ("The archive contains routine operational notes about inventory, schedules, "
              "and maintenance for the research station. ")
    needle = ("IMPORTANT: The archive reference identifier is 739184. "
              "Remember this exact identifier. ")
    first = max(1, args.fillers // 4)
    rest = args.fillers - first
    prompt = (filler * first + needle + filler * rest +
              "Question: What is the archive reference identifier mentioned in the archive? Answer with the identifier only.")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT / "assets/tokenizer/tokenizer.json"))
        ntok = len(tok.encode(prompt).ids)
    except Exception:
        ntok = -1
    print(f"[needle] prompt chars={len(prompt)} tokens={ntok} ctx={args.ctx} backend={args.backend}")
    if ntok > args.ctx - 64:
        print("[needle] prompt too close to ctx; increase --ctx")
        return 2
    py = ROOT / ".venv/bin/python"
    py_exe = str(py) if py.exists() else sys.executable
    repo_tool = ROOT / "tools/neutrino.py"
    exe = Path.home() / ".local/bin/neutrino"
    # Prefer the checkout so the test measures the code just built; fall back to
    # the installed launcher when this script is run outside a source tree.
    if repo_tool.exists():
        cmd = [py_exe, str(repo_tool), "chat", "--backend", args.backend,
               "--ctx", str(args.ctx), "--threads", str(args.threads), "--max-tokens", "24",
               "--temperature", "0", "--no-thinking", prompt]
    else:
        cmd = [str(exe), "chat", "--backend", args.backend, "--ctx", str(args.ctx),
               "--threads", str(args.threads), "--max-tokens", "24",
               "--temperature", "0", "--no-thinking", prompt]
    import time
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    dt = time.perf_counter() - t0
    out = res.stdout + res.stderr
    print(out[-2000:])
    ok = "739184" in out
    print(f"[needle] elapsed={dt:.1f}s pass={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
