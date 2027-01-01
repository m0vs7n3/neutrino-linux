#!/usr/bin/env python3
"""Inspect and validate an FV51MAC1 weights container (neutrino-2-mac.weights)."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_MAGIC = b"FV51MAC1"
EXPECTED_SIZE = 4_841_920_896
EXPECTED_SHA256 = "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2"

DTYPE_BYTES = {
    "f32": 4,
    "float32": 4,
    "f16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "u32": 4,
    "uint32": 4,
    "i32": 4,
    "int32": 4,
    "u16": 2,
    "uint16": 2,
    "i16": 2,
    "int16": 2,
    "u8": 1,
    "uint8": 1,
    "i8": 1,
    "int8": 1,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def parse_header(path: Path) -> tuple[dict, int, int]:
    file_size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(16)
        if len(head) < 16:
            raise ValueError(f"File too small: {len(head)} bytes")
        magic = head[:8]
        if magic != EXPECTED_MAGIC:
            raise ValueError(f"Bad magic: {magic!r} (expected {EXPECTED_MAGIC!r})")
        header_len = struct.unpack("<Q", head[8:16])[0]
        if 16 + header_len > file_size:
            raise ValueError(f"Header length {header_len} exceeds file size {file_size}")
        raw_json = f.read(header_len)
    manifest = json.loads(raw_json.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be a JSON object")
    return manifest, header_len, file_size


def find_tensors(manifest: dict) -> list[tuple[str, dict]]:
    """Support manifest['entries'] (FV51MAC1) as well as 'tensors'."""
    t = manifest.get("entries")
    if t is None:
        t = manifest.get("tensors")
    if isinstance(t, dict):
        return [(k, v) for k, v in t.items()]
    if isinstance(t, list):
        out = []
        for entry in t:
            name = entry.get("name", f"<unnamed_{len(out)}>")
            out.append((name, entry))
        return out
    raise ValueError(f"Could not find tensor directory in manifest keys: {list(manifest.keys())}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "weights",
        nargs="?",
        default=str(Path(__file__).resolve().parent.parent / "models" / "neutrino-2-mac.weights"),
        type=Path,
    )
    ap.add_argument("--verify-sha256", action="store_true")
    ap.add_argument("--dump-json", type=Path, help="Save header JSON manifest to path")
    ap.add_argument("--list-all", action="store_true", help="Print every tensor entry")
    args = ap.parse_args()

    path: Path = args.weights
    if not path.is_file():
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        return 2

    try:
        manifest, header_len, file_size = parse_header(path)
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"File:       {path}")
    print(f"Size:       {file_size:,} bytes (expected {EXPECTED_SIZE:,})")
    if file_size != EXPECTED_SIZE:
        print(f"WARNING: size mismatch ({file_size} != {EXPECTED_SIZE})")

    if args.verify_sha256:
        digest = sha256_file(path)
        print(f"SHA-256:    {digest}")
        if digest != EXPECTED_SHA256:
            print(f"ERROR: SHA-256 mismatch! expected {EXPECTED_SHA256}", file=sys.stderr)
            return 1
        print("SHA-256:    OK")

    print(f"Magic:      {EXPECTED_MAGIC.decode()}")
    print(f"Header len: {header_len:,} bytes")
    print(f"Top keys:   {sorted(manifest.keys())}")

    if args.dump_json:
        try:
            args.dump_json.write_text(json.dumps(manifest, indent=2) + "\n")
        except OSError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        print(f"Wrote JSON: {args.dump_json}")

    # Print non-tensor metadata summary
    meta = {k: v for k, v in manifest.items() if k != "tensors"}
    print("\n=== Manifest Metadata ===")
    for k, v in sorted(meta.items()):
        s = json.dumps(v)
        if len(s) > 220:
            s = s[:217] + "..."
        print(f"  {k}: {s}")

    # Data base offset heuristic: check if manifest provides one, else aligned 16+header_len
    data_base = manifest.get("data_offset")
    if data_base is None:
        raw_end = 16 + header_len
        data_base = raw_end
        print(f"\nNote: no explicit 'data_offset' key; raw_end = {raw_end}")
    else:
        print(f"\nExplicit data_offset: {data_base} (16+header_len={16+header_len})")

    try:
        tensors = find_tensors(manifest)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"\n=== Tensor Directory ({len(tensors)} entries) ===")

    dtypes = Counter()
    groups = defaultdict(list)
    spans: list[tuple[int, int, str]] = []
    errors = []

    for name, info in tensors:
        dtype = info.get("dtype", info.get("type", "<missing>"))
        shape = info.get("shape", info.get("dims", []))
        offset = info.get("offset", info.get("data_offset"))
        nbytes = info.get("nbytes", info.get("bytes", info.get("size")))
        if offset is None or nbytes is None:
            errors.append(f"{name}: missing offset/nbytes (keys={list(info.keys())})")
            continue

        # Detect absolute vs relative offset cleanly after inspecting all
        dtypes[dtype] += 1
        prefix = name.split(".")[0]
        if prefix.startswith("L") and len(prefix) == 3 and prefix[1:].isdigit():
            grp = f"L**." + ".".join(name.split(".")[1:])
        elif name.startswith("side.layers."):
            parts = name.split(".")
            grp = "side.layers.*." + ".".join(parts[3:])
        else:
            grp = name
        groups[grp].append((name, dtype, shape, offset, nbytes))
        spans.append((offset, offset + nbytes, name))

        if args.list_all:
            print(f"  {name:64s}  {str(dtype):8s}  shape={str(shape):20s}  off={offset:12d}  len={nbytes:12d}")

    if not spans:
        print("ERROR: no valid tensor spans found!", file=sys.stderr)
        return 1

    spans.sort()
    min_off = spans[0][0]
    max_end = spans[-1][1]
    print(f"Offset range: [{min_off:,}, {max_end:,}]")
    # Infer whether offsets are relative to data_base or absolute
    if max_end <= file_size and min_off >= 16 + header_len:
        base_used = 0
        print("Offset mode:  ABSOLUTE file offsets")
    elif max_end + data_base <= file_size:
        base_used = data_base
        print(f"Offset mode:  RELATIVE to {data_base} (end={max_end + data_base:,}, file={file_size:,})")
    else:
        base_used = 0
        errors.append(f"max_end {max_end} exceeds file_size {file_size}")

    overlaps = 0
    gaps = 0
    total_gap_bytes = 0
    for (s0, e0, n0), (s1, e1, n1) in zip(spans, spans[1:]):
        if s1 < e0:
            overlaps += 1
            errors.append(f"OVERLAP: {n0} [{s0},{e0}) and {n1} [{s1},{e1})")
        elif s1 > e0:
            gaps += 1
            total_gap_bytes += s1 - e0

    align_counts = Counter()
    for s0, e0, n0 in spans:
        abs_s = base_used + s0
        for a in (4096, 256, 64, 16, 4, 1):
            if abs_s % a == 0:
                align_counts[a] += 1
                break
        if base_used + e0 > file_size:
            errors.append(f"OOB: {n0} end={base_used+e0} > {file_size}")

    print(f"Total bytes:  {sum(e - s for s, e, _ in spans):,}")
    print(f"Overlaps:     {overlaps}")
    print(f"Gaps:         {gaps} ({total_gap_bytes:,} padding bytes)")
    print(f"Alignments:   {dict(sorted(align_counts.items()))}")
    print(f"Trailing:     {file_size - (base_used + max_end):,} bytes")
    print(f"Dtypes:       {dict(dtypes.most_common())}")

    print("\n=== Grouped Tensor Summary ===")
    for grp in sorted(groups.keys()):
        items = groups[grp]
        dt_set = sorted({x[1] for x in items})
        sh_set = sorted({tuple(x[2]) for x in items})
        sz_sum = sum(x[4] for x in items)
        sh_str = str([list(s) for s in sh_set[:3]]) + ("..." if len(sh_set) > 3 else "")
        print(f"  {grp:56s} x{len(items):<3d}  {','.join(dt_set):10s}  total={sz_sum/1e6:8.2f} MB  shapes={sh_str}")

    if errors:
        print(f"\nERRORS ({len(errors)}):", file=sys.stderr)
        for e in errors[:20]:
            print(f"  {e}", file=sys.stderr)
        return 1

    print("\nVALIDATION PASSED: 100% of tensors parsed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
