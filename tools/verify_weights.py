#!/usr/bin/env python3
"""Verify pinned Piano-SSM checkpoints against tools/expected_weights.sha256."""
import argparse, hashlib, os, sys

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

ap = argparse.ArgumentParser()
ap.add_argument("pretrained")
ap.add_argument("--expected", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected_weights.sha256"))
ap.add_argument("--write", help="write the measured manifest to this path")
a = ap.parse_args()

expected = {}
with open(a.expected, encoding="utf-8") as manifest:
    for line in manifest:
        line = line.strip()
        if line and not line.startswith("#"):
            h, n = line.split()
            expected[n] = h

files = sorted(f for f in os.listdir(a.pretrained) if not f.startswith("."))
bad = []
rows = []
for f in files:
    p = os.path.join(a.pretrained, f)
    if not os.path.isfile(p):
        print(f"UNEXPECTED non-file entry: {f}")
        bad.append(f)
        continue
    size = os.path.getsize(p)
    with open(p, "rb") as fh:
        head = fh.read(64)
    digest = sha256(p)
    kind = "lfs-pointer" if head.startswith(b"version https://git-lfs") else ("pytorch-zip" if head[:2] == b"PK" else "unknown")
    rows.append((digest, f, size, kind))
    status = "ok"
    if kind != "pytorch-zip":
        status = f"NOT A WEIGHT FILE ({kind})"; bad.append(f)
    elif f not in expected:
        status = "UNLISTED (new upstream file)"; bad.append(f)
    elif expected[f] != digest:
        status = "SHA-256 MISMATCH"; bad.append(f)
    print(f"{status:10s} {size:9d} B  {digest}  {f}")
for n in expected:
    if n not in files:
        print(f"MISSING    {n}"); bad.append(n)
print(f"{len(files)} files checked, {len(bad)} problems")
if a.write:
    with open(a.write, "w", encoding="utf-8") as fh:
        for d, n, s, k in rows:
            fh.write(f"{d}  {n}  {s} bytes  {k}\n")
sys.exit(1 if bad else 0)
