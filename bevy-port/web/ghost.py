#!/usr/bin/env python3
"""Ghost test report: web/ghost.py <prefix>   (files from surface-rc --ghost cam|light:<prefix>)
Relative L1 of luminance against the mean of 4 re-converged frames, per frame after the step; `floor` is one converged
frame against the mean of the others (static noise, "crawl"), `ghost` = err - floor. Pure Python (no numpy)."""
import struct, sys
from array import array

def load(path):
    with open(path, "rb") as f:
        w, h = struct.unpack("<II", f.read(8))
        raw = f.read()
    v = struct.unpack("<%de" % (len(raw) // 2), raw)
    # luminance, subsampled 2x2 for speed
    lum = array("f")
    for y in range(0, h, 2):
        base = y * w * 4
        for x in range(0, w, 2):
            i = base + x * 4
            lum.append(0.2126 * v[i] + 0.7152 * v[i + 1] + 0.0722 * v[i + 2])
    return lum

def rel(a, b):
    num = sum(abs(x - y) for x, y in zip(a, b)); den = sum(b) or 1.0
    return num / den

p = sys.argv[1]
conv = [load(f"{p}_conv_{i}.f16") for i in range(4)]
mean = lambda imgs: array("f", (sum(v) / len(v) for v in zip(*imgs)))
ref = mean(conv)
# noise floor: one converged frame against the mean of the other three (frame-to-frame noise of a static view)
floor = sum(rel(conv[i], mean(conv[:i] + conv[i + 1:])) for i in range(4)) / 4
print(f"{p}: noise floor (static frame vs converged mean) relL1 {floor:.4f}")
for k in ["pre", "1", "2", "4", "8", "16", "32"]:
    e = rel(load(f"{p}_{k}.f16"), ref)
    print(f"  k={k:>3}  relL1 {e:.4f}  ghost {max(e - floor, 0):.4f}")
