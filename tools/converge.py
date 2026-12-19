#!/usr/bin/env python3
"""Step response: tools/converge.py <prefix>...   (files from surface-rc --ghost <mode>:<prefix>, see viewer.rs ghost_test)

Error is the relative L1 of luminance against the mean of the 4 re-converged frames. floor = one converged frame
against the mean of the others (frame-to-frame noise of a static view). Per frame k after the step (1, 2, 4, 8, 16, 32)
it prints the error above the floor, and the fraction of the step reached: 1 - (err_k - floor) / (err_pre - floor).
"90% at" is the first captured k at which that fraction reaches 0.9 (convergence target: within 4 frames)."""
import struct, sys
from array import array

KS = (1, 2, 4, 8, 16, 32)


def load(path):
    with open(path, "rb") as f:
        w, h = struct.unpack("<II", f.read(8))
        raw = f.read()
    v = struct.unpack("<%de" % (len(raw) // 2), raw)
    # luminance, every other pixel of every row (rows are interleaved enough for a step response)
    return array("f", (0.2126 * v[i] + 0.7152 * v[i + 1] + 0.0722 * v[i + 2] for i in range(0, len(v), 4 * 2)))


def rel(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / (sum(b) or 1.0)


def mean(imgs):
    return array("f", (sum(x) / len(x) for x in zip(*imgs)))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        conv = [load(f"{p}_conv_{i}.f16") for i in range(4)]
        ref = mean(conv)
        floor = sum(rel(conv[i], mean(conv[:i] + conv[i + 1:])) for i in range(4)) / 4
        above = lambda e: max(e - floor, 0.0)
        step = above(rel(load(f"{p}_pre.f16"), ref)) or 1e-9
        err = {k: above(rel(load(f"{p}_{k}.f16"), ref)) for k in KS}
        frac = {k: 1 - e / step for k, e in err.items()}
        k90 = next((str(k) for k, f in frac.items() if f >= 0.9), ">32")
        print(f"{p.split('/')[-1]:28s} floor {floor:.3f} step {step:.3f}  " + "  ".join(f"k{k}:{f:4.0%}" for k, f in frac.items())
              + f"  -> 90% at {k90}")
