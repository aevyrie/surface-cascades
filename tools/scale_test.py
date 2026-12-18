#!/usr/bin/env python3
"""Scale-invariance test: tools/scale_test.py <surface-rc binary> <out dir> <scene>...
Renders each scene at --world-scale 0.01, 1 and 100 (geometry, camera, lights and the scene's renderer settings
scaled together), takes the mean of the 4 converged frames of a ghost run without a step, and reports relL1 of the
luminance against scale 1 (with the noise floor: one converged frame against the others' mean), plus GPU ms from a
timed run. A renderer without absolute length constants gives relL1 near the floor and equal cost."""
import os, struct, subprocess, sys

from subprocess import run
from array import array

SCALES = ["0.01", "1", "100"]

def load(path):
    with open(path, "rb") as f:
        w, h = struct.unpack("<II", f.read(8))
        raw = f.read()
    v = struct.unpack("<%de" % (len(raw) // 2), raw)
    return array("f", (0.2126 * v[i] + 0.7152 * v[i + 1] + 0.0722 * v[i + 2] for i in range(0, len(v), 4 * 2)))

def mean(imgs):
    return array("f", (sum(x) / len(x) for x in zip(*imgs)))

def rel(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / (sum(b) or 1.0)

def main():
    exe, out, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    for sc in scenes:
        conv, ms = {}, {}
        for k in SCALES:
            p = os.path.join(out, f"{sc}_{k}")
            common = [exe, "--scene", sc, "--world-scale", k, "--hud", "0", "--flare", "0"]
            for _ in range(2):   # a raw capture is occasionally dropped: run again
                run(common + ["--ghost", f"cam=0:{p}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if all(os.path.exists(f"{p}_conv_{i}.f16") for i in range(4)):
                    break
            conv[k] = [load(f"{p}_conv_{i}.f16") for i in range(4)]
            r = run(common + ["--frames", "240", "--shot", p + ".png"], capture_output=True, text=True)
            ms[k] = next((float(l.split()[-1]) for l in (r.stdout + r.stderr).splitlines() if "gpu_total_ms" in l), float("nan"))
        ref = mean(conv["1"])
        floor = rel(conv["1"][0], mean(conv["1"][1:]))
        for k in SCALES:
            print(f"{sc:14s} scale {k:>5s}  relL1 vs 1: {rel(mean(conv[k]), ref):.4f}  (floor {floor:.4f})  gpu {ms[k]:7.2f} ms")

main()
