#!/usr/bin/env python3
"""How GI settles from load: tools/settle.py <prefix>...   (files from surface-rc --ghost settle:<prefix>, viewer.rs)

Per captured frame n (15, 30, 60, ...) the relative L1 of luminance against the mean of the 4 converged frames, less
the floor (one converged frame against the mean of the others), and the first n within 2% ("settled")."""
import glob, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from converge import load, rel, mean

LIMIT = 0.02
for p in sys.argv[1:]:
    conv = [load(f"{p}_conv_{i}.f16") for i in range(4)]
    ref = mean(conv)
    floor = sum(rel(conv[i], mean(conv[:i] + conv[i + 1:])) for i in range(4)) / 4
    ns = sorted(int(re.search(r"_s(\d+)\.f16$", f)[1]) for f in glob.glob(f"{p}_s*.f16"))
    err = {n: max(rel(load(f"{p}_s{n}.f16"), ref) - floor, 0.0) for n in ns}
    hit = next((n for n in ns if err[n] <= LIMIT), None)
    print(f"{p.split('/')[-1]:24s} floor {floor:.3f}  " + "  ".join(f"{n}:{e:.3f}" for n, e in err.items())
          + f"  -> within {LIMIT:.0%} at {hit if hit else '>' + str(ns[-1])}")
