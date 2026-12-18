#!/usr/bin/env python3
"""Per cascade level: merged radiance against the path-traced reference along the same probe rays.

  tools/probe_ref.py [--spp N] [--frames N] <view args, e.g. --scene gi-showcase --room cove --freeze-time 1000> [-- <RC args>]

Runs surface-rc with PROBE_REF=1 (shaders/probe_ref.wgsl): about 25k probe texels per level, each traced from its
interval start (the radiance that level hands down to the finer one), against the level's merged radiance. Prints
per level the luminance ratio (merged / reference: > 1 is energy the level adds), relL1, and the share of sampled
texels whose finer interval is blocked (excluded: the finer level never reads them). Row 'hit': the level-0
irradiance lookup at primary surface points (as shade_hit) against π × the cosine-weighted mean of paths traced from
them, excluding direct-light emitters (HL_CLASS in probe_ref.wgsl restricts it to one class of point).
--frames N (default 400, as qgate's full gate): the merged side is sampled only after N frames (PROBE_REF=N), as
the bounce feedback converges over hundreds of frames. RC args --bounce 0 --ref-depth 1 compare direct-lit hits only.
"""
import os, re, struct, sys, tempfile
from array import array

from subprocess import run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "target", "release", "surface-rc")


def main():
    argv = sys.argv[1:]
    rc = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    spp, frames = "64", "400"
    if "--spp" in argv:
        i = argv.index("--spp"); spp = argv[i + 1]; del argv[i:i + 2]
    if "--frames" in argv:
        i = argv.index("--frames"); frames = argv[i + 1]; del argv[i:i + 2]
    if "--freeze-time" not in argv:
        argv += ["--freeze-time", "1000"]
    d = tempfile.mkdtemp()
    dump = os.path.join(d, "probe_ref.f32")
    r = run([EXE] + argv + ["--hud", "0", "--view", "reference", "--ref-samples", spp, "--ref-budget", "400",
                            "--frames", frames, "--shot", os.path.join(d, "x.png")] + rc,
            env={**os.environ, "PROBE_REF": frames, "REF_DUMP": dump}, capture_output=True, text=True)
    out = r.stdout + r.stderr
    m = re.search(r"REF_DUMP \S+: (\d+)x(\d+)", out)
    lv = re.search(r"probes per level: \[([^\]]*)\]", out)
    if r.returncode != 0 or not m or not lv:
        sys.exit(f"surface-rc failed ({r.returncode}):\n{out[-3000:]}")
    w, h = int(m[1]), int(m[2])
    counts = [int(x) for x in lv[1].split(",")]
    nl = len(counts)
    a = array("f")
    with open(dump, "rb") as f:
        a.frombytes(f.read())
    lum = lambda i: 0.2126 * a[4 * i] + 0.7152 * a[4 * i + 1] + 0.0722 * a[4 * i + 2]
    half = (h // 2) * w
    print(f"{'level':>5s} {'probes':>8s} {'ratio':>7s} {'relL1':>7s} {'blocked':>8s}   {' '.join(argv + rc)}")
    tot = [0.0, 0.0]
    for l in range(nl + 1):
        sr = sc = se = 0.0; n = z = 0
        for t in range(l, half, nl + 1):
            ref, mer = lum(t), lum(half + t)
            n += 1
            if ref == 0.0 and mer == 0.0:
                z += 1
                continue
            sr += ref; sc += mer; se += abs(mer - ref)
        if l == nl:
            print(f"{'hit':>5s} {counts[0]:8d} {sc / sr if sr else float('nan'):7.3f} {se / sr if sr else float('nan'):7.3f}")
            continue
        tot[0] += sr; tot[1] += sc
        print(f"{l:5d} {counts[l]:8d} {sc / sr if sr else float('nan'):7.3f} {se / sr if sr else float('nan'):7.3f} {z / max(n, 1):8.1%}")
    print(f"{'all':>5s} {'':8s} {tot[1] / tot[0] if tot[0] else float('nan'):7.3f}   (radiance, levels 0-{nl - 1})")


main()
