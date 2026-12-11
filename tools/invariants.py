#!/usr/bin/env python3
"""Invariant tests (docs/ALGORITHM.md). Needs a GPU and target/release/surface-rc; prints PASS/FAIL per check and
exits non-zero on a failure.

  tools/invariants.py [--only energy,quality,scale,knobs]

- energy:  no energy gain, mean RC luminance <= the reference's (+2%) in every qgate view, furnace included
- quality: relL1 and gradL1 per qgate view no worse than tools/qgate_baseline.json (+3%); gradL1 is where a
           visible probe grid or blocky/smeared lighting shows. Update the baseline when a change improves it:
           tools/qgate.py --json tools/qgate_baseline.json
- scale:   the same scene at x0.01 / x1 / x100 gives the same image (tools/scale_test.py) at about the same cost
- knobs:   scenes set no renderer parameters (geometry, materials, lights and animation only)
"""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
ENERGY_TOL, QUALITY_TOL = 1.02, 1.03
SCALE_SCENES = ["cornell", "test-room"]
# renderer parameters a scene must not set (scenes/mod.rs Scene fields and per-mover overrides)
KNOBS = [r"\bprobes\s*:\s*ProbeConfig\s*\{", r"\bsdf_voxel\s*:\s*Some", r"\bclip_voxel\s*:\s*Some", r"\bmax_ray\s*:\s*Some",
         r"\blod_r\s*:\s*Some", r"\bs0\s*:\s*Some", r"\boffset\s*:\s*Some", r"\bsdf_res\s*:"]

results = []


def report(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:8s} {detail}", flush=True)


def qgate():
    out = os.path.join(ROOT, "target", "qgate_now.json")
    subprocess.run([sys.executable, os.path.join(TOOLS, "qgate.py"), "--json", out], check=True, stdout=subprocess.DEVNULL)
    with open(out) as f:
        return json.load(f)["views"]


def energy(now):
    bad = {v: r["ratio"] for v, r in now.items() if r["ratio"] > ENERGY_TOL}
    report("energy", not bad, f"mean RC / reference per view <= {ENERGY_TOL}" + (f"; over: {bad}" if bad else
           f"; max {max(r['ratio'] for r in now.values()):.3f}"))


def quality(now):
    path = os.path.join(TOOLS, "qgate_baseline.json")
    if not os.path.exists(path):
        report("quality", False, "no tools/qgate_baseline.json (tools/qgate.py --json tools/qgate_baseline.json)")
        return
    with open(path) as f:
        base = json.load(f)["views"]
    worse = [f"{v} {k} {now[v][k]:.4f} > {b[k]:.4f}" for v, b in base.items() if v in now
             for k in ("relL1", "gradL1") if now[v][k] > b[k] * QUALITY_TOL]
    report("quality", not worse, f"relL1/gradL1 within {QUALITY_TOL - 1:.0%} of the baseline" + (f"; {worse}" if worse else ""))


def scale():
    out = subprocess.run([sys.executable, os.path.join(TOOLS, "scale_test.py"), os.path.join(ROOT, "target", "release", "surface-rc"),
                          os.path.join(ROOT, "target", "scale_test")] + SCALE_SCENES, capture_output=True, text=True).stdout
    bad = []
    rows = re.findall(r"(\S+)\s+scale\s+(\S+)\s+relL1 vs 1: ([\d.]+)\s+\(floor ([\d.]+)\)\s+gpu\s+([\d.]+)", out)
    gpu1 = {s: float(g) for s, k, _, _, g in rows if k == "1"}
    for s, k, e, fl, g in rows:
        if k != "1" and float(e) > max(3 * float(fl), 0.02):
            bad.append(f"{s} x{k} relL1 {float(e):.3f}")
        if k != "1" and not 0.75 < float(g) / gpu1[s] < 1.33:
            bad.append(f"{s} x{k} cost {float(g):.1f} vs {gpu1[s]:.1f} ms")
    report("scale", bool(rows) and not bad, "x0.01 / x100 match x1 within noise, cost within 33%" + (f"; {bad}" if bad else ""))


def knobs():
    hits = []
    for f in sorted(os.listdir(os.path.join(ROOT, "src", "scenes"))):
        if not f.endswith(".rs") or f in ("mod.rs", "scaled.rs"):
            continue
        with open(os.path.join(ROOT, "src", "scenes", f)) as fh:
            src = fh.read()
        n = sum(len(re.findall(k, src)) for k in KNOBS)
        if n:
            hits.append(f"{f[:-3]} {n}")
    report("knobs", not hits, "scenes set no renderer parameters" + (f"; set in: {', '.join(hits)}" if hits else ""))


def main():
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else ["energy", "quality", "scale", "knobs"]
    if "energy" in only or "quality" in only:
        now = qgate()
        if "energy" in only:
            energy(now)
        if "quality" in only:
            quality(now)
    if "scale" in only:
        scale()
    if "knobs" in only:
        knobs()
    sys.exit(0 if all(results) else 1)


main()
