#!/usr/bin/env python3
"""Invariant tests (docs/ALGORITHM.md). Needs a GPU and target/release/surface-rc; prints one line per check and
exits non-zero when a check has a failure that isn't listed in KNOWN.

  tools/invariants.py [--only energy,quality,surface,perf,budget,scale,knobs]

- energy:  no energy gain, mean RC luminance <= the reference's (+2%) in every qgate view, furnace included (also at
           albedo 0.9), and in the gi-showcase leak room at baked SDF voxel sizes ENERGY_VOXELS (a bounce gain above 1
           runs its bounce-lit room up to white or non-finite within a few hundred frames)
- quality: relL1 and gradL1 per qgate view no worse than tools/qgate_baseline.json (+3%); gradL1 is where a
           visible probe grid or blocky/smeared lighting shows. Update the baseline when a change improves it:
           tools/qgate.py --json tools/qgate_baseline.json
- surface: on smooth curved surfaces (qgate surface views) no visible probe grid (blocky.py excess <= 0.05: the
           structure RC adds beyond the reference's own fine detail) and no brightness bias (|bias| <= 10%)
- perf:    GPU ms per view no more than 10% over the baseline
- budget:  GPU ms within the 60 fps budget (16.7 ms at 1280x800, Apple M5) in every view, without per-scene settings
- scale:   the same scene at x0.01 / x1 / x100 gives the same image (tools/scale_test.py) at about the same cost
- knobs:   scenes set no renderer parameters (geometry, materials, lights and animation only)
GPU ms are compared only when no other surface-rc process ran during the measurement (qgate records none then).
"""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
ENERGY_TOL, QUALITY_TOL = 1.02, 1.03
ENERGY_VOXELS = ["0.035", "0.04", "0.045", "0.05078125", "0.055"]
EXCESS_MAX, BIAS_MAX = 0.05, 0.10
PERF_TOL, FRAME_MS = 1.10, 16.7
SCALE_SCENES = ["furnace"]  # --world-scale scales analytic scenes only
# renderer parameters a scene must not set (scenes/mod.rs Scene fields and per-mover overrides)
KNOBS = [r"\bprobes\s*:\s*ProbeConfig\s*\{", r"\bsdf_voxel\s*:\s*Some", r"\bclip_voxel\s*:\s*Some", r"\bmax_ray\s*:\s*Some",
         r"\bs0\s*:\s*Some", r"\boffset\s*:\s*Some", r"\bsdf_res\s*:"]
GLB_KNOBS = r'sc\["probe_spacing"\]'
# failures that are open work: (check, item) -> the consolidation step that removes them. Reported as KNOWN, they
# don't fail the run. Remove an entry when its step lands.
KNOWN = {
    ("energy", "cornell"): "E9 energy gain, step 8",
    ("surface", "sphere bias"): "curved/floating surfaces overbright, steps 7-8",
    ("budget", "*"): "60 fps without per-scene settings, steps 7-8",
    ("scale", "*"): "absolute length constants, step 8",
    ("knobs", "*"): "per-scene renderer parameters, step 8",
}

failed = False


def report(check, items, detail):
    """items: failing (item, text) pairs"""
    global failed
    is_known = lambda i: (check, i) in KNOWN or (check, "*") in KNOWN
    known = [t for i, t in items if is_known(i)]
    new = [t for i, t in items if not is_known(i)]
    failed |= bool(new)
    status = "FAIL" if new else "KNOWN" if known else "PASS"
    extra = (f"; FAILING: {', '.join(new)}" if new else "") + (f"; known: {', '.join(known)}" if known else "")
    print(f"{status:5s} {check:8s} {detail}{extra}", flush=True)


def qgate(views=None, rc_args=(), must=True):
    """tools/qgate.py over `views` (default all); with must=False, None when it fails (e.g. a non-finite image)."""
    out = os.path.join(ROOT, "target", "qgate_now.json")
    args = [sys.executable, os.path.join(TOOLS, "qgate.py"), "--json", out] + (["--scenes", ",".join(views)] if views else [])
    r = subprocess.run(args + (["--", *rc_args] if rc_args else []), capture_output=True, text=True)
    if r.returncode != 0:
        if not must:
            return None
        sys.exit(f"qgate failed:\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
    with open(out) as f:
        return json.load(f)["views"]


def baseline():
    with open(os.path.join(TOOLS, "qgate_baseline.json")) as f:
        return json.load(f)["views"]


def energy(now, base):
    ratios = {v: r["ratio"] for v, r in now.items()}
    for vox in ENERGY_VOXELS:
        r = qgate(["leak-open"], ["--sdf-voxel", vox], must=False)
        ratios[f"leak-open voxel {vox}"] = r["leak-open"]["ratio"] if r else float("inf")
    bad = [(v, f"{v} {x:.3f}") for v, x in ratios.items() if not x <= ENERGY_TOL]
    report("energy", bad, f"mean RC / reference <= {ENERGY_TOL} (max {max(ratios.values()):.3f})")


def quality(now, base):
    bad = [(v, f"{v} {k} {now[v][k]:.4f} > {b[k]:.4f}") for v, b in base.items() if v in now
           for k in ("relL1", "gradL1") if now[v][k] > b[k] * QUALITY_TOL]
    report("quality", bad, f"relL1 / gradL1 within {QUALITY_TOL - 1:.0%} of the baseline")


def surface(now, base):
    bad = [(f"{v} blocky", f"{v} blocky excess {r['excess']:.3f}") for v, r in now.items() if r.get("excess", 0) > EXCESS_MAX]
    bad += [(f"{v} bias", f"{v} bias {r['bias']:+.3f}") for v, r in now.items() if abs(r.get("bias", 0)) > BIAS_MAX]
    report("surface", bad, f"blocky excess <= {EXCESS_MAX}, |bias| <= {BIAS_MAX:.0%} on curved surfaces")


def timed(now):
    t = [v for v in now if now[v]["gpu_ms"]]
    if len(t) < len(now):
        print(f"SKIP  gpu      other surface-rc processes ran during {len(now) - len(t)} of {len(now)} views: not timed", flush=True)
    return t


def perf(now, base):
    t = [v for v in timed(now) if base.get(v, {}).get("gpu_ms")]
    if not t:
        print("SKIP  perf     no view timed both now and in the baseline", flush=True)
        return
    bad = [(v, f"{v} {now[v]['gpu_ms']:.1f} > {base[v]['gpu_ms']:.1f} ms") for v in t if now[v]["gpu_ms"] > base[v]["gpu_ms"] * PERF_TOL]
    report("perf", bad, f"GPU ms within {PERF_TOL - 1:.0%} of the baseline ({len(t)} views)")


def budget(now, base):
    t = [v for v in now if now[v]["gpu_ms"]]
    if not t:
        print("SKIP  budget   no view timed", flush=True)
        return
    bad = [(v, f"{v} {now[v]['gpu_ms']:.1f}") for v in t if now[v]["gpu_ms"] > FRAME_MS]
    report("budget", bad, f"GPU ms <= {FRAME_MS} ({len(t)} views)")


def scale():
    out = subprocess.run([sys.executable, os.path.join(TOOLS, "scale_test.py"), os.path.join(ROOT, "target", "release", "surface-rc"),
                          os.path.join(ROOT, "target", "scale_test")] + SCALE_SCENES, capture_output=True, text=True).stdout
    rows = re.findall(r"(\S+)\s+scale\s+(\S+)\s+relL1 vs 1: ([\d.]+)\s+\(floor ([\d.]+)\)\s+gpu\s+([\d.na]+)", out)
    if not rows:
        report("scale", [("run", "scale_test.py produced no results")], "")
        return
    gpu1 = {s: float(g) for s, k, _, _, g in rows if k == "1"}
    bad = []
    for s, k, e, fl, g in rows:
        if k == "1":
            continue
        if float(e) > max(3 * float(fl), 0.02):
            bad.append((s, f"{s} x{k} relL1 {float(e):.3f}"))
        if not 0.75 < float(g) / gpu1[s] < 1.33:
            bad.append((s, f"{s} x{k} cost {float(g):.1f} vs {gpu1[s]:.1f} ms"))
    report("scale", bad, "x0.01 / x100 match x1 within noise, cost within 33%")


def knobs():
    bad = []
    for f in sorted(os.listdir(os.path.join(ROOT, "src", "scenes"))):
        if not f.endswith(".rs") or f in ("mod.rs", "scaled.rs", "gltf_scene.rs"):
            continue
        with open(os.path.join(ROOT, "src", "scenes", f)) as fh:
            src = fh.read()
        n = sum(len(re.findall(k, src)) for k in KNOBS)
        if n:
            bad.append((f[:-3], f"{f[:-3]} {n}"))
    # glb scenes (tools/scenes/<scene>.py): renderer parameters in the scene's extras
    for f in sorted(os.listdir(os.path.join(TOOLS, "scenes"))):
        if f.endswith(".py") and f != "scene_lib.py":
            with open(os.path.join(TOOLS, "scenes", f)) as fh:
                n = len(re.findall(GLB_KNOBS, fh.read()))
            if n:
                bad.append((f[:-3], f"{f[:-3]} {n}"))
    report("knobs", bad, "scenes set no renderer parameters")


def main():
    checks = {"energy": energy, "quality": quality, "surface": surface, "perf": perf, "budget": budget}
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(checks) + ["scale", "knobs"]
    if set(checks) & set(only):
        now, base = qgate(), baseline()
        for c in only:
            if c in checks:
                checks[c](now, base)
    if "scale" in only:
        scale()
    if "knobs" in only:
        knobs()
    sys.exit(1 if failed else 0)


main()
