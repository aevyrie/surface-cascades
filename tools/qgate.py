#!/usr/bin/env python3
"""Quality gate over the scene set: error of the RC image against a converged path-traced reference, and GPU cost.

  tools/qgate.py [--quick] [--spp N] [--scenes a,b] [--json out.json] [-- <RC args, e.g. --interp fix8>]

--quick measures the QUICK views at 200 frames instead of 400, for iterating (about 4x faster; relL1 within about 0.003
of a full run, which is not fully converged on open scenes); the full gate runs before a commit. Each line shows the change of relL1
and gradL1 from tools/qgate_baseline.json. Renders hold the machine-wide GPU lock (tools/gpulock.py), one at a time.

Per view: relL1 (relative L1 of luminance), ratio (mean RC / mean reference luminance: > 1 is energy gain), gradL1 (relative L1 of the differences between neighbouring 8x8 block
means: blockiness, probe grids, shadow edges) and gpu_total_ms (none when other surface-rc processes ran meanwhile: their GPU work inflates it). Surface views (a smooth curved object filling the
view) add tools/blocky.py's blocky (RC luminance on the surface about a smooth fit: a visible probe grid) and bias
(mean RC / reference on the surface - 1: curved and floating surfaces lit too bright or dark). References are traced once at --spp samples and
cached in ~/.cache/surface-rc/ref, keyed by the view, the sample count and the reference/scene sources, so later runs
compare against the same converged image (REF_DUMP / REF_LOAD in reference.rs).
"""
import hashlib, json, os, re, subprocess, sys, tempfile

import gpulock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "target", "release", "surface-rc")
CACHE = os.path.expanduser("~/.cache/surface-rc/ref")

# name -> view args (scene, camera preset, animation time); every view is rendered with time frozen
VIEWS = {
    "cornell": ["--scene", "cornell"],
    "test-room": ["--scene", "test-room"],
    "window-room": ["--scene", "window-room"],
    "house": ["--scene", "house"],
    "furnace": ["--scene", "furnace"],
    "furnace-0.9": ["--scene", "furnace", "--furnace-albedo", "0.9"],
    "cove": ["--scene", "gi-showcase", "--room", "cove"],
    "reflector": ["--scene", "gi-showcase", "--room", "reflector"],
    "leak-open": ["--scene", "gi-showcase", "--room", "leak"],
    "leak-closed": ["--scene", "gi-showcase", "--room", "leak", "--freeze-time", "6500"],
    # cornell's orbiting sphere (a mover) next to the green wall, filling the view
    "sphere": ["--scene", "cornell", "--freeze-time", "0", "--target", "0.6,1.45,0", "--dist", "0.55", "--pitch", "-0.3"],
}
# the --quick subset: one view per kind of error (a box room with energy gain, open sky and leaks, a curved surface)
QUICK = ["cornell", "cove", "leak-closed", "sphere"]
# views framing one smooth curved surface: blocky.py runs on them
SURFACE = {"sphere"}
# sources that determine the reference image
REF_SOURCES = ["src/reference.rs", "src/ref_bvh.rs", "src/shaders/reference.wgsl", "src/scenes"]


def sources_hash():
    h = hashlib.sha1()
    for p in REF_SOURCES:
        p = os.path.join(ROOT, p)
        files = [os.path.join(d, f) for d, _, fs in os.walk(p) for f in sorted(fs)] if os.path.isdir(p) else [p]
        for f in sorted(files):
            with open(f, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


def others():
    """other surface-rc processes (their GPU work inflates the GPU timings)"""
    r = subprocess.run(["pgrep", "-x", "surface-rc"], capture_output=True, text=True)
    return len(r.stdout.split())


def run(args, env=None):
    """surface-rc under the GPU lock: (output, whether another surface-rc ran meanwhile)"""
    with gpulock.gpu():
        busy = others()
        r = subprocess.run([EXE] + args, capture_output=True, text=True, env={**os.environ, **(env or {}), gpulock.HELD: "1"})
        busy = max(busy, others())
    out = r.stdout + r.stderr
    if r.returncode != 0:
        sys.exit(f"surface-rc failed ({r.returncode}): {' '.join(args)}\n{out[-2000:]}")
    return out, busy


def view_args(v):
    a = VIEWS[v]
    return a + ([] if "--freeze-time" in a else ["--freeze-time", "1000"])


def reference(v, spp, src):
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1(json.dumps([view_args(v), spp, src]).encode()).hexdigest()[:16]
    path = os.path.join(CACHE, f"{v}_{spp}_{key}.f32")
    if not os.path.exists(path):
        print(f"  tracing the {v} reference ({spp} spp, cached)", file=sys.stderr)
        shot = os.path.join(tempfile.gettempdir(), f"qgate_ref_{os.getpid()}.png")
        run(view_args(v) + ["--hud", "0", "--view", "reference", "--ref-samples", str(spp), "--ref-budget", "40",
                            "--frames", "200", "--shot", shot], {"REF_DUMP": path + ".tmp"})
        os.replace(path + ".tmp", path)
    return path


def measure(v, ref, rc_args, frames):
    shot = os.path.join(tempfile.gettempdir(), f"qgate_{os.getpid()}.png")
    rc = os.path.join(tempfile.gettempdir(), f"qgate_rc_{os.getpid()}.f32")
    env = {"REF_LOAD": ref, **({"RC_DUMP": rc} if v in SURFACE else {})}
    out, busy = run(view_args(v) + ["--hud", "0", "--view", "diff", "--frames", str(frames), "--shot", shot] + rc_args, env)
    m = re.search(r"relL1 ([\d.]+) MRE ([\d.]+) MAE ([\d.]+) RMSE ([\d.]+) gradL1 ([\d.]+) ratio ([\d.]+)", out)
    g = re.search(r"gpu_total_ms ([\d.]+)", out)
    if not m:
        sys.exit(f"no error line for {v}:\n{out[-2000:]}")
    # gpu_ms only on an otherwise idle GPU
    r = {"relL1": float(m[1]), "gradL1": float(m[5]), "ratio": float(m[6]), "gpu_ms": float(g[1]) if g and not busy else None}
    if v in SURFACE:
        # reference resolution: the output's aspect (headless 1280x800) at the reference's pixel count
        n = os.path.getsize(ref) // 16
        h = round((n * 800 / 1280) ** 0.5)
        b = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "blocky.py"), ref, rc, str(n // h), str(h)],
                           capture_output=True, text=True)
        os.remove(rc)
        mb = re.search(r"blocky ([\d.]+).*bias ([-+\d.]+)", b.stdout)
        if not mb:
            sys.exit(f"blocky.py failed for {v}:\n{b.stdout}{b.stderr}")
        r.update(blocky=float(mb[1]), bias=float(mb[2]))
    return r


def main():
    argv = sys.argv[1:]
    rc_args = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    spp = int(opt("--spp", "1024"))
    views = opt("--scenes", ",".join(QUICK if "--quick" in argv else VIEWS)).split(",")
    with open(os.path.join(ROOT, "tools", "qgate_baseline.json")) as f:
        base = json.load(f)["views"]
    src = sources_hash()
    res = {}
    print(f"{'view':12s} {'relL1':>7s} {'gradL1':>7s} {'ratio':>6s} {'gpu ms':>7s}   {'d relL1':>8s} {'d gradL1':>8s}   {' '.join(rc_args)}")
    for v in views:
        r = measure(v, reference(v, spp, src), rc_args, 200 if "--quick" in argv else 400)
        res[v] = r
        b = base.get(v)
        delta = f"   {r['relL1'] - b['relL1']:+8.4f} {r['gradL1'] - b['gradL1']:+8.4f}" if b else ""
        extra = f"   blocky {r['blocky']:.4f} bias {r['bias']:+.3f}" if "blocky" in r else ""
        print(f"{v:12s} {r['relL1']:7.4f} {r['gradL1']:7.4f} {r['ratio']:6.3f} {r['gpu_ms'] or float('nan'):7.2f}{delta}{extra}", flush=True)
    n = len(res)
    print(f"{'mean':12s} {sum(r['relL1'] for r in res.values()) / n:7.4f} {sum(r['gradL1'] for r in res.values()) / n:7.4f}")
    if "--json" in argv:
        with open(opt("--json", ""), "w") as f:
            json.dump({"args": rc_args, "spp": spp, "views": res}, f, indent=1)


main()
