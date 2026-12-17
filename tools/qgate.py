#!/usr/bin/env python3
"""Quality gate over the scene set: error of the RC image against a converged path-traced reference, and GPU cost.

  tools/qgate.py [--quick | --direct] [--spp N] [--ref-depth D] [--scenes a,b] [--json out.json] [-- <RC args, e.g. --near 0>]
--direct measures the direct-light views (DIRECT: the direct term alone against first-vertex references) instead.

--ref-depth D caps the reference's path depth (1: direct light only, 2: one indirect bounce, ...; the sky counts as a
bounce, as RC gathers it through probes) to compare against
an RC run limited the same way (e.g. -- --bounce 0 against depth 2).
--quick measures the QUICK views at 200 frames instead of 400, for iterating (about 4x faster; relL1 within about 0.003
of a full run, which is not fully converged on open scenes) against cached references only; the full gate runs
before a commit and traces any reference that is missing. Each line shows the change of relL1
and gradL1 from tools/qgate_baseline.json. Renders hold the machine-wide GPU lock (tools/gpulock.py), one at a time.

Per view: relL1 (relative L1 of luminance), ratio (mean RC / mean reference luminance: > 1 is energy gain), gradL1 (relative L1 of the differences between neighbouring 8x8 block
means: blockiness, probe grids, shadow edges) and gpu_total_ms (none when other surface-rc processes ran meanwhile: their GPU work inflates it). Surface views (a smooth curved object filling the
view) add tools/blocky.py's blocky (RC luminance on the surface about a smooth fit: a visible probe grid), its excess over
the reference's own fine detail, and bias
(mean RC / reference on the surface - 1: curved and floating surfaces lit too bright or dark). References are traced once at --spp samples and
cached in ~/.cache/surface-rc/ref under the renderer's content key of the image (tracer source, geometry, camera, scene
uniforms, sample count: REF_KEY / REF_CACHE / REF_DUMP in reference.rs), so later runs compare against the same
converged image and only a change to what the reference sees traces it again.
Before rendering it runs the shader lint (cargo test shaders::tests): WGSL that browsers reject fails the gate.
"""
import array
import hashlib
import json, operator, os, re, subprocess, sys, tempfile, time

import gpulock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "target", "release", "surface-rc")
CACHE = os.path.expanduser("~/.cache/surface-rc/ref")

# name -> view args (scene, camera preset, animation time); every view is rendered with time frozen, against the
# renderer's own path-traced reference
VIEWS = {
    "cornell": ["--scene", "cornell"],
    "test-room": ["--scene", "test-room"],
    "window-room": ["--scene", "window-room"],
    "house": ["--scene", "house"],
    "tunnel": ["--scene", "tunnel"],
    "gallery": ["--scene", "gallery"],
    "furnace": ["--scene", "furnace"],
    "furnace-0.9": ["--scene", "furnace", "--furnace-albedo", "0.9"],
    "cove": ["--scene", "gi-showcase", "--room", "cove"],
    "reflector": ["--scene", "gi-showcase", "--room", "reflector"],
    "leak-open": ["--scene", "gi-showcase", "--room", "leak"],
    "leak-closed": ["--scene", "gi-showcase", "--room", "leak", "--freeze-time", "6500"],
    # glossy and metal materials: the roughness strip (0.05 to 0.9) on a semi-polished floor
    "gallery": ["--scene", "gallery"],
    # cornell's orbiting sphere (a mover) next to the green wall, filling the view
    "sphere": ["--scene", "cornell", "--freeze-time", "0", "--target", "0.6,1.45,0", "--dist", "0.55", "--pitch", "-0.3"],
}
# glTF scenes (tools/scenes/<scene>.py -> assets/scenes/<scene>.glb) against Cycles: view -> (scene, camera); a scene
# "<file>#<name>" is the glTF scene of that name in assets/scenes/<file>.glb (src/scenes/mod.rs split_spec).
# Their reference is the Cycles render of the glb (tools/cycles_ref.py), cached by the hash of the glb, the render
# script and its settings, and loaded with REF_FILE. Movers stay at their rest pose in surface-rc for now: time 0.
GLB = {"cornell-glb": ("cornell", "front"), "test-room-glb": ("test-room", "main"),
       "cove-glb": ("gi-showcase", "cove"), "reflector-glb": ("gi-showcase", "reflector"), "leak-glb": ("gi-showcase", "leak"),
       "city-street": ("city", "street"), "city-alley": ("city", "alley"), "city-courtyard": ("city", "courtyard"),
       "city-rooftop": ("city", "rooftop"),
       "window-room-glb": ("window-room", "main"), "house-glb": ("house", "main"), "gallery-glb": ("gallery", "main"),
       "leak-closed-glb": ("gi-showcase", "leak", 6500), "sphere-glb": ("cornell", "sphere", 0),
       # a skinned character walking in place (tools/scenes/character.py)
       "character-glb": ("character", "main"),
       # the scaling benchmark: one ground slab of each size (tools/scenes/plane.py)
       **{f"plane-{16 << i}": (f"plane-{16 << i}", "main") for i in range(9)}}
# the zoo's stations (tools/scenes/zoo.py): zoo-<slug> -> camera <number>-<slug>, outside the default gate
ZOO = ["1.1-corners", "1.2-contact", "1.3-convex", "1.4-leaks", "1.5-detail", "2.1-bleed", "2.2-penumbra", "2.3-sun",
       "2.4-glossy", "2.5-emissive", "2.6-cove", "3.1-movers", "3.2-character", "3.3-gallery", "3.4-reflector"]
GLB.update({f"zoo-{c.split('-', 1)[1]}": ("zoo", c) for c in ZOO})
# 3.1 with the door closed: its back room lit only through the slit and the walls' leaks
GLB["zoo-movers-closed"] = ("zoo", "3.1-movers", 6500)
# the Sketchfab dioramas (tools/scenes/street.py, inn.py, tokyo.py), by day and by their own lights at night (the glb's "night"
# scene): <scene>[-night]-<camera>, outside the default gate
DIORAMAS = {f"{s}{n}-{c}": (s + ("#night" if n else ""), c) for s, cams in (("street", ("lane", "bridge", "overview")),
            ("inn", ("hall", "stove", "overview")), ("tokyo", ("street", "corner", "overview")))
            for n in ("", "-night") for c in cams}
GLB.update(DIORAMAS)
# animation time of a glb view: its third entry, else the gate's frozen time
GLB_TIME_MS = 1000
glb_time = lambda v: GLB[v][2] if len(GLB[v]) > 2 else GLB_TIME_MS
for _v, (_s, _c, *_) in GLB.items():
    _f, _, _n = _s.partition("#")
    VIEWS[_v] = ["--scene", f"assets/scenes/{_f}.glb" + (f"#{_n}" if _n else ""), "--room", _c, "--freeze-time", str(glb_time(_v))]
BLENDER = os.environ.get("BLENDER", "blender")
CYCLES_CACHE = os.path.expanduser("~/.cache/surface-rc/cycles")
# --direct: the direct term alone (RC --vskip indirect: emission + direct light, no probes, near field or reflection
# rays) against references of first-vertex light only (--ref-depth 1), for the shadow estimator
DIRECT = {f"{v}-direct": VIEWS[v] + ["--vskip", "indirect"] for v in ["cornell", "test-room", "cove", "leak-closed", "cornell-glb", "test-room-glb"]}
# the --quick subset: one view per kind of error (a box room with energy gain, open sky and leaks, a curved surface)
QUICK = ["cornell", "cove", "leak-closed", "sphere"]
# views framing one smooth curved surface: blocky.py runs on them
SURFACE = {"sphere"}
# one render, reference trace included (gi-showcase views trace in about 2.5 min)
RUN_TIMEOUT_S = 1800
# Cycles references: a pilot of two CYCLES_PILOT-sample renders with different seeds measures the reference's own
# per-pixel noise (relL1 against the converged image, estimated from the two renders' difference). Noise falls as
# 1/sqrt(samples), so the total that brings it under CYCLES_NOISE (a quarter or less of the renderer's typical per-pixel
# error) follows; the rest is rendered in one Blender session as two more halves, and the noise checked again
# (a further step if the estimate fell short), up to CYCLES_MAX_SPP. Directly lit views stop at the pilot; bounce-only
# rooms need tens of thousands of samples.
CYCLES_PILOT = 1024
CYCLES_NOISE = 0.05
CYCLES_MAX_SPP = 65536


def others():
    """other surface-rc processes (their GPU work inflates the GPU timings)"""
    r = subprocess.run(["pgrep", "-x", "surface-rc"], capture_output=True, text=True)
    return len(r.stdout.split())


def run(args, env=None):
    """surface-rc under the GPU lock: (output, whether another surface-rc ran meanwhile)"""
    with gpulock.gpu():
        busy = others()
        # the renderer's own watchdog fails a stalled run; this bounds anything it can't see
        try:
            r = subprocess.run([EXE] + args, capture_output=True, text=True, timeout=RUN_TIMEOUT_S,
                               env={**os.environ, **(env or {}), gpulock.HELD: "1"})
        except subprocess.TimeoutExpired:
            sys.exit(f"surface-rc timed out after {RUN_TIMEOUT_S} s: {' '.join(args)}")
        busy = max(busy, others())
    out = r.stdout + r.stderr
    if r.returncode != 0:
        sys.exit(f"surface-rc failed ({r.returncode}): {' '.join(args)}\n{out[-2000:]}")
    # the renderer prints the arguments it applied (ARGS, a JSON list): ours must be there token for token
    applied = re.search(r"^ARGS (.*)$", out, re.M)
    if not applied or json.loads(applied[1]) != args:
        sys.exit(f"surface-rc did not apply the arguments as given: {args}\n{applied[0] if applied else 'no ARGS line'}")
    return out, busy


def scene_script(scene):
    """tools/scenes/<scene>.py; a parametrised scene (plane-64) is its script's name without the parameter, and the
    script reads the parameter from the glb's name"""
    d = os.path.join(ROOT, "tools", "scenes")
    f = os.path.join(d, scene.replace("-", "_") + ".py")
    return f if os.path.exists(f) else os.path.join(d, scene.rsplit("-", 1)[0].replace("-", "_") + ".py")


def view_args(v):
    a = VIEWS[v] if v in VIEWS else DIRECT[v]
    return a + ([] if "--freeze-time" in a else ["--freeze-time", "1000"])


def trace(v, spp, path, ref_args):
    """trace and cache the view's reference (REF_DUMP). The image doesn't depend on the per-frame budget (seeds per pass);
    400 ms keeps the frame's RC passes a small share of the run (gi-showcase views: about 2.5 min)."""
    print(f"  tracing the {v} reference ({spp} spp, cached)", file=sys.stderr, flush=True)
    shot = os.path.join(tempfile.gettempdir(), f"qgate_ref_{os.getpid()}.png")
    t = time.time()
    out, _ = run(view_args(v) + ["--hud", "0", "--view", "reference", "--ref-samples", str(spp), "--ref-budget", "400",
                                 "--frames", "200", "--shot", shot] + ref_args, {"REF_DUMP": path + ".tmp"})
    if f"REF_KEY {os.path.basename(path)[:-4]}" not in out:
        sys.exit(f"the {v} trace run has a different reference key than its measurement:\n{out[-2000:]}")
    os.replace(path + ".tmp", path)
    print(f"  traced in {time.time() - t:.0f} s", file=sys.stderr, flush=True)


def blender(args):
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python"] + args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 or "Traceback" in r.stdout + r.stderr:
        sys.exit(f"blender failed: {' '.join(args)}\n{(r.stdout + r.stderr)[-2000:]}")
    return r.stdout


def _lum(a):
    return [.2126 * a[i] + .7152 * a[i + 1] + .0722 * a[i + 2] for i in range(0, len(a), 4)]


def _wmean(parts):
    """sample-weighted mean of (samples, rgba image) renders; alpha: summed samples"""
    tot = sum(n for n, _ in parts)
    acc = array.array("f", (0.0,)) * len(parts[0][1])
    for n, im in parts:
        acc = array.array("f", map(lambda x, y: x + n * y, acc, im))
    return array.array("f", (x / tot if k % 4 != 3 else tot for k, x in enumerate(acc)))


def cycles_ref(v):
    """the glb view's Cycles reference (.f32 at the reference resolution, 640x400; a -direct view: direct light only,
    cycles_ref.py --direct): the glb is rebuilt from its script, and Cycles renders it again only when the glb,
    tools/cycles_ref.py or the settings changed"""
    direct = v.endswith("-direct")
    scene, cam = GLB[v.removesuffix("-direct")][:2]
    t_ms = glb_time(v.removesuffix("-direct"))
    file, _, name = scene.partition("#")
    glb = os.path.join(ROOT, "assets", "scenes", file + ".glb")
    os.makedirs(os.path.dirname(glb), exist_ok=True)
    blender([scene_script(file), "--", glb])
    spec = glb + (f"#{name}" if name else "")
    scene = scene.replace("#", "-")
    h = hashlib.sha256()
    for f in [glb, os.path.join(ROOT, "tools", "cycles_ref.py"), os.path.join(ROOT, "tools", "glb_import.py")]:
        h.update(open(f, "rb").read())
    h.update(f"{CYCLES_PILOT} {CYCLES_NOISE} {CYCLES_MAX_SPP} 640x400 {t_ms} {cam} {direct} {name}".encode())
    out = os.path.join(CYCLES_CACHE, f"{scene}{'-direct' if direct else ''}-{h.hexdigest()[:16]}")
    ref = os.path.join(out, cam + ".f32")
    if not os.path.exists(ref):
        print(f"  rendering the {v} Cycles reference (to per-pixel noise {CYCLES_NOISE}, cached)", file=sys.stderr, flush=True)
        t = time.time()
        parts, spp, seed = [], CYCLES_PILOT, 0  # parts: (samples, image), two halves of equal samples
        while True:
            with gpulock.gpu():
                blender([os.path.join(ROOT, "tools", "cycles_ref.py"), "--", spec, out + ".tmp", "--spp", str(spp), "--seeds",
                         f"{seed},{seed + 1}", "--res", "640x400", "--time-ms", str(t_ms), "--cameras", cam] + (["--direct"] if direct else []))
            for i in (seed, seed + 1):
                parts.append((spp, array.array("f", open(os.path.join(out + ".tmp", str(i), cam + ".f32"), "rb").read())))
            seed += 2
            total = sum(n for n, _ in parts)
            # the halves: even-indexed and odd-indexed renders, equal samples each
            a, b = _lum(_wmean(parts[0::2])), _lum(_wmean(parts[1::2]))
            noise = sum(abs(x - y) for x, y in zip(a, b)) / max(sum(a) + sum(b), 1e-9)
            print(f"    {total} spp: per-pixel noise {noise:.4f}", file=sys.stderr, flush=True)
            if noise <= CYCLES_NOISE or total >= CYCLES_MAX_SPP:
                break
            # samples still needed, split over two more renders (10 % over the estimate, so one step usually lands)
            need = min(total * (noise / CYCLES_NOISE) ** 2 * 1.1, CYCLES_MAX_SPP) - total
            spp = max(CYCLES_PILOT, -(-int(need / 2) // CYCLES_PILOT) * CYCLES_PILOT)
        with open(os.path.join(out + ".tmp", cam + ".f32"), "wb") as f:
            _wmean(parts).tofile(f)
        os.replace(out + ".tmp", out)
        print(f"  rendered {total} spp in {time.time() - t:.0f} s", file=sys.stderr, flush=True)
    return ref


def cycles_ref_denoised(v):
    """the view's Cycles reference denoised for display (tools/cycles_denoise.py; cached beside the raw one)"""
    ref = cycles_ref(v)
    out = ref.removesuffix(".f32") + ".denoised.f32"
    if not os.path.exists(out):
        scene, cam = GLB[v.removesuffix("-direct")][:2]
        file, _, name = scene.partition("#")
        with gpulock.gpu():
            blender([os.path.join(ROOT, "tools", "cycles_denoise.py"), "--", os.path.join(ROOT, "assets", "scenes", file + ".glb") + (f"#{name}" if name else ""),
                     ref, out, "--camera", cam, "--res", "640x400", "--time-ms", str(glb_time(v.removesuffix("-direct")))])
    return out


def measure(v, rc_args, frames, spp, can_trace, ref_args):
    shot = os.path.join(tempfile.gettempdir(), f"qgate_{os.getpid()}.png")
    rc = os.path.join(tempfile.gettempdir(), f"qgate_rc_{os.getpid()}.f32")
    env = {"REF_CACHE": CACHE, **({"RC_DUMP": rc} if v in SURFACE else {})}
    if v.removesuffix("-direct") in GLB:
        env["REF_FILE"] = cycles_ref(v)
    args = view_args(v) + ["--hud", "0", "--view", "diff", "--ref-samples", str(spp), "--frames", str(frames), "--shot", shot] + ref_args + rc_args
    out, busy = run(args, env)
    miss = re.search(r"REF_MISS (\S+)", out)
    if miss:
        if not can_trace:
            sys.exit(f"no cached {v} reference ({miss[1]}): run the full gate once (it traces it)")
        trace(v, spp, miss[1], ref_args)
        out, busy = run(args, env)
    ref = os.path.join(CACHE, re.search(r"REF_KEY (\w+)", out)[1] + ".f32")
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
        mb = re.search(r"blocky ([\d.]+)\s+excess ([\d.]+).*bias ([-+\d.]+)", b.stdout)
        if not mb:
            sys.exit(f"blocky.py failed for {v}:\n{b.stdout}{b.stderr}")
        r.update(blocky=float(mb[1]), excess=float(mb[2]), bias=float(mb[3]))
    return r


def main():
    argv = sys.argv[1:]
    rc_args = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    spp = int(opt("--spp", "1024"))
    ref_args = ["--ref-depth", opt("--ref-depth", "")] if "--ref-depth" in argv else []
    # the plane sizes are the scaling benchmark (tools/scaling.py), and the zoo's stations and the dioramas' views are
    # run by name (--scenes zoo-cove,inn-hall,...): none is in the gate
    gate = [v for v in VIEWS if not v.startswith(("plane-", "zoo-")) and v not in DIORAMAS]
    views = opt("--scenes", ",".join(DIRECT if "--direct" in argv else QUICK if "--quick" in argv else gate)).split(",")
    # browsers' WGSL compiler is stricter than naga about operator precedence (src/shaders.rs precedence_lint)
    r = subprocess.run(["cargo", "test", "--release", "--quiet", "--bin", "surface-rc", "--", "shaders::tests"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"shader lint failed (browsers would reject these shaders):\n{(r.stdout + r.stderr)[-3000:]}")
    with open(os.path.join(ROOT, "tools", "qgate_baseline.json")) as f:
        base = json.load(f)["views"]
    res = {}
    print(f"{'view':12s} {'relL1':>7s} {'gradL1':>7s} {'ratio':>6s} {'gpu ms':>7s}   {'d relL1':>8s} {'d gradL1':>8s}   {' '.join(rc_args)}")
    for v in views:
        r = measure(v, rc_args, 200 if "--quick" in argv else 400, spp, "--quick" not in argv,
                    ["--ref-depth", "1"] if v in DIRECT else ref_args)
        res[v] = r
        b = base.get(v)
        delta = f"   {r['relL1'] - b['relL1']:+8.4f} {r['gradL1'] - b['gradL1']:+8.4f}" if b else ""
        extra = f"   blocky {r['blocky']:.4f} excess {r['excess']:.4f} bias {r['bias']:+.3f}" if "blocky" in r else ""
        print(f"{v:12s} {r['relL1']:7.4f} {r['gradL1']:7.4f} {r['ratio']:6.3f} {r['gpu_ms'] or float('nan'):7.2f}{delta}{extra}", flush=True)
    n = len(res)
    print(f"{'mean':12s} {sum(r['relL1'] for r in res.values()) / n:7.4f} {sum(r['gradL1'] for r in res.values()) / n:7.4f}")
    if "--json" in argv:
        with open(opt("--json", ""), "w") as f:
            json.dump({"args": rc_args, "spp": spp, "views": res}, f, indent=1)


if __name__ == "__main__":
    main()
