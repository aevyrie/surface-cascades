#!/usr/bin/env python3
"""Quality gate over the scene set: error of the RC image against a converged path-traced reference, and GPU cost.

  tools/qgate.py [--quick | --direct] [--render-refs] [--frames N] [--spp N] [--ref-depth D] [--scenes a,b] [--json out.json] [-- <RC args, e.g. --near 0>]
--direct measures the direct-light views (DIRECT: the direct term alone against first-vertex references) instead.

--ref-depth D caps the reference's path depth (1: direct light only, 2: one indirect bounce, ...; the sky counts as a
bounce, as RC gathers it through probes) to compare against
an RC run limited the same way (e.g. -- --bounce 0 against depth 2).
--frames N renders every view N frames instead of its FRAMES count (convergence checks).
--quick measures the QUICK views at QUICK_FRAMES, for iterating, against cached references only (cove is not converged
by then: compare its quick runs with each other, not with the baseline); the full gate runs
before a commit and traces any reference that is missing. A missing Cycles reference stops the gate: Blender renders it
only with --render-refs. Each line shows the change of relL1
and gradL1 from tools/qgate_baseline.json. The GPU work goes through gpuq, the machine-wide GPU queue: the renderer takes
its own slots (README "Scripted runs"), Cycles one slot per render (tools/gpuq_blender.py).

A view whose GPU slots ran under high load or on battery (gpuq's grant conditions, the renderer's PERF conditions line)
ends its line with them, and its gpu ms are marked NOT COMPARABLE: its quality numbers stand, its time does not.
Per view: relL1 (relative L1 of luminance), ratio (mean RC / mean reference luminance: > 1 is energy gain), gradL1 (relative L1 of the differences between neighbouring 8x8 block
means: blockiness, probe grids, shadow edges) and gpu_total_ms. Surface views (a smooth curved object filling the
view) add tools/blocky.py's blocky (RC luminance on the surface about a smooth fit: a visible probe grid), its excess over
the reference's own fine detail, and bias
(mean RC / reference on the surface - 1: curved and floating surfaces lit too bright or dark). References are traced once at --spp samples and
cached in ~/.cache/surface-rc/ref under the renderer's content key of the image (tracer source, geometry, camera, scene
uniforms, sample count: REF_KEY / REF_CACHE / REF_DUMP in reference.rs), so later runs compare against the same
converged image and only a change to what the reference sees traces it again.
Before rendering it runs the shader lint (cargo test shaders::tests): WGSL that browsers reject fails the gate. It stops
when target/release/surface-rc was not compiled from this checkout's sources (the renderer's BUILD line, build.rs).
"""
import array
import hashlib
import json, operator, os, re, subprocess, sys, tempfile, time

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
# Their reference is the Cycles render of the glb (tools/cycles_ref.py), cached by cycles_key (the glb, the view and
# the noise target), and loaded with REF_FILE. Movers stay at their rest pose in surface-rc for now: time 0.
GLB = {"cornell-glb": ("cornell", "front"), "test-room-glb": ("test-room", "main"),
       "cove-glb": ("gi-showcase", "cove"), "reflector-glb": ("gi-showcase", "reflector"), "leak-glb": ("gi-showcase", "leak"),
       "city-street": ("city", "street"), "city-alley": ("city", "alley"), "city-courtyard": ("city", "courtyard"),
       "city-rooftop": ("city", "rooftop"),
       "window-room-glb": ("window-room", "main"), "house-glb": ("house", "main"), "gallery-glb": ("gallery", "main"),
       "leak-closed-glb": ("gi-showcase", "leak", 6500), "sphere-glb": ("cornell", "sphere", 0),
       # a skinned character that waves, crouches and jumps (tools/scenes/character.py)
       "character-glb": ("character", "main"),
       # the scaling benchmark: one ground slab of each size (tools/scenes/plane.py)
       **{f"plane-{16 << i}": (f"plane-{16 << i}", "main") for i in range(9)}}
# the zoo's stations (tools/scenes/zoo.py): zoo-<slug> -> camera <number>-<slug>, outside the default gate
ZOO = ["0-hall", "1.1-corners", "1.2-contact", "1.3-convex", "1.4-leaks", "1.5-detail", "2.1-bleed", "2.2-penumbra", "2.3-sun",
       "2.4-glossy", "2.5-emissive", "2.6-cove", "3.1-movers", "3.2-character", "3.3-gallery", "3.4-reflector"]
GLB.update({f"zoo-{c.split('-', 1)[1]}": ("zoo", c) for c in ZOO})
# 3.1 with the door closed: its back room lit only through the slit and the walls' leaks
GLB["zoo-movers-closed"] = ("zoo", "3.1-movers", 6500)
# the Sketchfab dioramas (tools/scenes/street.py, inn.py, tokyo.py), by day and by their own lights at night (the glb's "night"
# scene): <scene>[-night]-<camera>, outside the default gate
DIORAMAS = {f"{s}{n}-{c}": (s + ("#night" if n else ""), c) for s, cams in (("street", ("lane", "bridge", "overview")),
            ("inn", ("hall", "stove", "overview")), ("tokyo", ("street", "corner", "overview")))
            for n in ("", "-night") for c in cams}
# PICA PICA (tools/scenes/picapica.py) at 11 s, its robot on the desk
DIORAMAS.update({f"picapica-{c}": ("picapica", c, 11000) for c in ("solari", "eye", "overview")})
GLB.update(DIORAMAS)
# animation time of a glb view: its third entry, else the gate's frozen time
GLB_TIME_MS = 1000
glb_time = lambda v: GLB[v][2] if len(GLB[v]) > 2 else GLB_TIME_MS
for _v, (_s, _c, *_) in GLB.items():
    _f, _, _n = _s.partition("#")
    VIEWS[_v] = ["--scene", f"assets/scenes/{_f}.glb" + (f"#{_n}" if _n else ""), "--room", _c, "--freeze-time", str(glb_time(_v))]
BLENDER = os.environ.get("BLENDER", "blender")
# A Cycles reference is ground truth: it depends on the scene and on what is rendered, not on the tooling that renders
# it. Its key is the glb's bytes, the view and the noise target, and CYCLES_REF_VERSION, which changes only when what a
# reference contains changes (the light paths or settings Cycles renders with); edits to the scripts that don't change
# the image keep every cached reference.
CYCLES_REF_VERSION = 1
# A scene with a sky map adds the map's bytes to its key (its turn and strength are in the glb) and this, which changes
# only when tools/sky_world.py lays a map on the sky in another way. Keys of scenes without a map hold neither.
CYCLES_SKY_VERSION = 1


def sky_key(glb, name):
    """what the sky map of the glb's glTF scene `name` (none: its default one) adds to its references' key"""
    data = open(glb, "rb").read()
    g = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
    scenes = g.get("scenes") or [{}]
    scene = next((s for s in scenes if s.get("name") == name), None) if name else scenes[g.get("scene", 0)]
    path = ((scene or {}).get("extras") or {}).get("environment", {}).get("map")
    if not path:
        return ""
    return f" sky{CYCLES_SKY_VERSION} {hashlib.sha256(open(os.path.join(ROOT, path), 'rb').read()).hexdigest()}"


def cycles_key(glb, t_ms, cam, direct, name):
    h = hashlib.sha256(open(glb, "rb").read())
    h.update(f"v{CYCLES_REF_VERSION} {CYCLES_NOISE} 640x400 {t_ms} {cam} {direct} {name}{sky_key(glb, name)}".encode())
    return h.hexdigest()[:16]


CYCLES_CACHE = os.path.expanduser("~/.cache/surface-rc/cycles")
# --direct: the direct term alone (RC --vskip indirect: emission + direct light, no probes, near field or reflection
# rays) against references of first-vertex light only (--ref-depth 1), for the shadow estimator
DIRECT = {f"{v}-direct": VIEWS[v] + ["--vskip", "indirect"] for v in ["cornell", "test-room", "cove", "leak-closed", "cornell-glb", "test-room-glb"]}
# frames each view renders before it is measured: enough for its light to converge at the default work per frame
# (solver.rs GI_QUALITY; tools/settle.py). Most views are within 0.001 relL1 of their 1200-frame result by
# 400; the rooms with more bounce light take longer, gi-showcase's (lit mostly by bounced light) and the 0.9 furnace
# longest.
FRAMES = {**{v: 1200 for v in ["test-room", "window-room", "character-glb"]},
          **{v: 3840 for v in ["cove", "reflector", "leak-open", "leak-closed", "cove-glb", "reflector-glb", "leak-glb",
                               "leak-closed-glb", "furnace-0.9"]}}
DEFAULT_FRAMES = 400
QUICK_FRAMES = 200
# the --quick subset: one view per kind of error (a box room with energy gain, open sky and leaks, a curved surface)
QUICK = ["cornell", "cove", "leak-closed", "sphere"]
# views framing one smooth curved surface: blocky.py runs on them
SURFACE = {"sphere"}
# one render, reference trace included (gi-showcase views trace in about 2.5 min of GPU time), and its waits for GPU slots
RUN_TIMEOUT_S = 3600
# Cycles references: a pilot of two CYCLES_PILOT-sample renders with different seeds measures the reference's own
# per-pixel noise (relL1 against the converged image, estimated from the two renders' difference). Noise falls as
# 1/sqrt(samples), so the total that brings it under CYCLES_NOISE (a quarter or less of the renderer's typical per-pixel
# error) follows; the rest is rendered in one Blender session as two more halves, and the noise checked again
# (a further step if the estimate fell short), up to CYCLES_MAX_SPP. Directly lit views stop at the pilot; bounce-only
# rooms need tens of thousands of samples.
CYCLES_PILOT = 1024
CYCLES_NOISE = 0.05
CYCLES_MAX_SPP = 65536
# Each Cycles render is one GPU slot (at most 15 s, tools/gpuq_blender.py): cycles_ref.py renders each image in
# passes sized to fit one at the GPU's measured rate
GPUQ_BLENDER = os.path.join(ROOT, "tools", "gpuq_blender.py")


def run(args, env=None):
    """surface-rc (it queues its own GPU work, in exclusive slots: the gate records its GPU times): its output"""
    # the renderer's own watchdog fails a stalled run; this bounds anything it can't see
    try:
        r = subprocess.run([EXE] + args, capture_output=True, text=True, timeout=RUN_TIMEOUT_S, env={**os.environ, "GPUQ_CLASS": "exclusive", **(env or {})})
    except subprocess.TimeoutExpired:
        sys.exit(f"surface-rc timed out after {RUN_TIMEOUT_S} s: {' '.join(args)}")
    out = r.stdout + r.stderr
    if r.returncode != 0:
        sys.exit(f"surface-rc failed ({r.returncode}): {' '.join(args)}\n{out[-2000:]}")
    check_build(out)
    # the renderer prints the arguments it applied (ARGS, a JSON list): ours must be there token for token
    applied = re.search(r"^ARGS (.*)$", out, re.M)
    if not applied or json.loads(applied[1]) != args:
        sys.exit(f"surface-rc did not apply the arguments as given: {args}\n{applied[0] if applied else 'no ARGS line'}")
    return out


def source_hash():
    """build.rs's SOURCE_HASH of this checkout: FNV-1a 64 over Cargo.toml, Cargo.lock and the .rs files under src/ and
    crates/, by sorted relative path, each as path, NUL, contents, NUL"""
    files = [f for f in ["Cargo.toml", "Cargo.lock"] if os.path.isfile(os.path.join(ROOT, f))]
    for top in ["src", "crates"]:
        for d, _, names in os.walk(os.path.join(ROOT, top)):
            files += [os.path.relpath(os.path.join(d, n), ROOT).replace(os.sep, "/") for n in names if n.endswith(".rs") or n == "Cargo.toml"]
    h = 0xcbf29ce484222325
    for f in sorted(files):
        with open(os.path.join(ROOT, f), "rb") as fh:
            data = f.encode() + b"\0" + fh.read() + b"\0"
        for x in data:
            h = ((h ^ x) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


_checked = False


def check_build(out):
    """stop unless the binary was compiled from this checkout's sources and reads shaders and assets from it (BUILD line:
    build.rs's SOURCE_HASH, CARGO_MANIFEST_DIR): a target dir shared between worktrees can hold another one's build,
    and cargo can take a build as fresh by file times"""
    global _checked
    if _checked:
        return
    b = re.search(r"^BUILD (\w+) (.*)$", out, re.M)
    if not b:
        sys.exit(f"{EXE} prints no BUILD line: rebuild it (cargo build --release)")
    want = source_hash()
    if b[1] != want or os.path.realpath(b[2]) != os.path.realpath(ROOT):
        sys.exit(f"{EXE} was built from other sources (source hash {b[1]} in {b[2]}; this checkout {want} in {ROOT}): "
                 "rebuild it here (touch a changed file if cargo takes it as fresh)")
    _checked = True


# --render-refs: render missing Cycles references (otherwise a missing one stops the gate)
RENDER_REFS = False
_built = set()


def build_glb(file, glb):
    """the scene's glb from its script, rebuilt only when it is missing or older than a scene script (once a run)"""
    if file in _built:
        return
    d = os.path.join(ROOT, "tools", "scenes")
    newest = max(os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".py"))
    if not os.path.exists(glb) or os.path.getmtime(glb) < newest:
        os.makedirs(os.path.dirname(glb), exist_ok=True)
        blender([scene_script(file), "--", glb])
    _built.add(file)


def scene_script(scene):
    """tools/scenes/<scene>.py; a parametrised scene (plane-64) is its script's name without the parameter, and the
    script reads the parameter from the glb's name"""
    d = os.path.join(ROOT, "tools", "scenes")
    f = os.path.join(d, scene.replace("-", "_") + ".py")
    return f if os.path.exists(f) else os.path.join(d, scene.rsplit("-", 1)[0].replace("-", "_") + ".py")


def view_args(v):
    a = VIEWS[v] if v in VIEWS else DIRECT[v]
    return a + ([] if "--freeze-time" in a else ["--freeze-time", "1000"])


def ref_key(out):
    """the reference key the run ended on (REF_KEY: printed whenever what the traced image depends on changes)"""
    keys = re.findall(r"^REF_KEY (\w+)$", out, re.M)
    return keys[-1] if keys else None


def trace(v, spp, path, ref_args):
    """trace and cache the view's reference (REF_DUMP). The image doesn't depend on the per-frame budget (seeds per pass);
    400 ms keeps the frame's RC passes a small share of the run (gi-showcase views: about 2.5 min)."""
    print(f"  tracing the {v} reference ({spp} spp, cached)", file=sys.stderr, flush=True)
    shot = os.path.join(tempfile.gettempdir(), f"qgate_ref_{os.getpid()}.png")
    t = time.time()
    out = run(view_args(v) + ["--hud", "0", "--view", "reference", "--ref-samples", str(spp), "--ref-budget", "400",
                                 "--frames", "200", "--shot", shot] + ref_args, {"REF_DUMP": path + ".tmp"})
    if ref_key(out) != os.path.basename(path)[:-4]:
        sys.exit(f"the {v} trace run has a different reference key than its measurement:\n{out[-2000:]}")
    os.replace(path + ".tmp", path)
    print(f"  traced in {time.time() - t:.0f} s", file=sys.stderr, flush=True)


def blender(args):
    """a Blender run; one that gpuq killed (SIGKILL: a render outran its slot) runs once more"""
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "-t", os.environ.get("BLENDER_THREADS", "4"), "--python"] + args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode == -9:
        print("  blender was killed (a render outran its gpuq slot): running it again", file=sys.stderr, flush=True)
        r = subprocess.run([BLENDER, "-b", "--factory-startup", "-t", os.environ.get("BLENDER_THREADS", "4"), "--python"] + args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 or "Traceback" in r.stdout + r.stderr:
        # gpuq's queue lines left out: they would fill the tail
        log = "".join(l for l in (r.stdout + r.stderr).splitlines(True) if not l.startswith("gpuq: "))
        sys.exit(f"blender failed ({r.returncode}): {' '.join(args)}\n{log[-2000:]}")
    return r.stdout


def _lum(a):
    return [.2126 * a[i] + .7152 * a[i + 1] + .0722 * a[i + 2] for i in range(0, len(a), 4)]


def _mean(acc, tot):
    """sample-weighted mean of renders from their summed (samples x image); alpha: summed samples"""
    return array.array("f", (x / tot if k % 4 != 3 else tot for k, x in enumerate(acc)))


def cycles_ref(v):
    """the glb view's Cycles reference (.f32 at the reference resolution, 640x400; a -direct view: direct light only,
    cycles_ref.py --direct): the glb is rebuilt from its script, and Cycles renders it again only when the glb,
    the view or CYCLES_REF_VERSION changed"""
    direct = v.endswith("-direct")
    scene, cam = GLB[v.removesuffix("-direct")][:2]
    t_ms = glb_time(v.removesuffix("-direct"))
    file, _, name = scene.partition("#")
    glb = os.path.join(ROOT, "assets", "scenes", file + ".glb")
    build_glb(file, glb)
    spec = glb + (f"#{name}" if name else "")
    scene = scene.replace("#", "-")
    out = os.path.join(CYCLES_CACHE, f"{scene}{'-direct' if direct else ''}-{cycles_key(glb, t_ms, cam, direct, name)}")
    ref = os.path.join(out, cam + ".f32")
    if not os.path.exists(ref) and not RENDER_REFS:
        sys.exit(f"no cached Cycles reference for {v}: rendering one is heavy, so it runs only with --render-refs")
    if not os.path.exists(ref):
        print(f"  rendering the {v} Cycles reference (to per-pixel noise {CYCLES_NOISE}, cached)", file=sys.stderr, flush=True)
        t = time.time()
        # two halves of equal samples (even seeds, odd seeds): summed samples x image, and samples
        acc, n_half = [None, None], [0, 0]
        half, seed = CYCLES_PILOT, 0  # half: samples each half still needs
        while True:
            # one Blender session (the scene loaded and its BVH built once): an image of `half` samples per half
            seeds = [seed, seed + 1]
            blender([GPUQ_BLENDER, "--python", os.path.join(ROOT, "tools", "cycles_ref.py"), "--", spec, out + ".tmp", "--spp", str(half),
                     "--seeds", ",".join(map(str, seeds)), "--res", "640x400", "--time-ms", str(t_ms), "--cameras", cam] + (["--direct"] if direct else []))
            for i in seeds:
                im = array.array("f", open(os.path.join(out + ".tmp", str(i), cam + ".f32"), "rb").read())
                h = i % 2
                acc[h] = array.array("f", (half * y for y in im)) if acc[h] is None else array.array("f", map(lambda x, y: x + half * y, acc[h], im))
                n_half[h] += half
            seed += 2
            total = sum(n_half)
            a, b = _lum(_mean(acc[0], n_half[0])), _lum(_mean(acc[1], n_half[1]))
            noise = sum(abs(x - y) for x, y in zip(a, b)) / max(sum(a) + sum(b), 1e-9)
            print(f"    {total} spp: per-pixel noise {noise:.4f}", file=sys.stderr, flush=True)
            if noise <= CYCLES_NOISE or total >= CYCLES_MAX_SPP:
                break
            # samples still needed, per half (10 % over the estimate, so one step usually lands)
            need = min(total * (noise / CYCLES_NOISE) ** 2 * 1.1, CYCLES_MAX_SPP) - total
            half = max(CYCLES_PILOT, -(-int(need / 2) // CYCLES_PILOT) * CYCLES_PILOT)
        with open(os.path.join(out + ".tmp", cam + ".f32"), "wb") as f:
            _mean(array.array("f", map(operator.add, acc[0], acc[1])), total).tofile(f)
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
        blender([GPUQ_BLENDER, "--python", os.path.join(ROOT, "tools", "cycles_denoise.py"), "--", os.path.join(ROOT, "assets", "scenes", file + ".glb") + (f"#{name}" if name else ""),
                 ref, out, "--camera", cam, "--res", "640x400", "--time-ms", str(glb_time(v.removesuffix("-direct")))])
    return out


def conditions(out):
    """the machine's state over the run's GPU slots (the renderer's PERF or BENCH conditions line: gpuq's grant
    conditions, the worst of the run's slots), and whether its timings compare with others' (not under high load or on
    battery)"""
    c = re.search(r"^(?:PERF|BENCH) conditions: (.*)$", out, re.M)
    text = c[1] if c else "unknown (no conditions line)"
    return text, "NOT COMPARABLE" not in text


def measure(v, rc_args, frames, spp, can_trace, ref_args):
    shot = os.path.join(tempfile.gettempdir(), f"qgate_{os.getpid()}.png")
    rc = os.path.join(tempfile.gettempdir(), f"qgate_rc_{os.getpid()}.f32")
    env = {"REF_CACHE": CACHE, **({"RC_DUMP": rc} if v in SURFACE else {})}
    if v.removesuffix("-direct") in GLB:
        env["REF_FILE"] = cycles_ref(v)
    args = view_args(v) + ["--hud", "0", "--view", "diff", "--ref-samples", str(spp), "--frames", str(frames), "--shot", shot] + ref_args + rc_args
    out = run(args, env)
    # the view's key is the run's last: a glTF scene's animation poses its movers from the second frame on, so its first
    # frame keys another image, and the reference restarts on the posed one
    key = ref_key(out)
    miss = re.search(rf"REF_MISS (\S*{key}\.f32)", out)
    if miss:
        if not can_trace:
            sys.exit(f"no cached {v} reference ({miss[1]}): run the full gate once (it traces it)")
        trace(v, spp, miss[1], ref_args)
        out = run(args, env)
    ref = os.path.join(CACHE, key + ".f32")
    m = re.search(r"relL1 ([\d.]+) MRE ([\d.]+) MAE ([\d.]+) RMSE ([\d.]+) gradL1 ([\d.]+) ratio ([\d.]+)", out)
    g = re.search(r"gpu_total_ms ([\d.]+)", out)
    if not m:
        sys.exit(f"no error line for {v}:\n{out[-2000:]}")
    cond, comparable = conditions(out)
    r = {"relL1": float(m[1]), "gradL1": float(m[5]), "ratio": float(m[6]), "gpu_ms": float(g[1]) if g else None,
         "conditions": cond, "comparable": comparable}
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
    global RENDER_REFS
    RENDER_REFS = "--render-refs" in argv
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
        frames = int(opt("--frames", QUICK_FRAMES if "--quick" in argv else FRAMES.get(v, DEFAULT_FRAMES)))
        r = measure(v, rc_args, frames, spp, "--quick" not in argv,
                    ["--ref-depth", "1"] if v in DIRECT else ref_args)
        res[v] = r
        b = base.get(v)
        delta = f"   {r['relL1'] - b['relL1']:+8.4f} {r['gradL1'] - b['gradL1']:+8.4f}" if b else ""
        extra = f"   blocky {r['blocky']:.4f} excess {r['excess']:.4f} bias {r['bias']:+.3f}" if "blocky" in r else ""
        warn = "" if r["comparable"] else f"   gpu ms {r['conditions']}"
        print(f"{v:12s} {r['relL1']:7.4f} {r['gradL1']:7.4f} {r['ratio']:6.3f} {r['gpu_ms'] or float('nan'):7.2f}{delta}{extra}{warn}", flush=True)
    n = len(res)
    print(f"{'mean':12s} {sum(r['relL1'] for r in res.values()) / n:7.4f} {sum(r['gradL1'] for r in res.values()) / n:7.4f}")
    bad = [v for v, r in res.items() if not r["comparable"]]
    if bad:
        print(f"gpu ms NOT COMPARABLE in {len(bad)} of {n} views (high load or on battery; see their lines): {', '.join(bad)}")
    if "--json" in argv:
        with open(opt("--json", ""), "w") as f:
            json.dump({"args": rc_args, "spp": spp, "views": res}, f, indent=1)


if __name__ == "__main__":
    main()
