"""Builds the report's data and images from one surface-rc build, against Cycles.

  python3 report/build.py [--exe target/release/surface-rc] [--bevy tools/bevy-baseline/target/release/bevy-baseline]

Every image and number on report/index.html comes from here, except the labelled comparison sheets in report/figs/
(made with tools/compare.py and committed):
- data.json: per view, error and brightness against the Cycles render of the scene's glTF file, and the GPU time per
  frame with its per-pass split; the commit and date of the build.
- media/: per view, the render and the Cycles render denoised for display (tools/cycles_denoise.py); the step-by-step
  diagnostic views for two rooms; the cove's warm-up from a cold start; the test room in plain Bevy.
References are Cycles renders (tools/qgate.py cycles_ref, cached by the glTF file and render settings). Each view is
one surface-rc run (a .shots script): it converges once, then takes every image and number of that view in turn.
The GPU work goes through gpuq (the machine-wide GPU queue): the renderer and Cycles queue themselves, plain Bevy runs
under `gpuq run`.
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import qgate  # noqa: E402

opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
qgate.EXE = os.path.abspath(opt("--exe", qgate.EXE))
BEVY = os.path.abspath(opt("--bevy", os.path.join(ROOT, "tools", "bevy-baseline", "target", "release", "bevy-baseline")))
MEDIA = os.path.join(HERE, "media")
TMP = os.path.join(HERE, ".work")
FRAMES = 400

# report view -> (qgate glb view, label)
VIEWS = {
    "cornell": ("cornell-glb", "Cornell box"),
    "test-room": ("test-room-glb", "Test room"),
    "window-room": ("window-room-glb", "Window room"),
    "house": ("house-glb", "House"),
    "gallery": ("gallery-glb", "Gallery"),
    "cove": ("cove-glb", "Showcase: cove"),
    "reflector": ("reflector-glb", "Showcase: reflector"),
    "leak-open": ("leak-glb", "Showcase: leak, door open"),
    "leak-closed": ("leak-closed-glb", "Showcase: leak, door closed"),
    "sphere": ("sphere-glb", "Moving sphere, close"),
}
# the step-by-step views: (name, settings, whether they change the solution, so it must reconverge)
STEPS = [("irr", {"debug": "irr"}, False), ("light", {"debug": "light"}, False), ("direct", {"debug": "direct"}, False),
         ("pnormal", {"debug": "pnormal"}, False), ("count", {"debug": "count"}, False),
         ("nearocc", {"debug": "nearocc"}, False), ("probes0", {"debug": "0", "probes": "0"}, True),
         ("probes1", {"probes": "1"}, True), ("probes2", {"probes": "2"}, True),
         ("nobounce", {"probes": "-1", "bounce": "0"}, True)]
CLIP = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SHOW = 4  # frames for a change of what is displayed only (a debug view, the reference image)
DIFF = 30  # frames for the error against the reference: it loads, then its readback takes a few frames


def jpg(png, name):
    subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", png, "--out",
                    os.path.join(MEDIA, name + ".jpg")], check=True, capture_output=True)


def run(view, steps, ref, cold=False):
    """One surface-rc run of a qgate view (frozen at its time) with REF_FILE = ref: steps are (frames, image name or
    None, settings), taken in order (see --shot <file>.shots). Named images go to media/<name>.jpg. Returns each
    step's output, by name or index."""
    sh = os.path.join(TMP, view + (".cold" if cold else "") + ".shots")
    with open(sh, "w") as f:
        for frames, name, sets in steps:
            f.write(" ".join([str(frames), os.path.join(TMP, name + ".png") if name else "-"] + [f"{k}={v}" for k, v in sets.items()]) + "\n")
    # no lens glare: the images sit beside Cycles renders, which have none (the error numbers are taken before it anyway)
    out = qgate.run(qgate.view_args(view) + ["--hud", "0", "--flare", "0", "--ref-samples", "1", "--shot", sh], {"REF_FILE": ref})
    blocks = out.split("\nSHOT ")[1:]
    assert len(blocks) == len(steps), f"{view}: {len(blocks)} of {len(steps)} shots"
    res = {}
    for i, ((_, name, _), b) in enumerate(zip(steps, blocks)):
        if name:
            jpg(os.path.join(TMP, name + ".png"), name)
        res[name or i] = b
    print("ok", view, " ".join(n for _, n, _ in steps if n), flush=True)
    return res


def measure(key, bevy=None):
    """a view's render, timing, error against the raw Cycles render, the denoised Cycles render for display (and for
    the step-by-step rooms their diagnostic views; for the test room plain Bevy's render), in one run"""
    view, label = VIEWS[key]
    steps = [(FRAMES, f"rc-{key}", {}),                                   # converged: the image and its GPU time
             (DIFF, None, {"view": "diff"}),                              # error against the raw Cycles render
             (SHOW, f"cycles-{key}", {"view": "reference", "REF_FILE": qgate.cycles_ref_denoised(view)})]
    if bevy:
        steps.append((SHOW, "three-test-room-bevy", {"REF_FILE": bevy}))
    if key in ("test-room", "cove"):
        steps.append((0, None, {"view": "rc"}))
        steps += [(FRAMES if solve else SHOW, f"{key}-{name}", sets) for name, sets, solve in STEPS]
    out = run(view, steps, qgate.cycles_ref(view))
    m = re.search(r"relL1 ([\d.]+) MRE [\d.]+ MAE [\d.]+ RMSE [\d.]+ gradL1 [\d.]+ ratio ([\d.]+)", out[1])
    g = re.search(r"gpu_total_ms ([\d.]+)", out[f"rc-{key}"])
    passes = {l: float(ms) for l, ms in re.findall(r"^PERF   (.+?)\s+([\d.]+) ms$", out[f"rc-{key}"], re.M)}
    return {"label": label, "relL1": float(m[1]), "ratio": float(m[2]), "gpu_ms": float(g[1]), "passes": passes}


def main():
    os.makedirs(MEDIA, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    # the test room three ways: Cycles, plain Bevy (tools/bevy-baseline), surface-rc (rc-test-room)
    scene, cam, *_ = qgate.GLB[VIEWS["test-room"][0]]
    bevy = os.path.join(TMP, "bevy-test-room.f32")
    subprocess.run(["gpuq", "run", "--", BEVY, os.path.join(ROOT, "assets", "scenes", scene + ".glb"), cam, str(qgate.glb_time(VIEWS["test-room"][0])),
                    bevy, "640x400"], check=True, cwd=ROOT)
    views = {k: measure(k, bevy if k == "test-room" else None) for k in VIEWS}
    # the cove's warm-up from a cold start
    cove = VIEWS["cove"][0]
    run(cove, [(n - p, f"cold-cove-{n:03d}", {}) for p, n in zip([0] + CLIP, CLIP)], qgate.cycles_ref(cove), cold=True)
    with open(os.path.join(HERE, "data.json"), "w") as f:
        json.dump({"commit": commit + ("+" if dirty else ""), "date": time.strftime("%Y-%m-%d"), "frames": FRAMES,
                   "views": views}, f, indent=1)
    print("wrote data.json", flush=True)


main()
