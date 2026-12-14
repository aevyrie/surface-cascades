"""Builds the report's data and images from one surface-rc build, against Cycles.

  python3 report/build.py [--exe target/release/surface-rc] [--bevy tools/bevy-baseline/target/release/bevy-baseline]

Every image and number on report/index.html comes from here:
- data.json: per view, error and brightness against the Cycles render of the scene's glTF file, and the GPU time per
  frame with its per-pass split; the commit and date of the build.
- media/: per view, the render and the Cycles render denoised for display (tools/cycles_denoise.py); the step-by-step
  diagnostic views for two rooms; the cove's warm-up from a cold start; the test room in plain Bevy.
References are Cycles renders (tools/qgate.py cycles_ref, cached by the glTF file and render settings). Renders run one
at a time under the GPU lock.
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
STEPS = [("irr", ["--debug", "irr"]), ("light", ["--debug", "light"]), ("direct", ["--debug", "direct"]),
         ("pnormal", ["--debug", "pnormal"]), ("count", ["--debug", "count"]), ("nearocc", ["--debug", "nearocc"]),
         ("probes0", ["--probes", "0"]), ("probes1", ["--probes", "1"]), ("probes2", ["--probes", "2"]),
         ("nobounce", ["--bounce", "0"])]
CLIP = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def jpg(png, name):
    subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", png, "--out",
                    os.path.join(MEDIA, name + ".jpg")], check=True, capture_output=True)


def shot(view, name, extra=(), env=None, frames=FRAMES, keep=True):
    """surface-rc's image of a qgate view (frozen at the view's time), as media/<name>.jpg (keep); returns its output"""
    png = os.path.join(TMP, name + ".png")
    # no bloom: the images sit beside Cycles renders, which have none (the error numbers are taken before bloom anyway)
    out, _ = qgate.run(qgate.view_args(view) + ["--hud", "0", "--bloom", "0", "--frames", str(frames), "--shot", png] + list(extra), env)
    if keep:
        jpg(png, name)
    print("ok", name, flush=True)
    return out


def show_ref(view, f32, name):
    """an rgba f32 image of the view (a Cycles or plain-Bevy render) through surface-rc's display transform"""
    shot(view, name, ["--view", "reference", "--ref-samples", "1"], {"REF_FILE": f32}, frames=4)


def measure(key):
    view, label = VIEWS[key]
    # numbers against the raw Cycles render; the page shows it denoised (display only)
    ref = qgate.cycles_ref(view)
    out = shot(view, f"diff-{key}", ["--view", "diff", "--ref-samples", "1"], {"REF_FILE": ref}, keep=False)
    show_ref(view, qgate.cycles_ref_denoised(view), f"cycles-{key}")
    m = re.search(r"relL1 ([\d.]+) MRE [\d.]+ MAE [\d.]+ RMSE [\d.]+ gradL1 [\d.]+ ratio ([\d.]+)", out)
    # timings from the plain render: the diff view adds the reference pass
    out = shot(view, f"rc-{key}")
    g = re.search(r"gpu_total_ms ([\d.]+)", out)
    passes = {l: float(ms) for l, ms in re.findall(r"^PERF   (.+?)\s+([\d.]+) ms$", out, re.M)}
    return {"label": label, "relL1": float(m[1]), "ratio": float(m[2]), "gpu_ms": float(g[1]), "passes": passes}


def main():
    os.makedirs(MEDIA, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    views = {k: measure(k) for k in VIEWS}
    for k in ["test-room", "cove"]:
        view = VIEWS[k][0]
        for name, extra in STEPS:
            shot(view, f"{k}-{name}", extra)
    for n in CLIP:
        shot(VIEWS["cove"][0], f"cold-cove-{n:03d}", frames=n)
    # the test room three ways: Cycles, plain Bevy (tools/bevy-baseline), surface-rc (rc-test-room)
    scene, cam, *_ = qgate.GLB[VIEWS["test-room"][0]]
    bevy = os.path.join(TMP, "bevy-test-room.f32")
    subprocess.run([BEVY, os.path.join(ROOT, "assets", "scenes", scene + ".glb"), cam, str(qgate.glb_time(VIEWS["test-room"][0])),
                    bevy, "640x400"], check=True, cwd=ROOT)
    show_ref(VIEWS["test-room"][0], bevy, "three-test-room-bevy")
    with open(os.path.join(HERE, "data.json"), "w") as f:
        json.dump({"commit": commit + ("+" if dirty else ""), "date": time.strftime("%Y-%m-%d"), "frames": FRAMES,
                   "views": views}, f, indent=1)
    print("wrote data.json", flush=True)


main()
