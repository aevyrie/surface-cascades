"""Scaling benchmark: the flat-plane scene (tools/scenes/plane.py) at each size, one run frozen and one along a moving
camera path, so the per-frame cost can be read against the scene's size.

  python3 tools/scaling.py [--sizes 16,32,...,4096] [--path orbit|fly|sweep] [--secs 10]

Per size: probes per level, probe build and SDF bake times (load), the converged frame's GPU ms with its largest
passes, and along the camera path the GPU frame time's mean, p95 and max, with the number of frames over 16.7 ms.
The GPU time should stay flat once the slab outgrows the coarsest level's range around the camera; load time and
probe count grow with the area. Sizes run to city scale (4 km); a size whose run fails (out of memory, a load past
the watchdog) is reported with the renderer's last lines, and the sweep goes on. A size whose runs had high load or ran on
battery (gpuq's grant conditions) ends its line with them: its times are NOT COMPARABLE.
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qgate  # noqa: E402

argv = sys.argv[1:]
opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
sizes = [int(s) for s in opt("--sizes", ",".join(str(16 << i) for i in range(9))).split(",")]
path, secs = opt("--path", "fly"), opt("--secs", "10")
rows = []
for n in sizes:
    v = f"plane-{n}"
    glb = os.path.join(qgate.ROOT, "assets", "scenes", v + ".glb")
    if not os.path.exists(glb):  # built from its script (plane.py reads the size from the name)
        qgate.blender([qgate.scene_script(v), "--", glb])
    try:
        out = qgate.run(qgate.view_args(v) + ["--hud", "0", "--flare", "0", "--frames", "200", "--shot", os.path.join(qgate.ROOT, "target", v + ".stats")])  # .stats: numbers, no image
    except SystemExit as e:  # qgate.run exits with the renderer's output when it fails
        print(f"plane-{n}: failed: {str(e)[-600:]}", flush=True)
        continue
    probes = re.search(r"probes per level: \[([\d, ]*)\]", out)[1]
    build = float(re.search(r"probe build (\d+) ms", out)[1])
    bake = re.search(r"SDF bake: .*?total (\d+) ms", out)
    gpu = float(re.search(r"gpu_total_ms ([\d.]+)", out)[1])
    frozen_cond = qgate.conditions(out)
    passes = sorted(((float(ms), l) for l, ms in re.findall(r"^PERF   (.+?)\s+([\d.]+) ms$", out, re.M)), reverse=True)[:3]
    try:
        out = qgate.run(["--scene", f"assets/scenes/{v}.glb", "--room", "main", "--hud", "0", "--flare", "0",
                            "--bench", secs, "--bench-path", path])
    except SystemExit as e:
        out = ""
        print(f"plane-{n}: bench failed: {str(e)[-600:]}", flush=True)
    tot = re.search(r"^BENCH   total\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", out, re.M)
    over = re.search(r"over 16.7 ms: (\d+) of (\d+)", out)
    bad = [f"{k}: {c[0]}" for k, c in (("frozen", frozen_cond), (path, qgate.conditions(out) if out else ("not run", True))) if not c[1]]
    rows.append((n, probes, build, bake[1] if bake else "?", gpu, passes, tot, over))
    print(f"plane-{n}: probes [{probes}]  load: probes {build:.0f} ms, bake {bake[1] if bake else '?'} ms  "
          f"frozen {gpu:.2f} ms ({', '.join(f'{l} {ms:.1f}' for ms, l in passes)})  "
          f"{path}: mean {tot[1] if tot else '?'} p95 {tot[3] if tot else '?'} max {tot[4] if tot else '?'} ms, "
          f"over 16.7 ms {over[1] if over else '?'} of {over[2] if over else '?'}"
          + (f"  -- times NOT COMPARABLE ({'; '.join(bad)})" if bad else ""), flush=True)
