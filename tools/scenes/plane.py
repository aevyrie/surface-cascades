"""Plane: one flat ground slab under a sun and sky, nothing else; the simplest scene and the scaling benchmark.

The slab is S x S m, S from the output name (assets/scenes/plane-<S>.glb), so the same scene runs at several sizes.
With the camera at eye height looking toward the horizon, every cascade level's camera range lies on the one surface,
up to the slab's edge: the probe count and the probe work are at their most for that camera, and rays mostly escape
to the sky, so what is timed is the per-probe and per-pixel cost with no geometry to hide it. Across sizes, the GPU
time should stay flat once the slab outgrows the coarsest level's range around the camera, while the probe count
and the bake grow with the area.

Grey ground (albedo 0.5), a mid-morning sun (35 degrees up) and a clear sky. The slab is 1 m thick; probes go only
above it (a probe volume), since it stands for ground, which has no underside.

  blender -b --factory-startup --python tools/scenes/plane.py -- assets/scenes/plane-64.glb
"""
import math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S

out = sys.argv[sys.argv.index("--") + 1]
SIZE = float(re.search(r"plane-(\d+(?:\.\d+)?)\.glb$", out)[1])
sc = S.reset()
sc["sky"] = [.39, .47, .64]
sc["exposure"] = 1.0
S.box("ground", (0, -.5, 0), (SIZE / 2, .5, SIZE / 2), S.material("ground", (.5, .5, .5)))
# probes above the ground only: the slab stands for ground, which has no underside
S.probe_volume("probes", (0, SIZE / 4, 0), (SIZE / 2 + .05, SIZE / 4, SIZE / 2 + .05))
el = math.radians(35)
S.sun("sun", (math.cos(el) * .6, math.sin(el), math.cos(el) * .8), (12.0, 11.0, 9.5))
# eye height, looking along the slab toward the horizon (slightly down)
S.camera("main", (0, 1.7, 0), (0, 1.2, -10), far=max(200.0, 2 * SIZE))
S.export(os.path.abspath(out))
