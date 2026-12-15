"""Gallery: a closed 10 x 4 x 6 m showroom for glossy and metallic materials (a 60 fps performance scene). A
semi-polished checker floor (1 m tiles), coloured side walls, two ceiling skylight strips and a front-wall panel
(rectangle lights), a strip of seven silver spheres of increasing roughness on a dark plinth, and six metal sculptures
on pedestals. Moving: a magenta and a lime sphere light sweep the aisles, an orange emissive cube (an emitter seen
through the cascades only) circles above the middle. The sky is black.

  blender -b --factory-startup --python tools/scenes/gallery.py -- assets/scenes/gallery.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S
import bpy

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc["probe_spacing"] = .1
assert .2 >= S.min_thickness(sc["probe_spacing"])  # the shell

black = S.material("black", (0, 0, 0))
# a polished herringbone parquet, painted walls over a dark baseboard, framed pictures (below)
parquet = S.material("parquet", rough=.3, tex=S.Tex("parquet", *S.herringbone(
    [(.42, .27, .15), (.36, .22, .12), (.48, .32, .18), (.4, .25, .13)], (.15, .09, .05), .075)))
tiles = [parquet, parquet]
ceiling = S.material("ceiling", (.8, .8, .8))
wall = lambda name, col: S.material(name, tex=S.Tex(name, S.baseboard(S.solid(col), (.08, .07, .07), (.03, .03, .03)), (1.0, 4.0)))
walls = {(1, 0, 0): wall("teal", (.10, .42, .42)), (-1, 0, 0): wall("ochre", (.70, .45, .12)),
         (0, 0, 1): wall("deep_red", (.50, .08, .08)), (0, 0, -1): wall("front", (.75, .74, .72))}


def inside_room(p):
    return abs(p[0]) < 5 and 0 < p[1] < 4 and abs(p[2]) < 3


def face_mat(p, d):
    if not inside_room(p):
        return black
    if d == (0, 1, 0):
        return tiles[int(math.floor(p[0]) + math.floor(p[2])) % 2]
    if d == (0, -1, 0):
        return ceiling
    return walls[d]


# the room: 0.2 m shell, cut at every metre so the floor faces are the checker's tiles
S.solid_grid("room", [-5.2] + [float(x) for x in range(-5, 6)] + [5.2], [-.2, 0, 4, 4.2],
             [-3.2] + [float(z) for z in range(-3, 4)] + [3.2], lambda p: not inside_room(p), face_mat)

# ceiling skylight strips and the front-wall panel: 1 cm fixtures whose faces into the room emit
sky = S.material("skylight", (.8, .8, .8), emission=(1, .93, .8), strength=4.0)
for i, x in enumerate([2.75, -2.75]):
    S.box(f"skylight_{i}", (x, 3.995, 0), (1.25, .005, 1.0), ceiling, face_mats={"-y": sky}, extras={"light": "rect"})
S.box("panel", (0, 2.0, 2.995), (2.5, 1.2, .005), walls[(0, 0, -1)],
      face_mats={"-z": S.material("panel", (.75, .74, .72), emission=(1, 1, 1), strength=2.5)}, extras={"light": "rect"})

# framed pictures, 3 cm proud of the walls: three on the back wall, one on each side wall
GILT, EBONY = (.62, .45, .15), (.05, .04, .035)
for i, (x, y, w, h, style, frame) in enumerate([(-2.6, 2.3, 1.3, .95, "rings", GILT), (0, 2.45, 1.1, 1.35, "grid", EBONY),
                                                 (2.6, 2.3, 1.3, .95, "bands", GILT)]):
    S.box(f"picture_{i}", (x, y, -3 + .015), (w / 2, h / 2, .015),
          S.material(f"picture_{i}", tex=S.Tex(f"picture_{i}", S.painting((w, h), style, frame), fit=True)))
for s, style in ((-1, "bands"), (1, "rings")):
    S.box(f"picture_side_{s:+d}", (s * (5 - .015), 2.2, 0), (.015, .6, .85),
          S.material(f"picture_side_{s:+d}", tex=S.Tex(f"picture_side_{s:+d}", S.painting((1.7, 1.2), style, EBONY), fit=True)))

# reference strip: dark plinth, seven silver spheres from mirror to rough
S.box("plinth", (0, .15, -1.5), (2.9, .15, .4), S.material("plinth", (.06, .06, .06), rough=.8))
for i, r in enumerate([0.05, 0.10, 0.20, 0.30, 0.45, 0.65, 0.90]):
    S.sphere(f"ref_{i}", (-2.4 + .8 * i, .58, -1.5), .28, S.material(f"silver_{i}", (.95, .93, .88), rough=r, metal=1.0), subdiv=4)

# pedestals and sculptures
ped = S.material("pedestal", (.82, .82, .82))
for x in (-3.8, 3.8):
    for z in (-1.6, 0.0, 1.6):
        S.box(f"pedestal_{x:+.0f}_{z:+.1f}", (x, .3, z), (.35, .3, .35), ped)
GOLD, COPPER, STEEL = (1, .78, .34), (.95, .64, .54), (.56, .57, .58)
metal = lambda n, c, r: S.material(n, c, rough=r, metal=1.0)


def torus(name, c, R, r, mat, vertical=False):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=48, minor_segments=16,
                                     location=S.B(c), rotation=(math.pi / 2, 0, 0) if vertical else (0, 0, 0))
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob


S.sphere("gold_sphere", (-3.8, .95, -1.6), .35, metal("gold_1", GOLD, .1), subdiv=4)
torus("copper_torus", (-3.8, .72, 0), .3, .12, metal("copper_3", COPPER, .3))
S.box("steel_box", (-3.8, .88, 1.6), (.28, .28, .28), metal("steel_6", STEEL, .6))
torus("steel_ring", (3.8, 1.0, -1.6), .3, .1, metal("steel_15", STEEL, .15), vertical=True)
S.box("gold_bar", (3.8, .83, 0), (.4, .23, .18), metal("gold_45", GOLD, .45))
S.sphere("copper_sphere", (3.8, .95, 1.6), .35, metal("copper_9", COPPER, .9), subdiv=4)

# movers
T1 = 2 * math.pi / .0004  # ms
w = lambda t: t * .0004
magenta = lambda t: (-2.9, 1.15 + .15 * math.sin(w(t) * 2.3), 2.0 * math.sin(w(t)))
lime = lambda t: (2.9, 1.15 + .15 * math.cos(w(t) * 1.9), -2.0 * math.sin(w(t) * .8 + 1.0))
cube = lambda t: (1.6 * math.cos(w(t) * .7), 1.75 + .2 * math.sin(w(t) * 1.3), .6 + 1.0 * math.sin(w(t) * .7))
for name, f, col, s in [("magenta", magenta, (1, .15, .7), 10.0), ("lime", lime, (.3, 1, .15), 10.0)]:
    ob = S.sphere(name, f(0), .12, S.material(name, (0, 0, 0), emission=col, strength=s), subdiv=4, extras={"light": "sphere"})
    S.key_path(ob, f, T1, step_frames=5)
cb = S.box("orange_cube", (0, 0, 0), (.16, .16, .16), S.material("orange_cube", (0, 0, 0), emission=(1, .45, .1), strength=6.0))
S.key_path(cb, cube, T1, step_frames=5)

S.orbit_camera("main", (0, .65, -1.4), 0.0, .25, 3.8)
S.probe_volume("probes", (0, 2, 0), (5.05, 2.05, 3.05))  # the room's inside
S.export(os.path.abspath(out))
