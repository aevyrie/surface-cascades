"""House: a two-storey interior (10 x 6 x 6 m) for multi-bounce light through doorways. Room A (x < 4) is double
height with a mezzanine and the only two windows (south, -z): sun and sky reach the rest of the house only by bouncing
through A. B (x 4..7) holds the stairs, with a door that swings shut and open (animated); C (x > 7, ground floor) has a
sealed white closet that must stay black; E is the purple upper room, where a lamp (a sphere light) drifts about.

Every wall, slab and the door are at least min_thickness() thick (scene_lib): the thinnest walls and the door are
0.13 m, over the level-0 probe spacing (0.125 m, scene extras "probe_spacing"). The
railings' posts and rails are thinner, but separate no light from a receiver. The sky is uniform: the mean of a
blue gradient above the horizon and a dim brown below it.

  blender -b --factory-startup --python tools/scenes/house.py -- assets/scenes/house.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc["sky"] = [.36, .45, .63]
sc["probe_spacing"] = .125
TH = .065  # half thickness of the thinnest walls and the door
assert 2 * TH >= S.min_thickness(10.5, sc["probe_spacing"])

_mats = {}


def mat(c, rough=1.0, metal=0.0):
    k = (tuple(c), rough, metal)
    if k not in _mats:
        _mats[k] = S.material("m%d_" % len(_mats) + "_".join("%.2f" % x for x in c), tuple(c), rough=rough, metal=metal)
    return _mats[k]


def inb(p, c, h):
    return all(abs(p[i] - c[i]) < h[i] for i in range(3))


BOXES = []  # every box of the structure: (centre, half), for the grid's cuts


def bx(c, h):
    BOXES.append((c, h))
    return (c, h)


OUTER, INNER = bx((5, 3, 3), (5.25, 3.25, 3.25)), bx((5, 3, 3), (5, 3, 3))
WINDOWS = [bx((2, 1.65, -.1), (1.2, .95, .4)), bx((2, 4.4, -.1), (1.2, .8, .4))]
SLAB = bx((5, 3, 3), (5, .1, 3))
SLAB_HOLES = [bx((1.95, 3, 1.75), (1.95, .5, 1.75)), bx((4.8, 3, 2.3), (.7, .5, 2.2))]
# interior walls, each with its doorway
WALLS = [(bx((4, 1.5, 3), (.1, 1.5, 3)), bx((4, 1.05, 5.45), (.3, 1.05, .5))),
         (bx((4, 4.5, 3), (.2, 1.5, 3)), bx((4, 4.15, 4.7), (.4, 1.05, .5))),
         (bx((7, 1.5, 3), (TH, 1.5, 3)), bx((7, 1.05, 1.5), (.2, 1.05, .5))),
         (bx((7, 4.5, 3), (.08, 1.5, 3)), bx((7, 4.15, 4.5), (.2, 1.05, .5)))]
CLOSET = [bx((8.5, 1.5, 5.0), (TH, 1.5, 1.0)), bx((9.25, 1.5, 4.0), (.75, 1.5, TH))]


def solid(p):
    if inb(p, *OUTER) and not inb(p, *INNER) and not any(inb(p, *w) for w in WINDOWS):
        return True
    if inb(p, *SLAB) and not any(inb(p, *h) for h in SLAB_HOLES):
        return True
    if any(inb(p, *w) and not inb(p, *d) for w, d in WALLS):
        return True
    return any(inb(p, *c) for c in CLOSET)


def in_closet(p):
    return p[0] > 8.49 and p[2] > 3.99 and p[1] < 3


def room_col(p):
    up = p[1] > 3.05
    if p[0] < 4: return (.8, .78, .72)                       # A / mezzanine: warm white
    if p[0] < 7: return (.8, .68, .2) if up else (.2, .6, .25)  # B: green below, yellow landing
    if up: return (.5, .25, .6)                              # E: purple
    if in_closet(p): return (.8, .8, .8)                     # closet: white (shows leaks)
    return (.2, .3, .75)                                     # C: blue


def floor_col(p):
    if p[0] < 4: return (.75, .45, .2)                       # orange wood
    if p[0] < 7: return (.5, .5, .5)                         # grey
    if p[1] < 3 and not in_closet(p): return (.7, .1, .1)    # red carpet in C
    return (.7, .6, .45)                                     # light wood (E, closet)


black = mat((0, 0, 0))


def face_mat(p, d):
    if not inb(p, *OUTER) or not (inb(p, *INNER) or any(inb(p, *w) for w in WINDOWS)):
        return black  # outside, roof (window reveals take the room's colour)
    if d == (0, 1, 0):
        return mat(floor_col(p), rough=.6)
    if d == (0, -1, 0):
        return mat((.8, .8, .8))
    return mat(room_col(p))


def cuts(axis, extra=()):
    s = set(extra)
    for c, h in BOXES:
        s.add(round(c[axis] - h[axis], 4))
        s.add(round(c[axis] + h[axis], 4))
    return sorted(s)


S.solid_grid("structure", cuts(0), cuts(1), cuts(2), solid, face_mat)

# stairs: 12 steps up along +z in B, 1/3 m run, 0.25 m rise
RUN, RISE = 1 / 3, .25
steps = [((4.75, (i + 1) * RISE / 2, .5 + (i + .5) * RUN), (.6, (i + 1) * RISE / 2, RUN / 2)) for i in range(12)]
S.solid_grid("stairs", [4.15, 5.35], sorted({0.0} | {(i + 1) * RISE for i in range(12)}),
             [.5 + i * RUN for i in range(13)], lambda p: any(inb(p, c, h) for c, h in steps),
             lambda p, d: mat((.55, .32, .15), rough=.5))

# railings: mezzanine edge (top rail + posts), stairwell edge
rail = mat((.9, .9, .9), rough=.3, metal=1.0)
S.box("rail_mezzanine", (1.95, 4.0, 3.53), (1.95, .03, .03), rail)
for k in range(6):
    S.box(f"rail_post_{k}", (.325 + .65 * k, 3.55, 3.53), (.02, .45, .02), rail)
S.box("rail_stairwell", (5.53, 4.0, 2.3), (.03, .03, 2.2), rail)

# furniture: sofa under the overhang, gold sphere in the sun, table in C, bed in E
sofa = mat((.1, .55, .55))
S.box("sofa_seat", (2.2, .25, 5.4), (.9, .25, .4), sofa)
S.box("sofa_back", (2.2, .6, 5.75), (.9, .35, .08), sofa)
S.sphere("gold_sphere", (1.0, .35, 2.5), .35, mat((1, .78, .34), rough=.3, metal=1.0), subdiv=4)
table = mat((.85, .85, .85))
S.box("table_top", (8.2, .76, 1.5), (.6, .04, .4), table)
S.box("table_leg", (8.2, .38, 1.5), (.08, .38, .08), table)
S.box("bed", (8.9, 3.35, 1.4), (.9, .25, 1.0), mat((.85, .8, .3)))

# the door, hinged at (4, 0, 5.95): angle a = 0 closes the doorway (door along -z), pi/2 lies open along +x in B
door = S.box("door", (.5, 1.04, 0), (.48, 1.03, TH), mat((.6, .35, .15), rough=.7))
door.location = S.B((4, 0, 5.95))
T_DOOR = 2 * math.pi / .0006


def door_angle(t):
    c = .5 - .5 * math.cos(t * .0006)
    return math.pi / 2 * c * c * (3 - 2 * c)


S.bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
n = int(T_DOOR * S.FPS / 1000)
for f in range(0, n + 1, 2):
    door.rotation_euler = (0, 0, math.pi / 2 - door_angle(1000 * f / S.FPS))
    door.keyframe_insert("rotation_euler", frame=f)

# lamp: a sphere light drifting through E
lamp_pos = lambda t: (8.5 + .9 * math.cos(t * .0005), 4.6 + .3 * math.sin(t * .0005 * 1.3), 3.2 + 1.5 * math.sin(t * .0005))
lamp = S.sphere("lamp", lamp_pos(0), .12, S.material("lamp", (0, 0, 0), emission=(1, .7, .35), strength=14.0),
                subdiv=4, extras={"light": "sphere"})
S.key_path(lamp, lamp_pos, 2 * math.pi / .0005, step_frames=5)
sc.frame_end = int(max(T_DOOR, 2 * math.pi / .0005) * S.FPS / 1000)

S.sun("sun", (-.35, .6, -.72), (9.0, 8.2, 6.8))
S.orbit_camera("main", (2.2, 1.6, 3.15), .35, .15, 2.6)  # eye inside room A, clear of the doorway
grow = lambda h: tuple(x + .05 for x in h)
S.probe_volume("probes", INNER[0], grow(INNER[1]))  # the house's inside and the windows' reveals
for i, (c, h) in enumerate(WINDOWS):
    S.probe_volume(f"probes_window_{i}", c, grow(h))
S.export(os.path.abspath(out))
