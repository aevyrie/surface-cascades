"""City: a 400 x 400 m district at 1:1 scale, the large-scale test. One frame spans centimetres (a bench's contact
shadow, a door recess) to hundreds of metres (sunlit facades bouncing colour across streets).

- Streets 16 m wide on an 80 m grid; 25 blocks of 64 x 64 m: courtyard rings (bounce-lit courtyards behind 12 m deep
  wings) and four towers split by 3 m alleys. Buildings 5-60 m tall in saturated albedos (red, yellow, teal, orange,
  white, blue), a few polished metal towers.
- A low sun (14 deg, from the west-south-west) leaves the streets mostly in shadow, lit by the sky and by bounce;
  the block row along z = 0 west of the hero street is kept low so the red facade across it is sunlit down to 2 m.
- Built from a kit: every building, facade bay and street object is a glTF mesh used by many nodes (instancing), and
  the human-scale pieces are separate small meshes (bench, steps, bollard, railing, sign, car), so a per-asset bake
  gives them their own fine voxel size. Every piece's thinnest part is at least min_thickness() of its own extent;
  the buildings and the ground are at least min_thickness() of the whole city.
- Cameras: street (the hero view: a bench and a door recess in shadow beside a sunlit red facade across the street),
  alley, courtyard, rooftop (overview across the city), and fly (animated: from the street view up to the rooftop
  view, for the perf bench). One mover: a bus driving along the hero street.

  blender -b --factory-startup --python tools/scenes/city.py -- assets/scenes/city.glb
"""
import math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S


def min_thickness(extent):
    """thinnest legal part (m) of a piece of this extent: two voxels of its per-piece field (256 along its extent)"""
    return max(2.0 * extent / 256.0, .0625)


out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc["sky"] = [.30, .40, .60]
rng = random.Random(7)
bpy = S.bpy

EXTENT = 400.0
T_CITY = min_thickness(EXTENT)  # 3.125 m: buildings, ground

# materials
pal = {
    "red": S.material("red", (.75, .10, .07)), "yellow": S.material("yellow", (.85, .68, .10)),
    "teal": S.material("teal", (.06, .52, .50)), "orange": S.material("orange", (.88, .42, .08)),
    "white": S.material("white", (.80, .79, .76)), "blue": S.material("blue", (.12, .25, .70)),
}
metals = {
    "silver": S.material("silver", (.90, .91, .93), rough=.12, metal=1.0),
    "gold": S.material("gold", (.95, .74, .36), rough=.22, metal=1.0),
    "copper": S.material("copper", (.95, .60, .46), rough=.18, metal=1.0),
}
ground_m = S.material("asphalt", (.22, .22, .23))
glass = S.material("window", (.05, .06, .07), rough=.15)
wood = S.material("bench_wood", (.45, .28, .15))
iron = S.material("iron", (.25, .25, .27), rough=.45, metal=1.0)
concrete = S.material("concrete", (.58, .57, .54))
bollard_m = S.material("bollard", (.15, .15, .16))
sign_face = S.material("sign_face", (.10, .30, .75))
car_paint = S.material("car_paint", (.05, .20, .60), rough=.35)
tyre = S.material("tyre", (.04, .04, .04))
bus_paint = S.material("bus_paint", (.90, .62, .05), rough=.5)


def stash(ob):
    """keep ob's mesh as a kit piece, out of the scene (instances place it)"""
    bpy.context.collection.objects.unlink(ob)
    return ob


def join(name, obs):
    """one mesh from several objects (their materials kept)"""
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = name
    return ob


def check(name, thinnest, extent):
    assert thinnest >= min_thickness(extent) - 1e-6, f"{name}: {thinnest} m < {min_thickness(extent)} m"


# ---- building kit: boxes standing on y = 0 (one mesh per shape and material, reused by every node that needs it)
_kit = {}


def building(w, h, d, mat):
    key = (w, h, d, mat.name)
    if key not in _kit:
        check("building", min(w, d), EXTENT)
        _kit[key] = stash(S.box(f"bldg_{w:g}x{h:g}x{d:g}_{mat.name}", (0, h / 2, 0), (w / 2, h / 2, d / 2), mat))
    return _kit[key]


def place(src, x, z, yaw=0.0, scale=1.0):
    return S.instance(src, (x, 0, z), yaw, scale)


# ---- facade bays: 4 m wide, 3.5 m tall, 0.6 m deep panels set against a facade (local: x in [-2, 2], y in [0, 3.5],
# back at z = 0 on the facade, front at z = 0.6), a window recess or a door recess
def bay(kind, mat):
    key = ("bay", kind, mat.name)
    if key in _kit:
        return _kit[key]
    if kind == "window":
        hole = ((-.7, .7), (1.0, 2.8), (.3, .6))   # 1.4 x 1.8 m, 0.3 m deep
    else:
        hole = ((-.6, .6), (0.0, 2.3), (.15, .6))  # door 1.2 x 2.3 m, 0.45 m deep
    xs, ys, zs = sorted({-2, 2, *hole[0]}), sorted({0, 3.5, *hole[1]}), sorted({0, .6, *hole[2]})
    inh = lambda p: all(hole[i][0] < p[i] < hole[i][1] for i in range(3))
    solid = lambda p: not inh(p)
    face = lambda p, d: glass if inh(p) and d == (0, 0, 1) else mat
    check(f"bay_{kind}", .15, 4.0)  # thinnest: the panel behind the door recess
    _kit[key] = stash(S.solid_grid(f"bay_{kind}_{mat.name}", xs, ys, zs, solid, face))
    return _kit[key]


def bays(face_x=None, face_z=None, out=1, along=(0, 0), rows=1, mat=None, door_at=()):
    """a row of bays on the facade plane x = face_x (or z = face_z) facing out (+1 / -1), centred every 4 m over
    along = (a0, a1), `rows` storeys; door bays at the listed along-coordinates on the ground storey"""
    n = int(round((along[1] - along[0]) / 4.0))
    for r in range(rows):
        for i in range(n):
            a = along[0] + 2 + 4 * i
            kind = "door" if r == 0 and any(abs(a - d) < 2 for d in door_at) else "window"
            src = bay(kind, mat)
            if face_x is not None:
                S.instance(src, (face_x, 3.5 * r, a), math.pi / 2 * out)
            else:
                S.instance(src, (a, 3.5 * r, face_z), 0.0 if out > 0 else math.pi)


# ---- human-scale kit (each its own mesh: a per-asset bake gives it a fine voxel size)
def kit_bench():
    t = .08
    parts = [S.box("b_seat", (0, .45, 0), (.9, t / 2, .22), wood), S.box("b_back", (0, .75, -.2), (.9, .2, t / 2), wood)]
    for x in (-.75, .75):
        parts.append(S.box("b_leg", (x, .21, 0), (t / 2, .21, .2), iron))
    check("bench", t, 1.8)
    return stash(join("bench", parts))


def kit_steps():
    parts = [S.box("s0", (0, .085, .45), (.8, .085, .15), concrete), S.box("s1", (0, .17, .15), (.8, .17, .15), concrete)]
    check("steps", .17, 1.6)
    return stash(join("steps", parts))


def kit_bollard():
    check("bollard", .2, .9)
    return stash(S.cylinder("bollard", (0, 0, 0), (0, .9, 0), .1, bollard_m, segments=16))


def kit_railing():
    t = .07
    parts = [S.box("r_top", (0, 1.0, 0), (2.0, t / 2, t / 2), iron), S.box("r_mid", (0, .5, 0), (2.0, t / 2, t / 2), iron)]
    for x in (-1.95, -.65, .65, 1.95):
        parts.append(S.box("r_post", (x, .5, 0), (t / 2, .5, t / 2), iron))
    check("railing", t, 4.0)
    return stash(join("railing", parts))


def kit_sign():
    parts = [S.box("g_post", (0, 1.2, 0), (.04, 1.2, .04), iron), S.box("g_panel", (0, 2.3, .08), (.45, .3, .035), sign_face)]
    check("sign", .07, 2.6)
    return stash(join("sign", parts))


def kit_car():
    parts = [S.box("c_body", (0, .6, 0), (2.15, .3, .88), car_paint), S.box("c_cabin", (-.2, 1.15, 0), (1.1, .27, .78), car_paint)]
    for x in (-1.35, 1.35):
        for z in (-.8, .8):
            parts.append(S.box("c_wheel", (x, .32, z), (.32, .32, .12), tyre))
    check("car", .24, 4.3)
    return stash(join("car", parts))


bench, steps, bollard, railing, sign, car = kit_bench(), kit_steps(), kit_bollard(), kit_railing(), kit_sign(), kit_car()

# ---- ground: one slab under the whole city
check("ground", 4.0, EXTENT)
S.box("ground", (0, -2.0, 0), (EXTENT / 2, 2.0, EXTENT / 2), ground_m)

# ---- blocks: centres on the 80 m grid, 64 m square
CENTRES = [-160, -80, 0, 80, 160]
HEIGHTS = [5, 8, 12, 18, 25, 35, 45, 60]
COLS = list(pal)


def ring(cx, cz, h, cols, gap_east=False):
    """courtyard ring: wings 12 m deep around a 40 x 40 m courtyard; h, cols: (north, south, west, east)"""
    hn, hs, hw, he = h
    cn, cs, cw, ce = (pal[c] for c in cols)
    place(building(64, hn, 12, cn), cx, cz - 26)
    place(building(64, hs, 12, cs), cx, cz + 26)
    place(building(12, hw, 40, cw), cx - 26, cz)
    if gap_east:  # a 5 m entrance from the east street
        place(building(12, he, 17.5, ce), cx + 26, cz - 11.25)
        place(building(12, he, 17.5, ce), cx + 26, cz + 11.25)
    else:
        place(building(12, he, 40, ce), cx + 26, cz)


def towers(cx, cz, spec):
    """four towers split by 3 m alleys; spec: [(height, colour or metal name, scale)] for NW, NE, SW, SE"""
    for (h, c, s), (sx, sz) in zip(spec, [(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        m = pal.get(c) or metals[c]
        w = 30.5
        # scaled towers shrink toward the block's outer corner, widening the alleys
        off = 16.75 + (1 - s) * w / 2
        place(building(w, h, w, m), cx + sx * off, cz + sz * off, scale=s)


# blocks on the sun's path to the red facade (towards (-0.94, 0.25, 0.23) from (48, 2, 16)) stay low
LOW = [(-80, 80), (-160, 80)]
for bx in CENTRES:
    for bz in CENTRES:
        if (bx, bz) in [(0, 0), (80, 0), (-80, 0)]:
            continue
        hs = HEIGHTS[:4] if (bx, bz) in LOW else HEIGHTS
        if rng.random() < .45:
            h = tuple(rng.choice(hs[1:6]) for _ in range(4))
            ring(bx, bz, h, [rng.choice(COLS) for _ in range(4)])
        else:
            spec = []
            for _ in range(4):
                c = rng.choice(COLS + (["silver", "gold", "copper"] if rng.random() < .15 else []))
                spec.append((rng.choice(hs), c, rng.choice([1.0, 1.0, .9, .8])))
            towers(bx, bz, spec)

# hero blocks. West of the hero street (x = 40) the row is low, so the red facade across the street is sunlit.
ring(0, 0, (12, 10, 8, 6), ["yellow", "teal", "blue", "white"], gap_east=True)  # the courtyard; entrance at x = 32
ring(-80, 0, (10, 8, 12, 10), ["orange", "white", "teal", "yellow"])
towers(80, 0, [(25, "orange", 1.0), (60, "silver", 1.0), (40, "red", 1.0), (15, "teal", 1.0)])

# ---- near detail: the street view (hero street x in [32, 48], camera looking down -z)
# west side: the courtyard ring's low white east wing (facade x = 32), bays with a door, a bench and steps
bays(face_x=32, out=1, along=(-30.5, -2.5), mat=pal["white"], door_at=(-20.5,))
bays(face_x=32, out=1, along=(2.5, 30.5), mat=pal["white"], door_at=(8.5,))
S.instance(steps, (32.6, 0, 8.5), math.pi / 2)
S.instance(bench, (33.1, 0, 5.6), math.pi / 2)
S.instance(bench, (33.1, 0, 15.6), math.pi / 2)
for z in range(-24, 34, 4):
    if abs(z) > 3:
        S.instance(bollard, (35.2, 0, z))
S.instance(sign, (35.4, 0, 19), math.pi / 2)
S.instance(railing, (34.6, 0, -8), math.pi / 2)
# east side: the red tower (facade x = 48, z in [1.5, 32]), two storeys of bays; a parked car
bays(face_x=48, out=-1, along=(1.5, 29.5), rows=2, mat=pal["red"], door_at=(15.5,))
S.instance(car, (45.6, 0, 6), math.pi / 2)
# alley (x-alley of the tower block, z in [-1.5, 1.5]): steps and door on the red tower, railing, sign, bollards
bays(face_z=1.5, out=-1, along=(50, 58), mat=pal["red"], door_at=(56,))
S.instance(steps, (56, 0, .9), math.pi)
S.instance(railing, (60, 0, -1.2))
S.instance(sign, (52, 0, -1.25), 0.0)
for z in (-.9, .9):
    S.instance(bollard, (48.6, 0, z))
# courtyard (x, z in [-20, 20]): benches along the shaded west wing, a door, bollards at the entrance
bays(face_x=-20, out=1, along=(-10, 10), mat=pal["blue"], door_at=(0,))
S.instance(steps, (-19.4, 0, 0), math.pi / 2)
for z in (-6, 6):
    S.instance(bench, (-18.9, 0, z), math.pi / 2)
S.instance(bench, (0, 0, 0), 0.0)
for z in (-1.5, 1.5):
    S.instance(bollard, (31, 0, z))

# ---- the bus (mover): along the hero street's southbound lane, 10 m/s, from z = -30 at 0 s
bus = S.box("bus", (0, 0, 0), (1.25, 1.5, 5.5), bus_paint)
bus.data.transform(S.Matrix.Translation((0, 0, 1.5 + .3)))  # wheels' clearance: body from 0.3 m to 3.3 m
check("bus", 2.5, 11.0)
BUS_T = 22000.0
S.key_path(bus, lambda t: (42.0, 0.0, -30.0 + 10.0 * t / 1000.0), BUS_T, step_frames=50)

# ---- sun and cameras
S.sun("sun", (-.94, .25, .23), (30.0, 26.0, 21.0))
FAR = 1000.0
STREET = ((35.8, 1.5, 13.0), (40.5, 2.6, -14.0))
ROOF = ((40.0, 78.0, 70.0), (-40.0, 0.0, -90.0))
S.camera("street", *STREET, far=FAR)
S.camera("alley", (46.5, 1.7, 0.0), (75.0, 3.0, -.5), far=FAR)
S.camera("courtyard", (-6.0, 1.6, 9.0), (-20.0, 1.8, 1.0), far=FAR)
S.camera("rooftop", *ROOF, far=FAR)

# fly-through: street view up to the rooftop view over 10 s (smoothstep), keyed every 0.1 s
fly = S.camera("fly", *STREET, far=FAR)
fly.rotation_mode = "QUATERNION"
FLY_T = 10000.0
n = int(FLY_T * S.FPS / 1000)
for f in range(0, n + 1, 10):
    u = f / n
    u = u * u * (3 - 2 * u)
    lerp = lambda a, b: tuple(a[i] + (b[i] - a[i]) * u for i in range(3))
    m = S.look_at(lerp(STREET[0], ROOF[0]), lerp(STREET[1], ROOF[1]))
    fly.location = m.to_translation()
    fly.rotation_quaternion = m.to_quaternion()
    fly.keyframe_insert("location", frame=f)
    fly.keyframe_insert("rotation_quaternion", frame=f)
sc.frame_start, sc.frame_end = 0, int(max(BUS_T, FLY_T) * S.FPS / 1000)
S.export(os.path.abspath(out))
