"""Zoo: a hall of numbered test stations, one lighting case per station (after Unreal's Content Examples maps).

A 30 m hall (x from 0.3 to 30.1, 3.2 m wide, 3.5 m high) with 13 bays of 4 x 4 x 3.5 m, alternating north (z < 0) and
south (z > 0) and staggered so no two portals face each other. Each bay is closed apart from a 1.6 x 2.6 m portal
onto the hall, so cases don't light each other. Above each portal a placard carries the station's number and title
(text converted to mesh), and the number is set into the hall floor. The architecture is plain grey and white; the
hall is lit modestly by emissive ceiling panels (not tagged as lights: indirect only), so each bay's own light
dominates it.

  1 Geometry   1.1 Concave corners, 1.2 Contact, 1.3 Convex edges, 1.4 Thin walls, 1.5 Fine detail
  2 Light      2.1 Colour bleeding, 2.2 Penumbrae, 2.3 Sun and sky, 2.4 Glossy and metal, 2.5 Emissive surfaces, 2.6 Cove
  3 Motion     3.1 Movers, 3.2 Skinned character (character.py's, walking on a plinth)

Lights: the renderer takes at most 4 rect and 8 sphere lights, which the stations share (one each; 2.2 has one of
each, 2.5's emitter and the hall panels are untagged). The sun reaches only 2.3, through its window; the outer
faces of the block are black. The level-0 probe spacing is 0.125 m (scene extras "probe_spacing"), so every
occluder is at least min_thickness() of it, 0.16 m, thick; 1.4's partition is exactly that thick, and 1.5's slats,
steps and railing are deliberately finer (the case it tests), as are 3.2's character's limbs (character.py: thick
enough for the default 0.0625 m spacing; free-standing, they enclose no light). Probe volumes cover the hall, the bays, the portals and
2.3's window.

Cameras: 0-hall (down the hall from the west end), one per station named by its number (1.1-corners, ...: inside the
portal, looking at the case) and fly (animated: a 30 s walk down the hall, turning to each portal it passes). Each
carries its room (a bay, or the hall for 0-hall and fly), which the orbit camera turns about.

  blender -b --factory-startup --python tools/scenes/zoo.py -- assets/scenes/zoo.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S
import character

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc["sky"] = [.25, .32, .45]
sc["probe_spacing"] = .125
bpy = S.bpy

# ---- layout (y-up, metres)
HW, W, OW, D, BW, H = 1.6, .3, .4, 4.0, 4.0, 3.5  # hall half width, wall, outer wall, bay depth, bay width, height
PITCH = BW + W                                     # along one side
X0, X1 = .3, .3 + 6 * PITCH + BW                   # hall x range (7 north bays)
BOUNDS = ((X0 - OW, X1 + OW), (-OW, H + OW), (-(HW + W + D + OW), HW + W + D + OW))
T = S.min_thickness(sc["probe_spacing"])
assert W >= T

STATIONS = [  # number, camera slug, placard title
    ("1.1", "corners", "Concave corners"), ("1.2", "contact", "Contact"), ("1.3", "convex", "Convex edges"),
    ("1.4", "leaks", "Thin walls"), ("1.5", "detail", "Fine detail"), ("2.1", "bleed", "Colour bleeding"),
    ("2.2", "penumbra", "Penumbrae"), ("2.3", "sun", "Sun and sky"), ("2.4", "glossy", "Glossy and metal"),
    ("2.5", "emissive", "Emissive surfaces"), ("2.6", "cove", "Cove"), ("3.1", "movers", "Movers"),
    ("3.2", "character", "Skinned character"),
]


class Bay:
    def __init__(self, k):
        self.num, self.slug, self.title = STATIONS[k]
        self.s = -1 if k % 2 == 0 else 1                      # side: -1 north, +1 south
        self.x0 = X0 + (k // 2) * PITCH + (0 if self.s < 0 else PITCH / 2)
        self.xc = self.x0 + BW / 2
        self.zw = self.s * (HW + W)                           # bay face of the hall wall
        self.zb = self.s * (HW + W + D)                       # back wall face
        self.zc = (self.zw + self.zb) / 2

    def z(self, depth):
        """z at a depth (m) into the bay from its hall wall"""
        return self.zw + self.s * depth

    def box(self):
        return ((self.x0, self.x0 + BW), (0, H), tuple(sorted((self.zw, self.zb))))


BAYS = [Bay(k) for k in range(len(STATIONS))]
B = {b.slug: b for b in BAYS}

# ---- materials: neutral architecture, each case's own colours
black = S.material("exterior", (0, 0, 0))
# the hall: painted panelling and a chequered stone floor; the bays: a pale tile floor; 2.1's walls with seams
hall_wall = S.material("hall_wall", tex=S.Tex("hall_panelled", S.wainscot(
    S.solid((.6, .6, .6)), (.55, .55, .54), (.35, .35, .34), (.62, .62, .6), (.15, .14, .13)), (.5, 3.5)))
hall_ceiling = S.material("hall_ceiling", (.6, .6, .6))
hall_floor = S.material("hall_floor", tex=S.Tex("hall_tiles", *S.tiles([(.33, .32, .3), (.26, .26, .25)], (.18, .18, .17), .5, 2)))
white = S.material("white", (.75, .75, .75))
grey_floor = S.material("grey_floor", tex=S.Tex("bay_tiles", *S.tiles([(.47, .47, .46), (.43, .43, .42)], (.3, .3, .3), .4, 5)))
dark = S.material("dark_grey", (.45, .45, .45))
cove_white = S.material("cove_white", (.9, .9, .9))
red = S.material("red", tex=S.Tex("red_seams", S.panel_lines((.75, .06, .05), (.6, .05, .04), .5), (.5, 3.5)))
green = S.material("green", tex=S.Tex("green_seams", S.panel_lines((.08, .6, .1), (.06, .48, .08), .5), (.5, 3.5)))
placard = S.material("placard", (.06, .06, .06))
letters = S.material("letters", (.85, .85, .85))
stripe = S.material("stripe", (.04, .04, .04))


def rect_light(name, c, hx, hz, radiance, col=(1, .95, .85)):
    """a ceiling panel at (c.x, c.z) emitting downward"""
    S.box(name, (c[0], H - .01, c[1]), (hx, .01, hz), white,
          face_mats={"-y": S.material(name, (.75, .75, .75), emission=col, strength=radiance)}, extras={"light": "rect"})


def sphere_light(name, c, r, radiance, col=(1, .95, .85)):
    return S.sphere(name, c, r, S.material(name, (0, 0, 0), emission=col, strength=radiance), subdiv=4, extras={"light": "sphere"})


# ---- the block: hall, bays, portals, the 2.3 window and the partitions inside bays, as one closed mesh
def inside(p, bx):
    return all(bx[i][0] < p[i] < bx[i][1] for i in range(3))


def centre_half(bx, grow=0.0):
    """a box of (lo, hi) ranges as (center, half extents), grown by grow on every side"""
    return tuple((a + b) / 2 for a, b in bx), tuple((b - a) / 2 + grow for a, b in bx)


HALL = ((X0, X1), (0, H), (-HW, HW))
PORTALS = [((b.xc - .8, b.xc + .8), (0, 2.6), tuple(sorted((b.s * HW, b.zw)))) for b in BAYS]
SUN_B = B["sun"]
WINDOW = ((SUN_B.xc - .6, SUN_B.xc + .6), (1.0, 2.4), tuple(sorted((SUN_B.zb, SUN_B.zb + SUN_B.s * OW))))
LEAK_B, PEN_B, MOV_B = B["leaks"], B["penumbra"], B["movers"]
# 1.4: a partition of exactly the minimum thickness 2.6 m into the bay; the closed room behind it holds a bright light
LEAK_WALL = ((LEAK_B.x0, LEAK_B.x0 + BW), (0, H), tuple(sorted((LEAK_B.z(2.6), LEAK_B.z(2.6 + T)))))
# 2.2: a partition splitting the bay into an area-light half and a sphere-light half, open for 1 m at the front
PEN_WALL = ((PEN_B.xc - .15, PEN_B.xc + .15), (0, H), tuple(sorted((PEN_B.z(1.0), PEN_B.zb))))
# 3.1: a partition with a doorway (the sliding door's) between the front and a back room
MOV_WALL = ((MOV_B.x0, MOV_B.x0 + BW), (0, H), tuple(sorted((MOV_B.z(2.6), MOV_B.z(2.9)))))
MOV_DOOR = ((MOV_B.xc - .55, MOV_B.xc + .55), (0, 2.25), MOV_WALL[2])
CAVITIES = [HALL] + [b.box() for b in BAYS] + PORTALS + [WINDOW]
WALLS = [LEAK_WALL, PEN_WALL, MOV_WALL]


def solid(p):
    if any(inside(p, w) for w in WALLS) and not inside(p, MOV_DOOR):
        return True
    return not any(inside(p, c) for c in CAVITIES)


def bay_of(p):
    return next((b for b in BAYS if inside(p, b.box())), None)


def face_mat(p, d):
    floor, ceiling = d == (0, 1, 0), d == (0, -1, 0)
    if inside(p, HALL) or any(inside(p, q) for q in PORTALS):
        return hall_floor if floor else hall_ceiling if ceiling else hall_wall
    b = bay_of(p) or (SUN_B if inside(p, WINDOW) else None)
    if b is None:
        return black  # outside the block
    if b.slug == "corners":
        return white
    if b.slug == "cove":
        return cove_white
    if b.slug == "emissive":
        return dark
    if b.slug == "bleed" and d[0] != 0:
        return red if d == (1, 0, 0) else green
    return grey_floor if floor else white


cuts = set()
for bx in CAVITIES + WALLS + [MOV_DOOR] + [BOUNDS]:
    for i, ax in enumerate(bx):
        for v in ax:
            cuts.add((i, round(v, 5)))
xs, ys, zs = (sorted(v for i, v in cuts if i == a) for a in range(3))
S.solid_grid("block", xs, ys, zs, solid, face_mat)


# ---- labels: text converted to mesh
def text(name, body, pos, size, depth, mat, rot):
    """centred text, extruded depth, at y-up pos; rot: Blender rotation matrix of the text's frame (text in local xy,
    facing local +z)"""
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.size, cu.extrude = body, size, depth / 2
    cu.align_x, cu.align_y = "CENTER", "CENTER"
    cu.resolution_u = 2  # coarse curves: a few thousand triangles per label
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    ob.matrix_world = S.Matrix.Translation(S.B(pos)) @ rot
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    me.materials.clear()
    me.materials.append(mat)
    mo = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(mo)
    mo.matrix_world = ob.matrix_world.copy()
    bpy.data.objects.remove(ob)
    return mo


RX = S.Matrix.Rotation(math.pi / 2, 4, "X")   # text upright, facing +z (y-up)
RZ = S.Matrix.Rotation(math.pi, 4, "Z")
for b in BAYS:
    face = b.s * HW                           # hall face of the wall, facing the hall (-s z)
    up = RX if b.s < 0 else RZ @ RX
    S.box(f"placard_{b.num}", (b.xc, 3.0, face - b.s * .02), (1.6, .25, .02), placard)
    text(f"label_{b.num}", f"{b.num}  {b.title}", (b.xc, 3.0, face - b.s * .045), .2, .01, letters, up)
    # the number on the hall floor in front of the portal, readable facing the bay
    text(f"floor_{b.num}", b.num, (b.xc, .005, b.s * .75), .7, .01, letters, S.Matrix.Identity(4) if b.s < 0 else RZ)

# ---- hall: emissive ceiling panels between stations (indirect light only)
hall_em = S.material("hall_panel", (.75, .75, .75), emission=(1, .95, .85), strength=3.0)
for i in range(7):
    S.box(f"hall_panel_{i}", (X0 + 2.15 + PITCH * i + 1.075, H - .02, 0), (.2, .02, .6), hall_wall, face_mats={"-y": hall_em})

# ---- 1.1 concave corners: a white room with a block in its back corner (three-way corners)
b = B["corners"]
rect_light("light_1.1", (b.xc, b.zc), .5, .5, 5.0)
S.box("corner_block", (b.x0 + .6, .45, b.zb - b.s * .6), (.6, .45, .6), white)
S.box("corner_step", (b.x0 + .3, 1.05, b.zb - b.s * .3), (.3, .15, .3), white)

# ---- 1.2 contact: a sphere resting on the floor, a box, a square pillar floor to ceiling
b = B["contact"]
rect_light("light_1.2", (b.xc, b.zc), .5, .5, 5.0)
S.sphere("contact_sphere", (b.xc - 1.0, .45, b.zc - b.s * .3), .45, white, subdiv=4)
S.box("contact_box", (b.xc + .9, .3, b.zc - b.s * .4), (.3, .3, .3), white, rot_y=.4)
S.box("contact_pillar", (b.xc, H / 2, b.z(3.0)), (.2, H / 2, .2), white)

# ---- 1.3 convex edges: a thick-walled hollow box with a window, seen from outside
b = B["convex"]
c = (b.xc, b.zc + .2 * b.s)
hb = ((c[0] - .9, c[0] + .9), (0, 1.4), (c[1] - .9, c[1] + .9))
hole = ((c[0] - .6, c[0] + .6), (.3, 1.1), (c[1] - .6, c[1] + .6))
win = ((c[0] - .35, c[0] + .35), (.45, 1.0), (c[1] - .9, c[1] - .6) if b.s > 0 else (c[1] + .6, c[1] + .9))
cut3 = [sorted({*hb[i], *hole[i], *win[i]}) for i in range(3)]
S.solid_grid("convex_box", *cut3, lambda p: not (inside(p, hole) or inside(p, win)), lambda p, d: white)
sphere_light("light_1.3", (b.xc - 1.2, 2.9, b.z(.9)), .1, 30.0)

# ---- 1.4 thin walls: the partition (in the block) and the bright light in the closed room behind it
b = LEAK_B
sphere_light("light_1.4", (b.xc, 1.6, b.z((2.6 + T + D) / 2)), .12, 300.0)

# ---- 1.5 fine detail: a slatted bench, steps and a railing (cm-scale parts) beside the bay's walls
b = B["detail"]
sphere_light("light_1.5", (b.xc + .8, 3.0, b.z(1.4)), .1, 30.0)
wood = S.material("wood", (.55, .4, .28))
iron = S.material("iron", (.3, .3, .32), rough=.5, metal=1.0)
bz = b.z(2.9)
for i in range(5):  # seat slats 7 cm wide, 3.5 cm thick, 2 cm gaps
    S.box(f"bench_slat_{i}", (b.xc - .5, .45, bz + b.s * (-.18 + .09 * i)), (.8, .0175, .035), wood)
for i in range(3):  # back slats
    S.box(f"bench_back_{i}", (b.xc - .5, .6 + .1 * i, bz + b.s * .24), (.8, .035, .0175), wood)
for dx in (-.7, .7):
    S.box("bench_leg", (b.xc - .5 + dx, .215, bz), (.025, .215, .22), iron)
for i in range(3):  # steps: 17 cm rise, 28 cm run, against the west wall
    S.box(f"step_{i}", (b.x0 + .5, .085 * (i + 1), b.z(3.0) - b.s * .28 * i), (.5, .085 * (i + 1), .14), white)
rx = b.x0 + BW - .5
for i in range(13):  # railing along the east side: 2.5 cm balusters every 12 cm, 4 cm top rail
    S.box(f"baluster_{i}", (rx, .5, b.z(1.8 + .12 * i)), (.0125, .5, .0125), iron)
S.box("rail", (rx, 1.02, b.z(1.8 + .72)), (.02, .02, .76), iron)

# ---- 2.1 colour bleeding: red and green walls (in the block) facing a white box and sphere
b = B["bleed"]
rect_light("light_2.1", (b.xc, b.zc), .5, .5, 5.0)
S.box("bleed_box", (b.xc + .5, .4, b.zc + b.s * .4), (.4, .4, .4), white, rot_y=.3)
S.sphere("bleed_sphere", (b.xc - .7, .4, b.zc - b.s * .3), .4, white, subdiv=4)

# ---- 2.2 penumbrae: plates at three heights under an area light (west half) and a small sphere light (east half)
b = PEN_B
xw, xe = (b.x0 + b.xc - .15) / 2, (b.xc + .15 + b.x0 + BW) / 2
zl = b.z(2.4)
rect_light("light_2.2_area", (xw, zl), .3, .3, 12.0)
sphere_light("light_2.2_sphere", (xe, 3.3, zl), .04, 215.0)
for x, half in ((xw, "area"), (xe, "sphere")):
    for i, (y, dz) in enumerate(((.25, -1.0), (.9, 0.0), (1.7, 1.0))):
        S.box(f"plate_{half}_{i}", (x, y + T / 2, zl + b.s * dz), (.18, T / 2, .18), white)

# ---- 2.3 sun and sky through a window (in the block): a sunlit patch on the floor, a box in the shade
b = SUN_B
S.sun("sun", (.3, .64, .71 * b.s), (30.0, 26.0, 21.0))
S.box("sun_box", (b.x0 + .5, .35, b.z(1.0)), (.35, .35, .35), white)

# ---- 2.4 glossy and metal: spheres at roughness 0.05-0.6, metal (front) and dielectric (back), dark stripes behind
b = B["glossy"]
sphere_light("light_2.4", (b.xc, 3.0, b.z(1.0)), .1, 40.0)
for i, r in enumerate((.05, .15, .3, .45, .6)):
    x = b.xc + .7 * (i - 2)
    S.sphere(f"metal_{r:g}", (x, .22, b.z(2.0)), .22, S.material(f"metal_{r:g}", (.9, .9, .92), rough=r, metal=1.0), subdiv=4)
    S.sphere(f"dielectric_{r:g}", (x, .22, b.z(3.0)), .22, S.material(f"dielectric_{r:g}", (.7, .7, .7), rough=r), subdiv=4)
for i in range(4):
    S.box(f"stripe_{i}", (b.x0 + .5 + 1.0 * i + .25, 1.6, b.zb - b.s * .12), (.25, 1.4, .12), stripe)

# ---- 2.5 emissive surfaces: a small bright panel (not a tagged light) in a dark bay
b = B["emissive"]
em = S.material("emissive_panel", (.75, .75, .75), emission=(1, .9, .7), strength=20.0)
S.box("emissive_panel", (b.xc, 1.6, b.zb - b.s * .03), (.25, .25, .03), dark, face_mats={"-z" if b.s > 0 else "+z": em})
S.box("emissive_box", (b.xc + 1.0, .4, b.zc), (.4, .4, .4), dark)
S.sphere("emissive_sphere", (b.xc - 1.0, .35, b.zc - b.s * .3), .35, dark, subdiv=4)

# ---- 2.6 cove: a high-albedo bay lit only by the ceiling's bounce (a light behind a lip on a high shelf)
b = B["cove"]
S.box("cove_shelf", (b.xc, 2.9, b.zb - b.s * .25), (BW / 2, .13, .25), cove_white)
S.box("cove_lip", (b.xc, 3.18, b.zb - b.s * .37), (BW / 2, .15, .13), cove_white)
sphere_light("light_2.6", (b.xc, 3.12, b.zb - b.s * .14), .07, 260.0)
S.sphere("cove_sphere", (b.xc - .9, .45, b.zc), .45, cove_white, subdiv=4)
S.box("cove_box", (b.xc + .9, .5, b.zc + b.s * .5), (.4, .5, .4), cove_white)

# ---- 3.1 movers: a sliding door in the partition and a sphere light circling a pillar
b = MOV_B
FLY_T = 30000.0


def hold_ramp(s, hold, ramp):
    u = s % (2 * (hold + ramp))
    f = 0 if u < hold else (u - hold) / ramp if u < hold + ramp else 1 if u < 2 * hold + ramp else 1 - (u - 2 * hold - ramp) / ramp
    return f * f * (3 - 2 * f)


door = S.box("door", (0, 0, 0), (.6, 1.125, .13), S.material("door", (.7, .68, .65)))
dz = b.z(2.6) - b.s * (.13 + .01)
# open (west of the doorway) at rest; closes after 3 s, 2 s slides, 3 s holds
S.key_path(door, lambda t: (b.xc - 1.2 * (1 - hold_ramp(t / 1000, 3.0, 2.0)), 1.125, dz), FLY_T, step_frames=5)
S.box("mover_pillar", (b.xc, H / 2, b.z(1.3)), (.2, H / 2, .2), white)
lp = lambda t: (b.xc + .8 * math.cos(t * 2 * math.pi / 7500), 2.0, b.z(1.3) + .8 * math.sin(t * 2 * math.pi / 7500))
lamp = sphere_light("light_3.1", lp(0), .1, 40.0)
S.key_path(lamp, lp, FLY_T, step_frames=2)

# ---- 3.2 skinned character: walking in place on a plinth, side on to the portal
b = B["character"]
sphere_light("light_3.2", (b.xc + 1.0, 3.0, b.z(1.2)), .1, 30.0)
S.cylinder("character_plinth", (b.xc, 0, b.zc), (b.xc, .1, b.zc), .6, grey_floor)
character.add((b.xc, .1, b.zc), math.radians(90))

# ---- cameras: 0-hall first (the scene's default view), one per station, the fly-through
FAR = 100.0
S.camera("0-hall", (X0 + .4, 1.7, 0), (X1, 1.1, 0), far=FAR, room=centre_half(HALL))
LOOK = {"penumbra": (0, .2, 2.4), "leaks": (0, 1.2, 2.6), "cove": (0, 1.3, 3.6), "movers": (0, 1.0, 2.6),
        "sun": (0, .6, 2.0), "glossy": (0, .3, 2.6)}
for b in BAYS:
    dx, y, depth = LOOK.get(b.slug, (0, .8, 3.0))
    S.camera(f"{b.num}-{b.slug}", (b.xc, 1.6, b.z(.3)), (b.xc + dx, y, b.z(depth)), far=FAR, room=centre_half(b.box()))

# fly: down the hall at 1 m/s, turning toward each portal as it passes (north, south, ...), keyed every 0.1 s
fly = S.camera("fly", (X0 + .5, 1.6, 0), (X1, 1.6, 0), far=FAR, room=centre_half(HALL))
fly.rotation_mode = "QUATERNION"
n = int(FLY_T * S.FPS / 1000)
for f in range(0, n + 1, 10):
    u = f / n
    x = X0 + .7 + (X1 - X0 - 1.4) * u
    lat = math.cos(math.pi * (x - BAYS[0].xc) / (PITCH / 2))  # +1 at north stations, -1 at south ones
    m = S.look_at((x, 1.6, 0), (x + 1.0, 1.35, -.9 * lat))
    fly.location = m.to_translation()
    fly.rotation_quaternion = m.to_quaternion()
    fly.keyframe_insert("location", frame=f)
    fly.keyframe_insert("rotation_quaternion", frame=f)
sc.frame_start, sc.frame_end = 0, n

# probes only inside: the hall, the bays, the portals and 2.3's window
for i, bx in enumerate(CAVITIES):
    S.probe_volume(f"probes_{i}", *centre_half(bx, .05))
print(f"ZOO min thickness {T:.4f} m")
S.export(os.path.abspath(out))
