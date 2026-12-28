"""Zoo: a hall of numbered test stations, one lighting case per station (after Unreal's Content Examples maps).

A 34 m hall (x from 0.3 to 34.4, 3.2 m wide, 3.5 m high) with 15 bays of 4 x 4 x 3.5 m, alternating north (z < 0) and
south (z > 0) and staggered so no two portals face each other. Each bay is closed apart from a 1.6 x 2.6 m portal
onto the hall, so cases don't light each other. Above each portal a placard carries the station's number and title
(text converted to mesh), and the number is set into the hall floor. The bays have saturated walls and floors around
white objects, so the bounced light shows its colour; the hall lies in warm pools under emissive ceiling panels (not
tagged as lights: indirect only), and the bays' colours spill into it through the portals.

  1 Geometry   1.1 Concave corners, 1.2 Contact, 1.3 Convex edges, 1.4 Thin walls, 1.5 Fine detail
  2 Light      2.1 Colour bleeding, 2.2 Penumbrae, 2.3 Sun and sky, 2.4 Glossy and metal, 2.5 Emissive surfaces, 2.6 Cove
  3 Motion     3.1 Movers (gi-showcase's leak room: a sliding door between a sunlit red-floored room and a dim room lit
               only by its bounce), 3.2 Skinned character (character.py's robot, on a plinth), 3.3 Gallery (the
               gallery condensed: metal sculptures, coloured sphere lights and an emissive cube moving, skylight
               strips, a semi-polished floor), 3.4 Moving bounce (gi-showcase's reflector room: a sunbeam through a
               roof slot on a turning orange card)

Lights: the renderer takes at most 4 rect and 8 sphere lights, which the stations share. Rects: 1.1, 1.2, 2.1 and
2.2 (4). Spheres: 1.3, 1.4, 1.5, 2.2, 2.4, 2.6, 3.2 and 3.3's magenta sphere (8). Untagged emitters, lit through the
cascades only: 2.5's panel, the hall panels, 1.3's cube, the glowing bars (2.4, 2.5, 3.2), and 3.3's lime sphere, orange cube and skylight strips. The sun reaches
2.3, 3.1 and 3.4 only, through 2.3's and 3.1's windows and 3.4's roof slot; the outer faces of the block are black.
The level-0 probe spacing is 0.125 m (scene extras "probe_spacing"), so every occluder is at least min_thickness() of
it, 0.16 m, thick; 1.4's partition and 3.4's card are exactly that thick, and 1.5's slats, steps and railing are
deliberately finer (the case it tests), as are 3.2's character's panels and fingers (a third-party model;
free-standing, they enclose no light). Probe volumes cover the hall, the bays, the portals, 2.3's
and 3.1's windows and 3.4's slot.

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
N_NORTH = 8                                        # bays on the north side (one more than on the south)
X0, X1 = .3, .3 + (N_NORTH - 1) * PITCH + BW         # hall x range
BOUNDS = ((X0 - OW, X1 + OW), (-OW, H + OW), (-(HW + W + D + OW), HW + W + D + OW))
T = S.min_thickness(sc["probe_spacing"])
assert W >= T

STATIONS = [  # number, camera slug, placard title
    ("1.1", "corners", "Concave corners"), ("1.2", "contact", "Contact"), ("1.3", "convex", "Convex edges"),
    ("1.4", "leaks", "Thin walls"), ("1.5", "detail", "Fine detail"), ("2.1", "bleed", "Colour bleeding"),
    ("2.2", "penumbra", "Penumbrae"), ("2.3", "sun", "Sun and sky"), ("2.4", "glossy", "Glossy and metal"),
    ("2.5", "emissive", "Emissive surfaces"), ("2.6", "cove", "Cove"), ("3.1", "movers", "Movers"),
    ("3.2", "character", "Skinned character"), ("3.3", "gallery", "Gallery"), ("3.4", "reflector", "Moving bounce"),
]
assert len(STATIONS) == 2 * N_NORTH - 1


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
    S.solid((.62, .54, .44)), (.07, .20, .22), (.03, .09, .10), (.50, .34, .18), (.05, .05, .05)), (.5, 3.5)))
hall_ceiling = S.material("hall_ceiling", (.50, .46, .40))
hall_floor = S.material("hall_floor", tex=S.Tex("hall_tiles", *S.tiles([(.50, .45, .37), (.10, .11, .12)], (.05, .05, .05), .5, 2)))
white = S.material("white", (.75, .75, .75))
grey_floor = S.material("grey_floor", tex=S.Tex("bay_tiles", *S.tiles([(.47, .47, .46), (.43, .43, .42)], (.3, .3, .3), .4, 5)))
dark = S.material("dark_grey", (.45, .45, .45))
cove_white = S.material("cove_white", (.9, .9, .9))
red = S.material("red", tex=S.Tex("red_seams", S.panel_lines((.75, .06, .05), (.6, .05, .04), .5), (.5, 3.5)))
green = S.material("green", tex=S.Tex("green_seams", S.panel_lines((.08, .6, .1), (.06, .48, .08), .5), (.5, 3.5)))
placard = S.material("placard", (.06, .06, .06))
letters = S.material("letters", (.85, .85, .85))
stripe = S.material("stripe", (.04, .04, .04))
# the bays' painted walls and floors: saturated, so that what a lamp strikes tints everything around it. Keyed as
# gallery_walls: 1 the west wall, -1 the east one, -2 the back wall, 0 the floor; the rest stays white or grey
paint = lambda n, c: S.material("paint_" + n, c)
COBALT, TURQUOISE, SUNFLOWER, TANGERINE, CORAL, ROSE, VIOLET, LEAF = (
    paint("cobalt", (.05, .16, .75)), paint("turquoise", (.03, .55, .55)), paint("sunflower", (.88, .56, .04)),
    paint("tangerine", (.88, .27, .03)), paint("coral", (.85, .16, .12)), paint("rose", (.80, .08, .32)),
    paint("violet", (.32, .10, .70)), paint("leaf", (.18, .60, .08)))
SUN_FLOOR = S.material("sun_floor", tex=S.Tex("sun_tiles", *S.tiles([(.52, .27, .17), (.46, .23, .14)], (.36, .30, .25), .4, 5)))
PAINT = {"corners": {1: COBALT, -2: TANGERINE}, "contact": {-1: CORAL, -2: TURQUOISE}, "convex": {1: SUNFLOWER, -1: VIOLET},
         "detail": {1: TURQUOISE, -2: SUNFLOWER}, "penumbra": {1: TANGERINE, -1: COBALT}, "sun": {0: SUN_FLOOR, -1: TURQUOISE},
         "glossy": {1: COBALT, -1: CORAL}, "cove": {1: ROSE, -1: TURQUOISE}, "character": {1: TURQUOISE, -1: ROSE, -2: COBALT}}
WARM, AMBER, COOL = (1, .86, .66), (1, .5, .16), (.66, .82, 1)
BLUE, CYAN, MAGENTA = (.12, .32, 1), (.08, .75, 1), (1, .12, .55)
# 3.1's sunlit room: a red terracotta tile floor
red_floor = S.material("red_floor", tex=S.Tex("terracotta_tiles", *S.tiles([(.75, .08, .04), (.6, .06, .035)], (.55, .5, .45), .3, 4)))
# 3.3: a semi-polished herringbone parquet, painted walls over a dark baseboard (keyed by the wall's facing: 1 the
# west wall, -1 the east one, -2 the back wall, 2 the hall wall)
parquet = S.material("parquet", rough=.3, tex=S.Tex("parquet", *S.herringbone(
    [(.42, .27, .15), (.36, .22, .12), (.48, .32, .18), (.4, .25, .13)], (.15, .09, .05), .075)))
gallery_wall = lambda name, col: S.material(name, tex=S.Tex(name, S.baseboard(S.solid(col), (.08, .07, .07), (.03, .03, .03)), (1.0, 4.0)))
gallery_walls = {1: gallery_wall("teal", (.10, .42, .42)), -1: gallery_wall("ochre", (.70, .45, .12)),
                 -2: gallery_wall("deep_red", (.50, .08, .08)), 2: gallery_wall("gallery_front", (.75, .74, .72))}


def rect_light(name, c, hx, hz, radiance, col=(1, .95, .85)):
    """a ceiling panel at (c.x, c.z) emitting downward"""
    S.box(name, (c[0], H - .01, c[1]), (hx, .01, hz), white,
          face_mats={"-y": S.material(name, (.75, .75, .75), emission=col, strength=radiance)}, extras={"light": "rect"})


def sphere_light(name, c, r, radiance, col=(1, .95, .85)):
    return S.sphere(name, c, r, S.material(name, (0, 0, 0), emission=col, strength=radiance), subdiv=4, extras={"light": "sphere"})


def glow_strip(name, b, side, y, col, radiance, half=1.5, depth=2.0):
    """a glowing bar along a bay's west (side -1) or east (+1) wall at height y: a coloured fill from the side, away
    from the bay's key light; not tagged as a light (indirect only)"""
    S.box(name, (b.xc + side * (BW / 2 - .08), y, b.z(depth)), (.08, .08, half), S.material(name, (.02, .02, .02), emission=col, strength=radiance))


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
LEAK_B, PEN_B, MOV_B, REF_B = B["leaks"], B["penumbra"], B["movers"], B["reflector"]
# 1.4: a partition of exactly the minimum thickness 2.6 m into the bay; the closed room behind it holds a bright light
LEAK_WALL = ((LEAK_B.x0, LEAK_B.x0 + BW), (0, H), tuple(sorted((LEAK_B.z(2.6), LEAK_B.z(2.6 + T)))))
# 2.2: a partition splitting the bay into an area-light half and a sphere-light half, open for 1 m at the front
PEN_WALL = ((PEN_B.xc - .15, PEN_B.xc + .15), (0, H), tuple(sorted((PEN_B.z(1.0), PEN_B.zb))))
# 3.1 (after gi-showcase's leak room): a partition across the bay between the dim front room, where the portal opens,
# and a sunlit back room, with a doorway (the sliding door's) and a slit. The sun comes in through a low window in
# the back wall and falls toward the partition; the window is low enough for the whole beam to land on the back
# room's floor short of the partition: nothing reaches the front room directly.
MOV_D = 2.2                                                # the partition's front face, m into the bay
MOV_WALL = ((MOV_B.x0, MOV_B.x0 + BW), (0, H), tuple(sorted((MOV_B.z(MOV_D), MOV_B.z(MOV_D + .3)))))
MOV_DOOR = ((MOV_B.xc - .5, MOV_B.xc + .5), (0, 2.1), MOV_WALL[2])
MOV_SLIT = ((MOV_B.xc - 1.4, MOV_B.xc - 1.2), (.5, 2.3), MOV_WALL[2])
MOV_WIN = ((MOV_B.x0 + .6, MOV_B.x0 + BW - .1), (.2, 1.1), tuple(sorted((MOV_B.zb, MOV_B.zb + MOV_B.s * OW))))
# 3.4: a roof slot that lets the sunbeam in onto the turning card. The beam runs along -SUN_DIR: the slot is where the
# ray through the card's centre (REF_CARD) crosses the ceiling, widened along the beam's run through the roof.
SUN_DIR = (.3, .64, .71)                                   # toward the sun
# 3.1's beam (toward -z, falling) lands short of the partition's back face, and inside the room (it drifts toward -x)
assert MOV_B.s > 0 and D - MOV_WIN[1][1] * SUN_DIR[2] / SUN_DIR[1] > MOV_D + .3 + .1
assert MOV_WIN[0][0] - MOV_WIN[1][1] * SUN_DIR[0] / SUN_DIR[1] > MOV_B.x0
REF_CARD = (REF_B.xc - .5, 1.5, REF_B.z(3.1))
_t = (H - REF_CARD[1]) / SUN_DIR[1]
_sx, _sz = REF_CARD[0] + _t * SUN_DIR[0], REF_CARD[2] + _t * SUN_DIR[2]
_rx, _rz = OW / SUN_DIR[1] * SUN_DIR[0], OW / SUN_DIR[1] * SUN_DIR[2]  # the beam's run through the roof
REF_SLOT = ((_sx - .3, _sx + .3 + _rx), (H, H + OW), (_sz - .3, _sz + .3 + _rz))
assert REF_B.s < 0 and REF_SLOT[2][1] < REF_B.zw - .05      # a north bay: the slot stays clear of the hall wall
CAVITIES = [HALL] + [b.box() for b in BAYS] + PORTALS + [WINDOW, MOV_WIN, REF_SLOT]
WALLS = [LEAK_WALL, PEN_WALL, MOV_WALL]
OPENINGS = [MOV_DOOR, MOV_SLIT]


def solid(p):
    if any(inside(p, w) for w in WALLS) and not any(inside(p, o) for o in OPENINGS):
        return True
    return not any(inside(p, c) for c in CAVITIES)


def bay_of(p):
    return next((b for b in BAYS if inside(p, b.box())), None)


def face_mat(p, d):
    floor, ceiling = d == (0, 1, 0), d == (0, -1, 0)
    if inside(p, HALL) or any(inside(p, q) for q in PORTALS):
        return hall_floor if floor else hall_ceiling if ceiling else hall_wall
    b = bay_of(p) or next((b for b, o in ((SUN_B, WINDOW), (MOV_B, MOV_WIN), (REF_B, REF_SLOT)) if inside(p, o)), None)
    if b is None:
        return black  # outside the block
    side = 0 if floor else None if ceiling else d[0] or 2 * d[2] * b.s
    if side in PAINT.get(b.slug, {}) and not (b.slug == "penumbra" and any(inside(p, w) for w in WALLS)):
        return PAINT[b.slug][side]
    if b.slug == "corners":
        return white
    if b.slug == "cove":
        return cove_white
    if b.slug == "bleed" and d[0] != 0:
        return red if d == (1, 0, 0) else green
    if b.slug == "movers" and floor and b.s * (p[2] - b.zw) > MOV_D + .3:  # the sunlit room's red floor
        return red_floor
    if b.slug == "gallery":
        return parquet if floor else white if ceiling else gallery_walls[d[0] or 2 * d[2] * b.s]
    return grey_floor if floor else white


cuts = set()
for bx in CAVITIES + WALLS + OPENINGS + [BOUNDS]:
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

# ---- hall: warm pools of light under every other station's ceiling panel, dim between them, where the bays' own colours
# spill out of the portals (indirect light only: large and soft, for the probes resolve a small bright lamp poorly; the
# edges off the level-0 grid)
hall_em = S.material("hall_panel", (.75, .75, .75), emission=WARM, strength=14.0)
for i in range(0, N_NORTH, 2):
    S.box(f"hall_panel_{i}", (X0 + 2.15 + PITCH * i + 1.075, H - .02, 0), (.42, .02, .72), hall_wall, face_mats={"-y": hall_em})

# ---- 1.1 concave corners: a white room with a block in its back corner (three-way corners)
b = B["corners"]
rect_light("light_1.1", (b.xc + 1.2, b.z(1.4)), .4, .4, 30.0, WARM)
S.box("corner_block", (b.x0 + .6, .45, b.zb - b.s * .6), (.6, .45, .6), white)
S.box("corner_step", (b.x0 + .3, 1.05, b.zb - b.s * .3), (.3, .15, .3), white)

# ---- 1.2 contact: a sphere resting on the floor, a box, a square pillar floor to ceiling
b = B["contact"]
rect_light("light_1.2", (b.xc - 1.3, b.z(2.2)), .4, .4, 30.0, WARM)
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
sphere_light("light_1.3", (b.xc - 1.5, 2.3, b.z(.9)), .1, 110.0, WARM)
S.box("glow_1.3", (c[0], .5, c[1]), (.2, .2, .2), S.material("glow_1.3", (.02, .02, .02), emission=MAGENTA, strength=9.0))

# ---- 1.4 thin walls: the partition (in the block) and the bright light in the closed room behind it
b = LEAK_B
sphere_light("light_1.4", (b.xc, 1.6, b.z((2.6 + T + D) / 2)), .12, 300.0)

# ---- 1.5 fine detail: a slatted bench, steps and a railing (cm-scale parts) beside the bay's walls
b = B["detail"]
# low beside the railing: the balusters and the bench throw long shadows across the bay
sphere_light("light_1.5", (b.xc + 1.78, 1.5, b.z(1.9)), .1, 90.0, WARM)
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
rect_light("light_2.1", (b.xc, b.zc), .5, .5, 20.0)
S.box("bleed_box", (b.xc + .5, .4, b.zc + b.s * .4), (.4, .4, .4), white, rot_y=.3)
S.sphere("bleed_sphere", (b.xc - .7, .4, b.zc - b.s * .3), .4, white, subdiv=4)

# ---- 2.2 penumbrae: plates at three heights under an area light (west half) and a small sphere light (east half)
b = PEN_B
xw, xe = (b.x0 + b.xc - .15) / 2, (b.xc + .15 + b.x0 + BW) / 2
zl = b.z(2.4)
rect_light("light_2.2_area", (xw, zl), .3, .3, 36.0, WARM)
sphere_light("light_2.2_sphere", (xe, 3.3, zl), .04, 700.0, COOL)
for x, half in ((xw, "area"), (xe, "sphere")):
    for i, (y, dz) in enumerate(((.25, -1.0), (.9, 0.0), (1.7, 1.0))):
        S.box(f"plate_{half}_{i}", (x, y + T / 2, zl + b.s * dz), (.18, T / 2, .18), white)

# ---- 2.3 sun and sky through a window (in the block): a sunlit patch on the floor, a box in the shade
b = SUN_B
assert b.s > 0  # the window faces the sun
S.sun("sun", SUN_DIR, (60.0, 51.0, 40.0))
S.box("sun_box", (b.x0 + .5, .35, b.z(1.0)), (.35, .35, .35), white)

# ---- 2.4 glossy and metal: spheres at roughness 0.05-0.6, metal (front) and dielectric (back), dark stripes behind
b = B["glossy"]
sphere_light("light_2.4", (b.xc, 3.0, b.z(1.0)), .1, 90.0)
glow_strip("glow_2.4_west", b, -1, 1.3, CYAN, 5.0)
glow_strip("glow_2.4_east", b, 1, 1.3, MAGENTA, 5.0)
for i, r in enumerate((.05, .15, .3, .45, .6)):
    x = b.xc + .7 * (i - 2)
    S.sphere(f"metal_{r:g}", (x, .22, b.z(2.0)), .22, S.material(f"metal_{r:g}", (.9, .9, .92), rough=r, metal=1.0), subdiv=4)
    S.sphere(f"dielectric_{r:g}", (x, .22, b.z(3.0)), .22, S.material(f"dielectric_{r:g}", (.7, .7, .7), rough=r), subdiv=4)
for i in range(4):
    S.box(f"stripe_{i}", (b.x0 + .5 + 1.0 * i + .25, 1.6, b.zb - b.s * .12), (.25, 1.4, .12), stripe)

# ---- 2.5 emissive surfaces: a small bright panel (not a tagged light) in a dark bay
b = B["emissive"]
em = S.material("emissive_panel", (.75, .75, .75), emission=AMBER, strength=26.0)
S.box("emissive_panel", (b.xc, 1.6, b.zb - b.s * .03), (.4, .4, .03), dark, face_mats={"-z" if b.s > 0 else "+z": em})
glow_strip("glow_2.5", b, 1, 2.4, BLUE, 7.0, half=1.4)
S.box("emissive_box", (b.xc + 1.0, .4, b.zc), (.4, .4, .4), white)
S.sphere("emissive_sphere", (b.xc - 1.0, .35, b.zc - b.s * .3), .35, white, subdiv=4)

# ---- 2.6 cove: a high-albedo bay lit only by the ceiling's bounce (a light behind a lip on a high shelf)
b = B["cove"]
S.box("cove_shelf", (b.xc, 2.9, b.zb - b.s * .25), (BW / 2, .13, .25), cove_white)
S.box("cove_lip", (b.xc, 3.18, b.zb - b.s * .37), (BW / 2, .15, .13), cove_white)
sphere_light("light_2.6", (b.xc, 3.12, b.zb - b.s * .14), .07, 600.0, WARM)
S.sphere("cove_sphere", (b.xc - .9, .45, b.zc), .45, cove_white, subdiv=4)
S.box("cove_box", (b.xc + .9, .5, b.zc + b.s * .5), (.4, .5, .4), cove_white)

# ---- 3.1 movers: sunlight on the back room's red floor (the window in the block); the front room, where the portal
# opens, is lit only by the red bounce through the doorway and the slit, which the sliding door cuts off and lets in
b = MOV_B
FLY_T = 30000.0


def hold_ramp(s, hold, ramp):
    u = s % (2 * (hold + ramp))
    f = 0 if u < hold else (u - hold) / ramp if u < hold + ramp else 1 if u < 2 * hold + ramp else 1 - (u - 2 * hold - ramp) / ramp
    return f * f * (3 - 2 * f)


door = S.box("door", (0, 0, 0), (.6, 1.05, .13), S.material("door", (.7, .68, .65)))
dz = b.z(MOV_D) - b.s * (.13 + .01)
# open (east of the doorway) at rest; closes after 3 s, 2 s slides, 3 s holds, opens again over 2 s (open at 10 s)
S.key_path(door, lambda t: (b.xc + 1.2 * (1 - hold_ramp(t / 1000, 3.0, 2.0)), 1.05, dz), FLY_T, step_frames=5)
S.sphere("mover_sphere", (b.x0 + .7, .4, b.z(1.2)), .4, white, subdiv=4)

# ---- 3.2 skinned character: on a plinth, facing the portal
b = B["character"]
# a warm key from high on one side, a cyan and a magenta bar at the back on either side of him
sphere_light("light_3.2", (b.xc + 1.4, 2.9, b.z(.9)), .1, 120.0, WARM)
glow_strip("glow_3.2_west", b, -1, 1.2, CYAN, 7.0, half=1.0, depth=2.9)
glow_strip("glow_3.2_east", b, 1, 1.2, MAGENTA, 7.0, half=1.0, depth=2.9)
S.cylinder("character_plinth", (b.xc, 0, b.zc), (b.xc, .1, b.zc), .6, grey_floor)
character.figure((b.xc, .1, b.zc), 0 if b.s < 0 else math.pi)

# ---- 3.3 gallery: metal sculptures on pedestals in a parquet-floored room under two skylight strips; a magenta and a
# lime sphere sweep the aisles and an orange cube circles overhead. The magenta sphere is a sphere light; the lime
# sphere, the same size and radiance, the cube and the strips are emitters seen through the cascades only (the light
# budget is spent), so the two spheres compare the two paths
b = B["gallery"]
sky_em = S.material("skylight", (.75, .75, .75), emission=(1, .93, .8), strength=9.0)
for i, dx in enumerate((-1.0, 1.0)):
    S.box(f"skylight_{i}", (b.xc + dx, H - .01, b.zc), (.25, .01, 1.3), white, face_mats={"-y": sky_em})
ped = S.material("pedestal", (.82, .82, .82))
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


for dx in (-1.5, 1.5):
    for depth in (1.6, 3.2):
        S.box(f"pedestal_{dx:+.0f}_{depth:.1f}", (b.xc + dx, .3, b.z(depth)), (.3, .3, .3), ped)
assert 2 * .1 >= T  # the sculptures' thinnest part: the ring's tube
S.sphere("gold_sphere", (b.xc - 1.5, .88, b.z(1.6)), .28, metal("gold_1", GOLD, .1), subdiv=4)
torus("copper_torus", (b.xc - 1.5, .72, b.z(3.2)), .24, .12, metal("copper_3", COPPER, .3))
torus("steel_ring", (b.xc + 1.5, .95, b.z(1.6)), .25, .1, metal("steel_15", STEEL, .15), vertical=True)
S.box("gold_bar", (b.xc + 1.5, .8, b.z(3.2)), (.25, .2, .15), metal("gold_45", GOLD, .45))
T1 = 2 * math.pi / .0004  # ms
w = lambda t: t * .0004
gz = lambda depth: b.z(depth)
magenta = lambda t: (b.xc - .7, 1.15 + .15 * math.sin(w(t) * 2.3), gz(2.4 + 1.2 * math.sin(w(t))))
lime = lambda t: (b.xc + .7, 1.15 + .15 * math.cos(w(t) * 1.9), gz(2.4 - 1.2 * math.sin(w(t) * .8 + 1.0)))
cube = lambda t: (b.xc + 1.0 * math.cos(w(t) * .7), 2.6 + .15 * math.sin(w(t) * 1.3), gz(2.4 + 1.0 * math.sin(w(t) * .7)))
for name, f, col, tag in [("magenta", magenta, (1, .15, .7), {"light": "sphere"}), ("lime", lime, (.3, 1, .15), None)]:
    ob = S.sphere(name, f(0), .12, S.material(name, (0, 0, 0), emission=col, strength=10.0), subdiv=4, extras=tag)
    S.key_path(ob, f, T1, step_frames=5)
cb = S.box("orange_cube", (0, 0, 0), (.16, .16, .16), S.material("orange_cube", (0, 0, 0), emission=(1, .45, .1), strength=6.0))
S.key_path(cb, cube, T1, step_frames=5)

# ---- 3.4 moving bounce (after gi-showcase's reflector room): a closed bay lit only by the sunbeam through its roof
# slot (in the block), which lands on a tilted orange card turning about the vertical, so its bounce sweeps round the
# white walls
b = REF_B
stand = S.material("stand", (.3, .3, .3), rough=.4, metal=1.0)
card_y0 = REF_CARD[1] - T / 2 - .06                       # top of the stand, under the card
S.box("reflector_base", (REF_CARD[0], T / 2, REF_CARD[2]), (.25, T / 2, .25), stand)
S.cylinder("reflector_stand", (REF_CARD[0], T, REF_CARD[2]), (REF_CARD[0], card_y0, REF_CARD[2]), T / 2, stand)
cd = S.box("reflector_card", (0, 0, 0), (.6, T / 2, .6), S.material("card", (.95, .38, .04)))
cd.data.transform(S.Matrix.Rotation(.785, 4, "X"))
cd.location = S.B(REF_CARD)
n_card = round(2 * math.pi / .5 * S.FPS)                  # one turn at 0.5 rad/s
interp = bpy.context.preferences.edit.keyframe_new_interpolation_type
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"  # constant angular speed
for f in (0, n_card):
    cd.rotation_euler = (0, 0, .5 * f / S.FPS)
    cd.keyframe_insert("rotation_euler", frame=f)
bpy.context.preferences.edit.keyframe_new_interpolation_type = interp
S.sphere("reflector_sphere", (b.xc + 1.2, .4, b.z(3.2)), .4, white, subdiv=4)
S.box("reflector_box", (b.xc + 1.3, .5, b.z(1.4)), (.4, .5, .4), white)

# ---- cameras: 0-hall first (the scene's default view), one per station, the fly-through
FAR = 100.0
S.camera("0-hall", (X0 + .4, 1.7, 0), (X1, 1.1, 0), far=FAR, room=centre_half(HALL))
LOOK = {"penumbra": (0, .2, 2.4), "leaks": (0, 1.2, 2.6), "cove": (0, 1.3, 3.6), "movers": (0, .7, MOV_D),
        "sun": (0, .6, 2.0), "glossy": (0, .3, 2.6), "gallery": (0, .7, 2.6), "reflector": (-.3, 1.0, 3.1)}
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

# probes only inside: the hall, the bays, the portals, 2.3's window and 3.4's roof slot
for i, bx in enumerate(CAVITIES):
    S.probe_volume(f"probes_{i}", *centre_half(bx, .05))
print(f"ZOO min thickness {T:.4f} m")
S.export(os.path.abspath(out), keep=character.IMAGES, copyright=character.credit())
