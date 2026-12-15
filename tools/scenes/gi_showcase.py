"""GI showcase: three rooms carved out of one solid block, where indirect light is the point (the 60 fps performance
scene). One camera per room, carrying its room's box: cove, reflector, leak (surface-rc: --room <name>).

- cove (-x, +z): closed. Three sphere lights on a shelf behind a lip at the top of the back wall light only the
  ceiling; everything else is lit by the ceiling's bounce.
- reflector (+x, +z): closed apart from a small roof slot. The sunbeam through it lands on a tilted orange card that
  turns about the vertical (animated), so its bounce sweeps round the white walls.
- leak (-z): two rooms sharing a wall. Sun through the west room's skylight lands on its red floor and orange walls;
  the east room is fed only through a doorway and a slit. A sliding door (animated) closes and reopens the doorway.

The block's walls between rooms are metres thick, its outer faces and roof top black (they are never seen, and
sunlight on them must not reach the rooms through the radiance cascades' intervals). Every occluder is at least
min_thickness() thick (scene_lib). The sky is a dim uniform blue-grey (scene extras "sky"). Light colours are the
neutral white of the analytic scene's colour cycle.

  blender -b --factory-startup --python tools/scenes/gi_showcase.py -- assets/scenes/gi-showcase.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc["sky"] = [.04, .05, .08]

OC, OR, OL = (-5.0, 0.0, 4.5), (4.5, 0.0, 4.5), (-0.5, 0.0, -4.0)
add = lambda o, p: tuple(o[i] + p[i] for i in range(3))
WHITE_TINT = (1.0, .92, .82)
# the block: x [-8.4, 7.4], y [-0.4, 3.2], z [-6.4, 7.4]; 256 voxels along x
T = .123  # wall thickness
assert T >= S.min_thickness()
TH = .07                   # half thickness of the thin occluders (0.14 m)
assert 2 * TH >= T

black = S.material("black", (0, 0, 0))
# painted white brick walls under plain ceilings; terracotta brick in the leak's west room; stone, slate and
# terracotta tile floors and a plank floor
shell = S.material("shell", (.82, .82, .8))
shell_wall = S.material("shell_brick", tex=S.Tex("shell_brick", *S.bricks(
    [(.84, .83, .8), (.8, .79, .76), (.86, .85, .83)], (.62, .61, .58), 4, 8)))
cove_floor = S.material("cove_floor", rough=.7, tex=S.Tex("stone_tiles", *S.tiles([(.53, .51, .48), (.46, .45, .43)], (.3, .29, .28), .5, 2)))
refl_floor = S.material("reflector_floor", tex=S.Tex("slate_tiles", *S.tiles([(.32, .31, .3), (.26, .25, .25)], (.14, .14, .14), .3, 4)))
red_floor = S.material("leak_red_floor", tex=S.Tex("terracotta_tiles", *S.tiles([(.75, .08, .04), (.6, .06, .035)], (.55, .5, .45), .3, 4)))
orange_wall = S.material("leak_orange_wall", tex=S.Tex("orange_brick", *S.bricks(
    [(.9, .55, .18), (.8, .42, .13), (.95, .62, .25), (.75, .36, .11)], (.78, .72, .62), 4, 8)))
west_ceiling = S.material("leak_west_ceiling", (.85, .85, .85))
grey_floor = S.material("leak_grey_floor", tex=S.Tex("planks", *S.planks(
    [(.56, .43, .3), (.5, .38, .26), (.6, .47, .33)], (.2, .14, .09), .15, 1.2, 8)))
shelf = S.material("shelf", (.8, .8, .8))
objw = S.material("objects", (.85, .85, .85))
silver = S.material("silver", (.92, .92, .94), rough=.2, metal=1.0)
stand = S.material("stand", (.3, .3, .3), rough=.4, metal=1.0)
card = S.material("card", (.95, .38, .04))
door = S.material("door", (.7, .68, .65))


def inside(p, c, h):
    return all(abs(p[i] - c[i]) < h[i] for i in range(3))


CAV = [(add(OC, (0, 1.5, 0)), (3.0, 1.5, 2.5)), (add(OR, (0, 1.5, 0)), (2.5, 1.5, 2.5)), (add(OL, (0, 1.5, 0)), (4.0, 1.5, 2.0))]
SLOT = (add(OR, (.836, 3.1, .36)), (.32, .3, .3))
SKY = (add(OL, (-2.4, 3.1, -.2)), (.6, .3, .6))
WALL = (add(OL, (0, 1.5, 0)), (.1, 1.5, 2.0))
DOORWAY = (add(OL, (0, 1.05, .45)), (.3, 1.05, .45))
SLIT = (add(OL, (0, 1.4, -1.3)), (.3, .9, .1))


def solid(p):
    if p[1] > 3.0:  # roof slab, with the reflector's slot and the leak room's skylight
        return not (inside(p, *SLOT) or inside(p, *SKY))
    if inside(p, *WALL) and not (inside(p, *DOORWAY) or inside(p, *SLIT)):
        return True
    return not any(inside(p, c, h) for c, h in CAV)


def face_mat(p, d):
    if not any(inside(p, c, h) for c, h in CAV):
        return black  # outside the block, roof top, inside the roof openings
    floor, ceiling = d == (0, 1, 0), d == (0, -1, 0)
    if p[2] < 0:  # leak
        if p[0] - OL[0] < -.05:
            return red_floor if floor else west_ceiling if ceiling else orange_wall
        return grey_floor if floor else shell if ceiling else shell_wall
    if p[0] < 0:
        return cove_floor if floor else shell if ceiling else shell_wall
    return refl_floor if floor else shell if ceiling else shell_wall


def cuts(*bounds):
    return sorted(set(round(x, 4) for x in bounds))


xs = cuts(-8.4, 7.4, -8, -2, 2, 7, -4.5, 3.5, WALL[0][0] - .1, WALL[0][0] + .1, SLOT[0][0] - .32, SLOT[0][0] + .32,
          SKY[0][0] - .6, SKY[0][0] + .6)
ys = cuts(-.4, 0, 3, 3.2, 2.1, .5, 2.3)
zs = cuts(-6.4, 7.4, 2, 7, -6, -2, DOORWAY[0][2] - .45, DOORWAY[0][2] + .45, SLIT[0][2] - .1, SLIT[0][2] + .1,
          SLOT[0][2] - .3, SLOT[0][2] + .3, SKY[0][2] - .6, SKY[0][2] + .6)
S.solid_grid("block", xs, ys, zs, solid, face_mat)

# cove: shelf and lip (0.14 m thick), the three lights, objects
S.box("cove_shelf", add(OC, (0, 2.2, -2.17)), (3.0, TH, .33), shelf)
S.box("cove_lip", add(OC, (0, 2.27 + .16, -1.84 - TH)), (3.0, .16, TH), shelf)
for i, x in enumerate([-2.0, 0.0, 2.0]):
    S.sphere(f"cove_light_{i}", add(OC, (x, 2.4, -2.25)), .07,
             S.material(f"cove_light_{i}", (0, 0, 0), emission=WHITE_TINT, strength=260.0), subdiv=4, extras={"light": "sphere"})
S.sphere("cove_sphere", add(OC, (-1.6, .5, -.6)), .5, objw)
S.box("cove_pillar", add(OC, (1.3, .6, -.3)), (.35, .6, .35), objw)
S.sphere("cove_silver", add(OC, (1.3, 1.45, -.3)), .25, silver)
S.box("cove_bench", add(OC, (.2, .2, 1.4)), (.9, .2, .45), objw)

# reflector: stand (0.14 m), turning tilted card (0.14 m), objects
S.cylinder("reflector_stand", add(OR, (0, 2 * TH, 0)), add(OR, (0, .9, 0)), TH, stand)
S.box("reflector_base", add(OR, (0, TH, 0)), (.25, TH, .25), stand)
cd = S.box("reflector_card", (0, 0, 0), (.6, TH, .6), card)
cd.data.transform(S.Matrix.Rotation(.785, 4, "X"))
cd.location = S.B(add(OR, (0, .95, 0)))
period = 2 * math.pi / .5
n = round(period * S.FPS)
S.bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"  # constant angular speed
for f in (0, n):
    cd.rotation_euler = (0, 0, .5 * f / S.FPS)
    cd.keyframe_insert("rotation_euler", frame=f)
S.sphere("reflector_sphere", add(OR, (1.4, .4, 1.3)), .4, objw)
S.box("reflector_box", add(OR, (-1.5, .5, -1.3)), (.4, .5, .4), objw)

# leak: objects and the sliding door (0.14 m), open at rest; closes after 3 s, 2 s slides, 3 s holds
S.sphere("leak_sphere", add(OL, (1.4, .45, .9)), .45, objw)
S.box("leak_box", add(OL, (3.0, .5, 1.4)), (.4, .5, .4), objw)


def hold_ramp(s, hold, ramp):
    u = s % (2 * (hold + ramp))
    f = 0 if u < hold else (u - hold) / ramp if u < hold + ramp else 1 if u < 2 * hold + ramp else 1 - (u - 2 * hold - ramp) / ramp
    return f * f * (3 - 2 * f)


dr = S.box("leak_door", (0, 0, 0), (TH, 1.1, .5), door)
S.key_path(dr, lambda t: add(OL, (.1 + TH, 1.1, 1.45 - hold_ramp(t / 1000, 3.0, 2.0))), 10000.0, step_frames=5)
sc.frame_end = n

S.sun("sun", (.35, .9, .15), tuple(36.0 * c for c in WHITE_TINT))
# each camera's room: the orbit turns about its centre
S.orbit_camera("cove", (-5.0, 1.3, 3.9), -.35, .12, 2.9, room=CAV[0])
S.orbit_camera("leak", (-.7, 1.0, -3.8), 1.947, .146, 4.13, room=CAV[2])
S.orbit_camera("reflector", (4.5, 1.1, 4.5), .6, .22, 2.85, room=CAV[1])
grow = lambda h: tuple(x + .05 for x in h)
for i, (c, h) in enumerate(CAV + [SLOT, SKY]):  # the three rooms and the roof openings
    S.probe_volume(f"probes_{i}", c, grow(h))
S.export(os.path.abspath(out))
