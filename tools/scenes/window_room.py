"""Window room: a closed 6 x 3 x 5 m room lit only by the sun and sky through one window (+x wall, with a mullion and
a transom), so everything but the sunlit patch is bounce light. A red rug in the sun, a yellow back wall, white
furniture, a rough copper sphere, a steel cabinet, and a white ball sliding through the sunbeam (animated).

Clear-day balance: the sun's irradiance is ten times the sky's on a horizontal surface (pi x the sky's luminance), so
the sunlit patch is the dominant source and its bounce reads against the sky fill. Walls are white paint (albedo
0.8). The default exposure (scene extras "exposure") puts the bounce-lit walls near mid-grey, the sun patch in the
tonemap's shoulder. Every occluder is at least min_thickness() thick (scene_lib): the mullion and transom are
0.08 m.

  blender -b --factory-startup --python tools/scenes/window_room.py -- assets/scenes/window-room.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
SKY = (.39, .47, .64)  # luminance .46: horizontal irradiance pi x .46 = 1.45
SUN = (16.0, 14.4, 12.0)  # luminance 14.6, ten times the sky's horizontal irradiance
sc["sky"] = list(SKY)
sc["exposure"] = 3.3  # bounce-lit walls (radiance about 0.06) at 18 % grey: 1 - exp(-0.06 k) = 0.18
FRAME = .08  # mullion and transom thickness (the analytic scene's transom was 0.06 m)
assert FRAME >= S.min_thickness() - 1e-9  # 0.08 m: two 4 cm voxels

black = S.material("black", (0, 0, 0))
# painted panelling under white walls, a striped yellow wallpaper, a plank floor, a patterned rug, a striped sofa
# and a picture over it
wall = S.material("white_paint", tex=S.Tex("white_panelled", S.wainscot(
    S.solid((.8, .8, .8)), (.8, .79, .76), (.55, .54, .5), (.82, .81, .79), (.3, .22, .15), h=1.0), (.5, 3.0)))
ceiling = S.material("ceiling", (.85, .85, .85))
reveal = S.material("reveal", (.8, .8, .8))
yellow = S.material("yellow_wall", tex=S.Tex("yellow_paper", S.baseboard(
    S.stripes([(.85, .68, .08), (.9, .8, .45)], [.09, .035]), (.3, .22, .15), (.1, .07, .05)), (.5, 3.0)))
floor = S.material("wood_floor", tex=S.Tex("planks", *S.planks(
    [(.47, .33, .2), (.42, .29, .18), (.5, .36, .23), (.44, .31, .19)], (.15, .1, .06), .14, 1.4, 10)))
frame = S.material("window_frame", (.3, .25, .2))
white = S.material("white", (.8, .8, .8))

INNER = ((0, 1.5, 0), (3.0, 1.5, 2.5))
WINDOW = ((3.15, 1.6, 0), (.3, .6, 1.0))


def inside(p, c, h):
    return all(abs(p[i] - c[i]) < h[i] for i in range(3))


def face_mat(p, d):
    if not inside(p, *INNER):
        return reveal if inside(p, *WINDOW) else black  # window reveals; outside
    if d == (0, 1, 0):
        return floor
    if d == (0, -1, 0):
        return ceiling
    return yellow if d == (0, 0, 1) else wall


# shell: 0.3 m walls, the window through the +x wall
S.solid_grid("room", [-3.3, -3, 2.85, 3, 3.45], [-.3, 0, 1.0, 2.2, 3, 3.3], [-2.8, -2.5, -1, 1, 2.5, 2.8],
             lambda p: not inside(p, *INNER) and not inside(p, *WINDOW), face_mat)
S.box("mullion", (3.15, 1.6, 0), (.15, .6, FRAME / 2), frame)
S.box("transom", (3.15, 1.6, 0), (.15, FRAME / 2, 1.0), frame)

S.box("rug", (1.0, .01, -.4), (1.1, .01, 1.2), S.material("red_rug", tex=S.Tex("rug", S.rug((2.2, 2.4), (.7, .04, .03), (.05, .08, .3), (.8, .55, .1), (.85, .8, .65)), fit=True)))
S.box("table", (-1.6, .375, 1.4), (.5, .375, .5), white)
S.sphere("copper_sphere", (-1.6, 1.05, 1.4), .3, S.material("copper", (.95, .64, .54), rough=.25, metal=1.0), subdiv=4)
S.box("cabinet", (-2.5, .9, -1.6), (.3, .9, .5), S.material("steel", (.62, .62, .64), rough=.45, metal=1.0))
S.box("sofa", (-2.55, .45, .2), (.4, .45, 1.1), S.material("sofa", tex=S.Tex("sofa_stripes", S.stripes(
    [(.82, .8, .74), (.2, .3, .55), (.82, .8, .74), (.7, .2, .15)], [.06, .03, .06, .03]), (.36, .36))))
S.box("picture", (-3 + .015, 1.75, .2), (.015, .4, .6), S.material("picture", tex=S.Tex("picture", S.painting((1.2, .8), "bands", (.62, .45, .15)), fit=True)))

ball = lambda t: (1.2, .62, -.4 + 1.7 * math.sin(t * .0005))
b = S.sphere("ball", ball(0), .35, S.material("ball", (.9, .9, .9)), subdiv=4)
S.key_path(b, ball, 2 * math.pi / .0005, step_frames=5)

S.sun("sun", (1.0, .75, .25), SUN)
S.orbit_camera("main", (.8, .9, -.6), -1.13, .28, 3.9)
grow = lambda h: tuple(x + .05 for x in h)
S.probe_volume("probes_room", INNER[0], grow(INNER[1]))  # the room's inside and the window's reveal
S.probe_volume("probes_window", WINDOW[0], grow(WINDOW[1]))
S.export(os.path.abspath(out))
