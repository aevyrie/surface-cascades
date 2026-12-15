"""Test room: a closed 4 x 3 x 4 m room lit by a 1 x 1 m ceiling rectangle light, with red / green side walls, a tall
and a short white box, a rough gold sphere on the short box, an orange sphere light moving through the room (a direct
light that the boxes occlude part of the time) and a blue emissive sphere behind a wall stub in the back corner (an
emitter seen only through indirect paths: tests light leaking through a thin occluder).

  blender -b --factory-startup --python tools/scenes/test_room.py -- assets/scenes/test-room.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S

out = sys.argv[sys.argv.index("--") + 1]
S.reset()
white = S.material("white", (.75, .75, .75))
red = S.material("red", (.75, .15, .12))
green = S.material("green", (.15, .6, .15))
# wallpapered walls over painted panelling (cream stripes; red and green diamond prints on the side walls), a
# chequered tile floor and a rug
def papered(name, upper, panel, line):
    f = S.wainscot(upper, panel, line, panel, (.25, .16, .1))
    return S.material(name, tex=S.Tex(name, f, (.5, 3.0)))


cream = papered("cream_paper", S.stripes([(.82, .78, .66), (.72, .68, .56)], [.08, .045]), (.8, .79, .76), (.55, .54, .5))
red_paper = papered("red_paper", S.diamonds((.72, .12, .1), (.85, .45, .35), .25, .25), (.75, .15, .12), (.45, .08, .06))
green_paper = papered("green_paper", S.diamonds((.13, .55, .14), (.5, .78, .45), .25, .25), (.15, .6, .15), (.07, .33, .08))
floor = S.material("floor_tiles", tex=S.Tex("floor_tiles", *S.tiles([(.8, .78, .72), (.35, .38, .45)], (.6, .6, .58), .25, 4)))
# room: 4 x 3 x 4 m inside, 0.2 m walls
S.box("floor", (0, -.1, 0), (2.2, .1, 2.2), floor)
S.box("ceiling", (0, 3.1, 0), (2.2, .1, 2.2), white)
S.box("back", (0, 1.5, -2.1), (2.0, 1.5, .1), cream)
S.box("front", (0, 1.5, 2.1), (2.0, 1.5, .1), cream)
S.box("left", (-2.1, 1.5, 0), (.1, 1.5, 2.2), red_paper)
S.box("right", (2.1, 1.5, 0), (.1, 1.5, 2.2), green_paper)
RUG = (2.4, 1.4)
S.box("rug", (0, .005, .45), (RUG[0] / 2, .005, RUG[1] / 2),
      S.material("rug", tex=S.Tex("rug", S.rug(RUG, (.08, .12, .38), (.6, .08, .06), (.85, .6, .15), (.85, .8, .68)), fit=True)))
# ceiling light: a 1 x 1 m panel 2 cm deep whose underside emits radiance 5 (1, .95, .85)
S.box("ceiling_light", (0, 2.99, 0), (.5, .01, .5), white,
      face_mats={"-y": S.material("light", (.75, .75, .75), emission=(1, .95, .85), strength=5.0)}, extras={"light": "rect"})
S.box("tall_box", (-.8, .9, -.6), (.4, .9, .4), white)
S.box("short_box", (.8, .4, .5), (.45, .4, .45), white)
S.sphere("gold_sphere", (.8, 1.15, .5), .35, S.material("gold", (1, .78, .34), rough=.35, metal=1.0))
# wall stub (0.14 m: over two level-0 probe spacings) hiding a blue emitter in the back right corner
S.box("wall_stub", (1.1, .9, -1.2), (.07, .9, .6), white)
S.sphere("blue_emitter", (1.6, .5, -1.2), .18, S.material("blue_glow", (0, 0, 0), emission=(.2, .5, 1.0), strength=8.0))
# moving orange sphere light (radiance (12, 6.6, 2.4)), orbiting the room's centre
path = lambda t: (1.3 * math.cos(t * .0005), 2.0 + 0.3 * math.sin(t * .0005 * 1.7), 1.3 * math.sin(t * .0005))
lamp = S.sphere("orange_light", path(0), .15, S.material("orange", (0, 0, 0), emission=(1, .55, .2), strength=12.0), extras={"light": "sphere"})
S.key_path(lamp, path, 2 * math.pi / .0005, step_frames=2)
S.orbit_camera("main", (0, 1.2, 0), 0.35, 0.12, 1.8)
S.probe_volume("probes", (0, 1.5, 0), (2.05, 1.55, 2.05))  # the room's inside
S.export(os.path.abspath(out))
