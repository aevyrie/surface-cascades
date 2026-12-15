"""Cornell box: closed-on-five-sides room lit by one ceiling rectangle light; red / green side walls (colour
bleeding), a short and a tall rotated block (contact shadows, interreflection), a rough gold sphere on the short block
(glossy), and a blue diffuse sphere orbiting under the light (a mover: moving shadow and bleeding).

  blender -b --factory-startup --python tools/scenes/cornell.py -- assets/scenes/cornell.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S

out = sys.argv[sys.argv.index("--") + 1]
S.reset()
white = S.material("white", (.725, .71, .68))
# painted walls with faint vertical panel seams every 0.5 m (the floor, ceiling and blocks plain)
seams = lambda name, col: S.material(name, col, tex=S.Tex(name, S.panel_lines(col, tuple(.8 * c for c in col), .5), (.5, 2.0)))
red = seams("red", (.63, .065, .05))
green = seams("green", (.14, .45, .091))
back = seams("back", (.725, .71, .68))
# room: 2 x 2 x 2 m inside, walls 0.2 m thick, open toward +z
S.box("floor", (0, -.1, 0), (1.2, .1, 1.2), white)
S.box("ceiling", (0, 2.1, 0), (1.2, .1, 1.2), white)
S.box("back", (0, 1, -1.1), (1.0, 1.0, .1), back)
S.box("left", (-1.1, 1, 0), (.1, 1.0, 1.2), red)
S.box("right", (1.1, 1, 0), (.1, 1.0, 1.2), green)
# ceiling light: a 0.5 x 0.4 m fixture whose underside emits radiance 16 (1, .85, .6)
S.box("light", (0, 1.995, 0), (.25, .005, .2), S.material("fixture", (.78, .78, .78)),
      face_mats={"-y": S.material("light", (.78, .78, .78), emission=(1, .85, .6), strength=16.0)}, extras={"light": "rect"})
S.box("short_block", (.35, .3, .35), (.3, .3, .3), white, rot_y=-0.3)
S.box("tall_block", (-.35, .6, -.35), (.3, .6, .3), white, rot_y=0.3)
S.sphere("gold_sphere", (.35, .82, .35), .22, S.material("gold", (1, .78, .34), rough=.3, metal=1.0))
orb = lambda t: (0.6 * math.cos(t * .0006), 1.45 + 0.08 * math.sin(t * .0006 * 2), 0.6 * math.sin(t * .0006))
blue = S.sphere("blue_sphere", orb(0), .18, S.material("blue", (.05, .2, .85)))
S.key_path(blue, orb, 2 * math.pi / .0006)
S.orbit_camera("front", (0, 1, 0), 0.0, 0.0, 3.4)
S.orbit_camera("sphere", (.6, 1.45, 0), 0.0, -.3, .55)  # the orbiting sphere at time 0, next to the green wall
S.probe_volume("probes", (0, 1, .1), (1.05, 1.05, 1.15))  # the box's inside and the open front
S.probe_volume("probes_front", (0, 1, 1.2), (1.25, 1.25, .05))  # the walls' front edges
S.export(os.path.abspath(out))
