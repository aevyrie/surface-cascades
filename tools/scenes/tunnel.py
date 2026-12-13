"""Tunnel: a long winding cave carved out of a rock block, lit through its entrance by the sky and a low sun, opening
into a dark chamber lit by small neon strips (emissive geometry, reached through the cascades only) and a lantern
(a sphere light) that circles the gold ball on its plinth. A 60 fps performance scene; its benchmark (scene extras
"bench": [eye, target] keyframes) walks in from outside.

The air is a union of rounded boxes subtracted from the rock (exact booleans); the rock is a 0.3 m shell round them
(over min_thickness(), scene_lib) behind a cliff face. Floors are a darker stone, the chamber's floor wet (glossy). The sky is
uniform: the mean of a horizon-to-zenith gradient over the directions seen through the entrance.

  blender -b --factory-startup --python tools/scenes/tunnel.py -- assets/scenes/tunnel.glb
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as S

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc["sky"] = [2.0, 1.9, 2.0]
sc["probe_spacing"] = .2

# air volumes: rounded boxes (center, half extents, rounding)
CARVES = [
    ((5.5, 1.5, -6.0), (6.5, 1.5, 1.5), 0.5),     # entrance tunnel
    ((10.5, 1.5, -3.0), (1.5, 1.5, 4.5), 0.5),
    ((7.0, 1.5, 0.0), (5.0, 1.5, 1.5), 0.5),
    ((3.5, 1.5, 3.75), (1.5, 1.5, 2.25), 0.5),
    ((10.5, 2.25, 5.75), (5.5, 2.25, 2.75), 0.6),  # chamber
    ((20.0, 1.5, 6.0), (4.0, 1.5, 1.5), 0.5),
    ((22.5, 1.5, -0.25), (1.5, 1.5, 7.75), 0.5),   # dead end
    ((4.0, 1.1, -8.2), (1.0, 1.1, 0.8), 0.3),      # alcoves
    ((6.0, 1.1, -3.9), (1.0, 1.1, 0.7), 0.3),
    ((12.7, 1.1, -3.5), (0.7, 1.1, 1.0), 0.3),
    ((20.3, 1.1, -2.0), (0.7, 1.1, 1.0), 0.3),
]
CH_C, CH_H = (10.5, 2.25, 5.75), (5.5, 2.25, 2.75)
PAL = [(1.0, 0.1, 0.5), (0.1, 0.9, 1.0), (0.2, 1.0, 0.2), (1.0, 0.45, 0.05),
       (0.55, 0.15, 1.0), (1.0, 0.9, 0.2), (1.0, 0.05, 0.05), (0.1, 0.25, 1.0)]

rock = S.material("rock", (.425, .391, .34))
floor = S.material("rock_floor", (.38, .34, .3), rough=.9)
wet = S.material("wet_floor", (.16, .15, .14), rough=.22)
grass = S.material("ground", (.3, .38, .2))

# the rock: a 0.3 m shell round the air (the air volumes grown by T) and the cliff face at x = 0..0.4, minus the air.
# Only the shell is solid, so no probes sit on rock surfaces that no light reaches.
T = .3
assert T >= S.min_thickness(30.0, sc["probe_spacing"])
block = S.box("rock", (.2, 2.3, 0.0), (.2, 2.7, 9.6), rock)
S.subtract(block, [S.rounded_box(f"shell_{i}", c, tuple(x + T for x in h), r + T, rock) for i, (c, h, r) in enumerate(CARVES)], "UNION")
S.subtract(block, [S.box("outside", (-10.0, 2.0, 0.0), (10.0, 10.0, 20.0), rock)])
S.subtract(block, [S.rounded_box(f"air_{i}", c, h, r, rock) for i, (c, h, r) in enumerate(CARVES)])


def rock_mat(c, n):
    if n[1] > .9 and c[1] < .03:
        in_ch = all(abs(c[i] - CH_C[i]) - CH_H[i] < .05 for i in range(3))
        return wet if in_ch else floor
    return rock


S.assign_faces(block, rock_mat)
S.box("ground", (-2.0, -.2, 0.0), (2.0, .2, 9.6), grass)

S.box("plinth", (10.5, .5, 5.75), (.6, .5, .6), S.material("plinth", (.8, .8, .8), rough=.6))
S.sphere("gold_ball", (10.5, 1.4, 5.75), .4, S.material("gold", (1, .78, .34), rough=.3, metal=1.0))

# neon panels (centre, half extents, palette index); the four ceiling dots are brighter
panels = []
for i in range(7):  # back wall z = 8.5
    y = [1.3, 2.1, 2.9][i % 3]
    panels.append(((6.2 + i * 1.45, y, 8.49), (.04, .35, .03) if i % 2 == 1 else (.35, .04, .03), i % 8))
for i in range(6):  # front wall z = 3
    y = [1.0, 1.8, 2.6][i % 3]
    panels.append(((6.8 + i * 1.6, y, 3.01), (.04, .3, .03) if i % 2 == 1 else (.3, .04, .03), (i + 3) % 8))
panels.append(((15.99, 1.6, 3.7), (.03, .4, .04), 1))  # end wall x = 16
panels.append(((15.99, 1.6, 8.0), (.03, .4, .04), 0))
for i in range(4):  # ceiling dots
    panels.append(((7.5 + i * 2.0, 4.49, 5.75 + (.8 if i % 2 == 1 else -.8)), (.05, .02, .05), (i * 3 + 2) % 8))
# strips 12 cm across and deep (over one SDF voxel, 0.11 m), set into their wall (normal axis: the thinnest one)
neon = {}
for k, (c, h, p) in enumerate(panels):
    ax = min(range(3), key=lambda i: h[i])
    side = 1 if c[ax] < CH_C[ax] else -1  # toward the chamber
    c = tuple(c[i] + (side * (.06 - h[i]) if i == ax else 0) for i in range(3))
    h = tuple(max(x, .06) for x in h)
    strength = 120.0 if k >= len(panels) - 4 else 60.0
    if (p, strength) not in neon:
        neon[(p, strength)] = S.material(f"neon_{p}_{int(strength)}", (.05, .05, .05), emission=PAL[p], strength=strength)
    S.box(f"neon_{k}", c, h, neon[(p, strength)])

# lantern: a sphere light circling the plinth
lantern = lambda t: (10.5 + 3.5 * math.cos(t * .0004), 1.7 + .4 * math.sin(t * .0004 * 2.3), 5.75 + 1.8 * math.sin(t * .0004))
lamp = S.sphere("lantern", lantern(0), .15, S.material("lantern", (0, 0, 0), emission=(1, .6, .25), strength=40.0),
                subdiv=4, extras={"light": "sphere"})
S.key_path(lamp, lantern, 2 * math.pi / .0004, step_frames=5)

S.sun("sun", (-.85, .42, .2), (7.0, 6.3, 5.2))
S.camera("chamber", (15.2, 2.4, 5.0), (10.5, 1.5, 5.75))
sc["bench"] = [
    [-3.0, 1.8, -6.0, 4.0, 1.5, -6.0],
    [6.0, 1.6, -6.0, 10.5, 1.5, -6.0],
    [10.5, 1.6, -6.5, 10.5, 1.5, 0.0],
    [10.5, 1.6, 0.0, 4.0, 1.5, 0.0],
    [3.5, 1.6, 0.0, 3.5, 1.5, 5.0],
    [3.5, 1.8, 4.5, 10.5, 1.6, 5.75],
    [15.2, 2.4, 5.0, 10.5, 1.5, 5.75],
]
grow = lambda h: tuple(x + .05 for x in h)
for i, (c, h, r) in enumerate(CARVES):  # the air, and outside in front of the cliff
    S.probe_volume(f"probes_{i}", c, grow(h))
S.probe_volume("probes_outside", (-1.775, 2.45, 0.0), (2.225, 2.5, 9.65))
S.export(os.path.abspath(out))
