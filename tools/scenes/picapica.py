"""PICA PICA: the mini diorama and a robot from "PICA PICA Assets" by SEED, Electronic Arts
(https://github.com/SEED-EA/pica-pica-assets, CC BY-NC 4.0; the files are assets/third_party/pica-pica/), put together
as Bevy's Solari example has them: the diorama ten times and the robot twice its file's size, a robot that drives a
square lap at 1 m/s with glowing eyes, one sun, and a partly cloudy sky that lights it behind a plain grey background.

The models' meshes are as they are. Changed for surface-rc: the robot is one rigid mover, whose quarter turns take
TURN s; its eye covers glow and are opaque, its status lights don't glow and the dark glass is opaque (all three as in
Solari's example); clear coat and transmission are left out.

Cameras: solari (the example's view), eye (the robot's height), overview, all of one room.

  blender -b --factory-startup --python tools/scenes/picapica.py -- assets/scenes/picapica.glb
"""
import json, math, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
import scene_lib as S

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "third_party", "pica-pica")
SUN = 12.0                                  # W/m^2
GREY = (.085, .095, .11)                    # radiance: the plain background, and the light of the sky on an upward face
SKY = (.0997, .0953, .075)                  # the sky map's strength for that light (the map is bluish: src/sky.rs)
MAP = "assets/scenes/sky/kloofendal-partly-cloudy.jpg"
MAP_TURN = 15.0                             # degrees: the photograph's sun toward the scene's
EYES = ((.871, .468, .0033), 60.0)          # colour, radiance
TURN = .4                                   # s
KEY_STEP = 2                                # frames
SUN_Q = Quaternion((.3219264, -.13334629, -.86597735, -.3586996))      # the example's light and camera (w, x, y, z)
CAM_Q = Quaternion((.989087, -.1466768, .013738206, .002037309))
CAM_P = Vector((.219417, 2.5764852, 6.9718704))

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
mats, keep = {}, set()


def mean_gb(im):
    """an image's mean green and blue (glTF: roughness, metallic)"""
    px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
    im.pixels.foreach_get(px)
    return px.reshape(-1, im.channels).mean(0)[1:3]


def plain(m, factors):
    """m, imported, as a plain opaque material (scene_lib.material): its base-colour texture as it is, its roughness and
    metal the file's factors times their texture's means"""
    if m not in mats:
        name = m.name.split(".")[0]
        m.name = name + " (imported)"
        bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        colour = bsdf.inputs["Base Color"]
        im = colour.links[0].from_node.image if colour.links else None
        rough, metal = factors[name]["roughness"], factors[name]["metal"]
        rm = next((n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image != im), None)
        if rm is not None:
            g, b = mean_gb(rm)
            rough, metal = rough * float(g), metal * float(b)
        glow = {"emission": EYES[0], "strength": EYES[1]} if name == "Lights" else {}
        q = mats[m] = S.material(name, tuple(colour.default_value)[:3], rough=rough, metal=metal, **glow)
        if im is not None:
            t = q.node_tree.nodes.new("ShaderNodeTexImage")
            t.image = im
            q.node_tree.links.new(t.outputs["Color"], q.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
            keep.add(im.name)
        print("MATERIAL", name, "colour", "texture" if im else [round(x, 2) for x in colour.default_value[:3]], "rough", round(rough, 2), "metal", round(metal, 2))
    return mats[m]


def factors_of(file):
    """roughness and metal factors of a .glb's materials, by name"""
    b = open(file, "rb").read()
    g = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    pbr = {m["name"]: m.get("pbrMetallicRoughness", {}) for m in g["materials"]}
    return {k: {"roughness": v.get("roughnessFactor", 1.0), "metal": v.get("metallicFactor", 1.0)} for k, v in pbr.items()}


def load(file, scale):
    """the file's meshes in world space at this scale, with plain materials"""
    had = set(bpy.data.objects)
    factors = factors_of(os.path.join(SRC, file))
    bpy.ops.import_scene.gltf(filepath=os.path.join(SRC, file))
    new = [o for o in bpy.data.objects if o not in had]
    bpy.context.view_layer.update()
    obs = []
    for o in [o for o in new if o.type == "MESH"]:
        me = S.mesh_copy(o, Matrix.Scale(scale, 4) @ o.matrix_world)
        for i, m in enumerate(list(me.materials)):
            me.materials[i] = plain(m, factors)
        while len(me.uv_layers) > 1:
            me.uv_layers.remove(me.uv_layers[1])
        ob = bpy.data.objects.new(o.name + "_", me)
        sc.collection.objects.link(ob)
        obs.append(ob)
    for o in new:
        bpy.data.objects.remove(o)
    v = [p.co for o in obs for p in o.data.vertices]
    print(file, len(obs), "meshes, z-up bounds", [[round(f(p[i] for p in v), 2) for i in range(3)] for f in (min, max)])
    return obs


load("mini_diorama_01.glb", 10.0)
parts = load("robot_01.glb", 2.0)
bpy.ops.object.select_all(action="DESELECT")
for o in parts:
    o.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
robot = parts[0]
robot.name = robot.data.name = "robot"

# ---- the lap: corners (x, z) and the heading of the side that leaves each (radians about y; 0 = +z)
Y = .05
LAP = [((-2.0, -2.1), math.pi / 2), ((2.2, -2.1), 0.0), ((2.2, 2.1), -math.pi / 2), ((-2.0, 2.1), -math.pi)]
keys, t = [], 0.0                            # (time, position, heading)
for i, (a, h) in enumerate(LAP):
    b, h1 = LAP[(i + 1) % 4]
    if i == 3:
        h1 -= 2 * math.pi
    d = math.dist(a, b)
    keys += [(t, a, h), (t + d, b, h)]
    t += d + TURN
keys.append((t, LAP[0][0], LAP[0][1] - 2 * math.pi))
n = round(t * S.FPS)
robot.rotation_mode = "QUATERNION"
prev = None
for f in list(range(0, n, KEY_STEP)) + [n]:
    s = min(f / S.FPS, t)
    k = max(i for i in range(len(keys) - 1) if keys[i][0] <= s + 1e-9)
    (t0, a, h0), (t1, b, h1) = keys[k], keys[k + 1]
    u = (s - t0) / (t1 - t0)
    robot.location = S.B((a[0] + (b[0] - a[0]) * u, Y, a[1] + (b[1] - a[1]) * u))
    q = Quaternion((0, 0, 1), h0 + (h1 - h0) * u)
    if prev is not None and prev.dot(q) < 0:
        q = -q
    prev = robot.rotation_quaternion = q
    robot.keyframe_insert("location", frame=f)
    robot.keyframe_insert("rotation_quaternion", frame=f)
sc.frame_start, sc.frame_end = 0, n

S.sun("sun", tuple(SUN_Q @ Vector((0, 0, 1))), (SUN, SUN, SUN))
sc["sky"] = list(SKY)
sc["environment"] = {"map": MAP, "turn": MAP_TURN, "background": list(GREY)}
sc["exposure"] = 1.0
ROOM = ((0.0, 1.2, 0.0), (3.4, 1.4, 3.2))
S.camera("solari", tuple(CAM_P), tuple(CAM_P + CAM_Q @ Vector((0, 0, -1))), vfov_deg=45.0, room=ROOM)
S.camera("eye", (.3, .55, 3.3), (-.5, .45, -1.6), vfov_deg=60.0, room=ROOM)
S.camera("overview", (3.8, 4.6, 5.6), (0.0, .5, -.3), vfov_deg=50.0, room=ROOM)
print("PICA PICA", sum(len(o.data.polygons) for o in sc.objects if o.type == "MESH"), "faces, lap", n, "frames, sun toward", SUN_Q @ Vector((0, 0, 1)))
S.export(os.path.abspath(out), keep=keep, copyright="PICA PICA Assets by SEED, Electronic Arts, CC BY-NC 4.0, modified")
