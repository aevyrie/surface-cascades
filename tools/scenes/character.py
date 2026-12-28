"""Character: the test room (tools/scenes/test_room.py, as is) with Robot RoCKet (by TeKen_art30, CC BY 4.0, with fewer
triangles: assets/third_party/robot-rocket, robot_simplify.py), who waves, crouches and jumps on the floor: one skinned
mesh of four materials, his neon strips emissive. His panels are thinner than scene_lib.min_thickness, as third-party
models' may be.

figure(origin, yaw) builds him into the current Blender scene (zoo.py places him in bay 3.2).

  blender -b --factory-startup --python tools/scenes/character.py -- assets/scenes/character.glb
"""
import json, math, os, runpy, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import scene_lib as S
from mathutils import Vector

# the figure: its file, the objects of it that are exported (None: all), its clip, its images (exported as they are), its
# height in metres at the clip's start, and where it stands and faces in character.glb: 8 cm clear of the walls, boxes
# and spheres over the whole clip, the wave and the jump within the view of the camera "main"
GLB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/third_party/robot-rocket/robot.glb")
PARTS = None
CLIP = "metarig|metarigAction"
IMAGES = []
HEIGHT = 1.15
PLACE, YAW = (-0.7, 0.0, 0.35), math.radians(20)


def credit():
    """The figure's credit, as its file gives it (asset.copyright)."""
    with open(GLB, "rb") as f:
        b = f.read()
    return json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])["asset"]["copyright"]


def figure(origin, yaw):
    """The figure with its feet at origin (y-up) at the clip's start, facing (sin yaw, 0, cos yaw)."""
    had, acts = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(GLB), import_shading="NORMALS", disable_bone_shape=True, guess_original_bind_pose=False)
    new = [o for o in bpy.data.objects if o not in had]
    rig = next(o for o in new if o.type == "ARMATURE")
    for o in [o for o in new if o.type == "MESH" and PARTS is not None and o.name not in PARTS]:
        bpy.data.objects.remove(o)
        new.remove(o)
    parts = [o for o in new if o.type == "MESH"]
    # its clip alone, the keys spread to end on a frame of the scene's: the loop closes
    ad = rig.animation_data
    for tr in list(ad.nla_tracks):
        ad.nla_tracks.remove(tr)
    clip = next(a for a in bpy.data.actions if a not in acts and a.name.startswith(CLIP))
    for a in [a for a in bpy.data.actions if a not in acts and a is not clip]:
        bpy.data.actions.remove(a)
    end = clip.frame_range[1]
    k = math.ceil(end - 1e-3) / end
    for c in clip.layers[0].strips[0].channelbags[0].fcurves:
        for p in c.keyframe_points:
            p.co.x *= k
            p.handle_left.x *= k
            p.handle_right.x *= k
    clip.name = "figure"
    ad.action, ad.action_slot = clip, clip.slots[0]
    # its size at the clip's start, then its place (the file's figure faces glTF +z)
    sc = bpy.context.scene
    now = sc.frame_current
    sc.frame_set(0)
    z = []
    dg = bpy.context.evaluated_depsgraph_get()
    for o in parts:
        e = o.evaluated_get(dg)
        z += [(e.matrix_world @ v.co).z for v in e.data.vertices]
    sc.frame_set(now)
    s = HEIGHT / (max(z) - min(z))
    at = bpy.data.objects.new("figure", None)
    sc.collection.objects.link(at)
    for o in new:
        if o.parent is None:
            o.parent = at
    at.scale = (s, s, s)
    at.rotation_euler = (0, 0, yaw)
    at.location = S.B(origin) - Vector((0, 0, min(z) * s))
    print("FIGURE scale", s, "floor", min(z), "clip", end, "->", clip.frame_range[1], "frames;", sum(len(p.vertices) - 2 for o in parts for p in o.data.polygons), "triangles")


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--") + 1]
    # the room: test_room.py run as it is, with its export held back
    export = S.export
    S.export = lambda path: None
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_room.py"), run_name="__main__")
    S.export = export
    figure(PLACE, YAW)
    S.export(os.path.abspath(out), keep=IMAGES, copyright=credit())
