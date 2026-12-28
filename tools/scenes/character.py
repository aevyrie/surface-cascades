"""Character: the test room (tools/scenes/test_room.py, as is) with KayKit's Knight (assets/third_party/kaykit-adventurers,
by Kay Lousberg, CC0) walking in place on the floor behind the boxes: his six skinned meshes on one 41-joint skin, his
helmet, cape, a sword and a shield as rigid meshes on its bones, and the clip Walking_A. His meshes, material and
texture are the file's; the whole figure is scaled to HEIGHT. His cape is an open sheet: thinner than
scene_lib.min_thickness, as third-party models may be.

figure(origin, yaw) builds him into the current Blender scene (zoo.py places him in bay 3.2).

  blender -b --factory-startup --python tools/scenes/character.py -- assets/scenes/character.glb
"""
import math, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import scene_lib as S

# the figure: its file, the objects of it that are exported, the clip it walks to, its images (exported as they are), its
# height in metres at rest, from the lowest to the highest point of SPAN, and where it stands and faces in character.glb
GLB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/third_party/kaykit-adventurers/Knight.glb")
PARTS = ["Knight_ArmLeft", "Knight_ArmRight", "Knight_Body", "Knight_Head", "Knight_LegLeft", "Knight_LegRight",
         "Knight_Helmet", "Knight_Cape", "1H_Sword", "Badge_Shield"]
CLIP = "Walking_A"
IMAGES = ["knight_texture"]
SPAN, HEIGHT = ("Knight_Helmet", "Knight_LegLeft"), 1.75
# on the open floor by the red wall, 9 cm clear of the walls, boxes and spheres over the whole walk, facing the camera
# "main", which sees all of him
PLACE, YAW = (-1.4, 0.0, 0.4), math.radians(65)


def figure(origin, yaw):
    """The figure with its feet at origin (y-up), walking toward (sin yaw, 0, cos yaw)."""
    had, acts = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(GLB), import_shading="NORMALS", disable_bone_shape=True)
    new = [o for o in bpy.data.objects if o not in had]
    rig = next(o for o in new if o.type == "ARMATURE")
    for o in new:
        if o is not rig and o.name not in PARTS:
            bpy.data.objects.remove(o)
    parts = [bpy.data.objects[n] for n in PARTS]
    # the walk alone, its keys spread to end on a frame of the scene's (1.0667 s to 1.07 s): the loop closes
    ad = rig.animation_data
    for tr in list(ad.nla_tracks):
        ad.nla_tracks.remove(tr)
    walk = next(a for a in bpy.data.actions if a not in acts and a.name.startswith(CLIP))
    for a in [a for a in bpy.data.actions if a not in acts and a is not walk]:
        bpy.data.actions.remove(a)
    end = walk.frame_range[1]
    k = math.ceil(end - 1e-3) / end
    for c in walk.layers[0].strips[0].channelbags[0].fcurves:
        for p in c.keyframe_points:
            p.co.x *= k
            p.handle_left.x *= k
            p.handle_right.x *= k
    walk.name = "walk"
    ad.action, ad.action_slot = walk, walk.slots[0]
    # its size at rest, then its place (the file's figure stands at its origin and faces glTF +z)
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    z = [(o.matrix_world @ v.co).z for o in parts for v in o.data.vertices if o.name in SPAN]
    s = HEIGHT / (max(z) - min(z))
    rig.data.pose_position = "POSE"
    rig.rotation_mode = "XYZ"
    rig.scale = (s, s, s)
    rig.rotation_euler = (0, 0, yaw)
    rig.location = S.B(origin)
    print("FIGURE scale", s, "clip", end, "->", walk.frame_range[1], "frames;", sum(len(p.vertices) - 2 for o in parts for p in o.data.polygons), "triangles")


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--") + 1]
    # the room: test_room.py run as it is, with its export held back
    export = S.export
    S.export = lambda path: None
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_room.py"), run_name="__main__")
    S.export = export
    figure(PLACE, YAW)
    S.export(os.path.abspath(out), keep=IMAGES)
