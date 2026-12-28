"""Character: the test room (tools/scenes/test_room.py, as is) with KayKit's Knight (assets/third_party/kaykit-adventurers,
by Kay Lousberg, CC0) walking in place on the floor behind the boxes: his six skinned meshes on one 41-joint skin, his
helmet, cape, a sword and a shield as rigid meshes on its bones, and the clip Walking_A. His meshes, material and
texture are the file's; the whole figure is scaled to KNIGHT_HEIGHT. His cape is an open sheet: thinner than
scene_lib.min_thickness, as third-party models may be.

add(origin, yaw) builds a figure of capsules instead, into the current Blender scene (zoo.py places it in bay 3.2): an
armature "Rig" of 15 bones with a 1 s looping walk cycle ("walk"), and one mesh "Character" of capsules (one per body
part, closed and consistently oriented, overlapping at the joints) skinned to it with up to 4 bone weights per vertex,
blended near the joints. Every part of it is thicker than scene_lib.min_thickness.

  blender -b --factory-startup --python tools/scenes/character.py -- assets/scenes/character.glb
"""
import math, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bmesh
import bpy
from mathutils import Vector
import scene_lib as S

WALK_MS = 1000.0            # walk cycle period
THICK = S.min_thickness()

# bones (y-up, character frame: facing +z): name, head, tail, parent, connected
BONES = [
    ("hips", (0, .92, 0), (0, 1.05, 0), None, False),
    ("spine", (0, 1.05, 0), (0, 1.25, 0), "hips", True),
    ("chest", (0, 1.25, 0), (0, 1.45, 0), "spine", True),
    ("neck", (0, 1.45, 0), (0, 1.53, 0), "chest", True),
    ("head", (0, 1.53, 0), (0, 1.70, 0), "neck", True),
]
for side, sx in (("L", 1), ("R", -1)):
    BONES += [
        (f"upper_arm.{side}", (.23 * sx, 1.42, 0), (.23 * sx, 1.15, 0), "chest", False),
        (f"lower_arm.{side}", (.23 * sx, 1.15, 0), (.23 * sx, .88, 0), f"upper_arm.{side}", True),
        (f"upper_leg.{side}", (.09 * sx, .92, 0), (.09 * sx, .50, 0), "hips", False),
        (f"lower_leg.{side}", (.09 * sx, .50, 0), (.09 * sx, .09, 0), f"upper_leg.{side}", True),
        (f"foot.{side}", (.09 * sx, .09, 0), (.09 * sx, .06, .16), f"lower_leg.{side}", True),
    ]
BONE = {b[0]: b for b in BONES}

# body parts: capsule between a and b of radius r (z scaled by zs), skinned to the listed bones
PARTS = [
    ("torso", (0, .98, 0), (0, 1.40, 0), .15, .7, ["hips", "spine", "chest", "neck"]),
    ("pelvis", (-.09, .92, 0), (.09, .92, 0), .10, .8, ["hips"]),
    ("neck", (0, 1.42, 0), (0, 1.55, 0), .055, 1, ["chest", "neck", "head"]),
    ("head", (0, 1.60, .01), (0, 1.62, .01), .11, 1, ["neck", "head"]),
]
for side, sx in (("L", 1), ("R", -1)):
    PARTS += [
        (f"arm.{side}", (.23 * sx, 1.40, 0), (.23 * sx, .90, 0), .05, 1, [f"upper_arm.{side}", f"lower_arm.{side}"]),
        (f"leg.{side}", (.09 * sx, .90, 0), (.09 * sx, .10, 0), .068, 1, ["hips", f"upper_leg.{side}", f"lower_leg.{side}"]),
        (f"foot.{side}", (.09 * sx, .055, -.04), (.09 * sx, .055, .15), .05, 1, [f"lower_leg.{side}", f"foot.{side}"]),
    ]
for p in PARTS:
    assert 2 * p[3] * min(p[4], 1) >= THICK, f"{p[0]} thinner than {THICK} m"



def seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length


def add(origin, yaw):
    """Build the character with its feet at origin (y-up), facing (sin yaw, 0, cos yaw)."""

    def W(p):
        """character frame (y-up, facing +z) -> Blender world"""
        c, s = math.cos(yaw), math.sin(yaw)
        return S.B((c * p[0] + s * p[2] + origin[0], p[1] + origin[1], -s * p[0] + c * p[2] + origin[2]))

    # armature
    arm = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", arm)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, h, t, parent, conn in BONES:
        eb = arm.edit_bones.new(name)
        eb.head, eb.tail = W(h), W(t)
        eb.roll = 0.0
        if parent:
            eb.parent = arm.edit_bones[parent]
            eb.use_connect = conn
    bpy.ops.object.mode_set(mode="OBJECT")

    RING = .04
    # mesh: one capsule per part (a UV sphere whose halves are pushed apart along the part's axis)
    mat = S.material("skin", (.7, .35, .2))
    bm = bmesh.new()
    part_of_vert = []
    for name, a, b, r, zs, bones in PARTS:
        A, Bv = Vector(a), Vector(b)   # character frame (y-up)
        L = (Bv - A).length
        q = Vector((0, 0, 1)).rotation_difference((Bv - A).normalized())
        tmp = bmesh.new()
        bmesh.ops.create_uvsphere(tmp, u_segments=16, v_segments=10, radius=r)
        # in the sphere's frame z is the capsule axis: push the halves apart, cut the cylinder into rings at most RING
        # apart (so skinning bends it smoothly and every triangle stays near one joint), rotate onto the axis, scale the
        # depth (the character's z), place
        for v in tmp.verts:
            v.co.z += L / 2 if v.co.z > 0 else -L / 2
        n_cut = int(L / RING)
        for k in range(1, n_cut + 1):
            z = -L / 2 + k * L / (n_cut + 1)
            bmesh.ops.bisect_plane(tmp, geom=tmp.verts[:] + tmp.edges[:] + tmp.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1))
        for v in tmp.verts:
            c = (A + Bv) / 2 + q @ v.co
            v.co = W((c.x, c.y, c.z * zs))
        vmap = {v: bm.verts.new(v.co) for v in tmp.verts}
        for f in tmp.faces:
            bm.faces.new([vmap[v] for v in f.verts])
        part_of_vert += [bones] * len(tmp.verts)
        tmp.free()
    # bisect_plane emits faces in an order that varies from run to run: order them by their vertex indices
    bm.verts.index_update()
    bm.faces.sort(key=lambda f: sum(i * 65536.0 ** (2 - k) for k, i in enumerate(sorted(v.index for v in f.verts)[:3])))
    bm.faces.index_update()
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Character")
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    body = bpy.data.objects.new("Character", me)
    bpy.context.collection.objects.link(body)
    body.parent = rig
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = rig

    # skin weights: per vertex, the part's bones by distance to their segments; bones within FALL of the nearest share
    FALL = .07
    groups = {b[0]: body.vertex_groups.new(name=b[0]) for b in BONES}
    for v, bones in zip(me.vertices, part_of_vert):
        d = {n: seg_dist(v.co, W(BONE[n][1]), W(BONE[n][2])) for n in bones}
        dmin = min(d.values())
        w = sorted(((max(0.0, 1 - (dd - dmin) / FALL) ** 2, n) for n, dd in d.items()), reverse=True)[:4]
        s = sum(x for x, _ in w)
        for x, n in w:
            if x > 0:
                groups[n].add([v.index], x / s, "REPLACE")

    # walk cycle in place: hip and arm swings, knee and elbow bends, a little hip bob and spine counter-twist.
    # Pose rotations are about each bone's local x (roll 0: the character's x axis), so + swings a vertical bone backward
    # for a bone pointing up and forward for one pointing down.
    sc = bpy.context.scene
    rig.rotation_mode = "XYZ"
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
    n = int(WALK_MS * S.FPS / 1000)
    for f in range(0, n + 1, 5):
        ph = 2 * math.pi * f / n
        pose = {
            "upper_leg.L": (.45 * math.sin(ph), 0, 0),
            "upper_leg.R": (-.45 * math.sin(ph), 0, 0),
            "lower_leg.L": (.6 * max(0.0, math.sin(ph - 1.6)) ** 1.5 + .05, 0, 0),
            "lower_leg.R": (.6 * max(0.0, math.sin(ph + 1.6)) ** 1.5 + .05, 0, 0),
            "foot.L": (.2 * math.sin(ph + .8), 0, 0),
            "foot.R": (-.2 * math.sin(ph + .8), 0, 0),
            "upper_arm.L": (-.4 * math.sin(ph), 0, -.08),
            "upper_arm.R": (.4 * math.sin(ph), 0, .08),
            "lower_arm.L": (-.35 - .2 * math.sin(ph), 0, 0),
            "lower_arm.R": (-.35 + .2 * math.sin(ph), 0, 0),
            "spine": (.05, .12 * math.sin(ph), 0),
            "chest": (0, .08 * math.sin(ph), 0),
            "head": (-.05, -.15 * math.sin(ph), 0),
        }
        for name, e in pose.items():
            pb = rig.pose.bones[name]
            pb.rotation_euler = e
            pb.keyframe_insert("rotation_euler", frame=f)
        hips = rig.pose.bones["hips"]
        hips.location = (0, .025 * abs(math.cos(ph)) - .02, 0)   # bone-local y is up for the hips
        hips.rotation_euler = (0, -.1 * math.sin(ph), 0)
        hips.keyframe_insert("location", frame=f)
        hips.keyframe_insert("rotation_euler", frame=f)
    rig.animation_data.action.name = "walk"

    print("CHARACTER", len(me.polygons), "faces", sum(len(p.vertices) - 2 for p in me.polygons), "triangles; min thickness", THICK)


KNIGHT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/third_party/kaykit-adventurers/Knight.glb")
KNIGHT_PARTS = ["Knight_ArmLeft", "Knight_ArmRight", "Knight_Body", "Knight_Head", "Knight_LegLeft", "Knight_LegRight",
                "Knight_Helmet", "Knight_Cape", "1H_Sword", "Badge_Shield"]
KNIGHT_CLIP = "Walking_A"
KNIGHT_TEXTURE = "knight_texture"
KNIGHT_HEIGHT = 1.75        # floor to the top of the helmet, at rest


def knight(origin, yaw):
    """The Knight with his feet at origin (y-up), walking toward (sin yaw, 0, cos yaw)."""
    had, acts = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(KNIGHT), import_shading="NORMALS", disable_bone_shape=True)
    new = [o for o in bpy.data.objects if o not in had]
    rig = next(o for o in new if o.type == "ARMATURE")
    for o in new:
        if o is not rig and o.name not in KNIGHT_PARTS:
            bpy.data.objects.remove(o)
    parts = [bpy.data.objects[n] for n in KNIGHT_PARTS]
    # the walk alone, its keys spread to end on a frame of the scene's (1.0667 s to 1.07 s): the loop closes
    ad = rig.animation_data
    for tr in list(ad.nla_tracks):
        ad.nla_tracks.remove(tr)
    walk = next(a for a in bpy.data.actions if a not in acts and a.name.startswith(KNIGHT_CLIP))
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
    # his size at rest, then his place (the file's figure stands at its origin and faces glTF +z)
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    z = [(o.matrix_world @ v.co).z for o in parts for v in o.data.vertices if o.name in ("Knight_Helmet", "Knight_LegLeft")]
    s = KNIGHT_HEIGHT / (max(z) - min(z))
    rig.data.pose_position = "POSE"
    rig.rotation_mode = "XYZ"
    rig.scale = (s, s, s)
    rig.rotation_euler = (0, 0, yaw)
    rig.location = S.B(origin)
    print("KNIGHT scale", s, "clip", end, "->", walk.frame_range[1], "frames;", sum(len(p.vertices) - 2 for o in parts for p in o.data.polygons), "triangles")


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--") + 1]
    # the room: test_room.py run as it is, with its export held back
    export = S.export
    S.export = lambda path: None
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_room.py"), run_name="__main__")
    S.export = export
    # feet on the open floor by the red wall, 9 cm clear of the walls, boxes and spheres over the whole walk, facing the
    # camera "main", which sees all of him.
    knight((-1.4, 0.0, 0.4), math.radians(65))
    S.export(os.path.abspath(out), keep=[KNIGHT_TEXTURE])
