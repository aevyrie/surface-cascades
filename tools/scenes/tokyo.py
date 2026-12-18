"""Tokyo: "Littlest Tokyo" by Glen Fox (glenatron, https://sketchfab.com/models/94b24a60dc1b48248de50bf087c0f042,
CC-BY 4.0; the file is assets/third_party/littlest-tokyo/LittlestTokyo.glb, the three.js examples' copy), a
street-corner diorama with a tram, a lucky cat and shops.

Two glTF scenes in one glb, sharing the meshes and textures (scene_lib docs, Variants):
- day (the default; surface-rc scene tokyo): golden hour, a warm low sun down the street and a dusk sky; the street
  lamps glow faintly, the paper lanterns and the shop interiors glow.
- night (tokyo.glb#night; surface-rc scene tokyo-night): a dim cool moon and a dark blue sky; the practical lights
  carry the scene: the street lamps bright, a rect light over each of the four lit shop windows shining down onto
  the pavement in front of it, the interiors and the paper lanterns more strongly emissive.

The street lamps are the model's own fixtures: the five round glass lenses facing down under their shades (parts of
the glass mesh) become emissive surfaces of their own, each a rect light (gltf_scene.rs: the smallest rectangle round
the lens, carrying the lens's power).

The model is imported with Blender's glTF importer (which decodes its Draco meshes) and rebuilt for surface-rc:
- Real-world size: UNIT m per model unit (3 m storeys, a 2.7 m wide tram), the base centred on the origin with its
  underside at y = 0; the diorama is about 16 x 13 x 16.5 m.
- Removed: the inverted-hull outline meshes (material "outline": a raster toon trick, a dark shell round every object
  to any path tracer) and the near-transparent glow cards (material "Material #5518").
- Movers: the animation ("Take 001", 10 s, looping) moves many small nodes; surface-rc takes at most 8 rigid movers
  (raster.rs MAX_MV). The groups named in MOVERS (an animated node with everything below it) become one rigid mesh
  each, keyed with the group node's world pose (location and rotation; the parts that move within a group, and
  scale keys, hold their first frame). Every other animated part holds its first frame as static geometry.
- The skinned meshes (the cat and the birds, one armature of 32 joints) are joined into one skinned mesh and keep
  their animation.
- Every other mesh is static geometry, transforms applied.
- Textures and UVs are kept as they are (base colour, metallic-roughness, occlusion, the interiors' emission); a
  renderer without base-colour textures uses each material's mean texture colour (mesh.rs).
- The night scene's lamp lenses, interiors and lantern cable are copies of the day's objects with brighter materials
  (the cable's copy keeps the day's animation).

Thickness (scene_lib module docs): the model's walls, boxes and buildings are mostly open shells and sheets, single
surfaces that shadows pass through. Every open shell and sheet of the static meshes of at least THICK_AREA gets
scene_lib.min_thickness behind its faces (scene_lib.thicken_sheets with shells); the shop interiors (an emitter) and
the lamp lenses (flat rect lights) stay single surfaces. The smaller parts (railings, wires, small signs) stay thinner
than min_thickness and leak light; the foliage and wires are alpha-masked cards, solid in the SDF, and stay as they
are.

Cameras: street (the front street at eye height), corner (the corner shop and the tram from above the crossing),
overview (the whole diorama), and fly (animated: a 10 s flight from the street round the corner up to the overview,
for the perf bench), in both scenes.

  blender -b --factory-startup --python tools/scenes/tokyo.py -- assets/scenes/tokyo.glb
"""
import bmesh, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from mathutils import Matrix, Quaternion, Vector
import scene_lib as S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets", "third_party", "littlest-tokyo", "LittlestTokyo.glb")
UNIT = 0.03                         # m per model unit
CENTRE = Vector((-85.0, 24.7, -211.3))  # imported (Blender z-up) frame: the base's centre (x, y) and underside (z)
ANIM_MS = 10000.0                   # length of "Take 001"
KEY_STEP = 2                        # movers are keyed every KEY_STEP frames
# animated group node -> mover name
MOVERS = {
    "Object675": "tram",            # the tram running round the elevated track (with its bogies)
    "body": "sprite",               # the little green creature hopping on the pavement
    "Object078": "cat_paw",         # the beckoning paw of the lucky cat on the roof
    "Object608": "ac_fan",          # the roof air-conditioner's fan
    "Object689": "hanging_sign",    # a sign swinging on its bracket
    "wire2": "lantern_wire",        # the cable with the three paper lanterns
    "Object532": "shutter",         # a frame turning on a side wall
    "wire1": "cable",               # a cable over the street
}
LANTERNS = ["Object081", "Object332", "Object682"]   # the paper lanterns (on wire2)
G = Matrix.Scale(UNIT, 4) @ Matrix.Translation(-CENTRE)   # imported frame -> metres, base centred

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc.name = "day"
# keyframes land at the scene's frame rate (S.FPS): time t s is frame t * FPS
bpy.ops.import_scene.gltf(filepath=SRC)
sc.frame_set(0)
coll = sc.collection


def mats_of(o):
    return {m.name for m in o.data.materials if m}


def top_animated(o):
    """the topmost animated ancestor of o (o included) that isn't the armature, else None"""
    top = None
    while o is not None:
        if o.type != "ARMATURE" and o.animation_data and o.animation_data.action:
            top = o
        o = o.parent
    return top


def link_new(name, me):
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def baked_mesh(o, M):
    """a copy of o's mesh with M applied to its vertices (winding kept outward under a mirror)"""
    me = o.data.copy()
    me.transform(M)
    if M.determinant() < 0:
        me.flip_normals()
    return me


def join(name, obs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    if len(obs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = name
    return ob


meshes = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
# the importer's bone display shape, the toon outlines and the glow cards
for o in meshes:
    if not o.data.materials or mats_of(o) & {"outline", "Material #5518", "Material_5518"}:
        bpy.data.objects.remove(o)
meshes = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
skinned = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)]
groups = {k: [] for k in MOVERS}
static = []
for o in meshes:
    if o in skinned:
        continue
    t = top_animated(o)
    (groups[t.name] if t is not None and t.name in MOVERS else static).append(o)
assert all(groups.values()), groups

# ---- materials: the shop interiors glow, the paper lanterns are lit from inside
interiors = bpy.data.materials["interiors"].node_tree.nodes["Principled BSDF"]
interiors.inputs["Emission Strength"].default_value = 2.0
lantern = bpy.data.materials["normal"].copy()
lantern.name = "lantern"
lp = lantern.node_tree.nodes["Principled BSDF"]
lp.inputs["Emission Color"].default_value = (1.0, .42, .16, 1)
lp.inputs["Emission Strength"].default_value = 4.0
for name in LANTERNS:
    for o in groups["wire2"]:
        if o.parent is not None and o.parent.parent is not None and o.parent.parent.name == name:
            o.data = o.data.copy()
            o.data.materials.clear()
            o.data.materials.append(lantern)

# ---- movers: each group's world pose over the animation, sampled before anything is reparented
n_frames = int(ANIM_MS * S.FPS / 1000)
frames = list(range(0, n_frames + 1, KEY_STEP))
poses = {k: [] for k in MOVERS}
for f in frames:
    sc.frame_set(f)
    for k in MOVERS:
        poses[k].append((G @ bpy.data.objects[k].matrix_world).decompose())
sc.frame_set(0)

# skinned meshes' world bounds at a few times, to check the skin survives the rebuild
CHECK = [0, 333, 777]


def skin_bounds(obs, M):
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in obs:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        pts += [M @ (e.matrix_world @ v.co) for v in me.vertices]
        e.to_mesh_clear()
    return [Vector([f(p[i] for p in pts) for i in range(3)]) for f in (min, max)]


before = []
for f in CHECK:
    sc.frame_set(f)
    before.append(skin_bounds(skinned, G))
sc.frame_set(0)

movers = []
for k, name in MOVERS.items():
    t0, r0, _ = poses[k][0]
    node0 = Matrix.LocRotScale(t0, r0, None)
    parts = [link_new(name, baked_mesh(o, node0.inverted() @ G @ o.matrix_world)) for o in groups[k]]
    ob = join(name, parts)
    ob.rotation_mode = "QUATERNION"
    prev = None
    for f, (t, r, _) in zip(frames, poses[k]):
        if prev is not None and prev.dot(r) < 0:
            r = Quaternion(-r)
        prev = r
        ob.location, ob.rotation_quaternion = t, r
        ob.keyframe_insert("location", frame=f)
        ob.keyframe_insert("rotation_quaternion", frame=f)
    movers.append(ob)

statics = [(o.name, link_new("static", baked_mesh(o, G @ o.matrix_world))) for o in static]

# ---- the skin: one skinned mesh, the armature at metres
arm = bpy.data.objects["Armature"]
ad = arm.animation_data
bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot)
assert all(fc.data_path.startswith("pose.bones") for fc in bag.fcurves), "the armature object itself is animated"
skin = join("cat_and_birds", skinned)
w = G @ arm.matrix_world
k_arm = w.to_scale()
assert max(k_arm) - min(k_arm) < 1e-6 * max(k_arm), "non-uniform armature scale"
arm.parent = None
arm.matrix_world = w

# everything else of the import (the old meshes and the node hierarchy) goes; the static meshes take their names
keep = set(movers) | {o for _, o in statics} | {arm, skin}
for o in list(bpy.data.objects):
    if o not in keep:
        bpy.data.objects.remove(o)
for name, o in statics:
    o.name = o.data.name = name
statics = [o for _, o in statics]

bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
skin.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
# pose translations (keyed, and the held pose of the joints without keys) are in armature units, which the applied
# scale shrank
for pb in arm.pose.bones:
    pb.location = pb.location * k_arm[0]
for fc in bag.fcurves:
    if fc.data_path.endswith(".location"):
        for kp in fc.keyframe_points:
            for p in (kp.co, kp.handle_left, kp.handle_right):
                p[1] *= k_arm[0]
        fc.update()
for f, b in zip(CHECK, before):
    sc.frame_set(f)
    a = skin_bounds([skin], Matrix())
    err = max((a[i] - b[i]).length for i in range(2))
    assert err < 1e-3, f"skin moved by the rebuild: {err} m at frame {f}"
sc.frame_set(0)

# ---- day: the sun, a dusk sky, the street lamps
sc["sky"] = [.16, .21, .32]
sc["exposure"] = 1.6
S.sun("sun", (-.88, .30, .37), (14.0, 9.5, 5.0))
# the street lamps' lenses: the parts of the glass mesh facing down (net normal within 25 deg of straight down) of at
# least LENS_AREA: the corner pole's lamp, the one on the shop front, the three hanging over the tram street
LAMP = (1.0, .78, .5)
LENS_AREA = .05                     # m²; the lenses are .07 and .12, the glass's other downward parts far smaller
glass = next(o for o in statics if o.name == "Object649_glassmat_0")
part = S.mesh_parts(glass.data, 1e-4 * UNIT)   # the import's weld, in metres
fn = np.empty(len(glass.data.polygons) * 3, np.float32)
glass.data.polygons.foreach_get("normal", fn)
fa = np.empty(len(glass.data.polygons), np.float32)
glass.data.polygons.foreach_get("area", fa)
an = np.zeros((part.max() + 1, 3))
np.add.at(an, part, fn.reshape(-1, 3) * fa[:, None])
area = np.linalg.norm(an, axis=1)
lens_parts = [p for p in range(len(an)) if area[p] >= LENS_AREA and an[p, 2] < -.9 * area[p]]
assert len(lens_parts) == 5, [(p, area[p], an[p] / area[p]) for p in range(len(an)) if area[p] >= LENS_AREA]
lenses = S.split_faces(glass, [np.flatnonzero(part == p) for p in lens_parts], "lamp_lens")
lamp = S.material("lamp", (1, 1, 1), emission=LAMP, strength=4.0)
for o in lenses:
    o.data.materials.clear()
    o.data.materials.append(lamp)
    for f in o.data.polygons:
        f.material_index = 0
    o["light"] = "rect"

# ---- thickness: the open shells and sheets of the static meshes, but the interiors and the alpha-masked cards
THICK_AREA = .25                    # m²
def alpha_masked(m):
    a = m and m.node_tree and m.node_tree.nodes.get("Principled BSDF")
    return bool(a) and (a.inputs["Alpha"].is_linked or a.inputs["Alpha"].default_value < 1)
n_thick = 0
for ob in statics:
    if "interiors" in {m.name for m in ob.data.materials}:
        continue
    assert ob.matrix_world == Matrix(), ob.name
    skip = [i for i, m in enumerate(ob.data.materials) if alpha_masked(m)]
    n_thick += S.thicken_sheets(ob, S.min_thickness(), THICK_AREA, 1e-4 * UNIT, shells=True, skip_mats=skip)
print("THICKENED", n_thick, "parts")

# ---- night: everything but the sun, the lamps, the interiors and the lantern cable as they are; those three as
# brighter copies; a rect light over each lit shop window; a dim cool moon and a dark blue sky
night = S.variant_scene("night")
interior_ob = next(o for o in statics if "interiors" in {m.name for m in o.data.materials})
lantern_ob = movers[list(MOVERS).index("wire2")]
for ob in statics + movers + [arm, skin]:
    if ob not in (interior_ob, lantern_ob):
        night.collection.objects.link(ob)
lamp_night = S.material("lamp_night", (1, 1, 1), emission=LAMP, strength=100.0)
for ob in lenses:
    o = S.with_material(ob, ob.name + "_night", lamp_night)
    o["light"] = "rect"
    night.collection.objects.link(o)
interiors_night = bpy.data.materials["interiors"].copy()
interiors_night.name = "interiors_night"
interiors_night.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 6.0
night.collection.objects.link(S.with_material(interior_ob, interior_ob.name + "_night", interiors_night))
lantern_night = lantern.copy()
lantern_night.name = "lantern_night"
lantern_night.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 20.0
o = lantern_ob.copy()
o.name = lantern_ob.name + "_night"
o.data = lantern_ob.data.copy()
o.data.name = o.name
o.data.materials[o.data.materials.find("lantern")] = lantern_night
night.collection.objects.link(o)


def rect_light(name, corners, down, mat):
    """a one-sided rectangle (y-up corners in order) emitting toward `down`, tagged as a rect light, in the night"""
    bm = bmesh.new()
    f = bm.faces.new([bm.verts.new(S.B(c)) for c in corners])
    bm.normal_update()
    if f.normal.dot(S.B(down)) < 0:
        f.normal_flip()
    ob = S._object(name, bm, [mat], extras={"light": "rect"})
    sc.collection.objects.unlink(ob)
    night.collection.objects.link(ob)


# over each lit shop window (the interiors' boxes), just outside it below the lintel: a strip 0.3 m deep along the
# window, shining down onto the pavement in front
shop = S.material("shop_light", (1, 1, 1), emission=(1.0, .74, .45), strength=12.0)
D = .3
rect_light("shop_west", [(-4.0, 2.8, 0.0), (-4.0 - D, 2.8, 0.0), (-4.0 - D, 2.8, 4.3), (-4.0, 2.8, 4.3)], (0, -1, 0), shop)
rect_light("shop_south", [(-3.4, 3.3, 4.5), (-.8, 3.3, 4.5), (-.8, 3.3, 4.5 + D), (-3.4, 3.3, 4.5 + D)], (0, -1, 0), shop)
rect_light("shop_north", [(-.2, 2.2, -3.35), (.67, 2.2, -3.35), (.67, 2.2, -3.35 - D), (-.2, 2.2, -3.35 - D)], (0, -1, 0), shop)
# the corner shop's window faces (-1, 0, -1)/sqrt(2); its line runs along (1, 0, -1)/sqrt(2) through (-1.72, -2.45)
c, t, n = Vector((-1.85, 2.8, -2.58)), Vector((.707, 0, -.707)) * 1.25, Vector((-.707, 0, -.707)) * D
rect_light("shop_corner", [tuple(c - t), tuple(c + t), tuple(c + t + n), tuple(c - t + n)], (0, -1, 0), shop)
night["sky"] = [.002, .0035, .009]
night["exposure"] = 5.0
moon = S.sun("moon", (.45, .62, -.64), (.10, .14, .24))
sc.collection.objects.unlink(moon)
night.collection.objects.link(moon)

# ---- cameras
FAR = 200.0
STREET = ((-7.2, 1.7, 7.4), (3.0, 3.6, 4.6))
CORNER = ((11.5, 4.5, 11.5), (1.5, 3.5, 2.5))
OVER = ((17.5, 12.0, 17.5), (0.0, 5.5, 0.0))
ROOM = ((0.0, 6.5, 0.0), (8.5, 6.5, 8.5))
S.camera("street", *STREET, vfov_deg=60, far=FAR, room=ROOM)
S.camera("corner", *CORNER, vfov_deg=55, far=FAR, room=ROOM)
S.camera("overview", *OVER, vfov_deg=50, far=FAR, room=ROOM)

# fly-through: street -> corner -> overview over the animation's 10 s (smoothstep per leg), keyed every 0.1 s
fly = S.camera("fly", *STREET, vfov_deg=60, far=FAR, room=ROOM)
fly.rotation_mode = "QUATERNION"
LEGS = [STREET, CORNER, OVER]
prev = None
for f in range(0, n_frames + 1, 10):
    u = f / n_frames * (len(LEGS) - 1)
    i = min(int(u), len(LEGS) - 2)
    s = u - i
    s = s * s * (3 - 2 * s)
    lerp = lambda a, b: tuple(a[j] + (b[j] - a[j]) * s for j in range(3))
    m = S.look_at(lerp(LEGS[i][0], LEGS[i + 1][0]), lerp(LEGS[i][1], LEGS[i + 1][1]))
    q = m.to_quaternion()
    if prev is not None and prev.dot(q) < 0:
        q = Quaternion(-q)
    prev = q
    fly.location, fly.rotation_quaternion = m.to_translation(), q
    fly.keyframe_insert("location", frame=f)
    fly.keyframe_insert("rotation_quaternion", frame=f)

sc.frame_start, sc.frame_end = night.frame_start, night.frame_end = 0, n_frames
for ob in sc.objects:
    if ob.type == "CAMERA":
        night.collection.objects.link(ob)
print("TOKYO", len(statics), "static meshes,", sum(len(o.data.polygons) for o in statics), "static faces;",
      len(movers), "movers", [(o.name, len(o.data.polygons)) for o in movers], "; skin", len(skin.data.polygons), "faces")
S.export(os.path.abspath(out))
