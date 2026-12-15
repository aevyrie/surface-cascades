"""Street: "Stylized Little Japanese Town Street" by Michał Solarek
(https://sketchfab.com/3d-models/stylized-little-japanese-town-street-200fc33b8a2b4da98e71590feeb255a8, CC-BY 4.0; the
files are assets/third_party/japanese-street/), a lane of two- and three-storey houses and shops crossing a canal on a
wooden bridge, with paper lanterns, potted plants, overhead wires and a vending machine.

Two glTF scenes in one glb, sharing the houses' meshes and textures (scene_lib docs, Variants):
- day (the default; surface-rc scene street): a mid-morning sun across the lane, a clear sky.
- night (street.glb#night; surface-rc scene street-night): a dark sky and a faint moon; the paper lanterns glow and
  light the lane (the middle lantern of each stack of three is a sphere light, the others glow), and the windows
  glow warm, lighting the lane through the cascades.

The model is rebuilt for surface-rc:
- Real-world size: UNIT m per model unit (centimetres: 2.5 m storeys, 23 cm lanterns), the lane at y = 0, the
  footprint centred on the origin; the diorama is about 10.4 x 7.6 x 14.3 m.
- Materials: base-colour textures as they are, roughness ROUGH (the mean of the source's metallic-roughness
  textures, 0.85-0.87 for all but one small one; their metallic is 0), no normal or occlusion maps
  (scene_lib.plain_materials); only the base-colour images are kept in assets/third_party.
- Single-surface sheets (awnings, signs) get the minimum thickness (scene_lib.thicken_sheets).
- Lanterns and window panes are found by shape and texture colour: lanterns are round red parts 15-30 cm across,
  panes flat blue-grey parts 25-60 cm across. They become objects of their own: by day as they are, by night copies
  of glowing materials.

Cameras: lane (down the lane at eye height toward the bridge), bridge (on the bridge, along the canal), overview (the
whole diorama from above a corner), and fly (animated: a 10 s flight from the overview down into the lane and onto the
bridge, for the perf bench), in both scenes.

  blender -b --factory-startup --python tools/scenes/street.py -- assets/scenes/street.glb
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bmesh, bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
import scene_lib as S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets", "third_party", "japanese-street", "scene.gltf")
UNIT = 0.01                                 # m per model unit
CENTRE = Vector((-20.0, 20.0, 0.0))         # imported (Blender z-up) frame: the footprint's centre (x, y), the lane (z)
G = Matrix.Scale(UNIT, 4) @ Matrix.Translation(-CENTRE)
ROUGH = .86

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc.name = "day"
bpy.ops.import_scene.gltf(filepath=SRC)
coll = sc.collection

# ---- static meshes in metres with plain materials, named after their house (the mesh node's parent)
src = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
names = {o.name: [m.name for m in o.data.materials] for o in src}
mats = S.plain_materials(SRC, rough_metal=(ROUGH, 0.0))
meshes = []
for o in src:
    me = o.data.copy()
    me.transform(G @ o.matrix_world)
    if (G @ o.matrix_world).determinant() < 0:
        me.flip_normals()
    for i, n in enumerate(names[o.name]):
        me.materials[i] = mats[n]
    meshes.append(((o.parent.name if o.parent else o.name).replace("DomekRdy_", "").lower(), me))
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
obs = []
for name, me in meshes:
    me.name = name
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    obs.append(ob)

# ---- lanterns and window panes: connected parts by size and mean base colour (at the faces' UV centroids)
lanterns, panes = [], []                    # (object, faces, centre (z-up))
for ob in obs:
    me = ob.data
    if not me.materials[0].node_tree.nodes.get("Image Texture"):
        continue
    texel = S.face_texels(me, me.materials[0].node_tree.nodes["Image Texture"].image)
    part = S.mesh_parts(me, 1e-4)
    area = np.empty(len(me.polygons), np.float32)
    me.polygons.foreach_get("area", area)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    order = np.argsort(part, kind="stable")
    cuts = np.flatnonzero(np.diff(part[order])) + 1
    for fs in np.split(order, cuts):
        vs = co[sorted({v for f in fs for v in me.polygons[f].vertices})]
        lo, hi = vs.min(0), vs.max(0)
        ext = np.sort(hi - lo)
        r, g, b = (texel[fs] * area[fs, None]).sum(0) / area[fs].sum()
        if .15 < ext[0] and ext[2] < .3 and ext[2] < 1.3 * ext[0] and r > 2.5 * g:
            lanterns.append((ob, fs, (lo + hi) / 2))
        elif ext[0] < .03 and .25 < ext[1] and ext[2] < .6 and b > r > g:
            panes.append((ob, fs, (lo + hi) / 2))
print("LANTERNS", len(lanterns), "PANES", len(panes))
assert len(lanterns) == 15, len(lanterns)

# stacks of three lanterns on one cord (centres within 10 cm horizontally): the middle one of each is a sphere light
stacks = []
for ln in lanterns:
    st = next((st for st in stacks if np.hypot(*(st[0][2][:2] - ln[2][:2])) < .1), None)
    if st is None:
        stacks.append([ln])
    else:
        st.append(ln)
assert sorted(len(st) for st in stacks) == [3] * 5, [len(st) for st in stacks]
middle = [sorted(st, key=lambda ln: ln[2][2])[1] for st in stacks]


# ---- the lit parts become objects of their own (day: as they are), per house: each middle lantern, the other
# lanterns, the window panes; then every sheet gets the minimum thickness (the larger panes among them)
lit = []                                    # (object, kind)
for ob in obs:
    sets = [([ln[1] for ln in middle if ln[0] is ob], "light"),
            ([ln[1] for ln in lanterns if ln[0] is ob and not any(ln is m for m in middle)], "lanterns"),
            ([p[1] for p in panes if p[0] is ob], "windows")]
    sets = [(fs, kind) for parts, kind in sets for fs in (parts if kind == "light" else [np.concatenate(parts)] if parts else [])]
    if sets:
        lit += zip(S.split_faces(ob, [fs for fs, kind in sets], f"{ob.name}_lit"), [kind for fs, kind in sets])
thick = sum(S.thicken_sheets(ob, S.min_thickness(), .25) for ob in obs + [o for o, kind in lit])
print("THICKENED", thick, "sheets")
sc["sky"] = [.36, .45, .63]
sc["exposure"] = 1.0
S.sun("sun", (.55, .7, .45), (13.0, 11.5, 9.5))

# ---- night: the lit parts' glowing copies (the middle lanterns tagged sphere lights), a dark sky, a faint moon
night = S.variant_scene("night")
for ob in obs:
    night.collection.objects.link(ob)
paper = (1.0, .38, .14)
glow = {"lanterns": S.material("lantern_glow", (.6, .12, .05), emission=paper, strength=1.0),
        "light": S.material("lantern_light", (.6, .12, .05), emission=paper, strength=1.0),
        "windows": S.material("window_glow", (.3, .25, .2), emission=(1.0, .72, .42), strength=.45)}
for ob, kind in lit:
    o = S.with_material(ob, ob.name + "_night", glow[kind])
    if kind == "light":
        o["light"] = "sphere"
    night.collection.objects.link(o)
night["sky"] = [.003, .005, .012]
night["exposure"] = 4.0
moon = S.sun("moon", (-.35, .75, -.55), (.04, .05, .08))
sc.collection.objects.unlink(moon)
night.collection.objects.link(moon)

# ---- cameras, in both scenes (y-up metres)
FAR = 100.0
LANE = ((0.2, 1.6, 6.0), (0.2, 1.4, -3.0))
BRIDGE = ((-3.0, 1.9, -2.1), (3.0, 0.6, -1.6))
OVER = ((10.5, 12.5, 11.5), (0.0, 2.0, 0.0))
ROOM = ((0.0, 3.5, 0.0), (5.3, 3.6, 7.2))
S.camera("lane", *LANE, vfov_deg=60, far=FAR, room=ROOM)
S.camera("bridge", *BRIDGE, vfov_deg=60, far=FAR, room=ROOM)
S.camera("overview", *OVER, vfov_deg=50, far=FAR, room=ROOM)

# fly-through: overview -> lane -> bridge over 10 s (smoothstep per leg), keyed every 0.1 s
fly = S.camera("fly", *OVER, vfov_deg=55, far=FAR, room=ROOM)
fly.rotation_mode = "QUATERNION"
LEGS = [OVER, LANE, BRIDGE]
n_frames = 10 * S.FPS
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

print("STREET", sum(len(o.data.polygons) for o in obs), "faces in the houses,", len(lit), "lit parts")
S.export(os.path.abspath(out))
