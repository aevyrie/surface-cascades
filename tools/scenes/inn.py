"""Inn: "Fantasy Game Inn" by sirsaugsage (https://sketchfab.com/3d-models/fantasy-game-inn-192bf30a7e28425ab385aef19769d4b0,
CC-BY 4.0; the files are assets/third_party/fantasy-inn/), a roofless cut-away tavern: a taproom of tables, barrels and
a bar along two walls, a stair up to a gallery, and an iron stove.

Two glTF scenes in one glb, sharing the inn's mesh and texture (scene_lib docs, Variants):
- day (the default; surface-rc scene inn): an afternoon sun over the back walls into the open room, a clear sky.
- night (inn.glb#night; surface-rc scene inn-night): a dark sky and a faint moon; the room is lit by its practicals:
  five candles and a lantern (sphere lights) and the stove's fire grate (an emissive surface), so their warm light
  bounces round the room.

The model is rebuilt for surface-rc:
- Real-world size: UNIT m per model unit (21 cm stair risers, 68 cm tables, 2.8 m walls), the taproom floor at y = 0
  centred on the origin; the inn is about 8.2 x 4.2 x 11.9 m.
- The single material is unlit with painted-in shading (KHR_materials_unlit): it becomes a lit Lambert surface of its
  base-colour texture (scene_lib.plain_materials). The emissive texture marks the practicals (candle flames, the
  lantern's panes, the stove's grate): their faces become objects of their own, which glow by day; the rest of the
  mesh has no emission and is in both scenes.
- Single-surface walls and other sheets get the minimum thickness (scene_lib.thicken_sheets).
- At night each candle's flame card is replaced by a small sphere light at the flame and the lantern's panes by a
  sphere light inside its frame; the grate (a curved strip, not a rectangle) is a copy that glows brighter and
  lights the room through the cascades.

Cameras: hall (the taproom from the open side at eye height), stove (the stove and the bar), overview (the whole inn
from above the open corner), and fly (animated: a 10 s flight from the overview down into the hall to the stove, for
the perf bench), in both scenes.

  blender -b --factory-startup --python tools/scenes/inn.py -- assets/scenes/inn.glb
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bmesh, bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
import scene_lib as S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets", "third_party", "fantasy-inn", "scene.gltf")
EMISSIVE = os.path.join(ROOT, "assets", "third_party", "fantasy-inn", "textures", "bakeInn_emissive.png")
UNIT = 0.75                                 # m per model unit
CENTRE = Vector((33.43, -2.14, 4.9))        # imported (Blender z-up) frame: the footprint's centre (x, y), the floor (z)
G = Matrix.Scale(UNIT, 4) @ Matrix.Translation(-CENTRE)

out = sys.argv[sys.argv.index("--") + 1]
sc = S.reset()
sc.name = "day"
bpy.ops.import_scene.gltf(filepath=SRC)
coll = sc.collection

# ---- one static mesh in metres with plain materials
src = [o for o in bpy.data.objects if o.type == "MESH"]
assert len(src) == 1, src
me = src[0].data.copy()
me.transform(G @ src[0].matrix_world)
names = [m.name for m in me.materials]
mats = S.plain_materials(SRC)
for i, n in enumerate(names):
    me.materials[i] = mats[n]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
inn = bpy.data.objects.new("inn", me)
coll.objects.link(inn)

# ---- practicals: faces whose emissive texel (at the face's UV centroid) is lit, in groups of connected parts
# that touch (a flame card and its red base)
texel = S.face_texels(me, bpy.data.images.load(EMISSIVE))
lit = texel.max(1) > .4                      # the wicks' dull red stays unlit
part = S.mesh_parts(me, 1e-4)
area = np.array([f.area for f in me.polygons])


def bounds(fs):
    vs = np.array([me.vertices[v].co[:] for f in fs for v in me.polygons[f].vertices])
    return vs.min(0), vs.max(0)


parts = [np.nonzero(lit & (part == p))[0] for p in np.unique(part[lit])]
i = 0
while i < len(parts):
    la, ha = bounds(parts[i])
    j = next((j for j in range(i + 1, len(parts)) if (np.maximum(la, bounds(parts[j])[0]) - np.minimum(ha, bounds(parts[j])[1])).max() < .02), None)
    if j is None:
        i += 1
    else:
        parts[i] = np.concatenate([parts[i], parts.pop(j)])
groups = []                                  # (kind, faces, emissive colour, centre (z-up), extent)
for fs in parts:
    lo, hi = bounds(fs)
    col = (texel[fs] * area[fs, None]).sum(0) / area[fs].sum()
    size = (hi - lo).max()
    kind = "flame" if size < .2 else "lantern" if size < .5 else "grate"
    groups.append((kind, fs, col, (lo + hi) / 2, hi - lo))
    print("PRACTICAL", kind, len(fs), "faces, colour", col.round(2), "centre (z-up)", ((lo + hi) / 2).round(2), "extent", (hi - lo).round(3))
assert sorted(g[0] for g in groups) == ["flame"] * 5 + ["grate", "lantern"], [g[0] for g in groups]

# ---- the practicals' materials, one per kind, in the texture's glow colour; by day they glow and light little
GLOW = {"flame": 30.0, "lantern": 8.0, "grate": 10.0}
glow = {}
for kind, fs, col, c, ext in groups:
    if kind not in glow:
        glow[kind] = len(me.materials)
        me.materials.append(S.material(f"{kind}_glow", tuple(col), emission=tuple(col / col.max()), strength=GLOW[kind]))
    for f in fs:
        me.polygons[f].material_index = glow[kind]


def yup(p):
    """Blender z-up point -> y-up"""
    return (p[0], p[2], -p[1])


# ---- the practicals become objects of their own (day: glowing as they are), the rest gets the minimum thickness
practicals = S.split_faces(inn, [fs for kind, fs, col, c, ext in groups], "practical")
print("THICKENED", S.thicken_sheets(inn, S.min_thickness(), .25), "sheets")
sc["sky"] = [.36, .45, .63]
sc["exposure"] = .9
S.sun("sun", (.55, .62, -.56), (13.0, 11.5, 9.5))  # over the back walls: they shade part of the room

# ---- night: the candles: a sphere light in place of each flame card; the lantern: a sphere light inside it in place
# of its glowing panes; the stove's grate: a copy that glows brighter (a curved strip, no rectangle), lighting the
# room through the cascades. A dark sky and a faint moon.
night = S.variant_scene("night")
night.collection.objects.link(inn)


def to_night(ob):
    for c in ob.users_collection:
        c.objects.unlink(ob)
    night.collection.objects.link(ob)
    return ob


candle = S.material("candle", (1, 1, 1), emission=(1.0, .62, .25), strength=120.0)
lantern = S.material("lantern", (1, 1, 1), emission=(1.0, .78, .42), strength=40.0)
fire = S.material("fire", (.1, .05, .02), emission=(1.0, .45, .12), strength=30.0)
for i, ((kind, fs, col, c, ext), ob) in enumerate(zip(groups, practicals)):
    if kind == "flame":
        to_night(S.sphere(f"candle{i}", yup(c), .02, candle, subdiv=3, extras={"light": "sphere"}))
    elif kind == "lantern":
        to_night(S.sphere("lantern", yup(c), .055, lantern, subdiv=3, extras={"light": "sphere"}))
    else:
        night.collection.objects.link(S.with_material(ob, "fire", fire))
night["sky"] = [.004, .006, .012]
night["exposure"] = 3.0
to_night(S.sun("moon", (.45, .6, .66), (.05, .06, .09)))

# ---- cameras, in both scenes (y-up metres: the walls are at x = 3.6 and z = -5.1; the room opens toward -x and +z)
FAR = 100.0
HALL = ((-3.0, 1.6, 4.5), (1.5, 1.0, -2.5))
STOVE = ((1.0, 1.5, -1.5), (1.0, 0.7, -4.3))
OVER = ((-6.5, 7.0, 7.5), (0.6, 0.0, -0.8))
ROOM = ((0.0, 1.5, 0.0), (4.2, 1.6, 6.0))
S.camera("hall", *HALL, vfov_deg=60, far=FAR, room=ROOM)
S.camera("stove", *STOVE, vfov_deg=60, far=FAR, room=ROOM)
S.camera("overview", *OVER, vfov_deg=50, far=FAR, room=ROOM)

# fly-through: overview -> hall -> stove over 10 s (smoothstep per leg), keyed every 0.1 s
fly = S.camera("fly", *OVER, vfov_deg=55, far=FAR, room=ROOM)
fly.rotation_mode = "QUATERNION"
LEGS = [OVER, HALL, STOVE]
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

print("INN", len(inn.data.polygons), "faces;", len(practicals), "practicals")
S.export(os.path.abspath(out))
