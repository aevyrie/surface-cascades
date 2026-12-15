"""A glTF scene spec loaded into Blender the way surface-rc loads it (tools/cycles_ref.py, tools/cycles_denoise.py).

A spec is `<file>.glb` or `<file>.glb#<name>` (src/scenes/mod.rs split_spec): the file's default glTF scene, or its
glTF scene of that name. A file can hold variants of a scene (day and night) as glTF scenes sharing meshes and images.
"""
import json, re, struct
import bpy


def _scenes(path):
    """the glb's glTF scenes (JSON) and the index of its default one"""
    with open(path, "rb") as f:
        magic, _, _ = struct.unpack("<4sII", f.read(12))
        n, kind = struct.unpack("<I4s", f.read(8))
        assert magic == b"glTF" and kind == b"JSON", path
        g = json.loads(f.read(n))
    return g.get("scenes", []), g.get("scene", 0)


def load(spec, time_ms, fps=100):
    """Empties Blender, imports the spec's glTF scene with every animation at time_ms, and returns the Blender scene and
    the glTF scene's extras. The importer brings in the nodes of every glTF scene in the file, one collection each
    (all but the default one left out of the view layer): the other scenes' objects are deleted, the remaining ones
    move to the Blender scene's own collection and take back their glTF node names (the importer adds .001 to a name
    that two scenes share)."""
    path, _, name = spec.partition("#")
    scenes, default = _scenes(path)
    pick = next(i for i, s in enumerate(scenes) if s.get("name") == name) if name else default
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = fps
    bpy.ops.import_scene.gltf(filepath=path, import_shading="NORMALS", export_import_convert_lighting_mode="RAW",
                              import_scene_as_collection=True)
    # every glTF animation plays at once (as surface-rc / Bevy play them); the importer makes one action per animation
    # but assigns only the first, so each action goes to the objects its slots name
    for act in bpy.data.actions:
        for slot in act.slots:
            ob = bpy.data.objects.get(slot.identifier[2:]) if slot.identifier.startswith("OB") else None
            if ob is not None and (ob.animation_data is None or ob.animation_data.action is None):
                ad = ob.animation_data_create()
                ad.action = act
                ad.action_slot = slot
    if len(scenes) > 1:
        keep = bpy.data.collections[scenes[pick].get("name") or "Scene %d" % pick]
        mine = set(keep.all_objects)
        for o in [o for o in bpy.data.objects if o not in mine]:
            bpy.data.objects.remove(o)
        for c in [c for c in bpy.data.collections]:
            bpy.data.collections.remove(c)
        for o in mine:
            sc.collection.objects.link(o)
            base = re.sub(r"\.\d{3}$", "", o.name)
            if base != o.name and base not in bpy.data.objects:
                o.name = base
    f = time_ms / 1000.0 * sc.render.fps / sc.render.fps_base
    sc.frame_set(int(f), subframe=f - int(f))
    return sc, scenes[pick].get("extras", {}) if scenes else {}
