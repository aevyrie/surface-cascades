"""The world of a glTF scene in Blender from the scene's extras (src/scenes/gltf_scene.rs), for the Cycles tools:
{"sky": [r, g, b]}, a uniform radiance (black without it), or that times a sky map (src/sky.rs):
{"environment": {"map": path, "turn": degrees, "background": [r, g, b]}}, with the background seen by the camera alone.
`check` compares it with the viewer's sky; cycles_ref.py runs it before it renders a scene with a map.
"""
import json, math, os
import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANGE, K = 16, 256      # tools/sky_map.py


def map_image(path, turn, scale):
    """the map's light times scale, turned: a float image as Blender's Environment Texture reads it: its middle column looks
    along +x, where the map's first does, and u grows toward glTF's +z in both"""
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    px = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    px[..., :3] = (np.power(K, px[..., :3]) - 1) / (K - 1) * RANGE * np.array(scale)
    s = (turn / 360 + 0.5) * w
    n, f = math.floor(s), s - math.floor(s)
    px = np.roll(px, n, 1) * (1 - f) + np.roll(px, n + 1, 1) * f
    out = bpy.data.images.new("sky map", w, h, float_buffer=True, is_data=True)
    out.pixels.foreach_set(px.astype(np.float32).ravel())
    out.pack()
    return out


def world(extras):
    sky = [float(x) for x in extras.get("sky", (0, 0, 0))]
    env = extras.get("environment", {})
    wo = bpy.data.worlds.new("sky")
    wo.use_nodes = True
    t = wo.node_tree
    bg = t.nodes["Background"]
    bg.inputs["Color"].default_value = (*sky, 1)
    bg.inputs["Strength"].default_value = 1.0 if max(sky) > 0 else 0.0
    if env.get("map"):
        tex = t.nodes.new("ShaderNodeTexEnvironment")
        tex.image = map_image(os.path.join(ROOT, env["map"]), float(env.get("turn", 0)), sky)
        t.links.new(tex.outputs["Color"], bg.inputs["Color"])
        if env.get("background"):
            seen = t.nodes.new("ShaderNodeBackground")
            seen.inputs["Color"].default_value = (*env["background"], 1)
            mix, path = t.nodes.new("ShaderNodeMixShader"), t.nodes.new("ShaderNodeLightPath")
            t.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
            t.links.new(bg.outputs[0], mix.inputs[1])
            t.links.new(seen.outputs[0], mix.inputs[2])
            t.links.new(mix.outputs[0], t.nodes["World Output"].inputs["Surface"])
    print("SKY", sky, env)
    return wo


def radiance(extras, dirs):
    """the viewer's sky (src/sky.rs `Cube::new`, common.wgsl `sky_light`) in the glTF directions dirs (n x 3), by a
    reading of the picture that shares nothing with map_image"""
    env, d = extras["environment"], np.asarray(dirs, float)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    im = bpy.data.images.load(os.path.join(ROOT, env["map"]))
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    px = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    px = px.reshape(h, w, 4)[::-1, :, :3]     # straight up in the first row
    u = np.degrees(np.arctan2(d[:, 2], d[:, 0])) - float(env.get("turn", 0))   # azimuth from +x toward +z
    x = np.floor(u / 360 % 1 * w).astype(int) % w
    y = np.floor(np.arccos(np.clip(d[:, 1], -1, 1)) / math.pi * h).astype(int).clip(0, h - 1)
    return (np.power(K, px[y, x]) - 1) / (K - 1) * RANGE * np.array(extras["sky"])


PATCH = 6.0     # degrees across a patch of sky that `check` compares


def check(extras):
    """Stops unless Cycles sees the scene's sky map where the viewer shows it: the mean light of patches of the bare sky in
    26 directions (the axes and the diagonals between them), as Cycles renders this module's world and as `radiance` has it.
    The same patches turned by a half or a quarter, mirrored or upside down have to differ more, or the map could not tell.
    sky_directions.json ties `radiance` to the viewer: sky.rs's test holds the viewer's cube to the same values."""
    if not extras.get("environment", {}).get("map"):
        return
    for t in json.load(open(os.path.join(ROOT, "tools", "sky_directions.json"))):
        got = radiance(t, t["dirs"])
        assert np.allclose(got, t["light"], rtol=0.03, atol=0.003), f"sky_world.radiance is not the viewer's sky: {t['environment']}"
    n = 8
    a = np.tan(np.radians(PATCH / 2)) * ((np.arange(n) + 0.5) / n * 2 - 1)
    dirs = [np.array((x, y, z), float) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z]
    # the scene around the camera: glTF (x, y, z) is Blender's (x, -z, y)
    sc = bpy.data.scenes.new("sky check")
    bare = {k: v for k, v in extras.items() if k != "environment"}
    bare["environment"] = {k: v for k, v in extras["environment"].items() if k != "background"}
    sc.world = world(bare)
    cam = bpy.data.objects.new("sky check", bpy.data.cameras.new("sky check"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.angle = math.radians(PATCH)
    sc.render.engine, sc.cycles.device, sc.cycles.samples = "CYCLES", "CPU", 16
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = n
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    # (a few CPU pixels: no turn of the GPU queue, whose handlers time the scene's renders)
    held = [(h, list(h)) for h in (bpy.app.handlers.render_pre, bpy.app.handlers.render_post, bpy.app.handlers.render_cancel)]
    for h, _ in held:
        h.clear()
    seen, want = [], {k: [] for k in ("as the viewer", "half a turn off", "a quarter off", "a quarter off the other way", "mirrored", "upside down")}
    try:
        for k, d in enumerate(dirs):
            d = d / np.linalg.norm(d)
            m = Vector((d[0], -d[2], d[1])).to_track_quat("-Z", "Y").to_matrix()
            cam.rotation_mode, cam.rotation_quaternion = "QUATERNION", m.to_quaternion()
            path = os.path.join(bpy.app.tempdir, f"sky-{k}.exr")
            sc.render.filepath = path
            bpy.ops.render.render(write_still=True, scene=sc.name)
            im = bpy.data.images.load(path)
            im.colorspace_settings.name = "Non-Color"
            seen.append(np.array(im.pixels[:]).reshape(-1, 4)[:, :3].mean(0))
            bpy.data.images.remove(im)
            r, u, f = (np.array((v.x, v.z, -v.y)) for v in (m.col[0], m.col[1], -m.col[2]))
            p = (f + a[None, :, None] * r + a[:, None, None] * u).reshape(-1, 3)
            x, y, z = p.T
            for name, q in zip(want, ((x, y, z), (-x, y, -z), (-z, y, x), (z, y, -x), (x, y, -z), (x, -y, z))):
                want[name].append(radiance(extras, np.stack(q, 1)).mean(0))
    finally:
        for h, fs in held:
            h.extend(fs)
        bpy.data.scenes.remove(sc)
        bpy.data.objects.remove(cam)
    seen = np.array(seen)
    off = {k: float(np.abs(seen - np.array(v)).sum() / np.array(v).sum()) for k, v in want.items()}
    print("SKY CHECK", extras["environment"]["map"], "turn", extras["environment"].get("turn", 0), "mean difference, Cycles from the viewer's map:", ", ".join(f"{k} {100 * v:.1f} %" for k, v in off.items()), flush=True)
    here = off.pop("as the viewer")
    assert here < 0.03 and min(off.values()) > 3 * here, "Cycles does not show the sky where the viewer does"
