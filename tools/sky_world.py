"""The world of a glTF scene in Blender from the scene's extras (src/scenes/gltf_scene.rs), for the Cycles tools:
{"sky": [r, g, b]}, a uniform radiance (black without it), or that times a sky map (src/sky.rs):
{"environment": {"map": path, "turn": degrees, "background": [r, g, b]}}, with the background seen by the camera alone.
"""
import math, os
import bpy
import numpy as np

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
