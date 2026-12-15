"""Denoise a finished Cycles reference for display (OIDN through Blender's compositor).

  blender -b --factory-startup --python tools/cycles_denoise.py -- <scene.glb[#name]> <in.f32> <out.f32> --camera C
      [--time-ms T] [--res WxH]

IN is a reference from tools/cycles_ref.py (rgba f32, rows top-first, a = spp) of camera C. A short Cycles render of the
same scene and camera gives the denoiser's albedo and normal guides (they converge in far fewer samples than radiance),
and the compositor's Denoise node filters IN with them. OUT has IN's layout, alpha kept. Display only: measurements
use the raw reference.
"""
import os, sys
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_import

a = sys.argv[sys.argv.index("--") + 1:]
GLB, IN, OUT = (os.path.abspath(x) for x in a[:3])
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
CAM = opt("--camera", "")
TIME_MS = float(opt("--time-ms", "1000"))
W, H = (int(x) for x in opt("--res", "640x400").split("x"))

# the scene as tools/cycles_ref.py loads it: the .glb, every animation at TIME_MS, the sky
sc, extras = glb_import.load(GLB, TIME_MS)
sky = [float(x) for x in extras.get("sky", (0, 0, 0))]
world = bpy.data.worlds.new("sky")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (*sky, 1)
sc.world = world

sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = True
cy = sc.cycles
cy.device = "GPU"
cy.samples = 64
cy.use_denoising = False
sc.view_layers[0].cycles.denoising_store_passes = True
sc.cycles.pixel_filter_type = "BOX"
sc.render.filter_size = 1.0
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.camera = bpy.data.objects[CAM]

src = np.fromfile(IN, dtype=np.float32).reshape(H, W, 4)
img = bpy.data.images.new("ref", W, H, alpha=True, float_buffer=True)
img.colorspace_settings.name = "Non-Color"
img.pixels[:] = src[::-1].ravel()
ng = bpy.data.node_groups.new("denoise", "CompositorNodeTree")
ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
rl, im, dn, go = (ng.nodes.new(t) for t in ["CompositorNodeRLayers", "CompositorNodeImage", "CompositorNodeDenoise", "NodeGroupOutput"])
im.image = img
ng.links.new(im.outputs["Image"], dn.inputs["Image"])
ng.links.new(rl.outputs["Denoising Albedo"], dn.inputs["Albedo"])
ng.links.new(rl.outputs["Denoising Normal"], dn.inputs["Normal"])
ng.links.new(dn.outputs["Image"], go.inputs[0])
sc.compositing_node_group = ng
sc.render.use_compositing = True

sc.render.filepath = OUT + ".exr"
bpy.ops.render.render(write_still=True)
res = bpy.data.images.load(sc.render.filepath, check_existing=False)
res.colorspace_settings.name = "Non-Color"
px = np.array(res.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1].copy()
px[..., 3] = src[..., 3]
px.tofile(OUT)
os.remove(sc.render.filepath)
print("DENOISED", OUT, "mean", float(px[..., :3].mean()), "in", float(src[..., :3].mean()))
