"""Cycles reference of a scene .glb: one linear EXR per camera.

  blender -b --factory-startup --python tools/cycles_ref.py -- <scene.glb> <out_dir> [--time-ms T] [--spp N]
      [--res WxH] [--cameras a,b] [--seed S] [--cpu]

Writes <out_dir>/<camera>.exr: scene-linear radiance (Rec.709 primaries, Standard view transform, no look, no
exposure), point-sampled pixels (one sample position per pixel centre, like surface-rc's reference: a ~0-width pixel
filter), no denoising, no clamping, no adaptive sampling, bounce limits far above where paths end (Cycles ends them by
Russian roulette). The scene is imported from the .glb only, so what Cycles renders is exactly the file surface-rc
loads. Animation is evaluated at --time-ms (default 1000, the gate's frozen time).
"""
import os, sys, time
import bpy

a = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT = os.path.abspath(a[0]), os.path.abspath(a[1])
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
TIME_MS = float(opt("--time-ms", "1000"))
SPP = int(opt("--spp", "4096"))
W, H = (int(x) for x in opt("--res", "640x400").split("x"))
CAMS = opt("--cameras", "")
SEED = int(opt("--seed", "0"))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 100
bpy.ops.import_scene.gltf(filepath=GLB, import_shading="NORMALS", export_import_convert_lighting_mode="RAW")
f = TIME_MS / 1000.0 * sc.render.fps / sc.render.fps_base
sc.frame_set(int(f), subframe=f - int(f))

world = bpy.data.worlds.new("black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
sc.world = world

sc.render.engine = "CYCLES"
cy = sc.cycles
if "--cpu" not in a:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    cy.device = "GPU"
cy.samples, cy.seed = SPP, SEED
cy.use_adaptive_sampling = False
cy.use_denoising = False
cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = 1024
cy.transparent_max_bounces = 64
cy.volume_bounces = 0
cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
cy.blur_glossy = 0.0
cy.caustics_reflective = cy.caustics_refractive = True
sc.render.filter_size = 0.01
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.render.film_transparent = False
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.view_settings.exposure, sc.view_settings.gamma = 0.0, 1.0
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.exr_codec = "ZIP"

os.makedirs(OUT, exist_ok=True)
cams = [o for o in sc.objects if o.type == "CAMERA" and (not CAMS or o.name in CAMS.split(","))]
for c in cams:
    sc.camera = c
    sc.render.filepath = os.path.join(OUT, c.name + ".exr")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"CYCLES {c.name} {SPP} spp {time.time() - t:.1f} s -> {sc.render.filepath}")
