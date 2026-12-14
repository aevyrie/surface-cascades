"""Cycles reference of a scene .glb: one linear EXR per camera.

  blender -b --factory-startup --python tools/cycles_ref.py -- <scene.glb> <out_dir> [--time-ms T] [--spp N]
      [--res WxH] [--cameras a,b] [--seeds S,T,...] [--cpu]

Writes <out_dir>/<camera>.exr and <camera>.f32 (the same pixels as rgba f32, rows top-first, a = spp: the layout
surface-rc's REF_FILE / REF_CACHE read): scene-linear radiance (Rec.709 primaries, Standard view transform, no look, no
exposure), box-filtered pixels (sample positions uniform over each pixel, like surface-rc's reference: a box pixel filter of
width 1, the image TAA converges to), no denoising, no clamping, no adaptive sampling, bounce limits far above where paths end (Cycles ends them by
Russian roulette). The scene is imported from the .glb only, so what Cycles renders is exactly the file surface-rc
loads. Animation is evaluated at --time-ms (default 1000, the gate's frozen time).
--seeds: one render of --spp samples per seed, in this one session (the scene is loaded and its BVH built once), each
written to <out_dir>/<seed>/; independent images, so the caller can average them and estimate their noise.
--direct: direct light only, the counterpart of surface-rc's --vskip indirect: no bounce after the first vertex
(max bounces 0: emission seen by the camera, plus light sampled from emitters with MIS), and only the tagged direct
lights ({"light": ...} in the node's extras) light anything; other emitters are seen but cast no light.
"""
import os, sys, time
import bpy
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT = os.path.abspath(a[0]), os.path.abspath(a[1])
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
TIME_MS = float(opt("--time-ms", "1000"))
SPP = int(opt("--spp", "4096"))
W, H = (int(x) for x in opt("--res", "640x400").split("x"))
CAMS = opt("--cameras", "")
SEEDS = [int(x) for x in opt("--seeds", "").split(",") if x]
DIRECT = "--direct" in a

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 100
bpy.ops.import_scene.gltf(filepath=GLB, import_shading="NORMALS", export_import_convert_lighting_mode="RAW")
# every glTF animation plays at once (as surface-rc / Bevy play them); the importer makes one action per animation but
# assigns only the first, so each action goes to the objects its slots name
for act in bpy.data.actions:
    for slot in act.slots:
        ob = bpy.data.objects.get(slot.identifier[2:]) if slot.identifier.startswith("OB") else None
        if ob is not None and (ob.animation_data is None or ob.animation_data.action is None):
            ad = ob.animation_data_create()
            ad.action = act
            ad.action_slot = slot
# sun size: glTF has none; the light node's extras {"sun_angle": radians} (tools/scenes/scene_lib.py sun)
for o in sc.objects:
    if o.type == "LIGHT" and o.data.type == "SUN":
        o.data.angle = float(o.get("sun_angle", 0.00925))
f = TIME_MS / 1000.0 * sc.render.fps / sc.render.fps_base
sc.frame_set(int(f), subframe=f - int(f))

# environment: the glTF scene's extras {"sky": [r, g, b]} (uniform radiance; the importer keeps them as the Blender
# scene's custom properties), black without it
sky = [float(x) for x in sc.get("sky", (0, 0, 0))]
world = bpy.data.worlds.new("sky")
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (*sky, 1)
bg.inputs["Strength"].default_value = 1.0 if max(sky) > 0 else 0.0
sc.world = world
print("SKY", sky)

sc.render.engine = "CYCLES"
cy = sc.cycles
if "--cpu" not in a:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    cy.device = "GPU"
cy.samples = SPP
sc.render.use_persistent_data = True  # keep the BVH and kernels between the seeds' renders
cy.use_adaptive_sampling = False
cy.use_denoising = False
cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = 0 if DIRECT else 1024
if DIRECT:
    for o in sc.objects:
        if o.type != "MESH" or "light" in o.keys():
            continue
        for m in o.data.materials:
            p = m and m.node_tree and m.node_tree.nodes.get("Principled BSDF")
            if p and p.inputs["Emission Strength"].default_value > 0 and max(p.inputs["Emission Color"].default_value[:3]) > 0:
                o.visible_diffuse = o.visible_glossy = o.visible_transmission = False
                m.cycles.emission_sampling = "NONE"
cy.transparent_max_bounces = 64
cy.volume_bounces = 0
cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
cy.blur_glossy = 0.0
cy.caustics_reflective = cy.caustics_refractive = True
sc.cycles.pixel_filter_type = "BOX"
sc.render.filter_size = 1.0
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.render.film_transparent = False
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.view_settings.exposure, sc.view_settings.gamma = 0.0, 1.0
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.exr_codec = "ZIP"

cams = [o for o in sc.objects if o.type == "CAMERA" and (not CAMS or o.name in CAMS.split(","))]
for seed, out in [(s, os.path.join(OUT, str(s))) for s in SEEDS] or [(0, OUT)]:
  cy.seed = seed
  os.makedirs(out, exist_ok=True)
  for c in cams:
    sc.camera = c
    sc.render.filepath = os.path.join(out, c.name + ".exr")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(sc.render.filepath, check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    px = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1].copy()
    px[..., 3] = SPP
    px.tofile(os.path.join(out, c.name + ".f32"))
    print(f"CYCLES {c.name} {SPP} spp {time.time() - t:.1f} s -> {sc.render.filepath}")
