"""Helpers for the test-scene build scripts (run inside Blender: tools/scenes/<scene>.py).

Every scene is authored here and exported as one .glb (assets/scenes/<scene>.glb): geometry, Principled materials,
lights, cameras and keyed animation. The glb is the scene's definition: Cycles renders it (tools/cycles_ref.py) and
surface-rc loads it.

Conventions:
- Coordinates are given y-up (glTF / surface-rc: x right, y up, z toward the viewer) and placed in Blender's z-up
  frame with (x, y, z) -> (x, -z, y); the glTF exporter maps them back.
- Rectangle and sphere lights are emissive geometry (glTF has no area or sphere lights): an emissive material
  (emission colour x strength = radiance, exported as emissiveFactor x KHR_materials_emissive_strength) on a planar
  rectangle or a sphere, tagged in the node's extras as {"light": "rect"} / {"light": "sphere"} so the renderer
  samples it directly. Cycles samples emissive geometry as lights too. The sun is a glTF directional light whose
  intensity is irradiance (W/m^2, exported with lighting mode RAW).
- Diffuse materials have no specular layer (Specular IOR Level 0, exported as KHR_materials_specular): Lambert.
- Environment: the scene's custom property "sky" = [r, g, b] (exported as the glTF scene's extras) is a uniform sky
  radiance; without it the sky is black. cycles_ref.py makes it the world colour.
- Thickness: every occluder between a light and a receiver must be at least two SDF voxels and one level-0 probe
  spacing thick. surface-rc bakes a glb scene at a voxel of 0.64 level-0 probe spacings, and its level-0
  probe spacing is 0.0625 m, or the scene's custom property "probe_spacing" (exported as the glTF scene's extras;
  a per-scene renderer parameter, set only by the scenes that need a coarser spacing):
  min_thickness(spacing) gives the limit, 1.28 spacings. Thinner walls, shelves or panels leak light.
- Probe volumes: probe_volume() boxes (empties tagged {"probe_volume": true}, drawn by nothing) bound where probes
  go: surface-rc places probes only on surfaces inside their union, so the outside of a closed shell, which no
  camera sees, gets none. Empty space that reaches no volume (outside a closed shell) is baked solid, so rays
  that start there stop at once; space connected to a volume (through a window or an open side) stays empty. The
  geometry outside still occludes and reflects. Without a volume every surface gets probes.
- Rooms: a camera's custom property "room" (camera(..., room=(center, half)), exported as the camera node's extras
  {"room": [min x, y, z, max x, y, z]}, y-up world coordinates) is the box of what the camera views, a room or a bay:
  surface-rc's orbit camera at that preset turns about the box's centre and zooms out to its extent. Without it the
  orbit turns about the scene's centre (scenes of one room need none).
- Other scene extras: "exposure" (the default tonemap exposure, 1.2 without it) and "bench" ([eye, target]
  keyframes, six numbers each, for the benchmark's camera path).
- Time: the scene runs at FPS frames per second; frame f is time f / FPS s (surface-rc's time_ms = 1000 f / FPS).
- Textures: material(..., tex=kind) gives a material a base-colour texture of a surface kind (TEX_KINDS: paint,
  plaster, concrete, wood, tile, fabric), generated here with numpy from a seeded periodic noise (it tiles, and the
  glb is the same every build): the base colour times a variation of mean 1, so the texture's mean is the base colour
  (what surface-rc's GI uses for the material, and its flat look with textures off). Variation stays within about
  +-20 %. Textured faces get box-projected UVs in world metres at export (one repeat per TEX_KINDS metres along the
  face's two other axes), so texel size is the same on every surface. The images ship inside the glb as JPEG.
"""
import math
import zlib
import numpy as np
import bpy
import bmesh
from mathutils import Matrix, Vector

FPS = 100


def min_thickness(probe_spacing=0.0625):
    """thinnest legal occluder (m) at this level-0 probe spacing: two voxels of 0.64 spacings (see the module docs)"""
    return 2.0 * .64 * probe_spacing


def B(p):
    """y-up -> Blender z-up"""
    return Vector((p[0], -p[2], p[1]))


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.render.resolution_x, sc.render.resolution_y = 1280, 800
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.world = w
    return sc


# texture kinds: metres per repeat of the image (box-projected UVs, see the module docs)
TEX_KINDS = {"paint": 1.0, "plaster": 2.0, "concrete": 2.0, "wood": 2.0, "tile": 1.0, "fabric": .5}
TEX_PX = 512


def _noise(rng, n, su, sv=None):
    """white noise on the n x n torus (it tiles) low-passed by a gaussian of su x sv pixels (u: columns, v: rows),
    scaled to unit standard deviation"""
    sv = su if sv is None else sv
    f = np.fft.fftfreq(n)
    fv, fu = np.meshgrid(f, f, indexing="ij")
    h = np.exp(-2 * np.pi ** 2 * ((fu * su) ** 2 + (fv * sv) ** 2))
    x = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * h))
    return x / x.std()


def _fbm(rng, n, s0, octaves=4):
    """sum of octaves of _noise from s0 pixels down, each half the amplitude; unit standard deviation"""
    w = [.5 ** i for i in range(octaves)]
    return sum(wi * _noise(rng, n, s0 * wi) for wi in w) / math.sqrt(sum(wi * wi for wi in w))


def _variation(kind, n, rng):
    """relative albedo variation (about mean 0) of a surface kind: n x n, rows along v"""
    u, v = np.arange(n)[None, :], np.arange(n)[:, None]
    if kind == "paint":  # faint roller blotches and stipple
        return .05 * _fbm(rng, n, 48) + .04 * _noise(rng, n, 1.5)
    if kind == "plaster":  # trowel clouds and grain
        return .09 * _fbm(rng, n, 64) + .04 * _noise(rng, n, 3) + .025 * _noise(rng, n, .8)
    if kind == "concrete":  # mottling, grain and a few dark pores
        pores = np.clip(_noise(rng, n, 1.2) - 2.3, 0, None)
        return .08 * _fbm(rng, n, 48) + .05 * _noise(rng, n, 4) + .03 * _noise(rng, n, .8) - .3 * pores
    if kind == "wood":  # planks along u (8 per repeat), one end joint per plank, grain along the plank
        pw = n // 8
        row = v // pw
        joint = rng.integers(0, n, 8)[row]
        seam = ((v % pw) < 1) | (((u - joint) % n) < 1)
        grain = .07 * _noise(rng, n, 48, 1.2) + .04 * _noise(rng, n, 12, .6) + .02 * _noise(rng, n, 1)
        return rng.normal(0, .08, 8)[row] + grain - .35 * seam
    if kind == "tile":  # square tiles (2 x 2 per repeat), each its own shade, with grout lines
        tw = n // 2
        tile = rng.normal(0, .05, 4)[(v // tw) * 2 + u // tw]
        grout = ((u % tw) < 3) | ((v % tw) < 3)
        return tile + .04 * _fbm(rng, n, 32) + .02 * _noise(rng, n, 1) - .3 * grout
    if kind == "fabric":  # plain weave of 4-pixel threads, slubs along the threads
        weave = np.where((u // 4 + v // 4) % 2 == 0, .04, -.04)
        return weave + .06 * _fbm(rng, n, 24) + .03 * _noise(rng, n, 1, 6)
    raise ValueError(f"unknown texture kind {kind}")


def texture_image(kind, base):
    """The base-colour image of a surface kind (TEX_KINDS) and linear base colour: base x (1 + variation), clipped to
    [0, 1] and rescaled so each channel's mean is the base colour; sRGB 8-bit. Seeded by the kind (deterministic);
    materials of the same kind and colour share one image."""
    key = f"{kind}_{base[0]:.3f}_{base[1]:.3f}_{base[2]:.3f}"
    if key in bpy.data.images:
        return bpy.data.images[key]
    n = TEX_PX
    rng = np.random.default_rng(zlib.crc32(kind.encode()))
    x = _variation(kind, n, rng)
    # wood: darker grain more saturated (red varies least, blue most)
    sat = (1.0, 1.1, 1.25) if kind == "wood" else (1.0, 1.0, 1.0)
    lin = np.stack([base[c] * (1 + sat[c] * x) for c in range(3)], -1)
    for _ in range(4):  # mean back to the base colour where clipping moved it
        lin = np.clip(lin, 0, 1)
        m = lin.reshape(-1, 3).mean(0)
        lin = lin * np.where(m > 0, np.array(base) / np.maximum(m, 1e-9), 1)
    lin = np.clip(lin, 0, 1)
    srgb = np.where(lin <= .0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - .055)
    px = np.ones((n, n, 4), np.float32)
    px[..., :3] = np.round(srgb * 255) / 255
    im = bpy.data.images.new(key, n, n, alpha=False)
    im.pixels.foreach_set(px[::-1].ravel())
    im.pack()
    return im


def material(name, base=(.8, .8, .8), rough=1.0, metal=0.0, emission=None, strength=1.0, tex=None):
    """Principled material. Dielectrics with rough >= 1 are pure Lambert (no specular layer). tex: a surface kind
    (TEX_KINDS) for a base-colour texture whose mean is base (see the module docs)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*base, 1)
    if tex is not None:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = texture_image(tex, base)
        m.node_tree.links.new(t.outputs["Color"], p.inputs["Base Color"])
        m["tex_scale"] = TEX_KINDS[tex]
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if metal == 0.0 and rough >= 1.0:
        p.inputs["Specular IOR Level"].default_value = 0.0
    if emission is not None:
        p.inputs["Emission Color"].default_value = (*emission, 1)
        p.inputs["Emission Strength"].default_value = strength
    return m


def _object(name, bm, mats, smooth=False, extras=None):
    me = bpy.data.meshes.new(name)
    for f in bm.faces:
        f.smooth = smooth
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    for k, v in (extras or {}).items():
        ob[k] = v
    return ob


def probe_volume(name, center, half):
    """A probe volume: the axis-aligned box (y-up center / half extents), an empty drawn as a cube."""
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = "CUBE"
    ob.empty_display_size = 1.0
    ob.location = B(center)
    ob.scale = (half[0], half[2], half[1])
    ob["probe_volume"] = True
    bpy.context.collection.objects.link(ob)
    return ob


def box(name, center, half, mat, rot_y=0.0, face_mats=None, extras=None):
    """Axis-aligned box (y-up center / half extents), rotated by rot_y about the y axis through its center.
    face_mats: {direction: material} for faces whose outward normal is that y-up axis ('+y', '-y', '+x', ...)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    mats = [mat]
    dirs = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
    for k, m in (face_mats or {}).items():
        mats.append(m)
        d = B(dirs[k])
        for f in bm.faces:
            if f.normal.dot(d) > 0.99:
                f.material_index = len(mats) - 1
    c, s = math.cos(rot_y), math.sin(rot_y)
    for v in bm.verts:
        l = (v.co.x * half[0], v.co.z * half[1], -v.co.y * half[2])  # Blender cube -> y-up local
        p = (c * l[0] + s * l[2] + center[0], l[1] + center[1], -s * l[0] + c * l[2] + center[2])
        v.co = B(p)
    bm.normal_update()
    return _object(name, bm, mats, extras=extras)


def sphere(name, center, r, mat, subdiv=5, extras=None):
    """Icosphere around the origin of its object, placed at center (so it can be animated by its location)."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    ob = _object(name, bm, [mat], smooth=True, extras=extras)
    ob.location = B(center)
    return ob


def look_at(eye, target):
    """Blender world matrix of a camera at eye looking at target (y-up points), level (no roll)."""
    fw = (B(target) - B(eye)).normalized()
    rt = fw.cross(Vector((0, 0, 1))).normalized()
    up = rt.cross(fw)
    return Matrix.Translation(B(eye)) @ Matrix((rt, up, -fw)).transposed().to_4x4()


def camera(name, eye, target, vfov_deg=70.0, far=200.0, room=None):
    """Perspective camera at eye looking at target (y-up), vertical field of view, 1280x800, far clip (m). room: the
    (center, half extents) box (y-up) of what it views (see the module docs)."""
    cam = bpy.data.cameras.new(name)
    cam.sensor_fit = "VERTICAL"
    cam.angle_y = math.radians(vfov_deg)
    cam.clip_start, cam.clip_end = 0.01, far
    ob = bpy.data.objects.new(name, cam)
    bpy.context.collection.objects.link(ob)
    ob.matrix_world = look_at(eye, target)
    if room is not None:
        c, h = room
        ob["room"] = [c[i] - h[i] for i in range(3)] + [c[i] + h[i] for i in range(3)]
    return ob


def orbit_camera(name, target, yaw, pitch, dist, vfov_deg=70.0, room=None):
    """surface-rc's orbit camera: eye = target + (cos p sin y, sin p, cos p cos y) dist"""
    d = (math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw))
    return camera(name, tuple(target[i] + d[i] * dist for i in range(3)), target, vfov_deg, room=room)


def sun(name, direction, irradiance, angle=math.radians(0.53)):
    """direction: toward the sun (y-up); irradiance: rgb W/m^2 on a surface facing it; angle: angular diameter (radians),
    the sun's 0.53 degrees by default. glTF has no sun size: it goes to the light node's extras {"sun_angle": radians},
    which surface-rc and tools/cycles_ref.py read."""
    s = max(irradiance)
    l = bpy.data.lights.new(name, "SUN")
    l.energy = s
    l.color = tuple(x / s for x in irradiance)
    l.angle = angle
    ob = bpy.data.objects.new(name, l)
    ob["sun_angle"] = angle
    bpy.context.collection.objects.link(ob)
    d = B(direction).normalized()
    ob.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    return ob


def key_path(ob, pos_of_time, t1_ms, step_frames=1):
    """Keys ob's location at every step_frames frame of [0, t1_ms]: pos_of_time(time_ms) -> y-up position."""
    sc = bpy.context.scene
    n = int(t1_ms * FPS / 1000.0)
    for f in range(0, n + 1, step_frames):
        ob.location = B(pos_of_time(1000.0 * f / FPS))
        ob.keyframe_insert("location", frame=f)
    sc.frame_start, sc.frame_end = 0, n
    for fc in ob.animation_data.action.fcurves if hasattr(ob.animation_data.action, "fcurves") else []:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"


def solid_grid(name, xs, ys, zs, solid, face_mat):
    """The boundary of a union of cells of the rectilinear grid xs x ys x zs (y-up cut coordinates, ascending), as one
    closed mesh: solid(centre) says whether a cell is solid, face_mat(centre of the empty cell or outside point, axis
    direction from solid to empty) gives each boundary face's material. For blocks with cavities (rooms carved
    out of a solid), with no overlapping or coincident interior faces."""
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    cut = (xs, ys, zs)
    def centre(i, j, k):
        c = []
        for a, n in zip((i, j, k), cut):
            c.append((n[a] + n[a + 1]) / 2 if 0 <= a < len(n) - 1 else (n[0] - 1 if a < 0 else n[-1] + 1))
        return tuple(c)
    def is_solid(i, j, k):
        return 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and solid(centre(i, j, k))
    bm = bmesh.new()
    verts = {}
    def v(i, j, k):
        if (i, j, k) not in verts:
            verts[(i, j, k)] = bm.verts.new(B((xs[i], ys[j], zs[k])))
        return verts[(i, j, k)]
    mats, slot = [], {}
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not is_solid(i, j, k):
                    continue
                for ax in range(3):
                    for s in (-1, 1):
                        n = [i, j, k]
                        n[ax] += s
                        if is_solid(*n):
                            continue
                        lo = [i, j, k]
                        if s > 0:
                            lo[ax] += 1
                        u, w = [a for a in range(3) if a != ax]
                        cs = []
                        for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                            c = list(lo)
                            c[u] += du
                            c[w] += dw
                            cs.append(v(*c))
                        f = bm.faces.new(cs)
                        d = [0, 0, 0]
                        d[ax] = s
                        f.normal_update()
                        if f.normal.dot(B(d)) < 0:
                            f.normal_flip()
                        m = face_mat(centre(*n), tuple(d))
                        if m.name not in slot:
                            slot[m.name] = len(mats)
                            mats.append(m)
                        f.material_index = slot[m.name]
    bm.normal_update()
    return _object(name, bm, mats)


def cylinder(name, a, b, r, mat, segments=32):
    """Closed vertical cylinder of radius r between heights a and b (y-up points on its axis)"""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=r, radius2=r, depth=b[1] - a[1])
    for vt in bm.verts:
        vt.co += B(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2))
    bm.normal_update()
    return _object(name, bm, [mat])


def rounded_box(name, center, half, r, mat, segments=4):
    """Box (y-up center / half extents) with every edge and corner rounded by radius r (the SDF sd_box(h - r) - r)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co = B(tuple(center[i] + (half[i] if (v.co.x, v.co.z, -v.co.y)[i] > 0 else -half[i]) for i in range(3)))
    bmesh.ops.bevel(bm, geom=bm.verts[:] + bm.edges[:], offset=r, segments=segments, profile=0.5, affect="EDGES",
                    clamp_overlap=False)
    bm.normal_update()
    return _object(name, bm, [mat])


def subtract(ob, cutters, op="DIFFERENCE"):
    """ob minus the union of the cutter objects (exact boolean; op "UNION": ob plus them), applied to ob's mesh; the
    cutters are removed"""
    coll = bpy.data.collections.new(ob.name + "_cutters")
    bpy.context.scene.collection.children.link(coll)
    for c in cutters:
        for u in c.users_collection:
            u.objects.unlink(c)
        coll.objects.link(c)
    m = ob.modifiers.new("carve", "BOOLEAN")
    m.operation, m.operand_type, m.solver = op, "COLLECTION", "EXACT"
    m.collection = coll
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.remove(m)
    ob.data = me
    for c in cutters:
        bpy.data.objects.remove(c)
    bpy.data.collections.remove(coll)
    return ob


def assign_faces(ob, face_mat):
    """Sets each face's material: face_mat(y-up face centre, y-up unit normal) -> material"""
    me = ob.data
    me.materials.clear()
    slot = {}
    for f in me.polygons:
        c, n = f.center, f.normal
        m = face_mat((c.x, c.z, -c.y), (n.x, n.z, -n.y))
        if m.name not in slot:
            slot[m.name] = len(me.materials)
            me.materials.append(m)
        f.material_index = slot[m.name]


def instance(src, pos, yaw=0.0, scale=1.0, name=None):
    """Another object using src's mesh (glTF: another node referencing the same mesh), at y-up pos, turned by yaw about
    the y axis (local +z then faces (sin yaw, 0, cos yaw)), uniformly scaled."""
    ob = src.copy()
    ob.name = name or src.name
    bpy.context.collection.objects.link(ob)
    ob.location = B(pos)
    ob.rotation_euler = (0, 0, yaw)
    ob.scale = (scale, scale, scale)
    return ob


def box_uvs():
    """UVs of every mesh with a textured material: each face's world position (y-up, metres) on the plane of its
    normal's dominant axis over its material's metres per repeat (normal along x: (z, y), along y: (x, z), along z:
    (x, y)); faces of untextured materials get 0. A mesh shared by several objects is mapped from the first."""
    done = set()
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.data.name in done:
            continue
        me = ob.data
        scale = [m.get("tex_scale") if m is not None else None for m in me.materials]
        if not any(scale):
            continue
        done.add(me.name)
        uv = me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")
        mw = ob.matrix_world
        nm = mw.to_3x3().inverted().transposed()
        for f in me.polygons:
            s = scale[f.material_index] if f.material_index < len(scale) else None
            nb = nm @ f.normal
            n = (abs(nb.x), abs(nb.z), abs(nb.y))  # y-up axes
            ax = n.index(max(n))
            for li in f.loop_indices:
                q = mw @ me.vertices[me.loops[li].vertex_index].co
                p = (q.x, q.z, -q.y)
                c = ((p[2], p[1]), (p[0], p[2]), (p[0], p[1]))[ax]
                uv.data[li].uv = (c[0] / s, c[1] / s) if s else (0.0, 0.0)


def export(path):
    box_uvs()
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", export_cameras=True, export_lights=True, export_extras=True,
        export_animations=True, export_force_sampling=True, export_import_convert_lighting_mode="RAW",
        export_apply=True, export_yup=True, export_image_format="JPEG", export_jpeg_quality=90)
    print("EXPORTED", path)
