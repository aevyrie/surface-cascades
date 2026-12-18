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
- Textures: material(..., tex=Tex(...)) gives a material a base-colour texture: designed surface detail drawn with
  numpy from simple shapes (brick, tiles, plank and herringbone floors, wallpaper prints, panelling and baseboards,
  rugs, framed pictures), supersampled for crisp edges, deterministic (the glb is the same every build). Repeating
  textures are box-projected in world metres (wall patterns line up with the floor at y = 0); fitted ones (Tex(...,
  fit=True): pictures, rugs) span each face of their object. surface-rc's GI uses each texture's mean colour, as do
  its primary pixels with textures off. The images ship inside the glb as JPEG.
- Variants: a script may add Blender scenes (variant_scene) beside its first one, such as a scene by night. Each is a
  glTF scene of the same glb with its own nodes and extras, sharing the meshes, materials and images they have in
  common; surface-rc and tools/cycles_ref.py load the glTF scene <name> as `<file>.glb#<name>`, and the active scene
  is the glb's default.
"""
import math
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


# ---- base-colour textures (see the module docs)
TEX_PX = 512  # image size; surface-rc draws every base-colour image at a common size, 512 for a few dozen images
TEX_SS = 3    # supersampling per axis: crisp edges without aliasing


_MEAN = {}  # texture name -> mean linear colour


class Tex:
    """A base-colour texture: fn(x, y) -> linear rgb, evaluated on numpy arrays.
    Box-projected (fit False): x, y in metres within one repeat (su, sv), y up from the floor, so wall patterns
    such as a baseboard line up with y = 0. Fitted (fit True): x, y in [0, 1] across each face of the object, y up
    (a decal: a painting, a rug)."""

    def __init__(self, name, fn, repeat=(1.0, 1.0), fit=False):
        self.name, self.fn, self.repeat, self.fit = name, fn, repeat, fit

    def image(self):
        """the image (sRGB 8-bit, packed), made once per texture name"""
        if self.name in bpy.data.images:
            return bpy.data.images[self.name]
        n, ss = TEX_PX, TEX_SS
        su, sv = (1.0, 1.0) if self.fit else self.repeat
        k = (np.arange(n * ss) + .5) / (n * ss)
        x = (k * su)[None, :]
        y = ((1 - k) * sv)[:, None]  # row 0 is the image's top
        x, y = np.broadcast_arrays(x, y)
        lin = np.clip(self.fn(x, y), 0, 1).reshape(n, ss, n, ss, 3).mean((1, 3))
        srgb = np.where(lin <= .0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - .055)
        px = np.ones((n, n, 4), np.float32)
        px[..., :3] = np.round(srgb * 255) / 255
        im = bpy.data.images.new(self.name, n, n, alpha=False)
        im.pixels.foreach_set(px[::-1].ravel())
        im.pack()
        _MEAN[self.name] = tuple(lin.reshape(-1, 3).mean(0))
        return im


def _c(col):
    return np.asarray(col, dtype=float)


def _hash(*k):
    """deterministic value in [0, 1) per integer cell"""
    s = sum(np.asarray(v, dtype=float) * c for v, c in zip(k, (12.9898, 78.233, 37.719)))
    return np.mod(np.sin(s) * 43758.5453, 1.0)


def _pick(cols, h):
    """per-cell colour: cols[int(h * len)] (h in [0, 1)), as an (..., 3) array"""
    cols = np.asarray(cols, dtype=float)
    return cols[np.minimum((h * len(cols)).astype(int), len(cols) - 1)]


def _rect_line(x, y, x0, y0, x1, y1, w):
    """the outline (width w) of the rectangle [x0, x1] x [y0, y1]"""
    inside = (x > x0 - w / 2) & (x < x1 + w / 2) & (y > y0 - w / 2) & (y < y1 + w / 2)
    core = (x > x0 + w / 2) & (x < x1 - w / 2) & (y > y0 + w / 2) & (y < y1 - w / 2)
    return inside & ~core


def solid(col):
    return lambda x, y: np.broadcast_to(_c(col), x.shape + (3,)).copy()


def stripes(cols, widths):
    """vertical stripes of the given colours and widths (m), repeating"""
    edges = np.cumsum(widths)
    def f(x, y):
        i = np.searchsorted(edges, np.mod(x, edges[-1]), side="right")
        return np.asarray(cols, dtype=float)[np.minimum(i, len(cols) - 1)]
    return f


def diamonds(bg, fg, sx, sy, lw=.004):
    """a geometric print: a lattice of diamond outlines (cells sx x sy m) with a dot in each"""
    def f(x, y):
        u, v = np.mod(x / sx, 1) - .5, np.mod(y / sy, 1) - .5
        d = np.abs(u) * sx + np.abs(v) * sy  # metres-ish along the cell
        r = .5 * min(sx, sy)
        on = (np.abs(d - .8 * r) < lw / 2 * 1.5) | (np.hypot(u * sx, v * sy) < .12 * r)
        return np.where(on[..., None], _c(fg), _c(bg))
    return f


def wainscot(upper, panel, line, rail, base, h=.9, base_h=.12, pw=.5):
    """a wall: `upper` above the chair rail at h, painted panelling below (panels pw wide, their mouldings drawn in
    `line`), a baseboard of base_h"""
    def f(x, y):
        c = upper(x, y)
        lx = np.mod(x, pw)
        low = y < h
        c[low] = _c(panel)
        mould = _rect_line(lx, y, .06, base_h + .08, pw - .06, h - .08, .008) | _rect_line(lx, y, .075, base_h + .095, pw - .075, h - .095, .003)
        c[mould] = _c(line)
        c[(y >= h) & (y < h + .04)] = _c(rail)
        c[np.abs(y - (h + .04)) < .002] = _c(line)
        c[y < base_h] = _c(base)
        c[np.abs(y - base_h) < .0025] = _c(line)
        return c
    return f


def baseboard(upper, base, line, base_h=.15):
    """`upper` above a baseboard of base_h m, with a thin shadow line on its top edge"""
    def f(x, y):
        c = upper(x, y)
        c[y < base_h] = _c(base)
        c[np.abs(y - base_h) < .0025] = _c(line)
        return c
    return f


def panel_lines(col, line, pw, w=.002):
    """a plain painted wall with thin vertical panel seams every pw m"""
    def f(x, y):
        c = solid(col)(x, y)
        c[np.abs(np.mod(x + w, pw) - w) < w / 2 + 1e-9] = _c(line)
        return c
    return f


def bricks(cols, mortar, nx, ny, bl=.225, bh=.075, m=.01, jitter=.06):
    """running-bond brick: bricks bl x bh m (with their mortar joint m), colours picked per brick, nx bricks by ny
    courses per repeat (ny even)"""
    def f(x, y):
        row = np.floor(y / bh)
        xo = x + np.mod(row, 2) * bl / 2
        col = np.floor(xo / bl)
        lx, ly = xo - col * bl, y - row * bh
        col, row = np.mod(col, nx), np.mod(row, ny)
        c = _pick(cols, _hash(col, row)) * (1 + jitter * (2 * _hash(row, col, 7) - 1))[..., None]
        joint = (lx < m / 2) | (lx > bl - m / 2) | (ly < m / 2) | (ly > bh - m / 2)
        c[joint] = _c(mortar)
        return c
    return f, (nx * bl, ny * bh)


def tiles(cols, grout, size, n, g=.004, jitter=.04):
    """square tiles of `size` m in a checker of cols (two or more), each with a slight tone of its own, n per repeat"""
    def f(x, y):
        i, j = np.floor(x / size), np.floor(y / size)
        lx, ly = x - i * size, y - j * size
        i, j = np.mod(i, n), np.mod(j, n)
        k = np.mod(i + j, len(cols)).astype(int)
        c = np.asarray(cols, dtype=float)[k] * (1 + jitter * (2 * _hash(i, j) - 1))[..., None]
        c[(lx < g / 2) | (lx > size - g / 2) | (ly < g / 2) | (ly > size - g / 2)] = _c(grout)
        return c
    return f, (n * size, n * size)


def _grain(across, h):
    """fine grain lines along a board: across = position across the board in [0, 1]"""
    return 1 + .05 * np.sin(2 * np.pi * (across * (4 + 3 * h) + 5 * h)) * np.sin(2 * np.pi * (across * 11 + h * 9))


def planks(cols, seam, w, length, nrows, seam_w=.0015):
    """a plank floor: boards w m wide and `length` long in rows along x, end joints staggered per row, nrows rows
    per repeat"""
    def f(x, y):
        row = np.floor(y / w)
        rr = np.mod(row, nrows)
        xo = x + _hash(rr, 3) * length
        col = np.floor(xo / length)
        lx, ly = xo - col * length, y - row * w
        h = _hash(np.mod(col, 1), rr)
        c = _pick(cols, h) * _grain(ly / w, h)[..., None]
        c[(ly < seam_w / 2) | (ly > w - seam_w / 2) | (lx < seam_w / 2) | (lx > length - seam_w / 2)] = _c(seam)
        return c
    return f, (length, nrows * w)


def herringbone(cols, seam, w, ratio=4, seam_w=.0015):
    """herringbone parquet: boards w x ratio w m, laid along x and y alternately in steps along the diagonal; one
    repeat is 2 ratio w square"""
    n, T = ratio, 2 * ratio
    def f(x, y):
        X, Y = x / w, y / w
        c = np.zeros(X.shape + (3,))
        for j in range(-3, 4):
            for vertical in (False, True):
                i = np.floor(X - j * n) if vertical else np.floor(Y + j * n)
                qx, qy = X - i - j * n, Y - i + j * n
                if vertical:
                    hit = (qx >= 0) & (qx < 1) & (qy >= 1) & (qy < 1 + n)
                    edge = np.minimum(np.minimum(qx, 1 - qx), np.minimum(qy - 1, 1 + n - qy))
                    across = qx
                else:
                    hit = (qx >= 0) & (qx < n) & (qy >= 0) & (qy < 1)
                    edge = np.minimum(np.minimum(qx, n - qx), np.minimum(qy, 1 - qy))
                    across = qy
                ox, oy = np.mod(i + j * n, T), np.mod(i - j * n, T)
                h = _hash(ox, oy, 1 + vertical)
                col = _pick(cols, h) * _grain(across, h)[..., None]
                col[edge * w < seam_w / 2] = _c(seam)
                c[hit] = col[hit]
        return c
    return f, (T * w, T * w)


def rug(size, field, border, accent, light):
    """a rug of size (w, d) m (fitted): bands of border colours, a field with a diamond lattice and a central
    medallion"""
    W, D = size
    def f(x, y):
        X, Y = x * W, y * D  # metres
        d = np.minimum(np.minimum(X, W - X), np.minimum(Y, D - Y))
        c = solid(field)(x, y)
        u, v = np.abs(X - W / 2), np.abs(Y - D / 2)
        lat = (np.abs(np.mod(X + Y, .2) - .1) < .006) | (np.abs(np.mod(X - Y, .2) - .1) < .006)
        c[lat] = _c(accent) * .5 + _c(field) * .5
        med = u / (W * .22) + v / (D * .22)
        c[med < 1] = _c(border)
        c[np.abs(med - 1) < .04] = _c(light)
        c[med < .45] = _c(accent)
        c[d < .2] = _c(border)
        band = (d > .06) & (d < .15)
        dots = band & (np.abs(np.mod(X + Y, .12) - .06) < .02) & (np.abs(np.mod(X - Y, .12) - .06) < .02)
        c[dots] = _c(accent)
        c[(np.abs(d - .045) < .008) | (np.abs(d - .19) < .008)] = _c(light)
        c[d < .02] = _c(accent)
        return c
    return f


def painting(size, style, frame, mat=(.75, .72, .65), frame_w=.07, mat_w=.06):
    """a framed picture of size (w, h) m (fitted): a frame, a mat and an artwork (style: 'grid', 'bands', 'rings')"""
    W, H = size
    def f(x, y):
        X, Y = x * W, y * H
        d = np.minimum(np.minimum(X, W - X), np.minimum(Y, H - Y))
        aw, ah = W - 2 * (frame_w + mat_w), H - 2 * (frame_w + mat_w)
        u, v = (X - frame_w - mat_w) / aw, (Y - frame_w - mat_w) / ah  # [0, 1] over the artwork
        if style == "grid":  # red, blue and yellow blocks between black bars
            c = solid((.8, .78, .72))(x, y)
            c[(u < .62) & (v > .38)] = _c((.62, .05, .04))
            c[(u > .62) & (v < .25)] = _c((.03, .12, .5))
            c[(u < .22) & (v < .38)] = _c((.85, .62, .03))
            c[(u > .62) & (v > .82)] = _c((.03, .03, .03))
            bars = (np.abs(u - .62) < .012) | (np.abs(v - .38) < .012) | ((u < .62) & (np.abs(u - .22) < .012)) | \
                   ((u > .62) & (np.abs(v - .25) < .012)) | ((u > .62) & (np.abs(v - .82) < .012))
            c[bars] = _c((.02, .02, .02))
        elif style == "bands":  # stacked colour fields
            c = solid((.45, .12, .05))(x, y)
            c[(v > .55) & (v < .92) & (u > .06) & (u < .94)] = _c((.85, .4, .05))
            c[(v > .08) & (v < .45) & (u > .06) & (u < .94)] = _c((.2, .05, .12))
        else:  # rings
            c = solid((.04, .2, .3))(x, y)
            r = np.hypot((u - .45) * aw, (v - .55) * ah) / min(aw, ah)
            for k, col in enumerate([(.85, .6, .1), (.6, .08, .05), (.9, .85, .7), (.1, .45, .35)]):
                c[(r > .1 * k) & (r < .1 * k + .07)] = _c(col)
            c[np.hypot((u - .78) * aw, (v - .2) * ah) / min(aw, ah) < .08] = _c((.8, .1, .1))
        c[d < frame_w + mat_w] = _c(mat)
        c[d < frame_w] = _c(frame)
        c[np.abs(d - frame_w * .5) < .004] = _c(frame) * .55
        return c
    return f


def material(name, base=(.8, .8, .8), rough=1.0, metal=0.0, emission=None, strength=1.0, tex=None):
    """Principled material. Dielectrics with rough >= 1 are pure Lambert (no specular layer). tex: a Tex, the base
    colour's texture (its mean is the albedo surface-rc's GI uses; base is then ignored)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*base, 1)
    if tex is not None:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = tex.image()
        p.inputs["Base Color"].default_value = (*_MEAN[tex.name], 1)  # unused (linked): the viewport's flat colour
        m.node_tree.links.new(t.outputs["Color"], p.inputs["Base Color"])
        if tex.fit:
            m["tex_fit"] = True
        else:
            m["tex_repeat"] = list(tex.repeat)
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
    """UVs of every mesh with a textured material, from each face's world position (y-up, metres) on the plane of
    its normal's dominant axis, (a, b) = (z, y) for a normal along x, (x, z) along y, (x, y) along z: over the
    texture's repeat (Tex.repeat), or for a fitted texture (Tex.fit) over the object's extent on that plane, so the
    image spans the face. Faces of untextured materials get 0. A mesh shared by several objects is mapped from the
    first."""
    done = set()
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.data.name in done:
            continue
        me = ob.data
        mats = [m if m is not None and ("tex_repeat" in m or "tex_fit" in m) else None for m in me.materials]
        if not any(mats):
            continue
        done.add(me.name)
        uv = me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")
        mw = ob.matrix_world
        nm = mw.to_3x3().inverted().transposed()
        world = [mw @ v.co for v in me.vertices]
        world = [(q.x, q.z, -q.y) for q in world]  # y-up
        lo = [min(p[i] for p in world) for i in range(3)]
        hi = [max(p[i] for p in world) for i in range(3)]
        plane = ((2, 1), (0, 2), (0, 1))
        for f in me.polygons:
            m = mats[f.material_index] if f.material_index < len(mats) else None
            nb = nm @ f.normal
            n = (abs(nb.x), abs(nb.z), abs(nb.y))
            a, b = plane[n.index(max(n))]
            for li in f.loop_indices:
                p = world[me.loops[li].vertex_index]
                if m is None:
                    uv.data[li].uv = (0.0, 0.0)
                elif "tex_fit" in m:
                    uv.data[li].uv = ((p[a] - lo[a]) / max(hi[a] - lo[a], 1e-9), (p[b] - lo[b]) / max(hi[b] - lo[b], 1e-9))
                else:
                    su, sv = m["tex_repeat"]
                    uv.data[li].uv = (p[a] / su, p[b] / sv)


def plain_materials(gltf_path, rough_metal=None):
    """The materials of a .gltf file, by name, as plain Principled materials that Cycles and surface-rc read alike:
    base colour = baseColorFactor, or the baseColorTexture image as it is; roughness and metallic = their factors x
    the mean of the metallicRoughness texture's G and B (surface-rc uses a material's mean, mesh.rs), or rough_metal
    = (roughness, metallic) for every material (when the metallicRoughness images aren't kept); no normal, occlusion
    or emissive maps (surface-rc reads none; emission is added by the scene script); opaque. KHR_materials_unlit
    materials (baked lighting) become lit surfaces of their base colour."""
    import json, os
    import numpy as np
    g = json.load(open(gltf_path))
    base = os.path.dirname(gltf_path)
    image = lambda t: bpy.data.images.load(os.path.join(base, g["images"][g["textures"][t["index"]]["source"]]["uri"]), check_existing=True)
    out = {}
    for gm in g["materials"]:
        assert gm.get("alphaMode", "OPAQUE") == "OPAQUE", gm["name"]
        pbr = gm.get("pbrMetallicRoughness", {})
        f = pbr.get("baseColorFactor", [1, 1, 1, 1])
        rough, metal = pbr.get("roughnessFactor", 1.0), pbr.get("metallicFactor", 1.0)
        if rough_metal is not None:
            rough, metal = rough_metal
        elif "metallicRoughnessTexture" in pbr:
            im = image(pbr["metallicRoughnessTexture"])
            px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
            im.pixels.foreach_get(px)
            mean = px.reshape(-1, im.channels).mean(0)
            rough, metal = rough * float(mean[1]), metal * float(mean[2])
            bpy.data.images.remove(im)
        if gm["name"] in bpy.data.materials:
            bpy.data.materials[gm["name"]].name = gm["name"] + " (imported)"
        m = material(gm["name"], tuple(f[:3]), rough=rough, metal=metal)
        if "baseColorTexture" in pbr:
            t = pbr["baseColorTexture"]
            assert t.get("texCoord", 0) == 0 and f == [1, 1, 1, 1], gm["name"]
            nodes = m.node_tree.nodes
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = image(t)
            m.node_tree.links.new(tex.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
        out[gm["name"]] = m
    return out


def welded_ids(me, weld):
    """An id per vertex of a mesh, shared by vertices within weld (m) of each other (imports split vertices at UV
    seams)"""
    import numpy as np
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    _, vid = np.unique(np.round(co.reshape(-1, 3) / weld).astype(np.int64), axis=0, return_inverse=True)
    return vid.ravel()


def mesh_parts(me, weld):
    """Connected parts of a mesh, vertices within weld (m) of each other joined (welded_ids): a part index per face"""
    import numpy as np
    vid = welded_ids(me, weld)
    parent = np.arange(vid.max() + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in me.edges:
        a, b = find(vid[e.vertices[0]]), find(vid[e.vertices[1]])
        if a != b:
            parent[a] = b
    roots = np.array([find(vid[f.vertices[0]]) for f in me.polygons])
    return np.unique(roots, return_inverse=True)[1].ravel()


def face_texels(me, image):
    """The texel of image (a Blender image) at each face's UV centroid (first UV map): rgb per face"""
    import numpy as np
    w, h = image.size
    px = np.empty(w * h * image.channels, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, image.channels)[..., :3]
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    start = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_start", start)
    total = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_total", total)
    c = np.add.reduceat(uv, start) / total[:, None]
    return px[np.clip((c[:, 1] % 1) * h, 0, h - 1).astype(int), np.clip((c[:, 0] % 1) * w, 0, w - 1).astype(int)]


def free_behind(me, depth):
    """Per face of me (world coordinates: its object's transform the identity), whether the space behind it is free of
    every mesh of the scene (evaluated, world coordinates) to depth: rays along -normal from its centre and from
    points 90% of the way to each corner"""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    vs, ps = [], []
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        e = o.evaluated_get(dg)
        m = e.to_mesh()
        k = len(vs)
        vs += [e.matrix_world @ v.co for v in m.vertices]
        ps += [[k + i for i in f.vertices] for f in m.polygons]
        e.to_mesh_clear()
    tree = BVHTree.FromPolygons(vs, ps)
    free = np.ones(len(me.polygons), bool)
    for f in me.polygons:
        d = -f.normal
        for p in [f.center] + [f.center + .9 * (me.vertices[v].co - f.center) for v in f.vertices]:
            if tree.ray_cast(p + d * 1e-5, d, depth)[0] is not None:
                free[f.index] = False
                break
    return free


def thicken_sheets(ob, thickness, min_area, weld=1e-4, shells=False, skip_mats=()):
    """Gives every open sheet of ob that much thickness, extruded behind its faces (Solidify, offset -1): a connected
    part whose faces mostly face one way (|sum of area x normal| > half its area) and whose extent along that mean
    normal is under thickness, with at least min_area (m^2) of surface. Single-surface walls, awnings and signs of
    imported models then meet the thickness rule (module docs); smaller cards (leaves, flames, panes) stay as they are.
    With shells, also every open shell of at least min_area: a part with an edge of only one face (vertices welded,
    welded_ids), whatever its shape (a box missing a side, a building without a floor), whose walls are single
    surfaces; behind its faces it gets the same thickness. Then each face grows only into free space: one with any
    surface of the scene's meshes less than thickness behind it (at its centre or near its corners) stays as it is,
    since the two already bound a thin solid and growing would push through the other (a sign's back plate through
    its face). Parts with a face of a material index in skip_mats stay as they are. ob's transform must be the
    identity. Returns the number of parts thickened."""
    import numpy as np
    me = ob.data
    part = mesh_parts(me, weld)
    is_open = np.zeros(part.max() + 1, bool)
    if shells:
        vid = welded_ids(me, weld)
        keys = np.array([sorted((vid[a], vid[b])) for f in me.polygons for a, b in f.edge_keys], np.int64).reshape(-1, 2)
        fe = np.repeat(np.arange(len(me.polygons)), [len(f.edge_keys) for f in me.polygons])
        _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        is_open[np.unique(part[fe[cnt[inv.ravel()] == 1]])] = True
    skip = np.zeros(part.max() + 1, bool)
    if skip_mats:
        mi = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index", mi)
        skip[np.unique(part[np.isin(mi, list(skip_mats))])] = True
    nf = len(me.polygons)
    area = np.empty(nf, np.float32)
    me.polygons.foreach_get("area", area)
    nrm = np.empty(nf * 3, np.float32)
    me.polygons.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    fv = [f.vertices[:] for f in me.polygons]
    sel = np.zeros(nf, bool)
    n_sheets = 0
    for p in range(part.max() + 1):
        fs = np.nonzero(part == p)[0]
        a = area[fs].sum()
        if a < min_area or skip[p]:
            continue
        s = (nrm[fs] * area[fs, None]).sum(0)
        if is_open[p]:
            thin = True
        elif np.linalg.norm(s) < .5 * a:
            continue
        else:
            d = co[sorted({v for f in fs for v in fv[f]})] @ (s / np.linalg.norm(s))
            thin = d.max() - d.min() < thickness
        if thin:
            sel[fs] = True
            n_sheets += 1
    if shells and sel.any():
        sel &= free_behind(me, thickness)
    n_sheets = len(np.unique(part[sel]))
    if not n_sheets:
        return 0
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    me.vertices.foreach_set("select", np.zeros(len(me.vertices), bool))
    me.edges.foreach_set("select", np.zeros(len(me.edges), bool))
    me.polygons.foreach_set("select", sel)
    for f in me.polygons:
        if f.select:
            for v in f.vertices:
                me.vertices[v].select = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.mesh.separate(type="SELECTED")
    bpy.ops.object.mode_set(mode="OBJECT")
    sheet = next(o for o in bpy.context.selected_objects if o is not ob)
    m = sheet.modifiers.new("thicken", "SOLIDIFY")
    m.thickness, m.offset, m.use_even_offset = thickness, -1.0, True
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = sheet
    sheet.select_set(True)
    bpy.ops.object.modifier_apply(modifier=m.name)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.join()
    return n_sheets


def split_faces(ob, face_sets, name):
    """Moves each set of ob's faces (indices) into an object of its own, named <name><k>, in ob's collections, with
    their materials, UVs and shading normals. Returns the objects. ob's transform must be the identity."""
    import numpy as np
    me = ob.data
    nrm = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", nrm)
    nrm = nrm.reshape(-1, 3)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    uv0 = bm.loops.layers.uv.active
    out = []
    for k, fs in enumerate(face_sets):
        piece = bmesh.new()
        uv1 = piece.loops.layers.uv.new()
        vmap, normals = {}, []
        for f in (bm.faces[int(i)] for i in fs):
            nf = piece.faces.new([vmap.setdefault(v.index, piece.verts.new(v.co)) for v in f.verts])
            nf.smooth, nf.material_index = f.smooth, f.material_index
            for l, nl in zip(f.loops, nf.loops):
                nl[uv1].uv = l[uv0].uv
                normals.append(nrm[l.index])
        new = bpy.data.meshes.new(f"{name}{k}")
        piece.to_mesh(new)
        piece.free()
        for m in me.materials:
            new.materials.append(m)
        new.normals_split_custom_set(normals)
        o = bpy.data.objects.new(f"{name}{k}", new)
        for c in ob.users_collection:
            c.objects.link(o)
        out.append(o)
    bmesh.ops.delete(bm, geom=[bm.faces[int(i)] for fs in face_sets for i in fs], context="FACES")
    bm.to_mesh(me)
    bm.free()
    return out


def with_material(ob, name, m):
    """a copy of ob (its own mesh) named name, every face of material m, in no collection"""
    o = ob.copy()
    o.name = name
    o.data = ob.data.copy()
    o.data.name = name
    o.data.materials.clear()
    o.data.materials.append(m)
    for f in o.data.polygons:
        f.material_index = 0
    return o


def variant_scene(name):
    """A Blender scene beside the active one (the glb's default scene), with its frame rate, frame range, resolution
    and world: a variant of the scene, exported as the glTF scene <name> of the same glb (module docs). Objects go in
    with <scene>.collection.objects.link; one object may be in several scenes. The active scene stays active."""
    first = bpy.context.scene
    sc = bpy.data.scenes.new(name)
    sc.render.fps = first.render.fps
    sc.frame_start, sc.frame_end = first.frame_start, first.frame_end
    sc.render.resolution_x, sc.render.resolution_y = first.render.resolution_x, first.render.resolution_y
    sc.world = first.world
    return sc


def export(path):
    box_uvs()
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", export_cameras=True, export_lights=True, export_extras=True,
        export_animations=True, export_force_sampling=True, export_import_convert_lighting_mode="RAW",
        export_apply=True, export_yup=True, export_image_format="JPEG", export_jpeg_quality=90)
    print("EXPORTED", path, "scenes", [s.name for s in bpy.data.scenes])
