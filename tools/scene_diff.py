"""Diff renders of one scene camera against its Cycles reference (linear radiance, luminance Rec.709).

  blender -b --factory-startup --python tools/scene_diff.py -- <cycles.exr> <out_prefix> <name>=<render> [...]

Each <render> is a linear EXR or a surface-rc RC_DUMP (.f32: rgba f32, rows top-first) at the reference's
resolution. Per render: ratio = mean L / mean L_ref (> 1 = energy gain), relL1 = sum|L - L_ref| / sum L_ref per
pixel and on 8x8 block means (qgate's relL1). Writes <out_prefix>_side.png: Cycles | each render | its error map
(signed relative difference of 8x8-block luminance, red = brighter than Cycles, blue = darker, saturated at 20 %),
all with one exposure and the sRGB curve.
"""
import sys
import numpy as np
import bpy

a = sys.argv[sys.argv.index("--") + 1:]
REF, PRE, RENDERS = a[0], a[1], [x.split("=", 1) for x in a[2:]]
LUM = np.array([.2126, .7152, .0722])


def load(p, shape=None):
    if p.endswith(".f32"):
        return np.fromfile(p, dtype=np.float32).reshape(*shape, 4)[..., :3].astype(np.float64)
    im = bpy.data.images.load(p)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    return np.array(im.pixels[:], dtype=np.float64).reshape(h, w, 4)[::-1, :, :3]


def blocks(L, b=8):
    h, w = L.shape[0] // b * b, L.shape[1] // b * b
    return L[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))


def rel(x, r):
    return np.abs(x - r).sum() / r.sum()


ref = load(REF)
H, W = ref.shape[:2]
Lr = ref @ LUM
expo = 0.6 / np.percentile(Lr[Lr > 1e-3], 75)


def srgb(c):
    c = np.clip(c * expo, 0, 1)
    return np.where(c <= .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055)


panels = [srgb(ref)]
for name, p in RENDERS:
    img = load(p, (H, W))
    L = img @ LUM
    print(f"{name:10s} ratio {L.mean() / Lr.mean():.4f}  relL1 {rel(L, Lr):.4f}  relL1_8x8 {rel(blocks(L), blocks(Lr)):.4f}")
    d = np.clip((blocks(L) - blocks(Lr)) / np.maximum(blocks(Lr), 1e-3) / 0.2, -1, 1)
    d = np.kron(d, np.ones((8, 8)))
    err = np.stack([np.where(d > 0, 1, 1 + d), 1 - np.abs(d), np.where(d < 0, 1, 1 - d)], axis=-1)
    panels += [srgb(img), err]
gap = np.ones((H, 4, 3))
side = np.concatenate(sum([[p, gap] for p in panels], [])[:-1], axis=1)
hh, ww = side.shape[:2]
out = bpy.data.images.new("side", ww, hh)
out.colorspace_settings.name = "Non-Color"
out.pixels[:] = np.concatenate([side, np.ones((hh, ww, 1))], axis=2)[::-1].astype(np.float32).ravel()
out.filepath_raw, out.file_format = PRE + "_side.png", "PNG"
out.save()
print("WROTE", PRE + "_side.png")
