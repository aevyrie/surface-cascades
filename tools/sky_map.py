"""Makes a sky map (assets/scenes/sky/) from a photographed sky in Radiance .hdr (equirectangular, z up the
middle of the picture's rows, RLE), as src/sky.rs reads it.

  python3 tools/sky_map.py IN.hdr OUT.jpg [BAND]

- The sun is left out, since a scene's own sun gives its light: brighter than SUN times the light of a uniform sky that
  lights an upward face as much, a pixel is dimmed to that.
- Below the horizon lies haze: the horizon's own colours, softer the lower, which over FADE degrees become an even HAZE
  times their mean. What a scene's edge shows there has no ground's detail and no line at the horizon.
- BAND, for a scene whose edge is in view: a light band of haze along the horizon, of that brightness (in the light of the
  uniform sky below), from 13 degrees above it to 10 below; from 32 below on it is darker than without, so that undersides get no more
  light than without the band.
- The light is divided by that uniform sky's (its luminance), so a map's strength is the scene's `sky`.
- 8 bits hold the light L (0 to RANGE) as v = log(1 + (K - 1) L / RANGE) / log K, whose steps are even fractions of it.

Prints the direction of the sun it left out (u: its place along the picture, 0 to 1; its height) and how much of the light
the 8 bits keep.
"""
import sys
import numpy as np
from PIL import Image

RANGE, K = 16.0, 256.0     # = src/sky.rs
SUN = 12.0
HAZE = .7
FADE = 30.0
BAND = (.87, 1., 1.26)


def read_hdr(path):
    b = open(path, "rb").read()
    p = b.index(b"\n\n") + 2
    q = b.index(b"\n", p)
    f = b[p:q].split()
    h, w, p = int(f[1]), int(f[3]), q + 1
    d, out = np.frombuffer(b, np.uint8), np.zeros((h, w, 4), np.uint8)
    for y in range(h):
        p += 4
        for c in range(4):
            x = 0
            while x < w:
                n = int(d[p])
                if n > 128:
                    out[y, x:x + n - 128, c] = d[p + 1]
                    p, x = p + 2, x + n - 128
                else:
                    out[y, x:x + n, c] = d[p + 1:p + 1 + n]
                    p, x = p + 1 + n, x + n
    return out[..., :3] * np.exp2(out[..., 3].astype(float) - 136)[..., None]


a = read_hdr(sys.argv[1])
h, w, _ = a.shape
el = np.pi / 2 - (np.arange(h) + .5) / h * np.pi
solid = np.cos(el)[:, None] * (np.pi / h) * (2 * np.pi / w)
lum = lambda x: x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722
az = (np.arange(w) + .5) / w * 2 * np.pi
dirs = np.stack([np.cos(el)[:, None] * np.cos(az), np.sin(el)[:, None] * np.ones(w), np.cos(el)[:, None] * np.sin(az)], -1)


def up_light(x):
    """the radiance of a uniform sky that lights an upward face as x does"""
    return (x * (solid * np.maximum(np.sin(el), 0)[:, None])[..., None]).sum((0, 1)) / np.pi


def report(name, x):
    f = (dirs * (lum(x) * solid * (el > 0)[:, None])[..., None]).sum((0, 1))
    n = f / np.sqrt((f * f).sum())
    print(f"{name}: light on an upward face {up_light(x).round(4)}, the upper half's mean direction u {np.arctan2(n[2], n[0]) / (2 * np.pi) % 1:.3f}, height {np.degrees(np.arcsin(n[1])):.1f}, weight {np.sqrt((f * f).sum()):.4f}")


i = np.unravel_index(lum(a).argmax(), (h, w))
print(f"sun left out: u {(i[1] + .5) / w:.4f}, height {np.degrees(el[i[0]]):.1f} degrees")
for _ in range(8):   # (the limit is a share of the light that is left)
    y = lum(a)
    a = a * np.minimum(1, SUN * lum(up_light(a)) / np.maximum(y, 1e-9))[..., None]
a /= lum(up_light(a))
# below the horizon: its own colour, smoothed along it the wider the lower, and on to an even haze
rim = a[(el > 0).sum() - 3:(el > 0).sum()].mean(0)
F = np.fft.rfft(rim, axis=0)
k = np.arange(len(F))[:, None]
haze = rim.mean(0) * HAZE
for y in np.flatnonzero(el < 0):
    d = -np.degrees(el[y])
    soft = np.fft.irfft(F * np.exp(-.5 * (k * np.radians(d * 2)) ** 2), w, axis=0)
    t = min(d / FADE, 1)
    t = t * t * (3 - 2 * t)
    a[y] = np.maximum(soft * (1 - t) + haze * t, 0)
if len(sys.argv) > 3:
    s = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    d = np.degrees(el)
    t = np.where(d > 0, s(1 - d / 13), s((d + 32) / 22))[:, None, None]
    a = a * np.where(d > 0, 1, .5)[:, None, None] * (1 - t) + float(sys.argv[3]) * np.array(BAND) * t
    a /= lum(up_light(a))
report("float", a)
v = np.log1p((K - 1) * np.minimum(a, RANGE) / RANGE) / np.log(K)
Image.fromarray((v * 255 + .5).astype(np.uint8)).save(sys.argv[2], quality=92, subsampling=0, optimize=True)
back = (K ** (np.asarray(Image.open(sys.argv[2])).astype(float) / 255) - 1) / (K - 1) * RANGE
report("jpeg ", back)
e = np.abs(lum(back) - lum(a)) / np.maximum(lum(a), .05)
print("brightest", a.max().round(2), "error of a pixel's light, median and 99 %:", np.percentile(e, [50, 99]).round(4))
