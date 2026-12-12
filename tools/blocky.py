#!/usr/bin/env python3
"""Blockiness of diffuse lighting on a smooth curved surface, against the reference (tools/qgate.py surface views).
  blocky.py <ref.f32> <rc.f32> <ref_w> <ref_h> [max_depth=0.5] [degree=4]
REF_DUMP / RC_DUMP images (rgba32f; the RC image, alpha = depth, is box-filtered down to the reference's size). The
mask is the surface nearer than max_depth (qgate's sphere view frames a sphere filling the view), eroded by 3 px.
Luminance on the mask is fitted by a 2D polynomial of the given total degree (least squares), and the RC's error
against the reference split into the fit's part and the rest:
  blocky        RMS of RC - fit(RC): structure finer than the fit (steps, seams, blobs at the probe cell size)
  smooth error  RMS of fit(RC) - fit(ref): the low-frequency error (bias, wrong falloff)
  ref noise     the reference's pixel noise (white: from neighbour differences)
  floor         the reference's own residual about its fit, less that noise: true fine detail, which blocky
                can't be expected to go below
  excess        sqrt(blocky² - floor²): the structure RC adds beyond the true detail (independent residuals add in
                quadrature)
all relative to the reference's mean. Lighting on a sphere away from contact shadows is smooth, so a visible probe
grid is blocky the reference doesn't have. Pure Python (no numpy)."""
import struct, sys

def load(path, w, h):
    with open(path, "rb") as f:
        raw = f.read()
    n = len(raw) // 16
    if n != w * h:
        sys.exit(f"{path}: {n} pixels, expected {w}x{h}")
    v = struct.unpack("<%df" % (n * 4), raw)
    return [v[i * 4:i * 4 + 4] for i in range(n)]

def down(img, w, h, f):
    out = []
    for y in range(h // f):
        for x in range(w // f):
            a = [img[(f * y + dy) * w + f * x + dx] for dy in range(f) for dx in range(f)]
            # depth: the farthest, so silhouette pixels leave the mask
            out.append(tuple(sum(p[c] for p in a) / len(a) for c in range(3)) + (max(p[3] for p in a),))
    return out

def solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c])); M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[c][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]

def polyfit(pts, vals, deg):
    """least-squares 2D polynomial of total degree deg; returns the fitted values at pts"""
    terms = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
    rows = [[x ** i * y ** j for i, j in terms] for x, y in pts]
    A = [[sum(r[a] * r[b] for r in rows) for b in range(len(terms))] for a in range(len(terms))]
    bb = [sum(r[a] * v for r, v in zip(rows, vals)) for a in range(len(terms))]
    c = solve(A, bb)
    return [sum(ci * ri for ci, ri in zip(c, r)) for r in rows]

def main():
    rp, cp, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    maxd = float(sys.argv[5]) if len(sys.argv) > 5 else .5
    deg = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    ref = load(rp, w, h)
    with open(cp, "rb") as fh:
        f = round((len(fh.read()) // 16 / (w * h)) ** .5)   # RC resolution / reference resolution
    rc = down(load(cp, f * w, f * h), f * w, f * h, f)
    lum = lambda c: .2126 * c[0] + .7152 * c[1] + .0722 * c[2]
    m = [1 if 0 < c[3] < maxd else 0 for c in rc]
    for _ in range(3):
        m = [m[i] and all(m[min(max(i + d, 0), w * h - 1)] for d in (-1, 1, -w, w)) for i in range(w * h)]
    idx = [i for i in range(w * h) if m[i]]
    if len(idx) < 200:
        sys.exit(f"mask too small ({len(idx)} px)")
    xs = [i % w for i in idx]; ys = [i // w for i in idx]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2; rad = max(max(xs) - min(xs), max(ys) - min(ys)) / 2
    pts = [((x - cx) / rad, (y - cy) / rad) for x, y in zip(xs, ys)]
    Lr = [lum(ref[i]) for i in idx]; Lc = [lum(rc[i]) for i in idx]
    n = len(idx); mean = sum(Lr) / n
    Pr, Pc = polyfit(pts, Lr, deg), polyfit(pts, Lc, deg)
    rms = lambda v: (sum(x * x for x in v) / len(v)) ** .5 / mean
    blocky = rms([a - b for a, b in zip(Lc, Pc)])
    smooth = rms([a - b for a, b in zip(Pc, Pr)])
    # the reference's own residual, less its pixel noise (white: var of horizontal neighbour differences / 2)
    pos = {i: k for k, i in enumerate(idx)}
    dif = [Lr[k] - Lr[pos[i + 1]] for k, i in enumerate(idx) if i + 1 in pos]
    noise = (sum(x * x for x in dif) / len(dif) / 2) ** .5 / mean
    rres = rms([a - b for a, b in zip(Lr, Pr)])
    floor = max(rres * rres - noise * noise, 0) ** .5
    excess = max(blocky * blocky - floor * floor, 0) ** .5
    print(f"blocky {blocky:.4f}  excess {excess:.4f}  (reference floor {floor:.4f}; smooth error {smooth:.4f}, bias {sum(Lc) / n / mean - 1:+.3f}, ref noise {noise:.4f}, {n} px)")

main()
