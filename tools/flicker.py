#!/usr/bin/env python3
"""Temporal stability: tools/flicker.py <prefix>... [--map out.ppm]
(files from surface-rc --ghost hold:<prefix> or step=<ms>:<prefix>, see viewer.rs ghost_test)

Per pair of consecutive frames, the per-pixel |Δ luminance| relative to the mean luminance of the frame. Prints
mean (relative L1 of the change), p99 and max over pixels, and `flick`: the fraction of pixels whose luminance
changes by more than 5% of max(own, mean/4), averaged over the pairs. A static view should read about 0 everywhere;
a moving object adds change only around itself. `osc` is the same relative L1 of the second difference
|f(t+1) - 2 f(t) + f(t-1)|: smooth motion leaves it small, frame-to-frame flicker does not. --map writes the per-pixel
mean |second difference| over the frames as a grey PPM (scaled so 1/16 of the mean luminance is white)."""
import glob, struct, sys
from array import array


def load(path):
    with open(path, "rb") as f:
        w, h = struct.unpack("<II", f.read(8))
        raw = f.read()
    v = struct.unpack("<%de" % (len(raw) // 2), raw)
    return w, h, array("f", (0.2126 * v[i] + 0.7152 * v[i + 1] + 0.0722 * v[i + 2] for i in range(0, len(v), 4)))


def main():
    args = sys.argv[1:]
    out_map = None
    if "--map" in args:
        i = args.index("--map")
        out_map = args[i + 1]
        del args[i:i + 2]
    for p in args:
        files = sorted(glob.glob(f"{p}_[0-9][0-9].f16"))
        if len(files) < 2:
            print(f"{p}: fewer than 2 frames")
            continue
        w, h, prev = load(files[0])
        n = len(prev)
        mx = array("f", bytes(4 * n))
        means, p99s, maxs, flicks, oscs = [], [], [], [], []
        pp = None
        for fpath in files[1:]:
            _, _, cur = load(fpath)
            m = sum(cur) / n or 1e-9
            d = [abs(a - b) for a, b in zip(cur, prev)]
            if pp is not None:
                o = [abs(a - 2 * b + c) for a, b, c in zip(cur, prev, pp)]
                oscs.append(sum(o) / n / m)
                for i, x in enumerate(o):
                    mx[i] += x
            pp = prev
            ds = sorted(d)
            means.append(sum(d) / n / m)
            p99s.append(ds[int(0.99 * (n - 1))] / m)
            maxs.append(ds[-1] / m)
            q = m / 4
            flicks.append(sum(1 for x, a in zip(d, cur) if x > 0.05 * max(a, q)) / n)
            prev = cur
        k = len(means)
        print(f"{p.split('/')[-1]:32s} pairs {k:2d}  mean {sum(means)/k:.5f}  p99 {sum(p99s)/k:.4f}  "
              f"max {max(maxs):.3f}  flick {100*sum(flicks)/k:.3f}%  osc {sum(oscs)/max(len(oscs),1):.5f}  (worst pair mean {max(means):.5f}, flick {100*max(flicks):.3f}%)")
        if out_map:
            m = sum(prev) / n or 1e-9
            px = bytes(min(255, int(255 * 16 * x / max(len(oscs), 1) / m)) for x in mx)
            with open(out_map if len(args) == 1 else f"{p}_map.ppm", "wb") as f:
                f.write(b"P5\n%d %d\n255\n" % (w, h) + px)


main()
