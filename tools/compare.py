#!/usr/bin/env python3
"""Labelled comparison image: panels in a grid, each with its label in a bar above it.

    tools/compare.py out.png [--cols N] [--title "text"] "label=path.png" ["label=path.png" ...]

Every image shown side by side (renders, references, before and after) goes through this, so each panel says what it
is. Panels are scaled to the first panel's size. --cols defaults to the panel count (one row).
"""
import argparse
from PIL import Image, ImageDraw, ImageFont

BAR = 30


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("panels", nargs="+", help="label=path")
    ap.add_argument("--cols", type=int)
    ap.add_argument("--title")
    a = ap.parse_args()

    panels = []
    for p in a.panels:
        label, sep, path = p.partition("=")
        if not sep:
            ap.error(f"panel {p!r} is not label=path")
        panels.append((label, Image.open(path).convert("RGB")))
    w, h = panels[0][1].size
    cols = a.cols or len(panels)
    rows = -(-len(panels) // cols)
    top = BAR + 6 if a.title else 0
    sheet = Image.new("RGB", (cols * w, top + rows * (h + BAR)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    f = font(18)
    if a.title:
        draw.text((10, 6), a.title, fill=(255, 255, 255), font=font(22))
    for i, (label, im) in enumerate(panels):
        x, y = (i % cols) * w, top + (i // cols) * (h + BAR)
        draw.text((x + 10, y + 5), label, fill=(240, 240, 240), font=f)
        sheet.paste(im.resize((w, h)) if im.size != (w, h) else im, (x, y + BAR))
    sheet.save(a.out)


if __name__ == "__main__":
    main()
