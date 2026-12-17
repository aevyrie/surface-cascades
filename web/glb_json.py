#!/usr/bin/env python3
"""Scene files for a host that doesn't serve .glb files (a page with <html data-glb-json>, see web/app.js): each glb
of the scene list (web/pkg/catalog.json, from web/build.sh) as base64 in JSON, under <out>/assets/scenes/.
  python3 web/glb_json.py <out> [max MiB per file, default 32]
<name>.glb.json holds the base64 string; a glb too big for one file gets {"parts": n} there, and its base64 in
<name>.glb.<i>.json parts, each under the limit. Prints the files written."""
import base64, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
out = sys.argv[1]
limit = int(float(sys.argv[2]) * 2**20) if len(sys.argv) > 2 else 32 * 2**20
raw_max = (limit - 2) // 4 * 3   # raw bytes whose base64 (4 chars per 3 bytes) and quotes fit in one file

with open(os.path.join(HERE, "pkg", "catalog.json")) as f:
    files = sorted({spec.split("#")[0] for _, _, spec in json.load(f)["scenes"]})


def write(path, value):
    with open(path, "w") as f:
        json.dump(value, f)
    print(f"{os.path.getsize(path):>12}  {os.path.relpath(path, out)}")


for rel in files:
    with open(os.path.join(ROOT, rel), "rb") as f:
        data = f.read()
    dst = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if len(data) <= raw_max:
        write(dst + ".json", base64.b64encode(data).decode())
        continue
    parts = [data[i : i + raw_max] for i in range(0, len(data), raw_max)]
    write(dst + ".json", {"parts": len(parts)})
    for i, p in enumerate(parts):
        write(f"{dst[:-len('.glb')]}.glb.{i}.json", base64.b64encode(p).decode())
