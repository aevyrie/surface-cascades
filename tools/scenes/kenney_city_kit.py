"""Kenney city kit: the pieces of Bevy's bevy_city example (Kenney's City Kit Commercial, Roads and Suburban, CC0;
assets/third_party/kenney-city) in one glb, from which surface-rc generates the scene bevy-city at load
(src/scenes/kit_city.rs). No Blender: the pieces' glTF meshes are copied as they are (accessors and buffer data,
each piece's once), in the kit's units (a road tile is 1 x 1).

- One mesh per piece and texture, named `<piece>/<texture>`: Kenney colours a kit's pieces through its colour-map
  texture, and its variations are other textures on the same UVs, so a piece in another colour is the same
  primitives with another material. The ground tile also has `tile-low/grass`, a flat green (Bevy's grass material).
- One material per kit and texture, `<kit>/<texture>` (Kenney's: base-colour texture, metallic 0, double-sided), and
  `grass`. The textures are the kits' PNGs, inside the glb.
- No nodes and no glTF scene: the generator writes them.

  python3 tools/scenes/kenney_city_kit.py assets/scenes/kenney-city-kit.glb
"""
import json, os, struct, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets", "third_party", "kenney-city")

# (kit, its directory, pieces, textures): every piece in every texture of its group (kit_city.rs places them)
GROUPS = [
    ("roads", "city-kit-roads", ["road-crossroad-path", "road-straight", "tile-low"], ["colormap"]),
    ("commercial", "city-kit-commercial",
     ["building-skyscraper-a", "building-skyscraper-b", "building-skyscraper-c", "building-skyscraper-d",
      "building-skyscraper-e", "building-m", "building-l",
      "building-a", "building-b", "building-c", "building-d", "building-f", "building-g", "building-h"],
     ["colormap", "variation-a", "variation-b"]),
    ("suburban", "city-kit-suburban",
     ["building-type-" + t for t in "bcdefghiklou"], ["colormap", "variation-a", "variation-b", "variation-c"]),
    ("suburban", "city-kit-suburban", ["tree-small", "tree-large", "path-stones-long", "fence"], ["colormap"]),
]
# Bevy's grass material, sRGB (97, 203, 139), as a linear base colour
GRASS = [((c / 255 + .055) / 1.055) ** 2.4 for c in (97, 203, 139)] + [1.0]

JSON, BIN = 0x4E4F534A, 0x004E4942


def read_glb(path):
    """(JSON, BIN chunk) of a glb"""
    b = open(path, "rb").read()
    magic, version, total = struct.unpack("<4sII", b[:12])
    assert magic == b"glTF" and version == 2, path
    js, bn, at = None, b"", 12
    while at < total:
        n, kind = struct.unpack("<II", b[at:at + 8])
        data = b[at + 8:at + 8 + n]
        if kind == JSON:
            js = json.loads(data)
        elif kind == BIN:
            bn = data
        at += 8 + n
    return js, bn


out = {
    "asset": {"version": "2.0", "generator": "surface-rc tools/scenes/kenney_city_kit.py"},
    "buffers": [], "bufferViews": [], "accessors": [], "meshes": [], "materials": [], "textures": [], "images": [],
    "samplers": [{"minFilter": 9987}],  # Kenney's
}
bin_ = bytearray()


def view(data, **kw):
    """a buffer view of data appended to the BIN chunk (4-byte aligned)"""
    bin_.extend(b"\0" * (-len(bin_) % 4))
    out["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data), **kw})
    bin_.extend(data)
    return len(out["bufferViews"]) - 1


def piece(kit_dir, name):
    """the piece's primitives, their accessors and data copied (material left out)"""
    j, b = read_glb(os.path.join(SRC, kit_dir, name + ".glb"))
    assert len(j["buffers"]) == 1 and "uri" not in j["buffers"][0], name
    assert len(j["meshes"]) == 1 and len(j["nodes"]) == 1, name
    node = j["nodes"][0]
    assert not any(k in node for k in ("translation", "rotation", "scale", "matrix", "children")), (name, node)
    views = {}
    for i, v in enumerate(j["bufferViews"]):
        o = v.get("byteOffset", 0)
        views[i] = view(b[o:o + v["byteLength"]], **{k: v[k] for k in ("byteStride", "target") if k in v})
    accs = {}
    for i, a in enumerate(j["accessors"]):
        a = dict(a)
        if "bufferView" in a:
            a["bufferView"] = views[a["bufferView"]]
        out["accessors"].append(a)
        accs[i] = len(out["accessors"]) - 1
    prims = []
    for p in j["meshes"][0]["primitives"]:
        assert j["materials"][p["material"]]["name"] == "colormap", name
        q = {"attributes": {k: accs[v] for k, v in p["attributes"].items()}}
        for k in ("indices", "mode"):
            if k in p:
                q[k] = accs[p[k]] if k == "indices" else p[k]
        prims.append(q)
    return prims


mats = {}


def material(kit, kit_dir, tex):
    """the material of a kit's texture (made once)"""
    if (kit, tex) not in mats:
        png = open(os.path.join(SRC, kit_dir, "Textures", tex + ".png"), "rb").read()
        out["images"].append({"name": f"{kit}/{tex}", "mimeType": "image/png", "bufferView": view(png)})
        out["textures"].append({"name": f"{kit}/{tex}", "sampler": 0, "source": len(out["images"]) - 1})
        out["materials"].append({"name": f"{kit}/{tex}", "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorTexture": {"index": len(out["textures"]) - 1}, "metallicFactor": 0.0}})
        mats[(kit, tex)] = len(out["materials"]) - 1
    return mats[(kit, tex)]


def mesh(name, prims, mat):
    out["meshes"].append({"name": name, "primitives": [dict(p, material=mat) for p in prims]})


prims = {}
for kit, kit_dir, pieces, texs in GROUPS:
    for p in pieces:
        prims[p] = piece(kit_dir, p)
        for t in texs:
            mesh(f"{p}/{t}", prims[p], material(kit, kit_dir, t))
out["materials"].append({"name": "grass", "doubleSided": True,
                         "pbrMetallicRoughness": {"baseColorFactor": GRASS, "metallicFactor": 0.0}})
mesh("tile-low/grass", prims["tile-low"], len(out["materials"]) - 1)

bin_.extend(b"\0" * (-len(bin_) % 4))
out["buffers"].append({"byteLength": len(bin_)})
js = json.dumps(out, separators=(",", ":")).encode()
js += b" " * (-len(js) % 4)
path = sys.argv[1]
with open(path, "wb") as f:
    f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(bin_)))
    f.write(struct.pack("<II", len(js), JSON) + js)
    f.write(struct.pack("<II", len(bin_), BIN) + bin_)
print(f"{path}: {len(out['meshes'])} meshes, {len(out['materials'])} materials, {os.path.getsize(path) / 2**20:.2f} MB")
