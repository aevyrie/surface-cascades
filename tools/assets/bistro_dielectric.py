#!/usr/bin/env python3
"""Repair the Bistro glTF conversions (assets/bistro/*/*.gltf): their materials carry neither a metallicFactor nor a
metallic-roughness texture, which glTF reads as fully metallic (metallicFactor defaults to 1). Bistro is a
specular-workflow scene (KHR_materials_specular textures), so every such material is a dielectric: this writes
metallicFactor 0 into them (idempotent; the original is kept once as <file>.orig).

  tools/assets/bistro_dielectric.py assets/bistro/exterior/BistroExterior.gltf assets/bistro/interior/BistroInterior_Wine.gltf
"""
import json, os, shutil, sys

for p in sys.argv[1:]:
    if not os.path.exists(p + ".orig"):
        shutil.copy2(p, p + ".orig")
    d = json.load(open(p))
    n = 0
    for m in d.get("materials", []):
        pbr = m.setdefault("pbrMetallicRoughness", {})
        if "metallicFactor" not in pbr and "metallicRoughnessTexture" not in pbr:
            pbr["metallicFactor"] = 0.0
            n += 1
    json.dump(d, open(p, "w"))
    print(f"{p}: metallicFactor 0 written into {n} of {len(d.get('materials', []))} materials")
