"""Robot RoCKet (by TeKen_art30, CC BY 4.0; assets/third_party/robot-rocket/CREDITS.txt) with fewer triangles: the file
that character.py reads, made from the author's glb, which is not in the repository (548 000 triangles, 26 MB).

The surface is posed as at the clip's start, where all parts have their true size, and the vertices that lie together are
joined; faces on the same three corners become one. Edges are then collapsed by quadric error (Blender's Decimate) to TRIANGLES, those between two materials last, so
the neon strips and the seams keep their lines. The normals are the original's at the nearest place, the skin weights
Decimate's blend. Bones that move no vertex, nor carry one that does, are left out, as are the texture coordinates (his
materials have no images). The other bones, the clip's keys and the materials are the original's.

  python tools/scenes/robot_simplify.py <the author's robot_rocket.glb> assets/third_party/robot-rocket/robot.glb   (Blender as a module)
"""
import json, struct, sys
import bpy, bmesh          # (bpy first: it brings bmesh and mathutils)
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

TRIANGLES = 60000
CREASE = 25.0          # degrees: corners of a vertex whose normals lie closer share one
TYPES = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
COPYRIGHT = ("\"Robot RoCKet\" by TeKen_art30 (https://sketchfab.com/3d-models/robot-rocket-f04d70f5a38943098da45f76e7ebb238), "
             "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changed: mesh simplified, unused bones removed; in scenes also scaled and placed.")


class Glb:
    def __init__(self, path):
        b = open(path, "rb").read()
        n = struct.unpack("<I", b[12:16])[0]
        self.j, self.bin = json.loads(b[20:20 + n]), b[28 + n:]

    def read(self, i):
        a = self.j["accessors"][i]
        v = self.j["bufferViews"][a["bufferView"]]
        t, k = np.dtype(TYPES[a["componentType"]]), WIDTH[a["type"]]
        at, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", 0) or t.itemsize * k
        raw = np.frombuffer(self.bin, np.uint8, (a["count"] - 1) * step + t.itemsize * k, at)
        return np.lib.stride_tricks.as_strided(raw, (a["count"], t.itemsize * k), (step, 1)).copy().view(t).reshape(-1, k)


def local(x):
    if "matrix" in x:
        return np.array(x["matrix"], float).reshape(4, 4).T
    (a, b, c, w), m = x.get("rotation", [0, 0, 0, 1]), np.eye(4)
    m[:3, :3] = np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w)],
                          [2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w)],
                          [2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)]]) * np.array(x.get("scale", [1, 1, 1]))
    m[:3, 3] = x.get("translation", [0, 0, 0])
    return m


def skinning(g):
    """each joint's skinning matrix at the clip's start"""
    nodes = [dict(x) for x in g.j["nodes"]]
    clip = g.j["animations"][0]
    for c in clip["channels"]:
        nodes[c["target"]["node"]][c["target"]["path"]] = g.read(clip["samplers"][c["sampler"]]["output"])[0].astype(float).tolist()
    parent = {c: i for i, x in enumerate(nodes) for c in x.get("children", [])}

    def world(i):
        m = local(nodes[i])
        return world(parent[i]) @ m if i in parent else m
    skin = g.j["skins"][0]
    ibm = g.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    return np.stack([world(i) for i in skin["joints"]]) @ ibm


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def main(src, out):
    g = Glb(src)
    P, NR, J, W, T, MT, n = [], [], [], [], [], [], 0
    for x in g.j["nodes"]:
        for p in g.j["meshes"][x["mesh"]]["primitives"] if "mesh" in x else []:
            a = p["attributes"]
            P.append(g.read(a["POSITION"]).astype(float))
            NR.append(g.read(a["NORMAL"]).astype(float))
            J.append(g.read(a["JOINTS_0"]).astype(int))
            W.append(g.read(a["WEIGHTS_0"]).astype(float))
            T.append(g.read(p["indices"]).reshape(-1, 3).astype(int) + n)
            MT.append(np.full(len(T[-1]), p["material"]))
            n += len(P[-1])
    P, NR, J, W, T, MT = map(np.concatenate, (P, NR, J, W, T, MT))
    W /= W.sum(1, keepdims=True)
    M = skinning(g)
    S = np.einsum("vk,vkij->vij", W, M[J])
    X = np.einsum("vij,vj->vi", S, np.c_[P, np.ones(n)])[:, :3]
    XN = unit(np.einsum("vji,vj->vi", np.linalg.inv(S[:, :3, :3]), NR))
    size = np.ptp(X, 0).max()
    print("SOURCE", len(T), "triangles", n, "vertices, posed box", X.min(0).round(3), X.max(0).round(3))

    # one mesh of it all, joined where vertices lie together
    me = bpy.data.meshes.new("robot")
    me.from_pydata(X.tolist(), [], T.tolist())
    for m in g.j["materials"]:
        me.materials.append(bpy.data.materials.new(m["name"]))
    me.polygons.foreach_set("material_index", MT)
    ob = bpy.data.objects.new("robot", me)
    bpy.context.collection.objects.link(ob)
    for i in range(len(M)):
        ob.vertex_groups.new(name=str(i))
    dv = bmesh.new()
    dv.from_mesh(me)
    layer = dv.verts.layers.deform.verify()
    for v, js, ws in zip(dv.verts, J.tolist(), W.tolist()):
        for k, w in zip(js, ws):
            if w > 0:
                v[layer][k] = v[layer].get(k, 0) + w
    bmesh.ops.remove_doubles(dv, verts=dv.verts, dist=1e-6 * size)
    dv.verts.index_update()
    seen, twice = set(), []
    for f in dv.faces:
        k = frozenset(v.index for v in f.verts)
        twice += [f] if k in seen else []
        seen.add(k)
    bmesh.ops.delete(dv, geom=twice, context="FACES_ONLY")
    edge = ob.vertex_groups.new(name="free").index
    for v in dv.verts:
        seam = len({f.material_index for f in v.link_faces}) > 1 or any(len(e.link_faces) != 2 for e in v.link_edges)
        v[layer][edge] = 0.0 if seam else 1.0
    open0 = sum(len(e.link_faces) == 1 for e in dv.edges)
    dv.to_mesh(me)
    print("JOINED", len(me.vertices), "vertices", len(me.polygons), "triangles", len(twice), "of them twice in the file and left out", open0, "open edges",
          sum(v[layer][edge] == 0 for v in dv.verts), "on a seam")
    d = ob.modifiers.new("collapse", "DECIMATE")
    d.ratio, d.use_collapse_triangulate = TRIANGLES / len(me.polygons), True
    d.vertex_group, d.vertex_group_factor = "free", 1.0
    lo = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bm = bmesh.new()
    bm.from_mesh(lo)
    layer = bm.verts.layers.deform.verify()
    V = np.array([v.co for v in bm.verts])
    F = np.array([[v.index for v in f.verts] for f in bm.faces])
    FM = np.array([f.material_index for f in bm.faces])
    weights = [sorted(((w, k) for k, w in v[layer].items() if k != edge and w > 1e-4), reverse=True)[:4] for v in bm.verts]
    print("COLLAPSED", len(V), "vertices", len(F), "triangles", sum(len(e.link_faces) == 1 for e in bm.edges), "open edges")

    # normals: the original's at each corner's nearest place on a surface that faces the same way
    tree = BVHTree.FromPolygons(X.tolist(), T.tolist())
    FN = unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    TN = unit(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]))
    mid = V[F].mean(1)
    CN = np.repeat(FN[:, None], 3, 1)
    for f in range(len(F)):
        for k in range(3):
            q = V[F[f, k]] * .98 + mid[f] * .02          # (just inside its face: an edge's two sides stay apart)
            hit = tree.find_nearest(Vector(q))
            if TN[hit[2]] @ FN[f] < .5:
                near = [h for h in tree.find_nearest_range(Vector(q), .004 * size) if TN[h[2]] @ FN[f] >= .5]
                if not near:
                    continue
                hit = min(near, key=lambda h: h[3])
            t = T[hit[2]]
            a, b, c = X[t]
            u = np.linalg.lstsq(np.c_[b - a, c - a], np.array(hit[0]) - a, rcond=None)[0].clip(0, 1)
            m = XN[t[0]] * max(1 - u.sum(), 0) + XN[t[1]] * u[0] + XN[t[2]] * u[1]
            if m @ FN[f] > 0:
                CN[f, k] = unit(m)
    at = [[] for _ in V]
    for f in range(len(F)):
        for k in range(3):
            at[F[f, k]].append((f, k))
    # a vertex for each group of a corner's normals, and for each material
    pos, nrm, of, idx = [], [], [], np.zeros_like(F)
    for v, corners in enumerate(at):
        groups = []
        for f, k in corners:
            m = CN[f, k]
            for q in groups:
                if q[1] == FM[f] and unit(q[0]) @ m > np.cos(np.radians(CREASE)):
                    q[0] += m
                    q[2].append((f, k))
                    break
            else:
                groups.append([m.copy(), FM[f], [(f, k)]])
        for m, _, cs in groups:
            for f, k in cs:
                idx[f, k] = len(pos)
            pos.append(V[v])
            nrm.append(unit(m))
            of.append(v)
    pos, nrm = np.array(pos), np.array(nrm)

    # the bones that move a vertex, with those they hang from
    skin = g.j["skins"][0]
    nodes = g.j["nodes"]
    parent = {c: i for i, x in enumerate(nodes) for c in x.get("children", [])}
    keep = set()
    for i in [skin["joints"][k] for w in weights for _, k in w]:
        while i in parent and i not in keep:
            keep.add(i)
            i = parent[i]
        keep.add(i)
    joints = [i for i in skin["joints"] if i in keep]
    slot = {skin["joints"].index(i): n for n, i in enumerate(joints)}
    JO, WO = np.zeros((len(pos), 4), np.uint8), np.zeros((len(pos), 4), np.float32)
    for i, v in enumerate(of):
        s = sum(w for w, _ in weights[v])
        for k, (w, b) in enumerate(weights[v]):
            JO[i, k], WO[i, k] = slot[b], w / s
    # back from the clip's start to the bind pose
    A = np.einsum("vk,vkij->vij", WO, M[[skin["joints"].index(i) for i in joints]][JO])
    B = np.linalg.inv(A)
    bind = np.einsum("vij,vj->vi", B, np.c_[pos, np.ones(len(pos))])[:, :3]
    bn = unit(np.einsum("vji,vj->vi", A[:, :3, :3], nrm))
    err = np.abs(np.einsum("vij,vj->vi", A, np.c_[bind.astype(np.float32), np.ones(len(pos))])[:, :3] - pos).max()

    # the glb: the original's nodes that stay, its clip, its materials
    views, accs, data = [], [], bytearray()

    def put(a, kind, target=None, bounds=False):
        a = np.ascontiguousarray(a)
        data.extend(b"\0" * (-len(data) % 4))
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=a.nbytes, **(dict(target=target) if target else {})))
        data.extend(a.tobytes())
        c = next(k for k, t in TYPES.items() if np.dtype(t) == a.dtype)
        accs.append(dict(bufferView=len(views) - 1, componentType=c, count=len(a), type=kind,
                         **(dict(min=np.atleast_1d(a.min(0)).tolist(), max=np.atleast_1d(a.max(0)).tolist()) if bounds else {})))
        return len(accs) - 1
    order = sorted(i for i in keep if "mesh" not in nodes[i])
    new = {i: n for n, i in enumerate(order)}
    out_nodes = []
    for i in order:
        x = {k: v for k, v in nodes[i].items() if k in ("name", "matrix", "translation", "rotation", "scale")}
        c = [new[k] for k in nodes[i].get("children", []) if k in new]
        out_nodes.append(dict(x, **(dict(children=c) if c else {})))
    prims = []
    for m in range(len(g.j["materials"])):
        t = idx[FM == m]
        if not len(t):
            continue
        used, inv = np.unique(t, return_inverse=True)
        prims.append(dict(material=m, attributes=dict(
            POSITION=put(bind[used].astype(np.float32), "VEC3", 34962, True), NORMAL=put(bn[used].astype(np.float32), "VEC3", 34962),
            JOINTS_0=put(JO[used], "VEC4", 34962), WEIGHTS_0=put(WO[used], "VEC4", 34962)),
            indices=put(inv.reshape(-1).astype(np.uint16 if len(used) < 65535 else np.uint32), "SCALAR", 34963)))
    ibm = g.read(skin["inverseBindMatrices"])[[skin["joints"].index(i) for i in joints]]
    root = next(i for i in order if i not in parent)
    # (a skinned mesh's node: its place says nothing, the joints' do)
    out_nodes.append(dict(name="robot", mesh=0, skin=0))
    out_nodes[new[root]].setdefault("children", []).append(len(out_nodes) - 1)
    clip, chans, samps, seen = g.j["animations"][0], [], [], {}

    def key(i, kind):
        if i not in seen:
            seen[i] = put(g.read(i), kind, None, kind == "SCALAR")
        return seen[i]
    for c in clip["channels"]:
        i, path = c["target"]["node"], c["target"]["path"]
        s = clip["samplers"][c["sampler"]]
        if i in new and not (path == "scale" and np.abs(g.read(s["output"]) - 1).max() < 1e-3):
            samps.append(dict(input=key(s["input"], "SCALAR"), output=key(s["output"], g.j["accessors"][s["output"]]["type"]),
                              interpolation=s.get("interpolation", "LINEAR")))
            chans.append(dict(sampler=len(samps) - 1, target=dict(node=new[i], path=path)))
    used = [m for m in g.j["materials"]]
    j = dict(asset=dict(version="2.0", generator="tools/scenes/robot_simplify.py", copyright=COPYRIGHT, extras=g.j["asset"].get("extras", {})),
             extensionsUsed=g.j.get("extensionsUsed", []), scene=0, scenes=[dict(nodes=[new[root]])], nodes=out_nodes, materials=used,
             meshes=[dict(name="robot", primitives=prims)],
             skins=[dict(joints=[new[i] for i in joints], inverseBindMatrices=put(ibm, "MAT4"))],
             animations=[dict(name=clip.get("name", "clip"), channels=chans, samplers=samps)],
             accessors=accs, bufferViews=views)
    data.extend(b"\0" * (-len(data) % 4))
    j["buffers"] = [dict(byteLength=len(data))]
    s = json.dumps(j, separators=(",", ":")).encode()
    s += b" " * (-len(s) % 4)
    with open(out, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(s) + len(data)) + struct.pack("<II", len(s), 0x4E4F534A) + s
                + struct.pack("<II", len(data), 0x004E4942) + data)
    print("WROTE", out, 28 + len(s) + len(data), "bytes;", len(F), "triangles", len(pos), "vertices", len(joints), "joints of", len(skin["joints"]),
          "; back to the bind pose within", err)

    # how far the two surfaces lie apart, over random points of each
    rng = np.random.default_rng(1)

    def points(X, T, n):
        a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
        A = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        k = rng.choice(len(T), n, p=A / A.sum())
        u = rng.random((n, 2))
        u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
        return a[k] + u[:, :1] * (b - a)[k] + u[:, 1:] * (c - a)[k]
    low = BVHTree.FromPolygons(V.tolist(), F.tolist())
    for name, t, q in (("original to simplified", low, points(X, T, 60000)), ("simplified to original", tree, points(V, F, 60000))):
        e = np.array([t.find_nearest(Vector(p))[3] for p in q]) / np.ptp(X[:, 1])
        print("APART", name, "in thousandths of his height: mean %.2f, 99 %% within %.2f, most %.2f" % tuple(1000 * np.array([e.mean(), np.quantile(e, .99), e.max()])))


if __name__ == "__main__":
    main(*sys.argv[-2:])
