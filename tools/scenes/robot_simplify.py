"""Robot RoCKet (by TeKen_art30, CC BY 4.0; assets/third_party/robot-rocket/CREDITS.txt) with fewer triangles: the file
that character.py reads, made from the author's glb, which is not in the repository (548 000 triangles, 26 MB).

The surface is posed as at the clip's start, where all parts have their true size, and the vertices that lie together are
joined; faces on the same three corners become one. Edges are then collapsed by quadric error (Blender's Decimate), each
region to its own number of TRIANGLES: what never shows from outside over the clip, what lies within RIM of an outline of
the neon, and the rest. The eye (what shows of it) stays as it is, and no edge between two materials is collapsed: the
strips and the seams keep their lines. The normals are those whose blend over the triangles comes nearest to the
original's (least squares over SAMPLES of each triangle); the corners of a vertex share one where their own triangles
want normals less than CREASE apart. The skin weights are Decimate's blend. Bones that move no vertex, nor carry one that
does, are left out, as are the texture coordinates (his materials have no images). The other bones, the clip's keys and
the materials are the original's, but for the neon's GLOW.

  python tools/scenes/robot_simplify.py <the author's robot_rocket.glb> assets/third_party/robot-rocket/robot.glb   (Blender as a module)
"""
import json, struct, sys
import bpy, bmesh          # (bpy first: it brings bmesh and mathutils)
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

TRIANGLES = dict(hidden=5000, rim=12000, rest=44000)
RIM = 0.03             # of the file's units (he is 3.3 tall)
EYE = "neck_030"       # its joint
SHOWS = (0, 1.1, 2, 3.5, 4.4)      # seconds of the clip: standing, waving, waving, crouching, jumping
GLOW = 10             # times the strength of his neon in the author's file (the credits name it: CREDITS.txt, README.md, web/app.js)
CREASE = 25.0          # degrees
SAMPLES = np.array([(a, b, 8 - a - b) for a, b in ((6, 1), (1, 6), (1, 1), (4, 3), (3, 1), (1, 4), (3, 3), (2, 3))]) / 8
TYPES = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
COPYRIGHT = ("\"Robot RoCKet\" by TeKen_art30 (https://sketchfab.com/3d-models/robot-rocket-f04d70f5a38943098da45f76e7ebb238), "
             "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
             f"Changed: mesh simplified, unused bones removed, glow {GLOW} times stronger; in scenes also scaled and placed.")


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


def skinning(g, t=0.0):
    """each joint's skinning matrix at t seconds of the clip"""
    nodes = [dict(x) for x in g.j["nodes"]]
    clip = g.j["animations"][0]
    for c in clip["channels"]:
        s = clip["samplers"][c["sampler"]]
        at, v = g.read(s["input"])[:, 0], g.read(s["output"]).astype(float)
        i = int(np.searchsorted(at, t, "right")) - 1
        a, b = v[max(i, 0)], v[min(i + 1, len(v) - 1)]
        f = (t - at[i]) / (at[i + 1] - at[i]) if 0 <= i < len(at) - 1 else 0.0
        path = c["target"]["path"]
        q = a * (1 - f) + (-b if path == "rotation" and a @ b < 0 else b) * f
        nodes[c["target"]["node"]][path] = (unit(q) if path == "rotation" else q).tolist()
    parent = {c: i for i, x in enumerate(nodes) for c in x.get("children", [])}

    def world(i):
        m = local(nodes[i])
        return world(parent[i]) @ m if i in parent else m
    skin = g.j["skins"][0]
    ibm = g.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    return np.stack([world(i) for i in skin["joints"]]) @ ibm


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def points(X, T, n, rng):
    """n random points of a surface"""
    a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    A = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = rng.choice(len(T), n, p=A / A.sum())
    u = rng.random((n, 2))
    u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
    return a[k] + u[:, :1] * (b - a)[k] + u[:, 1:] * (c - a)[k]


def shows(X, T):
    """whether each vertex lies near the front of a depth map along one of the 26 directions of a cube's neighbours"""
    Q, mid, res = points(X, T, 900000, np.random.default_rng(1)), (X.min(0) + X.max(0)) / 2, 220
    cell = np.linalg.norm(np.ptp(X, 0)) / (res - 2)
    out = np.zeros(len(X), bool)
    for k in range(27):
        d = np.array([k % 3, k // 3 % 3, k // 9], float) - 1
        if k == 13:
            continue
        d /= np.linalg.norm(d)
        e = unit(np.cross(d, [.3, .5, .81]))
        h = np.cross(d, e)

        def at(Y):
            i, j = (((Y - mid) @ a / cell + res / 2).astype(int).clip(0, res - 1) for a in (e, h))
            return i * res + j
        depth = np.full(res * res, -1e9)
        np.maximum.at(depth, at(Q), Q @ d)
        out |= X @ d > depth[at(X)] - 1.25 * cell
    return out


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
    shown = np.zeros(n, bool)
    for t in SHOWS:
        shown |= shows(np.einsum("vij,vj->vi", np.einsum("vk,vkij->vij", W, skinning(g, t)[J]), np.c_[P, np.ones(n)])[:, :3], T)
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
    front = ob.vertex_groups.new(name="shown").index
    regions = {r: ob.vertex_groups.new(name=r).index for r in (*TRIANGLES, "eye")}
    for v, js, ws, sh in zip(dv.verts, J.tolist(), W.tolist(), shown.tolist()):
        v[layer][front] = float(sh)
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
    neon = {i for i, m in enumerate(g.j["materials"]) if any(m.get("emissiveFactor", [0]))}
    eye = [x.get("name") for x in (g.j["nodes"][i] for i in g.j["skins"][0]["joints"])].index(EYE)
    seams = {v for v in dv.verts if len({f.material_index for f in v.link_faces}) > 1 or any(len(e.link_faces) != 2 for e in v.link_edges)}
    lines = [v for v in seams if any(f.material_index in neon for f in v.link_faces)]
    tree = KDTree(len(lines))
    for i, v in enumerate(lines):
        tree.insert(v.co, i)
    tree.balance()
    of = {}
    for v in dv.verts:
        of[v] = "hidden" if v[layer][front] < .5 else "eye" if v[layer].get(eye, 0) > .5 else "rim" if tree.find(v.co)[2] < RIM else "rest"
        # (Decimate leaves the edges of a vertex of weight 0, or in no group, if the group's factor is not 0)
        v[layer][regions[of[v]]] = 0.0 if v in seams else 1.0
    faces = {r: sum(of[f.verts[0]] == r for f in dv.faces) for r in regions}
    open0 = sum(len(e.link_faces) == 1 for e in dv.edges)
    dv.to_mesh(me)
    print("JOINED", len(me.vertices), "vertices", len(me.polygons), "triangles", faces, len(twice), "twice in the file and left out", open0, "open edges",
          len(seams), "on a seam", len(lines), "of them the neon's")
    for r, most in TRIANGLES.items():
        count = len(ob.data.polygons)
        d = ob.modifiers.new(r, "DECIMATE")
        d.ratio, d.use_collapse_triangulate = 1 - max(faces[r] - most, 0) / count, True
        d.vertex_group, d.vertex_group_factor = r, 1.0
        done = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        ob.modifiers.clear()
        ob.data = done
        print("COLLAPSED", r, count, "->", len(done.polygons), "triangles")
    lo = ob.data
    bm = bmesh.new()
    bm.from_mesh(lo)
    layer = bm.verts.layers.deform.verify()
    V = np.array([v.co for v in bm.verts])
    F = np.array([[v.index for v in f.verts] for f in bm.faces])
    FM = np.array([f.material_index for f in bm.faces])
    weights = [sorted(((w, k) for k, w in v[layer].items() if k < len(M) and w > 1e-4), reverse=True)[:4] for v in bm.verts]
    print("COLLAPSED", len(V), "vertices", len(F), "triangles", sum(len(e.link_faces) == 1 for e in bm.edges), "open edges")

    # normals: the original's at the samples' nearest places on a surface that faces the same way
    tree = BVHTree.FromPolygons(X.tolist(), T.tolist())
    FN = unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    TN = unit(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]))
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    want, has = np.zeros((len(F), len(SAMPLES), 3)), np.zeros((len(F), len(SAMPLES)))
    for f, at in enumerate(np.einsum("sk,fkx->fsx", SAMPLES, V[F])):
        for k, q in enumerate(at):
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
                want[f, k], has[f, k] = unit(m), 1
    # what each triangle wants at its own corners: its samples' least squares, held a little to their mean
    mean = unit(want.sum(1) + 1e-3 * FN)
    A = np.einsum("fs,sj,sk->fjk", has, SAMPLES, SAMPLES)
    B = np.einsum("fs,sj,fsx->fjx", has, SAMPLES, want)
    hold = .1 * np.eye(3)
    CN = unit(np.linalg.solve(A + hold, B + .1 * mean[:, None]))
    at, sides = [[] for _ in V], {}
    for f in range(len(F)):
        for k in range(3):
            at[F[f, k]].append((f, k))
            sides.setdefault(frozenset((F[f, k], F[f, k - 1])), []).append((f, k))
    # the corners of a vertex that share a normal; a vertex for each material of a group
    pos, of, idx, shared, groups = [], [], np.zeros_like(F), np.zeros_like(F), 0
    for v, corners in enumerate(at):
        group, corner = {f: f for f, _ in corners}, dict(corners)

        def first(f):
            while group[f] != f:
                f = group[f]
            return f
        for f, k in corners:
            for o in (F[f, k - 1], F[f, k - 2]):
                for h, _ in sides[frozenset((v, o))]:
                    if CN[h, corner[h]] @ CN[f, k] > np.cos(np.radians(CREASE)):
                        group[first(h)] = first(f)
        slots, number = {}, {}
        for f, k in corners:
            q = (first(f), FM[f])
            if q[0] not in number:
                number[q[0]] = groups
                groups += 1
            if q not in slots:
                slots[q] = len(pos)
                pos.append(V[v])
                of.append(v)
            idx[f, k], shared[f, k] = slots[q], number[q[0]]
    # the shared normals: least squares over all triangles by their area (conjugate gradients)
    w = (area / area.mean())[:, None, None]
    A, B = w * (A + hold * .1), w * (B + .01 * mean[:, None])

    def gather(c):
        out = np.zeros((groups, 3))
        np.add.at(out, shared, c)
        return out
    G = gather(w * CN) / np.maximum(gather(np.broadcast_to(w, CN.shape)), 1e-20)
    r = gather(B - A @ G[shared])
    p, rr = r.copy(), (r * r).sum()
    for _ in range(300):
        q = gather(A @ p[shared])
        step = rr / max((p * q).sum(), 1e-30)
        G, r = G + step * p, r - step * q
        new = (r * r).sum()
        if new < 1e-12 * len(F):
            break
        p, rr = r + new / rr * p, new
    G = unit(G)
    nrm = np.zeros((len(pos), 3))
    nrm[idx] = G[shared]
    off = np.degrees(np.arccos(np.clip((unit(np.einsum("sk,fkx->fsx", SAMPLES, G[shared])) * want).sum(2), -1, 1)))[has > 0]
    by = np.broadcast_to(area[:, None], has.shape)[has > 0]
    o = off.argsort()
    print("NORMALS", groups, "for", len(V), "vertices; off the original's by degrees, over the surface: half within %.2f, 90 %% within %.2f, 99 %% within %.2f"
          % tuple(off[o][np.searchsorted(by[o].cumsum(), np.array([.5, .9, .99]) * by.sum())]))
    pos = np.array(pos)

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
    used = [dict(m, extensions=dict(m.get("extensions", {}), KHR_materials_emissive_strength=dict(emissiveStrength=GLOW)))
            if any(m.get("emissiveFactor", [0])) else m for m in g.j["materials"]]
    j = dict(asset=dict(version="2.0", generator="tools/scenes/robot_simplify.py", copyright=COPYRIGHT, extras=g.j["asset"].get("extras", {})),
             extensionsUsed=sorted({*g.j.get("extensionsUsed", []), "KHR_materials_emissive_strength"}), scene=0, scenes=[dict(nodes=[new[root]])], nodes=out_nodes, materials=used,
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
    low = BVHTree.FromPolygons(V.tolist(), F.tolist())
    for name, t, q in (("original to simplified", low, points(X, T, 60000, rng)), ("simplified to original", tree, points(V, F, 60000, rng))):
        e = np.array([t.find_nearest(Vector(p))[3] for p in q]) / np.ptp(X[:, 1])
        print("APART", name, "in thousandths of his height: mean %.2f, 99 %% within %.2f, most %.2f" % tuple(1000 * np.array([e.mean(), np.quantile(e, .99), e.max()])))


if __name__ == "__main__":
    main(*sys.argv[-2:])
