// Per-mesh signed distance fields (sparse bricks) + instances. Used by sdf.js 'clipmap' mode (and for mesh movers in
// every mesh mode). See INTERFACES.md "SDF provider" for the format; summary:
//
// Field = SDF of one triangle set in its own LOCAL frame, sampled on a vertex-centred lattice min + i·h. The lattice is
// cut into bricks of BR=7 intervals (8×8×8 samples, faces shared with the neighbour brick, so trilinear filtering
// inside one brick is seamless). Only "band" bricks (some sample with |d| < KEEP·h) are stored; every other brick
// keeps one conservative constant sign·(min|d| − 0.87h) in the indirection table. Outside the field box the value is
// max(o, |d(q)| − o) (o = distance to the box, q = nearest box point): a lower bound of the distance to the field's
// own triangles, never near zero where there is no geometry.
// Baking: mesh/bake.js (dense, local frame; sign by flood fill within the baked box), compressed into bricks on the
//   CPU. Meshes larger than NBMAX bricks along an axis are baked in CHUNKS of ≤ NBMAX³ bricks, each with an apron of
//   MARGIN bricks of triangles around it (so band bricks are exact across chunk seams), plus one coarse bake of the
//   whole mesh (~224 cells along its longest axis) for a globally consistent sign and the CPU far field.
// CPU far field: a lattice of exact distances at brick corners, (nb+1)³ per field (trilinear; chunked meshes cap
//   it with the coarse bake), signed like the brick. The GPU keeps the per-brick constant (clip levels only need
//   a few voxels of exact band; coarse levels just step less far).
// Storage:
//   GPU pool  3D RG8 texture of 8³-texel bricks (64 × PY × PZ bricks): r = distance, unorm over ±ENC·h,
//             g = local material index (field's material table). 2 B/sample, 1 KB/brick.
//   CPU pool  Int16 distance per sample in units of h/256 (±128 h): 1 KB/brick (for sdf() on the CPU).
//   GPU data  one RGBA32F 2D texture (4096 wide), regions: instances (4 texels: local-from-world rows 0-2, (field,..)),
//             fields (3 texels: (min, h), (nb, indOff), (matBase, ENC·h, ..)), material map (4 ids/texel),
//             indirection (2 entries/texel: (brick index or -1, constant distance)).
// Instances: { field, R (row-major 3×3 world-from-local, orthonormal; reflections ok), t, dynamic } — rigid only;
// scale is baked into the field (the glTF node scale), so fields are shared only between instances with equal scale.
import { bakeMesh } from './bake.js';

export const BR = 7;          // sample intervals per brick
const ENC = 8;                // GPU distance range ±ENC·h (unorm8: 0.063 h steps)
const KEEP = 3;               // keep bricks whose min |d| < KEEP·h
const NBMAX = 24;             // max core bricks per axis per bake chunk (dense ≤ 183³ with the apron)
const MARGIN = 1;             // apron (bricks) of triangles around a chunk: band samples (≤ ~8h, the GPU encoding range) stay exact across seams
const TW = 4096;              // data texture width
const PX = 64;                // pool bricks along x

// ---- small helpers ----------------------------------------------------------------------------------------------
class Grow {
  constructor(T, n) { this.T = T; this.a = new T(n); this.n = 0; }
  reserve(k) { if (this.n + k > this.a.length) { const b = new this.T(Math.max(this.a.length * 2, this.n + k)); b.set(this.a.subarray(0, this.n)); this.a = b; } }
  view() { return this.a.subarray(0, this.n); }
}

// local-from-world 3×4 (rows) from world-from-local R (row-major 3×3, orthonormal) and t
export function invRigid(R, t) {
  return [R[0], R[3], R[6], -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
          R[1], R[4], R[7], -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
          R[2], R[5], R[8], -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2])];
}
function worldBox(R, t, lo, hi) {
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let c = 0; c < 8; c++) {
    const p = [(c & 1) ? hi[0] : lo[0], (c & 2) ? hi[1] : lo[1], (c & 4) ? hi[2] : lo[2]];
    for (let a = 0; a < 3; a++) {
      const w = R[3 * a] * p[0] + R[3 * a + 1] * p[1] + R[3 * a + 2] * p[2] + t[a];
      if (w < mn[a]) mn[a] = w; if (w > mx[a]) mx[a] = w;
    }
  }
  return { min: mn, max: mx };
}

// Split a world matrix (column-major 4×4) into rigid part + scale. Returns { R (row-major), t, scale:[3] } or null
// if it shears (then bake in world space with identity).
export function decompose(M) {
  const c = [[M[0], M[1], M[2]], [M[4], M[5], M[6]], [M[8], M[9], M[10]]];
  const s = c.map(v => Math.hypot(...v));
  if (s.some(x => x < 1e-12)) return null;
  const u = c.map((v, i) => v.map(x => x / s[i]));
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (Math.abs(dot(u[0], u[1])) > 1e-3 || Math.abs(dot(u[0], u[2])) > 1e-3 || Math.abs(dot(u[1], u[2])) > 1e-3) return null;
  // R columns = u[i]; row-major R[r*3+col] = u[col][r]
  const R = [u[0][0], u[1][0], u[2][0], u[0][1], u[1][1], u[2][1], u[0][2], u[1][2], u[2][2]];
  return { R, t: [M[12], M[13], M[14]], scale: s };
}

// ---- library ----------------------------------------------------------------------------------------------------
export function createFieldLib() {
  const fields = [];
  const ind = new Grow(Float32Array, 1 << 16);       // pairs (brick index or -1, constant)
  const poolG = new Grow(Uint8Array, 1 << 20);        // 1024 B per brick, brick-major (i + 8(j + 8k)) × (r,g)
  const poolC = new Grow(Int16Array, 1 << 19);        // 512 per brick
  const corners = new Grow(Float32Array, 1 << 16);    // CPU far field: exact distance at brick corners, (nb+1)³ per field
  const matMap = [];
  const instances = [];
  let nBricks = 0;
  const stats = { bakes: 0, bakeMs: 0, compressMs: 0, denseVoxels: 0 };

  // src: { positions (local Float32Array xyz), indices, triMat (global material per tri), name }
  // opts: { h, outside: [[x,y,z] local], single: one bake only (h grows instead of chunking) } -> [field index]
  function addMesh(gl, src, opts) {
    const P = src.positions, I = src.indices, nT = I.length / 3;
    let h = opts.h;
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; k < I.length; k++) {
      const i = I[k] * 3;
      for (let a = 0; a < 3; a++) { const v = P[i + a]; if (v < mn[a]) mn[a] = v; if (v > mx[a]) mx[a] = v; }
    }
    if (!(mn[0] <= mx[0])) return [];
    const nbFor = h => mn.map((v, a) => Math.max(1, Math.ceil((mx[a] - v + 4 * h) / (BR * h))));
    let nb = nbFor(h);
    if (opts.single) while (Math.max(...nb) > NBMAX) { h *= 1.1; nb = nbFor(h); }
    const B = BR * h, outside = opts.outside || [];
    const fmin = mn.map((v, a) => (v + mx[a]) / 2 - nb[a] * B / 2);
    const nbb = nb[0] * nb[1] * nb[2], nc = nb.map(n => n + 1);
    const f = { name: src.name, min: fmin, h, nb, ext: nb.map(n => n * B), indOff: ind.n / 2, cOff: corners.n,
      matBase: 0, nMat: 0, bricks: 0, chunks: 1, lo: fmin, hi: fmin.map((v, a) => v + nb[a] * B), localOf: new Map(), mats: [] };
    ind.reserve(2 * nbb); ind.n += 2 * nbb;
    corners.reserve(nc[0] * nc[1] * nc[2]); corners.n += nc[0] * nc[1] * nc[2];
    const ta = nb.map(n => Math.ceil(n / NBMAX));
    if (ta[0] * ta[1] * ta[2] === 1) bakeChunk(gl, f, src, null, [0, 0, 0], nb, 0, outside, null, null, 0);
    else {
      // Coarse whole-mesh bake (far field for the CPU corner lattice; chunks only see triangles near them).
      // Coarse lattice ~1/224 of the mesh extent (like a whole-scene bake): its global flood fill gives the chunks a
      // consistent sign (signHint) where chunk-local flood fills see only part of a room; also the CPU far field.
      const D = Math.max(2 * h, Math.max(...nb) * B / 224), k = D / B, cd = nb.map(n => Math.ceil(n / k) + 1);
      const t0 = performance.now();
      const rc = bakeMesh(gl, src, { min: fmin.map(v => v - D / 2), h: D, dims: cd }, { outside, sync: false });
      stats.bakes++; stats.bakeMs += performance.now() - t0; stats.denseVoxels += cd[0] * cd[1] * cd[2];
      const coarseS = (x, y, z) => {  // signed trilinear at brick coordinates (x,y,z)
        const gx = Math.min(Math.max(x / k, 0), cd[0] - 1.001), gy = Math.min(Math.max(y / k, 0), cd[1] - 1.001), gz = Math.min(Math.max(z / k, 0), cd[2] - 1.001);
        const ix = gx | 0, iy = gy | 0, iz = gz | 0, tx = gx - ix, ty = gy - iy, tz = gz - iz, A = rc.dist, d0 = cd[0], d01 = cd[0] * cd[1];
        const v = (i, j, l) => A[(ix + i) + d0 * (iy + j) + d01 * (iz + l)];
        const c0 = (v(0, 0, 0) * (1 - tx) + v(1, 0, 0) * tx) * (1 - ty) + (v(0, 1, 0) * (1 - tx) + v(1, 1, 0) * tx) * ty;
        const c1 = (v(0, 0, 1) * (1 - tx) + v(1, 0, 1) * tx) * (1 - ty) + (v(0, 1, 1) * (1 - tx) + v(1, 1, 1) * tx) * ty;
        return c0 * (1 - tz) + c1 * tz;
      };
      // sign hint for the chunks: confident where the coarse field is more than half a coarse cell from a surface
      const hintFor = (b0, lo) => (x, y, z) => {
        const v = coarseS(b0[0] - lo[0] + x / BR, b0[1] - lo[1] + y / BR, b0[2] - lo[2] + z / BR);
        return v > 0.6 * D ? 1 : v < -0.6 * D ? -1 : 0;
      };
      const coarse = (x, y, z) => {   // trilinear at brick-corner (x,y,z) of the coarse lattice, |d|
        const gx = Math.min(x / k, cd[0] - 1.001), gy = Math.min(y / k, cd[1] - 1.001), gz = Math.min(z / k, cd[2] - 1.001);
        const ix = gx | 0, iy = gy | 0, iz = gz | 0, tx = gx - ix, ty = gy - iy, tz = gz - iz, A = rc.dist, d0 = cd[0], d01 = cd[0] * cd[1];
        const v = (i, j, l) => Math.abs(A[(ix + i) + d0 * (iy + j) + d01 * (iz + l)]);
        const c0 = (v(0, 0, 0) * (1 - tx) + v(1, 0, 0) * tx) * (1 - ty) + (v(0, 1, 0) * (1 - tx) + v(1, 1, 0) * tx) * ty;
        const c1 = (v(0, 0, 1) * (1 - tx) + v(1, 0, 1) * tx) * (1 - ty) + (v(0, 1, 1) * (1 - tx) + v(1, 1, 1) * tx) * ty;
        return c0 * (1 - tz) + c1 * tz;
      };
      // chunks: partition of the brick lattice; each bakes its core plus a MARGIN-brick apron of triangles
      const tb = nb.map((n, a) => Math.ceil(n / ta[a]));
      const lists = Array.from({ length: ta[0] * ta[1] * ta[2] }, () => []);
      const reach = MARGIN * B + 0.5 * h;
      for (let t = 0; t < nT; t++) {
        const r = [0, 0, 0, 0, 0, 0];
        for (let a = 0; a < 3; a++) {
          const v0 = P[I[3 * t] * 3 + a], v1 = P[I[3 * t + 1] * 3 + a], v2 = P[I[3 * t + 2] * 3 + a];
          r[a] = Math.max(0, Math.floor((Math.min(v0, v1, v2) - reach - fmin[a]) / (tb[a] * B)));
          r[3 + a] = Math.min(ta[a] - 1, Math.floor((Math.max(v0, v1, v2) + reach - fmin[a]) / (tb[a] * B)));
        }
        for (let z = r[2]; z <= r[5]; z++) for (let y = r[1]; y <= r[4]; y++) for (let x = r[0]; x <= r[3]; x++)
          lists[x + ta[0] * (y + ta[1] * z)].push(t);
      }
      f.chunks = 0;
      for (let z = 0; z < ta[2]; z++) for (let y = 0; y < ta[1]; y++) for (let x = 0; x < ta[0]; x++) {
        const b0 = [x * tb[0], y * tb[1], z * tb[2]], n = b0.map((v, a) => Math.min(nb[a], v + tb[a]) - v);
        const list = lists[x + ta[0] * (y + ta[1] * z)];
        f.chunks++;
        if (!list.length) { emptyChunk(f, b0, n, coarse, coarseS); continue; }
        bakeChunk(gl, f, src, list, b0, n, MARGIN, outside, coarse, hintFor, 0.55 * D);
      }
    }
    f.matBase = matMap.length; matMap.push(...(f.mats.length ? f.mats : [src.triMat ? src.triMat[0] : 0]));
    f.nMat = f.mats.length; delete f.localOf; delete f.mats;
    fields.push(f);
    return [fields.length - 1];
  }

  // chunk without triangles (inside the apron of none): all bricks far, from the coarse bake (sign too)
  function emptyChunk(f, b0, n, coarse, coarseS) {
    const nb = f.nb, n0 = nb[0] + 1, n01 = n0 * (nb[1] + 1);
    for (let z = 0; z < n[2]; z++) for (let y = 0; y < n[1]; y++) for (let x = 0; x < n[0]; x++) {
      const gx = b0[0] + x, gy = b0[1] + y, gz = b0[2] + z, e = 2 * (f.indOff + gx + nb[0] * (gy + nb[1] * gz));
      ind.a[e] = -1; ind.a[e + 1] = (coarseS(gx + .5, gy + .5, gz + .5) < 0 ? -1 : 1) * Math.max(0.5 * f.h, coarse(gx + .5, gy + .5, gz + .5) - BR * f.h);
    }
    for (let z = 0; z <= n[2]; z++) for (let y = 0; y <= n[1]; y++) for (let x = 0; x <= n[0]; x++) {
      const gx = b0[0] + x, gy = b0[1] + y, gz = b0[2] + z;
      corners.a[f.cOff + gx + n0 * gy + n01 * gz] = (coarseS(gx, gy, gz) < 0 ? -1 : 1) * coarse(gx, gy, gz);
    }
  }

  // Dense bake of bricks [b0, b0+n) (+ apron of M bricks) and compression into the field's bricks / corners.
  function bakeChunk(gl, f, src, list, b0, n, M, outside, coarse, hintFor, surfMin) {
    let positions = src.positions, indices = src.indices, triMat = src.triMat;
    if (list) {
      const P = src.positions, I = src.indices, remap = new Map();
      const pos = [], idx = new Uint32Array(list.length * 3), tm = new Uint16Array(list.length);
      list.forEach((k, j) => {
        for (let v = 0; v < 3; v++) {
          const i = I[3 * k + v];
          let r = remap.get(i);
          if (r === undefined) { r = pos.length / 3; remap.set(i, r); pos.push(P[3 * i], P[3 * i + 1], P[3 * i + 2]); }
          idx[3 * j + v] = r;
        }
        tm[j] = src.triMat ? src.triMat[k] : 0;
      });
      positions = new Float32Array(pos); indices = idx; triMat = tm;
    }
    const h = f.h, B = BR * h;
    // apron only towards neighbouring chunks (no triangles beyond the field box)
    const lo = b0.map(v => v > 0 ? M : 0), hi = b0.map((v, a) => v + n[a] < f.nb[a] ? M : 0);
    const dims = n.map((v, a) => (v + lo[a] + hi[a]) * BR + 1);
    const gmin = f.min.map((v, a) => v + (b0[a] - lo[a]) * B - h / 2);
    const signHint = hintFor ? hintFor(b0, lo) : null;
    const t0 = performance.now();
    const { dist, mat } = bakeMesh(gl, { positions, indices, triMat }, { min: gmin, h, dims }, { outside, sync: false, signHint, surfMin });
    const t1 = performance.now();
    stats.bakes++; stats.bakeMs += t1 - t0; stats.denseVoxels += dims[0] * dims[1] * dims[2];
    const D0 = dims[0], D01 = dims[0] * dims[1], nb = f.nb, n0 = nb[0] + 1, n01 = n0 * (nb[1] + 1);
    const keep = KEEP * h, slack = 0.87 * h, encS = 127.5 / (ENC * h), cpuS = 256 / h, ox = BR * lo[0], oy = BR * lo[1], oz = BR * lo[2];
    // corner lattice (CPU far field): fine value, magnitude capped by the coarse whole-mesh bake (chunk sees only
    // triangles near it)
    for (let z = 0; z <= n[2]; z++) for (let y = 0; y <= n[1]; y++) for (let x = 0; x <= n[0]; x++) {
      const d = dist[ox + BR * x + D0 * (oy + BR * y) + D01 * (oz + BR * z)];
      const gx = b0[0] + x, gy = b0[1] + y, gz = b0[2] + z;
      corners.a[f.cOff + gx + n0 * gy + n01 * gz] = coarse ? Math.sign(d) * Math.min(Math.abs(d), Math.max(Math.abs(d) < keep ? Infinity : 0, coarse(gx, gy, gz))) : d;
    }
    for (let bz = 0; bz < n[2]; bz++) for (let by = 0; by < n[1]; by++) for (let bx = 0; bx < n[0]; bx++) {
      const o0 = ox + BR * bx + D0 * (oy + BR * by) + D01 * (oz + BR * bz);
      let mnA = Infinity;
      const s0 = dist[o0];
      for (let k = 0; k < 8; k++) for (let j = 0; j < 8; j++) {
        const o = o0 + D0 * j + D01 * k;
        for (let i = 0; i < 8; i++) { const a = Math.abs(dist[o + i]); if (a < mnA) mnA = a; }
      }
      const e = 2 * (f.indOff + (b0[0] + bx) + nb[0] * ((b0[1] + by) + nb[1] * (b0[2] + bz)));
      if (mnA >= keep) {
        // far brick: conservative constant. In a chunk the nearest triangle may lie beyond the apron, so cap with
        // the coarse whole-mesh bake (minus the brick's half diagonal).
        let m = mnA - slack;
        if (coarse) m = Math.max(0.25 * h, Math.min(m, coarse(b0[0] + bx + .5, b0[1] + by + .5, b0[2] + bz + .5) - 0.87 * B));
        ind.a[e] = -1; ind.a[e + 1] = (s0 < 0 ? -1 : 1) * m; continue;
      }
      const b = nBricks++; f.bricks++;
      poolG.reserve(1024); poolC.reserve(512);
      const gB = poolG.n, cB = poolC.n; poolG.n += 1024; poolC.n += 512;
      for (let k = 0; k < 8; k++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
        const o = o0 + i + D0 * j + D01 * k, s = i + 8 * (j + 8 * k), d = dist[o];
        const gm = mat[o];
        let li = f.localOf.get(gm);
        if (li === undefined) { li = Math.min(255, f.mats.length); if (f.mats.length < 256) { f.localOf.set(gm, li); f.mats.push(gm); } }
        poolG.a[gB + 2 * s] = Math.max(0, Math.min(255, Math.round(d * encS + 127.5)));
        poolG.a[gB + 2 * s + 1] = li;
        poolC.a[cB + s] = Math.max(-32767, Math.min(32767, Math.round(d * cpuS)));
      }
      ind.a[e] = b; ind.a[e + 1] = 0;
    }
    stats.compressMs += performance.now() - t1;
  }

  // CPU sample of field f at local (x,y,z): as the GLSL fieldD, but from the Int16 copy and with the corner lattice
  // (trilinear, sign of the brick) instead of the per-brick constant in far bricks.
  function sample(f, x, y, z) {
    const h = f.h, E = f.ext;
    let lx = x - f.min[0], ly = y - f.min[1], lz = z - f.min[2], o2 = 0, t;
    if (lx < 0) { o2 += lx * lx; lx = 0; } else if (lx > E[0]) { t = lx - E[0]; o2 += t * t; lx = E[0]; }
    if (ly < 0) { o2 += ly * ly; ly = 0; } else if (ly > E[1]) { t = ly - E[1]; o2 += t * t; ly = E[1]; }
    if (lz < 0) { o2 += lz * lz; lz = 0; } else if (lz > E[2]) { t = lz - E[2]; o2 += t * t; lz = E[2]; }
    const inv = 1 / h, gx = lx * inv, gy = ly * inv, gz = lz * inv, nb = f.nb;
    let bx = (gx / BR) | 0, by = (gy / BR) | 0, bz = (gz / BR) | 0;
    if (bx >= nb[0]) bx = nb[0] - 1; if (by >= nb[1]) by = nb[1] - 1; if (bz >= nb[2]) bz = nb[2] - 1;
    const e = 2 * (f.indOff + bx + nb[0] * (by + nb[1] * bz));
    const bi = ind.a[e];
    let d;
    if (bi < 0) {
      const n0 = nb[0] + 1, n01 = n0 * (nb[1] + 1), C = corners.a, c = f.cOff + bx + n0 * by + n01 * bz;
      const tx = gx / BR - bx, ty = gy / BR - by, tz = gz / BR - bz;
      const v = (o) => Math.abs(C[c + o]);
      const c00 = v(0) + (v(1) - v(0)) * tx, c10 = v(n0) + (v(n0 + 1) - v(n0)) * tx;
      const c01 = v(n01) + (v(n01 + 1) - v(n01)) * tx, c11 = v(n01 + n0) + (v(n01 + n0 + 1) - v(n01 + n0)) * tx;
      const c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
      const k = ind.a[e + 1];
      d = (k < 0 ? -1 : 1) * Math.max(Math.abs(k), c0 + (c1 - c0) * tz);
    } else {
      const fx = gx - BR * bx, fy = gy - BR * by, fz = gz - BR * bz;
      let ix = fx | 0, iy = fy | 0, iz = fz | 0;
      if (ix > 6) ix = 6; if (iy > 6) iy = 6; if (iz > 6) iz = 6;
      const tx = fx - ix, ty = fy - iy, tz = fz - iz, A = poolC.a, i0 = bi * 512 + ix + 8 * iy + 64 * iz;
      const c00 = A[i0] + (A[i0 + 1] - A[i0]) * tx, c10 = A[i0 + 8] + (A[i0 + 9] - A[i0 + 8]) * tx;
      const c01 = A[i0 + 64] + (A[i0 + 65] - A[i0 + 64]) * tx, c11 = A[i0 + 72] + (A[i0 + 73] - A[i0 + 72]) * tx;
      const c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
      d = (c0 + (c1 - c0) * tz) * h / 256;
    }
    if (o2 > 0) { const o = Math.sqrt(o2); return Math.max(o, Math.abs(d) - o); }
    return d;
  }

  // instance: world-from-local R (row-major), t
  function addInstance(field, R, t, dynamic = false, tag) {
    const f = fields[field];
    const inst = { field, R: R.slice(), t: t.slice(), inv: invRigid(R, t), box: worldBox(R, t, f.lo, f.hi), dynamic, tag };
    instances.push(inst);
    return instances.length - 1;
  }
  function setPose(i, R, t) {
    const inst = instances[i], f = fields[inst.field];
    inst.R = R.slice(); inst.t = t.slice(); inst.inv = invRigid(R, t); inst.box = worldBox(R, t, f.lo, f.hi);
  }
  // world-space value of instance i at p
  function instValue(inst, x, y, z) {
    const m = inst.inv;
    return sample(fields[inst.field], m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11]);
  }

  // ---- WebGPU packing (proto-webgpu addition; upload(gl)/bind() below are unused here) ----
  // Same data as upload(): pool = RG8 bytes of a (64·8) × (PY·8) × (PZ·8) volume; data = vec4 array with regions
  // instances (4 each, at 0), fields (3 each), material map (4 ids per vec4), indirection (2 entries per vec4).
  // off = vec4 offsets of the regions (relative to the start of data).
  function pack() {
    const n = Math.max(1, nBricks), PY = Math.min(64, Math.ceil(n / PX)), PZ = Math.ceil(n / (PX * PY));
    const dims = [PX * 8, PY * 8, PZ * 8], sx = dims[0] * 2, sxy = dims[0] * dims[1] * 2;
    const pool = new Uint8Array(sxy * dims[2]);
    for (let b = 0; b < nBricks; b++) {
      const bxx = b % PX, byy = ((b / PX) | 0) % PY, bz = (b / (PX * PY)) | 0, src = b * 1024;
      for (let k = 0; k < 8; k++) for (let j = 0; j < 8; j++)
        pool.set(poolG.a.subarray(src + 16 * (j + 8 * k), src + 16 * (j + 8 * k) + 16), (bz * 8 + k) * sxy + (byy * 8 + j) * sx + bxx * 16);
    }
    const instN = Math.max(1, instances.length) * 4, fieldN = Math.max(1, fields.length) * 3;
    const matN = Math.max(1, Math.ceil(matMap.length / 4)), indN = Math.max(1, Math.ceil(ind.n / 4));
    const off = [0, instN, instN + fieldN, instN + fieldN + matN];
    const data = new Float32Array((off[3] + indN) * 4);
    instances.forEach((_, i) => writeInst(data, i));
    fields.forEach((f, i) => data.set([...f.min, f.h, ...f.nb, f.indOff, f.matBase, ENC * f.h, 0, 0], (off[1] + 3 * i) * 4));
    data.set(matMap, off[2] * 4);
    data.set(ind.view(), off[3] * 4);
    gpu = { poolDims: dims, PY, data, off, gpuMB: (pool.byteLength + data.byteLength) / 1048576 };
    return { pool, dims, PY, data, off };
  }

  // ---- GPU upload ----
  let gpu = null;
  function upload(gl) {
    // pool
    const n = Math.max(1, nBricks), PY = Math.min(64, Math.ceil(n / PX)), PZ = Math.ceil(n / (PX * PY));
    const dims = [PX * 8, PY * 8, PZ * 8];
    const pool = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, pool);
    gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RG8, ...dims);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const slab = new Uint8Array(dims[0] * dims[1] * 8 * 2), sx = dims[0] * 2, sxy = dims[0] * dims[1] * 2;
    for (let bz = 0; bz < PZ; bz++) {
      slab.fill(0);
      for (let byy = 0; byy < PY; byy++) for (let bxx = 0; bxx < PX; bxx++) {
        const b = bxx + PX * (byy + PY * bz);
        if (b >= nBricks) continue;
        const src = b * 1024;
        for (let k = 0; k < 8; k++) for (let j = 0; j < 8; j++) {
          const d = k * sxy + (byy * 8 + j) * sx + bxx * 16;
          slab.set(poolG.a.subarray(src + 16 * (j + 8 * k), src + 16 * (j + 8 * k) + 16), d);
        }
      }
      gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, bz * 8, dims[0], dims[1], 8, gl.RG, gl.UNSIGNED_BYTE, slab);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    // data texture
    const rowsOf = texels => Math.ceil(Math.max(1, texels) / TW);
    const instOff = 0, instRows = rowsOf(instances.length * 4);
    const fieldOff = instRows * TW, fieldRows = rowsOf(fields.length * 3);
    const matOff = fieldOff + fieldRows * TW, matRows = rowsOf(Math.ceil(matMap.length / 4));
    const indOff = matOff + matRows * TW, indRows = rowsOf(Math.ceil(ind.n / 4));
    const H = instRows + fieldRows + matRows + indRows;
    const maxH = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (H > maxH) throw new Error(`fields: data texture needs ${H} rows (> ${maxH})`);
    const data = new Float32Array(TW * H * 4);
    instances.forEach((inst, i) => writeInst(data, i));
    fields.forEach((f, i) => {
      const o = (fieldOff + 3 * i) * 4;
      data.set([...f.min, f.h, ...f.nb, f.indOff, f.matBase, ENC * f.h, 0, 0], o);
    });
    data.set(matMap, matOff * 4);
    data.set(ind.view(), indOff * 4);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TW, H, 0, gl.RGBA, gl.FLOAT, data);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    gpu = { pool, poolDims: dims, PY, tex, data, off: [instOff, fieldOff, matOff, indOff], H,
      gpuMB: (dims[0] * dims[1] * dims[2] * 2 + TW * H * 16) / 1048576 };
    return gpu;
  }
  function writeInst(data, i) {
    const inst = instances[i], o = i * 16;
    data.set(inst.inv, o); data[o + 12] = inst.field; data[o + 13] = 0; data[o + 14] = 0; data[o + 15] = 0;
  }
  // re-upload the texels of instances [i0, i1)
  function uploadInstances(gl, i0, i1) {
    if (!gpu || i1 <= i0) return;
    for (let i = i0; i < i1; i++) writeInst(gpu.data, i);
    const r0 = (i0 * 4 / TW) | 0, r1 = ((i1 * 4 - 1) / TW) | 0;
    gl.bindTexture(gl.TEXTURE_2D, gpu.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, r0, TW, r1 - r0 + 1, gl.RGBA, gl.FLOAT, gpu.data, r0 * TW * 4);
  }
  // Texture units are the caller's choice.
  function bind(gl, prog, U, unitPool, unitData) {
    gl.activeTexture(gl.TEXTURE0 + unitPool); gl.bindTexture(gl.TEXTURE_3D, gpu.pool);
    gl.uniform1i(U(gl, prog, 'uFPool'), unitPool);
    gl.activeTexture(gl.TEXTURE0 + unitData); gl.bindTexture(gl.TEXTURE_2D, gpu.tex);
    gl.uniform1i(U(gl, prog, 'uFData'), unitData);
    gl.uniform4iv(U(gl, prog, 'uFOff'), gpu.off);
    gl.uniform3f(U(gl, prog, 'uFPoolInv'), 1 / gpu.poolDims[0], 1 / gpu.poolDims[1], 1 / gpu.poolDims[2]);
    gl.uniform1i(U(gl, prog, 'uFPY'), gpu.PY);
  }
  const mem = () => ({ bricks: nBricks, poolGpuMB: +(nBricks * 1024 / 1048576).toFixed(1), poolCpuMB: +((nBricks * 1024 + corners.n * 4) / 1048576).toFixed(1),
    indEntries: ind.n / 2, indMB: +(ind.n * 4 / 1048576).toFixed(1) });

  return { fields, instances, addMesh, addInstance, setPose, sample, instValue, upload, uploadInstances, bind, stats, mem, pack, writeInst,
    get gpu() { return gpu; } };
}

// GLSL: sample field f at local q -> distance; mc = (pool texel of the nearest sample, material base) for fieldMat().
export const FIELD_GLSL = `
uniform highp sampler3D uFPool; uniform highp sampler2D uFData; uniform ivec4 uFOff; uniform vec3 uFPoolInv; uniform int uFPY;
vec4 fdat(int i){ return texelFetch(uFData, ivec2(i&${TW - 1}, i>>12), 0); }
float fieldD(int f, vec3 q, out ivec4 mc){
  int fo=uFOff.y+3*f; vec4 a=fdat(fo), b=fdat(fo+1), c=fdat(fo+2);
  float h=a.w; ivec3 nb=ivec3(b.xyz); vec3 ext=vec3(nb)*(${BR}.*h);
  vec3 l=clamp(q-a.xyz, vec3(0), ext); float o=length(q-a.xyz-l);
  vec3 g=l/h; ivec3 bi=min(ivec3(g*(1./${BR}.)), nb-1);
  int e=int(b.w)+bi.x+nb.x*(bi.y+nb.y*bi.z);
  vec4 ie=fdat(uFOff.w+(e>>1)); vec2 en=(e&1)==0?ie.xy:ie.zw;
  float d;
  if(en.x<0.){ d=en.y; mc=ivec4(-1,0,0,int(c.x)); }
  else{
    int pb=int(en.x); ivec3 base=ivec3(pb&${PX - 1}, (pb>>6)%uFPY, pb/(${PX}*uFPY))*8;
    vec3 lf=g-vec3(bi*${BR});
    d=(textureLod(uFPool,(vec3(base)+lf+.5)*uFPoolInv,0.).r*2.-1.)*c.y;
    mc=ivec4(base+ivec3(lf+.5), int(c.x));
  }
  return o>0. ? max(o, abs(d)-o) : d;
}
float fieldMat(ivec4 mc){
  int li=mc.x<0 ? 0 : int(texelFetch(uFPool, mc.xyz, 0).g*255.+.5);
  int k=mc.w+li; return fdat(uFOff.z+(k>>2))[k&3];
}
// instance i: (local point, field)
int instLocal(int i, vec3 p, out vec3 q){
  int o=uFOff.x+4*i; vec4 r0=fdat(o), r1=fdat(o+1), r2=fdat(o+2);
  q=vec3(dot(r0.xyz,p)+r0.w, dot(r1.xyz,p)+r1.w, dot(r2.xyz,p)+r2.w);
  return int(fdat(o+3).x);
}
`;

// ---- WGSL (proto-webgpu) ----------------------------------------------------------------------------------------
// Field resources in the world bind group: binding 2 = sdf sampler, 3 = sdfMat (material table, then the field data
// vec4s: fOff = absolute vec4 offsets of the regions), 10 = brick pool (rg8unorm 3D), 11 = SdfX uniform (shared
// with the clipmap levels and the mesh-mover block, see sdf.js).
export const FIELD_DECL_WGSL = /* wgsl */`
struct SdfX { fOff: vec4i, poolInv: vec4f, clip: vec4f, lv: array<vec4f, 8>, mv: array<vec4f, 40> }
@group(0) @binding(2) var sdfSamp: sampler;
@group(0) @binding(3) var<storage, read> sdfMat: array<vec4f>;
@group(0) @binding(10) var fPool: texture_3d<f32>;
@group(0) @binding(11) var<uniform> SX: SdfX;
`;
export const FIELD_WGSL = /* wgsl */`
fn fdat(i: i32) -> vec4f { return sdfMat[i]; }
fn fieldD(f: i32, q: vec3f, mc: ptr<function, vec4i>) -> f32 {
  let fo = SX.fOff.y + 3 * f; let a = fdat(fo); let b = fdat(fo + 1); let c = fdat(fo + 2);
  let h = a.w; let nb = vec3i(b.xyz); let ext = vec3f(nb) * (${BR}. * h);
  let l = clamp(q - a.xyz, vec3f(0.), ext); let o = length(q - a.xyz - l);
  let g = l / h; let bi = min(vec3i(g * (1. / ${BR}.)), nb - 1);
  let e = i32(b.w) + bi.x + nb.x * (bi.y + nb.y * bi.z);
  let ie = fdat(SX.fOff.w + (e >> 1u)); let en = select(ie.zw, ie.xy, (e & 1) == 0);
  var d: f32;
  if (en.x < 0.) { d = en.y; *mc = vec4i(-1, 0, 0, i32(c.x)); }
  else {
    let pb = i32(en.x); let PY = i32(SX.poolInv.w);
    let base = vec3i(pb & ${PX - 1}, (pb >> 6u) % PY, pb / (${PX} * PY)) * 8;
    let lf = g - vec3f(bi * ${BR});
    d = (textureSampleLevel(fPool, sdfSamp, (vec3f(base) + lf + .5) * SX.poolInv.xyz, 0.).r * 2. - 1.) * c.y;
    *mc = vec4i(base + vec3i(lf + .5), i32(c.x));
  }
  return select(d, max(o, abs(d) - o), o > 0.);
}
fn fieldMat(mc: vec4i) -> f32 {
  var li = 0;
  if (mc.x >= 0) { li = i32(textureLoad(fPool, mc.xyz, 0).g * 255. + .5); }
  let k = mc.w + li; return fdat(SX.fOff.z + (k >> 2u))[k & 3];
}
// instance i: (local point, field)
fn instLocal(i: i32, p: vec3f, q: ptr<function, vec3f>) -> i32 {
  let o = SX.fOff.x + 4 * i; let r0 = fdat(o); let r1 = fdat(o + 1); let r2 = fdat(o + 2);
  *q = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
  return i32(fdat(o + 3).x);
}
`;

// ---- BVH over boxes (instances) -----------------------------------------------------------------------------------
// boxes: [{min,max}] -> { overlap(min, max, cb(i)), nearest(x,y,z, value(i) -> number, best0) }
export function buildBvh(boxes) {
  const n = boxes.length, items = new Int32Array(n).map((_, i) => i);
  const cen = boxes.map(b => b.min.map((v, a) => (v + b.max[a]) / 2));
  const bmin = [], bmax = [], left = [], right = [], start = [], count = [];
  function build1(lo, hi) {
    const id = bmin.length; bmin.push(null); bmax.push(null); left.push(-1); right.push(-1); start.push(lo); count.push(hi - lo);
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity], cmn = [...mn], cmx = [...mx];
    for (let k = lo; k < hi; k++) {
      const b = boxes[items[k]], c = cen[items[k]];
      for (let a = 0; a < 3; a++) {
        mn[a] = Math.min(mn[a], b.min[a]); mx[a] = Math.max(mx[a], b.max[a]);
        cmn[a] = Math.min(cmn[a], c[a]); cmx[a] = Math.max(cmx[a], c[a]);
      }
    }
    bmin[id] = mn; bmax[id] = mx;
    if (hi - lo <= 4) return id;
    const ax = [0, 1, 2].reduce((m, a) => cmx[a] - cmn[a] > cmx[m] - cmn[m] ? a : m, 0);
    const sub = Array.from(items.subarray(lo, hi)).sort((p, q) => cen[p][ax] - cen[q][ax]);
    items.set(sub, lo);
    const mid = (lo + hi) >> 1;
    const l = build1(lo, mid), r = build1(mid, hi);
    left[id] = l; right[id] = r;
    return id;
  }
  if (n) build1(0, n);
  const N = bmin.length, BB = new Float64Array(N * 6), L = Int32Array.from(left), Rr = Int32Array.from(right), S = Int32Array.from(start), C = Int32Array.from(count);
  for (let i = 0; i < N; i++) { BB.set(bmin[i], 6 * i); BB.set(bmax[i], 6 * i + 3); }
  const stack = new Int32Array(128);
  function overlap(mn, mx, cb) {
    if (!n) return;
    let sp = 0; stack[sp++] = 0;
    while (sp) {
      const k = stack[--sp], o = 6 * k;
      if (BB[o] > mx[0] || BB[o + 1] > mx[1] || BB[o + 2] > mx[2] || BB[o + 3] < mn[0] || BB[o + 4] < mn[1] || BB[o + 5] < mn[2]) continue;
      if (L[k] < 0) {
        for (let j = S[k]; j < S[k] + C[k]; j++) {
          const b = boxes[items[j]];
          if (b.min[0] > mx[0] || b.min[1] > mx[1] || b.min[2] > mx[2] || b.max[0] < mn[0] || b.max[1] < mn[1] || b.max[2] < mn[2]) continue;
          cb(items[j]);
        }
      } else { stack[sp++] = L[k]; stack[sp++] = Rr[k]; }
    }
  }
  const boxD2 = (o, x, y, z) => {
    const dx = Math.max(BB[o] - x, 0, x - BB[o + 3]), dy = Math.max(BB[o + 1] - y, 0, y - BB[o + 4]), dz = Math.max(BB[o + 2] - z, 0, z - BB[o + 5]);
    return dx * dx + dy * dy + dz * dz;
  };
  // min over items of value(i), pruning boxes farther than the current best (values must be ≥ box distance)
  function nearest(x, y, z, value, best = Infinity) {
    if (!n) return best;
    let sp = 0; stack[sp++] = 0;
    while (sp) {
      const k = stack[--sp];
      const d2 = boxD2(6 * k, x, y, z);
      if (best <= 0 || d2 >= best * best) continue;
      if (L[k] < 0) {
        for (let j = S[k]; j < S[k] + C[k]; j++) { const v = value(items[j]); if (v < best) best = v; }
      } else {
        const a = L[k], b = Rr[k], da = boxD2(6 * a, x, y, z), db = boxD2(6 * b, x, y, z);
        if (da < db) { stack[sp++] = b; stack[sp++] = a; } else { stack[sp++] = a; stack[sp++] = b; }
      }
    }
    return best;
  }
  return { overlap, nearest, nodes: N };
}
