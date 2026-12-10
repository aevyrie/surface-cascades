// Per-mesh signed distance fields (sparse bricks) + instances. Used by sdf.js 'clipmap' mode (and for mesh movers in
// every mesh mode). See INTERFACES.md "SDF provider" for the format; summary:
//
// Field = SDF of one triangle set in its own LOCAL frame, sampled on a vertex-centred lattice min + i·h. The lattice is
// cut into bricks of BR=7 intervals (8×8×8 samples, faces shared with the neighbour brick, so trilinear filtering
// inside one brick is seamless). Only "band" bricks (some sample with |d| < KEEP·h) are stored; every other brick
// keeps one conservative constant sign·(min|d| − 0.87h) in the indirection table. Outside the field box the value is
// max(o, |d(q)| − o) (o = distance to the box, q = nearest box point): a lower bound of the distance to the field's
// own triangles, never near zero where there is no geometry.
//   Meshes larger than NBMAX bricks along an axis are split into TILES (each tile is a field of its own over a
//   partition cell, holding the triangles that intersect the cell). Each tile's value is ≥ the true distance inside
//   its cell and a lower bound of its own set outside, so the min over all tiles is conservative and exact near
//   surfaces; no seams.
// Baking: mesh/bake.js per field (dense, local frame; sign by flood fill within the field box), then compressed into
// bricks on the CPU.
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
const NBMAX = 20;             // max bricks per axis per bake tile (dims 141³ max)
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
  const matMap = [];
  const instances = [];
  let nBricks = 0;
  const stats = { bakes: 0, bakeMs: 0, compressMs: 0, denseVoxels: 0, tiles: 0 };

  // src: { positions (local Float32Array xyz), indices, triMat (global material per tri), name }
  // opts: { h, outside: [[x,y,z] local], single: no tiling (h grows instead) }  -> [field indices]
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
    const B = BR * h;
    const fmin = mn.map((v, a) => (v + mx[a]) / 2 - nb[a] * B / 2);
    // tiles: partition of the brick lattice
    const ta = nb.map(n => Math.ceil(n / NBMAX)), tb = nb.map((n, a) => Math.ceil(n / ta[a]));
    const nTiles = ta[0] * ta[1] * ta[2];
    let lists;
    if (nTiles === 1) lists = [null];
    else {
      lists = Array.from({ length: nTiles }, () => []);
      const eps = 0.5 * h;
      for (let k = 0; k < nT; k++) {
        const r = [0, 0, 0, 0, 0, 0];
        for (let a = 0; a < 3; a++) {
          const v0 = P[I[3 * k] * 3 + a], v1 = P[I[3 * k + 1] * 3 + a], v2 = P[I[3 * k + 2] * 3 + a];
          const lo = (Math.min(v0, v1, v2) - eps - fmin[a]) / (tb[a] * B), hi = (Math.max(v0, v1, v2) + eps - fmin[a]) / (tb[a] * B);
          r[a] = Math.max(0, Math.floor(lo)); r[3 + a] = Math.min(ta[a] - 1, Math.floor(hi));
        }
        for (let z = r[2]; z <= r[5]; z++) for (let y = r[1]; y <= r[4]; y++) for (let x = r[0]; x <= r[3]; x++)
          lists[x + ta[0] * (y + ta[1] * z)].push(k);
      }
    }
    const out = [];
    for (let tz = 0; tz < ta[2]; tz++) for (let ty = 0; ty < ta[1]; ty++) for (let tx = 0; tx < ta[0]; tx++) {
      const list = lists[tx + ta[0] * (ty + ta[1] * tz)];
      if (list && !list.length) continue;
      const t3 = [tx, ty, tz];
      const b0 = t3.map((t, a) => t * tb[a]), nbt = t3.map((t, a) => Math.min(nb[a], (t + 1) * tb[a]) - b0[a]);
      if (nbt.some(n => n <= 0)) continue;
      const tmin = fmin.map((v, a) => v + b0[a] * B);
      const f = bakeTile(gl, src, list, tmin, h, nbt, opts.outside || [], nTiles > 1);
      if (f >= 0) out.push(f);
    }
    if (nTiles > 1) stats.tiles += out.length;
    return out;
  }

  function bakeTile(gl, src, list, tmin, h, nb, outside, cut) {
    // compact sub-mesh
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
    const dims = nb.map(n => n * BR + 1);
    const grid = { min: tmin.map(v => v - h / 2), h, dims };
    const t0 = performance.now();
    const r = bakeMesh(gl, { positions, indices, triMat }, grid, { outside, sync: false });
    const t1 = performance.now();
    stats.bakes++; stats.bakeMs += t1 - t0; stats.denseVoxels += dims[0] * dims[1] * dims[2];
    const { dist, mat } = r;
    const D0 = dims[0], D01 = dims[0] * dims[1];
    const nbb = nb[0] * nb[1] * nb[2];
    const indOff = ind.n / 2;
    ind.reserve(2 * nbb);
    const localOf = new Map(), mats = [];
    const keep = KEEP * h, slack = 0.87 * h, encS = 127.5 / (ENC * h), cpuS = 256 / h;
    let kept = 0;
    for (let bz = 0; bz < nb[2]; bz++) for (let by = 0; by < nb[1]; by++) for (let bx = 0; bx < nb[0]; bx++) {
      const o0 = BR * bx + D0 * BR * by + D01 * BR * bz;
      let mnA = Infinity, s0 = dist[o0];
      for (let k = 0; k < 8; k++) for (let j = 0; j < 8; j++) {
        const o = o0 + D0 * j + D01 * k;
        for (let i = 0; i < 8; i++) { const a = Math.abs(dist[o + i]); if (a < mnA) mnA = a; }
      }
      const e = ind.n; ind.n += 2;
      if (mnA >= keep) { ind.a[e] = -1; ind.a[e + 1] = (s0 < 0 ? -1 : 1) * (mnA - slack); continue; }
      const b = nBricks++; kept++;
      poolG.reserve(1024); poolC.reserve(512);
      const gB = poolG.n, cB = poolC.n; poolG.n += 1024; poolC.n += 512;
      for (let k = 0; k < 8; k++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
        const o = o0 + i + D0 * j + D01 * k, s = i + 8 * (j + 8 * k), d = dist[o];
        const gm = mat[o];
        let li = localOf.get(gm);
        if (li === undefined) { li = Math.min(255, mats.length); if (mats.length < 256) { localOf.set(gm, li); mats.push(gm); } }
        poolG.a[gB + 2 * s] = Math.max(0, Math.min(255, Math.round(d * encS + 127.5)));
        poolG.a[gB + 2 * s + 1] = li;
        poolC.a[cB + s] = Math.max(-32767, Math.min(32767, Math.round(d * cpuS)));
      }
      ind.a[e] = b; ind.a[e + 1] = 0;
    }
    if (!mats.length) mats.push(src.triMat ? src.triMat[0] : 0);
    const matBase = matMap.length; matMap.push(...mats);
    stats.compressMs += performance.now() - t1;
    const ext = nb.map(n => n * BR * h);
    fields.push({ name: src.name, min: tmin, h, nb, ext, indOff, matBase, nMat: mats.length, bricks: kept, cut,
      lo: tmin, hi: tmin.map((v, a) => v + ext[a]) });
    return fields.length - 1;
  }

  // CPU sample of field f at local (x,y,z): same as the GLSL fieldD (but from the Int16 copy).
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
    if (bi < 0) d = ind.a[e + 1];
    else {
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
  const mem = () => ({ bricks: nBricks, poolGpuMB: +(nBricks * 1024 / 1048576).toFixed(1), poolCpuMB: +(nBricks * 1024 / 1048576).toFixed(1),
    indEntries: ind.n / 2, indMB: +(ind.n * 4 / 1048576).toFixed(1) });

  return { fields, instances, addMesh, addInstance, setPose, sample, instValue, upload, uploadInstances, bind, stats, mem,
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
    d=(texture(uFPool,(vec3(base)+lf+.5)*uFPoolInv).r*2.-1.)*c.y;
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
