// SDF provider (WebGPU port of proto/sdf.js v3: baked static field, clipmap mode, mesh movers).
//
//   The static scene is baked once into a 3D texture (rg16float: signed distance, material id; linear filtering)
//   covering scene.bounds plus a 2-voxel margin. map() = baked static ∪ analytic sceneDynamic.
//   - Analytic scenes: a compute pass evaluates sceneStatic() per voxel into a storage buffer (vec2f per voxel),
//     which is read back once: the CPU keeps the distance channel for sdf() (snapper/linker) and uploads the
//     rg16float runtime volume with writeTexture.
//   - Mesh scenes: the WebGL2 mesh bake (mesh/bake.js, copied from proto/) runs in an offscreen WebGL2 context;
//     its CPU result is uploaded the same way. (Porting the JFA bake to WGSL compute is a TODO.)
//
//   - Clipmap mode (?sdf=clipmap, mesh scenes): per-mesh sparse-brick fields (mesh/fields.js, baked with the same
//     WebGL2 bake) composited into camera-centred toroidal clipmaps by a compute pass (mesh/clipmap.js).
//   - Mesh movers (scene.movers entries with `mesh`): one field per distinct mesh, evaluated directly by
//     sdfMeshMovers(p) (scenes call it from sceneDynamic); in clipmap mode with ?sdfMovers=clip (default) they are
//     also composited into the clipmap and sdfInMap stops map() counting them twice.
//
// Options as in proto/: scene.sdfMode / ?sdf= 'baked' | 'hybrid' | 'analytic' | 'clipmap', scene.sdfVoxel,
// scene.sdfRes / ?sdfRes=, scene.sdfClip { voxel, meshVoxel, levels, movers } / ?clipVoxel= ?meshVoxel= ?clipLevels=
// ?sdfMovers=clip|direct.
//
// API: async createSdf(gpu, scene) -> { wgsl, sdf, entries, info, grid, mesh, update }
//   wgsl:    defines map(p) -> vec2f, mapD(p) -> f32, calcN(p) -> vec3f, trace(ro, rd, tmin, tmax) -> f32 (-1 = miss),
//            sdfMeshMovers(p) -> vec2f, plus sdfBaked(p) / sdfMeshMaterial(id) -> Mat for mesh scenes.
//            Uses @group(0) bindings 1..4, 10, 11.
//   entries: GPUBindGroupEntry[] for @group(0) bindings 1..4, 10, 11 (replaces bind(gl, prog)).
//   update(enc, state, perf): per frame, before the solver (proto: sdf.update(state)): mesh-mover poses, clipmap
//            scroll + recomposite (compute pass 'sdf update', timestamped). Returns the clipmap frame stats or null.
import { shader, layout, uniform, CS, halfArray } from './gpu.js';
import { createFieldLib, FIELD_DECL_WGSL, FIELD_WGSL, decompose } from './mesh/fields.js';
import { createClipmap, CLIP_WGSL, CLIP_N } from './mesh/clipmap.js';

const MAXMV = 8;        // mesh movers evaluated directly by sdfMeshMovers()
const ID3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

const ANALYTIC_WGSL = /* wgsl */`
fn map(p: vec3f) -> vec2f { return opU(sceneStatic(p), sceneDynamic(p)); }
fn mapD(p: vec3f) -> f32 { return map(p).x; }
fn calcN(p: vec3f) -> vec3f {
  let e = vec2f(.002, 0.);
  return normalize(vec3f(map(p + e.xyy).x - map(p - e.xyy).x, map(p + e.yxy).x - map(p - e.yxy).x, map(p + e.yyx).x - map(p - e.yyx).x));
}
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
  var t = tmin;
  for (var i = 0; i < 128; i++) {
    let d = map(ro + rd * t).x;
    if (d < .002) { return t; }
    t += d; if (t > tmax) { return -1.; }
  }
  return t;   // step budget exhausted (grazing ray): report a hit rather than leak sky
}
`;

// Bindings 1..4, 10, 11 are declared for every mode (dummies where unused) so all layouts match.
// SX (binding 11, see mesh/fields.js): fOff field-data offsets, poolInv, clip = (levels, cap, mesh movers, movers in
// clip), lv = clip levels, mv = mesh-mover block (5 vec4 each: local-from-world rows, (centre, radius), (field, mat)).
const BINDINGS_WGSL = /* wgsl */`
struct SdfU { mn: vec4f, ext: vec4f, dims: vec4i }   // mn.w = voxel size h
@group(0) @binding(1) var sdfVol: texture_3d<f32>;
@group(0) @binding(4) var<uniform> SD: SdfU;
${FIELD_DECL_WGSL}${FIELD_WGSL}
// Mesh movers, evaluated directly from their fields (primary visibility in sceneDynamic; also map() in baked mode).
// In clipmap mode with movers in the clipmap, map() sets sdfInMap so they are not counted twice.
var<private> sdfInMap: bool = false;
fn sdfMeshMovers(p: vec3f) -> vec2f {
  var r = vec2f(1e9, -1.);
  if (sdfInMap && SX.clip.w > .5) { return r; }
  let n = i32(SX.clip.z);
  for (var i = 0; i < ${MAXMV}; i++) {
    if (i >= n) { break; }
    let S = SX.mv[5 * i + 3]; let M = SX.mv[5 * i + 4];      // (world centre, radius; < 0 = off), (field, material)
    if (S.w < 0.) { continue; }
    let ds = length(p - S.xyz) - S.w;
    if (ds > .25) { if (ds < r.x) { r = vec2f(ds, M.y); } continue; }
    let r0 = SX.mv[5 * i]; let r1 = SX.mv[5 * i + 1]; let r2 = SX.mv[5 * i + 2];
    let q = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
    var mc: vec4i; let d = fieldD(i32(M.x), q, &mc);
    if (d < r.x) { r = vec2f(d, M.y); }
  }
  return r;
}
// mesh material table: 2 vec4 per material (albedo, rough), (emission, metal)
fn sdfMeshMaterial(id: f32) -> Mat {
  let i = i32(id + .5); let a = sdfMat[2 * i]; let b = sdfMat[2 * i + 1];
  return Mat(a.rgb, b.rgb, a.a, b.a);
}
`;

function bakedWgsl(mode) {
  const hybrid = mode === 'hybrid';
  return /* wgsl */`
// baked static distance; outside the voxel-centre box use a Lipschitz lower bound
fn sdfVolD(p: vec3f) -> f32 {
  let h = SD.mn.w; let mn = SD.mn.xyz;
  let q = clamp(p, mn + .5 * h, mn + SD.ext.xyz - .5 * h);
  let d = textureSampleLevel(sdfVol, sdfSamp, (q - mn) / SD.ext.xyz, 0.).r;
  let o = length(p - q);
  return select(d, select(max(o, d - o), d - o, d < 0.), o > 0.);   // solid at the volume edge stays solid outside it
}
// material id: of the 8 voxels around p, the one closest to a surface (smallest |d|)
fn sdfVolId(p: vec3f) -> f32 {
  let g = (p - SD.mn.xyz) / SD.mn.w - .5; let b = vec3i(floor(g));
  var best = 1e9; var id = 0.;
  for (var j = 0; j < 8; j++) {
    let c = clamp(b + vec3i(j & 1, (j >> 1) & 1, j >> 2), vec3i(0), SD.dims.xyz - 1);
    let v = textureLoad(sdfVol, c, 0).rg;
    if (abs(v.r) < best) { best = abs(v.r); id = v.g; }
  }
  return id;
}
fn sdfBaked(p: vec3f) -> vec2f { return vec2f(sdfVolD(p), sdfVolId(p)); }
fn sdfStaticD(p: vec3f) -> f32 {
  var d = sdfVolD(p);
  ${hybrid ? 'if (d < 2. * SD.mn.w) { d = sceneStatic(p).x; }' : ''}
  return d;
}
fn map(p: vec3f) -> vec2f { return opU(${hybrid ? 'sceneStatic(p)' : 'sdfBaked(p)'}, sceneDynamic(p)); }
fn mapD(p: vec3f) -> f32 { return min(sdfStaticD(p), sceneDynamic(p).x); }
fn calcN(p: vec3f) -> vec3f {
  let e = vec2f(${hybrid ? '.002' : 'max(.002, .35 * SD.mn.w)'}, 0.);
  return normalize(vec3f(mapD(p + e.xyy) - mapD(p - e.xyy), mapD(p + e.yxy) - mapD(p - e.yxy), mapD(p + e.yyx) - mapD(p - e.yyx)));
}
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
  var t = tmin;
  // grazing rays: near-surface steps floored at 1/8 voxel; running out of steps counts as a hit, never a miss.
  let hmin = .125 * SD.mn.w;
  for (var i = 0; i < 192; i++) {
    let d = mapD(ro + rd * t);
    if (d < .002) { return t; }
    t += max(d, min(hmin, d * 4.)); if (t > tmax) { return -1.; }
  }
  return t;
}
`;
}

const CLIPMAP_WGSL = CLIP_WGSL + /* wgsl */`
fn sdfBaked(p: vec3f) -> vec2f { var h: f32; var lv: i32; let d = clipDH(p, &h, &lv); return vec2f(d, clipId(p, lv)); }
fn map(p: vec3f) -> vec2f { sdfInMap = true; let r = opU(sdfBaked(p), sceneDynamic(p)); sdfInMap = false; return r; }
fn mapDH(p: vec3f, h: ptr<function, f32>) -> f32 {
  var lv: i32; sdfInMap = true; let d = min(clipDH(p, h, &lv), sceneDynamic(p).x); sdfInMap = false; return d;
}
fn mapD(p: vec3f) -> f32 { var h: f32; return mapDH(p, &h); }
fn calcN(p: vec3f) -> vec3f {
  var h: f32; mapDH(p, &h); let e = vec2f(max(.002, .35 * h), 0.);
  return normalize(vec3f(mapD(p + e.xyy) - mapD(p - e.xyy), mapD(p + e.yxy) - mapD(p - e.yxy), mapD(p + e.yyx) - mapD(p - e.yyx)));
}
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
  var t = tmin;
  // as the baked trace, with the near-surface step floor at 1/8 of the local clip level's voxel
  for (var i = 0; i < 192; i++) {
    var h: f32; let d = mapDH(ro + rd * t, &h);
    if (d < .002) { return t; }
    t += max(d, min(.125 * h, d * 4.)); if (t > tmax) { return -1.; }
  }
  return t;
}
`;

const BAKE_WGSL = /* wgsl */`
struct BakeU { mn: vec4f, dims: vec4u }
@group(1) @binding(0) var<uniform> B: BakeU;
@group(1) @binding(1) var<storage, read_write> bakeOut: array<vec2f>;
@compute @workgroup_size(4, 4, 4) fn bake(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= B.dims.xyz)) { return; }
  let p = B.mn.xyz + (vec3f(id) + .5) * B.mn.w;
  bakeOut[id.x + B.dims.x * (id.y + B.dims.y * id.z)] = sceneStatic(p);
}`;

function param(name) { try { return new URLSearchParams(location.search).get(name); } catch { return null; } }

function computeBounds(mesh, pad = 0.05) {
  const P = mesh.positions, mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) { const v = P[i + a]; if (v < mn[a]) mn[a] = v; if (v > mx[a]) mx[a] = v; }
  return { min: mn.map(v => v - pad), size: mx.map((v, a) => v - mn[a] + 2 * pad) };
}

function makeGrid(maxDim3, bounds, voxel, res) {
  const maxDim = Math.min(1023, maxDim3);
  const longest = Math.max(...bounds.size);
  let h = voxel || longest / res;
  const dimsFor = h => bounds.size.map(s => Math.ceil(s / h) + 4);
  while (Math.max(...dimsFor(h)) > maxDim) h *= 1.05;
  const dims = dimsFor(h);
  const min = bounds.min.map((m, a) => m - (dims[a] * h - bounds.size[a]) / 2);
  return { min, h, dims, ext: dims.map(d => d * h) };
}

// Trilinear CPU sampler over a Float32Array volume (same convention and out-of-box bound as the WGSL).
function cpuSampler(vol, grid) {
  const [nx, ny, nz] = grid.dims, sxy = nx * ny, inv = 1 / grid.h;
  const m0 = grid.min[0], m1 = grid.min[1], m2 = grid.min[2];
  return (x, y, z) => {
    let gx = (x - m0) * inv - .5, gy = (y - m1) * inv - .5, gz = (z - m2) * inv - .5;
    let o = 0;
    if (gx < 0 || gy < 0 || gz < 0 || gx > nx - 1 || gy > ny - 1 || gz > nz - 1) {
      const cx = Math.min(Math.max(gx, 0), nx - 1), cy = Math.min(Math.max(gy, 0), ny - 1), cz = Math.min(Math.max(gz, 0), nz - 1);
      o = Math.hypot(gx - cx, gy - cy, gz - cz) * grid.h; gx = cx; gy = cy; gz = cz;
    }
    let ix = gx | 0, iy = gy | 0, iz = gz | 0;
    if (ix > nx - 2) ix = nx - 2; if (iy > ny - 2) iy = ny - 2; if (iz > nz - 2) iz = nz - 2;
    const fx = gx - ix, fy = gy - iy, fz = gz - iz;
    const i = ix + nx * iy + sxy * iz;
    const c00 = vol[i] + (vol[i + 1] - vol[i]) * fx;
    const c10 = vol[i + nx] + (vol[i + nx + 1] - vol[i + nx]) * fx;
    const c01 = vol[i + sxy] + (vol[i + sxy + 1] - vol[i + sxy]) * fx;
    const c11 = vol[i + sxy + nx] + (vol[i + sxy + nx + 1] - vol[i + sxy + nx]) * fx;
    const c0 = c00 + (c10 - c00) * fy, c1 = c01 + (c11 - c01) * fy;
    const d = c0 + (c1 - c0) * fz;
    return o > 0 ? (d < 0 ? d - o : Math.max(o, d - o)) : d;
  };
}

// Upload (dist, mat) as an rg16float 3D texture, in slabs to bound the temporary buffer.
function uploadVolume(device, grid, dist, mat) {
  const [nx, ny, nz] = grid.dims, sxy = nx * ny;
  const tex = device.createTexture({ size: [nx, ny, nz], dimension: '3d', format: 'rg16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: 'sdf volume' });
  const per = Math.max(1, Math.floor((16 << 20) / (sxy * 8)));
  const rg = new Float32Array(2 * sxy * per);
  for (let z0 = 0; z0 < nz; z0 += per) {
    const cnt = Math.min(per, nz - z0), o = z0 * sxy;
    for (let i = 0; i < cnt * sxy; i++) { rg[2 * i] = dist[o + i]; rg[2 * i + 1] = mat ? mat[o + i] : 0; }
    const h = halfArray(rg.subarray(0, 2 * cnt * sxy));
    device.queue.writeTexture({ texture: tex, origin: [0, 0, z0] }, h, { bytesPerRow: nx * 4, rowsPerImage: ny }, [nx, ny, cnt]);
  }
  return tex;
}

// Material table (2 vec4 per material), followed by `extra` vec4 data (field library, see mesh/fields.js).
function materialBuffer(device, materials, extra) {
  const n = Math.max(1, materials.length), d = new Float32Array(n * 8 + (extra ? extra.length : 0));
  if (extra) d.set(extra, n * 8);
  materials.forEach((m, i) => {
    d.set([...(m.albedo || [.7, .7, .7]), m.rough ?? 1], 8 * i);
    d.set([...(m.emission || [0, 0, 0]), m.metal ?? 0], 8 * i + 4);
  });
  const b = device.createBuffer({ size: d.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'sdf materials' });
  device.queue.writeBuffer(b, 0, d);
  return b;
}

// GPU bake of sceneStatic into a buffer, read back. Returns Float32Array (dist, id) interleaved.
async function bakeAnalytic(gpu, scene, grid) {
  const { device } = gpu;
  const [nx, ny, nz] = grid.dims, N = nx * ny * nz;
  const mod = await shader(device, scene.wgsl + BAKE_WGSL, 'sdf bake');
  const g0 = layout(device, [[0, CS, 'uniform']], 'bake frame');
  const g1 = layout(device, [[0, CS, 'uniform'], [1, CS, 'rw']], 'bake io');
  const pipe = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [g0, g1] }), compute: { module: mod, entryPoint: 'bake' } });
  // Frame uniform with lights off / time 0 (sceneStatic must not depend on it, but it may reference F).
  const frame = uniform(device, new Float32Array(12 + 8 * 8 + 32 * 4), 'bake frame');
  const bu = new ArrayBuffer(32); new Float32Array(bu, 0, 4).set([...grid.min, grid.h]); new Uint32Array(bu, 16, 4).set([nx, ny, nz, 0]);
  const bake = uniform(device, new Uint8Array(bu), 'bake params');
  const out = device.createBuffer({ size: N * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: 'bake out' });
  const read = device.createBuffer({ size: N * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'bake readback' });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, device.createBindGroup({ layout: g0, entries: [{ binding: 0, resource: { buffer: frame } }] }));
  pass.setBindGroup(1, device.createBindGroup({ layout: g1, entries: [{ binding: 0, resource: { buffer: bake } }, { binding: 1, resource: { buffer: out } }] }));
  pass.dispatchWorkgroups(Math.ceil(nx / 4), Math.ceil(ny / 4), Math.ceil(nz / 4));
  pass.end();
  enc.copyBufferToBuffer(out, 0, read, 0, N * 8);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const rg = new Float32Array(read.getMappedRange().slice(0));
  read.unmap(); read.destroy(); out.destroy(); frame.destroy(); bake.destroy();
  return rg;
}

// Mesh bake: reuse proto's WebGL2 bake in an offscreen context (CPU result), see header. One context for the page:
// mesh/bake.js caches its programs per module, so they must all belong to the same context.
let sharedGl = null;
async function offscreenGl() {
  if (!sharedGl || sharedGl.isContextLost()) {
    const { createGL } = await import('./gl.js');
    sharedGl = createGL(new OffscreenCanvas(1, 1));
  }
  return sharedGl;
}
async function bakeMeshViaWebGL(mesh, grid, outside) {
  const [gl, { bakeMesh }] = await Promise.all([offscreenGl(), import('./mesh/bake.js')]);
  return bakeMesh(gl, mesh, grid, { outside });
}

const resolve = async m => typeof m === 'function' ? m() : m;
const syncGl = gl => { const px = new Uint8Array(4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };

// Local copy of a part's triangles: positions R^T (p - t), indices remapped, global material per triangle.
function partSource(mesh, part, R, t) {
  const I = mesh.indices, P = mesh.positions, M = mesh.triMat, n = part.nTri, t0 = part.tri0;
  let lo = Infinity, hi = -1;
  for (let k = 3 * t0; k < 3 * (t0 + n); k++) { const v = I[k]; if (v < lo) lo = v; if (v > hi) hi = v; }
  const remap = new Int32Array(hi - lo + 1).fill(-1), pos = [];
  const idx = new Uint32Array(3 * n), tm = new Uint16Array(n);
  for (let k = 0; k < n; k++) {
    for (let v = 0; v < 3; v++) {
      const i = I[3 * (t0 + k) + v];
      let r = remap[i - lo];
      if (r < 0) {
        r = remap[i - lo] = pos.length / 3;
        const x = P[3 * i] - t[0], y = P[3 * i + 1] - t[1], z = P[3 * i + 2] - t[2];
        pos.push(R[0] * x + R[3] * y + R[6] * z, R[1] * x + R[4] * y + R[7] * z, R[2] * x + R[5] * y + R[8] * z);
      }
      idx[3 * k + v] = r;
    }
    tm[k] = M ? M[t0 + k] : 0;
  }
  return { name: part.name, positions: new Float32Array(pos), indices: idx, triMat: tm };
}
const toLocal = (R, t, p) => { const x = p[0] - t[0], y = p[1] - t[1], z = p[2] - t[2]; return [R[0] * x + R[3] * y + R[6] * z, R[1] * x + R[4] * y + R[7] * z, R[2] * x + R[5] * y + R[8] * z]; };
const extentOf = P => { const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) { mn[a] = Math.min(mn[a], P[i + a]); mx[a] = Math.max(mx[a], P[i + a]); }
  return { min: mn, max: mx, size: mx.map((v, a) => v - mn[a]) }; };

// Mesh movers: bake one field each (shared between movers with the same mesh object), dynamic instances first.
async function addMeshMovers(gl, lib, scene, hT) {
  const out = [], cache = new Map();
  for (const m of (scene.movers || []).filter(m => m.mesh)) {
    if (out.length >= MAXMV) { console.warn('sdf: more than', MAXMV, 'mesh movers; ignoring', m.name); continue; }
    const src = await resolve(m.mesh);
    let f = cache.get(src);
    const e = extentOf(src.positions);
    if (f === undefined) {
      const nT = src.indices.length / 3;
      const h = m.sdfVoxel || Math.min(hT, Math.max(hT / 4, Math.max(...e.size) / 24));
      [f] = lib.addMesh(gl, { name: m.name, positions: src.positions, indices: src.indices, triMat: new Uint16Array(nT).fill(m.mat ?? 0) }, { h, single: true });
      cache.set(src, f);
    }
    const inst = lib.addInstance(f, ID3, [0, 0, 0], true, m.name);
    m.sdf = (x, y, z) => lib.sample(lib.fields[f], x, y, z);     // local frame, for movers.js probes
    if (!m.bounds) m.bounds = { min: e.min, size: e.size };
    out.push({ m, f, inst, on: false, key: '' });
  }
  return out;
}

// Mover poses -> instances (+ the direct-evaluation block SX.mv). Returns moved [{old, now}] boxes.
function moverPoses(lib, movers, state, uni) {
  const moved = [];
  movers.forEach((mv, k) => {
    const p = mv.m.pose ? mv.m.pose(state) || {} : {};
    const on = p.on !== false, R = p.rot || ID3, t = p.pos || [0, 0, 0];
    const key = on + '|' + R.join() + '|' + t.join();
    const inst = lib.instances[mv.inst], f = lib.fields[mv.f];
    if (key !== mv.key) {
      const old = mv.on ? inst.box : null;
      lib.setPose(mv.inst, R, t);
      mv.on = on; mv.key = key;
      moved.push({ old, now: on ? lib.instances[mv.inst].box : null });
    }
    const I = lib.instances[mv.inst], c = f.lo.map((v, a) => (v + f.hi[a]) / 2), r = Math.hypot(...f.ext) / 2;
    const wc = [0, 1, 2].map(a => I.R[3 * a] * c[0] + I.R[3 * a + 1] * c[1] + I.R[3 * a + 2] * c[2] + I.t[a]);
    uni.set([...I.inv, ...wc, mv.on ? r : -1, mv.f, mv.m.mat ?? 0, 0, 0], 20 * k);
  });
  return moved;
}

// CPU sdf() over static instances (as proto): per-cell candidate lists answer |d| < R, else a BVH nearest query.
function cpuInstanceSdf(lib, statics, bvh, bounds) {
  const inst = statics.map(i => lib.instances[i]);
  const ext = Math.max(...bounds.size), C = Math.min(4, Math.max(0.25, ext / 128)), R = C;
  const gmin = bounds.min.map(v => v - R), dims = bounds.size.map(v => Math.ceil((v + 2 * R) / C));
  const cells = new Array(dims[0] * dims[1] * dims[2]);
  const val = (k, x, y, z) => lib.instValue(inst[k], x, y, z);
  return (x, y, z) => {
    const cx = Math.floor((x - gmin[0]) / C), cy = Math.floor((y - gmin[1]) / C), cz = Math.floor((z - gmin[2]) / C);
    let best = Infinity;
    if (cx >= 0 && cy >= 0 && cz >= 0 && cx < dims[0] && cy < dims[1] && cz < dims[2]) {
      const ci = cx + dims[0] * (cy + dims[1] * cz);
      let list = cells[ci];
      if (!list) {
        const a = [], mn = [gmin[0] + cx * C - R, gmin[1] + cy * C - R, gmin[2] + cz * C - R];
        bvh.overlap(mn, mn.map(v => v + C + 2 * R), k => a.push(k));
        list = cells[ci] = Int32Array.from(a);
      }
      best = R;
      for (let j = 0; j < list.length; j++) { const v = val(list[j], x, y, z); if (v < best) best = v; }
      if (best < R) return best;
    }
    return bvh.nearest(x, y, z, k => val(k, x, y, z));
  };
}

// GPU resources shared by every mode: material table (+ field data), brick pool, SX uniform; entries 1..4, 10, 11.
function sdfResources(device, materials, lib, volSampler) {
  const pk = lib ? lib.pack() : null;
  const base = 2 * Math.max(1, materials.length);
  const matBuf = materialBuffer(device, materials, pk?.data);
  const pdims = pk ? pk.dims : [1, 1, 1];
  const pool = device.createTexture({ size: pdims, dimension: '3d', format: 'rg8unorm', label: 'sdf field pool',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  if (pk) device.queue.writeTexture({ texture: pool }, pk.pool, { bytesPerRow: pdims[0] * 2, rowsPerImage: pdims[1] }, pdims);
  const sx = new ArrayBuffer(816), sxI = new Int32Array(sx), sxF = new Float32Array(sx);
  if (pk) { sxI.set(pk.off.map(o => o + base), 0); sxF.set([...pdims.map(v => 1 / v), pk.PY], 4); }
  const sxBuf = uniform(device, new Uint8Array(sx), 'sdf SX');
  const poolView = pool.createView({ dimension: '3d' });
  const fieldEntries = [{ binding: 2, resource: volSampler }, { binding: 3, resource: { buffer: matBuf } },
    { binding: 10, resource: poolView }, { binding: 11, resource: { buffer: sxBuf } }];
  return {
    pk, base, matBuf, sxBuf, fieldEntries, gpuMB: pk ? (pk.pool.byteLength + pk.data.byteLength) / 1048576 : 0,
    entries: (vol, sdfU) => [{ binding: 1, resource: vol.createView({ dimension: '3d' }) }, { binding: 4, resource: { buffer: sdfU } }, ...fieldEntries],
    setClip(lvData, n, cap, nMv, mvClip) {
      if (lvData) sxF.set(lvData, 12);
      sxF.set([n, cap, nMv, mvClip ? 1 : 0], 8);
      device.queue.writeBuffer(sxBuf, 0, sx, 0, 176);
    },
    setMovers(uni) { sxF.set(uni, 44); device.queue.writeBuffer(sxBuf, 176, sx, 176, 640); },
    // re-upload instance vec4s [i0, i1) after setPose
    writeInstances(i0, i1) {
      if (!pk || i1 <= i0) return;
      for (let i = i0; i < i1; i++) lib.writeInst(pk.data, i);
      device.queue.writeBuffer(matBuf, (base + 4 * i0) * 16, pk.data, i0 * 16, (i1 - i0) * 16);
    },
  };
}

function sdfUniform(device, grid) {
  const b = new ArrayBuffer(48);
  new Float32Array(b, 0, 8).set(grid ? [...grid.min, grid.h, ...grid.ext, 0] : [0, 0, 0, 1, 1, 1, 1, 0]);
  new Int32Array(b, 32, 4).set(grid ? [...grid.dims, 0] : [1, 1, 1, 0]);
  return uniform(device, new Uint8Array(b), 'sdf params');
}

async function createClipmapSdf(gpu, scene, mesh) {
  const { device } = gpu;
  const T0 = performance.now(), times = {};
  const B = scene.bounds, ext = Math.max(...B.size);
  const cfg = scene.sdfClip || {};
  const h0 = +(param('clipVoxel') || cfg.voxel || Math.max(0.01, ext / 512));
  const hT = +(param('meshVoxel') || cfg.meshVoxel || h0);
  let NL = +(param('clipLevels') || cfg.levels || 0);
  if (!NL) { NL = 1; while (NL < 8 && (CLIP_N / 2) * h0 * 2 ** (NL - 1) < ext) NL++; }
  const moverMode = param('sdfMovers') || cfg.movers || 'clip';
  const lib = createFieldLib();
  const gl = await offscreenGl();
  let t = performance.now(), movers, parts, partTris = 0, sharedHits = 0;
  {
    movers = await addMeshMovers(gl, lib, scene, hT);
    times.movers = Math.round(performance.now() - t); t = performance.now();
    parts = mesh.parts?.length ? mesh.parts : [{ name: 'mesh', tri0: 0, nTri: mesh.indices.length / 3, matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }];
    const outsideW = [...(mesh.outside || []), ...(scene.camera?.target ? [scene.camera.target] : [])];
    const shared = new Map();
    for (const part of parts) {
      if (!part.nTri) continue;
      const dec = decompose(part.matrix) || { R: ID3, t: [0, 0, 0], scale: [1, 1, 1] };
      const key = part.mesh !== undefined ? part.mesh + '|' + dec.scale.map(v => v.toFixed(5)).join() : null;
      let fs = key && shared.get(key);
      if (fs) sharedHits++;
      else {
        const src = partSource(mesh, part, dec.R, dec.t);
        const e = extentOf(src.positions);
        const h = Math.min(hT, Math.max(hT / 4, Math.max(...e.size) / 24));
        fs = lib.addMesh(gl, src, { h, outside: outsideW.map(p => toLocal(dec.R, dec.t, p)) });
        if (key) shared.set(key, fs);
        partTris += part.nTri;
      }
      for (const f of fs) lib.addInstance(f, dec.R, dec.t, false, part.name);
    }
    syncGl(gl);
  }
  times.fields = Math.round(performance.now() - t); t = performance.now();
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'clamp-to-edge' });
  const res = sdfResources(device, mesh.materials || [], lib, sampler);
  times.upload = Math.round(performance.now() - t); t = performance.now();
  const uni = new Float32Array(20 * MAXMV);
  const moved0 = moverPoses(lib, movers, { time: 0, lightOn: true }, uni);
  res.writeInstances(0, movers.length);
  res.setMovers(uni);
  const dynOf = () => movers.filter(m => m.on).map(m => ({ i: m.inst, box: lib.instances[m.inst].box }));
  const cam0 = scene.camera?.eye || scene.camera?.target || B.min.map((v, a) => v + B.size[a] / 2);
  const clip = await createClipmap(gpu, lib, res.fieldEntries, { h0, levels: NL, cam: cam0 });
  const clipMovers = moverMode === 'clip';
  if (clipMovers && movers.length) clip.update(null, null, cam0, moved0, dynOf());
  res.setClip(clip.levelData(), clip.NL, clip.cap, movers.length, clipMovers);
  await device.queue.onSubmittedWorkDone();
  times.clipInit = Math.round(performance.now() - t);
  const statics = lib.instances.map((_, i) => i).filter(i => !lib.instances[i].dynamic);
  const sdf = cpuInstanceSdf(lib, statics, clip.bvh, B);
  times.total = Math.round(performance.now() - T0);
  const grid = { h: h0, min: clip.window(0).min, dims: [CLIP_N, CLIP_N, CLIP_N], ext: [1, 1, 1].map(() => CLIP_N * h0) };
  const sdfU = sdfUniform(device, grid);
  const m = lib.mem();
  const info = {
    mode: 'clipmap', voxel: h0, meshVoxel: hT, levels: NL, clipRes: CLIP_N, clipFormat: clip.format,
    levelVoxels: clip.levels.map(l => +l.h.toFixed(4)), levelExtent: clip.levels.map(l => +(l.h * CLIP_N).toFixed(2)),
    parts: parts.length, sharedParts: sharedHits, fields: lib.fields.length, chunkedFields: lib.fields.filter(f => f.chunks > 1).length, bakes: lib.stats.bakes, instances: lib.instances.length,
    meshMovers: movers.length, moverMode, bricks: m.bricks, denseBakedVoxels: lib.stats.denseVoxels, partTris,
    gpuMB: +(clip.gpuMB + res.gpuMB).toFixed(1), gpuClipMB: +clip.gpuMB.toFixed(1), gpuFieldsMB: +res.gpuMB.toFixed(1),
    cpuMB: +(m.poolCpuMB + m.indMB).toFixed(1),
    bakeMs: { ...times, bakeGpu: Math.round(lib.stats.bakeMs), compress: Math.round(lib.stats.compressMs) },
  };
  console.log('sdf:', JSON.stringify(info));
  const api = {
    wgsl: BINDINGS_WGSL + CLIPMAP_WGSL, sdf, info, mesh, lib, clip, grid,
    entries: res.entries(clip.tex, sdfU),
    lastUpdate: null,
    // Per frame, before the solver: scroll the clipmaps to state.camPos, move mesh movers (refresh their regions).
    update(enc, state, perf) {
      const moved = moverPoses(lib, movers, state, uni);
      if (moved.length) { res.writeInstances(0, movers.length); }
      res.setMovers(uni);
      const cam = state.camPos || cam0;
      api.lastUpdate = clip.update(enc, perf, cam, clipMovers ? moved : [], clipMovers ? dynOf() : []);
      res.setClip(clip.levelData(), clip.NL, clip.cap, movers.length, clipMovers);
      grid.min = clip.window(0).min;
      return api.lastUpdate;
    },
  };
  globalThis.SDF = api;
  return api;
}

export async function createSdf(gpu, scene) {
  const { device } = gpu;
  let mesh = scene.mesh;
  if (typeof mesh === 'function') mesh = await mesh();
  else if (mesh && typeof mesh.then === 'function') mesh = await mesh;
  let mode = param('sdf') || scene.sdfMode || 'baked';
  if (mesh) { if (mode !== 'clipmap') mode = 'baked'; }
  else if (mode === 'clipmap') { console.log('sdf: clipmap mode needs a mesh scene; using baked'); mode = 'baked'; }
  if (mesh && !scene.bounds) scene.bounds = computeBounds(mesh);
  if (mode === 'clipmap') return createClipmapSdf(gpu, scene, mesh);

  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });

  if (mode === 'analytic') {
    console.log('sdf: analytic');
    const res = sdfResources(device, [], null, sampler);
    const dummy = device.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'rg16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    return { wgsl: BINDINGS_WGSL + ANALYTIC_WGSL, sdf: (x, y, z) => scene.sdf(x, y, z), entries: res.entries(dummy, sdfUniform(device, null)), info: { mode }, mesh: null };
  }

  const resN = +(param('sdfRes') || scene.sdfRes || (mesh ? 256 : 160));
  // scene.sdfBounds: optional bake region when solid geometry with openings (e.g. a window through a wall) extends
  // past scene.bounds; outside the volume solid stays solid, which would otherwise seal those openings.
  const grid = makeGrid(device.limits.maxTextureDimension3D, scene.sdfBounds || scene.bounds, param('sdfRes') ? 0 : scene.sdfVoxel, resN);
  const N = grid.dims[0] * grid.dims[1] * grid.dims[2];
  const t0 = performance.now();
  let dist, mat, times = {}, stats = {};
  if (mesh) {
    const outside = [...(mesh.outside || []), ...(scene.camera?.target ? [scene.camera.target] : [])];
    const r = await bakeMeshViaWebGL(mesh, grid, outside);
    dist = r.dist; mat = r.mat; times = r.times; stats = r.stats;
  } else {
    let t = performance.now();
    const rg = await bakeAnalytic(gpu, scene, grid);
    times.gpu = Math.round(performance.now() - t);
    dist = new Float32Array(N); mat = new Float32Array(N);
    for (let i = 0; i < N; i++) { dist[i] = rg[2 * i]; mat[i] = rg[2 * i + 1]; }
  }
  let t = performance.now();
  const vol = uploadVolume(device, grid, dist, mat);
  times.upload = Math.round(performance.now() - t);
  times.total = Math.round(performance.now() - t0);

  // mesh movers (mesh scenes): their own fields, evaluated directly by sdfMeshMovers()
  let lib = null, movers = [], uni = null;
  if (mesh && (scene.movers || []).some(m => m.mesh)) {
    lib = createFieldLib();
    const gl = await offscreenGl();
    movers = await addMeshMovers(gl, lib, scene, grid.h / 2); syncGl(gl);
    uni = new Float32Array(20 * MAXMV);
    moverPoses(lib, movers, { time: 0, lightOn: true }, uni);
  }
  const res = sdfResources(device, mesh?.materials || [], lib, sampler);
  if (lib) { res.writeInstances(0, movers.length); res.setMovers(uni); res.setClip(null, 0, 0, movers.length, false); }

  const info = {
    mode, voxel: +grid.h.toFixed(4), dims: grid.dims, voxels: N,
    gpuMB: +(N * 4 / 1048576 + res.gpuMB).toFixed(1), cpuMB: +(dist.byteLength / 1048576).toFixed(1), bakeMs: times, ...stats,
    meshMovers: movers.length,
  };
  console.log('sdf:', JSON.stringify(info));
  return {
    wgsl: BINDINGS_WGSL + bakedWgsl(mode), sdf: cpuSampler(dist, grid), entries: res.entries(vol, sdfUniform(device, grid)), info, grid, mesh: mesh || null, lib,
    update(enc, state) {
      if (!movers.length) return null;
      if (moverPoses(lib, movers, state, uni).length) res.writeInstances(0, movers.length);
      res.setMovers(uni);
      return null;
    },
  };
}
