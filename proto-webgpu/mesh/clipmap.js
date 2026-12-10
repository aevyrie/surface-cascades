// WebGPU port of proto/mesh/clipmap.js: camera-centred SDF clipmaps composited from per-mesh fields (mesh/fields.js).
// Used by sdf.js 'clipmap' mode. Same scheme as proto (see the header there):
//   Levels L = 0..NL-1: N³ voxels (N = 128), voxel h_L = h0·2^L, window = world voxels [o_L, o_L + N), o_L a multiple
//   of 8, re-centred when the camera is > 8 voxels off centre. Toroidal storage (voxel v at slot v mod N), so a scroll
//   recomposites only the slabs that entered. All levels share one 3D texture N × N × (N+1)·NL; layer N of a level
//   duplicates slot 0 so z wraps under hardware trilinear (x/y use a repeat sampler). r = distance, g = material id.
// WebGPU differences: the composite is a compute pass (one dispatch per box, any wrap handled per voxel) writing a
// storage texture: rg16float when the adapter has 'texture-formats-tier1', else rgba16float (2× memory). Per-level
// brick tables and instance lists are storage buffers; dispatch parameters use a dynamic-offset uniform ring.
// Lookups (CLIP_WGSL) as proto's CLIP_GLSL, with the levels in SX.lv / SX.clip (sdf.js world bindings 1, 2, 11).
import { FIELD_DECL_WGSL, FIELD_WGSL, buildBvh } from './fields.js';
import { shader, layout, CS } from '../gpu.js';

export const CLIP_N = 128;
const N = CLIP_N, NZ = N + 1, CAP = 4, MAXL = 8, MAXD = 16, SLOT = 768, RING = 256;

const COMPOSITE_WGSL = (fmt) => FIELD_DECL_WGSL + FIELD_WGSL + /* wgsl */`
struct CU { o: vec4i, a: vec4i, n: vec4i, hc: vec4f, dynI: array<vec4i, 4>, dmin: array<vec4f, ${MAXD}>, dmax: array<vec4f, ${MAXD}> }
@group(1) @binding(0) var<uniform> C: CU;
@group(1) @binding(1) var<storage, read> cTab: array<vec2i>;
@group(1) @binding(2) var<storage, read> cList: array<i32>;
@group(1) @binding(3) var clipOut: texture_storage_3d<${fmt}, write>;
fn evalInst(i: i32, p: vec3f, best: ptr<function, f32>, bmc: ptr<function, vec4i>) {
  var q: vec3f; let f = instLocal(i, p, &q); var mc: vec4i; let d = fieldD(f, q, &mc);
  if (d < *best) { *best = d; *bmc = mc; }
}
@compute @workgroup_size(4, 4, 4) fn composite(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= C.n.xyz)) { return; }
  let v = C.a.xyz + vec3i(id);
  let h = C.hc.x; let cap = C.hc.y;
  let p = (vec3f(v) + .5) * h;
  let s = (v >> vec3u(3u)) & vec3i(15); let e = s.x + 16 * (s.y + 16 * s.z);
  let en = cTab[e];
  var best = cap; var bmc = vec4i(-2);
  for (var k = 0; k < en.y; k++) { evalInst(cList[en.x + k], p, &best, &bmc); }
  let nd = i32(C.hc.w);
  for (var k = 0; k < ${MAXD}; k++) {
    if (k >= nd) { break; }
    if (any(p < C.dmin[k].xyz - cap) || any(p > C.dmax[k].xyz + cap)) { continue; }
    evalInst(C.dynI[k >> 2u][k & 3], p, &best, &bmc);
  }
  let o = vec4f(best, select(fieldMat(bmc), -1., bmc.x == -2), 0., 1.);
  let t = v & vec3i(${N - 1}); let L = i32(C.o.w) * ${NZ};
  textureStore(clipOut, vec3i(t.xy, L + t.z), o);
  if (t.z == 0) { textureStore(clipOut, vec3i(t.xy, L + ${N}), o); }
}`;

// Lookup WGSL (part of sdf.wgsl in clipmap mode): sdfVol (binding 1) is the clipmap, sdfSamp repeats in x/y.
// SX.lv[L] = (h, origin xyz in voxels), SX.clip = (levels, cap, -, -).
export const CLIP_WGSL = /* wgsl */`
fn clipSample(L: i32, p: vec3f, h: f32) -> f32 {
  let s = p / h - .5; let tz = s.z - ${N}. * floor(s.z / ${N}.);
  return textureSampleLevel(sdfVol, sdfSamp, vec3f((s.xy + .5) * (1. / ${N}.), (f32(L * ${NZ}) + tz + .5) / (${NZ}. * SX.clip.x)), 0.).r;
}
// distance (lower bound), finest level containing p (-1: outside all) and its voxel size
fn clipDH(p: vec3f, h: ptr<function, f32>, lv: ptr<function, i32>) -> f32 {
  var d = -1e9; *lv = -1; *h = SX.lv[0].x;
  let nl = i32(SX.clip.x); let cap = SX.clip.y;
  for (var L = 0; L < ${MAXL}; L++) {
    if (L >= nl) { break; }
    let c = SX.lv[L]; let g = p / c.x - c.yzw;
    if (any(g < vec3f(1.)) || any(g > vec3f(${N - 1}.))) { continue; }
    let dl = clipSample(L, p, c.x);
    if (*lv < 0) { *lv = L; *h = c.x; }
    d = max(d, dl);
    if (dl < .9 * cap * c.x) { break; }
  }
  if (*lv < 0) {
    let c = SX.lv[nl - 1]; let lo = c.yzw * c.x; let hi = lo + ${N}. * c.x; *h = c.x;
    return length(p - clamp(p, lo, hi)) + cap * c.x;
  }
  return d;
}
// material id: of the 8 voxels around p (level lv), the one closest to a surface
fn clipId(p: vec3f, lv: i32) -> f32 {
  if (lv < 0) { return 0.; }
  let c = SX.lv[lv]; let b = vec3i(floor(p / c.x - .5));
  var best = 1e9; var id = 0.;
  for (var j = 0; j < 8; j++) {
    let s = (b + vec3i(j & 1, (j >> 1u) & 1, j >> 2u)) & vec3i(${N - 1});
    let r = textureLoad(sdfVol, vec3i(s.xy, lv * ${NZ} + s.z), 0).rg;
    if (abs(r.x) < best) { best = abs(r.x); id = r.y; }
  }
  return id;
}
`;

const mod = (a, n) => ((a % n) + n) % n;

// lib: field library (packed). fieldGroup(layout): bind group with bindings 2, 3, 10, 11 (sdf.js).
// opts: { h0, levels, cam:[x,y,z] }
export async function createClipmap(gpu, lib, fieldEntries, opts) {
  const { device } = gpu;
  const NL = Math.min(MAXL, opts.levels);
  const fmt = device.features.has('texture-formats-tier1') ? 'rg16float' : 'rgba16float';
  const statics = lib.instances.map((x, i) => i).filter(i => !lib.instances[i].dynamic);
  const bvh = buildBvh(statics.map(i => lib.instances[i].box));
  const tex = device.createTexture({ size: [N, N, NZ * NL], dimension: '3d', format: fmt, label: 'sdf clipmap',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
  const g0 = layout(device, [[2, CS, 'sampler'], [3, CS, 'storage'], [10, CS, 'tex3d'], [11, CS, 'uniform']], 'clip fields');
  const g1 = device.createBindGroupLayout({ label: 'clip composite', entries: [
    { binding: 0, visibility: CS, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 * 8 + 32 * MAXD } },
    { binding: 1, visibility: CS, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: CS, buffer: { type: 'read-only-storage' } },
    { binding: 3, visibility: CS, storageTexture: { access: 'write-only', format: fmt, viewDimension: '3d' } }] });
  const mod_ = await shader(device, COMPOSITE_WGSL(fmt), 'clip composite');
  const pipe = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [g0, g1] }), compute: { module: mod_, entryPoint: 'composite' } });
  const fieldBG = device.createBindGroup({ layout: g0, entries: fieldEntries });
  const ring = device.createBuffer({ size: SLOT * RING, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'clip params' });
  const ringData = new ArrayBuffer(SLOT * RING), ringF = new Float32Array(ringData), ringI = new Int32Array(ringData);
  const view = tex.createView({ dimension: '3d' });
  const levels = [];
  for (let L = 0; L < NL; L++) {
    const tab = device.createBuffer({ size: 4096 * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'clip tab ' + L });
    levels.push({ h: opts.h0 * 2 ** L, o: null, tab, list: null, listCap: 0, listN: 0, bg: null });
  }
  const stats = { frame: {}, totals: { voxels: 0, draws: 0, listMs: 0 } };
  let dyn = [], calls = [];

  function rebuildLists(lv) {
    const t0 = performance.now();
    const { h, o } = lv, cap = CAP * h, B = 8 * h;
    const tabD = new Int32Array(4096 * 2), list = [];
    const bo = o.map(v => v >> 3);
    for (let z = 0; z < 16; z++) for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
      const wb = [bo[0] + x, bo[1] + y, bo[2] + z], s = wb.map(v => mod(v, 16)), e = s[0] + 16 * (s[1] + 16 * s[2]);
      const mn = wb.map(v => v * B - cap), mx = wb.map(v => (v + 1) * B + cap);
      const off = list.length;
      bvh.overlap(mn, mx, k => list.push(statics[k]));
      tabD[2 * e] = off; tabD[2 * e + 1] = list.length - off;
    }
    device.queue.writeBuffer(lv.tab, 0, tabD);
    const n = Math.max(1, list.length);
    if (n > lv.listCap) {
      lv.list?.destroy();
      lv.listCap = Math.max(n, Math.ceil(lv.listCap * 1.5), 4096);
      lv.list = device.createBuffer({ size: lv.listCap * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'clip list' });
      lv.bg = device.createBindGroup({ layout: g1, entries: [
        { binding: 0, resource: { buffer: ring, size: SLOT } }, { binding: 1, resource: { buffer: lv.tab } },
        { binding: 2, resource: { buffer: lv.list } }, { binding: 3, resource: view }] });
    }
    if (list.length) device.queue.writeBuffer(lv.list, 0, Int32Array.from(list));
    lv.listN = list.length;
    const ms = performance.now() - t0;
    stats.totals.listMs += ms; stats.frame.listMs = (stats.frame.listMs || 0) + ms;
  }

  // Queue a recomposite of world voxels [a, b) of level li (clamped to the window); recorded by record().
  function composite(li, a, b) {
    const lv = levels[li], o = lv.o;
    a = a.map((v, k) => Math.max(v, o[k])); b = b.map((v, k) => Math.min(v, o[k] + N));
    if (a.some((v, k) => v >= b[k])) return;
    if (calls.length >= RING) { console.warn('clipmap: too many composites in one frame'); return; }
    const s = calls.length * SLOT / 4, nd = Math.min(MAXD, dyn.length);
    ringI.set([...o, li], s); ringI.set([...a, 0], s + 4); ringI.set([...b.map((v, k) => v - a[k]), 0], s + 8);
    ringF.set([lv.h, CAP * lv.h, li, nd], s + 12);
    for (let k = 0; k < nd; k++) {
      ringI[s + 16 + k] = dyn[k].i;
      ringF.set([...dyn[k].box.min, 0], s + 32 + 4 * k); ringF.set([...dyn[k].box.max, 0], s + 32 + 4 * MAXD + 4 * k);
    }
    calls.push({ li, n: b.map((v, k) => v - a[k]) });
    const vox = (b[0] - a[0]) * (b[1] - a[1]) * (b[2] - a[2]);
    stats.frame.voxels = (stats.frame.voxels || 0) + vox; stats.frame.draws = (stats.frame.draws || 0) + 1;
    stats.totals.voxels += vox; stats.totals.draws += 1;
  }

  function desiredOrigin(lv, cam, force) {
    const c = cam.map(v => v / lv.h);
    if (!lv.o || force) return c.map(v => 8 * Math.round((v - N / 2) / 8));
    const o = lv.o.slice();
    for (let k = 0; k < 3; k++) if (Math.abs(c[k] - (o[k] + N / 2)) > 8) o[k] = 8 * Math.round((c[k] - N / 2) / 8);
    return o;
  }

  // Same contract as proto's update(); the composites are recorded into `enc` (one compute pass) when given.
  function update(enc, perf, cam, moved = [], dynList = dyn, force = false) {
    stats.frame = {};
    const t0 = performance.now();
    dyn = dynList; calls = [];
    levels.forEach((lv, li) => {
      const o2 = desiredOrigin(lv, cam, force);
      if (lv.o && !force && o2.every((v, k) => v === lv.o[k])) return;
      const old = lv.o;
      lv.o = o2;
      rebuildLists(lv);
      stats.frame.scrolled = (stats.frame.scrolled || 0) + 1;
      if (!old || force || o2.some((v, k) => Math.abs(v - old[k]) >= N)) { composite(li, o2, o2.map(v => v + N)); return; }
      for (let k = 0; k < 3; k++) {
        if (o2[k] === old[k]) continue;
        const a = o2.slice(), b = o2.map(v => v + N);
        if (o2[k] > old[k]) { a[k] = old[k] + N; } else { b[k] = old[k]; }
        composite(li, a, b);
      }
    });
    for (const m of moved) {
      levels.forEach((lv, li) => {
        const cap = CAP * lv.h, boxes = [m.old, m.now].filter(Boolean);
        if (!boxes.length) return;
        const vox = bx => [bx.min.map(v => Math.floor((v - cap) / lv.h)), bx.max.map(v => Math.ceil((v + cap) / lv.h))];
        const r = boxes.map(vox);
        const vol = ([a, b]) => (b[0] - a[0]) * (b[1] - a[1]) * (b[2] - a[2]);
        if (r.length === 2) {
          const u = [r[0][0].map((v, k) => Math.min(v, r[1][0][k])), r[0][1].map((v, k) => Math.max(v, r[1][1][k]))];
          if (vol(u) <= vol(r[0]) + vol(r[1])) { composite(li, ...u); return; }
        }
        for (const x of r) composite(li, ...x);
      });
    }
    if (calls.length) {
      device.queue.writeBuffer(ring, 0, ringData, 0, calls.length * SLOT);
      const own = !enc;
      if (own) enc = device.createCommandEncoder();
      const pass = enc.beginComputePass({ label: 'sdf update', timestampWrites: perf?.pass?.('sdf update') });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, fieldBG);
      calls.forEach((c, i) => {
        pass.setBindGroup(1, levels[c.li].bg, [i * SLOT]);
        pass.dispatchWorkgroups(Math.ceil(c.n[0] / 4), Math.ceil(c.n[1] / 4), Math.ceil(c.n[2] / 4));
      });
      pass.end();
      if (own) device.queue.submit([enc.finish()]);
    }
    stats.frame.cpuMs = performance.now() - t0;
    return stats.frame;
  }

  // SX.lv / SX.clip contents (Float32Array(4·MAXL), [levels, cap])
  const lvArr = new Float32Array(MAXL * 4);
  function levelData() { levels.forEach((lv, L) => lvArr.set([lv.h, ...(lv.o || [0, 0, 0])], 4 * L)); return lvArr; }

  update(null, null, opts.cam || [0, 0, 0], [], [], true);
  return {
    update, levelData, levels, stats, NL, N, cap: CAP, bvh, tex, view, format: fmt,
    gpuMB: N * N * NZ * NL * (fmt === 'rg16float' ? 4 : 8) / 1048576,
    window: L => ({ min: levels[L].o.map(v => v * levels[L].h), max: levels[L].o.map(v => (v + N) * levels[L].h) }),
  };
}
