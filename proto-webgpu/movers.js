// Mover probes (WebGPU port of proto/movers.js): object-space cascade-0 probes attached to moving objects
// (scene.movers). See proto/INTERFACES.md "Movers".
//
// Load: per mover, cascade-0 probes are snapped once in the object's LOCAL frame against its local JS SDF
// (snapper.js, one level, spacing mover.s0 ?? scene.probes.s0), with a local cell grid for lookups.
// Per frame (state.moverProbes), three compute passes after the solver's update (one timestamped pass 'movers'):
//   1. link:     local -> world by the pose; 8 parents = cell lookup in the regular grid of the finest level >= 1 that
//                is kept up to date at the probe (LOD) and has parents there (trilinear mass >= .1, else the next
//                level); 'vis' zeroes parents not visible from the probe.
//   2. cascade:  r0 x r0 octahedral directions in the OBJECT frame; each ray covers [0, start of the parent level], on
//                a miss the parents' merged radiance (4 bilinear taps over the texel footprint, world direction).
//                fix/fix8: one continuous trace per parent. Temporal blend with the previous frame (ping-pong).
//   3. irradiance: cosine irradiance about the local normal + L1 SH (local frame), 5 vec4 per probe.
// They feed only pixels: the viewer's irrAt ends in moverIrr() (WGSL below, @group(2) of the view pipeline).
//
// GPU data: loc (2 vec4/probe: local pos (w = mover), local nrm), cell (i32 per local cell, all movers), link
// (7 vec4/probe: world pos, world nrm, parent idx ×2, weights ×2, (level, Lend)), rad[2] (packed rgba16f, r0² per
// probe), irr (5 vec4/probe), and a uniform MvU with the poses.
//
// API: createMovers(gpu, { scene, cascades, sdf, bounds, prelude, hitWgsl, worldGroup, worldLayout })
//   -> { wgsl, update(enc, state, perf), viewLayout, viewGroup, info, worldProbes(state) }; wgsl/viewLayout/viewGroup
//   are null-free only when the scene has movers with probes (else wgsl = stub, viewLayout = null).
import { shader, layout, storage, uniform, dispatch1D, CS, FS } from './gpu.js';
import { placeProbes } from './snapper.js';

const MAXM = 8, WG = 64;
const MV_BYTES = 16 * (2 + MAXM + 3 * MAXM + MAXM + MAXM + MAXM);

const MV_STRUCT = /* wgsl */`
const MAXM: i32 = ${MAXM};
struct MvU {
  hdr: vec4i,                    // probes M, movers, on, contact
  misc: vec4f,                   // contact range, temporal, fresh, interp mode
  P: array<vec4f, ${MAXM}>,      // world position, w = material id
  R: array<vec4f, ${3 * MAXM}>,  // world-from-local rotation, 3 columns per mover
  grid: array<vec4f, ${MAXM}>,   // local grid min, spacing
  dims: array<vec4i, ${MAXM}>,   // nx, ny, nz, cell offset
  info: array<vec4i, ${MAXM}>,   // probe base, on, -, -
}
fn mvRot(m: i32, v: vec3f) -> vec3f { return MV.R[3 * m].xyz * v.x + MV.R[3 * m + 1].xyz * v.y + MV.R[3 * m + 2].xyz * v.z; }
fn mvRotT(m: i32, v: vec3f) -> vec3f { return vec3f(dot(MV.R[3 * m].xyz, v), dot(MV.R[3 * m + 1].xyz, v), dot(MV.R[3 * m + 2].xyz, v)); }
`;

// Compute passes (appended to the solver prelude + HIT_WGSL).
const PASS_WGSL = /* wgsl */`
@group(1) @binding(0) var<uniform> MV: MvU;
@group(1) @binding(1) var<storage, read> mvLocB: array<vec4f>;
@group(1) @binding(2) var<storage, read_write> mvLink: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> mvRad: array<vec2u>;
@group(1) @binding(4) var<storage, read> mvPrev: array<vec2u>;
@group(1) @binding(5) var<storage, read_write> mvIrrOut: array<vec4f>;
${MV_STRUCT}
fn tid(gid: vec3u, nwg: vec3u) -> i32 { return i32(gid.x + gid.y * nwg.x * ${WG}u); }

@compute @workgroup_size(${WG}) fn link(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = tid(gid, nwg); if (k >= MV.hdr.x) { return; }
  let lp = mvLocB[2 * k]; let ln = mvLocB[2 * k + 1];
  let m = i32(lp.w + .5);
  let P = MV.P[m].xyz + mvRot(m, lp.xyz);
  mvLink[7 * k] = vec4f(P, lp.w);
  mvLink[7 * k + 1] = vec4f(normalize(mvRot(m, ln.xyz)), 0.);
  let mode = i32(MV.misc.w + .5);
  let lv0 = max(1, i32(ceil(lodLevel(P) - .001)));
  var idx: array<f32, 8>; var w: array<f32, 8>; var wv: array<f32, 8>;
  for (var j = 0; j < 8; j++) { idx[j] = -1.; w[j] = 0.; wv[j] = 0.; }
  var lv = -1; var sw = 0.; var sv = 0.;
  for (var l = 1; l < MAXLV; l++) {
    if (l >= numLv()) { break; }
    if (l < min(lv0, numLv() - 1)) { continue; }
    let s = SV.lvC[l].x; let g = (P - SV.gridMin.xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
    sw = 0.; sv = 0.;
    for (var j = 0; j < 8; j++) {
      let oo = corner(j);
      let pk = cellProbe(l, b + oo);
      let tw = mix(1. - f, f, vec3f(oo)); let tri = tw.x * tw.y * tw.z;
      idx[j] = f32(pk); w[j] = select(0., tri, pk >= 0); wv[j] = w[j];
      if (mode == 1 && pk >= 0) {
        let dv = probePos(pk) - P; let L = length(dv);
        if (L > 1e-3 && trace(P, dv / L, 0., L - .01) >= 0.) { wv[j] = 0.; }
      }
      sw += w[j]; sv += wv[j];
    }
    lv = l;
    if (sw >= .1) { break; }
  }
  var Lend = SV.lvC[0].z; if (lv > 0) { Lend = SV.lvC[lv].y; }
  for (var j = 0; j < 8; j++) {
    w[j] = select(0., w[j] / sw, sw > 0.); wv[j] = select(w[j], wv[j] / sv, sv > 0.);
    if (mode == 1) { w[j] = wv[j]; }
  }
  mvLink[7 * k + 2] = vec4f(idx[0], idx[1], idx[2], idx[3]);
  mvLink[7 * k + 3] = vec4f(idx[4], idx[5], idx[6], idx[7]);
  mvLink[7 * k + 4] = vec4f(w[0], w[1], w[2], w[3]);
  mvLink[7 * k + 5] = vec4f(w[4], w[5], w[6], w[7]);
  mvLink[7 * k + 6] = vec4f(f32(lv), Lend, 0., 0.);
}

// Merged radiance [start_lv, inf) of level-lv probe g around world directions ds (box over the child's texel).
fn parentRad(lv: i32, g: i32, ds: array<vec3f, 4>) -> vec3f {
  let A = SV.lvA[lv]; let r = A.x; let rf = f32(r); let pk = g - A.w;
  var s = vec3f(0.);
  for (var i = 0; i < 4; i++) { let uv = clamp((octEnc(ds[i]) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5)); s += radBilinear(A.y + pk * r * r, r, uv).rgb; }
  return s * .25;
}
@compute @workgroup_size(${WG}) fn cascade(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let t = tid(gid, nwg); let r = SV.lvA[0].x; let rr = r * r; let k = t / rr;
  if (k >= MV.hdr.x) { return; }
  let ti = t - k * rr; let uv = vec2f(f32(ti % r), f32(ti / r)) + .5; let rf = f32(r);
  let p0 = mvLink[7 * k]; let inf = mvLink[7 * k + 6];
  let m = i32(p0.w + .5); let P = p0.xyz;
  let d = normalize(mvRot(m, octDec(uv / rf * 2. - 1.)));
  var ds: array<vec3f, 4>;
  for (var i = 0; i < 4; i++) { ds[i] = normalize(mvRot(m, octDec((uv + vec2f(f32(i & 1), f32(i >> 1)) * .5 - .25) / rf * 2. - 1.))); }
  let lv = i32(round(inf.x)); let Lend = inf.y;
  let i0 = mvLink[7 * k + 2]; let i1 = mvLink[7 * k + 3]; let w0 = mvLink[7 * k + 4]; let w1 = mvLink[7 * k + 5];
  var idx: array<i32, 8>; var ww: array<f32, 8>; var wsum = 0.;
  for (var j = 0; j < 4; j++) { idx[j] = i32(round(i0[j])); idx[j + 4] = i32(round(i1[j])); ww[j] = w0[j]; ww[j + 4] = w1[j]; }
  for (var j = 0; j < 8; j++) { if (idx[j] >= 0) { wsum += ww[j]; } }
  let mode = i32(MV.misc.w + .5);
  var L = vec3f(0.); var a = 0.;
  if (lv > 0 && mode >= 2 && wsum > 0.) {
    for (var j = 0; j < 8; j++) {
      if (idx[j] < 0 || ww[j] <= 0.) { continue; }
      let g = idx[j];
      var v = probePos(g) + d * Lend - P; let len = length(v); v /= max(len, 1e-5);
      var h = Hit(-1., P); if (len > 1e-4) { h = traceI(P, v, 0., len); }
      if (h.t >= 0.) { L += ww[j] * shadeHit(h.q); a += ww[j]; } else { L += ww[j] * parentRad(lv, g, ds); }
    }
  } else {
    let h = traceI(P, d, 0., Lend);
    if (h.t >= 0.) { L = shadeHit(h.q); a = 1.; }
    else if (lv > 0) {
      for (var j = 0; j < 8; j++) { if (idx[j] < 0 || ww[j] <= 0.) { continue; } L += ww[j] * parentRad(lv, idx[j], ds); }
    } else { L = sky(d); }
  }
  let oi = k * rr + ti;
  var o = vec4f(L, a);
  let tmp = MV.misc.y * (1. - MV.misc.z);
  if (tmp > 0.) { o = mix(o, unpackRad(mvPrev[oi]), tmp); }
  mvRad[oi] = packRad(o);
}

// Per-probe integration in the LOCAL frame (same weights as the solver's irradiance pass).
@compute @workgroup_size(${WG}) fn irradiance(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = tid(gid, nwg); if (k >= MV.hdr.x) { return; }
  let n = mvLocB[2 * k + 1].xyz; let r = SV.lvA[0].x; let base = k * r * r;
  var E0 = vec3f(0.); var E1 = vec3f(0.); var Ex = vec3f(0.); var Ey = vec3f(0.); var Ez = vec3f(0.);
  var W0 = 0.; var W1 = 0.;
  for (var y = 0; y < r; y++) {
    for (var x = 0; x < r; x++) {
      let e = (vec2f(f32(x), f32(y)) + .5) / f32(r) * 2. - 1.;
      let l1 = length(vec3f(e, 1. - abs(e.x) - abs(e.y)));
      let d = octDec(e); let om = 1. / (l1 * l1 * l1);
      let L = unpackRad(mvRad[base + y * r + x]).rgb * om;
      let c = max(dot(n, d), 0.);
      E0 += L * c; W0 += c * om;
      E1 += L; Ex += L * d.x; Ey += L * d.y; Ez += L * d.z; W1 += om;
    }
  }
  let s1 = 4. * RC_PI / max(W1, 1e-12);
  mvIrrOut[5 * k] = vec4f(select(vec3f(0.), E0 * RC_PI / W0, W0 > 0.), 1.);
  mvIrrOut[5 * k + 1] = vec4f(E1 * s1, 1.);
  mvIrrOut[5 * k + 2] = vec4f(Ex * s1, 1.);
  mvIrrOut[5 * k + 3] = vec4f(Ey * s1, 1.);
  mvIrrOut[5 * k + 4] = vec4f(Ez * s1, 1.);
}`;

// Viewer-side lookup (replaces the solver's MOVER_STUB in the view module). Bound as @group(2).
const LOOKUP_WGSL = /* wgsl */`
@group(2) @binding(0) var<uniform> MV: MvU;
@group(2) @binding(1) var<storage, read> mvCellB: array<i32>;
@group(2) @binding(2) var<storage, read> mvLocB: array<vec4f>;
@group(2) @binding(3) var<storage, read> mvIrrB: array<vec4f>;
${MV_STRUCT}
fn mvCell(m: i32, c: vec3i) -> i32 {
  let D = MV.dims[m];
  if (any(c < vec3i(0)) || any(c >= D.xyz)) { return -1; }
  return mvCellB[D.w + c.x + D.x * (c.y + D.y * c.z)];
}
struct MvE { E: vec3f, wr: f32 }
// Irradiance at local point pl / normal nl from mover m's probes. sh=false: like irrLv; sh=true: L1 SH at nl,
// trilinear x front-of-point. wr = usable weight (coverage).
fn mvIrr(m: i32, pl: vec3f, nl: vec3f, sh: bool) -> MvE {
  let s = MV.grid[m].w;
  let g = (pl - MV.grid[m].xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; var wr = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = mvCell(m, b + o); if (k < 0) { continue; }
    let pp = mvLocB[2 * k].xyz; let pn = mvLocB[2 * k + 1].xyz;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    if (sh) {
      let w = tri * smoothstep(-s, 0., dot(pp - pl, nl));
      wr += w; ws += w;
      acc += w * max(.25 * mvIrrB[5 * k + 1].rgb + .5 * (mvIrrB[5 * k + 2].rgb * nl.x + mvIrrB[5 * k + 3].rgb * nl.y + mvIrrB[5 * k + 4].rgb * nl.z), vec3f(0.));
    } else {
      let nd = max(dot(nl, pn), 0.);
      var w = tri * nd * nd * smoothstep(-.75 * s, -.25 * s, dot(pp - pl, nl));
      wr += w; w += 1e-4 * tri; acc += w * mvIrrB[5 * k].rgb; ws += w;
    }
  }
  return MvE(select(vec3f(0.), acc / ws, ws > 0.), wr);
}
// Index of the active mover whose surface p (normal n) is on, else -1: the nearest sceneDynamic surface is within
// max(.1 m, s), has the mover's material id, and its gradient agrees with n (so static points at a contact are not
// taken). moverAt(p, n): the viewer's near trace defers such pixels to irrAt (mover probes).
fn moverIndex(p: vec3f, n: vec3f) -> i32 {
  if (MV.hdr.z == 0) { return -1; }
  let dy = sceneDynamic(p);
  for (var m = 0; m < MAXM; m++) {
    if (m >= MV.hdr.y) { break; }
    if (MV.info[m].y == 0 || abs(dy.y - MV.P[m].w) > .5) { continue; }
    if (dy.x >= max(.1, MV.grid[m].w)) { return -1; }
    let e = vec2f(.002, 0.);
    let g = vec3f(sceneDynamic(p + e.xyy).x - sceneDynamic(p - e.xyy).x, sceneDynamic(p + e.yxy).x - sceneDynamic(p - e.yxy).x,
                  sceneDynamic(p + e.yyx).x - sceneDynamic(p - e.yyx).x);
    return select(-1, m, dot(g, n) > .7 * length(g));
  }
  return -1;
}
fn moverAt(p: vec3f, n: vec3f) -> bool { return moverIndex(p, n) >= 0; }
// Points on a mover use its probes; with contact > 0, static points within the range blend in its SH irradiance.
fn moverIrr(p: vec3f, n: vec3f, E: vec3f) -> vec3f {
  if (MV.hdr.z == 0) { return E; }
  let m = moverIndex(p, n);
  if (m >= 0) {
    let r = mvIrr(m, mvRotT(m, p - MV.P[m].xyz), mvRotT(m, n), false);
    return mix(E, r.E, clamp(r.wr / .1, 0., 1.));
  }
  if (MV.hdr.w == 0) { return E; }
  let dy = sceneDynamic(p);
  if (dy.x >= MV.misc.x) { return E; }
  for (var k = 0; k < MAXM; k++) {
    if (k >= MV.hdr.y) { break; }
    if (MV.info[k].y == 0 || abs(dy.y - MV.P[k].w) > .5) { continue; }
    let r = mvIrr(k, mvRotT(k, p - MV.P[k].xyz), mvRotT(k, n), true);
    return mix(E, r.E, clamp(r.wr / .1, 0., 1.) * (1. - smoothstep(0., MV.misc.x, dy.x)));
  }
  return E;
}
`;

const ID3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const MODE = { plain: 0, vis: 1, fix: 2, fix8: 3 };

export async function createMovers(gpu, { scene, cascades, sdf, bounds, prelude, hitWgsl, worldGroup, worldLayout, stub }) {
  const { device } = gpu;
  const all = (scene.movers || []).slice(0, MAXM);
  const list = all.filter(m => m.probes !== false && typeof m.sdf === 'function' && m.bounds);
  const none = { wgsl: stub, update() {}, viewLayout: null, viewGroup: null, info: { movers: all.length, probes: 0, list: [] } };
  if (!list.length) return none;

  // ---- placement (local frame, once) ----
  const t0 = performance.now();
  const grids = [], lpos = [], lnrm = [], mid = [];
  let cells = 0;
  list.forEach((m, i) => {
    const s = m.s0 ?? scene.probes.s0, b = m.bounds;
    const min = b.min.map(v => Math.floor((v - s) / s + 1e-6) * s);
    const max = b.min.map((v, a) => Math.ceil((v + b.size[a] + s) / s - 1e-6) * s);
    const gb = { min, size: max.map((v, a) => v - min[a]) };
    const [lv] = placeProbes(m.sdf, gb, { s0: s, levels: 1, offset: m.offset ?? 0.02 });
    grids.push({ s, min, dims: lv.dims, cellOff: cells, base: lpos.length, N: lv.N, index: lv.index, name: m.name || 'mover ' + i });
    cells += lv.dims[0] * lv.dims[1] * lv.dims[2];
    lv.pos.forEach((p, k) => { lpos.push(p); lnrm.push(lv.nrm[k]); mid.push(i); });
  });
  const M = lpos.length, placeMs = performance.now() - t0;
  if (!M) return none;

  // ---- buffers ----
  const loc = new Float32Array(M * 8);
  for (let k = 0; k < M; k++) loc.set([...lpos[k], mid[k], ...lnrm[k], 0], k * 8);
  const locBuf = storage(device, loc, 'mover loc');
  const cellData = new Int32Array(Math.max(1, cells)).fill(-1);
  grids.forEach(g => { for (let j = 0; j < g.index.length; j++) { const v = g.index[j]; cellData[g.cellOff + j] = v < 0 ? -1 : v + g.base; } });
  const cellBuf = storage(device, cellData, 'mover cells');
  const r0 = cascades[0].r;
  const mk = (size, label) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE, label });
  const linkBuf = mk(M * 7 * 16, 'mover links'), irrBuf = mk(M * 5 * 16, 'mover irradiance');
  const rad = [0, 1].map(i => mk(M * r0 * r0 * 8, 'mover radiance ' + i));
  let cur = 0;
  const mvBuf = uniform(device, MV_BYTES, 'movers');
  const mvAB = new ArrayBuffer(MV_BYTES), mvF = new Float32Array(mvAB), mvI = new Int32Array(mvAB);
  const oP = 8, oR = oP + 4 * MAXM, oG = oR + 12 * MAXM, oD = oG + 4 * MAXM, oInfo = oD + 4 * MAXM;
  grids.forEach((g, i) => {
    mvF.set([...g.min, g.s], oG + 4 * i); mvI.set([...g.dims, g.cellOff], oD + 4 * i); mvI.set([g.base, 1, 0, 0], oInfo + 4 * i);
  });
  mvI.set([M, list.length, 0, 0], 0);

  // ---- pipelines ----
  const gPass = layout(device, [[0, CS, 'uniform'], [1, CS, 'storage'], [2, CS, 'rw'], [3, CS, 'rw'], [4, CS, 'storage'], [5, CS, 'rw']], 'movers');
  const mod = await shader(device, prelude + hitWgsl + PASS_WGSL, 'movers');
  const pl = device.createPipelineLayout({ bindGroupLayouts: [worldLayout, gPass] });
  const [pLink, pCasc, pIrr] = await Promise.all(['link', 'cascade', 'irradiance'].map(e =>
    device.createComputePipelineAsync({ label: 'movers ' + e, layout: pl, compute: { module: mod, entryPoint: e } })));
  const passBG = [0, 1].map(c => device.createBindGroup({ layout: gPass, entries: [
    { binding: 0, resource: { buffer: mvBuf } }, { binding: 1, resource: { buffer: locBuf } }, { binding: 2, resource: { buffer: linkBuf } },
    { binding: 3, resource: { buffer: rad[c ^ 1] } }, { binding: 4, resource: { buffer: rad[c] } }, { binding: 5, resource: { buffer: irrBuf } }] }));
  const viewLayout = layout(device, [[0, FS, 'uniform'], [1, FS, 'storage'], [2, FS, 'storage'], [3, FS, 'storage']], 'movers view');
  const viewGroup = device.createBindGroup({ layout: viewLayout, entries: [
    { binding: 0, resource: { buffer: mvBuf } }, { binding: 1, resource: { buffer: cellBuf } },
    { binding: 2, resource: { buffer: locBuf } }, { binding: 3, resource: { buffer: irrBuf } }] });

  let active = false, lastKey = null;
  function setPoses(state) {
    list.forEach((m, i) => {
      const p = m.pose(state) || {}, R = p.rot || ID3;
      mvF.set([...(p.pos || [0, 0, 0]), m.mat ?? -1], oP + 4 * i);
      // columns of the row-major world-from-local matrix
      mvF.set([R[0], R[3], R[6], 0, R[1], R[4], R[7], 0, R[2], R[5], R[8], 0], oR + 12 * i);
      mvI[oInfo + 4 * i + 1] = p.on === false ? 0 : 1;
    });
  }

  function update(enc, state, perf) {
    const contact = +(state.moverContact ?? 0) || 0;
    if (!state.moverProbes) {
      active = false; lastKey = null;
      mvI[2] = 0; device.queue.writeBuffer(mvBuf, 0, mvAB, 0, 32);
      return;
    }
    const ov = globalThis.SOLVER_OVERRIDE || {};
    const interp = ov.interp ?? state.interp ?? (state.vis === false ? 'plain' : 'vis');
    const mode = MODE[interp] ?? 1;
    const temporal = Math.min(0.98, Math.max(0, +(ov.temporal ?? state.temporal ?? 0) || 0));
    setPoses(state);
    const key = [mode, !!state.bounce, !!state.lightOn, ...Array.from(mvI.subarray(oInfo, oInfo + 4 * MAXM))].join();
    const fresh = key !== lastKey ? 1 : 0; lastKey = key;
    mvI.set([M, list.length, 1, contact > 0 ? 1 : 0], 0);
    mvF.set([contact > 0 ? contact : 0.25, temporal, fresh, mode], 4);
    device.queue.writeBuffer(mvBuf, 0, mvAB);
    const pass = enc.beginComputePass({ label: 'movers', timestampWrites: perf.pass('movers') });
    pass.setBindGroup(0, worldGroup());
    pass.setBindGroup(1, passBG[cur]);
    pass.setPipeline(pLink); dispatch1D(pass, M, WG);
    pass.setPipeline(pCasc); dispatch1D(pass, M * r0 * r0, WG);
    pass.setPipeline(pIrr); dispatch1D(pass, M, WG);
    pass.end();
    cur ^= 1;
    active = true;
  }

  // World positions of mover probes for the current pose (debug / tests).
  function worldProbes(state) {
    setPoses(state);
    return lpos.map((p, k) => {
      const i = mid[k], c = mvF.subarray(oR + 12 * i, oR + 12 * i + 12), o = mvF.subarray(oP + 4 * i, oP + 4 * i + 3);
      return [0, 1, 2].map(a => o[a] + c[a] * p[0] + c[4 + a] * p[1] + c[8 + a] * p[2]);
    });
  }

  return {
    wgsl: LOOKUP_WGSL, update, viewLayout, viewGroup, worldProbes, get active() { return active; },
    linkBuf, count: M,   // probe overlay: world pos (w = mover index) at linkBuf[7k]
    activeFlags: () => Array.from({ length: MAXM }, (_, i) => mvI[oInfo + 4 * i + 1]),
    info: { movers: all.length, probes: M, placeMs: Math.round(placeMs),
      list: grids.map(g => ({ name: g.name, s: g.s, probes: g.N, dims: g.dims })) },
  };
}
