// Path-traced ground-truth reference renderer (WebGPU port of proto/reference.js; contract: proto/INTERFACES.md,
// "Reference", with the WebGPU deltas listed here).
//
// API
//   const ref = await createReference(gpu, { scene, sdf, scale=0.5, budgetMs=8, maxSamples=256, maxDepth=6, rrDepth=3,
//                                            jitter=false, steps=256, format=gpu.format })
//   ref.render(enc, target, state, cam)   once per rAF: trace(...) then show(...). Records into the caller's encoder.
//   ref.trace(enc, state, cam, outW, outH) only the path tracing (compute pass 'reference'), internal res = scale × out.
//   ref.show(enc, target, state, opts)    only the tonemap (render pass 'reference show') into target.
//       target: a GPUTexture (its width/height are the output size), or { view, width, height, format? }.
//       opts: { loadOp='clear', viewport: [x, y, w, h] } (e.g. for a split view; the image is still mapped to the
//       whole target, the viewport only clips).
//   cam = { eye, r, u, f, th } as viewer.camera (VP unused). state: frame state (time, lightOn, expo, perf, and the
//   optional overrides refScale / refDepth / refSamples). Tonemap = viewer's pow(1-exp(-L·expo), 1/2.2); expo does
//   not reset. state.perf (perf.js) is only used for the show pass; the trace pass has its own timestamp queries.
//   ref.samples, ref.done, ref.reset(), ref.options (mutable: scale, budgetMs, maxSamples, maxDepth, rrDepth, jitter),
//   ref.gpuMs (last measured GPU ms of one frame's tracing), ref.pathsPerFrame, ref.size = [w, h] (internal res),
//   ref.hdr = GPUBuffer array<vec4f> w*h, row-major, ROW 0 = TOP (WebGPU convention; proto/ was bottom-up):
//   rgb = mean linear radiance, a = per-pixel sample count. Bind it as read-only storage for diff/split views:
//   texel for output pixel fc = min(vec2u(fc.xy / outSize * vec2f(w, h)), vec2u(w-1, h-1)).
//   ref.readHdr() -> Promise<Float32Array> (tests only; same layout).
//
// Model (same as proto/): progressive unidirectional path tracer. Lambert where the viewer uses Lambert
// (metal<.01 && rough>.95), otherwise the viewer's GGX + kd/π diffuse; emissive geometry is hit by rays; sun NEE with
// a hard shadow ray; sphere lights NEE by uniform cone sampling, MIS (power heuristic) against BSDF rays hitting
// isDirectLight geometry; escaping rays get sky(d); Russian roulette from bounce rrDepth.
//
// Deltas vs proto/reference.js
//   - Primary rays of analytic scenes raymarch the EXACT sceneStatic ∪ sceneDynamic (the viewer's rule and constants);
//     secondary/shadow rays march the SDF provider's field (mapD; id = map(p).y at the hit, normal = calcN). The first
//     bounce leaves the exact hit offset by max(1 cm, ½ voxel) so it starts outside the baked surface. Mesh scenes use
//     the SDF provider's field for primary rays too (as proto/ does for every scene); the viewer rasterises them.
//   - Accumulation is one rgba32float storage buffer updated in place (no ping-pong / blit).
//   - Bounded work: a frame traces whole rows, starting at 1/16 of the image, in at most 4 dispatches (bands); the
//     band size follows the GPU time of the tracing pass, measured with its own timestamp queries every tracing frame
//     (resolved into a 3-buffer ring, mapped one frame later), budget `budgetMs`. Without 'timestamp-query': every
//     15th tracing frame is timed from encoding to queue.onSubmittedWorkDone (conservative: includes the whole frame).
//   - Reset key: output size, scale, camera, depth, rrDepth, jitter, and the packed Frame uniform the scene produces
//     (scene.uniforms(state)) minus the time slot (no WGSL scene reads F.info.y). The reference owns its own Frame
//     uniform buffer and @group(0) bind group (bindings 0..4: Frame + sdf.entries), so it needs no solver.
import { shader, layout, CS, FS, FULLSCREEN_VS } from './gpu.js';
import { packFrame, FRAME_FLOATS } from './scenes/common.js';

const TRACE_WGSL = /* wgsl */`
override STEPS: i32 = 256;
override EXACT_PRIMARY: bool = true;
struct RefU {
  eye: vec4f,   // xyz, tan(half fov)
  rt: vec4f,    // xyz, tMax
  up: vec4f,    // xyz, offset of the first bounce from the primary hit
  fw: vec4f,    // xyz, jitter
  iv: vec4u,    // maxDepth, rrDepth, sample index, -
  band: vec4u,  // first row, rows, W, H
}
@group(1) @binding(0) var<uniform> RU: RefU;
@group(1) @binding(1) var<storage, read_write> rfAcc: array<vec4f>;
const RF_PI: f32 = 3.14159265;

var<private> rfS: u32;
fn rfPcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rfRnd() -> f32 { rfS = rfPcg(rfS); return f32(rfS >> 8u) * (1. / 16777216.); }

struct RfOnb { t: vec3f, b: vec3f }
fn rfOnb(n: vec3f) -> RfOnb {
  let s = select(-1., 1., n.z >= 0.); let a = -1. / (s + n.z); let c = n.x * n.y * a;
  return RfOnb(vec3f(1. + s * n.x * n.x * a, s * c, -s * n.x), vec3f(c, s + n.y * n.y * a, -n.y));
}

// Sphere tracing of the SDF provider's field with the hit threshold of proto/ (more steps; near-miss accepted).
fn rfMarch(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
  var t = 0.;
  for (var i = 0; i < STEPS; i++) {
    let d = mapD(ro + rd * t);
    if (d < .002) { return t; }
    t += d; if (t > tmax) { return -1.; }
  }
  if (mapD(ro + rd * t) < .02) { return t; }
  return -1.;
}
// Visibility toward sphere light (c, R) along l; tl = distance to its surface. Reaching the light's own geometry counts
// as visible; anything else (incl. other light spheres) occludes.
fn rfLightVis(ro: vec3f, l: vec3f, tl: f32, c: vec3f, R: f32) -> bool {
  var t = 0.;
  for (var i = 0; i < STEPS; i++) {
    let q = ro + l * t; let d = mapD(q);
    if (d < .002) { return length(q - c) < R + .02; }
    t += d; if (t > tl + .01) { return true; }
  }
  return true;
}

// Exact primary visibility (viewer.js vMap/vTrace/vNrm).
fn rfVMap(p: vec3f) -> vec2f { return opU(sceneStatic(p), sceneDynamic(p)); }
fn rfVNrm(p: vec3f) -> vec3f { let e = vec2f(.0005, 0.); return normalize(vec3f(rfVMap(p + e.xyy).x - rfVMap(p - e.xyy).x, rfVMap(p + e.yxy).x - rfVMap(p - e.yxy).x, rfVMap(p + e.yyx).x - rfVMap(p - e.yyx).x)); }
fn rfVTrace(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
  var t = 0.;
  for (var i = 0; i < 256; i++) { let d = rfVMap(ro + rd * t).x; if (d < .0005 * max(1., t)) { return t; } t += d; if (t > tmax) { return -1.; } }
  return t;
}
struct RfHit { ok: bool, p: vec3f, n: vec3f, id: f32 }
fn rfHitAt(ro: vec3f, rd: vec3f, primary: bool) -> RfHit {
  let tmax = RU.rt.w;
  if (primary && EXACT_PRIMARY) {
    let t = rfVTrace(ro, rd, tmax); if (t < 0.) { return RfHit(false, vec3f(0.), vec3f(0.), 0.); }
    let p = ro + rd * t; return RfHit(true, p, rfVNrm(p), rfVMap(p).y);
  }
  let t = rfMarch(ro, rd, tmax); if (t < 0.) { return RfHit(false, vec3f(0.), vec3f(0.), 0.); }
  let p = ro + rd * t; return RfHit(true, p, calcN(p), map(p).y);
}

fn rfEnvBRDF(rough: f32, NoV: f32) -> vec2f {
  let c0 = vec4f(-1., -.0275, -.572, .022); let c1 = vec4f(1., .0425, 1.04, -.04);
  let r = rough * c0 + c1; let a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
  return vec2f(-1.04, 1.04) * a004 + r.zw;
}
fn rfD(NoH: f32, a: f32) -> f32 { let a2 = a * a; let d = NoH * NoH * (a2 - 1.) + 1.; return a2 / (RF_PI * d * d); }
fn rfG1(NoX: f32, a: f32) -> f32 { let a2 = a * a; return 2. * NoX / (NoX + sqrt(a2 + (1. - a2) * NoX * NoX)); }
fn rfLum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }

struct RfSurf { n: vec3f, V: vec3f, kd: vec3f, F0: vec3f, a: f32, pSpec: f32, NoV: f32, lam: bool }
fn rfSetup(n: vec3f, V: vec3f, alb: vec3f, rough: f32, metal: f32) -> RfSurf {
  var s: RfSurf; s.n = n; s.V = V; s.NoV = max(dot(n, V), 1e-3);
  s.lam = metal < .01 && rough > .95;
  s.a = max(rough * rough, .003); s.F0 = mix(vec3f(.04), alb, metal);
  if (s.lam) { s.kd = alb; s.pSpec = 0.; return s; }
  let ab = rfEnvBRDF(rough, s.NoV); let specW = s.F0 * ab.x + ab.y;
  s.kd = alb * (1. - metal) * (1. - (.04 * ab.x + ab.y));
  let ls = rfLum(specW); let ld = rfLum(s.kd);
  s.pSpec = select(clamp(ls / (ls + ld), .05, .95), 1., ld <= 1e-6);
  return s;
}
// f·cos and the sampling pdf (solid angle) for direction L.
struct RfEv { fc: vec3f, pdf: f32 }
fn rfEval(s: RfSurf, L: vec3f) -> RfEv {
  let NoL = dot(s.n, L); if (NoL <= 0.) { return RfEv(vec3f(0.), 0.); }
  var fc = s.kd / RF_PI * NoL; let pd = NoL / RF_PI;
  if (s.lam) { return RfEv(fc, pd); }
  let h = normalize(s.V + L); let NoH = max(dot(s.n, h), 0.); let VoH = max(dot(s.V, h), 0.);
  let D = rfD(NoH, s.a); let k = s.a * .5;
  let vis = .25 / ((NoL * (1. - k) + k) * (s.NoV * (1. - k) + k));
  let Fr = s.F0 + (1. - s.F0) * pow(1. - VoH, 5.);
  fc += D * vis * Fr * NoL;
  let ps = D * rfG1(s.NoV, s.a) / (4. * s.NoV);           // VNDF pdf of the reflected direction
  return RfEv(fc, (1. - s.pSpec) * pd + s.pSpec * ps);
}
fn rfSample(s: RfSurf) -> vec3f {
  let o = rfOnb(s.n); let t = o.t; let b = o.b;
  if (s.lam || rfRnd() >= s.pSpec) {
    let r1 = rfRnd(); let r2 = rfRnd(); let r = sqrt(r1); let ph = 2. * RF_PI * r2;
    return normalize(t * r * cos(ph) + b * r * sin(ph) + s.n * sqrt(max(0., 1. - r1)));
  }
  // GGX visible-normal sampling (Heitz 2018)
  let a = s.a;
  let Ve = normalize(vec3f(dot(s.V, t), dot(s.V, b), max(dot(s.V, s.n), 1e-4)));
  let Vh = normalize(vec3f(a * Ve.x, a * Ve.y, Ve.z));
  let lsq = Vh.x * Vh.x + Vh.y * Vh.y;
  let T1 = select(vec3f(1., 0., 0.), vec3f(-Vh.y, Vh.x, 0.) * inverseSqrt(max(lsq, 1e-30)), lsq > 0.);
  let T2 = cross(Vh, T1);
  let r = sqrt(rfRnd()); let ph = 2. * RF_PI * rfRnd();
  let t1 = r * cos(ph); var t2 = r * sin(ph); let sv = .5 * (1. + Vh.z);
  t2 = (1. - sv) * sqrt(max(0., 1. - t1 * t1)) + sv * t2;
  let Nh = t1 * T1 + t2 * T2 + sqrt(max(0., 1. - t1 * t1 - t2 * t2)) * Vh;
  let Ne = normalize(vec3f(a * Nh.x, a * Nh.y, max(1e-6, Nh.z)));
  let h = t * Ne.x + b * Ne.y + s.n * Ne.z;
  return reflect(-s.V, h);
}

// Solid-angle pdf of uniform cone sampling of sphere light j from x (0 if inside).
fn rfLightPdf(x: vec3f, j: i32) -> f32 {
  let L4 = F.lightPosR[j]; let D = length(L4.xyz - x); let R = L4.w;
  if (D <= R) { return 0.; }
  let s2 = R * R / (D * D); let om = s2 / (1. + sqrt(max(0., 1. - s2)));
  return 1. / (2. * RF_PI * om);
}
fn rfFindLight(p: vec3f) -> i32 {
  var j = -1; var best = .05;
  for (var i = 0; i < MAX_LIGHTS; i++) {
    if (i >= numLights()) { break; }
    let d = abs(length(p - F.lightPosR[i].xyz) - F.lightPosR[i].w);
    if (d < best) { best = d; j = i; }
  }
  return j;
}

fn rfPath(ro0: vec3f, rd0: vec3f) -> vec3f {
  var L = vec3f(0.); var thr = vec3f(1.); var ro = ro0; var rd = rd0; var pPrev = ro0; var pdfPrev = 0.;
  let maxD = i32(RU.iv.x); let rrD = i32(RU.iv.y); let tmax = RU.rt.w;
  for (var d = 0; d <= maxD; d++) {
    let h = rfHitAt(ro, rd, d == 0);
    if (!h.ok) { L += thr * sky(rd); break; }
    let p = h.p; let n = h.n;
    let m = material(p, h.id);
    if (dot(m.em, m.em) > 0.) {
      var w = 1.;
      if (d > 0 && isDirectLight(h.id)) {
        let j = rfFindLight(p);
        if (j >= 0) { let pl = rfLightPdf(pPrev, j); w = pdfPrev * pdfPrev / max(pdfPrev * pdfPrev + pl * pl, 1e-30); }
      }
      L += thr * m.em * w;
    }
    if (d == maxD) { break; }
    let s = rfSetup(n, -rd, m.alb, m.rough, m.metal);
    if (s.lam && dot(m.alb, m.alb) <= 0.) { break; }
    let q = p + n * select(.01, RU.up.w, d == 0);
    // sun (delta light): uSunCol is irradiance on a surface facing it
    if (dot(uSunCol(), uSunCol()) > 0.) {
      let l = normalize(uSunDir());
      let e = rfEval(s, l);
      if (dot(e.fc, e.fc) > 0. && rfMarch(q, l, tmax) < 0.) { L += thr * uSunCol() * e.fc; }
    }
    // sphere lights: uniform cone sampling, MIS with BSDF sampling
    for (var i = 0; i < MAX_LIGHTS; i++) {
      if (i >= numLights()) { break; }
      let c = F.lightPosR[i].xyz; let R = F.lightPosR[i].w;
      var w = c - q; let D = length(w); if (D <= R * 1.001) { continue; }
      w /= D;
      let s2 = R * R / (D * D); let om = s2 / (1. + sqrt(max(0., 1. - s2)));
      let cosT = 1. - rfRnd() * om; let sinT = sqrt(max(0., 1. - cosT * cosT)); let ph = 2. * RF_PI * rfRnd();
      let o = rfOnb(w);
      let l = normalize(o.t * sinT * cos(ph) + o.b * sinT * sin(ph) + w * cosT);
      let e = rfEval(s, l);
      if (dot(e.fc, e.fc) <= 0.) { continue; }
      let tc = D * dot(w, l); let h2 = D * D - tc * tc; let tl = tc - sqrt(max(R * R - h2, 0.));
      if (!rfLightVis(q, l, tl, c, R)) { continue; }
      let pl = 1. / (2. * RF_PI * om); let wm = pl * pl / (pl * pl + e.pdf * e.pdf);
      L += thr * F.lightCol[i].rgb * e.fc * (wm / pl);
    }
    // continue the path
    let Ln = rfSample(s);
    let e = rfEval(s, Ln);
    if (e.pdf <= 1e-8 || dot(e.fc, e.fc) <= 0.) { break; }
    thr *= e.fc / e.pdf;
    if (d >= rrD) {
      let pr = min(max(thr.r, max(thr.g, thr.b)), .95);
      if (rfRnd() >= pr) { break; }
      thr /= pr;
    }
    pPrev = q; pdfPrev = e.pdf; ro = q; rd = Ln;
  }
  return L;
}

// NaN/inf test on the bits (fast-math backends may fold x != x away).
fn rfBad(v: vec3f) -> bool { let b = bitcast<vec3u>(v) & vec3u(0x7f800000u); return any(b == vec3u(0x7f800000u)); }

@compute @workgroup_size(8, 8) fn rfMain(@builtin(global_invocation_id) g: vec3u) {
  let W = RU.band.z; let H = RU.band.w;
  if (g.x >= W || g.y >= RU.band.y) { return; }
  let x = g.x; let y = RU.band.x + g.y;
  rfS = rfPcg(x + rfPcg(y + rfPcg(RU.iv.z * 0x9e3779b9u + 1u)));
  var px = vec2f(f32(x) + .5, f32(y) + .5);
  if (RU.fw.w > .5) { px += vec2f(rfRnd(), rfRnd()) - .5; }
  let uv = vec2f(px.x / f32(W) * 2. - 1., 1. - px.y / f32(H) * 2.);
  let th = RU.eye.w;
  let rd = normalize(RU.rt.xyz * uv.x * th * f32(W) / f32(H) + RU.up.xyz * uv.y * th + RU.fw.xyz);
  var L = rfPath(RU.eye.xyz, rd);
  if (rfBad(L)) { L = vec3f(0.); }
  let i = y * W + x; let prev = rfAcc[i]; let n = prev.a;
  rfAcc[i] = vec4f(select(prev.rgb + (L - prev.rgb) / (n + 1.), L, n < .5), n + 1.);
}`;

// Same tonemap as viewer.js; nearest upsampling from the internal resolution.
const SHOW_WGSL = FULLSCREEN_VS + /* wgsl */`
struct ShowU { o: vec4f /* expo, outW, outH, - */, s: vec4u /* W, H */ }
@group(0) @binding(0) var<uniform> SU: ShowU;
@group(0) @binding(1) var<storage, read> acc: array<vec4f>;
@fragment fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let sz = SU.s.xy;
  let ip = min(vec2u(fc.xy / SU.o.yz * vec2f(sz)), sz - 1u);
  let c = 1. - exp(-max(acc[ip.y * sz.x + ip.x].rgb, vec3f(0.)) * SU.o.x);
  return vec4f(pow(c, vec3f(1. / 2.2)), 1.);
}`;

const MAXD = 64, MAX_BANDS = 4, SLOT = 256, CALIB = 15, RING = 3;
const NOPERF = { pass() { return undefined; } };

export async function createReference(gpu, { scene, sdf, scale = 0.5, budgetMs = 8, maxSamples = 256, maxDepth = 6, rrDepth = 3,
  jitter = false, steps = 256, format } = {}) {
  const { device } = gpu;
  const mesh = !!(sdf.mesh || scene.mesh);
  const voxel = sdf.grid?.h || 0;
  const diag = Math.hypot(...scene.bounds.size), tMax = Math.max(30, diag * 1.5);
  const opt = { scale, budgetMs, maxSamples, maxDepth, rrDepth, jitter };

  // ---- pipelines ----
  const v = CS | FS;
  const gWorld = layout(device, [[0, v, 'uniform'], [1, v, 'tex3d'], [2, v, 'sampler'], [3, v, 'storage'], [4, v, 'uniform'], [10, v, 'tex3d'], [11, v, 'uniform']], 'reference world');
  const gTrace = device.createBindGroupLayout({ label: 'reference trace', entries: [
    { binding: 0, visibility: CS, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 96 } },
    { binding: 1, visibility: CS, buffer: { type: 'storage' } }] });
  const traceMod = await shader(device, scene.wgsl + sdf.wgsl + TRACE_WGSL, 'reference trace');
  const pTrace = await device.createComputePipelineAsync({
    label: 'reference trace', layout: device.createPipelineLayout({ bindGroupLayouts: [gWorld, gTrace] }),
    compute: { module: traceMod, entryPoint: 'rfMain', constants: { STEPS: steps, EXACT_PRIMARY: mesh ? 0 : 1 } },
  });
  const gShow = layout(device, [[0, FS, 'uniform'], [1, FS, 'storage']], 'reference show');
  const showMod = await shader(device, SHOW_WGSL, 'reference show');
  const showPipes = new Map();
  async function showPipe(fmt) {
    if (!showPipes.has(fmt)) showPipes.set(fmt, await device.createRenderPipelineAsync({
      label: 'reference show ' + fmt, layout: device.createPipelineLayout({ bindGroupLayouts: [gShow] }),
      vertex: { module: showMod, entryPoint: 'vs' }, fragment: { module: showMod, entryPoint: 'fs', targets: [{ format: fmt }] },
    }));
    return showPipes.get(fmt);
  }
  const defFormat = format || gpu.format;
  await showPipe(defFormat);

  const frameBuf = device.createBuffer({ size: FRAME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'reference frame' });
  const frameData = new Float32Array(FRAME_FLOATS);
  const worldBG = device.createBindGroup({ layout: gWorld, entries: [{ binding: 0, resource: { buffer: frameBuf } }, ...sdf.entries] });
  const traceU = device.createBuffer({ size: SLOT * MAX_BANDS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'reference bands' });
  const showU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'reference show params' });
  const ub = new ArrayBuffer(SLOT * MAX_BANDS), uf = new Float32Array(ub), uu = new Uint32Array(ub);
  const sb = new ArrayBuffer(32), sf = new Float32Array(sb), su = new Uint32Array(sb);

  // ---- timing: own timestamp queries on the trace pass ----
  const ts = gpu.hasTimestamps;
  let qs = null, qResolve = null;
  const free = [], inFlight = [];        // inFlight: {buf, traced} resolved in a frame not yet known to be submitted
  if (ts) {
    qs = device.createQuerySet({ type: 'timestamp', count: 2, label: 'reference timestamps' });
    qResolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, label: 'reference ts resolve' });
    for (let i = 0; i < RING; i++) free.push(device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'reference ts read ' + i }));
  }
  let pendingSync = null;                // no-timestamp fallback: {t0, traced} of a calibration frame

  // ---- accumulation state ----
  let acc = null, accBG = null, showBG = null, W = 0, H = 0, n = 0, row = 0, lastKey = '', needClear = false;
  let workPx = 0, gpuMs = 0, frames = 0, measured = 0, epoch = 0;

  function ensure(w, h) {
    if (acc && w === W && h === H) return;
    acc?.destroy();
    W = w; H = h;
    acc = device.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: 'reference accum' });
    accBG = device.createBindGroup({ layout: gTrace, entries: [{ binding: 0, resource: { buffer: traceU, size: 96 } }, { binding: 1, resource: { buffer: acc } }] });
    showBG = device.createBindGroup({ layout: gShow, entries: [{ binding: 0, resource: { buffer: showU } }, { binding: 1, resource: { buffer: acc } }] });
    clear();
  }
  function clear() { n = 0; row = 0; needClear = true; }

  function plan() {
    if (!workPx) workPx = W * H / 16;
    workPx = Math.max(W * 4, Math.min(W * H * 2, workPx));
    return workPx;
  }
  function measuredMs(ms, traced) {
    if (!(ms > 0.05) || !traced) return;   // implausible / nothing traced
    gpuMs = ms; measured++;
    const want = opt.budgetMs * traced / ms;
    workPx = Math.min(workPx * 1.5, measured === 1 ? want : workPx * 0.5 + want * 0.5);
  }
  // Results of earlier frames: their encoders have been submitted by now (the caller submits once per frame).
  function collect() {
    while (inFlight.length) {
      const f = inFlight.shift();
      f.buf.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(f.buf.getMappedRange(0, 16));
        const ms = Number(t[1] - t[0]) / 1e6;
        f.buf.unmap(); free.push(f.buf);
        if (f.epoch === epoch) measuredMs(ms, f.traced);
      }, () => { free.push(f.buf); });
    }
    if (pendingSync) {
      const p = pendingSync; pendingSync = null;
      device.queue.onSubmittedWorkDone().then(() => { if (p.epoch === epoch) measuredMs(performance.now() - p.t0, p.traced); });
    }
  }

  function trace(enc, state, cam, outW, outH) {
    collect();
    if (typeof document !== 'undefined' && document.hidden) return;
    const sc = Math.min(1, Math.max(0.05, state.refScale ?? opt.scale));
    ensure(Math.max(1, Math.round(outW * sc)), Math.max(1, Math.round(outH * sc)));
    const depth = Math.min(MAXD, Math.max(0, (state.refDepth ?? opt.maxDepth) | 0));
    const target = state.refSamples ?? opt.maxSamples;
    packFrame(frameData, scene.uniforms(state), state);
    const t9 = frameData[9]; frameData[9] = 0;     // time: not part of the key (no WGSL scene reads it)
    const key = [W, H, ...cam.eye, ...cam.r, ...cam.u, ...cam.f, cam.th, depth, opt.rrDepth, opt.jitter, ...frameData].join('|');
    frameData[9] = t9;
    if (key !== lastKey) { lastKey = key; clear(); }
    if (needClear) { enc.clearBuffer(acc); needClear = false; }
    if (n >= target) return;
    device.queue.writeBuffer(frameBuf, 0, frameData);

    let rows = Math.max(8, Math.ceil(plan() / W)), traced = 0, nb = 0;
    const bands = [];
    while (rows > 0 && n < target && nb < MAX_BANDS) {
      const h = Math.min(rows, H - row), o = nb * SLOT / 4;
      uf.set([...cam.eye, cam.th, ...cam.r, tMax, ...cam.u, mesh ? 0.01 : Math.max(0.01, 0.5 * voxel), ...cam.f, opt.jitter ? 1 : 0], o);
      uu.set([depth, opt.rrDepth, n, 0, row, h, W, H], o + 16);
      bands.push(h);
      traced += W * h; rows -= h; row += h; nb++;
      if (row >= H) { row = 0; n++; }
    }
    device.queue.writeBuffer(traceU, 0, ub, 0, nb * SLOT);
    const timed = ts && free.length > 0;
    const calib = !ts && frames % CALIB === 0;
    frames++;
    const pass = enc.beginComputePass({ label: 'reference',
      timestampWrites: timed ? { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : undefined });
    pass.setPipeline(pTrace);
    pass.setBindGroup(0, worldBG);
    bands.forEach((h, i) => {
      pass.setBindGroup(1, accBG, [i * SLOT]);
      pass.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(h / 8));
    });
    pass.end();
    if (timed) {
      const buf = free.pop();
      enc.resolveQuerySet(qs, 0, 2, qResolve, 0);
      enc.copyBufferToBuffer(qResolve, 0, buf, 0, 16);
      inFlight.push({ buf, traced, epoch });
    }
    if (calib) pendingSync = { t0: performance.now(), traced, epoch };
  }

  function show(enc, target, state, { loadOp = 'clear', viewport } = {}) {
    if (!acc) return;
    const view = target.createView ? target.createView() : target.view;
    const fmt = target.format || defFormat;
    const pipe = showPipes.get(fmt);
    if (!pipe) { showPipe(fmt); return; }      // compiles in the background; shows from the next frame
    sf[0] = state.expo ?? 1; sf[1] = target.width; sf[2] = target.height; sf[3] = 0;
    su[4] = W; su[5] = H; su[6] = 0; su[7] = 0;
    device.queue.writeBuffer(showU, 0, sb);
    const perf = state.perf || NOPERF;
    const pass = enc.beginRenderPass({ label: 'reference show', timestampWrites: perf.pass('reference show'),
      colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    if (viewport) { pass.setViewport(0, 0, target.width, target.height, 0, 1); pass.setScissorRect(...viewport); }
    pass.setPipeline(pipe); pass.setBindGroup(0, showBG); pass.draw(3);
    pass.end();
  }

  function render(enc, target, state, cam) {
    trace(enc, state, cam, target.width, target.height);
    show(enc, target, state);
  }

  async function readHdr() {
    if (!acc) return null;
    const rb = device.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(acc, 0, rb, 0, W * H * 16);
    device.queue.submit([e.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return out;
  }

  return {
    render, trace, show, readHdr,
    reset() { lastKey = ''; clear(); frames = 0; measured = 0; epoch++; },
    get samples() { return n; },                // complete passes: every pixel has at least this many paths
    get done() { return n >= opt.maxSamples; },
    get hdr() { return acc; },
    get size() { return [W, H]; },
    get gpuMs() { return gpuMs; },
    get pathsPerFrame() { return Math.round(workPx); },
    options: opt,
  };
}
