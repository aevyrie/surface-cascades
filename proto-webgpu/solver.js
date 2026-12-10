// Solver (WebGPU port of proto/solver.js): traces and merges the cascades top-down (one compute pass per cascade),
// then integrates irradiance + L1 SH per probe (compute). Provides the WGSL lookups irrAt, directLight, radianceAt.
//
// GPU data (all storage buffers, no packed textures):
//   cellIdx  i32 per cell, all levels: level offset + x + nx*(y + ny*z) -> global probe index g, or -1
//   probes   2 vec4f per global probe: (pos, 1), (nrm, 0)
//   irr      5 vec4f per global probe: cosine irradiance about the probe normal, Σ L dω, Σ L d.xyz dω
//   rad[2]   ping-pong pair, vec2u per texel (rgba16f packed with pack2x16float): level i, probe k, octahedral texel
//            (x, y) at radBase_i + k*r*r + y*r + x. rgb = merged radiance [start, ∞), a = hit coverage in [start, end].
//            The cascade pass writes the current one and reads the previous frame's (temporal) from the other, so the
//            WebGL "radiance atlas" copy is gone: lookups read the current buffer directly.
//   links    per level (except the top), linker.js layout as is: 16 floats per probe (8 parent indices, 8 weights).
// The level table and frame settings are in a uniform (binding 9). See gpu.js for the @group(0) binding table.
//
// API: createSolver(gpu, {scene, sdf, levels, links, bounds}) -> { update(enc, state), entries(kind), lookupWgsl,
//      cascades, interpModes, nTot }   (update records its passes into the caller's command encoder)
import { createMovers } from './movers.js';
import { MAXLV, shader, layout, storage, uniform, worldLayout, dispatch1D, CS } from './gpu.js';

const NOPERF = { pass() { return undefined; } };
export const INTERP_MODES = ['plain', 'vis', 'fix', 'fix8'];
const WG = 64;

const LOOKUP_WGSL = /* wgsl */`
const RC_PI: f32 = 3.14159265;
const MAXLV: i32 = ${MAXLV};
struct SolverU {
  gridMin: vec4f,                    // xyz = probe grid origin (bounds.min), w = number of levels
  lvA: array<vec4i, ${MAXLV}>,       // (r, radiance texel base, -, global probe base)
  lvB: array<vec4i, ${MAXLV}>,       // (nx, ny, nz, cell index offset)
  lvC: array<vec4f, ${MAXLV}>,       // (spacing, start, end, -)
  bmin: vec4f, bmax: vec4f,          // scene bounds (interval traces)
  flags: vec4f,                      // (bounce, temporal, mode, nTot)
  lodCam: vec4f,                     // LOD: xyz = camera, w = level-0 range R
  lodP: vec4f,                       // LOD: (on, band, hit bounce reads cascade 0, -)
}
@group(0) @binding(5) var<storage, read> cellIdx: array<i32>;
@group(0) @binding(6) var<storage, read> probes: array<vec4f>;
@group(0) @binding(7) var<storage, read> probeIrr: array<vec4f>;
@group(0) @binding(8) var<storage, read> rad: array<vec2u>;
@group(0) @binding(9) var<uniform> SV: SolverU;

fn numLv() -> i32 { return i32(SV.gridMin.w + .5); }
fn sgn2(v: vec2f) -> vec2f { return select(vec2f(-1.), vec2f(1.), v >= vec2f(0.)); }
fn octDec(e: vec2f) -> vec3f {
  var v = vec3f(e, 1. - abs(e.x) - abs(e.y));
  if (v.z < 0.) { v = vec3f((1. - abs(v.yx)) * sgn2(v.xy), v.z); }
  return normalize(v);
}
fn octEnc(v0: vec3f) -> vec2f {
  let v = v0 / (abs(v0.x) + abs(v0.y) + abs(v0.z));
  if (v.z >= 0.) { return v.xy; }
  return (1. - abs(v.yx)) * sgn2(v.xy);
}
fn unpackRad(u: vec2u) -> vec4f { return vec4f(unpack2x16float(u.x), unpack2x16float(u.y)); }
fn packRad(v: vec4f) -> vec2u { return vec2u(pack2x16float(v.xy), pack2x16float(v.zw)); }

// Global probe index (level base + local) of grid cell c in level lv, or -1.
fn cellProbe(lv: i32, c: vec3i) -> i32 {
  let B = SV.lvB[lv];
  if (any(c < vec3i(0)) || any(c >= B.xyz)) { return -1; }
  return cellIdx[B.w + c.x + B.x * (c.y + B.y * c.z)];
}
fn probePos(g: i32) -> vec3f { return probes[2 * g].xyz; }
fn probeNrm(g: i32) -> vec3f { return probes[2 * g + 1].xyz; }
fn probeData(g: i32, i: i32) -> vec4f { return probeIrr[5 * g + i]; }
fn shIrr(g: i32, n: vec3f) -> vec3f {
  return max(.25 * probeData(g, 1).rgb + .5 * (probeData(g, 2).rgb * n.x + probeData(g, 3).rgb * n.y + probeData(g, 4).rgb * n.z), vec3f(0.));
}
fn corner(j: i32) -> vec3i { return vec3i(j & 1, (j >> 1) & 1, j >> 2); }
// Camera-relative LOD (INTERFACES.md "Solver / LOD"): level i is kept up to date within R*2^i of the camera;
// lookups read the finest level whose range covers p, blending to the next over the last \`band\` of each range.
// 0 everywhere when LOD is off.
fn lodLevel(p: vec3f) -> f32 {
  if (SV.lodP.x < .5) { return 0.; }
  let d = length(p - SV.lodCam.xyz); var Ri = SV.lodCam.w;
  for (var i = 0; i < MAXLV; i++) {
    if (i >= numLv() - 1) { return f32(i); }
    if (d < Ri) { return f32(i) + smoothstep(Ri * (1. - SV.lodP.y), Ri, d); }
    Ri *= 2.;
  }
  return f32(numLv() - 1);
}
// Fallback for points with no usable probe of level lv0 nearby: L1-SH irradiance from the finest level >= lv0 whose
// probes cover the point.
fn irrFallback(p: vec3f, n: vec3f, lv0: i32) -> vec3f {
  var best = vec3f(0.);
  for (var lv = lv0; lv < MAXLV; lv++) {
    if (lv >= numLv()) { break; }
    let s = SV.lvC[lv].x;
    let g = (p - SV.gridMin.xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
    var acc = vec3f(0.); var ws = 0.;
    for (var j = 0; j < 8; j++) {
      let o = corner(j);
      let k = cellProbe(lv, b + o); if (k < 0) { continue; }
      let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
      let fr = smoothstep(-s, 0., dot(probePos(k) - p, n));
      let w = tri * (.05 + fr);
      acc += w * shIrr(k, n); ws += w;
    }
    if (ws > 0.) { best = acc / ws; }
    if (ws > .15) { return best; }
  }
  return best;
}
// Diffuse irradiance at p (normal n) from the probes of level lv (normal-similarity^2 x trilinear).
fn irrLv(lv: i32, p: vec3f, n: vec3f, vis: bool) -> vec3f {
  let s0 = SV.lvC[lv].x;
  let g = (p - SV.gridMin.xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; var wr = 0.;
  for (var j = 0; j < 8; j++) {
    let o = corner(j);
    let k = cellProbe(lv, b + o); if (k < 0) { continue; }
    let pp = probePos(k); let pn = probeNrm(k);
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, pn), 0.);
    var w = tri * nd * nd * smoothstep(-.75 * s0, -.25 * s0, dot(pp - p, n));
    if (vis && w > 0.) {
      let a = p + n * .02; let dv = pp - a; let L = length(dv);
      if (L > .02 && trace(a, dv / L, 0., L - .01) >= 0.) { w = 0.; }
    }
    wr += w; w += 1e-4 * tri;
    acc += w * probeData(k, 0).rgb; ws += w;
  }
  var E = select(vec3f(0.), acc / ws, ws > 0.);
  if (wr < .1) { E = mix(irrFallback(p, n, lv), E, wr / .1); }
  return E;
}
// Cascade-0 irradiance (with LOD: the finest active level at p, blended across range boundaries), then the
// mover-probe hook (identity in solver passes; movers.js in the viewer).
fn irrAt(p: vec3f, n: vec3f, vis: bool) -> vec3f {
  let lo = lodLevel(p); let la = i32(lo); let fb = lo - f32(la);
  var E = irrLv(la, p, n, vis);
  if (fb > .001) { E = mix(E, irrLv(min(la + 1, numLv() - 1), p, n, vis), fb); }
  return moverIrr(p, n, E);
}
// Debug helpers for the viewer.
fn probeCountAt(p: vec3f, n: vec3f, vis: bool) -> i32 {
  let g = (p - SV.gridMin.xyz) / SV.lvC[0].x - .5; let b = vec3i(floor(g)); var cnt = 0;
  for (var j = 0; j < 8; j++) {
    let k = cellProbe(0, b + corner(j)); if (k < 0) { continue; }
    let pp = probePos(k); if (dot(n, probeNrm(k)) <= 0.) { continue; }
    if (vis) { let a = p + n * .02; let dv = pp - a; let L = length(dv); if (L > .02 && trace(a, dv / L, 0., L - .01) >= 0.) { continue; } }
    cnt++;
  }
  return cnt;
}
fn probeNormalAt(p: vec3f, n: vec3f) -> vec3f {
  let g = (p - SV.gridMin.xyz) / SV.lvC[0].x - .5; let b = vec3i(floor(g)); var best = 1e9; var r = vec3f(0.);
  for (var j = 0; j < 8; j++) {
    let k = cellProbe(0, b + corner(j)); if (k < 0) { continue; }
    let d = length(probePos(k) - p); if (d < best) { best = d; r = probeNrm(k); }
  }
  return r;
}

// Soft shadow toward a light (cone march, outer penumbra from tanA). Contact (d < 1 mm) and step exhaustion are
// occluded; direct-light emitters are transparent.
fn softShadow(ro: vec3f, rd: vec3f, tmax: f32, tanA0: f32) -> f32 {
  var res = 1.; var t = .01; let tanA = max(tanA0, .004);
  for (var i = 0; i < 128; i++) {
    let h = map(ro + rd * t);
    var d = h.x;
    if (!isDirectLight(h.y)) {
      if (d < .001) { return 0.; }
      res = min(res, d / (tanA * t));
    } else { d = max(d, .01); }
    t += clamp(d, .002, .5);
    if (t >= tmax) { return res * res * (3. - 2. * res); }
  }
  return 0.;
}
// Illuminance factor of a sphere light (radiance 1) with horizon clipping (Lagarde & de Rousiers 2014).
fn sphereIllum(cosT: f32, sinA: f32) -> f32 {
  let s2 = sinA * sinA;
  if (cosT * cosT > s2) { return RC_PI * s2 * max(cosT, 0.); }
  let sinT = sqrt(max(1. - cosT * cosT, 1e-6));
  let x = sqrt(max(1. / s2 - 1., 1e-6)); let y = clamp(-x * cosT / sinT, -1., 1.);
  let st = sinT * sqrt(1. - y * y);
  return max((cosT * acos(y) - x * st) * s2 + atan(st / x), 0.);
}
// Irradiance from the sun + sphere lights, with SDF soft shadows.
fn directLight(p: vec3f, n: vec3f) -> vec3f {
  var E = vec3f(0.); let ro = p + n * .01;
  if (dot(uSunCol(), uSunCol()) > 0.) {
    let l = normalize(uSunDir()); let c = dot(n, l);
    if (c > 0.) { E += uSunCol() * c * softShadow(ro, l, 30., .02); }
  }
  for (var i = 0; i < MAX_LIGHTS; i++) {
    if (i >= numLights()) { break; }
    let lp = F.lightPosR[i];
    let lv = lp.xyz - p; let D = length(lv); let R = lp.w; let l = lv / D;
    let sinA = min(R / max(D, 1e-3), .999);
    let f = sphereIllum(dot(n, l), sinA);
    if (f <= 0.) { continue; }
    E += F.lightCol[i].rgb * f * softShadow(ro, l, max(D - R, .01), sinA / sqrt(1. - sinA * sinA));
  }
  return E;
}

// Bilinear radiance fetch inside one probe's r×r octahedral tile; uv in texel units.
fn radBilinear(base: i32, r: i32, uv: vec2f) -> vec4f {
  let t = uv - .5; let i0 = vec2i(floor(t)); let f = t - floor(t);
  let i1 = min(i0 + 1, vec2i(r - 1));
  let a = unpackRad(rad[base + i0.y * r + i0.x]); let b = unpackRad(rad[base + i0.y * r + i1.x]);
  let c = unpackRad(rad[base + i1.y * r + i0.x]); let d = unpackRad(rad[base + i1.y * r + i1.x]);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
// Radiance from level lv around dir at p (bilinear in direction, normal-weighted trilinear over 8 probes).
fn radLevel(lv: i32, p: vec3f, n: vec3f, dir: vec3f) -> vec4f {
  let A = SV.lvA[lv]; let r = A.x; let rf = f32(r);
  let uv = clamp((octEnc(dir) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5));
  let g = (p - SV.gridMin.xyz) / SV.lvC[lv].x - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec4f(0.); var ws = 0.;
  for (var j = 0; j < 8; j++) {
    let o = corner(j);
    let gk = cellProbe(lv, b + o); if (gk < 0) { continue; }
    let k = gk - A.w;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, probeNrm(gk)), 0.);
    let w = tri * nd * nd + 1e-4 * tri;
    acc += w * radBilinear(A.y + k * r * r, r, uv); ws += w;
  }
  return select(vec4f(0.), acc / ws, ws > 0.);
}
// Prefiltered incoming radiance around dir (rough 0..1); see INTERFACES.md radianceAt. radFrom starts the
// front-to-back composite at level ls (LOD: finer levels are stale there).
fn radFrom(ls: i32, p: vec3f, n: vec3f, dir: vec3f, lf: f32) -> vec3f {
  let lc = clamp(lf, f32(ls), f32(numLv() - 1));
  let c0 = i32(floor(lc)); let c1 = min(c0 + 1, numLv() - 1); let fr = lc - f32(c0);
  var acc = vec3f(0.); var r0 = vec3f(0.); var r1 = vec3f(0.); var T = 1.;
  for (var lv = ls; lv < MAXLV; lv++) {
    if (lv > c1) { break; }
    let s = radLevel(lv, p, n, dir);
    if (lv == c0) { r0 = acc + T * s.rgb; }
    if (lv == c1) { r1 = acc + T * s.rgb; break; }
    acc += T * s.a * s.rgb; T *= 1. - s.a;
  }
  return mix(r0, r1, fr);
}
fn radianceAt(p: vec3f, n: vec3f, dir: vec3f, rough: f32) -> vec3f {
  let a = rough * rough; let lobe = max(2.5 * a, .01);
  let lf = log2(.89 / lobe);
  let lo = lodLevel(p); let la = i32(lo); let fb = lo - f32(la);
  var Lr = radFrom(la, p, n, dir, lf);
  if (fb > .001) { Lr = mix(Lr, radFrom(min(la + 1, numLv() - 1), p, n, dir, lf), fb); }
  if (lf < 0.) { Lr = mix(Lr, irrAt(p, n, false) / RC_PI, clamp(-lf, 0., 1.)); }
  return Lr;   // sun/sphere lights are NOT included (viewer adds their specular analytically)
}
// Per-pixel near trace support ("cascade -1"): the level whose merged radiance a pixel's short rays fall back to,
// its interval start (the rays' length), and Σ w[i]·(level-lv merged radiance in dirs[i]) with one shared 8-probe lookup.
fn nearLevel(p: vec3f, lmin: i32) -> i32 { return clamp(max(i32(lodLevel(p)), lmin), 1, max(numLv() - 1, 1)); }
fn nearLevelStart(lv: i32) -> f32 { return SV.lvC[lv].y; }
fn radLevelSum(lv: i32, p: vec3f, n: vec3f, dirs: array<vec3f, 16>, w: array<f32, 16>, nd: i32) -> vec3f {
  let A = SV.lvA[lv]; let r = A.x; let rf = f32(r);
  var uv: array<vec2f, 16>;
  for (var i = 0; i < 16; i++) { if (i >= nd) { break; } uv[i] = clamp((octEnc(dirs[i]) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5)); }
  let g = (p - SV.gridMin.xyz) / SV.lvC[lv].x - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.;
  for (var j = 0; j < 8; j++) {
    let o = corner(j);
    let gk = cellProbe(lv, b + o); if (gk < 0) { continue; }
    let k = gk - A.w;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd2 = max(dot(n, probeNrm(gk)), 0.);
    let wp = tri * nd2 * nd2 + 1e-4 * tri;
    var sm = vec3f(0.);
    for (var i = 0; i < 16; i++) { if (i >= nd) { break; } if (w[i] > 0.) { sm += w[i] * radBilinear(A.y + k * r * r, r, uv[i]).rgb; } }
    acc += wp * sm; ws += wp;
  }
  return select(vec3f(0.), acc / ws, ws > 0.);
}
`;

export const MOVER_STUB = 'fn moverIrr(p: vec3f, n: vec3f, E: vec3f) -> vec3f { return E; }\nfn moverAt(p: vec3f, n: vec3f) -> bool { return false; }\n';

// Ray-hit helpers shared by the cascade, near-field and mover passes.
export const HIT_WGSL = /* wgsl */`
struct Hit { t: f32, q: vec3f }
// Interval trace. A start point behind a wall (inside solid, or outside the scene bounds where the boundary is
// solid) counts as a hit at the start.
fn traceI(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> Hit {
  let A = ro + rd * tmin;
  let c = clamp(A, SV.bmin.xyz + 1e-3, SV.bmax.xyz - 1e-3);
  if (map(c).x < 0. && (any(c != A) || tmin > 0.)) { return Hit(tmin, c); }
  let t = trace(ro, rd, tmin, tmax);
  return Hit(t, ro + rd * max(t, 0.));
}
// Outgoing radiance at a ray hit: emission (minus direct lights) + diffuse direct light + bounce (LOD: the finest
// active level, or cascade 0 everywhere with lodHit=c0). Points inside solid are first pushed onto the surface.
fn shadeHit(q0: vec3f) -> vec3f {
  var q = q0;
  for (var i = 0; i < 4; i++) { let d = map(q).x; if (d > -.003) { break; } q -= calcN(q) * d; }
  let m = map(q); let mt = material(q, m.y);
  var L = select(mt.em, vec3f(0.), isDirectLight(m.y));
  if (dot(mt.alb, mt.alb) > 0.) {
    let n = calcN(q);
    var E = directLight(q, n);
    if (SV.flags.x > .5) {
      if (SV.lodP.z > .5) { E += irrLv(0, q + n * .01, n, false); } else { E += irrAt(q + n * .01, n, false); }
    }
    L += mt.alb * E / RC_PI;
  }
  return L;
}
`;

// One invocation per (probe, octahedral texel). Full mode: probes 0..N-1 of the level, ping-pong (prev from radPrev).
// LOD mode (listOff >= 0): N entries of act[] = (k << 1) | fresh, written in place (prev = own texel of radOut).
const CASCADE_WGSL = /* wgsl */`
struct CascU { r: i32, N: i32, uR: i32, hasUpper: i32, start: f32, end: f32, base: i32, upBase: i32, pBase: i32, upPBase: i32, listOff: i32, inPlace: i32 }
@group(1) @binding(0) var<uniform> C: CascU;
@group(1) @binding(1) var<storage, read> links: array<vec4f>;
@group(1) @binding(2) var<storage, read_write> radOut: array<vec2u>;
@group(1) @binding(3) var<storage, read> radPrev: array<vec2u>;
@group(1) @binding(4) var<storage, read> act: array<i32>;
${HIT_WGSL}
fn upperTexel(pk: i32, puv: vec2i) -> vec3f { return unpackRad(radOut[C.upBase + pk * C.uR * C.uR + puv.y * C.uR + puv.x]).rgb; }
fn upperAvg(pk: i32, puv: vec2i) -> vec3f {
  return .25 * (upperTexel(pk, puv) + upperTexel(pk, puv + vec2i(1, 0)) + upperTexel(pk, puv + vec2i(0, 1)) + upperTexel(pk, puv + vec2i(1, 1)));
}

@compute @workgroup_size(${WG}) fn cascade(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let t = i32(gid.x + gid.y * nwg.x * ${WG}u);
  let rr = C.r * C.r; let item = t / rr;
  if (item >= C.N) { return; }
  let ti = t - item * rr; let uv = vec2i(ti % C.r, ti / C.r);
  var k = item; var fresh = 0.;
  if (C.listOff >= 0) { let v = act[C.listOff + item]; k = v >> 1u; fresh = f32(v & 1); }
  let d = octDec((vec2f(uv) + .5) / f32(C.r) * 2. - 1.);
  let P = probePos(C.pBase + k);
  let mode = i32(SV.flags.z + .5);
  var L = vec3f(0.); var a = 0.;
  var idx: array<i32, 8>; var ww: array<f32, 8>; var wsum = 0.;
  for (var j = 0; j < 8; j++) { idx[j] = -1; ww[j] = 0.; }
  if (C.hasUpper != 0) {
    let i0 = links[4 * k]; let i1 = links[4 * k + 1]; let w0 = links[4 * k + 2]; let w1 = links[4 * k + 3];
    for (var j = 0; j < 4; j++) {
      idx[j] = i32(round(i0[j])); idx[j + 4] = i32(round(i1[j]));
      ww[j] = w0[j]; ww[j + 4] = w1[j];
    }
    for (var j = 0; j < 8; j++) { if (idx[j] >= 0) { wsum += ww[j]; } }
  }
  let puv = uv * 2;
  if (C.hasUpper != 0 && mode >= 2 && wsum > 0.) {
    // Bilinear/trilinear fix: per parent, trace P+d*start -> Q+d*end (continuous path), then composite with that
    // parent's radiance. Mode 2: 4 parent sub-directions, mode 3: child direction only.
    for (var j = 0; j < 8; j++) {
      if (idx[j] < 0 || ww[j] <= 0.) { continue; }
      let pk = idx[j];
      let Q = probePos(C.upPBase + pk);
      if (mode == 2) {
        var Lj = vec3f(0.); var aj = 0.;
        for (var i = 0; i < 4; i++) {
          let so = vec2i(i & 1, i >> 1);
          let di = octDec((vec2f(puv + so) + .5) / f32(C.uR) * 2. - 1.);
          let A = P + di * C.start; var v = Q + di * C.end - A; let len = length(v); v /= max(len, 1e-5);
          var h = Hit(-1., A); if (len > 1e-4) { h = traceI(A, v, 0., len); }
          if (h.t >= 0.) { Lj += shadeHit(h.q); aj += 1.; } else { Lj += upperTexel(pk, puv + so); }
        }
        L += ww[j] * .25 * Lj; a += ww[j] * .25 * aj;
      } else {
        let A = P + d * C.start; var v = Q + d * C.end - A; let len = length(v); v /= max(len, 1e-5);
        var h = Hit(-1., A); if (len > 1e-4) { h = traceI(A, v, 0., len); }
        if (h.t >= 0.) { L += ww[j] * shadeHit(h.q); a += ww[j]; }
        else { L += ww[j] * upperAvg(pk, puv); }
      }
    }
  } else {
    let h = traceI(P, d, C.start, C.end);
    if (h.t >= 0.) { L = shadeHit(h.q); a = 1.; }
    else if (C.hasUpper != 0) {
      for (var j = 0; j < 8; j++) {
        if (idx[j] < 0 || ww[j] <= 0.) { continue; }
        L += ww[j] * upperAvg(idx[j], puv);
      }
    } else { L = sky(d); }
  }
  let oi = C.base + k * rr + ti;
  var o = vec4f(L, a);
  let tmp = SV.flags.y * (1. - fresh);
  if (tmp > 0.) {
    var pv: vec4f;
    if (C.inPlace != 0) { pv = unpackRad(radOut[oi]); } else { pv = unpackRad(radPrev[oi]); }
    o = mix(o, pv, tmp);
  }
  radOut[oi] = packRad(o);
}`;

// LOD near field: for every updated probe of level >= 1, trace [0, start) in RN x RN octahedral directions; on a
// miss use the level's stored merged radiance (box average of its r/RN x r/RN texels). irradiance(NEAR) integrates it.
const RN = 8;
const NEAR_WGSL = /* wgsl */`
struct ListU { count: i32, listOff: i32, nearBase: i32, useList: i32 }
@group(1) @binding(0) var<uniform> LU: ListU;
@group(1) @binding(1) var<storage, read> act: array<i32>;
@group(1) @binding(2) var<storage, read_write> nearOut: array<vec2u>;
${HIT_WGSL}
@compute @workgroup_size(${WG}) fn nearField(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let t = i32(gid.x + gid.y * nwg.x * ${WG}u);
  let item = t / ${RN * RN}; if (item >= LU.count) { return; }
  let ti = t - item * ${RN * RN}; let uv = vec2i(ti % ${RN}, ti / ${RN});
  let g = act[LU.listOff + item] >> 1u;
  var lv = 0;
  for (var i = 1; i < MAXLV; i++) { if (i < numLv() && g >= SV.lvA[i].w) { lv = i; } }
  let A = SV.lvA[lv]; let k = g - A.w; let r = A.x; let b = max(r / ${RN}, 1);
  let d = octDec((vec2f(uv) + .5) / ${RN}. * 2. - 1.);
  let h = traceI(probePos(g), d, 0., SV.lvC[lv].y);
  var L = vec3f(0.);
  if (h.t >= 0.) { L = shadeHit(h.q); }
  else {
    let t0 = A.y + k * r * r;
    for (var y = 0; y < b; y++) { for (var x = 0; x < b; x++) { L += unpackRad(rad[t0 + (uv.y * b + y) * r + uv.x * b + x]).rgb; } }
    L /= f32(b * b);
  }
  nearOut[(g - LU.nearBase) * ${RN * RN} + ti] = packRad(vec4f(L, 1.));
}`;

// Per-probe integration (global index g), one invocation per probe computing all 5 outputs. Full mode: g = 0..nTot-1;
// list mode: g from act[]. NEAR (override): integrate the probe's RN x RN near-field tile instead of its radiance.
const IRR_WGSL = /* wgsl */`
override NEAR: bool = false;
struct ListU { count: i32, listOff: i32, nearBase: i32, useList: i32 }
@group(1) @binding(0) var<storage, read_write> irrOut: array<vec4f>;
@group(1) @binding(1) var<uniform> LU: ListU;
@group(1) @binding(2) var<storage, read> act: array<i32>;
@group(1) @binding(3) var<storage, read> nearIn: array<vec2u>;
@compute @workgroup_size(${WG}) fn irradiance(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let t = i32(gid.x + gid.y * nwg.x * ${WG}u);
  if (t >= LU.count) { return; }
  var g = t; if (LU.useList != 0) { g = act[LU.listOff + t] >> 1u; }
  var lv = 0;
  for (var i = 1; i < MAXLV; i++) { if (i < numLv() && g >= SV.lvA[i].w) { lv = i; } }
  let A = SV.lvA[lv]; let k = g - A.w;
  var r = A.x; var base = A.y + k * r * r;
  if (NEAR) { r = ${RN}; base = (g - LU.nearBase) * ${RN * RN}; }
  let n = probeNrm(g);
  // Octahedral texels are not equal-area: weight by the texel solid angle ~ 1/|v|^3 (v on the L1 octahedron) and
  // normalise so a uniform field integrates exactly (slot 0: E = pi * cosine-weighted mean radiance).
  var E0 = vec3f(0.); var E1 = vec3f(0.); var Ex = vec3f(0.); var Ey = vec3f(0.); var Ez = vec3f(0.);
  var W0 = 0.; var W1 = 0.;
  for (var y = 0; y < r; y++) {
    for (var x = 0; x < r; x++) {
      let e = (vec2f(f32(x), f32(y)) + .5) / f32(r) * 2. - 1.;
      let l1 = length(vec3f(e, 1. - abs(e.x) - abs(e.y)));
      let d = octDec(e); let om = 1. / (l1 * l1 * l1);
      var src: vec2u;
      if (NEAR) { src = nearIn[base + y * r + x]; } else { src = rad[base + y * r + x]; }
      let L = unpackRad(src).rgb * om;
      let c = max(dot(n, d), 0.);
      E0 += L * c; W0 += c * om;
      E1 += L; Ex += L * d.x; Ey += L * d.y; Ez += L * d.z; W1 += om;
    }
  }
  let s1 = 4. * RC_PI / max(W1, 1e-12);
  irrOut[5 * g] = vec4f(select(vec3f(0.), E0 * RC_PI / W0, W0 > 0.), 1.);
  irrOut[5 * g + 1] = vec4f(E1 * s1, 1.);
  irrOut[5 * g + 2] = vec4f(Ex * s1, 1.);
  irrOut[5 * g + 3] = vec4f(Ey * s1, 1.);
  irrOut[5 * g + 4] = vec4f(Ez * s1, 1.);
}`;

// CPU side of the LOD (verbatim from proto/solver.js): per level, probes bucketed into chunks of 8^3 cells so the
// active set for a camera position is found by visiting only nearby chunks. Link layout: 16 floats per probe.
function buildLodGrids(levels, links, bounds) {
  return levels.map((lv, i) => {
    const C = 8, cs = lv.s * C, cd = lv.dims.map(d => Math.max(1, Math.ceil(d / C)));
    const nC = cd[0] * cd[1] * cd[2], N = lv.N;
    const pos = new Float32Array(N * 3), cid = new Int32Array(N), cstart = new Int32Array(nC + 1);
    for (let k = 0; k < N; k++) {
      const p = lv.pos[k]; pos.set(p, k * 3);
      const c = [0, 1, 2].map(a => Math.min(cd[a] - 1, Math.max(0, Math.floor((p[a] - bounds.min[a]) / cs))));
      cid[k] = c[0] + cd[0] * (c[1] + cd[1] * c[2]); cstart[cid[k] + 1]++;
    }
    for (let c = 0; c < nC; c++) cstart[c + 1] += cstart[c];
    const fill = cstart.slice(0, nC), order = new Int32Array(N);
    for (let k = 0; k < N; k++) order[fill[cid[k]]++] = k;
    let par = null;
    if (links[i]) {
      par = new Int32Array(N * 8);
      const t = links[i].plain;
      for (let k = 0; k < N; k++) for (let j = 0; j < 8; j++) par[k * 8 + j] = t[k * 16 + j];
    }
    return { s: lv.s, cs, cd, N, pos, order, cstart, par,
      act: new Int32Array(N), flags: new Uint8Array(N), nAct: 0,
      actStamp: new Int32Array(N).fill(-9), parStamp: new Int32Array(N).fill(-9), lastAct: new Int32Array(N).fill(-9) };
  });
}

export async function createSolver(gpu, { scene, sdf, levels, links, bounds, frameBuffer }) {
  const { device } = gpu;
  if (levels.length > MAXLV) throw new Error('solver supports at most ' + MAXLV + ' levels');
  const prelude = scene.wgsl + sdf.wgsl + LOOKUP_WGSL + MOVER_STUB;
  const L0 = scene.probes.l0 ?? levels[0].s * 1.92;
  const maxRay = scene.probes.maxRay ?? scene.probes.maxRange ?? Math.hypot(...bounds.size);

  // Layout: per level radiance base (texels) and global probe base.
  let radBase = 0, base = 0;
  const cascades = levels.map((lv, i) => {
    const r = 4 * Math.pow(2, i);
    const start = L0 * (Math.pow(2, i) - 1);
    const end = i === levels.length - 1 ? maxRay : L0 * (Math.pow(2, i + 1) - 1);
    const c = { N: lv.N, s: lv.s, r, start, end, radBase, base };
    radBase += lv.N * r * r; base += lv.N;
    return c;
  });
  const nTot = base, nTexels = radBase;
  const maxBind = device.limits.maxStorageBufferBindingSize;
  if (nTexels * 8 > maxBind) throw new Error(`radiance buffer ${(nTexels * 8 / 2 ** 20).toFixed(0)} MB exceeds maxStorageBufferBindingSize`);

  // Probes (pos, nrm) by global index.
  const pa = new Float32Array(Math.max(1, nTot) * 8);
  levels.forEach((lv, i) => {
    for (let k = 0; k < lv.N; k++) {
      const g = cascades[i].base + k, p = lv.pos[k], n = lv.nrm[k];
      pa.set([p[0], p[1], p[2], 1, n[0], n[1], n[2], 0], g * 8);
    }
  });
  const probeBuf = storage(device, pa, 'probes');
  // Cell -> global probe index, all levels.
  const idxOff = []; let nCells = 0;
  levels.forEach(lv => { idxOff.push(nCells); nCells += lv.dims[0] * lv.dims[1] * lv.dims[2]; });
  if (nCells * 4 > maxBind) throw new Error('cell index buffer exceeds maxStorageBufferBindingSize; needs a sparse layout');
  const idx = new Int32Array(Math.max(1, nCells)).fill(-1);
  levels.forEach((lv, i) => {
    const b = cascades[i].base, o = idxOff[i];
    for (let j = 0; j < lv.index.length; j++) { const v = lv.index[j]; idx[o + j] = v < 0 ? -1 : v + b; }
  });
  const cellBuf = storage(device, idx, 'cell index');
  const irrBuf = device.createBuffer({ size: Math.max(16, nTot * 5 * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: 'probe irradiance' });
  const radBufs = [0, 1].map(i => device.createBuffer({ size: Math.max(16, nTexels * 8), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: 'radiance ' + i }));
  const dummy = storage(device, new Float32Array(4), 'dummy');
  cascades.forEach((c, i) => {
    if (links[i]) {
      c.linkPlain = storage(device, links[i].plain.subarray(0, Math.max(16, c.N * 16)), 'links plain ' + i);
      c.linkVis = storage(device, links[i].vis.subarray(0, Math.max(16, c.N * 16)), 'links vis ' + i);
    }
  });
  // LOD: instance list (cascade lists per level, then irradiance/near lists) and the near-field tiles (levels >= 1).
  const nearBase = cascades.length > 1 ? cascades[1].base : nTot;
  const inst = new Int32Array(3 * nTot + 16);
  const actBuf = device.createBuffer({ size: inst.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'lod lists' });
  const nearBuf = device.createBuffer({ size: Math.max(16, (nTot - nearBase) * RN * RN * 8), usage: GPUBufferUsage.STORAGE, label: 'near field' });

  // Solver uniform (level table + per-frame flags + LOD).
  const SU_BYTES = 16 + MAXLV * 16 * 3 + 16 * 5;
  const su = new ArrayBuffer(SU_BYTES), suF = new Float32Array(su), suI = new Int32Array(su);
  suF.set([...bounds.min, cascades.length], 0);
  cascades.forEach((c, i) => {
    suI.set([c.r, c.radBase, 0, c.base], 4 + 4 * i);
    suI.set([...levels[i].dims, idxOff[i]], 4 + 4 * MAXLV + 4 * i);
    suF.set([c.s, c.start, c.end, 0], 4 + 8 * MAXLV + 4 * i);
  });
  const o2 = 4 + 12 * MAXLV;
  suF.set([...bounds.min, 0], o2);
  suF.set(bounds.min.map((v, i) => v + bounds.size[i]).concat(0), o2 + 4);
  const flagsAt = o2 + 8;
  suF.set([1, 0, 1, nTot], flagsAt);
  const solverU = uniform(device, new Uint8Array(su), 'solver params');

  // Per-cascade uniforms (listOff / N / inPlace rewritten per frame).
  cascades.forEach((c, i) => {
    const up = cascades[i + 1];
    c.ub = new ArrayBuffer(48); const I = new Int32Array(c.ub), Fv = new Float32Array(c.ub);
    I.set([c.r, c.N, up ? up.r : 1, up ? 1 : 0]); Fv.set([c.start, c.end], 4);
    I.set([c.radBase, up ? up.radBase : 0, c.base, up ? up.base : 0, -1, 0], 6);
    c.ubI = I;
    c.ubuf = uniform(device, new Uint8Array(c.ub), 'cascade ' + i);
  });
  // List uniforms: irradiance (full / level-0 list / near list) and near field.
  const listU = ['irr full', 'irr lod', 'irr near', 'near'].reduce((o, k) => (o[k] = uniform(device, new Int32Array(4), k), o), {});

  // Pipelines.
  const world = worldLayout(device);
  const gCasc = layout(device, [[0, CS, 'uniform'], [1, CS, 'storage'], [2, CS, 'rw'], [3, CS, 'storage'], [4, CS, 'storage']], 'cascade');
  const gIrr = layout(device, [[0, CS, 'rw'], [1, CS, 'uniform'], [2, CS, 'storage'], [3, CS, 'storage']], 'irradiance');
  const gNear = layout(device, [[0, CS, 'uniform'], [1, CS, 'storage'], [2, CS, 'rw']], 'near field');
  const [mCasc, mIrr, mNear] = await Promise.all([shader(device, prelude + CASCADE_WGSL, 'cascade'),
    shader(device, prelude + IRR_WGSL, 'irradiance'), shader(device, prelude + NEAR_WGSL, 'near field')]);
  const cp = (label, l, module, entryPoint, constants) => device.createComputePipelineAsync({ label,
    layout: device.createPipelineLayout({ bindGroupLayouts: [world, l] }), compute: { module, entryPoint, constants } });
  const [pCasc, pIrr, pIrrNear, pNear] = await Promise.all([cp('cascade', gCasc, mCasc, 'cascade'),
    cp('irradiance', gIrr, mIrr, 'irradiance', { NEAR: 0 }), cp('irradiance near', gIrr, mIrr, 'irradiance', { NEAR: 1 }),
    cp('near field', gNear, mNear, 'nearField')]);

  // @group(0) entries 5..9. kind: 'view' (radiance = current), 'cascade' (radiance = dummy: it's bound rw in group 1),
  // 'irr' (irradiance = dummy: it's written in group 1).
  let cur = 0;   // index of the radiance buffer holding the latest result
  function entries(kind = 'view', radIdx = cur) {
    return [
      { binding: 5, resource: { buffer: cellBuf } }, { binding: 6, resource: { buffer: probeBuf } },
      { binding: 7, resource: { buffer: kind === 'irr' ? dummy : irrBuf } },
      { binding: 8, resource: { buffer: kind === 'cascade' ? dummy : radBufs[radIdx] } },
      { binding: 9, resource: { buffer: solverU } },
    ];
  }
  const worldBase = [{ binding: 0, resource: { buffer: frameBuffer } }, ...sdf.entries];
  const bgCache = new Map();
  const bg = (key, make) => { if (!bgCache.has(key)) bgCache.set(key, make()); return bgCache.get(key); };
  const worldGroup = (kind, radIdx) => bg(`w:${kind}:${radIdx}`, () => device.createBindGroup({ layout: world, entries: [...worldBase, ...entries(kind, radIdx)] }));
  const B = buffer => ({ buffer });

  const MODE = { plain: 0, vis: 1, fix: 2, fix8: 3 };

  // ---- camera-relative LOD state (see INTERFACES.md "Solver / LOD") ----
  const urlQ = typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams();
  const lodRDefault = +(scene.probes.lodR ?? urlQ.get('lodR') ?? 6) || 6;
  const lod = { on: false, cam: [0, 0, 0], R: lodRDefault, band: 0.25, epoch: 0, frame: 0, lastCam: null, lastR: 0, fullKey: null, grids: null };
  const fullStats = () => cascades.map(c => ({ total: c.N, active: c.N, updated: c.N, rays: c.N * c.r * c.r }));
  let lodStats = fullStats();

  // Active set per level: probes within R*2^i (+ footprint margin) of the camera, plus every parent of an active
  // finer probe (so merging always reads fresh parents). Recomputed only when the camera moved. (proto verbatim)
  function computeActive(cam, R) {
    const G = lod.grids || (lod.grids = buildLodGrids(levels, links, bounds));
    const e = ++lod.epoch;
    for (let i = 0; i < G.length; i++) {
      const g = G[i], Ri = R * 2 ** i, Ra = Ri + 3 * g.s, Ra2 = Ra * Ra, far2 = (0.5 * Ri) ** 2;
      let n = 0;
      const add = k => { g.actStamp[k] = e; g.act[n++] = k; };
      if (i > 0 && G[i - 1].par) {
        const f = G[i - 1];
        for (let t = 0; t < f.nAct; t++) {
          const kb = f.act[t] * 8;
          for (let j = 0; j < 8; j++) {
            const pk = f.par[kb + j]; if (pk < 0) continue;
            g.parStamp[pk] = e; if (g.actStamp[pk] !== e) add(pk);
          }
        }
      }
      const lo = [0, 1, 2].map(a => Math.max(0, Math.floor((cam[a] - Ra - g.s - bounds.min[a]) / g.cs)));
      const hi = [0, 1, 2].map(a => Math.min(g.cd[a] - 1, Math.floor((cam[a] + Ra + g.s - bounds.min[a]) / g.cs)));
      for (let cz = lo[2]; cz <= hi[2]; cz++) for (let cy = lo[1]; cy <= hi[1]; cy++) for (let cx = lo[0]; cx <= hi[0]; cx++) {
        const c = cx + g.cd[0] * (cy + g.cd[1] * cz);
        for (let t = g.cstart[c], te = g.cstart[c + 1]; t < te; t++) {
          const k = g.order[t];
          if (g.actStamp[k] === e) continue;
          const dx = g.pos[k * 3] - cam[0], dy = g.pos[k * 3 + 1] - cam[1], dz = g.pos[k * 3 + 2] - cam[2];
          if (dx * dx + dy * dy + dz * dz <= Ra2) add(k);
        }
      }
      for (let t = 0; t < n; t++) {
        const k = g.act[t];
        const dx = g.pos[k * 3] - cam[0], dy = g.pos[k * 3 + 1] - cam[1], dz = g.pos[k * 3 + 2] - cam[2];
        const far = g.parStamp[k] !== e && dx * dx + dy * dy + dz * dz > far2;
        g.flags[t] = (g.lastAct[k] !== e - 1 ? 1 : 0) | (far ? 2 : 0);
        g.lastAct[k] = e;
      }
      g.nAct = n;
    }
  }

  const flags = new Float32Array(12);
  function writeFlags(state, mode, temporal) {
    flags.set([state.bounce ? 1 : 0, temporal, mode, nTot, ...lod.cam, lod.R, lod.on ? 1 : 0, lod.band, lod.on && state.lodHit === 'c0' ? 1 : 0, 0]);
    device.queue.writeBuffer(solverU, flagsAt * 4, flags);
  }
  function setLevel(c, N, listOff, inPlace) {
    c.ubI[1] = N; c.ubI[10] = listOff; c.ubI[11] = inPlace;
    device.queue.writeBuffer(c.ubuf, 0, c.ub);
  }
  function cascadePass(enc, perf, i, mode, out, prev, n) {
    const c = cascades[i], up = cascades[i + 1];
    const lb = up ? (mode === 1 ? c.linkVis : c.linkPlain) : dummy;
    const g1 = bg(`c:${i}:${mode === 1}:${out}:${prev}`, () => device.createBindGroup({ layout: gCasc, entries: [
      { binding: 0, resource: B(c.ubuf) }, { binding: 1, resource: B(lb) }, { binding: 2, resource: B(radBufs[out]) },
      { binding: 3, resource: B(prev < 0 ? dummy : radBufs[prev]) }, { binding: 4, resource: B(actBuf) }] }));
    const pass = enc.beginComputePass({ label: 'cascade ' + i, timestampWrites: perf.pass('cascade ' + i) });
    pass.setPipeline(pCasc);
    pass.setBindGroup(0, worldGroup('cascade', 0));
    pass.setBindGroup(1, g1);
    if (n) dispatch1D(pass, n * c.r * c.r, WG);
    pass.end();
  }
  function irrPass(enc, perf, key, n, near, label = 'irradiance') {
    const g1 = bg('irr:' + key, () => device.createBindGroup({ layout: gIrr, entries: [
      { binding: 0, resource: B(irrBuf) }, { binding: 1, resource: B(listU[key]) }, { binding: 2, resource: B(actBuf) },
      { binding: 3, resource: B(near ? nearBuf : dummy) }] }));
    const pass = enc.beginComputePass({ label, timestampWrites: perf.pass(label) });
    pass.setPipeline(near ? pIrrNear : pIrr);
    pass.setBindGroup(0, worldGroup('irr', cur));
    pass.setBindGroup(1, g1);
    if (n) dispatch1D(pass, n, WG);
    pass.end();
  }
  // Near field for m coarse probes listed (global g << 1) at inst[off..].
  function nearPasses(enc, perf, off, m) {
    if (!m) return;
    device.queue.writeBuffer(listU.near, 0, new Int32Array([m, off, nearBase, 1]));
    device.queue.writeBuffer(listU['irr near'], 0, new Int32Array([m, off, nearBase, 1]));
    const g1 = bg('near', () => device.createBindGroup({ layout: gNear, entries: [
      { binding: 0, resource: B(listU.near) }, { binding: 1, resource: B(actBuf) }, { binding: 2, resource: B(nearBuf) }] }));
    const pass = enc.beginComputePass({ label: 'near field', timestampWrites: perf.pass('near field') });
    pass.setPipeline(pNear);
    pass.setBindGroup(0, worldGroup('view', cur));
    pass.setBindGroup(1, g1);
    dispatch1D(pass, m * RN * RN, WG);
    pass.end();
    irrPass(enc, perf, 'irr near', m, true, 'near irradiance');
  }

  // Every probe of every level (ping-pong), then irradiance; with LOD wanted also the near field of all coarse probes.
  function updateFull(enc, perf, mode, withNear) {
    const out = 1 - cur, prev = cur;
    for (let i = cascades.length - 1; i >= 0; i--) {
      setLevel(cascades[i], cascades[i].N, -1, 0);
      cascadePass(enc, perf, i, mode, out, prev, cascades[i].N);
    }
    cur = out;
    device.queue.writeBuffer(listU['irr full'], 0, new Int32Array([nTot, 0, nearBase, 0]));
    irrPass(enc, perf, 'irr full', nTot, false);
    if (withNear) {
      const m = nTot - nearBase;
      for (let t = 0; t < m; t++) inst[t] = (nearBase + t) << 1;
      device.queue.writeBuffer(actBuf, 0, inst, 0, m);
      nearPasses(enc, perf, 0, m);
    }
  }

  // LOD path: only the active (and scheduled) probes, written in place into the current radiance buffer.
  // Per-level rate: level i updates every rate^i frames (cap 32) in round-robin groups; far non-parent probes are
  // additionally slowed by lodRR. Fresh probes always update.
  function updateLod(enc, perf, mode, rr, rate) {
    const G = lod.grids, frame = lod.frame++;
    let n = 0;
    const seg = [];
    for (let i = 0; i < G.length; i++) {
      const g = G[i], o = n, P = Math.min(32, Math.round(rate ** i)), PF = P * (rr > 1 ? rr : 1);
      for (let t = 0; t < g.nAct; t++) {
        const f = g.flags[t], k = g.act[t];
        if (!(f & 1)) {
          const per = f === 2 ? PF : P;
          if (per > 1 && (k + frame) % per !== 0) continue;
        }
        inst[n++] = (k << 1) | (f & 1);
      }
      seg.push([o, n - o]);
      for (let t = 0; t < g.nAct; t++) g.flags[t] &= ~1;
    }
    const irrOff = n;                                        // level 0 irradiance: global g (base 0)
    for (let t = 0; t < seg[0][1]; t++) inst[n++] = (inst[seg[0][0] + t] >> 1) << 1;
    const irrN = n - irrOff, nearOff = n;                    // levels >= 1: near field + near irradiance
    for (let i = 1; i < G.length; i++) {
      const [o, m] = seg[i], b = cascades[i].base;
      for (let t = 0; t < m; t++) inst[n++] = (b + (inst[o + t] >> 1)) << 1;
    }
    const nNear = n - nearOff;
    lodStats = cascades.map((c, i) => ({ total: c.N, active: G[i].nAct, updated: seg[i][1], rays: seg[i][1] * c.r * c.r }));
    if (n) device.queue.writeBuffer(actBuf, 0, inst, 0, n);

    for (let i = cascades.length - 1; i >= 0; i--) {
      const [o, m] = seg[i];
      if (!m) continue;
      setLevel(cascades[i], m, o, 1);
      cascadePass(enc, perf, i, mode, cur, -1, m);
    }
    if (irrN) {
      device.queue.writeBuffer(listU['irr lod'], 0, new Int32Array([irrN, irrOff, nearBase, 1]));
      irrPass(enc, perf, 'irr lod', irrN, false);
    }
    nearPasses(enc, perf, nearOff, nNear);
  }

  function update(enc, state) {
    const perf = state.perf || NOPERF;
    const ov = globalThis.SOLVER_OVERRIDE || {};
    const interp = ov.interp ?? state.interp ?? (state.vis === false ? 'plain' : 'vis');
    const mode = MODE[interp] ?? 1;
    const temporal = Math.min(0.98, Math.max(0, +(ov.temporal ?? state.temporal ?? 0) || 0));

    const cam = state.camPos;
    const wantLod = !!(state.lod && cam && cascades.length > 1);
    // Anything that changes the lighting everywhere invalidates the out-of-range probes: refill them once.
    const key = [mode, !!state.bounce, !!state.lightOn].join();
    if (!wantLod || key !== lod.fullKey) {
      lod.on = false;
      writeFlags(state, mode, temporal);
      updateFull(enc, perf, mode, wantLod);
      lod.fullKey = wantLod ? key : null;
      lodStats = fullStats();
      if (!wantLod) lod.lastCam = null;
      return;
    }
    const R = Math.max(0.25, +state.lodR || lodRDefault);
    const moved = !lod.lastCam || Math.hypot(cam[0] - lod.lastCam[0], cam[1] - lod.lastCam[1], cam[2] - lod.lastCam[2]) > 0.25 * cascades[0].s;
    if (moved || R !== lod.lastR) { computeActive(cam, R); lod.lastCam = [...cam]; lod.lastR = R; }
    lod.on = true; lod.cam = lod.lastCam; lod.R = R;
    writeFlags(state, mode, temporal);
    updateLod(enc, perf, mode, Math.max(0, state.lodRR | 0), Math.max(1, +(state.lodRate ?? 1) || 1));
  }

  // Mover probes (movers.js): object-space cascade-0 probes, updated after the static cascades, read only by pixels.
  const movers = await createMovers(gpu, { scene, cascades, sdf, bounds, prelude, hitWgsl: HIT_WGSL,
    worldGroup: () => worldGroup('view', cur), worldLayout: world, stub: MOVER_STUB });
  const api = {
    update(enc, state) { update(enc, state); movers.update(enc, state, state.perf || NOPERF); }, movers,
    entries, interpModes: INTERP_MODES, lookupWgsl: LOOKUP_WGSL + movers.wgsl, hitWgsl: HIT_WGSL, cascades, nTot,
    worldGroup: () => worldGroup('view', cur),   // @group(0) for viewer passes (latest radiance)
    worldLayout: world, worldEntries: kind => [...worldBase, ...entries(kind, cur)],
    probeBuf, irrBuf, get radBuf() { return radBufs[cur]; },
    get lodStats() { return lodStats; },
    get lod() { return { on: lod.on, R: lod.R, band: lod.band, cam: lod.cam }; },
    // Testing: read back the per-probe irradiance (5 vec4 per global probe).
    async readIrr() {
      const rb = device.createBuffer({ size: irrBuf.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const e = device.createCommandEncoder(); e.copyBufferToBuffer(irrBuf, 0, rb, 0, irrBuf.size); device.queue.submit([e.finish()]);
      await rb.mapAsync(GPUMapMode.READ); const a = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy(); return a;
    },
  };
  return api;
}
