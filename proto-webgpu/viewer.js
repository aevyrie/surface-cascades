// Viewer (WebGPU port of proto/viewer.js): camera (orbit + fly), final shading (diffuse + glossy), probe overlay,
// debug views.
//
// Primary visibility always uses exact geometry, never the baked SDF:
//   PRIMARY 0  analytic scenes: raymarch the exact sceneStatic ∪ sceneDynamic
//   PRIMARY 2  mesh scenes: rasterise sdf.mesh triangles into a G-buffer (pass 'gbuffer'), then raymarch
//              sceneDynamic depth-tested against it
//   PRIMARY 1  debug only (state.primary === 'sdf'): the SDF provider's map/trace, i.e. what GI rays see
// The SDF is used only for GI, shadow and reflection rays. Lookups from an exact hit are offset by max(5 mm, ½ voxel).
//
// Passes (timestamped): 'gbuffer' (mesh only), 'view' (HDR rgba16float + depth), 'composite' (tonemap to the canvas,
// probe overlay in the same render pass).
import { shader, layout, uniform, storage, FULLSCREEN_VS, worldLayout, FS, VS, CS } from './gpu.js';

export const DEBUG_VIEWS = {
  '': ['shaded', 0],
  irr: ['irradiance (cascades only)', 1],
  light: ['lighting (white albedo)', 2],
  direct: ['direct light only', 3],
  spec: ['specular only', 7],
  pnormal: ['cascade-0 probe normals', 4],
  count: ['valid probe count', 5],
  normal: ['surface normals', 6],
  nearocc: ['near-field occlusion (hits within d0)', 8],
};
export const VIEWS = ['rc', 'reference', 'split', 'diff'];

const VIEW_WGSL = /* wgsl */`
override DBG: i32 = 0;
override PRIMARY: i32 = 0;
struct ViewU {
  eye: vec4f,    // xyz, tan(half fov)
  rt: vec4f,     // xyz, exposure
  up: vec4f,     // xyz, tMax
  fw: vec4f,     // xyz, reflMax
  res: vec4f,    // W, H, bias, vis
  misc: vec4f,   // refl, -, -, -
  VP: mat4x4f,
  near: vec4f,     // near trace: mode (0 irrAt | 1 pixel trace | 2 irrAt x SDF AO), rays, frame, max history
  near2: vec4f,    // far level for the near rays (nearLv), nearDist, history valid, -
  prevEye: vec4f,  // previous frame's eye (reprojection)
  PVP: mat4x4f,    // previous frame's view-projection (GL clip convention)
}
@group(1) @binding(0) var<uniform> VU: ViewU;
@group(1) @binding(1) var gPos: texture_2d<f32>;   // mesh G-buffer: world pos + material id
@group(1) @binding(2) var gNrm: texture_2d<f32>;   // normal + valid flag
@group(1) @binding(3) var nearHist: texture_2d<f32>;   // near-trace history (previous frame)
@group(1) @binding(4) var gAlbT: texture_2d<f32>;      // mesh G-buffer: textured base colour, a = valid
var<private> gHist: vec4f = vec4f(0., 0., 0., -1.);   // (accumulated E, eye distance*1024*32 + count), a<0 = none
var<private> gAlb: vec3f;
var<private> gHasAlb: bool = false;
const PI: f32 = 3.14159265;

fn tonemap(c: vec3f) -> vec3f { let e = 1. - exp(-max(c, vec3f(0.)) * VU.rt.w); return pow(e, vec3f(1. / 2.2)); }
// Karis' analytic fit of the split-sum environment BRDF: spec = F0*x + y.
fn envBRDF(rough: f32, NoV: f32) -> vec2f {
  let c0 = vec4f(-1., -.0275, -.572, .022); let c1 = vec4f(1., .0425, 1.04, -.04);
  let r = rough * c0 + c1; let a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
  return vec2f(-1.04, 1.04) * a004 + r.zw;
}
// GGX highlight from the sun and sphere lights (with shadow rays). Sphere size widens the lobe (Karis).
fn directSpec(p: vec3f, n: vec3f, Vd: vec3f, F0: vec3f, rough: f32) -> vec3f {
  let a = max(rough * rough, .003); let NoV = max(dot(n, Vd), 1e-3); let k = a * .5;
  var acc = vec3f(0.);
  for (var i = 0; i < MAX_LIGHTS; i++) {
    if (i >= numLights()) { break; }
    let L4 = F.lightPosR[i]; let dl = L4.xyz - p; let d = length(dl); let l = dl / d;
    let NoL = dot(n, l); if (NoL <= 0.) { continue; }
    let aa = min(1., a + L4.w / (2. * d)); let en = (a * a) / (aa * aa);
    let h = normalize(l + Vd); let NoH = max(dot(n, h), 0.); let VoH = max(dot(Vd, h), 0.);
    let dd = NoH * NoH * (aa * aa - 1.) + 1.; let D = aa * aa / (PI * dd * dd) * en;
    let vis = .25 / ((NoL * (1. - k) + k) * (NoV * (1. - k) + k));
    let Fr = F0 + (1. - F0) * pow(1. - VoH, 5.);
    let E = F.lightCol[i].rgb * PI * L4.w * L4.w / (d * d) * NoL;
    if (trace(p + n * .01, l, 0., d - L4.w - .02) >= 0.) { continue; }
    acc += D * vis * Fr * E;
  }
  if (dot(uSunCol(), uSunCol()) > 0.) {
    let l = normalize(uSunDir()); let NoL = dot(n, l);
    if (NoL > 0. && trace(p + n * .01, l, 0., VU.up.w) < 0.) {
      let h = normalize(l + Vd); let NoH = max(dot(n, h), 0.); let VoH = max(dot(Vd, h), 0.);
      let dd = NoH * NoH * (a * a - 1.) + 1.; let D = a * a / (PI * dd * dd);
      let vis = .25 / ((NoL * (1. - k) + k) * (NoV * (1. - k) + k));
      acc += D * vis * (F0 + (1. - F0) * pow(1. - VoH, 5.)) * uSunCol() * NoL;
    }
  }
  return acc;
}
// Diffuse-only shading of a secondary hit (reflection rays).
fn reflHit(ro: vec3f, rd: vec3f) -> vec3f {
  let t = trace(ro, rd, 0., VU.up.w);
  if (t < 0.) { return sky(rd); }
  let q = ro + rd * t; let m = map(q); let n = calcN(q); let mt = material(q, m.y);
  let qn = q + n * .005;
  return mt.em + mt.alb * (1. - mt.metal * .5) / PI * (irrAt(qn, n, VU.res.w > .5) + directLight(qn, n));
}
// ---- near-field indirect diffuse ("cascade -1", state.nearTrace) ----
// mode 0: irrAt (probes only). 1: the pixel traces N cosine rays over [0, d0], d0 = nearDist x start of level
// nearLevel(p); hits are shaded like cascade hits, misses take that level's merged radiance from beyond d0
// (radLevelSum). Interleaved-gradient noise rotated per frame, accumulated with reprojection (history = 2nd output).
// 2: irrAt x SDF ambient occlusion.
fn ign(px: vec2f) -> f32 { return fract(52.9829189 * fract(dot(px, vec2f(.06711056, .00583715)))); }
fn nearHitRadiance(q: vec3f) -> vec3f {
  let m = map(q); let mt = material(q, m.y);
  var L = select(mt.em, vec3f(0.), isDirectLight(m.y));
  if (dot(mt.alb, mt.alb) > 0.) { let nq = calcN(q); let qn = q + nq * .01; L += mt.alb / PI * (directLight(qn, nq) + irrAt(qn, nq, false)); }
  return L;
}
struct NearR { E: vec3f, occ: f32 }
fn nearTrace(pn: vec3f, n: vec3f, nr: i32, rot1: f32, rot2: f32) -> NearR {
  let lv = nearLevel(pn, i32(VU.near2.x + .5)); let d0 = VU.near2.y * nearLevelStart(lv);
  let t = normalize(select(cross(n, vec3f(1., 0., 0.)), cross(n, vec3f(0., 1., 0.)), abs(n.y) < .999)); let b = cross(n, t);
  var dirs: array<vec3f, 16>; var w: array<f32, 16>; var Lh = vec3f(0.); var nh = 0.;
  for (var i = 0; i < 16; i++) {
    w[i] = 0.; dirs[i] = n;
    if (i >= nr) { continue; }
    let u = (f32(i) + rot1) / f32(nr); let ph = 6.2831853 * fract(f32(i) * .618034 + rot2); let r = sqrt(u);
    let d = normalize(t * (r * cos(ph)) + b * (r * sin(ph)) + n * sqrt(max(1. - u, 0.)));
    dirs[i] = d;
    let h = trace(pn, d, 0., d0);
    if (h >= 0.) { Lh += nearHitRadiance(pn + d * h); nh += 1.; } else { w[i] = 1.; }
  }
  var Lf = vec3f(0.);
  if (nh < f32(nr)) { Lf = radLevelSum(lv, pn, n, dirs, w, nr); }
  return NearR(PI * (Lh + Lf) / f32(nr), nh / f32(nr));
}
// Classic 5-tap SDF ambient occlusion along the normal over [0, d0] (comparison mode; occluders treated as black).
fn sdfAO(pn: vec3f, n: vec3f) -> f32 {
  let d0 = VU.near2.y * nearLevelStart(nearLevel(pn, i32(VU.near2.x + .5))); var occ = 0.;
  for (var k = 1; k <= 5; k++) { let h = d0 * f32(k) / 5.; occ += clamp((h - map(pn + n * h).x) / h, 0., 1.); }
  return 1. - .5 * occ / 5.;
}
fn nearIndirect(p: vec3f, pn: vec3f, n: vec3f, px: vec2f) -> vec3f {
  let mode = i32(VU.near.x + .5); let visb = VU.res.w > .5;
  if (mode == 0 || numLv() < 2 || moverAt(pn, n)) { return irrAt(pn, n, visb); }   // mover pixels use mover probes
  if (mode == 2) { return irrAt(pn, n, visb) * sdfAO(pn, n); }
  let fr = 5.588238 * f32(i32(VU.near.z) % 64);
  let r = nearTrace(pn, n, clamp(i32(VU.near.y + .5), 1, 16), ign(px + fr), ign(px.yx + vec2f(17., 59.) + fr));
  var cnt = 0.; var H = vec3f(0.);
  if (VU.near2.z > .5) {                             // reproject: same surface point seen last frame?
    let c = VU.PVP * vec4f(p, 1.);
    if (c.w > 0.) {
      let nd = c.xy / c.w;
      let q = vec2i(floor(vec2f((nd.x * .5 + .5) * VU.res.x, (.5 - nd.y * .5) * VU.res.y)));
      if (all(q >= vec2i(0)) && all(q < vec2i(VU.res.xy))) {
        let h = textureLoad(nearHist, q, 0);
        let dn = length(p - VU.prevEye.xyz);
        if (h.a >= 0. && abs(floor(h.a / 32.) / 1024. - dn) < .01 + .02 * dn) { cnt = h.a - 32. * floor(h.a / 32.); H = h.rgb; }
      }
    }
  }
  cnt = min(cnt + 1., VU.near.w);
  let E = mix(H, r.E, 1. / cnt);
  gHist = vec4f(E, floor(length(p - VU.eye.xyz) * 1024. + .5) * 32. + cnt);
  return E;
}

struct Shade { c: vec3f, spec: vec3f }
fn shade(p: vec3f, rd: vec3f, n: vec3f, id: f32, px: vec2f) -> Shade {
  var mt = material(p, id);
  if (gHasAlb) { mt.alb = gAlb; }   // textured base colour from the G-buffer
  let pn = p + n * VU.res.z;   // primary hits are on the exact surface; the GI/shadow field may be offset by ~½ voxel
  let E = nearIndirect(p, pn, n, px) + directLight(pn, n);
  if (mt.metal < .01 && mt.rough > .95) { return Shade(mt.em + mt.alb / PI * E, vec3f(0.)); }
  let Vd = -rd; let NoV = max(dot(n, Vd), 1e-3);
  let F0 = mix(vec3f(.04), mt.alb, mt.metal);
  let ab = envBRDF(mt.rough, NoV); let specW = F0 * ab.x + ab.y;
  let kd = mt.alb * (1. - mt.metal) * (1. - (.04 * ab.x + ab.y));
  let R = reflect(rd, n);
  var Li = radianceAt(pn, n, R, mt.rough);
  var w = 0.;
  let reflMax = VU.fw.w;
  if (VU.misc.x > .5 && mt.rough < reflMax) {
    w = 1. - smoothstep(reflMax * .25, reflMax, mt.rough);
    Li = mix(Li, reflHit(pn + n * .01, R), w);
  }
  let spec = specW * Li + directSpec(pn, n, Vd, F0, mt.rough) * (1. - w);
  return Shade(mt.em + kd / PI * E + spec, spec);
}

// ---- primary visibility ----
fn vMap(p: vec3f) -> vec2f { return opU(sceneStatic(p), sceneDynamic(p)); }
fn vNrm(p: vec3f) -> vec3f { let e = vec2f(.0005, 0.); return normalize(vec3f(vMap(p + e.xyy).x - vMap(p - e.xyy).x, vMap(p + e.yxy).x - vMap(p - e.yxy).x, vMap(p + e.yyx).x - vMap(p - e.yyx).x)); }
fn vTrace(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
  var t = 0.;
  for (var i = 0; i < 256; i++) { let d = vMap(ro + rd * t).x; if (d < .0005 * max(1., t)) { return t; } t += d; if (t > tmax) { return -1.; } }
  return t;
}
fn dNrm(p: vec3f) -> vec3f { let e = vec2f(.0005, 0.); return normalize(vec3f(sceneDynamic(p + e.xyy).x - sceneDynamic(p - e.xyy).x, sceneDynamic(p + e.yxy).x - sceneDynamic(p - e.yxy).x, sceneDynamic(p + e.yyx).x - sceneDynamic(p - e.yyx).x)); }
fn dTrace(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
  var t = 0.;
  for (var i = 0; i < 128; i++) { let d = sceneDynamic(ro + rd * t).x; if (d < .0005 * max(1., t)) { return t; } t += d; if (t > tmax) { return -1.; } }
  return -1.;
}
struct PHit { ok: bool, p: vec3f, n: vec3f, id: f32 }
fn primaryHit(ro: vec3f, rd: vec3f, px: vec2i) -> PHit {
  let tMax = VU.up.w;
  if (PRIMARY == 1) {
    let t = trace(ro, rd, 0., tMax); if (t < 0.) { return PHit(false, vec3f(0.), vec3f(0.), 0.); }
    let p = ro + rd * t; return PHit(true, p, calcN(p), map(p).y);
  } else if (PRIMARY == 0) {
    let t = vTrace(ro, rd, tMax); if (t < 0.) { return PHit(false, vec3f(0.), vec3f(0.), 0.); }
    let p = ro + rd * t; return PHit(true, p, vNrm(p), vMap(p).y);
  }
  let g = textureLoad(gPos, px, 0); let gn = textureLoad(gNrm, px, 0);
  let tr = select(tMax, length(g.xyz - ro), gn.w > 0.);
  let td = dTrace(ro, rd, tr);
  if (td >= 0.) { let p = ro + rd * td; return PHit(true, p, dNrm(p), sceneDynamic(p).y); }
  if (gn.w <= 0.) { return PHit(false, vec3f(0.), vec3f(0.), 0.); }
  let ga = textureLoad(gAlbT, px, 0); gHasAlb = ga.w > .5; gAlb = ga.rgb;
  return PHit(true, g.xyz, gn.xyz, g.w);
}

fn hue(h: f32) -> vec3f { return clamp(abs(fract(h + vec3f(0., 2. / 3., 1. / 3.)) * 6. - 3.) - 1., vec3f(0.), vec3f(1.)); }

struct FOut { @location(0) c: vec4f, @location(1) hist: vec4f, @builtin(frag_depth) z: f32 }
@fragment fn fs(@builtin(position) fc: vec4f) -> FOut {
  let res = VU.res.xy;
  let uv = vec2f(fc.x / res.x * 2. - 1., 1. - fc.y / res.y * 2.);
  let th = VU.eye.w;
  let rd = normalize(VU.rt.xyz * uv.x * th * res.x / res.y + VU.up.xyz * uv.y * th + VU.fw.xyz);
  let h = primaryHit(VU.eye.xyz, rd, vec2i(fc.xy));
  if (!h.ok) { var c = vec3f(.05, 0., .05); if (DBG == 0) { c = sky(rd); } return FOut(vec4f(c, 1.), vec4f(0., 0., 0., -1.), 1.); }
  let p = h.p; let n = h.n;
  let pb = p + n * VU.res.z; let vis = VU.res.w > .5;
  var c = vec3f(0.);
  if (DBG == 0) { c = shade(p, rd, n, h.id, fc.xy).c; }   // linear HDR; tonemapped in the composite pass
  else if (DBG == 1) { c = tonemap(nearIndirect(p, pb, n, fc.xy) / PI); }
  else if (DBG == 2) { c = tonemap((nearIndirect(p, pb, n, fc.xy) + directLight(pb, n)) / PI); }
  else if (DBG == 3) { c = tonemap(directLight(pb, n) / PI); }
  else if (DBG == 4) {
    let pn = probeNormalAt(pb, n);
    c = select(vec3f(1., 0., 1.), (pn * .5 + .5) * (.35 + .65 * max(dot(pn, n), 0.)), dot(pn, pn) > 0.);
    if (dot(pn, pn) > 0. && dot(pn, n) < .5) { c = mix(c, vec3f(1., 0., 0.), .6 * (1. - smoothstep(0., .5, dot(pn, n)))); }
  } else if (DBG == 5) {
    let k = probeCountAt(pb, n, vis);
    c = select(hue(.08 + .58 * f32(k - 1) / 7.), vec3f(1., 0., 0.), k == 0);
    c *= .55 + .45 * max(dot(n, normalize(vec3f(.3, 1., .5))), 0.);
  } else if (DBG == 6) { c = n * .5 + .5; }
  else if (DBG == 7) { c = tonemap(shade(p, rd, n, h.id, fc.xy).spec); }
  else if (DBG == 8) { c = vec3f(nearTrace(pb, n, 16, .5, .5).occ); }   // near-field hit fraction within d0
  let cp = VU.VP * vec4f(p, 1.);
  return FOut(vec4f(c, 1.), gHist, clamp(cp.z / cp.w * .5 + .5, 0., 1.));
}`;

// Mesh G-buffer by vertex pulling from storage buffers: 3*triangles vertices, no vertex buffers.
const GBUF_WGSL = /* wgsl */`
struct GU { VP: mat4x4f, eye: vec4f /* xyz, has material table */ }
@group(0) @binding(0) var<uniform> G: GU;
@group(0) @binding(1) var<storage, read> vPos: array<vec4f>;   // (pos, u)
@group(0) @binding(2) var<storage, read> vNrm: array<vec4f>;   // (normal, v)
@group(0) @binding(3) var<storage, read> tri: array<vec4u>;   // (i0, i1, i2, material)
// Material table: 2 vec4 per material: baseColorFactor rgba, (texture layer or -1, alpha cutoff or -1, -, -).
@group(0) @binding(4) var<storage, read> gMat: array<vec4f>;
@group(0) @binding(5) var gTex: texture_2d_array<f32>;
@group(0) @binding(6) var gSmp: sampler;
struct VOut { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) @interpolate(flat) mat: u32, @location(3) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let t = tri[vi / 3u]; let c = vi % 3u;
  let i = select(select(t.z, t.y, c == 1u), t.x, c == 0u);
  let p = vPos[i].xyz;
  var o: VOut;
  var cp = G.VP * vec4f(p, 1.); cp.z = (cp.z + cp.w) * .5;   // GL clip z [-w, w] -> WebGPU [0, w]
  o.pos = cp; o.p = p; o.n = vNrm[i].xyz; o.mat = t.w; o.uv = vec2f(vPos[i].w, vNrm[i].w);
  return o;
}
struct GOut { @location(0) pos: vec4f, @location(1) nrm: vec4f, @location(2) alb: vec4f }
@fragment fn fs(in: VOut) -> GOut {
  let du = dpdx(in.uv); let dv = dpdy(in.uv);
  var alb = vec4f(0.); var flag = 0.;
  if (G.eye.w > .5) {
    let m = i32(in.mat); let f = gMat[2 * m]; let x = gMat[2 * m + 1];
    if (x.x >= 0.) { alb = f * textureSampleGrad(gTex, gSmp, in.uv, i32(x.x), du, dv); flag = 1.; } else { alb = f; }
    if (x.y >= 0. && alb.a < x.y) { discard; }       // alphaMode MASK (and BLEND treated as MASK 0.5)
  }
  var nf = normalize(cross(dpdx(in.p), dpdy(in.p)));
  if (dot(nf, G.eye.xyz - in.p) < 0.) { nf = -nf; }                 // two-sided: face the viewer
  var ns = in.n; let l = length(ns); ns = select(nf, ns / l, l > 0.); if (dot(ns, nf) < 0.) { ns = -ns; }
  let n = select(nf, ns, dot(ns, nf) > .5);                          // vertex normals unless they disagree badly with the face
  return GOut(vec4f(in.p, f32(in.mat)), vec4f(n, 1.), vec4f(alb.rgb, flag));
}`;

// Composite (tonemap HDR to the canvas) + probe overlay (instanced quads, depth-tested against the view depth).
const COMP_WGSL = FULLSCREEN_VS + /* wgsl */`
struct CU { expo: f32, tone: f32, view: f32, hasRef: f32, split: f32, diffMode: f32, diffScale: f32, p0: f32, refSize: vec2u, outSize: vec2u }
@group(0) @binding(0) var<uniform> CC: CU;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> refHdr: array<vec4f>;   // reference.js mean radiance, row 0 = top
fn tm(c: vec3f) -> vec3f { return pow(1. - exp(-max(c, vec3f(0.)) * CC.expo), vec3f(1. / 2.2)); }
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }
// the reference may render at a lower resolution than the canvas: map canvas pixel -> reference texel
fn refLin(fc: vec2f) -> vec3f {
  let q = min(vec2u(fc / vec2f(CC.outSize) * vec2f(CC.refSize)), CC.refSize - 1u);
  return refHdr[q.y * CC.refSize.x + q.x].rgb;
}
@fragment fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let h = textureLoad(hdr, vec2i(fc.xy), 0).rgb;
  var c = h;
  if (CC.tone > .5) { c = tm(h); }
  if (CC.hasRef > .5) {
    let v = i32(CC.view + .5);
    if (v == 1) { c = tm(refLin(fc.xy)); }
    else if (v == 2) { if (fc.x > CC.split) { c = tm(refLin(fc.xy)); } if (abs(fc.x - CC.split) < 1.) { c = vec3f(1.); } }
    else if (v == 3) {
      let r = refLin(fc.xy); let d = lum(h) - lum(r);
      let e = select(abs(d), abs(d) / (lum(r) + .01), CC.diffMode < .5) / CC.diffScale;
      // grey context from the reference; red = RC too bright, blue = RC too dark
      c = mix(vec3f(lum(tm(r)) * .35), select(vec3f(.15, .5, 1.), vec3f(1., .3, .1), d > 0.), clamp(e, 0., 1.));
      if (e > 1.) { c = mix(c, vec3f(1.), clamp(e - 1., 0., 1.) * .6); }   // saturate past the scale toward white
    }
  }
  return vec4f(c, 1.);
}`;
// Error statistics: one invocation per 8x8 block: (Σ|Δlum|, Σref lum, Σ|Δ|/(ref+.01), ΣΔ²).
const ERR_WGSL = /* wgsl */`
struct EU { refSize: vec2u, outSize: vec2u, blocks: vec2u, p: vec2u }
@group(0) @binding(0) var<uniform> EE: EU;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> refHdr: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> outS: array<vec4f>;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }
@compute @workgroup_size(8, 8) fn err(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= EE.blocks)) { return; }
  var s = vec4f(0.);
  for (var y = 0u; y < 8u; y++) { for (var x = 0u; x < 8u; x++) {
    let p = gid.xy * 8u + vec2u(x, y); if (any(p >= EE.outSize)) { continue; }
    let q = min(vec2u((vec2f(p) + .5) / vec2f(EE.outSize) * vec2f(EE.refSize)), EE.refSize - 1u);
    let a = lum(textureLoad(hdr, vec2i(p), 0).rgb); let r = lum(refHdr[q.y * EE.refSize.x + q.x].rgb); let d = abs(a - r);
    s += vec4f(d, r, d / (r + .01), d * d);
  } }
  outS[gid.y * EE.blocks.x + gid.x] = s;
}`;
const OVERLAY_WGSL = /* wgsl */`
struct OU { VP: mat4x4f, col: vec4f, res: vec4f /* W, H, size px, nrmCol */, base: vec4i /* base, stride, -, mover */, act: array<vec4i, 2> }
@group(0) @binding(0) var<uniform> O: OU;
@group(0) @binding(1) var<storage, read> probes: array<vec4f>;
struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) col: vec3f }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let g = O.base.y * (O.base.x + i32(ii));
  let p4 = probes[g]; let p = p4.xyz;
  var corners = array<vec2f, 6>(vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.), vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.));
  let q = corners[vi];
  var cp = O.VP * vec4f(p, 1.);
  cp.z = (cp.z + cp.w) * .5;
  if (O.base.w != 0) { let m = i32(p4.w + .5); if (O.act[m / 4][m % 4] == 0) { cp = vec4f(2., 2., 2., 1.); } }   // mover off
  cp = vec4f(cp.xy + q * O.res.z / O.res.xy * cp.w, cp.zw);
  var o: VOut; o.pos = cp; o.uv = q;
  o.col = select(O.col.rgb, probes[g + 1].xyz * .5 + .5, O.res.w > .5);
  return o;
}
@fragment fn fs(in: VOut) -> @location(0) vec4f {
  if (dot(in.uv, in.uv) > 1.) { discard; }
  return vec4f(in.col, 1.);
}`;

const PROBE_COLORS = [[.1, .9, .6], [.6, .55, 1], [1, .45, .25], [1, .8, .2], [1, 1, 1], [.9, .3, .9], [.3, .9, .9]];
const PROBE_SIZES = [3, 4, 6, 8, 12, 14, 16];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function mul(A, B) { const C = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += A[k * 4 + r] * B[c * 4 + k]; C[c * 4 + r] = s; } return C; }
const dirOf = (yaw, pitch) => [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)];
const r4 = x => Math.round(x * 1e4) / 1e4;
const NOPERF = { pass() { return undefined; } };

export async function createViewer(gpu, canvas, { scene, sdf, solver }) {
  const { device, format } = gpu;
  const world = worldLayout(device);
  const mesh = sdf.mesh || (scene.mesh && scene.mesh.positions ? scene.mesh : null);
  const exactPrim = mesh ? 2 : 0;
  const voxel = sdf.grid?.h || 0;

  // ---- pipelines ----
  const gView = layout(device, [[0, FS, 'uniform'], [1, FS, 'utex2d'], [2, FS, 'utex2d'], [3, FS, 'utex2d'], [4, FS, 'utex2d']], 'view');
  const viewMod = await shader(device, scene.wgsl + sdf.wgsl + solver.lookupWgsl + FULLSCREEN_VS + VIEW_WGSL, 'view');
  const mv = solver.movers?.viewLayout ? solver.movers : null;   // mover probes: @group(2) of the view pipeline
  const viewLayout = device.createPipelineLayout({ bindGroupLayouts: mv ? [world, gView, mv.viewLayout] : [world, gView] });
  const pipes = new Map();      // `${dbg}:${prim}` -> Promise<pipeline | Error>
  function viewPipe(dbg, prim) {
    const key = dbg + ':' + prim;
    if (!pipes.has(key)) {
      const p = device.createRenderPipelineAsync({
        label: 'view ' + key, layout: viewLayout,
        vertex: { module: viewMod, entryPoint: 'vs' },
        fragment: { module: viewMod, entryPoint: 'fs', targets: [{ format: 'rgba16float' }, { format: 'rgba32float' }], constants: { DBG: dbg, PRIMARY: prim } },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
        primitive: { topology: 'triangle-list' },
      }).catch(e => { console.warn('view pipeline', key, e); return e; });
      pipes.set(key, { p, v: null });
      p.then(v => { pipes.get(key).v = v; });
    }
    return pipes.get(key);
  }
  await viewPipe(0, exactPrim).p;

  const gComp = layout(device, [[0, FS, 'uniform'], [1, FS, 'utex2d'], [2, FS, 'storage']], 'composite');
  const compMod = await shader(device, COMP_WGSL, 'composite');
  const pComp = await device.createRenderPipelineAsync({
    label: 'composite', layout: device.createPipelineLayout({ bindGroupLayouts: [gComp] }),
    vertex: { module: compMod, entryPoint: 'vs' }, fragment: { module: compMod, entryPoint: 'fs', targets: [{ format }] },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
  });
  const gOv = layout(device, [[0, VS, 'uniform'], [1, VS, 'storage']], 'overlay');
  const ovMod = await shader(device, OVERLAY_WGSL, 'overlay');
  const pOv = await device.createRenderPipelineAsync({
    label: 'overlay', layout: device.createPipelineLayout({ bindGroupLayouts: [gOv] }),
    vertex: { module: ovMod, entryPoint: 'vs' }, fragment: { module: ovMod, entryPoint: 'fs', targets: [{ format }] },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
  });
  const viewU = uniform(device, 272, 'view params'), compU = uniform(device, 48, 'composite params'), ovU = uniform(device, 160, 'overlay params'), ovMU = uniform(device, 160, 'mover overlay params');
  const dummyTex = device.createTexture({ size: [1, 1], format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const dummyBuf = storage(device, new Float32Array(4), 'dummy ref');
  // Error statistics (diff/split views): 8x8-block sums, read back asynchronously at most every 500 ms.
  const gErr = layout(device, [[0, CS, 'uniform'], [1, CS, 'utex2d'], [2, CS, 'storage'], [3, CS, 'rw']], 'error stats');
  const pErr = await device.createComputePipelineAsync({ label: 'error stats', layout: device.createPipelineLayout({ bindGroupLayouts: [gErr] }),
    compute: { module: await shader(device, ERR_WGSL, 'error stats'), entryPoint: 'err' } });
  const errU = uniform(device, 32, 'error params');

  // Mesh upload for the G-buffer (smooth vertex normals computed here, area weighted).
  let gMesh = null, pG = null, gGLayout = null;
  const gU = uniform(device, 80, 'gbuffer params');
  if (mesh) {
    const P = mesh.positions, I = mesh.indices, nv = P.length / 3, nt = I.length / 3;
    const Nn = new Float32Array(nv * 3);
    for (let t = 0; t < nt; t++) {
      const a = I[3 * t] * 3, b = I[3 * t + 1] * 3, c = I[3 * t + 2] * 3;
      const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
      const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const k of [a, b, c]) { Nn[k] += nx; Nn[k + 1] += ny; Nn[k + 2] += nz; }
    }
    const vp = new Float32Array(nv * 4), vn = new Float32Array(nv * 4), tri = new Uint32Array(nt * 4);
    const MN = mesh.normals, UV = mesh.uvs;
    for (let i = 0; i < nv; i++) {
      // loaded normals when present (zero = absent for that vertex), else the recomputed smooth ones
      const useM = MN && (MN[3 * i] || MN[3 * i + 1] || MN[3 * i + 2]), S = useM ? MN : Nn;
      vp.set([P[3 * i], P[3 * i + 1], P[3 * i + 2], UV ? UV[2 * i] : 0], 4 * i);
      vn.set([S[3 * i], S[3 * i + 1], S[3 * i + 2], UV ? UV[2 * i + 1] : 0], 4 * i);
    }
    for (let t = 0; t < nt; t++) tri.set([I[3 * t], I[3 * t + 1], I[3 * t + 2], mesh.triMat ? mesh.triMat[t] : 0], 4 * t);
    gMesh = { nt, pos: storage(device, vp, 'mesh pos'), nrm: storage(device, vn, 'mesh nrm'), tri: storage(device, tri, 'mesh tri') };
    loadMaterials(mesh.materials || []);
    gGLayout = device.createBindGroupLayout({ label: 'gbuffer', entries: [
      { binding: 0, visibility: VS | FS, buffer: { type: 'uniform' } }, { binding: 1, visibility: VS, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: VS, buffer: { type: 'read-only-storage' } }, { binding: 3, visibility: VS, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: FS, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: FS, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 6, visibility: FS, sampler: { type: 'filtering' } }] });
    const gMod = await shader(device, GBUF_WGSL, 'gbuffer');
    pG = await device.createRenderPipelineAsync({
      label: 'gbuffer', layout: device.createPipelineLayout({ bindGroupLayouts: [gGLayout] }),
      vertex: { module: gMod, entryPoint: 'vs' },
      fragment: { module: gMod, entryPoint: 'fs', targets: [{ format: 'rgba32float' }, { format: 'rgba16float' }, { format: 'rgba16float' }] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    gMesh.bg = device.createBindGroup({ layout: gGLayout, entries: [
      { binding: 0, resource: { buffer: gU } }, { binding: 1, resource: { buffer: gMesh.pos } },
      { binding: 2, resource: { buffer: gMesh.nrm } }, { binding: 3, resource: { buffer: gMesh.tri } },
      { binding: 4, resource: { buffer: gMesh.matBuf } }, { binding: 5, resource: gMesh.tex.createView({ dimension: '2d-array' }) },
      { binding: 6, resource: device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 }) }] });
  }

  // Base-colour textures -> one sRGB texture array (images resized to a common square size). Mip levels are made by
  // createImageBitmap resizing (WebGPU has no generateMipmap). Loaded asynchronously; until then the table has no
  // layers and the G-buffer uses baseColorFactor (shading falls back to material() if there is no table).
  function loadMaterials(mats) {
    const has = mats.some(m => m.baseColorFactor || m.baseColorTex);
    const urls = has ? [...new Set(mats.map(m => m.baseColorTex).filter(Boolean))] : [];
    const S = urls.length <= 96 ? 512 : urls.length <= 256 ? 256 : 128, nMip = Math.log2(S) + 1;
    gMesh.hasMat = has;
    gMesh.matBuf = device.createBuffer({ size: Math.max(32, mats.length * 32), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'mesh materials' });
    gMesh.tex = device.createTexture({ size: [urls.length ? S : 1, urls.length ? S : 1, Math.max(1, urls.length)], format: 'rgba8unorm-srgb',
      mipLevelCount: urls.length ? nMip : 1, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: 'base colour' });
    const table = layers => {
      const d = new Float32Array(Math.max(8, mats.length * 8));
      mats.forEach((m, i) => {
        const f = m.baseColorFactor || [...(m.albedo || [1, 1, 1]), 1];
        const layer = m.baseColorTex && layers?.has(m.baseColorTex) ? layers.get(m.baseColorTex) : -1;
        const cut = m.alphaMode === 'MASK' ? (m.alphaCutoff ?? 0.5) : m.alphaMode === 'BLEND' ? 0.5 : -1;
        d.set([f[0], f[1], f[2], f[3] ?? 1, layer, cut, 0, 0], 8 * i);
      });
      device.queue.writeBuffer(gMesh.matBuf, 0, d);
    };
    table(null);
    if (!urls.length) { device.queue.writeTexture({ texture: gMesh.tex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]); return; }
    const layers = new Map(); let done = 0;
    urls.forEach((url, i) => {
      fetch(url).then(r => r.blob())
        .then(b => Promise.all(Array.from({ length: nMip }, (_, m) => createImageBitmap(b, { resizeWidth: S >> m, resizeHeight: S >> m,
          resizeQuality: 'high', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }))))
        .then(imgs => {
          imgs.forEach((img, m) => { device.queue.copyExternalImageToTexture({ source: img }, { texture: gMesh.tex, mipLevel: m, origin: [0, 0, i] }, [S >> m, S >> m, 1]); img.close?.(); });
          layers.set(url, i);
        })
        .catch(e => console.warn('base colour texture failed', url, e))
        .finally(() => {
          if (++done < urls.length) return;
          table(layers);
          console.log(`viewer: ${layers.size}/${urls.length} base-colour textures loaded (${S}², ${nMip} mips)`);
        });
    });
  }

  // Size-dependent targets.
  let T = null;
  function targets(W, H) {
    if (T && T.w === W && T.h === H) return T;
    if (T) { for (const k of ['hdr', 'depth', 'gpos', 'gnrm', 'galb', 'gdepth']) T[k]?.destroy(); T.nearH.forEach(t => t.destroy()); }
    const tex = (fmt, usage, label) => device.createTexture({ size: [W, H], format: fmt, usage, label });
    const RA = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING;
    T = { w: W, h: H, hdr: tex('rgba16float', RA | TB, 'hdr'), depth: tex('depth32float', RA, 'view depth') };
    if (mesh) { T.gpos = tex('rgba32float', RA | TB, 'gbuf pos'); T.gnrm = tex('rgba16float', RA | TB, 'gbuf nrm'); T.galb = tex('rgba16float', RA | TB, 'gbuf albedo'); T.gdepth = tex('depth32float', RA, 'gbuf depth'); }
    // Near-trace history: ping-pong; viewBG[i] reads nearH[i] while the view pass writes nearH[1 - i].
    T.nearH = [0, 1].map(i => tex('rgba32float', RA | TB, 'near history ' + i));
    T.viewBG = [0, 1].map(i => device.createBindGroup({ layout: gView, entries: [
      { binding: 0, resource: { buffer: viewU } },
      { binding: 1, resource: (T.gpos || dummyTex).createView() }, { binding: 2, resource: (T.gnrm || dummyTex).createView() },
      { binding: 3, resource: T.nearH[i].createView() }, { binding: 4, resource: (T.galb || dummyTex).createView() }] }));
    T.errBlocks = [Math.ceil(W / 8), Math.ceil(H / 8)];
    T.errBuf = device.createBuffer({ size: T.errBlocks[0] * T.errBlocks[1] * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: 'error sums' });
    nearPrev = null;
    T.compBG = new Map();   // per reference buffer
    return T;
  }
  let ovMBG = null;
  const ovBG = device.createBindGroup({ layout: gOv, entries: [{ binding: 0, resource: { buffer: ovU } }, { binding: 1, resource: { buffer: solver.probeBuf } }] });

  const B = scene.bounds, diag = Math.hypot(...B.size);
  const tMax = Math.max(30, diag * 1.5);

  // ---- camera (unchanged from proto/viewer.js) ----
  const cam0 = scene.camera;
  function initialPose() {
    const target = [...cam0.target];
    let yaw = cam0.yaw ?? 0, pitch = cam0.pitch ?? 0, dist = cam0.dist ?? 2;
    let eye;
    if (cam0.eye) {
      const d = sub(cam0.eye, target); dist = Math.hypot(...d) || dist;
      yaw = Math.atan2(d[0], d[2]); pitch = Math.asin(Math.max(-1, Math.min(1, d[1] / dist)));
      eye = [...cam0.eye];
    } else eye = add(target, dirOf(yaw, pitch), dist);
    return { mode: cam0.eye || diag > 15 ? 'fly' : 'orbit', target, yaw, pitch, dist, eye };
  }
  let pose = initialPose();
  const maxDist = cam0.maxDist ?? Math.max(pose.dist * 1.05, 0.5);
  let speed = Math.max(0.5, diag / 12), locked = false, changed = false;
  const keys = new Set();
  function syncEye() { if (pose.mode === 'orbit') pose.eye = add(pose.target, dirOf(pose.yaw, pose.pitch), pose.dist); }
  function setMode(m) {
    if (m === pose.mode || (m !== 'fly' && m !== 'orbit')) return;
    syncEye();
    if (m === 'orbit') {
      pose.dist = Math.min(maxDist, Math.max(0.2, pose.dist));
      pose.target = add(pose.eye, dirOf(pose.yaw, pose.pitch), -pose.dist);
    }
    pose.mode = m; changed = true;
  }
  let drag = null, split = 0.5, splitDrag = false, viewMode = 'rc';
  const nearSplit = e => viewMode === 'split' && Math.abs(e.clientX - canvas.getBoundingClientRect().left - split * canvas.clientWidth) < 8;
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId); canvas.focus();
    if (nearSplit(e)) splitDrag = true; else drag = [e.clientX, e.clientY];
  });
  canvas.addEventListener('pointermove', e => {
    canvas.style.cursor = splitDrag || nearSplit(e) ? 'ew-resize' : '';
    if (splitDrag) { split = Math.max(0, Math.min(1, (e.clientX - canvas.getBoundingClientRect().left) / canvas.clientWidth)); changed = true; return; }
    if (!drag || locked) return;
    pose.yaw -= (e.clientX - drag[0]) * 0.005;
    pose.pitch = Math.max(-1.5, Math.min(1.5, pose.pitch + (e.clientY - drag[1]) * 0.005));
    drag = [e.clientX, e.clientY]; changed = true;
  });
  canvas.addEventListener('pointerup', () => { drag = null; splitDrag = false; });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    if (locked) return;
    if (pose.mode === 'orbit') pose.dist = Math.max(0.2, Math.min(maxDist, pose.dist * Math.exp(e.deltaY * 0.001)));
    else speed = Math.max(0.05, Math.min(500, speed * Math.exp(-e.deltaY * 0.001)));
    changed = true;
  }, { passive: false });
  const typing = e => /INPUT|SELECT|TEXTAREA/.test(e.target.tagName);
  window.addEventListener('keydown', e => { if (!typing(e) && !e.metaKey && !e.ctrlKey) keys.add(e.code); });
  window.addEventListener('keyup', e => keys.delete(e.code));
  window.addEventListener('blur', () => keys.clear());
  let lastT = 0;
  function moveFly(now) {
    const dt = lastT ? Math.min(0.1, (now - lastT) / 1000) : 0; lastT = now;
    if (locked || pose.mode !== 'fly' || !keys.size) return;
    const f = dirOf(pose.yaw, pose.pitch).map(x => -x), r = norm(cross(f, [0, 1, 0]));
    let m = [0, 0, 0];
    if (keys.has('KeyW')) m = add(m, f); if (keys.has('KeyS')) m = add(m, f, -1);
    if (keys.has('KeyD')) m = add(m, r); if (keys.has('KeyA')) m = add(m, r, -1);
    if (keys.has('KeyE') || keys.has('Space')) m[1] += 1; if (keys.has('KeyQ')) m[1] -= 1;
    if (!dot(m, m)) return;
    const v = speed * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 4 : 1) * dt;
    pose.eye = add(pose.eye, norm(m), v); changed = true;
  }
  function camera(aspect) {
    syncEye();
    const eye = pose.eye, f = dirOf(pose.yaw, pose.pitch).map(x => -x);
    const r = norm(cross(f, [0, 1, 0])), u = cross(r, f);
    const V = new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, eye), -dot(u, eye), dot(f, eye), 1]);
    const th = Math.tan(35 * Math.PI / 180), n = 0.02, fa = tMax * 1.5, ff = 1 / th;
    const P = new Float32Array([ff / aspect, 0, 0, 0, 0, ff, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]);
    return { eye, r, u, f, th, VP: mul(P, V) };   // VP in GL clip convention (z in [-w, w]); shaders remap
  }
  function benchPose(u) {
    const kf = cam0.bench;
    if (Array.isArray(kf) && kf.length > 1) {
      const x = u * (kf.length - 1), i = Math.min(kf.length - 2, Math.floor(x)), t = x - i;
      const s = t * t * (3 - 2 * t), a = kf[i], b = kf[i + 1];
      const eye = a.eye.map((v, j) => v + (b.eye[j] - v) * s), tg = a.target.map((v, j) => v + (b.target[j] - v) * s);
      const d = sub(eye, tg), L = Math.hypot(...d);
      return { mode: 'fly', eye, target: tg, dist: L, yaw: Math.atan2(d[0], d[2]), pitch: Math.asin(d[1] / L) };
    }
    const p0 = initialPose(), w = 2 * Math.PI * u;
    const yaw = p0.yaw + 0.87 * Math.sin(w), pitch = p0.pitch + 0.12 * Math.sin(2 * w);
    const dist = p0.dist * (0.85 + 0.15 * Math.cos(w));
    return { mode: 'orbit', target: p0.target, yaw, pitch, dist, eye: add(p0.target, dirOf(yaw, pitch), dist) };
  }

  // ---- render: records passes into enc, drawing to the canvas texture getOut() (called after any canvas resize) ----
  let lastErr = '', lastCam = null;
  const vu = new Float32Array(68), ou = new Float32Array(40), oi = new Int32Array(ou.buffer);
  // Near trace history state, reference (created lazily from reference.js), error statistics.
  let nearCur = 0, nearFrame = 0, nearPrev = null, nearKey = '';
  let ref = null, refErr = '', refP = null, errStats = null, errT0 = 0, errBusy = false;
  function ensureRef() {
    if (ref || refErr || refP) return ref;
    refP = import('./reference.js').then(m => m.createReference(gpu, { scene, sdf }))
      .then(r => { ref = r; }).catch(e => { console.error(e); refErr = 'reference failed: ' + (e.message || e); });
    return null;
  }
  function render(enc, getOut, state) {
    const perf = state.perf || NOPERF;
    moveFly(state.wallTime ?? state.time);
    const sc = state.resScale || 1;
    const W = Math.max(1, Math.round(canvas.clientWidth * sc)), H = Math.max(1, Math.round(canvas.clientHeight * sc));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const tg = targets(W, H);
    const cam = camera(W / H);
    Object.assign(cam, { W, H, aspect: W / H, tMax });
    lastCam = cam;
    const dv = DEBUG_VIEWS[state.debug] || DEBUG_VIEWS[''];
    const prim = state.primary === 'sdf' ? 1 : exactPrim;
    lastErr = '';
    let vp = viewPipe(dv[1], prim);
    if (!vp.v) { lastErr = 'compiling view…'; vp = viewPipe(0, exactPrim); }
    else if (vp.v instanceof Error) { lastErr = `debug view "${state.debug}" unavailable (see console)`; vp = viewPipe(0, exactPrim); }
    const vis = state.interp ? state.interp !== 'plain' : !!state.vis;

    // 0. Mesh scenes: rasterise the G-buffer (exact triangles).
    if (prim === 2 && gMesh) {
      const g = new Float32Array(20); g.set(cam.VP, 0); g.set([...cam.eye, 0], 16);
      g[19] = gMesh.hasMat ? 1 : 0;
      device.queue.writeBuffer(gU, 0, g);
      const pass = enc.beginRenderPass({ label: 'gbuffer', timestampWrites: perf.pass('gbuffer'),
        colorAttachments: [
          { view: tg.gpos.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
          { view: tg.gnrm.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
          { view: tg.galb.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
        depthStencilAttachment: { view: tg.gdepth.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard' } });
      pass.setPipeline(pG); pass.setBindGroup(0, gMesh.bg); pass.draw(gMesh.nt * 3);
      pass.end();
    }

    // 1. RC image -> HDR target (+ depth).
    vu.set([...cam.eye, cam.th, ...cam.r, state.expo ?? 1, ...cam.u, tMax, ...cam.f, 0.4,
      W, H, prim === 1 ? 0.005 : Math.max(0.005, 0.5 * voxel), vis ? 1 : 0, state.refl === false ? 0 : 1, 0, 0, 0]);
    vu.set(cam.VP, 24);   // ViewU: 6 vec4 then VP
    // Near-field trace ("cascade -1"): state.nearTrace 0 off | 1 trace | 2 SDF AO; nearRays, nearDist, nearHist.
    const nearMode = +(state.nearTrace ?? 0) || 0;
    const key = JSON.stringify([state.nearRays, state.nearDist, state.nearLevel, dv[1], prim]);
    if (nearMode !== 1 || key !== nearKey) { nearKey = key; nearPrev = null; }
    const prevH = nearCur; nearCur ^= 1;   // read nearH[prevH], write nearH[nearCur]
    vu.set([nearMode, Math.max(1, Math.min(16, Math.round(state.nearRays || 4))), nearFrame++ % 4096, Math.max(1, Math.min(31, Math.round(state.nearHist ?? 16))),
      Math.max(1, Math.round(state.nearLevel || 1)), state.nearDist || 1, nearPrev ? 1 : 0, 0, ...(nearPrev ? nearPrev.eye : cam.eye), 0], 40);
    vu.set(nearPrev ? nearPrev.VP : cam.VP, 52);
    nearPrev = nearMode === 1 ? { VP: cam.VP, eye: [...cam.eye] } : null;
    device.queue.writeBuffer(viewU, 0, vu);
    {
      const pass = enc.beginRenderPass({ label: 'view', timestampWrites: perf.pass('view'),
        colorAttachments: [{ view: tg.hdr.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] },
          { view: tg.nearH[nearCur].createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, -1] }],
        depthStencilAttachment: { view: tg.depth.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' } });
      pass.setPipeline(vp.v); pass.setBindGroup(0, solver.worldGroup()); pass.setBindGroup(1, tg.viewBG[prevH]); if (mv) pass.setBindGroup(2, mv.viewGroup);
      pass.draw(3); pass.end();
    }

    // 2. Reference (progressive), only while a view needs it. Reset whenever what it sees changes (reference.js also
    // resets itself on camera/size/scene-uniform changes).
    viewMode = VIEWS.includes(state.view) ? state.view : 'rc';
    const wantRef = viewMode !== 'rc' && dv[1] === 0;
    let hasRef = false;
    if (wantRef && ensureRef()) {
      try { ref.trace(enc, state, cam, W, H); hasRef = true; }
      catch (e) { console.error(e); refErr = 'reference failed: ' + (e.message || e); ref = null; }
    }
    if (wantRef && !ref) lastErr = refErr || 'reference compiling…';
    const refBuf = hasRef ? ref.hdr : dummyBuf, refSize = hasRef ? ref.size : [1, 1];

    // 2. Composite + probe overlay -> canvas.
    const cu = new ArrayBuffer(48), cf = new Float32Array(cu), cuI = new Uint32Array(cu);
    cf.set([state.expo ?? 1, dv[1] === 0 ? 1 : 0, VIEWS.indexOf(viewMode), hasRef ? 1 : 0, split * W, state.diffMode === 'abs' ? 1 : 0, state.diffScale || 0.5, 0]);
    cuI.set([refSize[0], refSize[1], W, H], 8);
    device.queue.writeBuffer(compU, 0, cu);
    if (!tg.compBG.has(refBuf)) tg.compBG.set(refBuf, device.createBindGroup({ layout: gComp, entries: [
      { binding: 0, resource: { buffer: compU } }, { binding: 1, resource: tg.hdr.createView() }, { binding: 2, resource: { buffer: refBuf } }] }));

    // 3. Error statistics (diff/split views): block sums on the GPU, read back asynchronously every 500 ms.
    const now = performance.now();
    if (hasRef && (viewMode === 'diff' || viewMode === 'split') && !errBusy && now - errT0 > 500) {
      errT0 = now; errBusy = true;
      const [bx, by] = tg.errBlocks, size = bx * by * 16, samples = ref.samples;
      device.queue.writeBuffer(errU, 0, new Uint32Array([refSize[0], refSize[1], W, H, bx, by, 0, 0]));
      const ep = enc.beginComputePass({ label: 'error stats' });
      ep.setPipeline(pErr);
      ep.setBindGroup(0, device.createBindGroup({ layout: gErr, entries: [{ binding: 0, resource: { buffer: errU } },
        { binding: 1, resource: tg.hdr.createView() }, { binding: 2, resource: { buffer: refBuf } }, { binding: 3, resource: { buffer: tg.errBuf } }] }));
      ep.dispatchWorkgroups(Math.ceil(bx / 8), Math.ceil(by / 8)); ep.end();
      const rb = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(tg.errBuf, 0, rb, 0, size);
      pendingErr = { rb, n: W * H, samples };
    }
    if (!hasRef) errStats = null;

    const pass = enc.beginRenderPass({ label: 'composite', timestampWrites: perf.pass('composite'),
      colorAttachments: [{ view: getOut().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
      depthStencilAttachment: { view: tg.depth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' } });
    pass.setPipeline(pComp); pass.setBindGroup(0, tg.compBG.get(refBuf)); pass.draw(3);
    const lvl = state.probes;
    if (lvl >= 0 && solver.cascades[lvl] && solver.cascades[lvl].N) {
      const c = solver.cascades[lvl];
      ou.fill(0); ou.set(cam.VP, 0); ou.set([...(PROBE_COLORS[lvl] ?? [1, 1, 1]), 1], 16);
      ou.set([W, H, (PROBE_SIZES[lvl] ?? 16) * sc, state.debug === 'pnormal' ? 1 : 0], 20); oi.set([c.base, 2, 0, 0], 24);
      device.queue.writeBuffer(ovU, 0, ou);
      pass.setPipeline(pOv); pass.setBindGroup(0, ovBG); pass.draw(6, c.N);
      // mover probes (cascade 0 overlay): this frame's transformed positions, magenta
      const M = solver.movers;
      if (lvl === 0 && M?.linkBuf && M.active) {
        ou.set([1, 0.2, 0.85, 1], 16); ou[22] = (PROBE_SIZES[0] + 1) * sc; oi.set([0, 7, 0, 1], 24); oi.set(M.activeFlags(), 28);
        device.queue.writeBuffer(ovMU, 0, ou);
        ovMBG = ovMBG || device.createBindGroup({ layout: gOv, entries: [{ binding: 0, resource: { buffer: ovMU } }, { binding: 1, resource: { buffer: M.linkBuf } }] });
        pass.setBindGroup(0, ovMBG); pass.draw(6, M.count);
      }
    }
    pass.end();
  }

  // Call after the frame's submit: maps the pending error-statistics readback.
  let pendingErr = null;
  function afterSubmit() {
    const pe = pendingErr; if (!pe) return; pendingErr = null;
    pe.rb.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Float32Array(pe.rb.getMappedRange()), t = [0, 0, 0, 0];
      for (let i = 0; i < a.length; i += 4) for (let j = 0; j < 4; j++) t[j] += a[i + j];
      pe.rb.unmap(); pe.rb.destroy();
      if (viewMode === 'diff' || viewMode === 'split')
        errStats = { relL1: t[0] / Math.max(1e-9, t[1]), mre: t[2] / pe.n, mae: t[0] / pe.n, rmse: Math.sqrt(t[3] / pe.n), samples: pe.samples };
    }).catch(() => {}).finally(() => { errBusy = false; });
  }

  return {
    render, afterSubmit,
    get error() { return lastErr; },
    get camera() { return lastCam; },
    get reference() { return ref; },
    get referenceError() { return refErr; },
    get samples() { return ref ? ref.samples : 0; },
    get errorStats() { return errStats; },    // {relL1, mre, mae, rmse, samples} in diff/split views, else null
    get split() { return split; }, set split(v) { split = Math.max(0, Math.min(1, +v || 0.5)); },
    get mode() { return pose.mode; },
    get primaryModes() { return mesh ? ['exact (raster)', 'sdf'] : ['exact', 'sdf']; },
    setMode,
    reset() { pose = initialPose(); changed = true; },
    lock(v) { locked = v; keys.clear(); },
    getPose() { syncEye(); return structuredClone(pose); },
    setPose(p) { pose = structuredClone(p); },
    benchPose,
    serialize() {
      syncEye();
      return pose.mode === 'orbit'
        ? ['o', ...pose.target, pose.yaw, pose.pitch, pose.dist].map(v => typeof v === 'number' ? r4(v) : v).join(',')
        : ['f', ...pose.eye, pose.yaw, pose.pitch].map(v => typeof v === 'number' ? r4(v) : v).join(',');
    },
    deserialize(s) {
      const a = String(s || '').split(','), v = a.slice(1).map(Number);
      if (v.some(isNaN)) return;
      if (a[0] === 'o' && v.length === 6) { pose = { ...pose, mode: 'orbit', target: v.slice(0, 3), yaw: v[3], pitch: v[4], dist: v[5] }; syncEye(); }
      if (a[0] === 'f' && v.length === 5) pose = { ...pose, mode: 'fly', eye: v.slice(0, 3), yaw: v[3], pitch: v[4] };
    },
    takeChanged() { const c = changed; changed = false; return c; },
    get speed() { return speed; },
  };
}
