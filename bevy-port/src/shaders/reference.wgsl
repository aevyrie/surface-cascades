// Path-traced ground-truth reference (port of FS_TRACE in proto/reference.js). Progressive unidirectional path tracer
// over the scene WGSL + SDF provider (sphere tracing map()), independent of the solver. Conventions match the viewer:
//  - Lambert (metal < .01 && rough > .95): f = alb/π.
//  - Otherwise GGX (alpha = rough², min .003), Schlick-GGX visibility (k = alpha/2), Schlick F with
//    F0 = mix(.04, alb, metal), plus a diffuse lobe kd/π with kd = alb·(1-metal)·(1 - (.04·A + B)) (split-sum fit).
//  - Emissive geometry is hit by rays. Sun (delta) and sphere lights use next-event estimation with hard shadow rays;
//    sphere lights hit by BSDF rays (is_direct_light ids) are MIS-weighted (power heuristic) against cone sampling.
//  - Running mean of linear radiance per pixel in `acc` (rgb = mean, a = sample count), one band of rows per dispatch.
struct RefU {
  res: vec2u, row0: u32, rows: u32,
  seed: u32, max_depth: i32, rr_depth: i32, jitter: u32,
  t_max: f32, _p0: f32, _p1: f32, _p2: f32,
}
@group(1) @binding(0) var<storage, read_write> acc: array<vec4f>;
@group(1) @binding(1) var<uniform> ru: RefU;

const RF_PI: f32 = 3.14159265;
const RF_STEPS: i32 = 256;
const RF_MAXD: i32 = 64;

var<private> rf_s: u32;
fn rf_pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rf_rnd() -> f32 { rf_s = rf_pcg(rf_s); return f32(rf_s >> 8u) * (1. / 16777216.); }

fn rf_onb(n: vec3f, t: ptr<function, vec3f>, b: ptr<function, vec3f>) {
  let s = select(-1., 1., n.z >= 0.); let a = -1. / (s + n.z); let c = n.x * n.y * a;
  *t = vec3f(1. + s * n.x * n.x * a, s * c, -s * n.x); *b = vec3f(c, s + n.y * n.y * a, -n.y);
}

// Sphere tracing with the same hit threshold as trace(), but more steps (ground truth).
fn rf_march(ro: vec3f, rd: vec3f, tmax: f32, id: ptr<function, f32>) -> f32 {
  var t = 0.; *id = -1.;
  for (var i = 0; i < RF_STEPS; i++) {
    let h = map(ro + rd * t);
    if (h.x < .002) { *id = h.y; return t; }
    t += h.x; if (t > tmax) { return -1.; }
  }
  let h = map(ro + rd * t);                 // out of steps: accept a near-miss as a hit (grazing rays)
  if (h.x < .02) { *id = h.y; return t; }
  return -1.;
}
// Visibility toward sphere light (c, R) along l; reaching the light's own geometry counts as visible.
fn rf_light_vis(ro: vec3f, l: vec3f, tl: f32, c: vec3f, R: f32) -> bool {
  var t = 0.;
  for (var i = 0; i < RF_STEPS; i++) {
    let q = ro + l * t; let d = map(q).x;
    if (d < .002) { return length(q - c) < R + .02; }
    t += d; if (t > tl + .01) { return true; }
  }
  return true;
}

fn rf_env_brdf(rough: f32, nov: f32) -> vec2f {
  let c0 = vec4f(-1., -.0275, -.572, .022); let c1 = vec4f(1., .0425, 1.04, -.04);
  let r = rough * c0 + c1; let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
  return vec2f(-1.04, 1.04) * a004 + r.zw;
}
fn rf_d(noh: f32, a: f32) -> f32 { let a2 = a * a; let d = noh * noh * (a2 - 1.) + 1.; return a2 / (RF_PI * d * d); }
fn rf_g1(nox: f32, a: f32) -> f32 { let a2 = a * a; return 2. * nox / (nox + sqrt(a2 + (1. - a2) * nox * nox)); }
fn rf_lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }

struct RfSurf { n: vec3f, V: vec3f, kd: vec3f, F0: vec3f, a: f32, p_spec: f32, nov: f32, lam: bool }

fn rf_setup(n: vec3f, V: vec3f, alb: vec3f, rough: f32, metal: f32) -> RfSurf {
  var s: RfSurf; s.n = n; s.V = V; s.nov = max(dot(n, V), 1e-3);
  s.lam = metal < .01 && rough > .95;
  s.a = max(rough * rough, .003); s.F0 = mix(vec3f(.04), alb, metal);
  if (s.lam) { s.kd = alb; s.p_spec = 0.; return s; }
  let ab = rf_env_brdf(rough, s.nov); let spec_w = s.F0 * ab.x + ab.y;
  s.kd = alb * (1. - metal) * (1. - (.04 * ab.x + ab.y));
  let ls = rf_lum(spec_w); let ld = rf_lum(s.kd);
  s.p_spec = select(clamp(ls / (ls + ld), .05, .95), 1., ld <= 1e-6);
  return s;
}
// f·cos and the sampling pdf (solid angle) for direction L.
fn rf_eval(s: RfSurf, L: vec3f, fc: ptr<function, vec3f>, pdf: ptr<function, f32>) {
  *fc = vec3f(0.); *pdf = 0.;
  let nol = dot(s.n, L); if (nol <= 0.) { return; }
  *fc = s.kd / RF_PI * nol; let pd = nol / RF_PI;
  if (s.lam) { *pdf = pd; return; }
  let h = normalize(s.V + L); let noh = max(dot(s.n, h), 0.); let voh = max(dot(s.V, h), 0.);
  let D = rf_d(noh, s.a); let k = s.a * .5;
  let vis = .25 / ((nol * (1. - k) + k) * (s.nov * (1. - k) + k));
  let F = s.F0 + (1. - s.F0) * pow(1. - voh, 5.);
  *fc += D * vis * F * nol;
  let ps = D * rf_g1(s.nov, s.a) / (4. * s.nov);          // VNDF pdf of the reflected direction
  *pdf = (1. - s.p_spec) * pd + s.p_spec * ps;
}
fn rf_sample(s: RfSurf) -> vec3f {
  var t: vec3f; var b: vec3f; rf_onb(s.n, &t, &b);
  if (s.lam || rf_rnd() >= s.p_spec) {
    let r1 = rf_rnd(); let r2 = rf_rnd(); let r = sqrt(r1); let ph = 2. * RF_PI * r2;
    return normalize(t * r * cos(ph) + b * r * sin(ph) + s.n * sqrt(max(0., 1. - r1)));
  }
  // GGX visible-normal sampling (Heitz 2018)
  let a = s.a;
  let Ve = normalize(vec3f(dot(s.V, t), dot(s.V, b), max(dot(s.V, s.n), 1e-4)));
  let Vh = normalize(vec3f(a * Ve.x, a * Ve.y, Ve.z));
  let lsq = Vh.x * Vh.x + Vh.y * Vh.y;
  let T1 = select(vec3f(1., 0., 0.), vec3f(-Vh.y, Vh.x, 0.) * inverseSqrt(lsq), lsq > 0.); let T2 = cross(Vh, T1);
  let r = sqrt(rf_rnd()); let ph = 2. * RF_PI * rf_rnd();
  let t1 = r * cos(ph); var t2 = r * sin(ph); let sv = .5 * (1. + Vh.z);
  t2 = (1. - sv) * sqrt(max(0., 1. - t1 * t1)) + sv * t2;
  let Nh = t1 * T1 + t2 * T2 + sqrt(max(0., 1. - t1 * t1 - t2 * t2)) * Vh;
  let Ne = normalize(vec3f(a * Nh.x, a * Nh.y, max(1e-6, Nh.z)));
  let h = t * Ne.x + b * Ne.y + s.n * Ne.z;
  return reflect(-s.V, h);
}

// Solid-angle pdf of uniform cone sampling of sphere light j from x (0 if inside).
fn rf_light_pdf(x: vec3f, j: i32) -> f32 {
  let L4 = frame.light_pos_r[j]; let D = length(L4.xyz - x); let R = L4.w;
  if (D <= R) { return 0.; }
  let s2 = R * R / (D * D); let om = s2 / (1. + sqrt(max(0., 1. - s2)));
  return 1. / (2. * RF_PI * om);
}
fn rf_find_light(p: vec3f) -> i32 {
  var j = -1; var best = .05;
  for (var i = 0; i < 8; i++) {
    if (u32(i) >= frame.num_lights) { break; }
    let d = abs(length(p - frame.light_pos_r[i].xyz) - frame.light_pos_r[i].w);
    if (d < best) { best = d; j = i; }
  }
  return j;
}

fn rf_path(ro_in: vec3f, rd_in: vec3f) -> vec3f {
  var ro = ro_in; var rd = rd_in;
  var L = vec3f(0.); var thr = vec3f(1.); var p_prev = ro; var pdf_prev = 0.;
  for (var d = 0; d <= RF_MAXD; d++) {
    if (d > ru.max_depth) { break; }
    var id: f32; let t = rf_march(ro, rd, ru.t_max, &id);
    if (t < 0.) { L += thr * sky(rd); break; }
    let p = ro + rd * t; let n = calc_n(p);
    let mat = material(p, id);
    if (dot(mat.em, mat.em) > 0.) {
      var w = 1.;
      if (d > 0 && is_direct_light(id)) {
        let j = rf_find_light(p);
        if (j >= 0) { let pl = rf_light_pdf(p_prev, j); w = pdf_prev * pdf_prev / max(pdf_prev * pdf_prev + pl * pl, 1e-30); }
      }
      L += thr * mat.em * w;
    }
    if (d == ru.max_depth) { break; }
    let V = -rd;
    let s = rf_setup(n, V, mat.alb, mat.rough, mat.metal);
    if (s.lam && dot(mat.alb, mat.alb) <= 0.) { break; }
    let q = p + n * .01; var fc: vec3f; var pb: f32;
    // sun (delta light): sun_col is irradiance on a surface facing it
    let sun_col = frame.sun_col.xyz;
    if (dot(sun_col, sun_col) > 0.) {
      let l = normalize(frame.sun_dir.xyz);
      rf_eval(s, l, &fc, &pb);
      var sid: f32;
      if (dot(fc, fc) > 0. && rf_march(q, l, ru.t_max, &sid) < 0.) { L += thr * sun_col * fc; }
    }
    // sphere lights: uniform cone sampling, MIS with BSDF sampling
    for (var i = 0; i < 8; i++) {
      if (u32(i) >= frame.num_lights) { break; }
      let c = frame.light_pos_r[i].xyz; let R = frame.light_pos_r[i].w;
      var w = c - q; let D = length(w); if (D <= R * 1.001) { continue; }
      w /= D;
      let s2 = R * R / (D * D); let om = s2 / (1. + sqrt(max(0., 1. - s2)));
      let cos_t = 1. - rf_rnd() * om; let sin_t = sqrt(max(0., 1. - cos_t * cos_t)); let ph = 2. * RF_PI * rf_rnd();
      var tt: vec3f; var bb: vec3f; rf_onb(w, &tt, &bb);
      let l = normalize(tt * sin_t * cos(ph) + bb * sin_t * sin(ph) + w * cos_t);
      rf_eval(s, l, &fc, &pb);
      if (dot(fc, fc) <= 0.) { continue; }
      let tc = D * dot(w, l); let h2 = D * D - tc * tc; let tl = tc - sqrt(max(R * R - h2, 0.));
      if (!rf_light_vis(q, l, tl, c, R)) { continue; }
      let pl = 1. / (2. * RF_PI * om); let wm = pl * pl / (pl * pl + pb * pb);
      L += thr * frame.light_col[i].xyz * fc * (wm / pl);
    }
    // continue the path
    let Ln = rf_sample(s);
    rf_eval(s, Ln, &fc, &pb);
    if (pb <= 1e-8 || dot(fc, fc) <= 0.) { break; }
    thr *= fc / pb;
    if (d >= ru.rr_depth) {
      let pr = min(max(thr.r, max(thr.g, thr.b)), .95);
      if (rf_rnd() >= pr) { break; }
      thr /= pr;
    }
    p_prev = q; pdf_prev = pb; ro = q; rd = Ln;
  }
  return L;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ru.res.x || gid.y >= ru.rows) { return; }
  let y = ru.row0 + gid.y;
  if (y >= ru.res.y) { return; }
  // gl_FragCoord convention (y up) for the seed, as proto
  let ip = vec2u(gid.x, ru.res.y - 1u - y);
  rf_s = rf_pcg(ip.x + rf_pcg(ip.y + rf_pcg(ru.seed)));
  var px = vec2f(ip) + .5; if (ru.jitter != 0u) { px += vec2f(rf_rnd(), rf_rnd()) - .5; }
  let res = vec2f(ru.res);
  let uv = px / res * 2. - 1.;
  let rd = normalize(frame.rt.xyz * uv.x * frame.tan_h * res.x / res.y + frame.up.xyz * uv.y * frame.tan_h + frame.fw.xyz);
  var L = rf_path(frame.eye.xyz, rd);
  // non-finite test on the bits: Metal fast math folds L != L to false
  let lb = bitcast<vec3u>(L) & vec3u(0x7f800000u);
  if (any(lb == vec3u(0x7f800000u))) { L = vec3f(0.); }
  let k = y * ru.res.x + gid.x;
  let prev = acc[k]; let n = prev.a;
  acc[k] = vec4f(select(prev.rgb + (L - prev.rgb) / (n + 1.), L, n < .5), n + 1.);
}
