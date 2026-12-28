// Probe-ray reference (PROBE_REF=1, tools/probe_ref.py): the reference tracer along the cascades' own rays, against
// their merged radiance. Appended to the reference tracer (reference.rs) in place of its camera entry point.
// The image's top half is the reference, the bottom half the cascades' value for the same slot, both a running mean
// over passes. Slot t (pixel index within a half) samples level t % (levels + 1), at a fixed pseudo-random texel of
// that level (or, HL_VIEW, of the level's largest-weight lookup probe at a fixed random primary surface point); slot
// level `levels` is the irradiance lookup at a primary surface point (the hit of a fixed random camera ray per slot).
// Direct lights reach probes only through hit_radiance's next-event estimation, so wherever the reference's first vertex
// is a direct light it holds 0.
//
// Primary-point slot (both halves 0 where the point is a direct light or outside class HL_CLASS):
// - default: the level-HL_LEVEL lookup (hl_irr_lv, a copy of irr_lv) against π × cosine-sampled paths from the point;
//   HL_PROBE: the lookup's largest-weight probe's slot 0 against paths from that probe
// - HL_FIX: fixed-point test of the converged field: the reference side is one cosine ray whose first hit radiates
//   RC's own outgoing radiance (hl_rc_ray: emission + hit_albedo / π × (next-event direct light + the HL_HITLV lookup)),
//   × π, so A / B measures the gain of one bounce through the field
// - HL_HIT: bounce gain at hits of level-HL_LEVEL probe rays: the HL_HITLV lookup at the hit against π × cosine paths
// Per-level radiance rows: a level-i texel holds the radiance arriving at its probe along d from beyond start_i, used
// where the finer interval [.., start_i) is free, so the reference traces from P + d·start_i and slots whose
// [0, start_i) segment is blocked hold 0 in both halves.
// - default: the stored texel against reference paths
// - HL_DIR: the stored texel against RC's own transport along d (hl_rc_ray), both weighted by the probe's cosine as its
//   slot 0 is; HL_BAND selects texels by where the centre ray first hits; HL_FOOT averages the transport over the
//   texel's footprint (2 × 2 sub-directions), which the stored texel approximates where it is merged from above
@compute @workgroup_size(8, 8)
fn probe_main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ru.res.x || gid.y >= ru.rows) { return; }
  let y = ru.row0 + gid.y;
  let half = ru.res.y / 2u;
  if (y >= 2u * half) { return; }
  let is_ref = y < half;
  let t = (y % half) * ru.res.x + gid.x;
  let nl = u32(lvx.st.x);   // ring stack 0's levels
  let k = y * ru.res.x + gid.x;
  if (t % (nl + 1u) == nl) {
    var E = vec3f(0.);
    if (!HL_DIR) { E = hl_point_slot(t, is_ref); }
    let prev = acc[k]; let c0 = prev.a;
    acc[k] = vec4f(select(prev.rgb + (E - prev.rgb) / (c0 + 1.), E, c0 < .5), c0 + 1.);
    return;
  }
  if (HL_ONLY) { acc[k] = vec4f(0., 0., 0., acc[k].a + 1.); return; }
  let lv = i32(t % (nl + 1u));
  let A = lvx.a[lv]; let C = lvx.c[lv];
  let r = u32(A.x); let rr = r * r; let ntex = u32(A.w) * rr;
  if (ntex == 0u) { acc[k] = vec4f(0.); return; }
  var i = rf_pcg(t / (nl + 1u) + 0x9e3779b9u) % ntex;
  if (HL_VIEW) {
    let kk = hl_view_probe(t, lv);
    if (kk < 0) { acc[k] = vec4f(0., 0., 0., acc[k].a + 1.); return; }
    i = u32(kk - A.z) * rr + i % rr;
  }
  let pk = i / rr; let j = i % rr;
  let uv = vec2f(f32(j % r), f32(j / r));
  let d = oct_dec((uv + .5) / f32(r) * 2. - 1.);
  let P = g_pn[A.z + i32(pk)].xyz;
  let start = C.y;
  rf_cone = 0.;
  var L = vec3f(0.);
  if (start <= 0. || rf_trace(P, d, start, 0.).t < 0.) {
    let h1 = rf_trace(P + d * start, d, ru.t_max, 0.);
    let seen = !(h1.t >= 0. && is_direct_light(h1.id));
    if (!HL_DIR) {
      if (!is_ref) { L = rad_unpack(g_rad[u32(A.y) + i]).rgb; }
      else if (seen) { rf_s = rf_pcg(t + rf_pcg(ru.seed)); L = rf_path(P + d * start, d); }
    } else if (seen && hl_band(h1.t, C.z - start)) {
      if (!is_ref) { L = rad_unpack(g_rad[u32(A.y) + i]).rgb; }
      else {
        let ns = select(1, 4, HL_FOOT);
        for (var q = 0; q < ns; q++) {
          var dq = d;
          if (HL_FOOT) { dq = oct_dec((uv + (vec2f(f32(q % 2), f32(q / 2)) + .5) * .5) / f32(r) * 2. - 1.); }
          rf_s = rf_pcg(t + rf_pcg(ru.seed) + u32(q));
          L += hl_rc_ray(P + dq * start, dq).rgb;
        }
        L /= f32(ns);
      }
      L *= max(dot(g_pn[lvl.num.y + A.z + i32(pk)].xyz, d), 0.);
    }
    if (is_ref) {
      let lb = bitcast<vec3u>(L) & vec3u(0x7f800000u);
      if (any(lb == vec3u(0x7f800000u))) { L = vec3f(0.); }
    }
  }
  let prev = acc[k]; let n = prev.a;
  acc[k] = vec4f(select(prev.rgb + (L - prev.rgb) / (n + 1.), L, n < .5), n + 1.);
}

// Camera ray of slot t: its first hit (rf_trace) and the direction.
fn hl_cam(t: u32) -> vec3f {
  rf_s = rf_pcg(t * 7u + 0x1234u);
  let cuv = vec2f(rf_rnd(), rf_rnd()) * 2. - 1.; let ar = frame.res.x / frame.res.y;
  return normalize(frame.rt.xyz * cuv.x * frame.tan_h * ar + frame.up.xyz * cuv.y * frame.tan_h + frame.fw.xyz);
}
// Level lv's largest-weight lookup probe at slot t's primary surface point, or -1.
fn hl_view_probe(t: u32, lv: i32) -> i32 {
  let d0 = hl_cam(t);
  let h0 = rf_trace(frame.eye.xyz, d0, ru.t_max, 0.);
  if (h0.t < 0. || is_direct_light(h0.id)) { return -1; }
  var n0 = h0.n; if (dot(n0, d0) > 0.) { n0 = -n0; }
  return hl_top(lv, frame.eye.xyz + d0 * h0.t + n0 * .01, n0);
}
// Cosine-distributed direction about n.
fn hl_cos_dir(n: vec3f) -> vec3f {
  let u1 = rf_rnd(); let u2 = rf_rnd(); let ph = 2. * RF_PI * u1; let st = sqrt(u2);
  var tt: vec3f; var bb: vec3f; rf_onb(n, &tt, &bb);
  return normalize(tt * st * cos(ph) + bb * st * sin(ph) + n * sqrt(max(0., 1. - u2)));
}
// π × reference radiance along a cosine ray from o (normal n); 0 where it first sees a direct light.
fn hl_ref_irr(o: vec3f, n: vec3f) -> vec3f {
  let dir = hl_cos_dir(n);
  let h1 = rf_trace(o, dir, ru.t_max, 0.);
  if (h1.t >= 0. && is_direct_light(h1.id)) { return vec3f(0.); }
  return rf_path(o, dir) * RF_PI;
}
// RC's transport along a ray: the outgoing radiance hit_radiance gives its first hit (emission, plus hit_albedo / π × the
// next-event direct light and the HL_HITLV lookup), or the sky on escape; a = 1 where it first sees a direct light
// (rgb 0, as the cascades never see their emission).
fn hl_rc_ray(o: vec3f, d: vec3f) -> vec4f {
  let h = rf_trace(o, d, ru.t_max, 0.);
  if (h.t < 0.) { return vec4f(sky(d), 0.); }
  if (is_direct_light(h.id)) { return vec4f(0., 0., 0., 1.); }
  let p = o + d * h.t; var nh = h.n; if (dot(nh, d) > 0.) { nh = -nh; }
  var mat = material(p, h.id); if (h.alb.w > .5) { mat.alb = h.alb.rgb; }
  let under = select(1., 1. - coat_albedo(mat, max(-dot(nh, d), 1e-3)), coated(mat));
  return vec4f(mat.em * under + hit_albedo(mat, nh, d) / RF_PI * (hl_direct(p + nh * h.eps, nh) + hl_irr_hit(HL_HITLV, p + nh * .01, nh)), 0.);
}
// The primary-point slot's value (see the header).
fn hl_point_slot(t: u32, is_ref: bool) -> vec3f {
  let d0 = hl_cam(t);
  if (HL_HIT) {
    let hc = rf_trace(frame.eye.xyz, d0, ru.t_max, 0.);
    if (hc.t < 0. || is_direct_light(hc.id)) { return vec3f(0.); }
    var nc = hc.n; if (dot(nc, d0) > 0.) { nc = -nc; }
    let kk = hl_top(HL_LEVEL, frame.eye.xyz + d0 * hc.t + nc * .01, nc);
    if (kk < 0) { return vec3f(0.); }
    // a uniform random direction from the probe, traced over its level's interval
    let C = lvx.c[HL_LEVEL];
    let z = rf_rnd() * 2. - 1.; let ph = 2. * RF_PI * rf_rnd(); let sr = sqrt(max(0., 1. - z * z));
    let dp = vec3f(sr * cos(ph), sr * sin(ph), z);
    let P = g_pn[kk].xyz;
    let h0 = rf_trace(P, dp, C.z, 0.);
    if (h0.t < C.y || is_direct_light(h0.id)) { return vec3f(0.); }
    var n = h0.n; if (dot(n, dp) > 0.) { n = -n; }
    let q = P + dp * h0.t;
    if (!hl_class(q + n * .01, n)) { return vec3f(0.); }
    if (!is_ref) { return hl_irr_hit(HL_HITLV, q + n * .01, n); }
    rf_s = rf_pcg(t + rf_pcg(ru.seed));
    return hl_finite(hl_ref_irr(q + n * h0.eps, n));
  }
  let h0 = rf_trace(frame.eye.xyz, d0, ru.t_max, 0.);
  if (h0.t < 0. || is_direct_light(h0.id)) { return vec3f(0.); }
  var n = h0.n; if (dot(n, d0) > 0.) { n = -n; }
  let q = frame.eye.xyz + d0 * h0.t;
  if (!hl_class(q + n * .01, n)) { return vec3f(0.); }
  // the point, or (HL_PROBE) the lookup's largest-weight probe
  var o = q + n * h0.eps; var no = n; var kp = -1;
  if (HL_PROBE) {
    kp = hl_top(HL_LEVEL, q + n * .01, n);
    if (kp < 0) { return vec3f(0.); }
    o = g_pn[kp].xyz; no = g_pn[lvl.num.y + kp].xyz;
  }
  var A = hl_irr_lv(HL_LEVEL, q + n * .01, n);
  if (HL_PROBE) { A = hl_pd(kp, 0).rgb; }
  // both halves draw the same ray (same seed): the fixed-point test drops slots whose ray sees a direct light
  rf_s = rf_pcg(t + rf_pcg(ru.seed));
  if (!HL_FIX) { return select(A, hl_finite(hl_ref_irr(o, no)), is_ref); }
  let R = hl_rc_ray(o, hl_cos_dir(no));
  if (R.a > .5) { return vec3f(0.); }
  return select(A, hl_finite(R.rgb * RF_PI), is_ref);
}
fn hl_finite(v: vec3f) -> vec3f {
  let lb = bitcast<vec3u>(v) & vec3u(0x7f800000u);
  return select(v, vec3f(0.), any(lb == vec3u(0x7f800000u)));
}

// Copies of lookup.wgsl's cell_probe / probe_data / sh_irr / irr_fallback / irr_lv over this pass's bindings.
fn hl_cell(lv: i32, c: vec3i) -> i32 {
  let B = lvx.b[lv];
  if (any(c < vec3i(0)) || any(c >= B.xyz)) { return -1; }
  return bitcast<i32>(g_need[lvl.num.w + cell_off(lv, c)]);
}
fn hl_pd(g: i32, i: i32) -> vec4f { return g_irr[g * 5 + i]; }
fn hl_sh(g: i32, n: vec3f) -> vec3f { return .25 * (hl_pd(g, 1).rgb + hl_pd(g, 2).rgb * n.x + hl_pd(g, 3).rgb * n.y + hl_pd(g, 4).rgb * n.z); }
// lookup.wgsl's probe_side (this pass reads stack 0, base spacing lvx.c[0].x)
fn hl_side(pp: vec3f, p: vec3f, n: vec3f) -> f32 { let sb = lvx.c[0].x; return smoothstep(-.75 * sb, -.25 * sb, dot(pp - p, n)); }
fn hl_fallback(p: vec3f, n: vec3f, lv0: i32) -> vec3f {
  var E = vec3f(0.); var rest = 1.;
  for (var lv = lv0; lv < lvx.st.x; lv++) {
    let s = lvx.c[lv].x;
    let g = (p - lvx.d[lv].xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
    var acc = vec3f(0.); var ws = 0.;
    for (var j = 0; j < 8; j++) {
      let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
      let k = hl_cell(lv, b + o); if (k < 0) { continue; }
      let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
      let w = tri * hl_side(g_pn[k].xyz, p, n);
      if (w <= 0.) { continue; }
      acc += w * hl_sh(k, n); ws += w;
    }
    if (ws <= 0.) { continue; }
    let a = rest * min(ws / .15, 1.);
    E += a * acc / ws; rest -= a;
    if (rest <= 0.) { break; }
  }
  return select(vec3f(0.), E / (1. - rest), rest < 1.);
}
// Direct irradiance at x (normal n, Lambertian) from the sun and sphere lights: one next-event sample each.
fn hl_direct(x: vec3f, n: vec3f) -> vec3f {
  var E = vec3f(0.);
  let sun_col = frame.sun_col.xyz;
  if (dot(sun_col, sun_col) > 0.) {
    let l = normalize(frame.sun_dir.xyz); let c = dot(n, l);
    if (c > 0. && rf_sun_vis(x, l)) { E += sun_col * c; }
  }
  for (var i = 0; i < 8; i++) {
    if (u32(i) >= frame.num_lights) { break; }
    let c = frame.light_pos_r[i].xyz; let R = frame.light_pos_r[i].w;
    var w = c - x; let D = length(w); if (D <= R * 1.001) { continue; }
    w /= D;
    let s2 = R * R / (D * D); let om = s2 / (1. + sqrt(max(0., 1. - s2)));
    let cos_t = 1. - rf_rnd() * om; let sin_t = sqrt(max(0., 1. - cos_t * cos_t)); let ph = 2. * RF_PI * rf_rnd();
    var tt: vec3f; var bb: vec3f; rf_onb(w, &tt, &bb);
    let l = normalize(tt * sin_t * cos(ph) + bb * sin_t * sin(ph) + w * cos_t);
    let nl = dot(n, l); if (nl <= 0.) { continue; }
    let tc = D * dot(w, l); let h2 = D * D - tc * tc; let tl = tc - sqrt(max(R * R - h2, 0.));
    if (!rf_light_vis(x, l, tl, c, R)) { continue; }
    E += frame.light_col[i].xyz * nl * 2. * RF_PI * om;
  }
  return E;
}
// level lv's lookup probe of largest weight at p (normal n), or -1
fn hl_top(lv: i32, p: vec3f, n: vec3f) -> i32 {
  let s0 = lvx.c[lv].x;
  let g = (p - lvx.d[lv].xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var best = -1; var wb = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = hl_cell(lv, b + o); if (k < 0) { continue; }
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, g_pn[lvl.num.y + k].xyz), 0.);
    let w = tri * nd * nd * smoothstep(-.75 * s0, -.25 * s0, dot(g_pn[k].xyz - p, n));
    if (w > wb) { wb = w; best = k; }
  }
  return best;
}
fn hl_irr_lv(lv: i32, p: vec3f, n: vec3f) -> vec3f {
  let s0 = lvx.c[lv].x;
  let g = (p - lvx.d[lv].xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; var wr = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = hl_cell(lv, b + o); if (k < 0) { continue; }
    let pp = g_pn[k].xyz; let pn = g_pn[lvl.num.y + k].xyz;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, pn), 0.);
    let fr = tri * smoothstep(-.75 * s0, -.25 * s0, dot(pp - p, n));
    var w = fr * nd * nd; let u = fr - w;
    wr += w + u; w += 1e-4 * fr;
    acc += w * hl_pd(k, 0).rgb; ws += w + u;
    if (u > 0.) { acc += u * hl_sh(k, n); }
  }
  var E = select(vec3f(0.), acc / ws, ws > 0.);
  if (wr < .1) { E = mix(hl_fallback(p, n, lv), E, wr / .1); }
  return E;
}
// lookup.wgsl's lod_level
fn hl_lod(p: vec3f) -> f32 {
  if (frame.lod2.x == 0.) { return 0.; }
  let d = length(p - frame.lod.xyz); var Ri = frame.lod.w; let band = frame.lod2.y;
  for (var i = 0; i < lvx.st.x - 1; i++) {
    if (d < Ri) { return f32(i) + smoothstep(Ri * (1. - band), Ri, d); }
    Ri *= 2.;
  }
  return f32(lvx.st.x - 1);
}
// The lookup at a hit: level lv, or (lv < 0) the one hit_radiance reads (level 0 under lodHit c0, else irr_at's
// camera-distance LOD blend).
fn hl_irr_hit(lv: i32, p: vec3f, n: vec3f) -> vec3f {
  if (lv >= 0) { return hl_irr_lv(lv, p, n); }
  if (frame.lod2.z != 0.) { return hl_irr_lv(0, p, n); }
  let lo = hl_lod(p); let la = i32(lo); let fb = lo - f32(la);
  var E = hl_irr_lv(la, p, n);
  if (fb > .001) { E = mix(E, hl_irr_lv(min(la + 1, lvx.st.x - 1), p, n), fb); }
  return E;
}

// Class filter of the primary-point slot (0 = all points): 1 fallback-dominated (wr < .1), 2 not; 3 contributing
// weight mostly from probes behind the point's plane, 4 mostly in front; 5 nearest contributing probe within .5 s0,
// 6 farther; 7 normal up, 8 down, 9 sideways
const HL_CLASS: i32 = 0;
// Level of the primary-point lookup and of HL_HIT's probes; HL_PROBE: the lookup's largest-weight probe instead
const HL_LEVEL: i32 = 0;
const HL_PROBE: bool = false;
// per-level radiance rows: probes at the view's primary surface points (else random probes of the level)
const HL_VIEW: bool = false;
// primary-point slot modes (see the header)
const HL_HIT: bool = false;
const HL_FIX: bool = false;
// lookup level read at hits by HL_HIT, HL_FIX and HL_DIR: -1 the one hit_radiance reads
const HL_HITLV: i32 = -1;
// HL_ONLY: trace only the primary-point slot (the per-level radiance rows hold 0), for a short run
const HL_ONLY: bool = false;
// per-level rows against RC's own transport (see the header); HL_BAND: 0 every texel, 1 centre ray first hits inside
// the level's own interval, 2 beyond it (merged from above)
const HL_DIR: bool = false;
const HL_BAND: i32 = 0;
const HL_FOOT: bool = false;
// hit distance th past the interval start (th < 0: escape), against the interval length len
fn hl_band(th: f32, len: f32) -> bool {
  if (HL_BAND == 1) { return th >= 0. && th < len; }
  if (HL_BAND == 2) { return th < 0. || th >= len; }
  return true;
}
fn hl_class(p: vec3f, n: vec3f) -> bool {
  if (HL_CLASS == 0) { return true; }
  let s0 = lvx.c[0].x;
  let g = (p - lvx.d[0].xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var wr = 0.; var wb = 0.; var dmin = 1e9;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = hl_cell(0, b + o); if (k < 0) { continue; }
    let pp = g_pn[k].xyz; let pn = g_pn[lvl.num.y + k].xyz;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, pn), 0.);
    let w = tri * nd * nd * smoothstep(-.75 * s0, -.25 * s0, dot(pp - p, n));
    wr += w; if (dot(pp - p, n) < 0.) { wb += w; }
    if (w > .02) { dmin = min(dmin, length(pp - p)); }
  }
  switch HL_CLASS {
    case 1: { return wr < .1; }
    case 2: { return wr >= .1; }
    case 3: { return wr >= .1 && wb > .5 * wr; }
    case 4: { return wr >= .1 && wb <= .5 * wr; }
    case 5: { return wr >= .1 && dmin < .5 * s0; }
    case 6: { return wr >= .1 && dmin >= .5 * s0; }
    case 7: { return n.y > .7; }
    case 8: { return n.y < -.7; }
    case 9: { return abs(n.y) <= .7; }
    default: { return true; }
  }
}
