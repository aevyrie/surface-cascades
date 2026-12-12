// Probe-ray reference (PROBE_REF=1, tools/probe_ref.py): the reference tracer along the cascades' own rays, against
// their merged radiance. Appended to the reference tracer (reference.rs) in place of its camera entry point.
// The image's top half is the reference, the bottom half the merged radiance (g_rad) of the same probe texels, both a
// running mean over passes. Slot t (pixel index within a half) samples level t % (levels + 1), at a fixed
// pseudo-random texel of that level; slot level `levels` is the irradiance lookup at a primary surface point (the hit
// of a fixed random camera ray per slot): the level-0 lookup shade_hit uses (hl_irr_lv, a copy of irr_lv) against
// π × cosine-sampled paths from the point, both 0 where the point is a direct light or outside class HL_CLASS, and
// the reference 0 where its first vertex is a direct light (the probes don't carry them). A level-i texel holds the radiance
// arriving at its probe along d from beyond start_i, used where the finer interval [.., start_i) is free, so the
// reference traces from P + d·start_i and slots whose [0, start_i) segment is blocked hold 0 in both halves.
@compute @workgroup_size(8, 8)
fn probe_main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ru.res.x || gid.y >= ru.rows) { return; }
  let y = ru.row0 + gid.y;
  let half = ru.res.y / 2u;
  if (y >= 2u * half) { return; }
  let is_ref = y < half;
  let t = (y % half) * ru.res.x + gid.x;
  let nl = u32(lvl.num.x);
  let k = y * ru.res.x + gid.x;
  if (t % (nl + 1u) == nl) {
    // primary surface point q of a fixed random camera ray per slot
    rf_s = rf_pcg(t * 7u + 0x1234u);
    let P = frame.eye.xyz;
    let cuv = vec2f(rf_rnd(), rf_rnd()) * 2. - 1.; let ar = frame.res.x / frame.res.y;
    let d0 = normalize(frame.rt.xyz * cuv.x * frame.tan_h * ar + frame.up.xyz * cuv.y * frame.tan_h + frame.fw.xyz);
    let h0 = rf_trace(P, d0, ru.t_max, 0.);
    var E = vec3f(0.);
    if (h0.t >= 0. && !is_direct_light(h0.id)) {
      var n = h0.n; if (dot(n, d0) > 0.) { n = -n; }
      let q = P + d0 * h0.t;
      if (!hl_class(q + n * .01, n)) { E = vec3f(0.); }
      else if (is_ref) {
        rf_s = rf_pcg(t + rf_pcg(ru.seed));
        let u1 = rf_rnd(); let u2 = rf_rnd(); let ph = 2. * RF_PI * u1; let st = sqrt(u2);
        var tt: vec3f; var bb: vec3f; rf_onb(n, &tt, &bb);
        let dir = normalize(tt * st * cos(ph) + bb * st * sin(ph) + n * sqrt(max(0., 1. - u2)));
        let qo = q + n * h0.eps;
        let h1 = rf_trace(qo, dir, ru.t_max, 0.);
        if (!(h1.t >= 0. && is_direct_light(h1.id))) { E = rf_path(qo, dir) * RF_PI; }
        let lb = bitcast<vec3u>(E) & vec3u(0x7f800000u);
        if (any(lb == vec3u(0x7f800000u))) { E = vec3f(0.); }
      } else {
        E = hl_irr_lv(0, q + n * .01, n);
      }
    }
    let prev = acc[k]; let c0 = prev.a;
    acc[k] = vec4f(select(prev.rgb + (E - prev.rgb) / (c0 + 1.), E, c0 < .5), c0 + 1.);
    return;
  }
  let lv = i32(t % (nl + 1u));
  let A = lvl.a[lv]; let C = lvl.c[lv];
  let r = u32(A.x); let rr = r * r; let ntex = u32(A.w) * rr;
  if (ntex == 0u) { acc[k] = vec4f(0.); return; }
  let i = rf_pcg(t / (nl + 1u) + 0x9e3779b9u) % ntex;
  let pk = i / rr; let j = i % rr;
  let d = oct_dec((vec2f(f32(j % r), f32(j / r)) + .5) / f32(r) * 2. - 1.);
  let P = g_pn[A.z + i32(pk)].xyz;
  let start = C.y;
  rf_cone = 0.;
  var L = vec3f(0.);
  if (start <= 0. || rf_trace(P, d, start, 0.).t < 0.) {
    if (is_ref) {
      rf_s = rf_pcg(t + rf_pcg(ru.seed));
      L = rf_path(P + d * start, d);
      let lb = bitcast<vec3u>(L) & vec3u(0x7f800000u);
      if (any(lb == vec3u(0x7f800000u))) { L = vec3f(0.); }
    } else {
      L = rad_unpack(g_rad[u32(A.y) + i]).rgb;
    }
  }
  let prev = acc[k]; let n = prev.a;
  acc[k] = vec4f(select(prev.rgb + (L - prev.rgb) / (n + 1.), L, n < .5), n + 1.);
}

// Copies of lookup.wgsl's cell_probe / probe_data / sh_irr / irr_fallback / irr_lv over this pass's bindings.
fn hl_cell(lv: i32, c: vec3i) -> i32 {
  let B = lvl.b[lv];
  if (any(c < vec3i(0)) || any(c >= B.xyz)) { return -1; }
  return bitcast<i32>(g_need[lvl.num.w + B.w + c.x + B.x * (c.y + B.y * c.z)]);
}
fn hl_pd(g: i32, i: i32) -> vec4f { return g_irr[g * 5 + i]; }
fn hl_sh(g: i32, n: vec3f) -> vec3f { return .25 * (hl_pd(g, 1).rgb + hl_pd(g, 2).rgb * n.x + hl_pd(g, 3).rgb * n.y + hl_pd(g, 4).rgb * n.z); }
fn hl_fallback(p: vec3f, n: vec3f, lv0: i32) -> vec3f {
  var best = vec3f(0.);
  for (var lv = lv0; lv < lvl.num.x; lv++) {
    let s = lvl.c[lv].x;
    let g = (p - frame.grid_min.xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
    var acc = vec3f(0.); var ws = 0.;
    for (var j = 0; j < 8; j++) {
      let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
      let k = hl_cell(lv, b + o); if (k < 0) { continue; }
      let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
      let fr = smoothstep(-s, 0., dot(g_pn[k].xyz - p, n));
      let w = tri * (.05 + fr);
      acc += w * hl_sh(k, n); ws += w;
    }
    if (ws > 0.) { best = acc / ws; }
    if (ws > .15) { return best; }
  }
  return best;
}
fn hl_irr_lv(lv: i32, p: vec3f, n: vec3f) -> vec3f {
  let s0 = lvl.c[lv].x;
  let g = (p - frame.grid_min.xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; var wr = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = hl_cell(lv, b + o); if (k < 0) { continue; }
    let pp = g_pn[k].xyz; let pn = g_pn[lvl.num.y + k].xyz;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, pn), 0.);
    var w = tri * nd * nd * smoothstep(-.75 * s0, -.25 * s0, dot(pp - p, n));
    wr += w; w += 1e-4 * tri;
    acc += w * hl_pd(k, 0).rgb; ws += w;
  }
  var E = select(vec3f(0.), acc / ws, ws > 0.);
  if (wr < .1) { E = mix(hl_fallback(p, n, lv), E, wr / .1); }
  return E;
}

// Class filter of the primary-point slot (0 = all points): 1 fallback-dominated (wr < .1), 2 not; 3 contributing
// weight mostly from probes behind the point's plane, 4 mostly in front; 5 nearest contributing probe within .5 s0,
// 6 farther; 7 normal up, 8 down, 9 sideways
const HL_CLASS: i32 = 0;
fn hl_class(p: vec3f, n: vec3f) -> bool {
  if (HL_CLASS == 0) { return true; }
  let s0 = lvl.c[0].x;
  let g = (p - frame.grid_min.xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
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
