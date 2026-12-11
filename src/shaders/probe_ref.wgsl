// Probe-ray reference (PROBE_REF=1, tools/probe_ref.py): the reference tracer along the cascades' own rays, against
// their merged radiance. Appended to the reference tracer (reference.rs) in place of its camera entry point.
// The image's top half is the reference, the bottom half the merged radiance (g_rad) of the same probe texels, both a
// running mean over passes. Slot t (pixel index within a half) samples level t % (levels + 1), at a fixed
// pseudo-random texel of that level; slot level `levels` is the irradiance of a level-0 probe (cosine-sampled paths
// from the probe, × π, against its integrated irradiance, probe data slot 0). A level-i texel holds the radiance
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
    let g = i32(rf_pcg(t / (nl + 1u) + 0x51ed27u) % u32(lvl.a[0].w));
    let P = g_pn[lvl.a[0].z + g].xyz; let n = g_pn[lvl.num.y + lvl.a[0].z + g].xyz;
    var E = vec3f(0.);
    if (is_ref) {
      rf_s = rf_pcg(t + rf_pcg(ru.seed)); rf_cone = 0.;
      let u1 = rf_rnd(); let u2 = rf_rnd(); let ph = 2. * RF_PI * u1; let st = sqrt(u2);
      var tt: vec3f; var bb: vec3f; rf_onb(n, &tt, &bb);
      let dir = normalize(tt * st * cos(ph) + bb * st * sin(ph) + n * sqrt(max(0., 1. - u2)));
      E = rf_path(P, dir) * RF_PI;
      let lb = bitcast<vec3u>(E) & vec3u(0x7f800000u);
      if (any(lb == vec3u(0x7f800000u))) { E = vec3f(0.); }
    } else {
      E = g_irr[(lvl.a[0].z + g) * 5].rgb;
    }
    let prev = acc[k]; let n0 = prev.a;
    acc[k] = vec4f(select(prev.rgb + (E - prev.rgb) / (n0 + 1.), E, n0 < .5), n0 + 1.);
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
