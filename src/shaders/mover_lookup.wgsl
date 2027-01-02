// Mover probe lookups; replaces the stubs in lookup.wgsl for the passes that read them (view, cascade, near field).
// Irradiance at local point pl / normal nl from mover m's probes of the level it is read at (mv_lv). sh=false: like
// probe_read (cosine irradiance about the probe normal, normal-similarity² × trilinear × plane test); sh=true: L1 SH at nl,
// trilinear × front-of-point. Probes without light (mover_irr.wgsl) are skipped.
fn mv_irr(m: i32, pl: vec3f, nl: vec3f, sh: bool, wr: ptr<function, f32>) -> vec3f {
  let lv = mv_lv(m); let G = mu.grid[m * MAXML + lv]; let s = G.w;
  let g = (pl - G.xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; *wr = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = mv_cell(m, lv, b + o); if (k < 0 || mv_dat(k, 0).w > 0.) { continue; }
    let pp = mv_loc(2 * k).xyz; let pn = mv_loc(2 * k + 1).xyz;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    if (sh) {
      let w = tri * smoothstep(-s, 0., dot(pp - pl, nl));
      *wr += w; ws += w;
      acc += w * sh_eval(mv_dat(k, 1).rgb, mv_dat(k, 2).rgb, mv_dat(k, 3).rgb, mv_dat(k, 4).rgb, nl);
    } else {
      let nd = max(dot(nl, pn), 0.);
      var w = tri * nd * nd * smoothstep(-.75 * s, -.25 * s, dot(pp - pl, nl));
      *wr += w; w += 1e-4 * tri; acc += w * mv_dat(k, 0).rgb; ws += w;
    }
  }
  return select(vec3f(0.), acc / ws, ws > 0.);
}
// the active mover with probes that a point may be on where scene_dynamic is d, by the distance alone (-1: none)
fn mover_within(d: vec2f) -> i32 {
  if (mu.a.y == 0u) { return -1; }
  let m = mover_of(d.y); return select(-1, m, m >= 0 && d.x < max(.1, mu.grid[max(m, 0) * MAXML].w));
}
// Index of the active mover whose surface p (normal n) is on, else -1: the nearest scene_dynamic surface is within
// max(.1 m, s), has the mover's material id, and its gradient agrees with n. dy = scene_dynamic(p). find false: p is
// known to be on none, and only dy is read.
fn mover_index(p: vec3f, n: vec3f, find: bool, dy: ptr<function, vec2f>) -> i32 {
  // the object at p, then its distance's slope: one call site of the field (compilers inline every call)
  var m = -1; var g = vec3f(0.);
  for (var i = -1; i < 6; i++) {
    let ax = select(vec3f(0.), vec3f(.002), vec3i(i >> 1u) == vec3i(0, 1, 2)); let s = select(1., -1., (i & 1) == 1);
    let d = scene_dynamic(p + ax * s);
    if (i < 0) {
      *dy = d; if (!find) { return -1; }
      m = mover_within(d); if (m < 0) { return -1; }
    } else { g += select(vec3f(0.), vec3f(s * d.x), ax > vec3f(0.)); }
  }
  return select(-1, m, dot(g, n) > .7 * length(g));
}
// the mover with probes whose material id is id (-1: none)
fn mover_of(id: f32) -> i32 {
  for (var m = 0; m < MAXM; m++) {
    if (m >= i32(mu.a.x)) { break; }
    if (mu.info[m].y != 0 && abs(id - mu.pos[m].w) <= .5) { return m; }
  }
  return -1;
}
// The mover a ray hit p is on (f: the field there), -1: none that has probes
fn hit_mover(f: FieldAt, p: vec3f) -> i32 { if (mu.a.y == 0u || !on_rigid_mover(f, p)) { return -1; } return mover_of(f.d.y); }
// The movers' irradiance e at p (normal n) and the share w of the light there it makes up; the world's probes make up the
// rest. Points on a mover use its probes; with contact on, static points within range blend in its probes' SH
// irradiance. on: the mover p is on, -1 none, MV_FIND unknown (mover_index); `known`, a constant at every call: never the
// last, and the search for it isn't compiled in.
const MV_FIND: i32 = -2;
struct MoverE { e: vec3f, w: f32 }
fn mover_light(p: vec3f, n: vec3f, on: i32, known: bool) -> MoverE {
  let none = MoverE(vec3f(0.), 0.);
  if (mu.a.y == 0u || (on == -1 && mu.a.z == 0u)) { return none; }
  var m = on; var w = 1.; var sh = false; var wr: f32;
  if (m < 0) {
    var dy: vec2f; if (known) { dy = scene_dynamic(p); } else { m = mover_index(p, n, on == MV_FIND, &dy); }
    if (m < 0) {
      let range = mu.b.x;
      if (mu.a.z == 0u || dy.x >= range) { return none; }
      m = mover_of(dy.y); if (m < 0) { return none; }
      sh = true; w = 1. - smoothstep(0., range, dy.x);
    }
  }
  let Rt = transpose(mu.rot[m]);
  let e = mv_irr(m, Rt * (p - mu.pos[m].xyz), Rt * n, sh, &wr);
  return MoverE(e, clamp(wr / .1, 0., 1.) * w);
}
// Every light's shadow factor at p (normal n) on mover m (hit_mover), packed as g_vis_in, from the factors light_vis.wgsl
// keeps at the mover's probes. As at the world's probes (lookup.wgsl probe_read), the level it is read at first, then
// the coarser ones, each taking the share its weights cover, with its irradiance's weights (mv_irr); and where none of
// their probes faces p's way, the same levels again, each probe with its trilinear weight, among those that see p: in
// front of its surface's plane, and p in front of the probe's, both within a quarter of the mover's base spacing. Only
// factors of the last VIS_PERIOD frames count (the probes move with the object; light_vis.wgsl keeps every one read
// recently that fresh). g_pf_ok false: no such probe sees p (or the mover has no probes). Every probe read is stamped,
// as vis_probe stamps the world's.
fn mover_factors(m: i32, p: vec3f, n: vec3f) -> Words {
  g_pf_ok = false; g_pf_odd = 0u; var f = Words();
  if (m < 0) { return f; }
  let Rt = transpose(mu.rot[m]); let pl = Rt * (p - mu.pos[m].xyz); let nl = Rt * n;
  let F = u32(frame.sun_col.w); let sb = mu.grid[m * MAXML].w;
  var V = array<vec4f, VIS_ACC>(); var rest = 1.;
  var lv = mv_lv(m); var facing = true;
  loop {
    let G = mu.grid[m * MAXML + lv]; let s = G.w;
    let g = (pl - G.xyz) / s - .5; let b = vec3i(floor(g)); let t = g - floor(g);
    var acc = array<vec4f, VIS_ACC>(); var ws = 0.;
    for (var j = 0; j < 8; j++) {
      let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
      let i = mv_cell(m, lv, b + o); if (i < 0 || mv_dat(i, 0).w == MV_BURIED) { continue; }
      let k = lvl.num.y + i;
      if (g_need[vis_at(k, 3)] + VIS_HOLD / 2u < F) { g_need[vis_at(k, 3)] = F; }
      let sf = g_need[vis_at(k, 1)];
      if (sf == 0u || sf + VIS_PERIOD <= F) { continue; }
      let pd = mv_loc(2 * i).xyz - pl; let pn = mv_loc(2 * i + 1).xyz;
      let tw = mix(1. - t, t, vec3f(o)); let nd = max(dot(nl, pn), 0.); let tol = select(sb, s, facing);
      let w = tw.x * tw.y * tw.z * smoothstep(-.75 * tol, -.25 * tol, dot(pd, nl))
        * select(smoothstep(-.75 * sb, -.25 * sb, -dot(pd, pn)), nd * nd, facing);
      if (w <= 0.) { continue; }
      for (var c = 0u; c < S_WORDS; c++) { acc[c] += w * unpack4x8unorm(g_need[vis_at(k, 4 + i32(c))]); }
      vis_lights(k, w, &acc);
      ws += w;
    }
    vis_level_end(acc, vec2f(ws, 0.), 1., &rest, &V);
    lv++;
    if (rest > 0. && lv < i32(mu.c.z)) { continue; }
    if (!facing || rest < 1.) { break; }
    facing = false; lv = mv_lv(m);
  }
  if (rest >= 1.) { return f; }
  g_pf_ok = true; vis_rest(&V, 1. - rest);
  for (var c = 0u; c < S_WORDS; c++) { set_word(&f, c, pack4x8unorm(V[c] / (1. - rest))); }
  return f;
}
