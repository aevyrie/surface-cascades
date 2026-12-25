// Viewer-side mover lookups; replaces the stub in lookup.wgsl for the viewer only.
// Irradiance at local point pl / normal nl from mover m's probes of the level it is read at (mv_lv). sh=false: like
// probe_read (cosine irradiance about the probe normal, normal-similarity² × trilinear × plane test); sh=true: L1 SH at nl,
// trilinear × front-of-point. Buried probes (mover_irr.wgsl) are skipped.
fn mv_irr(m: i32, pl: vec3f, nl: vec3f, sh: bool, wr: ptr<function, f32>) -> vec3f {
  let lv = mv_lv(m); let G = mu.grid[m * MAXML + lv]; let s = G.w;
  let g = (pl - G.xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; *wr = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = mv_cell(m, lv, b + o); if (k < 0 || mv_dat(k, 0).w > .5) { continue; }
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
      m = mover_of(d.y);
      if (mu.a.y == 0u || m < 0 || d.x >= max(.1, mu.grid[m * MAXML].w)) { return -1; }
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
// The mover a ray hit is on (f: the field there), -1: none that has probes
fn hit_mover(f: FieldAt) -> i32 { if (mu.a.y == 0u || !on_rigid_mover(f)) { return -1; } return mover_of(f.d.y); }
// The movers' irradiance e at p (normal n) and the share w of the light there it makes up; the world's probes make up the
// rest. Points on a mover use its probes; with contact on, static points within range blend in its probes' SH
// irradiance. on: the mover p is on, -1 none, MV_FIND unknown (mover_index).
const MV_FIND: i32 = -2;
struct MoverE { e: vec3f, w: f32 }
fn mover_light(p: vec3f, n: vec3f, on: i32) -> MoverE {
  let none = MoverE(vec3f(0.), 0.);
  if (mu.a.y == 0u || (on == -1 && mu.a.z == 0u)) { return none; }
  var m = on; var w = 1.; var sh = false; var wr: f32;
  if (m < 0) {
    var dy: vec2f; m = mover_index(p, n, on == MV_FIND, &dy);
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
