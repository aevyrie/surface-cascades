// Viewer-side mover lookups (LOOKUP in proto/movers.js); replaces the stub in lookup.wgsl for the viewer only.
fn mv_cell(m: i32, c: vec3i) -> i32 {
  let D = mu.dims[m];
  if (any(c < vec3i(0)) || any(c >= D.xyz)) { return -1; }
  return g_index[lvl.num.z + D.w + c.x + D.x * (c.y + D.y * c.z)];
}
fn mv_dat(k: i32, i: i32) -> vec4f { return mv_data[k * 5 + i]; }
// Irradiance at local point pl / normal nl from mover m's probes. sh=false: like irr_lv (cosine irradiance about
// the probe normal, normal-similarity² × trilinear × plane test); sh=true: L1 SH at nl, trilinear × front-of-point.
fn mv_irr(m: i32, pl: vec3f, nl: vec3f, sh: bool, wr: ptr<function, f32>) -> vec3f {
  let s = mu.grid[m].w;
  let g = (pl - mu.grid[m].xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; *wr = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let k = mv_cell(m, b + o); if (k < 0) { continue; }
    let pp = mv_loc[2 * k].xyz; let pn = mv_loc[2 * k + 1].xyz;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    if (sh) {
      let w = tri * smoothstep(-s, 0., dot(pp - pl, nl));
      *wr += w; ws += w;
      acc += w * max(.25 * mv_dat(k, 1).rgb + .5 * (mv_dat(k, 2).rgb * nl.x + mv_dat(k, 3).rgb * nl.y + mv_dat(k, 4).rgb * nl.z), vec3f(0.));
    } else {
      let nd = max(dot(nl, pn), 0.);
      var w = tri * nd * nd * smoothstep(-.75 * s, -.25 * s, dot(pp - pl, nl));
      *wr += w; w += 1e-4 * tri; acc += w * mv_dat(k, 0).rgb; ws += w;
    }
  }
  return select(vec3f(0.), acc / ws, ws > 0.);
}
// Index of the active mover whose surface p (normal n) is on, else -1: the nearest scene_dynamic surface is within
// max(.1 m, s), has the mover's material id, and its gradient agrees with n. dist = that distance.
fn mover_index(p: vec3f, n: vec3f, dist: ptr<function, f32>) -> i32 {
  *dist = 1e9; if (mu.a.y == 0u) { return -1; }
  let dy = scene_dynamic(p); *dist = dy.x;
  for (var m = 0; m < MAXM; m++) {
    if (m >= i32(mu.a.x)) { break; }
    if (mu.info[m].y == 0 || abs(dy.y - mu.pos[m].w) > .5) { continue; }
    if (dy.x >= max(.1, mu.grid[m].w)) { return -1; }
    let e = vec2f(.002, 0.);
    let g = vec3f(scene_dynamic(p + e.xyy).x - scene_dynamic(p - e.xyy).x, scene_dynamic(p + e.yxy).x - scene_dynamic(p - e.yxy).x,
                  scene_dynamic(p + e.yyx).x - scene_dynamic(p - e.yyx).x);
    return select(-1, m, dot(g, n) > .7 * length(g));
  }
  return -1;
}
fn mover_at(p: vec3f, n: vec3f) -> bool { var d: f32; return mover_index(p, n, &d) >= 0; }
// Points on a mover use its probes; with contact on, static points within range blend in its probes' SH irradiance.
fn mover_irr(p: vec3f, n: vec3f, E: vec3f) -> vec3f {
  if (mu.a.y == 0u) { return E; }
  var dist: f32; var wr: f32;
  let m = mover_index(p, n, &dist);
  if (m >= 0) {
    let Rt = transpose(mu.rot[m]);
    let Em = mv_irr(m, Rt * (p - mu.pos[m].xyz), Rt * n, false, &wr);
    return mix(E, Em, clamp(wr / .1, 0., 1.));
  }
  if (mu.a.z == 0u) { return E; }
  let dy = scene_dynamic(p); let range = mu.b.x;
  if (dy.x >= range) { return E; }
  for (var k = 0; k < MAXM; k++) {
    if (k >= i32(mu.a.x)) { break; }
    if (mu.info[k].y == 0 || abs(dy.y - mu.pos[k].w) > .5) { continue; }
    let Rt = transpose(mu.rot[k]);
    let Em = mv_irr(k, Rt * (p - mu.pos[k].xyz), Rt * n, true, &wr);
    return mix(E, Em, clamp(wr / .1, 0., 1.) * (1. - smoothstep(0., range, dy.x)));
  }
  return E;
}
