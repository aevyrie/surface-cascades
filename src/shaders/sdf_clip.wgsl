// Clipmap SDF provider (port of the clipmap path of proto/sdf.js + CLIP_GLSL in proto/mesh/clipmap.js).
// Levels L: 128³ voxels of h_L = h0·2^L around the camera, toroidal, all in one RG16F 3D texture (group 0,
// binding 5): level L occupies layers [L·129, L·129+128], layer 128 duplicates slot 0 so z wraps with hardware
// trilinear (x/y wrap with the sampler's repeat mode). r = distance (clamped to CAP·h_L), g = material id.
// Lookups take the finest level whose window contains p; saturated values fall back to coarser levels.
const CLIP_N: f32 = 128.;
fn clip_sample(L: i32, p: vec3f, h: f32) -> f32 {
  let s = p / h - .5; let tz = s.z - CLIP_N * floor(s.z / CLIP_N);
  let nz = 129. * su.clip.x;
  return textureSampleLevel(sdf_vol, sdf_samp, vec3f((s.xy + .5) / CLIP_N, (f32(L) * 129. + tz + .5) / nz), 0.).r;
}
// distance (lower bound), finest level containing p (-1: outside all) and its voxel size
fn clip_dh(p: vec3f, h: ptr<function, f32>, lv: ptr<function, i32>) -> f32 {
  var d = -1e9; *lv = -1; *h = su.clip_lv[0].x;
  let nl = i32(su.clip.x); let cap = su.clip.y;
  for (var L = 0; L < 8; L++) {
    if (L >= nl) { break; }
    let c = su.clip_lv[L]; let g = p / c.x - c.yzw;
    if (any(g < vec3f(1.)) || any(g > vec3f(CLIP_N - 1.))) { continue; }
    let dl = clip_sample(L, p, c.x);
    if (*lv < 0) { *lv = L; *h = c.x; }
    d = max(d, dl);
    if (dl < .9 * cap * c.x) { break; }
  }
  if (*lv < 0) {
    let c = su.clip_lv[nl - 1]; let lo = c.yzw * c.x; let hi = lo + CLIP_N * c.x; *h = c.x;
    return length(p - clamp(p, lo, hi)) + cap * c.x;
  }
  return d;
}
// material id: of the 8 voxels around p (level lv), the one closest to a surface
fn clip_id(p: vec3f, lv: i32) -> f32 {
  if (lv < 0) { return 0.; }
  let c = su.clip_lv[lv]; let b = vec3i(floor(p / c.x - .5));
  var best = 1e9; var id = 0.;
  for (var j = 0; j < 8; j++) {
    let s = (b + vec3i(j & 1, (j >> 1) & 1, j >> 2)) & vec3i(127);
    let r = textureLoad(sdf_vol, vec3i(s.xy, lv * 129 + s.z), 0).rg;
    if (abs(r.x) < best) { best = abs(r.x); id = r.y; }
  }
  return id;
}
fn sdf_baked(p: vec3f) -> vec2f { var h: f32; var lv: i32; let d = clip_dh(p, &h, &lv); return vec2f(d, clip_id(p, lv)); }
fn mesh_material(id: f32) -> Material {
  let m = mesh_mat(u32(id + .5));
  return Material(m.alb_rough.rgb, m.em_metal.rgb, m.alb_rough.a, m.em_metal.a);
}
fn map(p: vec3f) -> vec2f { sdf_in_map = true; let r = op_u(sdf_baked(p), scene_dynamic(p)); sdf_in_map = false; return r; }
fn map_dh(p: vec3f, h: ptr<function, f32>) -> f32 {
  var lv: i32; sdf_in_map = true; let d = min(clip_dh(p, h, &lv), scene_dynamic(p).x); sdf_in_map = false; return d;
}
fn map_d(p: vec3f) -> f32 { var h: f32; return map_dh(p, &h); }
fn calc_n(p: vec3f) -> vec3f {
  var h: f32; _ = map_dh(p, &h); let e = vec2f(max(.002, .35 * h), 0.);
  return normalize(vec3f(map_d(p + e.xyy) - map_d(p - e.xyy), map_d(p + e.yxy) - map_d(p - e.yxy), map_d(p + e.yyx) - map_d(p - e.yyx)));
}
// as the baked trace, with the near-surface step floor at 1/8 of the local clip level's voxel
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
  var t = tmin;
  for (var i = 0; i < 192; i++) {
    var h: f32; let d = map_dh(ro + rd * t, &h);
    if (d < max(.002, g_cone * t)) { return t; }
    t += max(d, min(.125 * h, d * 4.)); if (t > tmax) { return -1.; }
  }
  return t;
}

// softShadow helpers (proto shadowMapGlsl): static distance without its material id, dynamic (d, id), and how
// far the long open-space steps may trust the distance.
fn shadow_static_d(p: vec3f) -> f32 { var h: f32; var lv: i32; return clip_dh(p, &h, &lv); }
const SH_LIP: f32 = .5;   // level seams are not 1-Lipschitz
fn shadow_dyn(p: vec3f) -> vec2f { sdf_in_map = true; let r = scene_dynamic(p); sdf_in_map = false; return r; }
// material id of the static surface (soft_shadow: only asked when the dynamic part is provably farther)
fn shadow_static_id(p: vec3f) -> f32 { return sdf_baked(p).y; }

// Near-trace hits: the static part of map() (d, id), and the normal given the static and dynamic distances at p.
// When the dynamic SDF (1-Lipschitz) clears the stencil, min(static, dynamic) = static at every tap: static-only taps
// give exactly calc_n's normal without evaluating scene_dynamic six times.
fn map_static(p: vec3f) -> vec2f { sdf_in_map = true; let r = sdf_baked(p); sdf_in_map = false; return r; }
fn hit_normal(p: vec3f, ds: f32, dd: f32) -> vec3f { return calc_n(p); }   // per-level stencil: no shortcut
