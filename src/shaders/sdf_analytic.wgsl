// SDF provider of the analytic scenes: map/calc_n/trace over the exact scene_static ∪ scene_dynamic.
fn map(p: vec3f) -> vec2f { return op_u(scene_static(p), scene_dynamic(p)); }
fn map_d(p: vec3f) -> f32 { return map(p).x; }
// the exact field has no slabs (sdf_clip.wgsl)
fn shell_lift(p: vec3f, n: vec3f, b: f32) -> f32 { return 0.; }
fn calc_n(p: vec3f) -> vec3f {
  let e = vec2f(.002, 0.);
  return grad_dir(vec3f(map(p + e.xyy).x - map(p - e.xyy).x, map(p + e.yxy).x - map(p - e.yxy).x, map(p + e.yyx).x - map(p - e.yyx).x));
}
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
  var t = tmin;
  for (var i = 0; i < 128; i++) {
    let d = map(ro + rd * t).x;
    if (d < max(.002, g_cone * t)) { return t; }
    t += d;
    if (t > tmax) { return -1.; }
  }
  return t;   // step budget exhausted (grazing ray): report a hit rather than leak sky
}

// Soft-shadow helpers: static distance without its material id, dynamic (d, id), and how
// far the long open-space steps may trust the distance.
fn shadow_static_d(p: vec3f) -> f32 { return scene_static(p).x; }
// the same at the point p = o + r t of a march (sdf_clip.wgsl keeps its level in sp)
fn shadow_static_d_ray(p: vec3f, o: vec3f, r: vec3f, t: f32, sp: ptr<function, vec3f>) -> f32 { return scene_static(p).x; }
const SH_LIP: f32 = 1.;
fn shadow_dyn(p: vec3f) -> vec2f { return scene_dynamic(p); }
// material id of the static surface (soft_shadow: only asked when the dynamic part is provably farther)
fn shadow_static_id(p: vec3f) -> f32 { return scene_static(p).y; }
fn shadow_static_id_d(p: vec3f, d: f32) -> f32 { return scene_static(p).y; }   // d: the static distance at p

// material id at a ray hit (the surface the ray meets): the exact field's id near surfaces is that already
fn hit_id(p: vec3f, rd: vec3f) -> f32 { return map(p).y; }
// Near-trace hits: the static part of map() (d, id), and the normal given the static and dynamic distances at p.
// When the dynamic SDF (1-Lipschitz) clears the stencil, min(static, dynamic) = static at every tap: static-only taps
// give exactly calc_n's normal without evaluating scene_dynamic six times.
fn map_static(p: vec3f) -> vec2f { return scene_static(p); }
fn hit_normal(p: vec3f, ds: f32, dd: f32) -> vec3f {
  let e = vec2f(.002, 0.);
  if (dd <= ds + 2.5 * e.x) { return calc_n(p); }
  return grad_dir(vec3f(scene_static(p + e.xyy).x - scene_static(p - e.xyy).x, scene_static(p + e.yxy).x - scene_static(p - e.yxy).x, scene_static(p + e.yyx).x - scene_static(p - e.yyx).x));
}
