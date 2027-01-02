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
  var s = trace_start(tmin); return trace_run(ro, rd, tmax, 128, &s);
}
// A march that can pause: trace_run takes at most n steps more and gives trace's result, or TRACE_PAUSED.
struct Trace { t: f32, i: i32 }
const TRACE_PAUSED: f32 = -2.;
fn trace_start(tmin: f32) -> Trace { return Trace(tmin, 0); }
fn trace_run(ro: vec3f, rd: vec3f, tmax: f32, n: i32, s: ptr<function, Trace>) -> f32 {
  var t = (*s).t; let i1 = min((*s).i + n, 128);
  for (var i = (*s).i; i < i1; i++) {
    let d = map(ro + rd * t).x;
    if (d < max(.002, g_cone * t)) { return t; }
    t += d;
    if (t > tmax) { return -1.; }
  }
  if (i1 >= 128) { return t; }   // step budget exhausted (grazing ray): report a hit rather than leak sky
  *s = Trace(t, i1); return TRACE_PAUSED;
}

// Soft-shadow helpers: static distance without its material id, dynamic (d, id), and how
// far the long open-space steps may trust the distance.
fn shadow_static_d(p: vec3f) -> f32 { return scene_static(p).x; }
fn near_static_d(p: vec3f, h: ptr<function, f32>) -> f32 { *h = 0.; return scene_static(p).x; }   // (sdf_clip.wgsl)
// how far along a ray static surfaces may lie (sdf_clip.wgsl): anywhere
fn static_end(o: vec3f, r: vec3f) -> f32 { return 1e9; }
// the shadow march's reads of a point's parts at its level (sdf_clip.wgsl; the exact field has one)
fn march_level(p: vec3f, o: vec3f, r: vec3f, t: f32, on_ray: bool, sp: ptr<function, vec3f>) -> i32 { return 0; }
fn march_static(p: vec3f, L: i32) -> f32 { return scene_static(p).x; }
fn march_skip(L: i32) -> f32 { return 0.; }
fn march_wall(L: i32) -> f32 { return 0.; }
fn march_coarser(L: i32, f: f32) -> i32 { return L; }
fn start_skip(p: vec3f) -> f32 { return 0.; }
fn shadow_slack(p: vec3f) -> f32 { return 0.; }
fn march_dyn(p: vec3f, L: i32) -> vec2f { return scene_dynamic(p); }
fn march_dyn_px(p: vec3f, L: i32) -> vec2f { return scene_dynamic(p); }
fn shadow_dyn_px(p: vec3f) -> vec2f { return scene_dynamic(p); }
fn march_static_id(p: vec3f, L: i32, d: f32) -> f32 { return scene_static(p).y; }
const SH_LIP: f32 = 1.;
fn shadow_dyn(p: vec3f) -> vec2f { return scene_dynamic(p); }
// material id of the static surface (soft_shadow: only asked when the dynamic part is provably farther)
fn shadow_static_id(p: vec3f) -> f32 { return scene_static(p).y; }
fn shadow_static_id_d(p: vec3f, d: f32) -> f32 { return scene_static(p).y; }   // d: the static distance at p

// The field at a point: its static and dynamic (distance, material id)
struct FieldAt { s: vec2f, d: vec2f }
fn field_at(p: vec3f) -> FieldAt { return FieldAt(scene_static(p), scene_dynamic(p)); }
fn on_skin(p: vec3f, id: f32) -> bool { return false; }
fn glow_share(id: f32, n: vec3f) -> f32 { return 1.; }
fn glow_faces(id: f32, rd: vec3f) -> bool { return true; }
fn glow_listed(id: f32) -> bool { return false; }
// material id at a ray hit (the surface the ray meets), f the field there: the exact field's id near surfaces is that already
fn hit_id(p: vec3f, rd: vec3f, f: FieldAt) -> f32 { return op_u(f.s, f.d).y; }
// Near-trace hits: the static part of map() (d, id), and the normal given the static and dynamic distances at p.
// When the dynamic SDF (1-Lipschitz) clears the stencil, min(static, dynamic) = static at every tap: static-only taps
// give exactly calc_n's normal without evaluating scene_dynamic six times.
fn map_static(p: vec3f) -> vec2f { return scene_static(p); }
fn hit_normal(p: vec3f, ds: f32, dd: f32) -> vec3f {
  let e = vec2f(.002, 0.);
  if (dd <= ds + 2.5 * e.x) { return calc_n(p); }
  return grad_dir(vec3f(scene_static(p + e.xyy).x - scene_static(p - e.xyy).x, scene_static(p + e.yxy).x - scene_static(p - e.yxy).x, scene_static(p + e.yyx).x - scene_static(p - e.yyx).x));
}
// (no skinned meshes)
fn body_holds(p: vec3f) -> bool { return false; }
