// Hybrid provider (--sdf hybrid, analytic scenes): the baked field far from surfaces, exact scene_static within
// two voxels of them. Otherwise as sdf_baked.wgsl (baked static field).
// map() = baked static ∪ analytic scene_dynamic; the exact scene_static is only used by the viewer's primary rays.
// Mesh scene WGSL: `fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }` and call mesh_material(id)
// for static ids (0 .. n-1); dynamic objects use ids >= 1000.
fn sdf_vol_d(p: vec3f) -> f32 {
  let h = frame.sdf_min.w; let mn = frame.sdf_min.xyz; let ext = frame.sdf_ext.xyz;
  let q = clamp(p, mn + .5 * h, mn + ext - .5 * h);
  let d = textureSampleLevel(sdf_vol, sdf_samp, (q - mn) / ext, 0.).r;
  let o = length(p - q);
  if (o <= 0.) { return d; }
  return select(max(o, d - o), d - o, d < 0.);   // solid at the volume edge stays solid outside it
}
// Material id: of the 8 voxels around p, the one closest to a surface (smallest |d|).
fn sdf_baked(p: vec3f) -> vec2f {
  let d = sdf_vol_d(p);
  if (d > frame.sdf_min.w * 2.) { return vec2f(d, 0.); }   // far from surfaces the id is irrelevant
  let dims = vec3i(textureDimensions(sdf_vol));
  let g = (p - frame.sdf_min.xyz) / frame.sdf_min.w - .5;
  let b = vec3i(floor(g));
  var best = 1e9; var id = 0u;
  for (var j = 0; j < 8; j++) {
    let c = clamp(b + vec3i(j & 1, (j >> 1) & 1, j >> 2), vec3i(0), dims - 1);
    let dv = abs(textureLoad(sdf_vol, c, 0).r);
    if (dv < best) { best = dv; id = textureLoad(sdf_mat, c, 0).r & 0x7fffffffu; }   // bit 31: sdf_baked.wgsl LIGHT_CELLS
  }
  return vec2f(d, f32(id));
}
fn mesh_material(id: f32) -> Material {
  let m = mesh_mat(u32(id + .5));
  return Material(m.alb_rough.rgb, m.em_metal.rgb, m.alb_rough.a, m.em_metal.a);
}

// map/calc_n/trace for baked scenes (replaces sdf_analytic.wgsl).
fn sdf_static_d(p: vec3f) -> f32 {
  var d = sdf_vol_d(p);
  if (d < 2. * frame.sdf_min.w) { d = scene_static(p).x; }
  return d;
}
fn map(p: vec3f) -> vec2f { return op_u(scene_static(p), scene_dynamic(p)); }
fn map_d(p: vec3f) -> f32 { return min(sdf_static_d(p), scene_dynamic(p).x); }
// exact near surfaces
fn calc_n(p: vec3f) -> vec3f {
  let e = vec2f(.002, 0.);
  return grad_dir(vec3f(map_d(p + e.xyy) - map_d(p - e.xyy), map_d(p + e.yxy) - map_d(p - e.yxy), map_d(p + e.yyx) - map_d(p - e.yyx)));
}
// Grazing rays: near-surface steps are floored at 1/8 voxel and the budget is generous; running out is a hit.
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
  var t = tmin; let hmin = .125 * frame.sdf_min.w;
  // scene_dynamic is re-evaluated only when its 1-Lipschitz lower bound (value at t_e minus the
  // distance marched since) drops to the static distance; above it min(static, dynamic) = static exactly.
  // VSKIP 8192 (traceeager) evaluates scene_dynamic at every step instead.
  var dyn = -1e9; var t_e = tmin;
  for (var i = 0; i < 192; i++) {
    var d: f32;
    if ((VSKIP & 8192u) != 0u) { d = map_d(ro + rd * t); } else {
      let q = ro + rd * t; d = sdf_static_d(q);
      if (dyn - (t - t_e) <= d) { dyn = scene_dynamic(q).x; t_e = t; d = min(d, dyn); }
    }
    if (d < max(.002, g_cone * t)) { return t; }
    t += max(d, min(hmin, d * 4.)); if (t > tmax) { return -1.; }
  }
  return t;
}

// Soft-shadow helpers: static distance without its material id, dynamic (d, id), and how
// far the long open-space steps may trust the distance.
fn shadow_static_d(p: vec3f) -> f32 { return sdf_static_d(p); }
const SH_LIP: f32 = 1.;
fn shadow_dyn(p: vec3f) -> vec2f { return scene_dynamic(p); }
// material id of the static surface (soft_shadow: only asked when the dynamic part is provably farther)
fn shadow_static_id(p: vec3f) -> f32 { return scene_static(p).y; }

// material id at a ray hit (sdf_baked.wgsl: the surface the ray meets); the exact field's id near surfaces is that already
fn hit_id(p: vec3f, rd: vec3f) -> f32 { return map(p).y; }
// Near-trace hits: the static part of map() (d, id), and the normal given the static and dynamic distances at p.
// When the dynamic SDF (1-Lipschitz) clears the stencil, min(static, dynamic) = static at every tap: static-only taps
// give exactly calc_n's normal without evaluating scene_dynamic six times.
fn map_static(p: vec3f) -> vec2f { return scene_static(p); }
fn hit_normal(p: vec3f, ds: f32, dd: f32) -> vec3f {
  let e = vec2f(.002, 0.);
  if (dd <= ds + 2.5 * e.x) { return calc_n(p); }
  return grad_dir(vec3f(sdf_static_d(p + e.xyy) - sdf_static_d(p - e.xyy), sdf_static_d(p + e.yxy) - sdf_static_d(p - e.yxy), sdf_static_d(p + e.yyx) - sdf_static_d(p - e.yyx)));
}
