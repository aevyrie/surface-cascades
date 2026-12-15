// Baked static field, for mesh scenes and (default) analytic scenes.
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
    if (dv < best) { best = dv; id = textureLoad(sdf_mat, c, 0).r & 0x7fffffffu; }
  }
  return vec2f(d, f32(id));
}
// Material id at a ray hit p, for a ray along rd: that of the surface the ray meets. sdf_baked's id (the voxel
// nearest a surface) can be the material of a surface facing away from the ray: where two solids are closer than the
// field resolves (an object resting on a surface), the voxels between them hold both, and the ray that met the floor
// under the object would take the object's own material. So the id is the nearest voxel's among those whose own
// surface faces the ray: the field's slope along rd at the voxel, from its neighbours of the same id (the distance to
// one surface, smooth across the gap), is negative.
fn vox_dm(c: vec3i) -> vec2f {
  let k = clamp(c, vec3i(0), vec3i(textureDimensions(sdf_vol)) - 1);
  return vec2f(textureLoad(sdf_vol, k, 0).r, f32(textureLoad(sdf_mat, k, 0).r & 0x7fffffffu));
}
// slope of the distance at voxel v (d, id) along an axis, from its neighbours a (+) and z (-) of the same id
fn same_slope(v: vec2f, a: vec2f, z: vec2f) -> f32 {
  if (a.y == v.y && z.y == v.y) { return .5 * (a.x - z.x); }
  if (a.y == v.y) { return a.x - v.x; }
  if (z.y == v.y) { return v.x - z.x; }
  return 0.;
}
fn hit_id(p: vec3f, rd: vec3f) -> f32 {
  let dy = scene_dynamic(p);
  if (dy.x < sdf_vol_d(p)) { return dy.y; }
  let b = vec3i(floor((p - frame.sdf_min.xyz) / frame.sdf_min.w - .5));
  var best = 1e9; var id = -1.; var bd = 1e9; var idn = 0.;
  for (var j = 0; j < 8; j++) {
    let c = b + vec3i(j & 1, (j >> 1) & 1, j >> 2); let v = vox_dm(c);
    if (abs(v.x) < bd) { bd = abs(v.x); idn = v.y; }
    if (abs(v.x) >= best) { continue; }
    let ex = vec3i(1, 0, 0); let ey = vec3i(0, 1, 0); let ez = vec3i(0, 0, 1);
    let s = rd.x * same_slope(v, vox_dm(c + ex), vox_dm(c - ex)) + rd.y * same_slope(v, vox_dm(c + ey), vox_dm(c - ey))
          + rd.z * same_slope(v, vox_dm(c + ez), vox_dm(c - ez));
    if (s < 0.) { best = abs(v.x); id = v.y; }
  }
  return select(idn, id, id >= 0.);
}
fn mesh_material(id: f32) -> Material {
  let m = mesh_mat(u32(id + .5));
  return Material(m.alb_rough.rgb, m.em_metal.rgb, m.alb_rough.a, m.em_metal.a);
}

// map/calc_n/trace for baked scenes (replaces sdf_analytic.wgsl).
fn map(p: vec3f) -> vec2f { return op_u(sdf_baked(p), scene_dynamic(p)); }
fn map_d(p: vec3f) -> f32 { return min(sdf_vol_d(p), scene_dynamic(p).x); }
// wider stencil smooths the piecewise-trilinear gradient
fn calc_n(p: vec3f) -> vec3f {
  let e = vec2f(max(.002, .35 * frame.sdf_min.w), 0.);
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
      let q = ro + rd * t; d = sdf_vol_d(q);
      if (dyn - (t - t_e) <= d) { dyn = scene_dynamic(q).x; t_e = t; d = min(d, dyn); }
    }
    if (d < max(.002, g_cone * t)) { return t; }
    t += max(d, min(hmin, d * 4.)); if (t > tmax) { return -1.; }
  }
  return t;
}

// Soft-shadow helpers: static distance without its material id, dynamic (d, id), and how
// far the long open-space steps may trust the distance.
fn shadow_static_d(p: vec3f) -> f32 { return sdf_vol_d(p); }
const SH_LIP: f32 = 1.;
fn shadow_dyn(p: vec3f) -> vec2f { return scene_dynamic(p); }
// The box of voxel indices that hold a direct light's id (solver.rs light_voxels; every voxel unless the CPU knows
// them, and id 0 is no light where it is narrower).
const LIGHT_VOX: array<vec3i, 2> = array<vec3i, 2>(vec3i(0), vec3i(1073741824));
// Bit 31 of the material texture flags voxel c where one of c + {0, 1}^3 holds a direct light's id (solver.rs
// light_cells; then id 0 is no light). Readers of the id mask it off.
const LIGHT_CELLS: bool = false;
// material id of the static surface (soft_shadow: only asked when the dynamic part is provably farther). sdf_baked
// takes it from one of the 8 voxels around p: where none of them lies in LIGHT_VOX, or their cell has no LIGHT_CELLS
// flag, it is no light, and id 0 stands for it without reading them.
fn shadow_static_id(p: vec3f) -> f32 {
  let b = vec3i(floor((p - frame.sdf_min.xyz) / frame.sdf_min.w - .5));
  let n = vec3i(textureDimensions(sdf_vol)) - 1;
  if (any(clamp(b + 1, vec3i(0), n) < LIGHT_VOX[0]) || any(clamp(b, vec3i(0), n) > LIGHT_VOX[1])) { return 0.; }
  if (LIGHT_CELLS && (textureLoad(sdf_mat, clamp(b, vec3i(0), n), 0).r & 0x80000000u) == 0u) { return 0.; }
  return sdf_baked(p).y;
}

// Near-trace hits: the static part of map() (d, id), and the normal given the static and dynamic distances at p.
// When the dynamic SDF (1-Lipschitz) clears the stencil, min(static, dynamic) = static at every tap: static-only taps
// give exactly calc_n's normal without evaluating scene_dynamic six times.
fn map_static(p: vec3f) -> vec2f { return sdf_baked(p); }
fn hit_normal(p: vec3f, ds: f32, dd: f32) -> vec3f {
  let e = vec2f(max(.002, .35 * frame.sdf_min.w), 0.);
  if (dd <= ds + 2.5 * e.x) { return calc_n(p); }
  return grad_dir(vec3f(sdf_vol_d(p + e.xyy) - sdf_vol_d(p - e.xyy), sdf_vol_d(p + e.yxy) - sdf_vol_d(p - e.yxy), sdf_vol_d(p + e.yyx) - sdf_vol_d(p - e.yyx)));
}
