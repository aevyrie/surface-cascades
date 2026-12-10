// Clipmap composite (FS_COMPOSITE in proto/mesh/clipmap.js), one dispatch per region of world voxels [a, b) of one
// level: per voxel the min over the static instances listed for its 8³-voxel brick (CPU BVH lists) and the active
// dynamic instances (box-tested), clamped to cap. Writes slot v mod 128 (layer 128 duplicates slot 0).
@group(0) @binding(7) var sdf_samp: sampler;
struct CompLevel { h: f32, cap: f32, layer0: i32, dyn_n: u32, dyn_i: array<vec4i, 4>, dyn_min: array<vec4f, 16>, dyn_max: array<vec4f, 16> }
struct Region { a: vec4i, b: vec4i }
@group(1) @binding(0) var<uniform> cl: CompLevel;
@group(1) @binding(1) var<storage, read> c_tab: array<vec2i>;   // 4096 bricks (16³ toroidal): (list offset, count)
@group(1) @binding(2) var<storage, read> c_list: array<i32>;
@group(1) @binding(3) var clip_out: texture_storage_3d<rg16float, write>;
@group(2) @binding(0) var<uniform> rg: Region;

fn eval_inst(i: i32, p: vec3f, best: ptr<function, f32>, bmc: ptr<function, vec4i>) {
  var q: vec3f; let f = inst_local(i, p, &q); var mc: vec4i; let d = field_d(f, q, &mc);
  if (d < *best) { *best = d; *bmc = mc; }
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let v = rg.a.xyz + vec3i(gid);
  if (any(v >= rg.b.xyz)) { return; }
  let p = (vec3f(v) + .5) * cl.h;
  let s = (v >> vec3u(3u)) & vec3i(15); let e = s.x + 16 * (s.y + 16 * s.z);
  let en = c_tab[e];
  var best = cl.cap; var bmc = vec4i(-2);
  for (var k = 0; k < en.y; k++) { eval_inst(c_list[en.x + k], p, &best, &bmc); }
  for (var k = 0u; k < 16u; k++) {
    if (k >= cl.dyn_n) { break; }
    if (any(p < cl.dyn_min[k].xyz - cl.cap) || any(p > cl.dyn_max[k].xyz + cl.cap)) { continue; }
    eval_inst(cl.dyn_i[k / 4u][k % 4u], p, &best, &bmc);
  }
  var id = -1.;
  if (bmc.x != -2) { id = field_mat(bmc); }
  let sl = v & vec3i(127);
  textureStore(clip_out, vec3i(sl.xy, cl.layer0 + sl.z), vec4f(best, id, 0., 1.));
  if (sl.z == 0) { textureStore(clip_out, vec3i(sl.xy, cl.layer0 + 128), vec4f(best, id, 0., 1.)); }
}
