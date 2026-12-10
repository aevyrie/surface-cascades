// One-time bake of scene_static's material id per voxel (analytic scenes in baked mode; the distance comes from
// the CPU volume). Port of FS_BAKE in proto/sdf.js (which bakes both channels on the GPU).
struct BakeParams { min_h: vec4f, dims: vec4u }
@group(1) @binding(0) var<uniform> bp: BakeParams;
@group(1) @binding(1) var bake_out: texture_storage_3d<r32uint, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= bp.dims.xyz)) { return; }
  let p = bp.min_h.xyz + (vec3f(gid) + .5) * bp.min_h.w;
  let id = scene_static(p).y;
  textureStore(bake_out, gid, vec4u(u32(max(round(id), 0.)), 0u, 0u, 0u));
}
