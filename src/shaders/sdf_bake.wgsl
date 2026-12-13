// One-time bake of scene_static (analytic scenes in baked mode), one z slab per dispatch: the material id per voxel
// into the material volume, the distance as f16 pairs into a slab buffer (row stride `dims.w` words, padded for the
// buffer-to-texture copy into the R16Float distance volume).
struct BakeParams { min_h: vec4f, dims: vec4u, slab: vec4u }   // slab.x = first z of this slab
@group(1) @binding(0) var<uniform> bp: BakeParams;
@group(1) @binding(1) var bake_out: texture_storage_3d<r32uint, write>;
@group(1) @binding(2) var<storage, read_write> bake_dist: array<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let z = gid.z + bp.slab.x;
  if (gid.x * 2u >= bp.dims.x || gid.y >= bp.dims.y || z >= bp.dims.z) { return; }
  var d = vec2f(0.);
  for (var i = 0u; i < 2u; i++) {
    let c = vec3u(gid.x * 2u + i, gid.y, z);
    if (c.x >= bp.dims.x) { break; }
    let s = scene_static(bp.min_h.xyz + (vec3f(c) + .5) * bp.min_h.w);
    d[i] = s.x;
    textureStore(bake_out, c, vec4u(u32(max(round(s.y), 0.)), 0u, 0u, 0u));
  }
  bake_dist[(gid.z * bp.dims.y + gid.y) * bp.dims.w + gid.x] = pack2x16float(d);
}
