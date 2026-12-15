// The skin volume (clipmap.rs SkinVol): at each voxel centre, the distance to the nearest skin segment (skin_segment),
// read by fields.wgsl sdf_skin. Written when the segments move.
@group(0) @binding(7) var sdf_samp: sampler;
@group(1) @binding(0) var skin_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = su.skin_o.w;
  if (v <= 0. || any(vec3f(id) >= su.skin_n.xyz)) { return; }
  let p = su.skin_o.xyz + (vec3f(id) + .5) * v;
  var r = vec2f(1e4, 0.);
  for (var i = su.mv_n.y; i < su.mv_n.x; i++) { skin_segment(i, p, &r); }
  textureStore(skin_out, id, vec4f(r.x, 0., 0., 0.));
}
