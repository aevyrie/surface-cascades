// Clipmap composite (clipmap.rs): one workgroup per brick job. A job writes its brick's 9³ voxels (the brick and
// its neighbours' first layer) into its pool slot: per voxel the least distance over the instances listed for the
// brick (those that come within the cap of it), clamped to the cap, and the material id at the nearest instance's
// voxel.
@group(0) @binding(7) var sdf_samp: sampler;
struct CompU { lv: array<vec4f, 8>, pool: vec4u }   // per level (voxel h, cap); pool slots along x, y; jobs
struct Job { a: vec4i, b: vec4i }                    // a: world brick, level; b: pool slot, list offset, count
@group(1) @binding(0) var<uniform> cu: CompU;
@group(1) @binding(1) var<storage, read> jobs: array<Job>;
@group(1) @binding(2) var<storage, read> c_list: array<i32>;
@group(1) @binding(3) var pool_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wid.x + 65535u * wid.y;
  if (j >= cu.pool.z) { return; }
  let job = jobs[j];
  let L = cu.lv[job.a.w]; let h = L.x; let cap = L.y;
  let s = u32(job.b.x); let px = cu.pool.x; let py = cu.pool.y;
  let so = vec3i(i32(s % px), i32((s / px) % py), i32(s / (px * py))) * 9;
  for (var i = li; i < 729u; i += 64u) {
    let l = vec3i(i32(i % 9u), i32((i / 9u) % 9u), i32(i / 81u));
    let p = (vec3f(job.a.xyz * 8 + l) + .5) * h;
    var best = cap; var bmc = vec4i(-2);
    for (var k = 0; k < job.b.z; k++) {
      // a static instance's field from the job's level (fields read at their voxel times 2^level), a mover's from 0
      var q: vec3f; var mover: bool; let f = inst_local(c_list[job.b.y + k], p, &q, &mover);
      var mc: vec4i; let d = field_d(f, q, select(job.a.w, 0, mover), &mc);
      if (d < best) { best = d; bmc = mc; }
    }
    var id = -1.;
    if (bmc.x != -2) { id = field_mat(bmc); }
    textureStore(pool_out, so + l, vec4f(best, id, 0., 1.));
  }
}
