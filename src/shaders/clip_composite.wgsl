// The movers' bricks (clip_movers.rs, clipmap.rs): one workgroup per brick job. A job computes its brick's 9³ voxels (the
// brick and its neighbours' first layer): per voxel the least distance over the movers and bones listed for the brick,
// beyond the band no more than the fields' reads say for sure, since a ray steps by it, clamped to the cap, and the
// material id at the nearest one's voxel. They go to the brick's slot in the movers' pool as sdf_clip.wgsl clip_dec reads
// them: the distance over the cap, 0 at 128; the id + 1, 0 for none. clip_plain.wgsl or clip_sharp.wgsl follows (`brick`).
@group(0) @binding(7) var sdf_samp: sampler;
struct CompU { lv: array<vec4f, 8>, pool: vec4u }   // per level (voxel h, cap); -, first bone's job
struct Job { a: vec4i, b: vec4i }                    // a: world brick, level; b: pool slot, list offset, count
@group(1) @binding(0) var<uniform> cu: CompU;
@group(1) @binding(1) var<storage, read> jobs: array<Job>;
@group(1) @binding(2) var<storage, read> c_list: array<i32>;
@group(1) @binding(4) var mv_pool: texture_storage_3d<rgba8unorm, write>;
const MV_XY: i32 = 32;          // clip_movers.rs MV_XY
const BAND: f32 = 2.;           // a brick is stored where a point of it may come within this many voxels of a surface

// Distance from bone i of the skinned meshes' bodies (skin.rs PosedBone rows, four vec4f in place of two jobs): a
// rectangle in its frame's xy plane, grown by its radius; m: its material
fn bone_d(i: i32, p: vec3f, m: ptr<function, f32>) -> f32 {
  let j = cu.pool.y + 2u * u32(i); let A = jobs[j]; let B = jobs[j + 1u]; let s = bitcast<vec4f>(B.b); let w = vec4f(p, 1.);
  *m = s.w;
  let q = vec3f(dot(bitcast<vec4f>(A.a), w), dot(bitcast<vec4f>(A.b), w), dot(bitcast<vec4f>(B.a), w));
  return length(vec3f(max(abs(q.xy) - s.xy, vec2f(0.)), q.z)) - s.z;
}

fn list_n(job: Job) -> i32 { return job.b.z; }
fn list_at(job: Job, k: i32) -> i32 { return c_list[job.b.y + k]; }
fn list_make(job: Job, h: f32, cap: f32) -> bool { return true; }

// voxel l of the job's brick: two RG8 texels' bytes (distance, id)
fn voxel(job: Job, l: vec3i, h: f32, cap: f32) -> u32 {
  let p = (vec3f(job.a.xyz * 8 + l) + .5) * h;
  var best = cap; var bmc = vec4i(-2); var bm = -1.;
  for (var k = 0; k < job.b.z; k++) {
    let c = c_list[job.b.y + k];
    if (c < 0) { var m: f32; let d = bone_d(-1 - c, p, &m); if (d < best) { best = d; bm = m; } continue; }
    // a static instance's field from the job's level (fields read at their voxel times 2^level), a mover's from 0
    var q: vec3f; var mover: bool; let f = inst_local(c, p, &q, &mover);
    var mc: vec4i; var sure: f32; var d = field_ds(f, q, select(job.a.w, 0, mover), &mc, &sure);
    if (d > BAND * h) { d = max(sure, BAND * h); }
    if (d < best) { best = d; bmc = mc; bm = -1.; }
  }
  var id = 0u;
  if (bm >= 0.) { id = u32(clamp(bm + 1., 0., 255.)); }
  else if (bmc.x != -2) { id = u32(clamp(field_mat(bmc) + 1., 0., 255.)); }
  // (beyond the band rounded down, to stay a bound)
  let s = 128. + 127. * clamp(best / cap, -1., 1.); let r = u32(select(round(s), floor(s), best > BAND * h));
  return r | (id << 8u);
}

@compute @workgroup_size(64)
fn movers(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let job = jobs[wid.x]; let s = job.b.x;
  // (their records follow the static slots')
  brick(job, li, u32(su.clip.z) + u32(s));
  let o = 9 * vec3i(s % MV_XY, (s / MV_XY) % MV_XY, s / (MV_XY * MV_XY));
  for (var i = i32(li); i < 729; i += 64) {
    let v = w_vox[i];
    textureStore(mv_pool, o + vec3i(i % 9, (i / 9) % 9, i / 81), vec4f(f32(v & 255u), f32(v >> 8u), 0., 0.) / 255.);
  }
}
