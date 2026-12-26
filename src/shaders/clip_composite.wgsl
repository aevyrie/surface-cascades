// Clipmap composite (clipmap.rs): one workgroup per two brick jobs. A job computes its brick's 9³ voxels (the brick and
// its neighbours' first layer): per voxel the least distance over the instances listed for the brick (those that come
// within the cap of it), clamped to the cap, and the material id at the nearest instance's voxel. They go to the
// staging buffer as RG8 texels (sdf_clip.wgsl clip_dec: the distance over the cap, 0 at 128; the id + 1, 0 for none),
// from which the CPU's copies put the bricks in their pool slots: jobs in groups of STAGE_LANES, a group's 81 rows (y,
// then z) STAGE_ROW words apart (a multiple of 256 bytes, as buffer-to-texture copies need), a row the 9 texels of each
// job after those of the job before, so that one copy takes a run of jobs whose slots lie side by side. Two jobs' 18
// texels are 9 words. The rigid movers' bricks (entry
// point movers, clip_movers.rs) go straight to their own pool, whose format shaders can write.
@group(0) @binding(7) var sdf_samp: sampler;
struct CompU { lv: array<vec4f, 8>, pool: vec4u }   // per level (voxel h, cap); -, -, jobs, first job
struct Job { a: vec4i, b: vec4i }                    // a: world brick, level; b: pool slot, list offset, count
@group(1) @binding(0) var<uniform> cu: CompU;
@group(1) @binding(1) var<storage, read> jobs: array<Job>;
@group(1) @binding(2) var<storage, read> c_list: array<i32>;
@group(1) @binding(3) var<storage, read_write> stage: array<u32>;
@group(1) @binding(4) var mv_pool: texture_storage_3d<rgba8unorm, write>;
const MV_XY: i32 = 32;          // clip_movers.rs MV_XY
const STAGE_LANES: u32 = 64u;   // clipmap.rs STAGE_LANES
const STAGE_ROW: u32 = 320u;    // words: clipmap.rs STAGE_ROW

// voxel l of the job's brick: two RG8 texels' bytes (distance, id)
fn voxel(job: Job, l: vec3i, h: f32, cap: f32) -> u32 {
  let p = (vec3f(job.a.xyz * 8 + l) + .5) * h;
  var best = cap; var bmc = vec4i(-2);
  for (var k = 0; k < job.b.z; k++) {
    // a static instance's field from the job's level (fields read at their voxel times 2^level), a mover's from 0
    var q: vec3f; var mover: bool; let f = inst_local(c_list[job.b.y + k], p, &q, &mover);
    var mc: vec4i; let d = field_d(f, q, select(job.a.w, 0, mover), &mc);
    if (d < best) { best = d; bmc = mc; }
  }
  var id = 0u;
  if (bmc.x != -2) { id = u32(clamp(field_mat(bmc) + 1., 0., 255.)); }
  let r = u32(round(128. + 127. * clamp(best / cap, -1., 1.)));
  return r | (id << 8u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = 2u * wid.x;
  let base = (j / STAGE_LANES) * 81u * STAGE_ROW + (j % STAGE_LANES) / 2u * 9u;
  // 81 rows of 9 words, two texels each: 0-8 the first job's, 9-17 the second's
  for (var i = li; i < 729u; i += 64u) {
    let row = i / 9u;
    var v = 0u;
    for (var t = 0u; t < 2u; t++) {
      let x = 2u * (i % 9u) + t;
      if (j + x / 9u >= cu.pool.z) { continue; }
      let job = jobs[cu.pool.w + j + x / 9u];
      let L = cu.lv[job.a.w];
      v |= voxel(job, vec3i(i32(x % 9u), i32(row % 9u), i32(row / 9u)), L.x, L.y) << (16u * t);
    }
    stage[base + row * STAGE_ROW + i % 9u] = v;
  }
}

@compute @workgroup_size(64)
fn movers(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let job = jobs[cu.pool.w + wid.x]; let L = cu.lv[job.a.w];
  let s = job.b.x; let o = 9 * vec3i(s % MV_XY, (s / MV_XY) % MV_XY, s / (MV_XY * MV_XY));
  for (var i = i32(li); i < 729; i += 64) {
    let l = vec3i(i % 9, (i / 9) % 9, i / 81);
    let v = voxel(job, l, L.x, L.y);
    textureStore(mv_pool, o + l, vec4f(f32(v & 255u), f32(v >> 8u), 0., 0.) / 255.);
  }
}
