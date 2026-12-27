// Clipmap composite (clipmap.rs): one workgroup per brick job. A job computes its brick's 9³ voxels (the brick and
// its neighbours' first layer): per voxel the least distance over the instances listed for the brick (those that come
// within the cap of it), beyond the band no more than the fields' reads say for sure, since a ray steps by it, clamped
// to the cap, and the material id at the nearest instance's voxel. They go to the staging buffer as RG8 texels
// (sdf_clip.wgsl clip_dec: the distance over the cap, 0 at 128; the id + 1, 0 for none), from which the CPU's copies put each brick in its pool slot: jobs in groups of STAGE_LANES, a group's 81 rows (y,
// then z) STAGE_ROW bytes apart, a job's 9 texels of a row at 20 bytes per lane (5 words, the last half used), so a
// copy's rows are a multiple of 256 bytes apart, as buffer-to-texture copies need. The rigid movers' bricks (entry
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
const STAGE_LANES: u32 = 12u;   // clipmap.rs STAGE_LANES
const STAGE_ROW: u32 = 64u;     // words: 256 bytes
const BAND: f32 = 2.;           // clipmap.rs BAND

// voxel l of the job's brick: two RG8 texels' bytes (distance, id)
fn voxel(job: Job, l: vec3i, h: f32, cap: f32) -> u32 {
  let p = (vec3f(job.a.xyz * 8 + l) + .5) * h;
  var best = cap; var bmc = vec4i(-2);
  for (var k = 0; k < job.b.z; k++) {
    // a static instance's field from the job's level (fields read at their voxel times 2^level), a mover's from 0
    var q: vec3f; var mover: bool; let f = inst_local(c_list[job.b.y + k], p, &q, &mover);
    var mc: vec4i; var sure: f32; var d = field_ds(f, q, select(job.a.w, 0, mover), &mc, &sure);
    if (d > BAND * h) { d = max(sure, BAND * h); }   // clip_static.rs `clear`
    if (d < best) { best = d; bmc = mc; }
  }
  var id = 0u;
  if (bmc.x != -2) { id = u32(clamp(field_mat(bmc) + 1., 0., 255.)); }
  // (beyond the band rounded down, to stay a bound)
  let s = 128. + 127. * clamp(best / cap, -1., 1.); let r = u32(select(round(s), floor(s), best > BAND * h));
  return r | (id << 8u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wid.x + 65535u * wid.y;
  if (j >= cu.pool.z) { return; }
  let job = jobs[cu.pool.w + j];
  let L = cu.lv[job.a.w]; let h = L.x; let cap = L.y;
  let base = (j / STAGE_LANES) * 81u * STAGE_ROW + (j % STAGE_LANES) * 5u;
  // 81 rows of 5 words: texels 2w, 2w + 1 (w < 4), texel 8 alone
  for (var i = li; i < 405u; i += 64u) {
    let row = i / 5u; let w = i % 5u;
    let y = i32(row % 9u); let z = i32(row / 9u);
    var v = voxel(job, vec3i(i32(2u * w), y, z), h, cap);
    if (w < 4u) { v |= voxel(job, vec3i(i32(2u * w) + 1, y, z), h, cap) << 16u; }
    stage[base + row * STAGE_ROW + w] = v;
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
