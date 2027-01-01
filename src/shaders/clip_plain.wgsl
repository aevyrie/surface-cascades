// A brick without corners' records: its voxels (voxel()) in w_vox. clip_sharp.wgsl takes its place with the setting `sharp`.
var<workgroup> w_vox: array<u32, 729>;
fn brick(job: Job, li: u32, s: u32) {
  let L = cu.lv[job.a.w];
  for (var i = i32(li); i < 729; i += 64) { w_vox[i] = voxel(job, vec3i(i % 9, (i / 9) % 9, i / 81), L.x, L.y); }
  workgroupBarrier();
}
