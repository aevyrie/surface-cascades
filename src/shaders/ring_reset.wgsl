// Probe rings (solver.rs follow_rings): slots that took in a new cell start over. Per listed slot (global probe
// index << 1 | base probe) its 4 contribution stamps and, for a base probe, its light visibility words (blocked bits
// proved at the old cell's position would skip lights at the new one) are zeroed. VIS_WORDS and VIS_DYN_WORDS are
// prepended by solver.rs.
struct ResetU { n: u32, vis0: i32, dyn0: i32, _p: u32 }
@group(0) @binding(0) var<storage, read_write> need: array<u32>;
@group(0) @binding(1) var<storage, read> list: array<u32>;
@group(0) @binding(2) var<uniform> ru: ResetU;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gid.x + gid.y * nw.x * 64u;
  if (i >= ru.n) { return; }
  let w = list[i]; let g = i32(w >> 1u);
  for (var j = 0; j < 4; j++) { need[4 * g + j] = 0u; }
  if ((w & 1u) == 0u) { return; }
  for (var j = 0; j < VIS_WORDS; j++) { need[ru.vis0 + VIS_WORDS * g + j] = 0u; }
  for (var j = 0; j < VIS_DYN_WORDS; j++) { need[ru.dyn0 + VIS_DYN_WORDS * g + j] = 0u; }
}
