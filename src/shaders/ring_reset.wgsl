// Probe rings (solver.rs follow_rings): slots that took in a new cell start over. Per listed slot (global probe index;
// bit 31: the slot took back the cell it last held, with the same probe) its contribution stamps are zeroed, and, unless
// it took back its cell, its blocked bits and light visibility words (blocked bits proved at the old cell's position
// would skip lights at the new one; its shadow factors are the old position's). A slot taken back keeps them: they
// are its probe's, and light_vis.wgsl leaves free slots' words untouched. VIS_WORDS is prepended by solver.rs.
struct ResetU { n: u32, vis0: i32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<storage, read_write> need: array<u32>;
@group(0) @binding(1) var<storage, read> list: array<u32>;
@group(0) @binding(2) var<uniform> ru: ResetU;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gid.x + gid.y * nw.x * 64u;
  if (i >= ru.n) { return; }
  let g = i32(list[i] & 0x7fffffffu); let keep = (list[i] >> 31u) != 0u;
  for (var j = 0; j < 3; j++) { need[4 * g + j] = 0u; }
  if (keep) { return; }
  need[4 * g + 3] = 0u;
  for (var j = 0; j < VIS_WORDS; j++) { need[ru.vis0 + VIS_WORDS * g + j] = 0u; }
}
