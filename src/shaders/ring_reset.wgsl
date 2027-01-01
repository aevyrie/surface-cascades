// Probe rings (probe_job.rs follow): slots that took in a new cell start over. Per listed slot (x: global probe
// index; bit 31: the slot took back the cell it last held, with the same probe; bit 30: it starts with light of its own,
// written with its cell (rings.rs start_light). y: its first texel in the radiance, its
// map's log2(side) from bit 28, 0 for a map without seam codes) its contribution stamps are zeroed, and, unless it took
// back its cell, its light visibility words (its shadow factors are the old position's) and its texels' seam codes (cascade.wgsl: traced
// from the old position) and the stamp of its light's last change, and it waits for its first update (cascade.wgsl has_light). A slot taken back keeps them: they
// are its probe's, and light_vis.wgsl leaves free slots' words untouched. VIS_WORDS is prepended by solver.rs.
// A slot with a new probe and no light yet is marked so (alpha 2: no probe to any lookup) until its first update, which
// traces all of it, lets it arrive (lookup.wgsl probe_mark). One that has light arrives now (probe_in), but those marked
// buried or without light: their next update sees to it.
// After the n slots the list has the changes of the cell index: x the word of g_need, y its value.
struct ResetU { n: u32, vis0: i32, now: f32, cells: u32 }
@group(0) @binding(0) var<storage, read_write> need: array<u32>;
@group(0) @binding(1) var<storage, read> list: array<vec2u>;
@group(0) @binding(2) var<uniform> ru: ResetU;
@group(0) @binding(3) var<storage, read_write> rad: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> irr: array<vec4u>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gid.x + gid.y * nw.x * 64u;
  if (i >= ru.n) { if (i < ru.n + ru.cells) { need[list[i].x] = list[i].y; } return; }
  let g = i32(list[i].x & 0x3fffffffu); let keep = (list[i].x >> 31u) != 0u;
  for (var j = 0; j < 2; j++) { need[4 * g + j] = 0u; }
  if (!keep) { need[4 * g + 2] = 0u; need[4 * g + 3] = 1u; }   // (it has no light of its own yet: cascade.wgsl has_light)
  let lit = keep || ((list[i].x >> 30u) & 1u) != 0u;
  if (!lit) { irr[5 * g].w = bitcast<u32>(2.); } else if (bitcast<f32>(irr[5 * g].w) <= .5) { irr[5 * g].w = bitcast<u32>(-ru.now); }
  if (keep) { return; }
  for (var j = 0; j < VIS_WORDS; j++) { need[ru.vis0 + VIS_WORDS * g + j] = 0u; }
  let t0 = list[i].y & 0x0fffffffu; let lr = list[i].y >> 28u;
  if (lr > 0u) { for (var t = t0; t < t0 + (1u << (2u * lr)); t++) { rad[t].y &= 0xffffu; } }
}
