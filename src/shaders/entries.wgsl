// Probe level entries (stack · levels + level, see rings.rs) and ring stacks: group 0 binding 8. A file of its own,
// after common.wgsl in the solver prelude: the reference tracer includes common.wgsl but not this, so its cache key
// (the compacted tracer module) doesn't depend on the probe layout. common.wgsl's lvl.a[0] describes the probes with
// light visibility words (vis_at): every probe.
struct Entries {
  a: array<vec4i, 64>,  // (r, radiance address of the first texel, global probe base, probe count) of its level's probes, which the stacks share
  b: array<vec4i, 64>,  // (window nx, ny, nz, index offset)
  c: array<vec4f, 64>,  // (spacing, start, end, its level's first slice)
  d: array<vec4f, 64>,  // window origin
  o: array<vec4i, 64>,  // window offset into the toroidal cell index
  lo: array<vec4i, 64>, hi: array<vec4i, 64>,   // the level's lattice over the scene bounds, in window cells (cell_probe)
  st: vec4i,            // x = levels per stack, y = stacks, z = base probes
  ring_lo: array<vec4f, 16>, ring_hi: array<vec4f, 16>,   // per stack: selection box faces (open: ±1e9), w = band
  marks: array<vec4i, 64>,   // where the words of its blocks, nodes and tops start in g_need (blocks.wgsl)
}
@group(0) @binding(8) var<uniform> lvx: Entries;
// g_index position of window cell c (inside [0, dims)) of level entry lv: the window's cells wrap around the index.
fn cell_off(lv: i32, c: vec3i) -> i32 {
  let B = lvx.b[lv];
  let w = c + lvx.o[lv].xyz; let t = select(w, w - B.xyz, w >= B.xyz);
  return B.w + t.x + B.x * (t.y + B.y * t.z);
}
// (blocks.wgsl)
fn need_at(i: i32) -> u32 { return g_need[i]; }
fn need_put(i: i32, v: u32) { g_need[i] = v; }
// Level entry of global probe g: beside its position (g_pn).
fn entry_of(g: i32) -> i32 { return i32(g_pn[g].w); }
