// Probe level entries (stack · levels + level, see rings.rs) and ring stacks: group 0 binding 8. A file of its own,
// after common.wgsl in the solver prelude: the reference tracer includes common.wgsl but not this, so its cache key
// (the compacted tracer module) doesn't depend on the probe layout. common.wgsl's lvl.a[0] describes the base probes
// (every stack's level 0: global 0 .. lvx.st.z) for the light visibility words (vis_at).
struct Entries {
  a: array<vec4i, 64>,  // (r, radiance address of the first texel, global probe base, probe count)
  b: array<vec4i, 64>,  // (window nx, ny, nz, index offset)
  c: array<vec4f, 64>,  // (spacing, start, end, first slice)
  d: array<vec4f, 64>,  // window origin
  o: array<vec4i, 64>,  // window offset into the toroidal cell index
  lo: array<vec4i, 64>, hi: array<vec4i, 64>,   // the level's lattice over the scene bounds, in window cells (cell_probe)
  st: vec4i,            // x = levels per stack, y = stacks, z = base probes
  ring_lo: array<vec4f, 16>, ring_hi: array<vec4f, 16>,   // per stack: selection box faces (open: ±1e9), w = band
}
@group(0) @binding(8) var<uniform> lvx: Entries;
// g_index position of window cell c (inside [0, dims)) of level entry lv: the window's cells wrap around the index.
fn cell_off(lv: i32, c: vec3i) -> i32 {
  let B = lvx.b[lv];
  let w = c + lvx.o[lv].xyz; let t = select(w, w - B.xyz, w >= B.xyz);
  return B.w + t.x + B.x * (t.y + B.y * t.z);
}
// Level entry of global probe g.
fn entry_of(g: i32) -> i32 {
  for (var e = 0; e < lvl.num.x; e++) { let A = lvx.a[e]; if (g >= A.z && g < A.z + A.w) { return e; } }
  return 0;
}
