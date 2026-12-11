// Mover probes: object-space cascades on scene.movers (movers.rs). Group-0 bindings 11-14.
const MAXM: i32 = 8;
const MAXML: i32 = 4;   // mover cascade levels (movers.rs MAXL)
struct MoverU {
  pos: array<vec4f, 8>,       // world position, w = material id
  rot: array<mat3x3f, 8>,     // world-from-local rotation
  grid: array<vec4f, 32>,     // [mover * MAXML + level]: local grid min, spacing
  dims: array<vec4i, 32>,     // [mover * MAXML + level]: nx, ny, nz, cell offset
  info: array<vec4i, 8>,      // -, active, -, -
  a: vec4u,                   // number of movers, viewer lookups on, contact on, level-0 probes
  b: vec4f,                   // contact range, temporal, fresh, -
  c: vec4u,                   // interp mode, r0, number of mover levels, probes of all levels
  lv: array<vec4u, 4>,        // per level: first probe, probe count, first radiance texel, r (directions per side)
}
@group(0) @binding(11) var<uniform> mu: MoverU;
// local cell -> global mover probe (-1): g_index from lvl.num.z (see solver.rs)
@group(0) @binding(13) var<storage, read> mv_loc: array<vec4f>;   // 2 per probe: local pos (w = mover), local normal (w = level)
// local cell c of mover m's level-j grid -> global mover probe, or -1
fn mv_cell(m: i32, j: i32, c: vec3i) -> i32 {
  let D = mu.dims[m * MAXML + j];
  if (any(c < vec3i(0)) || any(c >= D.xyz)) { return -1; }
  return g_index[lvl.num.z + D.w + c.x + D.x * (c.y + D.y * c.z)];
}
@group(0) @binding(14) var<storage, read> mv_data: array<vec4f>;  // 5 per probe: cosine irradiance + L1 SH (local)
