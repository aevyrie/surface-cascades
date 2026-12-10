// Mover probes (port of proto/movers.js): object-space cascade-0 probes on scene.movers. Group-0 bindings 11-14.
const MAXM: i32 = 8;
struct MoverU {
  pos: array<vec4f, 8>,       // world position, w = material id
  rot: array<mat3x3f, 8>,     // world-from-local rotation
  grid: array<vec4f, 8>,      // local grid min, spacing
  dims: array<vec4i, 8>,      // nx, ny, nz, cell offset
  info: array<vec4i, 8>,      // probe base, active, -, -
  a: vec4u,                   // number of movers, viewer lookups on, contact on, total probes M
  b: vec4f,                   // contact range, temporal, fresh, -
  c: vec4u,                   // interp mode, r0, -, -
}
@group(0) @binding(11) var<uniform> mu: MoverU;
@group(0) @binding(12) var<storage, read> mv_cells: array<i32>;   // local cell -> global mover probe, -1
@group(0) @binding(13) var<storage, read> mv_loc: array<vec4f>;   // 2 per probe: local pos (w = mover), local normal
@group(0) @binding(14) var<storage, read> mv_data: array<vec4f>;  // 5 per probe: cosine irradiance + L1 SH (local)
