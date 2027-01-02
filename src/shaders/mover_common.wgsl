// Mover probes: object-space cascades on scene.movers (movers.rs). Group-0 bindings 11-14.
const MAXM: i32 = 8;
const MAXML: i32 = 4;   // mover cascade levels (movers.rs MAXL)
struct MoverU {
  pos: array<vec4f, 8>,       // world position, w = material id
  rot: array<mat3x3f, 8>,     // world-from-local rotation
  grid: array<vec4f, 32>,     // [mover * MAXML + level]: local grid min, spacing
  dims: array<vec4i, 32>,     // [mover * MAXML + level]: nx, ny, nz, cell offset
  info: array<vec4i, 8>,      // LOD level, active, its period's extra log2, finest level current (movers.rs schedule)
  a: vec4u,                   // number of movers, lookups on, contact on, bits: the movers that moved this frame
  b: vec4f,                   // contact range, temporal, fresh, bits: the movers whose probes all integrate this frame (mover_irr.wgsl)
  c: vec4u,                   // frame, r0, number of mover levels, probes of all levels
  lv: array<vec4u, 4>,        // per level: first probe, probe count, first radiance texel, r (directions per side)
  off: vec4u,                 // first vec4 of the probes' local pos / normal in g_pn, first probe in g_irr; this frame's and last frame's first texel (mover_casc.wgsl mv_rad)
}
@group(0) @binding(11) var<uniform> mu: MoverU;
// local cell -> global mover probe (-1): g_index from lvl.num.z (see solver.rs)
// 2 per probe (g_pn after the world probes): local pos (w = mover), local normal (w = level)
fn mv_loc(i: i32) -> vec4f { return g_pn[i32(mu.off.x) + i]; }
// local cell c of mover m's level-j grid -> global mover probe, or -1
fn mv_cell(m: i32, j: i32, c: vec3i) -> i32 {
  let D = mu.dims[m * MAXML + j];
  if (any(c < vec3i(0)) || any(c >= D.xyz)) { return -1; }
  return g_index(lvl.num.z + D.w + c.x + D.x * (c.y + D.y * c.z));
}
// probe k's data i (g_irr after the world probes, 5 per probe): cosine irradiance + L1 SH (local); written for the
// probes of the level their mover is read at (mover_irr.wgsl), slot 0's w for the coarser ones' too
fn mv_dat(k: i32, i: i32) -> vec4f { return bitcast<vec4f>(g_irr[(i32(mu.off.y) + k) * 5 + i]); }
// The alpha of a probe's radiance texels where they hold none, as it was inside another solid at its last update (mover_casc.wgsl).
// Nothing takes such a texel for black: neither the level below, nor the irradiance, nor the texel's own history.
const MV_VOID: f32 = -1.;
// Slot 0's w of a probe's data: 0 it has light; MV_WAITS it is in the open but has none yet; MV_BURIED it is inside another solid.
const MV_WAITS: f32 = 1.;
const MV_BURIED: f32 = 2.;
// the level mover m is read at: its LOD level, at most its top level (movers.rs schedule). Below it nothing is traced.
fn mv_lv(m: i32) -> i32 { return min(mu.info[m].x, i32(mu.c.z) - 1); }
// whether probe k had light after the last frame
fn mv_lit(k: i32) -> bool { return mv_dat(k, 0).w == 0.; }
// whether texel i of mover m's level j (counted over the level's probes, r² each) updates this frame: every
// 2^(max(j, L) + z) frames (the world cascade's default rate; L: the mover's LOD level, z: what its readers and the
// texel budget slow it by, movers.rs schedule), round robin over the probes, those of a cascade workgroup together;
// a level finer than those the mover kept current, every frame. No level below the one it is read at, and none of a
// mover that is off. (movers.rs `due_run` lists the same texels.)
fn mv_due(m: i32, j: i32, i: u32) -> bool {
  let rr = mu.lv[j].w * mu.lv[j].w; let e = u32(max(j, mu.info[m].x) + mu.info[m].z);
  return mu.info[m].y != 0 && j >= mv_lv(m) && (j < mu.info[m].w || (i / max(rr, 64u) + mu.c.x) % (1u << e) == 0u);
}
