// Mover pass 3: per-probe integration in the local frame (same weights as irradiance.wgsl): cosine irradiance about
// the local normal + L1 SH (local directions), 5 vec4 per probe into g_irr after the world probes (group 0 binds a
// dummy for g_irr), for the probes of the level their mover is read at (mv_lv); of the coarser ones, whose shadow factors
// hits read too (mover_lookup.wgsl mover_factors) and that finer ones merge (mover_casc.wgsl), slot 0's w alone.
// A probe whose texels don't update this frame keeps its irradiance, unless its mover comes to be read at another level.
// Slot 0's w says whether it is inside another solid (the link pass's test) or came out of one and waits for its first update:
// lookups skip both (mover_lookup.wgsl).
@group(1) @binding(0) var<storage, read> mv_rad_in: array<vec4f>;   // mover_casc.wgsl mv_rad
@group(1) @binding(1) var<storage, read_write> mv_out: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = i32(flat_id(gid, nwg));
  if (u32(k) >= mu.c.w) { return; }
  let ln = mv_loc(2 * k + 1); let n = ln.xyz; let lp = mv_loc(2 * k); let m = i32(lp.w + .5);
  let j = i32(ln.w + .5);
  if (j < mv_lv(m)) { return; }
  let o = (i32(mu.off.y) + k) * 5;
  let buried = map(mu.pos[m].xyz + mu.rot[m] * lp.xyz).x < 0.; let was = mv_out[o].w;
  let LV = mu.lv[j]; let r = i32(LV.w);
  let base = i32(mu.off.z + LV.z) + (k - i32(LV.x)) * r * r;
  // (a probe's texels update together)
  let none = select(select(0., MV_WAITS, mv_rad_in[base].a == MV_VOID), MV_BURIED, buried);
  if (j > mv_lv(m)) { mv_out[o] = vec4f(0., 0., 0., none); return; }
  // its radiance is last frame's
  if (!mv_due(m, j, (u32(k) - LV.x) * LV.w * LV.w) && (u32(mu.b.w) & (1u << u32(m))) == 0u) {
    if (buried) { mv_out[o].w = MV_BURIED; } else if (was == MV_BURIED) { mv_out[o].w = MV_WAITS; }
    return;
  }
  if (none > 0.) { mv_out[o].w = none; return; }
  var E0 = vec3f(0.); var E1 = vec3f(0.); var Ex = vec3f(0.); var Ey = vec3f(0.); var Ez = vec3f(0.);
  var W0 = 0.; var W1 = 0.;
  for (var y = 0; y < r; y++) {
    for (var x = 0; x < r; x++) {
      let e = (vec2f(f32(x), f32(y)) + .5) / f32(r) * 2. - 1.;
      let tx = oct_texel(e); let d = tx.xyz; let om = tx.w;
      let L = mv_rad_in[base + y * r + x].rgb * om;
      let c = texel_cos(e, r, n);
      E0 += L * c; W0 += c * om;
      E1 += L; Ex += L * d.x; Ey += L * d.y; Ez += L * d.z; W1 += om;
    }
  }
  mv_out[o] = vec4f(select(vec3f(0.), E0 * PI / W0, W0 > 0.), 0.);
  let s = 4. * PI / W1;
  mv_out[o + 1] = vec4f(E1 * s, 1.);
  mv_out[o + 2] = vec4f(Ex * s, 1.);
  mv_out[o + 3] = vec4f(Ey * s, 1.);
  mv_out[o + 4] = vec4f(Ez * s, 1.);
}
