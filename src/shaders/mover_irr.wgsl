// Mover pass 3: per-probe integration in the local frame (same weights as irradiance.wgsl): cosine irradiance about
// the local normal + L1 SH (local directions), 5 vec4 per probe into g_irr after the world probes (group 0 binds a
// dummy for g_irr), for the probes of the level their mover is read at (mv_lv); of the coarser ones, whose shadow factors
// hits read too (mover_lookup.wgsl mover_factors), slot 0's w alone.
// A probe whose texels don't update this frame keeps its irradiance, unless its mover comes to be read at another level.
// Slot 0's w: 1 for a buried probe (inside another solid: the link pass's test), which lookups skip
// (mover_lookup.wgsl), else 0.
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
  let buried = select(0., 1., map(mu.pos[m].xyz + mu.rot[m] * lp.xyz).x < 0.);
  if (j > mv_lv(m)) { mv_out[o] = vec4f(0., 0., 0., buried); return; }
  let LV = mu.lv[j]; let r = i32(LV.w);
  // its radiance is last frame's
  if (!mv_due(m, j, (u32(k) - LV.x) * LV.w * LV.w) && (u32(mu.b.w) & (1u << u32(m))) == 0u) { mv_out[o].w = buried; return; }
  let base = i32(mu.off.z + LV.z) + (k - i32(LV.x)) * r * r;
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
  mv_out[o] = vec4f(select(vec3f(0.), E0 * PI / W0, W0 > 0.), buried);
  let s = 4. * PI / W1;
  mv_out[o + 1] = vec4f(E1 * s, 1.);
  mv_out[o + 2] = vec4f(Ex * s, 1.);
  mv_out[o + 3] = vec4f(Ey * s, 1.);
  mv_out[o + 4] = vec4f(Ez * s, 1.);
}
