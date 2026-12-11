// Mover pass 3: per-probe integration in the local frame (same weights as irradiance.wgsl): cosine irradiance about
// the local normal + L1 SH (local directions), 5 vec4 per probe into g_irr after the world probes (group 0 binds a dummy for g_irr).
@group(1) @binding(0) var<storage, read> mv_rad_in: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> mv_out: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = i32(flat_id(gid, nwg));
  if (u32(k) >= mu.a.w) { return; }
  let n = mv_loc(2 * k + 1).xyz; let r = i32(mu.c.y); let base = k * r * r;
  var E0 = vec3f(0.); var E1 = vec3f(0.); var Ex = vec3f(0.); var Ey = vec3f(0.); var Ez = vec3f(0.);
  var W0 = 0.; var W1 = 0.;
  for (var y = 0; y < r; y++) {
    for (var x = 0; x < r; x++) {
      let e = (vec2f(f32(x), f32(y)) + .5) / f32(r) * 2. - 1.;
      let l1 = length(vec3f(e, 1. - abs(e.x) - abs(e.y)));
      let d = oct_dec(e); let om = 1. / (l1 * l1 * l1);
      let L = mv_rad_in[base + y * r + x].rgb * om;
      let c = max(dot(n, d), 0.);
      E0 += L * c; W0 += c * om;
      E1 += L; Ex += L * d.x; Ey += L * d.y; Ez += L * d.z; W1 += om;
    }
  }
  let o = (i32(mu.off.y) + k) * 5;
  mv_out[o] = vec4f(select(vec3f(0.), E0 * PI / W0, W0 > 0.), 1.);
  let s = 4. * PI / W1;
  mv_out[o + 1] = vec4f(E1 * s, 1.);
  mv_out[o + 2] = vec4f(Ex * s, 1.);
  mv_out[o + 3] = vec4f(Ey * s, 1.);
  mv_out[o + 4] = vec4f(Ez * s, 1.);
}
