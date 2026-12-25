// Per-probe integration for every level, 5 vec4 per global probe:
// 0 cosine irradiance about the probe normal, 1 ΣL dω, 2..4 ΣL d.xyz dω (L1 SH). (group 0 binds a dummy for g_irr.)
// The alpha of 0 is 1 for a buried probe, whose rays start inside something: a moving object (a closed door over the
// floor's probes), or static solid (a probe snapped where a partition's end runs into a wall). Lookups
// skip it (probe_w). It is decided whenever the probe integrates, by the distance at which a ray has hit (trace), and
// a probe a mover reaches updates in the frame the mover moves.
// The alpha of 1..3 holds the cosine irradiance of the merged radiance alone ([start, inf): what the pixel's near
// trace merges with, near_open in lookup.wgsl); it equals slot 0 except in near mode.
// LOD: integrate only the listed probes (list.z = 1), and in near mode (list.w = 1) from the near-field tiles
// (RN x RN per probe of level >= 1, index g - near base) instead of the merged radiance. A wake list (cascade.wgsl)
// has its count in the list buffer itself, at near.y - 1 (at most list.y).
struct IrrU { list: vec4u, near: vec4u }   // list: offset, count, use list, near mode; near.x = near base
@group(1) @binding(0) var<storage, read_write> irr_out: array<vec4f>;
@group(1) @binding(1) var<uniform> iu: IrrU;
@group(1) @binding(2) var<storage, read> work: array<u32>;
@group(1) @binding(3) var<storage, read> near_in: array<vec4f>;
fn irr_src(base: i32, near: bool, i: i32) -> vec3f {
  if (near) { return near_in[base + i].rgb; }
  return rad_unpack(g_rad[base + i]).rgb;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  var g = i32(flat_id(gid, nwg));
  if (iu.list.z != 0u) {
    var cnt = iu.list.y; if (iu.near.y != 0u) { cnt = min(work[iu.near.y - 1u], cnt); }
    if (u32(g) >= cnt) { return; }
    g = i32(work[iu.list.x + u32(g)] >> 1u);
  } else if (g >= lvl.num.y) { return; }
  let lv = entry_of(g);
  let A = lvx.a[lv]; var r = A.x; var base = A.y + (g - A.z) * r * r;
  let near = iu.list.w != 0u;
  if (near) { r = 8; base = (g - i32(iu.near.x)) * 64; }
  let n = g_pn[lvl.num.y + g].xyz;
  // level-0 texels hold their merged radiance cosine-weighted about n (cascade.wgsl): their weight is the texel's
  // mean cosine, so slot 0 is the cosine integral at the parents' resolution
  let lv0 = lv % lvx.st.x == 0 && !near;
  // Octahedral texels are not equal-area: weight by texel solid angle (oct_texel) and normalise so a uniform field
  // integrates exactly (slot 0: E = π × cosine-weighted mean radiance; the weighted directions sum to zero, so it
  // has no spurious band-1 term either).
  var E0 = vec3f(0.); var E1 = vec3f(0.); var Ex = vec3f(0.); var Ey = vec3f(0.); var Ez = vec3f(0.);
  var W0 = 0.; var W1 = 0.;
  for (var y = 0; y < r; y++) {
    for (var x = 0; x < r; x++) {
      let e = (vec2f(f32(x), f32(y)) + .5) / f32(r) * 2. - 1.;
      let tx = oct_texel(e); let d = tx.xyz; let om = tx.w;
      let L = irr_src(base, near, y * r + x) * om;
      let c = select(max(dot(n, d), 0.), texel_cos(e, r, n), lv0);
      E0 += L * c; W0 += c * om;
      E1 += L; Ex += L * d.x; Ey += L * d.y; Ez += L * d.z; W1 += om;
    }
  }
  let Ec = select(vec3f(0.), E0 * PI / W0, W0 > 0.);
  var Em = Ec;
  if (near) {
    let rm = A.x; let bm = A.y + (g - A.z) * rm * rm; var Es = vec3f(0.); var Ws = 0.;
    for (var y = 0; y < rm; y++) {
      for (var x = 0; x < rm; x++) {
        let tx = oct_texel((vec2f(f32(x), f32(y)) + .5) / f32(rm) * 2. - 1.);
        let c = max(dot(n, tx.xyz), 0.) * tx.w;
        Es += c * rad_unpack(g_rad[bm + y * rm + x]).rgb; Ws += c;
      }
    }
    Em = select(vec3f(0.), Es * PI / Ws, Ws > 0.);
  }
  let o = g * 5;
  irr_out[o] = vec4f(Ec, select(0., 1., map_d(g_pn[g].xyz) < .002));
  let s = 4. * PI / W1;
  irr_out[o + 1] = vec4f(E1 * s, Em.r);
  irr_out[o + 2] = vec4f(Ex * s, Em.g);
  irr_out[o + 3] = vec4f(Ey * s, Em.b);
  irr_out[o + 4] = vec4f(Ez * s, 1.);
}
