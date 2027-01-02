// Per-probe integration for every level, 5 vec4 per global probe:
// 0 cosine irradiance about the probe normal, 1 ΣL dω, 2..4 ΣL d.xyz dω (L1 SH). (group 0 binds a dummy for g_irr.)
// The w of 0 is the probe's mark (common.wgsl), MARK_BURIED for a buried probe, whose rays start inside something: a moving object (a closed door over the
// floor's probes), or static solid (a probe snapped where a partition's end runs into a wall). Lookups
// skip it (probe_w). It is decided whenever the probe integrates, by the distance at which a ray has hit (trace), and
// a probe a mover reaches updates in the frame the mover moves. Of any other probe it is how much of its light is missing
// (lookup.wgsl probe_miss), now and as last shown, between which what the eye reads moves (probe_in).
// Each goes with what was shown of it when this update came (common.wgsl pd_pack), and 2..4 with the cosine irradiance
// of the merged radiance alone ([start, inf): what the pixel's near trace merges with, near_open in lookup.wgsl), here that of slot 0; a coarse probe, whose slot 0 holds its near field
// too, integrates in near_irr.wgsl.
// LOD: integrate only the listed probes (list.z = 1). The schedule's list (cascade.wgsl integrate) has its count in
// its buffer itself, at near.y - 1 (at most list.y).
struct IrrU { list: vec4u, near: vec4u }   // list: offset, count, use list (else every probe from offset on)
@group(1) @binding(0) var<storage, read_write> irr_out: array<vec4u>;
@group(1) @binding(1) var<uniform> iu: IrrU;
@group(1) @binding(2) var<storage, read> work: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  var g = i32(flat_id(gid, nwg));
  if (iu.list.z != 0u) {
    var cnt = iu.list.y; if (iu.near.y != 0u) { cnt = min(work[iu.near.y - 1u], cnt); }
    if (u32(g) >= cnt) { return; }
    g = i32(work[iu.list.x + u32(g)] >> 1u);
  } else { g += i32(iu.list.x); if (g >= lvl.num.y) { return; } }
  let lv = entry_of(g);
  let A = lvx.a[lv]; let r = A.x; let base = A.y + (g - A.z) * r * r;
  let n = g_pn[lvl.num.y + g].xyz;
  // level-0 texels hold their merged radiance cosine-weighted about n (cascade.wgsl): their weight is the texel's
  // mean cosine, so slot 0 is the cosine integral at the parents' resolution
  let lv0 = lv % lvx.st.x == 0;
  // Octahedral texels are not equal-area: weight by texel solid angle (oct_texel) and normalise so a uniform field
  // integrates exactly (slot 0: E = π × cosine-weighted mean radiance; the weighted directions sum to zero, so it
  // has no spurious band-1 term either).
  var E0 = vec3f(0.); var E1 = vec3f(0.); var Ex = vec3f(0.); var Ey = vec3f(0.); var Ez = vec3f(0.);
  var W0 = 0.; var W1 = 0.;
  for (var y = 0; y < r; y++) {
    for (var x = 0; x < r; x++) {
      let e = (vec2f(f32(x), f32(y)) + .5) / f32(r) * 2. - 1.;
      let tx = oct_texel(e); let d = tx.xyz; let om = tx.w;
      let L = rad_unpack(g_rad[base + y * r + x]).rgb * om;
      let c = select(max(dot(n, d), 0.), texel_cos(e, r, n), lv0);
      E0 += L * c; W0 += c * om;
      E1 += L; Ex += L * d.x; Ey += L * d.y; Ez += L * d.z; W1 += om;
    }
  }
  let Ec = select(vec3f(0.), E0 * PI / W0, W0 > 0.);
  let o = g * 5;
  // (what was no probe, or had no light, starts with this one's: probe_in brings it in)
  let was = irr_out[o].w; let t = irr_out[o + 1].w; let k = ease_at(t); let kv = share_ease(was, k); let first = was >= MARK_BURIED;
  let s = 4. * PI / W1;
  var V = array<vec3f, 5>(Ec, E1 * s, Ex * s, Ey * s, Ez * s);
  let em = clamp(Ec, vec3f(0.), vec3f(65504.));
  for (var i = 0; i < 5; i++) {
    let q = irr_out[o + i];
    var w = 0u;
    if (i == 0) { w = probe_mark(was, k, map_d(g_pn[g].xyz) < .002, probe_miss(g)); }
    else if (i == 1) { w = ease_stamp(t); }
    else { w = pack2x16float(vec2f(em[i - 2], select(pd_w(q, kv), em[i - 2], first))); }
    irr_out[o + i] = pd_pack(V[i], select(pd_at(q, kv), V[i], first), w);
  }
}
