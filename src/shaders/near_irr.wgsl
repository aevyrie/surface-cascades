// Integration of a coarse probe (level >= 1), one workgroup per listed probe, into the same 5 vec4 as irradiance.wgsl:
// its near-field tile (near_field.wgsl, RN x RN directions) where a ray hit, and where none did the mean of the r/RN x
// r/RN texels of its merged radiance in that direction. The alpha of 1..3 holds the cosine irradiance of the merged
// radiance alone, at its own resolution and 0 where a ray hit; which rays hit is stored too (lookup.wgsl probe_blocked). A coarse probe integrates in every frame its merged radiance changes or its
// near field traces: from lod.rs's list, or from this frame's wake list (cascade.wgsl), whose count is in the list
// buffer itself at near.y - 1.
// Invocation li reads tile cell li and the merged texels inside it; the first five then sum one output each.
const RN: i32 = 8;
struct IrrU { list: vec4u, near: vec4u }   // list: offset, count; near.x = near base
@group(1) @binding(0) var<storage, read_write> irr_out: array<vec4f>;
@group(1) @binding(1) var<uniform> iu: IrrU;
@group(1) @binding(2) var<storage, read> work: array<u32>;
@group(1) @binding(3) var<storage, read> near_in: array<vec4f>;
var<workgroup> w_l: array<vec3f, 64>;   // per cell: radiance
var<workgroup> w_d: array<vec4f, 64>;   // direction, solid angle
var<workgroup> w_b: array<u32, 64>;     // 1 where its near ray hit, above the probe's horizon
var<workgroup> w_m: array<vec4f, 64>;   // cosine-weighted sum of its merged texels, and their weight

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wid.x + wid.y * nwg.x;
  var cnt = iu.list.y; if (iu.near.y != 0u) { cnt = min(work[iu.near.y - 1u], cnt); }
  let on = t < cnt;
  var g = 0; if (on) { g = i32(work[iu.list.x + t] >> 1u); }
  let n = g_pn[lvl.num.y + g].xyz;
  if (on) {
    let A = lvx.a[entry_of(g)]; let r = A.x; let b = max(r / RN, 1);
    let uv = vec2i(i32(li) % RN, i32(li) / RN);
    let base = A.y + (g - A.z) * r * r; let t0 = uv * b;
    var s = vec3f(0.); var m = vec4f(0.);
    for (var i = 0; i < b * b; i++) {
      let x = t0 + vec2i(i % b, i / b);
      let L = rad_unpack(g_rad[base + x.y * r + x.x]).rgb;
      let tx = oct_texel((vec2f(x) + .5) / f32(r) * 2. - 1.);
      s += L; m += max(dot(n, tx.xyz), 0.) * tx.w * vec4f(L, 1.);
    }
    let h = near_in[(g - i32(iu.near.x)) * RN * RN + i32(li)];
    w_l[li] = select(s / f32(b * b), h.rgb, h.a > 0.);
    w_d[li] = oct_texel((vec2f(uv) + .5) / f32(RN) * 2. - 1.);
    w_b[li] = select(0u, 1u, h.a > 0. && dot(n, w_d[li].xyz) > 0.);
    w_m[li] = select(m, vec4f(0., 0., 0., m.w), h.a > 0.);
  }
  workgroupBarrier();
  if (!on || li > 4u) { return; }
  // solid-angle weights, normalised as in irradiance.wgsl
  var S = vec3f(0.); var W = 0.; var M = vec4f(0.);
  for (var i = 0; i < 64; i++) {
    let d = w_d[i];
    var c = 1.; if (li == 0u) { c = max(dot(n, d.xyz), 0.); }
    W += c * d.w;
    if (li > 1u) { c = d[li - 2u]; }
    S += c * d.w * w_l[i]; M += w_m[i];
  }
  if (li == 0u) {   // lookup.wgsl probe_blocked
    var b = vec4u(0u); for (var i = 0u; i < 64u; i++) { b[i >> 4u] |= w_b[i] << (i & 15u); }
    irr_out[i32(arrayLength(&irr_out)) - lvl.num.y + g] = vec4f(b);
  }
  let o = g * 5;
  if (li == 0u) {
    irr_out[o] = vec4f(select(vec3f(0.), S * PI / W, W > 0.), probe_mark(irr_out[o].w, map_d(g_pn[g].xyz) < .002));
    return;
  }
  let Em = select(vec3f(0.), M.rgb * PI / M.w, M.w > 0.);
  var a = 1.; if (li < 4u) { a = Em[li - 1u]; }
  irr_out[o + i32(li)] = vec4f(S * 4. * PI / W, a);
}
