// Integration of a coarse probe (level >= 1), one workgroup per listed probe, into the same 5 vec4 as irradiance.wgsl:
// its near-field tile (near_field.wgsl, RN x RN directions) where a ray hit, and where none did the mean of the r/RN x
// r/RN texels of its merged radiance in that direction, plus the emitters' (hit.wgsl emit_texel). The words w of 2..4 hold the cosine irradiance of the
// merged radiance alone, at its own resolution. A coarse probe integrates in every frame its merged radiance changes or its
// near field traces: the schedule lists it (schedule.wgsl, cascade.wgsl integrate), with the count in the list's
// buffer itself at near.y - 1.
// Invocation li reads tile cell li and the merged texels inside it; the first five then sum one output each.
const RN: i32 = 8;
struct IrrU { list: vec4u, near: vec4u }   // list: offset, count; near.x = near base
@group(1) @binding(0) var<storage, read_write> irr_out: array<vec4u>;
@group(1) @binding(1) var<uniform> iu: IrrU;
@group(1) @binding(2) var<storage, read> work: array<u32>;
@group(1) @binding(3) var<storage, read> near_in: array<vec4f>;
var<workgroup> w_l: array<vec3f, 64>;   // per cell: radiance
var<workgroup> w_d: array<vec4f, 64>;   // direction, solid angle
var<workgroup> w_t: vec2u;              // the probe's mark and its last update's time, before this one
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
    w_l[li] = h.rgb + select(s / f32(b * b), vec3f(0.), h.a > 0.);
    w_d[li] = oct_texel((vec2f(uv) + .5) / f32(RN) * 2. - 1.);
    w_m[li] = m;
  }
  if (on && li == 0u) { w_t = vec2u(irr_out[g * 5].w, irr_out[g * 5 + 1].w); }
  workgroupBarrier(); storageBarrier();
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
  let o = g * 5 + i32(li); let q = irr_out[o];
  let was = w_t.x; let k = ease_at(w_t.y); let kv = share_ease(was, k); let first = was >= MARK_BURIED;   // as in irradiance.wgsl
  let V = select(S * 4. * PI / W, select(vec3f(0.), S * PI / W, W > 0.), li == 0u);
  var w = 0u;
  if (li == 0u) { w = probe_mark(was, k, map_d(g_pn[g].xyz) < .002, probe_miss(g)); }
  else if (li == 1u) { w = ease_stamp(w_t.y); }
  else {
    let em = clamp(select(vec3f(0.), M.rgb * PI / M.w, M.w > 0.), vec3f(0.), vec3f(65504.))[li - 2u];
    w = pack2x16float(vec2f(em, select(pd_w(q, kv), em, first)));
  }
  // light that what its near field holds changed is a change its readers have to see (cascade.wgsl marks the slices')
  if (li == 1u && frame.lod2.w > 0.) {
    let at = 4 * g + 3; let a = bitcast<f32>(g_need[at]); let b = dot(V, vec3f(.2126, .7152, .0722));
    // (a probe that waits for its first update stays marked so)
    if (g_need[at] != 1u && abs(a - b) > CHANGE_REL * max(a, b)) { g_need[at] = bitcast<u32>(b); g_need[at - 1] = u32(frame.lod2.w); }
  }
  irr_out[o] = pd_pack(V, select(pd_at(q, kv), V, first), w);
}
