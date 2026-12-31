// The light of every ray pass's hits. The passes trace, and leave their hits here; this one pipeline shades them all (GPU
// compilers inline every call: a pass that shades its own hits holds the whole of it, hit.wgsl hit_radiance), a thread per
// listed hit. A list: its length, the 256s of threads it takes (its indirect dispatch: that many times 4 workgroups), then
// its entries. hu.h.x, whose hits:
// - HIT_PROBE, the solver's (cascade, near field, mover cascade: hit_put.wgsl): an entry is the hit's place in the scratch;
// - HIT_NEAR, HIT_LOBE, the near trace's or the quarter-rate reflections' (view.wgsl view_hits): an entry is 16 times its
//   grid point plus which of its hits. The light goes in place of the hit's point, and `sum`, over the list of the points with
//   hits (16 times the point plus their number), adds a point's to its result.
// d: hit_put.wgsl Disp (z, w: the scratch, the list); of the view's: the points' list, -, 0, the hits' list.
// h: the kind, and of the view's the first point's result in hit_out (2 vec4s each: the light joins the first), vec4s per
// point in hits.
struct HitU { d: vec4u, h: vec4u }
@group(1) @binding(0) var<uniform> hu: HitU;
@group(1) @binding(1) var<storage, read_write> hits: array<u32>;
@group(1) @binding(2) var<storage, read_write> hit_out: array<vec4f>;
@group(1) @binding(3) var<storage, read> view_lists: array<u32>;   // the view's lists (the solver's are in hits)
const SCR_WORDS: u32 = 15u;   // = solver.rs SCR_WORDS
const HIT_CHANGED: u32 = 1u << 17u;   // cascade.wgsl
const HIT_WATCH: u32 = 1u << 18u;     // hit_put.wgsl
const HIT_MARK: u32 = 19u;
const HIT_HERE: u32 = 0xffffffffu;
fn word_f(o: u32) -> f32 { return bitcast<f32>(hits[o]); }
fn get3(o: u32) -> vec3f { return vec3f(word_f(o), word_f(o + 1u), word_f(o + 2u)); }

fn list(i: u32) -> u32 { if (hu.h.x == HIT_PROBE) { return hits[i]; } return view_lists[i]; }
fn list_at(wid: vec3u, li: u32) -> u32 { return 64u * (4u * wid.x + wid.y) + li; }
// a view's hit i of point k: its weight's word, its point's
fn hit_words(k: u32, i: u32) -> vec2u {
  let o = hu.d.z + 4u * hu.h.z * k;
  if (hu.h.x == HIT_NEAR) { let g = o + 20u * (i / 4u); return vec2u(g + i % 4u, g + 4u + 4u * (i % 4u)); }
  return vec2u(o + 2u * i, o + 4u + 4u * i);
}
fn put3(o: u32, v: vec3f) { hits[o] = bitcast<u32>(v.x); hits[o + 1u] = bitcast<u32>(v.y); hits[o + 2u] = bitcast<u32>(v.z); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = list_at(wid, li); if (i >= list(hu.d.w)) { return; }
  let e = list(hu.d.w + 2u + i);
  // the words of its weight, its point (where its light goes too) and the solver's flags, its direction, how far it lies
  // off its surface
  var w: u32; var q: u32; var fl = 0u; var rd: vec3f; var dq = 0.; var to = HIT_HERE;
  let kind = hu.h.x; g_fade = kind != HIT_PROBE; g_dark = (frame.direct & select(16u, 8u, kind == HIT_PROBE)) != 0u;
  if (kind == HIT_PROBE) {
    q = hu.d.z + e * SCR_WORDS; w = q + 4u; rd = get3(q + 7u); let l = length(rd); rd /= l; g_hit_gap = l - 1.; g_hit_dir = rd; to = hits[q + 11u];
    fl = hits[q + 3u]; g_watch = (fl & HIT_WATCH) != 0u; g_since = hits[q + 10u]; g_mark = (fl >> HIT_MARK) & 3u;
  } else {
    let a = hit_words(e >> 4u, e & 15u); w = a.x; q = a.y;
    if (kind == HIT_NEAR) { g_read = vec3f(READ_NEAR, (f32(e & 3u) + .5) / 4.); }
    rd = oct_dec(unpack2x16snorm(hits[q + 3u])); if (kind == HIT_LOBE) { dq = word_f(w + 1u); }
    g_mark = select(0u, 1u, frame.lod2.w > 0.);   // the probes the hits read, marked for the LOD as those the view pass reads
  }
  var wt = word_f(w); if (kind == HIT_LOBE) { g_hit_far = wt < 0.; wt = abs(wt); }   // (LobeHit)
  let L = wt * hit_radiance(get3(q), rd, dq, kind);
  if (to != HIT_HERE) { hit_out[to] += vec4f(L, 0.); return; }
  put3(q, L);
  if (g_creads > 0u) { hits[q + 3u] = fl | HIT_CHANGED; }
}

@compute @workgroup_size(64)
fn sum(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = list_at(wid, li); if (i >= view_lists[hu.d.x]) { return; }
  let e = view_lists[hu.d.x + 2u + i]; let k = e >> 4u; var L = vec3f(0.);
  for (var j = 0u; j < (e & 15u) + 1u; j++) { L += get3(hit_words(k, j).y); }
  hit_out[hu.h.y + 2u * k] += vec4f(L, 0.);
}
