// The light of every ray pass's hits. The passes trace, and leave their hits here; this one pipeline shades them all (GPU
// compilers inline every call: a pass that shades its own hits holds the whole of it, hit.wgsl hit_radiance). hu.h.x, whose:
// 0, the solver's (cascade, near field, mover cascade: hit_put.wgsl): dispatched over as many invocations as the pass that
// traced; those past the hits' count end at once. HIT_NEAR, HIT_LOBE, the near trace's or the quarter-rate reflections'
// (view.wgsl hits): a thread per hit a grid point can have (wid.z: which), in tiles of 8x8 points, leaves the light in place
// of the hit's point, and `sum` adds a point's to its result.
// d: hit_put.wgsl Disp; of the view's grid columns, rows, hits per point at most.
// h: the kind, and of the view's the first point's result in hit_out (2 vec4s each: the light joins the first; the
// second's x is 1e30 where there is none), vec4s per point in hits.
struct HitU { d: vec4u, h: vec4u }
@group(1) @binding(0) var<uniform> hu: HitU;
@group(1) @binding(1) var<storage, read_write> hits: array<u32>;
@group(1) @binding(2) var<storage, read_write> hit_out: array<vec4f>;
const SCR_WORDS: u32 = 12u;   // = solver.rs SCR_WORDS
const HIT_CHANGED: u32 = 1u << 17u;   // cascade.wgsl
const HIT_WATCH: u32 = 1u << 18u;     // hit_put.wgsl
const HIT_MARK: u32 = 19u;
const HIT_HERE: u32 = 0xffffffffu;
fn word_f(o: u32) -> f32 { return bitcast<f32>(hits[o]); }
fn get3(o: u32) -> vec3f { return vec3f(word_f(o), word_f(o + 1u), word_f(o + 2u)); }

// a view's hit i of the point whose hits start at o: its weight's word, its point's
fn hit_words(o: u32, i: u32) -> vec2u {
  if (hu.h.x == HIT_NEAR) { let g = o + 20u * (i / 4u); return vec2u(g + i % 4u, g + 4u + 4u * (i % 4u)); }
  return vec2u(o + 2u * i, o + 4u + 4u * i);
}
fn put3(o: u32, v: vec3f) { hits[o] = bitcast<u32>(v.x); hits[o + 1u] = bitcast<u32>(v.y); hits[o + 2u] = bitcast<u32>(v.z); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  // the words of its weight, its point (where its light goes too) and the solver's flags, its direction, how far it lies
  // off its surface
  var w: u32; var q: u32; var fl = 0u; var rd: vec3f; var dq = 0.; var to = HIT_HERE;
  let kind = hu.h.x;
  if (kind == HIT_PROBE) {
    let i = 64u * (wid.y * nwg.x + wid.x) + li;
    if (i >= hits[hu.d.w]) { return; }
    q = hu.d.z + hits[hu.d.w + 1u + i] * SCR_WORDS; w = q + 4u; rd = get3(q + 7u); to = hits[q + 11u];
    fl = hits[q + 3u]; g_watch = (fl & HIT_WATCH) != 0u; g_since = hits[q + 10u]; g_mark = (fl >> HIT_MARK) & 3u;
  } else {
    let g = 8u * wid.xy + vec2u(li % 8u, li / 8u); if (any(g >= hu.d.xy)) { return; }
    let k = g.y * hu.d.x + g.x;
    if (hit_out[hu.h.y + 2u * k + 1u].x > 1e29) { return; }
    let a = hit_words(4u * hu.h.z * k, wid.z); w = a.x; q = a.y; if (word_f(w) <= 0.) { return; }
    rd = oct_dec(unpack2x16snorm(hits[q + 3u])); if (kind == HIT_LOBE) { dq = word_f(w + 1u); }
    g_mark = select(0u, 1u, frame.lod2.w > 0.);   // the probes the hits read, marked for the LOD as those the view pass reads
  }
  let L = word_f(w) * hit_radiance(get3(q), rd, dq, kind);
  if (to != HIT_HERE) { hit_out[to] += vec4f(L, 0.); return; }
  put3(q, L);
  if (g_creads > 0u) { hits[q + 3u] = fl | HIT_CHANGED; }
}

@compute @workgroup_size(8, 8)
fn sum(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= hu.d.xy)) { return; }
  let k = gid.y * hu.d.x + gid.x; let to = hu.h.y + 2u * k;
  if (hit_out[to + 1u].x > 1e29) { return; }
  var L = vec3f(0.);
  for (var i = 0u; i < hu.d.z; i++) {
    let a = hit_words(4u * hu.h.z * k, i); if (word_f(a.x) <= 0.) { break; }
    L += get3(a.y);
  }
  hit_out[to] += vec4f(L, 0.);
}
