// The hits the solver's ray passes leave to hit_shade.wgsl, in the scratch of their dispatch (in `work` from disp.d.z,
// SCR_WORDS per invocation, or per hit): 0-2 the hit's point, 4 its weight, 7-9 the ray's direction times 1 + how far
// apart it and its neighbours land there (ray_gap), 10 g_since, 11 where its light goes;
// of word 3 the bits HIT_WATCH (the pass counts reads of changed probes: g_watch) and from HIT_MARK g_mark. disp.d.w: the
// hits' list (hit_shade.wgsl): their count, the dispatch's size, then their places in the scratch. Their light, times the weight, replaces words 0-2 (HIT_HERE), or is added to a vec4 of
// the pass's output.
struct Disp { d: vec4u, h: vec4u }
const SCR_WORDS: u32 = 15u;   // = solver.rs SCR_WORDS
const HIT_WATCH: u32 = 1u << 18u;
const HIT_MARK: u32 = 19u;
const HIT_HERE: u32 = 0xffffffffu;
const HIT_NEXT: u32 = 0xffffffffu;
fn put3(o: u32, v: vec3f) { atomicStore(&work[o], bitcast<u32>(v.x)); atomicStore(&work[o + 1u], bitcast<u32>(v.y)); atomicStore(&work[o + 2u], bitcast<u32>(v.z)); }
// The distance between neighbouring rays of a map of r x r directions, at the hit q of one from P
fn ray_gap(P: vec3f, q: vec3f, r: u32) -> f32 { return 3.545 * length(q - P) / f32(r); }
// A hit at q along rd, weight w, its neighbours' `gap` away, for place `at` of the scratch (HIT_NEXT: the next free one, the hits then one after the other);
// flags: the pass's own bits of word 3
fn hit_put(at: u32, q: vec3f, rd: vec3f, w: f32, gap: f32, to: u32, flags: u32) {
  let i = atomicAdd(&work[disp.d.w], 1u);
  if (i % 256u == 0u) { atomicAdd(&work[disp.d.w + 1u], 1u); }
  let x = select(at, i, at == HIT_NEXT); let o = disp.d.z + x * SCR_WORDS;
  put3(o, q); put3(o + 7u, rd * (1. + gap));
  atomicStore(&work[o + 3u], flags | (g_mark << HIT_MARK) | select(0u, HIT_WATCH, g_watch));
  atomicStore(&work[o + 4u], bitcast<u32>(w)); atomicStore(&work[o + 10u], g_since); atomicStore(&work[o + 11u], to);
  atomicStore(&work[disp.d.w + 2u + i], x);
}
