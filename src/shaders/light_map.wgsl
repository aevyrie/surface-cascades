// The lights, and which of them reach a place (src/lights.rs; light_lists.wgsl builds the lists each frame).
// The table of lights lies in g_pn, behind the small glowing solids' records: lvl.a[0].z of them, four vec4f each. A light
// keeps its number, its place in the table. Its range is a property of its own (scenes/mod.rs): its light fades to
// nothing there (light_window), so what lies beyond needs no account of it, and the lists leave it out.
const LIGHT_NONE: u32 = 0u;
const LIGHT_SPHERE: u32 = 1u;
const LIGHT_SUN: u32 = 2u;
const LIGHT_RECT: u32 = 3u;
// p: a sphere's centre, the direction to the sun, a rectangle's corner. r: a sphere's radius, the tangent of the sun's angular
// radius. e1, e2: a rectangle's edges (it emits toward e1 x e2). col: radiance, the sun's irradiance. moving: it moved lately
// (lights.rs DYN_HOLD)
struct Light { p: vec3f, kind: u32, e1: vec3f, range: f32, e2: vec3f, moving: bool, col: vec3f, r: f32 }
fn n_lights() -> u32 { return u32(lvl.a[0].z); }
fn light_at(id: u32) -> Light {
  let o = i32(lvl.bmin.w) + 4 * (i32(lvl.bmax.w) + i32(id));
  let a = g_pn[o]; let b = g_pn[o + 1]; let c = g_pn[o + 2]; let d = g_pn[o + 3];
  return Light(a.xyz, u32(a.w), b.xyz, b.w, c.xyz, c.w > 0., d.xyz, d.w);
}
// the frame since which light id has stood still (lights.rs Lamps::step; 0: it always has, or it moves)
fn light_since(id: u32) -> u32 { return u32(max(-g_pn[i32(lvl.bmin.w) + 4 * (i32(lvl.bmax.w) + i32(id)) + 2].w, 0.)); }
// the middle of a sphere or a rectangle
fn light_mid(Q: Light) -> vec3f { return Q.p + .5 * (Q.e1 + Q.e2); }
// The share of its light that a light keeps at distance d from its middle: 0 from its range on (range 0: it has none), by
// bevy_pbr's window (getDistanceAttenuation)
fn light_window(Q: Light, d: f32) -> f32 {
  if (Q.range <= 0.) { return 1.; }
  let x = d / Q.range; let w = saturate(1. - x * x * x * x); return w * w;
}
// light Q ends before every point within rho of P (its range)
fn light_ends(P: vec3f, rho: f32, Q: Light) -> bool {
  return Q.range > 0. && length(light_mid(Q) - P) - rho >= Q.range;
}
fn light_lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }

// Each block of a level entry's window (blocks.wgsl) has a record of the lights that reach it, in g_need behind the cell index, in
// place as the window moves and kept from frame to frame (light_lists.wgsl). A light there has one of
// S_SLOTS slots, the bit or byte by which masks and factors know it, or, where more reach the block than there are slots,
// the others stand in a mask, a bit per light, and share one factor (slot REST): those that no probe of the block sees, then the
// faintest. A record's words: [0] the slots in use, [1] sig, a number that stands for which light each slot is for, [2]
// where its mask of the others is in g_need, [3] how many they are; these for what reads lights, without those that no probe of the
// block sees (light_sight.wgsl). [4] the slots whose lights move, [5] where the block's words in light_lists.wgsl `used` are, [6]
// and [7] as [0] and [3], but with all that reach it, for the probes' marches, [8] the last frame that a probe in it or next to
// it was read, [9] the first word of the mask that isn't 0, and the one past the last (16 bits each),
// [10] the last frame that a light which reaches it came to rest, and [11] that one which reaches it or did moved: by these a probe of
// the block knows whether the factors it has still hold (light_vis.wgsl vis_need),
// then the slots' lights, 16 bits each, and the numbers of the others in sight, if they are no more than REST_NEAR: [2] is REST_LIST
// then, and no mask is read. Light i takes slot i % S_SLOTS unless a stronger one
// has it, and a slot without a light counts as that of the light of its number, so that most blocks agree; the lights are
// stored as what they differ by from that (xor), and sig is 0 where none does. Behind the records come the masks, two per record: of all
// the others, and of those in sight.
const REC_SINCE: i32 = 10;
const REC_MOVED: i32 = 11;
const REC_IDS: i32 = 12;
const REC_FULL: i32 = 6;
const REC_MORE: i32 = 7;
const REC_READ: i32 = 8;
const REC_SPAN: i32 = 9;
const ID_WORDS: u32 = (S_SLOTS + 1u) / 2u;
const REST_NEAR: u32 = 16u;
const REST_LIST: u32 = 0xffffffffu;
const REC_NEAR: i32 = REC_IDS + i32(ID_WORDS);
const REC_WORDS: i32 = REC_NEAR + i32(REST_NEAR / 2u);
struct LightMap { at: i32, on: u32, sig: u32, list: u32, n: u32, moving: u32 }
var<private> g_lm: LightMap;   // the record that the slots of the lights at hand refer to
fn map_at(at: i32) -> LightMap {
  if (!CROWDED) { return LightMap(at, g_need[at], 0u, 0u, 0u, g_need[at + 4]); }
  return LightMap(at, g_need[at], g_need[at + 1], g_need[at + 2], g_need[at + 3], g_need[at + 4]);
}
// how many lights lie past the slots
fn rest_n() -> u32 { if (!CROWDED) { return 0u; } return g_lm.n; }
// with the lights that no probe sees
fn map_full(at: i32) -> LightMap { return LightMap(at, g_need[at + REC_FULL], g_need[at + 1], rest_at(at), g_need[at + REC_MORE], g_need[at + 4]); }
fn slot_id(s: u32) -> u32 {
  if (!CROWDED || g_lm.sig == 0u) { return s; }
  return s ^ ((g_need[g_lm.at + REC_IDS + i32(s >> 1u)] >> (16u * (s & 1u))) & 0xffffu);
}
fn slot_light(s: u32) -> Light { return light_at(slot_id(s)); }
// the record of block b of entry e's window
fn block_rec(e: i32, b: vec3i) -> i32 {
  let w = b + block_first(e); return rec_at(e, select(w, w - block_dims(e), w >= block_dims(e)));
}
// of the block at place m (blocks.wgsl) of entry e; and the block whose record is at `at`: its place, its entry
fn rec_at(e: i32, m: vec3i) -> i32 { let B = block_dims(e); return lvx.o[e].w + REC_WORDS * (m.x + B.x * (m.y + B.y * m.z)); }
fn rec_block(at: i32) -> vec4i {
  var e = 0; for (var j = 1; j < lvl.num.x; j++) { if (at >= lvx.o[j].w) { e = j; } }
  let i = (at - lvx.o[e].w) / REC_WORDS; let B = block_dims(e); return vec4i(i % B.x, (i / B.x) % B.y, i / (B.x * B.y), e);
}
// the blocks of all entries, and the records' masks: their words, and one record's
fn n_blocks() -> u32 {
  let e = lvl.num.x - 1; let B = block_dims(e); return u32((lvx.o[e].w - lvx.st.w) / REC_WORDS - 1 + B.x * B.y * B.z);
}
fn mask_words() -> u32 { return (n_lights() + 31u) / 32u; }
fn rest_at(at: i32) -> u32 {
  let i = u32((at - lvx.st.w) / REC_WORDS); return u32(lvx.st.w) + u32(REC_WORDS) * (1u + n_blocks()) + 2u * mask_words() * i;
}
// The lights past the slots (g_lm.n of them), one after the other: NO_LIGHT after the last
const NO_LIGHT: u32 = 0xffffffffu;
var<private> g_rest_w: u32; var<private> g_rest_end: u32; var<private> g_rest_m: u32;
var<private> g_rest_one: u32 = NO_LIGHT;   // a light to visit alone
var<private> g_rest_i: u32;                // those visited
fn rest_begin(on: bool) {
  g_rest_w = 0u; g_rest_end = 0u; g_rest_m = 0u; g_rest_i = 0u; if (!on || rest_n() == 0u) { return; }
  if (g_lm.list == REST_LIST) { g_rest_end = g_lm.n; return; }
  let s = g_need[g_lm.at + REC_SPAN]; g_rest_w = s & 0xffffu; g_rest_end = s >> 16u; g_rest_m = g_need[g_lm.list + g_rest_w];
}
fn rest_next() -> u32 {
  if (!CROWDED) { return NO_LIGHT; }
  g_rest_i++; if (g_rest_one != NO_LIGHT) { return select(NO_LIGHT, g_rest_one, g_rest_i == 1u); }
  if (g_lm.list == REST_LIST) {
    if (g_rest_w >= g_rest_end) { return NO_LIGHT; }
    let i = g_rest_w; g_rest_w++; return (g_need[g_lm.at + REC_NEAR + i32(i >> 1u)] >> (16u * (i & 1u))) & 0xffffu;
  }
  while (g_rest_m == 0u) {
    g_rest_w++; if (g_rest_w >= g_rest_end) { g_rest_w = g_rest_end; return NO_LIGHT; }
    g_rest_m = g_need[g_lm.list + g_rest_w];
  }
  let b = firstTrailingBit(g_rest_m); g_rest_m &= g_rest_m - 1u; return 32u * g_rest_w + b;
}
// a march to light id found it in sight; whether none of the block's has; the factor of the one visited
// (light_vis.wgsl has its own; to the others the first two say nothing)
fn rest_seen(id: u32) {}
fn rest_unseen(id: u32) -> bool { return false; }
fn rest_factor() -> f32 { return factor(g_vis_in, REST); }
// light_lists.wgsl `used`, a record's second word: a light came in sight of the block for the first time
const SIGHT_NEW: u32 = 1u;
// the record of the block of entry e that holds p; -1: p is outside its window
fn block_of(e: i32, p: vec3f) -> i32 {
  let c = vec3i(floor((p - lvx.d[e].xyz) / lvx.c[e].x));
  if (any(c < vec3i(0)) || any(c >= lvx.b[e].xyz)) { return -1; }
  return block_rec(e, (c + block_org(e)) / BLOCK);
}
// The record at p from entry e0 on, the first that holds it with cells of at least s; that of the whole world past the last
fn block_from(e0: i32, p: vec3f, s: f32) -> i32 {
  var e = e0;
  for (var i = 0; i < lvl.num.x; i++) {
    if (e < 0) { break; }
    if (lvx.c[e].x >= s) { let b = block_of(e, p); if (b >= 0) { return b; } }
    e = coarser(e);
  }
  return lvx.st.w;
}
fn light_block(p: vec3f, s: f32) -> i32 { return block_from(i32(ring_pick(p).x) * nls(), p, s); }
fn light_map(p: vec3f) -> LightMap { return map_at(light_block(p, 0.)); }
// The slots that stand for other lights at hand (g_lm) than in the lights stored at `ids`, whose sig is sg
fn odd_slots(sg: u32, ids: i32) -> u32 {
  if (sg == g_lm.sig) { return 0u; }
  var m = 0u;
  for (var w = 0u; w < ID_WORDS; w++) {
    let x = select(0u, g_need[ids + i32(w)], sg != 0u) ^ select(0u, g_need[g_lm.at + REC_IDS + i32(w)], g_lm.sig != 0u);
    m |= (select(0u, 1u, (x & 0xffffu) != 0u) | select(0u, 2u, (x >> 16u) != 0u)) << (2u * w);
  }
  return m;
}
// the same for a point's record, and for what probe k keeps
fn odd_at(p: vec3f) -> u32 {
  if (!CROWDED) { return 0u; }   // (each has its own slot everywhere)
  let at = light_block(p, 0.); return odd_slots(g_need[at + 1], at + REC_IDS);
}
fn odd_probe(k: i32) -> u32 {
  if (!CROWDED) { return 0u; }
  return odd_slots(g_need[vis_at(k, VIS_SIG)], vis_at(k, VIS_IDS));
}
