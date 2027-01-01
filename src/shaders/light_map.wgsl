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

// The lists: each level entry's window is cut into blocks of 4^3 cells, aligned to the world (to lvl.bmin, as the cells
// are), and each block has a record of the lights that reach it, in g_need behind the cell index. A light there has one of
// S_SLOTS slots, the bit or byte by which masks and factors know it, or, where more reach the block than there are slots,
// the others stand in a list and share one factor (slot REST): those that no probe of the block sees, then the
// faintest. A record's words: [0] the slots in use, [1] sig, a number that stands for which light each slot is for, [2]
// where its list starts in g_need, [3] the list's length, [4] the slots whose lights move, [5] where the block's seen lights
// are (light_lists.wgsl; 0: nowhere), [6] the slots that hold a light, those in the dark here too (light_sight.wgsl takes them out
// of [0]), [7] how many of the list, its first, a probe of the block sees, [8] the last frame that a probe in it or next to it was read, then the slots' lights, 16 bits each. Light i takes slot i % S_SLOTS unless a stronger one
// has it, and a slot without a light counts as that of the light of its number, so that most blocks agree; the lights are
// stored as what they differ by from that (xor), and sig is 0 where none does.
const BLOCK: i32 = 4;
const REC_IDS: i32 = 9;
const REC_FULL: i32 = 6;
const REC_SEEN: i32 = 7;
const REC_READ: i32 = 8;
const ID_WORDS: u32 = (S_SLOTS + 1u) / 2u;
const REC_WORDS: i32 = REC_IDS + i32(ID_WORDS);
struct LightMap { at: i32, on: u32, sig: u32, list: u32, n: u32, moving: u32 }
var<private> g_lm: LightMap;   // the record that the slots of the lights at hand refer to
fn map_at(at: i32) -> LightMap { return LightMap(at, g_need[at], g_need[at + 1], g_need[at + 2], g_need[at + 3], g_need[at + 4]); }
fn slot_id(s: u32) -> u32 {
  if (g_lm.sig == 0u) { return s; }
  return s ^ ((g_need[g_lm.at + REC_IDS + i32(s >> 1u)] >> (16u * (s & 1u))) & 0xffffu);
}
fn slot_light(s: u32) -> Light { return light_at(slot_id(s)); }
// the i-th light of the list: its number, and REST_UNSEEN where no probe of the block sees it
const REST_UNSEEN: u32 = 0x10000u;
fn rest_id(i: u32) -> u32 { return g_need[g_lm.list + i]; }
fn rest_light(i: u32) -> Light { return light_at(rest_id(i) & 0xffffu); }
// a march to a light of the list found it in sight (light_vis.wgsl has its own; to the others it is nothing)
fn rest_seen(id: u32) {}
// how many blocks entry e's window touches along each axis, and how far its first cell lies into its first block
fn block_dims(e: i32) -> vec3i { return (lvx.b[e].xyz + 2 * BLOCK - 2) / BLOCK; }
fn block_org(e: i32) -> vec3i { return vec3i(round((lvx.d[e].xyz - lvl.bmin.xyz) / lvx.c[e].x)) & vec3i(BLOCK - 1); }
// the blocks of all entries
fn n_blocks() -> u32 {
  let e = lvl.num.x - 1; let B = block_dims(e); return u32((lvx.o[e].w - lvx.st.w) / REC_WORDS - 1 + B.x * B.y * B.z);
}
const SIGHT_KEEP: u32 = 0x80000000u;   // light_lists.wgsl `used`
// the record of the block of entry e that holds p; -1: p is outside its window
fn block_of(e: i32, p: vec3f) -> i32 {
  let c = vec3i(floor((p - lvx.d[e].xyz) / lvx.c[e].x));
  if (any(c < vec3i(0)) || any(c >= lvx.b[e].xyz)) { return -1; }
  let b = (c + block_org(e)) / BLOCK; let B = block_dims(e);
  return lvx.o[e].w + REC_WORDS * (b.x + B.x * (b.y + B.y * b.z));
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
  if (n_lights() <= S_SLOTS) { return 0u; }   // (each has its own slot everywhere)
  let at = light_block(p, 0.); return odd_slots(g_need[at + 1], at + REC_IDS);
}
fn odd_probe(k: i32) -> u32 {
  if (n_lights() <= S_SLOTS) { return 0u; }
  return odd_slots(g_need[vis_at(k, VIS_SIG)], vis_at(k, VIS_IDS));
}
