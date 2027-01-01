// Builds the lights' lists (light_map.wgsl) every frame: one thread per block writes its record. The
// world's record comes first, then the entries whose coarser one has its records already, a dispatch for each step of that
// chain (lights.rs ListPass), so a block tests only the lights that reach the coarser block around it. Where the lists'
// memory runs out a block takes that one's record: a light too many, never one too few.
struct BlockU {
  n: vec4u,                 // entries in this dispatch (0: the world's record), their blocks, first word of the lists' memory, its words
  e: array<vec4u, 15>,      // per entry: itself, its first block in the dispatch
}
// [0] words of the lists' memory taken, past the world's own n_lights(). From word 4 on a word per record, for light_sight.wgsl:
// SIGHT_KEEP where its lights all stay (the world's, one with a coarser block's record, one that a moving object
// touches: its surfaces are no probe's), else 0. Then, where the scene has more lights
// than slots, which lights each block's probes have seen since it came into its window (light_vis.wgsl rest_seen): per
// block a word for which place of the world it is, then a bit per light, kept in place as the window moves (modulo its
// blocks). A light unseen so far comes after all others in the order for the slots. That says nothing for sure (no
// probe may have looked yet, or stand where it shines), so it stays in the list.
@group(1) @binding(0) var<storage, read_write> used: array<atomic<u32>>;
@group(1) @binding(1) var<uniform> bu: BlockU;

// Whether light Q reaches the box about c with half side h: within its range, and in front of a rectangle's plane
fn reaches(Q: Light, c: vec3f, h: f32) -> bool {
  if (Q.kind == LIGHT_NONE) { return false; }
  if (Q.kind == LIGHT_SUN) { return true; }
  let d = max(abs(light_mid(Q) - c) - h, vec3f(0.));
  if (Q.range > 0. && dot(d, d) >= Q.range * Q.range) { return false; }
  if (Q.kind == LIGHT_SPHERE) { return true; }
  let a = cross(Q.e1, Q.e2);
  return dot(a, c - Q.p) + h * dot(abs(a), vec3f(1.)) > 0.;
}
// How strong it is there, to rank it among those that reach the block: its irradiance at the centre, at most that at h
// (the world's record, h 0: by its power)
fn strength(Q: Light, c: vec3f, h: f32) -> f32 {
  if (Q.kind == LIGHT_SUN) { return 1e30; }
  let v = light_mid(Q) - c; let area = select(length(cross(Q.e1, Q.e2)), PI * Q.r * Q.r, Q.kind == LIGHT_SPHERE);
  return light_lum(Q.col) * area / select(1., max(dot(v, v), h * h), h > 0.);
}
// where the lights that block b of entry e has seen are, emptied if it is new there; 0: nowhere, every light counts as seen
fn seen_at(e: i32, b: vec3i) -> u32 {
  if (n_lights() <= S_SLOTS) { return 0u; }
  let B = block_dims(e); let n = 1u + (n_lights() + 31u) / 32u;
  let w = (vec3i(round((lvx.d[e].xyz - lvl.bmin.xyz) / lvx.c[e].x)) - block_org(e)) / BLOCK + b; let m = ((w % B) + B) % B;
  let g = u32((lvx.o[e].w - lvx.st.w) / REC_WORDS - 1 + m.x + B.x * (m.y + B.y * m.z));
  let L = 5u + n_blocks() + g * n; let u = vec3u(w & vec3i(1023)); let key = u.x | (u.y << 10u) | (u.z << 20u) | 0x40000000u;
  if (atomicLoad(&used[L]) != key) { atomicStore(&used[L], key); for (var i = 1u; i < n; i++) { atomicStore(&used[L + i], 0u); } }
  return L;
}
fn unseen(L: u32, l: u32, Q: Light) -> bool {
  return L != 0u && !Q.moving && ((atomicLoad(&used[L + 1u + l / 32u]) >> (l & 31u)) & 1u) == 0u;
}
// whether a moving object's bounding sphere reaches the box about c with half side h
fn mover_near(c: vec3f, h: f32) -> bool {
  if (frame.static_lights.z != 0u) { return true; }   // (something moves that su.mv doesn't list)
  for (var i = 0u; i < min(su.mv_n.y, 32u); i++) {
    let S = su.mv[5u * i + 3u]; if (S.w < 0.) { continue; }
    let d = max(abs(S.xyz - c) - h, vec3f(0.)); let r = S.w + .05; if (dot(d, d) < r * r) { return true; }
  }
  return false;
}
fn sig_mix(x: u32) -> u32 { var h = x * 0x9E3779B1u; h = (h ^ (h >> 15u)) * 0x85EBCA77u; return h ^ (h >> 13u); }
// The i-th of the lights to test: g_lm's slots, then its list; for the world's record every light. NO_LIGHT: an empty slot
const NO_LIGHT: u32 = 0xffffffffu;
fn nth(i: u32, world: bool) -> u32 {
  if (world) { return i; }
  if (i >= S_SLOTS) { return rest_id(i - S_SLOTS) & 0xffffu; }
  return select(NO_LIGHT, slot_id(i), (g_lm.on & (1u << i)) != 0u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let t = flat_id(gid, nwg); if (t >= bu.n.y) { return; }
  let world = bu.n.x == 0u;
  // the block, its record, and the coarser block's, which has the lights to test
  var at = lvx.st.w; var c = vec3f(0.); var h = 0.; var L = 0u;
  if (!world) {
    var j = 0u; for (var i = 1u; i < bu.n.x; i++) { if (t >= bu.e[i].y) { j = i; } }
    let e = i32(bu.e[j].x); let i = i32(t - bu.e[j].y); let B = block_dims(e); let s = lvx.c[e].x;
    let b = vec3i(i % B.x, (i / B.x) % B.y, i / (B.x * B.y));
    at = lvx.o[e].w + REC_WORDS * i; L = seen_at(e, b);
    c = lvx.d[e].xyz + s * (vec3f(b * BLOCK - block_org(e)) + .5 * f32(BLOCK));
    // (half a cell more: a hit reads the probes of the cells beside its own)
    h = s * (.5 * f32(BLOCK) + .5);
    // (the world's, if this one lies in no coarser block whole)
    let up = coarser(e); var par = lvx.st.w;
    if (up >= 0) { let r = .49 * f32(BLOCK) * s; let a = block_of(up, c - r); if (a >= 0 && a == block_of(up, c + r)) { par = a; } }
    g_lm = map_at(par);
  }
  let sight = 4u + u32((at - lvx.st.w) / REC_WORDS);
  atomicStore(&used[sight], select(0u, SIGHT_KEEP, world || mover_near(c, h)));
  let n_from = select(S_SLOTS + g_lm.n, n_lights(), world);

  // the strongest, at most S_SLOTS: each its number, and 1 << 16 if it moves
  var id = array<u32, S_SLOTS>(); var w = array<f32, S_SLOTS>(); var n = 0u; var got = 0u;
  for (var i = 0u; i < n_from; i++) {
    let l = nth(i, world); if (l == NO_LIGHT) { continue; }
    let Q = light_at(l); if (Q.kind == LIGHT_NONE || (!world && !reaches(Q, c, h))) { continue; }
    var x = strength(Q, c, h); if (unseen(L, l, Q)) { x = min(x, 1e10) * 1e-20; }
    let v = l | select(0u, 0x10000u, Q.moving); got++;
    if (n < S_SLOTS) { id[n] = v; w[n] = x; n++; continue; }
    var k = 0u; for (var j = 1u; j < S_SLOTS; j++) { if (w[j] < w[k] || (w[j] == w[k] && (id[j] & 0xffffu) > (id[k] & 0xffffu))) { k = j; } }
    if (x > w[k] || (x == w[k] && l < (id[k] & 0xffffu))) { id[k] = v; w[k] = x; }
  }
  // the others' list
  let more = got - n; var list = bu.n.z; var n_seen = 0u;   // (those in sight first)
  if (more > 0u) {
    if (!world) {
      let o = n_lights() + atomicAdd(&used[0], more);
      if (o + more > bu.n.w) {
        for (var i = 0; i < REC_WORDS; i++) { if (i != REC_READ) { g_need[at + i] = g_need[g_lm.at + i]; } }
        atomicStore(&used[sight], SIGHT_KEEP); return;
      }
      list += o;
    }
    var o = list; var z = list + more;
    for (var i = 0u; i < n_from; i++) {
      let l = nth(i, world); if (l == NO_LIGHT) { continue; }
      var has = false; for (var j = 0u; j < n; j++) { if ((id[j] & 0xffffu) == l) { has = true; } }
      if (has || o >= z) { continue; }
      let Q = light_at(l); if (Q.kind == LIGHT_NONE || (!world && !reaches(Q, c, h))) { continue; }
      if (unseen(L, l, Q)) { z--; g_need[z] = l | REST_UNSEEN; } else { g_need[o] = l; o++; }
    }
    n_seen = o - list;
  }
  // the slots: each light's own (its number % S_SLOTS), the stronger of those that share it; then the others take free ones
  var own = array<u32, S_SLOTS>();   // the light in it: its place in id, plus 1
  var wait = 0u;
  for (var i = 0u; i < n; i++) {
    let s = (id[i] & 0xffffu) % S_SLOTS; let o = own[s];
    if (o == 0u) { own[s] = i + 1u; continue; }
    let k = o - 1u;
    if (w[i] > w[k] || (w[i] == w[k] && (id[i] & 0xffffu) < (id[k] & 0xffffu))) { own[s] = i + 1u; wait |= 1u << k; } else { wait |= 1u << i; }
  }
  for (var i = 0u; i < n; i++) {
    if ((wait & (1u << i)) == 0u) { continue; }
    var s = (id[i] & 0xffffu) % S_SLOTS;
    for (var j = 0u; j < S_SLOTS; j++) { if (own[s] == 0u) { break; } s = (s + 1u) % S_SLOTS; }
    own[s] = i + 1u;
  }
  var on = 0u; var moving = 0u; var sig = 0u; var odd = false;
  for (var k = 0u; k < ID_WORDS; k++) {
    var ids = 0u;
    for (var j = 0u; j < 2u; j++) {
      let s = 2u * k + j; if (s >= S_SLOTS) { break; }
      let o = own[s]; if (o == 0u) { continue; }
      let v = id[o - 1u]; on |= 1u << s; if (v >= 0x10000u) { moving |= 1u << s; }
      let x = (v & 0xffffu) ^ s; if (x == 0u) { continue; }
      ids |= x << (16u * j); sig += sig_mix((x << 8u) | s); odd = true;
    }
    g_need[at + REC_IDS + i32(k)] = ids;
  }
  if (odd && sig == 0u) { sig = 1u; }
  g_need[at] = on; g_need[at + 1] = sig; g_need[at + 2] = list; g_need[at + 3] = more; g_need[at + 4] = moving; g_need[at + 5] = L;
  g_need[at + REC_FULL] = on; g_need[at + REC_SEEN] = n_seen;
}
