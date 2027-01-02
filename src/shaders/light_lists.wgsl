// The lights that reach each block of the world (light_map.wgsl), kept from frame to frame: a thread per block of the nodes
// that light_walk.wgsl listed looks whether its block came into the window, whether a light that changed reaches it or did, and
// whether its probes found one in sight for the first time; only then it ranks its lights anew. Then it takes those out that none of
// its probes sees (light_sight.wgsl), by the factors of the last frame.
// Record 0 is the world's, which every light reaches.
//
// Per record it keeps in `used` (light_used.wgsl used_at) which place of the world it is for, whether its probes found a light in
// sight since it was made (SIGHT_NEW), and two masks with a bit per light: those that reach the block, and those of
// them that its probes have seen since it came into the window (light_vis.wgsl rest_seen). A light unseen so far comes after
// all others in the order for the slots.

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
fn sig_mix(x: u32) -> u32 { var h = x * 0x9E3779B1u; h = (h ^ (h >> 15u)) * 0x85EBCA77u; return h ^ (h >> 13u); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let node = atomicLoad(&used[node_list() + wid.x]); let world = node == THE_WORLD; if (world && li != 0u) { return; }
  // the block: its entry, its place among that one's, its place in the world (key), its box
  var at = lvx.st.w; var c = vec3f(0.); var h = 0.; var key = 1u; var e = 0; var m0 = vec3i(0);
  if (!world) {
    let T = node_unpack(node); e = T.w; m0 = node_block(T.xyz, li); if (any(m0 >= block_dims(e))) { return; }
    at = rec_at(e, m0); let b = block_here(e, m0); let s = lvx.c[e].x;
    let w = (vec3i(round((lvx.d[e].xyz - lvl.bmin.xyz) / s)) - block_org(e)) / BLOCK + b;
    let u = vec3u(w & vec3i(1023)); key = u.x | (u.y << 10u) | (u.z << 20u) | 0x40000000u;
    c = lvx.d[e].xyz + s * (vec3f(b * BLOCK - block_org(e)) + .5 * f32(BLOCK));
    // (half a cell more: a hit reads the probes of the cells beside its own)
    h = s * (.5 * f32(BLOCK) + .5);
  }
  let U = used_at(at); let mw = mask_words();
  var dirty = atomicLoad(&used[U + 1u]) != 0u; if (dirty) { atomicStore(&used[U + 1u], 0u); }
  let other = atomicLoad(&used[U]) != key; let F = u32(frame.sun_col.w);
  var since = select(g_need[at + REC_SINCE], 0u, other); var moved = select(g_need[at + REC_MOVED], 0u, other);
  if (other || every()) {
    atomicStore(&used[U], key); dirty = true;
    for (var w = 0u; w < mw; w++) {
      var m = 0u;
      for (var b = 0u; b < 32u; b++) { let l = 32u * w + b; if (l >= n_lights()) { break; }
        let Q = light_at(l); if (!world && !reaches(Q, c, h)) { continue; }
        m |= 1u << b; since = max(since, light_since(l)); if (Q.moving) { moved = F; }
      }
      atomicStore(&used[U + 2u + w], m); if (other) { atomicStore(&used[U + 2u + mw + w], 0u); }
    }
  } else {
    for (var j = 0u; j < n_changed(); j++) {
      let l = atomicLoad(&used[WAS_AT + WAS * j]); let w = U + 2u + l / 32u; let b = 1u << (l & 31u);
      let was = (atomicLoad(&used[w]) & b) != 0u; let Q = light_at(l); let now = world || reaches(Q, c, h); if (!was && !now) { continue; }
      dirty = true; if (Q.moving) { moved = F; }
      if (now) { atomicOr(&used[w], b); since = max(since, light_since(l)); } else { atomicAnd(&used[w], ~b); }
    }
  }
  if (dirty) { g_need[at + REC_SINCE] = since; g_need[at + REC_MOVED] = moved; rank(at, c, h); }
  if (!world) { sight(e, m0, at, dirty); }
}

// Makes the record at `at` from the lights that reach its box (c, h; h 0: the world)
fn rank(at: i32, c: vec3f, h: f32) {
  let U = used_at(at); let mw = mask_words(); let world = h == 0.;
  // the strongest, at most S_SLOTS: each its number, and 1 << 16 if it moves; k: the weakest of them, once all are taken
  var id = array<u32, S_SLOTS>(); var str = array<f32, S_SLOTS>(); var n = 0u; var got = 0u; var k = 0u;
  for (var w = 0u; w < mw; w++) {
    let seen = select(atomicLoad(&used[U + 2u + mw + w]), 0xffffffffu, world || !CROWDED);
    for (var m = atomicLoad(&used[U + 2u + w]); m != 0u; m &= m - 1u) {
      let b = firstTrailingBit(m); let l = 32u * w + b; let Q = light_at(l); if (Q.kind == LIGHT_NONE) { continue; }
      var x = strength(Q, c, h); if (!Q.moving && ((seen >> b) & 1u) == 0u) { x = min(x, 1e10) * 1e-20; }
      let v = l | select(0u, 0x10000u, Q.moving); got++;
      if (n < S_SLOTS) { id[n] = v; str[n] = x; n++; if (n < S_SLOTS) { continue; } }
      else if (x > str[k] || (x == str[k] && l < (id[k] & 0xffffu))) { id[k] = v; str[k] = x; }
      else { continue; }
      k = 0u; for (var j = 1u; j < S_SLOTS; j++) { if (str[j] < str[k] || (str[j] == str[k] && (id[j] & 0xffffu) > (id[k] & 0xffffu))) { k = j; } }
    }
  }
  // the others' mask, from its first word with one to its last
  let more = got - n; let list = rest_at(at); var lo = mw; var hi = 0u;
  if (more > 0u) {
    for (var w = 0u; w < mw; w++) {
      var m = atomicLoad(&used[U + 2u + w]);
      for (var j = 0u; j < n; j++) { let l = id[j] & 0xffffu; if (l / 32u == w) { m &= ~(1u << (l & 31u)); } }
      // (a light that is off has its bit in the world's)
      if (world) { for (var o = m; o != 0u; o &= o - 1u) { let b = firstTrailingBit(o); if (light_at(32u * w + b).kind == LIGHT_NONE) { m &= ~(1u << b); } } }
      g_need[list + w] = m; if (m != 0u) { lo = min(lo, w); hi = w + 1u; }
    }
  }
  // the slots: each light's own (its number % S_SLOTS), the stronger of those that share it; then the others take free ones
  var own = array<u32, S_SLOTS>();   // the light in it: its place in id, plus 1
  var wait = 0u;
  for (var i = 0u; i < n; i++) {
    let s = (id[i] & 0xffffu) % S_SLOTS; let o = own[s];
    if (o == 0u) { own[s] = i + 1u; continue; }
    let q = o - 1u;
    if (str[i] > str[q] || (str[i] == str[q] && (id[i] & 0xffffu) < (id[q] & 0xffffu))) { own[s] = i + 1u; wait |= 1u << q; } else { wait |= 1u << i; }
  }
  for (var i = 0u; i < n; i++) {
    if ((wait & (1u << i)) == 0u) { continue; }
    var s = (id[i] & 0xffffu) % S_SLOTS;
    for (var j = 0u; j < S_SLOTS; j++) { if (own[s] == 0u) { break; } s = (s + 1u) % S_SLOTS; }
    own[s] = i + 1u;
  }
  var on = 0u; var moving = 0u; var sig = 0u; var odd = false;
  for (var q = 0u; q < ID_WORDS; q++) {
    var ids = 0u;
    for (var j = 0u; j < 2u; j++) {
      let s = 2u * q + j; if (s >= S_SLOTS) { break; }
      let o = own[s]; if (o == 0u) { continue; }
      let v = id[o - 1u]; on |= 1u << s; if (v >= 0x10000u) { moving |= 1u << s; }
      let x = (v & 0xffffu) ^ s; if (x == 0u) { continue; }
      ids |= x << (16u * j); sig += sig_mix((x << 8u) | s); odd = true;
    }
    g_need[at + REC_IDS + i32(q)] = ids;
  }
  if (odd && sig == 0u) { sig = 1u; }
  g_need[at] = on; g_need[at + 1] = sig; g_need[at + 2] = list; g_need[at + 3] = more; g_need[at + 4] = moving; g_need[at + 5] = U;
  g_need[at + REC_FULL] = on; g_need[at + REC_MORE] = more; g_need[at + REC_SPAN] = lo | (hi << 16u);
}
