// Which of a block's lights no probe in it sees, after the probes' shadow factors (light_vis.wgsl): they leave
// what its record (light_map.wgsl) gives to whatever reads lights. The probes' own marches test them all. A probe sees a light where the
// static field alone leaves some of it: what moves only adds
// shadow, so nothing that moves brings a light back into view. A light stays in the record if it moves, if a
// probe in the block hasn't tested it since the lights last changed, if there is no probe there, and if a moving object
// touches the block. A thread per block of the nodes that light_walk.wgsl listed, which leaves alone those without a mark (light_used.wgsl).

// the slot that light id had at probe k; REST: none
fn slot_at(k: i32, id: u32) -> u32 {
  let same = g_need[vis_at(k, VIS_SIG)] == 0u; var s = REST;
  for (var j = 0u; j < S_SLOTS; j++) {
    let x = select((g_need[vis_at(k, VIS_IDS + i32(j >> 1u))] >> (16u * (j & 1u))) & 0xffffu, 0u, same);
    if ((j ^ x) == id) { s = j; }
  }
  return s;
}
// whether a moving object's bounding sphere reaches the block of entry e whose first cell is c0
fn mover_near(e: i32, c0: vec3i) -> bool {
  let h = .5 * f32(BLOCK) * lvx.c[e].x; let c = lvx.d[e].xyz + lvx.c[e].x * vec3f(c0) + h;
  for (var j = 0u; j < su.mv_n.y; j++) {
    let S = su.mv[5u * j + 3u]; if (S.w < 0.) { continue; }
    let d = max(abs(S.xyz - c) - h, vec3f(0.)); let r = S.w + MOVER_PAST; if (dot(d, d) < r * r) { return true; }
  }
  return false;
}

const S_ANY: u32 = 1u << 30u;    // a probe is in the block
const S_REST: u32 = 1u << 29u;   // one hasn't tested the lights past the slots
// What the probes in the block and in the cells around it say of its lights (g_lm: all of them): the slots that one sees or, in the
// block, hasn't tested
fn asked(e: i32, c0: vec3i) -> u32 {
  var v = 0u; let want = g_lm.on & ~g_lm.moving; let rho = 2. * lvx.c[e].x; let side = BLOCK + 2;
  for (var i = 0; i < side * side * side; i++) {
    if ((v & S_ANY) != 0u && (want & ~v) == 0u && (g_lm.n == 0u || (v & S_REST) != 0u)) { break; }
    let q = vec3i(i % side, (i / side) % side, i / (side * side)) - 1; let c = c0 + q;
    if (any(c < vec3i(0)) || any(c >= lvx.b[e].xyz)) { continue; }
    let k = g_index(cell_off(e, c)); if (k < 0) { continue; }
    let n = g_pn[lvl.num.y + k].xyz; if (dot(n, n) <= 0.) { continue; }
    let mine = all(q >= vec3i(0)) && all(q < vec3i(BLOCK)); if (mine) { v |= S_ANY; }
    if (g_need[vis_at(k, 1)] < max(frame.num_rects.z, 1u)) { if (mine) { v |= ALL_SLOTS | S_REST; } continue; }
    // the lights by its slots: those it has tested, those of them that it sees
    var f = Words(); for (var w = 0u; w < S_WORDS; w++) { set_word(&f, w, g_need[vis_at(k, VIS_SFAC + i32(w))]); }
    let known = g_need[vis_at(k, VIS_SMASK)]; let lit = lit_slots(f);
    let ask = want & ~v; let odd = odd_probe(k); v |= ask & known & lit & ~odd;
    // one without a factor here is past its range, or not tested
    for (var m = ask & (~known | odd); m != 0u; m &= m - 1u) {
      let s = firstTrailingBit(m); var j = s; if ((odd & (1u << s)) != 0u) { j = slot_at(k, slot_id(s)); }
      if (j < S_SLOTS && (known & (1u << j)) != 0u) { v |= ((lit >> j) & 1u) << s; }
      else if (!light_ends(g_pn[k].xyz, rho, slot_light(s))) { v |= 1u << s; }
    }
    if (mine && (known & VIS_ASKED) == 0u) { v |= S_REST; }
  }
  return v;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let T = node_unpack(atomicLoad(&used[node_list(1u) + wid.x])); let e = T.w; let m0 = node_block(T.xyz, li);
  if (any(m0 >= block_dims(e))) { return; }
  let c0 = BLOCK * block_here(e, m0) - block_org(e); let near = mover_near(e, c0);
  if (!(near || all_due() || sight_due(tree_at(e, 0, m0)))) { return; }
  // (the next frame looks again, for when the object has gone)
  if (near) { mark_block(e, m0, M_FACTORS, u32(frame.lod2.w)); }
  let at = rec_at(e, m0); g_lm = map_full(at);
  var on = g_lm.on; var list = g_lm.list; var n = g_lm.n; var v = 0u;
  if (!near && frame.direct != 0u && frame.static_lights.z == 0u && (n > 0u || (on & ~g_lm.moving) != 0u)) { v = asked(e, c0); }
  if ((v & S_ANY) != 0u) {
    on &= v | g_lm.moving;
    if (n > 0u && (v & S_REST) == 0u) {
      // those in sight, and those that move
      let U = used_at(at); let s = g_need[at + REC_SPAN]; let mw = mask_words(); n = 0u; var ids = array<u32, REST_NEAR / 2u>();
      for (var w = s & 0xffffu; w < min(s >> 16u, mw); w++) {
        let m = g_need[list + w]; var r = m & atomicLoad(&used[U + 2u + mw + w]);
        for (var o = m & ~r; o != 0u; o &= o - 1u) { let b = firstTrailingBit(o); if (light_at(32u * w + b).moving) { r |= 1u << b; } }
        g_need[list + mw + w] = r;
        for (var o = r; o != 0u; o &= o - 1u) { if (n < REST_NEAR) { ids[n >> 1u] |= (32u * w + firstTrailingBit(o)) << (16u * (n & 1u)); } n++; }
      }
      list += mw;
      if (n <= REST_NEAR) { list = REST_LIST; for (var j = 0; j < i32((n + 1u) / 2u); j++) { g_need[at + REC_NEAR + j] = ids[j]; } }
    }
  }
  g_need[at] = on; g_need[at + 2] = list; g_need[at + 3] = n;
}
