// Which of a block's lights no probe in it sees, every frame after the probes' shadow factors (light_vis.wgsl): they leave
// what its record (light_map.wgsl) gives to whatever reads lights. The probes' own marches test them all. A probe sees a light where the static field alone leaves some of it: what moves only adds
// shadow, so nothing that moves brings a light back into view. A light stays in the record if it moves, if a
// probe in the block hasn't tested it since the lights last changed, if there is no probe there, and if a moving object
// touches the block.
@group(1) @binding(0) var<storage, read_write> used: array<atomic<u32>>;   // light_lists.wgsl

// the slot that light id had at probe k; REST: none
fn slot_at(k: i32, id: u32) -> u32 {
  let same = g_need[vis_at(k, VIS_SIG)] == 0u; var s = REST;
  for (var j = 0u; j < S_SLOTS; j++) {
    let x = select((g_need[vis_at(k, VIS_IDS + i32(j >> 1u))] >> (16u * (j & 1u))) & 0xffffu, 0u, same);
    if ((j ^ x) == id) { s = j; }
  }
  return s;
}
// each probe's word, for its block and for those that the cells around its own lie in
@compute @workgroup_size(64)
fn look(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = i32(flat_id(gid, nwg)); if (k >= lvl.num.y || frame.direct == 0u) { return; }
  let n = g_pn[lvl.num.y + k].xyz; if (dot(n, n) <= 0.) { return; }
  let P = g_pn[k].xyz; let e = entry_of(k); let F = u32(frame.sun_col.w); let s = lvx.c[e].x;
  let c = clamp(vec3i(floor((P - lvx.d[e].xyz) / s)), vec3i(0), lvx.b[e].xyz - 1); let o = block_org(e);
  let own = (c + o) / BLOCK; let lo = (max(c - 1, vec3i(0)) + o) / BLOCK; let hi = (min(c + 1, lvx.b[e].xyz - 1) + o) / BLOCK;
  let cur = g_need[vis_at(k, 1)] >= max(frame.num_rects.z, 1u);
  // the lights by its slots: those it has tested, those of them that it sees
  var known = 0u; var lit = 0u;
  if (cur) { var f = Words(); for (var w = 0u; w < S_WORDS; w++) { set_word(&f, w, g_need[vis_at(k, VIS_SFAC + i32(w))]); } known = g_need[vis_at(k, VIS_SMASK)]; lit = lit_slots(f); }
  let read = (!(frame.lod2.x > 0.) || u32(frame.lod2.w) <= VIS_HOLD) || g_need[vis_at(k, 3)] + VIS_HOLD >= F;
  for (var j = 0; j < 8; j++) {
    let a = vec3i(j & 1, (j >> 1u) & 1, j >> 2u); if (any(a > hi - lo)) { continue; }
    let b = lo + a; let mine = all(b == own); let at = block_rec(e, b);
    if (read) { g_need[at + REC_READ] = F; }
    if (!cur && !mine) { continue; }
    let u = g_need[at + 5] + 1u; let was = atomicLoad(&used[u]);
    g_lm = map_full(at); var v = select(0u, SIGHT_ANY, mine);
    if (!cur) { v |= ALL_SLOTS | SIGHT_REST; }
    else {
      let ask = g_lm.on & ~g_lm.moving & ~was; let odd = odd_probe(k); v |= ask & known & lit & ~odd;
      // one without a factor here is past its range, or not tested
      for (var m = ask & (~known | odd); m != 0u; m &= m - 1u) {
        let i = firstTrailingBit(m); var j = i; if ((odd & (1u << i)) != 0u) { j = slot_at(k, slot_id(i)); }
        if (j < S_SLOTS && (known & (1u << j)) != 0u) { v |= ((lit >> j) & 1u) << i; }
        else if (!light_ends(P, 2. * s, slot_light(i))) { v |= 1u << i; }
      }
      if (mine && g_lm.n > 0u && (known & VIS_ASKED) == 0u) { v |= SIGHT_REST; }
    }
    if ((v & ~was) != 0u) { atomicOr(&used[u], v); }
  }
}
// whether a moving object's bounding sphere reaches the block of record i
fn mover_near(i: i32) -> bool {
  if (frame.static_lights.z != 0u) { return true; }   // (something moves that su.mv doesn't list)
  let at = lvx.st.w + REC_WORDS * i;
  var e = 0; for (var j = 1; j < lvl.num.x; j++) { if (at >= lvx.o[j].w) { e = j; } }
  let k = (at - lvx.o[e].w) / REC_WORDS; let B = block_dims(e); let s = lvx.c[e].x; let h = .5 * f32(BLOCK) * s;
  let m = vec3i(k % B.x, (k / B.x) % B.y, k / (B.x * B.y)) - block_first(e); let b = select(m, m + B, m < vec3i(0));
  let c = lvx.d[e].xyz + s * vec3f(b * BLOCK - block_org(e)) + h;
  for (var j = 0u; j < min(su.mv_n.y, 32u); j++) {
    let S = su.mv[5u * j + 3u]; if (S.w < 0.) { continue; }
    let d = max(abs(S.xyz - c) - h, vec3f(0.)); let r = S.w + .05; if (dot(d, d) < r * r) { return true; }
  }
  return false;
}
// each block's record by them
@compute @workgroup_size(64)
fn drop(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = 1u + flat_id(gid, nwg); if (i > n_blocks()) { return; }
  let at = lvx.st.w + REC_WORDS * i32(i); let U = used_at(i); let v = atomicLoad(&used[U + 1u]);
  let full = g_need[at + REC_FULL]; var on = full; var list = rest_at(at); var n = g_need[at + REC_MORE];
  if (((v & SIGHT_ANY) != 0u) && (n > 0u || (full & ~v) != 0u) && !mover_near(i32(i))) {
    on &= v | g_need[at + 4];
    if (n > 0u && (v & SIGHT_REST) == 0u) {
      // those in sight, and those that move
      let s = g_need[at + REC_SPAN]; let mw = mask_words(); n = 0u; var ids = array<u32, REST_NEAR / 2u>();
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
