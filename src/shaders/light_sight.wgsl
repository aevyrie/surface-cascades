// Which of a block's lights no probe in it sees, every frame after the probes' shadow factors (light_vis.wgsl): they leave its
// record (light_map.wgsl) for whatever reads it until the next frame builds it anew (light_lists.wgsl). The probes' own
// marches, which come before, test them all. A probe sees a light where the static field alone leaves some of it: what moves only adds
// shadow, so nothing that moves brings a light back into view. A light stays in the record if it moves, if a
// probe in the block hasn't tested it since the lights last changed, if there is no probe there, and if a moving object
// touches the block.
@group(1) @binding(0) var<storage, read_write> used: array<atomic<u32>>;   // light_lists.wgsl
const SIGHT_ANY: u32 = 1u << 30u;    // a probe is in the block
const SIGHT_REST: u32 = 1u << 29u;   // one hasn't tested the lights past the slots

// whether probe k has light i of g_lm in the dark, or beyond its range; where its slot had another light there, by the one
// that had this
fn in_dark(k: i32, i: u32, odd: u32, P: vec3f, rho: f32) -> bool {
  var s = i;
  if ((odd & (1u << i)) != 0u) {
    let id = slot_id(i); let same = g_need[vis_at(k, VIS_SIG)] == 0u; s = REST;
    for (var j = 0u; j < S_SLOTS; j++) {
      let x = select((g_need[vis_at(k, VIS_IDS + i32(j >> 1u))] >> (16u * (j & 1u))) & 0xffffu, 0u, same);
      if ((j ^ x) == id) { s = j; }
    }
  }
  if (s < S_SLOTS && (g_need[vis_at(k, VIS_SMASK)] & (1u << s)) != 0u) {
    return ((g_need[vis_at(k, VIS_SFAC + i32(s >> 2u))] >> (8u * (s & 3u))) & 255u) == 0u;
  }
  return light_ends(P, rho, slot_light(i));
}
// each probe's word, for its block and for those that the cells around its own lie in
@compute @workgroup_size(64)
fn look(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = i32(flat_id(gid, nwg)); if (k >= lvl.num.y || frame.direct == 0u) { return; }
  let n = g_pn[lvl.num.y + k].xyz; if (dot(n, n) <= 0.) { return; }
  let P = g_pn[k].xyz; let e = entry_of(k); let F = u32(frame.sun_col.w); let s = lvx.c[e].x;
  let c = clamp(vec3i(floor((P - lvx.d[e].xyz) / s)), vec3i(0), lvx.b[e].xyz - 1); let o = block_org(e); let B = block_dims(e);
  let own = (c + o) / BLOCK; let lo = (max(c - 1, vec3i(0)) + o) / BLOCK; let hi = (min(c + 1, lvx.b[e].xyz - 1) + o) / BLOCK;
  let cur = g_need[vis_at(k, 1)] >= max(frame.num_rects.z, 1u);
  let read = (!(frame.lod2.x > 0.) || u32(frame.lod2.w) <= VIS_HOLD) || g_need[vis_at(k, 3)] + VIS_HOLD >= F;
  for (var j = 0; j < 8; j++) {
    let a = vec3i(j & 1, (j >> 1u) & 1, j >> 2u); if (any(a > hi - lo)) { continue; }
    let b = lo + a; let mine = all(b == own); let r = b.x + B.x * (b.y + B.y * b.z); let at = lvx.o[e].w + REC_WORDS * r;
    if (read) { g_need[at + REC_READ] = F; }
    if (!cur && !mine) { continue; }
    let u = 4u + u32((at - lvx.st.w) / REC_WORDS); let was = atomicLoad(&used[u]); if ((was & SIGHT_KEEP) != 0u) { continue; }
    g_lm = map_at(at); var v = select(0u, SIGHT_ANY, mine);
    if (!cur) { v |= ALL_SLOTS | SIGHT_REST; }
    else {
      let odd = odd_probe(k);
      for (var m = g_lm.on & ~g_lm.moving & ~was; m != 0u; m &= m - 1u) { let i = firstTrailingBit(m); if (!in_dark(k, i, odd, P, 2. * s)) { v |= 1u << i; } }
      if (mine && g_lm.n > 0u && (g_need[vis_at(k, VIS_SMASK)] & VIS_ASKED) == 0u) { v |= SIGHT_REST; }
    }
    if ((v & ~was) != 0u) { atomicOr(&used[u], v); }
  }
}
// each block's record by them
@compute @workgroup_size(64)
fn drop(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = flat_id(gid, nwg); if (i >= n_blocks()) { return; }
  let v = atomicLoad(&used[5u + i]); if ((v & SIGHT_KEEP) != 0u || (v & SIGHT_ANY) == 0u) { return; }
  let at = lvx.st.w + REC_WORDS * (1 + i32(i));
  g_need[at] = g_need[at] & (v | g_need[at + 4]);
  if ((v & SIGHT_REST) == 0u) { g_need[at + 3] = g_need[at + REC_SEEN]; }
}
