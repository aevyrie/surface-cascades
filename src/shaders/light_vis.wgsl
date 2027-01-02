// Shadow factors (probe-ray hits, lookup.wgsl hit_light): every probe's soft shadow toward each light, from its
// position, below its surface's horizon too (direct_light_m with g_vis_all), movers included, for probes read at
// hits within VIS_HOLD frames, the static and the dynamic lights apart: a moving light costs a
// refresh of its own factor, every VIS_PERIOD frames, and a static light's factor is marched when a probe comes to be read, once the
// light has come to rest, and when a skinned mesh's body moves within reach of its cones (vis_need). A mover's own probes (movers.rs) keep factors the same
// way, for hits on the mover, marched again every VIS_PERIOD frames while it moves. Where at a full refresh the moving objects that occlude are proved clear of its cones (vis_clear), its march reads the static field only: the factor then depends
// only on the probe's slot, the light and the static field, none of which changed while the cache stays current, so a
// factor marched that way (bit i of vis_at(k, VIS_STATIC)) is kept as long as they stay clear, and marched again only once
// one comes within reach. While no moving geometry changed since a probe's last refresh (frame.static_lights.y, the
// frame of the last change, at most its stamp) and its static lights are current, every static light's factor still
// holds, static-only or marched with the moving objects: the refresh keeps them all and only advances its stamp. A
// factor marched with the moving objects is marched in two parts, the static field's kept (see the march below).

// No moving object that occludes (scene_dynamic without the moving direct lights, which the march steps through:
// sdf_movers_solid) comes within kt + .01 of the axis of light i's shadow march from probe P (normal nrm), t in
// [0, tmax], with the axis, tmax and tan_a of direct_light_m: k = VIS_CONE tan_a + .004 covers the cone
// (radius max(tan_a, .004) t), the sub-cones (axis .49 tan_a t off, radius max(.675 tan_a, .004) t) and their lateral
// samples. The dynamic distance D at an axis point clears the axis up to (D - kt - .01) / (1 + k) further
// (1-Lipschitz); a march not through within VIS_CLEAR_STEPS such steps reads the moving objects too.
const VIS_CONE: f32 = 1.2;
const VIS_CLEAR_STEPS: i32 = 12;
// the axis of light i's shadow march from probe P (normal nrm): start, direction, length, and the slope k of the
// radius k t + .01 that holds the march's cones
struct VisCone { ro: vec3f, l: vec3f, tmax: f32, k: f32 }
fn vis_cone(P: vec3f, nrm: vec3f, Q: Light) -> VisCone {
  let ro = P + nrm * SH_LIFT;
  var l: vec3f; var tmax: f32; var tan_a: f32;
  if (Q.kind == LIGHT_SUN) {
    l = normalize(Q.p); tmax = sun_end(ro, l, 0.); tan_a = Q.r;
  } else if (Q.kind == LIGHT_SPHERE) {
    let sin_a = min(Q.r / max(length(Q.p - P), 1e-3), .999);
    let lr = Q.p - ro; let Dr = length(lr); l = lr / Dr;
    tmax = max(Dr - Q.r, .01); tan_a = sin_a / sqrt(1. - sin_a * sin_a);
  } else {
    let c = light_mid(Q); let lv = c - ro; let D = length(lv); l = lv / D;
    let a = cross(Q.e1, Q.e2); let la = length(a); let re = sqrt(la / PI);
    tmax = D * (1. - rect_short(re, abs(dot(l, a)) / la, D, shadow_slack(c))); tan_a = re / D;
  }
  return VisCone(ro, l, tmax, VIS_CONE * tan_a + .004);
}
fn vis_clear(P: vec3f, nrm: vec3f, Q: Light) -> bool {
  let cn = vis_cone(P, nrm, Q);
  var t = 0.; var clear = false;
  sdf_movers_solid = true;
  for (var s = 0; s < VIS_CLEAR_STEPS; s++) {
    let D = shadow_dyn(cn.ro + cn.l * t).x - (cn.k * t + .01);
    if (D <= 0.) { break; }
    t += D / (1. + cn.k);
    if (t >= cn.tmax) { clear = true; break; }
  }
  sdf_movers_solid = false;
  return clear;
}
// Whether a skinned mesh's body moved within reach of light i's cones from P since the last frame: then the factor changes
// now, whatever the last refresh found. Each body that moved carries a bound on how far any of its points moved
// (su.mv[5j + 4].w, clipmap.rs): its bounding sphere grown by it holds it at both poses, and the march's cones lie within
// k tmax + .01 of the axis. A rigid mover carries none: the factors keep it at its pose of their last march.
fn vis_moved_reach(P: vec3f, nrm: vec3f, Q: Light) -> bool {
  let cn = vis_cone(P, nrm, Q);
  for (var j = su.mv_n.x; j < su.mv_n.y; j++) {
    let step = su.mv[5u * j + 4u].w; if (step <= 0.) { continue; }
    let S = su.mv[5u * j + 3u];
    let t = clamp(dot(S.xyz - cn.ro, cn.l), 0., cn.tmax);
    if (length(cn.ro + cn.l * t - S.xyz) - S.w - step < cn.k * cn.tmax + .01) { return true; }
  }
  return false;
}
// any body moved since the last frame
fn bodies_moved() -> bool {
  for (var j = su.mv_n.x; j < su.mv_n.y; j++) { if (su.mv[5u * j + 4u].w > 0.) { return true; } }
  return false;
}

// The frame's work, listed by `scan`: marches, one per light whose factor a probe has marched, those past the slots too, and
// the probes with work. `main` runs over both, one thread each: over the marches, then over the probes, which take in their
// marches' factors (one light a thread: a probe's lights marched in turn make the pass as long as the longest probe's sum, however
// few probes there are). Per dispatch (mode 0 the marches, 1 the probes) its size, the entries' count and the first word of
// them in vq (solver.rs clears x and n before the scan). room: the marches that the list holds, asked: those asked for.
// first: the entry a dispatch begins at, where several share the marches (a full update, solver.rs Step::Factors).
struct VisArgs { x: u32, y: u32, z: u32, n: u32, mode: u32, at: u32, room: u32, asked: u32, first: u32 }
struct VisCount { x: atomic<u32>, y: u32, z: u32, n: atomic<u32>, mode: u32, at: u32, room: u32, asked: atomic<u32>, _p: array<u32, 56> }
@group(1) @binding(0) var<storage, read_write> vq_n: array<VisCount, 2>;
@group(1) @binding(1) var<storage, read_write> vq: array<u32>;
@group(1) @binding(2) var<uniform> va: VisArgs;
@group(1) @binding(3) var<storage, read_write> used: array<atomic<u32>>;   // the lights that each block's probes see (light_lists.wgsl)
fn rest_seen(id: u32) {
  if (!CROWDED) { return; }
  let U = g_need[g_lm.at + 5]; let w = U + 2u + mask_words() + id / 32u; let b = 1u << (id & 31u);
  if ((atomicLoad(&used[w]) & b) == 0u) { atomicOr(&used[w], b); atomicOr(&used[U + 1u], SIGHT_NEW);
    let B = rec_block(g_lm.at); mark_block(B.w, B.xyz, M_FACTORS, u32(frame.lod2.w));
  }
}
// the store's: each light past the slots by its own march, where they were marched (g_rest_at: the first), else their shared factor
var<private> g_rest_at: u32 = NO_LIGHT;
fn rest_factor() -> f32 {
  if (g_rest_at == NO_LIGHT) { return factor(g_vis_in, REST); }
  return f32(vq[g_rest_at + VQ_M * (g_rest_i - 1u)] & 255u) / 255.;
}
fn rest_unseen(id: u32) -> bool {
  return ((atomicLoad(&used[g_need[g_lm.at + 5] + 2u + mask_words() + id / 32u]) >> (id & 31u)) & 1u) == 0u;
}
// A march, VQ_M words: its probe (VJ_K) with, of the probe's need, whether the light is dynamic, whether the probe's
// kept factors are current and whether this is a full refresh; then its light's slot, or VJ_REST and the number of one past the
// slots. Its thread writes the result over the first: the light's factor and its static-only one (8 bits each), which of them it
// marched, and whether the light was proved clear of the moving objects. A probe: VQ_P words, itself with its need's bits, its
// first march and the slots it marches (in order), after which come all lights past the slots (VP_REST), in rest_next's order.
const VJ_K: u32 = 0xffffffu;
const VJ_DYN: u32 = 1u << 29u;
const VJ_CUR: u32 = 1u << 30u;
const VJ_DUE: u32 = 1u << 31u;
// (the factor of the lights past the slots too)
const VP_REST: u32 = 1u << 24u;
const VP_TRACKED: u32 = 1u << 28u;
const VP_HELD: u32 = 1u << 29u;
const VQ_P: u32 = 3u;
const VQ_M: u32 = 2u;
const VJ_REST: u32 = 1u << 31u;
const VR_FAC: u32 = 1u << 16u;
const VR_STAT: u32 = 1u << 17u;
const VR_CLEAR: u32 = 1u << 18u;
// whether the list has room for n more marches; a probe whose marches have none stays as it is and asks again
fn vq_fits(n: u32) -> bool { return n == 0u || atomicAdd(&vq_n[0].asked, n) + n <= vq_n[0].room; }
// n more entries of dispatch m: the first one's index
fn vq_add(m: u32, n: u32) -> u32 {
  let i = atomicAdd(&vq_n[m].n, n);
  let g = (i + n + 63u) / 64u - (i + 63u) / 64u; if (g > 0u) { atomicAdd(&vq_n[m].x, g); }
  return i;
}

// Probe k's position and normal: a world probe's (0 .. lvl.num.y), then a mover probe's at the mover's pose this frame.
// ok false: a free ring slot (no normal: it keeps the words of the probe it last held, place.wgsl), or a mover
// probe no hit reads (a mover switched off, a level finer than it is read at, a buried probe). mv: its mover, -1 for the world's.
struct VisProbe { P: vec3f, nrm: vec3f, mv: i32, ok: bool }
fn vis_point(k: i32) -> VisProbe {
  if (k < lvl.num.y) {
    let nrm = g_pn[lvl.num.y + k].xyz;
    return VisProbe(g_pn[k].xyz, nrm, -1, dot(nrm, nrm) > 0.);
  }
  let i = k - lvl.num.y; let p = mv_loc(2 * i); let n = mv_loc(2 * i + 1); let m = i32(p.w + .5);
  let ok = mu.a.y != 0u && mu.info[m].y != 0 && i32(n.w + .5) >= mv_lv(m) && mv_dat(i, 0).w < MV_BURIED;
  return VisProbe(mu.pos[m].xyz + mu.rot[m] * p.xyz, normalize(mu.rot[m] * n.xyz), m, ok);
}
// Tells the blocks that hold world probe k's cell or one around it, whose lights its factors speak for (light_sight.wgsl): that a hit read the
// probe lately, or (told) that its factors say something new
fn tell_blocks(k: i32, told: bool) {
  let e = entry_of(k); let F = u32(frame.sun_col.w);
  let c = index_cell(e, i32(g_pn[lvl.num.y + k].w)); let lo = max(c - 1, vec3i(0)); let hi = min(c + 1, lvx.b[e].xyz - 1);
  let n = (hi + block_org(e)) / BLOCK - (lo + block_org(e)) / BLOCK;
  for (var j = 0; j < 8; j++) {
    let a = vec3i(j & 1, (j >> 1u) & 1, j >> 2u); if (any(a > n)) { continue; }
    let m = cell_block(e, select(lo, hi, a == vec3i(1)));
    if (told) { mark_block(e, m, M_FACTORS, u32(frame.lod2.w)); continue; }
    let at = rec_at(e, m) + REC_READ; if (g_need[at] != F) { g_need[at] = F; }
  }
}
// What probe k needs this frame:
// - m: the lights whose shadow factors to march, for probes read at probe-ray hits recently (hits don't read them without
//   direct light: read). The dynamic lights' (Light.moving) on the probe's turn (dyn), one frame in VIS_PERIOD, if
//   one that reaches its block moved since it last did, or at once where they are older than that; of those that reach a hit reading the
//   probe (dm; within two spacings: past its range a hit takes nothing from it). The static lights' when a
//   skinned mesh's body moved within reach of their cones (sw), and those that came to rest since its last refresh (late; stale:
//   one that reaches its block did, in a slot or past them).
// - due: a full refresh, for a probe not checked last frame (new, or read again), or without factors that hold (cur
//   false), or where geometry moves other than as su.mv lists (frame.static_lights.z). New probes spread it over
//   VIS_PERIOD frames, hits reading coarser levels meanwhile. The factors kept from before (cur) hold for the static
//   field at the probe's position, so a mover's probes keep none across a move or a gap: while it moves they are
//   refreshed in full, on their turn as the dynamic lights' factors.
// A probe that keeps factors which no longer hold forgets its stamp, [1] the static lights' or [2] the dynamic ones': what reads it
// goes by these alone.
// read: a hit read it. Its lights are its block's, which this sets (g_lm; a mover's probe: the block of the world where it is,
// with cells no finer than its own), and rho, two spacings.
// Or its block was read lately, as its neighbours were, and it has no current factors: a block's lights in the dark are left out
// only by the word of all of its probes (light_sight.wgsl).
struct VisNeed { late: u32, stale: bool, dyn: bool, dm: u32, m: u32, sw: u32, due: bool, cur: bool, tracked: bool, read: bool, rho: f32 }
// the slots at hand (g_lm) whose lights stand still
fn vis_still() -> u32 { return g_lm.on & ~g_lm.moving; }
fn vis_spacing(k: i32, q: VisProbe) -> f32 {
  if (q.mv < 0) { return lvx.c[entry_of(k)].x; }
  return mu.grid[q.mv * MAXML + i32(mv_loc(2 * (k - lvl.num.y) + 1).w + .5)].w;
}
fn vis_map(k: i32, q: VisProbe) -> LightMap {
  var e: i32; if (q.mv < 0) { e = entry_of(k); } else { e = i32(ring_pick(q.P).x) * nls(); }
  return map_full(block_from(e, q.P, select(vis_spacing(k, q), 0., q.mv < 0)));
}
// Probe k's factors now go by the slots of its block: of a slot that stood for another light it forgets all
fn vis_take(k: i32) {
  let sg = g_need[vis_at(k, VIS_SIG)]; if (sg == g_lm.sig) { return; }
  let odd = odd_slots(sg, vis_at(k, VIS_IDS));
  for (var w = 0u; w < ID_WORDS; w++) { g_need[vis_at(k, VIS_IDS + i32(w))] = select(0u, g_need[g_lm.at + REC_IDS + i32(w)], g_lm.sig != 0u); }
  g_need[vis_at(k, VIS_SIG)] = g_lm.sig;
  g_need[vis_at(k, VIS_STATIC)] &= ~odd; g_need[vis_at(k, VIS_SMASK)] &= ~odd;
  for (var w = 0u; w < S_WORDS; w++) {
    let b = (odd >> (4u * w)) & 15u; if (b == 0u) { continue; }
    let keep = select(vec4u(0u, 0u, 0u, 0u), vec4u(0xffu, 0xff00u, 0xff0000u, 0xff000000u), (vec4u(b) & vec4u(1u, 2u, 4u, 8u)) == vec4u(0u));
    g_need[vis_at(k, 4 + i32(w))] &= keep.x | keep.y | keep.z | keep.w;
  }
}
fn vis_need(k: i32, q: VisProbe) -> VisNeed {
  var r = VisNeed(0u, false, false, 0u, 0u, 0u, false, false, false, false, 0.);
  let F = u32(frame.sun_col.w); let world = q.mv < 0;
  let recent = !(frame.lod2.x > 0.) || u32(frame.lod2.w) <= VIS_HOLD;
  let asked = (recent && world) || g_need[vis_at(k, 3)] + VIS_HOLD >= F;
  if ((!asked && !world) || frame.direct == 0u) { return r; }
  if (asked && world) { tell_blocks(k, false); }
  g_lm = vis_map(k, q);
  let sf = g_need[vis_at(k, 1)]; let moved = max(g_need[g_lm.at + REC_MOVED], 1u); var sd = g_need[vis_at(k, 2)];
  r.stale = sf != 0u && sf < g_need[g_lm.at + REC_SINCE];
  if (sd != 0u && sd < moved && sd + VIS_PERIOD <= F) { sd = 0u; g_need[vis_at(k, 2)] = 0u; }
  let unread = g_need[g_lm.at + REC_READ] + VIS_HOLD < F;
  if (!asked && (unread || (sf != 0u && !r.stale && g_need[vis_at(k, VIS_SIG)] == g_lm.sig))) {
    if (r.stale) { g_need[vis_at(k, 1)] = 0u; }
    return r;
  }
  r.read = true; r.rho = 2. * vis_spacing(k, q);
  // (in a full update a probe without factors gets them at once)
  let turn = (u32(k) + F) % VIS_PERIOD == 0u || (!(frame.lod2.x > 0.) && sf == 0u);
  let last = sf != 0u && sf + 1u >= F;
  r.cur = sf != 0u;
  let old = !r.cur || sf + VIS_PERIOD <= F;
  if (!world) { r.cur = r.cur && last && (mu.a.w & (1u << u32(q.mv))) == 0u; }
  r.tracked = r.cur && last && frame.static_lights.z == 0u;
  r.due = !r.tracked && (turn || (old && !world));
  // (sd = F: the scan listed it for them this frame)
  r.dyn = (asked && (sd == F || (sd < moved && (turn || sd + VIS_PERIOD <= F)))) || (r.due && (!world || sd < moved));
  if (r.dyn) {
    for (var m = g_lm.moving; m != 0u; m &= m - 1u) { let i = firstTrailingBit(m); if (!light_ends(q.P, r.rho, slot_light(i))) { r.dm |= 1u << i; } }
  }
  if (!r.due && r.cur && bodies_moved()) {
    for (var m = vis_still(); m != 0u; m &= m - 1u) { let i = firstTrailingBit(m); if (vis_moved_reach(q.P, q.nrm, slot_light(i))) { r.sw |= 1u << i; } }
  }
  if (r.stale) { for (var m = vis_still(); m != 0u; m &= m - 1u) { let i = firstTrailingBit(m); if (light_since(slot_id(i)) > sf) { r.late |= 1u << i; } } }
  r.m = r.dm | r.sw | r.late;
  return r;
}

@compute @workgroup_size(64)
fn scan(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  // (the scan starts at another probe each frame, far from the last ones' starts: where not all marches fit, every probe gets its
  // turn. 2654435769: 2^32 times the golden ratio's fraction)
  let n = u32(lvl.num.y + lvl.a[0].y); let id = flat_id(gid, nwg); if (id >= n) { return; }
  let k = i32((id + u32(f32(u32(frame.sun_col.w) * 2654435769u) / 4294967296. * f32(n))) % n);
  let q = vis_point(k); if (!q.ok) { return; }
  let r = vis_need(k, q); if (!r.read) { return; }
  let F = u32(frame.sun_col.w);
  // a full refresh takes every static light present, unless nothing moving changed since the last one: then every
  // factor holds as it is
  let held = r.due && r.cur && frame.static_lights.y <= g_need[vis_at(k, 1)];
  let odd = odd_slots(g_need[vis_at(k, VIS_SIG)], vis_at(k, VIS_IDS)) & g_lm.on;
  var m = r.m | odd;
  if (r.due && !held) { for (var o = vis_still(); o != 0u; o &= o - 1u) { let i = firstTrailingBit(o); if (!light_ends(q.P, r.rho, slot_light(i))) { m |= 1u << i; } } }
  // The lights past the slots: their factor anew, all of them in turn, with a refresh, as the moving lights' factors, on the
  // probe's turn while something moves or it isn't known, and where the slots' lights changed, as then theirs did
  var rest = false; let turn = (u32(k) + F) % VIS_PERIOD == 0u || (!(frame.lod2.x > 0.) && !r.cur); let known = (g_need[vis_at(k, VIS_SMASK)] & VIS_ASKED) != 0u;
  if (rest_n() > 0u) {
    rest = odd != 0u || r.stale || (r.due && !held) || (r.dyn && g_need[g_lm.at + REC_MOVED] != 0u) || (turn && (!known || frame.static_lights.y + VIS_PERIOD > F));
  }
  let nm = countOneBits(m); let nr = select(0u, rest_n(), rest);
  if (!vq_fits(nm + nr)) { if (r.stale) { g_need[vis_at(k, 1)] = 0u; } return; }
  if (r.dyn) { g_need[vis_at(k, 2)] = F; }
  if (q.mv < 0 && g_need[vis_at(k, VIS_SIG)] != g_lm.sig) { tell_blocks(k, true); }
  vis_take(k);
  if (r.late != 0u) { g_need[vis_at(k, VIS_STATIC)] &= ~r.late; g_need[vis_at(k, VIS_SMASK)] &= ~r.late; }
  if (rest_n() == 0u && known) { g_need[vis_at(k, VIS_SMASK)] &= ALL_SLOTS; g_need[vis_at(k, 4 + i32(S_WORDS) - 1)] &= 0xffffffu; }
  if (m == 0u && !r.due && !rest) {
    if (r.tracked) { g_need[vis_at(k, 1)] = F; }
    return;
  }
  let need = select(0u, VJ_CUR, r.cur) | select(0u, VJ_DUE, r.due);
  let j0 = vq_n[0].at + VQ_M * vq_add(0u, nm + nr);
  var j = j0;
  for (var i = 0u; i < S_SLOTS; i++) {
    if ((m & (1u << i)) == 0u) { continue; }
    vq[j] = u32(k) | need | select(0u, VJ_DYN, (g_lm.moving & (1u << i)) != 0u); vq[j + 1u] = i; j += VQ_M;
  }
  rest_begin(rest);
  for (var i = 0u; i < nr; i++) { vq[j] = u32(k) | need; vq[j + 1u] = VJ_REST | rest_next(); j += VQ_M; }
  let p = vq_n[1].at + VQ_P * vq_add(1u, 1u);
  vq[p] = u32(k) | need | select(0u, VP_TRACKED, r.tracked) | select(0u, VP_HELD, held) | select(0u, VP_REST, rest);
  vq[p + 1u] = j0; vq[p + 2u] = m;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = va.first + gid.x; if (t >= va.n) { return; }
  let store = va.mode == 1u;
  let at = va.at + select(VQ_M, VQ_P, store) * t;
  let e = vq[at]; let i = vq[at + 1u];   // (i: a march's light)
  let past = !store && (i & VJ_REST) != 0u;
  let k = i32(e & VJ_K); let q = vis_point(k); let P = q.P; let nrm = q.nrm; g_lm = vis_map(k, q);
  let cur = (e & VJ_CUR) != 0u; let due = (e & VJ_DUE) != 0u; let F = u32(frame.sun_col.w);
  // the lights marched on both fields or the static one (st), then on the moving objects alone (sp)
  var st = 0u; var sp = 0u; var out = 0u; var vs = 0.;
  if (store) {
    if ((e & VP_TRACKED) != 0u) { g_need[vis_at(k, 1)] = F; }
    let m = vq[at + 2u]; if (m == 0u && !due && (e & VP_REST) == 0u) { return; }
    // the marches' factors into the probe's words (a refresh's static lights marched on the static field only: ex) and
    // straight into g_vis_in (DXC loses them through a local array copied there: the stored light would lack the sun)
    let E = select(0u, g_need[vis_at(k, VIS_STATIC)], cur);
    var ex = 0u; if ((e & VP_HELD) != 0u) { ex = E & vis_still(); }
    let sm = g_need[vis_at(k, VIS_SMASK)]; var SM = select(sm & ~ALL_SLOTS, sm, cur); var told = !cur && due;
    var j = vq[at + 1u];
    for (var w = 0u; w < S_WORDS; w++) {
      var v = g_need[vis_at(k, 4 + i32(w))]; var s = g_need[vis_at(k, VIS_SFAC + i32(w))];
      for (var c = 0u; c < 4u; c++) {
        let b = (1u << (4u * w)) << c; if ((m & b) == 0u) { continue; }
        let r = vq[j]; j += VQ_M; let sh = 8u * c;
        if ((r & VR_FAC) != 0u) { v = insertBits(v, r & 255u, sh, 8u); }
        if ((r & VR_STAT) != 0u) {
          let f = (r >> 8u) & 255u; told |= (SM & b) == 0u || (((s >> sh) & 255u) != 0u) != (f != 0u);
          s = insertBits(s, f, sh, 8u); SM |= b;
        }
        if ((r & VR_CLEAR) != 0u) { ex |= b; }
      }
      g_need[vis_at(k, 4 + i32(w))] = v; g_need[vis_at(k, VIS_SFAC + i32(w))] = s;
      if (S_VEC == 1u) { g_vis_in[0][w] = v; } else { g_vis_in[w / 4u][w % 4u] = v; }
    }
    g_need[vis_at(k, VIS_SMASK)] = SM;
    if (q.mv < 0 && (told || ((e & VP_REST) != 0u && (sm & VIS_ASKED) == 0u))) { tell_blocks(k, true); }
    if (due) { g_need[vis_at(k, 1)] = F; g_need[vis_at(k, VIS_STATIC)] = ex; }
    // a factor marched again with the moving objects is no longer a kept static-only one
    else { g_need[vis_at(k, VIS_STATIC)] &= ~m; }
    if ((e & VP_REST) != 0u) { g_rest_at = j; }
    g_vis_use = ALL_LIGHTS; st = ALL_LIGHTS;
  } else if (past) {
    // (on both fields at once)
    g_rest_one = i & 0xffffu; st = REST_BIT;
  } else {
    // A static light marched with the moving objects is marched in two parts: on the static field alone (kept in
    // VIS_SFAC while the cache is current; marched now where not kept) and on the moving objects alone along the same
    // cones. Each gives the light's visible share past its own occluders; the factor is the less of the two, the share
    // past both where one's occluders lie within the other's shadow. The static part's march is the bare one
    // (g_vis_all), whose receiver plane covers the disc's lower side, where the moving objects' shadows over the
    // probes' surfaces fall too.
    let b = 1u << i;
    if ((e & VJ_DYN) != 0u) { st = b; }
    else {
      let clear = due && vis_clear(P, nrm, slot_light(i));
      if (clear) {
        out = VR_CLEAR;
        // marched on the static field only since the cache is current: the factor holds
        if (cur && (g_need[vis_at(k, VIS_STATIC)] & b) != 0u) { vq[at] = out; return; }
      } else { sp = b; }
      if (clear || !cur || (g_need[vis_at(k, VIS_SMASK)] & b) == 0u) { st = b; g_vis_stat = b; }
      else { vs = unpack4x8unorm(g_need[vis_at(k, VIS_SFAC + i32(i / 4u))])[i % 4u]; }
    }
    g_vis_rec = true; g_vis_all = true;
  }
  // (one call site: compilers inline every call)
  for (var ps = 0u; ps < 2u; ps++) {
    let m = select(st, sp, ps == 1u); if (m == 0u) { continue; }
    // (what stands still blocks all of it: no moving object lights it up)
    if (ps == 1u && vs <= 0.) { out |= VR_FAC; continue; }
    if (ps == 1u) { g_vis_stat = 0u; g_vis_dyn = sp; }
    // a probe's: the direct light at its position and normal from its factors, for hits that take the stored light
    // (lookup.wgsl hit_light)
    let Ed = direct_light_m(P, nrm, SH_LIFT, m);
    if (store) {
      g_need[vis_at(k, VIS_EDIR)] = pack2x16float(Ed.rg); g_need[vis_at(k, VIS_EDIR + 1)] = pack2x16float(vec2f(Ed.b, 0.));
      if ((e & VP_REST) != 0u) {
        // (not known where all of them are below the probe's horizon)
        let ok = g_rest.z > 0.; let f = select(0u, u32(round(saturate(g_rest.x / max(g_rest.y, 1e-30)) * 255.)), ok);
        let w = vis_at(k, 4 + i32(S_WORDS) - 1); g_need[w] = insertBits(g_need[w], f, 24u, 8u);
        g_need[vis_at(k, VIS_SMASK)] = (g_need[vis_at(k, VIS_SMASK)] & 0x7fffffffu) | VIS_ASKED | select(0u, 0x80000000u, ok);
      }
      return;
    }
    // (0 too where the light is below the probe's horizon or past its range)
    if (past) { out = u32(round(g_rest.x / max(g_rest.z, 1e-30) * 255.)); continue; }
    let V = g_vis[i]; if (V > 0. || ps == 1u) { rest_seen(slot_id(i)); }
    if (ps == 1u) { out |= VR_FAC | u32(round(min(vs, V) * 255.)); }
    else {
      vs = V; if ((e & VJ_DYN) == 0u) { out |= VR_STAT | (u32(round(V * 255.)) << 8u); }
      if (sp == 0u) { out |= VR_FAC | u32(round(V * 255.)); }
    }
  }
  vq[at] = out;
}
