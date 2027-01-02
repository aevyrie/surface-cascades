// Which probe updates run this frame (schedule.rs), chosen from what the GPU itself knows by then: the slots as they are
// placed and linked, the marks of what was read, the changes the cascades found, the moving objects. A frame's work is
// fixed, in cascade texels (a near field counts as NEAR_COST of them): up to a quarter for the near fields that are due;
// of the rest the sweeps, which visit every probe in turn and so find what changed, get half, and what follows changes the
// other half: the new cells' probes, and the slices that wait because a moving object reached them or their light was found
// changed, by the size of the change. What one half doesn't use goes to the other.
// In the order they run:
// - clear: the frame's counters.
// - movers, meet, cells, reach: what the moving objects reach: of the tree of the level entries' blocks (blocks.wgsl) the nodes, of those
//   the blocks, those blocks' probes, and of those the slices, which wait from now on, with the part of their texels that was reached.
// - tops, nodes: down the tree to the blocks in which something happened since `look` last went through them, and the rest by turns.
// - look: per probe of the listed blocks what it is due for, as a bit in its run's masks, which keep the others'; its marks go on to
//   its parents.
// - nears: how overdue the near fields are.
// - sizes: the next passes' dispatches, after `movers`, `meet`, `cells`, `tops` and `nodes`.
// - count: the texels that wait and whose turn it is, per run and key.
// - choose: one thread shares the work out.
// - place: the waiting slices that run go to the lists, the others wait on.
// - emit: the new cells, the sweeps' steps and the near fields go to the lists.
// - waves: one thread writes the cascades' segments (cascade.wgsl Wave) and their dispatches.
// - after: the sizes of the irradiance passes, once the cascades have listed the probes that changed.
// Per run (rings.rs `runs`): a: first global probe, probes, side r of the map, first slice; b: words of a mask, its masks, its
// nodes, flags (FINE, COARSE, MERGES); c: its level entry, the one it merges into, its parents' first global probe, whether it holds
// that one entry alone (a stack's top level); d: its cones, texels per slice, slices per probe, the near fields' period
struct Run { a: vec4u, b: vec4u, c: vec4i, d: vec4u }
struct Sched {
  cam: vec4f,    // the eye, and how far from it level 0 is active; a coarser level by its spacing as much farther
  n: vec4u,      // runs, this frame's stamp, its work, probes
  at: vec4u,     // where in `work` start: the probes' state, what `choose` decides, the words `clear` zeroes, and how many
  slot: vec4u,   // the waiting slices' words, their nodes (waits.wgsl), how many nodes, per run and turn the node to go on from
  lists: vec4u,  // the frame's lists, the list of `meet`, the irradiance passes' counters, their lists
  more: vec4u,   // the sweeps' state, the lists of `cells`, of `reach`, their room
  tree: vec4u,   // the lists of `nodes`, of `look`; in `need` the tops' words, how many tops
  need: vec4u,   // 1: every block is looked at; the cell index in `need`, the near fields' mask, the cascades' scratch in `work`
  tab: vec4u,    // in `tab`: the emitters, how many, the poses, how many
  hits: vec4u,   // the cascades' lists in `work`: the hits', the seams', that of the texels with seams; the seams' room
  disp: vec4u,   // words between two dispatches' uniforms; 1: every probe counts as read; level entries; levels per stack
  run: array<Run, 64>,
}
struct Entries {   // entries.wgsl
  a: array<vec4i, 64>, b: array<vec4i, 64>, c: array<vec4f, 64>, d: array<vec4f, 64>, o: array<vec4i, 64>,
  lo: array<vec4i, 64>, hi: array<vec4i, 64>, st: vec4i, ring_lo: array<vec4f, 16>, ring_hi: array<vec4f, 16>, marks: array<vec4i, 64>,
}
struct Link { idx: array<vec4i, 2>, w: array<vec4f, 2> }
@group(0) @binding(0) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> need: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> pn: array<vec4f>;
@group(0) @binding(3) var<storage, read> par: array<Link>;
@group(0) @binding(4) var<storage, read> tab: array<f32>;
@group(0) @binding(5) var<uniform> su: Sched;
@group(0) @binding(6) var<uniform> lvx: Entries;
@group(1) @binding(0) var<storage, read_write> waves_out: array<u32>;
@group(1) @binding(1) var<storage, read_write> disp_out: array<u32>;
@group(1) @binding(2) var<storage, read_write> args: array<u32>;

const LATENCY: u32 = 4u;      // = cascade.wgsl LATENCY
const DIRS: u32 = 16u;        // = cascade.wgsl DIRS
const SUB_TEXELS: u32 = 8u;   // = cascade.wgsl SUB_TEXELS
const SCR_WORDS: u32 = 14u;   // = hit_put.wgsl SCR_WORDS
const TURNS: u32 = HOLD / 2u; // a block that holds a probe is looked at once in so many frames at least: half as long as the marks it passes up last
const NEAR_COST: u32 = 64u;
const NEAR_SHARE: u32 = 4u;   // the near fields' most: one in this many texels of the frame's work
const IDLE_SWEEPS: u32 = 4u;  // a fine probe that nothing visible reads runs in one sweep of this many
const PI: f32 = 3.14159265;
const FINE: u32 = 1u; const COARSE: u32 = 2u; const MERGES: u32 = 4u;   // = schedule.rs

// Per probe a word that is 1 when its links changed (place.wgsl), then per probe STATE words: LINKED the last frame an active probe merged it; AROUND the
// last frame its light or that of a finer probe that merges it changed, or a moving object came near; NEAR_AT the frame its near field
// last traced; STARTED the frame all of it was last queued or traced new; INTEGRATES the
// last frame it was listed for the irradiance passes (also cascade.wgsl integrate)
const STATE: u32 = 5u;        // = schedule.rs STATE
const LINKED: u32 = 0u; const AROUND: u32 = 1u; const NEAR_AT: u32 = 2u; const STARTED: u32 = 3u; const INTEGRATES: u32 = 4u;
fn relinked(g: u32) -> u32 { return su.at.x + g; }
fn state(g: u32, w: u32) -> u32 { return su.at.x + su.n.w + STATE * g + w; }

// A run's masks, one bit per probe: in a new cell, which something visible reads, or nothing yet (LATER); swept with what something
// visible reads; swept with the rest, in each of IDLE_SWEEPS sweeps; and, not counted, read for a pixel. They and the numbers of
// their bits, per NODE of their words and per run, stay from frame to frame, in step: `look` changes those of the probes it goes through
const NEW: u32 = 0u; const READ: u32 = 1u; const REST: u32 = 2u; const LATER: u32 = 6u; const CLASSES: u32 = 7u; const DIRECT: u32 = 7u; const MASKS: u32 = 8u;   // = schedule.rs
const NODE: u32 = 32u;        // words of a mask in a node
fn mask_at(i: u32, c: u32, w: u32) -> u32 { return su.run[i].b.y + c * su.run[i].b.x + w; }
fn node_at(i: u32, c: u32, n: u32) -> u32 { return su.run[i].b.z + CLASSES + c * ((su.run[i].b.x + NODE - 1u) / NODE) + n; }
fn tot_at(i: u32, c: u32) -> u32 { return su.run[i].b.z + c; }
fn counted(i: u32, c: u32, w: u32, n: u32) { if (c < CLASSES && n != 0u) { atomicAdd(&work[node_at(i, c, w / NODE)], n); atomicAdd(&work[tot_at(i, c)], n); } }
// of class c the bits `b` of word w, set or not
fn set_bits(i: u32, c: u32, w: u32, b: u32) { let old = atomicOr(&work[mask_at(i, c, w)], b); counted(i, c, w, countOneBits(b & ~old)); }
fn drop_bits(i: u32, c: u32, w: u32, b: u32) { let old = atomicAnd(&work[mask_at(i, c, w)], ~b); counted(i, c, w, 0u - countOneBits(b & old)); }
// The coarse probes whose near field is out of date, a bit per probe of all levels (also cascade.wgsl, where its light changes); of a
// slot without an active probe it says nothing
fn near_word(g: u32) -> u32 { return su.need.z + g / 32u; }
fn near_late(g: u32) { let b = 1u << (g % 32u); if ((wl(near_word(g)) & b) == 0u) { atomicOr(&work[near_word(g)], b); } }
// those of the 32 probes from g on
fn near_bits(g: u32) -> u32 {
  let s = g % 32u; let lo = wl(near_word(g)) >> s; if (s == 0u) { return lo; }
  return lo | (wl(near_word(g) + 1u) << (32u - s));
}

// The words `clear` zeroes (schedule.rs zeroed): the near fields due, by how overdue; per run and key
// the texels that wait; per run the entries in each of its lists; single counters, last the two of the
// probes that integrate (su.lists.z)
const NEAR_KEYS: u32 = 32u;
fn near_hist(k: u32) -> u32 { return su.at.z + k; }
fn hist(i: u32, k: u32) -> u32 { return su.at.z + NEAR_KEYS + i * KEYS + k; }
const L_NEW: u32 = 0u; const L_SUB: u32 = 1u; const L_STEP: u32 = 2u; const L_SLICE: u32 = 3u; const LISTS: u32 = 4u;
fn cnt_at(i: u32, l: u32) -> u32 { return su.at.z + su.n.x * KEYS + NEAR_KEYS + i * LISTS + l; }
const C_NEAR: u32 = 0u; const C_NEAR_PART: u32 = 1u; const C_CELLS: u32 = 2u; const C_REACH: u32 = 3u; const C_NODES: u32 = 4u; const C_LOOK: u32 = 5u; const C_MEET: u32 = 6u;
fn one_at(c: u32) -> u32 { return su.at.z + su.n.x * (KEYS + LISTS) + NEAR_KEYS + c; }

// What `choose` decides, per run: where its lists start, the ends of its new cells'
// probes that run (NEW, LATER); then per sweep the steps and probes it goes through, from (step, probe) up to (step, probe). Then, once, the
// near fields: the least overdue that run, and how many of those; and the smallest key whose waiting slices all run.
const G_NEW: u32 = 4u; const G_LATER: u32 = 5u; const G_SWEEP: u32 = 6u; const GRANT: u32 = 14u;   // = schedule.rs GRANT
fn grant_at(i: u32, w: u32) -> u32 { return su.at.y + i * GRANT + w; }
fn near_grant(w: u32) -> u32 { return su.at.y + su.n.x * GRANT + w; }
const G_KEY: u32 = 2u;

fn is_lit(g: u32) -> bool { return atomicLoad(&need[4u * g + 3u]) != 1u; }   // cascade.wgsl has_light
fn need_at(i: i32) -> u32 { return atomicLoad(&need[i]); }   // (blocks.wgsl)
fn need_put(i: i32, v: u32) { atomicStore(&need[i], v); }
fn wl(i: u32) -> u32 { return atomicLoad(&work[i]); }
fn ws(i: u32, v: u32) { atomicStore(&work[i], v); }
fn flat_wg(wid: vec3u, nwg: vec3u) -> u32 { return wid.x + wid.y * nwg.x; }
fn put(i: u32, n: u32) {
  let x = min(n, 65535u);
  args[3u * i] = x; args[3u * i + 1u] = select(0u, (n + x - 1u) / max(x, 1u), n > 0u); args[3u * i + 2u] = 1u;
}
const A_CELLS: u32 = 0u; const A_REACH: u32 = 1u; const A_NODES: u32 = 2u; const A_LOOK: u32 = 3u; const A_MEET: u32 = 4u; const A_CASC: u32 = 5u; const A_NEAR: u32 = 6u; const A_IRR: u32 = 7u; const A_MERGE: u32 = 9u;   // = schedule.rs

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) gid: vec3u) { if (gid.x < su.at.w) { ws(su.at.z + gid.x, 0u); } }

// ---- waiting slices (waits.wgsl)
// The stacks' top levels are runs of their own but share their slots, and so the nodes: those count as the first one's
fn owner(i: u32) -> u32 { return min(i, su.disp.w - 1u); }
fn node_run(node: u32) -> u32 {
  let gs = wait_slice(node, 0u); var i = 0u;
  while (i + 1u < su.disp.w && su.run[i + 1u].a.w <= gs) { i++; }
  return i;
}
// the least key of a node that may run this frame
fn first_key(node: u32) -> u32 { return select(NOW, 0u, wait_turn(node, su.n.y)); }
fn all_subs(i: u32) -> u32 { return (1u << (su.run[i].d.y / SUB_TEXELS)) - 1u; }

// A thread per node
@compute @workgroup_size(64)
fn count(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= su.slot.z) { return; }
  let at = wait_node(su.slot.xy, gid.x); let i = node_run(gid.x); ws(wait_part(at), 0u);
  for (var k = first_key(gid.x); k < KEYS; k++) { let n = wl(wait_count(at, k)); if (n > 0u) { atomicAdd(&work[hist(i, k)], n * SUB_TEXELS); } }
}

// Of key k, of which run i has more than it can run, the nodes whose turn it is take up to `texels`, from where the last time ended:
// each node all of it, the last one a part
fn part_out(i: u32, k: u32, texels: u32) {
  let R = su.run[i]; let all = k >= NOW; let turn = (WAIT_TURNS - su.n.y % WAIT_TURNS) % WAIT_TURNS;
  let base = R.a.w / WAIT_NODE; let m = (R.a.y * R.d.z + WAIT_TURNS * WAIT_NODE - 1u) / (WAIT_TURNS * WAIT_NODE) * select(1u, WAIT_TURNS, all);
  let cur = su.slot.w + i * WAIT_TURNS + turn; let first = wl(cur) % m; var left = texels / SUB_TEXELS; var x = 0u;
  for (; x < m && left > 0u; x++) {
    let j = (first + x) % m; let at = wait_node(su.slot.xy, base + select(j * WAIT_TURNS + turn, j, all));
    let n = min(wl(wait_count(at, k)), left); if (n > 0u) { ws(wait_part(at), n); left -= n; }
  }
  ws(cur, (first + x) % m);
}

// Slice gs of the runs that i owns runs now: to its run's lists, if its probe is there still (and doesn't wait for its first update,
// which traces all of it)
fn start(i: u32, gs: u32) {
  let w = wait_end(su.slot.xy, gs); let R = su.run[i]; let s = gs - R.a.w; let g = R.a.x + s / R.d.z; let q = pn[g];
  if (w == 0u || q.x > 5e8 || !is_lit(g)) { return; }
  let r = select(i, run_of(u32(q.w)), R.c.w != 0); let rd = (firstLeadingBit(w >> WAIT_KEY) & 1u) << 1u; let subs = w & all_subs(i);
  if (subs == all_subs(i)) { ws(wl(grant_at(r, L_SLICE)) + atomicAdd(&work[cnt_at(r, L_SLICE)], 1u), (s << 2u) | rd); return; }
  var n = wl(grant_at(r, L_SUB)) + atomicAdd(&work[cnt_at(r, L_SUB)], countOneBits(subs));
  for (var b = subs; b != 0u; b &= b - 1u) { ws(n, ((s * (R.d.y / SUB_TEXELS) + firstTrailingBit(b)) << 2u) | rd); n++; }
}

var<workgroup> w_part: array<u32, 32>;   // per mask: the sub-units that wait under the key only part of which runs

// A workgroup per node, a thread per mask of its
@compute @workgroup_size(32)
fn place(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let node = wid.x; let at = wait_node(su.slot.xy, node); let i = node_run(node); let least = wl(near_grant(G_KEY));
  for (var k = max(first_key(node), least); k < KEYS; k++) {
    if (wl(wait_count(at, k)) == 0u) { continue; }
    for (var b = wl(wait_mask(at, li, k)); b != 0u; b &= b - 1u) { start(i, wait_slice(node, 32u * li + firstTrailingBit(b))); }
  }
  // the next key's: as many as it was given, from where the node left off
  let part = wl(wait_part(at)); let x0 = wl(wait_from(at)); let w0 = x0 / 32u; var b = 0u; var n = 0u;
  if (part > 0u) {
    b = wl(wait_mask(at, li, least - 1u)); if (li == w0) { b &= 0xffffffffu << (x0 % 32u); }
    for (var x = b; x != 0u; x &= x - 1u) { n += wait_subs(wl(su.slot.x + wait_slice(node, 32u * li + firstTrailingBit(x)))); }
  }
  w_part[li] = n;
  workgroupBarrier();
  if (part == 0u) { return; }
  var end = 0u; var all = 0u;
  for (var x = 0u; x < 32u; x++) { let m = w_part[x]; all += m; if ((x + 32u - w0) % 32u < (li + 32u - w0) % 32u) { end += m; } }
  if (li == w0 && all <= part) { ws(wait_from(at), 32u * w0); }
  if (end > part) { return; }
  for (; b != 0u; b &= b - 1u) {
    let x = 32u * li + firstTrailingBit(b); let gs = wait_slice(node, x);
    end += wait_subs(wl(su.slot.x + gs)); if (end > part) { ws(wait_from(at), x); return; }
    start(i, gs);
  }
}

// ---- moving objects. A pose (schedule.rs MovedPose), POSE words: its bounding sphere, and its box's centre, axes and half
// extents, both holding it; whether it holds emitters, whose light reaches texels whose rays miss it. Per object there are two: where
// the last frame had it, and where it is.
const POSE: u32 = 20u;
// How far past the bounds a ray of entry e can still meet it: the hit tolerance and the field's reach, of the order of its voxel
fn moved_tol(e: u32) -> f32 { return .05 * lvx.c[e].x; }
// An emitter's light goes to the texels around its direction (hit.wgsl emit_texel): those whose centres are within this over
// the map's side of it, in radians (one texel along each axis of the map, which stretches lengths by less than 3).
const SPLAT: f32 = 2. * 1.41421356 * 3.;
const SPLAT_PAST: f32 = .25;  // the part of an interval's ends by which its emitters may lie outside it (hit.wgsl emit_past)
fn t3(i: u32) -> vec3f { return vec3f(tab[i], tab[i + 1u], tab[i + 2u]); }
fn pose_at(p: u32) -> u32 { return su.tab.z + POSE * p; }
fn run_of(e: u32) -> u32 { let nls = su.disp.w; return select(nls - 1u + e / nls, e % nls, e % nls + 1u < nls); }   // rings.rs
fn emits(p: u32) -> bool { return su.tab.y > 0u || tab[pose_at(p) + 19u] != 0.; }
// The ends of entry e's interval, and a little past them where emitters count
fn reach_ends(e: u32, lit: bool) -> vec2f {
  let past = select(0., SPLAT_PAST, lit);
  return vec2f(lvx.c[e].y * (1. - past), lvx.c[e].z * (1. + past));
}
// The distance from a probe of entry e within which an object changes what its near field holds, emitters past its end among it
fn near_end(e: u32, lit: bool) -> f32 { return lvx.c[e].y * (1. + select(0., SPLAT_PAST, lit)); }

// ---- the tree (blocks.wgsl). The box of the blocks in place m of level t of entry e's, and a cell more all round, past which none of
// its probes lies. A place whose blocks come from both ends of the window along an axis has all of it along that one.
struct Box { lo: vec3f, hi: vec3f }
fn tree_box(e: i32, t: i32, m: vec3i) -> Box {
  let B = block_dims(e); let f = block_first(e); let w = 1 << u32(2 * t); let a = m * w; let z = min(a + w, B);
  let both = (a < f) & (f < z); let b = select(a - f, a - f + B, a < f); let o = block_org(e); let s = lvx.c[e].x;
  let b0 = select(b, vec3i(0), both); let b1 = select(b + z - a, B, both);
  return Box(lvx.d[e].xyz + s * vec3f(b0 * BLOCK - o - 1), lvx.d[e].xyz + s * vec3f(b1 * BLOCK - o + 1));
}
// How far the sphere around pose p, as entry e's rays meet it, is from a box
fn pose_gap(p: u32, e: i32, b: Box) -> f32 { let o = pose_at(p); let c = t3(o); return distance(c, clamp(c, b.lo, b.hi)) - tab[o + 3u] - moved_tol(u32(e)); }
// a place in a list
fn pack_place(e: i32, m: vec3i) -> u32 { return u32(e) | (u32(m.x) << 6u) | (u32(m.y) << 14u) | (u32(m.z) << 22u); }
fn place_entry(w: u32) -> i32 { return i32(w & 63u); }
fn place_at(w: u32) -> vec3i { return vec3i((vec3u(w) >> vec3u(6u, 14u, 22u)) & vec3u(255u)); }
// thread li's of 4^3
fn of_four(li: u32) -> vec3i { return vec3i(vec3u(li, li >> 2u, li >> 4u) & vec3u(3u)); }
fn holds(at: i32) -> bool { return need_at(at + M_HAS) != 0u; }
fn news(at: i32) -> bool {
  let n = newest(at, (1u << u32(M_PLACED)) | (1u << u32(M_READ)) | (1u << u32(M_LINKS)));
  return n != 0u && n >= need_at(at + M_SEEN);
}
fn node_turn(e: i32, q: vec3i) -> bool { return (u32(e + q.x + 3 * q.y + 5 * q.z) + su.n.y) % TURNS == 0u; }
var<workgroup> w_has: atomic<u32>;

// A workgroup per top, a thread per node of it
@compute @workgroup_size(64)
fn tops(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = flat_wg(wid, nwg); let at = i32(su.tree.z) + MARK_WORDS * i32(min(i, su.tree.w - 1u)); let every = su.need.x != 0u;
  var e = 0; while (e + 1 < i32(su.disp.z) && lvx.marks[e + 1].z <= at) { e++; }
  let D = tree_dims(e, 2); let x = (at - lvx.marks[e].z) / MARK_WORDS;
  let q = 4 * vec3i(x % D.x, (x / D.x) % D.y, x / (D.x * D.y)) + of_four(li);
  let on = i < su.tree.w && (every || holds(at) || news(at));
  if (on && all(q < tree_dims(e, 1))) {
    let n = tree_at(e, 1, q); let has = holds(n); if (has) { atomicStore(&w_has, 1u); }
    let go = every || news(n) || (has && node_turn(e, q));
    if (go) { ws(su.tree.x + atomicAdd(&work[one_at(C_NODES)], 1u), pack_place(e, q)); }
  }
  workgroupBarrier();
  if (on && li == 0u) { need_put(at + M_SEEN, su.n.y); need_put(at + M_HAS, atomicLoad(&w_has)); }
}

// A workgroup per listed node, a thread per block of it
@compute @workgroup_size(64)
fn nodes(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = flat_wg(wid, nwg); let on = j < wl(one_at(C_NODES)); var w = 0u; if (on) { w = wl(su.tree.x + j); }
  let e = place_entry(w); let q = place_at(w); let m = 4 * q + of_four(li);
  if (on && all(m < block_dims(e))) {
    let at = tree_at(e, 0, m); let has = holds(at); if (has) { atomicStore(&w_has, 1u); }
    let go = su.need.x != 0u || news(at) || (has && node_turn(e, q));
    if (go) { ws(su.tree.y + atomicAdd(&work[one_at(C_LOOK)], 1u), pack_place(e, m)); }
  }
  workgroupBarrier();
  if (on && li == 0u) { let at = tree_at(e, 1, q); need_put(at + M_SEEN, su.n.y); need_put(at + M_HAS, atomicLoad(&w_has)); }
}
// The probe in cell li of the block at place m of entry e; -1: none
fn block_probe(e: i32, m: vec3i, li: u32) -> i32 {
  let f = block_first(e); let b = select(m - f, m - f + block_dims(e), m < f); let c = b * BLOCK - block_org(e) + of_four(li); let D = lvx.b[e];
  if (any(c < vec3i(0)) || any(c >= D.xyz)) { return -1; }
  let v = c + lvx.o[e].xyz; let t = select(v, v - D.xyz, v >= D.xyz);   // entries.wgsl cell_off
  return bitcast<i32>(need_at(i32(su.need.y) + D.w + t.x + D.x * (t.y + D.y * t.z)));
}

// ---- what the poses reach. A thread per pose and level entry: the nodes that hold probes it reaches go to the list of `meet`, two words
// each: the pose and the entry, and the place. Along an axis the window's blocks b0 to b1 that its box touches lie at places from
// b0 + block_first on, past the last from 0 on again.
fn next_node(p: i32, n: i32) -> i32 { let m = p % n; return p + min(BLOCK - m % 4, n - m); }
@compute @workgroup_size(64)
fn movers(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = flat_wg(wid, nwg) * 64u + li; let ne = su.disp.z; if (i >= su.tab.w * ne) { return; }
  let p = i / ne; let e = i32(i % ne); let o = pose_at(p); let s = lvx.c[e].x; let far = reach_ends(u32(e), emits(p)).y; let D = vec3f(lvx.b[e].xyz);
  let c = (t3(o) - lvx.d[e].xyz) / s; let r = (tab[o + 3u] + moved_tol(u32(e)) + far) / s + 1.;
  if (any(c + r < vec3f(0.)) || any(c - r >= D)) { return; }
  let B = block_dims(e); let g = block_org(e); let f = block_first(e);
  let p0 = (vec3i(clamp(floor(c - r), vec3f(0.), D - 1.)) + g) / BLOCK + f; let p1 = (vec3i(clamp(floor(c + r), vec3f(0.), D - 1.)) + g) / BLOCK + f;
  let q0 = (p0 % B) / 4;
  for (var z = p0.z; z <= p1.z; z = next_node(z, B.z)) {
    let qz = (z % B.z) / 4; if (z != p0.z && qz == q0.z) { break; }   // (the last is the first, whose blocks come from both ends of the window)
    for (var y = p0.y; y <= p1.y; y = next_node(y, B.y)) {
      let qy = (y % B.y) / 4; if (y != p0.y && qy == q0.y) { break; }
      for (var x = p0.x; x <= p1.x; x = next_node(x, B.x)) {
        let qx = (x % B.x) / 4; if (x != p0.x && qx == q0.x) { break; }
        let q = vec3i(qx, qy, qz); if (!holds(tree_at(e, 1, q)) || pose_gap(p, e, tree_box(e, 1, q)) >= far) { continue; }
        let n = atomicAdd(&work[one_at(C_MEET)], 1u); if (n < su.more.w) { let at = su.lists.y + 2u * n; ws(at, (p << 6u) | u32(e)); ws(at + 1u, pack_place(e, q)); }
      }
    }
  }
}
// A workgroup per pose and node, a thread per block of it: those that hold probes it reaches go to the list of `cells`, as above
@compute @workgroup_size(64)
fn meet(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = flat_wg(wid, nwg); if (j >= min(wl(one_at(C_MEET)), su.more.w)) { return; }
  let w = wl(su.lists.y + 2u * j); let p = w >> 6u; let e = i32(w & 63u); let m = 4 * place_at(wl(su.lists.y + 2u * j + 1u)) + of_four(li);
  if (any(m >= block_dims(e)) || !holds(tree_at(e, 0, m))) { return; }
  let d = pose_gap(p, e, tree_box(e, 0, m)); if (d >= reach_ends(u32(e), emits(p)).y) { return; }
  if (d < 0.) { mark_block(e, m, M_MOVER, su.n.y); }
  let n = atomicAdd(&work[one_at(C_CELLS)], 1u); if (n < su.more.w) { let at = su.more.y + 2u * n; ws(at, w); ws(at + 1u, pack_place(e, m)); }
}

// Marks the block of probe g; and those of the probes that merge it: in the entries below its own those within a cell of its cell's
// middle, which may lie a cell of theirs outside their own
fn cell_at(g: u32) -> vec3i { return index_cell(i32(pn[g].w), i32(pn[su.n.w + g].w)); }
fn mark_slot(g: u32, kind: i32) { let e = i32(pn[g].w); mark_block(e, cell_block(e, cell_at(g)), kind, su.n.y); }
fn mark_below(g: u32) {
  let e = i32(pn[g].w); let n = i32(su.disp.w); let r = lvx.c[e].x; let mid = lvx.d[e].xyz + (vec3f(cell_at(g)) + .5) * r;
  for (var j = 0; j < 2; j++) {   // the next finer level's; for a stack's top also the stack before's (rings.rs parent_entry)
    let d = e - select(1, n, j == 1); let there = select(e % n != 0, e % n + 1 == n && d >= 0, j == 1);
    if (!there) { continue; }
    let s = lvx.c[d].x; let a = floor((mid - r - lvx.d[d].xyz) / s - 1.); let z = floor((mid + r - lvx.d[d].xyz) / s + 1.); let D = vec3f(lvx.b[d].xyz);
    if (any(z < vec3f(0.)) || any(a >= D)) { continue; }
    let o = block_org(d); let f = block_first(d); let B = block_dims(d);
    let b0 = (vec3i(max(a, vec3f(0.))) + o) / BLOCK; let b1 = (vec3i(min(z, D - 1.)) + o) / BLOCK;
    for (var bz = b0.z; bz <= b1.z; bz++) { for (var by = b0.y; by <= b1.y; by++) { for (var bx = b0.x; bx <= b1.x; bx++) {
      let w = vec3i(bx, by, bz) + f; mark_block(d, select(w, w - B, w >= B), M_LINKS, su.n.y);
    } } }
  }
}

fn bit(i: u32, c: u32, k: u32) -> bool { return ((wl(mask_at(i, c, k / 32u)) >> (k % 32u)) & 1u) != 0u; }

// A workgroup per pose and block: the probes the pose reaches. One within whose near field it comes integrates again, as it may be
// buried now, and its near field is due; one whose interval it reaches goes to the list of `reach`, three words per 64 slices. (The
// slices of a fine probe that nothing visible reads wait for the sweep, or until something does. Near fields have no sweep.)
@compute @workgroup_size(64)
fn cells(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = flat_wg(wid, nwg); if (j >= min(wl(one_at(C_CELLS)), su.more.w)) { return; }
  let w = wl(su.more.y + 2u * j); let p = w >> 6u; let e = w & 63u;
  let g0 = block_probe(i32(e), place_at(wl(su.more.y + 2u * j + 1u)), li); if (g0 < 0) { return; }
  let g = u32(g0); let i = run_of(e); let R = su.run[i]; let k = g - R.a.x; let st = su.n.y;
  if (!is_lit(g)) { return; }
  let o = pose_at(p); let P = pn[g].xyz; let ends = reach_ends(e, emits(p));
  let d = length(t3(o) - P); let rr = tab[o + 3u] + moved_tol(e);
  let q = P - t3(o + 4u); let l = vec3f(dot(q, t3(o + 7u)), dot(q, t3(o + 10u)), dot(q, t3(o + 13u)));
  let far = max(d - rr, length(max(abs(l) - t3(o + 16u) - moved_tol(e), vec3f(0.))));
  if (far >= ends.y) { return; }
  if (far < near_end(e, emits(p))) {
    if ((R.b.w & COARSE) != 0u) { ws(state(g, AROUND), st); near_late(g); integrate(g); }
    if (d + rr < ends.x) { return; }
  }
  if (!(bit(i, READ, k) || (R.b.w & FINE) == 0u)) { return; }
  let m = (R.d.z + 63u) / 64u; let n = atomicAdd(&work[one_at(C_REACH)], m);
  for (var x = 0u; x < m && n + x < su.more.w; x++) { let at = su.more.z + 3u * (n + x); ws(at, g); ws(at + 1u, p); ws(at + 2u, (x << 6u) | e); }
}

fn oct_dec(e: vec2f) -> vec3f {
  var v = vec3f(e, 1. - abs(e.x) - abs(e.y));
  if (v.z < 0.) { let s = select(vec2f(-1.), vec2f(1.), v.xy >= vec2f(0.)); v = vec3f((1. - abs(v.yx)) * s, v.z); }
  return normalize(v);
}
fn z_dec(j: u32) -> vec2u {   // cascade.wgsl z_dec
  var v = vec2u(j, j >> 1u) & vec2u(0x55555555u);
  v = (v | (v >> vec2u(1u))) & vec2u(0x33333333u);
  v = (v | (v >> vec2u(2u))) & vec2u(0x0f0f0f0fu);
  return (v | (v >> vec2u(4u))) & vec2u(0x00ff00ffu);
}
// Whether the cone of directions C (axis, half angle) holds one within `lim` of u
fn cone_near(C: vec4f, u: vec3f, lim: f32) -> bool { return C.w + lim >= PI || dot(C.xyz, u) >= cos(C.w + lim); }

// A thread per slice of a probe that a pose reaches: of its sub-units those with a ray that meets the object, or that an
// emitter's light goes to which the object holds or may hide, wait from now on.
@compute @workgroup_size(64)
fn reach(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = flat_wg(wid, nwg); if (j >= min(wl(one_at(C_REACH)), su.more.w)) { return; }
  let g = wl(su.more.z + 3u * j); let p = wl(su.more.z + 3u * j + 1u); let w = wl(su.more.z + 3u * j + 2u); let e = w & 63u;
  let i = run_of(e); let R = su.run[i]; let s = (w >> 6u) * 64u + li;
  if (s >= R.d.z) { return; }
  let o = pose_at(p); let P = pn[g].xyz; let v = t3(o) - P; let d = length(v); let rr = tab[o + 3u] + moved_tol(e);
  let lim = select(PI, asin(min(rr / max(d, 1e-30), 1.)), d > rr); let un = select(vec3f(0., 0., 1.), v / max(d, 1e-30), d > 0.);
  let q = P - t3(o + 4u); let A = mat3x3f(t3(o + 7u), t3(o + 10u), t3(o + 13u)); let l = q * A; let he = t3(o + 16u) + moved_tol(e);
  let glows = tab[o + 19u] != 0.; let splat = SPLAT / f32(R.a.z); let ends = reach_ends(e, emits(p)); let iv = lvx.c[e].yz;
  let n_subs = R.d.y / SUB_TEXELS; var subs = 0u;
  for (var b = 0u; b < n_subs; b++) {
    let at = R.d.x + 4u * (s * n_subs + b); let C = vec4f(t3(at), tab[at + 3u]);
    if (!cone_near(C, un, lim + select(0., splat, glows))) { continue; }
    if (glows) { subs |= 1u << b; continue; }
    for (var x = 0u; x < SUB_TEXELS; x++) {
      let rd = oct_dec((vec2f(z_dec((s * n_subs + b) * SUB_TEXELS + x)) + .5) / f32(R.a.z) * 2. - 1.);
      let c = v - rd * clamp(dot(rd, v), iv.x, iv.y);
      if (dot(c, c) >= rr * rr) { continue; }
      var y = rd * A; y = select(y, vec3f(1e-20), abs(y) < vec3f(1e-20));   // (along a slab: in it or not at every distance)
      let ta = (-he - l) / y; let tb = (he - l) / y; let t0 = min(ta, tb); let t1 = max(ta, tb);
      if (max(max(t0.x, t0.y), max(t0.z, iv.x)) <= min(min(t1.x, t1.y), min(t1.z, iv.y))) { subs |= 1u << b; break; }
    }
  }
  // the emitters it may hide from the probe
  for (var m = 0u; m < su.tab.y; m++) {
    let E = su.tab.x + 4u * m; let to = t3(E) - P; let er = tab[E + 3u]; let far = max(length(to), 1e-6);
    if (far - er >= ends.y || far + er < ends.x || d - rr >= far + er) { continue; }
    let ue = to / far; let wide = select(PI, asin(min(er / far, 1.)), far > er);
    if (!(lim + wide >= PI || dot(ue, un) >= cos(lim + wide))) { continue; }
    for (var b = 0u; b < n_subs; b++) {
      let at = R.d.x + 4u * (s * n_subs + b);
      if (cone_near(vec4f(t3(at), tab[at + 3u]), ue, wide + splat)) { subs |= 1u << b; }
    }
  }
  if (subs != 0u) {
    let k = g - R.a.x;
    wait_for(su.slot.xy, R.a.w + k * R.d.z + s, NOW + u32(bit(i, DIRECT, k)), subs);
  }
}

// ---- the probes. The run and the first probe of workgroup wg of a dispatch over all runs, `size` probes a workgroup
fn share_of(wg: u32, size: u32) -> vec2u {
  var w = wg;
  for (var i = 0u; i < su.n.x; i++) {
    let m = (su.run[i].a.y + size - 1u) / size; if (w < m) { return vec2u(i, w * size); }
    w -= m;
  }
  return vec2u(su.n.x, 0u);
}
// Entry e of a stack above the first (not its top level): whether the probe at p lies deep inside the selection box of the stack
// below, past its band and two of its own cells: no lookup reads it, it updates only as a parent.
fn inside_finer(e: i32, p: vec3f) -> bool {
  let nls = i32(su.disp.w); let j = e / nls; if (j == 0 || e % nls == nls - 1) { return false; }
  let m = lvx.ring_lo[j - 1].w + 2. * lvx.c[e].x;
  return all(p > lvx.ring_lo[j - 1].xyz + m) && all(p < lvx.ring_hi[j - 1].xyz - m);
}
// Which of IDLE_SWEEPS sweeps an idle probe runs in, by its cell: of every 2 x 2 x 2 cells two in each
fn idle_turn(e: i32, p: vec3f) -> u32 {
  let c = vec3i(floor((p - lvx.d[e].xyz) / lvx.c[e].x)) & vec3i(1);
  var turn = array<u32, 8>(0u, 2u, 3u, 1u, 1u, 3u, 2u, 0u);
  return turn[c.x + 2 * c.y + 4 * c.z];
}
// How many quarters of a doubling a near field's wait is past its period, from a 16th of it on
fn near_key(wait: u32, period: u32) -> u32 { return u32(clamp(floor(4. * log2(f32(wait) / f32(period))) + 16., 0., f32(NEAR_KEYS - 1u))); }

// A workgroup per listed block, a thread per cell: its probe's bits in the masks
@compute @workgroup_size(64)
fn look(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = flat_wg(wid, nwg); let on = j < wl(one_at(C_LOOK)); var w = 0u; if (on) { w = wl(su.tree.y + j); }
  let e = place_entry(w); let m = place_at(w); var g = -1; if (on) { g = block_probe(e, m, li); }
  if (g >= 0) {
    atomicStore(&w_has, 1u);
    let i = run_of(u32(e)); let k = u32(g) - su.run[i].a.x; let bits = probe(i, k); let b = 1u << (k % 32u);
    for (var c = 0u; c < MASKS; c++) {
      let now = ((bits >> c) & 1u) != 0u; if (bit(i, c, k) == now) { continue; }
      if (now) { set_bits(i, c, k / 32u, b); } else { drop_bits(i, c, k / 32u, b); }
    }
  }
  workgroupBarrier();
  if (!on || li != 0u) { return; }
  let has = atomicLoad(&w_has); let at = tree_at(e, 0, m); need_put(at + M_SEEN, su.n.y); need_put(at + M_HAS, has);
  if (has != 0u) { need_put(tree_at(e, 1, m / 4) + M_HAS, 1u); need_put(tree_at(e, 2, m / 16) + M_HAS, 1u); }
}
// Of the probes in `m`, 32 from word w of run i's masks on, those still there. (A slot that lost its probe, or of those that the
// stacks' top levels share went to another's, leaves the masks here.)
fn alive(i: u32, w: u32, m: u32) -> u32 {
  let R = su.run[i]; var gone = 0u;
  for (var b = m; b != 0u; b &= b - 1u) {
    let k = firstTrailingBit(b); let q = pn[R.a.x + 32u * w + k]; if (q.x > 5e8 || (R.c.w != 0 && i32(q.w) != R.c.x)) { gone |= 1u << k; }
  }
  if (gone != 0u) { for (var c = 0u; c < MASKS; c++) { drop_bits(i, c, w, gone); } }
  return m & ~gone;
}

// The masks probe k of run i is in, a bit each. What it is due for beside: all its slices wait from now on where its links
// changed or a parent started after it, as its light is of others than it has now, and where something reads it again that the
// sweeps passed by; its near field is out of date once its light or that around it changed (its hits read the light as the frame before
// left it) or a moving object came near.
fn probe(i: u32, k: u32) -> u32 {
  let R = su.run[i]; let g = R.a.x + k; let st = su.n.y; let q = pn[g]; let e = i32(q.w);
  // active: near enough to the eye, or merged by an active one
  let s = lvx.c[e].x; let linked = wl(state(g, LINKED));
  let here = distance(q.xyz, su.cam.xyz) <= su.cam.w * s / lvx.c[0].x + 3. * s && !inside_finer(e, q.xyz);
  if (!(here || (linked != 0u && linked + HOLD > st))) { return 0u; }
  // (a mark comes up from the finer levels, run by run, as `look` goes through them: on their turns at the latest)
  let hold = HOLD + (TURNS + 1u) * i;
  let m0 = atomicLoad(&need[4u * g]); let m1 = atomicLoad(&need[4u * g + 1u]);
  let px = su.disp.y != 0u || (m0 != 0u && m0 + hold > st); let rd = px || (m1 != 0u && m1 + hold > st);
  let own = max(atomicLoad(&need[4u * g + 2u]), wl(state(g, AROUND))); let started = wl(state(g, STARTED));
  var ready = (R.b.w & MERGES) == 0u; var due = wl(relinked(g)) != 0u; var around = own; var lone = true;
  if (!ready) {
    for (var j = 0u; j < 8u; j++) {
      let x = par[g].idx[j / 4u][j % 4u]; lone = lone && x == -1; if (x < 0) { continue; }
      let p = u32(R.c.z + x);
      if (is_lit(p)) { ready = true; due = due || wl(state(p, STARTED)) > started; }
      // (`look` goes through a parent next that was not merged, or read, before. That light changed around it, it and the other probes that
      // merge it find on their turns)
      let pl = wl(state(p, LINKED)); if (pl + LATENCY <= st) { atomicMax(&work[state(p, LINKED)], st); if (pl == 0u || pl + HOLD <= st) { mark_slot(p, M_LINKS); } }
      let p0 = atomicLoad(&need[4u * p]); if (px && p0 + LATENCY <= m0) { atomicMax(&need[4u * p], m0); if (p0 == 0u || p0 + HOLD <= m0) { mark_slot(p, M_READ); } }
      let p1 = atomicLoad(&need[4u * p + 1u]); if (rd && p1 + LATENCY <= m1) { atomicMax(&need[4u * p + 1u], m1); if (p1 == 0u || p1 + HOLD <= m1) { mark_slot(p, M_READ); } }
      let pa = wl(state(p, AROUND)); if (own > pa) { atomicMax(&work[state(p, AROUND)], own); }
      around = max(around, pa);
    }
  }
  if (!ready && !lone && !is_lit(g)) { return 0u; }   // (its parents are still to come, or to get light. One that has light goes on within its rays' reach)
  let direct = u32(px) << DIRECT;
  if (!is_lit(g)) { return direct | (1u << select(LATER, NEW, rd)); }
  let idle = (R.b.w & FINE) != 0u;
  if (due || (idle && rd && !bit(i, READ, k) && started + LATENCY < st)) {
    ws(relinked(g), 0u); ws(state(g, STARTED), st); mark_below(g);
    for (var x = 0u; x < R.d.z; x++) { wait_for(su.slot.xy, R.a.w + k * R.d.z + x, NOW + u32(px), all_subs(i)); }
  }
  if ((R.b.w & COARSE) != 0u && around != 0u && around >= wl(state(g, NEAR_AT))) { near_late(g); }
  if (rd) { return direct | (1u << READ); }
  if (!idle) { return 15u << REST; }
  return 1u << (REST + idle_turn(e, q.xyz));
}

// How overdue probe g's near field is, if it is out of date, from 1 on; 0: it traced less than LATENCY frames ago. px, rd: the probe is read
fn near_due(i: u32, g: u32, px: bool, rd: bool) -> u32 {
  let wait = su.n.y - wl(state(g, NEAR_AT)); if (wait < LATENCY) { return 0u; }
  return 1u + near_key(wait, su.run[i].d.w * select(select(4u, 2u, rd), 1u, px));
}
// Of the active probes of word w of run i's masks (not among them: those that wait for their first update) those whose near field is out of date
fn nears_of(i: u32, w: u32) -> u32 {
  let m = near_bits(su.run[i].a.x + 32u * w); if (m == 0u) { return 0u; }
  return m & (wl(mask_at(i, READ, w)) | wl(mask_at(i, REST, w)) | wl(mask_at(i, REST + 1u, w)) | wl(mask_at(i, REST + 2u, w)) | wl(mask_at(i, REST + 3u, w)));
}
// A thread per word of a run's masks
@compute @workgroup_size(64)
fn nears(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let at = share_of(flat_wg(wid, nwg), 64u * 32u); let i = at.x; if (i >= su.n.x) { return; }
  let w = at.y / 32u + li; if (w >= su.run[i].b.x || (su.run[i].b.w & COARSE) == 0u) { return; }
  let px = wl(mask_at(i, DIRECT, w)); let rd = wl(mask_at(i, READ, w));
  for (var b = alive(i, w, nears_of(i, w)); b != 0u; b &= b - 1u) {
    let k = firstTrailingBit(b); let due = near_due(i, su.run[i].a.x + 32u * w + k, ((px >> k) & 1u) != 0u, ((rd >> k) & 1u) != 0u);
    if (due > 0u) { atomicAdd(&work[near_hist(due - 1u)], 1u); }
  }
}

@compute @workgroup_size(1)
fn sizes() {
  put(A_CELLS, min(wl(one_at(C_CELLS)), su.more.w)); put(A_REACH, min(wl(one_at(C_REACH)), su.more.w));
  put(A_NODES, wl(one_at(C_NODES))); put(A_LOOK, wl(one_at(C_LOOK)));
  put(A_MEET, min(wl(one_at(C_MEET)), su.more.w));
}

// ---- sharing out the work
// How many bits of class c run i has before probe k; and the probe after the m0-th (m0 >= 1)
fn rank(i: u32, c: u32, k: u32) -> u32 {
  let w = k / 32u; let n = w / NODE; var s = 0u;
  for (var x = 0u; x < n; x++) { s += wl(node_at(i, c, x)); }
  for (var x = n * NODE; x < w; x++) { s += countOneBits(wl(mask_at(i, c, x))); }
  if (k % 32u != 0u) { s += countOneBits(wl(mask_at(i, c, w)) & ((1u << (k % 32u)) - 1u)); }
  return s;
}
fn after_bit(i: u32, c: u32, m0: u32) -> u32 {
  let W = su.run[i].b.x; var m = m0; var n = 0u;
  for (; (n + 1u) * NODE < W; n++) { let s = wl(node_at(i, c, n)); if (s >= m) { break; } m -= s; }
  var w = n * NODE;
  for (; w + 1u < W; w++) { let s = countOneBits(wl(mask_at(i, c, w))); if (s >= m) { break; } m -= s; }
  var b = wl(mask_at(i, c, w));
  for (var x = 1u; x < m; x++) { b &= b - 1u; }
  return 32u * w + firstTrailingBit(b) + 1u;
}
fn step_texels(i: u32) -> u32 { return su.run[i].a.z * su.run[i].a.z / DIRS; }
var<private> steps: array<u32, 64>;   // per run the sweeps' entries

// Sweep `s` (0: what nothing visible reads, 1: what something does) goes on from where it is for up to `texels` more, at most
// DIRS / LATENCY steps: a round takes LATENCY frames at least. Its state: the step since the first (DIRS of them a round), its run's place
// from the coarsest on, the next probe. Returns the texels left.
fn sweep(s: u32, texels: u32) -> u32 {
  let at = su.more.x + 4u * s; var step = wl(at); var j = wl(at + 1u); var k = wl(at + 2u); var left = texels; let n = su.n.x;
  for (var x = 0u; x < DIRS / LATENCY * n; x++) {
    let i = n - 1u - j; let c = select(REST + (step / DIRS) % IDLE_SWEEPS, READ, s == 1u); let t = step_texels(i);
    var had = 0u; if (k > 0u) { had = rank(i, c, k); }
    let m = wl(tot_at(i, c)) - had; let fit = min(m, left / t); let G = grant_at(i, G_SWEEP + 4u * s);
    if (x < n) { ws(G, step); ws(G + 1u, k); }
    steps[i] += fit; left -= fit * t;
    if (fit < m) {
      if (fit > 0u) { k = after_bit(i, c, had + fit); ws(G + 2u, step); ws(G + 3u, k); }
      break;
    }
    ws(G + 2u, step); ws(G + 3u, su.run[i].a.y); k = 0u; j++;
    if (j == n) { j = 0u; step++; }
  }
  ws(at, step); ws(at + 1u, j); ws(at + 2u, k);
  return left;
}
fn portion(x: u32, num: u32, den: u32) -> u32 { return min(u32(f32(x) * (f32(num) / f32(max(den, 1u)))), x); }

@compute @workgroup_size(1)
fn choose() {
  let n = su.n.x; let cap = su.n.z;
  // the near fields: the longest overdue
  var near = 0u; let most = cap / NEAR_SHARE / NEAR_COST; var key = NEAR_KEYS; var some = 0u;
  while (key > 0u && near < most) { key--; some = min(wl(near_hist(key)), most - near); near += some; }
  ws(near_grant(0u), key + 1u); ws(near_grant(1u), some);
  let left = cap - near * NEAR_COST;
  // what the sweeps can use, what waits
  let turn = REST + (wl(su.more.x) / DIRS) % IDLE_SWEEPS;
  var read = 0u; var idle = 0u; var wait = 0u; var keys: array<u32, KEYS>;
  for (var i = 0u; i < n; i++) {
    let rr = su.run[i].a.z * su.run[i].a.z; read += wl(tot_at(i, READ)) * rr; idle += wl(tot_at(i, turn)) * rr;
    for (var k = 0u; k < KEYS; k++) { let h = wl(hist(i, k)); keys[k] += h; wait += h; }
    for (var x = G_SWEEP; x < GRANT; x++) { ws(grant_at(i, x), 0u); }
  }
  let want_read = (read + LATENCY - 1u) / LATENCY; let want_rest = (idle + LATENCY - 1u) / LATENCY;
  let follow = left - min(want_read + want_rest, left / 2u);
  // the new cells' probes: those that something visible reads before the others, and of each coarse levels first: a finer one runs
  // once no coarser one waits, which it merges (the marks of what is read go on to the parents). They get half of what
  // follows changes, or what the waiting slices leave, and one probe runs at least.
  var room = max(follow / 2u, follow - min(wait, follow)); var used = 0u; var ends: array<vec2u, 64>; var fresh: array<u32, 64>;
  for (var x = 0u; x < 2u * n; x++) {
    let i = n - 1u - x % n; let R = su.run[i]; let c = x / n; let m = wl(tot_at(i, select(NEW, LATER, c == 1u))); if (m == 0u) { continue; }
    let cost = R.a.z * R.a.z + select(0u, NEAR_COST, (R.b.w & COARSE) != 0u);
    let fit = min(max(room / cost, u32(used == 0u)), m);
    if (fit > 0u) { ends[i][c] = after_bit(i, select(NEW, LATER, c == 1u), fit); fresh[i] += fit * R.d.z; used += fit * cost; room -= min(fit * cost, room); }
    if (fit < m) { break; }
  }
  var run_wait = min(wait, follow - min(used, follow));
  let swept = min(left - min(used + run_wait, left), want_read + want_rest);
  run_wait = min(wait, left - min(used + swept, left));
  // the waiting slices, the largest changes first; the key only part of which fits is shared in proportion
  var least = KEYS; var sum = 0u;
  while (least > 0u && sum + keys[least - 1u] <= run_wait) { least--; sum += keys[least]; }
  let spare = run_wait - sum; ws(near_grant(G_KEY), least);
  // the sweeps: what something visible reads gets two thirds, or its part of the texels where that is more; each what the other leaves
  let first = min(want_read, max(swept / 3u * 2u, portion(swept, read, read + idle)));
  let kept = min(want_read, swept - min(want_rest, swept - first));
  let over = sweep(0u, swept - kept);
  _ = sweep(1u, kept + over);
  // the lists, one after the other: per run its slices of new cells, sub-units, steps, slices
  var at = su.lists.x; var texels = 0u;
  for (var i = 0u; i < n; i++) {
    if (owner(i) == i) {
      texels = 0u; for (var k = least; k < KEYS; k++) { texels += wl(hist(i, k)); }
      if (least > 0u && spare > 0u) { let p = portion(wl(hist(i, least - 1u)), spare, keys[least - 1u]); if (p > 0u) { part_out(i, least - 1u, p); texels += p; } }
    }
    ws(grant_at(i, L_NEW), at); at += fresh[i];
    ws(grant_at(i, L_SUB), at); at += texels / SUB_TEXELS;
    ws(grant_at(i, L_STEP), at); at += steps[i];
    ws(grant_at(i, L_SLICE), at); at += texels / su.run[i].d.y;
    ws(grant_at(i, G_NEW), ends[i].x); ws(grant_at(i, G_LATER), ends[i].y);
  }
}

// ---- the lists
// The bits of word w that lie in [a, b)
fn below(w: u32, b: u32) -> u32 { let n = clamp(b, 32u * w, 32u * w + 32u) - 32u * w; return select((1u << (n % 32u)) - 1u, 0xffffffffu, n == 32u); }
fn within(w: u32, a: u32, b: u32) -> u32 { return below(w, b) & ~below(w, a); }
// Lists a coarse probe for near_irr.wgsl, once a frame; the cascades list the others whose light changes (cascade.wgsl integrate)
fn integrate(g: u32) {
  if (atomicMax(&work[state(g, INTEGRATES)], su.n.y) >= su.n.y) { return; }
  ws(su.lists.w + su.n.w + atomicAdd(&work[su.lists.z + 1u], 1u), g << 1u);
}
fn near_put(g: u32) { atomicAnd(&work[near_word(g)], ~(1u << (g % 32u))); ws(atomicAdd(&work[one_at(C_NEAR)], 1u), g << 1u); ws(state(g, NEAR_AT), su.n.y); integrate(g); }

// A thread per word of a run's masks
@compute @workgroup_size(64)
fn emit(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let at = share_of(flat_wg(wid, nwg), 64u * 32u); let i = at.x; if (i >= su.n.x) { return; }
  let R = su.run[i]; let w = at.y / 32u + li; if (w >= R.b.x) { return; }
  let px = wl(mask_at(i, DIRECT, w)); let coarse = (R.b.w & COARSE) != 0u; let g0 = R.a.x + 32u * w; let st = su.n.y;
  // new cells' probes, all their slices
  let nw = alive(i, w, (wl(mask_at(i, NEW, w)) & below(w, wl(grant_at(i, G_NEW)))) | (wl(mask_at(i, LATER, w)) & below(w, wl(grant_at(i, G_LATER)))));
  if (nw != 0u) {
    var n = wl(grant_at(i, L_NEW)) + atomicAdd(&work[cnt_at(i, L_NEW)], countOneBits(nw) * R.d.z);
    for (var b = nw; b != 0u; b &= b - 1u) {
      let k = firstTrailingBit(b); let rd = (px >> k) & 1u;
      for (var s = 0u; s < R.d.z; s++) { ws(n, (((32u * w + k) * R.d.z + s) << 2u) | (rd << 1u) | 1u); n++; }
      ws(state(g0 + k, STARTED), st); ws(relinked(g0 + k), 0u); mark_below(g0 + k); mark_slot(g0 + k, M_LINKS);
      if (coarse) { near_put(g0 + k); }
    }
  }
  // the sweeps' steps
  for (var s = 0u; s < 2u; s++) {
    let G = grant_at(i, G_SWEEP + 4u * s); let a = vec4u(wl(G), wl(G + 1u), wl(G + 2u), wl(G + 3u)); if (a.w == 0u) { continue; }
    for (var x = a.x; x <= a.z; x++) {
      let c = select(REST + (x / DIRS) % IDLE_SWEEPS, READ, s == 1u);
      let m = alive(i, w, wl(mask_at(i, c, w)) & within(w, select(0u, a.y, x == a.x), select(R.a.y, a.w, x == a.z)));
      if (m == 0u) { continue; }
      var n = wl(grant_at(i, L_STEP)) + atomicAdd(&work[cnt_at(i, L_STEP)], countOneBits(m));
      for (var b = m; b != 0u; b &= b - 1u) {
        let k = firstTrailingBit(b); ws(n, (((32u * w + k) * DIRS + x % DIRS) << 2u) | (((px >> k) & 1u) << 1u)); n++;
      }
    }
  }
  if (!coarse) { return; }
  // the near fields
  let least = wl(near_grant(0u)); let some = wl(near_grant(1u));
  let rd = wl(mask_at(i, READ, w));
  for (var b = nears_of(i, w); b != 0u; b &= b - 1u) {
    let k = firstTrailingBit(b); let key = near_due(i, g0 + k, ((px >> k) & 1u) != 0u, ((rd >> k) & 1u) != 0u); if (key == 0u || key < least) { continue; }
    if (key == least && atomicAdd(&work[one_at(C_NEAR_PART)], 1u) >= some) { continue; }
    near_put(g0 + k);
  }
}

var<private> n_seg: u32 = 0u;
var<private> n_wg: u32 = 0u;
// A segment of the cascades (cascade.wgsl Casc)
fn segment(i: u32, at: u32, n: u32, mode: u32, per: u32, texels: u32) {
  if (n == 0u) { return; }
  let o = 8u + 8u * n_seg; let R = su.run[i];
  waves_out[o] = u32(R.c.x); waves_out[o + 1u] = u32(R.c.y); waves_out[o + 2u] = u32((R.b.w & MERGES) != 0u); waves_out[o + 3u] = n_wg;
  waves_out[o + 4u] = at; waves_out[o + 5u] = n; waves_out[o + 6u] = mode; waves_out[o + 7u] = per;
  n_seg++; n_wg += (n * texels + 63u) / 64u;
}
fn dispatch_words(j: u32, first: u32, n: u32) {   // hit_put.wgsl Disp
  let o = j * su.disp.x;
  disp_out[o] = first; disp_out[o + 1u] = n; disp_out[o + 2u] = su.need.w + first * 64u * SCR_WORDS; disp_out[o + 3u] = su.hits.x;
  disp_out[o + 4u] = su.hits.y; disp_out[o + 5u] = su.hits.z; disp_out[o + 6u] = su.hits.w; disp_out[o + 7u] = 0u;
}

@compute @workgroup_size(1)
fn waves() {
  for (var x = 0u; x < su.n.x; x++) {   // parents first
    let i = su.n.x - 1u - x; let first = n_wg; let t = su.run[i].d.y;
    segment(i, wl(grant_at(i, L_NEW)), wl(cnt_at(i, L_NEW)), 1u, 0u, t);
    segment(i, wl(grant_at(i, L_SUB)), wl(cnt_at(i, L_SUB)), 1u, SUB_TEXELS, SUB_TEXELS);
    segment(i, wl(grant_at(i, L_STEP)), wl(cnt_at(i, L_STEP)), 1u, step_texels(i), step_texels(i));
    segment(i, wl(grant_at(i, L_SLICE)), wl(cnt_at(i, L_SLICE)), 1u, 0u, t);
    dispatch_words(1u + x, first, n_wg - first); put(A_MERGE + x, n_wg - first);
  }
  waves_out[0] = n_seg;
  dispatch_words(0u, 0u, n_wg); put(A_CASC, n_wg); put(A_NEAR, wl(one_at(C_NEAR)));
}

@compute @workgroup_size(1)
fn after() {
  put(A_IRR, (wl(su.lists.z) + 63u) / 64u); put(A_IRR + 1u, wl(su.lists.z + 1u));
}
