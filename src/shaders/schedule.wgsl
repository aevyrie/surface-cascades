// Which probe updates run this frame (schedule.rs), chosen from what the GPU itself knows by then: the slots as they are
// placed and linked, the marks of what was read, the changes the cascades found, the moving objects. A frame's work is
// fixed, in cascade texels (a near field counts as NEAR_COST of them): up to a quarter for the near fields that are due;
// of the rest the sweeps, which visit every probe in turn and so find what changed, get half, and what follows changes the
// other half: the new cells' probes, and the slices that wait because a moving object reached them or their light was found
// changed, by the size of the change. What one half doesn't use goes to the other.
// In the order they run:
// - clear: the frame's counters.
// - movers, cells, reach: what the moving objects reach: the blocks of a level's cells around each, those cells' probes, and of
//   those the slices, which wait from now on, with the part of their texels that was reached.
// - classify: per probe what it is due for, as a bit in its run's masks; its marks go on to its parents.
// - sums: how many bits the masks have, per NODE of their words and per run.
// - sizes: the next passes' dispatches, after `movers` and `cells`.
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
  lists: vec4u,  // the frame's lists, -, the irradiance passes' counters, their lists
  more: vec4u,   // the sweeps' state, the lists of `cells`, of `reach`, their room
  need: vec4u,   // -, the cell index in `need`, the first coarse probe, the cascades' scratch in `work`
  tab: vec4u,    // in `tab`: the emitters, how many, the poses, how many
  hits: vec4u,   // the cascades' lists in `work`: the hits', the seams', that of the texels with seams; the seams' room
  disp: vec4u,   // words between two dispatches' uniforms; 1: every probe counts as read; level entries; levels per stack
  run: array<Run, 64>,
}
struct Entries {   // entries.wgsl
  a: array<vec4i, 64>, b: array<vec4i, 64>, c: array<vec4f, 64>, d: array<vec4f, 64>, o: array<vec4i, 64>,
  lo: array<vec4i, 64>, hi: array<vec4i, 64>, st: vec4i, ring_lo: array<vec4f, 16>, ring_hi: array<vec4f, 16>,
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
const HOLD: u32 = 16u;        // frames for which a mark counts
const NEAR_COST: u32 = 64u;
const NEAR_SHARE: u32 = 4u;   // the near fields' most: one in this many texels of the frame's work
const IDLE_SWEEPS: u32 = 4u;  // a fine probe that nothing visible reads runs in one sweep of this many
const PI: f32 = 3.14159265;
const FINE: u32 = 1u; const COARSE: u32 = 2u; const MERGES: u32 = 4u;   // = schedule.rs

// Per probe a word that is 1 when its links changed (place.wgsl), then per probe STATE words: LINKED the last frame an active probe merged it; AROUND the
// last frame its light or that of a finer probe that merges it changed, or a moving object came near; NEAR_AT the frame its near field
// last traced; STARTED the frame all of it was last queued or traced new; NEAR_DUE how overdue its near field is (0: not due); INTEGRATES the
// last frame it was listed for the irradiance passes (also cascade.wgsl integrate)
const STATE: u32 = 6u;        // = schedule.rs STATE
const LINKED: u32 = 0u; const AROUND: u32 = 1u; const NEAR_AT: u32 = 2u; const STARTED: u32 = 3u; const NEAR_DUE: u32 = 4u; const INTEGRATES: u32 = 5u;
fn relinked(g: u32) -> u32 { return su.at.x + g; }
fn state(g: u32, w: u32) -> u32 { return su.at.x + su.n.w + STATE * g + w; }

// A run's masks, one bit per probe: in a new cell, which something visible reads, or nothing yet (LATER); swept with what something
// visible reads; swept with the rest, in each of IDLE_SWEEPS sweeps; and, not counted, read for a pixel
const NEW: u32 = 0u; const READ: u32 = 1u; const REST: u32 = 2u; const LATER: u32 = 6u; const CLASSES: u32 = 7u; const DIRECT: u32 = 7u; const MASKS: u32 = 8u;   // = schedule.rs
const NODE: u32 = 32u;        // words of a mask in a node
fn mask_at(i: u32, c: u32, w: u32) -> u32 { return su.run[i].b.y + c * su.run[i].b.x + w; }
fn node_at(i: u32, c: u32, n: u32) -> u32 { return su.run[i].b.z + c * ((su.run[i].b.x + NODE - 1u) / NODE) + n; }

// The words `clear` zeroes (schedule.rs zeroed): per run and class the bits; the near fields due, by how overdue; per run and key
// the texels that wait; per run the entries in each of its lists; single counters, last the two of the
// probes that integrate (su.lists.z)
const NEAR_KEYS: u32 = 32u;
fn tot_at(i: u32, c: u32) -> u32 { return su.at.z + i * CLASSES + c; }
fn near_hist(k: u32) -> u32 { return su.at.z + su.n.x * CLASSES + k; }
fn hist(i: u32, k: u32) -> u32 { return su.at.z + su.n.x * CLASSES + NEAR_KEYS + i * KEYS + k; }
const L_NEW: u32 = 0u; const L_SUB: u32 = 1u; const L_STEP: u32 = 2u; const L_SLICE: u32 = 3u; const LISTS: u32 = 4u;
fn cnt_at(i: u32, l: u32) -> u32 { return su.at.z + su.n.x * (CLASSES + KEYS) + NEAR_KEYS + i * LISTS + l; }
const C_NEAR: u32 = 0u; const C_NEAR_PART: u32 = 1u; const C_CELLS: u32 = 2u; const C_REACH: u32 = 3u;
fn one_at(c: u32) -> u32 { return su.at.z + su.n.x * (CLASSES + KEYS + LISTS) + NEAR_KEYS + c; }

// What `choose` decides, per run: where its lists start, the ends of its new cells'
// probes that run (NEW, LATER); then per sweep the steps and probes it goes through, from (step, probe) up to (step, probe). Then, once, the
// near fields: the least overdue that run, and how many of those; and the smallest key whose waiting slices all run.
const G_NEW: u32 = 4u; const G_LATER: u32 = 5u; const G_SWEEP: u32 = 6u; const GRANT: u32 = 14u;   // = schedule.rs GRANT
fn grant_at(i: u32, w: u32) -> u32 { return su.at.y + i * GRANT + w; }
fn near_grant(w: u32) -> u32 { return su.at.y + su.n.x * GRANT + w; }
const G_KEY: u32 = 2u;

fn is_lit(g: u32) -> bool { return atomicLoad(&need[4u * g + 3u]) != 1u; }   // cascade.wgsl has_light
fn wl(i: u32) -> u32 { return atomicLoad(&work[i]); }
fn ws(i: u32, v: u32) { atomicStore(&work[i], v); }
fn flat_wg(wid: vec3u, nwg: vec3u) -> u32 { return wid.x + wid.y * nwg.x; }
fn put(i: u32, n: u32) {
  let x = min(n, 65535u);
  args[3u * i] = x; args[3u * i + 1u] = select(0u, (n + x - 1u) / max(x, 1u), n > 0u); args[3u * i + 2u] = 1u;
}
const A_CELLS: u32 = 0u; const A_REACH: u32 = 1u; const A_CASC: u32 = 2u; const A_NEAR: u32 = 3u; const A_IRR: u32 = 4u; const A_MERGE: u32 = 6u;   // = schedule.rs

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
// The cells of entry e's window whose probes a pose reaches (a probe lies within its cell): a box of blocks of 4 x 4 x 4
struct Blocks { lo: vec3i, n: vec3i }
fn blocks(p: u32, e: u32) -> Blocks {
  let o = pose_at(p); let s = lvx.c[e].x; let dims = vec3f(lvx.b[e].xyz);
  let r = (tab[o + 3u] + moved_tol(e) + reach_ends(e, emits(p)).y) / s + 1.; let c = (t3(o) - lvx.d[e].xyz) / s;
  let lo = vec3i(clamp(floor(c - r), vec3f(0.), dims)); let hi = vec3i(clamp(floor(c + r) + 1., vec3f(0.), dims));
  if (any(lo >= hi)) { return Blocks(lo, vec3i(0)); }
  return Blocks(lo / 4, (hi + 3) / 4 - lo / 4);
}

// A thread per pose and level entry: its blocks go to the list of `cells`, two words each: the pose and the entry, and its place in
// the box
@compute @workgroup_size(64)
fn movers(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = flat_wg(wid, nwg) * 64u + li; let ne = su.disp.z;
  if (i >= su.tab.w * ne) { return; }
  let p = i / ne; let e = i % ne; let B = blocks(p, e); let m = u32(B.n.x * B.n.y * B.n.z); if (m == 0u) { return; }
  let n = atomicAdd(&work[one_at(C_CELLS)], m);
  for (var b = 0u; b < m && n + b < su.more.w; b++) { let at = su.more.y + 2u * (n + b); ws(at, (p << 6u) | e); ws(at + 1u, b); }
}

fn bit(i: u32, c: u32, k: u32) -> bool { return ((wl(mask_at(i, c, k / 32u)) >> (k % 32u)) & 1u) != 0u; }

// A workgroup per block: the probes the pose reaches. One within whose near field it comes integrates again, as it may be
// buried now, and its near field is due; one whose interval it reaches goes to the list of `reach`, two words per 64 slices. (A
// fine probe that nothing visible reads waits for the sweep, or until something does.)
@compute @workgroup_size(64)
fn cells(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = flat_wg(wid, nwg); if (j >= min(wl(one_at(C_CELLS)), su.more.w)) { return; }
  let w = wl(su.more.y + 2u * j); let b = i32(wl(su.more.y + 2u * j + 1u)); let p = w >> 6u; let e = w & 63u;
  let B = blocks(p, e); let D = lvx.b[e];
  let c = 4 * (B.lo + vec3i(b % B.n.x, (b / B.n.x) % B.n.y, b / (B.n.x * B.n.y))) + vec3i(vec3u(li, li >> 2u, li >> 4u) & vec3u(3u));
  if (any(c >= D.xyz)) { return; }
  let v = c + lvx.o[e].xyz; let t = select(v, v - D.xyz, v >= D.xyz);   // entries.wgsl cell_off
  let g0 = bitcast<i32>(atomicLoad(&need[su.need.y + u32(D.w + t.x + D.x * (t.y + D.y * t.z))]));
  if (g0 < 0) { return; }
  let g = u32(g0); let i = run_of(e); let R = su.run[i]; let k = g - R.a.x; let st = su.n.y;
  if (!is_lit(g) || !(bit(i, READ, k) || (R.b.w & FINE) == 0u)) { return; }
  let o = pose_at(p); let P = pn[g].xyz; let ends = reach_ends(e, emits(p));
  let d = length(t3(o) - P); let rr = tab[o + 3u] + moved_tol(e);
  let q = P - t3(o + 4u); let l = vec3f(dot(q, t3(o + 7u)), dot(q, t3(o + 10u)), dot(q, t3(o + 13u)));
  let far = max(d - rr, length(max(abs(l) - t3(o + 16u) - moved_tol(e), vec3f(0.))));
  if (far >= ends.y) { return; }
  if (far < lvx.c[e].y * (1. + select(0., SPLAT_PAST, emits(p)))) {
    if ((R.b.w & COARSE) != 0u) { ws(state(g, AROUND), st); integrate(g); }
    if (d + rr < ends.x) { return; }
  }
  let m = (R.d.z + 63u) / 64u; let n = atomicAdd(&work[one_at(C_REACH)], m);
  for (var x = 0u; x < m && n + x < su.more.w; x++) { let at = su.more.z + 2u * (n + x); ws(at, g); ws(at + 1u, (p << 16u) | (x << 6u) | e); }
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
  let g = wl(su.more.z + 2u * j); let w = wl(su.more.z + 2u * j + 1u); let e = w & 63u; let p = w >> 16u;
  let i = run_of(e); let R = su.run[i]; let s = ((w >> 6u) & 1023u) * 64u + li;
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

var<workgroup> w_mask: array<atomic<u32>, 16>;   // MASKS of two words each

@compute @workgroup_size(64)
fn classify(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let at = share_of(flat_wg(wid, nwg), 64u); let i = at.x; if (i >= su.n.x) { return; }
  let k = at.y + li;
  if (k < su.run[i].a.y) {
    let bits = probe(i, k);
    for (var c = 0u; c < MASKS; c++) { if (((bits >> c) & 1u) != 0u) { atomicOr(&w_mask[2u * c + li / 32u], 1u << (li % 32u)); } }
  }
  workgroupBarrier();
  if (li < 2u * MASKS) {
    let w = at.y / 32u + li % 2u; if (w < su.run[i].b.x) { ws(mask_at(i, li / 2u, w), atomicLoad(&w_mask[li])); }
  }
}

// The masks probe k of run i is in, a bit each. What it is due for beside: all its slices wait from now on where its links
// changed or a parent started after it, as its light is of others than it has now, and where something reads it again that the
// sweeps passed by; its near field is due once its light or that around it changed (its hits read the light as the frame before
// left it) or a moving object came near, LATENCY frames after its last trace.
fn probe(i: u32, k: u32) -> u32 {
  let R = su.run[i]; let g = R.a.x + k; let st = su.n.y; let q = pn[g]; let e = i32(q.w);
  if (R.c.w != 0 && e != R.c.x) { return 0u; }   // (another run's: the stacks' top levels share their slots)
  ws(state(g, NEAR_DUE), 0u); if (q.x > 5e8) { return 0u; }
  // active: near enough to the eye, or merged by an active one
  let s = lvx.c[e].x; let linked = wl(state(g, LINKED));
  let here = distance(q.xyz, su.cam.xyz) <= su.cam.w * s / lvx.c[0].x + 3. * s && !inside_finer(e, q.xyz);
  if (!(here || (linked != 0u && linked + HOLD > st))) { return 0u; }
  // (a mark comes up from the finer levels a level a frame, and is written again only once it is LATENCY frames older)
  let hold = HOLD + (LATENCY + 1u) * i;
  let m0 = atomicLoad(&need[4u * g]); let m1 = atomicLoad(&need[4u * g + 1u]);
  let px = su.disp.y != 0u || (m0 != 0u && m0 + hold > st); let rd = px || (m1 != 0u && m1 + hold > st);
  let own = max(atomicLoad(&need[4u * g + 2u]), wl(state(g, AROUND))); let started = wl(state(g, STARTED));
  var ready = (R.b.w & MERGES) == 0u; var due = wl(relinked(g)) != 0u; var around = own; var lone = true;
  if (!ready) {
    for (var j = 0u; j < 8u; j++) {
      let x = par[g].idx[j / 4u][j % 4u]; lone = lone && x == -1; if (x < 0) { continue; }
      let p = u32(R.c.z + x);
      if (is_lit(p)) { ready = true; due = due || wl(state(p, STARTED)) > started; }
      if (wl(state(p, LINKED)) + LATENCY <= st) { atomicMax(&work[state(p, LINKED)], st); }
      if (px && atomicLoad(&need[4u * p]) + LATENCY <= m0) { atomicMax(&need[4u * p], m0); }
      if (rd && atomicLoad(&need[4u * p + 1u]) + LATENCY <= m1) { atomicMax(&need[4u * p + 1u], m1); }
      let pa = wl(state(p, AROUND)); if (own > pa) { atomicMax(&work[state(p, AROUND)], own); }
      around = max(around, pa);
    }
  }
  if (!ready && !lone) { return 0u; }   // (its parents are still to come, or to get light)
  let direct = u32(px) << DIRECT;
  if (!is_lit(g)) { return direct | (1u << select(LATER, NEW, rd)); }
  let idle = (R.b.w & FINE) != 0u;
  if (due || (idle && rd && !bit(i, READ, k) && started + LATENCY < st)) {
    ws(relinked(g), 0u); ws(state(g, STARTED), st);
    for (var x = 0u; x < R.d.z; x++) { wait_for(su.slot.xy, R.a.w + k * R.d.z + x, NOW + u32(px), all_subs(i)); }
  }
  if ((R.b.w & COARSE) != 0u) {
    let was = wl(state(g, NEAR_AT)); let wait = st - was;
    if (wait >= LATENCY && around != 0u && around >= was) {
      let key = near_key(wait, R.d.w * select(select(4u, 2u, rd), 1u, px));
      ws(state(g, NEAR_DUE), key + 1u); atomicAdd(&work[near_hist(key)], 1u);
    }
  }
  if (rd) { return direct | (1u << READ); }
  if (!idle) { return 15u << REST; }
  return 1u << (REST + idle_turn(e, q.xyz));
}

// A thread per node
@compute @workgroup_size(64)
fn sums(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let at = share_of(flat_wg(wid, nwg), 64u * 32u * NODE); let i = at.x; if (i >= su.n.x) { return; }
  let n = at.y / (32u * NODE) + li; let W = su.run[i].b.x; if (n * NODE >= W) { return; }
  for (var c = 0u; c < CLASSES; c++) {
    var s = 0u; for (var w = n * NODE; w < min((n + 1u) * NODE, W); w++) { s += countOneBits(wl(mask_at(i, c, w))); }
    ws(node_at(i, c, n), s); atomicAdd(&work[tot_at(i, c)], s);
  }
}

@compute @workgroup_size(1)
fn sizes() {
  put(A_CELLS, min(wl(one_at(C_CELLS)), su.more.w)); put(A_REACH, min(wl(one_at(C_REACH)), su.more.w));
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
fn near_put(g: u32) { ws(atomicAdd(&work[one_at(C_NEAR)], 1u), g << 1u); ws(state(g, NEAR_AT), su.n.y); integrate(g); }

// A thread per word of a run's masks
@compute @workgroup_size(64)
fn emit(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let at = share_of(flat_wg(wid, nwg), 64u * 32u); let i = at.x; if (i >= su.n.x) { return; }
  let R = su.run[i]; let w = at.y / 32u + li; if (w >= R.b.x) { return; }
  let px = wl(mask_at(i, DIRECT, w)); let coarse = (R.b.w & COARSE) != 0u; let g0 = R.a.x + 32u * w; let st = su.n.y;
  // new cells' probes, all their slices
  let nw = (wl(mask_at(i, NEW, w)) & below(w, wl(grant_at(i, G_NEW)))) | (wl(mask_at(i, LATER, w)) & below(w, wl(grant_at(i, G_LATER))));
  if (nw != 0u) {
    var n = wl(grant_at(i, L_NEW)) + atomicAdd(&work[cnt_at(i, L_NEW)], countOneBits(nw) * R.d.z);
    for (var b = nw; b != 0u; b &= b - 1u) {
      let k = firstTrailingBit(b); let rd = (px >> k) & 1u;
      for (var s = 0u; s < R.d.z; s++) { ws(n, (((32u * w + k) * R.d.z + s) << 2u) | (rd << 1u) | 1u); n++; }
      ws(state(g0 + k, STARTED), st); ws(relinked(g0 + k), 0u);
      if (coarse) { near_put(g0 + k); }
    }
  }
  // the sweeps' steps
  for (var s = 0u; s < 2u; s++) {
    let G = grant_at(i, G_SWEEP + 4u * s); let a = vec4u(wl(G), wl(G + 1u), wl(G + 2u), wl(G + 3u)); if (a.w == 0u) { continue; }
    for (var x = a.x; x <= a.z; x++) {
      let c = select(REST + (x / DIRS) % IDLE_SWEEPS, READ, s == 1u);
      let m = wl(mask_at(i, c, w)) & within(w, select(0u, a.y, x == a.x), select(R.a.y, a.w, x == a.z));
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
  for (var k = 0u; k < 32u && 32u * w + k < R.a.y; k++) {
    let key = wl(state(g0 + k, NEAR_DUE)); if (key == 0u || key < least || (R.c.w != 0 && i32(pn[g0 + k].w) != R.c.x)) { continue; }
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
