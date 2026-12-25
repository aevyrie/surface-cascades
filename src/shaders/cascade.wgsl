// One cascade level: trace this level's interval, merge with the level above where the ray escapes. The merge
// reaches each parent through the short seam from the child ray's end e = P+d*end to the parent's ray start Q+d*end;
// a blocked seam means the parent's ray starts behind an occluder, so its radiance is replaced by the occluder's
// (the texel's blocked seams share one shaded hit). A parent whose start Q+d*end is inside solid has no radiance
// along d and is left out, the others' weights renormalised. Seams are one probe spacing long, not a whole interval. The child
// texel reads the parent's 2x2 texels, whose rays start at Q+d'*end for their own directions d': each is reached from
// Q+d*end by a second, shorter seam (the angular offset times end), so a parent beside a wall can't read the far
// side through a texel whose start the central seam doesn't see. Those second seams depend only on the parent probe and
// the child direction, not on the child: each parent texel's is traced in the parent's own pass and stored with it.
// Output per texel: rgb = merged radiance (16-bit floats), and in the fourth 16 bits the seam code (below). Temporal
// blend is in place (each invocation owns its texel).
// A frame's updates, of every level entry, are one range of workgroups: the table `wave` splits it into segments, each a
// level entry over its own whole workgroups (its work list of slices, of sub-units, its wake list; every probe in a full
// update), parents before their children. Only the sum over the parents' radiance needs that order, so the range runs as
// - main, all of it at once: the interval trace, and which of the parents' texels the ray's merge reaches (seams). Per
//   texel it stores in the scratch (in `work` from disp.d.z, SCR_WORDS per texel) those as bits, the seam code, and the
//   one hit to shade (its point and weight), which it lists (from disp.d.w: their count, then their texels).
// - shade, all listed hits at once, one per invocation: the hit's radiance (shade_hit: direct light and bounce) times
//   its weight, in place of its point. It reads the probes' irradiance, last frame's.
// - merge, a dispatch per dependency wave, top-down: adds the parents' texels, blends into the history and accounts the
//   slices' changes. It reads no field and no light.
// A pass runs until its slowest ray is done, so one pass over every level costs little more than one over the longest.
// A range over solver.rs CHUNK_GROUPS workgroups (a full update) runs in chunks of them, one after the other.
// list: offset, count, mode (0: every probe, 1: the work list, 2: this frame's wake list of the entry, count at most
// list.y), texels per entry (0: a slice's; else a sub-unit's, lod.rs SUB_TEXELS)
struct Casc { lv: i32, ulv: i32, has_upper: u32, wg0: u32, list: vec4u }
// n.x = segments (three per level entry); y, z, w: where the wake lists start in `work`, words per slot of
// lists, words per slot of counters (wake_hdr, wake_list). m.x: where the slices' claims start in `work`.
struct Wave { n: vec4u, m: vec4u, seg: array<Casc, 192> }
// a dispatch's first workgroup of the range, its workgroups, its first texel's scratch in `work`, and its hit list
struct Disp { d: vec4u }
struct ParentLink { idx: array<vec4i, 2>, w: array<vec4f, 2> }
@group(1) @binding(0) var<uniform> disp: Disp;
@group(1) @binding(4) var<uniform> wave: Wave;
var<private> casc: Casc;   // this workgroup's level entry
const SCR_WORDS: u32 = 7u;   // = solver.rs SCR_WORDS
@group(1) @binding(1) var<storage, read> c_par: array<ParentLink>;   // per global probe index
@group(1) @binding(2) var<storage, read_write> c_rad: array<vec2u>;   // all levels, rgba16f with the seam code as alpha
// LOD work list (per level a segment of (probe << 2) | needed << 1 | fresh; unused when casc.list.z == 0), then from
// wave.n.y the wake lists, then per slice its last claim (claim_at), then the dispatches' scratch
// and hit list. Wake lists (solver.rs): WAKE_SLOTS slots, slot
// T % WAKE_SLOTS run in frame T. First the slots' counters (wake_hdr): one per
// level entry, then the level-0 probes and the coarse probes whose wake run needs their irradiance or near field; its
// lists (wake_list): per entry from its first slice (lvx.c[lv].w) the slice entries ((slice << 2) | needed << 1),
// then the irradiance probes, then the near-field probes (global probe << 1).
@group(1) @binding(3) var<storage, read_write> work: array<atomic<u32>>;
const LATENCY: u32 = 4u;   // = lod.rs LATENCY
const WAKE_SLOTS: u32 = 5u;   // LATENCY + 1: a slot is never filled while it is run
fn wake_hdr(slot: u32) -> u32 { return wave.n.y + slot * wave.n.w; }
fn wake_list(slot: u32) -> u32 { return wave.n.y + WAKE_SLOTS * wave.n.w + slot * wave.n.z; }
// Seam code of a texel of a level entry above a stack's level 0: the seam of length l its children's merge takes to its
// start (texel()). 0 = not cached, SEAM_CLEAR = clear, c otherwise = blocked at l·(c − 1) / (SEAM_CLEAR − 2). A slot
// that takes in a new cell loses its codes (ring_reset.wgsl), so a child that merges it before it stores its own traces.
const SEAM_CLEAR: u32 = 0xffffu;
// Seam codes are cached where the static distance never changes and trace() marches it as map_static (solver.rs).
const SEAM_CACHE: bool = true;
// A seam of length l from qs marches the static field alone when the moving one exceeds it by SEAM_GAP·l at qs: along
// the seam the moving field (1-Lipschitz) drops by at most l and the static one (trilinear, gradient at most √3) rises
// by at most √3·l, so the moving one stays above it and min(static, moving) = static at every step.
const SEAM_GAP: f32 = 3.;
// The m x m parent texels a child texel covers (puv .. puv + m - 1; m = 2, or 1 where a ring stack's top level merges into
// the next stack's, of the same resolution): their directions, and their weights in the merge, summing to 1: their solid
// angles, at a stack's level 0 times the cosine about the probe normal qn (see texel(): qn = 0 elsewhere).
struct Quad { d: array<vec3f, 4>, w: array<f32, 4>, n: u32 }
fn quad_of(ur: u32, puv: vec2u, m: u32, qn: vec3f) -> Quad {
  var Q: Quad; Q.n = m * m; var w = 0.; var wc = 0.; var c: array<f32, 4>;
  for (var i = 0u; i < 4u; i++) {   // (constant bounds: the compilers unroll these loops)
    if (i >= Q.n) { break; }
    let tx = oct_texel((vec2f(puv + vec2u(i % m, i / m)) + .5) / f32(ur) * 2. - 1.);
    Q.d[i] = tx.xyz; Q.w[i] = tx.w; w += tx.w;
    c[i] = tx.w * max(dot(qn, tx.xyz), 0.); wc += c[i];
  }
  for (var i = 0u; i < 4u; i++) { Q.w[i] = select(Q.w[i] / w, c[i] / max(wc, 1e-30), wc > 0.); }
  return Q;
}
// A child texel's level-0 normal for quad_of (0 on the levels above)
fn quad_normal(k: u32) -> vec3f {
  if (casc.lv % lvx.st.x != 0) { return vec3f(0.); }
  return g_pn[lvl.num.y + lvx.a[casc.lv].z + i32(k)].xyz;
}
// Which of the parent pk's texels under a child texel (Q, from the parent texel puv) are blocked, as bits, their share of
// the weight in *a and the first one's seam hit in *bq. qs = Q+d*end, the start the central seam reached; a texel whose
// start Q+d'*end lies outside the empty ball around qs (radius rq) is reached by a seam from qs, and a blocked one is
// replaced by the occluder's radiance. gap: the moving distance minus the static one at qs. The parent's update cached
// each texel's seam where no moving object was near it; the cached result is the trace's while none is near it now
// either (SEAM_GAP): the static field and the probe's position are those it was traced with.
fn quad_blocked(pk: i32, puv: vec2u, m: u32, Q: ptr<function, Quad>, qs: vec3f, rq: f32, gap: f32, q0: vec3f, end: f32, a: ptr<function, f32>, bq: ptr<function, vec3f>) -> u32 {
  let U = lvx.a[casc.ulv]; let ur = u32(U.x); let pb = u32(U.y) + u32(pk) * ur * ur;
  var bits = 0u;
  for (var i = 0u; i < 4u; i++) {
    if (i >= (*Q).n) { break; }
    var v = q0 + (*Q).d[i] * end - qs; let len = length(v);
    if (len <= rq) { continue; }
    v /= len;
    var c = 0u; if (SEAM_CACHE && m == 2u && gap >= SEAM_GAP * len) { let t = puv + vec2u(i % m, i / m); c = c_rad[pb + t.y * ur + t.x].y >> 16u; }
    var ts: f32;
    if (c == 0u) { ts = trace(qs, v, 0., len); } else if (c == SEAM_CLEAR) { ts = -1.; } else { ts = len * f32(c - 1u) / f32(SEAM_CLEAR - 2u); }
    if (ts >= 0.) { if (bits == 0u) { *bq = qs + v * ts; } bits |= 1u << i; *a += (*Q).w[i]; }
  }
  return bits;
}

const CONE_K: f32 = 0.;
// a slice's luminance change that marks it as changed, relative to its own luminance or to the mean slice of its
// probe, whichever is more (a dim slice's change matters by what its readers receive): half a step of an 8-bit display,
// four times rgba16f's 0.05% rounding (the rays are deterministic: below it nothing of the inputs changed)
const CHANGE_REL: f32 = .002;
// highest level whose hits mark bounce sources (coarse levels' long rays would mark most of the scene)
const BOUNCE_MARK_LV: i32 = 0;
// merge: per run of a slice or sub-unit in the workgroup (at most 8) Σ|Δ luminance|, Σ luminance (fixed point), changed
// reads
var<workgroup> w_acc: array<atomic<u32>, 24>;
var<workgroup> w_q: array<u32, 8>;   // per run: its global slice + 1 if it queues the slice (0: not)
var<workgroup> w_c: array<u32, 8>;   // per run: 1 if it is its probe's first change this frame
var<workgroup> w_run: array<u32, 8>;   // main, per slice of the workgroup: 1 if it is claimed here
const ACC_Q: f32 = 4096.;
const SLICE: u32 = 64u;   // = lod.rs SLICE
// slices per probe of an r x r map (= lod.rs units_per_probe): at most SLICE texels each, at least r / 4
fn slices(r: u32) -> u32 { return max(max(r * r / SLICE, r / 4u), 1u); }
// main's results for a texel: the sky it sees, its seam code, the hit to shade (weight 0: none), per parent 2 bits (0: left
// out, 1: its seam is blocked, 2: merged) and the merged parents' blocked texels (4 bits each)
var<private> g_out: vec3f;
var<private> g_sc: u32;
var<private> g_hq: vec3f;
var<private> g_hw: f32;
var<private> g_st: u32;
var<private> g_bl: u32;
// Scratch words: 0-2 the hit's point, or the radiance without the parents'; 3 the seam code, RAN, HIT_CHANGED (shade); 4
// the hit's weight; 5 g_st; 6 g_bl.
const RAN: u32 = 1u << 16u;
const HIT_CHANGED: u32 = 1u << 17u;

// This workgroup's level entry (the last segment starting at or before workgroup wg of the range), in casc.
fn pick(wg: u32) {
  var lo = 0u; var hi = wave.n.x;
  while (hi - lo > 1u) { let c = (lo + hi) / 2u; if (wg >= wave.seg[c].wg0) { lo = c; } else { hi = c; } }
  casc = wave.seg[lo];
}

// A texel of the workgroup's level entry: ok, its index i in the entry's radiance (probe k = i / r², direction uv), the
// map's side r, fresh (the probe is in a new cell: its history is stale), its work entry with the fresh bit cleared
// (what a wake queues), and the mark its hit's reads stamp. Sets g_since, the stamp of its slice's last update
// (watch_read).
struct Tx { ok: bool, i: u32, k: u32, uv: vec2u, r: u32, fresh: bool, ent: u32, mark: u32 }
fn texel_id(i0: u32) -> Tx {
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  let r = u32(A.x); let rr = r * r;
  var t = Tx(false, 0u, 0u, vec2u(0u), r, false, 0u, 0u);
  var i = i0;
  if (casc.list.z != 0u) {
    let span = select(rr / slices(r), casc.list.w, casc.list.w != 0u);   // texels per entry
    let n = i / span;
    if (n >= casc.list.y) { return t; }
    var at = casc.list.x;
    if (casc.list.z == 2u) {
      let ws = u32(frame.lod2.w) % WAKE_SLOTS;
      if (n >= atomicLoad(&work[wake_hdr(ws) + u32(casc.lv)])) { return t; }
      at = wake_list(ws) + u32(C.w);
    }
    let e = atomicLoad(&work[at + n]);
    t.fresh = (e & 1u) != 0u; t.ent = e & ~1u;
    // a probe read for visible pixels: its hits' reads mark the probes they read
    t.mark = select(0u, 2u, (e & 2u) != 0u && casc.lv % lvx.st.x <= BOUNCE_MARK_LV);
    i = (e >> 2u) * span + i % span;   // slices are consecutive within a probe
  } else if (i >= u32(A.w) * rr) { return t; }
  if (g_watch) { g_since = g_need[4u * u32(lvl.num.y) + 4u * (u32(C.w) + i / (rr / slices(r)))]; }
  t.ok = true; t.i = i; t.k = i / rr;
  let j = i % rr; t.uv = vec2u(j % r, j / r);
  return t;
}
fn tx_dir(t: Tx) -> vec3f { return oct_dec((vec2f(t.uv) + .5) / f32(t.r) * 2. - 1.); }

// The claim of a texel's slice in `work`: (stamp << 1) | claimed fresh
fn claim_at(t: Tx, span: u32) -> u32 { return wave.m.x + u32(lvx.c[casc.lv].w) + t.i / span; }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wid.x + wid.y * nwg.x;
  if (b >= disp.d.y) { return; }
  let wg = disp.d.x + b;
  pick(wg);
  g_watch = frame.lod2.w > 0.;
  let t = texel_id((wg - casc.wg0) * 64u + li);
  // A slice both in the work list and in its wake list runs once: the first of the two to claim it this frame. A fresh
  // one always runs from the work list, which alone knows it is fresh: it marks its claim, and merge drops the wake
  // list's run if that came first.
  let rr = t.r * t.r; let span = rr / slices(t.r);
  let claim = g_watch && casc.list.z != 0u && casc.list.w == 0u;
  if (claim && t.ok && li % span == 0u) {
    let st = u32(frame.lod2.w);
    let had = atomicExchange(&work[claim_at(t, span)], (st << 1u) | u32(t.fresh)) >> 1u;
    w_run[li / span] = u32(t.fresh || had != st);
  }
  workgroupBarrier();
  let x = b * 64u + li; let o = disp.d.z + x * SCR_WORDS;
  if (!t.ok || (claim && w_run[li / span] == 0u)) { atomicStore(&work[o + 3u], 0u); return; }
  texel(t);
  let q = select(g_out, g_hq, g_hw > 0.);
  atomicStore(&work[o], bitcast<u32>(q.x)); atomicStore(&work[o + 1u], bitcast<u32>(q.y)); atomicStore(&work[o + 2u], bitcast<u32>(q.z));
  atomicStore(&work[o + 3u], g_sc | RAN); atomicStore(&work[o + 4u], bitcast<u32>(g_hw));
  atomicStore(&work[o + 5u], g_st); atomicStore(&work[o + 6u], g_bl);
  if (g_hw > 0.) { atomicStore(&work[disp.d.w + 1u + atomicAdd(&work[disp.d.w], 1u)], x); }
}

// dispatched over as many invocations as main's: those past the hits' count end at once
@compute @workgroup_size(64)
fn shade(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let h = flat_id(gid, nwg);
  if (h >= atomicLoad(&work[disp.d.w])) { return; }
  let x = atomicLoad(&work[disp.d.w + 1u + h]); let o = disp.d.z + x * SCR_WORDS;
  let wg = disp.d.x + x / 64u;
  pick(wg);
  g_watch = frame.lod2.w > 0.;
  let t = texel_id((wg - casc.wg0) * 64u + x % 64u);
  let hq = vec3f(bitcast<f32>(atomicLoad(&work[o])), bitcast<f32>(atomicLoad(&work[o + 1u])), bitcast<f32>(atomicLoad(&work[o + 2u])));
  // cone tracing: a direction's texel covers ~4π/r² sr, half-angle ~sqrt(π)/r; CONE_K scales it (solver.rs, CASC_CONE)
  g_cone = CONE_K * 1.7725 / f32(t.r);
  g_mark = t.mark;
  let L = bitcast<f32>(atomicLoad(&work[o + 4u])) * shade_hit(hq, tx_dir(t));
  atomicStore(&work[o], bitcast<u32>(L.x)); atomicStore(&work[o + 1u], bitcast<u32>(L.y)); atomicStore(&work[o + 2u], bitcast<u32>(L.z));
  if (g_creads > 0u) { atomicOr(&work[o + 3u], HIT_CHANGED); }
}

// The merged parents' radiance along texel t's direction: per parent its texels' weighted mean, the blocked ones black
// (their occluder is in the texel's hit), over the parents that hold radiance along it.
fn parents(t: Tx, st: u32, bl: u32) -> vec3f {
  let U = lvx.a[casc.ulv]; let ur = u32(U.x); let m = max(ur / t.r, 1u); let puv = t.uv * m;
  var Q = quad_of(ur, puv, m, quad_normal(t.k));
  let pl = c_par[lvx.a[casc.lv].z + i32(t.k)];
  var L = vec3f(0.); var wt = 0.;
  for (var j = 0u; j < 8u; j++) {
    let s = (st >> (2u * j)) & 3u; if (s == 0u) { continue; }
    let w = pl.w[j / 4u][j % 4u]; wt += w;
    if (s == 1u) { continue; }
    let pk = pl.idx[j / 4u][j % 4u]; let pb = u32(U.y) + u32(pk) * ur * ur;
    watch_read(U.z + pk, true);
    for (var i = 0u; i < 4u; i++) {
      if (i >= Q.n) { break; }
      if (((bl >> (4u * j + i)) & 1u) != 0u) { continue; }
      let c = puv + vec2u(i % m, i / m); let v = c_rad[pb + c.y * ur + c.x];
      L += w * Q.w[i] * vec3f(unpack2x16float(v.x), unpack2x16float(v.y).x);
    }
  }
  return L / wt;
}

@compute @workgroup_size(64)
fn merge(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wid.x + wid.y * nwg.x;
  if (b >= disp.d.y) { return; }
  let wg = disp.d.x + b;
  pick(wg);
  g_watch = frame.lod2.w > 0.;
  // before this workgroup's own slices take this frame's stamp (below)
  var t = texel_id((wg - casc.wg0) * 64u + li);
  let o = disp.d.z + (b * 64u + li) * SCR_WORDS;
  let pk = atomicLoad(&work[o + 3u]);
  t.ok = t.ok && (pk & RAN) != 0u;
  let rr = t.r * t.r;
  // a slice, or a sub-unit of one (a moving object's texels, lod.rs mark_moved): its run of texels in the workgroup
  let span = rr / slices(t.r);
  if (t.ok && casc.list.z == 2u) { t.ok = (atomicLoad(&work[claim_at(t, span)]) & 1u) == 0u; }
  let unit = select(span, casc.list.w, casc.list.w != 0u);
  let slot = li / unit;
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  if (t.ok) {
    var L = vec3f(bitcast<f32>(atomicLoad(&work[o])), bitcast<f32>(atomicLoad(&work[o + 1u])), bitcast<f32>(atomicLoad(&work[o + 2u])));
    let ps = atomicLoad(&work[o + 5u]);
    if (ps != 0u) { L += parents(t, ps, atomicLoad(&work[o + 6u])); }
    let gi = u32(A.y) + t.i;
    let ow = c_rad[gi];
    let old = vec3f(unpack2x16float(ow.x), unpack2x16float(ow.y).x);
    let nw = mix(L, old, select(frame.temporal, 0., t.fresh));
    let pw = rad_pack(vec4f(nw, 0.));
    c_rad[gi] = vec2u(pw.x, (pw.y & 0xffffu) | ((pk & 0xffffu) << 16u));
    // the texel's change, summed per slice below (lod.rs schedules changed slices on the latency deadline). The rays
    // are deterministic, so any change beyond the rgba16f rounding is a change of the probe's inputs.
    let lo = dot(old, vec3f(.2126, .7152, .0722)); let ln = dot(nw, vec3f(.2126, .7152, .0722));
    atomicAdd(&w_acc[slot * 3u], u32(min(abs(ln - lo) * ACC_Q, 1e6)));
    atomicAdd(&w_acc[slot * 3u + 1u], u32(min(max(lo, ln) * ACC_Q, 1e6)));
    if (g_creads > 0u || (pk & HIT_CHANGED) != 0u) { atomicAdd(&w_acc[slot * 3u + 2u], 1u); }
  }
  workgroupBarrier();
  // The slot's first texel decides for the slice: changed if its luminance moved by more than the CHANGE_REL limit in
  // this update or since it last counted as changed (so slow drift, bounce light converging in small steps, adds up).
  // A changed slice stamps its probe, which wakes the probe's readers. A changed slice, or one that read probes
  // changed since its previous update, queues itself in the wake list of the next frame of its LATENCY round-robin
  // slot (once per slot). A fresh slice's history was stale: its first update sets the reference; it stamps its probe
  // (new light for its readers), and queues itself when it read probes changed or fresh themselves (on load, the
  // bounce that its first update could not see yet). A sub-unit counts its own change against the same limit and leaves the slice's stored luminance and update
  // stamp (its other texels were not traced); changed, or reading changed probes, it queues its slice the same way, so
  // the texels a moving object reached trace again within the deadline, their hits shaded by the irradiance the move
  // fed since (the moving object's light in their second bounce).
  if (t.ok && li % unit == 0u && frame.lod2.w > 0.) {
    let g = u32(A.z) + t.k;   // global probe index
    let gk = 4u * g;
    let su = u32(lvl.num.y) * 4u;
    let s0 = u32(C.w);
    let gs = s0 + t.i / span;   // global slice index
    let gu = su + 4u * gs;
    let st = u32(frame.lod2.w);
    let part = unit != span;
    let dl = f32(atomicLoad(&w_acc[slot * 3u])); var lu = atomicLoad(&w_acc[slot * 3u + 1u]);
    if (part) { lu = g_need[gu + 2u]; } else { g_need[gu + 2u] = lu; }
    let upl = rr / span; let u0 = gs - (gs - s0) % upl;
    var tot = 0.;
    for (var s = 0u; s < upl; s++) { tot += f32(g_need[su + 4u * (u0 + s) + 2u]); }
    let lim = CHANGE_REL * max(f32(lu), tot / f32(upl));
    var changed = false;
    if (t.fresh) { g_need[gu + 3u] = lu; g_need[gk + 2u] = st; }
    else if (dl > lim || abs(f32(lu) - f32(g_need[gu + 3u])) > lim) {
      changed = true; w_c[slot] = u32(g_need[gk + 2u] != st); g_need[gk + 2u] = st;
      if (!part) { g_need[gu + 3u] = lu; }
    }
    let cr = atomicLoad(&w_acc[slot * 3u + 2u]);
    let T = st + LATENCY - (gs + st) % LATENCY;
    if ((changed || cr > 0u) && g_need[gu + 1u] != T) { w_q[slot] = gs + 1u; }
  }
  workgroupBarrier();
  // queue: the slot's slice, unless an earlier run in the workgroup queues it (a slice's sub-units are consecutive in
  // their list)
  if (t.ok && li % unit == 0u && frame.lod2.w > 0.) {
    let g = u32(A.z) + t.k;   // global probe index
    let su = u32(lvl.num.y) * 4u;
    let s0 = u32(C.w);
    let gs = s0 + t.i / span;   // global slice index
    let gu = su + 4u * gs;
    let st = u32(frame.lod2.w);
    let upl = rr / span;
    var first = w_q[slot] != 0u;
    for (var s = 0u; s < slot; s++) { first = first && w_q[s] != w_q[slot]; }
    if (first) {
      let T = st + LATENCY - (gs + st) % LATENCY;
      g_need[gu + 1u] = T;
      let ws = T % WAKE_SLOTS;
      let n = atomicAdd(&work[wake_hdr(ws) + u32(casc.lv)], 1u);
      // the slice's entry (a sub-unit's entry names the sub-unit)
      if (n < u32(A.w) * upl) { atomicStore(&work[wake_list(ws) + s0 + n], ((gs - s0) << 2u) | (t.ent & 2u)); }
    }
    if (unit == span) {
      g_need[gu] = st;
      let nl = u32(lvl.num.x);
      // a slice run from the wake list: its probe's irradiance (level 0) or near field (with its first slice) follows;
      // so does a coarser probe's near field, which holds the irradiance its readers' hits take, in the frame any of
      // its slices changes (once: its first change this frame)
      let lv0 = casc.lv % lvx.st.x == 0;
      if (casc.list.z == 2u || (!lv0 && w_c[slot] != 0u)) {
        let ws = st % WAKE_SLOTS; let N = u32(lvl.num.y); let U = wave.n.z - 2u * N;
        if (lv0) {
          let n = atomicAdd(&work[wake_hdr(ws) + nl], 1u);
          if (n < N) { atomicStore(&work[wake_list(ws) + U + n], g << 1u); }
        } else if ((gs - s0) % upl == 0u || w_c[slot] != 0u) {
          let n = atomicAdd(&work[wake_hdr(ws) + nl + 1u], 1u);
          if (n < N) { atomicStore(&work[wake_list(ws) + U + N + n], g << 1u); }
        }
      }
    }
  }
}

// The texel's trace, and its merge but for the parents' radiance (g_out, g_sc, g_hq, g_hw, g_st, g_bl).
fn texel(tx: Tx) {
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  let r = tx.r; let i = tx.i; let k = tx.k; let uv = tx.uv;
  g_cone = CONE_K * 1.7725 / f32(r);
  let d = tx_dir(tx);
  let P = g_pn[A.z + i32(k)].xyz;
  let start = C.y; let end = C.z;
  let ubase = lvx.a[casc.ulv].z;
  var L = vec3f(0.); var q: vec3f; g_st = 0u; g_bl = 0u;
  var hq = vec3f(0.); var hw = 0.;   // the texel's one shaded hit and its weight
  let m = max(u32(lvx.a[casc.ulv].x) / r, 1u); let puv = uv * m;
  // This texel's seam for its children (entry lv - 1 of the stack merges into this one at half the resolution, its
  // interval ending at this one's start): from Q+d_c*start, d_c the child texel's direction, to Q+d*start, traced
  // below with the fallback seam's trace (so) where no moving object is near it; its code, g_sc (0: not cached). A
  // cached code holds until the slot takes in a new cell.
  var so = vec3f(0.); var sv = vec3f(0.); var sl = -1.; var sf = false;
  g_sc = 0u;
  if (SEAM_CACHE && casc.lv % lvx.st.x != 0) { g_sc = c_rad[u32(A.y) + i].y >> 16u; }
  if (SEAM_CACHE && casc.lv % lvx.st.x != 0 && g_sc == 0u) {
    let qs = P + oct_dec((vec2f(uv / 2u) + .5) / f32(r / 2u) * 2. - 1.) * start;
    let v = P + oct_texel((vec2f(uv) + .5) / f32(r) * 2. - 1.).xyz * start - qs; let len = length(v);
    let ds = map_static(qs).x;
    if (shadow_dyn(qs).x - ds >= SEAM_GAP * len) {
      g_sc = SEAM_CLEAR;
      if (len > ds && ds >= 0.) { so = qs; sv = v / len; sl = len; }
    }
  }
  let t = trace_i(P, d, start, end, &q);
  if (t >= 0.) { hq = q; hw = 1.; }
  else if (casc.has_upper != 0u) {
    let pl = c_par[A.z + i32(k)];
    // e (the child ray's end) is in free space, since the child's interval escaped; a seam from e to a parent's
    // start qs inside the empty balls around both ends (radii map(e), map(qs)) is clear without a trace
    let e = P + d * end;
    let de = map(e).x;
    var bq = vec3f(0.); var bw = 0.;   // blocked seams: total weight, shaded once at the first one's hit
    // A parent whose ray for d starts inside solid holds no radiance along d: the others share its weight. Only when
    // every parent's start is inside solid does the texel take the radiance of the occluder its seam meets.
    var wt = 0.; var qx = vec3f(0.); var nx = false;
    // level 0 texels are what the probe's irradiance integrates: their merged part is the parent texels' mean weighted
    // by the cosine about the probe normal, so the 4 x 4 map's cosine integral resolves the parents' 8 x 8 directions
    var Q = quad_of(u32(lvx.a[casc.ulv].x), puv, m, quad_normal(k));
    for (var jj = 0; jj < 8; jj++) {
      let pk = pl.idx[jj / 4][jj % 4]; let w = pl.w[jj / 4][jj % 4];
      if (pk < 0 || w <= 0.) { continue; }
      // map(qs) as its static and moving parts
      let q0 = g_pn[ubase + pk].xyz; let qs = q0 + d * end;
      let ds = map_static(qs).x; let dd = shadow_dyn(qs).x; let dq = min(ds, dd);
      if (dq < 0.) { qx = qs; nx = true; continue; }
      wt += w;
      var v = qs - e; let len = length(v);
      if (len > de + dq) {
        v /= len; let ts = trace(e, v, 0., len);
        if (ts >= 0.) { if (bw == 0.) { bq = e + v * ts; } bw += w; g_st |= 1u << (2u * u32(jj)); continue; }
      }
      g_st |= 2u << (2u * u32(jj));
      var bt = vec3f(0.); var ba = 0.;
      g_bl |= quad_blocked(pk, puv, m, &Q, qs, dq, dd - ds, q0, end, &ba, &bt) << (4u * u32(jj));
      if (ba > 0.) { if (bw == 0.) { bq = bt; } bw += w * ba; }
    }
    if (wt > 0.) {
      if (bw > 0.) { hq = bq; hw = bw / wt; }
    } else if (nx) {
      // the fallback seam takes the trace; a seam of this texel's that needed it is left uncached
      let v = qx - e; let len = length(v);
      if (sl >= 0.) { g_sc = 0u; }
      so = e; sv = v / len; sl = len; sf = true;
    }
  } else { L = sky(d); }
  if (sl >= 0.) {
    let ts = trace(so, sv, 0., sl);
    if (sf) { hq = so + sv * max(ts, 0.); hw = 1.; }
    else if (ts >= 0.) { g_sc = 1u + u32(round(clamp(ts / sl, 0., 1.) * f32(SEAM_CLEAR - 2u))); }
  }
  g_out = L; g_hq = hq; g_hw = hw;
}
