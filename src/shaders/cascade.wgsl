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
// blend is in place (each invocation owns its texel; the upper level was written by an earlier dispatch).
// A dependency wave (solver.rs) holds the level entries whose parent entries ran in earlier waves, each over its own
// whole workgroups from its first workgroup wg0. Its work lists run in chunks of at most solver.rs CHUNK_GROUPS
// workgroups, then each entry's wake list in one more, and each runs as two dispatches over the same workgroups and
// texels:
// - main: the interval trace and the merge (seams, parents' texels). Per texel it stores in the scratch (in `work`
//   from ch.z, SCR_WORDS per texel) the merged radiance, the seam code and read counts, and the one hit to shade (its
//   point and weight; weight 0: none).
// - shade: each workgroup gathers its texels with a hit onto consecutive invocations and shades them (shade_hit:
//   direct light and bounce), then blends every texel into its history and accounts the slices' changes. Shading in
//   its own kernel runs on the lanes that hit only, and the trace's loops don't carry its registers.
// list: offset, count, mode (0: every probe, 1: the work list, 2: this frame's wake list of the entry, count at most
// list.y), texels per entry (0: a slice's; else a sub-unit's, lod.rs SUB_TEXELS)
struct Casc { lv: i32, ulv: i32, has_upper: u32, wg0: u32, list: vec4u }
// n.x = segments (two per level entry: 2 MAX_STACKS); y, z, w: where the wake lists start in `work`, words per slot of
// lists, words per slot of counters (wake_hdr, wake_list). ch: the dispatch's first workgroup in the wave, its most
// workgroups, its scratch's first word in `work`.
struct Wave { n: vec4u, ch: vec4u, seg: array<Casc, 32> }
struct ParentLink { idx: array<vec4i, 2>, w: array<vec4f, 2> }
@group(1) @binding(0) var<uniform> wave: Wave;
var<private> casc: Casc;   // this workgroup's level entry
const SCR_WORDS: u32 = 8u;   // = solver.rs SCR_WORDS
@group(1) @binding(1) var<storage, read> c_par: array<ParentLink>;   // per global probe index
@group(1) @binding(2) var<storage, read_write> c_rad: array<vec2u>;   // all levels, rgba16f with the seam code as alpha
// LOD work list (per level a segment of (probe << 2) | needed << 1 | fresh; unused when casc.list.z == 0), then from
// wave.n.y the wake lists, then the dispatches' scratch (wave.ch.z). Wake lists (solver.rs): WAKE_SLOTS slots, slot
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
// start (texel()). 0 = not cached, SEAM_CLEAR = clear, c otherwise = blocked at l·(c − 1) / (SEAM_CLEAR − 2).
const SEAM_CLEAR: u32 = 0xffffu;
// Seam codes are cached where the static distance never changes and trace() marches it as map_static (solver.rs).
const SEAM_CACHE: bool = true;
// A seam of length l from qs marches the static field alone when the moving one exceeds it by SEAM_GAP·l at qs: along
// the seam the moving field (1-Lipschitz) drops by at most l and the static one (trilinear, gradient at most √3) rises
// by at most √3·l, so the moving one stays above it and min(static, moving) = static at every step.
const SEAM_GAP: f32 = 3.;
// The child texel's radiance: the m x m parent texels it covers (puv .. puv + m - 1; m = 2, or 1 where a ring stack's
// top level merges into the next stack's, of the same resolution), weighted by their solid angles, and at a
// stack's level 0 also by the cosine about the probe normal qn (see the cascade's main: qn = 0 elsewhere). qs = Q+d*end,
// the start the central seam reached; a texel whose start Q+d'*end lies outside the empty ball around qs (radius
// rq) is reached by a seam from qs, and a blocked one is replaced by the occluder's radiance: rgb, the unblocked
// texels' share of the radiance; a, the blocked texels' share of the weight, with their seam hit in *bq. gap: the
// moving distance minus the static one at qs. The parent's pass cached each texel's seam where no moving object was
// near it; the cached result is the trace's while none is near it now either (SEAM_GAP), and the static field and the
// probe's position are those it was traced with (a slot that takes in a new cell traces all its texels before any
// child merges it).
fn upper_quad(pk: i32, puv: vec2u, m: u32, qn: vec3f, qs: vec3f, rq: f32, gap: f32, q0: vec3f, end: f32, bq: ptr<function, vec3f>) -> vec4f {
  let U = lvx.a[casc.ulv]; let ur = u32(U.x); let pb = u32(U.y) + u32(pk) * ur * ur;
  var s = vec4f(0.); var w = 0.; var sc = vec4f(0.); var wc = 0.; var nb = 0;
  for (var i = 0u; i < m * m; i++) {
    let t = puv + vec2u(i % m, i / m);
    let tx = oct_texel((vec2f(t) + .5) / f32(ur) * 2. - 1.);
    let tw = c_rad[pb + t.y * ur + t.x];
    var Lt = vec4f(unpack2x16float(tw.x), unpack2x16float(tw.y).x, 0.);
    var v = q0 + tx.xyz * end - qs; let len = length(v);
    if (len > rq) {
      v /= len;
      var c = 0u; if (SEAM_CACHE && m == 2u && gap >= SEAM_GAP * len) { c = tw.y >> 16u; }
      var ts: f32;
      if (c == 0u) { ts = trace(qs, v, 0., len); } else if (c == SEAM_CLEAR) { ts = -1.; } else { ts = len * f32(c - 1u) / f32(SEAM_CLEAR - 2u); }
      if (ts >= 0.) { Lt = vec4f(0., 0., 0., 1.); if (nb == 0) { *bq = qs + v * ts; } nb++; }
    }
    s += tx.w * Lt; w += tx.w;
    let cw = tx.w * max(dot(qn, tx.xyz), 0.); sc += cw * Lt; wc += cw;
  }
  if (wc > 0.) { return sc / wc; }
  return s / w;
}

const CONE_K: f32 = 0.;
// a slice's luminance change that marks it as changed, relative to its own luminance or to the mean slice of its
// probe, whichever is more (a dim slice's change matters by what its readers receive): half a step of an 8-bit display,
// four times rgba16f's 0.05% rounding (the rays are deterministic: below it nothing of the inputs changed)
const CHANGE_REL: f32 = .002;
// highest level whose hits mark bounce sources (coarse levels' long rays would mark most of the scene)
const BOUNCE_MARK_LV: i32 = 0;
// per workgroup slot (a probe, or a 64-texel slice of one): Σ|Δ luminance|, Σ luminance (fixed point), reads,
// changed reads
var<workgroup> w_acc: array<atomic<u32>, 32>;   // per run of a slice or sub-unit in the workgroup (at most 8): 4
var<workgroup> w_q: array<u32, 8>;   // per run: its global slice + 1 if it queues the slice (0: not)
var<workgroup> w_c: array<u32, 8>;   // per run: 1 if it is its probe's first change this frame
const ACC_Q: f32 = 4096.;
const SLICE: u32 = 64u;   // = lod.rs SLICE
// slices per probe of an r x r map (= lod.rs units_per_probe): at most SLICE texels each, at least r / 4
fn slices(r: u32) -> u32 { return max(max(r * r / SLICE, r / 4u), 1u); }
// the texel's merged radiance, its seam code, and the hit to shade (weight 0: none)
var<private> g_out: vec3f;
var<private> g_sc: u32;
var<private> g_hq: vec3f;
var<private> g_hw: f32;
// shade: the texels of the workgroup with a hit, their count, and the radiance their hits add
var<workgroup> w_list: array<u32, 64>;
var<workgroup> w_n: atomic<u32>;
var<workgroup> w_add: array<vec3f, 64>;

// This workgroup's index in its dispatch, and its level entry (the last segment starting at or before its workgroup
// in the wave, in casc).
fn pick(wid: vec3u, nwg: vec3u) -> u32 {
  let b = wid.x + wid.y * nwg.x;
  let wg = wave.ch.x + b;
  var sg = 0u;
  for (var s = 1u; s < wave.n.x; s++) { if (wg >= wave.seg[s].wg0) { sg = s; } }
  casc = wave.seg[sg];
  return b;
}

// A texel of the workgroup's level entry: ok, its index i in the entry's radiance (probe k = i / r², direction uv), the
// map's side r, fresh (the probe just became active: its history is stale), its work entry with the fresh bit cleared
// (what a wake queues), and the mark its hit's reads stamp. Sets g_since, the stamp of its slice's last update
// (watch_read). A queued slice that already ran this frame (from the work list, earlier in its wave) is done: not ok.
struct Tx { ok: bool, i: u32, k: u32, uv: vec2u, r: u32, fresh: bool, ent: u32, mark: u32 }
fn texel_id(i0: u32) -> Tx {
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  let r = u32(A.x); let rr = r * r;
  var t = Tx(false, 0u, 0u, vec2u(0u), r, false, 0u, 0u);
  var i = i0;
  if (casc.list.z != 0u) {
    let span = select(rr / slices(r), casc.list.w, casc.list.w != 0u);   // texels per entry
    let n = i / span;
    var e = 0u;
    if (casc.list.z == 2u) {
      let ws = u32(frame.lod2.w) % WAKE_SLOTS;
      if (n >= min(atomicLoad(&work[wake_hdr(ws) + u32(casc.lv)]), casc.list.y)) { return t; }
      e = atomicLoad(&work[wake_list(ws) + u32(C.w) + n]);
    } else {
      if (n >= casc.list.y) { return t; }
      e = atomicLoad(&work[casc.list.x + n]);
    }
    t.fresh = (e & 1u) != 0u; t.ent = e & ~1u;
    // a probe read for visible pixels: its hits' reads mark the probes they read
    t.mark = select(0u, 2u, (e & 2u) != 0u && casc.lv % lvx.st.x <= BOUNCE_MARK_LV);
    i = (e >> 2u) * span + i % span;   // slices are consecutive within a probe
  } else if (i >= u32(A.w) * rr) { return t; }
  if (g_watch) {
    g_since = g_need[4u * u32(lvl.num.y) + 4u * (u32(C.w) + i / (rr / slices(r)))];
    if (casc.list.z == 2u && g_since == u32(frame.lod2.w)) { return t; }
  }
  t.ok = true; t.i = i; t.k = i / rr;
  let j = i % rr; t.uv = vec2u(j % r, j / r);
  return t;
}
fn tx_dir(t: Tx) -> vec3f { return oct_dec((vec2f(t.uv) + .5) / f32(t.r) * 2. - 1.); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = pick(wid, nwg);
  if (b >= wave.ch.y) { return; }
  g_watch = frame.lod2.w > 0.;
  let t = texel_id((wave.ch.x + b - casc.wg0) * 64u + li);
  if (!t.ok) { return; }
  texel(t);
  let o = wave.ch.z + (b * 64u + li) * SCR_WORDS;
  atomicStore(&work[o], bitcast<u32>(g_out.x)); atomicStore(&work[o + 1u], bitcast<u32>(g_out.y)); atomicStore(&work[o + 2u], bitcast<u32>(g_out.z));
  atomicStore(&work[o + 3u], g_sc | (min(g_reads, 255u) << 16u) | (min(g_creads, 255u) << 24u));
  atomicStore(&work[o + 4u], bitcast<u32>(g_hq.x)); atomicStore(&work[o + 5u], bitcast<u32>(g_hq.y)); atomicStore(&work[o + 6u], bitcast<u32>(g_hq.z));
  atomicStore(&work[o + 7u], bitcast<u32>(g_hw));
}

@compute @workgroup_size(64)
fn shade(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = pick(wid, nwg);
  if (b >= wave.ch.y) { return; }
  if (li < 32u) { atomicStore(&w_acc[li], 0u); }
  if (li < 8u) { w_q[li] = 0u; w_c[li] = 0u; }
  if (li == 0u) { atomicStore(&w_n, 0u); }
  w_add[li] = vec3f(0.);
  g_watch = frame.lod2.w > 0.;
  let i0 = (wave.ch.x + b - casc.wg0) * 64u;
  let base = wave.ch.z + b * 64u * SCR_WORDS;
  // before this workgroup's own slices take this frame's stamp (below)
  let t = texel_id(i0 + li);
  let o = base + li * SCR_WORDS;
  workgroupBarrier();
  if (t.ok && bitcast<f32>(atomicLoad(&work[o + 7u])) > 0.) { w_list[atomicAdd(&w_n, 1u)] = li; }
  workgroupBarrier();
  let rr = t.r * t.r;
  // a slice, or a sub-unit of one (a moving object's texels, lod.rs mark_moved): its run of texels in the workgroup
  let span = rr / slices(t.r); let unit = select(span, casc.list.w, casc.list.w != 0u);
  // the hits, one per invocation from the first: outgoing radiance at the hit times its weight
  if (li < atomicLoad(&w_n)) {
    let s = w_list[li];
    let ts = texel_id(i0 + s);
    let os = base + s * SCR_WORDS;
    let hq = vec3f(bitcast<f32>(atomicLoad(&work[os + 4u])), bitcast<f32>(atomicLoad(&work[os + 5u])), bitcast<f32>(atomicLoad(&work[os + 6u])));
    // cone tracing: a direction's texel covers ~4π/r² sr, half-angle ~sqrt(π)/r; CONE_K scales it (solver.rs, CASC_CONE)
    g_cone = CONE_K * 1.7725 / f32(ts.r);
    g_mark = ts.mark;
    w_add[s] = bitcast<f32>(atomicLoad(&work[os + 7u])) * shade_hit(hq, tx_dir(ts));
    g_mark = 0u;
    let sl = s / unit;
    atomicAdd(&w_acc[sl * 4u + 2u], g_reads);
    atomicAdd(&w_acc[sl * 4u + 3u], g_creads);
  }
  workgroupBarrier();
  let slot = li / unit;
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  if (t.ok) {
    let L = vec3f(bitcast<f32>(atomicLoad(&work[o])), bitcast<f32>(atomicLoad(&work[o + 1u])), bitcast<f32>(atomicLoad(&work[o + 2u]))) + w_add[li];
    let pk = atomicLoad(&work[o + 3u]);
    let gi = u32(A.y) + t.i;
    let ow = c_rad[gi];
    let old = vec3f(unpack2x16float(ow.x), unpack2x16float(ow.y).x);
    let nw = mix(L, old, select(frame.temporal, 0., t.fresh));
    let pw = rad_pack(vec4f(nw, 0.));
    c_rad[gi] = vec2u(pw.x, (pw.y & 0xffffu) | ((pk & 0xffffu) << 16u));
    // the texel's change, summed per slice below (lod.rs schedules changed slices on the latency deadline). The rays
    // are deterministic, so any change beyond the rgba16f rounding is a change of the probe's inputs.
    let lo = dot(old, vec3f(.2126, .7152, .0722)); let ln = dot(nw, vec3f(.2126, .7152, .0722));
    atomicAdd(&w_acc[slot * 4u], u32(min(abs(ln - lo) * ACC_Q, 1e6)));
    atomicAdd(&w_acc[slot * 4u + 1u], u32(min(max(lo, ln) * ACC_Q, 1e6)));
    atomicAdd(&w_acc[slot * 4u + 2u], (pk >> 16u) & 255u);
    atomicAdd(&w_acc[slot * 4u + 3u], pk >> 24u);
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
    let dl = f32(atomicLoad(&w_acc[slot * 4u])); var lu = atomicLoad(&w_acc[slot * 4u + 1u]);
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
    let cr = atomicLoad(&w_acc[slot * 4u + 3u]);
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

// The texel's trace and merge (g_out, g_sc, g_hq, g_hw).
fn texel(tx: Tx) {
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  let r = tx.r; let i = tx.i; let k = tx.k; let uv = tx.uv; let fresh = select(0., 1., tx.fresh);
  g_cone = CONE_K * 1.7725 / f32(r);
  let d = tx_dir(tx);
  let P = g_pn[A.z + i32(k)].xyz;
  let start = C.y; let end = C.z;
  let ubase = lvx.a[casc.ulv].z;
  var L = vec3f(0.); var q: vec3f;
  var hq = vec3f(0.); var hw = 0.;   // the texel's one shaded hit and its weight
  let m = max(u32(lvx.a[casc.ulv].x) / r, 1u); let puv = uv * m;
  // level 0 texels are what the probe's irradiance integrates: their merged part is the parent texels' mean weighted
  // by the cosine about the probe normal, so the 4 x 4 map's cosine integral resolves the parents' 8 x 8 directions
  var qn = vec3f(0.); if (casc.lv % lvx.st.x == 0) { qn = g_pn[lvl.num.y + A.z + i32(k)].xyz; }
  // This texel's seam for its children (entry lv - 1 of the stack merges into this one at half the resolution, its
  // interval ending at this one's start): from Q+d_c*start, d_c the child texel's direction, to Q+d*start, traced
  // below with the fallback seam's trace (so) where no moving object is near it; its code, g_sc (0: not cached). A
  // cached code holds until the slot takes in a new cell: its first update after that is fresh, with every slice due.
  var so = vec3f(0.); var sv = vec3f(0.); var sl = -1.; var sf = false;
  g_sc = 0u;
  if (SEAM_CACHE && casc.lv % lvx.st.x != 0) { g_sc = c_rad[u32(A.y) + i].y >> 16u; }
  if (SEAM_CACHE && casc.lv % lvx.st.x != 0 && (g_sc == 0u || fresh > 0. || casc.list.z == 0u)) {
    g_sc = 0u;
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
        if (ts >= 0.) { if (bw == 0.) { bq = e + v * ts; } bw += w; continue; }
      }
      watch_read(ubase + pk, true);
      var bt = vec3f(0.);
      let u = upper_quad(pk, puv, m, qn, qs, dq, dd - ds, q0, end, &bt);
      L += w * u.rgb;
      if (u.a > 0.) { if (bw == 0.) { bq = bt; } bw += w * u.a; }
    }
    if (wt > 0.) {
      if (bw > 0.) { hq = bq; hw = bw / wt; }
      L /= wt;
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
