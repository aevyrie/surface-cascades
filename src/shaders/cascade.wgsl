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
// A frame's updates are one range of workgroups: the table `wave` splits it into segments, each a run (rings.rs `runs`: a
// level's entries of every stack together, but the stacks' tops one by one) over its own whole workgroups (its lists of slices, of sub-units, of a sweep's steps; every probe in a full
// update), parents before their children. Only the sum over the parents' radiance needs that order, so the range runs as
// - main, all of it at once: the interval trace, and which seams the ray's merge needs marched, which it lists.
// - march: the listed seams.
// - resolve, a thread per texel with listed seams: which of the parents' texels its merge reaches.
//   Per texel, main or resolve stores in the scratch (in `work` from disp.d.z, SCR_WORDS per texel) those as bits, the
//   seam code, and the one hit to shade, which it lists (hit_put.wgsl).
// - hit_shade.wgsl, all listed hits at once, one per invocation: the hit's radiance (direct light and bounce) times
//   its weight, in place of its point. It reads the probes' irradiance, last frame's.
// - merge, a dispatch per dependency wave, top-down: adds the parents' texels, blends into the history and accounts the
//   slices' changes. It reads no field and no light.
// A pass runs until its slowest ray is done, so one pass over every level costs little more than one over the longest.
// A range over solver.rs CHUNK_GROUPS workgroups (a full update) runs in chunks of them, one after the other.
// list: offset, count, mode (0: every probe, 1: the list in `work`), texels per entry (0: a slice's; SUB_TEXELS: a sub-unit's; else those
// of a step of a sweep, 1 of every DIRS)
struct Casc { lv: i32, ulv: i32, has_upper: u32, wg0: u32, list: vec4u }
// n: the segments (at most four per level entry), then where in `work` start the waiting slices' words and their nodes (waits.wgsl). m: where
// starts the word in the probes' state that says when one last went to the irradiance passes, those passes' counters, and their lists.
struct Wave { n: vec4u, m: vec4u, seg: array<Casc, 256> }
struct ParentLink { idx: array<vec4i, 2>, w: array<vec4f, 2> }
@group(1) @binding(0) var<uniform> disp: Disp;   // d: its first workgroup of the range, its workgroups, then hit_put.wgsl's
@group(1) @binding(4) var<uniform> wave: Wave;
var<private> casc: Casc;   // this workgroup's run (texel_id: with its texel's level entry)
@group(1) @binding(1) var<storage, read> c_par: array<ParentLink>;   // per global probe index
@group(1) @binding(2) var<storage, read_write> c_rad: array<vec2u>;   // all levels, rgba16f with the seam code as alpha
// The schedule's words (schedule.wgsl), of them the lists of this frame's updates ((slice, sub-unit or step among the level's) << 2 |
// needed << 1 | fresh), then the dispatches' scratch and hit list.
@group(1) @binding(3) var<storage, read_write> work: array<atomic<u32>>;
const LATENCY: u32 = 4u;   // = schedule.rs LATENCY
// A waiting slice's key: the size of its change (relative to the slice's light, CHANGE_REL) by doublings from CHANGE_REL
// up to all of it, and among equals those of probes a pixel reads first.
fn wake_key(rel: f32, needed: bool) -> u32 {
  return 2u * u32(clamp(floor(log2(max(rel, CHANGE_REL) / CHANGE_REL)), 0., f32(SIZES - 1u))) + u32(needed);
}
// Lists probe g for the irradiance passes, c 0: irradiance.wgsl, 1: near_irr.wgsl; once a frame.
const STATE: u32 = 5u;   // = schedule.wgsl STATE
fn integrate(c: u32, g: u32) {
  let st = u32(frame.lod2.w); if (atomicMax(&work[wave.m.x + STATE * g], st) >= st) { return; }
  atomicStore(&work[wave.m.z + c * u32(lvl.num.y) + atomicAdd(&work[wave.m.y + c], 1u)], g << 1u);
}
// whether level entry lv is its stack's coarsest level
fn is_top(lv: i32) -> bool { return lv % lvx.st.x + 1 == lvx.st.x; }
// Seam code of a texel of a level entry above a stack's level 0: the seam of length l its children's merge takes to its
// start (find()). 0 = not cached, SEAM_CLEAR = clear, c otherwise = blocked at l·(c − 1) / (SEAM_CLEAR − 2). A slot
// that takes in a new cell loses its codes (place.wgsl), so a child that merges it before it stores its own traces.
const SEAM_CLEAR: u32 = 0x7fffu;
// beside the code in a texel's high half: its radiance has light from within its ray's own reach, a hit's or an emitter's (merge)
const OWN_LIGHT: u32 = 1u << 15u;
// Seam codes are cached where the static distance never changes and trace() marches it as map_static (solver.rs).
const SEAM_CACHE: bool = true;
// A seam of length l from qs marches the static field alone when the moving one exceeds it by SEAM_GAP·l at qs: along
// the seam the moving field (1-Lipschitz) drops by at most l and the static one (trilinear, gradient at most √3) rises
// by at most √3·l, so the moving one stays above it and min(static, moving) = static at every step.
const SEAM_GAP: f32 = 3.;
// The m x m parent texels a child texel covers (puv .. puv + m - 1; m = 2, or 1 where a ring stack's top level merges into
// the next stack's, of the same resolution): their directions, and their weights in the merge, summing to 1: their solid
// angles, at a stack's level 0 times the cosine about the probe normal qn (qn = 0 elsewhere).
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

const CONE_K: f32 = 0.;
// highest level whose hits mark bounce sources (coarse levels' long rays would mark most of the scene)
const BOUNCE_MARK_LV: i32 = 0;
// merge: per run of a slice, a sub-unit or a slice's texels of a sweep step in the workgroup (at most 64) Σ|Δ luminance|, Σ luminance (fixed point)
var<workgroup> w_acc: array<atomic<u32>, 128>;
const ACC_Q: f32 = 4096.;
var<workgroup> w_miss: array<u32, 64>;   // per run: what its slice misses now (miss_now), and HELD
var<workgroup> w_keep: array<f32, 64>;   // per run: the part of its light from beyond its rays' reach that stays
const HELD: u32 = 256u;
const SUB_TEXELS: u32 = 8u;   // = schedule.rs SUB_TEXELS
const DIRS: u32 = 16u;   // = schedule.wgsl DIRS
// The texel j of an r x r map (r a power of two) in the order slices and sub-units count them in: along a Z curve (=
// schedule.rs z_dec), so each is a block of the map. A step of the sweep takes the same one of every DIRS texels of it: one of
// each block of 4 x 4, which is a direction of the map two levels finer. The radiance is stored by rows.
fn z_dec(j: u32) -> vec2u {
  var v = vec2u(j, j >> 1u) & vec2u(0x55555555u);
  v = (v | (v >> vec2u(1u))) & vec2u(0x33333333u);
  v = (v | (v >> vec2u(2u))) & vec2u(0x0f0f0f0fu);
  return (v | (v >> vec2u(4u))) & vec2u(0x00ff00ffu);
}
// Scratch words (hit_put.wgsl): 0-2 the hit's point, then its light, or the radiance without the parents'; 3 the seam code,
// RAN; 5 per parent 2 bits (0: left out, 1: its seam is blocked, 2: merged); 6 the merged
// parents' blocked texels (4 bits each); 10 and 13 the emitters' radiance (hit.wgsl emit_texel). Before resolve: see LISTED.
const RAN: u32 = 1u << 16u;

// This workgroup's run (the last segment starting at or before workgroup wg of the range), in casc.
fn pick(wg: u32) {
  var lo = 0u; var hi = wave.n.x;
  while (hi - lo > 1u) { let c = (lo + hi) / 2u; if (wg >= wave.seg[c].wg0) { lo = c; } else { hi = c; } }
  casc = wave.seg[lo];
}

// A texel of the workgroup's run, whose level entry casc takes: ok, its index i in the level's radiance (probe k = i / r², direction uv), its index s in the order of slices (z_dec), the
// map's side r, fresh (the probe is in a new cell: its history is stale), its work entry with the fresh bit cleared, and the mark its hit's reads stamp.
struct Tx { ok: bool, i: u32, s: u32, k: u32, uv: vec2u, r: u32, fresh: bool, ent: u32, mark: u32 }
fn texel_id(i0: u32) -> Tx {
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  let r = u32(A.x); let rr = r * r;
  var t = Tx(false, 0u, 0u, 0u, vec2u(0u), r, false, 0u, 0u);
  var i = i0;
  if (casc.list.z != 0u) {
    let span = select(rr / slices(r), casc.list.w, casc.list.w != 0u);   // texels per entry
    let n = i / span;
    if (n >= casc.list.y) { return t; }
    let e = atomicLoad(&work[casc.list.x + n]);
    t.fresh = (e & 1u) != 0u; t.ent = e & ~1u;
    // a probe read for visible pixels: its hits' reads mark the probes they read
    t.mark = select(0u, 2u, (e & 2u) != 0u && casc.lv % lvx.st.x <= BOUNCE_MARK_LV);
    if (is_step()) { i = (e >> 2u) / DIRS * rr + (i % span) * DIRS + (e >> 2u) % DIRS; }
    else { i = (e >> 2u) * span + i % span; }   // slices are consecutive within a probe
  } else if (i >= u32(A.w) * rr) { return t; }
  t.s = i; t.k = i / rr;
  // (a slot without a probe has nothing to trace, nor an entry)
  let g = A.z + i32(t.k); if (g_pn[g].x > 5e8) { return t; }
  t.ok = true; let e = entry_of(g);
  if (is_top(casc.lv)) { t.ok = e == casc.lv; } else { casc.lv = e; casc.ulv = e + 1; }
  t.uv = z_dec(i % rr); t.i = t.k * rr + t.uv.y * r + t.uv.x;
  return t;
}
// Whether the workgroup runs a step of the sweep: entries probe · DIRS + step
fn is_step() -> bool { return casc.list.w != 0u && casc.list.w != SUB_TEXELS; }
fn tx_dir(t: Tx) -> vec3f { return oct_dec((vec2f(t.uv) + .5) / f32(t.r) * 2. - 1.); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wid.x + wid.y * nwg.x;
  if (b >= disp.d.y) { return; }
  let wg = disp.d.x + b;
  pick(wg);
  let t = texel_id((wg - casc.wg0) * 64u + li);
  let x = b * 64u + li; let o = disp.d.z + x * SCR_WORDS;
  if (!t.ok || (frame.lod2.w > 0. && no_parents(t) && !has_light(lvx.a[casc.lv].z + i32(t.k)))) { atomicStore(&work[o + 3u], 0u); return; }
  find(t, o, x);
}

// Whether probe g has no parents and none to come (the last stack's top, and one beside cells without a probe or a slot): it merges into
// none, so its rays go on to the end of the last stack's top's.
fn lone(g: i32) -> bool { return all(c_par[g].idx[0] == vec4i(-1)) && all(c_par[g].idx[1] == vec4i(-1)); }
// Whether texel t's probe merges into others that are still to come, none of which has a slot now: it waits for its first update until one has.
fn no_parents(t: Tx) -> bool {
  if (casc.has_upper == 0u) { return false; }
  let g = lvx.a[casc.lv].z + i32(t.k);
  return all(c_par[g].w[0] <= vec4f(0.)) && all(c_par[g].w[1] <= vec4f(0.)) && !lone(g);
}
// Whether probe g holds radiance of its own: it has run since its slot took it in (place.wgsl; a slot that takes its probe back
// keeps its light). The light a probe starts with (light.rs) is irradiance alone, for hits to read, and nothing to merge.
fn has_light(g: i32) -> bool { return g_need[4 * g + 3] != 1u; }

// The slice (of a parent) that holds the directions of the texel at place s in the order of an r x r map's, which merges into it.
fn up_slice(s: u32, r: u32) -> u32 {
  let ur = u32(lvx.a[casc.ulv].x); let m = max(ur / r, 1u);
  return s * m * m / (ur * ur / slices(ur));
}
// What parent j of probe g counts in the merge of a texel whose directions its slice us holds (up_slice): its link weight, less the
// share of its light there that is missing; 0 if it has none. (Never 0 if it has any: where no other parent is there it gives all.)
fn parent_w(g: i32, j: u32, us: u32) -> f32 {
  let w = c_par[g].w[j / 4u][j % 4u]; if (w <= 0.) { return 0.; }
  let pk = c_par[g].idx[j / 4u][j % 4u]; let U = lvx.a[casc.ulv]; if (!has_light(U.z + pk)) { return 0.; }
  let m = g_need[miss_at(u32(lvx.c[casc.ulv].w) + u32(pk) * slices(u32(U.x)) + us)];
  return w * max(1. - f32(m) / 255., 1. / 256.);
}
// The share of its light that the slice of probe g misses now, in 1/255, whose texels are the n from place s on in the order of an r x r
// map's: that of its parents without a slot (their links' weights lack it, place.wgsl link_slots) or without light, and what the others
// miss of theirs in its directions, up to the last stack's top. Nothing for a lone one.
fn miss_now(g: i32, s: u32, n: u32, r: u32) -> u32 {
  if (casc.has_upper == 0u || lone(g)) { return 0u; }
  var c = 1.;
  for (var us = up_slice(s, r); us <= up_slice(s + n - 1u, r); us++) {
    var h = 0.; for (var j = 0u; j < 8u; j++) { h += parent_w(g, j, us); }
    c = min(c, h);
  }
  return u32(round(255. * clamp(1. - c, 0., 1.)));
}

// The merged parents' radiance along texel t's direction: per parent its texels' weighted mean, the blocked ones at the radiance H of
// their occluder (the texel's hit), over the parents that have light and hold radiance along it; black where there are none. What a
// parent weighs is settled here, after its own update, not where the seams are found (find, resolve): it may get its first light this frame.
fn parents(t: Tx, st: u32, bl: u32, H: vec3f) -> vec3f {
  let U = lvx.a[casc.ulv]; let ur = u32(U.x); let m = max(ur / t.r, 1u); let puv = t.uv * m;
  var Q = quad_of(ur, puv, m, quad_normal(t.k));
  let g = lvx.a[casc.lv].z + i32(t.k); let pl = c_par[g];
  var L = vec3f(0.); var wt = 0.; let us = up_slice(t.s % (t.r * t.r), t.r);
  // k = 1: no parent with light starts in the open, so those that start inside solid give theirs: that of the face around them (hit.wgsl trace_i)
  for (var n = 0u; n < 16u; n++) {   // (one loop: the compilers inline its body once)
    let j = n & 7u; let k = n >> 3u; if (k == 1u && j == 0u && wt > 0.) { break; }
    let s = (st >> (2u * j)) & 3u; if ((s == 0u) != (k == 1u)) { continue; }
    let pk = pl.idx[j / 4u][j % 4u]; let w = parent_w(g, j, us); if (w <= 0.) { continue; }
    wt += w;
    if (s == 1u) { L += w * H; continue; }
    let pb = u32(U.y) + u32(pk) * ur * ur;
    for (var i = 0u; i < 4u; i++) {
      if (i >= Q.n) { break; }
      if (((bl >> (4u * j + i)) & 1u) != 0u) { L += w * Q.w[i] * H; continue; }
      let c = puv + vec2u(i % m, i / m); let v = c_rad[pb + c.y * ur + c.x];
      L += w * Q.w[i] * vec3f(unpack2x16float(v.x), unpack2x16float(v.y).x);
    }
  }
  return select(vec3f(0.), L / wt, wt > 0.);
}

@compute @workgroup_size(64)
fn merge(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wid.x + wid.y * nwg.x;
  if (b >= disp.d.y) { return; }
  let wg = disp.d.x + b;
  pick(wg);
  var t = texel_id((wg - casc.wg0) * 64u + li);
  let o = disp.d.z + (b * 64u + li) * SCR_WORDS;
  let pk = atomicLoad(&work[o + 3u]);
  t.ok = t.ok && (pk & RAN) != 0u;
  let rr = t.r * t.r;
  // a slice, a sub-unit of one (a moving object's texels, schedule.wgsl reach) or the texels of one a sweep step takes: its
  // run of texels in the workgroup
  let span = rr / slices(t.r);
  let swp = is_step();
  let unit = select(select(span, casc.list.w, casc.list.w != 0u), span / DIRS, swp);
  let slot = li / unit;
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  // What the slice misses now, and whether it holds light that misses less (HELD): then what it holds stands in for the parents that
  // went, by their part of its share, and its share stays. The parents left give the rest, so each update replaces a part of what it holds, and
  // where nothing changes any more it ends at their light, whatever it held. Without any it stays. Light from within a texel's own reach
  // (OWN_LIGHT) stands in for none of it: what its ray hit, or the emitter it went to, may have left.
  let mu = miss_at(u32(C.w) + t.s / span);
  if (t.ok && li % unit == 0u) {
    let g = A.z + i32(t.k); let m = miss_now(g, t.s % rr - t.s % span, span, t.r);
    let had = g_need[mu]; let held = has_light(g) && !t.fresh && frame.lod2.w > 0. && had < m;
    w_miss[slot] = m | select(0u, HELD, held); w_keep[slot] = select(0., f32(m - min(had, m)) / f32(255u - min(had, 254u)), held);
  }
  workgroupBarrier();
  if (t.ok) {
    var L = vec3f(bitcast<f32>(atomicLoad(&work[o])), bitcast<f32>(atomicLoad(&work[o + 1u])), bitcast<f32>(atomicLoad(&work[o + 2u])));
    let ps = atomicLoad(&work[o + 5u]);
    let gi = u32(A.y) + t.i;
    let ow = c_rad[gi];
    let old = vec3f(unpack2x16float(ow.x), unpack2x16float(ow.y).x);
    if (ps != 0u) { L = parents(t, ps, atomicLoad(&work[o + 6u]), L); }
    let em = rad_unpack(vec2u(atomicLoad(&work[o + 13u]), atomicLoad(&work[o + 10u]))).rgb; L += em;
    if ((pk & BEYOND) != 0u && ((ow.y >> 16u) & OWN_LIGHT) == 0u) { L = mix(L, old, w_keep[slot]); }
    let own = select(0u, OWN_LIGHT, (pk & BEYOND) == 0u || any(em > vec3f(0.)));
    let nw = mix(L, old, select(frame.temporal, 0., t.fresh));
    let pw = rad_pack(vec4f(nw, 0.));
    c_rad[gi] = vec2u(pw.x, (pw.y & 0xffffu) | (((pk & SEAM_CLEAR) | own) << 16u));
    // the texel's change, summed per slice below. The rays
    // are deterministic, so any change beyond the rgba16f rounding is a change of the probe's inputs.
    let lo = dot(old, vec3f(.2126, .7152, .0722)); let ln = dot(nw, vec3f(.2126, .7152, .0722));
    atomicAdd(&w_acc[slot * 2u], u32(min(abs(ln - lo) * ACC_Q, 1e6)));
    atomicAdd(&w_acc[slot * 2u + 1u], u32(min(ln * ACC_Q, 1e6)));
  }
  workgroupBarrier();
  // The slot's first texel decides for the slice: changed if its luminance moved by more than the CHANGE_REL limit in
  // this update or since it last counted as changed (so slow drift, bounce light converging in small steps, adds up).
  // A changed slice stamps its probe and waits (waits.wgsl) by the size of the change it still has to follow (wake_key): of a part of
  // its texels what they moved by; of a slice updated whole what it may be expected to move by within LATENCY frames more, at
  // the pace of this change since its last update. What the probes it reads changed by is in that already: it has read them, each with
  // its share of the slice's light, so a change that fades from bounce to bounce ends where it falls below the limit. A fresh
  // slice's history was stale: its first update sets the reference, stamps its probe and waits for another, as the probes it read may have had no light yet. A sub-unit counts its own change
  // against the same limit, a sweep step's texels theirs as the slice's, and both leave the slice's stored luminance and
  // update stamp (its other texels were not traced); changed, it waits as a whole, so the texels a moving object reached trace
  // again within the deadline, their hits shaded by the irradiance the move fed since (the moving object's light in their second bounce).
  if (t.ok && li % unit == 0u && !has_light(i32(u32(A.z) + t.k))) { g_need[4u * (u32(A.z) + t.k) + 3u] = 0u; }
  if (t.ok && li % unit == 0u && frame.lod2.w > 0.) {
    let g = u32(A.z) + t.k;   // global probe index
    let gk = 4u * g;
    let su = u32(lvl.num.y) * 4u;
    let s0 = u32(C.w);
    let gs = s0 + t.s / span;   // global slice index
    let gu = su + SLICE_WORDS * gs;
    let st = u32(frame.lod2.w);
    let part = unit != span;
    let dl = f32(atomicLoad(&w_acc[slot * 2u])) * select(1., f32(DIRS), swp); var lu = atomicLoad(&w_acc[slot * 2u + 1u]);
    let had = g_need[gu + 1u]; if (part) { lu = had; } else { g_need[gu + 1u] = lu; }
    let upl = rr / span; let u0 = gs - (gs - s0) % upl;
    var tot = 0.;
    for (var s = 0u; s < upl; s++) { tot += f32(g_need[su + SLICE_WORDS * (u0 + s) + 1u]); }
    let base = max(f32(max(lu, had)), tot / f32(upl)); let lim = CHANGE_REL * base;
    let moved = select(max(dl, abs(f32(lu) - f32(g_need[gu + 2u]))), dl, part);
    var changed = false; var rel = 0.;
    // (what it misses moved: a change to those that read it, which weigh it by that; a part of a slice leaves its other texels as they were)
    let m = w_miss[slot]; if (!part && (m & HELD) == 0u && g_need[mu] != m) { g_need[mu] = m; g_need[gk + 2u] = st; }
    if (t.fresh) { g_need[gu + 2u] = lu; g_need[gk + 2u] = st; }
    else if (moved > lim) {
      changed = true; rel = min(moved / max(base, 1.), 1.); g_need[gk + 2u] = st;
      if (!part) { g_need[gu + 2u] = lu; }
    }
    if (!part) { rel *= min(f32(LATENCY) / f32(max(st - min(g_need[gu], st), 1u)), 1.); changed = t.fresh || rel >= CHANGE_REL; }
    if (changed) { wait_for(wave.n.yz, gs, wake_key(rel, (t.ent & 2u) != 0u), (1u << (span / SUB_TEXELS)) - 1u); }
    // (a slice the sweep updates by its steps counts from the first of them)
    if (!part || (swp && t.s % span == 0u)) { g_need[gu] = st; }
    // the probe's integration follows: at level 0 always, a coarser one's where its light changed
    if (casc.lv % lvx.st.x == 0) { integrate(0u, g); } else if (g_need[gk + 2u] == st) {
      integrate(1u, g);
      let w = wave.m.w + g / 32u; let b = 1u << (g % 32u); if ((atomicLoad(&work[w]) & b) == 0u) { atomicOr(&work[w], b); }   // its near field's hits read such light (schedule.wgsl near_late)
    }
  }
}

// The seams a texel needs marched are listed (disp.h.x: how many, the workgroups that march them, then a word each) and
// marched by threads that go from one to the next without waiting for each other: threads working through one texel's
// seams wait for the texel with the most. A listed seam's word is its texel's place in the dispatch << 6 | its id | LISTED;
// its result replaces it: how far along it is blocked, or a negative number. The seams' ids: 5 j the central one to parent j, 5 j + 1 + i
// that to its texel i, SEAM_OWN the texel's own. A texel's lie one after the other in that order. The texels with listed
// seams (disp.h.y: how many, their dispatch's size, then their places) take the results in `resolve`.
// Such a texel's scratch: 0 the list's place of its first seam (NO_LIST: the list was full, resolve marches them), 1 the
// parents that hold radiance along it (bits 0-7), those whose central seam is listed (8-15) and FALLBACK, 2 the parents'
// texels whose seam is listed (4 bits each), 6 the place of its own seam, 7-9 its direction, 12 its level
// entry << 26 | its place in the entry's radiance; in word 3 LISTED_OWN, LISTED_UP: which it has.
const LISTED: u32 = 1u << 31u;
const NO_LIST: u32 = 0xffffffffu;
const SEAM_OWN: u32 = 40u;
const FALLBACK: u32 = 1u << 16u;
const LISTED_OWN: u32 = 1u << 21u;
const LISTED_UP: u32 = 1u << 22u;
const BEYOND: u32 = 1u << 23u;   // the texel's ray met nothing, and there is a level to go on into
const PER_THREAD: u32 = 16u;   // seams a thread marches, about, where the list is long enough to fill the GPU with
const MIN_GROUPS: u32 = 512u;  // this many workgroups; in a shorter list fewer, down to one
fn march_groups(n: u32) -> u32 { return max(min((n + 63u) / 64u, MIN_GROUPS), (n + 64u * PER_THREAD - 1u) / (64u * PER_THREAD)); }
const RUN_STEPS: i32 = 4;      // steps between looks for the next seam
struct Seam { o: vec3f, v: vec3f, len: f32 }
// A texel by its scratch: its level entry, the one it merges into (rings.rs parent_entry), its probe, its uv in the map of side r
struct Home { lv: i32, ulv: i32, g: i32, uv: vec2u, r: u32 }
fn texel_at(o: u32) -> Home {
  let w = atomicLoad(&work[o + 12u]); let lv = i32(w >> 26u); let i = w & 0x3ffffffu;
  let A = lvx.a[lv]; let r = u32(A.x); let j = i % (r * r); let nls = lvx.st.x;
  return Home(lv, select(lv + nls, lv + 1, lv % nls + 1 < nls), A.z + i32(i / (r * r)), vec2u(j % r, j / r), r);
}
fn seam(o: vec3f, v: vec3f) -> Seam { let len = length(v); return Seam(o, v / len, len); }
fn get3(o: u32) -> vec3f { return vec3f(bitcast<f32>(atomicLoad(&work[o])), bitcast<f32>(atomicLoad(&work[o + 1u])), bitcast<f32>(atomicLoad(&work[o + 2u]))); }
// Seam id of the texel whose scratch starts at o
fn seam_at(o: u32, id: u32) -> Seam {
  let h = texel_at(o); let lv = h.lv; let uv = h.uv; let g = h.g; let r = h.r;
  let d = get3(o + 7u); let P = g_pn[g].xyz;
  if (id == SEAM_OWN) {
    let start = lvx.c[lv].y;
    let qs = P + oct_dec((vec2f(uv / 2u) + .5) / f32(r / 2u) * 2. - 1.) * start;
    return seam(qs, P + oct_texel((vec2f(uv) + .5) / f32(r) * 2. - 1.).xyz * start - qs);
  }
  let end = lvx.c[lv].z; let U = lvx.a[h.ulv]; let ur = u32(U.x);
  let j = id / 5u; let s = id % 5u;
  let q0 = g_pn[U.z + c_par[g].idx[j / 4u][j % 4u]].xyz; let qs = q0 + d * end;
  if (s == 0u) { let e = P + d * end; return seam(e, qs - e); }
  let m = max(ur / r, 1u); let i = s - 1u;
  return seam(qs, q0 + oct_texel((vec2f(uv * m + vec2u(i % m, i / m)) + .5) / f32(ur) * 2. - 1.).xyz * end - qs);
}

// main's work on texel tx (scratch o, place x): its ray, and which seams its merge needs. Without any it is done.
fn find(tx: Tx, o: u32, x: u32) {
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv]; let r = tx.r; let uv = tx.uv; let g = A.z + i32(tx.k);
  g_cone = CONE_K * 1.7725 / f32(r);
  let alone = lone(g);
  let d = tx_dir(tx); let P = g_pn[g].xyz; let start = C.y; let end = select(C.z, lvx.c[lvl.num.x - 1].z, alone);
  // This texel's seam for its children (entry lv - 1 of the stack merges into this one at half the resolution, its
  // interval ending at this one's start): from Q+d_c*start, d_c the child texel's direction, to Q+d*start, where no
  // moving object is near it; its code, sc (0: not cached). A cached code holds until the slot takes in a new cell.
  var sc = 0u; var own = false;
  if (SEAM_CACHE && casc.lv % lvx.st.x != 0) {
    sc = (c_rad[u32(A.y) + tx.i].y >> 16u) & SEAM_CLEAR;
    if (sc == 0u) {
      let qs = P + oct_dec((vec2f(uv / 2u) + .5) / f32(r / 2u) * 2. - 1.) * start;
      let len = length(P + oct_texel((vec2f(uv) + .5) / f32(r) * 2. - 1.).xyz * start - qs);
      let ds = map_static(qs).x;
      if (shadow_dyn(qs).x - ds >= SEAM_GAP * len) { sc = SEAM_CLEAR; own = len > ds && ds >= 0.; }
    }
  }
  let em = rad_pack(vec4f(emit_texel(P, vec2f(uv) + .5, i32(r), start, end, quad_normal(tx.k), EMIT_WORLD), 0.));
  atomicStore(&work[o + 13u], em.x); atomicStore(&work[o + 10u], em.y);
  var q: vec3f; let t = trace_i(P, d, start, end, &q);
  // The seams to the parents.
  // - The central seam runs from e, this ray's end (in free space, since the interval escaped), to qs = q0 + d*end, where
  //   the parent's ray for d starts. Inside the empty balls around both ends (radii map(e), map(qs)) it is clear.
  // - A parent texel whose own start q0 + d'*end lies outside the empty ball around qs is reached by a seam from qs. The
  //   parent's update cached it where no moving object was near; the cached result is the trace's while none is near now
  //   either (SEAM_GAP): the static field and the probe's position are those it was traced with. A cached blocked one is
  //   listed with its result.
  // A parent whose ray for d starts inside solid holds no radiance along d: the others share its weight. Only when every
  // parent's start is inside solid does the texel take the radiance of the occluder its (fallback) seam meets.
  var live = 0u; var cen = 0u; var qm = 0u; var kn = 0u; var fb = -1;
  let U = lvx.a[casc.ulv]; let ur = u32(U.x); let m = max(ur / r, 1u); let puv = uv * m; let up = t < 0. && !alone;
  if (up) {
    let e = P + d * end; let de = map(e).x;
    let pl = c_par[g];
    for (var j = 0u; j < 8u; j++) {
      let pk = pl.idx[j / 4u][j % 4u]; if (pk < 0 || pl.w[j / 4u][j % 4u] <= 0.) { continue; }
      let q0 = g_pn[U.z + pk].xyz; let qs = q0 + d * end;
      let ds = map_static(qs).x; let dd = shadow_dyn(qs).x; let dq = min(ds, dd);
      if (dq < 0.) { fb = i32(j); continue; }
      live |= 1u << j;
      if (length(qs - e) > de + dq) { cen |= 1u << j; }
      for (var i = 0u; i < 4u; i++) {
        if (i >= m * m) { break; }
        let c2 = puv + vec2u(i % m, i / m);
        let len = length(q0 + oct_texel((vec2f(c2) + .5) / f32(ur) * 2. - 1.).xyz * end - qs);
        if (len <= dq) { continue; }
        let b = 1u << (4u * j + i);
        if (SEAM_CACHE && m == 2u && dd - ds >= SEAM_GAP * len) {
          let c = (c_rad[u32(U.y) + u32(pk) * ur * ur + c2.y * ur + c2.x].y >> 16u) & SEAM_CLEAR;
          if (c == SEAM_CLEAR) { continue; }
          if (c != 0u) { kn |= b; }
        }
        qm |= b;
      }
    }
  }
  let fall = live == 0u && fb >= 0;
  // the fallback seam takes the last march; a seam of this texel's that needed it is left uncached
  if (fall && own) { own = false; sc = 0u; }
  var n = countOneBits(cen) + countOneBits(qm); if (fall) { n = 1u; }
  let nu = n; if (own) { n++; }
  // a listed own seam's code is resolve's
  var fl = select(sc, 0u, own) | RAN;
  if (own) { fl |= LISTED_OWN; } if (nu > 0u) { fl |= LISTED_UP; } if (up) { fl |= BEYOND; }
  g_mark = tx.mark;
  if (nu == 0u) {
    // the parents' texels are all reached (none, where the ray hit or meets the sky)
    var st = 0u; for (var j = 0u; j < 8u; j++) { st |= ((live >> j) & 1u) << (2u * j + 1u); }
    atomicStore(&work[o + 5u], st); atomicStore(&work[o + 6u], 0u);
    if (t >= 0.) { hit_put(x, q, d, 1., ray_gap(P, q, r), HIT_HERE, fl); }
    else { var L = vec3f(0.); if (!up) { L = sky(d, sky_cone(tx.r)); } put3(o, L); atomicStore(&work[o + 3u], fl); }
    if (n == 0u) { return; }
  }
  var at = atomicAdd(&work[disp.h.x], n); let e1 = at + n;
  let gn = march_groups(e1) - march_groups(at); if (gn > 0u) { atomicAdd(&work[disp.h.x + 1u], gn); }
  let ok = e1 <= disp.h.z; let l0 = disp.h.x + 2u;
  if (nu > 0u) {
    atomicStore(&work[o], select(NO_LIST, at, ok)); atomicStore(&work[o + 1u], select(live | (cen << 8u), (1u << (8u + u32(max(fb, 0)))) | FALLBACK, fall));
    atomicStore(&work[o + 2u], qm); atomicStore(&work[o + 3u], fl | (g_mark << HIT_MARK));
    put3(o + 7u, d);
  }
  if (nu == 0u && t < 0.) { put3(o + 7u, d); }
  atomicStore(&work[o + 12u], (u32(casc.lv) << 26u) | tx.i);
  if (!ok) { for (var k = at; k < min(e1, disp.h.z); k++) { atomicStore(&work[l0 + k], 0u); } }
  else {
    let w = LISTED | (x << 6u);
    if (fall) { atomicStore(&work[l0 + at], w | (5u * u32(fb))); at++; }
    else {
      for (var j = 0u; j < 8u; j++) {
        if (((cen >> j) & 1u) != 0u) { atomicStore(&work[l0 + at], w | (5u * j)); at++; }
        for (var i = 0u; i < 4u; i++) {
          let b = 1u << (4u * j + i); if ((qm & b) == 0u) { continue; }
          let id = 5u * j + 1u + i; var v = w | id;
          if ((kn & b) != 0u) {
            let c2 = puv + vec2u(i % m, i / m);
            let c = (c_rad[u32(U.y) + u32(c_par[g].idx[j / 4u][j % 4u]) * ur * ur + c2.y * ur + c2.x].y >> 16u) & SEAM_CLEAR;
            v = bitcast<u32>(seam_len(g, U.z + c_par[g].idx[j / 4u][j % 4u], d, c2, ur, end) * f32(c - 1u) / f32(SEAM_CLEAR - 2u));
          }
          atomicStore(&work[l0 + at], v); at++;
        }
      }
    }
    if (own) { atomicStore(&work[l0 + at], w | SEAM_OWN); }
  }
  if (own) { atomicStore(&work[o + 6u], select(NO_LIST, e1 - 1u, ok)); }
  let p = atomicAdd(&work[disp.h.y], 1u); if (p % 256u == 0u) { atomicAdd(&work[disp.h.y + 1u], 1u); }
  atomicStore(&work[disp.h.y + 2u + p], x);
}
// length of the seam from global probe pp's start along d to its start for its texel c2
fn seam_len(g: i32, pp: i32, d: vec3f, c2: vec2u, ur: u32, end: f32) -> f32 {
  let q0 = g_pn[pp].xyz;
  return length(q0 + oct_texel((vec2f(c2) + .5) / f32(ur) * 2. - 1.).xyz * end - (q0 + d * end));
}

@compute @workgroup_size(64)
fn march(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = min(atomicLoad(&work[disp.h.x]), disp.h.z); let l0 = disp.h.x + 2u;
  // neighbours in the list go to neighbouring threads
  let T = 64u * march_groups(n);
  var k = 64u * wid.x + li; if (k >= T) { return; }
  g_cone = 0.;
  var S = Seam(vec3f(0.), vec3f(0.), 0.); var mt = trace_start(0.); var on = false;
  loop {
    if (!on) {
      if (k >= n) { break; }
      let w = atomicLoad(&work[l0 + k]);
      if ((w & LISTED) == 0u) { k += T; continue; }
      S = seam_at(disp.d.z + ((w & ~LISTED) >> 6u) * SCR_WORDS, w & 63u); mt = trace_start(0.); on = true;
    }
    let ts = trace_run(S.o, S.v, S.len, RUN_STEPS, &mt);
    if (ts == TRACE_PAUSED) { continue; }
    atomicStore(&work[l0 + k], bitcast<u32>(ts)); k += T; on = false;
  }
}

// Seam id's result: listed at place at, or marched here
fn seam_result(o: u32, id: u32, at: u32, over: bool) -> f32 {
  if (over) { let S = seam_at(o, id); return trace(S.o, S.v, 0., S.len); }
  return bitcast<f32>(atomicLoad(&work[disp.h.x + 2u + at]));
}
@compute @workgroup_size(64)
fn resolve(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = 64u * (4u * wid.x + wid.y) + li; if (n >= atomicLoad(&work[disp.h.y])) { return; }
  let x = atomicLoad(&work[disp.h.y + 2u + n]); let o = disp.d.z + x * SCR_WORDS;
  let fl = atomicLoad(&work[o + 3u]); let up = (fl & LISTED_UP) != 0u; let own = (fl & LISTED_OWN) != 0u;
  var at = atomicLoad(&work[o]); let ownat = atomicLoad(&work[o + 6u]);
  let over = select(ownat, at, up) == NO_LIST; g_cone = 0.;
  let lm = atomicLoad(&work[o + 1u]); let qm = atomicLoad(&work[o + 2u]);
  let fall = (lm & FALLBACK) != 0u; let cen = select((lm >> 8u) & 0xffu, 0u, !up); let live = select(lm & 0xffu, 0u, !up);
  let h = texel_at(o); let g = h.g; let ur = u32(lvx.a[h.ulv].x); let m = max(ur / h.r, 1u);
  casc.lv = h.lv; var Q = quad_of(ur, h.uv * m, m, quad_normal(u32(g - lvx.a[h.lv].z)));
  // Blocked seams are shaded once, at the first one's hit (bw: their total weight by the links); merge weighs it (parents)
  var st = 0u; var bl = 0u; var bw = 0.; var bid = 0u; var bts = 0.; var tid = 0u; var tts = 0.;
  // the seams in their order: s = 0 the central one of parent j, else its texel s - 1's (one call site of the march)
  for (var id = 0u; id <= SEAM_OWN; id++) {
    let j = id / 5u; let s = id % 5u;
    var on = false;
    if (id == SEAM_OWN) { on = own; }
    else if (!up) { continue; }
    else {
      if (s == 0u) {
        if (((live >> j) & 1u) != 0u) { st |= 2u << (2u * j); }
        on = ((cen >> j) & 1u) != 0u;
      } else { on = ((qm >> (4u * j + s - 1u)) & 1u) != 0u && !fall; }
    }
    if (!on) { continue; }
    let ts = seam_result(o, id, select(at, ownat, id == SEAM_OWN), over); at++;
    if (id == SEAM_OWN) {
      var sc = SEAM_CLEAR; if (ts >= 0.) { sc = 1u + u32(round(clamp(ts / seam_at(o, id).len, 0., 1.) * f32(SEAM_CLEAR - 2u))); }
      atomicOr(&work[o + 3u], sc); if (!up) { atomicStore(&work[o + 6u], 0u); }
      break;
    }
    if (fall) { bid = id; bts = max(ts, 0.); bw = 1.; continue; }
    // (the texels of a parent whose central seam is blocked are not read)
    if (((st >> (2u * j)) & 3u) == 1u || ts < 0.) { continue; }
    let w = c_par[g].w[j / 4u][j % 4u];
    // a parent's first blocked texel stands for all of its blocked ones, also where its own weight is 0
    if (s == 0u || ((bl >> (4u * j)) & 15u) == 0u) { tid = id; tts = ts; }
    if (bw == 0.) { bid = tid; bts = tts; }
    if (s == 0u) { bw += w; st = (st & ~(3u << (2u * j))) | (1u << (2u * j)); }
    else { bw += w * Q.w[s - 1u]; bl |= 1u << (4u * j + s - 1u); }
  }
  if (!up) { return; }
  atomicStore(&work[o + 5u], st); atomicStore(&work[o + 6u], bl);
  g_mark = (fl >> HIT_MARK) & 3u;
  let f3 = atomicLoad(&work[o + 3u]) & (0xffffu | RAN | BEYOND);
  if (bw > 0.) { let S = seam_at(o, bid); let q = S.o + S.v * bts; hit_put(x, q, get3(o + 7u), 1., ray_gap(g_pn[g].xyz, q, h.r), HIT_HERE, f3); }
  else { put3(o, vec3f(0.)); atomicStore(&work[o + 3u], f3); }
}
