// Places the world's probes (place.rs), after the solver prelude. The CPU moves each level entry's window with the
// camera (entries.wgsl) and lists the boxes of cells that entered. Here, in order:
//   enter       a cell that entered frees the slot of the cell whose place in the index it takes; it waits if a surface
//               passes within a spacing of its centre, and has no probe otherwise
//   pages       lists the index's pages (PAGE words) in which cells wait
//   rank_slots  counts each level's slots, and
//   rank_cells  its waiting cells, by rank (bin_of)
//   cut_levels  finds the rank at which the level's slots run out
//   evict       frees the slots past it, and lists the free ones
//   part        how far down the order the next PART cells lie, whatever their level, and
//   give        gives them their slots, and snaps their probes: as often in a frame as the GPU keeps up with (place.rs)
//   link_slots  every probe's links to its parents, where a cell entered or a slot changed hands
//   reset_slots a slot that took in a probe starts over
// Which cells have no probe is found as they get their slots, so a run that met some, or left some waiting for a later part, is
// followed by another, which gives slots to cells that wait. Once none is met, the next changes nothing, and it rests until the windows or the view change.
// A cell of the index is a global probe, -1 (no probe there) or WAITS.
struct PlaceU {
  at: vec4u,    // st: the counts by rank, the pages' waiting cells, the slots' cells, the free slots
  at2: vec4u,   // st: the fresh slots, the listed pages; then the pages, the boxes
  n: vec4u,     // cells of the index, the first probe volume in pl_boxes, volumes, slots
  f: vec4f,     // level 0's spacing, the probes' offset, 1 if the windows or the view changed
  work: vec4u,  // schedule.rs: the word that says a slot's links changed (+ slot), a slot's own words: first, how many; st: the word that says what the last run left (MET, LEFT)
  cap: array<vec4u, 16>,     // per level: slots that may be used
  spans: array<vec4u, 32>,   // per spacing (s0 2^i): the start light's first row in pl_boxes, rows, cells along x and y
}
@group(1) @binding(0) var<uniform> pu: PlaceU;
// pages listed, fresh slots; per level LV words; the counts by rank; then as PlaceU says
@group(1) @binding(1) var<storage, read_write> st: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> pl_pn: array<vec4f>;   // g_pn
@group(1) @binding(3) var<storage, read> pl_boxes: array<vec4i>;      // per box: lowest window cell, entry; size, first group. The volumes: lowest and highest corner (f32). The start light (light.rs rows): cell, its 7 bytes
@group(2) @binding(0) var<storage, read_write> pl_args: array<u32>;   // sizes of the dispatches over the listed pages, the fresh slots, and all slots, and the levels
struct Links { idx: array<vec4i, 2>, w: array<vec4f, 2> }             // cascade.wgsl ParentLink
@group(2) @binding(1) var<storage, read_write> pl_par: array<Links>;
@group(2) @binding(2) var<storage, read_write> pl_work: array<u32>;
@group(2) @binding(3) var<storage, read_write> pl_irr: array<vec4u>;
@group(2) @binding(4) var<storage, read_write> pl_rad: array<vec2u>;
const WAITS: i32 = -2;
const PAGE: u32 = 256u;
const BINS: u32 = 256u;
const FAR: vec3f = vec3f(1e9);   // rings.rs FAR: a free slot's position
const MAX_GROUPS: u32 = 65535u;
// a level's words
const LV: u32 = 11u;
const L_CUT: u32 = 0u;     // the first bin that the slots don't hold whole (BINS: they hold all)
const L_BELOW: u32 = 1u;   // cells waiting in the bins before it
const L_OUT: u32 = 2u;     // slots that the cut bin has to give up
const L_GONE: u32 = 3u;    // it gave up
const L_FREE: u32 = 4u;    // free slots listed
const L_TOOK: u32 = 5u;    // taken by the bins before the cut, and by the cut bin
const L_MOVED: u32 = 7u;   // (level 0's) a cell entered, a slot was freed, or the slots were ranked
const L_REACH: u32 = 8u;   // (level 0's) the last bin of this part
const L_CLAIM: u32 = 9u;   // (level 0's) cells that this part took on
const L_PART: u32 = 10u;   // (level 0's) parts so far
const PART: u32 = 4096u;   // place.rs PART
// bits of the word that says what a run leaves to the next: it met cells without a probe; left some for a later part
const MET: u32 = 1u;
const LEFT: u32 = 2u;      // place.rs LEFT
fn lv_at(l: i32, k: u32) -> u32 { return 2u + LV * u32(l) + k; }
fn count_at(l: i32, waits: u32, b: u32) -> u32 { return pu.at.x + (2u * u32(l) + waits) * BINS + b; }

// A cell by its word in the index
struct Cell { e: i32, c: vec3i }
fn cell_of(w: i32) -> Cell {
  var e = 0; while (e + 1 < lvl.num.x && lvx.b[e + 1].w <= w) { e++; }
  let i = w - lvx.b[e].w;
  return Cell(e, index_cell(e, i));
}
// (blocks.wgsl; a frame without a number updates every probe)
fn mark_cell(a: Cell, kind: i32) { let F = u32(frame.lod2.w); if (F != 0u) { mark_block(a.e, cell_block(a.e, a.c), kind, F); } }
fn centre(e: i32, c: vec3i) -> vec3f { return lvx.d[e].xyz + (vec3f(c) + .5) * lvx.c[e].x; }
fn in_lattice(e: i32, c: vec3i) -> bool { return all(c >= lvx.lo[e].xyz) && all(c <= lvx.hi[e].xyz); }
fn level_of(g: i32) -> i32 { var l = 0; while (l + 1 < nls() && lvx.a[l + 1].z <= g) { l++; } return l; }

// A cell's place in the order in which its level's cells have the slots, lower first: the last stack's, which every
// place falls back on; then those in view (within 3 cells of it, for the probes that lookups and merges there read), the
// larger the cell looks; then the others, the nearer to the view.
fn bin_of(e: i32, c: vec3i) -> u32 {
  if (e / nls() == lvx.st.y - 1) { return 0u; }
  let s = lvx.c[e].x; let d = centre(e, c) - frame.eye.xyz; let z = dot(d, frame.fw.xyz);
  let t = vec2f(frame.tan_h * frame.res.x / max(frame.res.y, 1.), frame.tan_h);
  let q = (abs(vec2f(dot(d, frame.rt.xyz), dot(d, frame.up.xyz))) - t * z) / sqrt(1. + t * t);
  let out = max(max(q.x, q.y), -z) - 3. * s;
  if (out <= 0.) { return 1u + min(u32(8. * log2(1. + length(d) / s)), 126u); }
  return 128u + min(u32(8. * log2(1. + out / pu.f.x)), 127u);
}

// The static field's distance, and its normal: from points an eighth of the voxel read here to each side. Wider ones would
// mix the slopes of a corner's two faces; much closer ones read the same value, as textures are filtered in steps of 1/256
// of a voxel, and a coarse level's cells would find no slope, so no probe.
fn pl_d(p: vec3f) -> f32 { var h: f32; return near_static_d(p, &h); }
fn pl_normal(p: vec3f) -> vec3f {
  var h: f32; _ = near_static_d(p, &h); let e = max(h / 8., .002); var g = vec3f(0.);
  for (var i = 0; i < 3; i++) { let ax = vec3f(vec3i(i) == vec3i(0, 1, 2)); g += ax * (pl_d(p + e * ax) - pl_d(p - e * ax)); }
  return grad_dir(g);
}
struct Snap { p: vec3f, n: vec3f, ok: bool }
// The surface point nearest c, at most s away. ok: there is one. The way down the distance leads there, except where it ends
// where the distance has no slope: in the middle of a slab, or between the bars of a railing finer than the field's voxels,
// which it holds as a dip that reaches no surface. Then it is the nearest along the axes from c.
struct Near { q: vec3f, n: vec3f, ok: bool }
fn near_surface(c: vec3f, s: f32, tol: f32) -> Near {
  var q = c;
  for (var i = 0; i < 8; i++) {
    let d = pl_d(q); if (abs(d) < tol) { break; }
    q -= d * pl_normal(q);
  }
  let n = pl_normal(q); let far = 1.001 * s;
  if (dot(n, n) > .5 && distance(c, q) <= far) { return Near(q, n, true); }
  let side = sign(pl_d(c)); var best = far; var to = vec3f(0.);
  for (var k = 0; k < 6; k++) {
    let ax = vec3f(vec3i(k >> 1u) == vec3i(0, 1, 2)) * select(1., -1., (k & 1) == 1); var t = 0.;
    for (var i = 0; i < 64; i++) {
      let d = side * pl_d(c + ax * t);
      if (d < tol) { if (t < best) { best = t; to = ax; } break; }
      t += d; if (t >= best) { break; }
    }
  }
  if (best >= far) { return Near(c, n, false); }
  let a = c + to * best; let na = pl_normal(a); return Near(a, na, dot(na, na) > .5);
}
// The point c moved to its nearest surface, at most s away, and out along that surface's normal to where the field's
// free space begins (at most s0 on) and the offset further, or half the free space there where that is less.
fn snap(c: vec3f, s: f32) -> Snap {
  let s0 = pu.f.x; let off = pu.f.y; let tol = off / 40.;   // tol: a distance that counts as none
  let at = near_surface(c, s, tol); let q = at.q; let n = at.n;
  var r = Snap(q, n, false); if (!at.ok) { return r; }
  // t0: where free space begins; t: along it from there
  var t0 = 0.; var t = 0.; var open = false;
  for (var i = 0; i < 128; i++) {
    let d = pl_d(q + n * (t0 + t));
    if (!open) {
      if (d > tol) { open = true; t = d; continue; }   // (free that far, and no nearer to this surface beyond)
      t0 += max(-d, s0 / 64.); if (t0 > s0) { return r; }
      continue;
    }
    if (d < tol) { break; }
    t += max(d, off / 32.); if (t >= 2. * off) { break; }
  }
  if (!open) { return r; }
  r.p = q + n * (t0 + min(off, .5 * t)); r.ok = pu.n.z == 0u;
  for (var i = 0u; i < pu.n.z; i++) {
    let lo = bitcast<vec3f>(pl_boxes[pu.n.y + 2u * i].xyz); let hi = bitcast<vec3f>(pl_boxes[pu.n.y + 2u * i + 1u].xyz);
    if (all(r.p >= lo) && all(r.p <= hi)) { r.ok = true; }
  }
  return r;
}
// The probe of a cell. One whose centre is in free space takes its nearest surface's. One whose centre is in a solid
// takes it only where the free cell across the surface has none that faces the same way: beside a concave corner that
// cell is nearer the other surface.
fn probe_of(e: i32, c: vec3i) -> Snap {
  let s = lvx.c[e].x; var r = Snap(vec3f(0.), vec3f(0.), false); var at = c;
  for (var k = 0; k < 2; k++) {
    let m = centre(e, at); let d0 = pl_d(m);
    if (k == 1 && (d0 <= 0. || d0 > s)) { break; }
    let q = snap(m, s);
    if (k == 1) { if (q.ok && dot(q.n, r.n) > .5) { r.ok = false; } break; }
    r = q; if (!r.ok || d0 > 0.) { break; }
    let a = abs(r.n); var ax = vec3f(0., 0., 1.);
    if (a.x >= a.y && a.x >= a.z) { ax = vec3f(1., 0., 0.); } else if (a.y >= a.z) { ax = vec3f(0., 1., 0.); }
    at = c + vec3i(ax * sign(r.n));
    if (dot(centre(e, at) - r.p, r.n) <= 0. || pl_d(r.p) <= 0.) { r.ok = false; break; }
    if (!in_lattice(e, at)) { break; }
  }
  return r;
}

fn free_slot(g: i32) { atomicStore(&st[lv_at(0, L_MOVED)], 1u); atomicStore(&st[pu.at.z + u32(g)], 0u); pl_pn[g] = vec4f(FAR, f32(level_of(g))); }

@compute @workgroup_size(4, 4, 4)
fn enter(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = i32(wid.x + wid.y * nw.x); if (pu.at2.w == 0u) { return; }
  var a = 0u; var b = pu.at2.w;   // the last box that starts at i or before
  while (b - a > 1u) { let m = (a + b) / 2u; if (pl_boxes[2u * m + 1u].w <= i) { a = m; } else { b = m; } }
  let A = pl_boxes[2u * a]; let N = pl_boxes[2u * a + 1u]; let ng = (N.xyz + 3) / 4; let k = i - N.w;
  if (k >= ng.x * ng.y * ng.z) { return; }
  let q = vec3i(k % ng.x, (k / ng.x) % ng.y, k / (ng.x * ng.y)) * 4 + vec3i(lid);
  if (any(q >= N.xyz)) { return; }
  let e = A.w; let c = A.xyz + q; let w = cell_off(e, c); let page = pu.at.y + u32(w) / PAGE;
  let old = g_index(w); atomicStore(&st[lv_at(0, L_MOVED)], 1u);
  if (old >= 0) { free_slot(old); } else if (old == WAITS) { atomicSub(&st[page], 1u); }
  var now = -1;
  if (in_lattice(e, c)) { let s = lvx.c[e].x; let d = pl_d(centre(e, c)); if (d > -s && d <= s) { now = WAITS; } }
  if (now == WAITS) { atomicAdd(&st[page], 1u); }
  g_need[lvl.num.w + w] = bitcast<u32>(now);
}

@compute @workgroup_size(64)
fn pages(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < pu.at2.z && atomicLoad(&st[pu.at.y + gid.x]) > 0u) { atomicStore(&st[pu.at2.y + atomicAdd(&st[0], 1u)], gid.x); }
}
fn put_args(at: u32, n: u32) { pl_args[at] = min(n, MAX_GROUPS); pl_args[at + 1u] = (n + MAX_GROUPS - 1u) / MAX_GROUPS; pl_args[at + 2u] = 1u; }
// (the slots are ranked, and given up, only for cells that wait; the links follow each ranking: it settles which cells are to come)
@compute @workgroup_size(1) fn page_args() {
  let met = atomicExchange(&st[pu.work.w], 0u) > 0u; let n = select(0u, atomicLoad(&st[0]), met || pu.f.z > 0.);
  if (n > 0u) { atomicStore(&st[lv_at(0, L_MOVED)], 1u); }
  put_args(0u, n); put_args(8u, select(0u, (pu.n.w + 63u) / 64u, n > 0u)); put_args(12u, select(0u, u32(nls()), n > 0u));
}
@compute @workgroup_size(1) fn fresh_args() {
  let n = atomicLoad(&st[1]); put_args(4u, (n + 63u) / 64u);
  put_args(8u, select(0u, (pu.n.w + 63u) / 64u, n > 0u || atomicLoad(&st[lv_at(0, L_MOVED)]) > 0u));
}

// the word in the index of this thread's cell in a listed page, if it waits; else -1
fn waiting(wid: vec3u, nw: vec3u, li: u32) -> i32 {
  let i = wid.x + wid.y * nw.x; if (i >= atomicLoad(&st[0])) { return -1; }
  let w = atomicLoad(&st[pu.at2.y + i]) * PAGE + li;
  if (w >= pu.n.x || g_index(i32(w)) != WAITS) { return -1; }
  return i32(w);
}

@compute @workgroup_size(64)
fn rank_slots(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = gid.x + gid.y * nw.x * 64u; if (g >= pu.n.w) { return; }
  let own = atomicLoad(&st[pu.at.z + g]); if (own == 0u) { return; }
  let l = level_of(i32(g)); let a = cell_of(i32(own) - 1);
  // (one past the cap waits for another slot)
  let past = g - u32(lvx.a[l].z) >= pu.cap[l].x;
  atomicAdd(&st[count_at(l, u32(past), bin_of(a.e, a.c))], 1u);
}

@compute @workgroup_size(256)
fn rank_cells(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let w = waiting(wid, nw, li); if (w < 0) { return; }
  let a = cell_of(w); atomicAdd(&st[count_at(a.e % nls(), 1u, bin_of(a.e, a.c))], 1u);
}

@compute @workgroup_size(1)
fn cut_levels(@builtin(workgroup_id) wid: vec3u) {
  let l = i32(wid.x); let cap = pu.cap[l].x; var all_ = 0u; var held = 0u; var wait = 0u; var b = 0u;
  for (; b < BINS; b++) {
    let h = atomicLoad(&st[count_at(l, 0u, b)]); let w = atomicLoad(&st[count_at(l, 1u, b)]);
    if (all_ + h + w > cap) { held += h; break; }
    all_ += h + w; held += h; wait += w;
  }
  atomicStore(&st[lv_at(l, L_CUT)], b); atomicStore(&st[lv_at(l, L_BELOW)], wait);
  atomicStore(&st[lv_at(l, L_OUT)], select(0u, wait + held - cap, b < BINS && wait + held > cap));
}

@compute @workgroup_size(64)
fn evict(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = gid.x + gid.y * nw.x * 64u; if (g >= pu.n.w) { return; }
  let l = level_of(i32(g)); let base = u32(lvx.a[l].z); let past = g - base >= pu.cap[l].x;
  let own = atomicLoad(&st[pu.at.z + g]);
  if (own != 0u) {
    let a = cell_of(i32(own) - 1); let b = bin_of(a.e, a.c); let cut = atomicLoad(&st[lv_at(l, L_CUT)]);
    var out = past || b > cut;
    if (!out && b == cut && atomicLoad(&st[lv_at(l, L_OUT)]) > 0u) { out = atomicAdd(&st[lv_at(l, L_GONE)], 1u) < atomicLoad(&st[lv_at(l, L_OUT)]); }
    if (!out) { return; }
    g_need[u32(lvl.num.w) + own - 1u] = bitcast<u32>(WAITS); atomicAdd(&st[pu.at.y + (own - 1u) / PAGE], 1u); free_slot(i32(g));
  }
  if (!past) { atomicStore(&st[pu.at.w + base + atomicAdd(&st[lv_at(l, L_FREE)], 1u)], g); }
}

// The cells before the cut, and as many of the cut's as there are slots for: each gets a slot, or is found to have no probe
@compute @workgroup_size(1)
fn part() {
  let done = PART * atomicAdd(&st[lv_at(0, L_PART)], 1u); var sum = 0u; var b = 0u;
  for (; b < BINS; b++) {
    for (var l = 0; l < nls(); l++) {
      let cut = atomicLoad(&st[lv_at(l, L_CUT)]); if (b > cut) { continue; }
      var w = atomicLoad(&st[count_at(l, 1u, b)]);
      if (b == cut) { let free = atomicLoad(&st[lv_at(l, L_FREE)]); w = min(w, free - min(free, atomicLoad(&st[lv_at(l, L_BELOW)]))); }
      sum += w;
    }
    if (sum >= done + PART) { break; }
  }
  atomicStore(&st[lv_at(0, L_REACH)], b); atomicStore(&st[lv_at(0, L_CLAIM)], 0u);
  put_args(0u, select(0u, atomicLoad(&st[0]), sum > done));
}

@compute @workgroup_size(256)
fn give(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let w = waiting(wid, nw, li); if (w < 0) { return; }
  let a = cell_of(w); let l = a.e % nls(); let b = bin_of(a.e, a.c); let cut = atomicLoad(&st[lv_at(l, L_CUT)]);
  if (b > cut) { return; }
  // (no slot left: not worth finding its probe)
  let free = atomicLoad(&st[lv_at(l, L_FREE)]);
  if (b == cut && atomicLoad(&st[lv_at(l, L_BELOW)]) + atomicLoad(&st[lv_at(l, L_TOOK + 1u)]) >= free) { return; }
  if (b > atomicLoad(&st[lv_at(0, L_REACH)]) || atomicAdd(&st[lv_at(0, L_CLAIM)], 1u) >= PART) { atomicOr(&st[pu.work.w], LEFT); return; }
  let page = pu.at.y + u32(w) / PAGE; let q = probe_of(a.e, a.c);
  if (!q.ok) { g_need[lvl.num.w + w] = bitcast<u32>(-1); atomicSub(&st[page], 1u); atomicOr(&st[pu.work.w], MET); return; }
  var t = 0u;
  if (b < cut) { t = atomicAdd(&st[lv_at(l, L_TOOK)], 1u); } else { t = atomicLoad(&st[lv_at(l, L_BELOW)]) + atomicAdd(&st[lv_at(l, L_TOOK + 1u)], 1u); }
  if (t >= free) { return; }
  let g = atomicLoad(&st[pu.at.w + u32(lvx.a[l].z) + t]);
  pl_pn[g] = vec4f(q.p, f32(a.e)); pl_pn[pu.n.w + g] = vec4f(q.n, f32(w - lvx.b[a.e].w));
  mark_cell(a, M_PLACED);
  atomicStore(&st[pu.at.z + g], u32(w) + 1u); g_need[lvl.num.w + w] = g; atomicSub(&st[page], 1u);
  atomicStore(&st[pu.at2.x + atomicAdd(&st[1], 1u)], g);
}

// The entry whose probes entry e's merge into (rings.rs parent_entry); -1: none
fn parent_entry(e: i32) -> i32 { let p = select(e + nls(), e + 1, e % nls() + 1 < nls()); return select(-1, p, p < lvl.num.x); }

// Whether the waiting cell c of entry e is to come: its level has a slot left for it (cut_levels). One that the slots don't reach is no
// parent, as a cell without a probe.
fn to_come(e: i32, c: vec3i) -> bool {
  let l = e % nls(); let b = bin_of(e, c); let cut = atomicLoad(&st[lv_at(l, L_CUT)]);
  return b < cut || (b == cut && atomicLoad(&st[lv_at(l, L_BELOW)]) + atomicLoad(&st[lv_at(l, L_TOOK + 1u)]) < atomicLoad(&st[lv_at(l, L_FREE)]));
}

// A probe's parents: the 8 cells of the parent entry about it, slots from their level's first, with their trilinear
// weights, among those there and those to come: a sum below 1 is what is missing. WAITS for one still to come; all -1 where there are none, nor any to come.
@compute @workgroup_size(64)
fn link_slots(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = gid.x + gid.y * nw.x * 64u; if (g >= pu.n.w) { return; }
  let own = atomicLoad(&st[pu.at.z + g]);
  var idx: array<i32, 8>; var ws: array<f32, 8>; var sum = 0.; var any_ = false;
  for (var j = 0u; j < 8u; j++) { idx[j] = -1; }
  var up = -1; if (own != 0u) { up = parent_entry(i32(pl_pn[g].w)); }
  if (up >= 0) {
    let q = (pl_pn[g].xyz - lvx.d[up].xyz) / lvx.c[up].x - .5; let c0 = vec3i(floor(q)); let f = q - floor(q);
    for (var j = 0u; j < 8u; j++) {
      let o = vec3u(j & 1u, (j >> 1u) & 1u, j >> 2u); let c = c0 + vec3i(o); let t = select(1. - f, f, o == vec3u(1u));
      if (any(c < vec3i(0)) || any(c >= lvx.b[up].xyz)) { continue; }
      var k = g_index(cell_off(up, c)); let w = t.x * t.y * t.z;
      if (k == WAITS && !to_come(up, c)) { k = -1; }
      if (k != -1 && w > 0.) { any_ = true; sum += w; }
      if (k >= 0) { idx[j] = k - lvx.a[up].z; ws[j] = w; } else { idx[j] = k; }
    }
  }
  if (!any_) { for (var j = 0u; j < 8u; j++) { idx[j] = -1; ws[j] = 0.; } }
  var K: Links;
  K.idx[0] = vec4i(idx[0], idx[1], idx[2], idx[3]); K.idx[1] = vec4i(idx[4], idx[5], idx[6], idx[7]);
  let sc = select(0., 1. / sum, sum > 0.);
  K.w[0] = vec4f(ws[0], ws[1], ws[2], ws[3]) * sc; K.w[1] = vec4f(ws[4], ws[5], ws[6], ws[7]) * sc;
  // (the weights follow from the probe's place and which parents are there)
  let same = all(pl_par[g].idx[0] == K.idx[0]) && all(pl_par[g].idx[1] == K.idx[1]);
  if (own != 0u && !same) { pl_work[pu.work.x + g] = 1u; mark_cell(cell_of(i32(own) - 1), M_LINKS); }
  pl_par[g] = K;
}

// The start light of cell c of entry e: its row in pl_boxes, or -1
fn light_row(e: i32, c: vec3i) -> i32 {
  let S = pu.spans[e / nls() + e % nls()]; let a = vec3u(c - lvx.lo[e].xyz);
  if (S.y == 0u || a.x >= S.z || a.y >= S.w) { return -1; }
  let key = a.x + S.z * (a.y + S.w * a.z);
  var lo = S.x; var hi = S.x + S.y;
  while (lo < hi) { let m = (lo + hi) / 2u; if (bitcast<u32>(pl_boxes[m].x) < key) { lo = m + 1u; } else { hi = m; } }
  if (lo >= S.x + S.y || bitcast<u32>(pl_boxes[lo].x) != key) { return -1; }
  return i32(lo);
}

// A slot with a new probe: nothing has read it, its shadow factors, seam codes (cascade.wgsl) and schedule are the old
// probe's. It waits for its first update, which traces all of it (g_need word 3); until then it has the light that is
// stored for its cell (light.rs), or is no probe to any lookup (common.wgsl MARK_DARK).
@compute @workgroup_size(64)
fn reset_slots(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gid.x + gid.y * nw.x * 64u; if (i >= atomicLoad(&st[1])) { return; }
  let g = i32(atomicLoad(&st[pu.at2.x + i])); let a = cell_of(i32(atomicLoad(&st[pu.at.z + u32(g)])) - 1);
  for (var j = 0; j < 3; j++) { g_need[4 * g + j] = 0u; }
  g_need[4 * g + 3] = 1u;
  for (var j = 0; j < VIS_WORDS; j++) { g_need[vis_at(g, j)] = 0u; }
  for (var j = 0u; j < pu.work.z; j++) { pl_work[pu.work.y + u32(g) * pu.work.z + j] = 0u; }
  pl_work[pu.work.x + u32(g)] = 0u;
  let A = lvx.a[a.e]; let r2 = A.x * A.x; let t0 = A.y + (g - A.z) * r2;
  let row = light_row(a.e, a.c); var sum = vec3f(0.); var d = vec3f(0.); var buried = false;
  if (row >= 0) {
    let L = bitcast<vec4u>(pl_boxes[row]); buried = (L.z >> 24u) != 0u;
    if (!buried) {
      sum = vec3f(vec3u(L.y, L.y >> 9u, L.y >> 18u) & vec3u(511u)) * exp2(f32(L.y >> 27u) - 24.);
      let z = bitcast<vec3i>(vec3u(L.z << 24u, L.z << 16u, L.z << 8u)); d = vec3f(z >> vec3u(24u)) / 127.;
    }
  }
  // the radiance whose cosine irradiance is E below (none without start light), no seam codes: nothing of the slot's former probe
  for (var t = 0; t < r2; t++) {
    let w = oct_texel((vec2f(vec2i(t % A.x, t / A.x)) + .5) / f32(A.x) * 2. - 1.).xyz;
    pl_rad[t0 + t] = rad_pack(vec4f(sum * max(1. + 1.5 * dot(d, w), 0.) / (4. * PI), 0.));
  }
  for (var j = 0; j < 5; j++) { pl_irr[5 * g + j] = vec4u(0u); }
  if (row < 0) { pl_irr[5 * g].w = MARK_DARK; return; }
  if (buried) { pl_irr[5 * g].w = MARK_BURIED; return; }
  let E = max(.25 * sum * (1. + dot(d, pl_pn[pu.n.w + u32(g)].xyz)), vec3f(0.));
  pl_irr[5 * g] = pd_pack(E, E, 0u); pl_irr[5 * g + 1] = pd_pack(sum, sum, 0u);
  for (var j = 0; j < 3; j++) { let m = sum * d[j]; pl_irr[5 * g + 2 + j] = pd_pack(m, m, pack2x16float(vec2f(E[j]))); }
}
