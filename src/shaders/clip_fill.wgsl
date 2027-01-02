// Fills the clipmap's static bricks (clip_fill.rs), after fields.wgsl; what the corners' records need (clip_sharp.wgsl)
// follows it. The CPU moves the levels' windows with the camera and lists the boxes of bricks that entered. Here, in order:
//   mark        where a move brings in more than goes in a frame: the bricks that entered are CF_UNKNOWN until `enter`
//   enter       a brick that entered frees the slot of the brick whose page it takes. Its page holds the static
//               instances' distance at its centre where no point of it comes within the band of a surface, else it waits
//               for a slot; its dense samples go to a buffer, from which the CPU's copies put them in their texture
//   pages       lists the groups of pages (PAGE) with bricks that wait
//   rank_slots  counts the slots, and
//   rank_bricks the waiting bricks, by rank (bin_of)
//   cut_ranks   finds the rank at which the slots run out
//   evict       frees the slots past the first, and lists the free ones
//   give        gives them to the waiting bricks, the lowest ranks first, a job each
//   composite   a job: the brick's 9³ voxels (it and its neighbours' first layer) into its slot, and its corners' record
// A page word is a slot (with CF_LIGHT where it may hold a direct light's id), CF_NO_SLOT | the centre's distance (f16),
// or CF_UNFILLED: the brick waits, and every reader takes the next coarser level there (sdf_clip.wgsl). CF_UNKNOWN is in the
// buffer only, where a brick that entered is not measured yet: the readers' table has CF_UNFILLED, its dense samples are 0.
@group(0) @binding(7) var sdf_samp: sampler;
struct FillU {
  lv: array<vec4f, 8>,  // per level: voxel h, cap
  o: array<vec4i, 8>,   // its window's origin (world bricks)
  eye: vec4f,           // w: 1 if the cap changed
  n: vec4u,             // levels, slots, slots that may be used, boxes
  at: vec4u,            // st: the groups' waiting bricks, the slots' pages, the free slots, the listed groups
  at2: vec4u,           // groups, -, the tree's items' first vec4f, the boxes'
}
struct Job { a: vec4i, b: vec4i }   // a: world brick, level; b: slot
@group(1) @binding(0) var<uniform> cu: FillU;
// words W_*; the counts by rank: the slots', the waiting bricks'; then as FillU.at says
@group(1) @binding(1) var<storage, read_write> st: array<atomic<u32>>;
// the static instances' tree, each node before its children: three vec4f: lowest corner, the node past its subtree;
// highest corner, a leaf's first item * 8 + items (0: an inner node); its instances' largest edge, 1 if one may be a
// direct light. Then the items: lowest corner, instance; highest corner, its edge; an edge: two voxels of an
// instance's field, by which its reads can lie below the way to its box. Then the boxes of bricks that entered (i32):
// lowest brick from the window's corner, level; size, first group
@group(1) @binding(2) var<storage, read> tree: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> pg: array<u32>;     // the page words, level after level
@group(1) @binding(7) var<storage, read_write> jobs: array<Job>;
@group(1) @binding(8) var<storage, read_write> dense: array<u32>;  // the dense samples as their texture has them, two to a word
@group(1) @binding(9) var page_out: texture_storage_3d<r32uint, write>;
@group(1) @binding(10) var pool_out: texture_storage_3d<rgba8unorm, write>;
@group(2) @binding(0) var<storage, read_write> args: array<u32>;   // sizes of the dispatches over the listed groups, the jobs, and all slots
const CF_NO_SLOT: u32 = 0x80000000u;
const CF_LIGHT: u32 = 0x40000000u;
const CF_UNFILLED: u32 = 0x80007fffu;
const CF_UNKNOWN: u32 = 0x8000ffffu;
const NB: i32 = 64;           // clipmap.rs NB
const DENSE: i32 = 128;       // clipmap.rs DENSE
const POOL_XY: u32 = 64u;     // clipmap.rs POOL_XY
const BAND: f32 = 2.;         // a brick is stored where a point of it may come within this many voxels of a surface
const DENSE_REACH: f32 = 4.3302;   // from a brick's centre to its corner's sample, and from a sample to the farthest voxel nearest it
const SLOPE: f32 = 1.05;      // the distances' slope at most, with what the fields' reads add
const FAR: f32 = 7.;          // a ball this many of its radii from every surface holds bounds from its centre only
const PAGE: u32 = 256u;
const BINS: u32 = 256u;
const MAX_GROUPS: u32 = 65535u;
const W_PAGES: u32 = 0u;      // groups listed
const W_JOBS: u32 = 1u;
const W_CUT: u32 = 2u;        // the first bin that the slots don't hold whole (BINS: they hold all)
const W_OUT: u32 = 3u;        // slots it has to give up
const W_GONE: u32 = 4u;       // it gave up
const W_BELOW: u32 = 6u;      // bricks waiting in the bins before it
const W_FREE: u32 = 7u;       // free slots listed
const W_NEXT: u32 = 5u;       // the next job to composite
const W_TOOK: u32 = 8u;       // taken by the bins before the last, and by the last
const W_COUNTS: u32 = 16u;

fn level_h(li: i32) -> f32 { return cu.lv[li].x; }
fn page_of(li: i32, b: vec3i) -> u32 { let s = b & vec3i(NB - 1); return u32(s.x + NB * (s.y + NB * (s.z + NB * li))); }
struct Brick { b: vec3i, li: i32 }
fn brick_of(e: u32) -> Brick {
  let i = i32(e); let li = i / (NB * NB * NB); let o = cu.o[li].xyz;
  return Brick(o + ((vec3i(i, i / NB, i / (NB * NB)) - o) & vec3i(NB - 1)), li);
}
fn centre(b: vec3i, h: f32) -> vec3f { return (vec3f(b * 8) + 4.5) * h; }
fn dense_at(b: vec3i, j: vec3i, h: f32) -> vec3f { return (vec3f(b * 8 + j * 4) + 2.) * h; }
fn set_page(e: u32, w: u32) {
  let i = i32(e); pg[e] = w;
  textureStore(page_out, vec3i(i & (NB - 1), (i / NB) & (NB - 1), i / (NB * NB)), vec4u(w, 0u, 0u, 0u));
}
// d as f16 bits, its size rounded down
fn f16_bound(d: f32) -> u32 {
  let v = clamp(d, -6e4, 6e4); let w = pack2x16float(vec2f(v, 0.)) & 0xffffu;
  return select(w, w - 1u, abs(unpack2x16float(w).x) > abs(v));
}

// The slots' order, lower first: the coarsest level's bricks, which every place falls back on; then by the distance
// from the eye in voxels of the brick's level (clipmap.rs rank), two to a bin
fn bin_of(a: Brick) -> u32 {
  if (a.li == i32(cu.n.x) - 1) { return 0u; }
  let h = level_h(a.li); let far = max(length(centre(a.b, h) - cu.eye.xyz) / h - 4.5 * 1.7320508, 0.);
  return 1u + min(u32(.5 * far), BINS - 2u);
}

fn box_d(p: vec3f, lo: vec3f, hi: vec3f) -> f32 { return length(p - clamp(p, lo, hi)); }
// The static instances' least distance at p, at most `cap`, read from level li, voxel h, beyond the band no more than the
// reads say for sure: a ray steps by it. up: the least read itself, which the distance doesn't exceed. mc: the nearest's material (field_mat), x = -2 where none is within the cap
fn nearest(p: vec3f, li: i32, h: f32, cap: f32, up: ptr<function, f32>, mc: ptr<function, vec4i>) -> f32 {
  var best = cap; *up = cap; *mc = vec4i(-2);
  var todo: array<i32, 32>; var way: array<f32, 32>; var n = 0; let k = exp2(f32(li));
  var i = 0; if (bitcast<i32>(tree[0].w) == 0) { return best; }
  loop {
    let N = bitcast<u32>(tree[3 * i + 1].w);
    var next = -1;
    if (N != 0u) {
      for (var j = N >> 3u; j < (N >> 3u) + (N & 7u); j++) {
        let A = tree[cu.at2.z + 2u * j]; let B = tree[cu.at2.z + 2u * j + 1u];
        if (box_d(p, A.xyz, B.xyz) >= max(best, B.w * k)) { continue; }
        var q: vec3f; var mover: bool; let f = inst_local(bitcast<i32>(A.w), p, &q, &mover);
        var m: vec4i; var sure: f32; var d = field_ds(f, q, li, &m, &sure);
        *up = min(*up, d);
        if (d > BAND * h) { d = max(sure, BAND * h); }
        if (d < best) { best = d; *mc = m; }
      }
    } else {
      // (the nearer child first)
      let a = i + 1; let b = bitcast<i32>(tree[3 * a].w);
      let da = box_d(p, tree[3 * a].xyz, tree[3 * a + 1].xyz); let db = box_d(p, tree[3 * b].xyz, tree[3 * b + 1].xyz);
      let wa = da - tree[3 * a + 2].x * k; let wb = db - tree[3 * b + 2].x * k;
      let na = da < best || wa < 0.; let nb = db < best || wb < 0.; let first = da <= db;
      if (na && nb) {
        next = select(b, a, first); todo[n] = select(a, b, first); way[n] = select(select(da, -1., wa < 0.), select(db, -1., wb < 0.), first); n++;
      } else if (na) { next = a; } else if (nb) { next = b; }
    }
    while (next < 0 && n > 0) { n--; if (way[n] < best) { next = todo[n]; } }
    if (next < 0) { break; }
    i = next;
  }
  return best;
}

fn free_slot(s: u32) { atomicStore(&st[cu.at.y + s], 0u); }
fn box_row(i: u32) -> vec4i { return bitcast<vec4i>(tree[cu.at2.w + i]); }
// the group of bricks i of those that entered
struct Group { here: bool, li: i32, g: vec3i, n: vec3i, b0: vec3i }   // whether there is one; in its box, whose size is n; its first brick
fn group_at(i: i32) -> Group {
  var lo = 0u; var hi = cu.n.w;   // the last box that starts at i or before
  while (hi - lo > 1u) { let m = (lo + hi) / 2u; if (box_row(2u * m + 1u).w <= i) { lo = m; } else { hi = m; } }
  let A = box_row(2u * lo); let N = box_row(2u * lo + 1u); let ng = (N.xyz + 3) / 4; let k = i - N.w;
  let g = vec3i(k % ng.x, (k / ng.x) % ng.y, k / (ng.x * ng.y)) * 4;
  return Group(cu.n.w > 0u && k < ng.x * ng.y * ng.z, A.w, g, N.xyz, cu.o[A.w].xyz + A.xyz + g);
}
// page e's brick is no longer the one it held
fn leave(e: u32) {
  let old = pg[e];
  if (old == CF_UNFILLED) { atomicSub(&st[cu.at.x + e / PAGE], 1u); } else if (old < CF_NO_SLOT) { free_slot(old & ~CF_LIGHT); }
}
fn dense_word(b: vec3i, li: i32, j: i32) -> i32 {
  let s = (b * 2 + vec3i(0, j & 1, j >> 1u)) & vec3i(DENSE - 1); return (s.x + DENSE * (s.y + DENSE * (s.z + DENSE * li))) / 2;
}
@compute @workgroup_size(4, 4, 4)
fn mark(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let G = group_at(i32(wid.x + wid.y * nw.x)); if (!G.here || any(G.g + vec3i(lid) >= G.n)) { return; }
  let b = G.b0 + vec3i(lid); let e = page_of(G.li, b);
  leave(e); set_page(e, CF_UNFILLED); pg[e] = CF_UNKNOWN;
  for (var j = 0; j < 4; j++) { dense[dense_word(b, G.li, j)] = 0u; }
}

var<workgroup> w_far: f32;
var<workgroup> w_up: f32;
@compute @workgroup_size(4, 4, 4)
fn enter(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) ix: u32) {
  let G = group_at(i32(wid.x + wid.y * nw.x)); let li = G.li; let h = level_h(li); let here = G.here; let b0 = G.b0;
  // the group's bricks at once, where nothing is near
  let p0 = dense_at(b0, vec3i(0), h); let p1 = dense_at(b0 + 3, vec3i(1), h); let c = .5 * (p0 + p1); let r = .5 * length(p1 - p0);
  var mc: vec4i; var up: f32;
  if (ix == 0u && here) { w_far = nearest(c, li, h, 1e9, &up, &mc); w_up = up; }
  workgroupBarrier();
  if (!here || any(G.g + vec3i(lid) >= G.n)) { return; }
  let b = b0 + vec3i(lid); let m = centre(b, h); let e = page_of(li, b);
  leave(e);
  // bounds from the distance `d` at `at`, if it is far enough; else the samples
  var d = w_far; var at = c; var far = d >= FAR * SLOPE * r;
  // (what is known at one point caps the search at the next: the tree drops all that lies farther)
  if (!far) { d = nearest(m, li, h, w_up + SLOPE * length(m - c), &up, &mc); at = m; far = d >= FAR * SLOPE * DENSE_REACH * h; }
  let dc = d - SLOPE * length(m - at);
  let um = up; var ds: array<f32, 8>; var band = !far; var clear = true;
  for (var j = 0; j < 8; j++) {
    let s = dense_at(b, vec3i(j & 1, (j >> 1u) & 1, j >> 2u), h);
    if (far) { ds[j] = d - SLOPE * length(s - at); } else { ds[j] = nearest(s, li, h, um + SLOPE * length(s - m), &up, &mc); }
    clear = clear && abs(ds[j]) >= (DENSE_REACH + BAND) * h;
  }
  band = band && !clear;
  for (var j = 0; j < 4; j++) {
    dense[dense_word(b, li, j)] = f16_bound(ds[2 * j]) | (f16_bound(ds[2 * j + 1]) << 16u);
  }
  if (band) { set_page(e, CF_UNFILLED); atomicAdd(&st[cu.at.x + e / PAGE], 1u); } else { set_page(e, CF_NO_SLOT | f16_bound(dc)); }
}

@compute @workgroup_size(64)
fn pages(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < cu.at2.x && atomicLoad(&st[cu.at.x + gid.x]) > 0u) { atomicStore(&st[cu.at.w + atomicAdd(&st[W_PAGES], 1u)], gid.x); }
}
fn put_args(at: u32, n: u32) { args[at] = min(n, MAX_GROUPS); args[at + 1u] = (n + MAX_GROUPS - 1u) / MAX_GROUPS; args[at + 2u] = 1u; }
// (the slots are ranked, and given up, only for bricks that wait, or for a new cap)
@compute @workgroup_size(1) fn page_args() { let n = atomicLoad(&st[W_PAGES]); put_args(0u, n); put_args(8u, select(0u, (cu.n.y + 63u) / 64u, n > 0u || cu.eye.w > 0.)); }
@compute @workgroup_size(1) fn job_args() { put_args(4u, atomicLoad(&st[W_JOBS])); }

// this thread's page in a listed group, if its brick waits; else -1
fn waiting(wid: vec3u, nw: vec3u, li: u32) -> i32 {
  let i = wid.x + wid.y * nw.x; if (i >= atomicLoad(&st[W_PAGES])) { return -1; }
  let e = atomicLoad(&st[cu.at.w + i]) * PAGE + li;
  return select(-1, i32(e), pg[e] == CF_UNFILLED);
}

@compute @workgroup_size(64)
fn rank_slots(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let s = gid.x + gid.y * nw.x * 64u; if (s >= cu.n.y) { return; }
  let own = atomicLoad(&st[cu.at.y + s]); if (own == 0u) { return; }
  // (one past the cap gives its slot up, and doesn't count)
  if (s < cu.n.z) { atomicAdd(&st[W_COUNTS + bin_of(brick_of(own - 1u))], 1u); }
}

@compute @workgroup_size(256)
fn rank_bricks(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let e = waiting(wid, nw, li); if (e < 0) { return; }
  atomicAdd(&st[W_COUNTS + BINS + bin_of(brick_of(u32(e)))], 1u);
}

@compute @workgroup_size(1)
fn cut_ranks() {
  var sum = 0u; var held = 0u; var wait = 0u; var b = 0u;
  for (; b < BINS; b++) {
    let h = atomicLoad(&st[W_COUNTS + b]); let w = atomicLoad(&st[W_COUNTS + BINS + b]);
    if (sum + h + w > cu.n.z) { held = h; break; }
    sum += h + w; wait += w;
  }
  atomicStore(&st[W_CUT], b); atomicStore(&st[W_BELOW], wait);
  atomicStore(&st[W_OUT], select(0u, sum + held - cu.n.z, b < BINS && sum + held > cu.n.z));
}

@compute @workgroup_size(64)
fn evict(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let s = gid.x + gid.y * nw.x * 64u; if (s >= cu.n.y) { return; }
  let past = s >= cu.n.z; let own = atomicLoad(&st[cu.at.y + s]);
  if (own != 0u) {
    let b = bin_of(brick_of(own - 1u)); let c = atomicLoad(&st[W_CUT]); var out = past || b > c;
    if (!out && b == c && atomicLoad(&st[W_OUT]) > 0u) { out = atomicAdd(&st[W_GONE], 1u) < atomicLoad(&st[W_OUT]); }
    if (!out) { return; }
    set_page(own - 1u, CF_UNFILLED); atomicAdd(&st[cu.at.x + (own - 1u) / PAGE], 1u); free_slot(s);
  }
  if (!past) { atomicStore(&st[cu.at.z + atomicAdd(&st[W_FREE], 1u)], s); }
}

// whether an instance that may be a direct light comes within the cap of a brick, whose slot then may hold its id
fn light_near(lo: vec3f, hi: vec3f) -> bool {
  var i = 0; let end = bitcast<i32>(tree[0].w);
  while (i < end) {
    let A = tree[3 * i]; let B = tree[3 * i + 1]; let N = bitcast<u32>(B.w);
    if (tree[3 * i + 2].y == 0. || any(A.xyz > hi) || any(B.xyz < lo)) { i = bitcast<i32>(A.w); continue; }
    if (N != 0u) { return true; }   // (of a leaf's few instances one is a light)
    i++;
  }
  return false;
}
@compute @workgroup_size(256)
fn give(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = waiting(wid, nw, li); if (i < 0) { return; }
  let e = u32(i); let a = brick_of(e); let b = bin_of(a); let cut = atomicLoad(&st[W_CUT]);
  if (b > cut) { return; }
  var t = 0u;
  if (b < cut) { t = atomicAdd(&st[W_TOOK], 1u); } else { t = atomicLoad(&st[W_BELOW]) + atomicAdd(&st[W_TOOK + 1u], 1u); }
  if (t >= atomicLoad(&st[W_FREE])) { return; }
  let s = atomicLoad(&st[cu.at.z + t]); let L = cu.lv[a.li];
  let lo = (vec3f(a.b * 8) + .5) * L.x - L.y; let hi = (vec3f(a.b * 8) + 8.5) * L.x + L.y;
  atomicStore(&st[cu.at.y + s], e + 1u); set_page(e, s | select(0u, CF_LIGHT, light_near(lo, hi)));
  atomicSub(&st[cu.at.x + e / PAGE], 1u);
  jobs[atomicAdd(&st[W_JOBS], 1u)] = Job(vec4i(a.b, a.li), vec4i(i32(s), 0, 0, 0));
}

// ---- a brick's voxels and record ----
// The static instances within the cap of the job's brick, for its record: more than there is room for, and it has none
const N_LIST: i32 = 128;
var<workgroup> w_list: array<i32, 128>;
var<workgroup> w_n: i32;
fn list_n(job: Job) -> i32 { return w_n; }
fn list_at(job: Job, k: i32) -> i32 { return w_list[k]; }
fn list_make(job: Job, h: f32, cap: f32) -> bool {
  let lo = (vec3f(job.a.xyz * 8) + .5) * h - cap; let hi = (vec3f(job.a.xyz * 8) + 8.5) * h + cap;
  var n = 0; var i = 0; let end = bitcast<i32>(tree[0].w); w_n = 0;
  while (i < end) {
    let A = tree[3 * i]; let B = tree[3 * i + 1]; let N = bitcast<u32>(B.w);
    if (any(A.xyz > hi) || any(B.xyz < lo)) { i = bitcast<i32>(A.w); continue; }
    for (var j = N >> 3u; j < (N >> 3u) + (N & 7u); j++) {
      let C = tree[cu.at2.z + 2u * j]; let D = tree[cu.at2.z + 2u * j + 1u];
      if (any(C.xyz > hi) || any(D.xyz < lo)) { continue; }
      if (n == N_LIST) { return false; }
      w_list[n] = bitcast<i32>(C.w); n++;
    }
    i++;
  }
  w_n = n;
  return true;
}
// (no bones among the static instances: clip_composite.wgsl)
fn bone_d(i: i32, p: vec3f, m: ptr<function, f32>) -> f32 { *m = 0.; return 1e9; }

// voxel l of the job's brick: two texel channels' bytes (distance over the cap, 0 at 128; material id + 1, 0 for none)
fn voxel(job: Job, l: vec3i, h: f32, cap: f32) -> u32 {
  var mc: vec4i; var up: f32; let d = nearest((vec3f(job.a.xyz * 8 + l) + .5) * h, job.a.w, h, cap, &up, &mc);
  var id = 0u; if (mc.x != -2) { id = u32(clamp(field_mat(mc) + 1., 0., 255.)); }
  // (beyond the band rounded down, to stay a bound)
  let s = 128. + 127. * clamp(d / cap, -1., 1.); let r = u32(select(round(s), floor(s), d > BAND * h));
  return r | (id << 8u);
}

var<workgroup> w_go: u32;
@compute @workgroup_size(64)
fn composite(@builtin(local_invocation_index) li: u32) {
  // (each group takes the next job: a run's are composited in parts (clip_fill.rs PART), and a dispatch may have more groups than jobs are left)
  // (none: 2^32 - 1; all threads of a group know it alike)
  if (li == 0u) { let n = atomicAdd(&st[W_NEXT], 1u); w_go = select(0xffffffffu, n, n < atomicLoad(&st[W_JOBS])); }
  let j = workgroupUniformLoad(&w_go); if (j == 0xffffffffu) { return; }
  let job = jobs[j]; let s = u32(job.b.x);
  brick(job, li, s);
  // layer z of the slot: the voxels' layers z and z + 4 (sdf_clip.wgsl clip_vol)
  let o = vec3i(vec3u(s % POOL_XY, (s / POOL_XY) % POOL_XY, s / (POOL_XY * POOL_XY)) * vec3u(9u, 9u, 5u));
  for (var i = i32(li); i < 405; i += 64) {
    let v = w_vox[i]; let w = w_vox[i + 324];
    textureStore(pool_out, o + vec3i(i % 9, (i / 9) % 9, i / 81), vec4f(vec4u(v & 255u, v >> 8u, w & 255u, w >> 8u)) / 255.);
  }
}
