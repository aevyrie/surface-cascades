// Clipmap composite (clipmap.rs): one workgroup per brick job. A job computes its brick's 9³ voxels (the brick and
// its neighbours' first layer): per voxel the least distance over the instances listed for the brick (those that come
// within the cap of it), beyond the band no more than the fields' reads say for sure, since a ray steps by it, clamped
// to the cap, and the material id at the nearest instance's voxel. They go to the staging buffer as RG8 texels
// (sdf_clip.wgsl clip_dec: the distance over the cap, 0 at 128; the id + 1, 0 for none), from which the CPU's copies put each brick in its pool slot: jobs in groups of STAGE_LANES, a group's 81 rows (y,
// then z) STAGE_ROW bytes apart, a job's 9 texels of a row at 20 bytes per lane (5 words, the last half used), so a
// copy's rows are a multiple of 256 bytes apart, as buffer-to-texture copies need. The rigid movers' bricks (entry
// point movers, clip_movers.rs) go straight to their own pool, whose format shaders can write.
// Beside its voxels a slot holds its corners' record (sharp.rs has the same on the CPU, and why): per block of 2^3
// voxel cells, which planes the surface near it lies in and which of the regions they cut it into are solid. They come
// from the listed instances' triangles: one lane finds those near the brick, then each lane makes one block's record.
@group(0) @binding(7) var sdf_samp: sampler;
struct CompU { lv: array<vec4f, 8>, pool: vec4u }   // per level (voxel h, cap); -, first bone's job, jobs, first job
struct Job { a: vec4i, b: vec4i }                    // a: world brick, level; b: pool slot, list offset, count
@group(1) @binding(0) var<uniform> cu: CompU;
@group(1) @binding(1) var<storage, read> jobs: array<Job>;
@group(1) @binding(2) var<storage, read> c_list: array<i32>;
@group(1) @binding(3) var<storage, read_write> stage: array<u32>;
@group(1) @binding(4) var mv_pool: texture_storage_3d<rgba8unorm, write>;
@group(1) @binding(5) var<storage, read> geo: array<vec4u>;   // the fields' triangles: sharp.rs Faces
@group(1) @binding(6) var recs: texture_storage_2d<rgba32uint, write>;   // sdf_clip.wgsl sdf_rec
const MV_XY: i32 = 32;          // clip_movers.rs MV_XY
const STAGE_LANES: u32 = 12u;   // clipmap.rs STAGE_LANES
const STAGE_ROW: u32 = 64u;     // words: 256 bytes
const BAND: f32 = 2.;           // clipmap.rs BAND

// Distance from bone i of the skinned meshes' bodies (skin.rs PosedBone rows, four vec4f in place of two jobs): a
// rectangle in its frame's xy plane, grown by its radius; m: its material
fn bone_d(i: i32, p: vec3f, m: ptr<function, f32>) -> f32 {
  let j = cu.pool.y + 2u * u32(i); let A = jobs[j]; let B = jobs[j + 1u]; let s = bitcast<vec4f>(B.b); let w = vec4f(p, 1.);
  *m = s.w;
  let q = vec3f(dot(bitcast<vec4f>(A.a), w), dot(bitcast<vec4f>(A.b), w), dot(bitcast<vec4f>(B.a), w));
  return length(vec3f(max(abs(q.xy) - s.xy, vec2f(0.)), q.z)) - s.z;
}

// voxel l of the job's brick: two RG8 texels' bytes (distance, id)
fn voxel(job: Job, l: vec3i, h: f32, cap: f32) -> u32 {
  let p = (vec3f(job.a.xyz * 8 + l) + .5) * h;
  var best = cap; var bmc = vec4i(-2); var bm = -1.;
  for (var k = 0; k < job.b.z; k++) {
    let c = c_list[job.b.y + k];
    if (c < 0) { var m: f32; let d = bone_d(-1 - c, p, &m); if (d < best) { best = d; bm = m; } continue; }
    // a static instance's field from the job's level (fields read at their voxel times 2^level), a mover's from 0
    var q: vec3f; var mover: bool; let f = inst_local(c, p, &q, &mover);
    var mc: vec4i; var sure: f32; var d = field_ds(f, q, select(job.a.w, 0, mover), &mc, &sure);
    if (d > BAND * h) { d = max(sure, BAND * h); }   // clip_static.rs `clear`
    if (d < best) { best = d; bmc = mc; bm = -1.; }
  }
  var id = 0u;
  if (bm >= 0.) { id = u32(clamp(bm + 1., 0., 255.)); }
  else if (bmc.x != -2) { id = u32(clamp(field_mat(bmc) + 1., 0., 255.)); }
  // (beyond the band rounded down, to stay a bound)
  let s = 128. + 127. * clamp(best / cap, -1., 1.); let r = u32(select(round(s), floor(s), best > BAND * h));
  return r | (id << 8u);
}

// ---- the records (sharp.rs) ----
const SH_THIN: f32 = .0625;     // sharp.rs THIN, SAME, SLACK
const SH_SAME: f32 = .03;
const SH_SLACK: f32 = .12;
const N_TRI: u32 = 128u;       // triangles and planes near a brick at most; more: it has no records
const N_PL: u32 = 32u;
var<workgroup> w_vox: array<u32, 729>;           // the voxels (voxel())
var<workgroup> w_tri: array<vec4f, 384>;         // the triangles' corners from the brick's centre; w: the first's plane, the second's place in the list, the third's 1 along its plane's normal
var<workgroup> w_pl: array<vec4f, 32>;           // their planes: normal, offset
var<workgroup> w_nt: u32;
var<workgroup> w_np: u32;
var<workgroup> w_full: u32;                      // 1: too many of them
var<workgroup> w_out: array<vec4f, 256>;         // per block its record's planes
var<workgroup> w_code: array<u32, 64>;           // its regions, a bit each (solid), and 1 << 16 if it has a record
var<workgroup> w_pal: array<vec4f, 16>;          // the brick's different planes, and per block which are its own, 4 bits each
var<workgroup> w_ids: array<u32, 64>;

// the triangles of the job's instances near its brick, whose centre is ctr
fn gather(job: Job, ctr: vec3f, h: f32) {
  var nt = 0u; var np = 0u; let half = (4. + REC_REACH) * h;
  for (var k = 0; k < job.b.z; k++) {
    let c = c_list[job.b.y + k]; if (c < 0) { continue; }
    let o = su.f_off.x + 4 * c; let r0 = f_data[o]; let r1 = f_data[o + 1]; let r2 = f_data[o + 2];
    let qc = vec3f(dot(r0.xyz, ctr) + r0.w, dot(r1.xyz, ctr) + r1.w, dot(r2.xyz, ctr) + r2.w);
    let e = vec3f(dot(abs(r0.xyz), vec3f(half)), dot(abs(r1.xyz), vec3f(half)), dot(abs(r2.xyz), vec3f(half)));
    let lo = qc - e; let hi = qc + e;
    let f = geo[u32(f_data[o + 3].x)];
    var i = 0u;
    loop {
      if (i >= f.y) { break; }
      let a = geo[f.x + 2u * i]; let b = geo[f.x + 2u * i + 1u];
      if (any(bitcast<vec3f>(a.xyz) > hi) || any(bitcast<vec3f>(b.xyz) < lo)) { i = a.w; continue; }
      i++;
      for (var t = 0u; t < (b.w & 7u); t++) {
        let g = f.z + 3u * ((b.w >> 3u) + t);
        let u0 = bitcast<vec3f>(geo[g].xyz) - qc; let u1 = bitcast<vec3f>(geo[g + 1u].xyz) - qc; let u2 = bitcast<vec3f>(geo[g + 2u].xyz) - qc;
        let nl = normalize(cross(u1 - u0, u2 - u0));
        // (the rows are orthonormal: their transpose turns back)
        let v0 = r0.xyz * u0.x + r1.xyz * u0.y + r2.xyz * u0.z; let v1 = r0.xyz * u1.x + r1.xyz * u1.y + r2.xyz * u1.z;
        let v2 = r0.xyz * u2.x + r1.xyz * u2.y + r2.xyz * u2.z; let n = r0.xyz * nl.x + r1.xyz * nl.y + r2.xyz * nl.z;
        let w = dot(n, v0);
        if (any(min(v0, min(v1, v2)) > vec3f(half)) || any(max(v0, max(v1, v2)) < vec3f(-half)) || abs(w) > dot(abs(n), vec3f(half))) { continue; }
        var p = 0u;
        for (; p < np; p++) {
          let q = w_pl[p]; let off = abs(vec3f(dot(q.xyz, v0), dot(q.xyz, v1), dot(q.xyz, v2)) - q.w);
          if (abs(dot(q.xyz, n)) > .9998 && max(off.x, max(off.y, off.z)) < SH_SAME * h) { break; }
        }
        if (nt >= N_TRI || p >= N_PL) { w_full = 1u; return; }
        if (p == np) { w_pl[p] = vec4f(n, w); np++; }
        w_tri[3u * nt] = vec4f(v0, f32(p)); w_tri[3u * nt + 1u] = vec4f(v1, f32(k)); w_tri[3u * nt + 2u] = vec4f(v2, select(0., 1., dot(w_pl[p].xyz, n) > 0.));
        nt++;
      }
    }
  }
  w_nt = nt; w_np = np; w_full = 0u;
}

// A convex polygon: cut keeps what of it has n . p > o
var<private> pv: array<vec3f, 14>;
var<private> pn: i32;
fn cut(n: vec3f, o: f32) {
  if (pn == 0) { return; }
  var out: array<vec3f, 14>; var m = 0;
  var a = pv[pn - 1]; var da = dot(n, a) - o;
  for (var i = 0; i < pn; i++) {
    let b = pv[i]; let db = dot(n, b) - o;
    if ((da > 0.) != (db > 0.) && m < 14) { out[m] = a + (b - a) * (da / (da - db)); m++; }
    if (db > 0. && m < 14) { out[m] = b; m++; }
    a = b; da = db;
  }
  for (var i = 0; i < m; i++) { pv[i] = out[i]; }
  pn = m;
}
fn cut_box(lo: vec3f, hi: vec3f) {
  for (var a = 0; a < 3; a++) { let e = select(vec3f(0.), vec3f(1.), vec3i(a) == vec3i(0, 1, 2)); cut(e, lo[a]); cut(-e, -hi[a]); }
}
fn poly_area() -> f32 {
  var s = vec3f(0.); for (var i = 1; i + 1 < pn; i++) { s += cross(pv[i] - pv[0], pv[i + 1] - pv[0]); } return .5 * length(s);
}

var<private> area: array<f32, 32>;               // per plane, its triangles' in the block's box
var<private> pl: array<vec4f, 4>;                // the block's planes, n of them, and which of the brick's
var<private> pi: array<u32, 4>;
var<private> n_pl: u32;
var<private> whole: array<f32, 64>;              // per plane (16 each) and region under it, the box's cross-section between it and the one over the plane
var<private> part: array<vec2f, 64>;             // what of it an instance's faces cover: facing against the plane's normal, along it
fn cut_rest(i: u32, r: u32) {
  for (var j = 0u; j < n_pl; j++) { if (j != i) { let s = select(-1., 1., ((r >> j) & 1u) == 1u); cut(s * pl[j].xyz, s * pl[j].w); } }
}
// The regions an instance holds, from `part`; bit 16: its faces don't tell
fn regions(least: f32) -> u32 {
  var known = 0u; var solid = 0u; var open: array<u32, 4>; let nr = 1u << n_pl;
  for (var i = 0u; i < n_pl; i++) { for (var r = 0u; r < nr; r++) {
    if (((r >> i) & 1u) == 1u) { continue; }
    let full = whole[16u * i + r]; if (full < least) { continue; }
    let s = part[16u * i + r]; let up = r | (1u << i);
    if (s.x + s.y < least) { open[i] |= 1u << r; continue; }
    if (max(s.x, s.y) < full - least) { return 1u << 16u; }
    if (s.y >= least) { known |= (1u << up) | (1u << r); solid |= 1u << r; }
    if (s.x >= least) { known |= (1u << up) | (1u << r); solid |= 1u << up; }
  } }
  // regions with no face between them are one; a region too small to tell goes with a neighbour
  for (var pass_ = 0u; pass_ < 8u; pass_++) { for (var i = 0u; i < n_pl; i++) { for (var r = 0u; r < nr; r++) {
    if (((r >> i) & 1u) == 1u) { continue; }
    let up = r | (1u << i); let no_face = ((open[i] >> r) & 1u) == 1u;
    if (!no_face && (pass_ < 4u || whole[16u * i + r] >= least)) { continue; }
    let kr = (known >> r) & 1u; let ku = (known >> up) & 1u; let sr = (solid >> r) & 1u; let su_ = (solid >> up) & 1u;
    if (kr == 0u && ku == 1u) { known |= 1u << r; solid |= su_ << r; }
    if (kr == 1u && ku == 0u) { known |= 1u << up; solid |= sr << up; }
    if (kr == 1u && ku == 1u && sr != su_ && no_face) { return 1u << 16u; }
  } } }
  for (var r = nr; r < 16u; r++) { solid |= ((solid >> (r & (nr - 1u))) & 1u) << r; }
  return solid;
}
fn side(p: vec3f) -> u32 { var r = 0u; for (var i = 0u; i < n_pl; i++) { if (dot(pl[i].xyz, p) > pl[i].w) { r |= 1u << i; } } return r; }
fn heights(p: vec3f) -> vec4f { var s = vec4f(1e6); for (var i = 0u; i < n_pl; i++) { s[i] = dot(pl[i].xyz, p) - pl[i].w; } return s; }

// Block bl's record (sharp.rs record): its planes in pl, its regions with bit 16, or none, and why: 2 too many
// faces near the brick, 3 no lookup asks for it, 4 a bone near, 5 the faces don't tell the regions, 6 nor do the voxels, 7 faces left out,
// 8 too many planes in the brick
fn record(job: Job, bl: vec3i, ctr: vec3f, h: f32, cap: f32) -> u32 {
  n_pl = 0u;
  if (w_full == 1u) { return 2u; }
  let lo0 = vec3f(2 * bl - 4) * h; let mid = lo0 + h; let lo = lo0 - REC_REACH * h; let hi = lo0 + (2. + REC_REACH) * h;
  let mv = w_vox[dot(2 * bl + 1, vec3i(1, 9, 81))]; let dm = (f32(mv & 255u) - 128.) / 127. * cap;
  // farther from everything than a lookup asks for it
  if (abs(dm) > 5. * h) { return 3u; }
  let near = (REC_REACH + 1.8) * h;
  for (var k = 0; k < job.b.z; k++) {
    let c = c_list[job.b.y + k];
    if (c < 0) { var m: f32; if (bone_d(-1 - c, ctr + mid, &m) < near) { return 4u; } }
  }
  for (var i = 0u; i < w_np; i++) { area[i] = 0.; }
  for (var t = 0u; t < w_nt; t++) {
    let a = w_tri[3u * t]; let b = w_tri[3u * t + 1u]; let c = w_tri[3u * t + 2u];
    if (any(min(a.xyz, min(b.xyz, c.xyz)) > hi) || any(max(a.xyz, max(b.xyz, c.xyz)) < lo)) { continue; }
    pv[0] = a.xyz; pv[1] = b.xyz; pv[2] = c.xyz; pn = 3; cut_box(lo, hi); area[u32(a.w)] += poly_area();
  }
  // the planes of the most area
  var rest = false;
  for (var i = 0u; i < 5u; i++) {
    var b = 0u; var ba = 1e-4 * h * h;
    for (var p = 0u; p < w_np; p++) {
      let took = (n_pl > 0u && pi[0] == p) || (n_pl > 1u && pi[1] == p) || (n_pl > 2u && pi[2] == p) || (n_pl > 3u && pi[3] == p);
      if (!took && area[p] > ba) { b = p + 1u; ba = area[p]; }
    }
    if (b == 0u) { break; }
    if (i == 4u) { rest = true; break; }
    pl[i] = w_pl[b - 1u]; pi[i] = b - 1u; n_pl = i + 1u;
  }
  let least = SH_SLACK * h * (2. + 2. * REC_REACH) * h; let nr = 1u << n_pl;
  for (var i = 0u; i < n_pl; i++) {
    let n = pl[i].xyz; let c = mid - n * (dot(n, mid) - pl[i].w); let l = 16. * h;
    let u = normalize(cross(select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(n.x) < .9), n)) * l; let w = cross(n, u);
    for (var r = 0u; r < nr; r++) {
      if (((r >> i) & 1u) == 1u) { continue; }
      pv[0] = c - u - w; pv[1] = c + u - w; pv[2] = c + u + w; pv[3] = c - u + w; pn = 4; cut_box(lo, hi); cut_rest(i, r); whole[16u * i + r] = poly_area();
    }
  }
  // the regions of each instance with faces here, and all together
  var solid = 0u; var inst = -1.;
  for (var t = 0u; t <= w_nt; t++) {
    var k = -2.; if (t < w_nt) { k = w_tri[3u * t + 1u].w; }
    if (k != inst) {
      if (inst >= 0.) { var some = false; for (var i = 0u; i < 16u * n_pl; i++) { if (part[i].x + part[i].y > 0.) { some = true; } } if (some) { solid |= regions(least); } }
      for (var i = 0u; i < 16u * n_pl; i++) { part[i] = vec2f(0.); }
      inst = k;
    }
    if (t == w_nt || solid > 0xffffu) { break; }
    let a = w_tri[3u * t]; let b = w_tri[3u * t + 1u]; let c = w_tri[3u * t + 2u]; var i = 4u;
    for (var j = 0u; j < n_pl; j++) { if (pi[j] == u32(a.w)) { i = j; } }
    if (i == 4u || any(min(a.xyz, min(b.xyz, c.xyz)) > hi) || any(max(a.xyz, max(b.xyz, c.xyz)) < lo)) { continue; }
    pv[0] = a.xyz; pv[1] = b.xyz; pv[2] = c.xyz; pn = 3; cut_box(lo, hi);
    let bn = pn; if (bn < 3) { continue; } let base = pv;
    for (var r = 0u; r < nr; r++) {
      if (((r >> i) & 1u) == 1u) { continue; }
      pv = base; pn = bn; cut_rest(i, r); let s = poly_area(); part[16u * i + r] += select(vec2f(s, 0.), vec2f(0., s), c.w > .5);
    }
  }
  if (solid > 0xffffu) { return 5u; }
  // deep inside an instance whose faces are all farther
  if (dm < -h) {
    for (var k = 0; k < job.b.z; k++) {
      let c = c_list[job.b.y + k]; if (c < 0) { continue; }
      var here = false;
      for (var t = 0u; t < w_nt; t++) {
        if (w_tri[3u * t + 1u].w != f32(k)) { continue; }
        let a = w_tri[3u * t].xyz; let b = w_tri[3u * t + 1u].xyz; let d = w_tri[3u * t + 2u].xyz;
        if (!(any(min(a, min(b, d)) > hi) || any(max(a, max(b, d)) < lo))) { here = true; }
      }
      if (here) { continue; }
      var q: vec3f; var mover: bool; let f = inst_local(c, ctr + mid, &q, &mover); var mc: vec4i;
      if (field_d(f, q, select(job.a.w, 0, mover), &mc) < 0.) { solid = 0xffffu; }
    }
  }
  // the voxels: what they hold as solid (space nothing sees into) is; solid they hold as open is a sheet's back
  for (var v = 0; v < 27; v++) {
    let l = 2 * bl + vec3i(v % 3, (v / 3) % 3, v / 9); let d = (f32(w_vox[dot(l, vec3i(1, 9, 81))] & 255u) - 128.) / 127. * cap;
    let r = side(vec3f(l - 4) * h); let in_ = ((solid >> r) & 1u) == 1u;
    if (d <= -.9 * h && !in_) { for (var q = r; q < 16u; q += nr) { solid |= 1u << q; } }
    if (d >= .9 * h && in_) { return 6u; }
  }
  // the faces left out
  if (rest) {
    for (var t = 0u; t < w_nt; t++) {
      let a = w_tri[3u * t]; let b = w_tri[3u * t + 1u].xyz; let c = w_tri[3u * t + 2u].xyz; let p = u32(a.w);
      if (pi[0] == p || pi[1] == p || pi[2] == p || pi[3] == p || any(min(a.xyz, min(b, c)) > hi) || any(max(a.xyz, max(b, c)) < lo)) { continue; }
      pv[0] = a.xyz; pv[1] = b; pv[2] = c; pn = 3; cut_box(lo, hi);
      for (var i = 0; i < pn; i++) { if (abs(rec_d(heights(pv[i]), solid)) > SH_SLACK * h) { return 7u; } }
    }
  }
  // thin solids
  let thin = min(SH_THIN, F_SHELL * h);
  for (var i = 0u; i < n_pl; i++) { for (var j = i + 1u; j < n_pl; j++) {
    let c = dot(pl[i].xyz, pl[j].xyz); let xi = pl[i].w; let xj = select(-1., 1., c > 0.) * pl[j].w; let w = abs(xi - xj);
    if (abs(c) < .98 || w >= thin) { continue; }
    let bi = select(0u, 1u, xi < xj); let bj = select(0u, 1u, (xi > xj) == (c > 0.)); let mi = 1u << i; let mj = 1u << j; var any_ = false;
    for (var r = 0u; r < nr; r++) {
      let o = r & ~(mi | mj); let m = o | (bi * mi) | (bj * mj);
      if (((solid >> m) & 1u) == 1u && ((solid >> (m ^ mi)) & 1u) == 0u && ((solid >> (m ^ mj)) & 1u) == 0u) { any_ = true; }
    }
    if (any_) { let e = .5 * (thin - w); pl[i].w += select(-e, e, bi == 0u); pl[j].w += select(-e, e, bj == 0u); }
  } }
  return solid | (1u << 16u);
}

// The blocks' different planes, one by one, and which of them each block has
fn palette(h: f32) {
  var n = 0u;
  for (var b = 0u; b < 64u; b++) {
    var ids = 0u; let code = w_code[b];
    for (var i = 0u; i < 4u; i++) {
      let p = w_out[4u * b + i]; if (code < 65536u || dot(p.xyz, p.xyz) < .5) { continue; }
      var k = 0u;
      for (; k < n; k++) { if (all(w_pal[k] == p)) { break; } }
      if (k == 16u) { ids = 0u; w_code[b] = 8u; break; }
      if (k == n) { w_pal[k] = p; n++; }
      ids |= k << (4u * i);
    }
    w_ids[b] = ids;
  }
  for (; n < 16u; n++) { w_pal[n] = vec4f(0., 1., 0., 0.); }
}
fn oct(n: vec3f) -> u32 {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  return pack2x16snorm(select(p, (1. - abs(p.yx)) * select(vec2f(-1.), vec2f(1.), p >= vec2f(0.)), n.z < 0.));
}
// Slot s's record: 16 texels of a word per block (x fastest), the regions in its high half, the planes in its low one
// (1: no surface near; 2 to 8: no record), then 8 of two planes each: normal, offset from the brick's centre
fn rec_word(b: u32) -> u32 {
  let c = w_code[b]; if (c < 65536u) { return c; }
  return max(((c & 0xffffu) << 16u) | w_ids[b], 1u);
}
fn put_record(s: u32, li: u32) {
  let at = vec2u((s % REC_ROW) * 24u, s / REC_ROW);
  if (li < 16u) { textureStore(recs, at + vec2u(li, 0u), vec4u(rec_word(4u * li), rec_word(4u * li + 1u), rec_word(4u * li + 2u), rec_word(4u * li + 3u))); }
  else if (li < 24u) {
    let a = w_pal[2u * (li - 16u)]; let b = w_pal[2u * (li - 16u) + 1u];
    textureStore(recs, at + vec2u(li, 0u), vec4u(oct(a.xyz), bitcast<u32>(a.w), oct(b.xyz), bitcast<u32>(b.w)));
  }
}

// The job's voxels in w_vox and its record in slot s of the records
fn brick(job: Job, li: u32, s: u32) {
  let L = cu.lv[job.a.w]; let h = L.x; let cap = L.y; let ctr = (vec3f(job.a.xyz * 8) + 4.5) * h;
  for (var i = i32(li); i < 729; i += 64) { w_vox[i] = voxel(job, vec3i(i % 9, (i / 9) % 9, i / 81), h, cap); }
  if (li == 0u) { gather(job, ctr, h); }
  workgroupBarrier();
  let code = record(job, vec3i(vec3u(li & 3u, (li >> 2u) & 3u, li >> 4u)), ctr, h, cap);
  w_code[li] = code;
  for (var i = 0u; i < 4u; i++) { w_out[4u * li + i] = select(vec4f(0.), pl[i], i < n_pl); }
  workgroupBarrier();
  if (li == 0u) { palette(h); }
  workgroupBarrier();
  put_record(s, li);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wid.x + 65535u * wid.y;
  if (j >= cu.pool.z) { return; }
  let job = jobs[cu.pool.w + j];
  brick(job, li, u32(job.b.x));
  let base = (j / STAGE_LANES) * 81u * STAGE_ROW + (j % STAGE_LANES) * 5u;
  // 81 rows of 5 words: texels 2w, 2w + 1 (w < 4), texel 8 alone
  for (var i = li; i < 405u; i += 64u) {
    let row = i / 5u; let w = i % 5u; let t = 9u * row + 2u * w;
    var v = w_vox[t];
    if (w < 4u) { v |= w_vox[t + 1u] << 16u; }
    stage[base + row * STAGE_ROW + w] = v;
  }
}

@compute @workgroup_size(64)
fn movers(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let job = jobs[cu.pool.w + wid.x];
  brick(job, li, u32(su.clip.z) + u32(job.b.x));
  let s = job.b.x; let o = 9 * vec3i(s % MV_XY, (s / MV_XY) % MV_XY, s / (MV_XY * MV_XY));
  for (var i = i32(li); i < 729; i += 64) {
    let v = w_vox[i];
    textureStore(mv_pool, o + vec3i(i % 9, (i / 9) % 9, i / 81), vec4f(f32(v & 255u), f32(v >> 8u), 0., 0.) / 255.);
  }
}
