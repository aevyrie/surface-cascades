// Clipmap SDF provider (mesh scenes): the instances' union, composited by clipmap.rs. Level L: a window of NB³
// bricks (su.clip.y) of 8³ voxels of h_L = h0·2^L, world voxels [o_L, o_L + 8·NB) (o_L = su.clip_lv[L].yzw), stored
// toroidally: world brick b is page b mod NB. Voxel v's centre is (v + ½)·h_L; brick b holds the points whose voxel
// cell floor(p/h_L - ½) lies in [8b, 8b + 8). The page table (group 0 binding 6, R32Uint, NB × NB × 2·NB·levels:
// the static pages of every level, then the movers') holds per brick a word for the static instances: their pool
// slot, or CLIP_NO_SLOT with their distance d_c at the brick's centre c (f16, low bits) when no point of the brick
// comes within the band of their surface; and one for the rigid movers: their slot in the movers' pool, or CLIP_EMPTY where no
// mover comes within the cap. Either word is CLIP_UNFILLED where the brick has no slot yet (not filled since it
// entered the window, or evicted: the brick cache, clipmap.rs): every reader then takes the next coarser level at
// that point (clip_fill), whose window holds it too. Slots hold 9³ voxels (the brick and its neighbours' first layer)
// in the brick pool (binding 5, RGBA8Unorm, 9 × 9 × 5 texels: r the distance clamped to ±su.clip.w voxels, 0 at 128/255,
// and g the material id + 1, 0 for none, of layers 0 to 4; b and a the same of layers 4 to 8: clip_vol), so a point's trilinear read stays in its slot: one page read and one filtered read per sample.
// The movers' pool (binding 13, RGBA8Unorm, of which r and g are used) holds the same per slot.
// Empty static bricks: the distance is 1-Lipschitz, so at p it is at least |d_c| - |p - c| with d_c's sign, and no
// voxel of theirs comes within the band, so no point within the band less half a voxel diagonal. Without a mover
// slot, the movers are bounded by their spheres, and by the cap where the page says none is within it.
// Dense samples (binding 12, R16Float): per level the static distance at every fourth voxel, centre (4j + 2)·h_L,
// texel j mod DENSE (level L at z = (DENSE + 1)·L, its first layer again after the last; the sampler repeats in x, y). A static read starts there: its trilinear read v is within m of the
// distance (1-Lipschitz: a corner sample differs by at most its distance from p, and the weighted sum of those is at
// most the root of the weighted sum of their squares), so |v| - m with v's sign bounds it. m reaches 3.5 voxels, so
// a read takes the page and the dense sample together (neither address depends on the other): an empty page gives
// the larger of its bound and the dense one where both have the same sign; a slot gives its stored distance, unless
// the dense bound reaches the pool's cap (su.clip.w voxels), where the slot's clamped distances can tell no more.
// With the setting `sharp`, within 1.5 voxels of a surface a slot's distance is corrected by its corners' record (clip_rec; sharp.rs): voxels read
// linearly are exact beside a flat face, and round where faces meet.
// The static instances alone are the static part (sdf_baked, map_static, shadow_static_d); the movers join the
// dynamic part (clip_dyn), so a mover moving leaves the static part as it was.
const CLIP_NO_SLOT: u32 = 0x80000000u;
const CLIP_LIGHT: u32 = 0x40000000u;   // a static page's slot may hold a direct light's id
const CLIP_EMPTY: u32 = 0xffffffffu;   // a movers' page: none within the cap of the brick (clipmap.rs EMPTY)
const CLIP_UNFILLED: u32 = 0x80007fffu;   // no slot yet: the next coarser level answers (CLIP_NO_SLOT with an f16 NaN)
// a slot's distance (r: 0 at 128/255, ±1 at 1/255 and 1) in voxels of the cap su.clip.w, times the level's voxel h;
// its material id (g: id + 1, 0 for none)
fn clip_dec(v: f32, h: f32) -> f32 { return (v * 255. - 128.) / 127. * su.clip.w * h; }
fn clip_dec_id(v: f32) -> f32 { return round(v * 255.) - 1.; }
// world brick b's static page word (k = 0) or movers' (k = 1) on level L
fn clip_page(L: i32, b: vec3i, k: i32) -> u32 {
  let nb = i32(su.clip.y); let s = b & vec3i(nb - 1);
  return textureLoad(sdf_mat, vec3i(s.xy, (k * i32(su.clip.x) + L) * nb + s.z), 0).r;
}
// an empty static page's centre distance (f16 in the low bits)
fn clip_dc(e: u32) -> f32 { return unpack2x16float(e & 0xffffu).x; }
// the pool texel of slot's voxel (0..8)³ corner: 64 × 64 slots per layer (clipmap.rs POOL_XY)
fn clip_slot(e: u32) -> vec3f {
  let slot = e & ~CLIP_LIGHT;
  return vec3f(f32(slot & 63u), f32((slot >> 6u) & 63u), f32(slot >> 12u)) * vec3f(9., 9., 5.);
}
// the filtered distance channel of slot e at l (0 ..= 8 per axis), and its voxel v's channels (distance, id)
fn clip_vol(e: u32, l: vec3f) -> f32 {
  let up = l.z > 4.; let t = textureSampleLevel(sdf_vol, sdf_samp, (clip_slot(e) + vec3f(l.xy, select(l.z, l.z - 4., up)) + .5) * su.clip_pool.xyz, 0.);
  return select(t.r, t.b, up);
}
fn clip_tex(e: u32, v: vec3i) -> vec2f {
  let up = v.z > 4; let t = textureLoad(sdf_vol, vec3i(clip_slot(e)) + vec3i(v.xy, select(v.z, v.z - 4, up)), 0);
  return select(t.rg, t.ba, up);
}
// the same in the movers' pool (clip_movers.rs)
const MV_XY: u32 = 32u;
fn clip_mv_slot(slot: u32) -> vec3f {
  return vec3f(f32(slot % MV_XY), f32((slot / MV_XY) % MV_XY), f32(slot / (MV_XY * MV_XY))) * 9.;
}
// The distance d read from slot's voxels at l (in voxels from its first), voxel h, corrected by the slot's record
// (clip_sharp.wgsl put_record; the movers' follow the static slots'): there the surface lies in up to 4 planes, and
// a bit per region between them tells which are solid. Near the surface the record's distance, from half a voxel on
// going over to d, which may fall short of the record's by no more than REC_REACH voxels (sharp.rs join).
const SHARP: bool = false;   // solver.rs Prelude: the slots have records (setting `sharp`)
fn clip_rec(d: f32, slot: u32, l: vec3f, h: f32) -> f32 {
  if (!SHARP || abs(d) >= 1.5 * h) { return d; }
  let b = min(vec3u(l * .5), vec3u(3u)); let at = vec2u((slot % REC_ROW) * 24u, slot / REC_ROW);
  let w = textureLoad(sdf_rec, at + vec2u(b.y + 4u * b.z, 0u), 0)[b.x];
  if (w > 1u && w < 9u) { return d; }
  let solid = w >> 16u; var v = select(1e9, -1e9, solid == 0xffffu);
  if (solid != 0u && solid != 0xffffu) {
    var s: vec4f; let q = (l - 4.) * h;
    for (var i = 0u; i < 4u; i++) {
      let k = (w >> (4u * i)) & 15u; let t = textureLoad(sdf_rec, at + vec2u(16u + (k >> 1u), 0u), 0);
      let c = select(t.xy, t.zw, (k & 1u) == 1u); let o = unpack2x16snorm(c.x); var n = vec3f(o, 1. - abs(o.x) - abs(o.y));
      if (n.z < 0.) { n = vec3f((1. - abs(o.yx)) * select(vec2f(-1.), vec2f(1.), o >= vec2f(0.)), n.z); }
      s[i] = dot(normalize(n), q) - bitcast<f32>(c.y);
    }
    v = rec_d(s, solid);
  }
  let sg = select(1., -1., v < 0.); let a = min(abs(v), REC_REACH * h);
  return sg * mix(a, max(sg * d, a), clamp(2. * a / h - 1., 0., 1.));
}
// level L's window holds p's voxel cell
fn clip_holds(L: i32, p: vec3f) -> bool {
  let c = su.clip_lv[L]; let v = floor(p / c.x - .5) - c.yzw;
  return all(v >= vec3f(0.)) && all(v < vec3f(8. * su.clip.y));
}
// the level whose window holds p's voxel cell, the finest where the windows nest (-1: none). The windows that follow
// the camera are centred on it to within two of their bricks (clipmap.rs), so p's distance from level 0's centre
// picks a level that holds it with a margin: from there down while the finer one holds p, else up to one that does
const CLIP_SLACK: f32 = 40.;   // voxels: both centres' two bricks of drift, and a brick of snapping
fn clip_level(p: vec3f) -> i32 {
  let nl = i32(su.clip.x);
  let c = su.clip_lv[0]; let hw = 4. * su.clip.y;
  let a = abs(p / c.x - c.yzw - hw);
  let G = clamp(i32(ceil(log2(max(max(a.x, max(a.y, a.z)) / (hw - CLIP_SLACK), 1.)))), 0, nl - 1);
  // one loop (it is inlined into every field read): the level below G tells which way to go on
  var L = -1; var step = 0;
  for (var M = max(G - 1, 0); M >= 0 && M < nl; M += step) {
    let holds = clip_holds(M, p);
    if (holds) { L = M; }
    if (step == 0) { step = select(1, -1, holds); } else if (holds != (step < 0)) { break; }
  }
  return L;
}
const CLIP_BAND: f32 = 2.;   // clipmap.rs BAND
// level L's dense read at p: v, and m
fn clip_dense_vm(L: i32, p: vec3f) -> vec2f {
  let c = su.clip_lv[L]; let hd = 4. * c.x; let n = su.clip_dense.w;
  let g = p / hd - .5 - .25 * c.yzw; let gc = clamp(g, vec3f(0.), vec3f(n - 1.));
  let t = fract(gc);
  // texels: j mod n, the two a read lies between always neighbours
  let w = .25 * c.yzw; var q = gc + w - n * floor(w / n); if (q.z >= n) { q.z -= n; }
  let v = textureSampleLevel(sdf_dense, sdf_samp, (q + vec3f(0., 0., f32(L) * (n + 1.)) + .5) * su.clip_dense.xyz, 0.).r;
  return vec2f(v, hd * (sqrt(dot(t, 1. - t)) + length(g - gc)));
}
// the bound |v| - m (may be negative: no bound) and v's sign
fn clip_dense(L: i32, p: vec3f, s: ptr<function, f32>) -> f32 {
  let d = clip_dense_vm(L, p); *s = select(-1., 1., d.x > 0.);
  return abs(d.x) - d.y;
}
// Where p is read: the level, the brick's page word there, p's voxel cell, and p from the brick's first voxel, in voxels. The
// cell is found once for all of them: on a border between bricks two roundings of it could name one brick's slot and the
// other's place, 8 voxels away.
struct ClipAt { L: i32, e: u32, c: vec3i, l: vec3f }
fn clip_at(L: i32, p: vec3f, k: i32) -> ClipAt {
  let g = p / su.clip_lv[L].x - .5; let c = vec3i(floor(g)); let b = c >> vec3u(3u);
  return ClipAt(L, clip_page(L, b, k), c, g - vec3f(b * 8));
}
// From window level L0 (clip_level, >= 0) up: at the finest level whose brick at p is filled (k: the static page or the
// movers'; the coarsest level's, filled or not)
fn clip_fill(p: vec3f, L0: i32, k: i32) -> ClipAt {
  var L = L0; var a: ClipAt;
  loop {
    a = clip_at(L, p, k);
    if (a.e != CLIP_UNFILLED || L >= i32(su.clip.x) - 1) { break; }
    L++;
  }
  return a;
}
// static distance at p (a lower bound off the band), the level read (-1: outside every window) and its voxel size
fn clip_dh(p: vec3f, h: ptr<function, f32>, lv: ptr<function, i32>) -> f32 { return clip_dh_l(p, clip_level(p), h, lv); }
// clip_dh given p's window level L (clip_level)
fn clip_dh_l(p: vec3f, L: i32, h: ptr<function, f32>, lv: ptr<function, i32>) -> f32 {
  *lv = L;
  if (L < 0) {
    // the coarsest window holds the scene (sdf.rs): outside it, its distance bounds every instance's
    let nl = i32(su.clip.x); let c = su.clip_lv[nl - 1]; *h = c.x;
    let lo = c.yzw * c.x; let hi = lo + 8. * su.clip.y * c.x;
    return max(length(p - clamp(p, lo, hi)), c.x);
  }
  let a = clip_fill(p, L, 0); *lv = a.L;
  return clip_dh_a(p, a, h);
}
// clip_dh given where p is read
fn clip_dh_a(p: vec3f, a: ClipAt, h: ptr<function, f32>) -> f32 {
  let L = a.L; let e = a.e; let c = su.clip_lv[L]; *h = c.x;
  var sg: f32; let dn = clip_dense(L, p, &sg);
  // the coarsest level's brick without a slot (a cache too small for it): its dense bound, at least a quarter voxel
  if (e == CLIP_UNFILLED) { return sg * max(dn, .25 * c.x); }
  if (e >= CLIP_NO_SLOT) {
    let dc = clip_dc(e); let ctr = (vec3f((a.c >> vec3u(3u)) * 8) + 4.5) * c.x;
    var r = max(abs(dc) - length(p - ctr), (CLIP_BAND - .8660254) * c.x);
    if ((sg > 0.) == (dc > 0.)) { r = max(r, dn); }
    return select(-r, r, dc > 0.);
  }
  if (dn >= su.clip.w * c.x) { return sg * dn; }
  return clip_rec(clip_dec(clip_vol(e, a.l), c.x), e & ~CLIP_LIGHT, a.l, c.x);
}
// The static distance at p as sampled, whose gradient leads to the surface from anywhere, where clip_d bounds it: a slot's where no
// voxel about p is clamped, the dense samples' elsewhere. h: the voxel read
fn near_static_d(p: vec3f, h: ptr<function, f32>) -> f32 {
  let L = clip_level(p); if (L < 0) { var lv: i32; return clip_dh_l(p, L, h, &lv); }
  let a = clip_fill(p, L, 0); *h = su.clip_lv[a.L].x;
  if (a.e < CLIP_NO_SLOT) {
    let d = clip_dec(clip_vol(a.e, a.l), *h);
    if (abs(d) < (su.clip.w - 1.7320508) * *h) { return clip_rec(d, a.e & ~CLIP_LIGHT, a.l, *h); }
  }
  return clip_dense_vm(a.L, p).x;
}
// The stretch (t0, t1) of the ray o + r t over which level L (clip_level at t, -1: none) stays the finest window
// holding the points: inside L's window shrunk by e and outside L - 1's grown by e (e: .05 of that level's voxel, far
// above the rounding of a point's coordinates), on t's side of the finer window. The windows nest (each coarser one
// twice as wide, centred to within two bricks), so every point of the stretch has level L. Empty (t1 <= t0) for -1.
fn clip_box_t(L: i32, o: vec3f, r: vec3f, e: f32) -> vec2f {
  let c = su.clip_lv[L];
  let lo = (c.yzw + .5) * c.x + e; let hi = (c.yzw + 8. * su.clip.y + .5) * c.x - e;
  let ir = select(vec3f(1e20), vec3f(-1e20), r < vec3f(0.)) * select(vec3f(1.), vec3f(0.), abs(r) >= vec3f(1e-20))
         + select(vec3f(0.), 1. / r, abs(r) >= vec3f(1e-20));
  let a = (lo - o) * ir; let b = (hi - o) * ir;
  return vec2f(max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)), min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)));
}
fn clip_span(L: i32, o: vec3f, r: vec3f, t: f32) -> vec2f {
  if (L < 0) { return vec2f(1., 0.); }
  var s = clip_box_t(L, o, r, .05 * su.clip_lv[L].x);
  if (L > 0) {
    let f = clip_box_t(L - 1, o, r, -.05 * su.clip_lv[L - 1].x);
    if (f.y > f.x) {
      if (t <= f.x) { s.y = min(s.y, f.x); } else if (t >= f.y) { s.x = max(s.x, f.y); } else { s = vec2f(1., 0.); }
    }
  }
  return s;
}
// How far along the ray o + r t static surfaces may lie: to its exit from the coarsest window, which holds them all (0: it
// misses the window). Beyond, the static distance is the window's own, a bound on nothing solid.
fn static_end(o: vec3f, r: vec3f) -> f32 {
  let L = i32(su.clip.x) - 1; let s = clip_box_t(L, o, r, .05 * su.clip_lv[L].x);
  return select(0., s.y, s.y > max(s.x, 0.));
}
// voxel c of level lv: (distance, material id); in an empty brick (its centre's distance, -1)
fn clip_vox(lv: i32, c: vec3i) -> vec2f {
  let b = c >> vec3u(3u); let e = clip_page(lv, b, 0);
  if (e == CLIP_UNFILLED) { return vec2f(1e9, -1.); }
  if (e >= CLIP_NO_SLOT) { return vec2f(clip_dc(e), -1.); }
  let v = clip_tex(e, c - b * 8);
  return vec2f(clip_dec(v.x, su.clip_lv[lv].x), clip_dec_id(v.y));
}
// material id: of the 8 voxels around p (level lv), the one closest to a surface. They all lie in the slot of the
// brick holding p's cell (its apron holds the upper neighbours' first layer): one page read; none without a slot
fn clip_id(p: vec3f, lv: i32) -> f32 {
  if (lv < 0) { return 0.; }
  return clip_id_a(clip_at(lv, p, 0));
}
// clip_id given where p is read
fn clip_id_a(a: ClipAt) -> f32 {
  if (a.e >= CLIP_NO_SLOT) { return 0.; }
  let o = a.c & vec3i(7);
  var best = 1e9; var id = 0.;
  for (var j = 0; j < 8; j++) {
    let v = clip_tex(a.e, o + vec3i(j & 1, (j >> 1) & 1, j >> 2));
    let r = vec2f(abs(v.x * 255. - 128.), clip_dec_id(v.y));
    if (r.y >= 0. && r.x < best) { best = r.x; id = r.y; }
  }
  return id;
}
fn sdf_baked(p: vec3f) -> vec2f { var lv: i32; return clip_static(p, clip_level(p), &lv); }
// the static (distance, material id) at p given its window level L, and the level read
fn clip_static(p: vec3f, L: i32, lv: ptr<function, i32>) -> vec2f {
  var h: f32; let d = clip_dh_l(p, L, &h, lv);
  if (d > 2. * h) { return vec2f(d, 0.); }   // far from surfaces the id is irrelevant
  return vec2f(d, clip_id(p, *lv));
}
// The per-mesh fields hold every face with a slab SHELL voxels deep behind it, and widen solids thinner than that about
// their middle (fields.rs shell). A surface point's offset point p + n b (b: the half voxel the field may place the
// surface off) that reads inside lies in one. On a sheet's back it reads b deep, and the field falls further along n
// before it rises past the slab: the lookups start the slab's depth farther out. On a widened thin solid's face, which
// moves out by half the slab at most, it reads up to (SHELL - 1) b deep, and the field rises along n: they start in
// proportion farther out, at that depth by SHELL b, which clears the face by b as any other's. The two part halfway
// between those depths. Where the point farther out is still inside, the solid is another one, resting on the surface:
// lookups stay at p + n b.
const SHELL: f32 = 1.75;
fn shell_lift(p: vec3f, n: vec3f, b: f32) -> f32 {
  var h: f32; var lv: i32; var l = 0.;
  for (var i = 0; i < 2; i++) {   // (one call site of the field)
    let d = clip_dh(p + n * (b + l), &h, &lv);
    if (i == 1) { return select(l, 0., d < 0.); }
    if (d >= 0.) { break; }
    l = select(-d * SHELL / (SHELL - 1.), SHELL * h, d < -.5 * SHELL * b);
  }
  return 0.;
}
fn clip_d(p: vec3f) -> f32 { var h: f32; var lv: i32; return clip_dh(p, &h, &lv); }
// The moving objects' distance for a pixel's shadow march, r being their pool's read at p, near a surface: from the own fields
// of the thin shells p is beside that have them in finer voxels (clipmap.rs MeshMover `fine`). A shell thinner than a voxel's
// diagonal can fall between the pool's samples; its field holds it. r stands where it is another mover's.
// MOVER_FINE: the scene has such a mover (solver.rs Prelude::view_text sets it for the viewer's passes; read by
// march_dyn_px alone: the probes' shadow factors and the ray hits take the pool's distance).
const MOVER_FINE: bool = false;
fn mover_fine(p: vec3f, r: vec2f) -> vec2f {
  var f = vec2f(1e9, -1.); var own = false;
  for (var i = 0u; i < 8u; i++) {
    if (i >= su.mv_n.x) { break; }
    let S = su.mv[5u * i + 3u]; let M = su.mv[5u * i + 4u];
    if (S.w < 0. || M.w == 0.) { continue; }
    own = own || M.y == r.y;
    if (length(p - S.xyz) > S.w + .25) { continue; }   // fields.rs REACH: the field's box covers the rest
    let q = vec3f(dot(su.mv[5u * i], vec4f(p, 1.)), dot(su.mv[5u * i + 1u], vec4f(p, 1.)), dot(su.mv[5u * i + 2u], vec4f(p, 1.)));
    var mc: vec4i; let d = field_d(i32(M.x), q, 0, &mc);
    if (d < f.x) { f = vec2f(d, M.y); }
  }
  if (f.y < 0.) { return r; }
  return select(op_u(r, f), f, own);
}
// the movers' and the skinned meshes' bodies' (distance, material id) at p, whose window level is L0 (movers in the
// clipmap; else none). The pool holds one distance a voxel, the nearest mover's, so the direct lights' movers, all of
// them spheres, are not in it: beside a lamp it still tells how far the others are. They are read as their spheres;
// sdf_movers_solid leaves them out.
fn clip_mv(p: vec3f, L0: i32) -> vec2f {
  var r = vec2f(1e9, -1.); var far = -1e9; var held = false;
  if (!MOVERS_IN_CLIP) { return r; }
  if (L0 >= 0) {
    let a = clip_fill(p, L0, 1); let e = a.e; let c = su.clip_lv[a.L];
    if (e < CLIP_NO_SLOT) {
      let l = a.l; let o = clip_mv_slot(e); let k = 1. / (9. * f32(MV_XY));
      let d = clip_dec(textureSampleLevel(sdf_mv, sdf_samp, (o + l + .5) * vec3f(k, k, su.clip_pool.w / 9.), 0.).r, c.x);
      r = vec2f(clip_rec(d, u32(su.clip.z) + e, l, c.x), clip_dec_id(textureLoad(sdf_mv, vec3i(o + round(l)), 0).g)); held = true;
      if (sdf_movers_solid || su.mv_n.w == 0u) { return r; }
    }
    if (e == CLIP_EMPTY) { far = su.clip.w * c.x; }
  }
  var lamp = vec2f(1e9, -1.);
  for (var i = 0u; i < 16u; i++) {
    if (i >= su.mv_n.y) { break; }
    let S = su.mv[5u * i + 3u]; let M = su.mv[5u * i + 4u]; let ds = length(p - S.xyz) - S.w;
    if (S.w < 0.) { continue; }
    if (M.z != 0.) { if (!sdf_movers_solid && ds < lamp.x) { lamp = vec2f(ds, M.y); } }
    else if (!held && ds < r.x) { r = vec2f(ds, M.y); }
  }
  // (inside a sphere too, where the mover's box stays clear of the brick)
  return op_u(vec2f(max(r.x, far), r.y), lamp);
}
// whether the moving surface of material id at p is a skinned mesh's: one of its bodies has the material (its first and
// how many follow: skin.rs), or is drawn with it (the G-buffer's: the first and the last), and p in its sphere
fn on_skin(p: vec3f, id: f32) -> bool {
  var on = false;
  for (var i = su.mv_n.x; i < su.mv_n.y; i++) {
    let S = su.mv[5u * i + 3u];
    let M = su.mv[5u * i + 4u];
    let drawn = su.mv[5u * i].xy; let own = id > M.y - .5 && id < M.y + M.x + .5;
    if ((own || (id > drawn.x - .5 && id < drawn.y + .5)) && length(p - S.xyz) < S.w + .05) { on = true; }
  }
  return on;
}
// The share of its material id's emission that a hit with normal n sends: all of it, but on a skinned body's bone the
// share of the side it is on, for a bone's glow faces the way its strips do (skin.rs glow)
fn glow_share(id: f32, n: vec3f) -> f32 {
  let k = u32(max(id, 0.) + .5); let i = k - su.mv_n.z; if (su.mv_n.z == 0u || k < su.mv_n.z || i >= 192u) { return 1.; }
  return max(dot(su.glow[i].xyz, n) + su.glow[i].w, 0.);
}
// Whether a ray along rd that meets a surface of material id can meet its glow: not from behind where all of it faces one
// way (a lamp's underside). Along the edge of such a face the voxels hold its id beside the plain sides too.
fn glow_faces(id: f32, rd: vec3f) -> bool { return dot(mesh_facing(u32(max(id, 0.) + .5)), rd) <= 0.; }
// Whether a material's emission is all emitters' (hit.wgsl)
fn glow_listed(id: f32) -> bool {
  if (lvl.bmax.w <= 0.) { return false; }
  return mesh_glow(id) == GLOW_SOLIDS;
}
// the dynamic part: the movers in the clipmap and scene_dynamic's other objects
fn clip_dyn(p: vec3f) -> vec2f { return clip_dyn_l(p, clip_level(p)); }
// clip_dyn given p's window level L: a point whose static and dynamic parts are both read finds its level once
fn clip_dyn_l(p: vec3f, L: i32) -> vec2f { sdf_in_map = true; let r = op_u(clip_mv(p, L), scene_dynamic(p)); sdf_in_map = false; return r; }
// The field at a point: its static and dynamic (distance, material id), and the level the static part was read at
struct FieldAt { s: vec2f, d: vec2f, lv: i32 }
fn field_at(p: vec3f) -> FieldAt {
  let L = clip_level(p); var lv: i32;
  let s = clip_static(p, L, &lv);
  return FieldAt(s, clip_dyn_l(p, L), lv);
}
// Material id at a ray hit p (f: the field there), for a ray along rd, from the level lv voxels. Where two surfaces lie closer than the
// field resolves (an object resting on a surface), the voxels between them hold both, and the ray that met the floor
// under the object would take the object's own material. So the id is the nearest voxel's among those whose own
// surface faces the ray: the field's slope along rd at the voxel, from its neighbours of the same id (the distance to
// one surface, smooth across the gap), is negative.
// slope of the distance at voxel v (d, id) along an axis, from its neighbours a (+) and z (-) of the same id
fn same_slope(v: vec2f, a: vec2f, z: vec2f) -> f32 {
  if (a.y == v.y && z.y == v.y) { return .5 * (a.x - z.x); }
  if (a.y == v.y) { return a.x - v.x; }
  if (z.y == v.y) { return v.x - z.x; }
  return 0.;
}
fn hit_id(p: vec3f, rd: vec3f, f: FieldAt) -> f32 {
  if (f.d.x < f.s.x) { return f.d.y; }
  let lv = f.lv; if (lv < 0) { return 0.; }
  let b = vec3i(floor(p / su.clip_lv[lv].x - .5));
  var best = 1e9; var id = -1.; var bd = 1e9; var idn = 0.;
  for (var j = 0; j < 8; j++) {
    let c = b + vec3i(j & 1, (j >> 1) & 1, j >> 2); let v = clip_vox(lv, c);
    if (v.y < 0.) { continue; }
    if (abs(v.x) < bd) { bd = abs(v.x); idn = v.y; }
    if (abs(v.x) >= best) { continue; }
    let ex = vec3i(1, 0, 0); let ey = vec3i(0, 1, 0); let ez = vec3i(0, 0, 1);
    let s = rd.x * same_slope(v, clip_vox(lv, c + ex), clip_vox(lv, c - ex)) + rd.y * same_slope(v, clip_vox(lv, c + ey), clip_vox(lv, c - ey))
          + rd.z * same_slope(v, clip_vox(lv, c + ez), clip_vox(lv, c - ez));
    if (s < 0.) { best = abs(v.x); id = v.y; }
  }
  return select(idn, id, id >= 0.);
}
fn mesh_material(id: f32) -> Material {
  let m = mesh_mat(u32(id + .5));
  return table_material(m.alb_rough, m.em_metal);
}
fn map(p: vec3f) -> vec2f { let f = field_at(p); return op_u(f.s, f.d); }
fn map_d(p: vec3f) -> f32 { let L = clip_level(p); var h: f32; var lv: i32; return min(clip_dh_l(p, L, &h, &lv), clip_dyn_l(p, L).x); }
fn calc_n(p: vec3f) -> vec3f { return hit_normal(p, 0., -1.); }
// The field's normal at p by central differences, given the static and dynamic distances ds, dd there: where the dynamic
// field (1-Lipschitz) clears the stencil, min(static, dynamic) = static at every tap, and only the static field is read.
// The centre (its voxel size sets the step) and the six taps share one call site of the field: compilers inline every
// call, and copies of the field read make up most of the compile time of a shader that shades hits.
fn hit_normal(p: vec3f, ds: f32, dd: f32) -> vec3f {
  var e = 0.; var still = false; var g = vec3f(0.);
  for (var i = -1; i < 6; i++) {
    let ax = select(vec3f(0.), vec3f(1.), vec3i(i >> 1u) == vec3i(0, 1, 2)); let s = select(1., -1., (i & 1) == 1);
    let q = p + ax * (s * e);
    let L = clip_level(q); var h: f32; var lv: i32; var d = clip_dh_l(q, L, &h, &lv);
    if (i < 0) { e = max(.002, .35 * h); still = dd > ds + 2.5 * e; continue; }
    if (!still) { d = min(d, clip_dyn_l(q, L).x); }
    g += ax * (s * d);
  }
  return grad_dir(g);
}
// Sphere tracing; running out of steps is a hit. Grazing rays: near-surface steps are floored at 1/8 of the local
// clip level's voxel. Steps are over-relaxed (TRACE_RELAX times the distance): where a longer step's empty ball
// doesn't reach back to where the plain step would have landed, the march goes back there and steps plainly from
// then on, and a step past tmax is plain, so no surface is stepped over that plain steps would meet. scene_dynamic is
// re-evaluated only when its 1-Lipschitz lower bound (value at t_e less the distance from it) drops to the static
// distance; above it min(static, dynamic) = static exactly (VSKIP 8192: at every step)
const TRACE_RELAX: f32 = 1.5;
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
  var s = trace_start(tmin); return trace_run(ro, rd, tmax, 192, &s);
}
// A march that can pause: trace_run takes at most n steps more and gives trace's result, or TRACE_PAUSED.
struct Trace { t: f32, dyn: f32, t_e: f32, w: f32, sp: f32, spp: f32, i: i32 }
const TRACE_PAUSED: f32 = -2.;
fn trace_start(tmin: f32) -> Trace { return Trace(tmin, -1e9, tmin, TRACE_RELAX, 0., 0., 0); }
fn trace_run(ro: vec3f, rd: vec3f, tmax: f32, n: i32, s: ptr<function, Trace>) -> f32 {
  var t = (*s).t; var dyn = (*s).dyn; var t_e = (*s).t_e;
  var w = (*s).w; var sp = (*s).sp; var spp = (*s).spp;   // the relaxation; the last step's length and plain length
  let i1 = min((*s).i + n, 192);
  for (var i = (*s).i; i < i1; i++) {
    let q = ro + rd * t; let L = clip_level(q); var h: f32; var lv: i32; var d = clip_dh_l(q, L, &h, &lv);
    if ((VSKIP & 8192u) != 0u || dyn - abs(t - t_e) <= d) {
      dyn = clip_dyn_l(q, L).x; t_e = t; d = min(d, dyn);
    }
    if (sp > spp && spp + d < sp) { t += spp - sp; w = 1.; sp = spp; continue; }
    if (d < max(.002, g_cone * t)) { return t; }
    spp = max(d, min(.125 * h, d * 4.)); sp = max(w * d, spp);
    if (t + sp > tmax) { sp = spp; }
    t += sp; if (t > tmax) { return -1.; }
  }
  if (i1 >= 192) { return t; }
  *s = Trace(t, dyn, t_e, w, sp, spp, i1); return TRACE_PAUSED;
}

// Soft-shadow helpers: static distance without its material id, dynamic (d, id), and how
// far the long open-space steps may trust the distance.
fn shadow_static_d(p: vec3f) -> f32 { return clip_d(p); }
// The shadow march (lookup.wgsl soft_shadow_cone) finds a point's level once and reads its parts there.
// march_level: the level of p; on the ray (p = o + r t) it keeps sp, the stretch of t (xy) over which its last level (z)
// holds (clip_span), and within it takes that level.
fn march_level(p: vec3f, o: vec3f, r: vec3f, t: f32, on_ray: bool, sp: ptr<function, vec3f>) -> i32 {
  if (on_ray && t > (*sp).x && t < (*sp).y) { return i32((*sp).z); }
  let L = clip_level(p);
  if (on_ray) { *sp = vec3f(clip_span(L, o, r, t), f32(L)); }
  return L;
}
// how far apart samples may lie at level L (SH_WALL: none jumps a solid), and the level where that is as far as f, L at least
fn march_wall(L: i32) -> f32 { return .75 * su.clip_lv[max(L, 0)].x; }
fn march_coarser(L: i32, f: f32) -> i32 {
  return select(min(max(L, i32(ceil(log2(f / march_wall(0))))), i32(su.clip.x) - 1), L, L < 0);
}
fn march_static(p: vec3f, L: i32) -> f32 { var h: f32; var lv: i32; return clip_dh_l(p, L, &h, &lv); }
// a shadow march's: the moving objects that occlude
fn march_dyn(p: vec3f, L: i32) -> vec2f { sdf_movers_solid = true; let r = clip_dyn_l(p, L); sdf_movers_solid = false; return r; }
// a pixel's shadow march's: within two voxels of a mover from the thin movers' own fields
fn march_dyn_px(p: vec3f, L: i32) -> vec2f {
  let r = march_dyn(p, L);
  if (!MOVER_FINE || r.x >= 2. * su.clip_lv[max(L, 0)].x) { return r; }
  return mover_fine(p, r);
}
fn shadow_dyn_px(p: vec3f) -> vec2f { return march_dyn_px(p, clip_level(p)); }
// how far a shadow ray that starts inside solid goes on before it counts as blocked, at window level L: .7 of a voxel. A
// longer step loses more of the shadow inside recesses, a shorter one leaves more of the field's margin dark.
fn march_skip(L: i32) -> f32 { return .7 * su.clip_lv[max(L, 0)].x; }
// march_skip for rays from around p: what lies nearer may be skipped, so it proves none of them blocked
fn start_skip(p: vec3f) -> f32 { return march_skip(clip_level(p)); }
// by how much the field may place a surface at p nearer to a shadow ray: half a slab, for a solid thinner than SHELL voxels is
// widened to that about its middle (a lamp's flat housing under a ceiling)
fn shadow_slack(p: vec3f) -> f32 { return .5 * SHELL * su.clip_lv[max(clip_level(p), 0)].x; }
const SH_LIP: f32 = 1.;   // every read bounds the distance from below
fn shadow_dyn(p: vec3f) -> vec2f { return clip_dyn(p); }
// material id of the static surface (soft_shadow: only asked when the dynamic part is provably farther)
// (0 where p's brick has no slot or none of its instances may be a light: then id 0 is none, clipmap.rs LIGHT)
fn shadow_static_id(p: vec3f) -> f32 { return shadow_static_id_d(p, clip_d(p)); }
// the same where the static distance d at p is known: one page read (the one the distance read made) and its voxels
fn shadow_static_id_d(p: vec3f, d: f32) -> f32 { return march_static_id(p, clip_level(p), d); }
fn march_static_id(p: vec3f, L: i32, d: f32) -> f32 {
  if (L < 0) { return 0.; }
  let a = clip_fill(p, L, 0);
  if (d > 2. * su.clip_lv[a.L].x) { return 0.; }
  if (a.e >= CLIP_NO_SLOT || (a.e & CLIP_LIGHT) == 0u) { return 0.; }
  return clip_id_a(a);
}

// The static part of map() (d, id).
fn map_static(p: vec3f) -> vec2f { return sdf_baked(p); }
// whether a skinned mesh's body holds the probe at p now (its irradiance's own word on that is as old as its last update)
fn body_holds(p: vec3f) -> bool {
  for (var i = su.mv_n.x; i < su.mv_n.y; i++) {
    let S = su.mv[5u * i + 3u];
    if (length(p - S.xyz) < S.w) { return clip_mv(p, clip_level(p)).x < .002; }
  }
  return false;
}
