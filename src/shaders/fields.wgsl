// Per-mesh fields (fields.rs), read by the clipmap's composite (clip_composite.wgsl) and for mesh movers
// (sdf_mesh_movers). Group-0 bindings 15-17 (1×1 dummies when the scene has no fields).
struct SdfU {
  clip_lv: array<vec4f, 8>,   // clipmap level: voxel h, window origin (world voxels, a multiple of the brick)
  clip: vec4f,                // levels, bricks per window axis, movers in the clipmap (1/0), cap (voxels)
  clip_pool: vec4f,           // brick pool (sdf_clip.wgsl): 1 / texels per axis
  clip_dense: vec4f,          // dense samples (sdf_clip.wgsl): 1 / texels per axis, samples per window axis
  f_off: vec4i,               // data offsets (vec4 units): instances, fields; the brick pool's slots along x, y
  f_pool: vec4f,              // 1 / brick pool dims (texels)
  mv_n: vec4u,                // mesh movers, first skin segment (movers [y, x) are a skinned mesh's segments), the
                              // segments' largest offset from the skinned mesh (f32 bits), 1 if a rigid mover is a
                              // direct light
  skin_o: vec4f,              // skin volume: world corner, voxel size (0: no skin)
  skin_n: vec4f,              // skin volume: voxels per axis, the skin's material
  mv: array<vec4f, 160>,      // per mover: local-from-world rows (3), (world centre, bounding-sphere radius of the triangles; < 0 = off), (field, material, 1 if a direct light, how far any of its points moved since the last frame: 0 if it didn't)
}
@group(0) @binding(15) var<uniform> su: SdfU;
@group(0) @binding(16) var f_pool: texture_3d<f32>;               // field brick pool, RG8Unorm: distance, palette index
@group(0) @binding(17) var<storage, read> f_data: array<vec4f>;
@group(0) @binding(19) var skin_vol: texture_3d<f32>;            // R: the skin segments' distance (skin_vol.wgsl)

// Per-mesh fields (fields.rs): levels of sparse bricks of 8³ cells (voxel h·2^k), each brick in a narrow band of the
// surface a slot of 9³ texels in the brick pool (signed distance over ±the level's range), in pages of 8³ bricks. A
// read starts at a level (its mip) and takes the first level from there that stores the point and reads below its
// band's edge, with the sign of the first level read; the coarsest stores every brick and is always resident. Per field
// FH vec4s of f_data (fields.rs gpu_data): a = (samples' corner, voxel h), b = (mesh bounds lo, first level record),
// c = (mesh bounds hi, levels), d = (level-0 samples per axis, palette element); a level record = (its page
// directory's element, range, empty-brick floor, the blocks' element). A directory entry: -1 / -2 the page is wholly
// empty outside / inside, -3 not resident (field_pool.rs: the read goes on to the next level), else its block: per
// brick its slot, -1 or -2.
const FH: i32 = 4;
fn f_elem(i: i32) -> f32 { return f_data[i >> 2u][i & 3]; }
// slot s's corner texel in the pool
fn f_slot(s: i32) -> vec3f {
  let px = su.f_off.z; let py = su.f_off.w;
  return vec3f(f32(s % px), f32((s / px) % py), f32(s / (px * py))) * 9.;
}
// slot s's distance channel at t (0 ..= 8 per axis; one filtered read); mc = the nearest texel, palette element
fn f_read(s: i32, t: vec3f, pal: f32, mc: ptr<function, vec4i>) -> f32 {
  let so = f_slot(s);
  *mc = vec4i(vec3i(so + t + .5), i32(pal));
  return textureSampleLevel(f_pool, sdf_samp, (so + t + .5) * su.f_pool.xyz, 0.).r;
}
// the entry of level record L (bricks nb) at g (its sample units, within its samples): a slot, -1 / -2 empty outside /
// inside, -3 not resident
fn f_entry(L: vec4f, nb: vec3i, g: vec3f, bi: ptr<function, vec3i>) -> f32 {
  *bi = min(vec3i(g / 8.), nb - 1);
  let np = (nb + 7) / 8; let pg = *bi / 8; let lb = *bi % 8;
  let d = f_elem(i32(L.x) + pg.x + np.x * (pg.y + np.y * pg.z));
  if (d < 0.) { return d; }
  return f_elem(i32(L.w) + 512 * i32(d) + lb.x + 8 * (lb.y + 8 * lb.z));
}
// read d at l, the samples' box point nearest the query (o away): beyond the box max(o, |d| - o), and a positive
// distance at least om, the distance to the mesh's bounds (no triangle lies outside them). Lower bounds, continuous.
fn f_bound(d: f32, o: f32, om: f32) -> f32 {
  let e = select(d, max(o, abs(d) - o), o > 0.);
  return select(e, max(e, om), e > 0.);
}
// field f at local q from level mip -> distance; mc = the nearest texel and palette of the first level stored there
// (field_mat). Trilinear between samples, and beyond them f_bound.
fn field_d(f: i32, q: vec3f, mip: i32, mc: ptr<function, vec4i>) -> f32 {
  let fo = su.f_off.y + FH * f;
  let a = f_data[fo]; let b = f_data[fo + 1]; let c = f_data[fo + 2]; let dd = f_data[fo + 3];
  let g = (q - a.xyz) / a.w - .5;
  let l = clamp(g, vec3f(0.), dd.xyz - 1.); let o = length(g - l) * a.w;
  let om = length(q - clamp(q, b.xyz, c.xyz));
  let nb = vec3i(dd.xyz - 1.) / 8;
  let lv = i32(b.w); let nl = i32(c.w);
  let p = (l + .5) * a.w;
  var s = 0.; var lo = 0.; var bi: vec3i; var got = false;
  for (var k = min(mip, nl - 1); k < nl; k++) {
    let L = f_data[lv + k];
    let hk = a.w * exp2(f32(k));
    let nk = (nb + ((1 << u32(k)) - 1)) >> vec3u(u32(k));
    let gk = p / hk - .5;
    let lk = clamp(gk, vec3f(0.), vec3f(nk * 8));
    let ek = f_entry(L, nk, lk, &bi);
    if (ek >= 0.) {
      var mk: vec4i;
      let v = (f_read(i32(ek), lk - vec3f(bi * 8), dd.w, &mk) * 2. - 1.) * L.y;
      if (s == 0.) { s = select(-1., 1., v >= 0.); }
      if (!got) { *mc = mk; got = true; }
      lo = max(lo, abs(v) - length(gk - lk) * hk);
      // below the band's edge no sample of the read is clamped: the distance
      if (abs(v) < L.y - 1.7320508 * hk) { break; }
    } else if (ek > -2.5) {
      if (s == 0.) { s = select(-1., 1., ek > -1.5); }
      lo = max(lo, L.z);
    }
  }
  return f_bound(s * lo, o, om);
}
fn field_mat(mc: vec4i) -> f32 { return f_elem(mc.w + i32(round(textureLoad(f_pool, mc.xyz, 0).g * 255.))); }
// instance i: local point q, returns its field; mover: a dynamic instance (its field read from level 0)
fn inst_local(i: i32, p: vec3f, q: ptr<function, vec3f>, mover: ptr<function, bool>) -> i32 {
  let o = su.f_off.x + 4 * i; let r0 = f_data[o]; let r1 = f_data[o + 1]; let r2 = f_data[o + 2];
  *q = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
  let e = f_data[o + 3];
  *mover = e.y != 0.;
  return i32(e.x);
}

// Mesh movers, evaluated directly from their fields (scene WGSL calls this in scene_dynamic). With the rigid
// movers in the clipmap, the clipmap provider (sdf_clip.wgsl clip_dyn) sets sdf_in_map: it reads them there. The rigid
// movers (at most 8) come first; the scene's skinned meshes, when it has any, are rigid segments after them, read
// through the skin volume (sdf_skin, which returns at once without one).
var<private> sdf_in_map: bool = false;
// sdf_movers_solid: only the movers that occlude (not the direct lights, which shadow marches step through)
var<private> sdf_movers_solid: bool = false;
// sdf_rigid_only: only the rigid movers (not the skin segments)
var<private> sdf_rigid_only: bool = false;
fn sdf_mesh_movers(p: vec3f) -> vec2f {
  var r = vec2f(1e9, -1.);
  // rigid movers in the clipmap are already in map()'s static part; the skin never is
  let n_rigid = select(su.mv_n.y, 0u, sdf_in_map && su.clip.z != 0.);
  for (var i = 0u; i < 8u; i++) {
    if (i >= n_rigid) { break; }
    let S = su.mv[5u * i + 3u]; let M = su.mv[5u * i + 4u];
    if (S.w < 0. || (sdf_movers_solid && M.z != 0.)) { continue; }
    let ds = length(p - S.xyz) - S.w;
    if (ds > .25) { if (ds < r.x) { r = vec2f(ds, M.y); } continue; }  // fields.rs REACH: the field box covers the rest
    let r0 = su.mv[5u * i]; let r1 = su.mv[5u * i + 1u]; let r2 = su.mv[5u * i + 2u];
    let q = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
    var mc: vec4i; let d = field_d(i32(M.x), q, 0, &mc);
    if (d < r.x) { r = vec2f(d, M.y); }
  }
  if (!sdf_rigid_only) { sdf_skin(p, &r); }
  return r;
}

// Skin segment i at p into r = (distance, material) (skin_vol.wgsl evaluates every segment at the skin volume's
// voxels): three nested lower bounds, cheapest first, each standing in for the next beyond a band and blended into it
// across the band, so the result is continuous: the segment's bounding sphere (beyond 2·SKIN_SPHERE), the distance to
// its field box (beyond 2·SKIN_BAND), and the field (field_d). A jump in a distance shows in soft shadows and the near
// field as contour lines.
const SKIN_SPHERE: f32 = .25;
const SKIN_BAND: f32 = .125;
// distance from a local point to field f's mesh bounds (0 inside)
fn field_box(f: i32, q: vec3f) -> f32 {
  let fo = su.f_off.y + FH * f; let b = f_data[fo + 1]; let c = f_data[fo + 2];
  return length(q - clamp(q, b.xyz, c.xyz));
}
fn skin_segment(i: u32, p: vec3f, r: ptr<function, vec2f>) {
  let S = su.mv[5u * i + 3u];
  if (S.w < 0.) { return; }
  let ds = length(p - S.xyz) - S.w;
  if (ds >= (*r).x) { return; }
  let M = su.mv[5u * i + 4u];
  var d = ds;
  if (ds < 2. * SKIN_SPHERE) {
    let r0 = su.mv[5u * i]; let r1 = su.mv[5u * i + 1u]; let r2 = su.mv[5u * i + 2u];
    let q = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
    let o = field_box(i32(M.x), q);
    var b = o;
    if (o < 2. * SKIN_BAND) { var mc: vec4i; b = mix(field_d(i32(M.x), q, 0, &mc), o, clamp(o / SKIN_BAND - 1., 0., 1.)); }
    d = mix(b, ds, clamp(ds / SKIN_SPHERE - 1., 0., 1.));
  }
  if (d < (*r).x) { *r = vec2f(d, M.y); }
}
// The skin segments' distance, from the skin volume: trilinear inside the box of its voxel centres, and outside it
// max(o, d(l) - o) at the box point l nearest p (o = |p - l|): the segments lie inside the box, and the distance is
// 1-Lipschitz. Continuous, one texture read.
fn sdf_skin(p: vec3f, r: ptr<function, vec2f>) {
  let v = su.skin_o.w; if (v <= 0.) { return; }
  let n = su.skin_n.xyz; let g = (p - su.skin_o.xyz) / v;
  let l = clamp(g, vec3f(.5), n - .5); let o = length(g - l) * v;
  let d = max(o, textureSampleLevel(skin_vol, sdf_samp, l / n, 0.).r - o);
  if (d < (*r).x) { *r = vec2f(d, su.skin_n.w); }
}
