// Per-mesh sparse-brick fields + mesh movers evaluated directly
// (sdf_mesh_movers). Group-0 bindings 15-17 (1×1 dummies when the scene has no fields).
struct SdfU {
  clip_lv: array<vec4f, 8>,   // clipmap level: voxel h, window origin (world voxels)
  clip: vec4f,                // levels, cap (voxels), movers in the clipmap (1/0), -
  f_off: vec4i,               // data offsets (vec4 units): instances, fields, material map, indirection
  f_pool: vec4f,              // 1 / pool dims (texels), PY (pool bricks along y)
  mv_n: vec4u,                // mesh movers, first skin segment (movers [y, x) are a skinned mesh's segments), the
                              // segments' largest offset from the skinned mesh (f32 bits)
  skin_o: vec4f,              // skin volume: world corner, voxel size (0: no skin)
  skin_n: vec4f,              // skin volume: voxels per axis, the skin's material
  mv: array<vec4f, 160>,      // per mover: local-from-world rows (3), (world centre, bounding-sphere radius of the triangles; < 0 = off), (field, material, 1 if a direct light, how far any of its points moved since the last frame: 0 if it didn't)
}
@group(0) @binding(15) var<uniform> su: SdfU;
@group(0) @binding(16) var f_pool: texture_3d<f32>;               // RG8: distance (unorm over ±ENC·h), local material
@group(0) @binding(17) var<storage, read> f_data: array<vec4f>;
@group(0) @binding(19) var skin_vol: texture_3d<f32>;            // R: the skin segments' distance (skin_vol.wgsl)

const F_BR: f32 = 7.;
// corner lattice of a single-bake field (c.z = first corner, in floats): |d| trilinear at lattice point g / F_BR
fn field_corner(e: i32) -> f32 { return f_data[e >> 2][e & 3]; }
fn field_corners(c0: i32, nb: vec3i, gb: vec3f) -> f32 {
  let i = min(vec3i(gb), nb - 1); let t = gb - vec3f(i);
  let n0 = nb.x + 1; let n01 = n0 * (nb.y + 1); let e = c0 + i.x + n0 * i.y + n01 * i.z;
  let z0 = mix(mix(field_corner(e), field_corner(e + 1), t.x), mix(field_corner(e + n0), field_corner(e + n0 + 1), t.x), t.y);
  let z1 = mix(mix(field_corner(e + n01), field_corner(e + n01 + 1), t.x), mix(field_corner(e + n01 + n0), field_corner(e + n01 + n0 + 1), t.x), t.y);
  return mix(z0, z1, t.z);
}
// field f at local q -> distance; mc = (pool texel of the nearest sample (x < 0: far brick), material base)
fn field_d(f: i32, q: vec3f, mc: ptr<function, vec4i>) -> f32 {
  let fo = su.f_off.y + 3 * f; let a = f_data[fo]; let b = f_data[fo + 1]; let c = f_data[fo + 2];
  let h = a.w; let nb = vec3i(b.xyz); let ext = vec3f(nb) * (F_BR * h);
  let l = clamp(q - a.xyz, vec3f(0.), ext); let o = length(q - a.xyz - l);
  let g = l / h; let bi = min(vec3i(g * (1. / F_BR)), nb - 1);
  let e = i32(b.w) + bi.x + nb.x * (bi.y + nb.y * bi.z);
  let ie = f_data[su.f_off.w + (e >> 1)];
  let en = select(ie.zw, ie.xy, (e & 1) == 0);
  var d: f32;
  if (en.x < 0.) {
    d = en.y; *mc = vec4i(-1, 0, 0, i32(c.x));
    if (c.z >= 0.) { d = sign(d) * max(abs(d), field_corners(i32(c.z), nb, g / F_BR)); }
  } else {
    let pb = i32(en.x); let py = i32(su.f_pool.w);
    let base = vec3i(pb & 63, (pb >> 6) % py, pb / (64 * py)) * 8;
    let lf = g - vec3f(bi * 7);
    d = (textureSampleLevel(f_pool, sdf_samp, (vec3f(base) + lf + .5) * su.f_pool.xyz, 0.).r * 2. - 1.) * c.y;
    *mc = vec4i(base + vec3i(lf + .5), i32(c.x));
    // past the encoded range (±ENC·h) the sample is clamped: the corner lattice holds the distance
    if (c.z >= 0. && abs(d) > .98 * c.y) { d = sign(d) * max(abs(d), field_corners(i32(c.z), nb, g / F_BR)); }
  }
  return select(d, max(o, abs(d) - o), o > 0.);
}
fn field_mat(mc: vec4i) -> f32 {
  var li = 0;
  if (mc.x >= 0) { li = i32(textureLoad(f_pool, mc.xyz, 0).g * 255. + .5); }
  let k = mc.w + li; return f_data[su.f_off.z + (k >> 2)][k & 3];
}
// instance i: local point q, returns its field
fn inst_local(i: i32, p: vec3f, q: ptr<function, vec3f>) -> i32 {
  let o = su.f_off.x + 4 * i; let r0 = f_data[o]; let r1 = f_data[o + 1]; let r2 = f_data[o + 2];
  *q = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
  return i32(f_data[o + 3].x);
}

// Mesh movers, evaluated directly from their fields (scene WGSL calls this in scene_dynamic). In clipmap mode
// with movers in the clipmap, map() sets sdf_in_map so they are not counted twice. The rigid movers (at most 8) come
// first; the scene's skinned meshes, when it has any (SKIN, set per scene by solver.rs), are rigid segments after them,
// read through the skin volume (sdf_skin).
var<private> sdf_in_map: bool = false;
const SKIN: bool = false;
// sdf_movers_solid: only the movers that occlude (not the direct lights, which shadow marches step through)
var<private> sdf_movers_solid: bool = false;
// sdf_rigid_only: only the rigid movers (not the skin segments)
var<private> sdf_rigid_only: bool = false;
fn sdf_mesh_movers(p: vec3f) -> vec2f {
  var r = vec2f(1e9, -1.);
  if (sdf_in_map && su.clip.z != 0.) { return r; }
  for (var i = 0u; i < 8u; i++) {
    if (i >= su.mv_n.y) { break; }
    let S = su.mv[5u * i + 3u]; let M = su.mv[5u * i + 4u];
    if (S.w < 0. || (sdf_movers_solid && M.z != 0.)) { continue; }
    let ds = length(p - S.xyz) - S.w;
    if (ds > .25) { if (ds < r.x) { r = vec2f(ds, M.y); } continue; }  // fields.rs REACH: the field box covers the rest
    let r0 = su.mv[5u * i]; let r1 = su.mv[5u * i + 1u]; let r2 = su.mv[5u * i + 2u];
    let q = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
    var mc: vec4i; let d = field_d(i32(M.x), q, &mc);
    if (d < r.x) { r = vec2f(d, M.y); }
  }
  if (SKIN && !sdf_rigid_only) { sdf_skin(p, &r); }
  return r;
}

// Skin segment i at p into r = (distance, material) (skin_vol.wgsl evaluates every segment at the skin volume's
// voxels): three nested lower bounds, cheapest first, each standing in for the next beyond a band and blended into it
// across the band, so the result is continuous: the segment's bounding sphere (beyond 2·SKIN_SPHERE), the distance to
// its field box (beyond 2·SKIN_BAND), and the field (field_d). A jump in a distance shows in soft shadows and the near
// field as contour lines.
const SKIN_SPHERE: f32 = .25;
const SKIN_BAND: f32 = .125;
// distance from a local point to field f's box (0 inside)
fn field_box(f: i32, q: vec3f) -> f32 {
  let fo = su.f_off.y + 3 * f; let a = f_data[fo]; let b = f_data[fo + 1];
  let ext = vec3f(b.xyz) * (F_BR * a.w);
  return length(q - a.xyz - clamp(q - a.xyz, vec3f(0.), ext));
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
    if (o < 2. * SKIN_BAND) { var mc: vec4i; b = mix(field_d(i32(M.x), q, &mc), o, clamp(o / SKIN_BAND - 1., 0., 1.)); }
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
