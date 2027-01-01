// Path-traced ground-truth reference. Progressive unidirectional path tracer
// over the TRUE scene geometry, independent of the solver and of every real-time acceleration structure:
//  - Analytic geometry: sphere tracing the exact scene_static ∪ scene_dynamic of the scene WGSL (never the clipmap
//    or the per-mesh fields; the shader is assembled without an SDF provider, see reference.rs).
//  - Mesh scenes: the glTF triangles and the mesh movers' triangles (at their current pose) through exact BVHs
//    (ref_bvh.rs); scene_static's sdf_baked() and scene_dynamic's sdf_mesh_movers() are empty here. Shading normals
//    and two-sidedness as the raster G-buffer (raster.wgsl); alpha-masked materials are tested against the
//    base-colour texture on every ray; textured base colour replaces material()'s average albedo at every hit
//    (with textures on, ru.tex; off: material()'s average everywhere, as the viewer's primary pixels).
// Conventions match the viewer:
//  - Lambert where the material has no specular lobe (rf_gloss 0): f = alb/π.
//  - Otherwise rf_gloss times GGX (alpha = rough², min .003), Schlick-GGX visibility (k = alpha/2), Schlick F with
//    F0 = mix(.04, alb, metal), plus a diffuse lobe kd/π with kd = alb·(1-metal)·(1 - spec·(.04·A + B)) (split-sum fit).
//    The GGX term carries the energy of multiple scattering between microfacets, as Cycles' multiscatter GGX keeps
//    it: × 1 + F0 (1 / (A + B) - 1), A + B the single-scattering lobe's directional albedo (rf_ggx_albedo).
//  - A clear coat adds a GGX lobe of F0 .04; all under it, emission too, loses the coat's directional albedo toward V.
//  - Everything that defines the image is in this file (or the scene's own WGSL): the cache key is the tracer's
//    reachable code (reference.rs), so the viewer's shading code (common.wgsl) never re-traces a reference.
//  - Emissive geometry is hit by rays (at max depth 1, past the first vertex only sampled lights': reference.rs). Sun (delta) and sphere lights use next-event estimation with hard shadow rays;
//    sphere lights hit by BSDF rays (is_direct_light ids that rf_find_light places on a sphere) are MIS-weighted
//    (power heuristic) against cone sampling. Rectangle lights are reached by BSDF rays only.
//  - Running mean of linear radiance per pixel in `acc` (rgb = mean, a = sample count), one band of rows per dispatch.
struct RefU {
  res: vec2u, row0: u32, rows: u32,
  seed: u32, max_depth: i32, rr_depth: i32, jitter: u32,
  t_max: f32, tex: u32, _p1: f32, _p2: f32,
}
const RF_MAXMV: u32 = 32u;
struct RefG {
  mesh: vec4u,                      // has static mesh, mesh materials, -, mesh movers
  offs: vec4u,                      // geo offsets: material table, static BVH nodes, static triangles
  mv: array<vec4f, 128>,            // per mover: local-from-world rows (3), (node off bits, tri off bits, on, material id)
}
@group(1) @binding(0) var<storage, read_write> acc: array<vec4f>;
@group(1) @binding(1) var<uniform> ru: RefU;
@group(1) @binding(2) var<storage, read> geo: array<vec4f>;
@group(1) @binding(3) var<uniform> rg: RefG;
@group(1) @binding(5) var rf_samp: sampler;
// base-colour textures by size (raster.rs TEX_BUCKETS; material table: layer, cutoff, bucket)
@group(1) @binding(6) var rf_t0: texture_2d_array<f32>;
@group(1) @binding(7) var rf_t1: texture_2d_array<f32>;
@group(1) @binding(8) var rf_t2: texture_2d_array<f32>;
@group(1) @binding(9) var rf_t3: texture_2d_array<f32>;
@group(1) @binding(10) var rf_t4: texture_2d_array<f32>;
@group(1) @binding(11) var rf_t5: texture_2d_array<f32>;
@group(1) @binding(12) var rf_t6: texture_2d_array<f32>;
@group(1) @binding(13) var rf_t7: texture_2d_array<f32>;

const RF_PI: f32 = 3.14159265;
const RF_STEPS: i32 = 384;
const RF_MAXD: i32 = 1024;   // = reference.rs MAX_DEPTH (paths end by Russian roulette)
const RF_EPS: f32 = .002;          // sphere-tracing hit threshold (as the viewer's exact primary rays)

var<private> rf_s: u32;
var<private> rf_cone: f32;          // primary rays: pixel spread angle (texture LOD)
fn rf_pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rf_rnd() -> f32 { rf_s = rf_pcg(rf_s); return f32(rf_s >> 8u) * (1. / 16777216.); }

fn rf_onb(n: vec3f, t: ptr<function, vec3f>, b: ptr<function, vec3f>) {
  let s = select(-1., 1., n.z >= 0.); let a = -1. / (s + n.z); let c = n.x * n.y * a;
  *t = vec3f(1. + s * n.x * n.x * a, s * c, -s * n.x); *b = vec3f(c, s + n.y * n.y * a, -n.y);
}

// ---- mesh-scene hooks the scene WGSL calls (no fields behind them: the triangles are traced below) ----
fn sdf_baked(p: vec3f) -> vec2f { return vec2f(1e9, -1.); }
fn sdf_mesh_movers(p: vec3f) -> vec2f { return vec2f(1e9, -1.); }
fn mesh_material(id: f32) -> Material {
  let m = mesh_mat(u32(id + .5));
  return table_material(m.alb_rough, m.em_metal);
}

// ---- exact analytic geometry ----
fn rf_map(p: vec3f) -> vec2f { return op_u(scene_static(p), scene_dynamic(p)); }
fn rf_normal(p: vec3f) -> vec3f {
  let e = vec2f(.002, 0.);
  return normalize(vec3f(rf_map(p + e.xyy).x - rf_map(p - e.xyy).x, rf_map(p + e.yxy).x - rf_map(p - e.yxy).x, rf_map(p + e.yyx).x - rf_map(p - e.yyx).x));
}
fn rf_march(ro: vec3f, rd: vec3f, tmax: f32, id: ptr<function, f32>) -> f32 {
  var t = 0.; *id = -1.;
  for (var i = 0; i < RF_STEPS; i++) {
    let h = rf_map(ro + rd * t);
    if (h.x < RF_EPS) { *id = h.y; return t; }
    t += h.x; if (t > tmax) { return -1.; }
  }
  let h = rf_map(ro + rd * t);                 // out of steps: accept a near-miss as a hit (grazing rays)
  if (h.x < .02) { *id = h.y; return t; }
  return -1.;
}

// ---- triangles ----
fn rf_oct(b: u32) -> vec3f {
  let e = unpack2x16snorm(b); var n = vec3f(e, 1. - abs(e.x) - abs(e.y));
  if (n.z < 0.) { n = vec3f((1. - abs(n.yx)) * select(vec2f(-1.), vec2f(1.), n.xy >= vec2f(0.)), n.z); }
  return normalize(n);
}
// base-colour texture LOD of a primary hit (ray cone of spread `cone` rad at distance t), as the raster's mip
// choice with anisotropic filtering: from the minor axis of the footprint, up to 8:1 anisotropy; for a texture of
// size 1 (rf_base adds log2 of the size). -1e9: no footprint (mip 0).
fn rf_lod(o: u32, t: f32, cone: f32, rd: vec3f) -> f32 {
  if (cone <= 0.) { return -1e9; }
  let A = geo[o]; let B = geo[o + 1u]; let C = geo[o + 2u]; let D = geo[o + 3u]; let E = geo[o + 4u];
  let u0 = vec2f(B.w, C.w); let d1 = vec2f(D.w, E.x) - u0; let d2 = E.yz - u0;
  let ta = abs(d1.x * d2.y - d2.x * d1.y);
  let cr = cross(B.xyz, C.xyz); let pa = length(cr);
  if (ta <= 0. || pa <= 0.) { return -1e9; }
  let c = abs(dot(cr / pa, rd));
  return .5 * log2(ta / pa) + log2(t * cone) + max(0., -log2(8. * c));
}
// base-colour texel of material table entry x (layer, cutoff, bucket) at uv, LOD lod1 for a texture of size 1
fn rf_base(x: vec4f, uv: vec2f, lod1: f32) -> vec4f {
  let l = max(i32(x.x), 0);
  switch (i32(x.z)) {
    case 1: { return textureSampleLevel(rf_t1, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t1).x)))); }
    case 2: { return textureSampleLevel(rf_t2, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t2).x)))); }
    case 3: { return textureSampleLevel(rf_t3, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t3).x)))); }
    case 4: { return textureSampleLevel(rf_t4, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t4).x)))); }
    case 5: { return textureSampleLevel(rf_t5, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t5).x)))); }
    case 6: { return textureSampleLevel(rf_t6, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t6).x)))); }
    case 7: { return textureSampleLevel(rf_t7, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t7).x)))); }
    default: { return textureSampleLevel(rf_t0, rf_samp, uv, l, max(0., lod1 + log2(f32(textureDimensions(rf_t0).x)))); }
  }
}
fn rf_uv(o: u32, u: f32, v: f32) -> vec2f {
  let B = geo[o + 1u]; let C = geo[o + 2u]; let D = geo[o + 3u]; let E = geo[o + 4u];
  return vec2f(B.w, C.w) * (1. - u - v) + vec2f(D.w, E.x) * u + E.yz * v;
}
// alpha mask (raster.wgsl fs): factor alpha × texture alpha below the cutoff = no surface
fn rf_cut(o: u32, m: u32, u: f32, v: f32, t: f32, cone: f32, rd: vec3f) -> bool {
  if (m >= rg.mesh.y) { return false; }
  let x = geo[rg.offs.x + 2u * m + 1u];
  if (x.y < 0.) { return false; }
  var a = geo[rg.offs.x + 2u * m].a;
  if (x.x >= 0.) { a *= rf_base(x, rf_uv(o, u, v), rf_lod(o, t, cone, rd)).a; }
  return a < x.y;
}

struct RfTri { t: f32, o: u32, u: f32, v: f32 }
// Closest (or, any_hit, any) triangle hit of one BVH (nodes at n0, triangles at t0) in (0, tmax).
fn rf_bvh(n0: u32, t0: u32, ro: vec3f, rd: vec3f, tmax: f32, any_hit: bool, cone: f32, h: ptr<function, RfTri>) -> bool {
  let inv = 1. / select(rd, select(vec3f(-1e-30), vec3f(1e-30), rd >= vec3f(0.)), abs(rd) < vec3f(1e-30));
  var best = tmax; var found = false;
  var stack: array<u32, 64>; var sp = 0u; var ni = 0u;
  for (var it = 0; it < 1000000; it++) {
    let a = geo[n0 + 2u * ni]; let b = geo[n0 + 2u * ni + 1u];
    let first = bitcast<u32>(a.w); let cnt = bitcast<u32>(b.w);
    var next = false;
    if (cnt == 0u) {
      let ca = geo[n0 + 2u * first]; let cb = geo[n0 + 2u * first + 1u];
      let da = geo[n0 + 2u * first + 2u]; let db = geo[n0 + 2u * first + 3u];
      let s0 = (ca.xyz - ro) * inv; let s1 = (cb.xyz - ro) * inv;
      let e0 = max(max(min(s0, s1).x, min(s0, s1).y), max(min(s0, s1).z, 0.));
      let x0 = min(min(max(s0, s1).x, max(s0, s1).y), min(max(s0, s1).z, best));
      let r0 = (da.xyz - ro) * inv; let r1 = (db.xyz - ro) * inv;
      let e1 = max(max(min(r0, r1).x, min(r0, r1).y), max(min(r0, r1).z, 0.));
      let x1 = min(min(max(r0, r1).x, max(r0, r1).y), min(max(r0, r1).z, best));
      let h0 = e0 <= x0; let h1 = e1 <= x1;
      if (h0 && h1) {
        let near = select(first + 1u, first, e0 <= e1);
        if (sp < 64u) { stack[sp] = select(first, first + 1u, e0 <= e1); sp++; }
        ni = near; next = true;
      } else if (h0) { ni = first; next = true; }
      else if (h1) { ni = first + 1u; next = true; }
    } else {
      for (var k = first; k < first + cnt; k++) {
        let o = t0 + 5u * k;
        let A = geo[o]; let e1 = geo[o + 1u].xyz; let e2 = geo[o + 2u].xyz;
        let pv = cross(rd, e2); let det = dot(e1, pv);
        if (det == 0.) { continue; }
        let idet = 1. / det; let tv = ro - A.xyz;
        let u = dot(tv, pv) * idet; if (u < 0. || u > 1.) { continue; }
        let qv = cross(tv, e1); let v = dot(rd, qv) * idet; if (v < 0. || u + v > 1.) { continue; }
        let t = dot(e2, qv) * idet; if (t <= 0. || t >= best) { continue; }
        if (rf_cut(o, bitcast<u32>(A.w), u, v, t, cone, rd)) { continue; }
        best = t; found = true; *h = RfTri(t, o, u, v);
        if (any_hit) { return true; }
      }
    }
    if (!next) { if (sp == 0u) { break; } sp--; ni = stack[sp]; }
  }
  return found;
}
// mover k's ray in its local frame
fn rf_mv_ray(k: u32, ro: vec3f, rd: vec3f, lo: ptr<function, vec3f>, ld: ptr<function, vec3f>) {
  let r0 = rg.mv[4u * k]; let r1 = rg.mv[4u * k + 1u]; let r2 = rg.mv[4u * k + 2u];
  *lo = vec3f(dot(r0.xyz, ro) + r0.w, dot(r1.xyz, ro) + r1.w, dot(r2.xyz, ro) + r2.w);
  *ld = vec3f(dot(r0.xyz, rd), dot(r1.xyz, rd), dot(r2.xyz, rd));
}

struct RfHit { t: f32, id: f32, n: vec3f, ng: vec3f, alb: vec4f, eps: f32 }   // alb.w > .5: textured base colour
// Closest hit of the whole scene in (0, tmax); t < 0 = miss. cone > 0: primary ray (texture LOD).
fn rf_trace(ro: vec3f, rd: vec3f, tmax: f32, cone: f32) -> RfHit {
  var h: RfHit; h.t = -1.; h.alb = vec4f(0.); h.eps = .01;
  var best = tmax; var tri: RfTri; var mv = -1;
  if (rg.mesh.x != 0u) { if (rf_bvh(rg.offs.y, rg.offs.z, ro, rd, best, false, cone, &tri)) { best = tri.t; mv = 0; } }
  for (var k = 0u; k < RF_MAXMV; k++) {
    if (k >= rg.mesh.w) { break; }
    let I = rg.mv[4u * k + 3u]; if (I.z < .5) { continue; }
    var lo: vec3f; var ld: vec3f; rf_mv_ray(k, ro, rd, &lo, &ld);
    var tk: RfTri;
    if (rf_bvh(bitcast<u32>(I.x), bitcast<u32>(I.y), lo, ld, best, false, 0., &tk)) { best = tk.t; tri = tk; mv = i32(k) + 1; }
  }
  // analytic surfaces in front of the nearest triangle
  var id: f32; let ts = rf_march(ro, rd, best, &id);
  if (ts >= 0.) { h.t = ts; h.id = id; h.n = rf_normal(ro + rd * ts); h.ng = h.n; return h; }
  if (mv < 0) { return h; }
  let o = tri.o; let A = geo[o]; let B = geo[o + 1u]; let C = geo[o + 2u]; let D = geo[o + 3u];
  let w = 1. - tri.u - tri.v;
  var nf = normalize(cross(B.xyz, C.xyz));
  var ns = rf_oct(bitcast<u32>(D.x)) * w + rf_oct(bitcast<u32>(D.y)) * tri.u + rf_oct(bitcast<u32>(D.z)) * tri.v;
  if (mv > 0) {   // local -> world: R = transpose of the local-from-world rows
    let k = u32(mv - 1); let r0 = rg.mv[4u * k].xyz; let r1 = rg.mv[4u * k + 1u].xyz; let r2 = rg.mv[4u * k + 2u].xyz;
    nf = r0 * nf.x + r1 * nf.y + r2 * nf.z; ns = r0 * ns.x + r1 * ns.y + r2 * ns.z;
  }
  // raster.wgsl shade(): two-sided, vertex normals unless they disagree badly with the face
  if (dot(nf, rd) > 0.) { nf = -nf; }
  let l = length(ns); ns = select(nf, ns / max(l, 1e-20), l > 1e-6); if (dot(ns, nf) < 0.) { ns = -ns; }
  h.t = tri.t; h.ng = nf; h.n = select(nf, ns, dot(ns, nf) > .5); h.eps = 1e-3;
  let m = bitcast<u32>(A.w); h.id = f32(m);
  if (m < rg.mesh.y) {
    let x = geo[rg.offs.x + 2u * m + 1u];
    if (x.x >= 0. && ru.tex != 0u) {
      let tx = rf_base(x, rf_uv(o, tri.u, tri.v), rf_lod(o, tri.t, cone, rd));
      h.alb = vec4f(geo[rg.offs.x + 2u * m].rgb * tx.rgb, 1.);
    }
  }
  return h;
}
// Is anything in (0, tmax) along the ray? (meshes any-hit first, then the analytic surfaces)
fn rf_blocked_mesh(ro: vec3f, rd: vec3f, tmax: f32) -> bool {
  var tri: RfTri;
  if (rg.mesh.x != 0u && rf_bvh(rg.offs.y, rg.offs.z, ro, rd, tmax, true, 0., &tri)) { return true; }
  for (var k = 0u; k < RF_MAXMV; k++) {
    if (k >= rg.mesh.w) { break; }
    let I = rg.mv[4u * k + 3u]; if (I.z < .5) { continue; }
    var lo: vec3f; var ld: vec3f; rf_mv_ray(k, ro, rd, &lo, &ld);
    if (rf_bvh(bitcast<u32>(I.x), bitcast<u32>(I.y), lo, ld, tmax, true, 0., &tri)) { return true; }
  }
  return false;
}
// Visibility toward sphere light (c, R) along l; reaching the light's own geometry counts as visible.
fn rf_light_vis(ro: vec3f, l: vec3f, tl: f32, c: vec3f, R: f32) -> bool {
  if (rf_blocked_mesh(ro, l, tl)) { return false; }
  var t = 0.;
  for (var i = 0; i < RF_STEPS; i++) {
    let q = ro + l * t; let d = rf_map(q).x;
    if (d < RF_EPS) { return length(q - c) < R + .02; }
    t += d; if (t > tl + .01) { return true; }
  }
  return true;
}
fn rf_sun_vis(ro: vec3f, l: vec3f) -> bool {
  if (rf_blocked_mesh(ro, l, ru.t_max)) { return false; }
  var sid: f32; return rf_march(ro, l, ru.t_max, &sid) < 0.;
}

fn rf_env_brdf(rough: f32, nov: f32) -> vec2f {
  let c0 = vec4f(-1., -.0275, -.572, .022); let c1 = vec4f(1., .0425, 1.04, -.04);
  let r = rough * c0 + c1; let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
  return vec2f(-1.04, 1.04) * a004 + r.zw;
}
// The GGX lobe's single-scattering directional albedo for a white specular colour, split into its F0 and Fresnel
// parts (spec = F0 x + y): a least-squares fit, polynomial in roughness (degree 5) and sqrt(NoV) (degree 4), to the
// integral over roughness 0.02-1, NoV 0.02-1; error under 0.03.
fn rf_ggx_albedo(rough: f32, NoV: f32) -> vec2f {
  let x = sqrt(clamp(NoV, 0., 1.));
  var ab = vec2f(-33.61620, 18.13234) + x * (vec2f(190.36686, -55.70428) + x * (vec2f(-313.44847, 85.91537) + x * (vec2f(152.70143, -105.62236) + x * (vec2f(5.21474, 58.63205)))));
  ab = vec2f(85.75335, -41.33275) + x * (vec2f(-414.11484, 63.76020) + x * (vec2f(515.19271, 8.46928) + x * (vec2f(-25.01808, 30.85943) + x * (vec2f(-161.88849, -65.35001))))) + rough * ab;
  ab = vec2f(-74.31261, 28.95214) + x * (vec2f(255.25425, 49.94238) + x * (vec2f(-42.50801, -297.12221) + x * (vec2f(-486.12205, 257.63197) + x * (vec2f(344.58433, -35.91828))))) + rough * ab;
  ab = vec2f(22.38031, -3.57415) + x * (vec2f(-12.40893, -81.42750) + x * (vec2f(-241.88508, 251.45457) + x * (vec2f(466.40280, -212.29269) + x * (vec2f(-232.98395, 44.32962))))) + rough * ab;
  ab = vec2f(0.33816, -3.03932) + x * (vec2f(-18.44374, 21.70157) + x * (vec2f(72.47801, -35.03659) + x * (vec2f(-93.94817, 9.99363) + x * (vec2f(39.32739, 6.66445))))) + rough * ab;
  ab = vec2f(0.01829, 0.92095) + x * (vec2f(-0.33557, 1.42490) + x * (vec2f(8.64137, -12.93950) + x * (vec2f(-12.62115, 18.56319) + x * (vec2f(5.31087, -7.98623))))) + rough * ab;
  return clamp(ab, vec2f(0.), vec2f(1.));
}
fn rf_d(noh: f32, a: f32) -> f32 { let a2 = a * a; let d = noh * noh * (a2 - 1.) + 1.; return a2 / (RF_PI * d * d); }
fn rf_g1(nox: f32, a: f32) -> f32 { let a2 = a * a; return 2. * nox / (nox + sqrt(a2 + (1. - a2) * nox * nox)); }
fn rf_lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }

struct RfSurf { n: vec3f, V: vec3f, kd: vec3f, F0: vec3f, ms: vec3f, a: f32, gloss: f32, p_spec: f32, nov: f32, lam: bool,
  coat: f32, ca: f32, p_coat: f32, under: f32 }   // the coat, its alpha, the share of samples it gets, what passes to all under it

fn rf_gloss(mat: Material) -> f32 { return mix(mat.spec, 1., mat.metal); }   // the share of the specular lobe a surface has
fn rf_setup(n: vec3f, V: vec3f, mat: Material) -> RfSurf {
  let alb = mat.alb; let rough = mat.rough; let metal = mat.metal; var s: RfSurf; s.under = 1.; s.coat = mat.coat; s.n = n; s.V = V; s.nov = max(dot(n, V), 1e-3);
  s.gloss = rf_gloss(mat); s.lam = s.gloss == 0.;
  s.a = max(rough * rough, .003); s.F0 = mix(vec3f(.04), alb, metal);
  if (s.coat > 0.) {
    let c = rf_ggx_albedo(mat.coat_rough, s.nov); let e = s.coat * (.04 * c.x + c.y);
    s.under = 1. - e; s.ca = max(mat.coat_rough * mat.coat_rough, .003); s.p_coat = clamp(e / (e + rf_lum(alb)), .1, .9);
  }
  if (s.lam) { s.kd = alb; s.p_spec = 0.; return s; }
  let ab = rf_env_brdf(rough, s.nov); let spec_w = s.gloss * (s.F0 * ab.x + ab.y);
  s.kd = alb * (1. - metal) * (1. - mat.spec * (.04 * ab.x + ab.y));
  let ms = rf_ggx_albedo(rough, s.nov); s.ms = 1. + s.F0 * (1. / max(ms.x + ms.y, 1e-3) - 1.);
  let ls = rf_lum(spec_w); let ld = rf_lum(s.kd);
  s.p_spec = select(clamp(ls / (ls + ld), .05, .95), 1., ld <= 1e-6);
  return s;
}
// f·cos and the sampling pdf (solid angle) for direction L.
fn rf_eval(s: RfSurf, L: vec3f, fc: ptr<function, vec3f>, pdf: ptr<function, f32>) {
  *fc = vec3f(0.); *pdf = 0.;
  let nol = dot(s.n, L); if (nol <= 0.) { return; }
  rf_eval_base(s, L, nol, fc, pdf);
  if (s.coat > 0.) {
    let h = normalize(s.V + L); let D = rf_d(max(dot(s.n, h), 0.), s.ca); let k = s.ca * .5;
    let vis = .25 / ((nol * (1. - k) + k) * (s.nov * (1. - k) + k));
    *fc = *fc * s.under + s.coat * D * vis * nol * (.04 + .96 * pow(1. - max(dot(s.V, h), 0.), 5.));
    *pdf = mix(*pdf, D * rf_g1(s.nov, s.ca) / (4. * s.nov), s.p_coat);
  }
}
fn rf_eval_base(s: RfSurf, L: vec3f, nol: f32, fc: ptr<function, vec3f>, pdf: ptr<function, f32>) {
  *fc = s.kd / RF_PI * nol; let pd = nol / RF_PI;
  if (s.lam) { *pdf = pd; return; }
  let h = normalize(s.V + L); let noh = max(dot(s.n, h), 0.); let voh = max(dot(s.V, h), 0.);
  let D = rf_d(noh, s.a); let k = s.a * .5;
  let vis = .25 / ((nol * (1. - k) + k) * (s.nov * (1. - k) + k));
  let F = s.F0 + (1. - s.F0) * pow(1. - voh, 5.);
  *fc += D * vis * F * nol * s.gloss * s.ms;
  let ps = D * rf_g1(s.nov, s.a) / (4. * s.nov);          // VNDF pdf of the reflected direction
  *pdf = (1. - s.p_spec) * pd + s.p_spec * ps;
}
fn rf_sample(s: RfSurf) -> vec3f {
  var t: vec3f; var b: vec3f; rf_onb(s.n, &t, &b);
  let coat = s.coat > 0. && rf_rnd() < s.p_coat;
  if (!coat && (s.lam || rf_rnd() >= s.p_spec)) {
    let r1 = rf_rnd(); let r2 = rf_rnd(); let r = sqrt(r1); let ph = 2. * RF_PI * r2;
    return normalize(t * r * cos(ph) + b * r * sin(ph) + s.n * sqrt(max(0., 1. - r1)));
  }
  // GGX visible-normal sampling (Heitz 2018)
  let a = select(s.a, s.ca, coat);
  let Ve = normalize(vec3f(dot(s.V, t), dot(s.V, b), max(dot(s.V, s.n), 1e-4)));
  let Vh = normalize(vec3f(a * Ve.x, a * Ve.y, Ve.z));
  let lsq = Vh.x * Vh.x + Vh.y * Vh.y;
  let T1 = select(vec3f(1., 0., 0.), vec3f(-Vh.y, Vh.x, 0.) * inverseSqrt(lsq), lsq > 0.); let T2 = cross(Vh, T1);
  let r = sqrt(rf_rnd()); let ph = 2. * RF_PI * rf_rnd();
  let t1 = r * cos(ph); var t2 = r * sin(ph); let sv = .5 * (1. + Vh.z);
  t2 = (1. - sv) * sqrt(max(0., 1. - t1 * t1)) + sv * t2;
  let Nh = t1 * T1 + t2 * T2 + sqrt(max(0., 1. - t1 * t1 - t2 * t2)) * Vh;
  let Ne = normalize(vec3f(a * Nh.x, a * Nh.y, max(1e-6, Nh.z)));
  let h = t * Ne.x + b * Ne.y + s.n * Ne.z;
  return reflect(-s.V, h);
}

// Solid-angle pdf of uniform cone sampling of sphere light j from x (0 if inside).
fn rf_light_pdf(x: vec3f, j: i32) -> f32 {
  let L4 = frame.light_pos_r[j]; let D = length(L4.xyz - x); let R = L4.w;
  if (D <= R) { return 0.; }
  let s2 = R * R / (D * D); let om = s2 / (1. + sqrt(max(0., 1. - s2)));
  return 1. / (2. * RF_PI * om);
}
fn rf_find_light(p: vec3f) -> i32 {
  var j = -1; var best = .05;
  for (var i = 0; i < 8; i++) {
    if (u32(i) >= frame.num_lights) { break; }
    let d = abs(length(p - frame.light_pos_r[i].xyz) - frame.light_pos_r[i].w);
    if (d < best) { best = d; j = i; }
  }
  return j;
}

fn rf_path(ro_in: vec3f, rd_in: vec3f) -> vec3f {
  var ro = ro_in; var rd = rd_in;
  var L = vec3f(0.); var thr = vec3f(1.); var p_prev = ro; var pdf_prev = 0.;
  for (var d = 0; d <= RF_MAXD; d++) {
    if (d > ru.max_depth) { break; }
    let hit = rf_trace(ro, rd, ru.t_max, select(0., rf_cone, d == 0));
    // the sky lights a surface the way RC gathers it, as a bounce: a path limited to max_depth surface vertices
    // sees it from vertices before the last only (the sun and lights reach the last through next-event estimation)
    if (hit.t < 0.) { if (d < ru.max_depth) { L += thr * sky(rd, 0.); } break; }
    let id = hit.id; let p = ro + rd * hit.t; let n = hit.n;
    var mat = material(p, id);
    if (hit.alb.w > .5) { mat.alb = hit.alb.rgb; }
    if (dot(mat.em, mat.em) > 0.) {
      var w = 1.;
      if (d > 0 && is_direct_light(id)) {
        let j = rf_find_light(p);
        if (j >= 0) { let pl = rf_light_pdf(p_prev, j); w = pdf_prev * pdf_prev / max(pdf_prev * pdf_prev + pl * pl, 1e-30); }
      }
      if (coated(mat)) { w *= 1. - coat_albedo(mat, max(dot(n, -rd), 1e-3)); }
      L += thr * mat.em * w;
    }
    if (d == ru.max_depth) { break; }
    let V = -rd;
    let s = rf_setup(n, V, mat);
    if (s.lam && s.coat == 0. && dot(mat.alb, mat.alb) <= 0.) { break; }
    let q = p + hit.ng * hit.eps; var fc: vec3f; var pb: f32;
    // sun (delta light): sun_col is irradiance on a surface facing it
    let sun_col = frame.sun_col.xyz;
    if (dot(sun_col, sun_col) > 0.) {
      let l = normalize(frame.sun_dir.xyz);
      rf_eval(s, l, &fc, &pb);
      if (dot(fc, fc) > 0. && rf_sun_vis(q, l)) { L += thr * sun_col * fc; }
    }
    // sphere lights: uniform cone sampling, MIS with BSDF sampling
    for (var i = 0; i < 8; i++) {
      if (u32(i) >= frame.num_lights) { break; }
      let c = frame.light_pos_r[i].xyz; let R = frame.light_pos_r[i].w;
      var w = c - q; let D = length(w); if (D <= R * 1.001) { continue; }
      w /= D;
      let s2 = R * R / (D * D); let om = s2 / (1. + sqrt(max(0., 1. - s2)));
      let cos_t = 1. - rf_rnd() * om; let sin_t = sqrt(max(0., 1. - cos_t * cos_t)); let ph = 2. * RF_PI * rf_rnd();
      var tt: vec3f; var bb: vec3f; rf_onb(w, &tt, &bb);
      let l = normalize(tt * sin_t * cos(ph) + bb * sin_t * sin(ph) + w * cos_t);
      rf_eval(s, l, &fc, &pb);
      if (dot(fc, fc) <= 0.) { continue; }
      let tc = D * dot(w, l); let h2 = D * D - tc * tc; let tl = tc - sqrt(max(R * R - h2, 0.));
      if (!rf_light_vis(q, l, tl, c, R)) { continue; }
      let pl = 1. / (2. * RF_PI * om); let wm = pl * pl / (pl * pl + pb * pb);
      L += thr * frame.light_col[i].xyz * fc * (wm / pl);
    }
    // continue the path
    let Ln = rf_sample(s);
    rf_eval(s, Ln, &fc, &pb);
    if (pb <= 1e-8 || dot(fc, fc) <= 0.) { break; }
    thr *= fc / pb;
    if (d >= ru.rr_depth) {
      let pr = min(max(thr.r, max(thr.g, thr.b)), .95);
      if (rf_rnd() >= pr) { break; }
      thr /= pr;
    }
    p_prev = q; pdf_prev = pb; ro = q; rd = Ln;
  }
  return L;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ru.res.x || gid.y >= ru.rows) { return; }
  let y = ru.row0 + gid.y;
  if (y >= ru.res.y) { return; }
  // gl_FragCoord convention (y up) for the seed
  let ip = vec2u(gid.x, ru.res.y - 1u - y);
  rf_s = rf_pcg(ip.x + rf_pcg(ip.y + rf_pcg(ru.seed)));
  var px = vec2f(ip) + .5; if (ru.jitter != 0u) { px += vec2f(rf_rnd(), rf_rnd()) - .5; }
  let res = vec2f(ru.res);
  let uv = px / res * 2. - 1.;
  rf_cone = 2. * frame.tan_h / res.y;
  let rd = normalize(frame.rt.xyz * uv.x * frame.tan_h * res.x / res.y + frame.up.xyz * uv.y * frame.tan_h + frame.fw.xyz);
  var L = rf_path(frame.eye.xyz, rd);
  // non-finite test on the bits: Metal fast math folds L != L to false
  let lb = bitcast<vec3u>(L) & vec3u(0x7f800000u);
  if (any(lb == vec3u(0x7f800000u))) { L = vec3f(0.); }
  let k = y * ru.res.x + gid.x;
  let prev = acc[k]; let n = prev.a;
  acc[k] = vec4f(select(prev.rgb + (L - prev.rgb) / (n + 1.), L, n < .5), n + 1.);
}
