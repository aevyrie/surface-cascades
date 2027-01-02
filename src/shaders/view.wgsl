// Final shading: primary visibility + cascade lookups.
// frame.debug: 0 shaded, 1 irradiance, 2 lighting (white albedo), 3 direct only, 4 specular only,
// 5 cascade-0 probe normals, 6 valid probe count, 7 surface normals, 8 near-field occlusion, 9 probe levels and cells.
@group(1) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
struct ViewU {
  near: vec4u,       // mode (0 off, 1 trace, 2 SDF AO), rays, level, 1 where quick_main runs before main, which then goes over its list
  near_dist: vec4f,  // x = near distance factor, y = the near trace's grid stride in pixels, zw = its columns and rows
  jit: vec4f,        // xy: this frame's sub-pixel offset of the primary rays (TAA, taa.rs), in pixels; z: 1 where TAA makes the image
  dl: vec4f,         // shadow quality (viewer.rs SHADOW_QUALITY): x the weak-light share DL_WEAK, y the grid stride (dl_main),
                     // z the tiles' stride (tile_at), w the most lights marched per point
}
@group(1) @binding(2) var<uniform> vu: ViewU;
// View scratch, in res.x*res.y (npx) pixel units:
//   [0, 2 npx)   the direct pass's irradiance, then its highlights (dl_main)
//   [2 npx, +3 per quad)  NEAR, per grid point (near_grid; the region holds stride 2's points): near_main's result
//                (T, near_enc(c, cov)), (the traced pixel's pn, packed normal; pn.x = 1e30: none), 2 per point; then
//                near_filter_main's (T, cov), 1 per point
@group(1) @binding(3) var<storage, read_write> hist: array<vec4f>;
// raster G-buffer (mesh scenes): distance along the pixel's ray (gb_point); (n, material id + 1; 0: no surface);
// (albedo, textured)
@group(1) @binding(5) var gb_dist: texture_2d<f32>;
@group(1) @binding(6) var gb_nrm: texture_2d<f32>;
@group(1) @binding(7) var gb_alb: texture_2d<f32>;
// linear radiance at the jittered sample (TAA's and the glare's input), w = depth
@group(1) @binding(8) var samples: texture_storage_2d<rgba16float, write>;
const SAMPLE_MAX: f32 = 6e4;   // below the largest half float
// The hits of the near trace, then of the quarter-rate reflections, which hit_shade.wgsl shades and adds, times their
// weights, to the point's result in hist. Per grid point, compacted:
// - near_main's near_hits() vec4s: per 4 hits their weights, then each one's (point, packed ray direction);
// - spec_main's 3: (weight, how far off the surface it passed) of both, then each one's (point, packed direction).
@group(1) @binding(11) var<storage, read_write> hits: array<vec4f>;
// Its lists (hit_shade.wgsl): of the hits, then, past room for the most there can be, of the points that have any.
@group(1) @binding(12) var<storage, read_write> hit_lists: array<atomic<u32>>;
fn list_n(at: u32, n: u32) -> u32 {   // room for n entries: the first's place
  let i = atomicAdd(&hit_lists[at], n);
  // the 256s that start among them
  let g = (i + n + 255u) / 256u - (i + 255u) / 256u; if (g > 0u) { atomicAdd(&hit_lists[at + 1u], g); }
  return at + 2u + i;
}
// list point k's n hits, of `points` points with at most `most` each
fn list_hits(k: u32, n: u32, points: u32, most: u32) {
  if (n == 0u) { return; }
  let a = list_n(0u, n);
  for (var i = 0u; i < 16u; i++) { if (i >= n) { break; } atomicStore(&hit_lists[a + i], 16u * k + i); }
  atomicStore(&hit_lists[list_n(2u + points * most, 1u)], 16u * k + n - 1u);
}
fn near_hits() -> u32 { return 5u * ((clamp(vu.near.y, 1u, 16u) + 3u) / 4u); }

// The direct pass's lists: how many grid cells are refined (dl_edge_main), the workgroups of their samples (x, y, z); how
// many marches are asked for (dl_main), the workgroups that do them (x, y, z); then per refined cell its grid index and
// its lights to march; then the marches (dl_ask). At last, in place of the cells, the pixels marched themselves (dl_own)
@group(1) @binding(10) var<storage, read_write> edges: array<atomic<u32>>;
// the same for the passes that only read the lists or write a word of their own (dl_ray_main, dl_sum_main): HLSL reads an
// atomic by an atomic operation, so a pass whose every thread reads the numbers at the front waits on that one word
@group(1) @binding(10) var<storage, read_write> lists: array<u32>;

// the sky as the camera sees it along rd
fn sky_seen(rd: vec3f) -> vec3f { if (SKY_BACK.w > 0.) { return SKY_BACK.rgb; } return sky(rd, 2. * frame.tan_h / frame.res.y); }
// Exponential tonemap; gamma is applied by the sRGB swapchain (no pow(1/2.2) here).
fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * frame.expo); }

// GGX highlight from the sun, sphere lights and rectangle lights (shadowed by the pixel's own shadow factors, which
// shade's direct_light call records in g_vis), for
// lights beyond the specular lobe's traced interval (spec_radiance's cone sees nearer ones). Sphere lights
// widen the lobe by their size (roughness a + r / 2d; the widened GGX stays normalized, so the highlight keeps the
// light's full energy), and the sun by its own (tan / 2). Where the normal turns within the pixel, the sun's and the
// spheres' highlights are the mean over the pixel's normals (ggx_mean). Rectangles integrate GGX over their polygon with linearly transformed cosines (spec_rect, bevy_pbr's).
var<private> g_lobe_t: f32 = 0.;
// share of a light at distance d outside the traced interval, which ends at t_end (a band of ±20% about it)
fn lobe_far(d: f32, t_end: f32) -> f32 { return clamp((d / max(t_end, 1e-4) - .8) / .4, 0., 1.); }
// LTC area-light LUTs (viewer.rs ltc_luts: bevy_pbr's ltc.ktx2), texel (layer, y, x) of 64 x 64, rgba16f
@group(1) @binding(9) var<storage, read> ltc: array<vec2u>;
fn ltc_texel(l: u32, c: vec2u) -> vec4f { let w = ltc[(l * 64u + c.y) * 64u + c.x]; return vec4f(unpack2x16float(w.x), unpack2x16float(w.y)); }
// bevy_pbr's textureSampleLevel(area_light_luts, linear sampler, uv * 63/64 + .5/64, layer): bilinear between texel centres
fn ltc_lut(l: u32, uv: vec2f) -> vec4f {
  let f = clamp(uv, vec2f(0.), vec2f(1.)) * 63.; let i0 = vec2u(min(floor(f), vec2f(62.))); let t = f - vec2f(i0);
  return mix(mix(ltc_texel(l, i0), ltc_texel(l, i0 + vec2u(1u, 0u)), t.x),
             mix(ltc_texel(l, i0 + vec2u(0u, 1u)), ltc_texel(l, i0 + vec2u(1u, 1u)), t.x), t.y);
}

// ---- from bevy_pbr 0.20.1 render/pbr_lighting.wesl (the clip streams its vertices
// instead of listing them; spec_rect makes the local inverse matrix) ----
/// Linearly Transformed Cosines (LTC) area light evaluation.
/// Based on: Heitz et al. 2016, "Real-Time Polygonal-Light Shading with Linearly Transformed Cosines"
///
/// Integrate one edge of the spherical polygon formed by the LTC-transformed quad.
/// Implements Eq. 11 using a polynomial approximation based on https://advances.realtimerendering.com/s2016/s2016_ltc_rnd.pdf
/// Using the equation as-is produces visible artifacts.
fn ltc_integrate_edge(v1: vec3<f32>, v2: vec3<f32>) -> f32 {
    let x = dot(v1, v2);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let theta_sintheta = select(0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - v, v, x > 0.0);
    return cross(v1, v2).z * theta_sintheta;
}

// The clipped polygon so far: its first and last emitted vertex (normalized), their count, the edge integrals summed
struct LtcClip { first: vec3f, last: vec3f, n: i32, sum: f32 }
fn ltc_emit(v: vec3f, st: ptr<function, LtcClip>) {
    let u = normalize(v);
    if ((*st).n == 0) { (*st).first = u; } else { (*st).sum += ltc_integrate_edge((*st).last, u); }
    (*st).last = u; (*st).n++;
}
// one edge (a, b) of the quad: a if above the horizon, then the crossing if the edge crosses it
fn ltc_clip_edge(a: vec3f, b: vec3f, st: ptr<function, LtcClip>) {
    if (a.z >= 0.0) { ltc_emit(a, st); }
    if ((a.z >= 0.0) != (b.z >= 0.0)) { ltc_emit(mix(a, b, a.z / (a.z - b.z)), st); }
}

fn ltc_integrate_quad(
    P: vec3<f32>,
    Minv_local: mat3x3<f32>,
    points: array<vec3<f32>, 4>
) -> f32 {
    // Transform quad vertices into LTC-distorted space
    let L0 = Minv_local * (points[0] - P);
    let L1 = Minv_local * (points[1] - P);
    let L2 = Minv_local * (points[2] - P);
    let L3 = Minv_local * (points[3] - P);

    // Clip against z >= 0 hemisphere and sum the edge integrals of the clipped polygon as its vertices are emitted
    // (ltc_clip_edge), in the same order as bevy's list of up to 5 clipped vertices, without the list
    var st = LtcClip(vec3f(0.), vec3f(0.), 0, 0.);
    ltc_clip_edge(L0, L1, &st);
    ltc_clip_edge(L1, L2, &st);
    ltc_clip_edge(L2, L3, &st);
    ltc_clip_edge(L3, L0, &st);

    if (st.n == 0) {
        return 0.0;
    }
    return st.sum + ltc_integrate_edge(st.last, st.first);
}
// ---- end of bevy_pbr ----

// A lobe as the highlights read it: F0, GGX alpha, the end of its traced interval (lobe_far) and, for the rectangles,
// the inverse LTC matrix's four entries and the term's magnitude (bevy_pbr's rect_light: LUT lookup, F0 · magnitude +
// (1 - F0) · Fresnel weight), the same for every rectangle. w: its weight in the sum of a coated pixel's two lobes
struct SpecLobe { F0: vec3f, a: f32, w: vec3f, t_end: f32, t: vec4f, F: vec3f, wide: f32 }
// A surface as its highlights read it: normal, view direction, the tangent toward the view (the LTC's local x), its own
// lobe and, under a coat, the coat's. Both lobes share a light's geometry, so each light is visited once for the two
struct SpecSurf { n: vec3f, V: vec3f, NoV: f32, T1: vec3f, own: SpecLobe, coat: SpecLobe, two: bool }
// (rough: the material's; wide: the pixel's, traced_rough)
fn spec_lobe(NoV: f32, F0: vec3f, rough: f32, wide: f32, w: vec3f, t_end: f32) -> SpecLobe {
  var L: SpecLobe; L.F0 = F0; L.a = max(rough * rough, .003); L.wide = max(wide * wide, .003); L.w = w; L.t_end = t_end;
  if (frame.num_rects.x > 0u) {
    let v = sqrt(1. - clamp(NoV, 1e-4, 1.));
    let t2 = ltc_lut(1u, vec2f(rough, v)); L.t = ltc_lut(0u, vec2f(wide, v)); L.F = F0 * t2.x + (1. - F0) * t2.y;
  }
  return L;
}
// (ends: the ends of the own lobe's and of the coat's traced intervals)
fn spec_surf(n: vec3f, V: vec3f, mat: Material, ends: vec2f) -> SpecSurf {
  var S: SpecSurf; let NoV = dot(n, V); let F0 = mix(vec3f(.04), mat.alb, mat.metal);
  S.n = n; S.V = V; S.NoV = max(NoV, 1e-3); S.T1 = normalize(V - n * NoV); S.two = coated(mat);
  var w = vec3f(1.);
  if (coated(mat)) {
    w = (1. - coat_albedo(mat, S.NoV)) * gloss(mat) * spec_ms_gain(F0, env_brdf(mat.rough, S.NoV));
    S.coat = spec_lobe(NoV, vec3f(.04), mat.coat_rough, traced_rough(mat), vec3f(mat.coat), ends.y);
  }
  S.own = spec_lobe(NoV, F0, mat.rough, select(traced_rough(mat), mat.rough, coated(mat)), w, ends.x);
  return S;
}
fn spec_far(S: SpecSurf, d: f32) -> vec2f {   // each lobe's share of a light at distance d
  var f = vec2f(lobe_far(d, S.own.t_end), 0.); if (COATS && S.two) { f.y = lobe_far(d, S.coat.t_end); }
  return f;
}
// The mean of the GGX distribution over a pixel whose normals cover a rectangle of slopes: e, its centre from the half
// vector's slope, w its sides. GGX over slopes is a^2 / (pi (x^2 + y^2 + a^2)^2), what a unit patch receives from a plane at
// distance a, so its integral over a rectangle is that rectangle's form factor. A single normal a pixel would meet a
// light in its narrow lobe by chance, in single frames and at many times the pixel's mean, and the lens glare would
// spread the flash. Each difference of arctangents is taken as one: apart they cancel far from the lobe.
fn atan_between(c: vec2f, lo: f32, hi: f32) -> vec2f { return atan2(c * (hi - lo), c * c + lo * hi); }
fn ggx_mean(e: vec2f, w: vec2f, a: f32) -> f32 {
  let lo = e - .5 * w; let hi = e + .5 * w; let x = vec2f(lo.x, hi.x); let y = vec2f(lo.y, hi.y);
  let p = sqrt(x * x + a * a); let q = sqrt(y * y + a * a);
  let f = x / p * atan_between(p, lo.y, hi.y) + y / q * atan_between(q, lo.x, hi.x);
  return max(f.y - f.x, 0.) / (2. * PI * w.x * w.y);
}
// The mean about the half vector h: the pixel's normal n turns by half the difference between the neighbours on either
// side, or by the whole one to the side that lies on the same surface (as for the coat). Of two directions that aren't
// perpendicular the longer one also covers the other's share along it. D: the lobe at n, for a pixel that is flat to it.
fn ggx_px(n: vec3f, h: vec3f, NoH: f32, a: f32, D: f32) -> f32 {
  let id = gb_normal(g_px).w; let r = vec2i(frame.res) - 1; var d: array<vec3f, 2>; var c: vec2f;
  for (var i = 0; i < 4; i++) {
    let s = 2 * (i & 1) - 1; let k = i >> 1u; let m = gb_normal(clamp(g_px + s * vec2i(1 - k, k), vec2i(0), r));
    if (m.w == id && dot(m.xyz, n) > .7) { d[k] += f32(s) * (m.xyz - n); c[k] += 1.; }
  }
  var u = d[0] / max(c.x, 1.); var v = d[1] / max(c.y, 1.); u -= n * dot(u, n); v -= n * dot(v, n);
  if (dot(v, v) > dot(u, u)) { let t = u; u = v; v = t; }
  let l = length(u); if (l < .25 * a) { return D; }
  let x = u / l; let b = dot(v, x); let y = cross(n, x); let q = NoH * NoH;
  return ggx_mean(vec2f(dot(h, x), dot(h, y)) / NoH, max(vec2f(sqrt(l * l + b * b), abs(dot(v, y))), vec2f(.1 * a)), a) / (q * q);
}
// GGX reflectance of a lobe times N.L, D its distribution's value for the light (f5: the Fresnel term's power)
fn ggx_d(NoH: f32, aa: f32) -> f32 { let dd = NoH * NoH * (aa * aa - 1.) + 1.; return aa * aa / (PI * dd * dd); }
fn spec_ggx(L: SpecLobe, NoL: f32, NoV: f32, f5: f32, D: f32) -> vec3f {
  let k = L.a * .5; let vis = .25 / ((NoL * (1. - k) + k) * (NoV * (1. - k) + k));
  return D * vis * NoL * (L.F0 + (1. - L.F0) * f5);
}
// The highlight of the sun or sphere light Q at p given its shadow factor sh, in both lobes, each widened by
// the light's size (da) and taking its share (far) of it. One place for all: GPU compilers inline every call. The
// pixel's own lobe takes the mean over its normals; a coat's, and that of a part no wider than the pixel, is as wide as they spread (rough_px). Lobes wider
// than .25 differ little over a pixel, and normals over 45 degrees from h are beyond what a pixel covers.
fn spec_point(S: SpecSurf, p: vec3f, Q: Light, sh: f32) -> vec3f {
  var l: vec3f; var da: f32; var E: vec3f; var far = vec2f(1.);
  if (Q.kind == LIGHT_SUN) { l = normalize(Q.p); da = .5 * Q.r; E = Q.col; }
  else {
    let dl = Q.p - p; let d = length(dl); l = dl / d; da = Q.r / (2. * d);
    E = Q.col * (PI * Q.r * Q.r / (d * d)); far = spec_far(S, d);
  }
  let NoL = dot(S.n, l); if (NoL <= 0. || sh <= 0. || max(far.x, far.y) <= 0.) { return vec3f(0.); }
  let h = normalize(l + S.V); let NoH = max(dot(S.n, h), 0.); let f5 = pow(1. - max(dot(S.V, h), 0.), 5.);
  let a = min(1., S.own.a + da); var D = ggx_d(NoH, min(1., S.own.wide + da));
  if (PRIMARY == 2u && a < .25 && NoH > .7) { D = ggx_px(S.n, h, NoH, a, D); }
  var r = spec_ggx(S.own, NoL, S.NoV, f5, D) * far.x;
  if (COATS && S.two) { r = r * S.own.w + spec_ggx(S.coat, NoL, S.NoV, f5, ggx_d(NoH, min(1., S.coat.wide + da))) * S.coat.w * far.y; }
  return r * E * sh;
}
// (|sum|: either winding.) Shadowed like its diffuse term (the pixel's soft shadow toward the centre) while the centre
// is above the horizon.
fn spec_rect(S: SpecSurf, p: vec3f, Q: Light, sh: f32) -> vec3f {
  let c = Q.p; let e1 = Q.e1; let e2 = Q.e2;
  let dl = c + .5 * (e1 + e2) - p;
  let w = select(1., sh, dot(S.n, dl) > 0.); let far = spec_far(S, length(dl)) * w;
  if (max(far.x, far.y) <= 0. || dot(dl, cross(e1, e2)) >= 0.) { return vec3f(0.); }   // one-sided: emits toward -e1 x e2
  // the corners in the surface's frame, then each lobe's matrix (one call for both: GPU compilers inline every call)
  let B = transpose(mat3x3f(S.T1, -cross(S.n, S.T1), S.n)); let q = B * (c - p); let u = B * e1; let v = B * e2;
  var r = vec3f(0.);
  for (var j = 0; j < select(1, 2, COATS); j++) {
    let f = select(far.x, far.y, j == 1); if (f <= 0.) { continue; }
    let t = select(S.own.t, S.coat.t, j == 1);
    let M = mat3x3f(vec3f(t.x, 0., t.y), vec3f(0., 1., 0.), vec3f(t.z, 0., t.w));
    let m = abs(ltc_integrate_quad(vec3f(0.), M, array<vec3f, 4>(q, q + u, q + u + v, q + v))) * f;
    r += select(S.own.F * S.own.w, S.coat.F * S.coat.w, j == 1) * m;
  }
  return Q.col * r;
}
fn direct_spec(p: vec3f, S: SpecSurf) -> vec3f {
  var acc = vec3f(0.); if (frame.direct == 0u) { return acc; }
  g_lm = light_map(p); var todo = g_lm.on; rest_begin(true);
  loop {
    var i = REST; var Q: Light;
    if (todo != 0u) { i = firstTrailingBit(todo); todo &= todo - 1u; Q = slot_light(i); }
    else { let l = rest_next(); if (l == NO_LIGHT) { break; } Q = light_at(l); }
    acc += spec_light(S, p, Q, g_vis[i]);
  }
  return acc;
}
// light Q's highlight, by its kind, up to its range
fn spec_light(S: SpecSurf, p: vec3f, Q: Light, sh: f32) -> vec3f {
  let w = light_window(Q, length(light_mid(Q) - p)); if (w <= 0.) { return vec3f(0.); }
  if (Q.kind == LIGHT_RECT) { return w * spec_rect(S, p, Q, sh); }
  return w * spec_point(S, p, Q, sh);
}
// ---- specular lobe ---------------------------------------------------------------------------------------------
// Incoming radiance prefiltered over the GGX reflection lobe around R, split like the near field splits irradiance:
// cascade level c (fractional lc) is the level whose direction texel (.89 / 2^c rad) is as wide as the lobe (FWHM
// 2.5 a), so beyond its start t_c the lobe reads level c's merged radiance (rad_level: B-spline in direction). Over
// [0, t_c) a cone of half-angle 1.25 a is sphere-traced along R: a surface it meets covers the share of the lobe that
// a straight edge at its signed distance from the axis leaves, with the surface's radiance where the axis entered it
// or passed closest. Lobes narrower than the top level's texel trace to t_max (the sky beyond); the cone runs at least
// over the near field's interval (lobe_lo), whose occluders cover their share of level c's radiance; lobes wider than
// level 0's texel fade to irradiance. Hits and the cone's occluders keep is_direct_light emission: lights within the
// traced interval reflect through the cone, and direct_spec gives the highlights of those beyond it (lobe_far).
// Level k of the ring stack whose base entry is b (k past the stack's top: the sky beyond the traced cone, which then
// runs to t_max).
fn lobe_start(b: i32, k: i32) -> f32 { return select(frame.t_max, lvx.c[b + k].y, b + k <= stack_top(b)); }
var<private> g_lobe_w: f32;   // the lobe's width (lobe_lf's), at least a pixel's
fn lobe_beyond(b: i32, k: i32, p: vec3f, n: vec3f, R: vec3f) -> vec4f {   // a: rad_level's
  if (b + k > stack_top(b)) { return vec4f(sky(R, g_lobe_w), 1.); }
  return rad_level(b + k, p, n, R);
}
// The lobe's fractional level lf (lobes wider than level 0's texel: lf <= -1, irradiance only)
fn lobe_lf(rough: f32) -> f32 { let a = rough * rough; return log2(.89 / max(2.5 * a, .01)); }
// The lowest level whose start ends the lobe's traced interval in stack j (relative to the stack's base): the level
// kept at p (LOD level lod) and, with the near trace on, the near level, whose start ends the pixel's near field
// (near_levels). A lobe wider than that level's texel traces its cone over the near field's interval, as the near
// trace does, so geometry nearer than the probes' spacing (an object resting on the surface) occludes it; beyond the
// cone it still reads the level its width picks, whose texels are as wide as the lobe, and the cone's occluders
// replace the share of it they cover.
fn lobe_lo(j: i32, p: vec3f, lod: f32) -> f32 {
  var lo = lod - f32(j);
  if (vu.near.x == 1u) { lo = max(lo, f32(near_level_j(j, p, i32(vu.near.z)) - j * nls())); }
  return lo;
}
// The end of the lobe's traced interval at p: the ring stack at p and, across its band, the next (weight rp.y); in each
// the start of the lobe's fractional level, at least lobe_lo, blended between the two levels around it (0: nothing
// traced). Reads uniforms only: the direct pass (dl_main) evaluates it for direct_spec, spec_radiance for its cone.
fn lobe_t_end(p: vec3f, rough: f32) -> f32 {
  let lf = lobe_lf(rough);
  if (lf <= -1. || frame.refl <= .5) { return 0.; }
  let rp = ring_pick(p); let lod = lod_level(p);
  var te = 0.;
  for (var t = 0; t < 2; t++) {
    if (t == 1 && rp.y <= .001) { continue; }
    let ws = select(select(1. - rp.y, 1., rp.y <= .001), rp.y, t == 1);
    let j = i32(rp.x) + t; let b = j * nls(); let nl = stack_top(b) - b + 1;
    let lc = clamp(lf, lobe_lo(j, p, lod), f32(nl));
    let c0 = i32(select(floor(lc), round(lc), REFL_MED)); let fr = select(lc - f32(c0), 0., REFL_MED); let c1 = min(c0 + 1, nl);
    te += ws * mix(lobe_start(b, c0), lobe_start(b, c1), fr);
  }
  return te;
}
// SPEC_TRACE false (viewer.rs: the view pass where the lobes are traced at quarter rate): the lobe's merged light from
// p alone, nothing traced (spec_half's fallback), and the march isn't compiled in
const SPEC_TRACE: bool = true;
// rgb: the lobe's radiance; a: the share the caller takes from the irradiance at p instead (irr_at / pi: spec_mix),
// growing as the lobe widens past level 0's texel. Analytic lights beyond t_end are not included (direct_spec adds
// their highlights).
fn spec_radiance(p: vec3f, n: vec3f, R: vec3f, rough: f32) -> vec4f {
  var L = lobe_radiance(p, n, R, rough, true);
  if (SPEC_TRACE) {
    for (var j = 0; j < 2; j++) { let h = g_lobe_h[j]; if (h.w != 0.) { g_hit_far = h.w < 0.; L += vec4f(abs(h.w) * hit_radiance(h.q, R, h.dq, HIT_LOBE), 0.); } }
  }
  return L;
}
// a surface the lobe's cone meets: its weight in the lobe (0: none; negative: beyond g_lobe_t, where direct_spec gives the
// lights), a point on it, or as far as dq off it; negative: hit.wgsl lobe_pack's
struct LobeHit { q: vec3f, w: f32, dq: f32 }
// How wide a GGX lobe blurs a straight edge it sees, over the slope 1.25 a of its cone: seen along one axis, the slopes of
// the reflecting normals are distributed as (1 + x^2 / a^2)^-1.5, which lies to 80 % within 4/3 a, and the reflection turns
// by twice that; a shadow cone of radius r takes an edge from 10 to 90 % within .8 r. So r is 8/3 a / .8 at distance 1.
const LOBE_EDGE: f32 = 8. / 3.;
// How much the reflection shows of a shadow's edge that it blurs over a radius r, where the probes are s apart and the
// edge between them follows their grid in steps as large: all of it while r is less than s, none from 2 s on; and none on surfaces (cone
// slope tc) rougher than about .4, which blur it but in their first few centimetres, for a march at most of their hits.
fn lobe_sharp(tc: f32, r: f32, s: f32) -> f32 { return (1. - smoothstep(1., 2., r / s)) * (1. - smoothstep(.1, .2, tc)); }
var<private> g_lobe_h: array<LobeHit, 2>;
// The share of the lobe beyond its cone that no probe of the levels it reads gives (new cells whose probes are on their
// way or still coming in, parts no probe faces): it reads the irradiance too, which falls back to coarser levels and covers the whole
// distance, where a coarser level's radiance starts beyond the walls nearer than its start.
var<private> g_lobe_m: f32 = 0.;
fn spec_mix(L: vec4f, E: vec3f) -> vec3f { return mix(L.rgb + g_lobe_m * E / PI, E / PI, lobe_wide(L, E)); }
// The lobe's share that the irradiance gives: none where E is 0, as it is where no probe gives any
fn lobe_wide(L: vec4f, E: vec3f) -> f32 { return select(L.a, 0., all(E <= vec3f(0.))); }
// spec_radiance without the light of the surfaces the cone meets, which it leaves in g_lobe_h; cone false: no cone, the
// merged light alone
fn lobe_radiance(p: vec3f, n: vec3f, R: vec3f, rough: f32, cone: bool) -> vec4f {
  g_lobe_h[0].w = 0.; g_lobe_h[1].w = 0.; g_lobe_t = 0.; g_lobe_m = 0.;
  let lf = lobe_lf(rough); let wide = clamp(-lf, 0., 1.); if (lf <= -1.) { return vec4f(0., 0., 0., wide); }
  let a = rough * rough; g_lobe_w = max(2.5 * a, 2. * frame.tan_h / frame.res.y);
  // the ring stack at p and, across its band, the next (weight rp.y); in each the lobe's fractional level, its
  // merged radiance beyond blended between the two levels. Up to four (stack, level) terms through one lobe_beyond
  // call site (GPU compilers inline every call); one cone, to the blended end (lobe_t_end).
  let rp = ring_pick(p); let lod = lod_level(p);
  var Lb = vec3f(0.);
  for (var q = 0; q < 4; q++) {
    let t = q >> 1u; let hi = (q & 1) == 1;
    if (t == 1 && rp.y <= .001) { continue; }
    let ws = select(select(1. - rp.y, 1., rp.y <= .001), rp.y, t == 1);
    let j = i32(rp.x) + t; let b = j * nls(); let nl = stack_top(b) - b + 1;
    let lc = clamp(lf, lod - f32(j), f32(nl));
    let c0 = i32(select(floor(lc), round(lc), REFL_MED)); let fr = select(lc - f32(c0), 0., REFL_MED); let c1 = min(c0 + 1, nl);
    if (hi && fr <= .001) { continue; }
    let wl = ws * select(select(1. - fr, 1., fr <= .001), fr, hi); let B = lobe_beyond(b, select(c0, c1, hi), p, n, R);
    Lb += wl * B.rgb; if (B.a < 1.) { g_lobe_m += wl * (1. - B.a); }
  }
  var L = Lb;
  var t_end = 0.; if (SPEC_TRACE && cone) { t_end = lobe_t_end(p, rough); }
  g_lobe_t = t_end; let t_near = t_end;
  // No probe of any level lies on the surface's side (a moving object facing the open): nothing merged and no irradiance.
  // The cone itself runs on to the scene's end then, with the sky beyond, as for the narrowest lobes.
  if (SPEC_TRACE && g_lobe_m > 0. && t_end > 0. && side_irr(p, n, n, true).a == 0.) {
    L += g_lobe_m * sky(R, g_lobe_w); g_lobe_m = 0.; t_end = frame.t_max;
  }
  if (SPEC_TRACE && cone && t_end > 0.) {
    let ro = p + n * .01; let tc = 1.25 * a;
    // Moving objects first, alone: they matter only where they come within rho(t) = (tc + 5e-4) t + .002 of the axis,
    // which bounds both the cone's radius and the hit tolerance below. A ball free of them (radius D, the 1-Lipschitz
    // dynamic distance at t) clears the axis up to t + (D - rho(t)) / (1 + tc + 5e-4); a few such steps cover the
    // whole cone when they are far, and the march below then reads the static field only. Its steps may then pass
    // through an object outside the cone, which it could neither hit nor cover. Otherwise it reads both at every step.
    let k = tc + 5e-4; var tdc = 0.;
    for (var i = 0; i < 8; i++) {
      let D = shadow_dyn(ro + R * tdc).x - (k * tdc + .002);
      if (D <= 0.) { break; }
      tdc += D / (1. + k);
      if (tdc >= t_end) { break; }
    }
    let moving = tdc < t_end;
    // x = d / r: the field's distance d over the cone's radius r = tc t, signed (negative inside solid). The lobe's
    // share a surface covers is 1 - smoothstep(-1, 1, x) at x's least value, the share of the cone's disc a straight
    // edge at x leaves, centred on the silhouette: half at a graze, all of it once the axis is r deep. Inside solid
    // the march steps on (by the depth, at least half the radius) until the cone is covered or the axis leaves the run.
    // Between two samples outside solid no surface comes nearer the axis than h, the radius of the circle where their
    // empty balls meet (y before the later sample): x takes h there, so it stays continuous in R where the samples step
    // past an edge's closest approach. The last sample is at t_end.
    // Two occluders, front to back: the first dip of x below 1 (until x rises back above 1), then the least x beyond.
    // (xf, tf, df): the front surface's least x, where it was met and its distance there; (xb, tb, db) the back's
    // Static surfaces count up to t_out: past it the field's distance is to its window, which a wide cone would graze.
    let t_out = static_end(ro, R);
    var t = 0.; var back = false; var inside = false; var tp = 0.; var dp = -1.;
    var xf = 1.; var tf = 0.; var df = 0.; var xb = 1.; var tb = 0.; var db = 0.;
    for (var i = 0; i < 160; i++) {
      let q = ro + R * t; var d = 1e9; if (t <= t_out) { d = shadow_static_d(q); }
      if (moving) { d = min(d, shadow_dyn(q).x); }
      let r = tc * t + 1e-6;
      let hit = d < max(.002, 5e-4 * t);
      var x = select(d, min(d, 0.), hit) / r; var tx = t; var dx = select(d, 0., hit);
      let s = t - tp;
      if (!hit && dp > 0. && s > 0.) {
        let y = (d * d - dp * dp + s * s) / (2. * s); let h = sqrt(max(d * d - y * y, 0.));
        let xe = h / (tc * (t - y) + 1e-6);
        if (y > 0. && y < min(s, d) && xe < x) { x = xe; tx = t - y; dx = h; }
      }
      back = back || (xf < 1. && x >= 1.);
      // a run is shaded where the axis entered it; a near miss at its closest approach
      let upd = x < select(xf, xb, back) && !(hit && inside);
      let lx = min(x, select(xf, xb, back));
      if (back) { xb = lx; if (upd) { tb = tx; db = dx; } } else { xf = lx; if (upd) { tf = tx; df = dx; } }
      inside = hit; tp = t; dp = select(d, -1., hit);
      if (x <= -1.) { break; }
      if (t >= t_end) { break; }
      t = min(t + select(max(d, .001), max(-d, .5 * r), hit), t_end);
    }
    // the front surface over the back one over Lb
    for (var j = 0; j < 2; j++) {
      let x = select(xf, xb, j == 0); if (x >= 1.) { continue; }
      let w = 1. - smoothstep(-1., 1., x);
      L *= 1. - w; g_lobe_m *= 1. - w; g_lobe_h[0].w *= 1. - w;
      let th = select(tf, tb, j == 0);
      let dq = select(df, db, j == 0); let r = LOBE_EDGE * tc * th; let k = lobe_sharp(tc, r, lvx.c[i32(rp.x) * nls()].x);
      g_lobe_h[j] = LobeHit(ro + R * th, select(w, -w, th > t_near), select(dq, lobe_pack(dq, r, k), k > .04));
    }
  }
  return vec4f(L, wide);
}

// ---- near-field indirect diffuse ("cascade -1", vu.near.x) ------------------------------------------------------
// 1: the pixel is cascade level -1 over [0, d0), d0 = near_dist x start of level k = near_levels(p), merged with
// level k beyond d0. Its irradiance T is near_open (level k's merged radiance as if every ray missed) plus the contact
// term: vu.near.y cosine rays, each hit adding its shaded radiance minus the merged radiance in that direction, which
// near_open counted. It is found at the points of a grid (near_main), filtered there (near_filter_main) and
// interpolated at the pixel (near_from_grid), each frame from that frame's points alone.
// 2: irr_at x SDF ambient occlusion.
var<private> g_di: u32;               // this pixel's index (main)
fn npx() -> u32 { return u32(frame.res.x) * u32(frame.res.y); }
fn quads() -> vec2u { return (vec2u(frame.res) + 1u) / 2u; }
fn pack_n(n: vec3f) -> f32 { return bitcast<f32>(pack2x16snorm(oct_enc(n))); }
fn unpack_n(w: f32) -> vec3f { return oct_dec(unpack2x16snorm(bitcast<u32>(w))); }
// The near trace's grid: point g traces pixel floor(g s), s = vu.near_dist.y pixels (at least 2, not always whole:
// viewer.rs near_grid keeps the points per frame within a budget at any resolution).
fn near_grid() -> vec2u { return vec2u(vu.near_dist.zw); }
fn near_raw(q: vec2u) -> u32 { return 2u * npx() + 2u * (q.y * near_grid().x + q.x); }
fn near_flt(q: vec2u) -> u32 { let nq = quads(); return 2u * npx() + 2u * nq.x * nq.y + q.y * near_grid().x + q.x; }
// two shares in [0, 1] as a whole number below 2^20 (exact in a float, and never a NaN)
fn near_enc(a: f32, b: f32) -> f32 { return floor(saturate(a) * 1023. + .5) * 1024. + floor(saturate(b) * 1023. + .5); }
fn near_dec(w: f32) -> vec2f { let a = floor(w / 1024.); return vec2f(a, w - a * 1024.) / 1023.; }
// How far grid point t (its traced pixel's pn, packed normal) counts for the surface at p with normal n: 0 off its
// tangent plane (fp: half a grid cell's footprint; r: the reach in cells) or facing elsewhere (over 37 degrees), up to 1
// for the same normal. The distance along the plane is no test: seen at a flat angle a cell covers a long stretch of it
// (fp over the cosine), and without the points before and behind, the filter would lack patterns and show the others.
fn near_match(t: vec4f, p: vec3f, n: vec3f, fp: f32, r: f32) -> f32 {
  if (t.x > 1e29) { return 0.; }
  let dp = t.xyz - p;
  if (abs(dot(dp, n)) > r * 1.5 * fp + .01) { return 0.; }
  return saturate((dot(unpack_n(t.w), n) - .8) * 5.);
}
fn near_fp(p: vec3f) -> f32 { return vu.near_dist.y * length(p - frame.eye.xyz) * frame.tan_h / frame.res.y; }
// The filtered irradiance (near_filter_main) at p (surface offset point pn, normal n): bilinear over the 4 grid points
// around the pixel that lie on its surface; where none does (a part between the grid's points), the nearest of the 4x4
// that faces its way within `reach` (the near field's extent). cov: the coverage of its merged terms' probes (0: no point).
struct NearPx { T: vec3f, cov: f32 }
fn near_from_grid(pn: vec3f, n: vec3f, reach: f32) -> NearPx {
  let w = u32(frame.res.x); let nq = vec2i(near_grid()); let fp = near_fp(pn);
  let qf = vec2f(f32(g_di % w), f32(g_di / w)) / vu.near_dist.y; let q0 = vec2i(floor(qf)); let f = qf - vec2f(q0);
  var acc = vec3f(0.); var ws = 0.; var wc = 0.;   // wc: the weights times the points' coverage
  for (var j = 0; j < 4; j++) {
    let o = vec2i(j & 1, j >> 1); let q = q0 + o;
    if (any(q >= nq)) { continue; }
    let m = near_match(hist[near_raw(vec2u(q)) + 1u], pn, n, fp, 1.);
    if (m <= 0.) { continue; }
    let b = mix(1. - f, f, vec2f(o)); let v = hist[near_flt(vec2u(q))];
    let u = m * (b.x * b.y + 1e-3); ws += u; wc += u * v.a; acc += u * v.a * v.rgb;
  }
  // (full coverage exactly 1, whatever the mean rounds to: near_indirect reads the probes below it)
  if (ws > 0.) { return NearPx(acc / max(wc, 1e-9), min(wc / ws * 1.001, 1.)); }
  var da = reach; var best = vec2i(-1);
  for (var j = 0; j < 16; j++) {
    let q = q0 + vec2i(j & 3, j >> 2) - 1;
    if (any(q < vec2i(0)) || any(q >= nq)) { continue; }
    let t = hist[near_raw(vec2u(q)) + 1u];
    if (t.x > 1e29) { continue; }
    let d = length(t.xyz - pn);
    if (d < da && dot(unpack_n(t.w), n) > .5) { da = d; best = q; }
  }
  if (best.x < 0) { return NearPx(vec3f(0.), 0.); }
  let v = hist[near_flt(vec2u(best))]; return NearPx(v.rgb, v.a);
}
// Grid point g's two rotations of its rays (near_trace: within their strata of the polar angle, and in azimuth): of the
// 3x3 tile's 9 patterns the t-th, Hammersley's 9 points in base 3, so that together they stratify 9 times the rays. The
// tile is a Latin square of both digits: each row and column of it spans both rotations.
fn near_rot(g: vec2u) -> vec2f {
  let a = (g.x + g.y) % 3u; let b = (g.x + 2u * g.y) % 3u;
  return (vec2f(vec2u(3u * a + b, 3u * b + a)) + .5) / 9.;
}
const NEAR_CLEAR: f32 = .004;
// near_trace's hits, compacted: (point, packed ray direction) and their weights in the contact term, and their number
var<private> g_near_h: array<vec4f, 16>;
var<private> g_near_w: array<vec4f, 4>;
var<private> g_near_n: u32;
// The irradiance T at pn (normal n) from nr rays, whose merged part (near_open, and the merged radiance the hits
// occlude) reads the probes up to half a cell away along the surface, each way by `rot`: the 9 patterns' offsets
// stratify the cell's extent, so their mean (near_filter_main) reads the probes through the trilinear weights spread
// over a cell. The trilinear weights alone, normalised over the probes that face the surface, leave the face between
// two cells to whichever probes lie on it, however little they face it, and jump there where one probe faces it in
// each. The hits' light is left out: they go to hit_shade.wgsl (g_near_h, g_near_w), which adds it to T.
// c: the share of the cell's trilinear weight that faces the surface, the point's weight in the filter.
// A point with no probe on its side at any level (one whose probes are still on the way, an inside corner between them)
// traces one ray instead, straight ahead over two spacings of its stack's top level, and takes the light of the probes
// where that lands (side_irr): nothing solid lies between. Nothing there, no light.
// Each ray is a cone as wide as its share of the hemisphere among the 9 patterns' rays, and counts by the share of it that is
// covered (soft_shadow_cone): a ray that only hits or misses would draw the edge of whatever it meets as a step, plain to
// see where that is bright. A cone stays clear of the surface it leaves.
// The cones' steps grow with their reach d0 (g_sh_u), from a reach of 1 / NEAR_UNIT metres on.
const NEAR_UNIT: f32 = 4.;
// Where a point's rays start (xyz): where the field clears trace()'s hit tolerance (.002) twice over. Near a concave edge the offset
// pixel pn can lie within it of the other face (the bias exceeds its height above it, or the trilinear field reads
// short of the true distance there), and every ray would hit at t = 0 and return the radiance of the pixel's own spot.
// A point inside another solid lies in a gap narrower than its offset, which the field and the probes do not resolve.
// w: as the gap closes on it, by the solid's depth there where its surface faces this one, light gets in no more.
fn near_start(pn: vec3f, n: vec3f) -> vec4f {
  let d = map_d(pn); if (d >= NEAR_CLEAR) { return vec4f(pn, 1.); }
  let g = calc_n(pn);
  return vec4f(pn + g * (NEAR_CLEAR - d), 1. - saturate(-dot(g, n)) * saturate(-d / frame.bias));
}
struct NearT { T: vec3f, c: f32, cov: f32, occ: f32 }
fn near_trace(pn: vec3f, n: vec3f, nr: i32, rot: vec2f) -> NearT {
  // across a ring band (near_levels) the grid's points go over to the next stack one after another: of the 9 patterns,
  // which weigh alike in near_filter_main, as many trace for the next stack as its weight says, and one, in between,
  // for both. That one's hits count for level a within its d0 and for b within its own, crossfaded by its weight. The
  // patterns go over in an order that spreads those gone over the strata of the polar angle.
  var nl = near_levels(pn, i32(vu.near.z));
  if (nl.w > 0.) {
    nl.w = saturate(9. * nl.w - f32((4u * u32(9. * rot.x)) % 9u));
    if (nl.w >= 1.) { nl.a = nl.b; nl.w = 0.; }
  }
  let da = vu.near_dist.x * near_level_start(nl.a); let db = vu.near_dist.x * near_level_start(nl.b);
  let d0 = select(da, max(da, db), nl.w > 0.);
  let t = normalize(select(cross(n, vec3f(1., 0., 0.)), cross(n, vec3f(0., 1., 0.)), abs(n.y) < .999)); let b = cross(n, t);
  // small per-thread state (register pressure): the hits' octahedral uv in [0, 1] and masks, their number
  var nh = 0.; var hit = 0u; var hitb = 0u; var nq = 0;
  var huv: array<vec2f, 16>; g_near_w = array<vec4f, 4>(); g_near_c = array<vec4f, 4>(); let wide = 1. / (3. * sqrt(f32(nr)));
  let st = near_start(pn, n); let ro = st.xyz; let open = st.w;
  // ray -1 runs along the surface to where the probes are read, which so stays on this side of any wall
  let off = t * (rot.y - .5) + b * (rot.x - .5); let ol = length(off); let od = off / max(ol, 1e-6);
  let omax = ol * max(lvx.c[nl.a].x, lvx.c[nl.b].x); var orun = omax;
  var alone = false; g_sh_u = max(NEAR_UNIT * d0, 1.);
  for (var i = -1; i < 16; i++) {
    if (i >= nr) { break; }
    let u = (f32(max(i, 0)) + rot.x) / f32(nr); let ph = 6.2831853 * fract(f32(i) * .618034 + rot.y); let r = sqrt(u);
    var d = select(normalize(t * (r * cos(ph)) + b * (r * sin(ph)) + n * sqrt(max(1. - u, 0.))), od, i < 0);
    var reach = select(d0, omax, i < 0);
    if (alone) { d = n; reach = 2. * lvx.c[stack_top(nl.a)].x; }
    var h = -1.;
    var c = 0.; var q = ro;
    if ((VSKIP & 512u) == 0u) {
      if (i < 0 || alone) { h = trace(ro, d, 0., reach); }
      else {
        c = 1. - soft_shadow_cone(ro, d, reach, min(wide, .8 * dot(d, n)), 0., vec2f(0.)).x;
        if (c > .004) {
          // where the ray passes beside what covers its cone, the nearest point of that
          h = min(g_sh_at, reach); q = ro + d * h; let e = map_d(q); if (e > .002 * g_sh_u) { q -= calc_n(q) * e; }
        }
      }
    }
    if (i < 0 || alone) {
      // (alone: the surface landed on is taken to face straight back)
      var F = vec4f(0.);
      if (i < 0 || h >= 0.) { F = side_irr(select(ro + n * h, pn, i < 0), select(-n, n, i < 0), n, i < 0); }
      if (alone) { g_near_n = 0u; return NearT(open * F.rgb, 0., 1., 0.); }
      alone = F.a <= 0.;
    }
    if (i < 0) { if (h >= 0.) { orun = h; } continue; }
    let ina = h >= 0. && h < da; let inb = h >= 0. && nl.w > 0. && h < db;
    let wh = select(0., 1. - nl.w, ina) + select(0., nl.w, inb);
    if (wh > 0.) {
      g_near_c[i >> 2u][i & 3] = c;
      g_near_h[nq] = vec4f(q, pack_n(d)); g_near_w[nq >> 2u][nq & 3] = open * c * wh * PI / f32(nr); nq++;
      nh += c * wh; huv[i] = oct_enc(d) * .5 + .5;
      if (ina) { hit |= 1u << u32(i); }
      if (inb) { hitb |= 1u << u32(i); }
    }
  }
  g_near_n = u32(nq); g_sh_u = 1.;
  // the merged radiance the hits occlude (near_open counted it). The hits sample a part of the hemisphere near_open
  // integrates, so their estimate cannot exceed it; where the two disagree (probes whose normals differ from the
  // pixel's, as in a corner, carry near_open's L1-SH ratio but give the hits their own texels) it is capped there.
  // Across a ring band, each stack's part is capped by its own near_open and the two are crossfaded, by the band's weight
  // times the stack's coverage: where one has no probes the other gives all of T, whose lack of coverage near_indirect fills.
  var M = vec3f(0.); var cv = vec2f(0.); var part = vec2f(0.);
  if ((VSKIP & 2048u) == 0u) {
    var uv: array<vec2f, 16>;
    for (var s = 0; s < 2; s++) {
      let lv = select(nl.a, nl.b, s == 1); let sel = select(hit, hitb, s == 1); let wt = select(1. - nl.w, nl.w, s == 1);
      if (wt <= 0.) { continue; }
      let q = pn + od * min(orun, ol * lvx.c[lv].x);
      let U = near_open(lv, q, n, saturate(4. * nh / f32(nr))); var Lf = vec3f(0.);
      if (sel != 0u) {
        let rf = f32(lvx.a[lv].x);
        for (var i = 0; i < 16; i++) { if (i >= nr) { break; } uv[i] = clamp(huv[i] * rf, vec2f(.5), vec2f(rf - .5)); }
        Lf = min(PI * rad_level_sum_uv(lv, q, n, &uv, sel, nr) / f32(nr), U.E);
      }
      let k = wt * U.cov; M += k * (U.E - Lf); cv += vec2f(wt * U.c, k); part[s] = k;
    }
    if (cv.y > 0.) {
      M /= cv.y; part /= cv.y; var q = 0;
      for (var i = 0; i < 16; i++) {
        let a = (hit >> u32(i)) & 1u; let b = (hitb >> u32(i)) & 1u; if ((a | b) == 0u) { continue; }
        g_near_w[q >> 2u][q & 3] = open * g_near_c[i >> 2u][i & 3] * dot(part, vec2f(f32(a), f32(b))) * PI / f32(nr); q++;
      }
    }
  }
  return NearT(open * M, cv.x, cv.y, nh / f32(nr));
}
fn sdf_ao(pn: vec3f, n: vec3f) -> f32 {
  let nl = near_levels(pn, i32(vu.near.z));
  let d0 = vu.near_dist.x * mix(near_level_start(nl.a), near_level_start(nl.b), nl.w); var occ = 0.;
  for (var k = 1; k <= 5; k++) { let h = d0 * f32(k) / 5.; occ += clamp((h - map_d(pn + n * h)) / h, 0., 1.); }
  return 1. - .5 * occ / 5.;
}
// The near field's extent at a point of near levels nl: across a ring band the trace reaches the farther of both stacks'
// near levels' starts.
fn near_reach(nl: NearLv) -> f32 {
  return vu.near_dist.x * select(near_level_start(nl.a), max(near_level_start(nl.a), near_level_start(nl.b)), nl.w > 0.);
}
// The pixel's indirect irradiance; with `spec` also the probes' irradiance there without the visibility test, for the
// wide reflection lobes (g_spec_e; spec_mix).
var<private> g_spec_e: vec3f;
fn near_indirect(p: vec3f, pn: vec3f, n: vec3f, spec: bool) -> vec3f {
  // pixels on moving objects use the probes (mover_index; the near trace's misses read level-1 probes, which
  // floating objects don't have), and so do dynamic objects without mover probes (see README).
  var dy: vec2f;
  let on = mover_index(p, n, true, &dy); let probes = vu.near.x == 0u || nls() < 2 || on >= 0 || dy.x < .01;
  var R = vec3f(0.); var cov = 0.;
  if (!probes && vu.near.x != 2u) { let e = near_from_grid(pn, n, near_reach(near_levels(pn, i32(vu.near.z)))); R = e.T; cov = e.cov; }
  // where few probes face the surface the near estimate's merged terms are partly missing, and a part that no grid
  // point stands for has none: blend toward irr_at
  // (one call site for both irradiances: compilers inline every call)
  for (var k = 0; k < 2; k++) {
    if (select(cov < 1., spec, k == 1)) {
      let E = irr_at(pn, n, k == 0, on);
      if (k == 0) { R = mix(E, R, cov); } else { g_spec_e = E + g_pf_miss * R; }
    }
  }
  if (!probes && vu.near.x == 2u) { R *= sdf_ao(pn, n); }
  return max(R, vec3f(0.));
}
// Pipeline specialization (one pipeline per DBG x PRIMARY x REFL_MED): the viewer rewrites these three lines.
const DBG: u32 = 0u;
const PRIMARY: u32 = 0u;
// reflections at medium (setting refl): a lobe reads the merged level nearest its width, not the blend of the two
// around it
const REFL_MED: bool = false;
// reflections at quarter rate (setting refl high, on the raster G-buffer: spec_main, spec_half)
const REFL_HALF: bool = false;

// ---- primary visibility ------------------------------------------------------------------------------------------
// 0: exact scene_static ∪ scene_dynamic (the solver may march the clipmap; the viewer doesn't)
// 1: the SDF provider's map/trace (what GI rays see)
// 2: rasterised mesh G-buffer (static mesh and mesh movers)
fn v_map(p: vec3f) -> vec2f { return op_u(scene_static(p), scene_dynamic(p)); }
fn v_nrm(p: vec3f) -> vec3f {
  let e = vec2f(.0005, 0.);
  return normalize(vec3f(v_map(p + e.xyy).x - v_map(p - e.xyy).x, v_map(p + e.yxy).x - v_map(p - e.yxy).x, v_map(p + e.yyx).x - v_map(p - e.yyx).x));
}
fn v_trace(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
  var t = 0.;
  for (var i = 0; i < 256; i++) { let d = v_map(ro + rd * t).x; if (d < .0005 * max(1., t)) { return t; } t += d; if (t > tmax) { return -1.; } }
  return t;
}
struct Hit { p: vec3f, n: vec3f, id: f32, ok: bool }
var<private> g_alb: vec3f;
var<private> g_has_alb: bool = false;   // textured base colour from the G-buffer (overrides material() albedo)
var<private> g_bias: f32;               // the pixel's field-side offset along its normal (px_bias; primary_hit sets it)
// a G-buffer pixel's field-side offset: half a voxel, and the slab's depth where its point lies in one (shell_lift)
fn px_bias(p: vec3f, n: vec3f) -> f32 { return frame.bias + shell_lift(p, n, frame.bias); }
// the ray through a pixel's sample position: its centre plus this frame's TAA offset (the raster G-buffer is jittered alike)
fn px_ray(px: vec2f) -> vec3f { return cam_dir(px + .5 + vu.jit.xy, frame.res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz); }
// a G-buffer pixel's normal, of unit length (a half float's rounding leaves it short, by what a highlight shows), and material id + 1
fn gb_normal(px: vec2i) -> vec4f { let g = textureLoad(gb_nrm, px, 0); return vec4f(g.xyz / max(length(g.xyz), 1e-6), g.w); }
// a G-buffer pixel's surface point (gb_dist: its distance along the pixel's ray)
fn gb_point(px: vec2i) -> vec3f { return frame.eye.xyz + px_ray(vec2f(px)) * textureLoad(gb_dist, px, 0).x; }
fn primary_hit(ro: vec3f, rd: vec3f, px: vec2i) -> Hit {
  var h: Hit; h.ok = false; g_bias = frame.bias;
  if (PRIMARY == 1u) {
    let t = trace(ro, rd, 0., frame.t_max); if (t < 0.) { return h; }
    h.p = ro + rd * t; h.id = map(h.p).y; h.n = calc_n(h.p); h.ok = true; return h;
  }
  if (PRIMARY == 0u) {
    let t = v_trace(ro, rd, frame.t_max); if (t < 0.) { return h; }
    h.p = ro + rd * t; h.id = v_map(h.p).y; h.n = v_nrm(h.p); h.ok = true; return h;
  }
  let gn = gb_normal(px);
  if (gn.w <= 0.) { return h; }
  g_px = px;
  h.p = ro + rd * textureLoad(gb_dist, px, 0).x; h.n = gn.xyz; h.id = gn.w - 1.; h.ok = true; g_bias = px_bias(h.p, h.n);
  let ga = textureLoad(gb_alb, px, 0); g_has_alb = ga.w > .5; g_alb = ga.rgb;
  return h;
}

// Outgoing radiance; the specular part is also returned through spec_out for the debug view.
// VSKIP 16384 (direct light only): emission plus the direct term, nothing from the probes, the near field or
// reflection rays, as the reference at --ref-depth 1 sees it. frame.gi = 0 (setting `gi`) shades the same way at
// runtime.
const DIRECT_ONLY: bool = (VSKIP & 16384u) != 0u;
// VSKIP 32768: the direct pass ignores the tiles' proofs (every light marched in full)
const NO_TILES: bool = (VSKIP & 32768u) != 0u;
// A primary hit is on the exact surface (the mesh's position and interpolated normal): direct light and its highlights
// are evaluated there. Its shadow rays start px_lift() above it, since the distance field they march may place the
// surface up to half a voxel (frame.bias) off; the probe and near-field lookups use the offset point pn. Where the
// pixel's point lies in a face's slab (a triangle's back, or a thin solid's face; sdf_clip.wgsl shell_lift), its offset
// point lies beyond the slab as well (g_bias).
fn px_lift() -> f32 { return g_bias + SH_LIFT; }
// Direct light at the pixel's surface point, every light marched, recording its shadow factors (g_vis) for direct_spec:
// where the direct pass doesn't run (DL_PASS). The shadow statistics (--vskip 256) count that pass's marches instead.
fn direct_px(p: vec3f, n: vec3f) -> vec3f {
  if (SH_COUNT && PRIMARY == 2u) { let w = u32(frame.res.x); let q = vec2u(g_di % w, g_di / w); g_dl_f = Words(); dl_rays(q, p, n, dl_known(q, p, n, ALL_SLOTS, vu.dl.x).todo); return vec3f(0.); }
  g_vis_rec = true; let E = direct_light(p, n, px_lift()); g_vis_rec = false;
  return E;
}
// Whether a surface's light is its irradiance times its albedo (hit_albedo), as at a ray's hit: it has no specular lobe, or that of a
// dielectric so wide that it reads the irradiance for the probes' light (lobe_lf), and then for the lights' too
fn lambert(mat: Material) -> bool { return (!coated(mat) && (gloss(mat) == 0. || (mat.metal < .01 && lobe_lf(mat.rough) <= -1.))) || (VSKIP & 16u) != 0u; }
// The lobe that a pixel traces: its coat's, else its own. Under a coat the pixel's own takes the probes' merged light untraced
// (COAT_ONE; at quarter rate from its quads, as the coat: spec_half), so a coated pixel costs one trace as any other, and the lights at any distance give it highlights: only with
// reflections at full are both traced.
const COAT_ONE: bool = REFL_MED || REFL_HALF;
fn traced_rough(mat: Material) -> f32 { return max(select(mat.rough, mat.coat_rough, coated(mat)), g_px_r); }
var<private> g_px_r: f32 = 0.;   // rough_px of the pixel (surf_mat): how wide the lobe it traces is; how much it reflects goes by the material's
var<private> g_px: vec2i;   // the pixel of the raster primary hit
fn surf_mat(p: vec3f, id: f32) -> Material {
  var mat = material(p, id); if (g_has_alb) { mat.alb = g_alb; }
  if (PRIMARY == 2u && !lambert(mat)) { g_px_r = rough_px(select(mat.rough, mat.coat_rough, coated(mat))); }
  return mat;
}
// The roughness of the lobe a pixel traces. On a curved mirror, or an edge a pixel wide, the pixel's mirror directions
// spread over much of the room, and one ray would meet a lamp there by chance, with every step of the camera another: from
// 3 degrees between neighbouring pixels' normals on, the lobe is as rough as that spread (Tokuyoshi and Kaplanyan 2019,
// Improved Geometric Specular Antialiasing). It keeps the strength of the material's own roughness: at a graze a rougher
// lobe reflects far less. Along each axis the neighbour that turned less counts: beside a crease that is the one on the
// pixel's own face, and where both sides turn away the part is no wider than the pixel, whatever it borders on.
fn rough_px(rough: f32) -> f32 {
  let n = gb_normal(g_px); let r = vec2i(frame.res) - 1; var d = 0.;
  for (var i = 0; i < 2; i++) {
    let e = vec2i(1 - i, i); var t = 1.;   // (nothing there: as a neighbour turned 60 degrees)
    for (var s = -1; s < 2; s += 2) {
      let q = g_px + s * e; if (any(q < vec2i(0)) || any(q > r)) { continue; }
      let m = gb_normal(q); if (m.w > 0.) { t = min(t, dot(m.xyz - n.xyz, m.xyz - n.xyz)); }
    }
    d = max(d, t);
  }
  // At a graze the spread turns the reflection sideways by its N.V alone, and a lobe wider than the reflection stands above
  // the surface (1.25 alpha, lobe_radiance's cone) would meet what lies beside it: both bound it.
  let nv = max(-dot(px_ray(vec2f(g_px)), n.xyz), 0.); let up = .8 * nv * nv; let k = min(.64 * max(d - .0027, 0.), min(up * up, .18));
  return sqrt(sqrt(rough * rough * rough * rough + k));
}
// The direct pass (dl_main) shades the pixel's direct light and its highlights on its own, before the view pass, which
// reads them (g_dl_e, g_dl_s): the shadow marches then run in a kernel of their own, with the occupancy of its smaller
// register footprint. Shaded views on the raster G-buffer only (the --vskip count statistics stay in the view pass).
const DL_PASS: bool = PRIMARY == 2u && !SH_COUNT && (DBG == 0u || DBG == 4u);
var<private> g_dl_e: vec3f;   // the direct pass's direct irradiance
var<private> g_dl_s: vec3f;   // and highlights (direct_spec)
fn shade(p: vec3f, rd: vec3f, n: vec3f, id: f32, spec_out: ptr<function, vec3f>) -> vec3f {
  let mat = surf_mat(p, id);
  let pn = p + n * g_bias;   // primary hits are on the exact surface; the GI/shadow field may be offset by ~½ voxel
  let gi = !DIRECT_ONLY && frame.gi != 0u;
  // the reflection lobe first: near_indirect reads the irradiance its wide part takes
  let V = -rd; let spec = !lambert(mat); var Ls = vec4f(0.);
  if (gi && spec) {
    let R = reflect(rd, n); let r = traced_rough(mat);
    if (REFL_HALF) { Ls = spec_half(pn, n, R, r, mat); } else { Ls = spec_radiance(pn, n, R, r); }
  }
  // under a coat that is the coat's lobe (Lc; ct, cm: its g_lobe_t, g_lobe_m), and the pixel's own follows
  let Lc = Ls; let ct = g_lobe_t; let cm = g_lobe_m;
  if (coated(mat) && gi && spec) {
    if (REFL_HALF) { Ls = g_base; g_lobe_m = g_base_m; } else if (COAT_ONE) { Ls = lobe_radiance(pn, n, reflect(rd, n), mat.rough, false); } else { Ls = spec_radiance(pn, n, reflect(rd, n), mat.rough); }
  }
  let bm = g_lobe_m; let bt = g_lobe_t;
  var E = vec3f(0.);
  if (!DIRECT_ONLY) { E = near_indirect(p, pn, n, Ls.a > 0. || bm > 0. || (coated(mat) && (Lc.a > 0. || cm > 0.))); }
  if (!gi) { E = vec3f(0.); }
  if (DL_PASS) { E += g_dl_e; } else { E += direct_px(p, n); }
  var Sd = vec3f(0.);   // (under a coat both lobes' highlights in one: spec_surf)
  if (spec) { if (DL_PASS) { Sd = g_dl_s; } else { Sd = direct_spec(p, spec_surf(n, V, mat, vec2f(bt, ct))); } }
  let Li = spec_mix(Ls, g_spec_e); g_lobe_m = cm;
  return shade_sum(mat, rd, n, spec, E, Li, spec_mix(Lc, g_spec_e), Sd, spec_out);
}
// The surface's radiance from its irradiance E, its lobe's light Li (under a coat also the coat's, Lc) and the lights' highlights Sd
fn shade_sum(mat: Material, rd: vec3f, n: vec3f, spec: bool, E: vec3f, Li: vec3f, Lc: vec3f, Sd: vec3f, spec_out: ptr<function, vec3f>) -> vec3f {
  *spec_out = vec3f(0.);
  if (!spec) { return mat.em + hit_albedo(mat, n, rd) / PI * E; }
  let NoV = max(dot(n, -rd), 1e-3);
  let F0 = mix(vec3f(.04), mat.alb, mat.metal);
  let ab = env_brdf(mat.rough, NoV); let spec_w = gloss(mat) * spec_albedo(F0, ab);
  let kd = mat.alb * (1. - mat.metal) * (1. - mat.spec * (.04 * ab.x + ab.y));    // energy left for the diffuse lobe
  if (coated(mat)) {
    let a = coat_albedo(mat, NoV); let S = (1. - a) * spec_w * Li + a * Lc;
    *spec_out = S + Sd;
    return (1. - a) * (mat.em + kd / PI * E) + *spec_out;
  }
  *spec_out = spec_w * Li + gloss(mat) * spec_ms_gain(F0, ab) * Sd;
  return mat.em + kd / PI * E + *spec_out;
}
// Reflections at quarter rate (REFL_HALF): spec_main evaluates the lobe (spec_radiance) at one pixel of every 2x2 quad,
// its top-left, on the G-buffer before the view pass of the same frame (view scratch, spec_at: radiance and roughness,
// then the offset point and normal). A pixel takes the bilinear mean of the quads around it that lie on its surface
// (as near_from_grid: offset from its tangent plane and distance within its pixel footprint, normals within about 25
// degrees) with its roughness within REFL_HALF_DR; where none does, the lobe's merged light from its own point, untraced.
// Where the four pixels around don't stand for it (own_lobe: a wire, a bolt's head, the rim of a mirror), a pixel's lobe is
// traced on its own, in the same pass: a quad with such pixels takes three more points, after the quads' (spec_list_main),
// and leaves their number (from 1; 0: none) beside its roughness (spec_tag). One quad in OWN_QUADS can; what they are short of is interpolated.
const REFL_HALF_DR: f32 = .05;
const OWN_QUADS: u32 = 8u;   // = viewer.rs
fn own_quads() -> u32 { let nq = quads(); return nq.x * nq.y / OWN_QUADS; }
fn spec_points() -> u32 { let nq = quads(); return nq.x * nq.y + 3u * own_quads(); }
// the roughness (in 63rds) and the number, exact in a float up to 2^18 of them
fn spec_tag(rough: f32, own: u32) -> f32 { return f32(64u * own + u32(saturate(rough) * 63. + .5)); }
fn tag_rough(w: f32) -> f32 { return f32(u32(w) & 63u) / 63.; }
// A coated pixel's own lobe (COATS), blurry and untraced, goes with it: in a block of one entry a quad after the others,
// its radiance and roughness (-1: no coat), interpolated by the same weights over the coated points alone.
fn spec_base_at(q: u32) -> u32 { return spec_at(spec_points()) + q; }
// the entries of all of them: NEAR's 3 a quad, these 2 a point, the coated ones' 1 a quad
fn quads_n() -> u32 { let nq = quads(); return select(3u, 4u, COATS) * nq.x * nq.y + 2u * spec_points(); }
var<private> g_base: vec4f;     // the lobe under the pixel's coat, as lobe_radiance gives it
var<private> g_base_m: f32;     // and its g_lobe_m
fn spec_at(q: u32) -> u32 {
  let nq = quads(); let nt = (vec2u(frame.res) + 7u) / 8u;
  return 2u * npx() + 3u * nq.x * nq.y + TILE_N * nt.x * nt.y + 2u * q;
}
// What the quads around a pixel and its own point give: the traced lobe, the lobe under a coat, whether the first is the pixel's own, whether both are there
struct SpecQ { L: vec3f, base: vec3f, own: bool, ok: bool }
fn spec_quads(pn: vec3f, n: vec3f, mat: Material) -> SpecQ {
  let coat = coated(mat); var base = vec3f(0.);
  let w = u32(frame.res.x); let s = vec2f(f32(g_di % w), f32(g_di / w)) * .5;
  let q0 = vec2i(floor(s)); let f = s - vec2f(q0); let nq = vec2i(quads());
  let fp = 2. * length(pn - frame.eye.xyz) * frame.tan_h / frame.res.y;
  var acc = vec3f(0.); var ws = 0.; var wb0 = 0.;
  // the pixel's own point
  let px = vec2u(g_di % w, g_di / w); let i = (px.x & 1u) + 2u * (px.y & 1u); var own = false;
  if (i > 0u) {
    let t = u32(hist[spec_at(u32(q0.y * nq.x + q0.x))].w) / 64u;
    if (t > 0u) {
      let k = spec_at(u32(nq.x * nq.y) + 3u * (t - 1u) + i - 1u);
      own = hist[k + 1u].x < 1e29; if (own) { acc = hist[k].rgb; ws = 1.; }
    }
  }
  for (var j = 0; j < 4; j++) {
    if (own && !coat) { break; }
    let o = vec2i(j & 1, j >> 1); let q = q0 + o;
    let wb = mix(1. - f.x, f.x, f32(o.x)) * mix(1. - f.y, f.y, f32(o.y));
    if (wb <= 0. || any(q >= nq)) { continue; }
    let k = spec_at(u32(q.y * nq.x + q.x)); let s1 = hist[k + 1u];
    if (s1.x > 1e29) { continue; }
    if (!spec_near(pn, n, s1.xyz, unpack_n(s1.w), fp)) { continue; }
    let s0 = hist[k];
    if (abs(tag_rough(s0.w) - mat.rough) > REFL_HALF_DR) { continue; }   // (the material's: the traced lobe's differs from pixel to pixel on a rim, rough_px)
    if (coat) {
      let b = hist[spec_base_at(u32(q.y * nq.x + q.x))]; if (b.w < 0.) { continue; }
      base += wb * b.rgb; wb0 += wb;
    }
    if (!own) { acc += wb * s0.rgb; ws += wb; }
  }
  return SpecQ(acc / max(ws, 1e-6), base / max(wb0, 1e-6), own, ws > 0. && (!coat || wb0 > 0.));
}
fn spec_half(pn: vec3f, n: vec3f, R: vec3f, rough: f32, mat: Material) -> vec4f {
  let Q = spec_quads(pn, n, mat); let coat = coated(mat); g_base_m = 0.;
  g_base = vec4f(Q.base, 0.); if (Q.ok) { return vec4f(Q.L, 0.); }
  // (both of a coated pixel's lobes through one call: GPU compilers inline every call)
  var L = vec4f(0.);
  for (var j = select(1, 0, coat); j < 2; j++) {
    if (coat && j == 1) { g_base = L; g_base_m = g_lobe_m; }
    if (Q.own && j == 1) { g_lobe_m = 0.; return vec4f(Q.L, 0.); }
    L = spec_radiance(pn, n, R, select(mat.rough, rough, j == 1));
  }
  return L;
}
// whether the lobe at q (normal m) can stand for that at p (normal n), fp the pixel's footprint there
fn spec_near(p: vec3f, n: vec3f, q: vec3f, m: vec3f, fp: f32) -> bool {
  let d = q - p; return abs(dot(d, n)) <= 1.5 * fp + .01 && length(d) <= 6. * fp + .03 && dot(m, n) >= .9;
}
// Whether pixel px (its quad's i-th, i > 0) needs its lobe traced on its own: it is a sharp one, and of the pixels it would
// be interpolated from (the quads' first) one on its surface is turned so far that the turn is most of the lobe's width
// (rough_px's measure), or none is on its surface.
fn own_lobe(px: vec2i, i: u32) -> bool {
  let r = vec2i(frame.res); if (any(px >= r)) { return false; }
  let g = gb_normal(px); if (g.w <= 0.) { return false; }
  let p = gb_point(px); let mat = material(p, g.w - 1.); if (lambert(mat)) { return false; }
  let rough = select(mat.rough, mat.coat_rough, coated(mat)); if (rough > OWN_ROUGH) { return false; }
  let a2 = max(rough * rough * rough * rough, 1e-5);
  let fp = 2. * length(p - frame.eye.xyz) * frame.tan_h / frame.res.y; let o = vec2i(vec2u(i & 1u, i >> 1u)); var any_near = false;
  for (var j = 0; j < 4; j++) {
    let c = vec2i(j & 1, j >> 1); if (any(c > o)) { continue; }
    let q = px - o + 2 * c; if (any(q >= r)) { continue; }
    let m = gb_normal(q); if (m.w <= 0. || !spec_near(p, g.xyz, gb_point(q), m.xyz, fp)) { continue; }
    any_near = true; let d = m.xyz - g.xyz; if (.64 * (dot(d, d) - .0027) > a2) { return true; }
  }
  return !any_near;
}
const OWN_ROUGH: f32 = .5;   // rougher lobes differ little from their merged light
// What spec_main goes over: the quads and, side by side after them, the pixels that need a lobe of their own. After the
// lists of the hits: the quads with such pixels, the pixels, spec_main's dispatch (3), then the pixels' points.
fn own_list() -> u32 { return 4u + 3u * spec_points(); }
fn spec_groups() -> vec2u { return (quads() + 7u) / 8u; }
@compute @workgroup_size(8, 8)
fn spec_list_main(@builtin(global_invocation_id) gid: vec3u) {
  let nq = quads(); let a = own_list(); let n = spec_groups();
  if (all(gid.xy == vec2u(0u))) { atomicStore(&hit_lists[a + 2u], n.x); atomicMax(&hit_lists[a + 3u], n.y); atomicStore(&hit_lists[a + 4u], 1u); }
  if (gid.x >= nq.x || gid.y >= nq.y) { return; }
  let k = spec_at(gid.y * nq.x + gid.x); hist[k] = vec4f(0.);
  if (DIRECT_ONLY || frame.gi == 0u) { return; }
  let px = vec2i(gid.xy) * 2; var own = 0u;
  for (var i = 1u; i < 4u; i++) { if (own_lobe(px + vec2i(vec2u(i & 1u, i >> 1u)), i)) { own |= 1u << i; } }
  if (own == 0u) { return; }
  let t = atomicAdd(&hit_lists[a], 1u) + 1u; if (t > own_quads()) { return; }
  hist[k] = vec4f(0., 0., 0., spec_tag(0., t));
  var at = atomicAdd(&hit_lists[a + 1u], countOneBits(own));
  for (var i = 1u; i < 4u; i++) {
    let e = nq.x * nq.y + 3u * (t - 1u) + i - 1u; let o = spec_at(e);
    hist[o] = vec4f(vec2f(px + vec2i(vec2u(i & 1u, i >> 1u))), 0., 0.); hist[o + 1u] = vec4f(1e30);
    if (((own >> i) & 1u) != 0u) { atomicStore(&hit_lists[a + 5u + at], e); at++; }
  }
  atomicMax(&hit_lists[a + 3u], n.y + (at + 64u * n.x - 1u) / (64u * n.x));
}
@compute @workgroup_size(8, 8)
fn spec_main(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let nq = quads(); let n = spec_groups(); let first = wg.y < n.y;
  var e = gid.y * nq.x + gid.x; var px = vec2i(gid.xy) * 2; var t = 0u;
  if (first) {
    if (gid.x >= nq.x || gid.y >= nq.y) { return; }
    let k = spec_at(e); t = u32(hist[k].w) / 64u;
    hist[k] = vec4f(0., 0., 0., spec_tag(0., t)); hist[k + 1u] = vec4f(1e30);
    if (COATS) { hist[spec_base_at(e)] = vec4f(-1.); }
  } else {
    let i = ((wg.y - n.y) * n.x + wg.x) * 64u + li; let a = own_list();
    if (i >= atomicLoad(&hit_lists[a + 1u])) { return; }
    e = atomicLoad(&hit_lists[a + 5u + i]); px = vec2i(hist[spec_at(e)].xy);
  }
  if (DIRECT_ONLY || frame.gi == 0u) { return; }
  g_mark = select(0u, 1u, frame.lod2.w > 0.);   // the probes the lobe reads, marked for the LOD as main marks them
  spec_point_at(px, e, first, t);
}
// the lobe of pixel px, as point e; first: a quad's, which has the lobe under a coat as well
fn spec_point_at(px: vec2i, e: u32, first: bool, own: u32) {
  let rd = px_ray(vec2f(px)); let k = spec_at(e);
  g_di = u32(px.y) * u32(frame.res.x) + u32(px.x);
  let hit = primary_hit(frame.eye.xyz, rd, px);
  if (!hit.ok) { return; }
  let mat = surf_mat(hit.p, hit.id); let rough = traced_rough(mat);
  if (lambert(mat)) { return; }
  let pn = hit.p + hit.n * frame.bias;
  let R = reflect(rd, hit.n); var Lb = vec4f(0.); var bm = 0.;
  if (first && coated(mat)) { Lb = lobe_radiance(pn, hit.n, R, mat.rough, false); bm = g_lobe_m; }   // (the lobe under the coat)
  let L = lobe_radiance(pn, hit.n, R, rough, true); var E = vec3f(0.);
  if (L.a > 0. || g_lobe_m > 0. || Lb.a > 0. || bm > 0.) {
    E = irr_at(pn, hit.n, false, MV_FIND);
    // (what no probe gives, the near trace's grid point there has, on the same surface: near_trace)
    if (g_pf_miss > 0. && vu.near.x == 1u) {
      let q = min(vec2u(vec2f(px) / vu.near_dist.y), near_grid() - 1u);
      if (near_match(hist[near_raw(q) + 1u], pn, hit.n, near_fp(pn), 1.) > 0.) { E += g_pf_miss * hist[near_flt(q)].rgb; }
    }
  }
  hist[k] = vec4f(spec_mix(L, E), spec_tag(mat.rough, own));
  if (COATS && first) { g_lobe_m = bm; hist[spec_base_at(e)] = vec4f(spec_mix(Lb, E), select(-1., mat.rough, coated(mat))); }
  let at = 3u * e; var w = vec4f(0.); var i = 0u;
  for (var j = 0; j < 2; j++) {
    let h = g_lobe_h[j]; if (h.w == 0.) { continue; }
    w[2u * i] = h.w * (1. - lobe_wide(L, E)); w[2u * i + 1u] = h.dq; i++; hits[at + i] = vec4f(h.q, pack_n(R));
  }
  if (i > 0u) { hits[at] = w; }
  list_hits(e, i, spec_points(), 2u);
  hist[k + 1u] = vec4f(pn, pack_n(hit.n));
}
fn hue(h: f32) -> vec3f { return clamp(abs(fract(h + vec3f(0., 2. / 3., 1. / 3.)) * 6. - 3.) - 1., vec3f(0.), vec3f(1.)); }

// The probe levels the irradiance at p reads (debug view 9), from the one its place asks for up the coarser ones, each by
// the share it gives (as probe_read: its probes' weight, and how far they have faded in). The hue is the level's spacing
// (red for the finest, then yellow, green, cyan, blue and purple as it doubles), the brightness a hash of the
// level's cell that holds p, the same wherever its window is. Striped where a coarser level stands in; grey: no probe.
fn lod_cells(p: vec3f, n: vec3f, pix: vec2i) -> vec3f {
  let e0 = i32(ring_pick(p).x) * nls(); let top = stack_top(e0);
  let want = min(e0 + i32(max(lod_level(p) - f32(e0 / nls()), 0.)), top);
  var c = vec3f(0.); var rest = 1.;
  for (var lv = want; lv >= 0 && rest > .004; lv = coarser(lv)) {
    var ws = 0.; var wy = 0.;
    for (var j = 0; j < 8; j++) {
      let q = probe_w(lv, p, n, j, true); if (q.k < 0) { continue; }
      let w = q.tri * probe_side(lv, g_pn[q.k].xyz, p, n); ws += w; wy += w * q.y;
    }
    if (ws <= 0.) { continue; }
    let a = rest * min(ws / .1, 1.) * level_in(ws, wy); rest -= a;
    let s = lvx.c[lv].x; let cell = clamp(vec3i(floor((p - lvx.d[lv].xyz) / s)), vec3i(0), lvx.b[lv].xyz - 1);
    var h = u32(cell_off(lv, cell)) * 0x9E3779B9u + u32(lv) * 0x85EBCA6Bu; h = (h ^ (h >> 15u)) * 0x2C1B3C6Du; h ^= h >> 13u;
    let own = hue(.13 * round(log2(s / lvx.c[0].x))) * .8 + .15;
    let lit = .35 + .6 * f32(h & 0xFFu) / 255.;
    c += a * lit * select(1., .45, lv != want && ((pix.x + pix.y) & 7) < 3) * own;
  }
  return c + rest * .5;
}

@compute @workgroup_size(8, 8)   // the viewer rewrites this line (VIEW_WG)
fn main(@builtin(global_invocation_id) at: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let res = frame.res; var gid = at.xy;
  if (vu.near.w != 0u) { gid = quick_left(wid.y * 256u + wid.x, li); }
  if (f32(gid.x) >= res.x || f32(gid.y) >= res.y) { return; }
  let pix = vec2i(gid.xy);
  // contribution marks from one pixel per 2×2 block per frame, rotating (schedule.wgsl holds marks over several frames)
  g_mark = select(0u, 1u, frame.lod2.w > 0. && ((gid.x & 1u) | ((gid.y & 1u) << 1u)) == (u32(frame.lod2.w) & 3u));
  let rd = px_ray(vec2f(gid.xy));
  let eye = frame.eye.xyz;
  let di = gid.y * u32(res.x) + gid.x;
  g_di = di;
  let hit = primary_hit(eye, rd, pix);
  // the direct pass's results
  if (DL_PASS && hit.ok) { let D = dl_unpack(hist[di]); g_dl_e = D.E; g_dl_s = D.S; }
  if (!hit.ok) {
    let cs = select(vec3f(.05, 0., .05), sky_seen(rd), DBG == 0u);
    if (vu.jit.z == 0.) { textureStore(out_tex, pix, vec4f(tonemap(cs), 1.)); }
    textureStore(samples, pix, vec4f(min(cs, vec3f(SAMPLE_MAX)), SAMPLE_MAX));
    return;
  }
  let p = hit.p; let n = hit.n; let m = vec2f(0., hit.id); let t = length(p - eye);
  let pb = p + n * g_bias;
  var c: vec3f; var sp: vec3f;
  switch (DBG) {
    case 1u: { c = near_indirect(p, pb, n, false) / PI; }
    case 2u: { c = (near_indirect(p, pb, n, false) + direct_light(p, n, px_lift())) / PI; }
    case 3u: { c = direct_light(p, n, px_lift()) / PI; }
    case 4u: { _ = shade(p, rd, n, m.y, &sp); c = sp; }
    case 5u: {
      let pn = probe_normal_at(pb, n);
      if (dot(pn, pn) > 0.) {
        c = (pn * .5 + .5) * (.35 + .65 * max(dot(pn, n), 0.));
        if (dot(pn, n) < .5) { c = mix(c, vec3f(1., 0., 0.), .6 * (1. - smoothstep(0., .5, dot(pn, n)))); }
      } else { c = vec3f(1., 0., 1.); }
      c = -log(max(1. - c, vec3f(1e-4))) / frame.expo;   // bypass the tonemap for false-colour views
    }
    case 6u: {
      let k = probe_count_at(pb, n, true);
      c = select(hue(.08 + .58 * f32(k - 1) / 7.), vec3f(1., 0., 0.), k == 0);
      c *= .55 + .45 * max(dot(n, normalize(vec3f(.3, 1., .5))), 0.);
      c = -log(max(1. - c, vec3f(1e-4))) / frame.expo;
    }
    case 7u: { c = n * .5 + .5; c = -log(max(1. - c * c, vec3f(1e-4))) / frame.expo; }
    case 8u: { let occ = near_trace(pb, n, 16, vec2f(.5)).occ; c = -log(max(1. - vec3f(occ), vec3f(1e-4))) / frame.expo; }
    case 9u: { c = -log(max(1. - lod_cells(pb, n, pix), vec3f(1e-4))) / frame.expo; }
    default: { c = shade(p, rd, n, m.y, &sp); }
  }
  if (SH_COUNT) { c = g_sh_stat.xyz; c.z += 1e4 * g_sh_stat.w; textureStore(out_tex, pix, vec4f(g_sh_stat)); }
  else if (vu.jit.z == 0.) { textureStore(out_tex, pix, vec4f(tonemap(c), 1.)); }
  textureStore(samples, pix, min(vec4f(c, t), vec4f(SAMPLE_MAX)));
}

// The pixels that need no probe and no ray of their own, which are most: the near trace's points around them stand for their
// irradiance (near_from_grid at full coverage), and the quads' reflections (spec_quads) for their lobe's light. What main would
// write for them this writes; the others it lists, per tile of 8x8 pixels that has any (the tile, then a mask of its pixels), and
// main goes over that list (256 workgroups at a time: more in a row may be over the limit). Pixels on moving objects read probes (near_indirect).
var<workgroup> w_left: array<atomic<u32>, 2>;
@compute @workgroup_size(8, 8)
fn quick_main(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (all(gid.xy < vec2u(frame.res)) && !quick(gid.xy)) { atomicOr(&w_left[li >> 5u], 1u << (li & 31u)); }
  workgroupBarrier();
  if (li != 0u) { return; }
  let m = vec2u(atomicLoad(&w_left[0]), atomicLoad(&w_left[1])); if (all(m == vec2u(0u))) { return; }
  let e = atomicAdd(&edges[0], 1u); let k = 8u + 3u * e;
  atomicStore(&edges[k], (wid.y << 16u) | wid.x); atomicStore(&edges[k + 1u], m.x); atomicStore(&edges[k + 2u], m.y);
  if (e == 0u) { atomicStore(&edges[1], 256u); atomicStore(&edges[3], 1u); }
  if (e % 256u == 0u) { atomicAdd(&edges[2], 1u); }
}
fn quick(px: vec2u) -> bool {
  let pix = vec2i(px); let rd = px_ray(vec2f(px)); g_di = px.y * u32(frame.res.x) + px.x;
  let hit = primary_hit(frame.eye.xyz, rd, pix); var c: vec3f; var t = SAMPLE_MAX;
  if (hit.ok) {
    let p = hit.p; let dy = scene_dynamic(p); if (nls() < 2 || dy.x < .01 || mover_within(dy) >= 0) { return false; }
    let n = hit.n; let pn = p + n * g_bias;
    let N = near_from_grid(pn, n, near_reach(near_levels(pn, i32(vu.near.z)))); if (N.cov < 1.) { return false; }
    let mat = surf_mat(p, hit.id); let spec = !lambert(mat); var Q: SpecQ;
    if (spec) { Q = spec_quads(pn, n, mat); if (!Q.ok) { return false; } }
    let D = dl_unpack(hist[g_di]); var sp: vec3f;
    c = shade_sum(mat, rd, n, spec, max(N.T, vec3f(0.)) + D.E, select(Q.L, Q.base, coated(mat)), Q.L, D.S, &sp);
    if (DBG == 4u) { c = sp; }
    t = length(p - frame.eye.xyz);
  } else { c = select(vec3f(.05, 0., .05), sky_seen(rd), DBG == 0u); }
  if (vu.jit.z == 0.) { textureStore(out_tex, pix, vec4f(tonemap(c), 1.)); }
  textureStore(samples, pix, min(vec4f(c, t), vec4f(SAMPLE_MAX)));
  return true;
}
// pixel i of the list's e-th tile, if it is one of those left (else one past the image)
fn quick_left(e: u32, i: u32) -> vec2u {
  let none = vec2u(1u << 20u); if (e >= lists[0]) { return none; }
  let k = 8u + 3u * e; if (((lists[k + 1u + (i >> 5u)] >> (i & 31u)) & 1u) == 0u) { return none; }
  let w = lists[k]; return 8u * vec2u(w & 0xffffu, w >> 16u) + vec2u(i & 7u, i >> 3u);
}

// The picture until the page's shaders have compiled (web; viewer.rs encode_start): the raster G-buffer's colours under
// an even light that is brighter on surfaces facing up, in units of the exposure. It reads no distance field, probe or
// light, so it compiles in a moment.
@compute @workgroup_size(8, 8)
fn start_main(@builtin(global_invocation_id) gid: vec3u) {
  let res = vec2u(frame.res); if (any(gid.xy >= res)) { return; }
  let px = vec2i(gid.xy); let gn = gb_normal(px);
  var c = sky_seen(cam_dir(vec2f(gid.xy) + .5, frame.res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz));
  if (gn.w > 0.) {
    let ga = textureLoad(gb_alb, px, 0); let mat = material(gb_point(px), gn.w - 1.);
    c = mat.em + select(mat.alb, ga.rgb, ga.w > .5) * (.6 + .25 * gn.y + .1 * gn.x) / frame.expo;
  }
  textureStore(out_tex, px, vec4f(tonemap(c), 1.));
}

// The direct pass (DL_PASS): per pixel, the direct irradiance and highlights shade adds, as direct_px and direct_spec
// evaluate them (the highlights of the lights beyond the lobe's traced interval, which lobe_t_end gives without the
// cone), into the view scratch slots the view pass reads.
// Shadow quality (setting shadowQuality, viewer.rs SHADOW_QUALITY): the pixels on a grid of stride s = vu.dl.y (every
// s-th column of every s-th row; s = 1: all) march their shadow factors (dl_main), keeping them in the view scratch
// after the tiles, and dl_fill_main gives each pixel every light's factor from the four marched corners of its
// grid cell: bilinear weights, over the corners on its surface (within s pixel footprints of its plane, and at least
// two; normals within 25 degrees). A pixel with no corner on its surface (a sliver narrower than the grid) takes the
// corner nearest its plane, and with no marched corner at all (each one the sky) its lights unshadowed. The corners
// keep each light's factor times their cone's share above their plane (lookup.wgsl plane_share: for a marched light
// its share of the cone before the plane's quotient), and the pixel divides the weighted mean by its own plane's
// share, as its own march would (on a curved surface each pixel's plane differs; on a flat one the factor passes
// through). Only the corners that evaluated a light count for it: one below a corner's horizon or too faint there is
// unknown to that corner, and a light no corner knows (faint or below the horizon at all four) takes its factor from
// the probes where it reaches the pixel (dl_fill_px). Its highlights see these factors. dl_fill_main has no march. The
// grid is the same every frame.
// Most cells hold one smooth surface under light that hardly changes across them (dl_edge_main finds them): a matte
// pixel there takes the irradiance itself from the marched corners (dl_smooth) and visits no light.
fn dl_stride() -> u32 { return u32(vu.dl.y); }
// a marched pixel's entries: its factors times their plane shares (S_WORDS words) and in word 7 the lights it
// evaluated (S_WORDS <= 6), and at strides above 1 a third, its irradiance and (w) 1 if the cell whose first corner it is
// is smooth. After the quarter-rate reflections' (spec_at), grid columns ceil(res.x / 2) at most
// (viewer.rs nfac); at stride 1, where only the pixel itself reads them, its two slots of the pass's results.
fn dl_fac_at(px: vec2u) -> vec2u {
  let s = dl_stride(); let w = u32(frame.res.x);
  if (s == 1u) { return vec2u(0u, npx()) + px.y * w + px.x; }
  let nt = (vec2u(frame.res) + 7u) / 8u; let r = px / s;
  let k = 2u * npx() + quads_n() + TILE_N * nt.x * nt.y + 3u * (r.y * ((w + s - 1u) / s) + r.x);
  return vec2u(k, k + 1u);
}
// The refined samples (dl_main), after the grid's entries: sample t's two entries, laid out as the grid's. The
// entry before them holds the samples' step q, and in y whether the passes are at the listed pixels (dl_own).
fn dl_grid() -> vec2u { return (vec2u(frame.res) + dl_stride() - 1u) / dl_stride(); }
fn dl_refined_at(t: u32) -> u32 {
  let nt = (vec2u(frame.res) + 7u) / 8u; let g = dl_grid();
  return 2u * npx() + quads_n() + TILE_N * nt.x * nt.y + 3u * g.x * g.y + 1u + 2u * t;
}
// how many samples fit after the grid: from stride 4 on, at least 2x2 for every cell, and every pixel of a small image
// (viewer.rs nfac)
fn dl_room() -> u32 {
  let nq = quads(); let q4 = (vec2u(frame.res) + 3u) / 4u; let g = dl_grid(); var a = max(3u * nq.x * nq.y, 11u * q4.x * q4.y);
  if (dl_small()) { a = max(a, 3u * q4.x * q4.y + 128u * ((q4.x + 1u) / 2u) * ((q4.y + 1u) / 2u)); }
  let r = (a - min(3u * g.x * g.y, a)) / 2u;
  // the list of marches (viewer.rs set_target marches) takes every sample of the named settings up to 16.7 million pixels; past
  // DL_ROOM_MAX a pass would need more than 65535 workgroups for them, and dl_ask's word more than 20 bits
  let q8 = (vec2u(frame.res) + 7u) / 8u; return select(r, min(r, min(max(DL_ROOM_MIN, 4u * q8.x * q8.y), DL_ROOM_MAX)), dl_listed());
}
// an image small enough that every pixel of its shadow edges is marched: there strips a pixel wide are common, and which of them samples
// farther apart meet changes with TAA's offset, a flicker (viewer.rs DL_SMALL)
const DL_SMALL: u32 = 480000u;
fn dl_small() -> bool { return npx() <= DL_SMALL; }
fn dl_refine_max() -> u32 { return select(DL_REFINE_MAX, DL_ROOM_MIN, dl_small()); }
const DL_ROOM_MIN: u32 = 520000u;   // four for each point of viewer.rs SHADOW_QUALITY's grids
const DL_ROOM_MAX: u32 = 1048560u;  // 65535 * 64 / DL_MOST
fn dl_side(q: u32) -> u32 { return (dl_stride() + q - 1u) / q; }   // a refined cell's samples along a side
// The entry in the list plus 1 of px's cell if it is refined, else 0
fn dl_refined(px: vec2u) -> u32 {
  if (dl_stride() == 1u) { return 0u; }
  let at = bitcast<u32>(hist[dl_fac_at((px / dl_stride()) * dl_stride()).y].z); if (at == 0u) { return 0u; }
  let m = dl_side(u32(hist[dl_refined_at(0u) - 1u].x));
  return select(0u, at, at * m * m <= dl_room());
}
// The marched corners' packed factors, transposed: word w of the four corners in w[w] (S_WORDS <= 6), so a light's four
// factors are one byte of each component; m: the lights each corner evaluated; b: the corners' weights
// alone: none of them lies on the pixel's surface, b is that of the one nearest its plane
// odd: the lights here (g_lm) whose slot is another light's at a corner
struct DlCorners { w0: vec4u, w1: vec4u, w2: vec4u, w3: vec4u, w4: vec4u, w5: vec4u, m: vec4u, b: vec4f, alone: bool, odd: u32 }
// from the grid (at: the cell's entry in the list plus 1, 0: none), or in a refined cell from the samples around px, the
// next cell's first ones past its last
fn dl_corners(px: vec2u, p: vec3f, n: vec3f, at: u32) -> DlCorners {
  var s = dl_stride(); let cell = (px / s) * s; var c0 = cell; var st = vec2u(s); var m = 0u;
  if (at != 0u) {
    let q = u32(hist[dl_refined_at(0u) - 1u].x); m = dl_side(q); c0 = cell + ((px - cell) / q) * q;
    st = min(vec2u(q), cell + s - c0); s = q;
  }
  let fr = vec2f(px - c0) / vec2f(st);
  let fp = 2. * frame.tan_h / frame.res.y * dot(p - frame.eye.xyz, frame.fw.xyz);   // a pixel's footprint at p
  var C = DlCorners(); var dn = 1e30; var near = vec4f(0.);   // the corner nearest p's plane
  for (var j = 0u; j < 4u; j++) {
    let o = vec2u(j & 1u, j >> 1u); let q = c0 + o * st;
    if (any(vec2f(q) >= frame.res) || (s == 1u && j > 0u)) { continue; }
    let gn = gb_normal(vec2i(q));
    if (gn.w <= 0.) { continue; }
    var k = vec2u(0u);
    if (at != 0u) {
      let there = (q / dl_stride()) * dl_stride(); var e = at; if (any(there != cell)) { e = dl_refined(q); if (e == 0u) { continue; } }
      let c = (q - there) / s; k.x = dl_refined_at((e - 1u) * m * m + c.y * m + c.x); k.y = k.x + 1u;
    } else { k = dl_fac_at(q); }
    let e = vec4u(0u, 1u, 2u, 3u) == vec4u(j);
    let f = bitcast<vec4u>(hist[k.x]); let g = bitcast<vec4u>(hist[k.y]);
    C.w0 = select(C.w0, vec4u(f.x), e); C.w1 = select(C.w1, vec4u(f.y), e); C.w2 = select(C.w2, vec4u(f.z), e);
    C.w3 = select(C.w3, vec4u(f.w), e); C.w4 = select(C.w4, vec4u(g.x), e); C.w5 = select(C.w5, vec4u(g.y), e);
    let pq = gb_point(vec2i(q)); let odd = odd_at(pq) & g_lm.on; C.odd |= odd;
    C.m = select(C.m, vec4u(g.w & ~odd), e);
    let d = abs(dot(n, pq - p));
    if (d < dn) { dn = d; near = select(vec4f(0.), vec4f(1.), e); }
    if (dot(gn.xyz, n) < .9 || d > max(f32(s), 2.) * fp) { continue; }
    let b = select(1. - fr, fr, o == vec2u(1u));
    C.b = select(C.b, vec4f(max(b.x * b.y, 1e-4)), e);
  }
  if (all(C.b == vec4f(0.))) { C.b = near; C.alone = true; }
  return C;
}
// light slot i's factors times plane share at the four corners
fn dl_corner_facs(C: DlCorners, i: u32) -> vec4f {
  var w = select(select(C.w0, C.w1, (i & 4u) != 0u), select(C.w2, C.w3, (i & 4u) != 0u), i >= 8u);
  if (S_WORDS > 4u) { w = select(w, select(C.w4, C.w5, (i & 4u) != 0u), i >= 16u); }
  return vec4f((w >> vec4u(8u * (i & 3u))) & vec4u(255u)) / 255.;
}
// that of the corners that know it; negative: none does
fn dl_corner_fac(C: DlCorners, i: u32) -> f32 {
  let b = C.b * vec4f((C.m >> vec4u(i)) & vec4u(1u)); let s = dot(b, vec4f(1.));
  return select(-1., dot(b, dl_corner_facs(C, i)) / s, s > 0.);
}
// The slots that may light the pixel: one whose factor is 0 at every corner that knows it doesn't. (One that no corner knows may: in a
// refined cell those are lights whose factor the samples don't tell, not lights that don't reach them.)
fn dl_may(C: DlCorners) -> u32 {
  let on = select(vec4u(0u), vec4u(0xffffffffu), C.b > vec4f(0.)); let k = C.m & on; let known = k.x | k.y | k.z | k.w;
  var f = Words(); for (var i = 0u; i < S_WORDS; i++) {
    var w = select(select(C.w0, C.w1, (i & 1u) != 0u), select(C.w2, C.w3, (i & 1u) != 0u), i >= 2u); if (i >= 4u) { w = select(C.w4, C.w5, i == 5u); }
    w &= on; set_word(&f, i, w.x | w.y | w.z | w.w);
  }
  return lit_slots(f) | ~known;
}
// The lights that reach a pixel and whose factors its corners can't tell: all, if none of them lies on its surface (a strip narrower
// than they are apart: they are on other surfaces, and on others in the next frame, as TAA's offset has it); in a
// refined cell (at) those about which the samples on its surface disagree: a shadow's edge runs between them, and where can't be told
// from them.
const DL_APART: f32 = .35;
fn dl_unsure(p: vec3f, n: vec3f, at: u32, C: DlCorners) -> u32 {
  // (of a light whose slot is another one's at the corners: those that none of them knows)
  var ask = ALL_SLOTS;
  if (!C.alone && (at == 0u || C.b.x == 1.)) { ask = C.odd; }   // (a sample is sure of its own)
  let ro = p + n * px_lift(); var r = 0u;
  for (var m = dl_slots() & ask; m != 0u; m &= m - 1u) {
    let i = firstTrailingBit(m);
    if (!C.alone && ((C.odd >> i) & 1u) != 0u) { if (dl_corner_fac(C, i) >= 0.) { continue; } }
    else if (!C.alone) {
      let on = (C.b > vec4f(0.)) & (((C.m >> vec4u(i)) & vec4u(1u)) != vec4u(0u)); let f = dl_corner_facs(C, i);
      let a = select(vec4f(1.), f, on); let b = select(vec4f(0.), f, on);
      if (max(max(b.x, b.y), max(b.z, b.w)) - min(min(a.x, a.y), min(a.z, a.w)) <= DL_APART) { continue; }
    }
    if (dl_lit(i, p, n, ro).s > 0.) { r |= 1u << i; }
  }
  return r;
}
// Which of the lights m, none of which a corner knows, are blocked by the surface of a corner that faces away from them: a ledge
// or a reveal narrower than the grid, on a wall in its own shade. The ray toward the light meets that corner's plane, and the
// G-buffer shows the surface there. (Over the edge of a roof the ray leaves the wall's plane, or meets it above the wall.)
fn dl_behind(px: vec2u, p: vec3f, n: vec3f, ro: vec3f, m: u32) -> u32 {
  let s = dl_stride(); if (s == 1u) { return 0u; }
  let c0 = (px / s) * s; let fp = 2. * frame.tan_h / frame.res.y * dot(p - frame.eye.xyz, frame.fw.xyz); let at = vec2f(px) + .5 + vu.jit.xy;
  var r = 0u;
  for (var b = m; b != 0u; b &= b - 1u) {
    let i = firstTrailingBit(b); let L = dl_lit(i, p, n, ro);
    for (var j = 0u; j < 4u; j++) {
      let q = c0 + vec2u(j & 1u, j >> 1u) * s; if (any(vec2f(q) >= frame.res)) { continue; }
      let c = gb_normal(vec2i(q)); if (c.w <= 0.) { continue; }
      let pc = gb_point(vec2i(q)); let h = dot(p - pc, c.xyz); let away = -dot(L.l, c.xyz);
      if (h <= 0. || h >= away * L.tmax) { continue; }
      let hit = cam_px(p + L.l * (h / away), frame.eye.xyz, frame.rt.xyz, frame.up.xyz, frame.fw.xyz, frame.res, frame.tan_h);
      if (hit.z <= 0.) { continue; }
      // (at least two pixels on: past the ledge itself)
      let d = hit.xy - at; let e = vec2i(floor(vec2f(px) + .5 + d * max(1., 2. / max(length(d), 1e-3))));
      if (any(e < vec2i(0)) || any(vec2f(e) >= frame.res)) { continue; }
      let g = gb_normal(e);
      if (g.w > 0. && dot(g.xyz, c.xyz) > .9 && abs(dot(gb_point(e) - pc, c.xyz)) < 2. * fp) { r |= 1u << i; break; }
    }
  }
  return r;
}
// A pixel's direct light (dl_fill_main): each light's irradiance and highlight in one visit, through the
// factor of the pixel's corners. A light whose factor is 0 adds nothing and isn't evaluated (dl_may). Lights no corner (nor the grid's, in a refined cell) knows that reach the pixel (the corners
// lie on surfaces facing away from them: a sliver beside an edge, the last rows of the screen) are visited again, unless
// that surface blocks them (dl_behind), with the probes' factors, as weak lights take them; unshadowed where no probe covers p. The lights past
// the slots come one by one, all with the one factor that the probes keep for them (dl_probes).
struct DlOut { E: vec3f, S: vec3f }
// as the view pass reads it, in half floats: one entry a pixel
fn dl_pack(D: DlOut) -> vec4f {
  let E = min(D.E, vec3f(65000.)); let S = min(D.S, vec3f(65000.));
  return bitcast<vec4f>(vec4u(pack2x16float(E.rg), pack2x16float(vec2f(E.b, S.r)), pack2x16float(S.gb), 0u));
}
fn dl_unpack(h: vec4f) -> DlOut {
  let w = bitcast<vec4u>(h); let m = unpack2x16float(w.y);
  return DlOut(vec3f(unpack2x16float(w.x), m.x), vec3f(m.y, unpack2x16float(w.z)));
}
var<private> g_dl: DlOut;
var<private> g_dl_sh: f32;   // the shadow factor of dl_add's light
fn dl_add(L: Lit, f: f32, n: vec3f) {
  g_dl_sh = min(f / plane_share(px_lift(), L.tmax, n, L.l, L.tan_a), 1.);
  g_dl.E += L.K * (L.s * g_dl_sh);
}
// at, C0: its refined cell and corners. own: the lights marched for the pixel itself (dl_own): g_dl_f holds their factors.
fn dl_fill_px(px: vec2u, p: vec3f, n: vec3f, mat: Material, at: u32, C0: DlCorners, own: u32) {
  let spec = !lambert(mat); let V = -px_ray(vec2f(px)); var C = C0;
  let ro = p + n * px_lift();
  var S: SpecSurf;
  if (spec) {
    var ends = vec2f(0.);   // (a coated pixel's own lobe is traced only where the coat's isn't alone: COAT_ONE)
    if (!DIRECT_ONLY && frame.gi != 0u) {
      let e = lobe_t_end(p + n * g_bias, traced_rough(mat)); ends = vec2f(select(e, 0., coated(mat)), e);
      if (coated(mat) && !COAT_ONE) { ends.x = lobe_t_end(p + n * g_bias, mat.rough); }
    }
    S = spec_surf(n, V, mat, ends);
  }
  // the first turn: the lights the corners know, and the lights past the slots; then those left
  var miss = 0u; var fr = 0.; var probes = false;
  for (var t = 0u; t < 3u; t++) {
    var todo = g_lm.on & select(miss, ALL_SLOTS, t == 0u) & (dl_may(C) | own); miss = 0u;
    if (probes || (t == 0u && rest_n() > 0u)) {
      let g = dl_probes(p, n, ro);
      if (t == 0u) { fr = dl_rest(g); }
      else {
        // one corner that knows every light, with the probes' factors
        C.b = vec4f(1., 0., 0., 0.); C.m = vec4u(ALL_SLOTS);
        var u = Words(); for (var v = 0u; v < S_VEC; v++) { u[v] = select(vec4u(0xffffffffu), g[v], g_pf_ok); }
        C.w0 = vec4u(u[0].x); C.w1 = vec4u(u[0].y); C.w2 = vec4u(u[0].z); C.w3 = vec4u(u[0].w);
        if (S_VEC == 2u) { C.w4 = vec4u(u[S_VEC - 1u].x); C.w5 = vec4u(u[S_VEC - 1u].y); }
      }
    }
    rest_begin(t == 0u);
    loop {
      var i = REST; var f = fr; var Q: Light;
      if (todo != 0u) {
        i = firstTrailingBit(todo); todo &= todo - 1u;
        f = select(dl_corner_fac(C, i), factor(g_dl_f, i), (own & (1u << i)) != 0u); if (f == 0.) { continue; }
        Q = slot_light(i);
      } else { let l = rest_next(); if (l == NO_LIGHT) { break; } Q = light_at(l); }
      g_dl_sh = 0.; if (f == 0.) { continue; }
      let L = lit_light(Q, p, n, ro);
      if (L.s > 0.) {
        if (f < 0.) { miss |= 1u << i; continue; }
        // (the probes' factor of the lights past the slots is a share already)
        dl_add(L, select(f, f * plane_share(px_lift(), L.tmax, n, L.l, L.tan_a), CROWDED && i == REST), n);
      } else if (Q.kind != LIGHT_RECT) { continue; }
      if (spec) { g_dl.S += spec_light(S, p, Q, g_dl_sh); }
    }
    if (miss == 0u) { break; }
    // what a refined cell's samples don't know, the grid's corners may
    if (t == 0u && at != 0u) { C = dl_corners(px, p, n, 0u); continue; }
    miss &= ~dl_behind(px, p, n, ro, miss); if (miss == 0u) { break; }
    probes = true;
  }
}
// The lights' factors at p from the probes: on a rigid mover from its own. g_pf_ok false: none covers p
fn dl_probes(p: vec3f, n: vec3f, ro: vec3f) -> Words {
  g_pf_ok = false; if (!VIS_CACHE) { return Words(); }
  let f = field_at(p); if (on_rigid_mover(f, p)) { return mover_factors(hit_mover(f, p), ro, n); }
  return probe_factors(ro, n);
}
// of these the one that the lights past the slots share (0 where no probe knows it: they are the faintest here)
fn dl_rest(f: Words) -> f32 { return select(0., factor(f, REST), g_pf_ok && (g_pf_odd & REST_BIT) == 0u); }
// A pixel's irradiance (g_dl.E) from the corners of a smooth cell, where it lies on their surface: within s pixel
// footprints of its plane, and its normal within 2 degrees of theirs interpolated
fn dl_smooth(px: vec2u, p: vec3f, n: vec3f) -> bool {
  let s = dl_stride(); if (s == 1u) { return false; }
  let c0 = (px / s) * s; let k = dl_fac_at(c0).x + 2u; let e = hist[k];
  if (e.w == 0.) { return false; }
  let fr = vec2f(px - c0) / f32(s); let b = vec4f((1. - fr.x) * (1. - fr.y), fr.x * (1. - fr.y), (1. - fr.x) * fr.y, fr.x * fr.y);
  let c = vec2i(c0); let d = i32(s); let up = 3u * dl_grid().x;
  let N = b.x * textureLoad(gb_nrm, c, 0).xyz + b.y * textureLoad(gb_nrm, c + vec2i(d, 0), 0).xyz
    + b.z * textureLoad(gb_nrm, c + vec2i(0, d), 0).xyz + b.w * textureLoad(gb_nrm, c + d, 0).xyz;
  let fp = 2. * frame.tan_h / frame.res.y * dot(p - frame.eye.xyz, frame.fw.xyz);
  if (dot(n, N) < .9994 * length(N) || abs(dot(n, gb_point(c) - p)) > f32(s) * fp) { return false; }
  g_dl.E = b.x * e.rgb + b.y * hist[k + 3u].rgb + b.z * hist[k + up].rgb + b.w * hist[k + up + 3u].rgb;
  return true;
}
// One light as direct light takes it at p (normal n; shadow rays from ro): irradiance K s unshadowed, the part above the
// receiver's horizon only (sphere_illum, rect_illum clip it; the sun's cosine); its shadow cone: axis l, length tmax,
// half-angle tangent tan_a. s <= 0: it doesn't reach p. The same light as lookup.wgsl direct_light_m gives a hit.
struct Lit { K: vec3f, s: f32, l: vec3f, tmax: f32, tan_a: f32 }
fn lit_sun(Q: Light, n: vec3f, ro: vec3f) -> Lit {
  let l = normalize(Q.p); let c = dot(n, l);
  return Lit(Q.col * c, select(0., 1., c > 0.), l, sun_end(ro, l, 0.), Q.r);
}
fn lit_sphere(Q: Light, p: vec3f, n: vec3f, ro: vec3f) -> Lit {
  let lv = Q.p - p; let D = length(lv); let sin_a = min(Q.r / max(D, 1e-3), .999);
  let f = sphere_illum(dot(n, lv / D), sin_a);
  let lr = Q.p - ro; let Dr = length(lr);
  return Lit(Q.col * f, select(0., light_window(Q, D), f > 0.), lr / Dr, max(Dr - Q.r, .01), sin_a / sqrt(1. - sin_a * sin_a));
}
// rectangles: shadowed toward the centre, with a penumbra of the rectangle's solid angle (tan_a; its axes: rect_axes): its area seen
// at angle cos = |l . a| / |a| (radius re sqrt(cos), re the radius of a disc of its area). A rectangle seen edge-on is a
// thin sliver in its own plane; a disc of its full area would reach past that plane, where the surface around the
// rectangle (a ceiling) would read as an occluder. The cone stops where its rim comes to that plane (rect_short).
fn lit_rect(Q: Light, p: vec3f, n: vec3f, ro: vec3f) -> Lit {
  let m = light_mid(Q); let f = rect_illum(p, n, Q.p, Q.e1, Q.e2) * light_window(Q, length(m - p));
  let lv = m - ro; let D = length(lv); let l = lv / D;
  let a = cross(Q.e1, Q.e2); let la = length(a); let re = sqrt(la / PI); let ca = abs(dot(l, a)) / la;
  return Lit(Q.col, f, l, D * (1. - rect_short(re, ca, D, shadow_slack(m))), re * sqrt(ca) / D);
}
// The pixels' shadow cone. Probes and ray hits, whose light is read a cell away, take lookup.wgsl's dl_cone; this one
// steps along the ray as that one does, and joins a ray's occluders by their sides instead of bounding their sum.
// The light's half axes over its distance, seen from the ray's start: those of a rectangle, whose penumbra is longer one way than
// the other (rect_axes; 0: round, tan_a).
var<private> g_ax: array<vec3f, 2>;
// the share of the disc that a straight edge at x (in radii) covers
fn edge_cover(x: f32) -> f32 { return 1. - smoothstep(-1., 1., x); }
// Several occluders on one ray. C: what covers the disc so far, xy the open side's direction weighted by cover, z the cover.
// Another one covers c, open toward g; c0: the cover that remained between the two, which they share (they may be one
// occluder). The lesser one's rest adds nothing on the greater one's side, its share of what is open across it,
// and as much as fits opposite it.
fn cover_add(C: vec3f, g: vec2f, c: f32, c0: f32) -> vec3f {
  let b = g / max(length(g), 1e-6); let cs = dot(C.xy / max(length(C.xy), 1e-6), b);
  let hi = max(C.z, c); let lo = max(min(C.z, c) - c0, 0.); let ind = lo * (1. - hi);
  return vec3f(C.xy + b * c, hi + select(mix(ind, min(lo, 1. - hi), -cs), ind * (1. - cs), cs > 0.));
}
const DL_SPLIT: f32 = .02;   // the cover that must be given back after a lit-side minimum for it to count as an occluder of its own
// The disc's visible share past every occluder the ray meets. Each covers a share of the disc on one side of it: a solid run
// by its silhouette (dl_escape), whose nearest exits also give the open side, and one the ray passes by its closest
// approach, whose side the distances at the rim give (4 more samples, taken only once a second occluder is met or this one is left behind).
// cover_add joins them by their sides.
fn dl_cone(ro: vec3f, rd: vec3f, tmax: f32, tan_a_in: f32, sk: vec2f) -> f32 {
  var res = 1.; var vis = 1.; var t = select(.01, sk.y, .01 >= sk.x && .01 < sk.y);
  var C = vec3f(0.);                                                              // the occluders seen (cover_add)
  var xc = 1.; var x_p = 1.; var tm = t;                                          // the lit-side minimum tracked, its t
  var xs = 1.;                                                                    // the widest opening since the last occluder
  let tan_a = max(tan_a_in, .004);
  let legacy = (VSKIP & 32u) != 0u;
  let ax = vec2f(length(g_ax[0]), length(g_ax[1])); let rect = min(ax.x, ax.y) > .004;
  let deep = select(tan_a, max(ax.x, ax.y), rect);                                // the depth that blocks the whole light, over t
  var dyn = vec2f(select(-1e9, 1e9, g_sh_static)); var t_e = 0.;                  // 1e9: never read (g_sh_static)
  var t_p = t; var d_p = 1.;                                                      // previous sample (t, distance)
  var t_in = -1.;                                                                 // entry crossing of the current solid run
  var sp = vec3f(1., 0., -1.);                                                    // the field's level stretch (march_level)
  var d = 0.; var solid = false; var inside = false;                              // the last sample: its distance, an occluder's, inside it
  var n = 0; var least = 0.;                                                      // samples taken, the last step's least length (sh_least)
  var rx = false; var cp = 0.; var st_p = 0.;                                     // the last step was a longer one; the last sample's clearance, its plain step
  // the run's escape: the next tap (-1: none, the ray's samples), their number, the cross-sections' t, the distance
  // of the moving objects at the section's centre, the direction's distance at the rim, the exits
  var tap = -1; var taps = 0; var tc = vec2f(0.); var dyn_m = 1e9; var dr = 0.; var ex = vec4f(0.);
  var e0 = 0.; var en = vec4f(0.);                                                // the depth at the centre, the exits by it
  // taps around a lit-side minimum instead (lit): its cover, the distances at the rim; done: it was the ray's last
  var lit = false; var done = false; var pc = 0.; var ri = vec4f(0.);
  if (SH_COUNT) { g_sh_stat.w += 1.; }
  loop {
    let mt = tap < 0;
    // a tap: k = -1 the section's centre, then per direction j the rim (k even) and r / 2 (odd), l off the ray
    let k = tap % 9 - 1; let j = k >> 1u; let tt = select(tc.x, tc.y, tap >= 9);
    let odd = (j & 1) == 1; let r = tt * select(tan_a, select(ax.x, ax.y, odd), rect);
    let half = (k & 1) == 1; let l = select(select(r, .5 * r, half), 0., k < 0);
    var q = ro + rd * select(tt, t, mt);
    if (!mt) {
      let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(rd.y) > .9);
      let e1 = normalize(cross(rd, up)); let e2 = cross(rd, e1);
      q += select(select(e1, e2, odd), select(g_ax[0] / max(ax.x, 1e-6), g_ax[1] / max(ax.y, 1e-6), odd), rect) * select(l, -l, j >= 2);
    }
    var L = march_level(q, ro, rd, t, mt, &sp); if (n > SH_FINE) { L = march_coarser(L, least); }
    var ds = 1e9; if (!g_sh_dyn && (mt || k >= 0 || !lit)) { ds = march_static(q, L); }
    // the moving objects only where the bound their last distance gives (lb) doesn't keep them farther
    var lb = select(dyn_m - l, dyn.x - abs(t - t_e), mt); if (select(k < 0 && !g_sh_static, legacy, mt)) { lb = -1e9; }
    let near = lb <= ds; var dy = vec2f(1e9, -1e9);
    if (near) { dy = march_dyn_px(q, L); if (SH_COUNT) { g_sh_stat.y += 1.; } }
    if (mt) {
      if (SH_COUNT) { g_sh_stat.x += 1.; }
      if (near) { dyn = dy; t_e = t; }
      var h = vec2f(ds, -1e9);                                                    // id irrelevant (never a light)
      if (near && dy.x <= ds) { h = dy; }                                         // dynamic is (or may be) nearest
      else if (legacy || (static_lights() && ds < max(.01, res * tan_a * t))) { h.y = march_static_id(q, L, ds); if (SH_COUNT) { g_sh_stat.z += 1.; } }
      d = h.x;
      // a longer step whose two samples' clear stretches don't meet: back to the plain one (trace, sdf_clip.wgsl)
      if (rx) { rx = false; if (cp + (SH_LIP * d - tan_a * t) / (1. + tan_a) < t - t_p) { t = t_p + st_p; n++; continue; } }
      solid = h.y == -1e9 || !is_direct_light(h.y);
      inside = solid && d < .001;
      if (inside) {
        // inside a solid run: the whole cone is blocked once a point is deeper than its radius
        if (-d >= deep * t) {
          let sl = march_skip(L);
          if (n == 0 && t < sl && sl < tmax) { t = sl; t_p = t; n++; continue; }   // out of the margin it starts in
          return 0.;
        }
        if (t_in < 0.) { t_in = mix(t_p, t, clamp(d_p / max(d_p - d, 1e-6), 0., 1.)); xc = 1.; }
        t_p = t; d_p = d;
        least = max(sh_least(.25 * tan_a * t, n, L), .01); t += max(-d, least);
      }
      // a solid run ends, at this open sample or at the ray's end: its escape
      if (t_in >= 0. && (!inside || t >= tmax)) {
        let t_out = select(mix(t_p, t, clamp(-d_p / max(max(d, 0.) - d_p, 1e-6), 0., 1.)), t_p, inside);
        tc = mix(vec2f(t_in), vec2f(t_out), vec2f(.25, .75)); taps = select(9, 18, tc.y - tc.x > .002);
        ex = vec4f(0.); en = vec4f(0.); dyn_m = 1e9; tap = 0; lit = false;
        continue;
      }
    } else {
      let dt = min(ds, dy.x);
      if (k < 0) { dyn_m = dy.x; e0 = max(-dt, 1e-5); }
      else {
        let on = vec4i(j) == vec4i(0, 1, 2, 3);
        if (lit) { ri = select(ri, vec4f(dt), on); }
        if (!half) { dr = dt; }
        if (half || dt < .001) {
          var e = 2.; var f = 2.;
          if (half) {
            let open = dt >= .001;
            e = max(select(1. - dr / r, .5 - dt / r, open), 1e-4);
            f = clamp(select(.5 - .5 * dt / (dr - dt), .5 * e0 / (e0 + dt), open), 1e-4, e);
          }
          ex = max(ex, select(vec4f(0.), vec4f(e), on)); en = max(en, select(vec4f(0.), vec4f(f), on));
        }
      }
      // the next tap: no r / 2 where the rim is solid or around a minimum
      tap++;
      if (tap % 9 > 0 && (tap % 9) % 2 == 0 && (lit || dr < .001)) { tap++; }
      if (tap % 9 == 0) { dyn_m = 1e9; }
      if (tap < taps) { continue; }
      tap = -1;
      if (lit) { C = cover_add(C, vec2f(ri.x - ri.z, ri.y - ri.w), pc, edge_cover(xs)); xs = x_p; }
      else {
        let v = dl_escape(en, ex); vis = min(vis, v); let w = select(1. / en, vec4f(0.), en >= vec4f(1.));
        C = cover_add(C, vec2f(w.x - w.z, w.y - w.w), 1. - v, edge_cover(xs)); xs = 0.;
      }
      if (!inside && !lit) {
        if (vis <= 0.) { return 0.; }
        t_in = -1.; xc = -1.; x_p = 0.;
      }
    }
    if (!inside) {
      if (solid && (mt || !lit)) {
        let x = d / (tan_a * t); res = min(res, x);
        // an occluder: a minimum of x below 1 that x then rises from by more than DL_SPLIT of cover
        if (xc < 0.) { xs = max(xs, x); if (x < x_p) { xc = x; tm = t; } }
        else if (x < xc) { xc = x; tm = t; }
        else if (xc < 1. && edge_cover(xc) - edge_cover(x) > DL_SPLIT) {
          pc = edge_cover(xc); tc = vec2f(tm); xc = -1.; x_p = x;
          taps = 9; ex = vec4f(0.); dyn_m = 1e9; tap = select(0, 1, g_sh_static); lit = true;
          continue;
        }
        x_p = x;
      } else { d = max(d, .01); }
      t_p = t; d_p = d;
      least = sh_least(.5 * tan_a * t, n, L);
      var st = max(max(min(d, .5), least), (SH_LIP * d - tan_a * t) / (1. + tan_a));
      if (legacy) { st = clamp(d, .002, .5); }
      cp = (SH_LIP * d - tan_a * t) / (1. + tan_a); st_p = st; let sr = SH_RELAX * cp;
      rx = solid && !legacy && sr > st && t + sr < tmax && (t >= sk.y || t + sr < sk.x || t + st >= sk.x); if (rx) { st = sr; }
      t += st;
      // across sk every sample keeps the cone's radius: none of them could change res, vis or C, unless a
      // minimum below 1 is being tracked (it may end at one of them)
      if (t >= sk.x && t < sk.y && (xc >= 1. || xc < 0.)) { t = sk.y; xs = 1.; x_p = 1.; rx = false; }
    }
    // its end, or out of samples in the open (SH_STEPS): by the count, whatever t and tmax are
    n++; let out = n >= SH_STEPS && !(t >= tmax);
    if (out && (t_in >= 0. || !(t < tmax))) { break; }
    if (t >= tmax || out) {
      // the last minimum: on its own it is res
      if (!done && C.z > 0. && t_in < 0. && xc >= 0. && xc < 1.) {
        pc = edge_cover(xc); tc = vec2f(tm); done = true;
        taps = 9; ex = vec4f(0.); dyn_m = 1e9; tap = select(0, 1, g_sh_static); lit = true;
        continue;
      }
      return min(min(smoothstep(-1., 1., res), vis), 1. - C.z);
    }
  }
  return 0.;
}
// A run's escape: the visible fraction of the cone's disc around a solid run of the ray, the share outside the run's silhouette
// seen along the ray. Lateral exits from the ray, in units of the cone's radius, are found in 4 directions 90 degrees
// apart in the cross-sections at both ends of the run, and each direction keeps the farther of the two (the
// silhouette of a run through a tilted slab spans both ends). Per cross-section a direction first samples the cone's
// rim (distance r): solid there counts as no exit within r. Otherwise one more sample at r/2 brackets the exit, which
// lies where the line between the distances at the bracket's ends crosses 0 (n; from the centre's depth, one sample
// per cross-section) and no farther than an open sample's position minus its distance (x). A straight edge at distance
// e, at angle a from the nearest direction, is met at e / cos a and e / sin a by that direction and its better
// neighbour, so e = 1 / sqrt(1/l1^2 + 1/l2^2) from the two; the neighbour counts by 1/l2^2 - 1 instead, which is 0 at
// the rim, where its exit is lost: the share has no step there. The disc is open beyond e (smoothstep(-1, 1, -e)).
// The far edge of a bar narrower than the disc adds the share beyond it: from the opposite direction, and as the edge
// turns toward the neighbour (q: 0 along the nearest direction, 1 halfway between the two), from the one opposite that
// too, both of which it must then leave open. It takes the exits x: a cross-section through a solid's corner leaves it
// on the far side as well, where the silhouette goes on, and x puts such an exit farther out than n does.
// Ids are not read (an emitter in the cross-section counts as occluder). n, x: the largest exit per direction (units
// of the cone's radius r; 1 or more: none within the disc's rim).
fn dl_escape(n: vec4f, x: vec4f) -> f32 {
  // 1 / exit per direction (0: no exit within the rim)
  let w = select(1. / n, vec4f(0.), n >= vec4f(1.)); let z = select(1. / x, vec4f(0.), x >= vec4f(1.));
  var jb = 0; for (var j = 1; j < 4; j++) { if (w[j] > w[jb]) { jb = j; } }
  let a = w[jb]; if (a <= 0.) { return 0.; }
  let nx = (jb + 1) % 4; let pv = (jb + 3) % 4; let b = max(w[nx], w[pv]);
  var v = smoothstep(-1., 1., -inverseSqrt(a * a + max(b * b - 1., 0.)));
  let o = z[(jb + 2) % 4];
  if (o > 0.) {
    let q = b * b / (a * a); let m = select(z[nx], z[pv], w[nx] >= w[pv]); let g = max(m * m - 1., 0.);
    v += smoothstep(-1., 1., -inverseSqrt(o * o + q * g)) * mix(1., min(g, 1.), q);
  }
  return min(v, 1.);
}
// The shadow cone's axes toward a rectangle (g_ax): its edges seen along l from distance D, halved and scaled by 2 / sqrt(pi) so that
// the ellipse they span has its area. (lookup.wgsl rect_long bounds the longer one.)
fn rect_axes(e1: vec3f, e2: vec3f, l: vec3f, D: f32) {
  g_ax[0] = (e1 - l * dot(e1, l)) * (RECT_AX / D); g_ax[1] = (e2 - l * dot(e2, l)) * (RECT_AX / D);
}
// A marched pixel's lights: every light's factor times its plane share, 8 bits each, in g_dl_f.
// At most DL_MOST of them are marched, the strongest by what they would give the pixel unshadowed; the others take
// the factor that the probes keep, as probe-ray hits do. For no shadow to jump where two lights change places in that order,
// a light's own factor counts by g_dl_w, which falls to 0 as its strength falls to that of the first light left out
// (dl_rank); the probes' makes up the rest. Whether a light is proved blocked or clear doesn't enter: the choice would
// change from one tile to the next. On moving objects (px_moves), and where no probe covers the pixel, the strongest count whole, and the others take the mean factor of
// those (dl_sum_main).
// dl_known gives the lights that reach p, those to march, and the factors known without a march: a light proved blocked
// (for the pixel's whole tile, tile_light_main) has factor 0, one proved clear for the whole
// tile its plane share. A light is weak whose unshadowed irradiance at the pixel is at most weak_share / N of that of
// all N lights reaching it (proved blocked or not, as above): together at most that share of it, so the probes' coarser
// shadow, which they take, can move it by no more than that (the shadow quality setting's DL_WEAK).
// dl_rays marches lights in one loop, a light a pass, so all share one call site of the march. A march skips the stretch
// the tile's proof covered, and reads the static field only where the tile's cones toward the light are proved clear of
// moving objects.
const DL_FADE: f32 = 1.25;   // a light this much stronger than the first left out counts by its own factor alone
var<private> g_dl_f: Words;
var<private> g_dl_w: array<f32, S_SLOTS>;     // how much a light's own factor counts, in 63rds
var<private> g_dl_lum: array<f32, S_SLOTS>;   // what it would give unshadowed
fn dl_put8(i: u32, x: u32) {   // adds to light i's factor
  let v = select(0u, i / 16u, S_VEC == 2u); let on = vec4u(0u, 1u, 2u, 3u) == vec4u((i >> 2u) & 3u); let sh = vec4u(8u * (i & 3u));
  let a = min(vec4u(x), 255u - ((g_dl_f[v] >> sh) & vec4u(255u)));
  g_dl_f[v] += select(vec4u(0u), a << sh, on);
}
fn dl_put(i: u32, f: f32) { dl_put8(i, u32(clamp(f, 0., 1.) * 255. + .5)); }
fn lit_light(Q: Light, p: vec3f, n: vec3f, ro: vec3f) -> Lit {
  if (Q.kind == LIGHT_SUN) { return lit_sun(Q, n, ro); }
  if (Q.kind == LIGHT_SPHERE) { return lit_sphere(Q, p, n, ro); }
  return lit_rect(Q, p, n, ro);
}
// the light of slot i, by the block that its callers took (g_lm)
fn dl_lit(i: u32, p: vec3f, n: vec3f, ro: vec3f) -> Lit { return lit_light(slot_light(i), p, n, ro); }
fn dl_slots() -> u32 { return g_lm.on; }
fn dl_lum(L: Lit) -> f32 { return dot(L.K, vec3f(.2126, .7152, .0722)) * L.s; }
fn dl_skip(tk: u32, i: u32) -> vec2f {   // the stretch of light i's rays that tile tk's proof covers
  let c = select(vec4f(0.), vec4f(1.), vec4u(0u, 1u, 2u, 3u) == vec4u(i & 3u));
  return vec2f(dot(hist[tk + TILE_SKIP + i / 4u], c), dot(hist[tk + TILE_SKIP + SLOT_WORDS + i / 4u], c));
}
fn dl_clear(sk: vec2f, tmax: f32) -> bool { return sk.x <= .01 && sk.y >= tmax; }
// whether pixel px (its point p) is a moving object's: the probes around it stand in the room, or in the object itself,
// and their shadows aren't its surface's
fn px_moves(px: vec2u, p: vec3f) -> bool { return on_skin(p, gb_normal(vec2i(px)).w - 1.) || on_rigid_mover(field_at(p), p); }
// Light i's bit if it reaches the point, with its g_dl_lum. (Its callers loop over the lights with one call site of
// dl_lit each: GPU compilers inline every call.)
fn dl_reach(i: u32, L: Lit) -> u32 {
  g_dl_w[i] = 1.; if (!(L.s > 0.)) { return 0u; }
  g_dl_lum[i] = dl_lum(L); return 1u << i;
}
// g_dl_w of the lights `known` that reach a point, by their g_dl_lum; returns those left out
fn dl_rank(known: u32) -> u32 {
  let most = u32(vu.dl.w); if (countOneBits(known) <= most) { return 0u; }
  var out = 0u; var first = 0.;   // the lights left out, and the strongest of those
  for (var m = known; m != 0u; m &= m - 1u) {
    let i = firstTrailingBit(m); let x = g_dl_lum[i]; var above = 0u;
    for (var o = known; o != 0u; o &= o - 1u) { let j = firstTrailingBit(o); if (g_dl_lum[j] > x || (g_dl_lum[j] == x && j < i)) { above++; } }
    if (above >= most) { out |= 1u << i; first = max(first, x); }
  }
  for (var m = known; m != 0u; m &= m - 1u) {
    let i = firstTrailingBit(m);
    g_dl_w[i] = select(round(63. * smoothstep(first, DL_FADE * first, g_dl_lum[i])) / 63., 0., (out & (1u << i)) != 0u);
  }
  return out;
}
fn dl_whole(known: u32, out: u32) {   // the strongest count whole instead
  for (var m = known; m != 0u; m &= m - 1u) { let i = firstTrailingBit(m); g_dl_w[i] = select(1., 0., (out & (1u << i)) != 0u); }
}
// The tile's proofs hold for origins in its ball: all of the grid's, and most of a refined cell's
fn dl_proved(tk: u32, ro: vec3f) -> bool { let tc = hist[tk]; return !NO_TILES && length(ro - tc.xyz) + g_bias - frame.bias <= tc.w; }
// the slots that tile tk's proofs, which go by the block at its middle, tell of
fn dl_same(tk: u32, proved: bool) -> u32 { if (!proved) { return 0u; } return ALL_SLOTS & ~odd_at(hist[tk].xyz); }
// mean: no probe covers p, and lights are left out; E: the irradiance of the lights that wait for no march (with mean only of
// those past the slots)
struct DlKnown { known: u32, todo: u32, mean: bool, E: vec3f }
fn dl_known(px: vec2u, p: vec3f, n: vec3f, mask: u32, weak_share: f32) -> DlKnown {
  if (frame.direct == 0u) { return DlKnown(0u, 0u, false, vec3f(0.)); }
  let lift = px_lift(); let ro = p + n * lift;
  let tk = tile_at(px); let proved = dl_proved(tk, ro);
  g_lm = light_map(p); let same = dl_same(tk, proved);
  let tm = select(vec3u(0u), vec3u(hist[tk + TILE_MASK].xyz), proved) & vec3u(same);   // clear, clear of movers, blocked
  var all = 0u; for (var m = dl_slots(); m != 0u; m &= m - 1u) { let i = firstTrailingBit(m); all |= dl_reach(i, dl_lit(i, p, n, ro)); }
  let out = dl_rank(all); let known = all & mask;
  var tot = 0.; for (var m = all; m != 0u; m &= m - 1u) { tot += g_dl_lum[firstTrailingBit(m)]; }
  let weak = weak_share * tot / f32(max(countOneBits(all), 1u));
  // those not proved blocked, those of them that are weak, those that the probes' factors count for
  var open = 0u; var wk = 0u; var part = 0u;
  for (var m = known; m != 0u; m &= m - 1u) {
    let i = firstTrailingBit(m); let b = 1u << i;
    if (g_dl_w[i] < 1.) { part |= b; }
    if ((tm.z & b) != 0u) { continue; }
    open |= b; if ((tm.x & b) == 0u && g_dl_lum[i] <= weak) { wk |= b; }
  }
  var f = Words(); g_pf_ok = false; var moves = false;
  if ((wk | part) != 0u || rest_n() > 0u) { moves = px_moves(px, p); if (!moves || rest_n() > 0u) { f = dl_probes(p, n, ro); } }
  let pf = g_pf_ok && !moves; let fr = select(-1., dl_rest(f), g_pf_ok && (g_pf_odd & REST_BIT) == 0u);   // (-1: not known)
  // (one whose slot is another light's at a probe is marched whole)
  if (pf) { wk &= ~g_pf_odd; for (var m = part & g_pf_odd; m != 0u; m &= m - 1u) { g_dl_w[firstTrailingBit(m)] = 1.; } }
  if (!pf) { wk = 0u; if (part != 0u) { dl_whole(all, out); } }
  // the lights past the slots, with their shared factor; first: what the strongest of those in sight would give unshadowed. Which lights
  // those are changes from a block to the next, and no shadow may jump there: a light's own factors count by fade(its strength), which
  // falls to 0 there, and the shared one makes up the rest
  var rest = vec3f(0.); var first = 0.;
  rest_begin(fr >= 0.);
  loop {
    let id = rest_next(); if (id == NO_LIGHT) { break; }
    let L = lit_light(light_at(id), p, n, ro); if (L.s <= 0.) { continue; }
    rest += L.K * (L.s * fr); first = max(first, dl_lum(L));
  }
  let mean = !pf && part != 0u; var todo = 0u; var E = rest;
  for (var m = known; m != 0u; m &= m - 1u) {
    let i = firstTrailingBit(m); let b = 1u << i; let Q = slot_light(i); let L = lit_light(Q, p, n, ro); let share = plane_share(lift, L.tmax, n, L.l, L.tan_a);
    var w = select(g_dl_w[i], 0., (wk & b) != 0u); var o = 0.;   // o: the probes' share of its factor
    if (pf && w < 1.) { o = (1. - w) * factor(f, i); }
    if (first > 0. && !mean) { let s = smoothstep(first, DL_FADE * first, g_dl_lum[i]); w = round(63. * w * s) / 63.; o = mix(fr, o, s); g_dl_w[i] = w; }
    if (o > 0.) { dl_put(i, o * share); }
    // clear for the tile, or up to the ray's end: a march would take its first sample past it
    if (w == 0. || (open & b) == 0u) {}
    else if ((tm.x & b) != 0u || (VSKIP & select(2u, 1u, Q.kind == LIGHT_SUN)) != 0u || ((same & b) != 0u && dl_clear(dl_skip(tk, i), L.tmax))) { dl_put(i, w * share); }
    else { todo |= b; }
    if ((todo & b) == 0u && !mean) { E += L.K * (L.s * min(factor(g_dl_f, i) / share, 1.)); }
  }
  // (and of those in the dark all over the block, that they are)
  return DlKnown(known | (g_need[g_lm.at + REC_FULL] & ~g_lm.on), todo, mean, E);
}
fn dl_rays(px: vec2u, p: vec3f, n: vec3f, lights: u32) {
  let lift = px_lift(); let ro = p + n * lift; let tk = tile_at(px); let proved = dl_proved(tk, ro);
  g_lm = light_map(p); let same = dl_same(tk, proved);
  let still = vec3u(hist[tk + TILE_MASK].xyz).y & same;
  for (var todo = lights; todo != 0u; todo &= todo - 1u) {
    let i = firstTrailingBit(todo); let Q = slot_light(i); let L = lit_light(Q, p, n, ro);
    var sk = vec2f(0.); if ((same & (1u << i)) != 0u) { sk = dl_skip(tk, i); }
    g_sh_static = (still & (1u << i)) != 0u;
    g_ax[0] = vec3f(0.); g_ax[1] = vec3f(0.);
    if (Q.kind == LIGHT_RECT) { rect_axes(Q.e1, Q.e2, L.l, length(light_mid(Q) - ro)); }
    dl_put(i, g_dl_w[i] * min(dl_cone(ro, L.l, L.tmax, L.tan_a, sk), plane_share(lift, L.tmax, n, L.l, L.tan_a)));
  }
  g_sh_static = false;
}
// The marched pixels' factors, in three passes, so that a pixel's marches run side by side: a pass lasts as long as its slowest
// thread, and one that marched all of a pixel's lights in turn would take several times the longest march.
// dl_main finds what is known without a march and lists the marches, an entry per pixel and light; dl_ray_main does one
// a thread and leaves its factor there; dl_sum_main gathers a pixel's. All three go over the grid while the list of cells
// to refine is empty, then over those cells' samples, then over the pixels in the cells' place (dl_own), which have DL_OWN in their number.
// DlPx: grid pixel, sample or listed pixel t's pixel, its entries, its lights.
const DL_OWN: u32 = 0x80000000u;
// a listed pixel's entries, laid out as the grid's: where the fill then writes its light
fn dl_own_at(di: u32) -> vec2u { return vec2u(di, npx() + di); }
struct DlPx { px: vec2u, k: vec2u, mask: u32, ok: bool }
// cells: their number; c: the list's words for t's cell (dl_cell)
fn dl_px(t: u32, cells: u32, c: vec2u) -> DlPx {
  let g = dl_grid(); var r = DlPx(vec2u(0u), vec2u(0u), ALL_SLOTS, false);
  if (cells == 0u) {
    if (t < g.x * g.y) { r.px = vec2u(t % g.x, t / g.x) * dl_stride(); r.k = dl_fac_at(r.px); r.ok = true; }
    return r;
  }
  if (dl_cell(t, cells) == 0u) { return r; }
  if ((cells & DL_OWN) != 0u) {
    let w = u32(frame.res.x); r.px = vec2u(c.x % w, c.x / w); r.k = dl_own_at(c.x); r.mask = bitcast<vec4u>(hist[r.k.y]).w; r.ok = true; return r;
  }
  let q = dl_step(cells); let m = dl_side(q);
  let i = t % (m * m); r.mask = c.y; r.px = vec2u(c.x % g.x, c.x / g.x) * dl_stride() + vec2u(i % m, i / m) * q;
  r.k = vec2u(0u, 1u) + dl_refined_at(t); r.ok = all(vec2f(r.px) < frame.res);
  return r;
}
fn dl_cell(t: u32, cells: u32) -> u32 {   // where in the list the cell of sample t, or listed pixel t, is; 0: none, or t is a grid pixel
  if (cells == 0u) { return 0u; }
  if ((cells & DL_OWN) != 0u) { let g = dl_grid(); return select(8u + t, 0u, t >= min(cells ^ DL_OWN, min(2u * g.x * g.y, DL_ROOM_MAX))); }
  let m = dl_side(dl_step(cells)); let e = t / (m * m);
  return select(8u + 2u * e, 0u, e >= cells || (e + 1u) * m * m > dl_room());
}
fn dl_step(cells: u32) -> u32 {   // how many pixels apart the samples of that many cells are
  let most = min(dl_room(), dl_refine_max());
  var q = 1u; for (; q < (dl_stride() + 1u) / 2u; q++) { let m = dl_side(q); if (cells * m * m <= most) { break; } }
  return q;
}
// a thread's t: over the grid by 8x8 of its pixels, neighbours together; over the samples in their order
fn dl_t(gid: vec3u, wid: vec3u, li: u32, cells: u32) -> u32 {
  if (cells > 0u) { return 64u * wid.x + li; }
  let g = dl_grid(); return select(gid.y * g.x + gid.x, 0xffffffffu, any(gid.xy >= g));
}
fn dl_hit(px: vec2u) -> Hit {
  g_di = px.y * u32(frame.res.x) + px.x;
  return primary_hit(frame.eye.xyz, px_ray(vec2f(px)), vec2i(px));
}
// A march asked for: t << 12 | the light's g_dl_w in 63rds << 6 | light << 1 | 1 for the pixel's last. Then its result:
// light << 9 | last << 8 | what it adds to the factor. A pixel's follow each other. Its word 6 holds the place of the first, plus 1,
// and DL_MEAN if the lights left out take the marched ones' mean. The list has room for DL_MOST of every pixel (viewer.rs
// set_target, dl_room). At strides below 4 there is no list: every light counts whole (viewer.rs SHADOW_QUALITY), word 6 holds them, and dl_ray_main
// marches a pixel's in turn.
const DL_MEAN: u32 = 0x80000000u;
fn dl_listed() -> bool { return dl_stride() >= 4u; }
fn dl_ask(t: u32, r: DlKnown) -> u32 {
  let mean = select(0u, DL_MEAN, r.mean); if (r.todo == 0u || !dl_listed()) { return r.todo | mean; }
  let g = dl_grid(); let at = 8u + 2u * g.x * g.y; let n = countOneBits(r.todo); var i = atomicAdd(&edges[4], n); let first = i + 1u;
  if (at + i + n > arrayLength(&edges)) { return mean; }
  for (var m = r.todo; m != 0u; m &= m - 1u) {
    let l = firstTrailingBit(m);
    atomicStore(&edges[at + i], (t << 12u) | (u32(g_dl_w[l] * 63. + .5) << 6u) | (l << 1u) | select(0u, 1u, (m & (m - 1u)) == 0u)); i++;
  }
  // the workgroups, by the threads whose marches begin another one alone: they are the same words for all
  if ((i + 63u) / 64u != (first + 62u) / 64u) { atomicMax(&edges[5], (i + 63u) / 64u); }
  if (first == 1u) { atomicStore(&edges[6], 1u); atomicStore(&edges[7], 1u); }
  return first | mean;
}
@compute @workgroup_size(8, 8)
fn dl_main(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let cells = atomicLoad(&edges[0]); let own = (cells & DL_OWN) != 0u; let refine = cells > 0u; let t = dl_t(gid, wid, li, cells); if (t == 0xffffffffu) { return; }
  if (t == 0u && dl_stride() > 1u) { let k = dl_refined_at(0u) - 1u; if (own) { hist[k].y = 1.; } else { hist[k] = vec4f(f32(dl_step(cells)), 0., 0., 0.); } }
  let cell = dl_cell(t, cells); var c = vec2u(0u); if (cell != 0u) { c = vec2u(atomicLoad(&edges[cell]), atomicLoad(&edges[cell + 1u])); }
  let a = dl_px(t, cells, c); if (!a.ok) { return; }
  let hit = dl_hit(a.px);
  if (!hit.ok) { hist[a.k.y] = vec4f(0.); if (!refine && dl_stride() > 1u) { hist[a.k.y + 1u] = vec4f(0.); } return; }
  g_dl_f = Words();
  let r = dl_known(a.px, hit.p, hit.n, a.mask, select(vu.dl.x, 0., refine && !own));
  dl_store(a.k, dl_ask(t, r), r.known);
  // (dl_sum_main adds the irradiance of the others)
  if (!refine && dl_stride() > 1u) { hist[a.k.y + 1u] = vec4f(r.E, 0.); }
}
@compute @workgroup_size(8, 8)
fn dl_ray_main(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let cells = lists[0]; let list = dl_listed(); let g = dl_grid(); let at = 8u + 2u * g.x * g.y + 64u * wid.x + li;
  var t = 0u; var lights = 0u; var last = 0u;
  for (var i = 0u; i < S_SLOTS; i++) { g_dl_w[i] = 1.; }
  if (list) {
    if (64u * wid.x + li >= lists[4] || at >= arrayLength(&lists)) { return; }
    let e = lists[at]; let l = (e >> 1u) & 31u;
    t = e >> 12u; lights = 1u << l; last = e & 1u; g_dl_w[l] = f32((e >> 6u) & 63u) / 63.;
  } else { t = dl_t(gid, wid, li, cells); if (t == 0xffffffffu) { return; } }
  let cell = dl_cell(t, cells); var c = vec2u(0u); if (cell != 0u) { c = vec2u(lists[cell], lists[cell + 1u]); }
  let a = dl_px(t, cells, c); if (!a.ok) { return; }
  g_dl_f = Words(); var h = vec4u(0u);
  if (!list) { h = bitcast<vec4u>(hist[a.k.y]); lights = h.z; if (lights == 0u) { return; } dl_load(a.k); }
  let hit = dl_hit(a.px);
  dl_rays(a.px, hit.p, hit.n, lights);
  if (!list) { dl_store(a.k, h.z, h.w); return; }
  let i = firstTrailingBit(lights);
  lists[at] = (i << 9u) | (last << 8u) | u32(factor(g_dl_f, i) * 255. + .5);
}
// a pixel's factors together, and on the grid the irradiance they leave
@compute @workgroup_size(8, 8)
fn dl_sum_main(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let cells = lists[0]; let light = cells == 0u && dl_stride() > 1u; let t = dl_t(gid, wid, li, cells); if (t == 0xffffffffu) { return; }
  let cell = dl_cell(t, cells); var c = vec2u(0u); if (cell != 0u) { c = vec2u(lists[cell], lists[cell + 1u]); }
  let a = dl_px(t, cells, c); if (!a.ok) { return; }
  let h = bitcast<vec4u>(hist[a.k.y]); if (h.w == 0u || h.z == 0u) { return; }
  dl_load(a.k);
  // the lights marched
  let first = h.z & ~DL_MEAN; let mean = (h.z & DL_MEAN) != 0u; var done = 0u;
  if (first != 0u && dl_listed()) {
    let g = dl_grid(); let at = 8u + 2u * g.x * g.y + first - 1u;
    for (var j = 0u; j < S_SLOTS; j++) {
      let e = lists[at + j]; dl_put8(e >> 9u, e & 255u); done |= 1u << (e >> 9u);
      if ((e & 256u) != 0u) { break; }
    }
  } else { done = first; }
  if (!light && !mean) { dl_store(a.k, 0u, h.w); return; }
  let hit = dl_hit(a.px);
  if (mean) { done = ALL_SLOTS; }
  // one loop over turn and light, for one call site of dl_lit. With mean: 0 ranks the lights, 1 takes the mean factor of the
  // marched ones, 2 gives it to the others; then, on the grid, 3 the irradiance
  g_lm = light_map(hit.p); let ro = hit.p + hit.n * px_lift(); var reach = 0u; var s = vec2f(0.); var E = vec3f(0.);
  for (var turn = select(3u, 0u, mean); turn < select(3u, 4u, light); turn++) {
    var m = dl_slots(); if (turn > 0u) { m &= h.w; } if (turn == 3u) { m &= done; }
    for (; m != 0u; m &= m - 1u) {
      let i = firstTrailingBit(m); let L = dl_lit(i, hit.p, hit.n, ro); if (turn == 0u) { reach |= dl_reach(i, L); continue; }
      let share = plane_share(px_lift(), L.tmax, hit.n, L.l, L.tan_a); let f = min(factor(g_dl_f, i) / share, 1.);
      if (turn == 1u) { s += g_dl_w[i] * g_dl_lum[i] * vec2f(f, 1.); }
      else if (turn == 3u) { E += L.K * (L.s * f); }
      else if (g_dl_w[i] == 0. && (a.mask & (1u << i)) != 0u) { dl_put(i, share * s.x / max(s.y, 1e-6)); }
    }
    if (turn == 0u) { dl_whole(reach, dl_rank(reach)); }
  }
  dl_store(a.k, 0u, h.w);
  if (light) { hist[a.k.y + 1u] = vec4f(hist[a.k.y + 1u].rgb + E, 0.); }
}
fn dl_store(k: vec2u, asked: u32, known: u32) {
  var hi = vec4u(0u); if (S_VEC == 2u) { hi = g_dl_f[S_VEC - 1u]; }
  hi.z = asked; hi.w = known;
  hist[k.x] = bitcast<vec4f>(g_dl_f[0]); hist[k.y] = bitcast<vec4f>(hi);
}
fn dl_load(k: vec2u) {
  g_dl_f[0] = bitcast<vec4u>(hist[k.x]); if (S_VEC == 2u) { g_dl_f[S_VEC - 1u] = vec4u(bitcast<vec4u>(hist[k.y]).xy, 0u, 0u); }
}
// Shadow edges. Interpolated from the grid, an edge narrower than a cell turns into steps a cell long; so the cells it
// may cross are refined. dl_edge_main lists each cell whose 4x4 corners (its own and those around them, as an edge's faint
// rim reaches into cells whose own corners agree) have factors for a light that differ by more than DL_EDGE, and each
// whose own corners lie on different surfaces (a contact shadow along the crease can be thinner than a cell), where that
// can make more than DL_EDGE_LUM of the light there, with those lights; dl_main then marches them at samples q pixels
// apart in the listed cells (the fill takes the other lights from the grid's corners), and the fill takes such a cell's samples for its
// corners. q is 1, every pixel, unless that takes more than dl_refine_max samples: then the least that doesn't, for every
// listed cell alike, up to 2x2 samples a cell: a softer edge. Every listed cell gets those, however many there are: the
// list is in the order the cells arrive, another one each frame, so leaving out its end would leave out other cells each
// frame, and still shadows would flicker. The cost is bounded by the grid: at most four samples for each of its points.
// Of the cells it doesn't list it marks the smooth ones (dl_smooth): their corners lie on one surface, with normals within
// 11 degrees, and their irradiance differs by at most DL_FLAT of the largest.
const DL_FLAT: f32 = .1;
const DL_EDGE: f32 = .35;   // less over three cells is a penumbra the grid resolves
const DL_EDGE_LUM: f32 = .03;
const DL_REFINE_MAX: u32 = 131072u;
@compute @workgroup_size(8, 8)
fn dl_edge_main(@builtin(global_invocation_id) gid: vec3u) {
  let g = dl_grid(); if (any(gid.xy >= g)) { return; }
  let s = dl_stride(); let c0 = gid.xy * s;
  // the range of each light's factors over the corners that know it, four lights a vector; m: the lights each own corner knows
  var hi = array<vec4f, 6>(); var lo = array<vec4f, 6>(); for (var k = 0u; k < 6u; k++) { lo[k] = vec4f(1.); }
  var m = vec4u(0u);
  // (the slots as the cell's first corner on a surface has them)
  for (var j = 0u; j < 4u && CROWDED; j++) {
    let q = vec2i(c0 + vec2u(j & 1u, j >> 1u) * s); if (any(vec2f(q) >= frame.res)) { continue; }
    if (gb_normal(q).w > 0.) { g_lm = light_map(gb_point(q)); break; }
  }
  for (var j = 0; j < 16; j++) {
    let o = vec2i(j & 3, j >> 2u) - 1; let q = vec2i(c0) + o * i32(s);
    if (any(q < vec2i(0)) || any(vec2f(q) >= frame.res)) { continue; }
    let at = dl_fac_at(vec2u(q)); var h = bitcast<vec4u>(hist[at.y]); if (h.w == 0u) { continue; }
    if (CROWDED) { h.w &= ~odd_at(gb_point(q)); }
    let f = bitcast<vec4u>(hist[at.x]); let words = array<u32, 6>(f.x, f.y, f.z, f.w, h.x, h.y);
    if (all(o >= vec2i(0)) && all(o < vec2i(2))) { m[o.y * 2 + o.x] = h.w; }
    for (var k = 0u; k < S_WORDS; k++) {
      let on = ((vec4u(h.w >> (4u * k)) >> vec4u(0u, 1u, 2u, 3u)) & vec4u(1u)) != vec4u(0u); let x = unpack4x8unorm(words[k]);
      hi[k] = max(hi[k], select(vec4f(0.), x, on)); lo[k] = min(lo[k], select(vec4f(1.), x, on));
    }
  }
  var any_m = m.x | m.y | m.z | m.w; var seen = 0u;   // (seen: but those in the dark here)
  for (var k = 0u; k < S_WORDS; k++) { seen |= dot(select(vec4u(0u), vec4u(1u, 2u, 4u, 8u), hi[k] > vec4f(0.)), vec4u(1u)) << (4u * k); }
  // do the own corners lie on different surfaces? is the light the same all over the cell?
  var n0 = vec4f(0.); var p0 = vec3f(0.); var crease = false; var on = 0u; var bend = 1.; var e0 = 1e9; var e1 = 0.;
  for (var j = 0u; j < 4u; j++) {
    let q = vec2i(c0 + vec2u(j & 1u, j >> 1u) * s); if (any(vec2f(q) >= frame.res)) { continue; }
    let n = gb_normal(q); if (n.w <= 0.) { continue; }
    let p = gb_point(q); if (n0.w <= 0.) { n0 = n; p0 = p; }
    crease = crease || dot(n.xyz, n0.xyz) < .9 || abs(dot(n0.xyz, p - p0)) > f32(s) * 2. * frame.tan_h / frame.res.y * dot(p - frame.eye.xyz, frame.fw.xyz);
    on++; bend = min(bend, dot(n.xyz, n0.xyz));
    let e = dot(hist[dl_fac_at(vec2u(q)).y + 1u].rgb, vec3f(.2126, .7152, .0722)); e0 = min(e0, e); e1 = max(e1, e);
  }
  let k0 = dl_fac_at(c0).y; let even = on == 4u && !crease && bend > .98 && e1 - e0 <= DL_FLAT * e1;
  var sharp = 0u;
  for (var k = 0u; k < S_WORDS; k++) {
    if (crease) { lo[k] = vec4f(0.); }
    sharp |= dot(select(vec4u(0u), vec4u(1u, 2u, 4u, 8u), hi[k] - lo[k] > vec4f(DL_EDGE)), vec4u(1u)) << (4u * k);
  }
  sharp &= any_m; if (sharp == 0u) { if (even) { hist[k0 + 1u].w = 1.; } return; }
  if (!CROWDED) { g_lm = light_map(p0); } any_m &= seen | g_lm.on;
  // what each adds, at the first own corner that knows it
  var tot = 0.; var all = 0.; var lum = array<f32, S_SLOTS>(); var moves = false;
  for (var b = any_m; b != 0u; b &= b - 1u) {
    let i = firstTrailingBit(b); let on = ((m >> vec4u(i)) & vec4u(1u)) != vec4u(0u);
    let j = select(select(select(3u, 2u, on.z), 1u, on.y), 0u, on.x); let q = vec2i(c0 + vec2u(j & 1u, j >> 1u) * s);
    let p = gb_point(q); let n = gb_normal(q).xyz;
    moves = moves || on_skin(p, gb_normal(q).w - 1.);
    // (where its shadow ray starts makes no difference to its light)
    lum[i] = dl_lum(dl_lit(i, p, n, p + n * frame.bias)); tot += lum[i] * hi[i / 4u][i & 3u]; all += lum[i];
  }
  // (not the weak ones, whose factors are the probes', as dl_known has it; a skinned mesh's are marched)
  let cut = DL_EDGE_LUM * tot; let weak = select(vu.dl.x * all / f32(countOneBits(any_m)), 0., moves); var todo = 0u;
  for (var b = sharp; b != 0u; b &= b - 1u) {
    let i = firstTrailingBit(b); if (lum[i] > weak && lum[i] * (hi[i / 4u][i & 3u] - lo[i / 4u][i & 3u]) > cut) { todo |= 1u << i; }
  }
  if (todo == 0u) { if (even) { hist[k0 + 1u].w = 1.; } return; }
  let e = atomicAdd(&edges[0], 1u);
  atomicStore(&edges[8u + 2u * e], gid.y * g.x + gid.x); atomicStore(&edges[9u + 2u * e], todo);
  // the workgroups for every pixel of the cells, or DL_REFINE_MAX samples, or 2x2 samples a cell
  atomicMax(&edges[1], (min(max(min((e + 1u) * s * s, dl_refine_max()), 4u * (e + 1u)), dl_room()) + 63u) / 64u); atomicStore(&edges[2], 1u); atomicStore(&edges[3], 1u);
  var h = bitcast<vec4u>(hist[k0]); h.z = e + 1u; hist[k0] = bitcast<vec4f>(h);
}
// The light through the factors, over every pixel. Of a pixel that a light reaches of whose factor its corners aren't sure
// (dl_unsure) it makes a marched one instead: it lists the pixel (with the list full, the pixel takes what its corners say), the three
// passes above march these lights at the listed pixels, and dl_fill_main, run again over the list, gives them their light.
fn dl_own(lights: u32) -> bool {
  let e = atomicAdd(&edges[0], 1u) & ~DL_OWN; let c = dl_cell(e, DL_OWN | (e + 1u)); if (c == 0u) { return false; }
  hist[dl_own_at(g_di).y] = bitcast<vec4f>(vec4u(0u, 0u, 0u, lights)); atomicStore(&edges[c], g_di);
  if (e == 0u) { atomicOr(&edges[0], DL_OWN); atomicStore(&edges[2], 1u); atomicStore(&edges[3], 1u); }
  if (e % 64u == 0u) { atomicMax(&edges[1], e / 64u + 1u); }
  return true;
}
@compute @workgroup_size(8, 8)
fn dl_fill_main(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let listed = dl_stride() > 1u && hist[dl_refined_at(0u) - 1u].y != 0.; var px = gid.xy; let res = vec2u(frame.res);
  if (listed) {
    let c = dl_cell(64u * wid.x + li, atomicLoad(&edges[0])); if (c == 0u) { return; }
    let di = atomicLoad(&edges[c]); px = vec2u(di % res.x, di / res.x);
  }
  if (any(px >= res)) { return; }
  let hit = dl_hit(px); if (!hit.ok) { return; }
  g_dl = DlOut(vec3f(0.), vec3f(0.)); let mat = surf_mat(hit.p, hit.id); var own = 0u;
  if (listed) { let k = dl_own_at(g_di); own = bitcast<vec4u>(hist[k.y]).w; dl_load(k); }
  if (frame.direct != 0u && (listed || !(lambert(mat) && dl_smooth(px, hit.p, hit.n)))) {
    g_lm = light_map(hit.p); let at = dl_refined(px); let C = dl_corners(px, hit.p, hit.n, at);
    if (!listed) { let u = dl_unsure(hit.p, hit.n, at, C); if (u != 0u && dl_own(u)) { return; } }
    dl_fill_px(px, hit.p, hit.n, mat, at, C, own);
  }
  hist[g_di] = dl_pack(g_dl);
}

// Screen tiles of 8x8 pixels (lookup.wgsl tile_light): per tile, after the near-trace quads in the view scratch,
// TILE_N entries: the shadow-ray origins' bounding ball (c, rho; rho < 0: no pixel), the empty balls above the tile
// (1-4), per light slot (component b % 4 of entries TILE_SKIP + b / 4 and TILE_SKIP + SLOT_WORDS + b / 4: its start
// and end) the stretch of the rays over which every pixel's march toward that light is proved to see no occluder
// ((0, TILE_ALL): its march returns 1), then (entry TILE_MASK) the slots proved whole, proved clear of moving objects
// (tile_movers_clear) and proved blocked, as three masks, then per slot (entry TILE_LT + b) its light thread's own
// result: start, end, flags. tile_main (one workgroup per tile), tile_light_main (one thread per tile and light, each
// writing only its slot's entry) and tile_mask_main (one per tile: it packs the slots' entries into the words and
// masks) run before the view pass whenever the G-buffer does (PRIMARY 2), from its points
// and normals. Only the marched pixels read the tiles: a tile holds 8x8 of the pixels the direct pass marches (stride
// s = vu.dl.z, the grid's where the direct pass runs, else 1: 8s x 8s pixels), and its proofs cover those pixels alone.
const TILE_SKIP: u32 = 5u;
const TILE_MASK: u32 = TILE_SKIP + 2u * SLOT_WORDS;
const TILE_LT: u32 = TILE_MASK + 1u;
const TILE_N: u32 = TILE_LT + N_SLOTS;
fn tile_stride() -> u32 { return u32(vu.dl.z); }
fn tiles() -> vec2u { let s = tile_stride(); return ((vec2u(frame.res) + s - 1u) / s + 7u) / 8u; }
// tile t's entries (the region holds stride 1's tiles)
fn tile_k(t: vec2u) -> u32 { let nq = quads(); return 2u * npx() + 3u * nq.x * nq.y + TILE_N * (t.y * tiles().x + t.x); }
fn tile_at(px: vec2u) -> u32 { return tile_k(px / (8u * tile_stride())); }
var<workgroup> w_tlo: array<atomic<u32>, 3>;   // origins' bounding box: min (as ~key), max (key) of each axis
var<workgroup> w_thi: array<atomic<u32>, 3>;
var<workgroup> w_tn: array<atomic<i32>, 4>;    // normals' sum (fixed point), valid pixels
var<workgroup> w_tx: atomic<u32>;              // the largest lift beyond px_lift() (a slab's depth), as key
// order-preserving u32 key of a float
fn fkey(f: f32) -> u32 { let b = bitcast<u32>(f); return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u); }
fn fkey_inv(k: u32) -> f32 { return bitcast<f32>(select(~k, k & 0x7fffffffu, (k & 0x80000000u) != 0u)); }
@compute @workgroup_size(8, 8)
fn tile_main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let q = gid.xy * tile_stride();
  let inb = f32(q.x) < frame.res.x && f32(q.y) < frame.res.y;
  if (inb) {
    let gn = gb_normal(vec2i(q));
    if (gn.w > 0.) {
      let gp = gb_point(vec2i(q));
      g_bias = px_bias(gp, gn.xyz); atomicMax(&w_tx, fkey(g_bias - frame.bias));
      let o = gp + gn.xyz * px_lift();
      for (var i = 0; i < 3; i++) { atomicMax(&w_tlo[i], ~fkey(o[i])); atomicMax(&w_thi[i], fkey(o[i])); atomicAdd(&w_tn[i], i32(round(gn[i] * 1024.))); }
      atomicAdd(&w_tn[3], 1);
    }
  }
  workgroupBarrier();
  if (li >= 5u) { return; }
  let k = tile_k(gid.xy / 8u);
  if (li == 0u) { for (var i = TILE_SKIP; i < TILE_N; i++) { hist[k + i] = vec4f(0.); } }
  if (atomicLoad(&w_tn[3]) == 0) { if (li == 0u) { hist[k] = vec4f(0., 0., 0., -1.); } return; }
  let lo = vec3f(fkey_inv(~atomicLoad(&w_tlo[0])), fkey_inv(~atomicLoad(&w_tlo[1])), fkey_inv(~atomicLoad(&w_tlo[2])));
  let hi = vec3f(fkey_inv(atomicLoad(&w_thi[0])), fkey_inv(atomicLoad(&w_thi[1])), fkey_inv(atomicLoad(&w_thi[2])));
  // the proofs take every pixel's lift as px_lift() at the frame's bias: a larger one (a pixel in a slab) widens the
  // origins' ball by its excess, so every receiver still lies within rho + px_lift() of c
  g_bias = frame.bias;
  let c = .5 * (lo + hi); let rho = .5 * length(hi - lo) + 1e-4 + fkey_inv(atomicLoad(&w_tx));
  if (li == 0u) { hist[k] = vec4f(c, rho); return; }
  // empty balls along the mean normal at 2, 8, 32, 128 rho, each its distance's radius
  let ns = vec3f(f32(atomicLoad(&w_tn[0])), f32(atomicLoad(&w_tn[1])), f32(atomicLoad(&w_tn[2])));
  var bb = vec4f(0.);
  if (dot(ns, ns) > 0.) {
    let bc = c + normalize(ns) * (rho * 2. * pow(4., f32(li - 1u)));
    bb = vec4f(bc, SH_LIP * min(shadow_static_d(bc), shadow_dyn(bc).x));
  }
  hist[k + li] = bb;
}
@compute @workgroup_size(64)
fn tile_light_main(@builtin(global_invocation_id) gid: vec3u) {
  // thread = tile * (slots in use) + slot, of the block that the tile's middle lies in
  let na = min(n_lights(), S_SLOTS); if (na == 0u) { return; }
  let nt = tiles(); let tile = gid.x / na; if (tile >= nt.x * nt.y) { return; }
  let b = gid.x % na;
  let k = tile_k(vec2u(tile % nt.x, tile / nt.x));
  let C = hist[k]; if (C.w < 0.) { return; }
  g_lm = light_map(C.xyz); if ((g_lm.on & (1u << b)) == 0u) { return; }
  g_bias = frame.bias;   // the tile's ball (tile_main) holds the slabs' larger lifts
  let J = tile_light(b, C.xyz, C.w, px_lift(), array<vec4f, 4>(hist[k + 1u], hist[k + 2u], hist[k + 3u], hist[k + 4u]));
  // flags: 1 the cones are clear of moving objects, 2 the march returns 0 (tile_blocked)
  var fl = select(0., 1., tile_movers_clear(b, C.xyz, C.w, px_lift()));
  if (!(J.x <= 0. && J.y >= TILE_ALL) && tile_blocked(b, C.xyz, C.w, px_lift(), select(0., J.y, J.y > J.x && J.y < TILE_ALL))) { fl += 2.; }
  // the slot's own entry, whole: lights sharing a word never store into the same vector (a component store may be
  // compiled to a load and store of the whole vector, which would race)
  let ok = J.y > J.x;
  hist[k + TILE_LT + b] = vec4f(select(0., J.x, ok), select(0., J.y, ok), fl, 0.);
}
// one thread per tile: the slots' entries packed four to a word (their stretches' starts and ends), the lights proved
// for the rays' whole length into one mask (entry TILE_MASK's x, as a float), the lights proved clear of moving objects
// into another (its y), the lights proved blocked into a third (its z)
@compute @workgroup_size(64)
fn tile_mask_main(@builtin(global_invocation_id) gid: vec3u) {
  let nt = tiles(); if (gid.x >= nt.x * nt.y) { return; }
  let k = tile_k(vec2u(gid.x % nt.x, gid.x / nt.x)); var m = 0u; var ms = 0u; var mb = 0u;
  for (var w = 0u; w < SLOT_WORDS; w++) {
    var a = vec4f(0.); var e = vec4f(0.);
    for (var c = 0u; c < 4u; c++) {
      let i = 4u * w + c; if (i >= N_SLOTS) { break; }
      let lt = hist[k + TILE_LT + i]; a[c] = lt.x; e[c] = lt.y;
      if (lt.y > lt.x && lt.x <= 0. && lt.y >= TILE_ALL) { m |= 1u << i; }
      let f = u32(lt.z);
      if ((f & 1u) != 0u) { ms |= 1u << i; }
      if ((f & 2u) != 0u) { mb |= 1u << i; }
    }
    hist[k + TILE_SKIP + w] = a; hist[k + TILE_SKIP + SLOT_WORDS + w] = e;
  }
  hist[k + TILE_MASK] = vec4f(f32(m), f32(ms), f32(mb), 0.);
}

// The near trace, in a pipeline of its own, before the view pass: one thread per grid point (near_grid), its rays in a
// fixed pattern (near_rot), on this frame's G-buffer. hit_shade.wgsl then adds its hits' light, near_filter_main
// averages neighbouring points, and the view pass reads those around each pixel (near_from_grid).
// Points on moving objects trace nothing: their pixels take the probes (near_indirect).
@compute @workgroup_size(8, 8)
fn near_main(@builtin(global_invocation_id) gid: vec3u) {
  let nq = near_grid();
  if (gid.x >= nq.x || gid.y >= nq.y) { return; }
  let px = vec2u(vec2f(gid.xy) * vu.near_dist.y); let k = near_raw(gid.xy);
  hist[k + 1u] = vec4f(1e30);
  let rd = px_ray(vec2f(px));
  let hit = primary_hit(frame.eye.xyz, rd, vec2i(px));
  if (!hit.ok || nls() < 2 || scene_dynamic(hit.p).x < .01) { return; }
  let pn = hit.p + hit.n * g_bias;
  g_mark = select(0u, 1u, frame.lod2.w > 0.);   // the probes the point reads, marked for the LOD as main marks its own
  let e = near_trace(pn, hit.n, clamp(i32(vu.near.y), 1, 16), near_rot(gid.xy));
  hist[k] = vec4f(e.T, near_enc(e.c, e.cov)); hist[k + 1u] = vec4f(pn, pack_n(hit.n));
  let g = gid.y * nq.x + gid.x; let at = near_hits() * g;
  for (var i = 0u; i < 16u; i++) {
    if (i >= g_near_n) { break; }
    if (i % 4u == 0u) { hits[at + 5u * (i / 4u)] = g_near_w[i / 4u]; }
    hits[at + 5u * (i / 4u) + 1u + i % 4u] = g_near_h[i];
  }
  list_hits(g, g_near_n, nq.x * nq.y, clamp(vu.near.y, 1u, 16u));
}
// The light of the small glowing solids in the near field (hit.wgsl emit_near), added to near_main's: a pass of its own, run in
// scenes that have some. A point that took one ray's light in place of the probes' (near_trace `alone`) has theirs in it.
@compute @workgroup_size(8, 8)
fn near_emit_main(@builtin(global_invocation_id) gid: vec3u) {
  let nq = near_grid();
  if (gid.x >= nq.x || gid.y >= nq.y) { return; }
  let k = near_raw(gid.xy); let t = hist[k + 1u]; let v = hist[k];
  if (t.x > 1e29) { return; }
  let c = near_dec(v.a); if (c.x == 0. && c.y == 1.) { return; }
  let n = unpack_n(t.w); let nl = near_levels(t.xyz, i32(vu.near.z)); let st = near_start(t.xyz, n);
  let end = vu.near_dist.x * mix(near_level_start(nl.a), near_level_start(nl.b), nl.w);
  hist[k] = vec4f(v.rgb + st.w * emit_near(t.xyz, n, st.xyz, end), v.a);
}
// Each grid point's irradiance averaged with its neighbours' on its surface, by a tent 3 cells wide each way. The
// points repeat 9 patterns, one per place in a 3x3 tile (near_rot): under a tent of the tile's width each pattern is
// interpolated linearly between its places and all weigh alike everywhere, so neither a pattern nor its places show.
// The points also count by the probes that face them (NearT.c; at least .05, or a shadow whose points have none would
// end in a step where the first that has some takes over), and in the irradiance by their probes' coverage: one
// without probes knows none (T.a: the share of it known). -1: nothing to write.
fn near_filter(gid: vec3u) -> vec4f {
  let nq = vec2i(near_grid());
  if (any(vec2i(gid.xy) >= nq)) { return vec4f(-1.); }
  let t = hist[near_raw(gid.xy) + 1u];
  if (t.x > 1e29) { return vec4f(-1.); }   // no pixel reads it
  let n = unpack_n(t.w); let fp = near_fp(t.xyz);
  var acc = vec3f(0.); var wc = 0.; var ws = 0.;
  for (var j = 0; j < 25; j++) {
    let o = vec2i(j % 5, j / 5) - 2; let q = vec2i(gid.xy) + o;
    if (any(q < vec2i(0)) || any(q >= nq)) { continue; }
    let k = near_raw(vec2u(q)); let a = abs(o);
    let m = near_match(hist[k + 1u], t.xyz, n, fp, f32(max(max(a.x, a.y), 1)));
    if (m <= 0.) { continue; }
    let v = hist[k]; let c = near_dec(v.a);
    let w = m * f32((3 - a.x) * (3 - a.y)) * (c.x + .05);
    ws += w; wc += w * c.y; acc += w * c.y * v.rgb;
  }
  return vec4f(acc / max(wc, 1e-9), min(wc / ws * 1.001, 1.));   // (full coverage exactly 1, whatever the mean rounds to)
}
@compute @workgroup_size(8, 8)
fn near_filter_main(@builtin(global_invocation_id) gid: vec3u) { let T = near_filter(gid); if (T.a >= 0.) { hist[near_flt(gid.xy)] = T; } }
// The same for the short pass (quick_main): the share its probes don't cover is the probes' irradiance at the point, which
// else the pixels there each read for themselves (near_indirect).
@compute @workgroup_size(8, 8)
fn near_full_main(@builtin(global_invocation_id) gid: vec3u) {
  var T = near_filter(gid); if (T.a < 0.) { return; }
  if (T.a < 1.) {
    let t = hist[near_raw(gid.xy) + 1u]; g_mark = select(0u, 1u, frame.lod2.w > 0.);   // the probes the point reads, marked for the LOD as main marks its own
    T = vec4f(mix(irr_terms(t.xyz, unpack_n(t.w), false, false), T.rgb, T.a), 1.);
  }
  hist[near_flt(gid.xy)] = T;
}
