// Final shading: primary visibility + cascade lookups.
// frame.debug: 0 shaded, 1 irradiance, 2 lighting (white albedo), 3 direct only, 4 specular only,
// 5 cascade-0 probe normals, 6 valid probe count, 7 surface normals, 8 near-field occlusion.
@group(1) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
struct ViewU {
  prev_eye: vec4f, prev_rt: vec4f, prev_up: vec4f, prev_fw: vec4f,   // previous frame's camera (near-trace reprojection)
  near: vec4u,       // mode (0 off, 1 trace, 2 SDF AO), rays, level, history max
  misc: vec4u,       // frame counter, history valid, primary (0 exact, 1 sdf, 2 raster G-buffer), -
  near_dist: vec4f,  // x = near distance factor, y = 1: quarter-rate near trace (near_main, see below)
  jit: vec4f,        // xy: this frame's sub-pixel offset of the primary rays (TAA, taa.rs), in pixels
}
@group(1) @binding(2) var<uniform> vu: ViewU;
// View scratch, in res.x*res.y (npx) pixel units:
//   [0, 2 npx)   near-trace history, two halves: read half vu.misc.w, write the other (until the view pass writes
//                it, the direct pass's irradiance: dl_main)
//   [2, 3 npx)   SURF: this frame's surface per pixel for the near pass (pn, packed normal); pn.x = 1e30: none
//                (until the view pass writes it, the direct pass's highlights)
//   [3 npx, +2 per quad)  NEAR: near_main's result per 2x2 quad: (E, occ), (the traced pixel's pn, packed normal)
@group(1) @binding(3) var<storage, read_write> hist: array<vec4f>;
// raster G-buffer (mesh scenes): (pos, id), (n, valid), (albedo, textured)
@group(1) @binding(5) var gb_pos: texture_2d<f32>;
@group(1) @binding(6) var gb_nrm: texture_2d<f32>;
@group(1) @binding(7) var gb_alb: texture_2d<f32>;
@group(1) @binding(8) var<storage, read_write> hdr: array<vec4f>;   // linear radiance at the jittered sample (TAA input), w = depth

// Exponential tonemap; gamma is applied by the sRGB swapchain (no pow(1/2.2) here).
fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * frame.expo); }

// GGX highlight from the sun, sphere lights and rectangle lights (shadowed by the pixel's own shadow factors, which
// shade's direct_light call records in g_vis), for
// lights beyond the specular lobe's traced interval g_lobe_t (spec_radiance's cone sees nearer ones). Sphere lights
// widen the lobe by their size (roughness a + r / 2d; the widened GGX stays normalized, so the highlight keeps the
// light's full energy). Rectangles integrate GGX over their polygon with linearly transformed cosines (ltc_rect, bevy_pbr's).
var<private> g_lobe_t: f32 = 0.;
// share of a light at distance d outside the traced interval (a band of ±20% about its end)
fn lobe_far(d: f32) -> f32 { return clamp((d / max(g_lobe_t, 1e-4) - .8) / .4, 0., 1.); }
// LTC area-light LUTs (viewer.rs ltc_luts: bevy_pbr's ltc.ktx2), texel (layer, y, x) of 64 x 64, rgba16f
@group(1) @binding(9) var<storage, read> ltc: array<vec2u>;
fn ltc_texel(l: u32, c: vec2u) -> vec4f { let w = ltc[(l * 64u + c.y) * 64u + c.x]; return vec4f(unpack2x16float(w.x), unpack2x16float(w.y)); }
// bevy_pbr's textureSampleLevel(area_light_luts, linear sampler, uv * 63/64 + .5/64, layer): bilinear between texel centres
fn ltc_lut(l: u32, uv: vec2f) -> vec4f {
  let f = clamp(uv, vec2f(0.), vec2f(1.)) * 63.; let i0 = vec2u(min(floor(f), vec2f(62.))); let t = f - vec2f(i0);
  return mix(mix(ltc_texel(l, i0), ltc_texel(l, i0 + vec2u(1u, 0u)), t.x),
             mix(ltc_texel(l, i0 + vec2u(0u, 1u)), ltc_texel(l, i0 + vec2u(1u, 1u)), t.x), t.y);
}

// ---- from bevy_pbr 0.20.1 render/pbr_lighting.wesl (the clip streams its vertices instead of listing them) ----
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
    N: vec3<f32>,
    V: vec3<f32>,
    P: vec3<f32>,
    Minv: mat3x3<f32>,
    points: array<vec3<f32>, 4>
) -> f32 {
    let T1 = normalize(V - N * dot(V, N));
    let T2 = -cross(N, T1);

    let Minv_local = Minv * transpose(mat3x3<f32>(T1, T2, N));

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

// GGX reflectance of the rectangle (corner c, edges e1, e2) at p seen from V: bevy_pbr's rect_light specular term
// (LUT lookup, inverse matrix, quad integral, F0 · magnitude + (1 - F0) · Fresnel weight). |sum|: either winding.
fn ltc_rect(p: vec3f, n: vec3f, V: vec3f, F0: vec3f, rough: f32, c: vec3f, e1: vec3f, e2: vec3f) -> vec3f {
  let NdotV = clamp(dot(n, V), 1e-4, 1.);
  let uv = vec2f(rough, sqrt(1. - NdotV));
  let t1 = ltc_lut(0u, uv); let t2 = ltc_lut(1u, uv);
  let Minv = mat3x3f(vec3f(t1.x, 0., t1.y), vec3f(0., 1., 0.), vec3f(t1.z, 0., t1.w));
  let spec = ltc_integrate_quad(n, V, p, Minv, array<vec3f, 4>(c, c + e1, c + e1 + e2, c + e2));
  return abs(spec) * (F0 * t2.x + (1. - F0) * t2.y);
}
fn direct_spec(p: vec3f, n: vec3f, V: vec3f, F0: vec3f, rough: f32) -> vec3f {
  if (frame.direct == 0u) { return vec3f(0.); }
  let a = max(rough * rough, .003); let NoV = max(dot(n, V), 1e-3); let k = a * .5;
  var acc = vec3f(0.);
  for (var i = 0u; i < min(frame.num_lights, MAX_LIGHTS); i++) {
    let L4 = frame.light_pos_r[i]; let dl = L4.xyz - p; let d = length(dl); let l = dl / d;
    let NoL = dot(n, l); if (NoL <= 0.) { continue; }
    let wt = lobe_far(d) * g_vis[i]; if (wt <= 0.) { continue; }
    let aa = min(1., a + L4.w / (2. * d));
    let h = normalize(l + V); let NoH = max(dot(n, h), 0.); let VoH = max(dot(V, h), 0.);
    let dd = NoH * NoH * (aa * aa - 1.) + 1.; let D = aa * aa / (PI * dd * dd);
    let vis = .25 / ((NoL * (1. - k) + k) * (NoV * (1. - k) + k));
    let F = F0 + (1. - F0) * pow(1. - VoH, 5.);
    let E = frame.light_col[i].xyz * PI * L4.w * L4.w / (d * d) * NoL;
    acc += D * vis * F * E * wt;
  }
  for (var i = 0u; i < min(frame.num_rects.x, MAX_RECTS); i++) {
    let e1 = frame.rects[4u * i + 1u].xyz; let e2 = frame.rects[4u * i + 2u].xyz; let ar = cross(e1, e2);
    let dl = frame.rects[4u * i].xyz + .5 * (e1 + e2) - p; let d = length(dl); let l = dl / d;
    if (dot(l, ar) >= 0.) { continue; }   // one-sided: emits toward -e1 x e2
    // shadowed like its diffuse term (the pixel's soft shadow toward the centre) while the centre is above the horizon
    let w = select(1., g_vis[9u + i], dot(n, l) > 0.) * lobe_far(d); if (w <= 0.) { continue; }
    acc += frame.rects[4u * i + 3u].xyz * ltc_rect(p, n, V, F0, rough, frame.rects[4u * i].xyz, e1, e2) * w;
  }
  if (dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.) {
    let l = normalize(frame.sun_dir.xyz); let NoL = dot(n, l);
    let sh = g_vis[8];
    if (NoL > 0. && sh > 0.) {
      let h = normalize(l + V); let NoH = max(dot(n, h), 0.); let VoH = max(dot(V, h), 0.);
      let dd = NoH * NoH * (a * a - 1.) + 1.; let D = a * a / (PI * dd * dd);
      let vis = .25 / ((NoL * (1. - k) + k) * (NoV * (1. - k) + k));
      acc += D * vis * (F0 + (1. - F0) * pow(1. - VoH, 5.)) * frame.sun_col.xyz * NoL * sh;
    }
  }
  return acc;
}
// ---- specular lobe ---------------------------------------------------------------------------------------------
// Incoming radiance prefiltered over the GGX reflection lobe around R, split like the near field splits irradiance:
// cascade level c (fractional lc) is the level whose direction texel (.89 / 2^c rad) is as wide as the lobe (FWHM
// 2.5 a), so beyond its start t_c the lobe reads level c's merged radiance (rad_level: B-spline in direction). Over
// [0, t_c) a cone of half-angle 1.25 a is sphere-traced along R: a surface it meets covers the share of the lobe that
// a straight edge at its signed distance from the axis leaves, with the surface's radiance where the axis entered it
// or passed closest. Lobes narrower than the top level's texel trace to t_max (the sky beyond); lobes wider than level
// 0's are irradiance. Hits and the cone's occluders keep is_direct_light emission: lights within the traced interval
// reflect through the cone, and direct_spec gives the highlights of those beyond it (lobe_far).
fn lobe_hit(q: vec3f, rd: vec3f) -> vec3f {
  let mat = material(q, hit_id(q, rd));
  var L = mat.em;
  if (dot(mat.alb, mat.alb) > 0.) {
    let nq = calc_n(q); let qn = q + nq * .01;
    let Ed = hit_direct(q, nq);   // direct light at the hit from the level-0 probes (lookup.wgsl), as probe-ray hits take it
    L += mat.alb * (1. - mat.metal * .5) / PI * (irr_at(qn, nq, false) + Ed);
  }
  return L;
}
// Level k of the ring stack whose base entry is b (k past the stack's top: the sky beyond the traced cone, which then
// runs to t_max).
fn lobe_start(b: i32, k: i32) -> f32 { return select(frame.t_max, lvx.c[b + k].y, b + k <= stack_top(b)); }
fn lobe_beyond(b: i32, k: i32, p: vec3f, n: vec3f, R: vec3f) -> vec3f {
  if (b + k > stack_top(b)) { return sky(R); }
  return rad_level(b + k, p, n, R);
}
// The lobe's fractional level lf (lobes wider than level 0's texel: lf <= -1, irradiance only)
fn lobe_lf(rough: f32) -> f32 { let a = rough * rough; return log2(.89 / max(2.5 * a, .01)); }
// The end of the lobe's traced interval at p: the ring stack at p and, across its band, the next (weight rp.y); in each
// the start of the lobe's fractional level, blended between the two levels around it (0: nothing traced). Reads
// uniforms only: the direct pass (dl_main) evaluates it for direct_spec, spec_radiance for its cone.
fn lobe_t_end(p: vec3f, rough: f32) -> f32 {
  let lf = lobe_lf(rough);
  if (lf <= -1. || frame.refl <= .5) { return 0.; }
  let rp = ring_pick(p); let lod = lod_level(p);
  var te = 0.;
  for (var t = 0; t < 2; t++) {
    if (t == 1 && rp.y <= .001) { continue; }
    let ws = select(select(1. - rp.y, 1., rp.y <= .001), rp.y, t == 1);
    let j = i32(rp.x) + t; let b = j * nls(); let nl = stack_top(b) - b + 1;
    let lc = clamp(lf, lod - f32(j), f32(nl));
    let c0 = i32(floor(lc)); let fr = lc - f32(c0); let c1 = min(c0 + 1, nl);
    te += ws * mix(lobe_start(b, c0), lobe_start(b, c1), fr);
  }
  return te;
}
fn spec_radiance(p: vec3f, n: vec3f, R: vec3f, rough: f32) -> vec3f {
  let a = rough * rough;
  let lf = lobe_lf(rough);
  if (lf <= -1.) { return irr_at(p, n, false) / PI; }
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
    let c0 = i32(floor(lc)); let fr = lc - f32(c0); let c1 = min(c0 + 1, nl);
    if (hi && fr <= .001) { continue; }
    Lb += ws * select(select(1. - fr, 1., fr <= .001), fr, hi) * lobe_beyond(b, select(c0, c1, hi), p, n, R);
  }
  var L = Lb;
  let t_end = lobe_t_end(p, rough);
  g_lobe_t = t_end;
  if (t_end > 0.) {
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
    var t = 0.; var back = false; var inside = false; var tp = 0.; var dp = -1.;
    var xf = 1.; var tf = 0.; var df = 0.; var xb = 1.; var tb = 0.; var db = 0.;
    for (var i = 0; i < 160; i++) {
      let q = ro + R * t; var d = shadow_static_d(q);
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
    // front to back over the back surface and Lb (one lobe_hit call site)
    for (var j = 0; j < 2; j++) {
      let x = select(xf, xb, j == 0); if (x >= 1.) { continue; }
      var q = ro + R * select(tf, tb, j == 0); let dq = select(df, db, j == 0); var v = R;
      if (dq > 0.) { let nq = calc_n(q); q -= nq * dq; v = -nq; }
      L = mix(L, lobe_hit(q, v), 1. - smoothstep(-1., 1., x));
    }
  }
  if (lf < 0.) { L = mix(L, irr_at(p, n, false) / PI, -lf); }
  return L;   // analytic lights beyond t_end are not included (direct_spec adds their highlights)
}

// ---- near-field indirect diffuse ("cascade -1", vu.near.x) ------------------------------------------------------
// 1: the pixel is cascade level -1 over [0, d0), d0 = near_dist x start of level k = near_levels(p), merged with
// level k beyond d0. Its irradiance is near_open (level k's merged radiance as if every ray missed, per pixel without noise)
// plus the contact term: vu.near.y cosine rays, each hit adding its shaded radiance minus the merged radiance in that
// direction, which near_open counted. Misses add nothing, so only pixels with geometry within d0 carry noise, and
// only the contact term is reprojected and accumulated (interleaved gradient noise rotated per frame).
// 2: irr_at x SDF ambient occlusion.
var<private> g_hist: vec4f = vec4f(0., 0., 0., -1.);
var<private> g_px: vec2f;
fn ign(px: vec2f) -> f32 { return fract(52.9829189 * fract(dot(px, vec2f(.06711056, .00583715)))); }
// A near-trace hit's radiance: emission, or its albedo (hit_albedo) over the light reaching it. That light only feeds the pixel's
// indirect light, as at a probe ray's hit, so its direct part reads the probes' cached shadow factors instead of
// marching (lookup.wgsl hit_direct).
fn near_hit_radiance(q: vec3f, rd: vec3f) -> vec3f {
  let ms = map_static(q); let md = scene_dynamic(q); let m = op_u(ms, md); let mat = material(q, hit_id(q, rd));
  var L = select(mat.em, vec3f(0.), is_direct_light(m.y));
  if (dot(mat.alb, mat.alb) > 0.) {
    let nq = hit_normal(q, ms.x, md.x); var E = vec3f(0.);
    if ((VSKIP & 4u) == 0u) { E += hit_direct(q, nq); }
    if ((VSKIP & 8u) == 0u) { E += irr_at(q + nq * .01, nq, false); }
    L += hit_albedo(mat, nq, rd) / PI * E;
  }
  return L;
}
var<private> g_di: u32;               // this pixel's index (main)
fn npx() -> u32 { return u32(frame.res.x) * u32(frame.res.y); }
fn quads() -> vec2u { return (vec2u(frame.res) + 1u) / 2u; }
fn pack_n(n: vec3f) -> f32 { return bitcast<f32>(pack2x16snorm(oct_enc(n))); }
fn unpack_n(w: f32) -> vec3f { return oct_dec(unpack2x16snorm(bitcast<u32>(w))); }
// Quarter-rate near field: the previous frame's near_main results of the 2x2 quads around p's reprojected pixel,
// weighted bilinearly and by surface match (the traced pixel's position/normal against this pixel's). w < 0: none.
var<private> g_nb_ok: bool = false;
var<private> g_nb_lo: vec3f;
var<private> g_nb_hi: vec3f;
// neighbourhood clip width in standard deviations of the current quad samples (NEAR_NB_GAMMA, viewer.rs)
const NB_GAMMA: f32 = 1.5;
// p's position in the previous frame's image (camera.wgsl; z <= 0: behind that camera)
fn prev_px(p: vec3f) -> vec3f { return cam_px(p, vu.prev_eye.xyz, vu.prev_rt.xyz, vu.prev_up.xyz, vu.prev_fw.xyz, frame.res, frame.tan_h); }
fn near_from_quads(p: vec3f, pn: vec3f, n: vec3f) -> vec4f {
  let pp = prev_px(p);
  if (pp.z <= 0. || vu.misc.y == 0u) { return vec4f(-1.); }
  let res = frame.res;
  let pf = pp.xy - .5;                                          // previous-frame pixel (centres at integers)
  let qf = (pf - .5) * .5; let q0 = vec2i(floor(qf)); let f = qf - vec2f(q0);
  let nq = vec2i(quads()); let fp = 2. * length(p - frame.eye.xyz) * frame.tan_h / res.y;   // pixel footprint
  var acc = vec3f(0.); var ws = 0.;
  // 4x4 quads: the inner 2x2 give the bilinear estimate; every quad on the same surface (looser footprint) feeds the
  // neighbourhood moments that bound the reprojected history in near_indirect (variance clipping)
  var m1 = vec3f(0.); var m2 = vec3f(0.); var mn = 0.;
  for (var j = 0; j < 16; j++) {
    let o = vec2i(j & 3, j >> 2) - 1; let q = q0 + o;
    if (any(q < vec2i(0)) || any(q >= nq)) { continue; }
    let k = 3u * npx() + 2u * u32(q.y * nq.x + q.x);
    let s = hist[k + 1u];
    if (s.x > 1e29) { continue; }
    let dp = s.xyz - pn;
    let inner = all(o >= vec2i(0)) && all(o <= vec2i(1));
    let sc = select(2., 1., inner);
    if (abs(dot(dp, n)) > sc * 1.5 * fp + .01 || length(dp) > sc * 6. * fp + .03 || dot(unpack_n(s.w), n) < .8) { continue; }
    let v = hist[k].rgb;
    m1 += v; m2 += v * v; mn += 1.;
    if (inner) {
      let w = mix(1. - f.x, f.x, f32(o.x)) * mix(1. - f.y, f.y, f32(o.y)) + 1e-3;
      acc += w * v; ws += w;
    }
  }
  g_nb_ok = mn >= 4.;
  if (g_nb_ok) {
    let mu = m1 / mn; let sd = sqrt(max(m2 / mn - mu * mu, vec3f(0.)));
    let r = NB_GAMMA * sd + .05 * abs(mu) + .002;
    g_nb_lo = mu - r; g_nb_hi = mu + r;
  }
  if (ws <= 0.) { return vec4f(-1.); }
  return vec4f(acc / ws, 1.);
}
const NEAR_CLEAR: f32 = .004;
fn near_trace(pn: vec3f, n: vec3f, nr: i32, rot1: f32, rot2: f32, occ: ptr<function, f32>) -> vec3f {
  // across a ring band the trace serves both stacks' near levels: a hit counts for level a within its d0 and for b
  // within its own, crossfaded by the band weight (near_levels)
  let nl = near_levels(pn, i32(vu.near.z));
  let da = vu.near_dist.x * near_level_start(nl.a); let db = vu.near_dist.x * near_level_start(nl.b);
  let d0 = select(da, max(da, db), nl.w > 0.);
  let t = normalize(select(cross(n, vec3f(1., 0., 0.)), cross(n, vec3f(0., 1., 0.)), abs(n.y) < .999)); let b = cross(n, t);
  // small per-thread state (register pressure): compacted hit points, the hits' octahedral uv and hit masks
  var Lh = vec3f(0.); var nh = 0.; var hit = 0u; var hitb = 0u;
  let inloop = (VSKIP & 64u) != 0u;
  var hq: array<vec3f, 16>; var nq = 0;   // hits, shaded after the loop (see below)
  var huv: array<vec2f, 16>;   // the hits' octahedral uv in [0, 1]
  var hw: array<f32, 16>;      // compacted hits' weights (1 outside a band)
  var hd: array<vec3f, 16>;    // compacted hits' ray directions (the hit's material: hit_id)
  // The rays start where the field clears trace()'s hit tolerance (.002) twice over. Near a concave edge the offset
  // pixel pn can lie within it of the other face (the bias exceeds its height above it, or the trilinear field reads
  // short of the true distance there), and every ray would hit at t = 0 and return the radiance of the pixel's own spot.
  var ro = pn; let dro = map_d(pn);
  if (dro < NEAR_CLEAR) { ro += calc_n(pn) * (NEAR_CLEAR - dro); }
  for (var i = 0; i < 16; i++) {
    if (i >= nr) { break; }
    let u = (f32(i) + rot1) / f32(nr); let ph = 6.2831853 * fract(f32(i) * .618034 + rot2); let r = sqrt(u);
    let d = normalize(t * (r * cos(ph)) + b * (r * sin(ph)) + n * sqrt(max(1. - u, 0.)));
    var h = -1.;
    if ((VSKIP & 512u) == 0u) { h = trace(ro, d, 0., d0); }
    let ina = h >= 0. && h < da; let inb = h >= 0. && nl.w > 0. && h < db;
    let wh = select(0., 1. - nl.w, ina) + select(0., nl.w, inb);
    if (wh > 0.) {
      if (inloop) { Lh += wh * near_hit_radiance(ro + d * h, d); } else { hq[nq] = ro + d * h; hd[nq] = d; hw[nq] = wh; nq++; }
      nh += wh; huv[i] = oct_enc(d) * .5 + .5;
      if (ina) { hit |= 1u << u32(i); }
      if (inb) { hitb |= 1u << u32(i); }
    }
  }
  // shade the hits in a compacted loop (k-th hit of every pixel together) instead of inside the ray loop, so
  // divergent hits run max(hits) times per SIMD group rather than up to nr passes
  if (!inloop) {
    for (var k = 0; k < 16; k++) {
      if (k >= nq || (VSKIP & 1024u) != 0u) { break; }
      Lh += hw[k] * near_hit_radiance(hq[k], hd[k]);
    }
  }
  *occ = nh / f32(nr);
  // the merged radiance the hits occlude (near_open counted it). The hits sample a part of the hemisphere near_open
  // integrates, so their estimate cannot exceed it; where the two disagree (probes whose normals differ from the
  // pixel's, as in a corner, carry near_open's L1-SH ratio but give the hits their own texels) it is capped there.
  // Across a ring band, each stack's part is capped by its own near_open and the two are crossfaded.
  var Lf = vec3f(0.);
  if ((VSKIP & 2048u) == 0u) {
    var uv: array<vec2f, 16>;
    for (var s = 0; s < 2; s++) {
      let lv = select(nl.a, nl.b, s == 1); let sel = select(hit, hitb, s == 1); let wt = select(1. - nl.w, nl.w, s == 1);
      if (sel == 0u || wt <= 0.) { continue; }
      let rf = f32(lvx.a[lv].x);
      for (var i = 0; i < 16; i++) { if (i >= nr) { break; } uv[i] = clamp(huv[i] * rf, vec2f(.5), vec2f(rf - .5)); }
      Lf += wt * min(PI * rad_level_sum_uv(lv, pn, n, &uv, sel, nr) / f32(nr), near_open(lv, pn, n).rgb);
    }
  }
  return PI * Lh / f32(nr) - Lf;
}
fn sdf_ao(pn: vec3f, n: vec3f) -> f32 {
  let nl = near_levels(pn, i32(vu.near.z));
  let d0 = vu.near_dist.x * mix(near_level_start(nl.a), near_level_start(nl.b), nl.w); var occ = 0.;
  for (var k = 1; k <= 5; k++) { let h = d0 * f32(k) / 5.; occ += clamp((h - map_d(pn + n * h)) / h, 0., 1.); }
  return 1. - .5 * occ / 5.;
}
// Rays of a pixel traced with a moving object in reach (near_moving): its estimate is this frame's alone.
const NEAR_LIVE_RAYS: i32 = 16;
// Whether a moving object lies within `reach` of p at this frame's pose or the last frame's: then the contact term
// depends on the pose, so neither the reprojected history nor last frame's quad traces hold for it. (This frame's
// estimate holds for the next frame if nothing moves within reach meanwhile, which that frame tests.) Each mover that
// moved since the last frame carries a bound on how far any of its points moved (su.mv[5k + 4].w, clipmap.rs), so
// its bounding sphere's distance now less that bound is a lower bound on its distance at either pose.
fn near_moving(p: vec3f, reach: f32) -> bool {
  for (var i = 0u; i < su.mv_n.x; i++) {
    let S = su.mv[5u * i + 3u]; let w = su.mv[5u * i + 4u].w;
    if (w <= 0. || S.w < 0.) { continue; }
    if (length(p - S.xyz) - S.w - w < reach) { return true; }
  }
  return false;
}
fn near_indirect(p: vec3f, pn: vec3f, n: vec3f) -> vec3f {
  // pixels on moving objects use the probes (mover_at; the near trace's misses read level-1 probes, which
  // floating objects don't have), and so do dynamic objects without mover probes (see README).
  if (vu.near.x == 0u || nls() < 2 || mover_at(p, n) || scene_dynamic(p).x < .01) { return irr_at(pn, n, true); }
  if (vu.near.x == 2u) { return irr_at(pn, n, true) * sdf_ao(pn, n); }
  let fr = select(5.588238 * f32(vu.misc.x % 64u), 0., (VSKIP & 128u) != 0u); var occ: f32;
  var U = vec3f(0.); var cov = 1.;   // open merged irradiance, and its probes' coverage (near_open)
  // across a ring band both stacks' near levels, crossfaded; the trace reaches the farther one's start
  let nl = near_levels(pn, i32(vu.near.z));
  let d0 = vu.near_dist.x * select(near_level_start(nl.a), max(near_level_start(nl.a), near_level_start(nl.b)), nl.w > 0.);
  let live = near_moving(pn, d0 + NEAR_CLEAR);
  if ((VSKIP & 2048u) == 0u) {
    var u = vec4f(0.);
    for (var s = 0; s < 2; s++) {
      if (s == 1 && nl.w <= 0.) { continue; }
      u += select(1. - nl.w, nl.w, s == 1) * near_open(select(nl.a, nl.b, s == 1), pn, n);
    }
    U = u.rgb; cov = u.w;
  }
  var E: vec3f;   // contact term
  // traced by near_main after this pass at this frame's pose, read next frame
  if (vu.near_dist.y > .5) { hist[2u * npx() + g_di] = vec4f(pn, pack_n(n)); }
  if (live) {
    // a moving object within reach: this frame's pose, every ray (fixed per pixel), no history (near_moving)
    E = near_trace(pn, n, NEAR_LIVE_RAYS, ign(g_px), ign(g_px.yx + vec2f(17., 59.)), &occ);
  } else if (vu.near_dist.y > .5) {
    let e = near_from_quads(p, pn, n);
    // no matching quad (disocclusion, first frame): no contact term until the pixel is traced
    if (e.w > 0.) { E = e.rgb; } else { E = vec3f(0.); }
  } else {
    E = near_trace(pn, n, clamp(i32(vu.near.y), 1, 16), ign(g_px + fr), ign(g_px.yx + vec2f(17., 59.) + fr), &occ);
  }
  var cnt = 0.; var H = vec3f(0.);
  if (vu.misc.y != 0u && !live) {                          // reproject: same surface point seen last frame?
    let pp = prev_px(p);
    if (pp.z > 0.) {
      let res = frame.res;
      let q = vec2i(floor(pp.xy));
      if (all(q >= vec2i(0)) && all(q < vec2i(res))) {
        let h = hist[i32(vu.misc.w) * i32(res.x * res.y) + q.y * i32(res.x) + q.x];
        let dn = length(p - vu.prev_eye.xyz);
        if (h.a >= 0. && abs(floor(h.a / 32.) / 1024. - dn) < .01 + .02 * dn) { cnt = h.a % 32.; H = h.rgb; }
      }
    }
  }
  // history outside the current neighbourhood (lighting changed, moved object, wrong surface): clip it into the
  // range, and when the clip was large restart the average from few frames so the new value takes over quickly
  if (cnt > 0. && g_nb_ok) {
    let Hc = clamp(H, g_nb_lo, g_nb_hi);
    let moved = length(Hc - H) / (length(Hc) + .01);
    if (moved > .1) { cnt = min(cnt, 3.); }
    H = Hc;
  }
  cnt = min(cnt + 1., f32(vu.near.w));
  E = mix(H, E, 1. / cnt);
  // a live pixel's estimate is this frame's: the next frame takes it as history only if nothing moved in reach since
  g_hist = vec4f(E, floor(length(p - frame.eye.xyz) * 1024. + .5) * 32. + cnt);
  // where few probes face the surface the near estimate's merged terms are partly missing: blend toward irr_at
  var R = U + E;
  if (cov < 1.) { R = mix(irr_at(pn, n, true), R, cov); }
  return max(R, vec3f(0.));
}

// Pipeline specialization (one pipeline per DBG x PRIMARY): the viewer rewrites these two lines.
const DBG: u32 = 0u;
const PRIMARY: u32 = 0u;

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
fn primary_hit(ro: vec3f, rd: vec3f, px: vec2i) -> Hit {
  var h: Hit; h.ok = false;
  if (PRIMARY == 1u) {
    let t = trace(ro, rd, 0., frame.t_max); if (t < 0.) { return h; }
    h.p = ro + rd * t; h.id = map(h.p).y; h.n = calc_n(h.p); h.ok = true; return h;
  }
  if (PRIMARY == 0u) {
    let t = v_trace(ro, rd, frame.t_max); if (t < 0.) { return h; }
    h.p = ro + rd * t; h.id = v_map(h.p).y; h.n = v_nrm(h.p); h.ok = true; return h;
  }
  let g = textureLoad(gb_pos, px, 0); let gn = textureLoad(gb_nrm, px, 0);
  if (gn.w <= 0.) { return h; }
  h.p = g.xyz; h.n = gn.xyz; h.id = g.w; h.ok = true;
  let ga = textureLoad(gb_alb, px, 0); g_has_alb = ga.w > .5; g_alb = ga.rgb;
  return h;
}

// Outgoing radiance; the specular part is also returned through spec_out for the debug view.
// VSKIP 16384 (direct light only): emission plus the direct term, nothing from the probes, the near field or
// reflection rays, as the reference at --ref-depth 1 sees it. frame.gi = 0 (setting `gi`) shades the same way at
// runtime; near_indirect still runs then, so the near-field history stays current for turning GI back on.
const DIRECT_ONLY: bool = (VSKIP & 16384u) != 0u;
// A primary hit is on the exact surface (the mesh's position and interpolated normal): direct light and its highlights
// are evaluated there. Its shadow rays start px_lift() above it, since the distance field they march may place the
// surface up to half a voxel (frame.bias) off; the probe and near-field lookups use the offset point pn.
fn px_lift() -> f32 { return frame.bias + SH_LIFT; }
// Direct light at the pixel's surface point, recording its shadow factors (g_vis) for direct_spec. The lights proved
// clear for the pixel's whole tile (tile_light_main) take shadow factor 1 instead of a march, those proved blocked 0;
// the others' marches skip
// the stretch the tile's proof covered, and read the static field only where the tile's cones toward the light are
// proved clear of moving objects. The lights in g_dl_use that the tile did not prove take their factor from g_dl_in
// (the direct pass's shared factors, dl_share).
var<private> g_dl_use: u32 = 0u;
var<private> g_dl_in: vec4u;
// Weak lights: a light whose unshadowed irradiance at the pixel is at most DL_WEAK / N of all N lights' reaching it
// takes its shadow factor interpolated from the probes (lookup.wgsl probe_factors, as probe-ray hits take theirs)
// instead of a march: together such lights make at most DL_WEAK of the pixel's direct light, so the probes' coarser
// shadow can move it by no more than that. The irradiances here are estimates for the choice only: sphere lights' and
// the sun's exact, a rectangle's that of a point at its centre with its area (its cosine at the receiver widened by
// its angular radius, so one straddling the horizon is not underrated).
const DL_WEAK: f32 = .05;
fn light_weak(p: vec3f, n: vec3f) -> u32 {
  let Y = vec3f(.2126, .7152, .0722);
  var e: array<f32, 13>; var tot = 0.; var nr = 0.;
  if (dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.) { e[8] = dot(frame.sun_col.xyz, Y) * max(dot(n, normalize(frame.sun_dir.xyz)), 0.); }
  let nl = min(frame.num_lights, MAX_LIGHTS);
  for (var i = 0u; i < nl; i++) {
    let lv = frame.light_pos_r[i].xyz - p; let D = length(lv);
    e[i] = dot(frame.light_col[i].xyz, Y) * sphere_illum(dot(n, lv / D), min(frame.light_pos_r[i].w / max(D, 1e-3), .999));
  }
  for (var i = 0u; i < min(frame.num_rects.x, MAX_RECTS); i++) {
    let c = frame.rects[4u * i].xyz; let e1 = frame.rects[4u * i + 1u].xyz; let e2 = frame.rects[4u * i + 2u].xyz;
    let a = cross(e1, e2); let la = length(a); let lv = c + .5 * (e1 + e2) - p; let D = max(length(lv), 1e-3);
    let cl = -dot(lv, a) / (la * D); let cn = min(dot(n, lv) / D + sqrt(la / PI) / D, 1.);
    e[9u + i] = dot(frame.rects[4u * i + 3u].xyz, Y) * min(la * max(cl, 0.) * max(cn, 0.) / (D * D), PI);
  }
  for (var i = 0u; i < 13u; i++) { tot += e[i]; nr += select(0., 1., e[i] > 0.); }
  var m = 0u;
  for (var i = 0u; i < 13u; i++) { if (e[i] > 0. && e[i] <= DL_WEAK * tot / nr) { m |= 1u << i; } }
  return m;
}
var<private> g_dl_ca: u32 = 0u;
// the stretches the pixel's marches may skip, proved by its samples' marches (dl_share; slots in g_dl_skm)
var<private> g_dl_sk: array<vec2f, 13>;
var<private> g_dl_skm: u32 = 0u;   // of g_dl_use, those whose factor holds within g_dl_m of the point (g_vis_ca)
var<private> g_dl_m: f32 = 1e30;
fn direct_px(p: vec3f, n: vec3f) -> vec3f {
  if (PRIMARY == 2u) {
    let px = vec2u(g_di % u32(frame.res.x), g_di / u32(frame.res.x)); let k = tile_at(px);
    let m = hist[k + 13u]; let mb = u32(m.z); g_vis_use = u32(m.x) | mb; g_vis_stat = u32(m.y); g_vis_in = vec4u(0xffffffffu);
    for (var i = 0u; i < 13u; i++) { if ((mb & (1u << i)) != 0u) { g_vis_in[i / 4u] &= ~(0xffu << (8u * (i % 4u))); } }
    let sh = g_dl_use & ~g_vis_use;
    for (var i = 0u; i < 13u; i++) {
      if ((sh & (1u << i)) != 0u) { let b = 0xffu << (8u * (i % 4u)); g_vis_in[i / 4u] = (g_vis_in[i / 4u] & ~b) | (g_dl_in[i / 4u] & b); }
    }
    g_vis_use |= sh; g_vis_pa = g_dl_ca & sh; g_vis_pt = g_vis_use & ~sh;
    // the weak lights left take the probes' factors (light_weak)
    let wk = light_weak(p, n) & ~g_vis_use;
    if (VIS_CACHE && wk != 0u && !on_rigid_mover(p)) {
      let f = probe_factors(p + n * px_lift(), n);
      if (g_pf_ok) {
        for (var i = 0u; i < 13u; i++) {
          if ((wk & (1u << i)) != 0u) { let b = 0xffu << (8u * (i % 4u)); g_vis_in[i / 4u] = (g_vis_in[i / 4u] & ~b) | (f[i / 4u] & b); }
        }
        g_vis_use |= wk;
      }
    }
    g_sh_skip = array<vec4f, 8>(hist[k + 5u], hist[k + 6u], hist[k + 7u], hist[k + 8u], hist[k + 9u], hist[k + 10u], hist[k + 11u], hist[k + 12u]);
    // the samples' stretches: joined to the tile's where they overlap, else the longer one
    for (var i = 0u; i < 13u; i++) {
      if ((g_dl_skm & (1u << i)) == 0u) { continue; }
      let e = i / 4u; let c = i % 4u; let a = vec2f(g_sh_skip[e][c], g_sh_skip[4u + e][c]); let b = g_dl_sk[i];
      var r = b;
      if (a.y > a.x) { if (b.x <= a.y && a.x <= b.y) { r = vec2f(min(a.x, b.x), max(a.y, b.y)); } else if (a.y - a.x > b.y - b.x) { r = a; } }
      g_sh_skip[e][c] = r.x; g_sh_skip[4u + e][c] = r.y;
    }
  }
  g_vis_rec = true; let E = direct_light(p, n, px_lift()); g_vis_rec = false; g_vis_use = 0u; g_vis_stat = 0u; g_sh_skip = array<vec4f, 8>();
  g_vis_pa = 0u; g_vis_pt = 0u;
  return E;
}
fn lambert(mat: Material) -> bool { return (mat.metal < .01 && mat.rough > .95) || (VSKIP & 16u) != 0u; }
fn surf_mat(p: vec3f, id: f32) -> Material { var mat = material(p, id); if (g_has_alb) { mat.alb = g_alb; } return mat; }
// The direct pass (dl_main) shades the pixel's direct light and its highlights on its own, before the view pass, which
// reads them (g_dl_e, g_dl_s): the shadow marches then run in a kernel of their own, with the occupancy of its smaller
// register footprint. Shaded views on the raster G-buffer only (the --vskip count statistics stay in the view pass).
const DL_PASS: bool = PRIMARY == 2u && !SH_COUNT && (DBG == 0u || DBG == 4u);
var<private> g_dl_e: vec3f;   // the direct pass's direct irradiance
var<private> g_dl_s: vec3f;   // and highlights (direct_spec)
fn shade(p: vec3f, rd: vec3f, n: vec3f, id: f32, spec_out: ptr<function, vec3f>) -> vec3f {
  let mat = surf_mat(p, id);
  let pn = p + n * frame.bias;   // primary hits are on the exact surface; the GI/shadow field may be offset by ~½ voxel
  let gi = !DIRECT_ONLY && frame.gi != 0u;
  var E = vec3f(0.);
  if (!DIRECT_ONLY) { E = near_indirect(p, pn, n); }
  if (!gi) { E = vec3f(0.); }
  if (DL_PASS) { E += g_dl_e; } else { E += direct_px(p, n); }
  *spec_out = vec3f(0.);
  if (lambert(mat)) { return mat.em + mat.alb / PI * E; }   // plain Lambert
  let V = -rd; let NoV = max(dot(n, V), 1e-3);
  let F0 = mix(vec3f(.04), mat.alb, mat.metal);
  let ab = env_brdf(mat.rough, NoV); let spec_w = F0 * ab.x + ab.y;
  let kd = mat.alb * (1. - mat.metal) * (1. - (.04 * ab.x + ab.y));               // energy left for the diffuse lobe
  var Li = vec3f(0.);
  if (gi) { Li = spec_radiance(pn, n, reflect(rd, n), mat.rough); }
  var Sd: vec3f;
  if (DL_PASS) { Sd = g_dl_s; } else { Sd = direct_spec(p, n, V, F0, mat.rough); }
  *spec_out = spec_w * Li + Sd;
  return mat.em + kd / PI * E + *spec_out;
}
fn hue(h: f32) -> vec3f { return clamp(abs(fract(h + vec3f(0., 2. / 3., 1. / 3.)) * 6. - 3.) - 1., vec3f(0.), vec3f(1.)); }

@compute @workgroup_size(8, 8)   // the viewer rewrites this line (VIEW_WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let res = frame.res;
  if (f32(gid.x) >= res.x || f32(gid.y) >= res.y) { return; }
  let pix = vec2i(gid.xy);
  // contribution marks from one pixel per 2×2 block per frame, rotating (lod.rs holds marks over several frames)
  g_mark = select(0u, 1u, frame.lod2.w > 0. && ((gid.x & 1u) | ((gid.y & 1u) << 1u)) == (u32(frame.lod2.w) & 3u));
  // the pixel's sample position: its centre plus this frame's TAA offset (the raster G-buffer is jittered alike)
  let rd = cam_dir(vec2f(gid.xy) + .5 + vu.jit.xy, res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz);
  let eye = frame.eye.xyz;
  let di = gid.y * u32(res.x) + gid.x;
  g_px = vec2f(f32(gid.x) + .5, res.y - f32(gid.y) - .5);   // gl_FragCoord convention (y up) for the noise
  g_di = di;
  let hit = primary_hit(eye, rd, pix);
  // the direct pass's results, in slots this pass overwrites below (the history half it writes, SURF)
  if (DL_PASS && hit.ok) { g_dl_e = hist[(1u - vu.misc.w) * npx() + di].rgb; g_dl_s = hist[2u * npx() + di].rgb; }
  if (vu.near_dist.y > .5) { hist[2u * npx() + di] = vec4f(1e30); }   // near_indirect overwrites when it uses the near field
  if (!hit.ok) {
    let cs = select(vec3f(.05, 0., .05), sky(rd), DBG == 0u);
    textureStore(out_tex, pix, vec4f(tonemap(cs), 1.));
    hdr[di] = vec4f(cs, 1e9);   // w = view depth (overlay depth test)
    hist[(1u - vu.misc.w) * u32(res.x * res.y) + di] = vec4f(0., 0., 0., -1.);
    return;
  }
  let p = hit.p; let n = hit.n; let m = vec2f(0., hit.id); let t = length(p - eye);
  let pb = p + n * frame.bias;
  var c: vec3f; var sp: vec3f;
  switch (DBG) {
    case 1u: { c = near_indirect(p, pb, n) / PI; }
    case 2u: { c = (near_indirect(p, pb, n) + direct_light(p, n, px_lift())) / PI; }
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
    case 8u: { var occ: f32; _ = near_trace(pb, n, 16, .5, .5, &occ); c = -log(max(1. - vec3f(occ), vec3f(1e-4))) / frame.expo; }
    default: { c = shade(p, rd, n, m.y, &sp); }
  }
  if (SH_COUNT) { c = g_sh_stat.xyz; c.z += 1e4 * g_sh_stat.w; textureStore(out_tex, pix, vec4f(g_sh_stat)); }
  else { textureStore(out_tex, pix, vec4f(tonemap(c), 1.)); }
  hdr[di] = vec4f(c, t);   // w = view depth (overlay depth test)
  hist[(1u - vu.misc.w) * u32(res.x * res.y) + di] = g_hist;
}

// The direct pass (DL_PASS): per pixel, direct_px and direct_spec as shade evaluates them (direct_spec's lights beyond
// the lobe's traced interval, which lobe_t_end gives without the cone), into the view scratch slots the view pass
// reads first and then overwrites: the irradiance in the history half it writes, the highlights in SURF.
// Shadow factors are found coarse to fine, in three kernels that each give one thread to one point: dl_coarse marches
// the samples at every fourth pixel each way, dl_fine the other samples at every second pixel, dl_main the pixels. A
// sample's record (DL_REC words in the view scratch, dl_rec) holds its factors and what each holds for. Each fine sample,
// and then each pixel, takes for each light the tile did not prove the factor of its 1, 2 or 4 surrounding samples of
// the level above instead of a march, where those lie on its surface (normals within DL_SHARE_COS, offsets within
// DL_SHARE_PLANE of its tangent plane) and agree (within DL_SHARE_GAP), and each sample's march showed its factor
// holds for every shadow ray starting as near it as this point's (soft_shadow_cone with g_mg: lit with every occluder
// more than that distance outside its cone, or blocked that much deeper than it). A sample claims that distance as
// DL_SHARE_C (coarse) or DL_SHARE_F times its pixel's footprint on its surface, which covers every point that reads
// it; a sample shared from the coarse ones keeps what is left of their distances. So a thin occluder near a sample's
// ray (a pole, a cable) makes the points around it march: a shadow is missed only if it passes every sample's ray
// at more than that distance and yet reaches a point's cone, which it cannot. Penumbrae (factors strictly between 0
// and 1) march. A pixel that is itself a sample takes every factor its sample found, so every pixel's lights are
// marched at most once: by the pixel or by its sample.
const DL_SHARE_GAP: f32 = .1;
const DL_SHARE_COS: f32 = .9;
const DL_SHARE_PLANE: f32 = .1;
const DL_SHARE_C: f32 = 6.;   // >= the farthest pixel (and fine sample plus its pixels) from a coarse sample it serves, in pixels
const DL_SHARE_F: f32 = 3.;   // >= the farthest pixel from a fine sample it serves
// Sample records, after the tiles in the view scratch (viewer.rs sizes it), one per point of the grid of every second
// pixel (dl_dims: res / 2 + 2 each way, so every pixel has its samples on both sides), DL_REC entries each: the 13
// factors as f16 pairs (words 0-6), the slots recorded (word 7, g_vis_m; bit 31: the sample has a surface), the slots
// whose factor holds within the claimed distance anywhere (word 8, bits 0-12) or in the sample's tile (bits 16-28),
// that distance (word 9), the slots marched on the static field alone (word 10, g_vis_sst), per slot the stretch the
// neighbouring points' marches may skip (words 11-23, g_vis_nb). A pixel whose samples all proved such a stretch for a
// light (it lies within their claimed distances) skips their common part, joined to its tile's stretch.
const DL_REC: u32 = 6u;
fn dl_dims() -> vec2u { return vec2u(frame.res) / 2u + 2u; }
fn dl_rec(q: vec2u) -> u32 {
  let nq = quads(); let nt = (vec2u(frame.res) + 7u) / 8u;
  return 3u * npx() + 2u * nq.x * nq.y + 18u * nt.x * nt.y + DL_REC * (q.y * dl_dims().x + q.x);
}
fn dl_word(a: u32, w: u32) -> u32 { return bitcast<u32>(hist[a + w / 4u][w % 4u]); }
// world size of a pixel at surface point p (normal n), seen along rd
fn px_footprint(p: vec3f, n: vec3f, rd: vec3f) -> f32 {
  return length(p - frame.eye.xyz) * 2. * frame.tan_h / frame.res.y / max(abs(dot(n, rd)), .25);
}
// g_dl_use, g_dl_in, g_dl_ca, g_dl_m for the point at c (surface point p, normal n) on the grid whose surrounding
// samples are s samples apart (s = 1: a pixel, c its coordinates; s = 2: a fine sample, c its grid coordinates)
fn dl_share(c: vec2u, s: u32, p: vec3f, n: vec3f) {
  g_dl_use = 0u; g_dl_ca = 0u; g_dl_m = 1e30; g_dl_in = vec4u(0u); g_dl_skm = 0u;
  let b = c / 2u; let f = .5 * vec2f(c % 2u);
  // the point's screen tile (8x8 pixels: 4x4 samples)
  let tp = select(c / 8u, c / 4u, s == 2u);
  var as_ = array<u32, 4>(); var ws = array<f32, 4>(); var ns = 0u; var m = 0x1fffu; var ca = 0x1fffu; var mr = 1e30;
  var sv = 0x1fffu;   // the slots whose stretch every sample's holds for this point
  for (var j = 0u; j < 4u; j++) {
    let d = vec2u(j & 1u, j >> 1u);
    let w = select(1. - f.x, f.x, d.x == 1u) * select(1. - f.y, f.y, d.y == 1u);
    if (w <= 0.) { continue; }
    let q = s * (b + d); let a = dl_rec(q);
    let sm = dl_word(a, 7u); if (sm == 0u) { return; }
    let gp = textureLoad(gb_pos, vec2i(2u * q), 0).xyz; let gn = textureLoad(gb_nrm, vec2i(2u * q), 0).xyz;
    let dp = gp - p;
    if (dot(gn, n) < DL_SHARE_COS || abs(dot(dp, n)) > DL_SHARE_PLANE * length(dp) + .002) { return; }
    // how far apart the two points' shadow rays start (both lifted px_lift along their normals)
    let dr = length(dp) + px_lift() * length(gn - n) + .001;
    let M = bitcast<f32>(dl_word(a, 9u));
    if (dr > M) { return; }
    let cw = dl_word(a, 8u);
    let same = all(q / 4u == tp);
    m &= sm & select(cw & 0x1fffu, cw >> 16u, same); ca &= cw & 0x1fffu; mr = min(mr, M - dr);
    sv &= sm & select(~dl_word(a, 10u), 0xffffffffu, same);
    as_[ns] = a; ws[ns] = w; ns++;
  }
  for (var i = 0u; i < 13u; i++) {
    if ((m & (1u << i)) == 0u) { continue; }
    var lo = 1.; var hi = 0.; var v = 0.;
    for (var j = 0u; j < ns; j++) { let x = unpack2x16float(dl_word(as_[j], i / 2u))[i % 2u]; lo = min(lo, x); hi = max(hi, x); v += ws[j] * x; }
    if (hi - lo > DL_SHARE_GAP) { continue; }
    g_dl_use |= 1u << i; g_dl_in[i / 4u] |= u32(round(clamp(v, 0., 1.) * 255.)) << (8u * (i % 4u));
  }
  g_dl_ca = g_dl_use & ca; g_dl_m = mr;
  // a pixel's marches skip the stretch all of its samples proved clear for it
  if (s == 1u) {
    let mk = sv & ~g_dl_use;
    for (var i = 0u; i < 13u; i++) {
      if ((mk & (1u << i)) == 0u) { continue; }
      var lo = 0.; var hi = 1e30;
      for (var j = 0u; j < ns; j++) { let x = unpack2x16float(dl_word(as_[j], 11u + i)); lo = max(lo, x.x); hi = min(hi, x.y); }
      if (hi > lo) { g_dl_sk[i] = vec2f(lo, hi); g_dl_skm |= 1u << i; }
    }
  }
}
// a pixel that is the sample at q: every factor the sample recorded
fn dl_own(q: vec2u) {
  g_dl_use = 0u; g_dl_ca = 0u; g_dl_in = vec4u(0u);
  let a = dl_rec(q); let sm = dl_word(a, 7u) & 0x1fffu;
  for (var i = 0u; i < 13u; i++) {
    if ((sm & (1u << i)) == 0u) { continue; }
    let x = unpack2x16float(dl_word(a, i / 2u))[i % 2u];
    g_dl_use |= 1u << i; g_dl_in[i / 4u] |= u32(round(clamp(x, 0., 1.) * 255.)) << (8u * (i % 4u));
  }
}
// march the sample at grid point q (fine: between the coarse ones, sharing theirs where it can) and store its record
fn dl_sample(q: vec2u, fine: bool) {
  let res = frame.res; let px = 2u * q;
  var f = array<u32, 7>(); var m = 0u; var cl = 0u; var M = 0.; var sst = 0u; var nb = array<u32, 13>();
  if (f32(px.x) < res.x && f32(px.y) < res.y) {
    let rd = cam_dir(vec2f(px) + .5 + vu.jit.xy, res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz);
    g_di = px.y * u32(res.x) + px.x;
    let h = primary_hit(frame.eye.xyz, rd, vec2i(px));
    if (h.ok) {
      M = select(DL_SHARE_C, DL_SHARE_F, fine) * px_footprint(h.p, h.n, rd);
      if (fine) { dl_share(q, 2u, h.p, h.n); if (g_dl_use != 0u) { M = min(M, g_dl_m); } }
      g_mg = M; g_mg_n = vec4f(h.n, px_lift());
      _ = direct_px(h.p, h.n); g_dl_use = 0u; g_dl_ca = 0u; g_mg = 0.;
      for (var i = 0u; i < 7u; i++) { f[i] = pack2x16float(vec2f(g_vis[2u * i], select(0., g_vis[min(2u * i + 1u, 12u)], i < 6u))); }
      m = g_vis_m | (1u << 31u); cl = (g_vis_ca & 0x1fffu) | ((g_vis_ct & 0x1fffu) << 16u);
      sst = g_vis_sst; nb = g_vis_nb;
    }
  }
  let a = dl_rec(q);
  hist[a] = bitcast<vec4f>(vec4u(f[0], f[1], f[2], f[3]));
  hist[a + 1u] = bitcast<vec4f>(vec4u(f[4], f[5], f[6], m));
  hist[a + 2u] = bitcast<vec4f>(vec4u(cl, bitcast<u32>(M), sst, nb[0]));
  hist[a + 3u] = bitcast<vec4f>(vec4u(nb[1], nb[2], nb[3], nb[4]));
  hist[a + 4u] = bitcast<vec4f>(vec4u(nb[5], nb[6], nb[7], nb[8]));
  hist[a + 5u] = bitcast<vec4f>(vec4u(nb[9], nb[10], nb[11], nb[12]));
}
// one thread per coarse sample: grid points (2i, 2j)
@compute @workgroup_size(8, 8)
fn dl_coarse(@builtin(global_invocation_id) gid: vec3u) {
  let q = 2u * gid.xy;
  if (any(q >= dl_dims())) { return; }
  dl_sample(q, false);
}
// one thread per fine sample: the three other grid points of each coarse cell (x: 3 per cell)
@compute @workgroup_size(8, 8)
fn dl_fine(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x % 3u;
  let q = 2u * vec2u(gid.x / 3u, gid.y) + vec2u(select(1u, 0u, k == 1u), select(0u, 1u, k >= 1u));
  if (any(q >= dl_dims())) { return; }
  dl_sample(q, true);
}
@compute @workgroup_size(8, 8)
fn dl_main(@builtin(global_invocation_id) gid: vec3u) {
  let res = frame.res;
  if (f32(gid.x) >= res.x || f32(gid.y) >= res.y) { return; }
  let rd = cam_dir(vec2f(gid.xy) + .5 + vu.jit.xy, res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz);
  let di = gid.y * u32(res.x) + gid.x; g_di = di;
  let hit = primary_hit(frame.eye.xyz, rd, vec2i(gid.xy));
  if (!hit.ok) { return; }
  let p = hit.p; let n = hit.n; let mat = surf_mat(p, hit.id);
  if (all((gid.xy & vec2u(1u)) == vec2u(0u))) { dl_own(gid.xy / 2u); } else { dl_share(gid.xy, 1u, p, n); }
  let E = direct_px(p, n); g_dl_use = 0u; g_dl_ca = 0u; g_dl_skm = 0u;
  var Sd = vec3f(0.);
  if (!lambert(mat)) {
    let gi = !DIRECT_ONLY && frame.gi != 0u;
    g_lobe_t = select(0., lobe_t_end(p + n * frame.bias, mat.rough), gi);
    Sd = direct_spec(p, n, -rd, mix(vec3f(.04), mat.alb, mat.metal), mat.rough);
  }
  hist[(1u - vu.misc.w) * npx() + di] = vec4f(E, 0.);
  hist[2u * npx() + di] = vec4f(Sd, 0.);
}

// Screen tiles of 8x8 pixels (lookup.wgsl tile_light): per tile, after the near-trace quads in the view scratch, 18
// entries: the shadow-ray origins' bounding ball (c, rho; rho < 0: no pixel), the empty balls above the tile, per
// light slot (component b % 4 of entries 5 + b / 4 and 9 + b / 4: its start and end) the stretch of the rays over which
// every pixel's march toward that light is proved to see no occluder ((0, TILE_ALL): its march returns 1), then (entry
// 13's x) the slots proved whole as one mask and (its y) the slots whose cones moving objects are proved to stay clear
// of (tile_movers_clear; per slot, component b % 4 of entry 14 + b / 4, 1: clear). tile_main (one workgroup per tile), tile_light_main (one thread per tile and light)
// and tile_mask_main (one per tile) run before the view pass whenever the G-buffer does (PRIMARY 2), from its points
// and normals.
fn tile_at(px: vec2u) -> u32 {
  let nq = quads(); let nt = (vec2u(frame.res) + 7u) / 8u;
  return 3u * npx() + 2u * nq.x * nq.y + 18u * ((px.y / 8u) * nt.x + px.x / 8u);
}
var<workgroup> w_tlo: array<atomic<u32>, 3>;   // origins' bounding box: min (as ~key), max (key) of each axis
var<workgroup> w_thi: array<atomic<u32>, 3>;
var<workgroup> w_tn: array<atomic<i32>, 4>;    // normals' sum (fixed point), valid pixels
// order-preserving u32 key of a float
fn fkey(f: f32) -> u32 { let b = bitcast<u32>(f); return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u); }
fn fkey_inv(k: u32) -> f32 { return bitcast<f32>(select(~k, k & 0x7fffffffu, (k & 0x80000000u) != 0u)); }
@compute @workgroup_size(8, 8)
fn tile_main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let inb = f32(gid.x) < frame.res.x && f32(gid.y) < frame.res.y;
  if (inb) {
    let gn = textureLoad(gb_nrm, vec2i(gid.xy), 0);
    if (gn.w > 0.) {
      let o = textureLoad(gb_pos, vec2i(gid.xy), 0).xyz + gn.xyz * px_lift();
      for (var i = 0; i < 3; i++) { atomicMax(&w_tlo[i], ~fkey(o[i])); atomicMax(&w_thi[i], fkey(o[i])); atomicAdd(&w_tn[i], i32(round(gn[i] * 1024.))); }
      atomicAdd(&w_tn[3], 1);
    }
  }
  workgroupBarrier();
  if (li >= 5u) { return; }
  let k = tile_at((gid.xy / 8u) * 8u);
  if (li == 0u) { for (var i = 5u; i < 18u; i++) { hist[k + i] = vec4f(0.); } }
  if (atomicLoad(&w_tn[3]) == 0) { if (li == 0u) { hist[k] = vec4f(0., 0., 0., -1.); } return; }
  let lo = vec3f(fkey_inv(~atomicLoad(&w_tlo[0])), fkey_inv(~atomicLoad(&w_tlo[1])), fkey_inv(~atomicLoad(&w_tlo[2])));
  let hi = vec3f(fkey_inv(atomicLoad(&w_thi[0])), fkey_inv(atomicLoad(&w_thi[1])), fkey_inv(atomicLoad(&w_thi[2])));
  let c = .5 * (lo + hi); let rho = .5 * length(hi - lo) + 1e-4;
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
  // thread = tile * (lights in use) + light: sphere lights 0..nl-1, the sun (8), rectangles (9..)
  let nl = min(frame.num_lights, MAX_LIGHTS); let ns = select(0u, 1u, dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.);
  let na = nl + ns + min(frame.num_rects.x, MAX_RECTS); if (na == 0u) { return; }
  let nt = (vec2u(frame.res) + 7u) / 8u; let tile = gid.x / na; if (tile >= nt.x * nt.y) { return; }
  let a = gid.x % na;
  let b = select(select(9u + a - nl - ns, 8u, a == nl && ns == 1u), a, a < nl);
  let k = tile_at(8u * vec2u(tile % nt.x, tile / nt.x));
  let C = hist[k]; if (C.w < 0.) { return; }
  let J = tile_light(b, C.xyz, C.w, px_lift(), array<vec4f, 4>(hist[k + 1u], hist[k + 2u], hist[k + 3u], hist[k + 4u]));
  // flags: 1 the cones are clear of moving objects, 2 the march returns 0 (tile_blocked)
  var fl = select(0., 1., tile_movers_clear(b, C.xyz, C.w, px_lift()));
  if (!(J.x <= 0. && J.y >= TILE_ALL) && tile_blocked(b, C.xyz, C.w, px_lift(), select(0., J.y, J.y > J.x && J.y < TILE_ALL))) { fl += 2.; }
  if (fl > 0.) {
    let e = k + 14u + b / 4u;
    switch (b % 4u) {
      case 0u: { hist[e].x = fl; }
      case 1u: { hist[e].y = fl; }
      case 2u: { hist[e].z = fl; }
      default: { hist[e].w = fl; }
    }
  }
  if (J.y > J.x) {
    // a constant component per store (a dynamic index may store the whole vector, racing the other lights' threads)
    let e = k + 5u + b / 4u;
    switch (b % 4u) {
      case 0u: { hist[e].x = J.x; hist[e + 4u].x = J.y; }
      case 1u: { hist[e].y = J.x; hist[e + 4u].y = J.y; }
      case 2u: { hist[e].z = J.x; hist[e + 4u].z = J.y; }
      default: { hist[e].w = J.x; hist[e + 4u].w = J.y; }
    }
  }
}
// one thread per tile: the lights proved for the rays' whole length into one mask (entry 13's x, as a float), the lights
// proved clear of moving objects into another (its y), the lights proved blocked into a third (its z)
@compute @workgroup_size(64)
fn tile_mask_main(@builtin(global_invocation_id) gid: vec3u) {
  let nt = (vec2u(frame.res) + 7u) / 8u; if (gid.x >= nt.x * nt.y) { return; }
  let k = tile_at(8u * vec2u(gid.x % nt.x, gid.x / nt.x)); var m = 0u; var ms = 0u; var mb = 0u;
  for (var i = 0u; i < 4u; i++) {
    let a = hist[k + 5u + i]; let b = hist[k + 9u + i]; let s = hist[k + 14u + i];
    for (var c = 0u; c < 4u; c++) {
      if (a[c] <= 0. && b[c] >= TILE_ALL) { m |= 1u << (4u * i + c); }
      let f = u32(s[c]);
      if ((f & 1u) != 0u) { ms |= 1u << (4u * i + c); }
      if ((f & 2u) != 0u) { mb |= 1u << (4u * i + c); }
    }
  }
  hist[k + 13u] = vec4f(f32(m), f32(ms), f32(mb), 0.);
}

// Quarter-rate near trace (vu.near_dist.y): one pixel per 2x2 quad, rotating through the quad over 4 frames, traced
// with full SIMD occupancy; the view pass of the next frame reads the quads around each pixel (near_from_quads) and
// accumulates them in the per-pixel history as before.
@compute @workgroup_size(8, 8)
fn near_main(@builtin(global_invocation_id) gid: vec3u) {
  let nq = quads();
  if (gid.x >= nq.x || gid.y >= nq.y) { return; }
  g_mark = select(0u, 1u, frame.lod2.w > 0.);
  let offs = array<vec2u, 4>(vec2u(0u, 0u), vec2u(1u, 1u), vec2u(1u, 0u), vec2u(0u, 1u));
  let rp = min(gid.xy * 2u + offs[vu.misc.x % 4u], vec2u(frame.res) - 1u);
  let s = hist[2u * npx() + rp.y * u32(frame.res.x) + rp.x];
  let k = 3u * npx() + 2u * (gid.y * nq.x + gid.x);
  if (s.x > 1e29) { hist[k + 1u] = vec4f(1e30); return; }
  g_px = vec2f(f32(rp.x) + .5, frame.res.y - f32(rp.y) - .5);
  let fr = select(5.588238 * f32(vu.misc.x % 64u), 0., (VSKIP & 128u) != 0u); var occ: f32;
  let E = near_trace(s.xyz, unpack_n(s.w), clamp(i32(vu.near.y), 1, 16), ign(g_px + fr), ign(g_px.yx + vec2f(17., 59.) + fr), &occ);
  hist[k] = vec4f(E, occ);
  hist[k + 1u] = s;
}
