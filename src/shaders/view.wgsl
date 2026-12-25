// Final shading: primary visibility + cascade lookups.
// frame.debug: 0 shaded, 1 irradiance, 2 lighting (white albedo), 3 direct only, 4 specular only,
// 5 cascade-0 probe normals, 6 valid probe count, 7 surface normals, 8 near-field occlusion.
@group(1) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
struct ViewU {
  prev_eye: vec4f, prev_rt: vec4f, prev_up: vec4f, prev_fw: vec4f,   // previous frame's camera (near-trace reprojection)
  near: vec4u,       // mode (0 off, 1 trace, 2 SDF AO), rays, level, history max
  misc: vec4u,       // frame counter, history valid, primary (0 exact, 1 sdf, 2 raster G-buffer), -
  near_dist: vec4f,  // x = near distance factor, y = 1: quarter-rate near trace (near_main, see below), z = 1: near_main's
                     // pixel dispatch
  jit: vec4f,        // xy: this frame's sub-pixel offset of the primary rays (TAA, taa.rs), in pixels
  dl: vec4f,         // shadow quality (viewer.rs SHADOW_QUALITY): x the weak-light share DL_WEAK, y the grid stride (dl_main),
                     // z the tiles' stride (tile_at)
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
// linear radiance at the jittered sample (TAA input), w = depth; until the view pass writes it, the contact terms of the
// pixels that trace their own near field (near_main)
@group(1) @binding(8) var<storage, read_write> hdr: array<vec4f>;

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
  for (var i = 0u; i < n_rects(); i++) {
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
// or passed closest. Lobes narrower than the top level's texel trace to t_max (the sky beyond); the cone runs at least
// over the near field's interval (lobe_lo), whose occluders cover their share of level c's radiance; lobes wider than
// level 0's texel fade to irradiance. Hits and the cone's occluders keep is_direct_light emission: lights within the
// traced interval reflect through the cone, and direct_spec gives the highlights of those beyond it (lobe_far).
// (nq, f: the field's normal and values at the hit)
fn lobe_hit(q: vec3f, rd: vec3f, nq: vec3f, f: FieldAt) -> vec3f {
  let mat = material(q, hit_id(q, rd, f));
  var L = mat.em;
  if (dot(mat.alb, mat.alb) > 0.) {
    // direct light and bounce at the hit from one read of the probes (lookup.wgsl hit_light): the bounce as probe-ray
    // hits take it, the direct light the probes' stored light (g_hit_stored)
    let qn = q + nq * .01;
    g_hit_stored = true;
    let hl = hit_light(q, nq, on_rigid_mover(f), true, false);
    g_hit_stored = false;
    L += mat.alb * (1. - mat.metal * .5) / PI * (mover_irr(qn, nq, hl.b) + hl.d);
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
  let lf = lobe_lf(rough); var L = vec3f(0.);
  if (lf > -1.) { L = lobe_radiance(p, n, R, rough, lf); }
  return vec4f(L, clamp(-lf, 0., 1.));
}
fn spec_mix(L: vec4f, E: vec3f) -> vec3f { return mix(L.rgb, E / PI, L.a); }
fn lobe_radiance(p: vec3f, n: vec3f, R: vec3f, rough: f32, lf: f32) -> vec3f {
  let a = rough * rough;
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
    Lb += ws * select(select(1. - fr, 1., fr <= .001), fr, hi) * lobe_beyond(b, select(c0, c1, hi), p, n, R);
  }
  var L = Lb;
  var t_end = 0.; if (SPEC_TRACE) { t_end = lobe_t_end(p, rough); }
  g_lobe_t = t_end;
  if (SPEC_TRACE && t_end > 0.) {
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
      // the field at the hit; a near miss is first moved onto the surface it passed (one call site of the field)
      var nq: vec3f; var f: FieldAt;
      for (var k = 0; k < 2; k++) {
        f = field_at(q); nq = hit_normal(q, f.s.x, f.d.x);
        if (k == 1 || dq <= 0.) { break; }
        q -= nq * dq; v = -nq;
      }
      L = mix(L, lobe_hit(q, v, nq, f), 1. - smoothstep(-1., 1., x));
    }
  }
  return L;
}

// ---- near-field indirect diffuse ("cascade -1", vu.near.x) ------------------------------------------------------
// 1: the pixel is cascade level -1 over [0, d0), d0 = near_dist x start of level k = near_levels(p), merged with
// level k beyond d0. Its irradiance is near_open (level k's merged radiance as if every ray missed, per pixel without noise)
// plus the contact term: vu.near.y cosine rays, each hit adding its shaded radiance minus the merged radiance in that
// direction, which near_open counted. Misses add nothing, so only pixels with geometry within d0 carry noise, and
// only the contact term is reprojected and accumulated (interleaved gradient noise of the pixel, the same every frame).
// 2: irr_at x SDF ambient occlusion.
var<private> g_hist: vec4f = vec4f(0., 0., 0., -1.);
var<private> g_px: vec2f;
fn ign(px: vec2f) -> f32 { return fract(52.9829189 * fract(dot(px, vec2f(.06711056, .00583715)))); }
// A near-trace hit's radiance: emission, or its albedo (hit_albedo) over the light reaching it. That light only feeds the pixel's
// indirect light, as at a probe ray's hit, so its direct part reads the probes' cached shadow factors instead of
// marching (lookup.wgsl hit_light).
fn near_hit_radiance(q: vec3f, rd: vec3f) -> vec3f {
  let f = field_at(q); let m = op_u(f.s, f.d); let mat = material(q, hit_id(q, rd, f));
  var L = select(mat.em, vec3f(0.), is_direct_light(m.y));
  if (dot(mat.alb, mat.alb) > 0.) {
    // direct light and bounce from one read of the probes (lookup.wgsl hit_light)
    let nq = hit_normal(q, f.s.x, f.d.x); var E = vec3f(0.);
    let hl = hit_light(q, nq, on_rigid_mover(f), (VSKIP & 8u) == 0u, false);
    if ((VSKIP & 4u) == 0u) { E += hl.d; }
    if ((VSKIP & 8u) == 0u) { E += mover_irr(q + nq * .01, nq, hl.b); }
    L += hit_albedo(mat, nq, rd) / PI * E;
  }
  return L;
}
var<private> g_di: u32;               // this pixel's index (main)
fn npx() -> u32 { return u32(frame.res.x) * u32(frame.res.y); }
fn quads() -> vec2u { return (vec2u(frame.res) + 1u) / 2u; }
fn pack_n(n: vec3f) -> f32 { return bitcast<f32>(pack2x16snorm(oct_enc(n))); }
fn unpack_n(w: f32) -> vec3f { return oct_dec(unpack2x16snorm(bitcast<u32>(w))); }
// Quarter-rate near field: the previous frame's near_main results of the 4x4 quads around p's reprojected pixel,
// weighted by a tent two quads wide and by surface match (the traced pixel's position/normal against this pixel's).
// Each quad traces its own fixed ray pattern, so the tent's quads together give the pixel up to 16 patterns' rays.
// w < 0: none.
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
  // 4x4 quads: every quad on the same surface (a looser footprint beyond the inner 2x2) feeds the estimate and the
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
    let w = (2. - abs(f32(o.x) - f.x)) * (2. - abs(f32(o.y) - f.y)) + 1e-3;
    acc += w * v; ws += w;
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
      hq[nq] = ro + d * h; hd[nq] = d; hw[nq] = wh; nq++;
      nh += wh; huv[i] = oct_enc(d) * .5 + .5;
      if (ina) { hit |= 1u << u32(i); }
      if (inb) { hitb |= 1u << u32(i); }
    }
  }
  // shade the hits in a compacted loop (k-th hit of every pixel together) instead of inside the ray loop, so
  // divergent hits run max(hits) times per SIMD group rather than up to nr passes
  for (var k = 0; k < 16; k++) {
    if (k >= nq || (VSKIP & 1024u) != 0u) { break; }
    Lh += hw[k] * near_hit_radiance(hq[k], hd[k]);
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
// Whether the pixel's near field (of near levels nl) has a moving object within its reach.
fn near_live(pn: vec3f, nl: NearLv) -> bool {
  // across a ring band the trace reaches the farther of both stacks' near levels' starts
  let d0 = vu.near_dist.x * select(near_level_start(nl.a), max(near_level_start(nl.a), near_level_start(nl.b)), nl.w > 0.);
  return near_moving(pn, d0 + NEAR_CLEAR);
}
// The rays the pixel traces itself this frame (near_main's pixel dispatch): live (near_live) all NEAR_LIVE_RAYS, else
// without the quarter-rate near trace vu.near.y, and with it none (0): the pixel reads the quads' traces.
fn near_own_rays(live: bool) -> i32 {
  if (live) { return NEAR_LIVE_RAYS; }
  return select(clamp(i32(vu.near.y), 1, 16), 0, vu.near_dist.y > .5);
}
// The pixel's indirect irradiance; with `spec` also the probes' irradiance there without the visibility test, for the
// wide reflection lobes (g_spec_e; spec_mix).
var<private> g_spec_e: vec3f;
fn near_indirect(p: vec3f, pn: vec3f, n: vec3f, spec: bool) -> vec3f {
  // pixels on moving objects use the probes (mover_index; the near trace's misses read level-1 probes, which
  // floating objects don't have), and so do dynamic objects without mover probes (see README).
  var dy: vec2f;
  let probes = vu.near.x == 0u || nls() < 2 || mover_index(p, n, &dy) >= 0 || dy.x < .01;
  var R = vec3f(0.); var cov = 0.;
  if (!probes && vu.near.x != 2u) { R = near_estimate(p, pn, n, &cov); }
  // where few probes face the surface the near estimate's merged terms are partly missing: blend toward irr_at
  // (one call site for both irradiances: compilers inline every call)
  for (var k = 0; k < 2; k++) {
    if (select(cov < 1., spec, k == 1)) {
      let E = irr_at(pn, n, k == 0);
      if (k == 0) { R = mix(E, R, cov); } else { g_spec_e = E; }
    }
  }
  if (!probes && vu.near.x == 2u) { R *= sdf_ao(pn, n); }
  return max(R, vec3f(0.));
}
// the near field's estimate at the pixel, and the coverage of its merged terms' probes
fn near_estimate(p: vec3f, pn: vec3f, n: vec3f, cover: ptr<function, f32>) -> vec3f {
  var U = vec3f(0.); var cov = 1.;   // open merged irradiance, and its probes' coverage (near_open)
  // across a ring band both stacks' near levels, crossfaded
  let nl = near_levels(pn, i32(vu.near.z));
  let live = near_live(pn, nl);
  if ((VSKIP & 2048u) == 0u) {
    var u = vec4f(0.);
    for (var s = 0; s < 2; s++) {
      if (s == 1 && nl.w <= 0.) { continue; }
      u += select(1. - nl.w, nl.w, s == 1) * near_open(select(nl.a, nl.b, s == 1), pn, n);
    }
    U = u.rgb; cov = u.w;
  }
  // traced by near_main after this pass at this frame's pose, read next frame
  if (vu.near_dist.y > .5) { hist[2u * npx() + g_di] = vec4f(pn, pack_n(n)); }
  // the contact term: the pixel's own rays at this frame's pose (near_main, before this pass), or the quads' around it;
  // no matching quad (disocclusion, first frame): none until the pixel is traced
  var E = vec3f(0.);
  if (near_own_rays(live) > 0) { E = hdr[g_di].rgb; }
  else { let e = near_from_quads(p, pn, n); if (e.w > 0.) { E = e.rgb; } }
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
  *cover = cov;
  return U + E;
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
  let g = textureLoad(gb_pos, px, 0); let gn = textureLoad(gb_nrm, px, 0);
  if (gn.w <= 0.) { return h; }
  h.p = g.xyz; h.n = gn.xyz; h.id = g.w; h.ok = true; g_bias = px_bias(h.p, h.n);
  let ga = textureLoad(gb_alb, px, 0); g_has_alb = ga.w > .5; g_alb = ga.rgb;
  return h;
}

// Outgoing radiance; the specular part is also returned through spec_out for the debug view.
// VSKIP 16384 (direct light only): emission plus the direct term, nothing from the probes, the near field or
// reflection rays, as the reference at --ref-depth 1 sees it. frame.gi = 0 (setting `gi`) shades the same way at
// runtime; near_indirect still runs then, so the near-field history stays current for turning GI back on.
const DIRECT_ONLY: bool = (VSKIP & 16384u) != 0u;
// VSKIP 32768: the direct pass ignores the tiles' proofs (every light marched in full)
const NO_TILES: bool = (VSKIP & 32768u) != 0u;
// A primary hit is on the exact surface (the mesh's position and interpolated normal): direct light and its highlights
// are evaluated there. Its shadow rays start px_lift() above it, since the distance field they march may place the
// surface up to half a voxel (frame.bias) off; the probe and near-field lookups use the offset point pn. Where the
// pixel's point lies in a face's slab (a triangle's back, or a thin solid's face; sdf_clip.wgsl shell_lift), its offset
// point lies beyond the slab as well (g_bias).
fn px_lift() -> f32 { return g_bias + SH_LIFT; }
// Direct light at the pixel's surface point, recording its shadow factors (g_vis) for direct_spec. The lights proved
// clear for the pixel's whole tile (tile_light_main) take shadow factor 1 instead of a march, those proved blocked 0;
// the others' marches skip the stretch the tile's proof covered, and read the static field only where the tile's cones
// toward the light are proved clear of moving objects.
// Weak lights: a light whose unshadowed irradiance at the pixel is at most DL_WEAK / N of all N lights' reaching it
// takes its shadow factor interpolated from the probes (lookup.wgsl probe_factors, as probe-ray hits take theirs)
// instead of a march: together such lights make at most DL_WEAK of the pixel's direct light, so the probes' coarser
// shadow can move it by no more than that. The irradiances here are estimates for the choice only: sphere lights' and
// the sun's exact, a rectangle's that of a point at its centre with its area (its cosine at the receiver widened by
// its angular radius, so one straddling the horizon is not underrated). DL_WEAK is the shadow quality setting's.
fn light_weak(p: vec3f, n: vec3f) -> u32 {
  let DL_WEAK = vu.dl.x;
  let Y = vec3f(.2126, .7152, .0722);
  var e: array<f32, S_SLOTS>; var tot = 0.; var nr = 0.;
  if (dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.) { e[8] = dot(frame.sun_col.xyz, Y) * max(dot(n, normalize(frame.sun_dir.xyz)), 0.); }
  let nl = min(frame.num_lights, MAX_LIGHTS);
  for (var i = 0u; i < nl; i++) {
    let lv = frame.light_pos_r[i].xyz - p; let D = length(lv);
    e[i] = dot(frame.light_col[i].xyz, Y) * sphere_illum(dot(n, lv / D), min(frame.light_pos_r[i].w / max(D, 1e-3), .999));
  }
  for (var i = 0u; i < n_rects(); i++) {
    let c = frame.rects[4u * i].xyz; let e1 = frame.rects[4u * i + 1u].xyz; let e2 = frame.rects[4u * i + 2u].xyz;
    let a = cross(e1, e2); let la = length(a); let lv = c + .5 * (e1 + e2) - p; let D = max(length(lv), 1e-3);
    let cl = -dot(lv, a) / (la * D); let cn = min(dot(n, lv) / D + sqrt(la / PI) / D, 1.);
    e[9u + i] = dot(frame.rects[4u * i + 3u].xyz, Y) * min(la * max(cl, 0.) * max(cn, 0.) / (D * D), PI);
  }
  for (var i = 0u; i < S_SLOTS; i++) { tot += e[i]; nr += select(0., 1., e[i] > 0.); }
  var m = 0u;
  for (var i = 0u; i < S_SLOTS; i++) { if (e[i] > 0. && e[i] <= DL_WEAK * tot / nr) { m |= 1u << i; } }
  return m;
}
fn direct_px(p: vec3f, n: vec3f) -> vec3f {
  if (PRIMARY == 2u) {
    let px = vec2u(g_di % u32(frame.res.x), g_di / u32(frame.res.x)); let k = tile_at(px);
    let m = select(hist[k + TILE_MASK], vec4f(0.), NO_TILES); let mb = u32(m.z); g_vis_use = u32(m.x) | mb; g_vis_stat = u32(m.y);
    var vin = Words();
    for (var w = 0u; w < S_WORDS; w++) { set_word(&vin, w, 0xffffffffu); }
    for (var i = 0u; i < S_SLOTS; i++) {
      if ((mb & (1u << i)) != 0u) { set_word(&vin, i / 4u, word(vin, i / 4u) & ~(0xffu << (8u * (i % 4u)))); }
    }
    // the weak lights left take the probes' factors (light_weak)
    let wk = light_weak(p, n) & ~g_vis_use;
    if (VIS_CACHE && wk != 0u && !on_rigid_mover(field_at(p))) {
      let f = probe_factors(p + n * px_lift(), n);
      if (g_pf_ok) {
        for (var i = 0u; i < S_SLOTS; i++) {
          if ((wk & (1u << i)) != 0u) { let b = 0xffu << (8u * (i % 4u)); set_word(&vin, i / 4u, (word(vin, i / 4u) & ~b) | (word(f, i / 4u) & b)); }
        }
        g_vis_use |= wk;
      }
    }
    for (var w = 0u; w < S_WORDS; w++) { if (NO_TILES) { break; } g_sh_skip[w] = hist[k + TILE_SKIP + w]; g_sh_skip[S_WORDS + w] = hist[k + TILE_SKIP + SLOT_WORDS + w]; }
    g_vis_in = vin;
  }
  g_vis_rec = true; let E = direct_light(p, n, px_lift()); g_vis_rec = false; g_vis_use = 0u; g_vis_stat = 0u; g_sh_skip = array<vec4f, 2u * S_WORDS>();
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
  let pn = p + n * g_bias;   // primary hits are on the exact surface; the GI/shadow field may be offset by ~½ voxel
  let gi = !DIRECT_ONLY && frame.gi != 0u;
  // the reflection lobe first: near_indirect reads the irradiance its wide part takes
  let V = -rd; let spec = !lambert(mat); var Ls = vec4f(0.);
  if (gi && spec) {
    if (REFL_HALF) { Ls = spec_half(pn, n, reflect(rd, n), mat.rough); } else { Ls = spec_radiance(pn, n, reflect(rd, n), mat.rough); }
  }
  var E = vec3f(0.);
  if (!DIRECT_ONLY) { E = near_indirect(p, pn, n, Ls.a > 0.); }
  if (!gi) { E = vec3f(0.); }
  if (DL_PASS) { E += g_dl_e; } else { E += direct_px(p, n); }
  *spec_out = vec3f(0.);
  if (!spec) { return mat.em + mat.alb / PI * E; }   // plain Lambert
  let NoV = max(dot(n, V), 1e-3);
  let F0 = mix(vec3f(.04), mat.alb, mat.metal);
  let ab = env_brdf(mat.rough, NoV); let spec_w = spec_albedo(F0, ab);
  let kd = mat.alb * (1. - mat.metal) * (1. - (.04 * ab.x + ab.y));               // energy left for the diffuse lobe
  let Li = spec_mix(Ls, g_spec_e);
  var Sd: vec3f;
  if (DL_PASS) { Sd = g_dl_s; } else { Sd = direct_spec(p, n, V, F0, mat.rough); }
  *spec_out = spec_w * Li + spec_ms_gain(F0, ab) * Sd;
  return mat.em + kd / PI * E + *spec_out;
}
// Reflections at quarter rate (REFL_HALF): spec_main evaluates the lobe (spec_radiance) at one pixel of every 2x2 quad,
// its top-left, on the G-buffer before the view pass of the same frame (view scratch, spec_at: radiance and roughness,
// then the offset point and normal). A pixel takes the bilinear mean of the quads around it that lie on its surface
// (as near_from_quads: offset from its tangent plane and distance within its pixel footprint, normals within about 25
// degrees) with its roughness within REFL_HALF_DR; where none does, the lobe's merged light from its own point, untraced.
const REFL_HALF_DR: f32 = .05;
fn spec_at(q: u32) -> u32 {
  let nq = quads(); let nt = (vec2u(frame.res) + 7u) / 8u;
  return 3u * npx() + 2u * nq.x * nq.y + TILE_N * nt.x * nt.y + 2u * q;
}
fn spec_half(pn: vec3f, n: vec3f, R: vec3f, rough: f32) -> vec4f {
  let w = u32(frame.res.x); let s = vec2f(f32(g_di % w), f32(g_di / w)) * .5;
  let q0 = vec2i(floor(s)); let f = s - vec2f(q0); let nq = vec2i(quads());
  let fp = 2. * length(pn - frame.eye.xyz) * frame.tan_h / frame.res.y;
  var acc = vec3f(0.); var ws = 0.;
  for (var j = 0; j < 4; j++) {
    let o = vec2i(j & 1, j >> 1); let q = q0 + o;
    let wb = mix(1. - f.x, f.x, f32(o.x)) * mix(1. - f.y, f.y, f32(o.y));
    if (wb <= 0. || any(q >= nq)) { continue; }
    let k = spec_at(u32(q.y * nq.x + q.x)); let s1 = hist[k + 1u];
    if (s1.x > 1e29) { continue; }
    let dp = s1.xyz - pn;
    if (abs(dot(dp, n)) > 1.5 * fp + .01 || length(dp) > 6. * fp + .03 || dot(unpack_n(s1.w), n) < .9) { continue; }
    let s0 = hist[k];
    if (abs(s0.w - rough) > REFL_HALF_DR) { continue; }
    acc += wb * s0.rgb; ws += wb;
  }
  if (ws > 0.) { return vec4f(acc / ws, 0.); }
  return spec_radiance(pn, n, R, rough);
}
@compute @workgroup_size(8, 8)
fn spec_main(@builtin(global_invocation_id) gid: vec3u) {
  let nq = quads(); if (gid.x >= nq.x || gid.y >= nq.y) { return; }
  let k = spec_at(gid.y * nq.x + gid.x);
  hist[k + 1u] = vec4f(1e30);
  if (DIRECT_ONLY || frame.gi == 0u) { return; }
  let res = frame.res; let px = vec2i(gid.xy) * 2;
  g_mark = select(0u, 1u, frame.lod2.w > 0.);   // the probes the lobe reads, marked for the LOD as main marks them
  let rd = cam_dir(vec2f(px) + .5 + vu.jit.xy, res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz);
  g_di = u32(px.y) * u32(res.x) + u32(px.x); g_px = vec2f(f32(px.x) + .5, res.y - f32(px.y) - .5);
  let hit = primary_hit(frame.eye.xyz, rd, px);
  if (!hit.ok) { return; }
  let mat = surf_mat(hit.p, hit.id);
  if (lambert(mat)) { return; }
  let pn = hit.p + hit.n * frame.bias;
  let L = spec_radiance(pn, hit.n, reflect(rd, hit.n), mat.rough); var E = vec3f(0.);
  if (L.a > 0.) { E = irr_at(pn, hit.n, false); }
  hist[k] = vec4f(spec_mix(L, E), mat.rough);
  hist[k + 1u] = vec4f(pn, pack_n(hit.n));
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
    case 8u: { var occ: f32; _ = near_trace(pb, n, 16, .5, .5, &occ); c = -log(max(1. - vec3f(occ), vec3f(1e-4))) / frame.expo; }
    default: { c = shade(p, rd, n, m.y, &sp); }
  }
  if (SH_COUNT) { c = g_sh_stat.xyz; c.z += 1e4 * g_sh_stat.w; textureStore(out_tex, pix, vec4f(g_sh_stat)); }
  else { textureStore(out_tex, pix, vec4f(tonemap(c), 1.)); }
  hdr[di] = vec4f(c, t);   // w = view depth (overlay depth test)
  hist[(1u - vu.misc.w) * u32(res.x * res.y) + di] = g_hist;
}

// The picture until the page's shaders have compiled (web; viewer.rs encode_start): the raster G-buffer's colours under
// an even light that is brighter on surfaces facing up, in units of the exposure. It reads no distance field, probe or
// light, so it compiles in a moment.
@compute @workgroup_size(8, 8)
fn start_main(@builtin(global_invocation_id) gid: vec3u) {
  let res = vec2u(frame.res); if (any(gid.xy >= res)) { return; }
  let px = vec2i(gid.xy); let gn = textureLoad(gb_nrm, px, 0);
  var c = sky(cam_dir(vec2f(gid.xy) + .5, frame.res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz));
  if (gn.w > 0.) {
    let g = textureLoad(gb_pos, px, 0); let ga = textureLoad(gb_alb, px, 0); let mat = material(g.xyz, g.w);
    c = mat.em + select(mat.alb, ga.rgb, ga.w > .5) * (.6 + .25 * gn.y + .1 * gn.x) / frame.expo;
  }
  textureStore(out_tex, px, vec4f(tonemap(c), 1.));
}

// The direct pass (DL_PASS): per pixel, direct_px and direct_spec as shade evaluates them (direct_spec's lights beyond
// the lobe's traced interval, which lobe_t_end gives without the cone), into the view scratch slots the view pass
// reads first and then overwrites: the irradiance in the history half it writes, the highlights in SURF.
// Shadow quality (setting shadowQuality, viewer.rs SHADOW_QUALITY): the pixels on a grid of stride s = vu.dl.y (every
// s-th column of every s-th row; s = 1: all) march their shadow factors (dl_main), keeping them in the view scratch
// after the tiles, and dl_fill_main gives each other pixel every light's factor from the four marched corners of its
// grid cell: bilinear weights, over the corners on its surface (within s pixel footprints of its plane, and at least
// two; normals within 25 degrees). A pixel with no corner on its surface (a sliver narrower than the grid) takes the
// corner nearest its plane, and with no marched corner at all (each one the sky) its lights unshadowed. The corners
// keep each light's factor times their cone's share above their plane (lookup.wgsl plane_share: for a marched light
// its share of the cone before the plane's quotient), and the pixel divides the weighted mean by its own plane's
// share, as its own march would (on a curved surface each pixel's plane differs; on a flat one the factor passes
// through). Only the corners that evaluated a light count for it: one below a corner's horizon or too faint there is
// unknown to that corner, and a light no corner knows (faint or below the horizon at all four) takes its factor from
// the probes where it reaches the pixel (dl_unknown). Its highlights see these factors (g_vis).
// dl_fill_main's pipeline has no march (DL_FILL). The grid is the same every frame.
fn dl_stride() -> u32 { return u32(vu.dl.y); }
// a marched pixel's two entries, after the quarter-rate reflections' (spec_at): its factors times their plane shares
// (S_WORDS words) and in word 7 the lights it evaluated (S_WORDS <= 6); grid columns ceil(res.x / 2) at most
// (viewer.rs nfac)
fn dl_fac_at(px: vec2u) -> u32 {
  let nq = quads(); let nt = (vec2u(frame.res) + 7u) / 8u; let s = dl_stride(); let r = px / s;
  return 3u * npx() + 4u * nq.x * nq.y + TILE_N * nt.x * nt.y + 2u * (r.y * ((u32(frame.res.x) + s - 1u) / s) + r.x);
}
// the factors of p's cell's marched corners, into g_vis_in; returns the lights no corner knows
fn dl_fill(px: vec2u, p: vec3f, n: vec3f) -> u32 {
  let s = dl_stride(); let c0 = (px / s) * s; let fr = vec2f(px - c0) / f32(s);
  let fp = 2. * frame.tan_h / frame.res.y * dot(p - frame.eye.xyz, frame.fw.xyz);   // a pixel's footprint at p
  // per light: the weighted sum and weight of the corners that know it; any corner on p's surface
  var acc = array<vec4f, S_WORDS>(); var cw = array<vec4f, S_WORDS>(); var ws = 0.;
  var near = Words(); var near_m = 0u; var dn = 1e30;   // the corner nearest p's plane
  for (var j = 0u; j < 4u; j++) {
    let o = vec2u(j & 1u, j >> 1u); let q = c0 + o * s;
    if (any(vec2f(q) >= frame.res)) { continue; }
    let gn = textureLoad(gb_nrm, vec2i(q), 0);
    if (gn.w <= 0.) { continue; }
    let k = dl_fac_at(q);
    var f: Words;
    for (var v = 0u; v < S_VEC; v++) { f[v] = bitcast<vec4u>(hist[k + v]); }
    let m = bitcast<u32>(hist[k + 1u].w);
    let d = abs(dot(n, textureLoad(gb_pos, vec2i(q), 0).xyz - p));
    if (d < dn) { dn = d; near = f; near_m = m; }
    if (dot(gn.xyz, n) < .9 || d > max(f32(s), 2.) * fp) { continue; }
    let b = select(1. - fr, fr, o == vec2u(1u)); let wq = max(b.x * b.y, 1e-4);
    for (var w = 0u; w < S_WORDS; w++) {
      let mb = vec4f((vec4u(m >> (4u * w)) >> vec4u(0u, 1u, 2u, 3u)) & vec4u(1u));
      acc[w] += wq * mb * unpack4x8unorm(word(f, w)); cw[w] += wq * mb;
    }
    ws += wq;
  }
  var vin = Words(); var known = 0u;
  for (var w = 0u; w < S_WORDS; w++) {
    var mk = vec4u(cw[w] > vec4f(0.));
    var x = select(vec4f(1.), acc[w] / max(cw[w], vec4f(1e-6)), cw[w] > vec4f(0.));
    if (ws == 0.) {
      let mb = (vec4u(near_m >> (4u * w)) >> vec4u(0u, 1u, 2u, 3u)) & vec4u(1u);
      x = select(vec4f(1.), unpack4x8unorm(word(near, w)), mb != vec4u(0u)); mk = mb;
    }
    known |= (mk.x | (mk.y << 1u) | (mk.z << 2u) | (mk.w << 3u)) << (4u * w);
    set_word(&vin, w, pack4x8unorm(x));
  }
  g_vis_in = vin;
  return ~known;
}
// The probes' factors (as weak lights take them) into g_vis_in for the lights `m` that reach p though no corner of its
// cell knows them (the corners lie on surfaces facing away from them: a sliver beside an edge, the last rows of the
// screen). False where there is none, or no probe factor to use.
fn dl_unknown(p: vec3f, n: vec3f, m: u32) -> bool {
  if (!VIS_CACHE || m == 0u || on_rigid_mover(field_at(p))) { return false; }
  let f = probe_factors(p + n * px_lift(), n);
  if (!g_pf_ok) { return false; }
  var vin = g_vis_in;
  for (var i = 0u; i < S_SLOTS; i++) {
    if ((m & (1u << i)) != 0u) {
      let b = 0xffu << (8u * (i % 4u)); set_word(&vin, i / 4u, (word(vin, i / 4u) & ~b) | (word(f, i / 4u) & b));
    }
  }
  g_vis_in = vin;
  return true;
}
fn dl_px(px: vec2u) {
  let res = frame.res;
  if (f32(px.x) >= res.x || f32(px.y) >= res.y) { return; }
  let rd = cam_dir(vec2f(px) + .5 + vu.jit.xy, res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz);
  let di = px.y * u32(res.x) + px.x; g_di = di;
  let hit = primary_hit(frame.eye.xyz, rd, vec2i(px));
  if (!hit.ok) { return; }
  let p = hit.p; let n = hit.n; let mat = surf_mat(p, hit.id);
  var E: vec3f;
  if (DL_FILL) {
    // evaluated again at the few pixels a light no corner knows turns out to reach (g_vis_m), with the probes' factor
    var unk = dl_fill(px, p, n); g_vis_use = ALL_SLOTS; g_vis_rec = true;
    for (var t = 0u; t < 2u; t++) {
      E = direct_light(p, n, px_lift());
      if (!dl_unknown(p, n, g_vis_m & unk)) { break; }
      unk = 0u;
    }
    g_vis_rec = false; g_vis_use = 0u;
  }
  else { E = direct_px(p, n); }
  if (!DL_FILL && dl_stride() > 1u) {
    var f = Words();
    for (var w = 0u; w < S_WORDS; w++) {
      var c = vec4f(0.);
      for (var i = 0u; i < 4u; i++) { if (4u * w + i < S_SLOTS) { c[i] = g_vis_b[4u * w + i]; } }
      set_word(&f, w, pack4x8unorm(c));
    }
    let k = dl_fac_at(px);
    var hi = vec4u(0u); if (S_VEC == 2u) { hi = f[S_VEC - 1u]; }
    hi.w = g_vis_m;
    hist[k] = bitcast<vec4f>(f[0]); hist[k + 1u] = bitcast<vec4f>(hi);
  }
  var Sd = vec3f(0.);
  if (!lambert(mat)) {
    let gi = !DIRECT_ONLY && frame.gi != 0u;
    g_lobe_t = select(0., lobe_t_end(p + n * g_bias, mat.rough), gi);
    Sd = direct_spec(p, n, -rd, mix(vec3f(.04), mat.alb, mat.metal), mat.rough);
  }
  hist[(1u - vu.misc.w) * npx() + di] = vec4f(E, 0.);
  hist[2u * npx() + di] = vec4f(Sd, 0.);
}
// the marched pixels (dispatched over the grid) and the others (over every pixel; the grid's return)
@compute @workgroup_size(8, 8)
fn dl_main(@builtin(global_invocation_id) gid: vec3u) { dl_px(gid.xy * dl_stride()); }
@compute @workgroup_size(8, 8)
fn dl_fill_main(@builtin(global_invocation_id) gid: vec3u) {
  let s = dl_stride();
  if (all(gid.xy % s == vec2u(0u))) { return; }
  dl_px(gid.xy);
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
fn tile_k(t: vec2u) -> u32 { let nq = quads(); return 3u * npx() + 2u * nq.x * nq.y + TILE_N * (t.y * tiles().x + t.x); }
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
    let gn = textureLoad(gb_nrm, vec2i(q), 0);
    if (gn.w > 0.) {
      let gp = textureLoad(gb_pos, vec2i(q), 0).xyz;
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
  // thread = tile * (lights in use) + light: sphere lights 0..nl-1, the sun (8), rectangles (9..)
  let nl = min(frame.num_lights, MAX_LIGHTS); let ns = select(0u, 1u, dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.);
  let na = nl + ns + n_rects(); if (na == 0u) { return; }
  let nt = tiles(); let tile = gid.x / na; if (tile >= nt.x * nt.y) { return; }
  let a = gid.x % na;
  let b = select(select(9u + a - nl - ns, 8u, a == nl && ns == 1u), a, a < nl);
  let k = tile_k(vec2u(tile % nt.x, tile / nt.x));
  let C = hist[k]; if (C.w < 0.) { return; }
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

// The near trace, in a pipeline of its own (near_trace shades its hits: the bulk of what the near field compiles), with
// two dispatches. After the view pass, the quarter-rate trace (vu.near_dist.y): the top-left pixel of each 2x2 quad, its
// rays a fixed pattern of that pixel, traced with full SIMD occupancy; the view pass of the next frame reads the quads
// around each pixel (near_from_quads) and accumulates them in the per-pixel history. Before it, where any pixel may trace
// its own rays (near_own_rays), one thread per pixel (vu.near_dist.z): the contact term goes to hdr, which the view pass
// reads before it writes the pixel. Pixels on moving objects take the probes there (near_indirect): no rays.
@compute @workgroup_size(8, 8)
fn near_main(@builtin(global_invocation_id) gid: vec3u) {
  let own = vu.near_dist.z > .5; let res = vec2u(frame.res);
  let nq = select(quads(), res, own);
  if (gid.x >= nq.x || gid.y >= nq.y) { return; }
  let px = select(min(gid.xy * 2u, res - 1u), gid.xy, own); let di = px.y * res.x + px.x;
  let k = 3u * npx() + 2u * (gid.y * nq.x + gid.x);
  g_px = vec2f(f32(px.x) + .5, frame.res.y - f32(px.y) - .5);
  var pn: vec3f; var n: vec3f; var nr = clamp(i32(vu.near.y), 1, 16);
  if (own) {
    let rd = cam_dir(vec2f(px) + .5 + vu.jit.xy, frame.res, frame.tan_h, frame.rt.xyz, frame.up.xyz, frame.fw.xyz);
    let hit = primary_hit(frame.eye.xyz, rd, vec2i(px));
    if (!hit.ok || nls() < 2) { return; }
    n = hit.n; pn = hit.p + n * g_bias;
    nr = near_own_rays(near_live(pn, near_levels(pn, i32(vu.near.z))));
    if (nr == 0 || scene_dynamic(hit.p).x < .01) { return; }
  } else {
    let s = hist[2u * npx() + di];
    hist[k + 1u] = s;
    if (s.x > 1e29) { return; }
    pn = s.xyz; n = unpack_n(s.w);
  }
  // the pixel's marks for the LOD as main's, one pixel of each 2x2 block a frame; every quad's
  g_mark = select(0u, 1u, frame.lod2.w > 0. && (!own || ((px.x & 1u) | ((px.y & 1u) << 1u)) == (u32(frame.lod2.w) & 3u)));
  var occ: f32;
  let E = near_trace(pn, n, nr, ign(g_px), ign(g_px.yx + vec2f(17., 59.)), &occ);
  if (own) { hdr[di] = vec4f(E, 0.); } else { hist[k] = vec4f(E, occ); }
}
