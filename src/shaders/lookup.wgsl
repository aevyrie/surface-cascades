// Solver lookups, including camera-relative LOD (lod_level).
// Texel at e: direction (xyz) and relative solid angle (w). The map is area-uniform on the octahedron, whose faces
// are all at distance 1/√3 from the origin, so a texel's solid angle is ∝ 1/|p|³ at its octahedron point p (taken
// after the fold: the unfolded (e, 1 - |e.x| - |e.y|) has a different length on the lower half).
fn oct_texel(e: vec2f) -> vec4f { let p = oct_pt(e); let l = length(p); return vec4f(p / l, 1. / (l * l * l)); }
fn oct_enc(v0: vec3f) -> vec2f {
  let v = v0 / (abs(v0.x) + abs(v0.y) + abs(v0.z));
  if (v.z >= 0.) { return v.xy; }
  return (1. - abs(v.yx)) * select(vec2f(-1.), vec2f(1.), v.xy >= vec2f(0.));
}
// Global probe index of grid cell c in level lv, or -1.
fn cell_probe(lv: i32, c: vec3i) -> i32 {
  let B = lvl.b[lv];
  if (any(c < vec3i(0)) || any(c >= B.xyz)) { return -1; }
  let k = g_index(B.w + c.x + B.x * (c.y + B.y * c.z));
  if (g_mark != 0u && k >= 0) { g_need[4 * k + i32(g_mark) - 1] = u32(frame.lod2.w); }
  if (k >= 0) { watch_read(k); }
  return k;
}
fn probe_data(g: i32, i: i32) -> vec4f { return g_irr[g * 5 + i]; }
// Irradiance about normal n from a probe's band 0 (ΣL dω) and band 1 (ΣL d dω): ∫L (1 + n·d)/4 dω. The kernel
// (1 + n·d)/4 is the sharpest of a + b n·d that is never negative (b <= a) and integrates to π like max(n·d, 0), so the
// result never exceeds π × the brightest radiance the probe saw: a bounce through it cannot gain energy. (The
// clamped-cosine L1 kernel 1/4 + n·d/2 reaches 1.125 π, and 1.2 π on the 4×4 cascade-0 maps, which with albedo .9
// is a loop gain above 1.)
fn sh_eval(b0: vec3f, bx: vec3f, by: vec3f, bz: vec3f, n: vec3f) -> vec3f { return .25 * (b0 + bx * n.x + by * n.y + bz * n.z); }
fn sh_irr(g: i32, n: vec3f) -> vec3f { return sh_eval(probe_data(g, 1).rgb, probe_data(g, 2).rgb, probe_data(g, 3).rgb, probe_data(g, 4).rgb, n); }
// Fallback where level lv0 has no usable probe nearby: L1-SH irradiance from the finest level >= lv0 covering p.
fn irr_fallback(p: vec3f, n: vec3f, lv0: i32) -> vec3f {
  var best = vec3f(0.);
  for (var lv = lv0; lv < lvl.num.x; lv++) {
    let s = lvl.c[lv].x;
    let g = (p - frame.grid_min.xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
    var acc = vec3f(0.); var ws = 0.;
    for (var j = 0; j < 8; j++) {
      let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
      let k = cell_probe(lv, b + o); if (k < 0) { continue; }
      let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
      let fr = smoothstep(-s, 0., dot(g_pn[k].xyz - p, n));   // prefer probes in front of the surface
      let w = tri * (.05 + fr);
      acc += w * sh_irr(k, n); ws += w;
    }
    if (ws > 0.) { best = acc / ws; }
    if (ws > .15) { return best; }
  }
  return best;
}
// Weight of corner j of p's cell at level lv for a surface with normal n: trilinear × normal-similarity², minus
// probes well behind the surface plane. k < 0: no probe there. Irradiance and light fractions both read through it.
struct ProbeW { k: i32, w: f32, tri: f32 }
fn probe_w(lv: i32, p: vec3f, n: vec3f, j: i32) -> ProbeW {
  let s0 = lvl.c[lv].x;
  let g = (p - frame.grid_min.xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
  let k = cell_probe(lv, b + o); if (k < 0) { return ProbeW(-1, 0., 0.); }
  let pp = g_pn[k].xyz; let pn = g_pn[lvl.num.y + k].xyz;
  let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
  let nd = max(dot(n, pn), 0.);
  return ProbeW(k, tri * nd * nd * smoothstep(-.75 * s0, -.25 * s0, dot(pp - p, n)), tri);
}
// Diffuse irradiance at p (normal n) from nearby probes of level lv (probe_w); optional visibility test; SH fallback
// where the weights vanish.
fn irr_lv(lv: i32, p: vec3f, n: vec3f, vis: bool) -> vec3f {
  var acc = vec3f(0.); var ws = 0.; var wr = 0.;
  for (var j = 0; j < 8; j++) {
    let q = probe_w(lv, p, n, j); let k = q.k; if (k < 0) { continue; }
    let pp = g_pn[k].xyz; let tri = q.tri;
    var w = q.w;
    if (vis && w > 0.) {
      let a = p + n * .02; let dv = pp - a; let L = length(dv);
      if (L > .02 && trace(a, dv / L, 0., L - .01) >= 0.) { w = 0.; }
    }
    wr += w; w += 1e-4 * tri;
    acc += w * probe_data(k, 0).rgb; ws += w;
  }
  var E = select(vec3f(0.), acc / ws, ws > 0.);
  if (wr < .1) { E = mix(irr_fallback(p, n, lv), E, wr / .1); }
  return E;
}
// Camera-relative LOD: level i is kept up to date within R·2^i of the camera; lookups read the
// finest level whose range covers p, blending to the next over the last `band` of the range. 0 when LOD is off.
fn lod_level(p: vec3f) -> f32 {
  if (frame.lod2.x == 0.) { return 0.; }
  let d = length(p - frame.lod.xyz); var Ri = frame.lod.w; let band = frame.lod2.y;
  for (var i = 0; i < MAXLV; i++) {
    if (i >= lvl.num.x - 1) { return f32(i); }
    if (d < Ri) { return f32(i) + smoothstep(Ri * (1. - band), Ri, d); }
    Ri *= 2.;
  }
  return f32(lvl.num.x - 1);
}
// Cascade-0 irradiance (or, with LOD, the finest active level at p, blended across range boundaries).
fn irr_at(p: vec3f, n: vec3f, vis: bool) -> vec3f {
  let lo = lod_level(p); let la = i32(lo); let fb = lo - f32(la);
  var E = irr_lv(la, p, n, vis);
  if (fb > .001) { E = mix(E, irr_lv(min(la + 1, lvl.num.x - 1), p, n, vis), fb); }
  return mover_irr(p, n, E);
}

// Debug helpers: usable cascade-0 probes around p, and the nearest probe's normal.
fn probe_count_at(p: vec3f, n: vec3f, vis: bool) -> i32 {
  let g = (p - frame.grid_min.xyz) / lvl.c[0].x - .5; let b = vec3i(floor(g)); var cnt = 0;
  for (var j = 0; j < 8; j++) {
    let k = cell_probe(0, b + vec3i(j & 1, (j >> 1) & 1, j >> 2)); if (k < 0) { continue; }
    let pp = g_pn[k].xyz; if (dot(n, g_pn[lvl.num.y + k].xyz) <= 0.) { continue; }
    if (vis) { let a = p + n * .02; let dv = pp - a; let L = length(dv); if (L > .02 && trace(a, dv / L, 0., L - .01) >= 0.) { continue; } }
    cnt++;
  }
  return cnt;
}
fn probe_normal_at(p: vec3f) -> vec3f {
  let g = (p - frame.grid_min.xyz) / lvl.c[0].x - .5; let b = vec3i(floor(g)); var best = 1e9; var r = vec3f(0.);
  for (var j = 0; j < 8; j++) {
    let k = cell_probe(0, b + vec3i(j & 1, (j >> 1) & 1, j >> 2)); if (k < 0) { continue; }
    let d = length(g_pn[k].xyz - p); if (d < best) { best = d; r = g_pn[lvl.num.y + k].xyz; }
  }
  return r;
}

// Soft shadow toward a light: cone march with the light's angular radius tan_a. x places the nearest occluder's edge
// off the ray in units of the cone's radius r = tan_a t, signed (x < 0: the ray itself is blocked), and the visible
// fraction is smoothstep(-1, 1, min x), the share of a disc that a straight edge at x leaves (within 2%), so the
// penumbra is centred on the geometric shadow edge. Lit side: x = d / r at the ray's closest approach (d, the distance
// there, is the lateral distance to the edge). Blocked side: across each solid run the ray crosses, x = -e / r, with e
// the lateral distance from the run's deepest point to the occluder's boundary in the plane across the ray
// (shadow_escape): the distance a sub-ray of the cone must move to get out of the occluder there. A point deeper than
// r inside solid blocks the whole cone (x <= -1), so the march returns 0 there. Running out of steps counts as
// occluded. Direct-light emitters are transparent.
// View-pass profiling switches (--vskip, viewer only; the viewer rewrites this line, solver passes keep 0):
// 1 sun shadow off, 2 light shadows off, 4 near hits without directLight, 8 near hits without irradiance,
// 16 no gloss, 32 legacy shadow loop, 64 near hits shaded inside the ray loop, 128 fixed near-trace noise,
// 512 no near-trace rays (all miss), 1024 no near-hit shading, 2048 no near-miss radiance, 4096 direct light at
// every near hit (default: one stochastic hit), 8192 eager scene_dynamic in trace(), 16384 direct light only (view.wgsl),
// 256 cost counter (view output = shadow steps, dynamic evals, id lookups + 1e4 x marches per pixel).
const VSKIP: u32 = 0u;
var<private> g_sh_stat: vec4f = vec4f(0.);
const SH_COUNT: bool = (VSKIP & 256u) != 0u;
// can a static surface be a direct light (Solver::new decides per scene; false: no static id lookups in soft_shadow)
const STATIC_LIGHTS: bool = true;
// Speed-ups over the simple loop (map() with steps capped at 0.5 m; VSKIP 32 selects it):
// - the static distance is read without its material id (shadow_static_d); the id is looked up only where it could
//   change the result (a static surface closer than both 1 cm and the current penumbra radius).
// - scene_dynamic is evaluated lazily: its last value minus the distance marched since is a lower bound
//   (1-Lipschitz); while that exceeds the static distance the minimum is the static distance.
// - in open space the step may go up to u = (SH_LIP d - tanA t)/(1 + tanA), the longest step whose skipped points
//   stay outside the penumbra cone, so it cannot lower res (clipmap: SH_LIP = .5 for its level seams).
fn soft_shadow(ro: vec3f, rd: vec3f, tmax: f32, tan_a_in: f32) -> f32 {
  var res = 1.; var t = .01; let tan_a = max(tan_a_in, .004);
  let legacy = (VSKIP & 32u) != 0u;
  var dyn = vec2f(-1e9); var t_e = 0.;
  var m_t = -1.; var m_d = 0.; var m_e = false;                                   // deepest point of the current solid run, escape taken
  if (SH_COUNT) { g_sh_stat.w += 1.; }
  for (var i = 0; i < 128; i++) {
    let q = ro + rd * t;
    if (SH_COUNT) { g_sh_stat.x += 1.; }
    var h: vec2f;
    if (legacy) { h = map(q); if (SH_COUNT) { g_sh_stat.y += 1.; g_sh_stat.z += 1.; } } else {
      let ds = shadow_static_d(q);
      if (dyn.x - (t - t_e) <= ds) { dyn = shadow_dyn(q); t_e = t; if (SH_COUNT) { g_sh_stat.y += 1.; } }
      if (dyn.x - (t - t_e) <= ds) { h = dyn; }                                   // dynamic is (or may be) nearest
      else if (STATIC_LIGHTS && ds < max(.01, res * tan_a * t)) { h = vec2f(ds, shadow_static_id(q)); if (SH_COUNT) { g_sh_stat.z += 1.; } }
      else { h = vec2f(ds, -1e9); }                                               // id irrelevant (never a light)
    }
    var d = h.x;
    let solid = h.y == -1e9 || !is_direct_light(h.y);
    if (solid && d < .001) {
      // inside a solid run: the whole cone is blocked once a point is deeper than its radius
      if (-d >= tan_a * t) { return 0.; }
      if (m_t < 0. || d < m_d) { m_t = t; m_d = d; m_e = false; }
      else if (!m_e) {
        // past the run's deepest point: its edge is known now, so a fully blocked cone ends here instead of at the exit
        let r = tan_a * m_t;
        res = min(res, -shadow_escape(ro + rd * m_t, rd, r, m_d) / r); m_e = true;
        if (res <= -1.) { return 0.; }
      }
      t += max(-d, clamp(.25 * tan_a * t, .01, SH_WALL));
    } else {
      if (m_t >= 0. && !m_e) {
        let r = tan_a * m_t;
        res = min(res, -shadow_escape(ro + rd * m_t, rd, r, m_d) / r);
        if (res <= -1.) { return 0.; }
      }
      m_t = -1.;
      if (solid) { res = min(res, d / (tan_a * t)); } else { d = max(d, .01); }
      if (legacy) { t += clamp(d, .002, .5); }
      else { t += max(clamp(d, .002, .5), (SH_LIP * d - tan_a * t) / (1. + tan_a)); }
    }
    if (t >= tmax) {
      if (m_t >= 0. && !m_e) { let r = tan_a * m_t; res = min(res, -shadow_escape(ro + rd * m_t, rd, r, m_d) / r); }
      return smoothstep(-1., 1., res);
    }
  }
  return 0.;
}
// Inside solid the march steps by the depth, at least a quarter of the cone's radius clamped to [.01, SH_WALL]. SH_WALL
// is half the thinnest wall scenes are built with (tools/scenes scene_lib.min_thickness, at least 6.25 cm), so a run
// through such a wall keeps a sample inside it. The edge is taken once the run is past its deepest point.
const SH_WALL: f32 = .03;
// Lateral distance (at most r) from m, inside solid at distance dm, to the occluder's boundary in the plane across
// the ray rd, from 4 directions 90 degrees apart. Each first samples the cone's rim (distance r): solid there counts
// as no exit within r. Otherwise one more sample at r/2 brackets the exit, which lies no farther than an open sample's
// position minus its distance. A straight edge at distance e, at angle a from the nearest direction, is met at
// e / cos a and e / sin a by that direction and its better neighbour, so e = 1 / sqrt(1/l1^2 + 1/l2^2) from the two
// (a neighbour without an exit adds 0). Distances only: the dynamic part is evaluated once at m and bounded below by
// 1-Lipschitz, ids are not read (an emitter in the cross-section counts as occluder).
fn shadow_lat_d(q: vec3f, l: f32, dyn_m: f32) -> f32 {
  var d = shadow_static_d(q);
  if (dyn_m - l <= d) { d = min(d, shadow_dyn(q).x); }
  if (SH_COUNT) { g_sh_stat.y += 1.; }
  return d;
}
fn shadow_escape(m: vec3f, rd: vec3f, r: f32, dm: f32) -> f32 {
  let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(rd.y) > .9);
  let e1 = normalize(cross(rd, up)); let e2 = cross(rd, e1);
  let dyn_m = shadow_dyn(m).x;
  var w = vec4f(0.);                                                              // 1 / exit distance per direction
  for (var j = 0; j < 4; j++) {
    let u = select(e1, e2, (j & 1) == 1) * select(1., -1., j >= 2);
    let dr = shadow_lat_d(m + u * r, r, dyn_m);
    if (dr < .001) { continue; }
    let dh = shadow_lat_d(m + u * (.5 * r), .5 * r, dyn_m);
    let l = select(r - dr, .5 * r - dh, dh >= .001);
    w[j] = 1. / max(l, 1e-4);
  }
  // the best direction and its better neighbour (j and j + 1, j + 3 mod 4 are 90 degrees apart)
  var best = 0.;
  for (var j = 0; j < 4; j++) {
    best = max(best, w[j] * w[j] + max(w[(j + 1) % 4] * w[(j + 1) % 4], w[(j + 3) % 4] * w[(j + 3) % 4]));
  }
  return min(r, inverseSqrt(max(best, 1e-12)));
}
// Illuminance factor of a sphere light (radiance 1) with horizon clipping (Frostbite, Lagarde & de Rousiers 2014).
fn sphere_illum(cos_t: f32, sin_a: f32) -> f32 {
  let s2 = sin_a * sin_a;
  if (cos_t * cos_t > s2) { return PI * s2 * max(cos_t, 0.); }
  let sin_t = sqrt(max(1. - cos_t * cos_t, 1e-6));
  let x = sqrt(max(1. / s2 - 1., 1e-6)); let y = clamp(-x * cos_t / sin_t, -1., 1.);
  let st = sin_t * sqrt(1. - y * y);
  return max((cos_t * acos(y) - x * st) * s2 + atan(st / x), 0.);
}
// Irradiance factor at p (normal n) of a one-sided rectangle (corner c, edges e1, e2, emitting toward e1 × e2) of
// radiance 1: Lambert's closed form for a polygon, π × its form factor, after clipping it to p's upper hemisphere.
fn rect_illum(p: vec3f, n: vec3f, c: vec3f, e1: vec3f, e2: vec3f) -> f32 {
  if (dot(p - c, cross(e1, e2)) <= 0.) { return 0.; }
  var q = array<vec3f, 4>(c - p, c + e1 - p, c + e1 + e2 - p, c + e2 - p);
  var v: array<vec3f, 8>; var m = 0;
  for (var i = 0; i < 4; i++) {
    let a = q[i]; let b = q[(i + 1) % 4]; let da = dot(n, a); let db = dot(n, b);
    if (da >= 0.) { v[m] = a; m++; }
    if ((da >= 0.) != (db >= 0.)) { v[m] = a + (b - a) * (da / (da - db)); m++; }
  }
  var s = 0.;
  for (var i = 0; i < m; i++) {
    let a = normalize(v[i]); let b = normalize(v[(i + 1) % m]);
    let g = cross(a, b); let lg = length(g);
    if (lg > 1e-7) { s += atan2(lg, dot(a, b)) * dot(n, g) / lg; }
  }
  return .5 * abs(s);
}
// Irradiance from the sun, sphere lights and rectangle lights, with SDF soft shadows (frame.direct = 0 turns it off for debugging).
// The view pass records the pixel's own shadow factors (lights 0..7, sun at 8) so direct_spec reuses them instead of
// tracing a second, hard shadow ray per light (g_vis_rec around the pixel's call; g_vis_ok once recorded).
var<private> g_vis: array<f32, 9>;
var<private> g_vis_rec: bool = false;
var<private> g_vis_ok: bool = false;
const LIGHT_CUT: f32 = .004;
// Light visibility cache (light_vis.wgsl): for level-0 probe k, g_need[4k + 3] has bit i set if light i (sphere
// lights 0-7, sun 8, rectangles 9-12) is blocked from every point within VIS_RHO cascade-0 spacings of the probe, and
// g_need[vis_at(k, 0)] holds the frame it was tested. A shadow march from such a point returns 0, so direct_light
// skips it. A bit counts only if tested no earlier than the light last moved; only static geometry proves a bit, so
// movers never leave one stale. VIS_CACHE is false where the static distance can change (Prelude::vis_cache).
// Probe-ray hits (g_hit_frac, shade_hit) take each light's visibility from the probe's own soft shadow toward it
// (light fractions, refreshed at least every VIS_PERIOD frames, light_vis.wgsl), interpolated like irradiance over
// the hit's level-0 cell: the light reaching a hit feeds indirect light, a probe-resolution quantity. A light that
// moved since the fractions were taken, or where the probes in front of the hit disagree or are too few, is marched.
const VIS_CACHE: bool = true;
const VIS_RHO: f32 = 1.;
// (blocked bits, frame tested) of the nearest level-0 probe within VIS_RHO spacings of ro ((0, 0): none)
fn vis_word(ro: vec3f) -> vec2u {
  if (!VIS_CACHE) { return vec2u(0u); }
  let s = lvl.c[0].x; let B = lvl.b[0];
  let b = vec3i(floor((ro - frame.grid_min.xyz) / s - .5));
  var best = VIS_RHO * VIS_RHO * s * s; var kb = -1;
  for (var j = 0; j < 8; j++) {
    let c = b + vec3i(j & 1, (j >> 1) & 1, j >> 2);
    if (any(c < vec3i(0)) || any(c >= B.xyz)) { continue; }
    let k = g_index(B.w + c.x + B.x * (c.y + B.y * c.z)); if (k < 0) { continue; }
    let d = g_pn[k].xyz - ro; let d2 = dot(d, d);
    if (d2 <= best) { best = d2; kb = k; }
  }
  if (kb < 0) { return vec2u(0u); }
  return vec2u(g_need[4 * kb + 3], g_need[vis_at(kb, 0)]);
}
const VIS_FRAC_AGREE: f32 = .1;
var<private> g_hit_frac: bool = false;
var<private> g_vf_k: array<i32, 8>;
var<private> g_vf_w: array<f32, 8>;
// gather the hit's level-0 cell probes and their irradiance weights (probe_w)
fn vis_frac_gather(p: vec3f, n: vec3f) {
  for (var j = 0; j < 8; j++) { let q = probe_w(0, p, n, j); g_vf_k[j] = q.k; g_vf_w[j] = q.w; }
}
// light i's interpolated fraction from probes whose fractions postdate its last move (frame `moved`); -1 where their
// weights fall below irr_lv's fallback threshold, or where they disagree by more than VIS_FRAC_AGREE: a shadow edge
// or a wall inside the cell, which interpolation would blur or leak through (the hit then marches)
fn vis_frac(i: u32, moved: f32) -> f32 {
  var v = 0.; var ws = 0.; var lo = 1.; var hi = 0.;
  for (var j = 0; j < 8; j++) {
    let k = g_vf_k[j]; if (k < 0 || g_vf_w[j] <= 0. || g_need[vis_at(k, 1)] < max(u32(moved), 1u)) { continue; }
    let x = unpack4x8unorm(g_need[vis_at(k, 2 + i32(i / 4u))])[i % 4u];
    v += g_vf_w[j] * x; ws += g_vf_w[j]; lo = min(lo, x); hi = max(hi, x);
  }
  return select(-1., v / ws, ws >= .1 && hi - lo <= VIS_FRAC_AGREE);
}
// light i is proved blocked at w's probe, tested no earlier than the light last moved (frame `moved`)
fn vis_blocked(w: vec2u, i: u32, moved: f32) -> bool { return (w.x & (1u << i)) != 0u && w.y >= u32(moved); }
fn direct_light(p: vec3f, n: vec3f) -> vec3f {
  if (frame.direct == 0u) { return vec3f(0.); }
  var E = vec3f(0.); let ro = p + n * .01;
  if (g_vis_rec) { g_vis = array<f32, 9>(); g_vis_ok = true; }
  let vw = vis_word(ro);
  let hf = VIS_CACHE && g_hit_frac;
  if (hf) { vis_frac_gather(ro, n); }
  if (dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0. && !vis_blocked(vw, 8u, frame.sun_dir.w)) {
    let l = normalize(frame.sun_dir.xyz); let c = dot(n, l);
    if (c > 0.) { var sh = select(-1., vis_frac(8u, frame.sun_dir.w), hf); if (sh < 0.) { sh = 1.; if ((VSKIP & 1u) == 0u) { sh = soft_shadow(ro, l, 30., .02); } } E += frame.sun_col.xyz * c * sh; if (g_vis_rec) { g_vis[8] = sh; } }
  }
  for (var i = 0u; i < min(frame.num_lights, MAX_LIGHTS); i++) {
    let lv = frame.light_pos_r[i].xyz - p; let D = length(lv); let R = frame.light_pos_r[i].w; let l = lv / D;
    let sin_a = min(R / max(D, 1e-3), .999);
    let f = sphere_illum(dot(n, l), sin_a);
    if (f <= 0.) { continue; }
    // negligible lights (far away; below LIGHT_CUT irradiance, faded in up to 2x) are dropped before their shadow ray
    let Ei = frame.light_col[i].xyz * f; let w = smoothstep(LIGHT_CUT, 2. * LIGHT_CUT, dot(Ei, vec3f(.2126, .7152, .0722)));
    if (w <= 0. || vis_blocked(vw, i, frame.light_col[i].w)) { continue; }
    var sh = select(-1., vis_frac(i, frame.light_col[i].w), hf);
    if (sh < 0.) { sh = 1.; if ((VSKIP & 2u) == 0u) { sh = soft_shadow(ro, l, max(D - R, .01), sin_a / sqrt(1. - sin_a * sin_a)); } }
    E += Ei * (w * sh);
    if (g_vis_rec) { g_vis[i] = sh; }
  }
  // rectangles: shadowed toward the centre, with the penumbra of a disc of the same area (radius re). The cone stops
  // where its rim is still re above the rectangle's plane: the surface the rectangle lies in would otherwise touch
  // the rim and read as an occluder.
  for (var i = 0u; i < min(frame.num_rects.x, MAX_RECTS); i++) {
    let c = frame.rects[4u * i].xyz; let e1 = frame.rects[4u * i + 1u].xyz; let e2 = frame.rects[4u * i + 2u].xyz;
    let f = rect_illum(p, n, c, e1, e2);
    if (f <= 0.) { continue; }
    let lv = c + .5 * (e1 + e2) - p; let D = length(lv); let l = lv / D;
    let a = cross(e1, e2); let la = length(a); let re = sqrt(la / PI);
    let clear = min(re / max(abs(dot(l, a)) / la, .1), .5 * D);
    if (vis_blocked(vw, 9u + i, frame.rects[4u * i + 3u].w)) { continue; }
    var sh = select(-1., vis_frac(9u + i, frame.rects[4u * i + 3u].w), hf);
    if (sh < 0.) { sh = 1.; if ((VSKIP & 2u) == 0u) { sh = soft_shadow(ro, l, D - clear, re / D); } }
    E += frame.rects[4u * i + 3u].xyz * (f * sh);
  }
  return E;
}

// Radiance from level lv around dir at p: bilinear in direction (inside the probe's r×r map, like the web
// version's clamped LINEAR fetch), normal-weighted trilinear over 8 probes.
// rgb = merged radiance [start_lv, inf), a = fraction of rays that hit inside [start_lv, end_lv].
fn rad_texel(base: i32, r: i32, c: vec2i) -> vec4f { return rad_unpack(g_rad[base + c.y * r + c.x]); }
fn rad_level(lv: i32, p: vec3f, n: vec3f, dir: vec3f) -> vec4f {
  let A = lvl.a[lv]; let r = A.x; let rf = f32(r);
  let uv = clamp((oct_enc(dir) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5)) - .5;
  let i0 = vec2i(floor(uv)); let fu = uv - floor(uv); let i1 = min(i0 + 1, vec2i(r - 1));
  let g = (p - frame.grid_min.xyz) / lvl.c[lv].x - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec4f(0.); var ws = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let gk = cell_probe(lv, b + o); if (gk < 0) { continue; }
    let base = A.y + (gk - A.z) * r * r;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, g_pn[lvl.num.y + gk].xyz), 0.);
    let w = tri * nd * nd + 1e-4 * tri;
    let s = mix(mix(rad_texel(base, r, i0), rad_texel(base, r, vec2i(i1.x, i0.y)), fu.x),
                mix(rad_texel(base, r, vec2i(i0.x, i1.y)), rad_texel(base, r, i1), fu.x), fu.y);
    acc += w * s; ws += w;
  }
  return select(vec4f(0.), acc / ws, ws > 0.);
}
// Prefiltered incoming radiance around dir: picks/blends the cascade whose texel width matches the lobe; nearer
// intervals come from finer (lower) cascades, composited front-to-back by their hit coverage.
fn rad_from(ls: i32, p: vec3f, n: vec3f, dir: vec3f, lf: f32) -> vec3f {
  let nl = lvl.num.x;
  let lc = clamp(lf, f32(ls), f32(nl - 1));
  let c0 = i32(floor(lc)); let c1 = min(c0 + 1, nl - 1); let fr = lc - f32(c0);
  var acc = vec3f(0.); var r0 = vec3f(0.); var r1 = vec3f(0.); var T = 1.;
  for (var lv = ls; lv <= c1; lv++) {
    let s = rad_level(lv, p, n, dir);
    if (lv == c0) { r0 = acc + T * s.rgb; }
    if (lv == c1) { r1 = acc + T * s.rgb; break; }
    acc += T * s.a * s.rgb; T *= 1. - s.a;
  }
  return mix(r0, r1, fr);
}
fn radiance_at(p: vec3f, n: vec3f, dir: vec3f, rough: f32) -> vec3f {
  let a = rough * rough; let lobe = max(2.5 * a, .01);   // full lobe width (rad)
  let lf = log2(.89 / lobe);                              // .89 rad ~ texel width at r=4 (cascade 0)
  // lobes wider than cascade 0's texel (lf <= -1) are irradiance only: skip the radiance walk (its weight is 0)
  if (lf <= -1.) { return irr_at(p, n, false) / PI; }
  let lo = lod_level(p); let la = i32(lo); let fb = lo - f32(la);
  var Lr = rad_from(la, p, n, dir, lf);
  if (fb > .001) { Lr = mix(Lr, rad_from(min(la + 1, lvl.num.x - 1), p, n, dir, lf), fb); }
  if (lf < 0.) { Lr = mix(Lr, irr_at(p, n, false) / PI, clamp(-lf, 0., 1.)); }
  return Lr;   // sun/sphere lights are not included (the viewer adds their specular analytically)
}

// ---- near trace support ---------------------------------------------------------------------------------------
// Level whose merged radiance [start_lv, inf) completes the viewer's per-pixel trace over [0, start_lv).
// Level lmin (normally 1); with LOD at least the finest level kept at p.
fn near_level(p: vec3f, lmin: i32) -> i32 { return clamp(max(i32(lod_level(p)), lmin), 1, max(lvl.num.x - 1, 1)); }
fn near_level_start(lv: i32) -> f32 { return lvl.c[lv].y; }
fn rad_bilin(base: i32, r: i32, uv0: vec2f) -> vec3f {
  let uv = uv0 - .5; let i0 = vec2i(floor(uv)); let fu = uv - floor(uv); let i1 = min(i0 + 1, vec2i(r - 1));
  return mix(mix(rad_texel(base, r, i0), rad_texel(base, r, vec2i(i1.x, i0.y)), fu.x),
             mix(rad_texel(base, r, vec2i(i0.x, i1.y)), rad_texel(base, r, i1), fu.x), fu.y).rgb;
}
// Sum_i w[i] * (level-lv merged radiance in direction dirs[i]) at p (normal n), i < nd <= 16; probe weights as rad_level.
fn rad_level_sum(lv: i32, p: vec3f, n: vec3f, dirs_in: array<vec3f, 16>, w_in: array<f32, 16>, nd: i32) -> vec3f {
  var dirs = dirs_in; var w = w_in;
  let A = lvl.a[lv]; let r = A.x; let rf = f32(r);
  var uv: array<vec2f, 16>;
  for (var i = 0; i < nd; i++) { uv[i] = clamp((oct_enc(dirs[i]) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5)); }
  let g = (p - frame.grid_min.xyz) / lvl.c[lv].x - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let gk = cell_probe(lv, b + o); if (gk < 0) { continue; }
    let base = A.y + (gk - A.z) * r * r;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd2 = max(dot(n, g_pn[lvl.num.y + gk].xyz), 0.);
    let wp = tri * nd2 * nd2 + 1e-4 * tri;
    var s = vec3f(0.);
    for (var i = 0; i < nd; i++) { if (w[i] > 0.) { s += w[i] * rad_bilin(base, r, uv[i]); } }
    acc += wp * s; ws += wp;
  }
  return select(vec3f(0.), acc / ws, ws > 0.);
}

// rad_level_sum for the view's near trace: the selected rays' uv (same clamp as above) and a ray bitmask by pointer,
// so no 16-entry arrays are copied.
fn rad_level_sum_uv(lv: i32, p: vec3f, n: vec3f, uv: ptr<function, array<vec2f, 16>>, sel: u32, nd: i32) -> vec3f {
  let A = lvl.a[lv]; let r = A.x;
  let g = (p - frame.grid_min.xyz) / lvl.c[lv].x - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let gk = cell_probe(lv, b + o); if (gk < 0) { continue; }
    let base = A.y + (gk - A.z) * r * r;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd2 = max(dot(n, g_pn[lvl.num.y + gk].xyz), 0.);
    let wp = tri * nd2 * nd2 + 1e-4 * tri;
    var s = vec3f(0.);
    for (var i = 0; i < nd; i++) { if ((sel & (1u << u32(i))) != 0u) { s += rad_bilin(base, r, (*uv)[i]); } }
    acc += wp * s; ws += wp;
  }
  return select(vec3f(0.), acc / ws, ws > 0.);
}
// Irradiance at p (normal n) from level lv's merged radiance alone, as if nothing were nearer than its start: the
// expectation of the near trace's merged term when every ray misses, with the same probe weights. Each probe gives
// its merged-only cosine irradiance about its own normal (alpha of slots 1..3), carried to n by the ratio of its L1-SH
// irradiance at n to that at its normal (exact where the normals agree, never negative).
fn near_open(lv: i32, p: vec3f, n: vec3f) -> vec3f {
  let g = (p - frame.grid_min.xyz) / lvl.c[lv].x - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let gk = cell_probe(lv, b + o); if (gk < 0) { continue; }
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let pn = g_pn[lvl.num.y + gk].xyz;
    let nd2 = max(dot(n, pn), 0.);
    let wp = tri * nd2 * nd2 + 1e-4 * tri;
    let s0 = probe_data(gk, 1); let sx = probe_data(gk, 2); let sy = probe_data(gk, 3); let sz = probe_data(gk, 4);
    let Sn = sh_eval(s0.rgb, sx.rgb, sy.rgb, sz.rgb, n); let Sp = sh_eval(s0.rgb, sx.rgb, sy.rgb, sz.rgb, pn);
    acc += wp * vec3f(s0.a, sx.a, sy.a) * (Sn + 1e-6) / (Sp + 1e-6); ws += wp;
  }
  return select(vec3f(0.), acc / ws, ws > 0.);
}

// MOVER_STUB: identity in every solver pass; the viewer swaps in shaders/mover_lookup.wgsl (movers.rs).
fn mover_irr(p: vec3f, n: vec3f, E: vec3f) -> vec3f { return E; }
fn mover_at(p: vec3f, n: vec3f) -> bool { return false; }
