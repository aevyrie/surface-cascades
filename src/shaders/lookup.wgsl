// Solver lookups, including camera-relative LOD (lod_level).
// Texel at e: direction (xyz) and relative solid angle (w). The map is area-uniform on the octahedron, whose faces
// are all at distance 1/√3 from the origin, so a texel's solid angle is ∝ 1/|p|³ at its octahedron point p (taken
// after the fold: the unfolded (e, 1 - |e.x| - |e.y|) has a different length on the lower half).
fn oct_texel(e: vec2f) -> vec4f { let p = oct_pt(e); let l = length(p); return vec4f(p / l, 1. / (l * l * l)); }
// Mean of max(n·ω, 0) over the texel centred at e of an r × r map (solid-angle weighted, sub-sampled to 16 per side
// of the map): a level-0 texel's cosine weight in its probe's irradiance.
fn texel_cos(e: vec2f, r: i32, n: vec3f) -> f32 {
  let m = max(1, 16 / r); var s = 0.; var w = 0.;
  for (var j = 0; j < m * m; j++) {
    let o = (vec2f(f32(j % m), f32(j / m)) + .5) / f32(m) - .5;
    let t = oct_texel(e + o * 2. / f32(r));
    s += t.w * max(dot(n, t.xyz), 0.); w += t.w;
  }
  return s / w;
}
fn oct_enc(v0: vec3f) -> vec2f {
  let v = v0 / (abs(v0.x) + abs(v0.y) + abs(v0.z));
  if (v.z >= 0.) { return v.xy; }
  return (1. - abs(v.yx)) * select(vec2f(-1.), vec2f(1.), v.xy >= vec2f(0.));
}
// ---- ring stacks (rings.rs): level entry e = stack · nls + level; stack j is the cascade scaled by 2^j inside box j.
// Points read the finest stack whose box holds them, crossfading to the next across the band inside each box face.
fn nls() -> i32 { return lvx.st.x; }
// a stack's top level entry
fn stack_top(e: i32) -> i32 { let b = e - e % nls(); return min(b + nls() - 1, lvl.num.x - 1); }
// The next coarser level entry after lv: up its stack, then from a stack's top to the next stack's top (the level it
// merges into); -1 past the last stack's top. Every fallback walks this chain, so a point a level has no probe for
// reads the coarser ones, up to the last stack's top.
fn coarser(lv: i32) -> i32 {
  let t = stack_top(lv);
  if (lv < t) { return lv + 1; }
  if (t + 1 >= lvl.num.x) { return -1; }
  return stack_top(t + 1);
}
// (stack, weight of the next stack) at p, the crossfade across `cells` base cells inside the box, or (0) across the
// stack's whole band (rings.rs BAND)
fn ring_fade(p: vec3f, cells: f32) -> vec2f {
  let ns = lvx.st.y;
  for (var j = 0; j < ns; j++) {
    let lo = lvx.ring_lo[j]; let hi = lvx.ring_hi[j];
    let m3 = min(p - lo.xyz, hi.xyz - p); let m = min(m3.x, min(m3.y, m3.z));
    let w = select(lo.w, min(lo.w, cells * lvx.c[j * nls()].x), cells > 0.);
    if (m >= w || j == ns - 1) { return vec2f(f32(j), 0.); }
    if (m > 0.) { return vec2f(f32(j), smoothstep(0., 1., 1. - m / w)); }
  }
  return vec2f(f32(ns - 1), 0.);
}
// The crossfade of all lookups but the near trace's (near_levels): every point in it reads two stacks, so it is narrow
fn ring_pick(p: vec3f) -> vec2f { return ring_fade(p, 2.); }
// Global probe index of window cell c of level entry lv, or -1. Cells past the level's lattice over the scene bounds
// clamp to its edge, so surfaces just outside the probe bounds use the outermost probes; cells outside the window have
// none.
fn cell_k(lv: i32, c0: vec3i) -> i32 {
  let B = lvx.b[lv];
  let c = clamp(c0, lvx.lo[lv].xyz, lvx.hi[lv].xyz);
  if (any(c < vec3i(0)) || any(c >= B.xyz)) { return -1; }
  return g_index(cell_off(lv, c));
}
// a probe (-1: none), of cell c0 of level entry lv (cell_k), whose radiance the caller reads: marked for the LOD (g_mark)
fn mark_read(k: i32, lv: i32, c0: vec3i) {
  if (k < 0) { return; }
  if (g_mark == 0u) { return; }
  let at = 4 * k + i32(g_mark) - 1; let F = u32(frame.lod2.w); let was = g_need[at]; if (was == F) { return; }
  g_need[at] = F; if (was == 0u || was + HOLD <= F) { mark_block(lv, cell_block(lv, clamp(c0, lvx.lo[lv].xyz, lvx.hi[lv].xyz)), M_READ, F); }
}
fn cell_probe(lv: i32, c0: vec3i) -> i32 { let k = cell_k(lv, c0); mark_read(k, lv, c0); return k; }
// a probe's mark (probe_mark), and how far its light has moved from what the last update found to what it gave: the
// solver's own reads take the new light, the eye's what has come in
fn probe_state(g: i32) -> u32 { return g_irr[g * 5].w; }
fn mark_ease(g: i32) -> f32 { return select(1., ease_at(g_irr[g * 5 + 1].w), g_fade); }
fn probe_ease(g: i32) -> f32 { return share_ease(probe_state(g), mark_ease(g)); }
const SLICE: u32 = 64u;   // = schedule.rs SLICE
const SLICE_WORDS: u32 = 4u;   // = schedule.rs SLICE_WORDS: per slice, behind the probes' words in g_need, the frame it last updated, its luminance, that when it last counted as changed, and the share of its light it misses, in 1/255 (cascade.wgsl miss_now)
// slices per probe of an r x r map (= schedule.rs units_per_probe): at most SLICE texels each, at least r / 4
fn slices(r: u32) -> u32 { return max(max(r * r / SLICE, r / 4u), 1u); }
// The word of g_need with what slice u (of all levels') misses
fn miss_at(u: u32) -> u32 { return 4u * u32(lvl.num.y) + SLICE_WORDS * u + 3u; }
// What probe g misses: as much as the slice that misses most, for what reads all of its directions at once. MISS_DARK before its first update.
const MISS_DARK: u32 = 1u << 31u;
fn probe_miss(g: i32) -> u32 {
  if (g_need[4 * g + 3] == 1u) { return MISS_DARK; }
  let e = entry_of(g); let A = lvx.a[e]; let n = slices(u32(A.x)); let u = u32(lvx.c[e].w) + u32(g - A.z) * n;
  var m = 0u; for (var s = 0u; s < n; s++) { m = max(m, g_need[miss_at(u + s)]); }
  return m;
}
fn probe_cos(g: i32) -> vec3f { return pd_at(g_irr[g * 5], probe_ease(g)); }
// Irradiance about normal n from a probe's band 0 (ΣL dω) and band 1 (ΣL d dω): ∫L (1 + n·d)/4 dω. The kernel
// (1 + n·d)/4 is the sharpest of a + b n·d that is never negative (b <= a) and integrates to π like max(n·d, 0), so the
// result never exceeds π × the brightest radiance the probe saw: a bounce through it cannot gain energy. (The
// clamped-cosine L1 kernel 1/4 + n·d/2 reaches 1.125 π, and 1.2 π on the 4×4 cascade-0 maps, which with albedo .9
// is a loop gain above 1.)
fn sh_eval(b0: vec3f, bx: vec3f, by: vec3f, bz: vec3f, n: vec3f) -> vec3f { return .25 * (b0 + bx * n.x + by * n.y + bz * n.z); }
fn sh_irr(g: i32, n: vec3f) -> vec3f {
  let e = probe_ease(g); let o = g * 5;
  return sh_eval(pd_at(g_irr[o + 1], e), pd_at(g_irr[o + 2], e), pd_at(g_irr[o + 3], e), pd_at(g_irr[o + 4], e), n);
}
// Share of a probe at pp on the side of the surface at p (normal n), for the reads that must not cross a wall (the
// irradiance fallback, the specular lobe's radiance): 1 up to a quarter of the stack's base spacing s_b behind the
// surface plane, 0 from three quarters (probes sit 2 cm off their own surface, and on a curved surface or across a
// convex edge the probes of the same free space sit a little behind the local plane). The tolerance is s_b's at every
// level: walls are at least s0 thick (scene_lib.min_thickness), so in stack 0 no level reads a probe on a wall's
// other side.
fn probe_side(lv: i32, pp: vec3f, p: vec3f, n: vec3f) -> f32 {
  let sb = lvx.c[lv - lv % nls()].x;
  return smoothstep(-.75 * sb, -.25 * sb, dot(pp - p, n));
}
// Weight of corner j of p's cell at level lv for a surface with normal n: trilinear × normal-similarity², minus
// probes well behind the surface plane (w); f, the same without the normal factor. k < 0: no probe there. Irradiance
// and hits' shadow factors both read through it; `rad`: the caller reads the probe's radiance (mark_read marks it for
// the LOD). A buried probe (inside solid or a moving object, irradiance.wgsl) is no probe,
// nor is one that a body holds now, nor a new one that no update has traced yet (place.wgsl).
struct ProbeW { k: i32, w: f32, tri: f32, f: f32, y: f32 }
// How much a probe's light counts: the share of it that is there (its mark). What the eye reads (g_fade) moves to it with the light itself
// (ease_at), from 0 for a new probe, or one that was buried; the solver's own reads take it at once. A probe weighs that
// much less against its neighbours (probe_w: all its weights are scaled by it), and its level as a whole covers that much less
// (level_in), so the coarser levels give the rest. Never 0: where no other probe is there it counts in full. Exactly 1 once all its light is in.
var<private> g_fade: bool = false;
// A probe's mark after an update, from what it was, k: how far its light had come in (ease_at), miss: its probe_miss. One that was buried,
// or had no light yet, comes in now.
fn probe_mark(was: u32, k: f32, buried: bool, miss: u32) -> u32 {
  if (buried) { return MARK_BURIED; }
  if (miss >= MISS_DARK && was >= MARK_BURIED) { return MARK_DARK; }
  let m = miss & 255u;
  return m | (select(u32(round(mix(f32(was >> 8u), f32(was & 255u), k))), 255u, was >= MARK_BURIED) << 8u);
}
fn probe_in(a: u32, g: i32) -> f32 {
  if (a == 0u || a >= MARK_BURIED) { return 1.; }
  return max(1. - mix(f32(a >> 8u), f32(a & 255u), mark_ease(g)) / 255., 1. / 256.);
}
// The share of its coverage a level has, whose probes read weigh ws in all: all of it from where they are half in on
// average (so a cell with old probes among the new needs no coarser level), below that in proportion; wy the sum of their
// weights times what each still lacks (ProbeW.y)
fn level_in(ws: f32, wy: f32) -> f32 { return select(1., min(2. - 2. * wy / ws, 1.), ws > 0.); }
fn probe_w(lv: i32, p: vec3f, n: vec3f, j: i32, rad: bool) -> ProbeW {
  let s0 = lvx.c[lv].x;
  let g = (p - lvx.d[lv].xyz) / s0 - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
  let k = cell_k(lv, b + o); if (rad) { mark_read(k, lv, b + o); }
  if (k < 0) { return ProbeW(-1, 0., 0., 0., 0.); }
  let a = probe_state(k); if (a >= MARK_BURIED) { return ProbeW(-1, 0., 0., 0., 0.); }
  let pp = g_pn[k].xyz; let pn = g_pn[lvl.num.y + k].xyz;
  if (body_holds(pp)) { return ProbeW(-1, 0., 0., 0., 0.); }
  let came = probe_in(a, k);
  let tw = mix(1. - f, f, vec3f(o)); let tri = came * (tw.x * tw.y * tw.z);
  let nd = max(dot(n, pn), 0.);
  let fr = tri * smoothstep(-.75 * s0, -.25 * s0, dot(pp - p, n));
  return ProbeW(k, fr * nd * nd, tri, fr, 1. - came);
}
// Camera-relative LOD: spacing level L (s = s0·2^L) is kept up to date within R·2^L of the camera; lookups read the
// finest level whose range covers p, blending to the next over the last `band` of the range. 0 when LOD is off.
fn lod_level(p: vec3f) -> f32 {
  if (frame.lod2.x == 0.) { return 0.; }
  let d = length(p - frame.lod.xyz); var Ri = frame.lod.w; let band = frame.lod2.y;
  for (var i = 0; i < 24; i++) {
    if (d < Ri) { return f32(i) + smoothstep(Ri * (1. - band), Ri, d); }
    Ri *= 2.;
  }
  return 24.;
}
// Irradiance at p (normal n) from the probes (probe_read); vis: only those p sees; base: every stack's level 0.
fn irr_terms(p: vec3f, n: vec3f, vis: bool, base: bool) -> vec3f { _ = probe_read(p, n, false, true, base, vis); return g_pf_irr; }
// Cascade-0 irradiance (or, with LOD, the finest active level at p, blended across range and ring boundaries).
// The movers' own light first (mover_light; on: the mover p is on, if known): where it makes up all of it, the world's
// probes, and with vis their rays, are not read.
// g_pf_miss: the share of it that no probe on the surface's side gives, at any level.
fn irr_at(p: vec3f, n: vec3f, vis: bool, on: i32) -> vec3f {
  let m = mover_light(p, n, on, false); g_pf_miss = 0.;
  if (m.w >= 1.) { return m.e; }
  let E = irr_terms(p, n, vis, false); g_pf_miss *= 1. - m.w;
  return mix(E, m.e, m.w);
}
// The irradiance's fallback (its test, its levels) for a surface at p whose side normal is ns, evaluated for normal n:
// rgb, and in a the share of it some probe gives. test: only whether there is a probe (a > 0). Else p lies on
// a surface that is only known to be met along -ns, and p must be on the probe's side too, as it is not for those on
// that surface's back.
fn side_irr(p: vec3f, ns: vec3f, n: vec3f, test: bool) -> vec4f {
  var E = vec3f(0.); var rest = 1.;
  for (var lv = i32(ring_pick(p).x) * nls(); lv >= 0 && rest > 0.; lv = coarser(lv)) {
    var A = vec3f(0.); var ws = 0.; var wy = 0.;
    for (var j = 0; j < 8; j++) {
      let c = probe_w(lv, p, ns, j, false); if (c.k < 0) { continue; }
      let w = c.tri * probe_side(lv, g_pn[c.k].xyz, p, ns); if (w <= 0.) { continue; }
      if (test) { return vec4f(1.); }
      let v = w * probe_side(lv, p, g_pn[c.k].xyz, g_pn[lvl.num.y + c.k].xyz);
      if (v > 0.) { A += v * sh_irr(c.k, n); ws += v; wy += v * c.y; }
    }
    if (ws > 0.) { let k = rest * min(ws / .15, 1.) * level_in(ws, wy); E += (k / ws) * A; rest -= k; }
  }
  return select(vec4f(0.), vec4f(E / (1. - rest), 1. - rest), rest < 1.);
}

// Debug helpers: usable cascade-0 probes around p, and the normal the lookup's cosine irradiance is about.
fn probe_count_at(p: vec3f, n: vec3f, vis: bool) -> i32 {
  let e = i32(ring_pick(p).x) * nls();
  let g = (p - lvx.d[e].xyz) / lvx.c[e].x - .5; let b = vec3i(floor(g)); var cnt = 0;
  for (var j = 0; j < 8; j++) {
    let k = cell_probe(e, b + vec3i(j & 1, (j >> 1) & 1, j >> 2)); if (k < 0) { continue; }
    let pp = g_pn[k].xyz; if (dot(n, g_pn[lvl.num.y + k].xyz) <= 0.) { continue; }
    if (vis) { let a = p + n * .02; let dv = pp - a; let L = length(dv); if (L > .02 && trace(a, dv / L, 0., L - .01) >= 0.) { continue; } }
    cnt++;
  }
  return cnt;
}
// The normal the cascade-0 lookup at p (surface normal n) takes its cosine irradiance about: the probes' normals
// weighted as probe_read weights their cosine irradiance (probe_w: trilinear × normal agreement², minus probes behind
// the surface); where no probe faces the surface, weighted by trilinear weight in front of it; zero without probes.
fn probe_normal_at(p: vec3f, n: vec3f) -> vec3f {
  let e = i32(ring_pick(p).x) * nls(); var sw = vec3f(0.); var sf = vec3f(0.); var found = false;
  for (var j = 0; j < 8; j++) {
    let q = probe_w(e, p, n, j, false); if (q.k < 0) { continue; }
    let pn = g_pn[lvl.num.y + q.k].xyz; found = true;
    sw += q.w * pn; sf += q.f * pn;
  }
  if (!found) { return vec3f(0.); }
  return normalize(select(select(n, sf, dot(sf, sf) > 0.), sw, dot(sw, sw) > 0.));
}

// Soft shadow toward a light: cone march with the light's angular radius tan_a, the cone's radius r = tan_a t.
// Lit side (the ray clear): x = d / r at the ray's closest approach (d, the distance there, is the lateral distance
// to the nearest occluder's edge) and the visible fraction is smoothstep(-1, 1, min x), the share of a disc that a
// straight edge at x leaves (within 2%), so the penumbra is centred on the geometric shadow edge. Blocked side: for
// each solid run the ray crosses, the visible fraction is the share of the disc outside the run's silhouette seen
// along the ray (the escape taps), from the run's cross-sections where the ray enters and leaves it (the crossings
// interpolated between the march's samples). A point deeper than r inside solid blocks the whole cone, so the march
// returns 0 there. The result is the least visible fraction found. Running out of steps counts as occluded.
// Direct-light emitters are transparent.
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
fn static_lights() -> bool { return frame.static_lights.x != 0u; }
// Speed-ups over the simple loop (map() with steps capped at 0.5 m; VSKIP 32 selects it):
// - the static distance is read without its material id (march_static); the id is looked up only where it could
//   change the result (a static surface closer than both 1 cm and the current penumbra radius).
// - scene_dynamic is evaluated lazily: its last value minus the distance marched since is a lower bound
//   (1-Lipschitz); while that exceeds the static distance the minimum is the static distance.
// - in open space the step may go up to u = (SH_LIP d - tanA t)/(1 + tanA), the longest step whose skipped points
//   stay outside the penumbra cone, so it cannot lower res (clipmap: SH_LIP = .5 for its level seams).
// With g_sub_k > 0 (a main cone, direct_light_m) the march also finds the longest stretch of t (g_sub_sk) over which
// every point keeps g_sub_k t + 1 mm of distance: a point of a sub-cone (its axis within .49 tan_a t of this one's,
// its radius .675 tan_a t, at least .004 t) is then at least its own radius and 1 mm from any surface, so the sub-cone
// marches skip that stretch as the main cone skips its tile's (sk). A sample of distance d covers the points up to
// (SH_LIP d - E) / (1 + k) after it and (SH_LIP d - E) / (1 - k) before it (E = k t + .001, k = g_sub_k; Lipschitz);
// consecutive solid samples whose reaches meet extend the stretch. Inside solid, at a light's surface and across a
// skipped stretch it ends.
var<private> g_sub_k: f32 = 0.;
// A shadow seen in a blurred reflection (hit_light): the cone is wider by g_sh_w, the radius the reflection blurs over at the
// hit, all along, but no steeper than g_sh_cap before it is that wide, so that it doesn't meet the receiver's own plane.
var<private> g_sh_w: f32 = 0.;
var<private> g_sh_cap: f32 = 0.;
// The march takes the interpolated factor's place by the light's unshadowed share of the light at the hit (luminance
// g_sh_ref): not at all below SH_EDGE_CUT, wholly from twice that
var<private> g_sh_ref: f32 = 0.;
const SH_EDGE_CUT: f32 = .1;
fn sh_tan(tan_a: f32, t: f32) -> f32 { return select(tan_a, max(tan_a, min(g_sh_cap, tan_a + g_sh_w / max(t, 1e-6))), g_sh_w > 0.); }
var<private> g_sub_sk: vec2f;
// The march's step limits, in metres, are times this. The near trace's cones grow with the light cells, and their limits
// with them, so that a far point's cone takes about as many samples as a near one's.
var<private> g_sh_u: f32 = 1.;
// a run of samples whose reaches meet: its start (-1: none), its last sample's t and forward reach, the longest run
struct ShRun { s: f32, t: f32, f: f32, b: vec2f }
fn run_close(r: ptr<function, ShRun>) {
  if ((*r).s >= 0.) { if ((*r).t + (*r).f - (*r).s > (*r).b.y - (*r).b.x) { (*r).b = vec2f((*r).s, (*r).t + (*r).f); } (*r).s = -1.; }
}
// a sample at t with margin m over the required clearance k t + c (ok: it has it): it covers (m / (1 - k)) before
// it and m / (1 + k) after it; the run goes on if its backward reach meets the last sample's forward reach
fn run_add(r: ptr<function, ShRun>, ok: bool, t: f32, m: f32, k: f32) {
  let bk = select(0., m / (1. - k), k < 1.);
  if ((*r).s >= 0. && !(ok && (*r).f + bk >= t - (*r).t)) { run_close(r); }
  if (ok) { if ((*r).s < 0.) { (*r).s = t - bk; } (*r).t = t; (*r).f = m / (1. + k); }
}
// The samples of the ray and the taps of its solid runs' cross-sections (a run's escape, below) share one loop and one
// call site of each part of the field: compilers inline every call, and the field reads of this march are much of the
// compile time of every shader that shades hits. A lane whose run ended takes its taps while the others march on.
// where the last cone met what covers most of it: where the ray entered the first solid, or its closest approach
var<private> g_sh_at: f32 = 0.;
fn soft_shadow_cone(ro: vec3f, rd: vec3f, tmax: f32, tan_a_in: f32, t0: f32, sk: vec2f) -> vec3f {
  var res = 1.; var vis = 1.; var t = select(t0, sk.y, t0 >= sk.x && t0 < sk.y);
  var oc = 0.; var t_f = -1.; var xc = 1.; var x_p = 1.;                         // summed shares of the occluders seen, t of the first close approach, lit-side minimum tracking
  let tan_l = max(tan_a_in, .004); var tan_a = tan_l;   // the light's, the cone's at the last sample (radius over t)
  let legacy = (VSKIP & 32u) != 0u;
  var dyn = vec2f(select(-1e9, 1e9, g_sh_static)); var t_e = 0.;                  // 1e9: never read (g_sh_static)
  var t_p = t; var d_p = 1.;                                                      // previous sample (t, distance)
  var t_in = -1.;                                                                 // entry crossing of the current solid run
  var rs = ShRun(-1., 0., 0., vec2f(0.)); g_sub_sk = vec2f(0.);                  // the sub-cones' stretch
  var sp = vec3f(1., 0., -1.);                                                    // the field's level stretch (march_level)
  var d = 0.; var solid = false; var inside = false;                              // the last sample: its distance, an occluder's, inside it
  var n = 0; var least = 0.;                                                      // samples taken, the last step's least length (sh_least)
  var rx = false; var cp = 0.; var st_p = 0.;                                     // the last step was a longer one; the last sample's clearance, its plain step
  var met = false; g_sh_at = t;
  // the run's escape: the next tap (-1: none, the ray's samples), their number, the cross-sections' t, the distance
  // of the moving objects at the section's centre, the direction's distance at the rim, the exits
  var tap = -1; var taps = 0; var tc = vec2f(0.); var dyn_m = 1e9; var dr = 0.; var ex = vec4f(0.);
  if (SH_COUNT) { g_sh_stat.w += 1.; }
  loop {
    let mt = tap < 0;
    // a tap: k = -1 the section's centre, then per direction j the rim (k even) and r / 2 (odd), l off the ray
    let k = tap % 9 - 1; let j = k >> 1u; let tt = select(tc.x, tc.y, tap >= 9); let r = sh_tan(tan_l, tt) * tt; if (mt) { tan_a = sh_tan(tan_l, t); }
    let half = (k & 1) == 1; let l = select(select(r, .5 * r, half), 0., k < 0);
    var q = ro + rd * select(tt, t, mt);
    if (!mt) {
      let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(rd.y) > .9);
      let e1 = normalize(cross(rd, up)); let e2 = cross(rd, e1);
      q += select(e1, e2, (j & 1) == 1) * select(l, -l, j >= 2);
    }
    var L = march_level(q, ro, rd, t, mt, &sp); if (n > SH_FINE) { L = march_coarser(L, least); }
    var ds = 1e9; if (!g_sh_dyn && (mt || k >= 0)) { ds = march_static(q, L); }
    // the moving objects only where the bound their last distance gives (lb) doesn't keep them farther
    var lb = select(dyn_m - l, dyn.x - abs(t - t_e), mt); if (select(k < 0, legacy, mt)) { lb = -1e9; }
    let near = lb <= ds; var dy = vec2f(1e9, -1e9);
    if (near) { dy = march_dyn(q, L); if (SH_COUNT) { g_sh_stat.y += 1.; } }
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
        if (-d >= tan_a * t) {
          let sl = march_skip(L);
          if (n == 0 && t < sl && sl < tmax) { t = sl; t_p = t; n++; continue; }   // out of the margin it starts in
          if (!met) { g_sh_at = t; }
          return vec3f(0.);
        }
        run_close(&rs);
        if (t_in < 0.) { t_in = mix(t_p, t, clamp(d_p / max(d_p - d, 1e-6), 0., 1.)); xc = 1.; if (t_f < 0.) { t_f = t_p; } if (!met) { met = true; g_sh_at = t_in; } }
        t_p = t; d_p = d;
        least = max(sh_least(.25 * tan_a * t, n, L), .01 * g_sh_u); t += max(-d, least);
      }
      // a solid run ends, at this open sample or at the ray's end: its escape
      if (t_in >= 0. && (!inside || t >= tmax)) {
        let t_out = select(mix(t_p, t, clamp(-d_p / max(max(d, 0.) - d_p, 1e-6), 0., 1.)), t_p, inside);
        tc = mix(vec2f(t_in), vec2f(t_out), vec2f(.25, .75)); taps = select(9, 18, tc.y - tc.x > .002);
        ex = vec4f(0.); dyn_m = 1e9; tap = select(0, 1, g_sh_static);
        continue;
      }
    } else {
      let dt = min(ds, dy.x);
      if (k < 0) { dyn_m = dt; }
      else {
        var e = 2.;
        if (half) { e = max(select(1. - dr / r, .5 - dt / r, dt >= .001), 1e-4); } else { dr = dt; }
        if (half || dt < .001) { ex = max(ex, select(vec4f(0.), vec4f(e), vec4i(j) == vec4i(0, 1, 2, 3))); }
      }
      // the next tap: no r / 2 where the rim is solid, no centre without moving objects
      tap++;
      if (tap % 9 > 0 && (tap % 9) % 2 == 0 && dr < .001) { tap++; }
      if (tap % 9 == 0) { dyn_m = 1e9; if (g_sh_static) { tap++; } }
      if (tap < taps) { continue; }
      tap = -1;
      let v = escape_share(ex); vis = min(vis, v); oc += 1. - v;
      if (!inside) {
        if (vis <= 0.) { return vec3f(0.); }
        t_in = -1.; xc = -1.; x_p = 0.;
      }
    }
    if (!inside) {
      if (solid) {
        let x = d / (tan_a * t); if (x < res && !met) { g_sh_at = t; } res = min(res, x);
        if (x < 1. && t_f < 0.) { t_f = t_p; }
        // a separate occluder: a minimum of x below 1 that x then rises SH_SPLIT above
        if (xc < 0.) { if (x < x_p) { xc = x; } }
        else if (x < xc) { xc = x; }
        else if (xc < 1. && x > xc + SH_SPLIT) { oc += 1. - smoothstep(-1., 1., xc); xc = x; }
        x_p = x;
      } else { d = max(d, .01); }
      t_p = t; d_p = d;
      least = sh_least(.5 * tan_a * t, n, L);
      var st = max(max(min(d, .5 * g_sh_u), least), (SH_LIP * d - tan_a * t) / (1. + tan_a));
      // near surfaces that a blurred reflection's cone (g_sh_w) meets, metres wide in a large scene, steps of half a metre
      // at most would run out
      if (g_sh_w > 0.) { st = max(st, SH_LIP * d); }
      if (legacy) { st = clamp(d, .002, .5); }
      if (g_sub_k > 0.) { let m = SH_LIP * d - (g_sub_k * t + .001); run_add(&rs, solid && m >= 0., t, m, g_sub_k); }
      cp = (SH_LIP * d - tan_a * t) / (1. + tan_a); st_p = st; let sr = SH_RELAX * cp;
      rx = solid && !legacy && sr > st && t + sr < tmax && (t >= sk.y || t + sr < sk.x || t + st >= sk.x); if (rx) { st = sr; }
      t += st;
      // across sk every sample keeps the cone's radius: none of them could change res, vis, oc or t_f, unless a
      // minimum below 1 is being tracked (one of them may rise SH_SPLIT above it)
      if (t >= sk.x && t < sk.y && xc >= 1.) { t = sk.y; rx = false; run_close(&rs); }
    }
    // its end, or out of samples in the open (SH_STEPS): by the count, whatever t and tmax are
    n++; let out = n >= SH_STEPS && !(t >= tmax);
    if (out && (t_in >= 0. || !(t < tmax))) { break; }
    if (t >= tmax || out) {
      if (t_in < 0. && xc >= 0. && xc < 1.) { oc += 1. - smoothstep(-1., 1., xc); }
      run_close(&rs); g_sub_sk = rs.b;
      return vec3f(min(smoothstep(-1., 1., res), vis), oc, t_f);
    }
  }
  return vec3f(0.);
}
// The main cone's march gives the disc's visible share as seen past its most covering occluder (c.x) and the summed
// shares that the separate occluders it passed cover on their own (c.y). Where the bounds that follow are within
// SH_GAP, their middle is the shadow; otherwise the disc is split into sub-discs (radius .675 of its own, centres at
// .49 of its radius) and the cone march toward each is averaged, so occluders covering different parts of the disc
// add up. The sub-cones start at .8
// of the main cone's first close approach (t_f): nothing nearer comes within their wider parent cone. They skip the
// longest stretch over which the main cone's march proved every point of theirs clear (g_sub_sk).
// The main cone skips the stretch sk of t (tile_light), over which every sample is known to keep the cone's radius
// (and 1 mm) of distance. This is soft_shadow, the shadow factor direct_light_m computes per light.
// In the open the march steps by the distance, at least half of the cone's radius clamped to [.002, SH_WALL] (sh_least):
// samples closer than that would resolve an occluder's edge finer than the cone is wide.
// A receiver lies on a surface, so outside every solid. A ray that starts inside one starts in the margin by which the
// field there is wider than the scene: a thin solid's slab, or a coarse level's error (a window's bar far away). The
// march goes on .7 of that level's voxel along the ray (march_skip); a solid that reaches so far covers it still.
// Inside solid the march steps by the depth, at least a quarter of the cone's radius clamped to [.01, SH_WALL]. SH_WALL
// is under half of an open surface's slab in the fields (fields.rs SHELL: 1.75 voxels, 7 cm at a 4 cm voxel) and half
// the thinnest closed wall scenes are built with (tools/scenes scene_lib.min_thickness, at least 6.25 cm), so a run
// through either keeps a sample inside it.
const SH_WALL: f32 = .03;
// A step's least length in the open, r half the cone's radius (inside solid: a quarter, at least .01): in a field of voxels h
// samples closer than h / 16 find nothing more, for its error between two that lie s apart is s^2 / 8h.
// Along a surface at the angle a to the ray the distance grows by sin a of the way, so at the distance's steps the samples
// grow as 1 / a without an end, and a march that stopped at a count of them would have to guess the rest. From its
// SH_FINE-th sample on the least length doubles every 16, and the field is read at the level where solids are still wider than that
// (march_coarser): every march reaches its end, over what its first samples left at the accuracy that is left for it.
const SH_FINE: i32 = 64;
fn sh_least(r: f32, n: i32, L: i32) -> f32 {
  return max(clamp(r, .002 * g_sh_u, SH_WALL * g_sh_u) * exp2(f32(max(n - SH_FINE, 0)) / 16.), march_wall(L) / 12.);
}
// A march's samples at most: the least length is 4096 times its own by then
const SH_STEPS: i32 = 256;
// Steps in the open are this times the clearance beyond the cone's radius, where the next sample's clearance reaches back over the rest
const SH_RELAX: f32 = 1.5;
// soft_shadow: the widest gap between the bounds on several occluders' combined share of the disc that their middle
// stands for it, instead of the sub-disc split
const SH_GAP: f32 = .2;
// x (distance over cone radius) must rise this far above a lit-side minimum for the next minimum to count as a
// separate occluder.
const SH_SPLIT: f32 = .5;
// A run's escape: the visible fraction of the cone's disc around a solid run of the ray, the share outside the run's silhouette
// seen along the ray. Lateral exits from the ray, in units of the cone's radius, are found in 4 directions 90 degrees
// apart in the cross-sections at both ends of the run, and each direction keeps the farther of the two (the
// silhouette of a run through a tilted slab spans both ends). Per cross-section a direction first samples the cone's
// rim (distance r): solid there counts as no exit within r. Otherwise one more sample at r/2 brackets the exit, which
// lies no farther than an open sample's position minus its distance. A straight edge at distance e, at angle a from
// the nearest direction, is met at e / cos a and e / sin a by that direction and its better neighbour, so
// e = 1 / sqrt(1/l1^2 + 1/l2^2) from the two (a neighbour without an exit adds 0); the disc is open beyond it
// (smoothstep(-1, 1, -e)). The opposite direction and the remaining neighbour fit the far edge of a bar narrower than
// the disc the same way, and the open shares add. Distances only: the dynamic part is evaluated once per cross-section
// and bounded below by 1-Lipschitz, ids are not read (an emitter in the cross-section counts as occluder). x: the
// largest exit per direction (units of the cone's radius r; 0: none found within the disc's rim).
fn escape_share(x: vec4f) -> f32 {
  // 1 / exit per direction (0: no exit within the rim)
  let w = select(1. / x, vec4f(0.), x >= vec4f(1.));
  // the best direction j, its better neighbour n (j + 1 or j + 3 mod 4); then the opposite edge from j + 2 and the
  // neighbour left over
  var best = 0.; var jb = 0; var nb = 1;
  for (var j = 0; j < 4; j++) {
    let a = w[(j + 1) % 4]; let b = w[(j + 3) % 4];
    let s = w[j] * w[j] + max(a * a, b * b);
    if (s > best) { best = s; jb = j; nb = select((j + 3) % 4, (j + 1) % 4, a >= b); }
  }
  if (best <= 0.) { return 0.; }
  let wo = w[(jb + 2) % 4]; let wn = w[(nb + 2) % 4];
  let far = wo * wo + wn * wn;
  var v = smoothstep(-1., 1., -inverseSqrt(best));
  if (far > 0.) { v += smoothstep(-1., 1., -inverseSqrt(far)); }
  return min(v, 1.);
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
// Each edge's integral (theta n . (a x b) / sin(theta)) takes theta / sin(theta) from Hill and Heitz's fit (Real-Time
// Area Lighting: a Journey from Research to Production, 2016; view.wgsl's LTC highlights use it too), within 1e-4 of
// the exact form. An edge crossing the horizon is cut there; the horizon crosses a rectangle's outline at most twice,
// and the clipped outline closes from the crossing where it goes under to the one where it comes back up.
fn rect_edge(a: vec3f, b: vec3f) -> vec3f {
  let x = dot(a, b); let y = abs(x);
  let v = (.8543985 + (.4965155 + .0145206 * y) * y) / (3.4175940 + (4.1616724 + y) * y);   // theta / sin(theta) / 2 pi
  return cross(a, b) * select(.5 * inverseSqrt(max(1. - x * x, 1e-7)) - v, v, x > 0.);
}
fn rect_clip_edge(n: vec3f, a: vec3f, b: vec3f, dn: ptr<function, vec3f>, up: ptr<function, vec3f>) -> vec3f {
  let da = dot(n, a); let db = dot(n, b);
  if (da < 0. && db < 0.) { return vec3f(0.); }
  if (da >= 0. && db >= 0.) { return rect_edge(normalize(a), normalize(b)); }
  let x = normalize(a + (b - a) * (da / (da - db)));
  if (da >= 0.) { *dn = x; return rect_edge(normalize(a), x); }
  *up = x; return rect_edge(x, normalize(b));
}
fn rect_illum(p: vec3f, n: vec3f, c: vec3f, e1: vec3f, e2: vec3f) -> f32 {
  if (dot(p - c, cross(e1, e2)) <= 0.) { return 0.; }
  var q = array<vec3f, 4>(c - p, c + e1 - p, c + e1 + e2 - p, c + e2 - p);
  if (dot(n, q[0]) > 0. && dot(n, q[1]) > 0. && dot(n, q[2]) > 0. && dot(n, q[3]) > 0.) {
    let a = normalize(q[0]); let b = normalize(q[1]); let d = normalize(q[2]); let e = normalize(q[3]);
    return PI * abs(dot(n, rect_edge(a, b) + rect_edge(b, d) + rect_edge(d, e) + rect_edge(e, a)));
  }
  var dn = vec3f(0.); var up = vec3f(0.);   // the crossings, normalized
  let s = rect_clip_edge(n, q[0], q[1], &dn, &up) + rect_clip_edge(n, q[1], q[2], &dn, &up)
        + rect_clip_edge(n, q[2], q[3], &dn, &up) + rect_clip_edge(n, q[3], q[0], &dn, &up);
  return PI * abs(dot(n, s + rect_edge(dn, up)));
}
// How far the sun's rays (direction l toward it) run: to where they leave the scene's bounds, past which nothing casts
// a shadow. The ray from p leaves by the nearest of the three faces toward the sun; with r > 0 the farthest any ray
// starting within r of p runs, with r < 0 how far all starting within -r of it do.
fn sun_end(p: vec3f, l: vec3f, r: f32) -> f32 {
  let a = max(abs(l), vec3f(1e-6)); let e = (select(p - lvl.bmin.xyz, lvl.bmax.xyz - p, l > vec3f(0.)) + r) / a;
  return max(min(e.x, min(e.y, e.z)), .01);
}
// Irradiance from the sun, sphere lights and rectangle lights, with SDF soft shadows (frame.direct = 0 turns it off for debugging).
// The view pass records the pixel's own shadow factors (per light slot: common.wgsl N_SLOTS) so direct_spec reuses them instead of
// tracing a second, hard shadow ray per light (g_vis_rec around the pixel's call).
// g_vis_all (light_vis.wgsl): record every light in the mask, below the surface's horizon and past its range
// too (the returned irradiance is then meaningless). g_vis_use: the lights whose shadow factor is g_vis_in's (8 bits
// each, the slots above; hit_light) instead of a march.
var<private> g_vis: array<f32, S_SLOTS + 1u>;
var<private> g_vis_rec: bool = false;
var<private> g_vis_all: bool = false;
var<private> g_vis_use: u32 = 0u;
var<private> g_vis_in: Words;
// the share of a light's cone (axis l, half-angle tangent tan_a, length tmax) above the receiver's plane (normal n)
fn plane_share(lift: f32, tmax: f32, n: vec3f, l: vec3f, tan_a: f32) -> f32 {
  return max(smoothstep(-1., 1., (lift / tmax + dot(n, l)) / max(tan_a, .004)), 1e-3);
}
// g_vis_stat (light_vis.wgsl): the lights in the mask whose march reads the static field only (g_sh_static), moving
// objects being proved clear of their cones
var<private> g_vis_stat: u32 = 0u;
var<private> g_sh_static: bool = false;
// g_vis_dyn (light_vis.wgsl): the lights in the mask whose march reads the moving objects only (g_sh_dyn): their
// static-only factor is kept apart
var<private> g_vis_dyn: u32 = 0u;
var<private> g_sh_dyn: bool = false;
// Light visibility cache (light_vis.wgsl): every probe caches each light's shadow factor at its position (vis_at(k, 4 ..); light_vis.wgsl), which
// probe-ray hits read instead of marching (hit_light): the light reaching a hit feeds indirect light, a
// probe-resolution quantity.
const VIS_CACHE: bool = true;
// a probe read within this many frames stays current (light_vis.wgsl); hit_light restamps it after half of that
const VIS_HOLD: u32 = 16u;
// the factors that a moving light or a moving object's motion changes are marched again every so many frames, and read
// until then (the change-response target); full refreshes of the factors spread over as many
const VIS_PERIOD: u32 = 4u;
// Shadow rays start `lift` above the shading point along its normal: SH_LIFT for points on the distance field's own
// surface (ray hits, probes), the field's hit tolerance and then some; a primary hit lies on the exact surface, which
// the field may place up to half a voxel off (frame.bias), so its rays start that much higher (view.wgsl px_lift).
const SH_LIFT: f32 = .01;
fn direct_light(p: vec3f, n: vec3f, lift: f32) -> vec3f { g_lm = light_map(p); return direct_light_m(p, n, lift, ALL_LIGHTS); }
// direct_light from the lights in `mask` (bits: their slots in g_lm; REST_BIT: the lights past them): irradiance at p for
// normal n, each light's shadow marched from p + n * lift toward its centre.
// One loop over the lights, and over the cones each shadow marches (soft_shadow:
// the main cone, then the sub-cones of a split), one cone march per pass, so all share one call site of the march
// (GPU compilers inline every call) and a lane that splits marches its sub-cones while the others march their next
// lights' cones. Each light adds K * (s * shadow).
// K already holds only the part of the light above the receiver's horizon (sphere_illum, rect_illum clip it; the sun's
// cosine), so the shadow is the visible share of that part. A cone toward a light near the horizon reaches below the
// receiver's own plane, and the march reads that plane as an occluder covering the part below the horizon: the share
// it leaves, hz (the plane lies lift + t (n . l) below the axis at t, least at the ray's end), is divided out. An
// occluder on the plane's side covers the horizon's part and more (nested: shadow / hz); one on another side covers
// a part disjoint from it (the march sees hz minus its share; the same quotient). Where the receiver is smaller than
// its plane (a box's face below its top edge) the march sees less of it than hz and the quotient is capped at 1.
var<private> g_dark: bool;   // hit_shade.wgsl: no direct light at this hit (the setting `skip`)
// of the lights past the slots (luminance): what came through, what would come unshadowed but for those that no probe of the
// block sees, and with them
var<private> g_rest: vec3f;
fn rest_add(id: u32, x: f32, sh: f32) { g_rest += x * vec3f(sh, select(1., 0., sh <= 0. && rest_unseen(id)), 1.); }
fn direct_light_m(p: vec3f, n: vec3f, lift: f32, mask: u32) -> vec3f {
  g_rest = vec3f(0.);
  if (frame.direct == 0u || g_dark || mask == 0u) { return vec3f(0.); }
  var E = vec3f(0.); let ro = p + n * lift;
  if (g_vis_rec) { g_vis = array<f32, S_SLOTS + 1u>(); }
  // the lights to visit: the slots left, then those past them
  var todo = mask & g_lm.on; rest_begin((mask & REST_BIT) != 0u);
  // the light being marched, and its march: cone j (-1 main, 0-3 sub-cones; -2 none: find the next light)
  var K: vec3f; var s = 1.; var l: vec3f; var tmax: f32; var tan_a: f32; var slot = 0u; var id = 0u;
  var j = -2; var e1 = vec3f(0.); var e2 = vec3f(0.); var t0 = .01; var acc = 0.;
  var ssk = vec2f(0.);   // the stretch the sub-cones skip (soft_shadow_cone g_sub_sk)
  var mw = 1.;   // the march's share (g_sh_ref)
  loop {
    if (j == -2) {
      // the next light whose shadow is marched; the others (by factor, or switched off) add
      // their light here
      var found = false;
      loop {
        if (todo != 0u) { slot = firstTrailingBit(todo); todo &= todo - 1u; id = slot_id(slot); }
        else { slot = REST; id = rest_next(); if (id == NO_LIGHT) { break; } }
        let Q = light_at(id);
        // (past its range a light gives nothing)
        s = select(light_window(Q, length(light_mid(Q) - p)), 1., g_vis_all); if (s <= 0.) { continue; }
        if (Q.kind == LIGHT_SUN) {
          l = normalize(Q.p); let c = dot(n, l);
          if (!(c > 0.) && !g_vis_all) { continue; }
          K = Q.col * c; tmax = sun_end(ro, l, 0.); tan_a = Q.r;
        } else if (Q.kind == LIGHT_SPHERE) {
          let lv = Q.p - p; let D = length(lv);
          let sin_a = min(Q.r / max(D, 1e-3), .999);
          let f = select(sphere_illum(dot(n, lv / D), sin_a), 1., g_vis_all);
          if (f <= 0.) { continue; }
          let lr = Q.p - ro; let Dr = length(lr); l = lr / Dr;
          K = Q.col * f; tmax = max(Dr - Q.r, .01); tan_a = sin_a / sqrt(1. - sin_a * sin_a);
        } else {
          // rectangles: shadowed toward the centre, with the penumbra of a disc of the same solid angle: the
          // rectangle's area seen at angle cos = |l . a| / |a| (radius re sqrt(cos), re the radius of a disc of its
          // area). A rectangle seen edge-on is a thin sliver in its own plane; a disc of its full area would reach
          // past that plane, where the surface around the rectangle (a ceiling) would read as an occluder. The cone
          // stops where its rim comes to that plane (rect_short), the rim of one widened by g_sh_w that much earlier.
          let f = select(rect_illum(p, n, Q.p, Q.e1, Q.e2), 1., g_vis_all);
          if (f <= 0.) { continue; }
          let c = light_mid(Q); let lv = c - ro; let D = length(lv); l = lv / D;
          let a = cross(Q.e1, Q.e2); let la = length(a); let re = sqrt(la / PI);
          let clear = D * rect_short(re, abs(dot(l, a)) / la, D, shadow_slack(c) + g_sh_w);
          K = Q.col; s *= f; tmax = D - clear; tan_a = re * sqrt(abs(dot(l, a)) / la) / D;
        }
        let skip = (VSKIP & select(2u, 1u, Q.kind == LIGHT_SUN)) != 0u;
        var sh = 1.;
        let bt = 1u << slot;
        if (g_sh_w > 0.) { mw = smoothstep(SH_EDGE_CUT, 2. * SH_EDGE_CUT, s * light_lum(K) / max(g_sh_ref, 1e-6)); }
        if ((g_vis_use & bt) != 0u || mw <= 0.) { if (CROWDED && slot == REST) { sh = rest_factor(); } else { sh = factor(g_vis_in, slot); } }
        else if (!skip) {
          g_sh_static = (g_vis_stat & bt) != 0u; g_sh_dyn = (g_vis_dyn & bt) != 0u; found = true; break;
        }
        E += K * (s * sh);
        if (CROWDED && slot == REST) { rest_add(id, s * light_lum(K), sh); }
        else if (g_vis_rec) { g_vis[slot] = sh; }
      }
      if (!found) { break; }
      j = -1; t0 = .01; acc = 0.;
    }
    var dj = l; var tj = tan_a;
    if (j >= 0) {
      let a = 6.2831853 * f32(j) / 4.;
      dj = normalize(l + (e1 * cos(a) + e2 * sin(a)) * (.49 * tan_a)); tj = .675 * tan_a;
    }
    g_sub_k = select(0., .49 * tan_a + max(.675 * tan_a, .004), j < 0 && g_sh_w == 0.); g_sh_cap = .5 * max(dot(n, l), 0.);
    let c = soft_shadow_cone(ro, dj, tmax, tj, t0, select(ssk, vec2f(0.), j < 0));
    if (j < 0) { ssk = g_sub_sk; }
    g_sub_k = 0.;
    var sh = -1.;
    if (j < 0) {
      // the disc's visible share given its occluders' own shares V_k lies in [1 - sum(1 - V_k), min V_k] (they cover
      // disjoint parts of it, or nested ones); where those bounds are within SH_GAP, their middle
      let lo = min(max(1. - c.y, 0.), c.x);
      // (in a blurred reflection the most covering occluder's alone: at a corner one occluder can count as two)
      if (g_sh_w > 0.) { sh = c.x; }
      else if (c.x <= 0. || c.x >= 1. || c.x - lo <= SH_GAP) { sh = .5 * (c.x + lo); }
      else {
        let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(l.y) > .9);
        e1 = normalize(cross(l, up)); e2 = cross(l, e1);
        t0 = max(.01, .8 * c.z); j = 0;
      }
    } else {
      acc += c.x; j++;
      if (j == 4) { sh = acc / 4.; }
    }
    if (sh >= 0.) {
      // the share the receiver's plane leaves (hz above); g_vis_all records the bare march (light_vis.wgsl: its
      // factors serve points with other normals)
      let hz = plane_share(lift, tmax, n, l, tan_a);
      if (!g_vis_all) { sh = min(sh / hz, 1.); }
      if (mw < 1.) { sh = mix(factor(g_vis_in, slot), sh, mw); }
      E += K * (s * sh);
      if (CROWDED && slot == REST) { rest_add(id, s * light_lum(K), sh); if (sh > 0.) { rest_seen(id); } }
      else if (g_vis_rec) { g_vis[slot] = sh; }
      j = -2;
    }
  }
  if (g_vis_rec) { g_vis[REST] = g_rest.x / max(g_rest.y, 1e-30); }
  return E;
}

// The share of the distance D to a rectangle's centre by which its shadow rays end short of it, x: a ray that meets the
// rectangle's plane at the cosine ca is x D ca above the plane there, and its cone's radius (re sqrt(ca) at the plane, re
// that of a disc of the rectangle's area) has grown to re sqrt(ca) (1 - x): x is where that and m, by which the field may place the
// surface nearer there (shadow_slack), make up the height, so that the surface the rectangle lies in stays outside the cone; at most half.
// It falls with ca and with D.
fn rect_short(re: f32, ca: f32, D: f32, m: f32) -> f32 { let k = max(ca, 1e-4); let q = re / sqrt(k); return min((q + m / k) / (D + q), .5); }
// a bound on the longer axis of a rectangle's shadow cone for pixels (view.wgsl rect_axes) times the distance to it
const RECT_AX: f32 = .5641896;
fn rect_long(e1: vec3f, e2: vec3f) -> f32 { return RECT_AX * max(length(e1), length(e2)); }
// Screen-tile shadow clearance (view.wgsl tile_main, tile_light_main): for a screen tile's pixels and a light, a proof
// that every pixel's shadow march toward it returns exactly 1, so the pixels skip those marches, or else a stretch of
// their rays where it holds, which their marches skip. A pixel's march returns
// 1 when, at every sample of its ray o + l t (t from .01 to its end), the distance is at least .001 and at least
// tan_a t. The proof covers every point of all of the tile's rays at once with the field's Lipschitz bound (a distance
// d at a point leaves a ball of radius SH_LIP d around it at distance >= 0). The tile's shadow-ray origins lie in a
// ball (centre c, radius rho); along the axis from c toward the light (tile_axis), each pixel's ray point and the cone
// it needs lie within r(s) = rho + .001 + kappa s of the axis point at s (the sun's parallel rays: kappa bounds the
// pixels' tan_a; a sphere's or rectangle's rays converge on its centre, so the origins' spread shrinks along them while
// the cones grow, tile_kap), so they are clear if the axis point's distance covers r(s). Near the tile the receivers
// themselves are within r(s) of the axis, so the first stretch is covered by an empty ball above the tile instead (the
// best of four along the tile's mean normal at 2, 8, 32 and 128 rho, each with its distance as radius): up to the S
// where every pixel's ball (centre within r(s) - .001 - (its cone) of the axis point, radius its cone) still lies
// inside it. From S the axis is marched: where SH_LIP d >= r(s) the next step of (SH_LIP d - r(s)) / (1 + kappa) keeps
// every point between covered; elsewhere the proof fails, unless the nearest
// surface is a light, which the march passes through too (there the proof follows the march's own stepping). Tiles at
// contacts, in or near penumbrae, or whose rays graze their own surface fail. Their pixels still skip the stretch
// [ta, tb) the proof did cover: where no empty ball covers the start, the axis is sphere-traced (proving nothing) to the
// first ta where SH_LIP d >= r(s), and the proof runs from there; tb is where it fails, short of any light's surface it
// stepped through. Every sample of a pixel's march in that stretch keeps the distance it needs, so changes nothing.
// Nothing is carried across frames.
// steps of the axis march before a proof gives up (its pixels skip the stretch it covered)
const TILE_STEPS: i32 = 24;
// tile_light's tb for a proof that reached the rays' end
const TILE_ALL: f32 = 1e30;
// The tile's shadow-ray geometry toward light slot b, along an axis from c (ok false: a light that is off, or that the
// tile's ball reaches). The sun's rays are parallel: a pixel's ray point at t lies within rho of the axis point at t,
// and its cone's radius there is at most T t (T: bound on the pixels' cone slopes, tan of the half-angle). A sphere's
// or rectangle's rays all aim at the light's centre X (conv), at distance D from c and D_j in [Dn, Dp] = [D - rho,
// D + rho] from pixel j's origin: pixel j's ray point at t = s D_j / D lies on the segment from its origin to X at
// the fraction s / D, within rho (1 - s / D) of the axis point c + l s at the same fraction, and its cone's radius
// there is tan_a_j t = (tan_a_j D_j) s / D, with tan_a_j D_j at most Kt. tend: the axis length (s) past which no
// pixel's ray goes; fend: the fraction of D_j (the sun: the t) every pixel's ray reaches. Kr: Kt with the longer axis of a
// rectangle's cone, which its samples around the ray reach and the depth that blocks it must exceed.
struct TileAxis { l: vec3f, ok: bool, conv: bool, D: f32, Dn: f32, Dp: f32, T: f32, Kt: f32, tend: f32, fend: f32, Kr: f32 }
fn tile_axis(b: u32, c: vec3f, rho: f32, lift: f32) -> TileAxis {
  let off = TileAxis(vec3f(0.), false, false, 0., 0., 0., 0., 0., 0., 0., 0.);
  if ((g_lm.on & (1u << b)) == 0u) { return off; }
  let Q = slot_light(b);
  if (Q.kind == LIGHT_SUN) {
    let l = normalize(Q.p);
    return TileAxis(l, true, false, 0., 0., 0., Q.r, 0., sun_end(c, l, rho), sun_end(c, l, -rho), 0.);
  }
  if (Q.kind == LIGHT_SPHERE) {
    // a pixel's cone slope is R / sqrt(D_p^2 - R^2) for its point's distance D_p >= D - rho - lift from the centre; its
    // ray ends R short of the centre (or .01 from its origin), past the fraction 1 - R / Dn of D_j
    let lv = Q.p - c; let D = length(lv);
    let Dm = D - rho - lift; if (Dm <= Q.r) { return off; }
    let sa = min(Q.r / Dm, .999); let T = sa / sqrt(1. - sa * sa); let Dn = D - rho; let Dp = D + rho;
    return TileAxis(lv / D, true, true, D, Dn, Dp, T, T * Dp, D * max(1. - Q.r / Dp, .01 / max(Dn, 1e-3)), 1. - Q.r / Dn, T * Dp);
  }
  // a pixel's cone slope is re sqrt(cos_j) / D_j (direct_light_m), cos_j = |l_j . a| / |a| within dl = 2 rho / (D - rho)
  // of the axis's, so tan_a_j D_j <= re sqrt(min(ca + dl, 1)) = kc; its ray ends rect_short(re, cos_j, D_j) D_j
  // short of the centre
  let m0 = light_mid(Q); let lv = m0 - c; let D = length(lv); let l = lv / D;
  let a = cross(Q.e1, Q.e2); let la = length(a); let re = sqrt(la / PI);
  let Dn = D - rho; let Dp = D + rho; if (Dn <= re) { return off; }
  let dl = 2. * rho / Dn; let ca = abs(dot(l, a)) / la; let kc = re * sqrt(min(ca + dl, 1.));
  let m = shadow_slack(m0);
  return TileAxis(l, true, true, D, Dn, Dp, kc / Dn, kc, D * (1. - rect_short(re, min(ca + dl, 1.), Dp, m)),
                  1. - rect_short(re, ca - dl, Dn, m), rect_long(Q.e1, Q.e2));
}
// The rate at which the radius r(s) = r0 + kap s about the axis point at s that holds every pixel's ray point and a
// cone of slope m (times its t) about it grows with s: m for parallel rays; for converging ones the offset
// rho (1 - s / D) shrinks while the cone (m D_j) s / D, m D_j <= mK, grows. mK: m times the bound on D_j (the slope
// already scaled for the light's own cones: Kt, or a floor .004 times Dp).
fn tile_kap(A: TileAxis, rho: f32, m: f32, mK: f32) -> f32 { return select(m, (mK - rho) / A.D, A.conv); }
// Whether the moving objects that occlude (as the pixels' marches read them) stay clear of every cone the tile's pixels march toward
// light slot b (each within its longer axis, plus the slope floor .004, of its ray): the axis is cone-marched on their distance alone, with the radius r(s) = rho + .01 + k s that holds every
// such cone (tile_kap; 1-Lipschitz: a distance D at an axis point clears it up to (D - r(s)) / (1 + k) further). Then a
// pixel's march toward b reads the static field only (g_vis_stat), as a probe's does where light_vis proves its cones
// clear: no moving object can enter its cones or occlude.
const TILE_MSTEPS: i32 = 12;
fn tile_movers_clear(b: u32, c: vec3f, rho: f32, lift: f32) -> bool {
  let A = tile_axis(b, c, rho, lift); if (!A.ok) { return false; }
  let k = tile_kap(A, rho, A.T + .004, A.Kr + .004 * A.Dp);
  var t = 0.; var clear = false;
  for (var s = 0; s < TILE_MSTEPS; s++) {
    let D = shadow_dyn_px(c + A.l * t).x - (rho + .01 + k * t);
    if (D <= 0.) { break; }
    t += D / (1. + k);
    if (t >= A.tend) { clear = true; break; }
  }
  return clear;
}
// The stretch [ta, tb) of t over which light slot b's march is proved clear for every ray of the tile (origins within
// rho of c; empty balls B: centre, radius): (0, TILE_ALL) for all of it (the march returns 1); tb <= ta: none. The
// proof runs along the axis in s (tile_axis); a stretch [sa, sb) of it holds every pixel's t in [sa Dp / D, sb Dn / D)
// for converging rays.
fn tile_light(b: u32, c: vec3f, rho: f32, lift: f32, B: array<vec4f, 4>) -> vec2f {
  let A = tile_axis(b, c, rho, lift); if (!A.ok) { return vec2f(0.); }
  let l = A.l; let tend = A.tend;
  let kap = tile_kap(A, rho, max(A.T, .004), max(A.Kt, .004 * A.Dp)); let r0 = rho + .001;
  if (kap >= 1.) { return vec2f(0.); }
  // pixel ray t to axis s: the pixels' marches start at t = .01
  let fa = select(1., A.Dp / max(A.D, 1e-6), A.conv); let fb = select(1., A.Dn / max(A.D, 1e-6), A.conv);
  // first stretch: inside the best empty ball
  let t0 = .01 / fa; var S = 0.;
  for (var j = 0; j < 4; j++) {
    let L = B[j].w - r0; if (L <= 0.) { continue; }
    let v = c - B[j].xyz;
    if (length(v + l * t0) + kap * t0 > L) { continue; }
    let A2 = 1. - kap * kap; let Bq = dot(v, l) + L * kap; let C = dot(v, v) - L * L;
    let disc = Bq * Bq - A2 * C; if (disc < 0.) { continue; }
    S = max(S, min((-Bq + sqrt(disc)) / A2, select(1e30, L / kap, kap > 0.)));
  }
  // then the axis, from the ball's end, else from where it first covers r(s) (ta); tp: how far the proof holds without
  // having passed a light's surface
  var t = max(S, t0); var ta = select(-1., 0., S > t0); var tp = t;
  var dy = vec2f(-1e9); var t_e = 0.;   // last dynamic distance, at t_e: dy.x - (t - t_e) / SH_LIP bounds it below
  var J = vec2f(0.); var done = false;
  for (var i = 0; i < TILE_STEPS; i++) {
    if (t >= tend) { if (ta >= 0.) { J = vec2f(ta, select(tp, TILE_ALL, ta == 0. || tp == t)); } done = true; break; }
    let q = c + l * t; let ds = shadow_static_d(q);
    let r = r0 + kap * t;
    if (dy.x - (t - t_e) / SH_LIP < ds) { dy = shadow_dyn(q); t_e = t; }
    let d = min(ds, dy.x - (t - t_e) / SH_LIP);
    if (ta < 0.) {
      // not started: sphere-trace the axis to where its distance covers r(s)
      if (SH_LIP * d < r) { if (d < .001) { done = true; break; } t += max(d, .01); tp = t; continue; }
      ta = t;
    }
    if (SH_LIP * d >= r) { let tn = t + (SH_LIP * d - r) / (1. + kap); if (tp == t) { tp = tn; } t = tn; continue; }
    let id = select(shadow_static_id_d(q, ds), dy.y, dy.x < ds && t_e == t);
    if (!is_direct_light(id)) { J = vec2f(ta, tp); done = true; break; }
    t += max(d, .01);
  }
  if (!done && ta >= 0.) { J = vec2f(ta, select(tp, TILE_ALL, t >= tend && (ta == 0. || tp == t))); }
  // to the pixels' t (TILE_ALL and 0 stay)
  return vec2f(J.x * fa, select(J.y * fb, TILE_ALL, J.y >= TILE_ALL));
}
// Whether light slot b's march returns 0 for every ray of the tile: some axis point q(s) inside static solid at depth
// dq has every pixel's ray point at that s (t_j = s D_j / D) at depth d0 >= dq - rho (1 - s / D) (the sun: dq - rho),
// and its cone's longer radius there is at most r = Kr s / D (the sun: T s), with slopes floored at .004. The march returns 0 at
// the first solid sample deeper than its cone's radius; inside solid it steps less than w = max(r, SH_WALL, a sixteenth of a voxel) (sh_least; more only from a
// sample that deep, and after its SH_FINE-th), and outside it never steps past a point that deep. So the samples just before and after the point
// are less than w apart, one of them within half that of it, at depth > d0 - w / 2, and its
// radius is below r + T w: d0 >= r + (.5 + T) w makes it return there, if the later sample lies
// short of the ray's end (fend) and within the march. The point is static solid, not a light's (its id), with no
// moving object within the samples' reach (they read the static field there).
// The walk starts at pixel t t0 (where tile_light's clear proof ended: no solid before it), past the stretch a ray that
// starts inside solid skips (start_skip).
fn tile_blocked(b: u32, c: vec3f, rho: f32, lift: f32, t0: f32) -> bool {
  let A = tile_axis(b, c, rho, lift); if (!A.ok) { return false; }
  let K = max(A.Kr, .004 * A.Dp); let T = max(A.T, select(.004, K / max(A.Dn, 1e-6), A.conv));
  let ts = max(t0, start_skip(c));
  var t = select(ts, ts * A.D / max(A.Dn, 1e-6), A.conv); var runs = 0; var inside = false;
  for (var i = 0; i < TILE_BSTEPS; i++) {
    let q = c + A.l * t; let d = shadow_static_d(q);
    if (d >= 0.) {
      if (inside) { inside = false; runs++; if (runs >= 2) { break; } }
      t += max(d, .01);
    } else {
      inside = true;
      let f = select(1., t / A.D, A.conv);
      let r = select(T * t, K * f, A.conv); let w = max(max(r, SH_WALL), start_skip(q) / 11.2);
      let need = select(rho, rho * (1. - f), A.conv) + r + (.5 + T) * w;
      // the later sample short of the ray's end, and the point past the march's start (.01)
      let fits = select(t + w < A.fend, f + w / A.Dn < A.fend && t * A.Dn / A.D > .01, A.conv);
      if (!fits) { break; }
      if (-d >= need && !(static_lights() && is_direct_light(shadow_static_id(q))) &&
          shadow_dyn(q).x > need - r - (.5 + T) * w + w + .01) { return true; }
      t += max(.5 * (need + d), .01);
    }
  }
  return false;
}
// steps of tile_blocked's axis march
const TILE_BSTEPS: i32 = 32;
// whether the point p, whose field is f, lies on a rigid moving object (the world's probes say nothing of its shadows,
// hit_light; a skinned mesh has no probes of its own and is lit from the world's)
fn on_rigid_mover(f: FieldAt, p: vec3f) -> bool { return f.d.x < f.s.x && !on_skin(p, f.d.y); }
// probe_read's read of one probe's shadow factors for level lv (tier 0: the irradiance weight; tier 1: trilinear
// among the probes that see the hit), into the level's sums
// the factor sums (S_WORDS vectors of 4) and, after them, the stored direct light's (VIS_EDIR, with g_hit_stored)
// with, in w, the weight of the probes that know the factor of the lights past the slots (theirs is 0 where they don't)
const VIS_ACC: u32 = S_WORDS + 1u;
// the slots (of g_lm) whose factor a read of the probes can't tell: one of them has another light there, or for REST none
// knows it
var<private> g_pf_odd: u32 = 0u;
fn vis_lights(k: i32, w: f32, acc: ptr<function, array<vec4f, VIS_ACC>>) {
  g_pf_odd |= odd_probe(k) & g_lm.on;
  if (rest_n() > 0u) { (*acc)[S_WORDS].w += w * f32(g_need[vis_at(k, VIS_SMASK)] >> 31u); }
}
// REST's factor as the mean of the probes that know it (cov: the weight of all)
fn vis_rest(V: ptr<function, array<vec4f, VIS_ACC>>, cov: f32) {
  if (rest_n() == 0u) { return; }
  let r = (*V)[S_WORDS].w; if (r <= 0.) { g_pf_odd |= REST_BIT; return; }
  (*V)[S_WORDS - 1u].w *= cov / r;
}
// How a read of the probes ends (probe_read). x, y: the weight, of the probes facing the surface and of those on its side, from
// which a level answers alone; below it the coarser levels fill in. z: at least 0, across a ring band the read takes one of the two
// stacks, the next one where z is below its weight, instead of both. A near trace's hit is one of many that a pixel averages
// (view.wgsl near_filter_main), so what these smooth from point to point the average smooths: its hits read fewer levels (READ_NEAR).
const READ_ALL: vec3f = vec3f(.1, .15, -1.);
const READ_NEAR: vec2f = vec2f(.01, .015);
var<private> g_read: vec3f = READ_ALL;
fn vis_probe(q: ProbeW, lv: i32, ro: vec3f, n: vec3f, tier: i32, acc: ptr<function, array<vec4f, VIS_ACC>>, ws: ptr<function, vec2f>) {
  let k = q.k; let F = u32(frame.sun_col.w);
  if (g_need[vis_at(k, 3)] + VIS_HOLD / 2u < F) { g_need[vis_at(k, 3)] = F; }
  let cur = g_need[vis_at(k, 1)] != 0u && g_need[vis_at(k, 2)] != 0u;
  var w = q.w;
  if (tier == 1) { let pp = g_pn[k].xyz; w = q.tri * probe_side(lv, pp, ro, n) * probe_side(lv, ro, pp, g_pn[lvl.num.y + k].xyz); }
  w = select(0., w, cur);
  if (w <= 0.) { return; }
  for (var i = 0u; i < S_WORDS; i++) { (*acc)[i] += w * unpack4x8unorm(g_need[vis_at(k, 4 + i32(i))]); }
  vis_lights(k, w, acc);
  if (g_hit_stored) {
    (*acc)[S_WORDS] += w * vec4f(unpack2x16float(g_need[vis_at(k, VIS_EDIR)]), unpack2x16float(g_need[vis_at(k, VIS_EDIR + 1)]).x, 0.);
  }
  *ws += w * vec2f(1., q.y);
}
// A level's sums (sw: of the weights, and of what level_in takes) into the factors V: the share of what `rest` leaves of
// the stack's weight wt that the level covers
fn vis_level_end(acc: array<vec4f, VIS_ACC>, sw: vec2f, wt: f32, rest: ptr<function, f32>, V: ptr<function, array<vec4f, VIS_ACC>>) {
  let ws = sw.x; if (ws <= 0.) { return; }
  let a = *rest * min(ws / g_read.y, 1.) * level_in(ws, sw.y);
  for (var i = 0u; i < VIS_ACC; i++) { (*V)[i] += (wt * a / ws) * acc[i]; }
  *rest -= a;
}
// Direct light at a probe-ray hit: every light evaluated at the hit, its shadow factor interpolated from the probes'
// cached visibility (light_vis.wgsl, probe_factors) instead of marched. A hit on a rigid moving object (`mover`:
// on_rigid_mover) takes them from the object's own probes (mover_factors): the world's probes sit on the static surfaces,
// whose shadow says nothing of a mover's (a sunlit card turning in a dark room is in the shadow of every probe around
// it). Where no probe covers the hit it marches every light. With
// `bounce` also the irradiance irr_terms(p + n * .01, n, false, base) gives there (HitLight.b), from the same read of the probes (probe_read).
// One direct_light_m call site (GPU compilers inline every call).
// With g_hit_stored the direct light is the probes' stored light (light_vis.wgsl: each probe's lights at its own
// position and normal, through its factors), interpolated as the factors are, where the probes cover the hit.
// Lights whose factor is 0 are left out: they add nothing.
// Between probes a shadow's edge is as wide as their spacing and follows their grid in steps. With g_hit_sharp, for hits
// that show it (view.wgsl lobe_sharp), every light is evaluated there and those whose factors around the hit are neither
// all 0 nor all 1 are marched, if they matter there (SH_EDGE_CUT), through a cone as much wider as the reflection blurs over at the hit (g_hit_r: its radius),
// but by no more than half their spacing, so that the edge ends where the factors around the hit are all 0 or all 1;
// the result takes that share of the stored light's place.
struct HitLight { d: vec3f, b: vec3f }
// the slots whose 8-bit factor in f is not 0
fn lit_slots(f: Words) -> u32 {
  var m = 0u;
  for (var w = 0u; w < S_WORDS; w++) {
    let v = word(f, w); let b = (((v & 0x7f7f7f7fu) + 0x7f7f7f7fu) | v) & 0x80808080u;   // per byte its top bit: not 0
    m |= (((b >> 7u) & 1u) | ((b >> 14u) & 2u) | ((b >> 21u) & 4u) | ((b >> 28u) & 8u)) << (4u * w);
  }
  return m;
}
var<private> g_hit_stored: bool = false;
var<private> g_hit_sharp: f32 = 0.;
var<private> g_hit_r: f32 = 0.;
// the slots whose 8-bit factor in f is neither 0 nor 1
fn partial_slots(f: Words) -> u32 {
  var m = 0u;
  for (var w = 0u; w < S_WORDS; w++) {
    let v = unpack4x8unorm(word(f, w)); m |= dot(select(vec4u(0u), vec4u(1u, 2u, 4u, 8u), abs(v - .5) < vec4f(.498)), vec4u(1u)) << (4u * w);
  }
  return m;
}
// The probe of the level-0 cell that ro is in, if it is on ro's surface (normal n) and its factors are current (vis_probe); else -1
fn vis_cell(ro: vec3f, n: vec3f) -> i32 {
  let e = i32(ring_pick(ro).x) * nls(); let s = lvx.c[e].x;
  let k = cell_k(e, vec3i(floor((ro - lvx.d[e].xyz) / s))); if (k < 0) { return -1; }
  if (dot(n, g_pn[lvl.num.y + k].xyz) < .7 || abs(dot(g_pn[k].xyz - ro, n)) > .25 * s) { return -1; }
  let F = u32(frame.sun_col.w);
  if (g_need[vis_at(k, 3)] + VIS_HOLD / 2u < F) { g_need[vis_at(k, 3)] = F; }
  return select(-1, k, g_need[vis_at(k, 1)] != 0u && g_need[vis_at(k, 2)] != 0u);
}
// The distance to the hits of the neighbouring probe rays (hit_put.wgsl ray_gap; 0: none). A ray's hit stands for the light
// on the surface up to where theirs take over, so the shadow factors are the mean of those at the hit and at four points
// of its footprint: a sunlit patch narrower than the gap would else be seen whole or not at all.
var<private> g_hit_gap: f32 = 0.;
var<private> g_hit_dir: vec3f;   // the ray's direction
// the five points, in gaps: x along the ray's direction in the surface, where the gap is 1 / cos as wide (at most GAP_LONG
// times), y across it; no two at the same x, so that they stay close together where it is
const GAP_LONG: f32 = 5.;
const GAP_AT = array<vec2f, 5>(vec2f(0.), vec2f(-.4, -.2), vec2f(-.2, .3), vec2f(.2, -.3), vec2f(.4, .2));
fn hit_light(p: vec3f, n: vec3f, mover: bool, on: i32, bounce: bool, base: bool) -> HitLight {
  g_vis_use = 0u; g_lm = light_map(p);
  let on_d = VIS_CACHE && frame.direct != 0u && !g_dark; let dir = on_d && !mover;
  let ca = abs(dot(g_hit_dir, n)); let al = g_hit_dir - n * dot(g_hit_dir, n);
  let ax = normalize(select(select(cross(n, vec3f(1., 0., 0.)), cross(n, vec3f(0., 1., 0.)), abs(n.y) < .999), al, dot(al, al) > 1e-4));
  let ay = cross(n, ax); let el = g_hit_gap * vec2f(min(1. / max(ca, 1e-3), GAP_LONG), 1.); var at = GAP_AT;
  // (a gap within the probes' own interpolation, two spacings wide, is averaged by it already)
  let wide = on_d && g_hit_gap > 0. && el.x > 2. * lvx.c[i32(ring_pick(p).x) * nls()].x;
  // the point itself reads as the irradiance does, the others the probe of their cell alone
  let q0 = p + n * .01;
  g_vis_in = probe_read(q0, n, dir, bounce, base, false);
  if (mover && on_d) { g_vis_in = mover_factors(on, q0, n); }
  var odd = g_pf_odd;
  if (wide) {
    var V = array<vec4f, S_WORDS>(); var got = select(0., 1., g_pf_ok);
    for (var w = 0u; w < S_WORDS; w++) { V[w] = got * unpack4x8unorm(word(g_vis_in, w)); }
    for (var i = 1; i < 5; i++) {
      let q = q0 + ax * (at[i].x * el.x) + ay * (at[i].y * el.y);
      if (mover) {
        let f = mover_factors(on, q, n); if (!g_pf_ok) { continue; } odd |= g_pf_odd;
        for (var w = 0u; w < S_WORDS; w++) { V[w] += unpack4x8unorm(word(f, w)); }
      } else {
        let k = vis_cell(q, n); if (k < 0) { continue; }
        if (rest_n() > 0u && (g_need[vis_at(k, VIS_SMASK)] >> 31u) == 0u) { continue; }
        odd |= odd_probe(k) & g_lm.on;
        for (var w = 0u; w < S_WORDS; w++) { V[w] += unpack4x8unorm(g_need[vis_at(k, 4 + i32(w))]); }
      }
      got += 1.;
    }
    g_pf_ok = got > 0.;
    var F = Words(); for (var w = 0u; w < S_WORDS; w++) { set_word(&F, w, pack4x8unorm(V[w] / max(got, 1.))); }
    g_vis_in = F;
  }
  // (a light whose factor the probes can't tell is marched)
  var lit = ALL_LIGHTS; let stored = !mover && g_hit_stored && g_pf_ok;
  if (stored) {
    var edge = 0u; if (g_hit_sharp > 0.) { edge = (partial_slots(g_vis_in) | odd) & ALL_SLOTS; }
    if (edge == 0u) { return HitLight(g_pf_ed, g_pf_irr); }
    g_vis_use = ALL_LIGHTS & ~edge; lit = lit_slots(g_vis_in) | edge; g_sh_w = min(g_hit_r, .5 * lvx.c[i32(ring_pick(p).x) * nls()].x);
    g_sh_ref = dot(g_pf_ed + g_pf_irr, vec3f(.2126, .7152, .0722));
  } else if (g_pf_ok) { g_vis_use = ALL_LIGHTS & ~odd; lit = lit_slots(g_vis_in) | odd; }
  let R = direct_light_m(p, n, SH_LIFT, lit);
  g_vis_use = 0u; g_sh_w = 0.;
  if (stored) { return HitLight(mix(g_pf_ed, R, g_hit_sharp), g_pf_irr); }
  return HitLight(R, g_pf_irr);
}
// every light's shadow factor at ro (normal n) interpolated from the probes, packed as g_vis_in (hit_light), by the slots of
// g_lm, which the caller sets (g_pf_odd: those not known);
// g_pf_ok: some probe covered it
var<private> g_pf_ok: bool = false;
fn probe_factors(ro: vec3f, n: vec3f) -> Words { return probe_read(ro, n, true, false, false, false); }
// probe_read's irradiance (with `irr`), and with g_hit_stored the probes' stored direct light (VIS_EDIR)
var<private> g_pf_irr: vec3f; var<private> g_pf_miss: f32;
var<private> g_pf_ed: vec3f;
// With `vis` the lights' shadow factors at ro (normal n) from the probes (probe_factors); with `irr` the irradiance
// there (g_pf_irr). Both read the ring stack ring_pick selects and, across its band, the next one (weight rp.y).
// Irradiance: in stack j the level L - j (clamped to the stack), blended to the next level by the fraction, for the LOD
// spacing level L (base: L = 0, every stack's level 0). Of a level, every probe in front of the surface keeps its
// trilinear weight (probe_w): the share its normal agrees with n (nd²) reads its cosine irradiance, the rest its L1-SH
// irradiance at n. So the estimate stays a full trilinear interpolation where few probes face the surface (the
// underside of an object resting on another, whose cells' probes face the floor or the room), instead of the facing
// few, renormalised, each taking over a cell. With `see` a probe counts only where p sees it (a ray).
// Where a level's weights vanish: L1-SH irradiance from it and the coarser levels (`coarser`) covering p, finest first,
// each taking the share its trilinear weight over the probes on the surface's side (probe_side) covers, up to .15. A
// point no probe of any level is on the same side of (the outside of a closed shell) gets none.
// Shadow factors: a stack's levels are read finest first, up the coarser chain until covered, each taking the share its
// weight covers, with the irradiance weights (probe_w: a probe's
// factor of a light below its own surface's horizon is that surface's shadow, which a point facing elsewhere lacks).
// Where none of them faces the point's way (nd = 0 for all: edges, undersides, small parts), a second tier weighs each
// probe by its trilinear weight alone, among those that see the point: in front of the point's surface plane and the
// point in front of the probe's (probe_side, both ways, at the stack's base spacing, so never across a wall).
// Only probes whose cache is current count (light_vis.wgsl vis_need), and every
// probe read is stamped (vis_at(k, 3), every VIS_HOLD / 2 frames: fewer writes) so light_vis keeps it current.
// A stack's finest level is the first both read where the point lies within its LOD range (or with base): there one
// read of its 8 probes serves both.
// Every read is a pass of one loop over (stack, job, level), with one call site of the probe's weights and data (GPU
// compilers inline every call). Jobs: PR_LO, PR_HI the irradiance's two levels, PR_VIS the factors, PR_TIER2 their
// second tier (after both stacks').
const PR_LO: i32 = 0; const PR_HI: i32 = 1; const PR_VIS: i32 = 2; const PR_TIER2: i32 = 3;
fn probe_read(ro: vec3f, n: vec3f, vis: bool, irr: bool, base: bool, see: bool) -> Words {
  g_pf_ok = false; g_pf_irr = vec3f(0.); g_pf_miss = 0.; g_pf_odd = 0u;
  var rp = ring_pick(ro); if (g_read.z >= 0.) { rp = vec2f(rp.x + select(0., 1., g_read.z < rp.y), 0.); }
  var Lq = 0.; if (irr && !base) { Lq = lod_level(ro); }
  var V = array<vec4f, VIS_ACC>(); var cov = 0.; var Eb = vec3f(0.);
  var t = 0; var job = select(PR_VIS, PR_LO, irr);
  var lv = -1;                                        // the level read (-1: the job starts)
  var w = 0.;                                         // the job's weight
  var rv = 1.; var v0 = i32(rp.x) * nls();            // the factors' uncovered share of the stack, their next level
  var fb = false; var rf = 1.; var Ef = vec3f(0.);    // the irradiance's SH fallback: its uncovered share and sum
  loop {
    let j0 = i32(rp.x) + t; let e0 = j0 * nls();
    let wt = select(1. - rp.y, rp.y, t == 1);
    if (lv < 0) {
      if (irr && job < PR_VIS) {
        let top = stack_top(e0); let lo = clamp(Lq - f32(j0), 0., f32(top - e0)); let la = i32(lo); let fr = lo - f32(la);
        w = select(select(1. - rp.y, 1., rp.y <= .001), rp.y, t == 1) * select(select(1. - fr, 1., fr <= .001), fr, job == PR_HI);
        if (!(t == 1 && rp.y <= .001) && !(job == PR_HI && fr <= .001)) { lv = min(e0 + la + job, top); }
      } else if (vis && wt > 0. && rv > 0.) { lv = v0; }
    }
    if (lv >= 0) {
      let i_on = irr && job < PR_VIS;
      let v_on = vis && (job >= PR_VIS || (job == PR_LO && !fb && lv == e0 && wt > 0.));
      var acc = array<vec4f, VIS_ACC>(); var vs = vec2f(0.);
      var A = vec3f(0.); var ws = 0.; var wr = 0.; var wy = 0.;
      for (var j = 0; j < 8; j++) {
        let q = probe_w(lv, ro, n, j, i_on); if (q.k < 0) { continue; }
        if (v_on) { vis_probe(q, lv, ro, n, select(0, 1, job == PR_TIER2), &acc, &vs); }
        if (i_on) {
          // its cosine weight and its SH weight
          var wc = q.w; var wu = q.f - q.w;
          if (fb) { wc = 0.; wu = q.tri * probe_side(lv, g_pn[q.k].xyz, ro, n); }
          else {
            if (see && q.f > 0.) {
              let a = ro + n * .02; let dv = g_pn[q.k].xyz - a; let l = length(dv);
              if (l > .02 && trace(a, dv / l, 0., l - .01) >= 0.) { wc = 0.; wu = 0.; }
            }
            wr += wc + wu; wc += 1e-4 * q.f;
            A += wc * probe_cos(q.k);
          }
          if (wu > 0.) { A += wu * sh_irr(q.k, n); }
          ws += wc + max(wu, 0.); wy += (wc + max(wu, 0.)) * q.y;
        }
      }
      if (v_on) { vis_level_end(acc, vs, wt, &rv, &V); v0 = coarser(lv); }
      if (i_on) {
        if (!fb) {
          let c = min(wr / g_read.x, 1.) * level_in(ws, wy);
          if (ws > 0.) { Eb += (w * c / ws) * A; }
          if (c < 1.) { fb = true; w *= 1. - c; rf = 1.; Ef = vec3f(0.); continue; }
          lv = -1;
        } else {
          if (ws > 0.) { let a = rf * min(ws / g_read.y, 1.) * level_in(ws, wy); Ef += (a / ws) * A; rf -= a; }
          lv = select(-1, coarser(lv), rf > 0.);
          if (lv < 0) { fb = false; if (rf < 1.) { Eb += (w / (1. - rf)) * Ef; } else { g_pf_miss += w; } }
        }
      } else { lv = select(-1, v0, rv > 0.); }
      if (lv >= 0) { continue; }
    }
    // the next job, of the stack or of the next one
    if (job < PR_VIS) { job++; continue; }
    if (vis) { cov += wt * (1. - rv); }
    rv = 1.; v0 = (j0 + 1) * nls();
    if (t == 0) { t = 1; if (job == PR_VIS) { job = select(PR_VIS, PR_LO, irr); } continue; }
    // the second tier only where the first covered nothing
    if (job == PR_TIER2 || !vis || cov > 0.) { break; }
    job = PR_TIER2; t = 0; v0 = i32(rp.x) * nls();
  }
  g_pf_irr = Eb;
  var f = Words();
  if (!vis || cov <= 0.) { return f; }
  g_pf_ok = true; vis_rest(&V, cov);
  for (var i = 0u; i < S_WORDS; i++) { set_word(&f, i, pack4x8unorm(V[i] / cov)); }
  g_pf_ed = V[S_WORDS].rgb / cov;
  return f;
}

// Texel c of the r x r radiance map at base (a is not radiance: rad_unpack).
fn rad_texel(base: i32, r: i32, c: vec2i) -> vec4f { return rad_unpack(g_rad[base + c.y * r + c.x]); }
// Texel c of an r x r octahedral map, c up to one texel past its edges: the texel across the edge in direction. The
// map's edges fold onto themselves (the lower hemisphere's planes x = 0 and y = 0), mirrored about each edge's middle,
// and its corners meet at the -z pole.
fn oct_wrap(c: vec2i, r: i32) -> vec2i {
  var q = c;
  if (q.x < 0 || q.x >= r) { q = vec2i(select(2 * r - 1 - q.x, -1 - q.x, q.x < 0), r - 1 - q.y); }
  if (q.y < 0 || q.y >= r) { q = vec2i(r - 1 - q.x, select(2 * r - 1 - q.y, -1 - q.y, q.y < 0)); }
  return q;
}
// Radiance from level lv around dir at p (the specular lobe beyond the level's start t0): rgb = merged radiance
// [t0, inf). In direction, the probe's r x r map is reconstructed with the quadratic B-spline over the 3 x 3 texels
// around dir (continued across the map's edges, oct_wrap): smooth (C1) in dir, where bilinear interpolation of texels
// as wide as the lobe shows the texel grid as star-shaped isolines at every high-contrast edge. In space, trilinear
// over the 8 probes of p's cell on the surface's side (probe_side) weighted by normal similarity (n: the surface's
// normal). a: the share of it that the level gives (its rgb is of that share): 1, or 0 where it has no probe on that
// side, or between while they come in (probe_in).
fn rad_level(lv: i32, p: vec3f, n: vec3f, dir: vec3f) -> vec4f {
  let A = lvx.a[lv]; let r = A.x; let rf = f32(r);
  let u = (oct_enc(dir) * .5 + .5) * rf; let c = vec2i(floor(u)); let x = u - floor(u) - .5;
  let wx = vec3f(.5 * (.5 - x.x) * (.5 - x.x), .75 - x.x * x.x, .5 * (.5 + x.x) * (.5 + x.x));
  let wy = vec3f(.5 * (.5 - x.y) * (.5 - x.y), .75 - x.y * x.y, .5 * (.5 + x.y) * (.5 + x.y));
  let g = (p - lvx.d[lv].xyz) / lvx.c[lv].x - .5; let b = vec3i(floor(g)); let f = g - floor(g);
  var acc = vec3f(0.); var ws = 0.; var yet = 0.;
  for (var j = 0; j < 8; j++) {
    let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
    let gk = cell_probe(lv, b + o); if (gk < 0) { continue; }
    let a = probe_state(gk); if (a == MARK_DARK) { continue; }   // (no light yet)
    let base = A.y + (gk - A.z) * r * r;
    let tw = mix(1. - f, f, vec3f(o)); let tri = tw.x * tw.y * tw.z;
    let nd = max(dot(n, g_pn[lvl.num.y + gk].xyz), 0.);
    let came = probe_in(a, gk);
    let w = came * (tri * probe_side(lv, g_pn[gk].xyz, p, n) * (nd * nd + 1e-4));
    var s = vec3f(0.);
    for (var k = 0; k < 9; k++) {
      let e = vec2i(k % 3, k / 3);
      s += wx[e.x] * wy[e.y] * rad_texel(base, r, oct_wrap(c + e - 1, r)).rgb;
    }
    acc += w * s; ws += w; yet += w * (1. - came);
  }
  return select(vec4f(0.), level_in(ws, yet) * vec4f(acc / ws, 1.), ws > 0.);
}
// ---- near trace support ---------------------------------------------------------------------------------------
// Level whose merged radiance [start_lv, inf) completes the viewer's per-pixel trace over [0, start_lv).
// Level lmin (normally 1) of stack j; with LOD at least the finest level kept at p.
fn near_level_j(j: i32, p: vec3f, lmin: i32) -> i32 {
  let b = j * nls();
  return b + clamp(max(i32(lod_level(p)) - j, lmin), 1, max(stack_top(b) - b, 1));
}
// Near levels at p: (stack ring_pick's level, the next stack's level, the next stack's weight); across the band both
// are traced and crossfaded, over the whole band: this is the diffuse light the eye sees, where two stacks' light differs a
// little and a narrow crossfade shows as an edge.
struct NearLv { a: i32, b: i32, w: f32 }
fn near_levels(p: vec3f, lmin: i32) -> NearLv {
  let rp = ring_fade(p, 0.); let j = i32(rp.x);
  let a = near_level_j(j, p, lmin);
  if (rp.y <= .001) { return NearLv(a, a, 0.); }
  return NearLv(a, near_level_j(j + 1, p, lmin), rp.y);
}
fn near_level_start(lv: i32) -> f32 { return lvx.c[lv].y; }
fn rad_bilin(base: i32, r: i32, uv0: vec2f) -> vec3f {
  let uv = uv0 - .5; let i0 = vec2i(floor(uv)); let fu = uv - floor(uv); let i1 = min(i0 + 1, vec2i(r - 1));
  return mix(mix(rad_texel(base, r, i0), rad_texel(base, r, vec2i(i1.x, i0.y)), fu.x),
             mix(rad_texel(base, r, vec2i(i0.x, i1.y)), rad_texel(base, r, i1), fu.x), fu.y).rgb;
}
// Probe weights of the near field's merged radiance (near_open, rad_level_sum_uv): the irradiance weights (probe_w)
// where they reach a tenth of the trilinear weight of the cell's probes (some corners have none at the scene bounds),
// fading below that to the trilinear weight of the probes in front of the surface (probe_w's f). Those
// see what lies beyond the near field from p's side; where there are none (an outward face over open space, the
// outside of a closed shell) the merged radiance is 0. near_mix combines the two normalised sums (wt: the trilinear sum).
struct NearW { k: i32, wa: f32, wb: f32, tri: f32, y: f32 }
var<private> g_near_side: array<f32, 8>;   // near_open: how far each probe of the cell is on p's side of the walls
fn near_w(lv: i32, p: vec3f, n: vec3f, j: i32) -> NearW {
  let q = probe_w(lv, p, n, j, true); if (q.k < 0) { return NearW(-1, 0., 0., 0., 0.); }
  return NearW(q.k, q.w, q.f, q.tri, q.y);
}
// Coverage of the near field's probe terms: their weight over a tenth of the cell's trilinear weight (at most 1), and
// less while the probes come in (level_in). Below
// full coverage (an outward face over open space, few probes on the surface's side) the viewer blends the near
// estimate toward irr_at, whose irradiance has its own fallback (near_indirect).
fn near_cov(wa: f32, wb: f32, wt: f32) -> f32 { return select(0., min((wa + wb) / (.1 * wt), 1.), wt > 0.); }
fn near_mix(aa: vec3f, wa: f32, ab: vec3f, wb: f32, wt: f32) -> vec3f {
  let a = select(0., min(wa / (.1 * wt), 1.), wt > 0.);
  return select(vec3f(0.), a * aa / wa, wa > 0.) + select(vec3f(0.), (1. - a) * ab / wb, wb > 0.);
}
// Sum of level lv's merged radiance at p (normal n) over the view near trace's selected rays (bitmask sel, i < nd <=
// 16; their octahedral uv by pointer, clamped to the map's texel centres), with the near field's probe weights.
var<private> g_near_c: array<vec4f, 4>;   // the shares of the near trace's rays that are covered
fn rad_level_sum_uv(lv: i32, p: vec3f, n: vec3f, uv: ptr<function, array<vec2f, 16>>, sel: u32, nd: i32) -> vec3f {
  let A = lvx.a[lv]; let r = A.x;
  var aa = vec3f(0.); var wa = 0.; var ab = vec3f(0.); var wb = 0.; var wt = 0.;
  for (var j = 0; j < 8; j++) {
    var q = near_w(lv, p, n, j); let gk = q.k; if (gk < 0) { continue; }
    q.wa *= g_near_side[j]; q.wb *= g_near_side[j];
    wt += q.tri; if (q.wa + q.wb <= 0.) { continue; }
    let base = A.y + (gk - A.z) * r * r;
    var s = vec3f(0.);
    for (var i = 0; i < nd; i++) { if ((sel & (1u << u32(i))) != 0u) { s += g_near_c[i >> 2u][i & 3] * rad_bilin(base, r, (*uv)[i]); } }
    aa += q.wa * s; wa += q.wa; ab += q.wb * s; wb += q.wb;
  }
  return near_mix(aa, wa, ab, wb, wt);
}
// Irradiance at p (normal n) from level lv's merged radiance alone, as if nothing were nearer than its start: the
// expectation of the near trace's merged term when every ray misses, with the same probe weights. Each probe gives its
// merged-only cosine irradiance about its own normal (pd_w), carried to n by the ratio of its L1-SH
// irradiance at n to that at its normal (exact where the normals agree, never negative). c: the share of the cell's
// trilinear weight whose probes face the surface; cov: the probes' coverage.
// walls: how much stands near p (0 to 1). By as much a probe counts by the field at three points on the way to it, so not
// where one lies inside a wall, deeper than the field's cells at p can misplace a surface (g_near_side, which
// rad_level_sum_uv at the same p takes over): a cell can reach the next room.
struct NearOpen { E: vec3f, c: f32, cov: f32 }
fn near_open(lv: i32, p: vec3f, n: vec3f, walls: f32) -> NearOpen {
  var aa = vec3f(0.); var wa = 0.; var ab = vec3f(0.); var wb = 0.; var wt = 0.; var wy = 0.;
  var b = frame.bias; if (walls > 0.) { var sp = vec3f(0.); b = max(b, march_skip(march_level(p, p, n, 0., false, &sp)) / 1.4); }
  for (var j = 0; j < 8; j++) {
    var q = near_w(lv, p, n, j); let gk = q.k; if (gk < 0) { continue; }
    g_near_side[j] = 1.;
    if (walls > 0. && q.wa + q.wb > 0.) {
      let v = g_pn[gk].xyz - p; var e = 1e9;
      for (var i = 0; i < 3; i++) {   // the middle first: as far from everything as from the other two, it answers for them
        e = min(e, map_d(p + v * array<f32, 3>(.5, .25, .75)[i]));
        if (e < -1.5 * b || e > .25 * length(v)) { break; }
      }
      g_near_side[j] = mix(1., smoothstep(-1.5 * b, -.5 * b, e), walls);
    }
    q.wa *= g_near_side[j]; q.wb *= g_near_side[j];
    wt += q.tri; if (q.wa + q.wb <= 0.) { continue; }
    let pn = g_pn[lvl.num.y + gk].xyz;
    let qx = g_irr[gk * 5 + 2]; let qy = g_irr[gk * 5 + 3]; let qz = g_irr[gk * 5 + 4]; let t = probe_ease(gk);
    let s0 = pd_at(g_irr[gk * 5 + 1], t); let sx = pd_at(qx, t); let sy = pd_at(qy, t); let sz = pd_at(qz, t);
    let Sn = sh_eval(s0, sx, sy, sz, n); let Sp = sh_eval(s0, sx, sy, sz, pn);
    let e = vec3f(pd_w(qx, t), pd_w(qy, t), pd_w(qz, t)) * (Sn + 1e-6) / (Sp + 1e-6);
    aa += q.wa * e; wa += q.wa; ab += q.wb * e; wb += q.wb; wy += (q.wa + q.wb) * q.y;
  }
  return NearOpen(near_mix(aa, wa, ab, wb, wt), select(0., wa / wt, wt > 0.), near_cov(wa, wb, wt) * level_in(wa + wb, wy));
}

// MOVER_STUB: no mover's light where the mover probes aren't bound; the viewer and the passes with ray hits swap in
// shaders/mover_lookup.wgsl (movers.rs).
const MV_FIND: i32 = -2;
struct MoverE { e: vec3f, w: f32 }
fn mover_light(p: vec3f, n: vec3f, on: i32, known: bool) -> MoverE { return MoverE(vec3f(0.), 0.); }
fn hit_mover(f: FieldAt, p: vec3f) -> i32 { return -1; }
fn mover_factors(m: i32, p: vec3f, n: vec3f) -> Words { g_pf_ok = false; return Words(); }
