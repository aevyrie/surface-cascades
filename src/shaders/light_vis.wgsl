// Light visibility cache (lookup.wgsl vis_word): one thread per level-0 probe with work (scan, main) proves, from the static distance
// field, which lights no point x within rho = VIS_RHO spacings of the probe can see. soft_shadow returns 0 when its
// segment from x toward the light's centre has a sample deeper inside solid (not a direct light) than the cone's
// radius tan_a t there. The march never steps past a zero of the distance, and inside solid steps by the depth (at
// most .03), so a point of the segment at depth >= 2 tan_a t (+ .06) puts a sample at depth >= tan_a t: its run's
// samples straddle the point within half that depth, or one of them, before it, is that deep. The march stops short
// of the centre: by the sphere's radius, or for a rectangle by direct_light's `clear`, at most REACH below. (It
// starts .01 off the surface along the normal, aiming from the surface point: VIS_OFF absorbs that.) So a light is
// blocked for the whole ball when every such segment crosses a region that deep:
// - find a solid run along the axis from the probe toward the light (between the ball and the light's sphere),
//   with the surface normal where the axis enters it, and its deepest point;
// - every segment from the ball crosses the plane through that point (normal: the entry normal) inside the image
//   of the disk of radius rho' (the ball's shadow along the segments) on that plane;
// - sample the disk on a grid of spacing h: every point of the plane image lies within e = h/√2 · stretch of a
//   sample's image, so samples at least e + 2.5 tan_c (s + 2 rho + .05) + .06 deep in solid cover it, where tan_c
//   bounds the cone's tan_a over the ball and s + 2 rho + .05 the march's t at the crossing.
// A probe is tested once, then again after a light moves if a visible pixel read it within VIS_HOLD frames (lod.rs
// HOLD); without LOD stamps every probe is. A light only moves in a test's favour by being retested, never by a
// stale bit: lookup.wgsl drops bits tested before the light last moved. A light out of the ball's reach (below
// LIGHT_CUT everywhere in it, vis_unreached) gets its bit without the test, so a moving light's retests stay near it.
// Shadow factors (probe-ray hits, lookup.wgsl hit_light): every probe's soft shadow toward each light, from its
// position, below its surface's horizon too (direct_light_m with g_vis_all), movers included, for probes read at
// hits within VIS_HOLD frames, the static and the dynamic lights apart (solver.rs vis_stamps): a moving light costs a
// refresh of its own factor, every VIS_PERIOD frames, and a static light's factor is marched when a probe comes to be read, and again
// when a moving object moves within reach of its cones (vis_need). A mover's own probes (movers.rs) keep factors the same
// way, for hits on the mover, marched again every VIS_PERIOD frames while it moves. Where at a full refresh the moving objects that occlude are proved clear of its cones (vis_clear), its march reads the static field only: the factor then depends
// only on the probe's slot, the light and the static field, none of which changed while the cache stays current, so a
// factor marched that way (bit i of vis_at(k, VIS_STATIC)) is kept as long as they stay clear, and marched again only once
// one comes within reach. While no moving geometry changed since a probe's last refresh (frame.static_lights.y, the
// frame of the last change, at most its stamp) and its static lights are current, every static light's factor still
// holds, static-only or marched with the moving objects: the refresh keeps them all and only advances its stamp. A
// factor marched with the moving objects is marched in two parts, the static field's kept (see the march below).
const VIS_N: i32 = 7;             // grid samples per side of the disk
const VIS_FILL: u32 = 8u;         // probes never tested are first tested over this many frames
const VIS_OFF: f32 = .015;

fn vis_dist(q: vec3f) -> f32 { return shadow_static_d(q); }
fn vis_normal(q: vec3f) -> vec3f {
  var g = vec3f(0.);
  for (var i = 0; i < 6; i++) {   // (one call site: compilers inline every call)
    let ax = select(vec3f(0.), vec3f(1.), vec3i(i >> 1u) == vec3i(0, 1, 2)); let s = select(1., -1., (i & 1) == 1);
    g += ax * (s * vis_dist(q + ax * (s * .01)));
  }
  return normalize(g + vec3f(1e-9));
}
// every segment from the ball (P, rho) toward the light (centre c and radius R, or direction l for the sun) crosses
// solid at the plane through m with normal nrm
fn vis_plane(P: vec3f, rho: f32, rp: f32, l: vec3f, sun: bool, c: vec3f, R: f32, m: vec3f, nrm: vec3f, tan_c: f32) -> bool {
  let ca = abs(dot(nrm, l)) - select(rho / length(c - P), 0., sun);   // lowest cosine over the segments
  if (ca < .25) { return false; }
  let h = 2. * rp / f32(VIS_N - 1);
  let e = 1.25 * h * .7072 / ca + VIS_OFF;
  let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(l.y) > .9);
  let e1 = normalize(cross(l, up)); let e2 = cross(l, e1);
  let sl = max(start_skip(P), .02);
  // one loop without returns inside it, each condition stated as what the proof needs (a NaN proves nothing)
  var ok = true;
  for (var i = 0; i < VIS_N * VIS_N; i++) {
    if (!ok) { break; }
    let u = vec2f(f32(i / VIS_N), f32(i % VIS_N)) * h - rp;
    if (length(u) > rp + h * .7072) { continue; }
    let x = P + e1 * u.x + e2 * u.y;
    let dir = select(normalize(c - x), l, sun);
    let den = dot(nrm, dir);
    let s = dot(nrm, m - x) / den; let q = x + dir * s;
    // the crossing lies ahead of every point of the ball, past the stretch its ray may skip (start_skip), and short of the
    // light's sphere (the sun: of the rays' end, R from P)
    ok = abs(den) >= .2 && s * dot(dir, l) >= rho + e + sl;
    ok = ok && select(length(c - q) >= R + e + .02, s <= R - 2. * rho - e, sun);
    if (ok) { ok = vis_dist(q) <= -(e + 2.5 * tan_c * (s + 2. * rho + .05) + .06); }
    if (ok && static_lights()) { ok = !is_direct_light(shadow_static_id(q)); }
  }
  return ok;
}
// light slot i (common.wgsl N_SLOTS) blocked for every point within rho of P
fn vis_test(P: vec3f, rho: f32, i: u32) -> bool {
  let sun = i == 8u;
  var l: vec3f; var D = 0.; var R = 0.; var c = vec3f(0.); var tan_c = .02;
  if (sun) {
    if (dot(frame.sun_col.xyz, frame.sun_col.xyz) <= 0.) { return false; }
    l = normalize(frame.sun_dir.xyz); D = sun_end(P, l, -rho);
  } else if (i < 8u) {
    c = frame.light_pos_r[i].xyz; R = frame.light_pos_r[i].w; D = length(c - P); l = (c - P) / max(D, 1e-6);
    tan_c = R / sqrt(max((D - rho) * (D - rho) - R * R, 1e-6));
  } else {
    let j = 4u * (i - 9u); let e1 = frame.rects[j + 1u].xyz; let e2 = frame.rects[j + 2u].xyz;
    c = frame.rects[j].xyz + .5 * (e1 + e2); D = length(c - P); l = (c - P) / max(D, 1e-6);
    // the largest `clear` of a point in the ball (direct_light: re / max(|cos|, .1), at most half its distance)
    let a = cross(e1, e2); let la = length(a); let re = sqrt(la / PI);
    tan_c = rect_long(e1, e2) / max(D - rho, 1e-6);   // pixels read the proof too
    R = min(re / max(abs(dot(l, a)) / la - rho / max(D, 1e-6), .1), .5 * (D + rho));
  }
  if (D <= rho + R + .05) { return false; }
  tan_c = max(tan_c, .004);
  let rp = select(rho * D / sqrt(D * D - rho * rho), rho, sun);
  var t = rho + .02; var inside = false; var nrm = vec3f(0.); var m = vec3f(0.); var deep = 0.; var runs = 0;
  var blocked = false;
  for (var k = 0; k <= 128; k++) {
    let end = k == 128 || t >= D - R - .02;
    let q = P + l * t; var d = 0.; if (!end) { d = vis_dist(q); }
    if (d < 0.) {
      if (!inside) { inside = true; nrm = vis_normal(q); deep = 0.; }
      if (d < deep) { deep = d; m = q; }
      t += max(-d, .01);
      continue;
    }
    // a run ended, or the march did inside one
    if (inside) {
      inside = false; runs++;
      blocked = vis_plane(P, rho, rp, l, sun, c, select(R, D, sun), m, nrm, tan_c);
    }
    if (blocked || end || runs >= 3) { break; }
    t += max(d, .01);
  }
  return blocked;
}

// light slot i (sphere lights and rectangles) gives every point within rho of P less than LIGHT_CUT irradiance, so
// direct_light drops it there anyway: an upper bound, the light's whole area facing a point at its nearest distance
fn vis_unreached(P: vec3f, rho: f32, i: u32) -> bool {
  let Y = vec3f(.2126, .7152, .0722);
  if (i < 8u) {
    let R = frame.light_pos_r[i].w; let d = length(frame.light_pos_r[i].xyz - P) - rho;
    return d > R && dot(frame.light_col[i].xyz, Y) * PI * R * R / (d * d) < LIGHT_CUT;
  }
  if (i < 9u) { return false; }
  let j = 4u * (i - 9u); let e1 = frame.rects[j + 1u].xyz; let e2 = frame.rects[j + 2u].xyz;
  let d = length(frame.rects[j].xyz + .5 * (e1 + e2) - P) - rho - .5 * length(e1 + e2);
  return d > 0. && dot(frame.rects[j + 3u].xyz, Y) * length(cross(e1, e2)) / (d * d) < LIGHT_CUT;
}
// No moving object that occludes (scene_dynamic without the moving direct lights, which the march steps through:
// sdf_movers_solid) comes within kt + .01 of the axis of light i's shadow march from probe P (normal nrm), t in
// [0, tmax], with the axis, tmax and tan_a of direct_light_m: k = VIS_CONE tan_a + .004 covers the cone
// (radius max(tan_a, .004) t), the sub-cones (axis .49 tan_a t off, radius max(.675 tan_a, .004) t) and their lateral
// samples. The dynamic distance D at an axis point clears the axis up to (D - kt - .01) / (1 + k) further
// (1-Lipschitz); a march not through within VIS_CLEAR_STEPS such steps reads the moving objects too.
const VIS_CONE: f32 = 1.2;
const VIS_CLEAR_STEPS: i32 = 12;
// the axis of light i's shadow march from probe P (normal nrm): start, direction, length, and the slope k of the
// radius k t + .01 that holds the march's cones
struct VisCone { ro: vec3f, l: vec3f, tmax: f32, k: f32 }
fn vis_cone(P: vec3f, nrm: vec3f, i: u32) -> VisCone {
  let ro = P + nrm * SH_LIFT;
  var l: vec3f; var tmax: f32; var tan_a: f32;
  if (i == 8u) {
    l = normalize(frame.sun_dir.xyz); tmax = sun_end(ro, l, 0.); tan_a = frame.sun_ext.x;
  } else if (i < 8u) {
    let c = frame.light_pos_r[i].xyz; let R = frame.light_pos_r[i].w;
    let sin_a = min(R / max(length(c - P), 1e-3), .999);
    let lr = c - ro; let Dr = length(lr); l = lr / Dr;
    tmax = max(Dr - R, .01); tan_a = sin_a / sqrt(1. - sin_a * sin_a);
  } else {
    let j = 4u * (i - 9u); let e1 = frame.rects[j + 1u].xyz; let e2 = frame.rects[j + 2u].xyz;
    let lv = frame.rects[j].xyz + .5 * (e1 + e2) - ro; let D = length(lv); l = lv / D;
    let a = cross(e1, e2); let la = length(a); let re = sqrt(la / PI);
    tmax = D - min(re / max(abs(dot(l, a)) / la, .1), .5 * D); tan_a = re / D;
  }
  return VisCone(ro, l, tmax, VIS_CONE * tan_a + .004);
}
fn vis_clear(P: vec3f, nrm: vec3f, i: u32) -> bool {
  let cn = vis_cone(P, nrm, i);
  var t = 0.; var clear = false;
  sdf_movers_solid = true;
  for (var s = 0; s < VIS_CLEAR_STEPS; s++) {
    let D = shadow_dyn(cn.ro + cn.l * t).x - (cn.k * t + .01);
    if (D <= 0.) { break; }
    t += D / (1. + cn.k);
    if (t >= cn.tmax) { clear = true; break; }
  }
  sdf_movers_solid = false;
  return clear;
}
// Whether a moving object that occludes moved within reach of light i's cones from P since the last frame: then the
// factor changes now, whatever the last refresh found. Each mover that moved carries a bound on how far any of its
// points moved (su.mv[5j + 4].w, clipmap.rs): its bounding sphere grown by it holds it at both poses, and the march's
// cones lie within k tmax + .01 of the axis.
fn vis_moved_reach(P: vec3f, nrm: vec3f, i: u32) -> bool {
  let cn = vis_cone(P, nrm, i);
  for (var j = 0u; j < su.mv_n.x; j++) {
    let M = su.mv[5u * j + 4u];
    if (M.w <= 0. || M.z != 0.) { continue; }
    let S = su.mv[5u * j + 3u];
    if (S.w < 0.) { return true; }   // turned off: where it was is not kept
    let t = clamp(dot(S.xyz - cn.ro, cn.l), 0., cn.tmax);
    if (length(cn.ro + cn.l * t - S.xyz) - S.w - M.w < cn.k * cn.tmax + .01) { return true; }
  }
  return false;
}
// any moving object that occludes moved since the last frame
fn movers_moved() -> bool {
  for (var j = 0u; j < su.mv_n.x; j++) { let M = su.mv[5u * j + 4u]; if (M.w > 0. && M.z == 0.) { return true; } }
  return false;
}
// frame light i last moved
fn vis_moved(i: u32) -> u32 {
  if (i < 8u) { return u32(frame.light_col[i].w); }
  if (i == 8u) { return u32(frame.sun_dir.w); }
  return u32(frame.rects[4u * (i - 9u) + 3u].w);
}

// The frame's work, listed by `scan`: marches, one per light whose factor a probe has marched, and the probes with work.
// `main` runs over both, one thread each: over the marches, then over the probes, which take in their marches' factors
// (one light a thread: a probe's lights marched in turn made the pass as long as the longest probe's sum, however few
// probes there were). Per dispatch (mode 0 the marches, 1 the probes) its size, the entries' count and the first word of
// them in vq (solver.rs clears x and n before the scan).
struct VisArgs { x: u32, y: u32, z: u32, n: u32, mode: u32, at: u32 }
struct VisCount { x: atomic<u32>, y: u32, z: u32, n: atomic<u32>, mode: u32, at: u32, _p: array<u32, 58> }
@group(1) @binding(0) var<storage, read_write> vq_n: array<VisCount, 2>;
@group(1) @binding(1) var<storage, read_write> vq: array<u32>;
@group(1) @binding(2) var<uniform> va: VisArgs;
// A march: its probe (VJ_K), its light, and of its probe's need whether the light is dynamic, whether the probe's
// kept factors are current and whether this is a full refresh; its thread writes the result over it: the light's
// factor and its static-only one (8 bits each), which of them it marched, and whether the light was proved clear of the
// moving objects. A probe: VQ_P words, itself with its need's bits, its first march, its marches' lights (in order) and
// the lights whose blocked bits to test.
const VJ_K: u32 = 0xffffffu;
const VJ_DYN: u32 = 1u << 29u;
const VJ_CUR: u32 = 1u << 30u;
const VJ_DUE: u32 = 1u << 31u;
const VP_TRACKED: u32 = 1u << 28u;
const VP_HELD: u32 = 1u << 29u;
const VQ_P: u32 = 4u;
const VR_FAC: u32 = 1u << 16u;
const VR_STAT: u32 = 1u << 17u;
const VR_CLEAR: u32 = 1u << 18u;
// n more entries of dispatch m: the first one's index
fn vq_add(m: u32, n: u32) -> u32 {
  let i = atomicAdd(&vq_n[m].n, n);
  let g = (i + n + 63u) / 64u - (i + 63u) / 64u; if (g > 0u) { atomicAdd(&vq_n[m].x, g); }
  return i;
}

// Probe k's position and normal: a world probe's (0 .. lvl.num.y), then a mover probe's at the mover's pose this frame.
// ok false: a free ring slot (no normal: it keeps the words of the probe it last held, ring_reset.wgsl), or a mover
// probe no hit reads (a mover switched off, a level it isn't read at, a buried probe). mv: its mover, -1 for the world's.
struct VisProbe { P: vec3f, nrm: vec3f, mv: i32, ok: bool }
fn vis_point(k: i32) -> VisProbe {
  if (k < lvl.num.y) {
    let nrm = g_pn[lvl.num.y + k].xyz;
    return VisProbe(g_pn[k].xyz, nrm, -1, dot(nrm, nrm) > 0.);
  }
  let i = k - lvl.num.y; let p = mv_loc(2 * i); let n = mv_loc(2 * i + 1); let m = i32(p.w + .5);
  let ok = mu.a.y != 0u && mu.info[m].y != 0 && i32(n.w + .5) == mv_lv(m) && mv_dat(i, 0).w <= .5;
  return VisProbe(mu.pos[m].xyz + mu.rot[m] * p.xyz, normalize(mu.rot[m] * n.xyz), m, ok);
}
// What probe k needs this frame:
// - stale: the lights whose blocked bits to test (base probes). Tested once, then again after a light moves if a visible
//   pixel read the probe recently.
// - m: the lights whose shadow factors to march, for probes read at probe-ray hits recently (hits don't read them without
//   direct light: read). The dynamic lights' (frame.num_rects.y) on the probe's turn (dyn), one frame in VIS_PERIOD, if
//   one moved since it last did, or at once where they are older than that; of those that reach a hit reading the
//   probe (dm; within two spacings: elsewhere hits drop the light before its factor). The static lights' when a moving object moved
//   within reach of their cones (sw): su.mv lists every motion, so for a probe checked last frame too (tracked) nothing
//   else changes a factor, and this frame's check keeps all of them current.
// - due: a full refresh, for a probe not checked last frame (new, or read again), or whose lights changed set (cur
//   false), or where geometry moves other than as su.mv lists (frame.static_lights.z). New probes spread it over
//   VIS_PERIOD frames, hits reading coarser levels meanwhile. The factors kept from before (cur) hold for the static
//   field at the probe's position, so a mover's probes keep none across a move or a gap: while it moves they are
//   refreshed in full, on their turn as the dynamic lights' factors.
struct VisNeed { stale: u32, dyn: bool, dm: u32, m: u32, sw: u32, due: bool, cur: bool, tracked: bool }
fn vis_static_light(i: u32) -> bool {
  return !((frame.num_rects.y & (1u << i)) != 0u || (i >= min(frame.num_lights, MAX_LIGHTS) && i < 8u) || i >= n_slots()
           || (i == 8u && !(dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.)));
}
fn vis_need(k: i32, q: VisProbe) -> VisNeed {
  var r = VisNeed(0u, false, 0u, 0u, 0u, false, false, false);
  let F = u32(frame.sun_col.w); let world = q.mv < 0;
  let recent = !(frame.lod2.x > 0.) || u32(frame.lod2.w) <= VIS_HOLD;
  if (k < lvx.st.z) {
    let st = g_need[vis_at(k, 0)];
    if (st == 0u) {
      if ((u32(k) + F) % VIS_FILL == 0u) { r.stale = ALL_SLOTS; }
    } else if (recent || g_need[4 * k] + VIS_HOLD >= u32(frame.lod2.w)) {
      for (var i = 0u; i < S_SLOTS; i++) { if (i < n_slots() && vis_moved(i) > st) { r.stale |= 1u << i; } }
    }
  }
  if (!((recent && world) || g_need[vis_at(k, 3)] + VIS_HOLD >= F) || frame.direct == 0u || (frame.direct & 8u) != 0u) { return r; }   // (8: the setting `skip`'s cache)
  let turn = (u32(k) + F) % VIS_PERIOD == 0u;
  let sf = g_need[vis_at(k, 1)]; let last = sf != 0u && sf + 1u >= F;
  r.cur = sf >= max(frame.num_rects.z, 1u);
  let old = !r.cur || sf + VIS_PERIOD <= F;
  if (!world) { r.cur = r.cur && last && (mu.a.w & (1u << u32(q.mv))) == 0u; }
  r.tracked = r.cur && last && frame.static_lights.z == 0u;
  r.due = !r.tracked && (turn || select(old, sf != 0u && !r.cur, world));
  // (sd = F: the scan listed it for them this frame)
  let sd = g_need[vis_at(k, 2)];
  r.dyn = sd == F || (sd < max(frame.num_rects.w, 1u) && (turn || sd + VIS_PERIOD <= F)) || (!world && r.due);
  if (r.dyn && frame.num_rects.y != 0u) {
    let s = select(mu.grid[max(q.mv, 0) * MAXML + mv_lv(max(q.mv, 0))].w, lvx.c[entry_of(min(k, lvl.num.y - 1))].x, world);
    for (var i = 0u; i < S_SLOTS; i++) { if ((frame.num_rects.y & (1u << i)) != 0u && !vis_unreached(q.P, 2. * s, i)) { r.dm |= 1u << i; } }
  }
  if (!r.due && r.cur && movers_moved()) {
    for (var i = 0u; i < S_SLOTS; i++) { if (vis_static_light(i) && vis_moved_reach(q.P, q.nrm, i)) { r.sw |= 1u << i; } }
  }
  r.m = r.dm | r.sw;
  return r;
}

// Base probe k's blocked bits of the lights `stale`, at the probe's own stack's spacing
fn vis_bits(k: i32, P: vec3f, stale: u32) {
  let n = min(frame.num_lights, MAX_LIGHTS); let ns = n_slots();   // (loops: S_SLOTS, unrolled)
  let w = g_need[4 * k + 3];
  let rho = VIS_RHO * lvx.c[entry_of(k)].x;
  var bits = 0u;
  for (var i = 0u; i < S_SLOTS; i++) {
    if ((i >= n && i < 8u) || i >= ns) { continue; }
    // keep a bit that is still current (its light didn't move since the last test)
    if ((stale & (1u << i)) == 0u) { bits |= w & (1u << i); continue; }
    if (vis_unreached(P, rho, i) || vis_test(P, rho, i)) { bits |= 1u << i; }
  }
  g_need[4 * k + 3] = bits;
  g_need[vis_at(k, 0)] = u32(frame.sun_col.w);
}

@compute @workgroup_size(64)
fn scan(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = i32(flat_id(gid, nwg));
  if (k >= lvl.num.y + lvl.a[0].y) { return; }
  let q = vis_point(k); if (!q.ok) { return; }
  let r = vis_need(k, q);
  let F = u32(frame.sun_col.w);
  if (r.dyn && frame.num_rects.y != 0u) { g_need[vis_at(k, 2)] = F; }
  // a full refresh takes every static light present, unless nothing moving changed since the last one: then every
  // factor holds as it is
  let held = r.due && r.cur && frame.static_lights.y <= g_need[vis_at(k, 1)];
  var m = r.m;
  if (r.due && !held) { for (var i = 0u; i < S_SLOTS; i++) { if (vis_static_light(i)) { m |= 1u << i; } } }
  if (r.stale == 0u && m == 0u && !r.due) {
    if (r.tracked) { g_need[vis_at(k, 1)] = F; }
    return;
  }
  let need = select(0u, VJ_CUR, r.cur) | select(0u, VJ_DUE, r.due);
  let j0 = vq_n[0].at + vq_add(0u, countOneBits(m));
  var j = j0;
  for (var i = 0u; i < S_SLOTS; i++) {
    if ((m & (1u << i)) == 0u) { continue; }
    vq[j] = u32(k) | (i << 24u) | need | select(0u, VJ_DYN, (r.dm & (1u << i)) != 0u); j++;
  }
  let p = vq_n[1].at + VQ_P * vq_add(1u, 1u);
  vq[p] = u32(k) | need | select(0u, VP_TRACKED, r.tracked) | select(0u, VP_HELD, held);
  vq[p + 1u] = j0; vq[p + 2u] = m; vq[p + 3u] = r.stale;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= va.n) { return; }
  let store = va.mode == 1u;
  let at = va.at + select(1u, VQ_P, store) * gid.x;
  let e = vq[at]; let k = i32(e & VJ_K); let q = vis_point(k); let P = q.P; let nrm = q.nrm;
  let cur = (e & VJ_CUR) != 0u; let due = (e & VJ_DUE) != 0u; let F = u32(frame.sun_col.w);
  // the lights marched on both fields or the static one (st), then on the moving objects alone (sp)
  var st = 0u; var sp = 0u; var out = 0u; var vs = 0.;
  if (store) {
    if (vq[at + 3u] != 0u) { vis_bits(k, P, vq[at + 3u]); }
    if ((e & VP_TRACKED) != 0u) { g_need[vis_at(k, 1)] = F; }
    let m = vq[at + 2u]; if (m == 0u && !due) { return; }
    // the marches' factors into the probe's words (a refresh's static lights marched on the static field only: ex) and
    // straight into g_vis_in (DXC loses them through a local array copied there: the stored light would lack the sun)
    let E = select(0u, g_need[vis_at(k, VIS_STATIC)], cur);
    var ex = 0u; if ((e & VP_HELD) != 0u) { for (var i = 0u; i < S_SLOTS; i++) { if (vis_static_light(i)) { ex |= E & (1u << i); } } }
    var SM = select(0u, g_need[vis_at(k, VIS_SMASK)], cur);
    var j = vq[at + 1u];
    for (var w = 0u; w < S_WORDS; w++) {
      var v = g_need[vis_at(k, 4 + i32(w))]; var s = g_need[vis_at(k, VIS_SFAC + i32(w))];
      for (var c = 0u; c < 4u; c++) {
        let b = (1u << (4u * w)) << c; if ((m & b) == 0u) { continue; }
        let r = vq[j]; j++; let sh = 8u * c;
        if ((r & VR_FAC) != 0u) { v = insertBits(v, r & 255u, sh, 8u); }
        if ((r & VR_STAT) != 0u) { s = insertBits(s, (r >> 8u) & 255u, sh, 8u); SM |= b; }
        if ((r & VR_CLEAR) != 0u) { ex |= b; }
      }
      g_need[vis_at(k, 4 + i32(w))] = v; g_need[vis_at(k, VIS_SFAC + i32(w))] = s;
      if (S_VEC == 1u) { g_vis_in[0][w] = v; } else { g_vis_in[w / 4u][w % 4u] = v; }
    }
    g_need[vis_at(k, VIS_SMASK)] = SM;
    if (due) { g_need[vis_at(k, 1)] = F; g_need[vis_at(k, VIS_STATIC)] = ex; }
    // a factor marched again with the moving objects is no longer a kept static-only one
    else { g_need[vis_at(k, VIS_STATIC)] &= ~m; }
    g_vis_use = ALL_SLOTS; st = ALL_SLOTS;
  } else {
    // A static light marched with the moving objects is marched in two parts: on the static field alone (kept in
    // VIS_SFAC while the cache is current; marched now where not kept) and on the moving objects alone along the same
    // cones. Each gives the light's visible share past its own occluders; the factor is the less of the two, the share
    // past both where one's occluders lie within the other's shadow. The static part's march is the bare one
    // (g_vis_all), whose receiver plane covers the disc's lower side, where the moving objects' shadows over the
    // probes' surfaces fall too.
    let i = (e >> 24u) & 31u; let b = 1u << i;
    if ((e & VJ_DYN) != 0u) { st = b; }
    else {
      let clear = due && vis_clear(P, nrm, i);
      if (clear) {
        out = VR_CLEAR;
        // marched on the static field only since the cache is current: the factor holds
        if (cur && (g_need[vis_at(k, VIS_STATIC)] & b) != 0u) { vq[at] = out; return; }
      } else { sp = b; }
      if (clear || !cur || (g_need[vis_at(k, VIS_SMASK)] & b) == 0u) { st = b; g_vis_stat = b; }
      else { vs = unpack4x8unorm(g_need[vis_at(k, VIS_SFAC + i32(i / 4u))])[i % 4u]; }
    }
    g_vis_rec = true; g_vis_all = true;
  }
  // (one call site: compilers inline every call)
  for (var ps = 0u; ps < 2u; ps++) {
    let m = select(st, sp, ps == 1u); if (m == 0u) { continue; }
    if (ps == 1u) { g_vis_stat = 0u; g_vis_dyn = sp; }
    // a probe's: the direct light at its position and normal from its factors, for hits that take the stored light
    // (lookup.wgsl hit_light)
    let Ed = direct_light_m(P, nrm, SH_LIFT, m);
    if (store) { g_need[vis_at(k, VIS_EDIR)] = pack2x16float(Ed.rg); g_need[vis_at(k, VIS_EDIR + 1)] = pack2x16float(vec2f(Ed.b, 0.)); return; }
    let V = g_vis[(e >> 24u) & 31u];
    if (ps == 1u) { out |= VR_FAC | u32(round(min(vs, V) * 255.)); }
    else {
      vs = V; if ((e & VJ_DYN) == 0u) { out |= VR_STAT | (u32(round(V * 255.)) << 8u); }
      if (sp == 0u) { out |= VR_FAC | u32(round(V * 255.)); }
    }
  }
  vq[at] = out;
}
