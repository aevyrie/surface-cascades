// Light visibility cache (lookup.wgsl vis_word): one thread per level-0 probe proves, from the static distance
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
// refresh of its own factor, every frame. A static light's factor is due every VIS_PERIOD frames. Where the moving
// objects that occlude are proved clear of its cones (vis_clear), its march reads the static field only: the factor then depends
// only on the probe's slot, the light and the static field, none of which changed while the cache stays current, so a
// factor marched that way (bit i of vis_at(k, VIS_STATIC)) is kept as long as they stay clear, and marched again only once
// one comes within reach. While no moving geometry changed since a probe's last refresh (frame.static_lights.y, the
// frame of the last change, at most its stamp) and its static lights are current, every static light's factor still
// holds, static-only or marched with the moving objects: the refresh keeps them all and only advances its stamp. A
// factor marched with the moving objects is marched in two parts, the static field's kept (see the march below).
const VIS_N: i32 = 7;             // grid samples per side of the disk
const VIS_FILL: u32 = 8u;         // probes never tested are first tested over this many frames
const VIS_OFF: f32 = .015;
const VIS_PERIOD: u32 = 4u;       // shadow factors are refreshed at least this often (the change-response target)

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
    // the crossing lies ahead of every point of the ball, and short of the light's sphere (sun: 30 m march)
    ok = abs(den) >= .2 && s * dot(dir, l) >= rho + e + .02;
    ok = ok && select(length(c - q) >= R + e + .02, s <= 30. - 2. * rho - e, sun);
    if (ok) { ok = vis_dist(q) <= -(e + 2.5 * tan_c * (s + 2. * rho + .05) + .06); }
    if (ok && static_lights()) { ok = !is_direct_light(shadow_static_id(q)); }
  }
  return ok;
}
// light slot i (common.wgsl N_SLOTS) blocked for every point within rho of P
fn vis_test(P: vec3f, rho: f32, i: u32) -> bool {
  let sun = i == 8u;
  var l: vec3f; var D = 30.; var R = 0.; var c = vec3f(0.); var tan_c = .02;
  if (sun) {
    if (dot(frame.sun_col.xyz, frame.sun_col.xyz) <= 0.) { return false; }
    l = normalize(frame.sun_dir.xyz);
  } else if (i < 8u) {
    c = frame.light_pos_r[i].xyz; R = frame.light_pos_r[i].w; D = length(c - P); l = (c - P) / max(D, 1e-6);
    tan_c = R / sqrt(max((D - rho) * (D - rho) - R * R, 1e-6));
  } else {
    let j = 4u * (i - 9u); let e1 = frame.rects[j + 1u].xyz; let e2 = frame.rects[j + 2u].xyz;
    c = frame.rects[j].xyz + .5 * (e1 + e2); D = length(c - P); l = (c - P) / max(D, 1e-6);
    // the largest `clear` of a point in the ball (direct_light: re / max(|cos|, .1), at most half its distance)
    let a = cross(e1, e2); let la = length(a); let re = sqrt(la / PI);
    tan_c = re / max(D - rho, 1e-6);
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
      blocked = vis_plane(P, rho, rp, l, sun, c, R, m, nrm, tan_c);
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
    l = normalize(frame.sun_dir.xyz); tmax = 30.; tan_a = frame.sun_ext.x;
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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  // every probe (global 0 .. lvl.num.y); blocked bits for the base probes (every stack's level 0: 0 .. lvx.st.z), each
  // at its own stack's spacing
  let k = i32(flat_id(gid, nwg));
  if (k >= lvl.num.y) { return; }
  // a free ring slot (no normal) keeps the words of the probe it last held (ring_reset.wgsl)
  let nrm = g_pn[lvl.num.y + k].xyz;
  if (dot(nrm, nrm) == 0.) { return; }
  let F = u32(frame.sun_col.w);
  let recent = !(frame.lod2.x > 0.) || u32(frame.lod2.w) <= VIS_HOLD;
  let P = g_pn[k].xyz;
  if (k < lvx.st.z) {
    let sk = lvx.c[entry_of(k)].x;
    let n = min(frame.num_lights, MAX_LIGHTS); let ns = n_slots();   // (loops: S_SLOTS, unrolled)
    // blocked bits: tested once, then again after a light moves if a visible pixel read the probe recently
    let w = g_need[4 * k + 3]; let st = g_need[vis_at(k, 0)];
    var stale = 0u;
    if (st == 0u) {
      if ((u32(k) + F) % VIS_FILL == 0u) { stale = ALL_SLOTS; }
    } else if (recent || g_need[4 * k] + VIS_HOLD >= u32(frame.lod2.w)) {
      for (var i = 0u; i < S_SLOTS; i++) { if (i < ns && vis_moved(i) > st) { stale |= 1u << i; } }
    }
    if (stale != 0u) {
      let rho = VIS_RHO * sk;
      var bits = 0u;
      for (var i = 0u; i < S_SLOTS; i++) {
        if ((i >= n && i < 8u) || i >= ns) { continue; }
        // keep a bit that is still current (its light didn't move since the last test)
        if ((stale & (1u << i)) == 0u) { bits |= w & (1u << i); continue; }
        if (vis_unreached(P, rho, i) || vis_test(P, rho, i)) { bits |= 1u << i; }
      }
      g_need[4 * k + 3] = bits;
      g_need[vis_at(k, 0)] = F;
    }
  }
  // shadow factors, for probes read at probe-ray hits recently (hits don't read them without direct light): of the
  // static lights every VIS_PERIOD frames (movers reach hits within that; a new probe's first ones too, so probes
  // entering a ring window spread over the period, and hits read coarser levels meanwhile) and at once when they are
  // out of date, each only where the moving objects reach its cones or its factor is not a current static-only one;
  // of the dynamic lights (frame.num_rects.y) every frame
  if (!(recent || g_need[vis_at(k, 3)] + VIS_HOLD >= F) || frame.direct == 0u) { return; }
  let dm = frame.num_rects.y;
  let sf = g_need[vis_at(k, 1)];
  let cur = sf >= max(frame.num_rects.z, 1u);
  var due = (u32(k) + F) % VIS_PERIOD == 0u || (sf != 0u && !cur);
  var m = dm; var ex = 0u;
  if (due) {
    // the static lights present whose factor was marched on the static field only since the cache is current; and
    // whether every factor holds as it is (nothing moving changed since this probe's last refresh)
    let E = select(0u, g_need[vis_at(k, VIS_STATIC)], cur);
    let held = cur && frame.static_lights.y <= sf;
    let n = min(frame.num_lights, MAX_LIGHTS);
    let sun = dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.;
    for (var i = 0u; i < S_SLOTS; i++) {
      let b = 1u << i;
      if ((dm & b) != 0u || (i >= n && i < 8u) || (i == 8u && !sun) || i >= n_slots()) { continue; }
      if (held) { ex |= b & E; continue; }
      if (vis_clear(P, nrm, i)) { ex |= b; if ((E & b) != 0u) { continue; } }
      m |= b;
    }
    // every factor current and kept: only the refresh's frame to write (the factors hold through it)
    if (cur && m == dm && ex == E) {
      g_need[vis_at(k, 1)] = F;
      if (dm == 0u) { return; }
      due = false;
    }
  }
  var sw = 0u;
  if (!due && cur && movers_moved()) {
    // between refreshes: the static lights whose cones a moving object moved within reach of, at once
    let n = min(frame.num_lights, MAX_LIGHTS);
    let sun = dot(frame.sun_col.xyz, frame.sun_col.xyz) > 0.;
    for (var i = 0u; i < S_SLOTS; i++) {
      let b = 1u << i;
      if ((dm & b) != 0u || (i >= n && i < 8u) || (i == 8u && !sun) || i >= n_slots()) { continue; }
      if (vis_moved_reach(P, nrm, i)) { sw |= b; }
    }
    m |= sw;
  }
  if (m == 0u && !due) { return; }
  // The static lights marched with the moving objects (sp) are marched in two parts: on the static field alone (kept in
  // VIS_SFAC while the cache is current; marched now where not kept, st, with the static-only factors) and on the
  // moving objects alone along the same cones. Each gives the light's visible share past its own occluders; the factor
  // is the less of the two, the share past both where one's occluders lie within the other's shadow. The static part's
  // march is the bare one (g_vis_all), whose receiver plane covers the disc's lower side, where the moving objects'
  // shadows over the probes' surfaces fall too.
  let SM = select(0u, g_need[vis_at(k, VIS_SMASK)], cur);
  let sp = m & ~dm & ~ex;
  let st = (m & ex) | (sp & ~SM);
  var V: array<f32, S_SLOTS>;
  g_vis_rec = true; g_vis_all = true;
  // a third pass (one call site: compilers inline every call): the direct light at the probe (position and normal) from
  // its factors as they then stand, for hits that take the stored light (lookup.wgsl hit_light)
  for (var ps = 0u; ps < 3u; ps++) {
    if (ps == 2u) {
      g_vis_rec = false; g_vis_all = false;
      for (var j = 0u; j < S_WORDS; j++) {
        if (((m >> (4u * j)) & 15u) == 0u) { continue; }
        var v = unpack4x8unorm(g_need[vis_at(k, 4 + i32(j))]);
        var vs = unpack4x8unorm(g_need[vis_at(k, VIS_SFAC + i32(j))]);
        for (var c = 0u; c < 4u; c++) {
          let i = 4u * j + c; let b = 1u << i;
          if ((st & b) != 0u) { vs[c] = V[i]; }
          if ((sp & b) != 0u) { v[c] = min(vs[c], g_vis[i]); }
          else if ((m & b) != 0u) { v[c] = V[i]; }
        }
        g_need[vis_at(k, 4 + i32(j))] = pack4x8unorm(v);
        if (((st >> (4u * j)) & 15u) != 0u) { g_need[vis_at(k, VIS_SFAC + i32(j))] = pack4x8unorm(vs); }
      }
      var fw = Words();
      for (var j = 0u; j < S_WORDS; j++) { set_word(&fw, j, g_need[vis_at(k, 4 + i32(j))]); }
      g_vis_in = fw; g_vis_use = ALL_SLOTS;
    }
    g_vis_stat = select(0u, st, ps == 0u); g_vis_dyn = select(0u, sp, ps == 1u);
    let Ed = direct_light_m(P, nrm, SH_LIFT, select(select(st | dm, sp, ps == 1u), ALL_SLOTS, ps == 2u));
    if (ps == 0u) { V = g_vis; }
    if (ps == 2u) { g_need[vis_at(k, VIS_EDIR)] = pack2x16float(Ed.rg); g_need[vis_at(k, VIS_EDIR + 1)] = pack2x16float(vec2f(Ed.b, 0.)); }
  }
  g_vis_use = 0u;
  if (st != 0u || SM != g_need[vis_at(k, VIS_SMASK)]) { g_need[vis_at(k, VIS_SMASK)] = SM | st; }
  if (due) { g_need[vis_at(k, 1)] = F; g_need[vis_at(k, VIS_STATIC)] = ex; }
  // a factor marched again with the moving objects is no longer a kept static-only one
  if (sw != 0u) { g_need[vis_at(k, VIS_STATIC)] &= ~sw; }
  if (dm != 0u) { g_need[vis_at(k, 2)] = F; }
}
