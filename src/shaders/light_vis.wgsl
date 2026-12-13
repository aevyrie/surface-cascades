// Light visibility cache (lookup.wgsl vis_word): one thread per level-0 probe proves, from the static distance
// field, which lights no point x within rho = VIS_RHO spacings of the probe can see. soft_shadow returns 0 when its
// segment from x toward the light's centre has a sample deeper inside solid (not a direct light) than the cone's
// radius tan_a t there. The march never steps past a zero of the distance, and inside solid steps by the depth (at
// least .01), so a point of the segment at depth >= 2 tan_a t (+ .01) puts a sample at depth >= tan_a t: its run's
// samples straddle the point within half that depth, or one of them, before it, is that deep. The march stops short
// of the centre: by the sphere's radius, or for a rectangle by direct_light's `clear`, at most REACH below. (It
// starts .01 off the surface along the normal, aiming from the surface point: VIS_OFF absorbs that.) So a light is
// blocked for the whole ball when every such segment crosses a region that deep:
// - find a solid run along the axis from the probe toward the light (between the ball and the light's sphere),
//   with the surface normal where the axis enters it, and its deepest point;
// - every segment from the ball crosses the plane through that point (normal: the entry normal) inside the image
//   of the disk of radius rho' (the ball's shadow along the segments) on that plane;
// - sample the disk on a grid of spacing h: every point of the plane image lies within e = h/√2 · stretch of a
//   sample's image, so samples at least e + 2.2 tan_c (s + 2 rho + .05) + .01 deep in solid cover it, where tan_c
//   bounds the cone's tan_a over the ball and s + 2 rho + .05 the march's t at the crossing.
// A probe is tested once, then again after a light moves if a visible pixel read it within VIS_HOLD frames (lod.rs
// HOLD); without LOD stamps every probe is. A light only moves in a test's favour by being retested, never by a
// stale bit: lookup.wgsl drops bits tested before the light last moved.
// Light fractions (probe-ray hits): the probe's own soft shadow toward each light, movers included, for probes read
// at hits within VIS_HOLD frames: every VIS_PERIOD frames, and at once after a light moves.
const VIS_HOLD: u32 = 16u;
const VIS_N: i32 = 7;             // grid samples per side of the disk
const VIS_FILL: u32 = 8u;         // probes never tested are first tested over this many frames
const VIS_OFF: f32 = .015;
const VIS_PERIOD: u32 = 4u;       // light fractions are refreshed at least this often (the change-response target)
const VIS_N_LIGHTS: u32 = 13u;    // sphere lights 0-7, sun 8, rectangles 9-12

fn vis_dist(q: vec3f) -> f32 { return shadow_static_d(q); }
fn vis_normal(q: vec3f) -> vec3f {
  let e = .01;
  return normalize(vec3f(vis_dist(q + vec3f(e, 0., 0.)) - vis_dist(q - vec3f(e, 0., 0.)),
                         vis_dist(q + vec3f(0., e, 0.)) - vis_dist(q - vec3f(0., e, 0.)),
                         vis_dist(q + vec3f(0., 0., e)) - vis_dist(q - vec3f(0., 0., e))) + vec3f(1e-9));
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
  for (var a = 0; a < VIS_N; a++) {
    for (var b = 0; b < VIS_N; b++) {
      let u = vec2f(f32(a), f32(b)) * h - rp;
      if (length(u) > rp + h * .7072) { continue; }
      let x = P + e1 * u.x + e2 * u.y;
      let dir = select(normalize(c - x), l, sun);
      let den = dot(nrm, dir);
      if (abs(den) < .2) { return false; }
      let s = dot(nrm, m - x) / den;
      // the crossing lies ahead of every point of the ball, and short of the light's sphere (sun: 30 m march)
      if (s * dot(dir, l) < rho + e + .02) { return false; }
      let q = x + dir * s;
      if (select(length(c - q) < R + e + .02, s > 30. - 2. * rho - e, sun)) { return false; }
      if (vis_dist(q) > -(e + 2.2 * tan_c * (s + 2. * rho + .05) + .01)) { return false; }
      if (STATIC_LIGHTS && is_direct_light(shadow_static_id(q))) { return false; }
    }
  }
  return true;
}
// light i (sphere lights 0-7, sun 8, rectangles 9-12) blocked for every point within rho of P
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
  for (var k = 0; k < 128; k++) {
    if (t >= D - R - .02) { break; }
    let q = P + l * t; let d = vis_dist(q);
    if (d < 0.) {
      if (!inside) { inside = true; nrm = vis_normal(q); deep = 0.; }
      if (d < deep) { deep = d; m = q; }
      t += max(-d, .01);
    } else {
      if (inside) {
        inside = false; runs++;
        if (vis_plane(P, rho, rp, l, sun, c, R, m, nrm, tan_c)) { return true; }
        if (runs >= 3) { return false; }
      }
      t += max(d, .01);
    }
  }
  return inside && vis_plane(P, rho, rp, l, sun, c, R, m, nrm, tan_c);
}

// light i's soft-shadow visibility from the probe itself (direct_light's march from P, movers included)
fn vis_fraction(P: vec3f, i: u32) -> f32 {
  if (i == 8u) {
    if (dot(frame.sun_col.xyz, frame.sun_col.xyz) <= 0.) { return 0.; }
    return soft_shadow(P, normalize(frame.sun_dir.xyz), 30., .02);
  }
  if (i < 8u) {
    let lv = frame.light_pos_r[i].xyz - P; let D = length(lv); let R = frame.light_pos_r[i].w;
    let sin_a = min(R / max(D, 1e-3), .999);
    return soft_shadow(P, lv / D, max(D - R, .01), sin_a / sqrt(1. - sin_a * sin_a));
  }
  let j = 4u * (i - 9u); let c = frame.rects[j].xyz; let e1 = frame.rects[j + 1u].xyz; let e2 = frame.rects[j + 2u].xyz;
  let lv = c + .5 * (e1 + e2) - P; let D = length(lv); let l = lv / D;
  let a = cross(e1, e2); let la = length(a); let re = sqrt(la / PI);
  let clear = min(re / max(abs(dot(l, a)) / la, .1), .5 * D);
  return soft_shadow(P, l, D - clear, re / D);
}
// frame light i last moved
fn vis_moved(i: u32) -> u32 {
  if (i < 8u) { return u32(frame.light_col[i].w); }
  if (i == 8u) { return u32(frame.sun_dir.w); }
  return u32(frame.rects[4u * (i - 9u) + 3u].w);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let A = lvl.a[0];
  if (i32(gid.x) >= A.w) { return; }
  let k = A.z + i32(gid.x);
  let F = u32(frame.sun_col.w);
  let n = min(frame.num_lights, MAX_LIGHTS); let nr = min(frame.num_rects.x, MAX_RECTS);
  let recent = !(frame.lod2.x > 0.) || u32(frame.lod2.w) <= VIS_HOLD;
  let P = g_pn[k].xyz;
  // blocked bits: tested once, then again after a light moves if a visible pixel read the probe recently
  let w = g_need[4 * k + 3]; let st = g_need[vis_at(k, 0)];
  var stale = 0u;
  if (st == 0u) {
    if ((gid.x + F) % VIS_FILL == 0u) { stale = (1u << VIS_N_LIGHTS) - 1u; }
  } else if (recent || g_need[4 * k] + VIS_HOLD >= u32(frame.lod2.w)) {
    for (var i = 0u; i < VIS_N_LIGHTS; i++) { if (vis_moved(i) > st) { stale |= 1u << i; } }
  }
  if (stale != 0u) {
    let rho = VIS_RHO * lvl.c[0].x;
    var bits = 0u;
    for (var i = 0u; i < VIS_N_LIGHTS; i++) {
      if ((i >= n && i < 8u) || i >= 9u + nr) { continue; }
      // keep a bit that is still current (its light didn't move since the last test)
      if ((stale & (1u << i)) == 0u) { bits |= w & (1u << i); continue; }
      if (vis_test(P, rho, i)) { bits |= 1u << i; }
    }
    g_need[4 * k + 3] = bits;
    g_need[vis_at(k, 0)] = F;
  }
  // light fractions: for probes read at probe-ray hits recently, every VIS_PERIOD frames (movers reach hits within
  // that), and at once after a light moves
  if (!(recent || g_need[4 * k + 1] + VIS_HOLD >= u32(frame.lod2.w))) { return; }
  let sf = g_need[vis_at(k, 1)];
  var due = sf == 0u || (gid.x + F) % VIS_PERIOD == 0u;
  for (var i = 0u; i < VIS_N_LIGHTS; i++) { if (vis_moved(i) > sf) { due = true; } }
  if (!due) { return; }
  var fr = array<f32, 16>();
  for (var i = 0u; i < VIS_N_LIGHTS; i++) {
    if ((i >= n && i < 8u) || i >= 9u + nr) { continue; }
    fr[i] = vis_fraction(P, i);
  }
  for (var j = 0u; j < 4u; j++) {
    g_need[vis_at(k, 2 + i32(j))] = pack4x8unorm(vec4f(fr[4u * j], fr[4u * j + 1u], fr[4u * j + 2u], fr[4u * j + 3u]));
  }
  g_need[vis_at(k, 1)] = F;
}
