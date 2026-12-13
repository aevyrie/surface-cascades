// Ray-hit helpers shared by the cascade and LOD near-field passes.
// Interval trace. A start point behind a wall (inside solid, or outside the scene bounds where the boundary is
// solid) counts as a hit at the start, so closed scenes don't leak sky through skipped walls. A ray from its origin
// (tmin 0, a probe's first interval) starts where the traced field clears the hit tolerance (RAY_CLEAR): probes are
// placed against the scene function, and at a concave edge the traced field can read inside the tolerance at the
// probe, where every ray would hit at t = 0 and return the radiance of the probe's own spot.
fn trace_i(ro0: vec3f, rd: vec3f, tmin: f32, tmax: f32, q: ptr<function, vec3f>) -> f32 {
  var ro = ro0;
  if (tmin <= 0.) { let d0 = map(ro).x; if (d0 < RAY_CLEAR) { ro += calc_n(ro) * (RAY_CLEAR - d0); } }
  let A = ro + rd * tmin;
  let c = clamp(A, lvl.bmin.xyz + 1e-3, lvl.bmax.xyz - 1e-3);
  if (map(c).x < 0. && (any(c != A) || tmin > 0.)) {
    // Shade the face the ray entered through, not the nearest face: walk back along -rd (steps of the distance to
    // the nearest surface, at least 1 cm; a small overshoot lands just outside the entry face, which shade_hit
    // projects onto). The nearest face of a wall can be the next room's, or the sunlit top of a roof slab.
    var e = c;
    if (all(c == A)) { for (var i = 0; i < 24; i++) { let d = map(e).x; if (d > -.002) { break; } e -= rd * (max(-d, .01) + .001); } }
    *q = e; return tmin;
  }
  let t = trace(ro, rd, tmin, tmax); *q = ro + rd * max(t, 0.); return t;
}
// Outgoing radiance at a ray hit: emission (minus direct lights) + diffuse direct light + bounce.
// Points inside solid (from trace_i) are first pushed back onto the nearest surface.
fn shade_hit(q0: vec3f) -> vec3f {
  var q = q0;
  for (var i = 0; i < 4; i++) { let d = map(q).x; if (d > -.003) { break; } q -= calc_n(q) * d; }
  let m = map(q); let mat = material(q, m.y);
  var L = select(mat.em, vec3f(0.), is_direct_light(m.y));
  if (dot(mat.alb, mat.alb) > 0.) {
    let n = calc_n(q);
    var E = hit_direct(q, n);
    if (frame.bounce != 0u) {
      // LOD: lodHit 'c0' reads cascade-0 irradiance everywhere (stale outside its range)
      if (frame.lod2.z != 0.) { E += irr_lv(0, q + n * .01, n, false); } else { E += irr_at(q + n * .01, n, false); }
    }
    L += mat.alb * E / PI;
  }
  return L;
}
