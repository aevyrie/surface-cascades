// Ray-hit helpers shared by the cascade and LOD near-field passes.
// Interval trace. A start point behind a wall (inside solid, or outside the scene bounds where the boundary is
// solid) counts as a hit at the start, so closed scenes don't leak sky through skipped walls.
fn trace_i(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32, q: ptr<function, vec3f>) -> f32 {
  let A = ro + rd * tmin;
  let c = clamp(A, lvl.bmin.xyz + 1e-3, lvl.bmax.xyz - 1e-3);
  var e = c; var solid = any(c != A) || tmin > 0.;
  if (solid) {
    // Shade the face the ray entered through, not the nearest face: walk back along -rd (steps of the distance to
    // the nearest surface, at least 1 cm; a small overshoot lands just outside the entry face, which shade_hit
    // projects onto). The nearest face of a wall can be the next room's, or the sunlit top of a roof slab.
    for (var i = 0; i < 24; i++) {   // (one call site of map: compilers inline every call)
      let d = map(e).x;
      if (i == 0) { solid = d < 0.; if (!solid || any(c != A)) { break; } }
      if (d > -.002) { break; }
      e -= rd * (max(-d, .01) + .001);
    }
    if (solid) { *q = e; return tmin; }
  }
  let t = trace(ro, rd, tmin, tmax); *q = ro + rd * max(t, 0.); return t;
}
// Outgoing radiance back along the ray rd at its hit: emission (minus direct lights) + hit_albedo / π × (direct light
// + bounce). Points inside solid (from trace_i) are first pushed back onto the nearest surface. The normal reads the
// static part alone where the dynamic part provably clears its stencil (hit_normal). The field is read once per point,
// and the push and the hit's shading share the normal's call site (compilers inline every call).
fn shade_hit(q0: vec3f, rd: vec3f) -> vec3f {
  var q = q0; var f: FieldAt; var n: vec3f;
  for (var i = 0; i < 5; i++) {
    f = field_at(q); n = hit_normal(q, f.s.x, f.d.x);
    let d = min(f.s.x, f.d.x); if (d > -.003 || i == 4) { break; }
    q -= n * d;
  }
  let m = op_u(f.s, f.d); let mat = material(q, m.y);
  var L = select(mat.em, vec3f(0.), is_direct_light(m.y));
  if (dot(mat.alb, mat.alb) > 0.) {
    // direct light and bounce from one read of the probes around the hit (LOD: lodHit 'c0' reads cascade-0
    // irradiance everywhere, stale outside its range)
    let c0 = frame.lod2.z != 0.;
    let on = hit_mover(f);
    var m = MoverE(vec3f(0.), 0.); if (frame.bounce != 0u && !c0) { m = mover_light(q + n * .01, n, on); }
    let hl = hit_light(q, n, on_rigid_mover(f), on, frame.bounce != 0u && m.w < 1., c0);
    let E = hl.d + mix(hl.b, m.e, m.w);
    L += hit_albedo(mat, n, rd) * E / PI;
  }
  return L;
}
