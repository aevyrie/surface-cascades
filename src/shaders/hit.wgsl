// Ray-hit helpers shared by the cascade and LOD near-field passes.
// Interval trace. A start point behind a wall (inside solid, or outside the scene bounds where the boundary is
// solid) counts as a hit at the start, so closed scenes don't leak sky through skipped walls.
fn trace_i(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32, q: ptr<function, vec3f>) -> f32 {
  let A = ro + rd * tmin;
  let c = clamp(A, lvl.bmin.xyz + 1e-3, lvl.bmax.xyz - 1e-3);
  var e = c; var solid = any(c != A) || tmin > 0.;
  if (solid) {
    // Shade the face the ray entered through, not the nearest face: walk back along -rd (steps of the distance to
    // the nearest surface, at least 1 cm; a small overshoot lands just outside the entry face, which hit_radiance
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
// Outgoing radiance back along the ray rd at its hit: emission + albedo / π × (direct light + bounce), the light read from
// the probes around the hit (lookup.wgsl hit_light). kind:
// - HIT_PROBE, a probe ray's: emission minus direct lights, hit_albedo; a point inside solid (trace_i) is first pushed back
//   onto the nearest surface;
// - HIT_NEAR, the near trace's: the same light, at the hit as it is, whose material hit_id finds;
// - HIT_LOBE, the reflection cone's: all emission (is_direct_light's too: lights within the traced interval reflect through
//   the cone; with g_hit_far the hit lies beyond that interval, and direct lights are left out), the direct light the probes'
//   stored light (g_hit_stored, g_hit_sharp), the bounce as probe-ray hits take it, a metal's albedo halved. A near miss, dq off the
//   surface it passed, is first moved onto it.
// The normal reads the static part alone where the dynamic part provably clears its stencil (hit_normal). The field is read
// once per point, and the pushes and the hit's shading share the normal's call site (compilers inline every call).
const HIT_PROBE: u32 = 0u;
const HIT_NEAR: u32 = 1u;
const HIT_LOBE: u32 = 2u;
var<private> g_hit_far: bool = false;
// dq (0 to r), the radius r the reflection blurs over at the hit and the share view.wgsl lobe_sharp gives, in a float below 0
fn lobe_pack(dq: f32, r: f32, share: f32) -> f32 {
  let R = clamp(r, .001, 6e4);   // (never a subnormal, an infinity or a NaN)
  return bitcast<f32>((pack2x16float(vec2f(0., -R)) & 0xffff0000u) | (u32(saturate(dq / R) * 4095. + .5) << 4u) | u32(share * 15. + .5));
}
fn hit_radiance(q0: vec3f, rd0: vec3f, dq0: f32, kind: u32) -> vec3f {
  // (a hit that shows shadow edges: lobe_pack)
  let pk = bitcast<u32>(dq0); var dq = dq0; var blur = 0.; var sharp = 0.;
  if (dq0 < 0.) { blur = -unpack2x16float(pk).y; dq = blur * f32((pk >> 4u) & 4095u) / 4095.; sharp = f32(pk & 15u) / 15.; }
  var q = q0; var rd = rd0; var f: FieldAt; var n: vec3f; let lobe = kind == HIT_LOBE;
  for (var i = 0; i < 5; i++) {
    f = field_at(q); n = hit_normal(q, f.s.x, f.d.x);
    let d = select(min(f.s.x, f.d.x), dq, lobe);
    if (select(kind == HIT_NEAR || d > -.003 || i == 4, i == 1 || d <= 0., lobe)) { break; }
    q -= n * d; if (lobe) { rd = -n; }
  }
  let own = op_u(f.s, f.d).y; var id = own; if (kind != HIT_PROBE) { id = hit_id(q, rd, f); }
  let mat = material(q, id);
  var L = select(mat.em, vec3f(0.), ((!lobe || g_hit_far) && is_direct_light(select(own, id, lobe))) || !glow_faces(id, rd0)) * glow_share(id, n);
  if (coated(mat)) { L *= 1. - coat_albedo(mat, max(-dot(n, rd0), 1e-3)); }
  if (dot(mat.alb, mat.alb) > 0. || coated(mat)) {
    // direct light and bounce from one read of the probes around the hit (LOD: lodHit 'c0' has probe rays read
    // cascade-0 irradiance everywhere, stale outside its range)
    let c0 = kind == HIT_PROBE && frame.lod2.z != 0.; let bounce = kind != HIT_PROBE || frame.bounce != 0u;
    let on = hit_mover(f, q);
    var m = MoverE(vec3f(0.), 0.); if (bounce && !c0) { m = mover_light(q + n * .01, n, on, true); }
    g_hit_stored = lobe; g_hit_sharp = sharp;
    g_hit_r = blur / sqrt(max(-dot(n, rd0), .1));   // (of the disc as large as the ellipse the lobe cuts out of the surface)
    let hl = hit_light(q, n, on_rigid_mover(f, q), on, bounce && m.w < 1., c0);
    g_hit_stored = false;
    var alb = mat.alb * (1. - mat.metal * .5); if (!lobe) { alb = hit_albedo(mat, n, rd); }
    L += alb * (hl.d + mix(hl.b, m.e, m.w)) / PI;
  }
  return L;
}
