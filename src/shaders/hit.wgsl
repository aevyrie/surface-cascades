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
// - HIT_PROBE, a probe ray's: emission minus direct lights and, as for HIT_NEAR, the emitters' (below), hit_albedo; a point inside solid (trace_i) is first pushed back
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
  var L = select(mat.em, vec3f(0.), ((!lobe || g_hit_far) && is_direct_light(select(own, id, lobe))) || !glow_faces(id, rd0) || (!lobe && glow_listed(id))) * glow_share(id, n);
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

// Small glowing solids (scenes/emitters.rs), whose light is found from their shape: a ray that meets one takes no emission
// from it (glow_listed), and each pass adds what its interval holds of them instead. Their table follows the materials in g_pn,
// from lvl.bmin.w on, lvl.bmax.w of them. Each is cut into patches the size of the gaps between rays.
//
// A patch at distance D belongs to the interval [a, b) by emit_in: the shares of intervals that follow on one another sum
// to 1, and pass from one to the next over half the distance of their boundary, so no probe or pixel drops a patch at once.
struct Emitter { c: vec3f, mat: f32, u: vec3f, nu: f32, v: vec3f, nv: f32, w: vec3f, fill: f32 }
fn n_emitters() -> i32 { if (!EMITTERS) { return 0; } return i32(lvl.bmax.w); }
const EMIT_MOVER: f32 = 1024.;   // a moving object m's emitters: (m + 1) of it added to the material
fn emitter(i: i32) -> Emitter {
  let o = i32(lvl.bmin.w) + 4 * i; let a = g_pn[o]; let b = g_pn[o + 1]; let c = g_pn[o + 2]; let d = g_pn[o + 3];
  let m = i32(a.w / EMIT_MOVER) - 1;
  if (m < 0) { return Emitter(a.xyz, a.w, b.xyz, b.w, c.xyz, c.w, d.xyz, d.w); }
  // in the object's frame: from there to the world (su.mv: from the world to there); none of it where the object is off
  let r0 = su.mv[5 * m]; let r1 = su.mv[5 * m + 1]; let r2 = su.mv[5 * m + 2];
  let R = mat3x3f(r0.xyz, r1.xyz, r2.xyz);
  return Emitter(R * (a.xyz - vec3f(r0.w, r1.w, r2.w)), a.w - EMIT_MOVER * f32(m + 1), R * b.xyz, b.w, R * c.xyz, c.w, R * d.xyz,
    select(d.w, 0., su.mv[5 * m + 3].w < 0.));
}
fn emit_past(D: f32, x: f32) -> f32 { if (x <= 0.) { return 1.; } return smoothstep(.75 * x, 1.25 * x, D); }
fn emit_in(D: f32, a: f32, b: f32) -> f32 { return emit_past(D, a) * (1. - emit_past(D, b)); }
// Patch j's centre
fn emit_patch(e: Emitter, j: i32) -> vec3f {
  let nu = i32(e.nu);
  return e.c + e.u * ((2. * f32(j % nu) + 1.) / e.nu - 1.) + e.v * ((2. * f32(j / nu) + 1.) / e.nv - 1.);
}
// The share of the box's outline that the solid's fills, seen along d: all of a box's, an ellipsoid's own, and between
// the two by the surface over the box's (an ellipsoid's is about pi / 6 of it).
fn emit_fill(e: Emitter, d: vec3f) -> f32 {
  let h = vec3f(length(e.u), length(e.v), length(e.w)); let c = abs(vec3f(dot(e.u, d), dot(e.v, d), dot(e.w, d))) / h;
  let f = c * vec3f(h.y * h.z, h.x * h.z, h.x * h.y);
  let ball = .25 * PI * length(f) / max(f.x + f.y + f.z, 1e-12); let k = 6. / PI * e.fill;
  return mix(ball, 1., saturate((k - 1.) / (6. / PI - 1.))) * min(k, 1.);
}
// Where the way ends to the patch around c, whose half axes are hu, hv, e.w, along d from q at distance D: the field's solid of the
// emitter, up to a slab larger than itself, is left out of the way: how far along d to look.
fn emit_end(e: Emitter, hu: vec3f, hv: vec3f, d: vec3f, D: f32, c: vec3f) -> f32 {
  let k = vec3f(dot(hu, hu) / max(abs(dot(hu, d)), 1e-6), dot(hv, hv) / max(abs(dot(hv, d)), 1e-6), dot(e.w, e.w) / max(abs(dot(e.w, d)), 1e-6));
  return D - min(k.x, min(k.y, k.z)) - 2. * shadow_slack(c);
}

// whether an emitter has light in the interval [a, b) about P
fn emit_near_by(e: Emitter, P: vec3f, a: f32, b: f32) -> bool {
  let far = length(e.c - P); let size = length(e.u) + length(e.v);
  return e.fill != 0. && far + size >= .75 * a && far - size <= 1.25 * b;
}

// The emitters' part of the radiance of the texel at tx (texels, its centre at .5) of an r x r octahedral map about P, over the interval [a, b).
// A patch's light goes to the four texels around its direction by bilinear weights, so it moves smoothly from one to
// the next and none is lost between them: per texel, its solid angle over the texel's. n: a level-0 probe's normal,
// whose texels hold radiance that their mean cosine about it weighs (irradiance.wgsl); 0 on the others. Only the emitters whose bits
// are set in emit_on count.
var<private> emit_on: vec2u = vec2u(0xffffffffu);
fn emit_texel(P: vec3f, tx: vec2f, r: i32, a: f32, b: f32, n: vec3f, R: mat3x3f) -> vec3f {
  var L = vec3f(0.); let N = n_emitters(); let rf = f32(r);
  let e2 = tx / rf * 2. - 1.; let om = oct_texel(e2).w * 4. / (rf * rf);
  for (var i = 0; i < N; i++) {
    if (((emit_on[i >> 5u] >> (u32(i) & 31u)) & 1u) == 0u) { continue; }
    let e = emitter(i); if (!emit_near_by(e, P, a, b)) { continue; }
    let hu = e.u / e.nu; let hv = e.v / e.nv; let np = i32(e.nu * e.nv);
    let area = 4. * vec3f(length(hv) * length(e.w), length(hu) * length(e.w), length(hu) * length(hv));
    let ends = vec3f(1. / e.nu, 1. / e.nv, 1.);
    for (var j = 0; j < np; j++) {
      let c = emit_patch(e, j); let D = max(length(c - P), 1e-4); let d = (c - P) / D;
      let s = emit_in(D, a, b); if (s <= 0.) { continue; }
      let uv = clamp((oct_enc(d * R) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5));
      let k = max(1. - abs(uv - tx), vec2f(0.)); if (k.x * k.y <= 0.) { continue; }
      // the outline seen along d; the patches of an emitter share its ends
      let A = emit_fill(e, d) * dot(area * ends, abs(vec3f(dot(normalize(e.u), d), dot(normalize(e.v), d), dot(normalize(e.w), d))));
      var f = s * k.x * k.y * A / ((D * D + A / PI) * om);
      if (dot(n, n) > 0.) { f *= max(dot(n, d), 0.) / max(texel_cos(e2, r, n * R), .02); }
      if (f <= 1e-5) { continue; }
      let t1 = emit_end(e, hu, hv, d, D, c); let t0 = min(a, t1);
      var q: vec3f; if (t1 > 0. && trace_i(P, d, t0, t1, &q) >= 0.) { continue; }
      L += f * mesh_mat(u32(e.mat + .5)).em_metal.rgb;
    }
  }
  return L;
}
const EMIT_WORLD: mat3x3f = mat3x3f(vec3f(1., 0., 0.), vec3f(0., 1., 0.), vec3f(0., 0., 1.));

// The emitters' irradiance at p (normal n), rays from ro, over [0, b): their boxes' faces in closed form, each patch in
// soft shadow.
fn emit_near(p: vec3f, n: vec3f, ro: vec3f, b: f32) -> vec3f {
  var E = vec3f(0.); let N = n_emitters();
  for (var i = 0; i < N; i++) {
    let e = emitter(i);
    if (e.fill == 0. || length(e.c - p) - length(e.u) - length(e.v) > 1.25 * b) { continue; }
    let hu = e.u / e.nu; let hv = e.v / e.nv; let np = i32(e.nu * e.nv); let nu = i32(e.nu);
    for (var j = 0; j < np; j++) {
      let c = emit_patch(e, j); let v = c - ro; let D = max(length(v), 1e-4); let d = v / D;
      let s = 1. - emit_past(length(c - p), b); if (s <= 0.) { continue; }
      // the faces toward p, but for those the patches meet in
      var F = 0.; let o = p - c;
      let su0 = dot(o, hu) < 0.; let sv0 = dot(o, hv) < 0.; let sw0 = dot(o, e.w) < 0.;
      let hu1 = select(hu, -hu, su0); let hv1 = select(hv, -hv, sv0); let hw1 = select(e.w, -e.w, sw0);
      if (select(j % nu == nu - 1, j % nu == 0, su0)) { F += emit_face(p, n, c + hu1, hu1, hv, e.w); }
      if (select(j / nu == i32(e.nv) - 1, j / nu == 0, sv0)) { F += emit_face(p, n, c + hv1, hv1, hu, e.w); }
      F += emit_face(p, n, c + hw1, hw1, hu, hv);
      if (F <= 1e-5) { continue; }
      let t1 = emit_end(e, hu, hv, d, D, c); var vis = 1.;
      if (t1 > 0.) { vis = soft_shadow_cone(ro, d, t1, max(min(.5 * (length(hu) + length(hv)) / D, .8 * dot(d, n)), 0.), 0., vec2f(0.)).x; }
      E += s * emit_fill(e, d) * F * vis * mesh_mat(u32(e.mat + .5)).em_metal.rgb;
    }
  }
  return E;
}
// a box's face around m, whose outward normal is along o, its half edges x and y
fn emit_face(p: vec3f, n: vec3f, m: vec3f, o: vec3f, x: vec3f, y: vec3f) -> f32 {
  let y1 = select(y, -y, dot(cross(x, y), o) < 0.);
  return rect_illum(p, n, m - x - y1, 2. * x, 2. * y1);
}
