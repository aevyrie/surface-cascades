// Mover pass 2 (FS_CASC): mover cascade 0. r0 x r0 directions in the OBJECT frame (history stays attached to the
// object). Each ray covers [0, start of the parent level]; misses take the parents' merged radiance (4 bilinear taps
// over the texel footprint, world directions). fix/fix8: one continuous trace per parent. Temporal blend in place.
@group(1) @binding(0) var<storage, read> link: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> mv_rad: array<vec4f>;

fn parent_rad(lv: i32, g: i32, ds: array<vec3f, 4>) -> vec3f {
  let A = lvl.a[lv]; let r = A.x; let base = A.y + (g - A.z) * r * r; let rf = f32(r);
  var s = vec3f(0.);
  for (var i = 0; i < 4; i++) { s += rad_bilin(base, r, clamp((oct_enc(ds[i]) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5))); }
  return s * .25;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let r = mu.c.y; let rr = r * r;
  let i = flat_id(gid, nwg);
  if (i >= mu.a.w * rr) { return; }
  let k = i32(i / rr); let j = i % rr;
  let uv = vec2f(f32(j % r), f32(j / r)) + .5; let rf = f32(r);
  let p0 = link[8 * k]; let inf = link[8 * k + 6];
  let m = i32(p0.w + .5); let R = mu.rot[m]; let P = p0.xyz;
  let d = normalize(R * oct_dec(uv / rf * 2. - 1.));
  var ds: array<vec3f, 4>;
  for (var t = 0; t < 4; t++) { ds[t] = normalize(R * oct_dec((uv + vec2f(f32(t & 1), f32(t >> 1)) * .5 - .25) / rf * 2. - 1.)); }
  let lv = i32(round(inf.x)); let Lend = inf.y;
  let i0 = link[8 * k + 2]; let i1 = link[8 * k + 3]; let w0 = link[8 * k + 4]; let w1 = link[8 * k + 5];
  let idx = array<f32, 8>(i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w);
  let ww = array<f32, 8>(w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w);
  var wsum = 0.; for (var t = 0; t < 8; t++) { if (idx[t] >= 0.) { wsum += ww[t]; } }
  var L = vec3f(0.); var a = 0.; var q: vec3f;
  if (lv > 0 && mu.c.x >= 2u && wsum > 0.) {
    for (var t = 0; t < 8; t++) {
      if (idx[t] < 0. || ww[t] <= 0.) { continue; }
      let g = i32(idx[t] + .5);
      var v = g_pos[g].xyz + d * Lend - P; let len = length(v); v /= max(len, 1e-5);
      var tt = -1.; if (len > 1e-4) { tt = trace_i(P, v, 0., len, &q); }
      if (tt >= 0.) { L += ww[t] * shade_hit(q); a += ww[t]; } else { L += ww[t] * parent_rad(lv, g, ds); }
    }
  } else {
    let tt = trace_i(P, d, 0., Lend, &q);
    if (tt >= 0.) { L = shade_hit(q); a = 1.; }
    else if (lv > 0) {
      for (var t = 0; t < 8; t++) { if (idx[t] < 0. || ww[t] <= 0.) { continue; } L += ww[t] * parent_rad(lv, i32(idx[t] + .5), ds); }
    } else { L = sky(d); }
  }
  mv_rad[i] = mix(vec4f(L, a), mv_rad[i], mu.b.y * (1. - mu.b.z));
}
