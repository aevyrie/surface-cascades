// Mover pass 1 (FS_LINK): per probe (all mover levels) 8 vec4: 0 world pos (w = mover), 1 world normal, 2-3 parent
// globals, 4-5 weights, 6 (world level, 1 = no parent, 1 = its parents are the world's), 7 (1 = buried). A probe inside another solid (a door's back
// face where it overlaps the wall, a box set on the floor) is buried: its rays start inside that solid, so it has no
// radiance and nothing reads it (mover_casc.wgsl, mover_irr.wgsl). Parents for the probes that update this frame, of the top mover level (J - 1,
// J = mu.c.z) and of a lower one j where none of the mover's own next level has light (they came out of another solid and wait for
// their update): the world probes of level J, or j + 1, by regular-grid cell lookup, trilinear over the cells whose probe the
// probe sees (and per texel through seams, mover_casc.wgsl). A probe that sees no level-J probe in its 8 cells (a
// floating object away from the static surfaces the world probes sit on, or a face whose parents are all behind the mover or a wall) has no parent: its rays are traced to the end of the world's
// last interval instead (mover_casc.wgsl), never through a parent on the other side. Lower mover levels merge into
// the mover level above (mover_casc.wgsl), so a mover's rays always match the world cascade's angular resolution for
// their interval.
@group(1) @binding(0) var<storage, read_write> link: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = i32(flat_id(gid, nwg));
  if (u32(k) >= mu.c.w) { return; }
  let lp = mv_loc(2 * k); let ln = mv_loc(2 * k + 1);
  let m = i32(lp.w + .5); let R = mu.rot[m];
  let P = mu.pos[m].xyz + R * lp.xyz;
  let o = 8 * k;
  link[o] = vec4f(P, lp.w);
  link[o + 1] = vec4f(normalize(R * ln.xyz), 0.);
  // its own mover is the probe offset away; any negative distance is another solid's
  let buried = map(P).x < 0.;
  link[o + 7] = vec4f(select(0., 1., buried), 0., 0., 0.);
  let J = i32(mu.c.z);
  let jl = i32(ln.w + .5); let L = mu.lv[jl];
  if (buried || !mv_due(m, jl, (u32(k) - L.x) * L.w * L.w)) { return; }
  if (jl < J - 1) {
    let G = mu.grid[m * MAXML + jl + 1]; let b = vec3i(floor((lp.xyz - G.xyz) / G.w - .5)); var own = false;
    for (var c = 0; c < 8; c++) { let q = mv_cell(m, jl + 1, b + vec3i(c & 1, (c >> 1) & 1, c >> 2)); if (q >= 0) { own = own || mv_lit(q); } }
    if (own) { link[o + 6] = vec4f(0.); return; }
  }
  var idx = array<f32, 8>(-1., -1., -1., -1., -1., -1., -1., -1.);
  var w: array<f32, 8>; var sv = 0.;
  // the world level after its own, of ring stack 0
  let JE = jl + 1;
  if (JE < nls()) {
    let s = lvx.c[JE].x; let g = (P - lvx.d[JE].xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
    for (var j = 0; j < 8; j++) {
      let oo = vec3i(j & 1, (j >> 1) & 1, j >> 2);
      let pk = cell_probe(JE, b + oo);
      let tw = mix(1. - f, f, vec3f(oo)); let tri = tw.x * tw.y * tw.z;
      idx[j] = f32(pk); w[j] = select(0., tri, pk >= 0);
      if (pk >= 0) {
        let dv = g_pn[pk].xyz - P; let L = length(dv);
        if (L > 1e-3 && trace(P, dv / L, 0., L - .01) >= 0.) { w[j] = 0.; }
      }
      sv += w[j];
    }
  }
  link[o + 6] = vec4f(f32(JE), select(0., 1., sv <= 0.), 1., 0.);
  for (var j = 0; j < 8; j++) { w[j] = select(0., w[j] / sv, sv > 0.); }
  link[o + 2] = vec4f(idx[0], idx[1], idx[2], idx[3]);
  link[o + 3] = vec4f(idx[4], idx[5], idx[6], idx[7]);
  link[o + 4] = vec4f(w[0], w[1], w[2], w[3]);
  link[o + 5] = vec4f(w[4], w[5], w[6], w[7]);
}
