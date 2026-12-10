// Mover pass 1 (FS_LINK): per probe 8 vec4: 0 world pos (w = mover), 1 world normal, 2-3 parent globals,
// 4-5 weights, 6 (level, ray end). Parents: regular-grid cell lookup in the finest level >= 1 kept up to date at the
// probe (LOD) with trilinear mass >= .1 there (else the next level); 'vis' zeroes parents hidden from the probe.
@group(1) @binding(0) var<storage, read_write> link: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = i32(flat_id(gid, nwg));
  if (u32(k) >= mu.a.w) { return; }
  let lp = mv_loc[2 * k]; let ln = mv_loc[2 * k + 1];
  let m = i32(lp.w + .5); let R = mu.rot[m];
  let P = mu.pos[m].xyz + R * lp.xyz;
  let o = 8 * k;
  link[o] = vec4f(P, lp.w);
  link[o + 1] = vec4f(normalize(R * ln.xyz), 0.);
  link[o + 7] = vec4f(0.);
  let nl = lvl.num.x;
  let lv0 = max(1, i32(ceil(lod_level(P) - .001)));
  var idx = array<f32, 8>(-1., -1., -1., -1., -1., -1., -1., -1.);
  var w: array<f32, 8>; var wv: array<f32, 8>;
  var lv = -1; var sw = 0.; var sv = 0.;
  let vis = mu.c.x == 1u;
  for (var l = 1; l < MAXLV; l++) {
    if (l >= nl) { break; }
    if (l < min(lv0, nl - 1)) { continue; }
    let s = lvl.c[l].x; let g = (P - frame.grid_min.xyz) / s - .5; let b = vec3i(floor(g)); let f = g - floor(g);
    sw = 0.; sv = 0.;
    for (var j = 0; j < 8; j++) {
      let oo = vec3i(j & 1, (j >> 1) & 1, j >> 2);
      let pk = cell_probe(l, b + oo);
      let tw = mix(1. - f, f, vec3f(oo)); let tri = tw.x * tw.y * tw.z;
      idx[j] = f32(pk); w[j] = select(0., tri, pk >= 0); wv[j] = w[j];
      if (vis && pk >= 0) {
        let dv = g_pos[pk].xyz - P; let L = length(dv);
        if (L > 1e-3 && trace(P, dv / L, 0., L - .01) >= 0.) { wv[j] = 0.; }
      }
      sw += w[j]; sv += wv[j];
    }
    lv = l;
    if (sw >= .1) { break; }
  }
  link[o + 6] = vec4f(f32(lv), select(lvl.c[0].z, lvl.c[max(lv, 0)].y, lv > 0), 0., 0.);
  for (var j = 0; j < 8; j++) {
    w[j] = select(0., w[j] / sw, sw > 0.);
    wv[j] = select(w[j], wv[j] / sv, sv > 0.);
    if (vis) { w[j] = wv[j]; }
  }
  link[o + 2] = vec4f(idx[0], idx[1], idx[2], idx[3]);
  link[o + 3] = vec4f(idx[4], idx[5], idx[6], idx[7]);
  link[o + 4] = vec4f(w[0], w[1], w[2], w[3]);
  link[o + 5] = vec4f(w[4], w[5], w[6], w[7]);
}
