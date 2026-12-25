// Mover pass 2 (FS_CASC): the mover's own cascade, all levels in one dispatch. Level j has the world cascade's
// directions (r = r0 * 2^j per side, in the OBJECT frame, so history stays attached to the object) and interval
// ([start_j, end_j], from 0 at the level the mover is read at, which nothing finer completes); its probes sit on the object (spacing s * 2^j, local grid). Misses take the merged
// radiance of the level above over the texel's footprint: mover level j + 1 (trilinear in the local frame, weighted
// by facing the same way; the 2x2 parent texels the child texel covers), or for the top mover level
// the world probes of level J (link pass; 4 bilinear taps, world directions). Each ray thus covers only the distances
// its angular resolution resolves: one set of r0 x r0 directions traced out to a coarse world level aliases small
// bright sources (a ceiling light hit or missed by a single ray) and neighbouring probes jump.
// Mover levels read the level above from the previous frame (ping-pong buffers): one dispatch instead of one per
// level (each is small and latency-bound); far-field changes reach level 0 within J updates. Temporal blend. A mover
// updates from the level it is read at (mv_lv) up, each level at the rate movers.rs schedule sets.
@group(1) @binding(0) var<storage, read> link: array<vec4f>;
@group(1) @binding(1) var<storage, read> mv_prev: array<vec4f>;          // last frame's radiance
@group(1) @binding(2) var<storage, read_write> mv_rad: array<vec4f>;

fn parent_rad(lv: i32, g: i32, ds: array<vec3f, 4>) -> vec3f {
  let A = lvx.a[lv]; let r = A.x; let base = A.y + (g - A.z) * r * r; let rf = f32(r);
  var s = vec3f(0.);
  for (var i = 0; i < 4; i++) { s += rad_bilin(base, r, clamp((oct_enc(ds[i]) * .5 + .5) * rf, vec2f(.5), vec2f(rf - .5))); }
  return s * .25;
}
// Mover level-j parent texels covering the child's texel c (level j - 1, half the directions per side): in the
// object frame those are exactly parent texels 2c .. 2c + 1, weighted by their solid angles, and into level 0 also by
// the cosine about the probe normal nc (as the world cascade's upper_quad). Last frame's values.
fn mover_quad(j: i32, k: i32, c: vec2i, nc: vec3f) -> vec3f {
  let L = mu.lv[j]; let r = i32(L.w);
  let base = i32(L.z) + (k - i32(L.x)) * r * r;
  var s = vec3f(0.); var w = 0.; var sc = vec3f(0.); var wc = 0.;
  for (var i = 0; i < 4; i++) {
    let t = 2 * c + vec2i(i & 1, i >> 1);
    let tx = oct_texel((vec2f(t) + .5) / f32(r) * 2. - 1.); let Lt = mv_prev[base + t.y * r + t.x].rgb;
    s += tx.w * Lt; w += tx.w;
    let cw = tx.w * max(dot(nc, tx.xyz), 0.); sc += cw * Lt; wc += cw;
  }
  if (wc > 0.) { return sc / wc; }
  return s / w;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let J = i32(mu.c.z);
  let ia = flat_id(gid, nwg);
  // level of radiance texel ia: levels are stored in order from texel lv[j].z
  var j = 0;
  for (var l = 1; l < MAXML; l++) { if (l < J && ia >= mu.lv[l].z) { j = l; } }
  let L = mu.lv[j]; let r = L.w; let rr = r * r;
  let i = ia - L.z;
  if (i >= L.y * rr) { return; }
  let k = i32(L.x + i / rr); let t0 = i % rr;
  let uv = vec2f(f32(t0 % r), f32(t0 / r)) + .5; let rf = f32(r);
  let p0 = link[8 * k];
  let m = i32(p0.w + .5); let R = mu.rot[m]; let P = p0.xyz;
  // the levels below the one the mover is read at (mv_lv) are not traced
  if (j < mv_lv(m)) { mv_rad[ia] = mv_prev[ia]; return; }
  // a buried probe (link pass) has no radiance: its rays would start inside another solid
  if (link[8 * k + 7].x > .5) { mv_rad[ia] = vec4f(0.); return; }
  // level j updates every 2^(max(j, L) + z) frames (the world cascade's default rate; L: the mover's LOD level, z:
  // what its readers and the texel budget slow it by, movers.rs schedule), round robin over its probes, those of a
  // workgroup together; the levels finer than those a mover kept current update at once, without history
  let back = j < mu.info[m].w;
  let e = u32(max(j, mu.info[m].x) + mu.info[m].z);
  if (!back && (i / max(rr, 64u) + mu.c.x) % (1u << e) != 0u) { mv_rad[ia] = mv_prev[ia]; return; }
  let d = normalize(R * oct_dec(uv / rf * 2. - 1.));
  // a top-level probe without world parents (link pass) traces to the end of the world's last interval
  let orphan = j >= J - 1 && link[8 * k + 6].y > .5;
  let tmin = select(lvx.c[j].y, 0., j == mv_lv(m)); let tmax = select(lvx.c[j].z, lvx.c[lvl.num.x - 1].z, orphan);
  var L3 = vec3f(0.); var a = 0.; var q: vec3f;
  let tt = trace_i(P, d, tmin, tmax, &q);
  // the hit to shade and its weight in L3, whose terms sum to ws (one shade_hit call site: compilers inline every call)
  var hw = 0.; var ws = 0.;
  if (tt >= 0.) { hw = 1.; ws = 1.; a = 1.; }
  else if (orphan) { L3 = sky(d); }
  else {
    // parents: mover level j + 1 around the probe (trilinear in the local frame x facing the same way), or for the
    // top mover level the world probes of level J (link pass)
    let top = j >= J - 1;
    var pk = array<i32, 8>(-1, -1, -1, -1, -1, -1, -1, -1); var pw: array<f32, 8>;
    if (top) {
      let i0 = link[8 * k + 2]; let i1 = link[8 * k + 3]; let w0 = link[8 * k + 4]; let w1 = link[8 * k + 5];
      pk = array<i32, 8>(i32(i0.x), i32(i0.y), i32(i0.z), i32(i0.w), i32(i1.x), i32(i1.y), i32(i1.z), i32(i1.w));
      pw = array<f32, 8>(w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w);
    } else {
      let G = mu.grid[m * MAXML + j + 1]; let pl = mv_loc(2 * k).xyz; let nl = mv_loc(2 * k + 1).xyz;
      let g = (pl - G.xyz) / G.w - .5; let b = vec3i(floor(g)); let f = g - floor(g);
      // parents facing away (the far side of a thin object) only when no parent faces the same way: their rays
      // start behind the object, and their seams would cross it. Buried parents (link pass) not at all.
      var tri: array<f32, 8>; var sf = 0.;
      for (var c = 0; c < 8; c++) {
        let o = vec3i(c & 1, (c >> 1) & 1, c >> 2);
        pk[c] = mv_cell(m, j + 1, b + o); if (pk[c] < 0) { continue; }
        if (link[8 * pk[c] + 7].x > .5) { pk[c] = -1; continue; }
        let tw = mix(1. - f, f, vec3f(o)); tri[c] = tw.x * tw.y * tw.z;
        pw[c] = tri[c] * max(dot(nl, mv_loc(2 * pk[c] + 1).xyz), 0.); sf += pw[c];
      }
      if (sf <= 0.) { pw = tri; }
    }
    var ds: array<vec3f, 4>;
    if (top) { for (var t = 0; t < 4; t++) { ds[t] = normalize(R * oct_dec((uv + vec2f(f32(t & 1), f32(t >> 1)) * .5 - .25) / rf * 2. - 1.)); } }
    let c2 = vec2i(i32(t0 % r), i32(t0 / r));
    // seams as cascade.wgsl: each parent, a mover probe or for the top level a world probe, is reached through the
    // short seam from the child ray's end e to the parent's ray start; a blocked seam shades its hit (shared by the
    // texel's blocked seams). e is in free space (the child's interval escaped): the empty ball of radius map(e)
    // clears shorter seams. Without them a world parent a coarse spacing away, in view of the probe, reads its
    // interval from a start beyond a wall the child's ray ends before (a closed door's room side: the next room).
    let e = P + d * tmax;
    let de = map(e).x;
    var bq = vec3f(0.); var bw = 0.;
    for (var c = 0; c < 8; c++) {
      let w = pw[c];
      if (pk[c] < 0 || w <= 0.) { continue; }
      ws += w;
      var q = link[8 * pk[c]].xyz; if (top) { q = g_pn[pk[c]].xyz; }
      var v = q + d * tmax - e; let len = length(v);
      if (len > de) {
        v /= len; let ts = trace(e, v, 0., len);
        if (ts >= 0.) { if (bw == 0.) { bq = e + v * ts; } bw += w; continue; }
      }
      if (top) { L3 += w * parent_rad(i32(link[8 * k + 6].x), pk[c], ds); } else { L3 += w * mover_quad(j + 1, pk[c], c2, select(vec3f(0.), mv_loc(2 * k + 1).xyz, j == 0)); }
    }
    if (bw > 0.) { q = bq; hw = bw; a = bw / ws; }
    if (ws <= 0.) { L3 = sky(d); }
  }
  if (hw > 0.) { L3 += hw * shade_hit(q, d); }
  if (ws > 0.) { L3 /= ws; }
  mv_rad[ia] = mix(vec4f(L3, a), mv_prev[ia], mu.b.y * (1. - max(mu.b.z, f32(back))));
}
