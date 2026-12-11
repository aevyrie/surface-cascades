// One cascade level: trace this level's interval, merge with the level
// above where the ray escapes. frame.interp: 0 plain, 1 vis (visibility-masked parent weights), 2 fix (per-parent
// continuous path P+d*start -> Q+d*end over the 4 parent sub-directions), 3 fix8 (same, child direction only),
// 4 seam: the child's own interval as plain; where it escapes, each parent is reached through the short seam
// P+d*end -> Q+d*end (a blocked seam shades its hit, as fix8). Same leak protection as fix8 at about plain's cost:
// the 8 extra traces are one probe spacing long instead of a whole interval.
// Output rgb = merged radiance, a = hit coverage inside this level's own interval. Temporal blend is in place
// (each invocation owns its texel; the upper level was written by the previous dispatch).
struct Casc { lv: i32, ulv: i32, has_upper: u32, _p: u32, list: vec4u }   // list: offset, count, use list, -
struct ParentLink { idx: array<vec4i, 2>, w: array<vec4f, 2> }
@group(1) @binding(0) var<uniform> casc: Casc;
@group(1) @binding(1) var<storage, read> c_par: array<ParentLink>;
@group(1) @binding(2) var<storage, read_write> c_rad: array<vec2u>;   // all levels, rgba16f (rad_pack)
// LOD work list (per level a segment of (probe << 2) | needed << 1 | fresh); unused when casc.list.z == 0
@group(1) @binding(3) var<storage, read> work: array<u32>;

fn upper_texel(pk: i32, puv: vec2u) -> vec3f {
  let U = lvl.a[casc.ulv]; let ur = u32(U.x);
  return rad_unpack(c_rad[u32(U.y) + u32(pk) * ur * ur + puv.y * ur + puv.x]).rgb;
}
fn upper_quad(pk: i32, puv: vec2u) -> vec3f {
  return upper_texel(pk, puv) + upper_texel(pk, puv + vec2u(1u, 0u)) + upper_texel(pk, puv + vec2u(0u, 1u)) + upper_texel(pk, puv + vec2u(1u, 1u));
}

const CONE_K: f32 = 0.;
// highest level whose hits mark bounce sources (coarse levels' long rays would mark most of the scene)
const BOUNCE_MARK_LV: i32 = 0;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let A = lvl.a[casc.lv]; let C = lvl.c[casc.lv];
  let r = u32(A.x); let rr = r * r;
  var i = flat_id(gid, nwg);
  var fresh = 0.;   // 1 = probe just became active (LOD): ignore its stale history
  if (casc.list.z != 0u) {
    let t = i / rr;
    if (t >= casc.list.y) { return; }
    let e = work[casc.list.x + t];
    fresh = f32(e & 1u);
      g_mark = select(0u, 2u, (e & 2u) != 0u && casc.lv <= BOUNCE_MARK_LV);   // a probe read for visible pixels: mark what its hits read
    i = (e >> 2u) * rr + i % rr;
  } else if (i >= u32(A.w) * rr) { return; }
  // cone tracing: a direction's texel covers ~4π/r² sr, half-angle ~sqrt(π)/r; CONE_K scales it (solver.rs, CASC_CONE)
  g_cone = CONE_K * 1.7725 / f32(r);
  let k = i / rr; let j = i % rr; let uv = vec2u(j % r, j / r);
  let d = oct_dec((vec2f(uv) + .5) / f32(r) * 2. - 1.);
  let P = g_pn[A.z + i32(k)].xyz;
  let start = C.y; let end = C.z;
  let ur = f32(lvl.a[casc.ulv].x); let ubase = lvl.a[casc.ulv].z;
  var L = vec3f(0.); var a = 0.;
  let has_upper = casc.has_upper != 0u;
  var pl = ParentLink(array<vec4i, 2>(vec4i(-1), vec4i(-1)), array<vec4f, 2>(vec4f(0.), vec4f(0.)));
  var wsum = 0.;
  if (has_upper) {
    pl = c_par[k];
    for (var jj = 0; jj < 8; jj++) { if (pl.idx[jj / 4][jj % 4] >= 0) { wsum += pl.w[jj / 4][jj % 4]; } }
  }
  let puv = uv * 2u;
  let mode = frame.interp;
  var q: vec3f;
  if (has_upper && (mode == 2u || mode == 3u) && wsum > 0.) {
    for (var jj = 0; jj < 8; jj++) {
      let pk = pl.idx[jj / 4][jj % 4]; let w = pl.w[jj / 4][jj % 4];
      if (pk < 0 || w <= 0.) { continue; }
      let Q = g_pn[ubase + pk].xyz;
      if (mode == 2u) {
        var Lj = vec3f(0.); var aj = 0.;
        for (var s = 0u; s < 4u; s++) {
          let so = vec2u(s & 1u, s >> 1u);
          let di = oct_dec((vec2f(puv + so) + .5) / ur * 2. - 1.);
          let a0 = P + di * start; var v = Q + di * end - a0; let len = length(v); v /= max(len, 1e-5);
          var t = -1.; if (len > 1e-4) { t = trace_i(a0, v, 0., len, &q); }
          if (t >= 0.) { Lj += shade_hit(q); aj += 1.; } else { Lj += upper_texel(pk, puv + so); }
        }
        L += w * .25 * Lj; a += w * .25 * aj;
      } else {
        let a0 = P + d * start; var v = Q + d * end - a0; let len = length(v); v /= max(len, 1e-5);
        var t = -1.; if (len > 1e-4) { t = trace_i(a0, v, 0., len, &q); }
        if (t >= 0.) { L += w * shade_hit(q); a += w; }
        else { L += w * .25 * upper_quad(pk, puv); }
      }
    }
  } else {
    let t = trace_i(P, d, start, end, &q);
    if (t >= 0.) { L = shade_hit(q); a = 1.; }
    else if (has_upper) {
      // seam: e (the child ray's end) is in free space, since the child's interval escaped; the empty ball of
      // radius map(e) around it clears every seam shorter than that without a trace
      let e = P + d * end;
      var de = 0.; if (mode == 4u) { de = map(e).x; }
      var bq = vec3f(0.); var bw = 0.;   // blocked seams: total weight, shaded once at the first one's hit
      for (var jj = 0; jj < 8; jj++) {
        let pk = pl.idx[jj / 4][jj % 4]; let w = pl.w[jj / 4][jj % 4];
        if (pk < 0 || w <= 0.) { continue; }
        if (mode == 4u) {
          var v = g_pn[ubase + pk].xyz + d * end - e; let len = length(v);
          if (len > de) {
            v /= len; let ts = trace(e, v, 0., len);
            if (ts >= 0.) { if (bw == 0.) { bq = e + v * ts; } bw += w; continue; }
          }
        }
        L += w * .25 * upper_quad(pk, puv);
      }
      if (bw > 0.) { L += bw * shade_hit(bq); a += bw; }
    } else { L = sky(d); }
  }
  let o = u32(A.y) + i;
  c_rad[o] = rad_pack(mix(vec4f(L, a), rad_unpack(c_rad[o]), frame.temporal * (1. - fresh)));
}
