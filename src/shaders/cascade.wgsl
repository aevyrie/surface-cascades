// One cascade level: trace this level's interval, merge with the level above where the ray escapes. The merge
// reaches each parent through the short seam from the child ray's end e = P+d*end to the parent's ray start Q+d*end;
// a blocked seam means the parent's ray starts behind an occluder, so its radiance is replaced by the occluder's
// (the texel's blocked seams share one shaded hit). A parent whose start Q+d*end is inside solid has no radiance
// along d and is left out, the others' weights renormalised. Seams are one probe spacing long, not a whole interval. The child
// texel reads the parent's 2x2 texels, whose rays start at Q+d'*end for their own directions d': each is reached from
// Q+d*end by a second, shorter seam (the angular offset times end), so a parent beside a wall can't read the far
// side through a texel whose start the central seam doesn't see.
// Output rgb = merged radiance, a = hit coverage inside this level's own interval. Temporal blend is in place
// (each invocation owns its texel; the upper level was written by an earlier dispatch).
// One dispatch runs a dependency wave (solver.rs): the level entries whose parent entries ran in earlier waves, each
// over its own whole workgroups from its first workgroup wg0.
struct Casc { lv: i32, ulv: i32, has_upper: u32, wg0: u32, list: vec4u }   // list: offset, count, use list, -
struct Wave { n: vec4u, seg: array<Casc, 16> }   // n.x = entries (MAX_STACKS)
struct ParentLink { idx: array<vec4i, 2>, w: array<vec4f, 2> }
@group(1) @binding(0) var<uniform> wave: Wave;
var<private> casc: Casc;   // this workgroup's level entry
@group(1) @binding(1) var<storage, read> c_par: array<ParentLink>;   // per global probe index
@group(1) @binding(2) var<storage, read_write> c_rad: array<vec2u>;   // all levels, rgba16f (rad_pack)
// LOD work list (per level a segment of (probe << 2) | needed << 1 | fresh); unused when casc.list.z == 0
@group(1) @binding(3) var<storage, read> work: array<u32>;

fn upper_texel(pk: i32, puv: vec2u) -> vec3f {
  let U = lvx.a[casc.ulv]; let ur = u32(U.x);
  return rad_unpack(c_rad[u32(U.y) + u32(pk) * ur * ur + puv.y * ur + puv.x]).rgb;
}
// The child texel's radiance: the m x m parent texels it covers (puv .. puv + m - 1; m = 2, or 1 where a ring stack's
// top level merges into the next stack's, of the same resolution), weighted by their solid angles, and at a
// stack's level 0 also by the cosine about the probe normal qn (see the cascade's main: qn = 0 elsewhere). qs = Q+d*end,
// the start the central seam reached; a texel whose start Q+d'*end lies outside the empty ball around qs (radius
// rq) is reached by a seam from qs, and a blocked one is replaced by the occluder's radiance: rgb, the unblocked
// texels' share of the radiance; a, the blocked texels' share of the weight, with their seam hit in *bq.
fn upper_quad(pk: i32, puv: vec2u, m: u32, qn: vec3f, qs: vec3f, rq: f32, q0: vec3f, end: f32, bq: ptr<function, vec3f>) -> vec4f {
  let ur = f32(lvx.a[casc.ulv].x); var s = vec4f(0.); var w = 0.; var sc = vec4f(0.); var wc = 0.; var nb = 0;
  for (var i = 0u; i < m * m; i++) {
    let t = puv + vec2u(i % m, i / m);
    let tx = oct_texel((vec2f(t) + .5) / ur * 2. - 1.);
    var Lt = vec4f(upper_texel(pk, t), 0.);
    var v = q0 + tx.xyz * end - qs; let len = length(v);
    if (len > rq) {
      v /= len; let ts = trace(qs, v, 0., len);
      if (ts >= 0.) { Lt = vec4f(0., 0., 0., 1.); if (nb == 0) { *bq = qs + v * ts; } nb++; }
    }
    s += tx.w * Lt; w += tx.w;
    let cw = tx.w * max(dot(qn, tx.xyz), 0.); sc += cw * Lt; wc += cw;
  }
  if (wc > 0.) { return sc / wc; }
  return s / w;
}

const CONE_K: f32 = 0.;
// a slice's luminance change, relative to its probe's total, that marks it as changed (well above rgba16f's 0.05%
// rounding)
const CHANGE_REL: f32 = .02;
// highest level whose hits mark bounce sources (coarse levels' long rays would mark most of the scene)
const BOUNCE_MARK_LV: i32 = 0;
// per workgroup slot (a probe, or a 64-texel slice of one): Σ|Δ luminance|, Σ luminance (fixed point), reads,
// changed reads
var<workgroup> w_acc: array<atomic<u32>, 16>;
const ACC_Q: f32 = 4096.;
const SLICE: u32 = 64u;   // = lod.rs SLICE
// slices per probe of an r x r map (= lod.rs units_per_probe): at most SLICE texels each, at least r / 4
fn slices(r: u32) -> u32 { return max(max(r * r / SLICE, r / 4u), 1u); }
var<private> g_dlum: f32 = 0.;   // this texel's |Δ luminance| and luminance
var<private> g_lum: f32 = 0.;
var<private> g_jk: vec3f;   // the texel's factor on its hit's direct light (hit_jobs.wgsl): albedo / π × the hit's share
// the texel's merged (L, a) before its hit's direct light, its radiance index, and the weight of its history
var<private> g_out: vec4f;
var<private> g_o: u32;
var<private> g_hist: f32;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 16u) { atomicStore(&w_acc[li], 0u); }
  workgroupBarrier();
  // this workgroup's level entry: the last one starting at or before it
  let wg = wid.x + wid.y * nwg.x;
  var sg = 0u;
  for (var s = 1u; s < wave.n.x; s++) { if (wg >= wave.seg[s].wg0) { sg = s; } }
  casc = wave.seg[sg];
  // x: global probe index + 1 (0 = no texel), y: global slice index
  let res = texel((wg - casc.wg0) * 64u + li);
  // its hit's direct light, with the workgroup's
  let J = hit_jobs(li);
  if (res.x > 0.) {
    let L = g_out + vec4f(g_jk * J, 0.);
    let old = rad_unpack(c_rad[g_o]);
    let nw = mix(L, old, g_hist);
    c_rad[g_o] = rad_pack(nw);
    // the texel's change, summed per slice below (lod.rs schedules changed slices on the latency deadline). The rays
    // are deterministic, so any change beyond the rgba16f rounding is a change of the probe's inputs.
    let lo = dot(old.rgb, vec3f(.2126, .7152, .0722)); let ln = dot(nw.rgb, vec3f(.2126, .7152, .0722));
    g_dlum = abs(ln - lo); g_lum = max(lo, ln);
  }
  let rr = u32(lvx.a[casc.lv].x) * u32(lvx.a[casc.lv].x);
  let span = rr / slices(u32(lvx.a[casc.lv].x)); let slot = li / span;
  if (res.x > 0.) {
    atomicAdd(&w_acc[slot * 4u], u32(min(g_dlum * ACC_Q, 1e6)));
    atomicAdd(&w_acc[slot * 4u + 1u], u32(min(g_lum * ACC_Q, 1e6)));
    atomicAdd(&w_acc[slot * 4u + 2u], g_reads);
    atomicAdd(&w_acc[slot * 4u + 3u], g_creads);
  }
  workgroupBarrier();
  // the slot's first texel decides for the slice: changed if its luminance moved by more than CHANGE_REL of the
  // whole probe's (what its readers receive; the other slices' totals are their last stored ones), in this update
  // or since it was last marked, so a dim slice or a single direction doesn't count on its own but slow drift does;
  // woken with the fraction of its reads that changed
  if (res.x > 0. && li % span == 0u && frame.lod2.w > 0.) {
    let gk = 4u * u32(res.x - 1.);
    let su = u32(lvl.num.y) * 4u;
    let gu = su + 4u * u32(res.y);
    let st = u32(frame.lod2.w);
    let dl = f32(atomicLoad(&w_acc[slot * 4u])); let lu = atomicLoad(&w_acc[slot * 4u + 1u]);
    g_need[gu + 2u] = lu;
    let upl = rr / span; let u0 = u32(res.y) - (u32(res.y) - u32(lvx.c[casc.lv].w)) % upl;
    var tot = 0.;
    for (var s = 0u; s < upl; s++) { tot += f32(g_need[su + 4u * (u0 + s) + 2u]); }
    // drift: small steps (bounce convergence) add up against the luminance the slice had when last marked
    let lim = CHANGE_REL * max(tot, f32(lu));
    if (dl > lim || abs(f32(lu) - f32(g_need[gu + 3u])) > lim) { g_need[gk + 2u] = st; g_need[gu] = st; g_need[gu + 3u] = lu; }
    let rd = atomicLoad(&w_acc[slot * 4u + 2u]); let cr = atomicLoad(&w_acc[slot * 4u + 3u]);
    if (cr > 0u) { g_need[gu + 1u] = (st << 8u) | u32(ceil(255. * f32(cr) / f32(max(rd, 1u)))); }
  }
}

fn texel(i0: u32) -> vec2f {
  let A = lvx.a[casc.lv]; let C = lvx.c[casc.lv];
  let r = u32(A.x); let rr = r * r;
  var i = i0;
  g_watch = frame.lod2.w > 0.;
  var fresh = 0.;   // 1 = probe just became active (LOD): ignore its stale history
  if (casc.list.z != 0u) {
    let span = rr / slices(r);
    let t = i / span;
    if (t >= casc.list.y) { return vec2f(0.); }
    let e = work[casc.list.x + t];
    fresh = f32(e & 1u);
      g_mark = select(0u, 2u, (e & 2u) != 0u && casc.lv % lvx.st.x <= BOUNCE_MARK_LV);   // a probe read for visible pixels: mark what its hits read
    i = (e >> 2u) * span + i % span;   // slices are consecutive within a probe
  } else if (i >= u32(A.w) * rr) { return vec2f(0.); }
  // cone tracing: a direction's texel covers ~4π/r² sr, half-angle ~sqrt(π)/r; CONE_K scales it (solver.rs, CASC_CONE)
  g_cone = CONE_K * 1.7725 / f32(r);
  let k = i / rr; let j = i % rr; let uv = vec2u(j % r, j / r);
  let d = oct_dec((vec2f(uv) + .5) / f32(r) * 2. - 1.);
  let P = g_pn[A.z + i32(k)].xyz;
  let start = C.y; let end = C.z;
  let ubase = lvx.a[casc.ulv].z;
  var L = vec3f(0.); var a = 0.; var q: vec3f;
  var hq = vec3f(0.); var hw = 0.;   // the texel's one shaded hit and its weight
  let m = max(u32(lvx.a[casc.ulv].x) / r, 1u); let puv = uv * m;
  // level 0 texels are what the probe's irradiance integrates: their merged part is the parent texels' mean weighted
  // by the cosine about the probe normal, so the 4 x 4 map's cosine integral resolves the parents' 8 x 8 directions
  var qn = vec3f(0.); if (casc.lv % lvx.st.x == 0) { qn = g_pn[lvl.num.y + A.z + i32(k)].xyz; }
  let t = trace_i(P, d, start, end, &q);
  if (t >= 0.) { hq = q; hw = 1.; a = 1.; }
  else if (casc.has_upper != 0u) {
    let pl = c_par[A.z + i32(k)];
    // e (the child ray's end) is in free space, since the child's interval escaped; the empty ball of radius
    // map(e) around it clears every seam shorter than that without a trace
    let e = P + d * end;
    let de = map(e).x;
    var bq = vec3f(0.); var bw = 0.;   // blocked seams: total weight, shaded once at the first one's hit
    // A parent whose ray for d starts inside solid holds no radiance along d: the others share its weight. Only when
    // every parent's start is inside solid does the texel take the radiance of the occluder its seam meets.
    var wt = 0.; var qx = vec3f(0.); var nx = false;
    for (var jj = 0; jj < 8; jj++) {
      let pk = pl.idx[jj / 4][jj % 4]; let w = pl.w[jj / 4][jj % 4];
      if (pk < 0 || w <= 0.) { continue; }
      let q0 = g_pn[ubase + pk].xyz; let qs = q0 + d * end; let dq = map(qs).x;
      if (dq < 0.) { qx = qs; nx = true; continue; }
      wt += w;
      var v = qs - e; let len = length(v);
      if (len > de) {
        v /= len; let ts = trace(e, v, 0., len);
        if (ts >= 0.) { if (bw == 0.) { bq = e + v * ts; } bw += w; continue; }
      }
      watch_read(ubase + pk);
      var bt = vec3f(0.);
      let u = upper_quad(pk, puv, m, qn, qs, dq, q0, end, &bt);
      L += w * u.rgb;
      if (u.a > 0.) { if (bw == 0.) { bq = bt; } bw += w * u.a; }
    }
    if (wt > 0.) {
      if (bw > 0.) { hq = bq; hw = bw / wt; a += bw; }
      L /= wt; a /= wt;
    } else if (nx) {
      var v = qx - e; let len = length(v); v /= len;
      hq = e + v * max(trace(e, v, 0., len), 0.); hw = 1.; a = 1.;
    }
  } else { L = sky(d); }
  if (hw > 0.) { L += hw * shade_hit(hq); g_jk = hw * g_alb / PI; }
  g_out = vec4f(L, a); g_o = u32(A.y) + i; g_hist = frame.temporal * (1. - fresh);
  return vec2f(f32(A.z + i32(k) + 1), C.w + f32(i / (rr / slices(r))));
}
