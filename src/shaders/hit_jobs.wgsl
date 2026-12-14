// The lights a ray hit evaluates itself (lookup.wgsl hit_direct's jobs: where the level-0 probes' cached direct light
// doesn't cover it, and the lights they leave out), deferred to after the workgroup's hits and run compacted: each
// round takes one job of every lane that has one left, and the first lanes evaluate them. Inline, a lane's jobs hold
// its whole SIMD group. The passes that include this file (cascade, near field) have
// hit_direct's direct_light_m call replaced by the recording (solver.rs HIT_JOB), so direct_light_m keeps one call
// site. Per lane: its jobs (bit 0: the lights in g_jdl at weight 1; bit 1 + i: light i alone), their weights, and the
// hit point and normal.
var<private> g_jobs: u32 = 0u;
var<private> g_jdl: u32 = 0u;
var<private> g_jw: array<f32, 14>;
var<private> g_jp: vec3f;
var<private> g_jn: vec3f;
var<workgroup> w_jn: atomic<u32>;   // jobs this round
var<workgroup> w_more: atomic<u32>;   // lanes with jobs left
var<workgroup> w_more_u: u32;
var<workgroup> w_job: array<vec2u, 64>;   // (lane, light mask)
var<workgroup> w_jwt: array<f32, 64>;
var<workgroup> w_jpn: array<array<vec4f, 2>, 64>;   // per lane: hit point, normal
var<workgroup> w_je: array<vec4f, 64>;   // per lane: Σ weight × direct light

// Lane li's jobs, run with the workgroup's (call in uniform control flow, workgroups of 64): Σ weight × direct light.
fn hit_jobs(li: u32) -> vec3f {
  w_jpn[li] = array<vec4f, 2>(vec4f(g_jp, 0.), vec4f(g_jn, 0.));
  w_je[li] = vec4f(0.);
  var jobs = g_jobs;
  loop {
    if (li == 0u) { atomicStore(&w_jn, 0u); atomicStore(&w_more, 0u); }
    workgroupBarrier();
    if (jobs != 0u) {
      let b = firstTrailingBit(jobs); jobs &= jobs - 1u;
      let j = atomicAdd(&w_jn, 1u);
      w_job[j] = vec2u(li, select(1u << (b - 1u), g_jdl, b == 0u)); w_jwt[j] = g_jw[b];
      if (jobs != 0u) { atomicStore(&w_more, 1u); }
    }
    workgroupBarrier();
    if (li < atomicLoad(&w_jn)) {
      let jb = w_job[li]; let pn = w_jpn[jb.x];
      w_je[jb.x] += w_jwt[li] * vec4f(direct_light_m(pn[0].xyz, pn[1].xyz, jb.y), 0.);
    }
    if (li == 0u) { w_more_u = atomicLoad(&w_more); }
    if (workgroupUniformLoad(&w_more_u) == 0u) { break; }
  }
  workgroupBarrier();
  return w_je[li].xyz;
}
