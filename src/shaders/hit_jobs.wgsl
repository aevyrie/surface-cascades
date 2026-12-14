// A ray hit's direct light (lookup.wgsl hit_direct), deferred to after the workgroup's hits and run compacted: the
// hits that read their shadow factors from the probes (no march) on the first lanes, those that march every light on
// the last, so a march holds as few SIMD groups as it can. The passes that include this file (cascade, near field)
// have hit_direct's direct_light_m call replaced by the recording (solver.rs HIT_JOB), so direct_light_m keeps one
// call site. Per lane: whether its hit has a job, the hit point and normal, and hit_direct's g_vis_in / g_vis_use.
var<private> g_job: bool = false;
var<private> g_jp: vec3f;
var<private> g_jn: vec3f;
var<private> g_jv: vec4u;
var<private> g_ju: u32;
var<workgroup> w_jn: array<atomic<u32>, 2>;   // jobs from the front (cached), from the back (marched)
var<workgroup> w_job: array<u32, 64>;   // per slot: its lane (64: none)
var<workgroup> w_jpn: array<array<vec4f, 2>, 64>;   // per slot: hit point, normal
var<workgroup> w_jv: array<vec4u, 64>;   // per slot: g_vis_in
var<workgroup> w_ju: array<u32, 64>;   // per slot: g_vis_use
var<workgroup> w_je: array<vec4f, 64>;   // per lane: its direct light

// Lane li's direct light, run with the workgroup's (call in uniform control flow, workgroups of 64).
fn hit_jobs(li: u32) -> vec3f {
  if (li < 2u) { atomicStore(&w_jn[li], 0u); }
  w_job[li] = 64u; w_je[li] = vec4f(0.);
  workgroupBarrier();
  if (g_job) {
    var j = 0u;
    if (g_ju != 0u) { j = atomicAdd(&w_jn[0], 1u); } else { j = 63u - atomicAdd(&w_jn[1], 1u); }
    w_job[j] = li; w_jpn[j] = array<vec4f, 2>(vec4f(g_jp, 0.), vec4f(g_jn, 0.)); w_jv[j] = g_jv; w_ju[j] = g_ju;
  }
  workgroupBarrier();
  let o = w_job[li];
  if (o < 64u) {
    let pn = w_jpn[li];
    g_vis_in = w_jv[li]; g_vis_use = w_ju[li];
    w_je[o] = vec4f(direct_light_m(pn[0].xyz, pn[1].xyz, SH_LIFT, 0x1fffu), 0.);
    g_vis_use = 0u;
  }
  workgroupBarrier();
  return w_je[li].xyz;
}
