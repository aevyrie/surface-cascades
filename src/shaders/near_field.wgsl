// LOD near field. A level-i probe's merged radiance covers [start_i, inf) only;
// when pixels read level i directly (outside level i-1's range) the missing [0, start_i) matters. For every listed
// probe of level >= 1: trace [0, start) in RN x RN octahedral directions and store each hit's radiance with alpha 1;
// a miss stores alpha 0. The probe's integration (near_irr.wgsl) takes a miss from its merged radiance as that stands
// then, so light from beyond start needs no rays when it changes. Which probes trace: lod.rs NEAR_TRACES.
const RN: u32 = 8u;
// offset, count, near base (first global probe of level 1)
struct NearU { list: vec4u }
@group(1) @binding(0) var<uniform> nu: NearU;
@group(1) @binding(1) var<storage, read> work: array<u32>;   // global probe << 1
@group(1) @binding(2) var<storage, read_write> near_out: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = flat_id(gid, nwg);
  let t = i / (RN * RN);
  if (t >= nu.list.y) { return; }
  let j = i % (RN * RN);
  let g = i32(work[nu.list.x + t] >> 1u);
  let d = oct_dec((vec2f(vec2u(j % RN, j / RN)) + .5) / f32(RN) * 2. - 1.);
  var q: vec3f; var L = vec4f(0.);
  if (trace_i(g_pn[g].xyz, d, 0., lvx.c[entry_of(g)].y, &q) >= 0.) { L = vec4f(shade_hit(q, d), 1.); }
  near_out[u32(g - i32(nu.list.z)) * RN * RN + j] = L;
}
