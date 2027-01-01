// LOD near field. A level-i probe's merged radiance covers [start_i, inf) only;
// when pixels read level i directly (outside level i-1's range) the missing [0, start_i) matters. For every listed
// probe of level >= 1: trace [0, start) in RN x RN octahedral directions and store alpha 1 for a hit, whose radiance
// hit_shade.wgsl adds; a miss stores alpha 0. The radiance starts as the emitters' (hit.wgsl emit_texel). The probe's integration (near_irr.wgsl) takes a miss from its merged radiance as that stands
// then, so light from beyond start needs no rays when it changes. Which probes trace: lod.rs NEAR_TRACES.
const RN: u32 = 8u;
// offset, count, near base (first global probe of level 1)
struct NearU { list: vec4u }
@group(1) @binding(0) var<uniform> nu: NearU;
@group(1) @binding(1) var<storage, read_write> work: array<atomic<u32>>;   // global probe << 1
@group(1) @binding(2) var<storage, read_write> near_out: array<vec4f>;
@group(1) @binding(3) var<uniform> disp: Disp;   // d.x: the list's first probe of the dispatch

// the emitters in the probe's near field, a bit for those whose numbers are the same modulo 64: a workgroup is one probe's
// texels, and each looks at the emitters of one bit
var<workgroup> w_on: array<atomic<u32>, 2>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(gid, nwg);
  let t = disp.d.x + i / (RN * RN);
  let ok = t < nu.list.y;
  let j = i % (RN * RN);
  var g = 0; if (ok) { g = i32(atomicLoad(&work[nu.list.x + t]) >> 1u); }
  for (var k = i32(li); ok && k < n_emitters(); k += 64) {
    if (emit_near_by(emitter(k), g_pn[g].xyz, 0., lvx.c[entry_of(g)].y)) { atomicOr(&w_on[li / 32u], 1u << (li % 32u)); break; }
  }
  workgroupBarrier();
  if (!ok) { return; }
  emit_on = vec2u(atomicLoad(&w_on[0]), atomicLoad(&w_on[1]));
  let d = oct_dec((vec2f(vec2u(j % RN, j / RN)) + .5) / f32(RN) * 2. - 1.);
  var q: vec3f; let to = u32(g - i32(nu.list.z)) * RN * RN + j;
  let P = g_pn[g].xyz; let end = lvx.c[entry_of(g)].y; let hit = trace_i(P, d, 0., end, &q) >= 0.;
  near_out[to] = vec4f(emit_texel(P, vec2f(vec2u(j % RN, j / RN)) + .5, i32(RN), 0., end, vec3f(0.), EMIT_WORLD), select(0., 1., hit));
  if (hit) { hit_put(HIT_NEXT, q, d, 1., ray_gap(P, q, RN), to, 0u); }
}
