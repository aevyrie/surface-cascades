// LOD near field. A level-i probe's merged radiance covers [start_i, inf) only;
// when pixels read level i directly (outside level i-1's range) the missing [0, start_i) matters. For every updated
// probe of level >= 1: trace [0, start) in RN x RN octahedral directions; on a miss use the stored merged radiance
// (box average of the level's r/RN x r/RN texels for that direction). The irradiance pass (near mode) then
// integrates these tiles into the probe's data instead of its merged radiance.
const RN: u32 = 8u;
struct NearU { list: vec4u }   // offset, count, near base (first global probe of level 1), -
@group(1) @binding(0) var<uniform> nu: NearU;
@group(1) @binding(1) var<storage, read> work: array<u32>;   // global probe << 1
@group(1) @binding(2) var<storage, read_write> near_out: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(gid, nwg);
  let t = i / (RN * RN); let on = t < nu.list.y;
  var L = vec3f(0.); var o = 0u;
  if (on) {
    let j = i % (RN * RN); let uv = vec2u(j % RN, j / RN);
    let g = i32(work[nu.list.x + t] >> 1u);
    let lv = entry_of(g);
    let A = lvx.a[lv]; let k = g - A.z; let r = A.x; let b = max(r / i32(RN), 1);
    let d = oct_dec((vec2f(uv) + .5) / f32(RN) * 2. - 1.);
    var q: vec3f;
    let tt = trace_i(g_pn[g].xyz, d, 0., lvx.c[lv].y, &q);
    if (tt >= 0.) { L = shade_hit(q); }
    else {
      let base = A.y + k * r * r; let t0 = vec2i(uv) * b;
      for (var y = 0; y < b; y++) { for (var x = 0; x < b; x++) { L += rad_unpack(g_rad[base + (t0.y + y) * r + t0.x + x]).rgb; } }
      L /= f32(b * b);
    }
    o = u32(g - i32(nu.list.z)) * RN * RN + j;
  }
  // the lights the hit evaluates itself, with the workgroup's (hit_jobs.wgsl)
  let J = hit_jobs(li);
  if (on) { near_out[o] = vec4f(L + g_alb / PI * J, 1.); }
}
