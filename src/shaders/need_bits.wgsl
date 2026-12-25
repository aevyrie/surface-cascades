// What the scheduler reads of the contribution stamps (lod.rs apply_marks): per probe whether its direct (bit 0) and its
// bounce stamp (bit 1) are newer than the horizon, 16 probes to a word; then per probe whether its radiance changed after
// the newest stamp the CPU holds, 32 to a word; then in one word the newest stamp of any probe.
struct NeedU { n: u32, horizon: u32, newest: u32, _p: u32 }
@group(0) @binding(0) var<storage, read> need: array<u32>;
@group(0) @binding(1) var<storage, read_write> bits: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> nu: NeedU;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gid.x + gid.y * nw.x * 64u;
  if (32u * i >= nu.n) { return; }
  let n16 = (nu.n + 15u) / 16u; let n32 = (nu.n + 31u) / 32u;
  var w = vec2u(0u); var c = 0u; var newest = 0u;
  for (var j = 0u; j < min(32u, nu.n - 32u * i); j++) {
    let k = 4u * (32u * i + j);
    let s = vec3u(need[k], need[k + 1u], need[k + 2u]);
    w[j / 16u] |= (u32(s.x > nu.horizon) | (u32(s.y > nu.horizon) << 1u)) << (2u * (j % 16u));
    c |= u32(s.z > nu.newest) << j;
    newest = max(newest, max(s.x, max(s.y, s.z)));
  }
  atomicStore(&bits[2u * i], w.x);
  if (2u * i + 1u < n16) { atomicStore(&bits[2u * i + 1u], w.y); }
  atomicStore(&bits[n16 + i], c);
  atomicMax(&bits[n16 + n32], newest);
}
