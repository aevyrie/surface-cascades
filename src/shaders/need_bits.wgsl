// What the scheduler reads of the contribution stamps (lod.rs apply_marks): per probe whether its direct (bit 0) and its
// bounce stamp (bit 1) are newer than the horizon, 16 probes to a word, then in one word the newest stamp of any probe.
struct NeedU { n: u32, horizon: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<storage, read> need: array<u32>;
@group(0) @binding(1) var<storage, read_write> bits: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> nu: NeedU;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gid.x + gid.y * nw.x * 64u;
  if (16u * i >= nu.n) { return; }
  var w = 0u; var newest = 0u;
  for (var j = 0u; j < min(16u, nu.n - 16u * i); j++) {
    let k = 4u * (16u * i + j);
    let s = vec3u(need[k], need[k + 1u], need[k + 2u]);
    w |= (u32(s.x > nu.horizon) | (u32(s.y > nu.horizon) << 1u)) << (2u * j);
    newest = max(newest, max(s.x, max(s.y, s.z)));
  }
  atomicStore(&bits[i], w);
  atomicMax(&bits[(nu.n + 15u) / 16u], newest);
}
