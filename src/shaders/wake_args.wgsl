// Indirect dispatch sizes of this frame's wake lists (cascade.wgsl, solver.rs): from the counters of the slot run this
// frame, per level entry its cascade dispatch (ipw slices per workgroup, at most cap slices: the schedule's grant,
// lod.rs), then the level-0 irradiance (64 probes per workgroup), the near field (a probe per workgroup) and its
// irradiance. Run before the cascade waves, for their dispatches, and again after them, when the irradiance and
// near-field counters are complete.
struct WakeArgsU { h: vec4u, ipw: array<vec4u, 16>, cap: array<vec4u, 16> }   // h: the slot's first counter, level entries
@group(0) @binding(0) var<storage, read> wake: array<u32>;   // the LOD work buffer, wake lists included
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@group(0) @binding(2) var<uniform> wu: WakeArgsU;

fn put(i: u32, groups: u32) {
  let x = min(groups, 65535u);
  args[3u * i] = x; args[3u * i + 1u] = select(0u, (groups + x - 1u) / max(x, 1u), groups > 0u); args[3u * i + 2u] = 1u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let nl = wu.h.y;
  if (i < nl) {
    let ipw = wu.ipw[i / 4u][i % 4u];
    put(i, (min(wake[wu.h.x + i], wu.cap[i / 4u][i % 4u]) + ipw - 1u) / ipw);
  } else if (i == nl) {
    put(i, (wake[wu.h.x + nl] + 63u) / 64u);
  } else if (i == nl + 1u) {
    let n = wake[wu.h.x + nl + 1u];
    put(i, n);
    put(i + 1u, (n + 63u) / 64u);
  }
}
