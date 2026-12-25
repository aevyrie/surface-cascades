// Indirect dispatch sizes of the passes that follow the cascades from this frame's wake lists (cascade.wgsl, solver.rs),
// from the counters of the slot run this frame: the level-0 irradiance (64 probes per workgroup), the near field (a
// probe per workgroup) and its irradiance. Run after the cascades, which queue them.
struct WakeArgsU { h: vec4u }   // h.x: the slot's irradiance counter (the near-field one follows)
@group(0) @binding(0) var<storage, read> wake: array<u32>;   // the LOD work buffer, wake lists included
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@group(0) @binding(2) var<uniform> wu: WakeArgsU;

fn put(i: u32, groups: u32) {
  let x = min(groups, 65535u);
  args[3u * i] = x; args[3u * i + 1u] = select(0u, (groups + x - 1u) / max(x, 1u), groups > 0u); args[3u * i + 2u] = 1u;
}

@compute @workgroup_size(1)
fn main() {
  let near = wake[wu.h.x + 1u];
  put(0u, (wake[wu.h.x] + 63u) / 64u);
  put(1u, near);
  put(2u, (near + 63u) / 64u);
}
