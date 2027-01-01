// Indirect dispatch sizes of the passes that follow the cascades from this frame's wake slot (cascade.wgsl, solver.rs),
// from its counters: the level-0 irradiance (64 probes per workgroup) and the coarse probes' (one per workgroup); and of
// the next frame's wake_order.wgsl (64 slices per workgroup), whose slot takes no more slices by then. Run after the
// cascades, which queue them.
struct WakeArgsU { h: vec4u }   // h.x: the slot's level-0 counter (the coarse one follows), h.y: the next slot's slices
@group(0) @binding(0) var<storage, read> wake: array<u32>;   // the LOD work buffer, wake lists included
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@group(0) @binding(2) var<uniform> wu: WakeArgsU;

fn put(i: u32, groups: u32) {
  let x = min(groups, 65535u);
  args[3u * i] = x; args[3u * i + 1u] = select(0u, (groups + x - 1u) / max(x, 1u), groups > 0u); args[3u * i + 2u] = 1u;
}

@compute @workgroup_size(1)
fn main() {
  put(0u, (wake[wu.h.x] + 63u) / 64u);
  put(1u, wake[wu.h.x + 1u]);
  put(2u, (wake[wu.h.y] + 63u) / 64u);
}
