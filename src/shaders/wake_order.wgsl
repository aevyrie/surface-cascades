// The slices waiting in the wake slot this frame runs (cascade.wgsl), in the order they run: by key, which is the size
// of the change they were found to have (wake_key), the larger the sooner. `count` counts them per run and key, `place`
// puts a run's first `grant` in its list and hands the others on to the slot LATENCY frames ahead, where they wait
// with what is found until then: none is dropped.
// h: the slot's counter and its list, the counter and the list of the slot LATENCY frames ahead; f: the frame's words
// (cascade.wgsl), the runs' lists, the slices' stamps in `need`, this frame's stamp; n: the runs, LATENCY, the
// keys, a list's room; run: per run its grant, its list's offset, its level's first slice
struct OrderU { h: vec4u, f: vec4u, n: vec4u, run: array<vec4u, 64> }
@group(0) @binding(0) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> need: array<u32>;
@group(0) @binding(2) var<uniform> ou: OrderU;

// An entry: its run, its slice (among all levels'), whether a pixel reads its probe
struct Ent { ok: bool, run: u32, gs: u32, rd: u32, key: u32 }
fn ent(i: u32) -> Ent {
  if (i >= min(atomicLoad(&work[ou.h.x]), ou.n.w)) { return Ent(false, 0u, 0u, 0u, 0u); }
  let e = atomicLoad(&work[ou.h.y + i]); let gs = (e >> 1u) & 0xffffffu;
  return Ent(true, e >> 25u, gs, e & 1u, min(need[ou.f.z + 4u * gs + 1u] & 31u, ou.n.z - 1u));
}
fn hist(run: u32, key: u32) -> u32 { return ou.f.x + ou.n.x + run * ou.n.z + key; }

@compute @workgroup_size(64)
fn count(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let e = ent((wid.x + wid.y * nwg.x) * 64u + li);
  if (e.ok) { atomicAdd(&work[hist(e.run, e.key)], 1u); }
}

@compute @workgroup_size(64)
fn place(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let e = ent((wid.x + wid.y * nwg.x) * 64u + li); if (!e.ok) { return; }
  let R = ou.run[e.run];
  var at = atomicAdd(&work[hist(e.run, e.key) + ou.n.x * ou.n.z], 1u);
  for (var k = e.key + 1u; k < ou.n.z; k++) { at += atomicLoad(&work[hist(e.run, k)]); }
  if (at < R.x) {
    atomicStore(&work[ou.f.y + R.y + at], ((e.gs - R.z) << 2u) | (e.rd << 1u));
    atomicAdd(&work[ou.f.x + e.run], 1u);
    return;
  }
  need[ou.f.z + 4u * e.gs + 1u] = ((ou.f.w + ou.n.y) << 5u) | e.key;
  let n = atomicAdd(&work[ou.h.z], 1u);
  if (n < ou.n.w) { atomicStore(&work[ou.h.w + n], (e.run << 25u) | (e.gs << 1u) | e.rd); }
}
