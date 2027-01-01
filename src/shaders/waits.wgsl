// The slices of the probes' maps that wait to run (schedule.wgsl, which takes them; cascade.wgsl, which finds them changed): a word per
// slice says for which of its sub-units it waits (its low 8 bits) and under which keys (a bit each from WAIT_KEY on; the highest
// counts). A key is the size of the change the slice still has to follow (cascade.wgsl wake_key), or NOW for what a moving object
// reached or what merges other parents than before; the odd ones are those of probes a pixel reads. Per node of WAIT_NODE slices lie
// its waiting ones as a bit each, a mask per key, so those of a key are found without a look at the others, then per key how many
// sub-units wait, and schedule.wgsl's words: the slice from which the node goes on with a key only part of which runs, and how much of
// it does this frame. A node holds every WAIT_TURNS-th slice of a stretch: a slice runs on its turn, one frame in so many, and NOW in any.
// q: where in `work` the slices' words and the nodes start.
const SIZES: u32 = 9u;
const NOW: u32 = 2u * SIZES;
const KEYS: u32 = NOW + 2u;
const WAIT_TURNS: u32 = 4u;   // = LATENCY
const WAIT_NODE: u32 = 1024u;
const WAIT_MASKS: u32 = WAIT_NODE / 32u;
const WAIT_WORDS: u32 = (WAIT_MASKS + 1u) * KEYS + 2u;
const WAIT_KEY: u32 = 8u;
fn wait_node(q: vec2u, node: u32) -> u32 { return q.y + node * WAIT_WORDS; }
fn wait_mask(at: u32, w: u32, key: u32) -> u32 { return at + w * KEYS + key; }
fn wait_count(at: u32, key: u32) -> u32 { return at + WAIT_MASKS * KEYS + key; }
fn wait_from(at: u32) -> u32 { return at + (WAIT_MASKS + 1u) * KEYS; }
fn wait_part(at: u32) -> u32 { return wait_from(at) + 1u; }
// slice x of a node, among all levels' (the stretches are WAIT_TURNS nodes long)
fn wait_slice(node: u32, x: u32) -> u32 { return (node / WAIT_TURNS * WAIT_NODE + x) * WAIT_TURNS + node % WAIT_TURNS; }
fn wait_turn(node: u32, stamp: u32) -> bool { return (node + stamp) % WAIT_TURNS == 0u; }
fn wait_subs(w: u32) -> u32 { return countOneBits(w & ((1u << WAIT_KEY) - 1u)); }
// Slice gs's word went from `old` to `now`. Threads that change one at once each account for their own step
fn wait_moved(q: vec2u, gs: u32, old: u32, now: u32) {
  let x = gs / WAIT_TURNS; let at = wait_node(q, x / WAIT_NODE * WAIT_TURNS + gs % WAIT_TURNS); let w = x % WAIT_NODE / 32u; let b = 1u << (x % 32u);
  let k0 = firstLeadingBit(old >> WAIT_KEY); let k1 = firstLeadingBit(now >> WAIT_KEY); let same = old != 0u && now != 0u && k0 == k1;
  if (old != 0u) { atomicSub(&work[wait_count(at, k0)], wait_subs(old)); if (!same) { atomicXor(&work[wait_mask(at, w, k0)], b); } }
  if (now != 0u) { atomicAdd(&work[wait_count(at, k1)], wait_subs(now)); if (!same) { atomicXor(&work[wait_mask(at, w, k1)], b); } }
}
// Slice gs waits for the sub-units in `subs`, under `key` or the larger one it has
fn wait_for(q: vec2u, gs: u32, key: u32, subs: u32) {
  let add = (1u << (WAIT_KEY + key)) | subs; if ((atomicLoad(&work[q.x + gs]) & add) == add) { return; }
  let old = atomicOr(&work[q.x + gs], add);
  if ((old | add) != old) { wait_moved(q, gs, old, old | add); }
}
// It waits no longer: its word
fn wait_end(q: vec2u, gs: u32) -> u32 {
  let old = atomicExchange(&work[q.x + gs], 0u); if (old != 0u) { wait_moved(q, gs, old, 0u); }
  return old;
}
