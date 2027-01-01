// What light_walk.wgsl, light_lists.wgsl and light_sight.wgsl share.
// used: [0] how many lights changed this frame; [1] 1: every block is due (the first frame, or one whose marks don't say what
// happened since the last); [2] where the blocks' words start (light_lists.wgsl), [3] and [4] the two lists of nodes; [5], [6] a bit per
// level entry: its window moved; then per light that changed WAS words: its number, its middle and its range as they were (a range of 0:
// no end; below 0: it was off).
@group(1) @binding(0) var<storage, read_write> used: array<atomic<u32>>;
const WAS: u32 = 5u;       // = lights.rs
const WAS_AT: u32 = 7u;    // = lights.rs
const THE_WORLD: u32 = 0xffffffffu;   // in a list: the world's record
const MOVER_PAST: f32 = .05;          // how near a moving object counts as in a block
fn n_changed() -> u32 { return min(atomicLoad(&used[0]), n_lights()); }
fn every() -> bool { return atomicLoad(&used[1]) != 0u; }
fn node_list(l: u32) -> u32 { return atomicLoad(&used[3u + l]); }
// the words of the record at `at`
fn used_at(at: i32) -> u32 { return atomicLoad(&used[2]) + (2u + 2u * mask_words()) * u32((at - lvx.st.w) / REC_WORDS); }
// A node in a list: its place, 8 bits an axis (a window has at most 1023 blocks along one: block_first), and its entry
fn node_pack(T: vec4i) -> u32 { return u32(T.x | (T.y << 8u) | (T.z << 16u) | (T.w << 24u)); }
fn node_unpack(v: u32) -> vec4i { return vec4i((vec4u(v) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u)); }
// the place of the i-th of its 64 blocks
fn node_block(n: vec3i, i: u32) -> vec3i { return 4 * n + vec3i((vec3u(i) >> vec3u(0u, 2u, 4u)) & vec3u(3u)); }
// the block of the window at place m
fn block_here(e: i32, m: vec3i) -> vec3i { let b = m - block_first(e); return select(b, b + block_dims(e), b < vec3i(0)); }
// What light_sight.wgsl looks at: every block where something moves that su.mv doesn't list; else where a record was made anew or a cell got
// a probe this frame, or a probe's factors told something new in this or the last (whose marks may have come after its look, and
// its own are for the next)
fn all_due() -> bool { return every() || frame.static_lights.z != 0u; }
fn sight_due(at: i32) -> bool {
  let F = u32(frame.lod2.w);
  return newest(at, (1u << u32(M_PLACED)) | (1u << u32(M_LAMPS))) >= F || newest(at, 1u << u32(M_FACTORS)) + 1u >= F;
}
