// A few words from one buffer to another, by one thread (words.rs): the numbers a pass counted become the dispatch sizes of
// the passes after it, and start from 0 again.
struct Moves { copy: array<vec4u, 2>, zero: array<vec4u, 3> }   // from, to, how many; then the words of src to clear: from, how many
@group(0) @binding(0) var<uniform> mu: Moves;
@group(0) @binding(1) var<storage, read_write> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(1)
fn main() {
  for (var c = 0u; c < 2u; c++) {
    let m = mu.copy[c]; for (var i = 0u; i < m.z; i++) { dst[m.y + i] = src[m.x + i]; }
  }
  for (var c = 0u; c < 3u; c++) {
    let m = mu.zero[c]; for (var i = 0u; i < m.y; i++) { src[m.x + i] = 0u; }
  }
}
