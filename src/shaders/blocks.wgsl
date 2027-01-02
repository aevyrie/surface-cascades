// The blocks: each level entry's window is cut into blocks of 4^3 cells, aligned to the world (to lvl.bmin, as the cells are). A block
// keeps its place among its entry's as the window moves: its coordinates modulo how many the window touches. 4^3 places make a
// node, 4^3 of those a top. Each of the three has MARK_WORDS words in g_need (lvx.marks: where an entry's start): per kind the newest
// frame (frame.lod2.w) in which something of it happened there. What goes through the probes or the lights starts at the tops and
// leaves out what has nothing newer than its own last look (`newest`). Threads that mark one at once write the same frame.
// Needs lvx (entries.wgsl) and g_need's words as need_at, need_put.
const BLOCK: i32 = 4;      // = blocks.rs
const TREE: i32 = 3;
const MARK_WORDS: i32 = 10;
const M_PLACED: i32 = 0;   // a cell got a probe
const M_LIGHT: i32 = 1;    // the light that a probe stores changed
const M_READ: i32 = 2;     // a probe is read that wasn't for HOLD frames
const M_LINKS: i32 = 3;    // a probe's parents are others, started, or saw light change
const M_FIELD: i32 = 4;    // the static geometry changed
const M_MOVER: i32 = 5;    // it holds a probe, and an object that moved this frame touches it, where it was or where it is
const M_LAMPS: i32 = 6;    // a light that changed reaches it or did, or its record (light_map.wgsl) was made anew
const M_FACTORS: i32 = 7;  // a probe in or next to it has new shadow factors
const M_HAS: i32 = 8;      // (no frame) 1: it holds a probe
const M_SEEN: i32 = 9;     // schedule.wgsl last went through it
const HOLD: u32 = 16u;     // frames for which a probe counts as read after it was
// how many blocks entry e's window touches along each axis; how far its first cell lies into its first block; and the place of
// that block (blocks.rs window)
fn block_dims(e: i32) -> vec3i { return (lvx.b[e].xyz + 2 * BLOCK - 2) / BLOCK; }
fn block_org(e: i32) -> vec3i { return (lvx.lo[e].www >> vec3u(0u, 2u, 4u)) & vec3i(BLOCK - 1); }
fn block_first(e: i32) -> vec3i { return (lvx.hi[e].www >> vec3u(0u, 10u, 20u)) & vec3i(1023); }
// the place of window cell c's block
fn cell_block(e: i32, c: vec3i) -> vec3i {
  let B = block_dims(e); let w = (c + block_org(e)) / BLOCK + block_first(e); return select(w, w - B, w >= B);
}
// the window cell that is the i-th of entry e's in the cell index
fn index_cell(e: i32, i: i32) -> vec3i {
  let B = lvx.b[e]; let c = vec3i(i % B.x, (i / B.x) % B.y, i / (B.x * B.y)) - lvx.o[e].xyz; return select(c, c + B.xyz, c < vec3i(0));
}
// The places of level t (0: blocks, 1: nodes, 2: tops) along each axis, and where the words of one are
fn tree_dims(e: i32, t: i32) -> vec3i { let w = 1 << u32(2 * t); return (block_dims(e) + w - 1) / w; }
fn tree_at(e: i32, t: i32, m: vec3i) -> i32 { let D = tree_dims(e, t); return lvx.marks[e][t] + MARK_WORDS * (m.x + D.x * (m.y + D.y * m.z)); }
// Something of this kind happened in the block at place m of entry e in frame F: it, its node and its top. (A block that has it
// already has told them. No loop: one that a thread may leave by a return keeps Chrome's compiler for D3D12 from ending.)
fn mark_block(e: i32, m: vec3i, kind: i32, F: u32) {
  let a = tree_at(e, 0, m) + kind; if (need_at(a) == F) { return; }
  need_put(a, F); need_put(tree_at(e, 1, m / 4) + kind, F); need_put(tree_at(e, 2, m / 16) + kind, F);
}
// The newest frame in which something of these kinds (bit k: kind k) happened in the block, node or top whose words start at `at`. A
// walk in frame F that last went through it in frame S has something to do where this is S or later: some of S's marks came after it.
fn newest(at: i32, kinds: u32) -> u32 {
  var n = 0u; for (var k = kinds; k != 0u; k &= k - 1u) { n = max(n, need_at(at + i32(firstTrailingBit(k)))); } return n;
}
