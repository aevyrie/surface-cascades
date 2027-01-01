//! The blocks of 4^3 cells that the level entries' windows are cut into, and the tree over them (shaders/blocks.wgsl): how many
//! there are, and where their words lie in the solver's `need` buffer.

/// blocks.wgsl
pub const BLOCK: i32 = 4;
const MARK_WORDS: u32 = 10;
const TREE: usize = 3;

/// The blocks that a window of these sizes (cells) touches along each axis, wherever it starts.
pub fn block_dims(d: [i32; 3]) -> [i32; 3] {
    d.map(|d| (d + 2 * BLOCK - 2) / BLOCK)
}

/// For blocks.wgsl `block_org` and `block_first`: how far a window of `dims` cells starting at cell `o` of the world lies into its
/// first block, and where among its blocks that block's place is, as they are packed.
pub fn window(o: [i32; 3], dims: [i32; 3]) -> [i32; 2] {
    let b = block_dims(dims);
    let org = o.map(|o| o.rem_euclid(BLOCK));
    let at = [0, 1, 2].map(|i| o[i].div_euclid(BLOCK).rem_euclid(b[i]));
    [org[0] | org[1] << 2 | org[2] << 4, at[0] | at[1] << 10 | at[2] << 20]
}

/// Where the marks of entries with windows of these sizes (cells) lie, from word `at` on.
pub struct Marks {
    /// per entry its blocks', its nodes', its tops' first word
    pub first: Vec<[i32; TREE]>,
    /// the words of it all
    pub words: u32,
}

impl Marks {
    pub fn new(dims: &[[i32; 3]], at: u32) -> Self {
        let mut first = vec![[0; TREE]; dims.len()];
        let mut words = 0;
        // (all entries' tops one after the other, so a pass over them goes by one number)
        for t in 0..TREE {
            for (f, d) in first.iter_mut().zip(dims) {
                f[t] = (at + words) as i32;
                let n = block_dims(*d).map(|b| (b as u32).div_ceil(1 << (2 * t)));
                words += n.iter().product::<u32>() * MARK_WORDS;
            }
        }
        Self { first, words }
    }

    /// The tops' first word, and how many there are.
    pub fn tops(&self, at: u32) -> [u32; 2] {
        let first = self.first.first().map_or(at, |f| f[TREE - 1] as u32);
        [first, (at + self.words - first) / MARK_WORDS]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_the_shader() {
        let s = std::fs::read_to_string(format!("{}/src/shaders/blocks.wgsl", env!("CARGO_MANIFEST_DIR"))).unwrap();
        for (n, v) in [("BLOCK", BLOCK), ("TREE", TREE as i32), ("MARK_WORDS", MARK_WORDS as i32)] {
            assert!(s.contains(&format!("const {n}: i32 = {v};")), "blocks.wgsl {n}");
        }
    }

    /// A cell's block keeps its place as the window moves.
    #[test]
    fn blocks_keep_their_places() {
        let place = |o: i32, cell: i32| {
            let [org, at] = window([o; 3], [16; 3]);
            ((cell - o + (org & 3)) / BLOCK + (at & 1023)) % 5
        };
        for o in -40..40 {
            for cell in o + 1..o + 16 {
                assert_eq!(place(o, cell), cell.div_euclid(BLOCK).rem_euclid(5), "window at {o}, cell {cell}");
                assert_eq!(place(o, cell), place(o + 1, cell));
            }
        }
    }

    /// 5^3 blocks, 2^3 nodes, 1 top; 3 x 2 x 3, 1, 1.
    #[test]
    fn marks_lie_one_after_the_other() {
        let m = Marks::new(&[[16; 3], [9, 5, 9]], 100);
        assert_eq!(m.first, [[100, 1530, 1620], [1350, 1610, 1630]]);
        assert_eq!((m.words, m.tops(100)), (1540, [1620, 2]));
    }
}
