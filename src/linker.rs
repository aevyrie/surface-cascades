//! Parent links: for each probe of a level entry, up to 8 parent probes in its parent entry with trilinear weights
//! (built by rings.rs). Occlusion between a probe and its parents is resolved on the GPU by the merge (cascade.wgsl:
//! seams).
//!
//! GPU layout (`ParentLink`, 64 bytes per probe): 8 parent indices (-1: none, -2: still to come, rings.rs WAITS) + 8
//! weights (sum to 1, or all 0).

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, PartialEq, Debug)]
pub struct ParentLink {
    pub idx: [i32; 8],
    pub w: [f32; 8],
}
