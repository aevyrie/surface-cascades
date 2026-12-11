//! Linker: for each probe in level i, pick up to 8 parent probes in level i+1 with trilinear weights. Occlusion
//! between a probe and its parents is resolved on the GPU by the merge (cascade.wgsl: seams).
//!
//! GPU layout (`ParentLink`, 64 bytes per probe): 8 parent indices (-1 = none) + 8 weights (sum to 1, or all 0).

use crate::scenes::Bounds;
use crate::snapper::Level;
use bevy::math::Vec3;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct ParentLink {
    pub idx: [i32; 8],
    pub w: [f32; 8],
}

fn link_probe(bounds: &Bounds, q: Vec3, p: &Level) -> ParentLink {
    let g = (q - bounds.min) / p.s - 0.5;
    let b = g.floor();
    let f = g - b;
    let (bx, by, bz) = (b.x as i64, b.y as i64, b.z as i64);
    let mut l = ParentLink::default();
    for j in 0..8 {
        let (ox, oy, oz) = ((j & 1) as i64, ((j >> 1) & 1) as i64, (j >> 2) as i64);
        let (cx, cy, cz) = (bx + ox, by + oy, bz + oz);
        let mut pi = -1;
        if cx >= 0 && cy >= 0 && cz >= 0 && (cx as usize) < p.dims[0] && (cy as usize) < p.dims[1] && (cz as usize) < p.dims[2] {
            pi = p.index[cx as usize + p.dims[0] * (cy as usize + p.dims[1] * cz as usize)];
        }
        let tw = (if ox == 1 { f.x } else { 1.0 - f.x })
            * (if oy == 1 { f.y } else { 1.0 - f.y })
            * (if oz == 1 { f.z } else { 1.0 - f.z });
        l.idx[j] = pi;
        l.w[j] = if pi >= 0 { tw } else { 0.0 };
    }
    let sw: f32 = l.w.iter().sum();
    if sw > 0.0 {
        l.w.iter_mut().for_each(|w| *w /= sw);
    }
    l
}

/// Returns links[i] for i in 0..levels-1.
pub fn link_parents(levels: &[Level], bounds: &Bounds) -> Vec<Vec<ParentLink>> {
    use rayon::prelude::*;
    (0..levels.len().saturating_sub(1))
        .map(|i| {
            let (c, p) = (&levels[i], &levels[i + 1]);
            // rayon: threads natively, the calling thread on wasm
            c.pos.par_iter().map(|&q| link_probe(bounds, q, p)).collect()
        })
        .collect()
}
