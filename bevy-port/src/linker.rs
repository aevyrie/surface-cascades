//! Linker (port of proto/linker.js): for each probe in level i, pick up to 8 parent probes in level i+1
//! with trilinear weights (`plain`) and visibility-masked weights (`vis`).
//!
//! GPU layout (`ParentLink`, 64 bytes per probe): 8 parent indices (-1 = none) + 8 weights (sum to 1, or all 0).

use crate::scenes::Bounds;
use crate::snapper::{Level, SdfFn};
use bevy::math::Vec3;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct ParentLink {
    pub idx: [i32; 8],
    pub w: [f32; 8],
}

pub struct Links {
    pub plain: Vec<ParentLink>,
    pub vis: Vec<ParentLink>,
}

fn visible(sdf: &SdfFn, a: Vec3, b: Vec3) -> bool {
    let dv = b - a;
    let l = dv.length();
    if l < 1e-3 {
        return true;
    }
    let u = dv / l;
    let mut t = 0.0;
    for _ in 0..256 {
        let d = sdf(a + u * t);
        if d < 0.003 {
            return false;
        }
        t += d;
        if t >= l - 0.01 {
            return true;
        }
    }
    true
}

fn link_probe(sdf: &SdfFn, bounds: &Bounds, q: Vec3, p: &Level) -> (ParentLink, ParentLink) {
    let g = (q - bounds.min) / p.s - 0.5;
    let b = g.floor();
    let f = g - b;
    let (bx, by, bz) = (b.x as i64, b.y as i64, b.z as i64);
    let mut plain = ParentLink::default();
    let mut vis = ParentLink::default();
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
        plain.idx[j] = pi;
        vis.idx[j] = pi;
        plain.w[j] = if pi >= 0 { tw } else { 0.0 };
        vis.w[j] = if pi >= 0 && visible(sdf, q, p.pos[pi as usize]) { tw } else { 0.0 };
    }
    let sw: f32 = plain.w.iter().sum();
    let sv: f32 = vis.w.iter().sum();
    if sw > 0.0 {
        plain.w.iter_mut().for_each(|w| *w /= sw);
    }
    if sv > 0.0 {
        vis.w.iter_mut().for_each(|w| *w /= sv);
    } else {
        vis.w = plain.w;
    }
    (plain, vis)
}

/// Returns links[i] for i in 0..levels-1.
pub fn link_parents(levels: &[Level], sdf: &SdfFn, bounds: &Bounds) -> Vec<Links> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    (0..levels.len().saturating_sub(1))
        .map(|i| {
            let (c, p) = (&levels[i], &levels[i + 1]);
            let chunk = c.n().div_ceil(threads).max(1);
            let parts: Vec<Vec<(ParentLink, ParentLink)>> = std::thread::scope(|sc| {
                let handles: Vec<_> = c
                    .pos
                    .chunks(chunk)
                    .map(|qs| sc.spawn(move || qs.iter().map(|&q| link_probe(sdf, bounds, q, p)).collect::<Vec<_>>()))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let (plain, vis) = parts.into_iter().flatten().unzip();
            Links { plain, vis }
        })
        .collect()
}
