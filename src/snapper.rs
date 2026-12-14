//! Snapper: places probes on surfaces for each cascade level, inside the scene's probe volumes when it has any. A
//! cell's probe depends only on the distance field around that cell and its neighbour (`snap_cell`), so the probe
//! rings (rings.rs) snap any window of cells the same way the whole grid is snapped here.

use crate::scenes::{Bounds, ProbeConfig};
use bevy::math::{IVec3, Vec3};

/// CPU signed distance to static geometry.
pub type SdfFn = dyn Fn(Vec3) -> f32 + Send + Sync;

pub struct Level {
    /// grid spacing (m)
    pub s: f32,
    pub dims: [usize; 3],
    /// cell x + nx*(y + ny*z) -> probe index or -1
    pub index: Vec<i32>,
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    /// grid origin: cell i spans min + [i, i + 1)·s
    pub min: Vec3,
}

impl Level {
    pub fn n(&self) -> usize {
        self.pos.len()
    }
}

fn grad(sdf: &SdfFn, p: Vec3) -> Vec3 {
    let e = 1e-3;
    let g = Vec3::new(
        sdf(p + Vec3::X * e) - sdf(p - Vec3::X * e),
        sdf(p + Vec3::Y * e) - sdf(p - Vec3::Y * e),
        sdf(p + Vec3::Z * e) - sdf(p - Vec3::Z * e),
    );
    let l = g.length();
    if l > 0.0 { g / l } else { g }
}

/// A level's lattice over the scene bounds: cell a (a < dims) is centred at min + (a + 0.5)·s.
#[derive(Clone, Copy)]
pub struct Grid {
    pub min: Vec3,
    pub dims: IVec3,
    pub s: f32,
}

impl Grid {
    pub fn new(bounds: &Bounds, s: f32) -> Self {
        Self { min: bounds.min, dims: (bounds.size / s).round().as_ivec3(), s }
    }
    pub fn contains(&self, a: IVec3) -> bool {
        a.cmpge(IVec3::ZERO).all() && a.cmplt(self.dims).all()
    }
    fn centre(&self, a: IVec3) -> Vec3 {
        self.min + (a.as_vec3() + 0.5) * self.s
    }
}

/// The cell centre c projected to its nearest surface and offset along the normal, by at most half the free space there
/// (a crevice where an object touches the surface: the probe sits between the two); None outside the volumes.
fn snap(sdf: &SdfFn, cfg: &ProbeConfig, mut p: Vec3) -> Option<(Vec3, Vec3)> {
    for _ in 0..4 {
        let d = sdf(p);
        p -= d * grad(sdf, p);
    }
    let n = grad(sdf, p);
    let mut t = 1e-3;
    while t < 2.0 * cfg.offset {
        let d = sdf(p + n * t);
        if d < 1e-4 {
            break;
        }
        t += d;
    }
    p += n * cfg.offset.min(0.5 * t);
    let inside = cfg.volumes.is_empty()
        || cfg.volumes.iter().any(|v| (p - v.min).cmpge(Vec3::ZERO).all() && (v.min + v.size - p).cmpge(Vec3::ZERO).all());
    inside.then_some((p, n))
}

/// The probe of an empty-side cell: one whose centre is on the empty side at most one spacing from a surface. Along the
/// axis nearest the surface normal, consecutive centres' distances differ by at most s, so the half-open (0, s] holds
/// one of every column (a centre on the surface leaves the next one at exactly s).
fn snap_empty(sdf: &SdfFn, g: &Grid, cfg: &ProbeConfig, a: IVec3) -> Option<(Vec3, Vec3)> {
    let c = g.centre(a);
    let d0 = sdf(c);
    if d0 <= 0.0 || d0 > g.s {
        return None;
    }
    snap(sdf, cfg, c)
}

/// The probe of cell a of grid g (position, normal), or None.
///
/// An empty-side cell takes a probe (snap_empty). Where a surface meets another in a concave corner (an object resting
/// on a floor), that column's empty cell is nearer the other surface and its probe goes there, leaving the surface
/// without a facing probe next to the corner. The column's cell on the solid side, within one spacing of the surface,
/// then takes it: a solid cell snaps when the empty cell one step along its surface normal has no probe facing the same
/// way (within 60°). Elsewhere that empty cell holds the column's probe, so no surface gets two.
pub fn snap_cell(sdf: &SdfFn, g: &Grid, cfg: &ProbeConfig, a: IVec3) -> Option<(Vec3, Vec3)> {
    if !g.contains(a) {
        return None;
    }
    let c = g.centre(a);
    let d0 = sdf(c);
    if d0 > 0.0 {
        return if d0 <= g.s { snap(sdf, cfg, c) } else { None };
    }
    if d0 <= -g.s {
        return None;
    }
    let (p, n) = snap(sdf, cfg, c)?;
    // the empty-side cell across the surface: one step along the normal's dominant axis
    let m = n.abs();
    let step = if m.x >= m.y && m.x >= m.z {
        IVec3::X * n.x.signum() as i32
    } else if m.y >= m.z {
        IVec3::Y * n.y.signum() as i32
    } else {
        IVec3::Z * n.z.signum() as i32
    };
    let faced = g.contains(a + step) && snap_empty(sdf, g, cfg, a + step).is_some_and(|(_, n2)| n2.dot(n) > 0.5);
    if faced || sdf(p) <= 0.0 {
        return None;
    }
    Some((p, n))
}

/// Every level's probes over the scene bounds (snap_cell for each cell, cells in index order).
pub fn place_probes(sdf: &SdfFn, bounds: &Bounds, cfg: &ProbeConfig) -> Vec<Level> {
    (0..cfg.levels).map(|i| place_level(sdf, &Grid::new(bounds, cfg.s0 * 2f32.powi(i as i32)), cfg)).collect()
}

/// The probes of every cell of grid g.
pub fn place_level(sdf: &SdfFn, g: &Grid, cfg: &ProbeConfig) -> Level {
    use rayon::prelude::*;
    let dims = g.dims.max(IVec3::ZERO).to_array().map(|d| d as usize);
    // per z slice in parallel (rayon: the calling thread on wasm), then concatenated in cell order
    let slices: Vec<Vec<(usize, Vec3, Vec3)>> = (0..dims[2])
        .into_par_iter()
        .map(|z| {
            let mut out = vec![];
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    if let Some((p, n)) = snap_cell(sdf, g, cfg, IVec3::new(x as i32, y as i32, z as i32)) {
                        out.push((x + dims[0] * (y + dims[1] * z), p, n));
                    }
                }
            }
            out
        })
        .collect();
    let mut index = vec![-1i32; dims[0] * dims[1] * dims[2]];
    let (mut pos, mut nrm) = (Vec::new(), Vec::new());
    for (c, p, n) in slices.into_iter().flatten() {
        index[c] = pos.len() as i32;
        pos.push(p);
        nrm.push(n);
    }
    Level { s: g.s, dims, index, pos, nrm, min: g.min }
}
