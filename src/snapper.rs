//! Snapper: places probes on surfaces for each cascade level, inside the scene's probe volumes when it has any.

use crate::scenes::{Bounds, ProbeConfig};
use bevy::math::Vec3;

/// CPU signed distance to static geometry.
pub type SdfFn = dyn Fn(Vec3) -> f32 + Sync;

pub struct Level {
    /// grid spacing (m)
    pub s: f32,
    pub dims: [usize; 3],
    /// cell x + nx*(y + ny*z) -> probe index or -1
    pub index: Vec<i32>,
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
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

pub fn place_probes(sdf: &SdfFn, bounds: &Bounds, cfg: &ProbeConfig) -> Vec<Level> {
    (0..cfg.levels)
        .map(|i| {
            let s = cfg.s0 * 2f32.powi(i as i32);
            let dims = [
                (bounds.size.x / s).round() as usize,
                (bounds.size.y / s).round() as usize,
                (bounds.size.z / s).round() as usize,
            ];
            let mut index = vec![-1i32; dims[0] * dims[1] * dims[2]];
            let (mut pos, mut nrm) = (Vec::new(), Vec::new());
            let cell = |x: usize, y: usize, z: usize| bounds.min + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * s;
            // the cell centre projected to its nearest surface and offset along the normal, by at most half the free
            // space there (a crevice where an object touches the surface: the probe sits between the two); None outside
            // the volumes
            let snap = |mut p: Vec3| {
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
            };
            // A probe per cell whose centre is on the empty side at most one spacing from a surface: along the axis
            // nearest the surface normal, consecutive centres' distances differ by at most s, so the half-open (0, s]
            // holds one of every column (a centre on the surface leaves the next one at exactly s).
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let d0 = sdf(cell(x, y, z));
                        if d0 <= 0.0 || d0 > s {
                            continue;
                        }
                        if let Some((p, n)) = snap(cell(x, y, z)) {
                            index[x + dims[0] * (y + dims[1] * z)] = pos.len() as i32;
                            pos.push(p);
                            nrm.push(n);
                        }
                    }
                }
            }
            // Where a surface meets another in a concave corner (an object resting on a floor), that column's empty
            // cell is nearer the other surface and its probe goes there, leaving the surface without a facing probe
            // next to the corner. The column's cell on the solid side, within one spacing of the surface, then takes
            // it: a solid cell snaps when the empty cell one step along its surface normal has no probe facing the
            // same way (within 60°). Elsewhere that empty cell holds the column's probe, so no surface gets two.
            let ix = |v: Vec3| {
                let g = ((v - bounds.min) / s).floor();
                (g.cmpge(Vec3::ZERO).all() && (g.x as usize) < dims[0] && (g.y as usize) < dims[1] && (g.z as usize) < dims[2])
                    .then(|| g.x as usize + dims[0] * (g.y as usize + dims[1] * g.z as usize))
            };
            let n_empty = pos.len();
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let c = cell(x, y, z);
                        let d0 = sdf(c);
                        if d0 > 0.0 || d0 <= -s {
                            continue;
                        }
                        let Some((p, n)) = snap(c) else { continue };
                        // the empty-side cell across the surface: one step along the normal's dominant axis
                        let a = n.abs();
                        let step = if a.x >= a.y && a.x >= a.z { Vec3::X * n.x.signum() } else if a.y >= a.z { Vec3::Y * n.y.signum() } else { Vec3::Z * n.z.signum() };
                        let faced = ix(c + step * s).is_some_and(|k| index[k] >= 0 && (index[k] as usize) < n_empty && nrm[index[k] as usize].dot(n) > 0.5);
                        if faced || sdf(p) <= 0.0 {
                            continue;
                        }
                        index[x + dims[0] * (y + dims[1] * z)] = pos.len() as i32;
                        pos.push(p);
                        nrm.push(n);
                    }
                }
            }
            Level { s, dims, index, pos, nrm }
        })
        .collect()
}
