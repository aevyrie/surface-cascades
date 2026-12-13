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
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let mut p = bounds.min + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * s;
                        // a probe per cell whose centre is on the empty side at most one spacing from a surface: along
                        // the axis nearest the surface normal, consecutive centres' distances differ by at most s, so
                        // the half-open (0, s] holds one of every column (a centre on the surface leaves the next one
                        // at exactly s). Cells inside solid would place a second probe on the same surface (and on
                        // faces inside solid, where closed meshes overlap, a probe that sees nothing).
                        let d0 = sdf(p);
                        if d0 <= 0.0 || d0 > s {
                            continue;
                        }
                        for _ in 0..4 {
                            let d = sdf(p);
                            p -= d * grad(sdf, p);
                        }
                        let n = grad(sdf, p);
                        p += n * cfg.offset;
                        if !cfg.volumes.is_empty() && !cfg.volumes.iter().any(|v| (p - v.min).cmpge(Vec3::ZERO).all() && (v.min + v.size - p).cmpge(Vec3::ZERO).all()) {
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
