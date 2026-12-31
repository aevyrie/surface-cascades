//! Small glowing solids: the emissive geometry whose light the ray passes compute from its shape (emitters.wgsl) instead of
//! by the rays that happen to meet it, whether it stands still or moves. A probe's rays land .3 to .6 m apart whatever the level, so a glowing thing smaller
//! than that is met by one ray of one probe and missed by all of the next one's.
//!
//! An emitter is a closed surface that glows all over with one material, described by the box around it. A hit's id tells its
//! material alone, so all of a material's glow is emitters or none of it is.

use bevy::math::Vec3;
use std::collections::{BTreeMap, HashMap};

/// most emitters a scene has: every texel that is traced goes through them all
pub const MAX_EMITTERS: usize = 64;
/// most patches an emitter is cut into (emitters.wgsl); a larger one is met by enough rays
const MAX_PATCHES: f32 = 8.0;
/// what a table row's material is numbered in: rows of mover m have (m + 1) of it added (hit.wgsl EMIT_MOVER)
const MOVER_STEP: usize = 1024;
/// size of a patch, in level-0 probe spacings: about the distance between the points where a probe's rays land
const PATCH: f32 = 1.5;

#[derive(Clone, Debug, PartialEq)]
pub struct Emitter {
    /// its box: the centre and the half axes, the longest first
    pub c: Vec3,
    pub axes: [Vec3; 3],
    /// its material, whose emission it gives off
    pub mat: usize,
    /// the patches along the first two axes
    pub cuts: [f32; 2],
    /// its surface over its box's: a convex body's outline is a quarter of its surface on average over the directions
    pub fill: f32,
    /// the moving object it is part of (`Scene::movers`), in whose frame its box is
    pub mover: Option<usize>,
}

impl Emitter {
    /// Of the sphere around its box.
    pub fn radius(&self) -> f32 {
        self.axes.iter().map(|a| a.length_squared()).sum::<f32>().sqrt()
    }

    /// Its vec4s of the shaders' table (emitters.wgsl `emitter`).
    pub fn rows(&self) -> [[f32; 4]; 4] {
        let [u, v, w] = self.axes;
        let id = self.mat + MOVER_STEP * self.mover.map_or(0, |m| m + 1);
        [self.c.extend(id as f32), u.extend(self.cuts[0]), v.extend(self.cuts[1]), w.extend(self.fill)].map(|r| r.to_array())
    }
}

/// A corner's place to a tenth of a millimetre: vertices there are one.
fn corner_key(p: Vec3) -> [i64; 3] {
    (p * 1e4).round().as_i64vec3().to_array()
}

/// The emitters that a material's glowing triangles are, or None where one of its surfaces is no emitter: open, or large
/// for the level-0 probe spacing s0.
fn emitters(mat: usize, tris: &[[Vec3; 3]], s0: f32) -> Option<Vec<Emitter>> {
    // the surfaces: triangles that share a corner
    let mut ids = HashMap::new();
    let mut root: Vec<usize> = vec![];
    fn top(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    let corner: Vec<usize> = tris
        .iter()
        .map(|t| {
            let k = t.map(|p| {
                *ids.entry(corner_key(p)).or_insert_with(|| {
                    root.push(root.len());
                    root.len() - 1
                })
            });
            let r = k.map(|i| top(&mut root, i));
            (root[r[1]], root[r[2]]) = (r[0], r[0]);
            r[0]
        })
        .collect();
    let mut parts: BTreeMap<usize, Vec<[Vec3; 3]>> = BTreeMap::new();
    for (t, k) in tris.iter().zip(corner) {
        parts.entry(top(&mut root, k)).or_default().push(*t);
    }
    if parts.len() > MAX_EMITTERS {
        return None;
    }
    parts.into_values().map(|t| solid(mat, &t, s0)).collect()
}

fn solid(mat: usize, tris: &[[Vec3; 3]], s0: f32) -> Option<Emitter> {
    let areas: Vec<Vec3> = tris.iter().map(|t| 0.5 * (t[1] - t[0]).cross(t[2] - t[0])).collect();
    let area: f32 = areas.iter().map(|a| a.length()).sum();
    if area.is_nan() || area <= 0.0 {
        return None;
    }
    // closed: each edge is passed as often one way as the other
    let mut edges: HashMap<_, i32> = HashMap::new();
    for t in tris {
        let k = t.map(corner_key);
        for (a, b) in [(k[0], k[1]), (k[1], k[2]), (k[2], k[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += (a < b) as i32 - (a > b) as i32;
        }
    }
    if edges.values().any(|n| *n != 0) {
        return None;
    }
    // the box: one axis along the largest triangle's normal, another along the edge of it that gives the least outline
    let big = (0..tris.len()).max_by(|&a, &b| areas[a].length().total_cmp(&areas[b].length()))?;
    let n = areas[big].normalize();
    let extent = |d: Vec3| tris.iter().flatten().map(|p| p.dot(d)).fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
    let size = |d: Vec3| extent(d).1 - extent(d).0;
    let t = tris[big];
    let a = [t[1] - t[0], t[2] - t[1], t[0] - t[2]]
        .into_iter()
        .map(|e| e.normalize_or_zero())
        .filter(|e| *e != Vec3::ZERO)
        .min_by(|a, b| (size(*a) * size(n.cross(*a))).total_cmp(&(size(*b) * size(n.cross(*b)))))?;
    let mut dirs = [a, n.cross(a), n];
    dirs.sort_by(|a, b| size(*b).total_cmp(&size(*a)));
    let c = dirs.iter().map(|d| *d * (0.5 * (extent(*d).0 + extent(*d).1))).sum();
    let axes = dirs.map(|d| d * (0.5 * size(d)).max(1e-4));
    let [x, y, z] = axes.map(|v| 2.0 * v.length());
    let cuts = [x, y].map(|l| (l / (PATCH * s0)).ceil().max(1.0));
    (cuts[0] * cuts[1] <= MAX_PATCHES).then(|| Emitter { c, axes, mat, cuts, mover: None, fill: (area / (2.0 * (x * y + y * z + z * x))).min(1.0) })
}

/// A material's glowing triangles: those that stand still, in the world, and those of each moving object, in its frame.
pub type Glowing = BTreeMap<Option<usize>, Vec<[Vec3; 3]>>;

/// The scene's emitters, of its materials' glowing triangles: the materials that give off the most light first (`lum`: a
/// material's emission as luminance), each whole or not at all.
pub fn pick(tris: BTreeMap<usize, Glowing>, lum: impl Fn(usize) -> f32, s0: f32) -> Vec<Emitter> {
    let of = |(m, by): (&usize, &Glowing)| -> Option<Vec<Emitter>> {
        let on = |(&mover, t): (&Option<usize>, &Vec<_>)| Some(emitters(*m, t, s0)?.into_iter().map(|e| Emitter { mover, ..e }).collect::<Vec<_>>());
        Some(by.iter().map(on).collect::<Option<Vec<_>>>()?.concat())
    };
    let mut all: Vec<Vec<Emitter>> = tris.iter().filter_map(of).filter(|e| !e.is_empty()).collect();
    let power = |e: &Vec<Emitter>| lum(e[0].mat) * e.iter().map(|e| e.fill * (e.axes[0].length() * (e.axes[1].length() + e.axes[2].length()) + e.axes[1].length() * e.axes[2].length())).sum::<f32>();
    all.sort_by(|a, b| power(b).total_cmp(&power(a)));
    let mut out = vec![];
    for e in all {
        if out.len() + e.len() <= MAX_EMITTERS {
            out.extend(e);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuboid(c: Vec3, h: Vec3) -> Vec<[Vec3; 3]> {
        let p = |i: usize| c + h * Vec3::new([-1.0, 1.0][i & 1], [-1.0, 1.0][(i >> 1) & 1], [-1.0, 1.0][i >> 2]);
        [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]].iter().flat_map(|q| [[p(q[0]), p(q[1]), p(q[2])], [p(q[0]), p(q[2]), p(q[3])]]).collect()
    }

    /// Two strips of one material are two emitters, their boxes the strips; a strip without its ends, or a large block, leaves
    /// its material's glow to the rays.
    #[test]
    fn strips_are_emitters() {
        let (a, b) = (cuboid(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.06, 0.35, 0.07)), cuboid(Vec3::ZERO, Vec3::splat(0.05)));
        let both: Vec<_> = a.iter().chain(&b).copied().collect();
        let mut e = emitters(3, &both, 0.2).unwrap();
        e.sort_by(|a, b| b.axes[0].length().total_cmp(&a.axes[0].length()));
        assert_eq!(e.len(), 2);
        assert!((e[0].c - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5 && (e[0].axes[0].abs() - Vec3::Y * 0.35).length() < 1e-5 && (e[0].fill - 1.0).abs() < 1e-3);
        assert_eq!((e[0].cuts, e[1].cuts, e[1].mat), ([3.0, 1.0], [1.0, 1.0], 3));
        assert!(emitters(3, &a[4..], 0.2).is_none());
        let large: Vec<_> = both.into_iter().chain(cuboid(Vec3::splat(9.0), Vec3::splat(2.0))).collect();
        assert!(emitters(3, &large, 0.2).is_none());
        // a material on a still strip and on a moving one: both, or neither
        let glowing = |moving: &[[Vec3; 3]]| BTreeMap::from([(3, BTreeMap::from([(None, a.clone()), (Some(1), moving.to_vec())]))]);
        let e = pick(glowing(&b), |_| 1.0, 0.2);
        assert_eq!(e.iter().map(|e| (e.mover, e.rows()[0][3])).collect::<Vec<_>>(), [(None, 3.0), (Some(1), 2051.0)]);
        assert!(pick(glowing(&b[1..]), |_| 1.0, 0.2).is_empty());
    }
}
