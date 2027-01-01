//! The movers' part of the clipmap (clipmap.rs; rigid ones, and the skinned meshes' bodies): per level the bricks a mover comes within the cap (CAP) of, each
//! with a slot in a pool of their own, whose distances the GPU composites anew when one of its movers moved
//! (clip_composite.wgsl `movers`). Every other page reads EMPTY: no mover within the cap. The composite writes the
//! pool's texels itself, all bricks in one dispatch, so what a frame costs hardly grows with their number, and the
//! pool's size bounds it: slots go in the brick cache's order (clipmap.rs `rank`), and a brick left without one
//! reads CLIP_UNFILLED (the next coarser level answers).

use bevy::math::{IVec3, Vec3};
use rayon::prelude::*;

use crate::clipmap::{brick_box, page_index, rank, CAP, CLIP_UNFILLED, EMPTY, NB, NO_SLOT};
use crate::schedule::MovedPose;

/// slots along the pool's x and y (sdf_clip.wgsl MV_XY), and its layers of them
pub const MV_XY: u32 = 32;
pub const MV_LAYERS: u32 = 8;
pub const MV_SLOTS: usize = (MV_XY * MV_XY * MV_LAYERS) as usize;
/// bricks per block along an axis: a mover's bricks are found by blocks first
const RUN: i32 = 4;

/// A mover in the clipmap at this frame's pose.
#[derive(Clone, Copy)]
pub struct Rigid {
    /// what the composite lists for it: the entries from the first on, this many (an instance, or a body's bones:
    /// `bones`)
    pub inst: i32,
    pub n: i32,
    pub at: MovedPose,
    /// it moved, or was turned on, since the last update
    pub moved: bool,
}

/// The composite's entries of `n` bones from the first on: bone i is entry -1 - i (clip_composite.wgsl).
pub fn bones(first: usize, n: usize) -> (i32, i32) {
    (-((first + n) as i32), n as i32)
}

/// A brick some mover comes within the cap of.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Near {
    li: usize,
    b: IVec3,
    /// the movers that do, a bit each
    movers: u32,
    /// its slot (NO_SLOT: none)
    slot: u32,
}

pub struct MoverBricks {
    bricks: Vec<Near>,
    free: Vec<u32>,
    /// per mover, the bricks within the cap of it at its last pose (level, brick); of the windows `at`
    near: Vec<Vec<(usize, IVec3)>>,
    at: Vec<IVec3>,
    /// per level and page, a brick's index while an update runs (u32::MAX: none)
    marks: Vec<u32>,
    /// the composite's jobs, as clip_composite.wgsl Job, and their lists; left here until a frame has run them
    pub jobs: Vec<[i32; 8]>,
    pub lists: Vec<i32>,
}

impl MoverBricks {
    pub fn new(levels: usize) -> Self {
        Self {
            bricks: vec![],
            free: (0..MV_SLOTS as u32).rev().collect(),
            near: vec![],
            at: vec![],
            marks: vec![u32::MAX; levels * (NB * NB * NB) as usize],
            jobs: vec![],
            lists: vec![],
        }
    }

    #[cfg(test)]
    fn used(&self) -> usize {
        MV_SLOTS - self.free.len()
    }

    /// The movers' bricks at this frame's poses, `levels` being each level's voxel and window origin: `set` takes the
    /// page words that may have changed (level, page, word), and `jobs` the bricks to composite: those with a mover
    /// that moved, came near or left, and those new to their slot (all of them where the last jobs were not run).
    pub fn update(&mut self, levels: &[(f32, IVec3)], movers: &[Option<Rigid>], eye: Vec3, mut set: impl FnMut(usize, usize, u32)) {
        let windows = !self.at.iter().copied().eq(levels.iter().map(|l| l.1));
        let redo = !self.jobs.is_empty();
        self.near.resize(movers.len(), vec![]);
        let left = movers.iter().zip(&self.near).any(|(m, n)| m.is_none() && !n.is_empty());
        if !windows && !redo && !left && !movers.iter().flatten().any(|m| m.moved) {
            return;
        }
        self.at = levels.iter().map(|l| l.1).collect();
        self.near.par_iter_mut().zip(movers).for_each(|(near, m)| match m {
            Some(m) if m.moved || windows => {
                near.clear();
                for (li, &(h, o)) in levels.iter().enumerate() {
                    near_bricks(&m.at, h, o, |b| near.push((li, b)));
                }
            }
            Some(_) => {}
            None => near.clear(),
        });
        // their union
        let page = |li: usize, b: IVec3| li * (NB * NB * NB) as usize + page_index(b);
        let old = std::mem::take(&mut self.bricks);
        let mut new: Vec<Near> = Vec::with_capacity(old.len() + 256);
        for (k, near) in self.near.iter().enumerate() {
            for &(li, b) in near {
                let at = &mut self.marks[page(li, b)];
                if *at == u32::MAX {
                    *at = new.len() as u32;
                    new.push(Near { li, b, movers: 0, slot: NO_SLOT });
                }
                new[*at as usize].movers |= 1 << k;
            }
        }
        // those that get a slot: all, or as many as there are
        let mut order: Vec<u32> = (0..new.len() as u32).collect();
        let mut keep = vec![true; new.len()];
        if new.len() > MV_SLOTS {
            let place = |i: u32| {
                let n = &new[i as usize];
                (rank(eye, levels.len(), n.li, levels[n.li].0, n.b), i)
            };
            order.select_nth_unstable_by_key(MV_SLOTS, |&i| place(i));
            order[MV_SLOTS..].iter().for_each(|&i| keep[i as usize] = false);
        }
        // a brick that stays keeps its slot, with what it holds if its movers are the same and stood still
        let moved = movers.iter().enumerate().fold(0, |a, (k, m)| a | (m.is_some_and(|m| m.moved) as u32) << k);
        let mut stale = vec![true; new.len()];
        for n in &old {
            let i = self.marks[page(n.li, n.b)];
            let same = new.get(i as usize).is_some_and(|q| q.b == n.b);
            if same && keep[i as usize] && n.slot != NO_SLOT {
                new[i as usize].slot = n.slot;
                stale[i as usize] = redo || n.movers != new[i as usize].movers || n.movers & moved != 0;
            } else if n.slot != NO_SLOT {
                self.free.push(n.slot);
            }
            if i == u32::MAX {
                set(n.li, page_index(n.b), EMPTY);
            }
        }
        self.jobs.clear();
        self.lists.clear();
        // the lists of movers: few differ
        let mut lists: Vec<(u32, i32, i32)> = vec![];
        for (i, n) in new.iter_mut().enumerate() {
            self.marks[page(n.li, n.b)] = u32::MAX;
            if keep[i] && n.slot == NO_SLOT {
                n.slot = self.free.pop().expect("a slot for each brick kept");
            }
            set(n.li, page_index(n.b), if keep[i] { n.slot } else { CLIP_UNFILLED });
            if !keep[i] || !stale[i] {
                continue;
            }
            let of = lists.iter().position(|l| l.0 == n.movers).unwrap_or_else(|| {
                let at = self.lists.len() as i32;
                self.lists.extend(movers.iter().enumerate().filter(|(k, _)| n.movers >> k & 1 != 0).flat_map(|(_, m)| {
                    let m = m.unwrap();
                    m.inst..m.inst + m.n
                }));
                lists.push((n.movers, at, self.lists.len() as i32 - at));
                lists.len() - 1
            });
            let (_, at, len) = lists[of];
            self.jobs.push([n.b.x, n.b.y, n.b.z, n.li as i32, n.slot as i32, at, len, 0]);
        }
        self.bricks = new;
    }
}

/// The bricks of the window from o (voxel h) whose voxels a mover's bounds come within CAP voxels of.
fn near_bricks(m: &MovedPose, h: f32, o: IVec3, mut out: impl FnMut(IVec3)) {
    let reach = CAP * h;
    // brick b holds the points (8b + ½ .. 8b + 8½)·h
    let brick = |p: Vec3| ((p / h - 0.5) / 8.0).floor().as_ivec3();
    let (c, r) = (Vec3::from(m.c), m.r + reach);
    // (a brick whose upper face touches the reach counts too: one lower)
    let (lo, hi) = ((brick(c - r) - 1).max(o), brick(c + r).min(o + NB - 1));
    let mut z = lo.z;
    while z <= hi.z {
        let mut y = lo.y;
        while y <= hi.y {
            let mut x = lo.x;
            while x <= hi.x {
                let a = IVec3::new(x, y, z);
                let e = (a + RUN - 1).min(hi);
                if pose_dist(m, (brick_box(a, h).0, brick_box(e, h).1)) <= reach {
                    for bz in a.z..=e.z {
                        for by in a.y..=e.y {
                            for bx in a.x..=e.x {
                                let b = IVec3::new(bx, by, bz);
                                if pose_dist(m, brick_box(b, h)) <= reach {
                                    out(b);
                                }
                            }
                        }
                    }
                }
                x += RUN;
            }
            y += RUN;
        }
        z += RUN;
    }
}

/// From p to the box (0 inside it).
fn box_dist(p: Vec3, (lo, hi): (Vec3, Vec3)) -> f32 {
    (p - p.clamp(lo, hi)).length()
}

/// At most the distance from a mover's bounds to the box: to its sphere, or the gaps between the two boxes along the
/// mover's axes or the world's (along any three perpendicular axes, the length of the gaps bounds the distance).
fn pose_dist(m: &MovedPose, (lo, hi): (Vec3, Vec3)) -> f32 {
    let sphere = box_dist(Vec3::from(m.c), (lo, hi)) - m.r;
    let (d, e, h) = (0.5 * (lo + hi) - Vec3::from(m.bc), 0.5 * (hi - lo), Vec3::from(m.h));
    let ax = m.ax.map(Vec3::from);
    let own = Vec3::from_array(ax.map(|a| d.dot(a).abs() - e.dot(a.abs()))) - h;
    let world = d.abs() - e - (ax[0].abs() * h.x + ax[1].abs() * h.y + ax[2].abs() * h.z);
    sphere.max(own.max(Vec3::ZERO).length()).max(world.max(Vec3::ZERO).length())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clipmap::brick_centre;
    use std::collections::HashMap;

    fn at(c: Vec3, h: Vec3) -> MovedPose {
        MovedPose { c: c.to_array(), r: h.length(), bc: c.to_array(), ax: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], h: h.to_array(), glows: 0.0 }
    }

    /// Movers that move, stand, meet, turn off and on while the windows scroll, with frames whose jobs are not run: after
    /// each run every brick a mover comes within the cap of has a slot of its own that was composited with just those
    /// movers at their present poses, and every other page reads EMPTY. A still frame composites nothing.
    #[test]
    fn slots_hold_the_movers_as_they_stand() {
        let mut mb = MoverBricks::new(2);
        let mut words = vec![vec![EMPTY; (NB * NB * NB) as usize]; 2];
        // per slot: what its last job composited
        let mut held: HashMap<u32, (usize, IVec3, Vec<(usize, [f32; 3])>)> = Default::default();
        let eye = Vec3::ZERO;
        let mut last: Vec<Option<[f32; 3]>> = vec![None; 3];
        let mut composited = vec![];
        for t in 0..60 {
            let x = t as f32 * 0.21;
            let levels = [(0.05, IVec3::new(t / 7 * 3 - 32, -32, -32)), (0.1, IVec3::new(t / 20 * 3 - 32, -32, -32))];
            let poses = [
                Some(at(Vec3::new(x - 5.0, 0.3, 0.1), Vec3::new(0.9, 0.4, 0.5))),
                Some(at(Vec3::new(1.0, 0.0, 0.0), Vec3::splat(0.3))),
                (t % 9 < 5).then(|| at(Vec3::new(0.0, (t / 4) as f32 * 0.5 - 3.0, 0.4), Vec3::new(0.2, 0.7, 0.2))),
            ];
            let movers: Vec<Option<Rigid>> = poses.iter().zip(&last).enumerate().map(|(k, (p, l))| p.map(|at| Rigid { inst: 10 + k as i32, n: 1, at, moved: *l != Some(at.c) })).collect();
            last = poses.iter().map(|p| p.map(|p| p.c)).collect();
            mb.update(&levels, &movers, eye, |li, e, w| words[li][e] = w);
            if t % 11 == 3 {
                continue; // the composite did not run
            }
            for j in std::mem::take(&mut mb.jobs) {
                let list = mb.lists[j[5] as usize..(j[5] + j[6]) as usize].iter().map(|&i| (i as usize, poses[i as usize - 10].unwrap().c)).collect();
                held.insert(j[4] as u32, (j[3] as usize, IVec3::new(j[0], j[1], j[2]), list));
            }
            let mut slots = 0;
            for (li, &(h, o)) in levels.iter().enumerate() {
                for i in 0..NB * NB * NB {
                    let b = o + IVec3::new(i % NB, i / NB % NB, i / (NB * NB));
                    let near: Vec<(usize, [f32; 3])> = poses.iter().enumerate().filter_map(|(k, p)| p.filter(|p| pose_dist(p, brick_box(b, h)) <= CAP * h).map(|p| (10 + k, p.c))).collect();
                    let w = words[li][page_index(b)];
                    if near.is_empty() {
                        assert_eq!(w, EMPTY, "frame {t} level {li} brick {b}");
                    } else {
                        assert_eq!(held.get(&w), Some(&(li, b, near)), "frame {t} level {li} brick {b}");
                        slots += 1;
                    }
                }
            }
            assert_eq!(slots, mb.used(), "frame {t}");
            composited.push(slots);
            mb.update(&levels, &movers.iter().map(|m| m.map(|m| Rigid { moved: false, ..m })).collect::<Vec<_>>(), eye, |_, _, _| panic!("a still frame writes pages"));
            assert!(mb.jobs.is_empty());
        }
        assert!(composited.iter().all(|&n| n > 100), "{composited:?}");
    }

    /// More bricks than slots: the coarser level has all of its own, the finer one those nearest the eye, the others
    /// read CLIP_UNFILLED; as the mover goes on, none is held twice or lost.
    #[test]
    fn slots_run_out_at_the_finest_level_first() {
        let mut mb = MoverBricks::new(2);
        let mut words = vec![vec![EMPTY; (NB * NB * NB) as usize]; 2];
        let o = IVec3::splat(-NB / 2);
        let (levels, eye) = ([(0.05, o), (0.1, o)], Vec3::new(-9.0, 0.0, 0.0));
        for t in 0..4 {
            let m = Rigid { inst: 0, n: 1, at: at(Vec3::new(0.3 * t as f32, 0.0, 0.0), Vec3::splat(4.0)), moved: true };
            mb.update(&levels, &[Some(m)], eye, |li, e, w| words[li][e] = w);
            mb.jobs.clear();
            let n = |li: usize, f: fn(u32) -> bool| words[li].iter().filter(|&&w| f(w)).count();
            assert_eq!(n(1, |w| w == CLIP_UNFILLED), 0);
            assert!(n(0, |w| w == CLIP_UNFILLED) > 0 && n(0, |w| w < NO_SLOT) > 0);
            let mut slots: Vec<u32> = words.iter().flatten().copied().filter(|&w| w < NO_SLOT).collect();
            slots.sort_unstable();
            slots.dedup();
            assert_eq!((slots.len(), mb.used()), (MV_SLOTS, MV_SLOTS));
            let far = |f: fn(u32) -> bool| -> Vec<f32> {
                let bricks = (0..NB * NB * NB).map(|i| o + IVec3::new(i % NB, i / NB % NB, i / (NB * NB)));
                bricks.filter(|&b| f(words[0][page_index(b)])).map(|b| (brick_centre(b, 0.05) - eye).length()).collect()
            };
            let (held, waiting) = (far(|w| w < NO_SLOT), far(|w| w == CLIP_UNFILLED));
            assert!(held.into_iter().fold(0.0, f32::max) <= waiting.into_iter().fold(f32::MAX, f32::min) + 1e-4);
        }
    }
}
