//! What the static instances put in the clipmap's bricks (clipmap.rs): for each brick its distance at the centre, its
//! dense samples, and whether it needs a slot. Bricks are filled in blocks of BLOCK³. A block's bricks lie near each
//! other, so few of the scene's instances can be the nearest to any of them: one search finds those of the block, its
//! eighths keep those of them that can be nearest there, and a brick is left with the few it has to read. Each sample is
//! the least of their distances and of a bound on those left out (`cut`), so it is never more than over all instances,
//! and the same but where a field's reads jump (off its bands they are bounds). A field's read can exceed the way to the
//! surface, and a ray steps by a sample beyond the band, so there a sample is what the read says for sure (`clear`). In a
//! box far from every surface for its size (FAR) the samples are bounds from the distance at its centre instead, and no
//! smaller box is looked at. The distance at a box's centre also bounds an instance's distance over the whole box from
//! below: it leaves out instances whose own boxes reach nearer than they do, and the reads left start at the level of the
//! instance's field whose band reaches that far (fields.rs `Reader`).
//!
//! What a brick gets depends only on its place, so natively a thread fills the bricks a scroll took in beside the
//! frames (`Filler`).

use bevy::math::{IVec3, Vec3};
use rayon::prelude::*;
use std::sync::Arc;

use crate::clipmap::{brick_box, brick_centre, dense_sample, BAND, CAP, DENSE_REACH};
use crate::fields::{Bvh, FieldLib, Reader};

/// bricks per block along an axis (blocks lie at multiples of it)
pub const BLOCK: i32 = 4;
/// blocks a thread takes at a time
const RUN: usize = 8;
/// a distance changes by at most this times the way between two points (a field's reads, trilinear between samples of
/// levels ever coarser, are a little steeper than a distance)
const SLOPE: f32 = 1.05;

/// a box whose distance at its centre is at least this many times what it can change by within the box takes its
/// bricks' distances and samples as bounds from that one: at most a quarter lower than the distances there, at a corner
/// on the side away from the surface, so a ray crossing this empty space takes a few more of its longest steps
const FAR: f32 = 7.0;

/// What a brick needs: a slot with these instances listed, or none (the centre's distance).
pub enum Brick {
    Empty(f32),
    /// the instances, whether one of them may be a direct light
    Band(Vec<i32>, bool),
}

/// Bricks of a block to fill: level, block (its lowest brick is BLOCK times it), a bit per brick (x fastest).
#[derive(Clone, Copy)]
pub struct Block {
    pub li: usize,
    pub b: IVec3,
    pub mask: u64,
}

/// A filled block: per brick asked for, its world brick, what it needs, and its 8 dense samples (x fastest).
pub struct Filled {
    pub li: usize,
    pub bricks: Vec<(IVec3, Brick, [f32; 8])>,
}

/// A brick's bit in its block's mask.
pub fn brick_bit(b: IVec3) -> u64 {
    let s = b.rem_euclid(IVec3::splat(BLOCK));
    1 << (s.x + BLOCK * (s.y + BLOCK * s.z))
}

pub struct Statics {
    lib: Arc<FieldLib>,
    /// level 0's voxel
    h0: f32,
    /// the static instances, and their boxes' tree
    inst: Vec<usize>,
    bvh: Bvh,
    /// per instance of the library: one of its field's materials may be a direct light
    light: Vec<bool>,
}

/// An instance that may be the nearest somewhere in a box of points.
#[derive(Clone, Copy)]
struct Near {
    /// the library's instance
    k: usize,
    lo: Vec3,
    hi: Vec3,
    /// two voxels of its field at the level read first: its reads can lie below the way to its box or its surface by
    /// that much
    edge: f32,
    /// from its box to the box of points, or `out` if that is more
    gap: f32,
    /// its distance is at least this over the box of points, inside or out
    least: f32,
    /// its reads are at least this over the box of points, all outside it (0: not known)
    out: f32,
}

/// The instances left for a box of points: near[from .. to]; those left out are at least `cut` from all of it.
#[derive(Clone, Copy)]
struct Left {
    from: usize,
    to: usize,
    cut: f32,
}

/// A box of n³ bricks from brick b.
#[derive(Clone, Copy)]
struct Part {
    b: IVec3,
    n: i32,
}

/// Between two boxes (0 where they meet).
fn gap(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> f32 {
    (a.0 - b.1).max(b.0 - a.1).max(Vec3::ZERO).length()
}

impl Statics {
    pub fn new(lib: Arc<FieldLib>, h0: f32, light: Vec<bool>) -> Self {
        let inst: Vec<usize> = (0..lib.instances.len()).filter(|&i| !lib.instances[i].dynamic).collect();
        let bvh = Bvh::new(inst.iter().map(|&i| (lib.instances[i].box_min, lib.instances[i].box_max)).collect());
        Self { lib, h0, inst, bvh, light }
    }

    /// The blocks filled, in parallel where there are threads.
    pub fn fill(&self, blocks: &[Block]) -> Vec<Filled> {
        blocks
            .par_chunks(RUN)
            .flat_map_iter(|run| {
                let mut rd = Reader::new(&self.lib);
                let mut near = vec![];
                run.iter().map(move |b| self.block(&mut rd, &mut near, *b)).collect::<Vec<_>>()
            })
            .collect()
    }

    fn block(&self, rd: &mut Reader, near: &mut Vec<Near>, bl: Block) -> Filled {
        let h = self.h0 * 2f32.powi(bl.li as i32);
        let part = Part { b: bl.b * BLOCK, n: BLOCK };
        let mut out = Filled { li: bl.li, bricks: Vec::with_capacity(bl.mask.count_ones() as usize) };
        // the instances that may be the nearest to a point of the block: within what the nearest to its centre allows
        let (c, r) = part.ball(h);
        let d = self.bvh.nearest(c, |k| rd.inst_value(self.inst[k], c, bl.li, 0.0), f32::INFINITY);
        near.clear();
        let cut = SLOPE * (d.max(0.0) + r);
        self.bvh.within(c, cut + r, |k, (lo, hi)| {
            let k = self.inst[k];
            near.push(Near { k, lo, hi, edge: 2.0 * self.lib.fields[self.lib.instances[k].field].h * 2f32.powi(bl.li as i32), gap: 0.0, least: 0.0, out: 0.0 });
        });
        let all = Left { from: 0, to: near.len(), cut };
        self.part(rd, near, all, h, &bl, part, &mut out.bricks);
        out
    }

    /// The bricks of `part` the block asks for, whose nearest instances are among `left`.
    #[allow(clippy::too_many_arguments)]
    fn part(&self, rd: &mut Reader, near: &mut Vec<Near>, left: Left, h: f32, bl: &Block, part: Part, out: &mut Vec<(IVec3, Brick, [f32; 8])>) {
        if !part.wanted(bl.mask) {
            return;
        }
        let (c, r) = part.ball(h);
        let pts = part.points(h);
        // the least distance at the centre, and with it which of the instances can be the nearest anywhere in the part
        let first = near.len();
        let (mut d, mut sure, mut arg) = (f32::INFINITY, f32::INFINITY, first);
        let reach = |d: f32| SLOPE * (d.max(0.0) + r);
        let mut cut = left.cut;
        for i in left.from..left.to {
            let mut q = near[i];
            q.gap = gap((q.lo, q.hi), pts).max(q.out);
            if q.gap > reach(d) {
                cut = cut.min(q.gap);
                continue;
            }
            q.least = q.least.max(q.gap);
            if q.dist(c) < d.max(q.edge) {
                let (v, low) = rd.inst_read(q.k, c, bl.li, q.least);
                sure = sure.min(clear(v, low, h));
                q.least = q.least.max(low - r);
                // (behind its faces it reads less than the way to them, by its back shell)
                let out = low - r - q.edge;
                if v > 0.0 && out > 0.0 {
                    q.out = q.out.max(out);
                    q.gap = q.gap.max(q.out);
                }
                if v < d {
                    (d, arg) = (v, near.len());
                }
            }
            near.push(q);
        }
        // the nearest at the centre first, then those within reach
        let mut end = first;
        if arg < near.len() {
            near.swap(first, arg);
            end += 1;
            for i in first + 1..near.len() {
                if near[i].gap <= reach(d) {
                    near.swap(end, i);
                    end += 1;
                } else {
                    cut = cut.min(near[i].gap);
                }
            }
        }
        near.truncate(end);
        // (the instances left out may be nearer)
        let near_c = sure.min(cut);
        if near_c >= FAR * SLOPE * r {
            let at = |p: Vec3| near_c - SLOPE * (p - c).length();
            for k in 0..part.n * part.n * part.n {
                let b = part.b + IVec3::new(k % part.n, k / part.n % part.n, k / (part.n * part.n));
                if bl.mask & brick_bit(b) != 0 {
                    out.push((b, Brick::Empty(at(brick_centre(b, h))), std::array::from_fn(|j| at(dense_sample(b, j, h)))));
                }
            }
        } else if part.n > 1 {
            let n = part.n / 2;
            for k in 0..8 {
                self.part(rd, near, Left { from: first, to: end, cut }, h, bl, Part { b: part.b + n * IVec3::new(k & 1, k >> 1 & 1, k >> 2), n }, out);
            }
        } else {
            let b = part.b;
            let ds: [f32; 8] = std::array::from_fn(|j| least(rd, &near[first..], dense_sample(b, j, h), bl.li, h).min(cut));
            // no point of a brick whose samples all lie this far from the surface comes within the band
            let brick = if ds.iter().all(|v| v.abs() >= (DENSE_REACH + BAND) * h) {
                Brick::Empty(near_c)
            } else {
                let (lo, hi) = brick_box(b, h);
                let mut list = vec![];
                self.bvh.overlap(lo - CAP * h, hi + CAP * h, |k| list.push(self.inst[k] as i32));
                let light = list.iter().any(|&i| self.light[i as usize]);
                Brick::Band(list, light)
            };
            out.push((b, brick, ds));
        }
        near.truncate(first);
    }
}

/// An instance's distance as a brick keeps it, from its field's read v and what that says for sure (`inst_read`), voxel
/// h: beyond the band, where a ray steps by it, no more than is sure; within, where the pool's texels decide, the read.
pub fn clear(v: f32, low: f32, h: f32) -> f32 {
    if v > BAND * h { low.max(BAND * h) } else { v }
}

/// The least of the instances' distances at p (`clear`), read from level li, voxel h.
fn least(rd: &mut Reader, near: &[Near], p: Vec3, li: usize, h: f32) -> f32 {
    let (mut d, mut d2) = (f32::INFINITY, f32::INFINITY);
    for q in near {
        // (squared: most are farther than the least so far)
        let b2 = (p - p.clamp(q.lo, q.hi)).length_squared();
        if b2 < d2.max(q.edge * q.edge) && (q.out < d || q.out == 0.0) {
            let (v, low) = rd.inst_read(q.k, p, li, q.least);
            d = d.min(clear(v, low, h));
            d2 = d.max(0.0) * d.max(0.0);
        }
    }
    d
}

impl Near {
    /// From p to its box (0 inside it).
    fn dist(&self, p: Vec3) -> f32 {
        (p - p.clamp(self.lo, self.hi)).length()
    }
}

impl Part {
    /// The box of the bricks' dense samples (their centres lie in it).
    fn points(&self, h: f32) -> (Vec3, Vec3) {
        (dense_sample(self.b, 0, h), dense_sample(self.b + self.n - 1, 7, h))
    }

    /// A ball round those points: at a brick's centre, or the middle of the samples.
    fn ball(&self, h: f32) -> (Vec3, f32) {
        if self.n == 1 {
            return (brick_centre(self.b, h), DENSE_REACH * h);
        }
        let (lo, hi) = self.points(h);
        (0.5 * (lo + hi), 0.5 * (hi - lo).length())
    }

    /// One of its bricks is in the block's mask.
    fn wanted(&self, mask: u64) -> bool {
        let s = self.b.rem_euclid(IVec3::splat(BLOCK));
        // the bits of n³ bricks from the block's corner
        let bits = match self.n {
            1 => 1u64,
            2 => 0x33_0033,
            _ => u64::MAX,
        };
        mask & bits << (s.x + BLOCK * (s.y + BLOCK * s.z)) != 0
    }
}

/// Fills blocks for the frames to come: natively on a thread of its own, below the frame's threads in priority; on the
/// web, which has none, within `next`.
pub struct Filler {
    #[cfg(not(target_arch = "wasm32"))]
    to: std::sync::mpsc::Sender<Vec<Block>>,
    #[cfg(not(target_arch = "wasm32"))]
    done: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<Filled>>>,
    /// lists of blocks sent and not back yet
    #[cfg(not(target_arch = "wasm32"))]
    out: usize,
    #[cfg(target_arch = "wasm32")]
    statics: Arc<Statics>,
}

#[cfg(target_arch = "wasm32")]
impl Filler {
    pub fn new(statics: Arc<Statics>) -> Self {
        Self { statics }
    }

    pub fn ready(&self) -> bool {
        true
    }

    pub fn next(&mut self, blocks: Vec<Block>) -> Vec<Filled> {
        self.statics.fill(&blocks)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Filler {
    pub fn new(statics: Arc<Statics>) -> Self {
        let (to, todo) = std::sync::mpsc::channel::<Vec<Block>>();
        let (give, done) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("clipmap fill".into())
            .spawn(move || {
                low_priority();
                let mut near = vec![];
                // until the clipmap is dropped
                while let Ok(blocks) = todo.recv() {
                    let mut rd = Reader::new(&statics.lib);
                    if give.send(blocks.iter().map(|b| statics.block(&mut rd, &mut near, *b)).collect()).is_err() {
                        break;
                    }
                }
            })
            .expect("a thread for the clipmap");
        Self { to, done: std::sync::Mutex::new(done), out: 0 }
    }

    /// It takes blocks: at most one frame's wait while it fills another's.
    pub fn ready(&self) -> bool {
        self.out < 2
    }

    /// Hands it `blocks` to fill, and takes one list it has filled, if any.
    pub fn next(&mut self, blocks: Vec<Block>) -> Vec<Filled> {
        if !blocks.is_empty() {
            self.to.send(blocks).expect("the clipmap's thread");
            self.out += 1;
        }
        if self.out == 0 {
            return vec![];
        }
        match self.done.get_mut().unwrap().try_recv() {
            Ok(f) => {
                self.out -= 1;
                f
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => vec![],
            Err(e) => panic!("the clipmap's thread: {e}"),
        }
    }
}

/// Lowers the calling thread's priority where the system has thread priorities to set without rights.
#[cfg(not(target_arch = "wasm32"))]
fn low_priority() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
        }
        const THREAD_PRIORITY_LOWEST: i32 = -2;
        // SAFETY: kernel32's functions, on the calling thread's own handle
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapper::MeshSurface;

    /// voxels: no point of a box FAR from the surfaces is nearer to them (the smallest box: a brick)
    const OFF: f32 = (FAR - 1.0) * SLOPE * DENSE_REACH;

    /// The least of all the instances' distances at p as a brick keeps them, and as their fields read.
    fn all(s: &Statics, p: Vec3, li: usize) -> (f32, f32) {
        let h = s.h0 * 2f32.powi(li as i32);
        let mut rd = Reader::new(&s.lib);
        s.inst.iter().fold((f32::INFINITY, f32::INFINITY), |a, &k| {
            let (v, low) = rd.inst_read(k, p, li, 0.0);
            (a.0.min(clear(v, low, h)), a.1.min(v))
        })
    }

    /// A scene's fields as the app places them, level 0's voxel, and the static triangles.
    fn scene(key: &str) -> (Arc<FieldLib>, f32, MeshSurface) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut scene = crate::scenes::find(key).expect(key);
        let crate::sdf::SdfPlan::Fields(plan) = crate::job::now(crate::sdf::plan_sdf(&mut scene, root, &Default::default(), &crate::job::Pace::free())) else { panic!("{key} is no mesh scene") };
        let assets = root.join("assets");
        crate::field_asset::bake_missing(&plan.srcs, &assets);
        let builds = crate::field_asset::read(&plan.srcs, &assets).unwrap();
        let sdf = plan.finish(builds);
        (sdf.fields.unwrap().lib, sdf.voxel.unwrap(), sdf.sdf.mesh.unwrap())
    }

    /// Inside solids, where two overlap, and across their faces: samples and centres are the least of the instances'
    /// distances there too, so none reads less deep than the deepest of them says, and none beyond a face as outside.
    /// A block filled for some of its bricks gives them what the whole block does.
    #[test]
    fn samples_inside_solids() {
        use crate::fields::{build_field, FieldSrc, MeshBuilder};
        use bevy::math::Mat3;
        let mut m = MeshBuilder::default();
        m.cube(Vec3::ZERO, Vec3::new(2.6, 2.4, 2.5), 0);
        let src = FieldSrc { mesh: m.build("solid"), h: 0.1, outside: vec![], single: false, seen: vec![], xf: (Mat3::IDENTITY, Vec3::ZERO) };
        let mut lib = FieldLib::default();
        let f = lib.add_built(vec![build_field(&src)])[0];
        for (a, t) in [(0.0, Vec3::ZERO), (0.6, Vec3::new(3.1, 0.7, 0.4)), (1.1, Vec3::new(-9.0, 1.0, 6.0))] {
            lib.add_instance(f, Mat3::from_rotation_y(a), t, false);
        }
        let s = Statics::new(Arc::new(lib), 0.1, vec![false; 3]);
        let blocks: Vec<Block> = (0..12 * 12 * 12).map(|i| Block { li: 0, b: IVec3::new(i % 12, i / 12 % 12, i / 144) - 6, mask: u64::MAX }).collect();
        for li in 0..2 {
            let h = 0.1 * 2f32.powi(li as i32);
            let of = |mask: u64| s.fill(&blocks.iter().map(|b| Block { li, mask, ..*b }).collect::<Vec<_>>());
            let (whole, some) = (of(u64::MAX), of(0x8001_0420_1248_8421));
            let (mut inside, mut deep) = (0, 0);
            for (w, p) in whole.iter().zip(&some) {
                for (b, brick, ds) in &w.bricks {
                    let c = brick_centre(*b, h);
                    let kept = (0..8).map(|j| (dense_sample(*b, j, h), ds[j])).chain(if let Brick::Empty(d) = brick { Some((c, *d)) } else { None });
                    for (p, v) in kept {
                        let (d, read) = all(&s, p, li);
                        inside += (d < 0.0) as usize;
                        deep += (d < -10.0 * h) as usize;
                        // (off the band the finer levels, known not to hold the nearest, may not be read)
                        assert!(if d < BAND * h { (v - d).abs() <= 1e-5 * d.abs() } else { v <= read * 1.00001 && (d >= OFF * h || v >= 0.8 * d) }, "level {li} at {p}: {v} for {d}");
                    }
                }
                for (b, _, ds) in &p.bricks {
                    assert_eq!(*ds, w.bricks.iter().find(|q| q.0 == *b).unwrap().2, "level {li} brick {b}");
                }
                assert_eq!(p.bricks.len(), 0x8001_0420_1248_8421u64.count_ones() as usize);
            }
            println!("level {li}: {inside} distances inside, {deep} of them 10 voxels deep");
            assert!(inside > 200 && (li > 0 || deep > 100));
        }
    }

    /// Blocks of the window of level li about the scene's middle, one in `step`.
    fn blocks(s: &Statics, li: usize, step: usize) -> Vec<Block> {
        let h = s.h0 * 2f32.powi(li as i32);
        let (lo, hi) = s.inst.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), &i| (a.min(s.lib.instances[i].box_min), b.max(s.lib.instances[i].box_max)));
        let o = (0.5 * (lo + hi) / (8.0 * BLOCK as f32 * h)).round().as_ivec3() - 8;
        (0..16 * 16 * 16).step_by(step).map(|i| Block { li, b: o + IVec3::new(i % 16, i / 16 % 16, i / 256), mask: u64::MAX }).collect()
    }

    /// In the zoo, at every level a view could have: within the band a brick's samples and its centre's distance are
    /// the least of all the instances'; beyond it, where a ray steps by them, no more than the way to the nearest
    /// triangle (the step would pass it), and less than the least only FAR from the surfaces, by at most a
    /// quarter of it, or, in a scene whose fields' reads jump (CLIP_SCENE), in few other places; a brick without a slot
    /// holds no surface.
    #[test]
    fn zoo_samples_are_the_least_distances() {
        // CLIP_SCENE: other scenes, comma-separated
        for key in std::env::var("CLIP_SCENE").ok().filter(|k| !k.is_empty()).unwrap_or("zoo".into()).split(',') {
            samples_are_the_least_distances(key);
        }
    }

    fn samples_are_the_least_distances(key: &str) {
        let (lib, h0, tris) = scene(key);
        let s = Statics::new(lib.clone(), h0, vec![false; lib.instances.len()]);
        for li in 0..4 {
            let h = h0 * 2f32.powi(li as i32);
            let filled = s.fill(&blocks(&s, li, 7));
            // the way from p to the triangles
            let way = |p: Vec3| (tris.nearest(p, f32::INFINITY, |_, n| Some(n)).unwrap().0 - p).length();
            // per brick: samples, those over and under the least, the worst of each, samples beyond the band past the
            // triangles, the worst of all, those under it not FAR, the fields' own worst past the triangles
            let sums: Vec<(usize, usize, usize, f32, f32, usize, f32, usize, f32)> = filled
                .par_iter()
                .flat_map_iter(|f| f.bricks.iter())
                .map(|(b, brick, ds)| {
                    let mut t = (0, 0, 0, 0f32, 0f32, 0, 0f32, 0, 0f32);
                    let mut one = |p: Vec3, v: f32| {
                        let d = all(&s, p, li).0;
                        t.0 += 1;
                        // (the least is itself a bound, which can lie further below the distance)
                        let over = v > d + 1e-5 * d.abs() && (d <= BAND * h || v > way(p) + 1e-3 * h);
                        t.1 += over as usize;
                        let under = v < d - 1e-5 * d.abs();
                        t.7 += (under && !(d >= OFF * h && v >= 0.74 * d)) as usize;
                        t.2 += under as usize;
                        t.3 = t.3.max((v - d) / h);
                        t.4 = t.4.max((d - v) / h);
                        d
                    };
                    for (j, &v) in ds.iter().enumerate() {
                        one(dense_sample(*b, j, h), v);
                    }
                    let c = brick_centre(*b, h);
                    if let Brick::Empty(v) = brick {
                        assert!(one(c, *v).abs() > BAND * h, "level {li} brick {b}: empty beside a surface");
                    }
                    // the triangles, at one sample a brick
                    if ds[0] > 0.0 {
                        let p = dense_sample(*b, 0, h);
                        let (q, read) = (way(p), all(&s, p, li).1);
                        let over = (ds[0] - q) / h;
                        t.5 += (ds[0] > 1.001 * BAND * h && over > 1e-3) as usize;
                        t.6 = t.6.max(over);
                        t.8 = t.8.max((read - q) / h);
                    }
                    t
                })
                .collect();
            let t = sums.iter().fold((0, 0, 0, 0f32, 0f32, 0, 0f32, 0, 0f32), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3.max(b.3), a.4.max(b.4), a.5 + b.5, a.6.max(b.6), a.7 + b.7, a.8.max(b.8)));
            println!("level {li} of {key}: {} distances, {} over the least (by {} voxels at most), {} under (by {}), {} of them not far; {} of {} beyond the band past the triangles; all, by {} voxels at most (as read: {})", t.0, t.1, t.3, t.2, t.4, t.7, t.5, sums.len(), t.6, t.8);
            assert_eq!((t.1, t.5), (0, 0), "level {li}");
            assert!(t.7 * 100 < t.0 && (key != "zoo" || t.7 == 0), "level {li}");
        }
    }
}
