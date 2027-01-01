//! The lights behind the materials in the probes' buffer, each a record of four vec4s in the world's frame: first the
//! small glowing solids (`Table`; scenes/emitters.rs, hit.wgsl `emitter`), then the sun, the sphere lights and the
//! rectangles (`Lamps`; shaders/light_map.wgsl). A light keeps its number, its place in its table, and its record is written
//! again when it changes. `ListPass` lists, every frame, the lamps that reach each block of the world.

use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::emitters::Emitter;
use crate::scenes::{Lights, Pose, Scene, SceneTime};
use bevy::math::Vec3;

/// A light's record: its centre and its material, whose emission it gives off; its two longer half axes, with its patches
/// along each; its third half axis and the share of its box's surface its own has (0: no light).
pub type Record = [[f32; 4]; 4];

/// A lamp is dynamic while it moved within this many frames: probes cache its direct light apart from that of the lights
/// that stand still, refreshed every frame (light_vis.wgsl).
const DYN_HOLD: u32 = 8;

const NONE: Record = [[0.0; 4]; 4];

/// `at`: where the object it is part of is, if it is part of one.
fn record(e: &Emitter, at: Option<Pose>) -> Record {
    let p = at.unwrap_or(Pose::at(Vec3::ZERO, true));
    if !p.on {
        return NONE;
    }
    let [u, v, w] = e.axes.map(|a| p.rot * a);
    [(p.pos + p.rot * e.c).extend(e.mat as f32), u.extend(e.cuts[0]), v.extend(e.cuts[1]), w.extend(e.fill)].map(|r| r.to_array())
}

/// The table as the CPU keeps it.
#[derive(Clone)]
pub struct Table {
    /// each with the pose of the object it is part of
    lights: Vec<(Emitter, Option<fn(&SceneTime) -> Pose>)>,
    /// what the GPU holds
    sent: Vec<Record>,
}

impl Table {
    pub fn new(scene: &Scene) -> Self {
        let lights: Vec<_> = scene.emitters.iter().map(|e| (e.clone(), e.mover.map(|m| scene.movers[m].pose))).collect();
        Self { sent: vec![NONE; lights.len()], lights }
    }

    pub fn len(&self) -> usize {
        self.lights.len()
    }

    /// Those that stand still: centre and radius.
    pub fn still(&self) -> Vec<[f32; 4]> {
        self.lights.iter().filter(|s| s.1.is_none()).map(|(e, _)| e.c.extend(e.radius()).to_array()).collect()
    }

    /// The records that the GPU's buffer starts with.
    pub fn sent(&self) -> &[[f32; 4]] {
        self.sent.as_flattened()
    }

    /// The records that changed by time t, each with its number.
    pub fn update(&mut self, t: &SceneTime) -> Vec<(usize, Record)> {
        let new = self.lights.iter().map(|(e, pose)| record(e, pose.map(|p| p(t))));
        let mut changed = vec![];
        for (i, (r, old)) in new.zip(&mut self.sent).enumerate() {
            if r != *old {
                *old = r;
                changed.push((i, r));
            }
        }
        changed
    }
}

/// light_map.wgsl's kinds of light
const SPHERE: f32 = 1.0;
const SUN: f32 = 2.0;
const RECT: f32 = 3.0;

/// A lamp as light_map.wgsl `light_at` reads it, but whether it moves.
fn lamp(p: Vec3, kind: f32, [e1, e2]: [Vec3; 2], range: f32, col: Vec3, r: f32) -> Record {
    [p.extend(kind), e1.extend(range), e2.extend(0.0), col.extend(r)].map(|v| v.to_array())
}

/// The lamps as the GPU has them: the sun, the sphere lights, the rectangles, and last the balls in flight (orb.rs). One that
/// is not there this frame has no kind.
pub struct Lamps {
    sent: Vec<Record>,
    /// each one's place and shape (all of its record but its range and colour), the frame that last changed, and the
    /// frame since which it has been moving
    shape: Vec<[f32; 11]>,
    moved: Vec<u32>,
    since: Vec<u32>,
}

impl Lamps {
    /// How many the scene has room for.
    pub fn room(scene: &Scene) -> usize {
        1 + scene.lights + crate::orb::MAX_ORBS
    }

    pub fn new(room: usize) -> Self {
        Self { sent: vec![NONE; room], shape: vec![[0.0; 11]; room], moved: vec![0; room], since: vec![0; room] }
    }

    /// The light slots of the scene (common.wgsl S_SLOTS).
    pub fn slots(&self) -> u32 {
        crate::scenes::slots(self.sent.len()) as u32
    }

    /// Brings the records to this frame's lights: those that changed, each with its number, and for the frame uniform
    /// whether any moves, and the frame since which a cached shadow factor of a light that stands still, and of one that
    /// moves, is current.
    pub fn step(&mut self, l: &Lights, f: u32) -> (Vec<(usize, Record)>, [u32; 3]) {
        let none = [Vec3::ZERO; 2];
        let sphere = |s: &crate::scenes::SphereLight| if s.r > 0.0 { lamp(s.pos, SPHERE, none, s.range, s.col, s.r) } else { NONE };
        let sun = if l.sun_col.element_sum() > 0.0 { lamp(l.sun_dir, SUN, none, 0.0, l.sun_col, (0.5 * l.sun_angle).tan()) } else { NONE };
        let mut now = vec![sun];
        now.extend(l.spheres.iter().map(sphere));
        now.extend(l.rects.iter().map(|r| lamp(r.corner, RECT, [r.e1, r.e2], r.range, r.col, 0.0)));
        let balls = self.sent.len() - l.shot.len();
        assert!(now.len() <= balls, "{} lights in a scene with room for {balls}", now.len());
        now.resize(balls, NONE);
        now.extend(l.shot.iter().map(|s| s.as_ref().map_or(NONE, sphere)));

        // A cached sum is current once it postdates every change of its set of lights (a light turns dynamic when it
        // moves, static DYN_HOLD frames after its last move) and every move of a light in it.
        let (mut any, mut still, mut moving) = (0, 1, 1);
        let mut changed = vec![];
        for (i, mut r) in now.into_iter().enumerate() {
            let [a, b, c, d] = r;
            let shape = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], c[0], c[1], c[2], d[3]];
            if shape != self.shape[i] {
                if f - self.moved[i] >= DYN_HOLD {
                    self.since[i] = f;
                }
                self.shape[i] = shape;
                self.moved[i] = f;
            }
            let m = self.moved[i];
            if f - m < DYN_HOLD {
                any = 1;
                still = still.max(self.since[i]);
                moving = moving.max(m);
                r[2][3] = 1.0;
            } else {
                still = still.max(m + DYN_HOLD);
                moving = moving.max(m + DYN_HOLD);
            }
            if r != self.sent[i] {
                self.sent[i] = r;
                changed.push((i, r));
            }
        }
        (changed, [any, still, moving])
    }
}

/// light_map.wgsl's note of a listed light in sight, which does nothing; the probes' marches swap in their own (light_vis.wgsl).
pub const SEEN_STUB: &str = "fn rest_seen(id: u32) {}\n";

/// light_map.wgsl BLOCK, and its REC_WORDS with that many light slots
const BLOCK: i32 = 4;
const fn rec_words(slots: usize) -> u32 {
    9 + (slots as u32 + 1) / 2
}

/// Where the lists lie in g_need (words).
pub struct Blocks {
    /// the world's record
    pub at: u32,
    /// each level entry's first record, and its blocks
    pub first: Vec<u32>,
    count: Vec<u32>,
    /// the memory of the lists: for every light the world's own list, then that of the blocks
    pool: [u32; 2],
    /// light_lists.wgsl `used`: its words
    used: u32,
    /// the entries in the order their blocks are filled: those of a step have their coarser one in an earlier step
    steps: Vec<Vec<u32>>,
}

impl Blocks {
    /// For entries with windows of these sizes (cells), stacks of `nls` levels, and this many lamps, from word `at` on.
    pub fn new(dims: &[[i32; 3]], nls: usize, lamps: usize, at: u32) -> Self {
        let slots = crate::scenes::slots(lamps);
        let count: Vec<u32> = dims.iter().map(|d| d.iter().map(|d| ((d + 2 * BLOCK - 2) / BLOCK) as u32).product()).collect();
        let mut end = at + rec_words(slots);
        let mut first = vec![];
        for n in &count {
            first.push(end);
            end += n * rec_words(slots);
        }
        // (a list holds what no slot does; a block that finds no room takes the coarser one's)
        let room = if lamps > slots { lamps as u32 + LIST_WORDS * count.iter().sum::<u32>() } else { 0 };
        let used = 4 + 1 + count.iter().sum::<u32>() + if lamps > slots { (1 + (lamps as u32).div_ceil(32)) * count.iter().sum::<u32>() } else { 0 };
        let mut depth = vec![0; dims.len()];
        for e in (0..dims.len()).rev() {
            depth[e] = crate::rings::parent_entry(e, nls, dims.len()).map_or(0, |p| depth[p] + 1);
        }
        let steps = (0..=depth.iter().copied().max().unwrap_or(0)).map(|d| (0..dims.len() as u32).filter(|&e| depth[e as usize] == d).collect()).collect();
        Self { at, first, count, pool: [end, room], used, steps }
    }

    /// The words of it all.
    pub fn words(&self) -> u32 {
        self.pool[0] + self.pool[1] - self.at
    }

    /// Per dispatch its threads and what light_lists.wgsl `BlockU` says of it: the world's record, then each step's.
    fn dispatches(&self) -> Vec<(u32, [[u32; 4]; 16])> {
        let of = |entries: &[u32]| {
            let mut u = [[0; 4]; 16];
            let mut n = 0;
            for (i, &e) in entries.iter().enumerate() {
                u[1 + i] = [e, n, 0, 0];
                n += self.count[e as usize];
            }
            let n = n.max(1);
            u[0] = [entries.len() as u32, n, self.pool[0], self.pool[1]];
            (n, u)
        };
        std::iter::once(of(&[])).chain(self.steps.iter().map(|s| of(s))).collect()
    }
}

/// The lists' memory per block, on average (words).
const LIST_WORDS: u32 = 16;

/// Lists the lamps that reach each block of the world, every frame (light_lists.wgsl).
pub struct ListPass {
    pipe: Pipe<wgpu::ComputePipeline>,
    bg: wgpu::BindGroup,
    pub used: wgpu::Buffer,
    /// threads per dispatch
    runs: Vec<u32>,
    blocks: u32,
    /// light_sight.wgsl: the probes' word, and the blocks' records by it
    sight: [Pipe<wgpu::ComputePipeline>; 2],
    sight_bg: wgpu::BindGroup,
}

/// The stride of the dispatches' uniforms: BlockU's size, and the offsets' alignment.
const STRIDE: u64 = 256;

impl ListPass {
    pub fn new(device: &wgpu::Device, blocks: &Blocks, g0: &wgpu::BindGroupLayout, source: impl Fn(&'static str) -> String + Clone + Send + Sync + 'static) -> Self {
        let (runs, us): (Vec<u32>, Vec<[[u32; 4]; 16]>) = blocks.dispatches().into_iter().unzip();
        let l = layout(device, "light lists", &[storage_entry(0, false), dyn_uniform_entry(1, STRIDE)]);
        let used = storage_zeroed(device, "light lists used", 4 * blocks.used as u64);
        let u = storage_init_usage(device, "light lists u", &us, wgpu::BufferUsages::UNIFORM);
        let part = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &u, offset: 0, size: wgpu::BufferSize::new(STRIDE) });
        let bg = bind_group(device, "light lists", &l, &[used.as_entire_binding(), part]);
        let ls = layout(device, "light sight", &[storage_entry(0, false)]);
        let sight_bg = bind_group(device, "light sight", &ls, &[used.as_entire_binding()]);
        let sight = [("light sight", "look"), ("light drop", "drop")].map(|(label, entry)| {
            let s = source.clone();
            compute_pipeline_entry(device, label, move || s("light_sight.wgsl"), entry, &[g0, &ls])
        });
        Self { pipe: compute_pipeline(device, "light lists", move || source("light_lists.wgsl"), &[g0, &l]), bg, used, runs, blocks: blocks.count.iter().sum(), sight, sight_bg }
    }

    pub fn ready(&self) -> bool {
        self.pipe.get().is_some() && self.sight.iter().all(|p| p.get().is_some())
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup) {
        let Some(pipe) = self.pipe.get() else { return };
        enc.clear_buffer(&self.used, 0, Some(16));
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light lists"), timestamp_writes: timer.writes("light lists") });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, g0, &[]);
        for (i, &n) in self.runs.iter().enumerate() {
            pass.set_bind_group(1, &self.bg, &[i as u32 * STRIDE as u32]);
            dispatch_1d(&mut pass, n);
        }
    }

    /// Takes the lights that none of a block's probes sees out of its record, after the shadow factors of these `probes`.
    pub fn drop_dark(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup, probes: u32) {
        let [Some(look), Some(drop)] = self.sight.each_ref().map(|p| p.get()) else { return };
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light sight"), timestamp_writes: timer.writes("light sight") });
        pass.set_bind_group(0, g0, &[]);
        pass.set_bind_group(1, &self.sight_bg, &[]);
        pass.set_pipeline(&look);
        dispatch_1d(&mut pass, probes);
        pass.set_pipeline(&drop);
        dispatch_1d(&mut pass, self.blocks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::Mat3;

    /// A solid follows its object, and only what moves is sent again.
    #[test]
    fn what_moves_is_sent_again() {
        let e = Emitter { c: Vec3::X, axes: [Vec3::X * 0.3, Vec3::Y * 0.2, Vec3::Z * 0.1], mat: 7, cuts: [2.0, 1.0], fill: 1.0, mover: Some(0) };
        let door: fn(&SceneTime) -> Pose = |t| Pose { pos: Vec3::Y * t.time_ms as f32, rot: Mat3::from_cols(Vec3::Y, -Vec3::X, Vec3::Z), on: t.light_on };
        let mut t = Table { lights: vec![(Emitter { mover: None, ..e.clone() }, None), (e, Some(door))], sent: vec![NONE; 2] };
        let at = |ms: f64, on: bool| SceneTime { time_ms: ms, light_on: on, poses: vec![], joints: vec![] };
        assert_eq!(t.still().len(), 1);
        assert_eq!(t.update(&at(0.0, true)).len(), 2);
        assert!(t.update(&at(0.0, true)).is_empty());
        let moved = t.update(&at(2.0, true));
        assert_eq!(moved, [(1, [[0.0, 3.0, 0.0, 7.0], [0.0, 0.3, 0.0, 2.0], [-0.2, 0.0, 0.0, 1.0], [0.0, 0.0, 0.1, 1.0]])]);
        assert_eq!(t.update(&at(2.0, false)), [(1, NONE)]);
    }

    /// A lamp keeps its number, counts as moving for DYN_HOLD frames after a move, and keeps its range when it is dimmed.
    #[test]
    fn lamps_keep_their_numbers() {
        use crate::scenes::{RectLight, SphereLight};
        let mut l = Lights { sun_dir: Vec3::Y, spheres: vec![SphereLight::new(Vec3::X, 0.1, Vec3::ONE)], rects: vec![RectLight::new(Vec3::ZERO, Vec3::X, Vec3::Z, Vec3::ONE)], ..Default::default() };
        let mut s = Lamps::new(3 + crate::orb::MAX_ORBS);
        let ids = |c: &[(usize, Record)]| c.iter().map(|c| c.0).collect::<Vec<_>>();
        // (no sun, no balls)
        assert_eq!(ids(&s.step(&l, 100).0), [1, 2]);
        assert_eq!(s.step(&l, 101).1, [1, 100, 100]);
        let (c, stamps) = s.step(&l, 108);
        assert_eq!((ids(&c), stamps), (vec![1, 2], [0, 108, 108]));
        let range = s.sent[1][1][3];
        l.spheres[0].col *= 0.01;
        l.shot[2] = Some(SphereLight::new(Vec3::Z, 0.2, Vec3::ONE));
        let (c, stamps) = s.step(&l, 200);
        assert_eq!((ids(&c), stamps), (vec![1, 5], [1, 200, 200]));
        assert_eq!((s.sent[1][1][3], s.sent[1][2][3], s.sent[5][2][3]), (range, 0.0, 1.0));
    }

    /// Every block has its own record, every dispatch's blocks are counted, and an entry comes after its coarser one.
    #[test]
    fn blocks_follow_the_coarser_ones() {
        let dims = [[16, 8, 16], [9, 5, 9], [5, 3, 5], [16, 8, 16], [9, 5, 9], [5, 3, 5]];
        let b = Blocks::new(&dims, 3, 40, 1000);
        assert_eq!(b.steps, [vec![5], vec![2, 4], vec![1, 3], vec![0]]);
        // (a window of 16 cells touches 5 blocks wherever it starts, one of 5 two)
        assert_eq!((b.count[0], b.count[2]), (5 * 3 * 5, 2 * 2 * 2));
        assert_eq!((b.first[0] - b.at, b.first[1] - b.first[0]), (21, 75 * 21));
        let d = b.dispatches();
        assert_eq!((d[0].0, d[0].1[0][0]), (1, 0));
        assert_eq!((d[2].0, d[2].1[2]), (b.count[2] + b.count[4], [4, b.count[2], 0, 0]));
        assert_eq!(b.words(), b.pool[0] - 1000 + 40 + LIST_WORDS * b.count.iter().sum::<u32>());
        assert!(Blocks::new(&dims, 3, 23, 0).pool[1] == 0);
    }
}
