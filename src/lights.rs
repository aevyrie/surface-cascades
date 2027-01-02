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
    /// of those that the last `step` found changed, in its order: each one's ball before
    was: Vec<[f32; 4]>,
}

/// A lamp's middle and its range, as light_used.wgsl has them: a range of 0 has no end, below 0 it is off.
fn ball([a, b, c, _]: &Record) -> [f32; 4] {
    if a[3] == 0.0 {
        return [0.0, 0.0, 0.0, -1.0];
    }
    let mid = [0, 1, 2].map(|i| a[i] + 0.5 * (b[i] + c[i]));
    [mid[0], mid[1], mid[2], b[3]]
}

impl Lamps {
    /// How many the scene has room for.
    pub fn room(scene: &Scene) -> usize {
        1 + scene.lights + crate::orb::MAX_ORBS
    }

    pub fn new(room: usize) -> Self {
        Self { sent: vec![NONE; room], shape: vec![[0.0; 11]; room], moved: vec![0; room], since: vec![0; room], was: vec![] }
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
        self.was.clear();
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
                self.was.push(ball(&self.sent[i]));
                self.sent[i] = r;
                changed.push((i, r));
            }
        }
        (changed, [any, still, moving])
    }
}

/// light_map.wgsl's note of a listed light in sight, which does nothing; the probes' marches swap in their own (light_vis.wgsl).
pub const SEEN_STUB: &str = "fn rest_seen(id: u32) {}\nfn rest_unseen(id: u32) -> bool { return false; }\nfn rest_factor() -> f32 { return factor(g_vis_in, REST); }\n";

/// light_map.wgsl REC_WORDS with that many light slots
const fn rec_words(slots: usize) -> u32 {
    10 + (slots as u32 + 1) / 2 + 8
}

/// Where the blocks' records lie in g_need (words).
pub struct Blocks {
    /// the world's record
    pub at: u32,
    /// each level entry's first record
    pub first: Vec<u32>,
    /// the records, the world's among them, and the words of each, and of the masks behind them
    count: u32,
    rec: u32,
    mask: u32,
    lamps: u32,
}

impl Blocks {
    /// For entries with windows of these sizes (cells) and this many lamps, from word `at` on.
    pub fn new(dims: &[[i32; 3]], lamps: usize, at: u32) -> Self {
        let rec = rec_words(crate::scenes::slots(lamps));
        let (mut count, mut first) = (1, vec![]);
        for d in dims {
            first.push(at + rec * count);
            count += crate::blocks::block_dims(*d).iter().product::<i32>() as u32;
        }
        Self { at, first, count, rec, mask: (lamps as u32).div_ceil(32), lamps: lamps as u32 }
    }

    /// The words of it all.
    pub fn words(&self) -> u32 {
        self.count * (self.rec + 2 * self.mask)
    }

    /// Where light_used.wgsl `used` has the records' words, its two lists of nodes (`nodes` of them, and the world), and its end.
    fn used(&self, nodes: u32) -> [u32; 4] {
        let recs = WAS_AT + WAS * self.lamps;
        let first = recs + self.count * (2 + 2 * self.mask);
        [recs, first, first + 1 + nodes, first + 2 * (1 + nodes)]
    }
}

/// light_used.wgsl: the words per light that changed, and where the first's are
const WAS: u32 = 5;
const WAS_AT: u32 = 7;

/// Keeps what lamps reach each block of the world (light_lists.wgsl), and which of them its probes see (light_sight.wgsl), each
/// for the nodes of blocks where something changed (light_walk.wgsl).
pub struct ListPass {
    /// for the lists, for the sight: the walk over the nodes, and the pass over those it found
    pipes: [[Pipe<wgpu::ComputePipeline>; 2]; 2],
    walk_bg: wgpu::BindGroup,
    bg: wgpu::BindGroup,
    pub used: wgpu::Buffer,
    sizes: wgpu::Buffer,
    nodes: u32,
    at: [u32; 4],
    /// the last frame whose changes both passes took in, by the number that marks go by, and each entry's window then
    done: std::sync::atomic::AtomicU32,
    frame: u32,
    windows: Vec<[i32; 3]>,
}

impl ListPass {
    /// `dims`: the entries' windows (cells).
    pub fn new(device: &wgpu::Device, blocks: &Blocks, dims: &[[i32; 3]], g0: &wgpu::BindGroupLayout, source: impl Fn(&'static str) -> String + Clone + Send + Sync + 'static) -> Self {
        let l = layout(device, "light lists", &[storage_entry(0, false)]);
        let lw = layout(device, "light walk", &[storage_entry(0, false), storage_entry(1, false)]);
        let nodes: u32 = dims.iter().map(|d| crate::blocks::block_dims(*d).map(|b| (b + 3) / 4).iter().product::<i32>() as u32).sum();
        let at = blocks.used(nodes);
        let used = storage_zeroed(device, "light lists used", 4 * at[3] as u64);
        let sizes = storage_init_usage(device, "light walk sizes", &SIZES, wgpu::BufferUsages::INDIRECT);
        let walk_bg = bind_group(device, "light walk", &lw, &[used.as_entire_binding(), sizes.as_entire_binding()]);
        let bg = bind_group(device, "light lists", &l, &[used.as_entire_binding()]);
        let pipes = [("light walk", "lists", "light lists", "light_lists.wgsl"), ("light sight walk", "sight", "light sight", "light_sight.wgsl")].map(|(walk, entry, label, file)| {
            let (w, s) = (source.clone(), source.clone());
            [compute_pipeline_entry(device, walk, move || w("light_walk.wgsl"), entry, &[g0, &lw]), compute_pipeline(device, label, move || s(file), &[g0, &l])]
        });
        Self { pipes, walk_bg, bg, used, sizes, nodes, at, done: Default::default(), frame: 0, windows: vec![[i32::MIN; 3]; dims.len()] }
    }

    pub fn ready(&self) -> bool {
        self.pipes.iter().flatten().all(|p| p.get().is_some())
    }

    /// This frame's: its number for the marks (0: it has none), where each entry's window starts (cells), and the numbers of the lamps
    /// that changed, with the lamps. After a frame that the passes missed, or that left no marks, every block is due, and finds the lamps that reach it anew.
    pub fn changed(&mut self, uploads: &mut Uploads, frame: u32, windows: impl Iterator<Item = [i32; 3]>, ids: impl Iterator<Item = u32>, lamps: &Lamps) {
        let every = frame == 0 || *self.done.get_mut() == 0 || *self.done.get_mut() + 1 != frame;
        self.frame = frame;
        let mut w = vec![lamps.was.len() as u32, every as u32, self.at[0], self.at[1], self.at[2], 0, 0];
        for (e, (o, was)) in windows.zip(&mut self.windows).enumerate() {
            if o != *was {
                *was = o;
                w[5 + e / 32] |= 1 << (e % 32);
            }
        }
        for (i, b) in ids.zip(&lamps.was) {
            w.push(i);
            w.extend(b.map(f32::to_bits));
        }
        uploads.write_buffer(&self.used, 0, bytemuck::cast_slice(&w));
        uploads.write_buffer(&self.sizes, 0, bytemuck::cast_slice(&SIZES));
    }

    /// Before every pass that looks a light up.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup) {
        // (the nodes, and the world)
        self.run(enc, timer, g0, 0, "light lists", 1 + self.nodes);
    }

    /// Takes the lights that none of a block's probes sees out of its record, after the probes' shadow factors.
    pub fn drop_dark(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup) {
        self.run(enc, timer, g0, 1, "light sight", self.nodes);
        self.done.store(self.frame, std::sync::atomic::Ordering::Relaxed);
    }

    fn run(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup, i: usize, label: &'static str, threads: u32) {
        let [Some(walk), Some(pipe)] = self.pipes[i].each_ref().map(|p| p.get()) else { return };
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(label) });
        pass.set_bind_group(0, g0, &[]);
        pass.set_bind_group(1, &self.walk_bg, &[]);
        pass.set_pipeline(&walk);
        dispatch_1d(&mut pass, threads);
        pass.set_bind_group(1, &self.bg, &[]);
        pass.set_pipeline(&pipe);
        pass.dispatch_workgroups_indirect(&self.sizes, 12 * i as u64);
    }
}

/// The two passes' dispatches before the walks have counted their nodes
const SIZES: [u32; 6] = [0, 1, 1, 0, 1, 1];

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

    /// Every block has its own record.
    #[test]
    fn blocks_have_their_records() {
        let dims = [[16, 8, 16], [9, 5, 9], [5, 3, 5]];
        let b = Blocks::new(&dims, 40, 1000);
        // (a window of 16 cells touches 5 blocks wherever it starts, one of 5 two)
        assert_eq!((b.first[0] - b.at, b.first[1] - b.first[0], b.first[2] - b.first[1]), (30, 75 * 30, 3 * 2 * 3 * 30));
        assert_eq!(b.count, 1 + 75 + 18 + 8);
        assert_eq!(b.words(), b.count * (30 + 2 * 2));
    }
}
