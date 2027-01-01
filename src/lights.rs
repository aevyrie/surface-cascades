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
pub const SEEN_STUB: &str = "fn rest_seen(id: u32) {}\nfn rest_unseen(id: u32) -> bool { return false; }\n";

/// light_map.wgsl BLOCK, and its REC_WORDS with that many light slots
const BLOCK: i32 = 4;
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

/// The blocks that a window of these sizes (cells) touches along each axis, wherever it starts.
fn block_dims(d: [i32; 3]) -> [i32; 3] {
    d.map(|d| (d + 2 * BLOCK - 2) / BLOCK)
}

/// For light_map.wgsl `block_org` and `block_first`: how far a window of `dims` cells starting at cell `o` of the world lies into its
/// first block, and where among its records that block's is, as they are packed.
pub fn window(o: [i32; 3], dims: [i32; 3]) -> [i32; 2] {
    let b = block_dims(dims);
    let org = o.map(|o| o.rem_euclid(BLOCK));
    let at = [0, 1, 2].map(|i| o[i].div_euclid(BLOCK).rem_euclid(b[i]));
    [org[0] | org[1] << 2 | org[2] << 4, at[0] | at[1] << 10 | at[2] << 20]
}

impl Blocks {
    /// For entries with windows of these sizes (cells) and this many lamps, from word `at` on.
    pub fn new(dims: &[[i32; 3]], lamps: usize, at: u32) -> Self {
        let rec = rec_words(crate::scenes::slots(lamps));
        let (mut count, mut first) = (1, vec![]);
        for d in dims {
            first.push(at + rec * count);
            count += block_dims(*d).iter().product::<i32>() as u32;
        }
        Self { at, first, count, rec, mask: (lamps as u32).div_ceil(32), lamps: lamps as u32 }
    }

    /// The words of it all.
    pub fn words(&self) -> u32 {
        self.count * (self.rec + 2 * self.mask)
    }

    /// Those of light_lists.wgsl `used`.
    fn used(&self) -> u32 {
        1 + self.lamps + self.count * (2 + 2 * self.mask)
    }
}

/// Keeps what lamps reach each block of the world (light_lists.wgsl), and which of them its probes see (light_sight.wgsl).
pub struct ListPass {
    pipe: Pipe<wgpu::ComputePipeline>,
    sight: [Pipe<wgpu::ComputePipeline>; 2],
    bg: wgpu::BindGroup,
    pub used: wgpu::Buffer,
    blocks: u32,
}

impl ListPass {
    pub fn new(device: &wgpu::Device, blocks: &Blocks, g0: &wgpu::BindGroupLayout, source: impl Fn(&'static str) -> String + Clone + Send + Sync + 'static) -> Self {
        let l = layout(device, "light lists", &[storage_entry(0, false)]);
        let used = storage_zeroed(device, "light lists used", 4 * blocks.used() as u64);
        let bg = bind_group(device, "light lists", &l, &[used.as_entire_binding()]);
        let sight = [("light sight", "look"), ("light drop", "drop")].map(|(label, entry)| {
            let s = source.clone();
            compute_pipeline_entry(device, label, move || s("light_sight.wgsl"), entry, &[g0, &l])
        });
        Self { pipe: compute_pipeline(device, "light lists", move || source("light_lists.wgsl"), &[g0, &l]), sight, bg, used, blocks: blocks.count }
    }

    pub fn ready(&self) -> bool {
        self.pipe.get().is_some() && self.sight.iter().all(|p| p.get().is_some())
    }

    /// The lamps that changed this frame. (A frame that no pass follows, as the pipelines compile, loses nothing: the first pass starts
    /// every block anew.)
    pub fn changed(&self, uploads: &mut Uploads, ids: impl Iterator<Item = u32>) {
        let mut w = vec![0];
        w.extend(ids);
        w[0] = w.len() as u32 - 1;
        uploads.write_buffer(&self.used, 0, bytemuck::cast_slice(&w));
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup) {
        let Some(pipe) = self.pipe.get() else { return };
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light lists"), timestamp_writes: timer.writes("light lists") });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, g0, &[]);
        pass.set_bind_group(1, &self.bg, &[]);
        dispatch_1d(&mut pass, self.blocks);
    }

    /// Takes the lights that none of a block's probes sees out of its record, after the shadow factors of these `probes`.
    pub fn drop_dark(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup, probes: u32) {
        let [Some(look), Some(drop)] = self.sight.each_ref().map(|p| p.get()) else { return };
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light sight"), timestamp_writes: timer.writes("light sight") });
        pass.set_bind_group(0, g0, &[]);
        pass.set_bind_group(1, &self.bg, &[]);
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

    /// Every block has its own record, and keeps it as the window moves.
    #[test]
    fn blocks_keep_their_records() {
        let dims = [[16, 8, 16], [9, 5, 9], [5, 3, 5]];
        let b = Blocks::new(&dims, 40, 1000);
        // (a window of 16 cells touches 5 blocks wherever it starts, one of 5 two)
        assert_eq!((b.first[0] - b.at, b.first[1] - b.first[0], b.first[2] - b.first[1]), (30, 75 * 30, 3 * 2 * 3 * 30));
        assert_eq!(b.count, 1 + 75 + 18 + 8);
        assert_eq!(b.words(), b.count * (30 + 2 * 2));
        let rec = |o: i32, cell: i32| {
            let [org, at] = window([o; 3], [16; 3]).map(|v| v & 3 | v & 1020);
            ((cell - o + (org & 3)) / BLOCK + (at & 1023)) % 5
        };
        for o in -40..40 {
            for cell in o + 1..o + 16 {
                assert_eq!(rec(o, cell), rec(o + 1, cell), "window at {o}, cell {cell}");
                assert_eq!(rec(o, cell), cell.div_euclid(BLOCK).rem_euclid(5));
            }
        }
    }
}
