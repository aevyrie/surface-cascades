//! Fills the clipmap's static bricks on the GPU (shaders/clip_fill.wgsl). The CPU moves the levels' windows with the
//! camera (clipmap.rs) and hands over the boxes of bricks that entered; the GPU measures the static instances' distance
//! there (a tree over their boxes, uploaded once), gives the brick pool's slots to the bricks near a surface by rank,
//! and composites those that got one. It happens in the frame the windows move, before any pass that reads the field, so
//! what enters is there at once. It goes in runs of one level's bricks, the coarsest level first, at most RUN bricks each, and
//! where there are several each is a submission of its own: a slow GPU's driver takes back a GPU that one piece of work
//! holds too long. At the start the runs are spread over frames, as many a frame as the GPU gets through (`Pace`).
//! After that a move that brings in more than such a share (a camera jump) is spread the same way: what entered is marked as
//! not known, the next coarser level answers there, and the probes stay where they are until all is filled (`filling`). The
//! coarsest level, which nothing stands in for, is filled at once. Where the slots don't
//! hold every brick, the coarsest level's and the nearest have them, and the coarser levels answer for the others.

use crate::clipmap::{pool_format, CAP, DENSE, MAXL, NB};
use crate::fields::{Bvh, FieldLib};
use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::shaders::src;
use bevy::math::{IVec3, Vec3};
use bytemuck::{Pod, Zeroable};
use bevy::platform::time::Instant;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

/// page words looked through together for bricks that wait (clip_fill.wgsl PAGE), and the words before the groups'
const PAGE: u32 = 256;
const HEAD: u32 = 16 + 2 * 256;
const MAX_GROUPS: u32 = 65535;
/// bricks a run fills at most: a layer of a window one group thick, more than a moving window takes in along an axis
const RUN: i32 = 4 * NB * NB;
/// bricks that one submission composites: of a run with more, each part is a submission of its own
const PART: u32 = 256;
/// most runs of a level: its window's, in up to three boxes
const LEVEL_RUNS: usize = 3 * (NB / 4) as usize;
/// ms of work the GPU gets at once at the start (web/pipelines.js LAG)
const AHEAD: f32 = 60.0;
/// the page table's format: one a shader may write
const PAGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// bytes of a row of the dense samples' buffer: what a copy to a texture needs, a multiple of 256
const ROW: u64 = 2 * DENSE as u64;
const _: () = assert!(ROW % 256 == 0);

/// clip_fill.wgsl `FillU`
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FillU {
    lv: [[f32; 4]; MAXL],
    o: [[i32; 4]; MAXL],
    eye: [f32; 4],
    n: [u32; 4],
    at: [u32; 4],
    at2: [u32; 4],
}

/// Bricks that entered a level's window: the lowest one (counted from the window's corner), and how many along each axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entered {
    pub li: usize,
    pub lo: IVec3,
    pub n: IVec3,
}

/// Where the static instances are: clip_fill.wgsl `tree` and its items' first element. `light`: per instance of the
/// library, whether one of its materials may be a direct light.
pub fn tree(lib: &FieldLib, light: &[bool]) -> (Vec<[f32; 4]>, u32) {
    let inst: Vec<usize> = (0..lib.instances.len()).filter(|&i| !lib.instances[i].dynamic).collect();
    let bvh = Bvh::new(inst.iter().map(|&i| (lib.instances[i].box_min, lib.instances[i].box_max)).collect());
    let (nodes, items) = bvh.flat();
    let edge = |i: usize| 2.0 * lib.fields[lib.instances[i].field].h;
    let word = |v: u32| f32::from_bits(v);
    // (a node's are its subtree's: the nodes up to the one past it)
    let own: Vec<(f32, bool)> = nodes
        .iter()
        .map(|n| items[n.3..n.3 + n.4].iter().map(|&k| inst[k]).fold((0.0, false), |a, i| (edge(i).max(a.0), a.1 | light[i])))
        .collect();
    let mut out = Vec::with_capacity(3 * nodes.len() + 2 * items.len());
    for (i, n) in nodes.iter().enumerate() {
        let (e, l) = own[i..n.2].iter().fold((0.0, false), |a: (f32, bool), b| (a.0.max(b.0), a.1 | b.1));
        out.push(n.0.extend(word(n.2 as u32)).to_array());
        out.push(n.1.extend(word((n.3 * 8 + n.4) as u32 * (n.4 > 0) as u32)).to_array());
        out.push([e, l as u32 as f32, 0.0, 0.0]);
    }
    if nodes.is_empty() {
        out = vec![[0.0; 4]; 3];
    }
    let at = out.len() as u32;
    for &k in items {
        let i = inst[k];
        out.push(lib.instances[i].box_min.extend(word(i as u32)).to_array());
        out.push(lib.instances[i].box_max.extend(edge(i)).to_array());
    }
    (out, at)
}

/// How many runs go to the GPU at once: the next go once it is done with those before. At the start, when it has little
/// else to do, it learns what the GPU gets through in AHEAD: twice as many as the last time while they take it less, fewer
/// where they take longer.
pub struct Pace {
    runs: usize,
    /// whether some were sent, and how many where it learns from them
    sent: Option<Option<usize>>,
    /// ms the GPU took for them, as f32 bits; NONE: it isn't done
    took: Arc<AtomicU32>,
    /// when the GPU was done with what went before them (`after`)
    from: Arc<std::sync::Mutex<Option<Instant>>>,
}
const NONE: u32 = u32::MAX;

impl Pace {
    pub fn new() -> Self {
        Self { runs: 1, sent: None, took: Arc::new(AtomicU32::new(NONE)), from: Default::default() }
    }

    /// The runs that may go now.
    pub fn next(&mut self) -> usize {
        if self.sent.is_some() {
            let took = self.took.load(Ordering::Acquire);
            if took == NONE {
                return 0;
            }
            if let Some(n) = self.sent.take().flatten() {
                let more = AHEAD / f32::from_bits(took).max(1e-3);
                let fit = (n as f32 * more.min(2.0)) as usize;
                self.runs = if more < 1.0 { fit.max(1) } else { self.runs.max(fit) };
            }
        }
        self.runs
    }

    /// The next are of another kind, whose time may be several times as long.
    pub fn other(&mut self) -> usize {
        self.runs = (self.runs / 8).max(1);
        self.runs
    }

    /// What was submitted so far is not theirs: their time counts from its end.
    pub fn after(&self, queue: &wgpu::Queue) {
        *self.from.lock().unwrap() = None;
        let from = self.from.clone();
        queue.on_submitted_work_done(move || *from.lock().unwrap() = Some(Instant::now()));
    }

    /// They were submitted. `learn`: how many, at the start.
    pub fn sent(&mut self, queue: &wgpu::Queue, learn: Option<usize>) {
        let (t, took, from) = (Instant::now(), self.took.clone(), self.from.clone());
        took.store(NONE, Ordering::Release);
        self.sent = Some(learn);
        queue.on_submitted_work_done(move || took.store((from.lock().unwrap().unwrap_or(t).elapsed().as_secs_f32() * 1e3).to_bits(), Ordering::Release));
    }
}

/// A box of bricks in boxes of at most RUN, cut across its longest axis between groups.
fn parts(b: Entered, out: &mut Vec<Entered>) {
    if b.n.element_product() <= RUN {
        out.push(b);
        return;
    }
    let k = b.n.max_position();
    let half = (b.n[k] / 2 + 3) / 4 * 4;
    let (mut lo, mut hi) = (b, b);
    lo.n[k] = half;
    hi.lo[k] += half;
    hi.n[k] -= half;
    parts(lo, out);
    parts(hi, out);
}

/// What the passes read and write beside their own buffers.
pub struct Targets<'a> {
    pub samp: &'a wgpu::Sampler,
    pub fields_u: &'a wgpu::Buffer,
    pub field_pool: &'a wgpu::TextureView,
    pub field_data: &'a wgpu::Buffer,
    pub pages: &'a wgpu::TextureView,
    pub pool: &'a wgpu::TextureView,
    /// with the setting `sharp`: the fields' triangles, and the slots' records
    pub corners: Option<(&'a wgpu::Buffer, &'a wgpu::TextureView)>,
}

const PASSES: [&str; 11] = ["mark", "enter", "pages", "page_args", "rank_slots", "rank_bricks", "cut_ranks", "evict", "give", "job_args", "composite"];

pub struct ClipFill {
    /// a `FillU` per run, `stride` bytes apart
    u: wgpu::Buffer,
    stride: u64,
    uni: FillU,
    st: wgpu::Buffer,
    args: wgpu::Buffer,
    /// the static instances' tree, and the boxes of bricks that entered behind it
    tree: wgpu::Buffer,
    /// the dense samples, as their texture has them (without its repeated layers)
    dense: wgpu::Buffer,
    g0: wgpu::BindGroup,
    g1: wgpu::BindGroup,
    g2: wgpu::BindGroup,
    /// in the order of PASSES
    pipes: Vec<Pipe<wgpu::ComputePipeline>>,
    slots: u32,
    /// the windows' parts still to fill, at the start and after a jump: the coarsest level's (the last) first
    todo: Vec<Entered>,
    /// what this frame marks as not known
    marked: Vec<Entered>,
    /// this frame's runs are a share of `todo`
    paced: bool,
    pace: Pace,
    /// what entered and was not handed over yet, in groups of 4³ bricks; whether `encode` ran since it was
    entered: Vec<Entered>,
    /// per run its workgroups over the bricks that entered, and whether it marks them
    runs_of: Vec<(u32, bool)>,
    ran: AtomicBool,
    /// whether this frame runs, and whether every window is filled
    runs: bool,
    settled: bool,
}

impl ClipFill {
    pub fn new(device: &wgpu::Device, levels: usize, slots: u32, (mut tree, items): (Vec<[f32; 4]>, u32), t: Targets) -> Self {
        let pages = levels as u32 * (NB * NB * NB) as u32;
        let groups = pages.div_ceil(PAGE);
        let (owner, free) = (HEAD + groups, HEAD + groups + slots);
        let list = free + slots;
        let mut uni = FillU::zeroed();
        uni.n = [levels as u32, slots, slots, 0];
        uni.at = [HEAD, owner, free, list];
        uni.at2 = [groups, 0, items, tree.len() as u32];
        let size = std::mem::size_of::<FillU>() as u64;
        let stride = size.next_multiple_of(device.limits().min_uniform_buffer_offset_alignment as u64);
        let u = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip fill"),
            size: stride * (1 + levels * LEVEL_RUNS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let st = storage_zeroed(device, "clip slots", (list + groups) as u64 * 4);
        // (and the boxes to mark: a move takes at most three in a level's window)
        tree.resize(tree.len() + 2 * (LEVEL_RUNS + 3) * levels, [0.0; 4]);
        let tree = storage_init(device, "static instances", &tree);
        // (no page has a slot, and none waits)
        let pg = storage_init(device, "clip page words", &vec![crate::clipmap::NO_SLOT; pages as usize]);
        let jobs = storage_zeroed(device, "clip jobs", slots as u64 * 32);
        let dense = storage_init_usage(device, "clip dense samples", &vec![0u32; levels * (DENSE * DENSE * DENSE) as usize / 2], wgpu::BufferUsages::COPY_SRC);
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip fill dispatch sizes"),
            size: 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let out = |binding, format, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension },
            count: None,
        };
        let l0 = layout(device, "clip fill g0", &[sampler_entry(7), uniform_entry(15), tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }), storage_entry(17, true)]);
        let mut own = uniform_entry(0);
        own.ty = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None };
        let mut e1 = vec![own, storage_entry(1, false), storage_entry(2, true), storage_entry(3, false)];
        if t.corners.is_some() {
            e1.extend([storage_entry(5, true), out(6, crate::clipmap::REC_FORMAT, wgpu::TextureViewDimension::D2)]);
        }
        let d3 = wgpu::TextureViewDimension::D3;
        e1.extend([storage_entry(7, false), storage_entry(8, false), out(9, PAGE_FORMAT, d3), out(10, pool_format(), d3)]);
        let l1 = layout(device, "clip fill g1", &e1);
        let l2 = layout(device, "clip fill sizes", &[storage_entry(0, false)]);
        let bind = |label: &str, l: &wgpu::BindGroupLayout, r: Vec<(u32, wgpu::BindingResource)>| {
            let entries: Vec<_> = r.into_iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: l, entries: &entries })
        };
        let view = wgpu::BindingResource::TextureView;
        let g0 = bind("clip fill g0", &l0, vec![(7, wgpu::BindingResource::Sampler(t.samp)), (15, t.fields_u.as_entire_binding()), (16, view(t.field_pool)), (17, t.field_data.as_entire_binding())]);
        let mut r1 = vec![(0, wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &u, offset: 0, size: std::num::NonZeroU64::new(size) })), (1, st.as_entire_binding()), (2, tree.as_entire_binding()), (3, pg.as_entire_binding())];
        if let Some((faces, recs)) = t.corners {
            r1.extend([(5, faces.as_entire_binding()), (6, view(recs))]);
        }
        r1.extend([(7, jobs.as_entire_binding()), (8, dense.as_entire_binding()), (9, view(t.pages)), (10, view(t.pool))]);
        let g1 = bind("clip fill g1", &l1, r1);
        let g2 = bind("clip fill sizes", &l2, vec![(0, args.as_entire_binding())]);
        let sharp = t.corners.is_some();
        let pipes = PASSES
            .iter()
            .map(|entry| {
                let code = move || format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_fill.wgsl"), src(if sharp { "clip_sharp.wgsl" } else { "clip_plain.wgsl" }));
                let mut l = vec![&l0, &l1];
                l.extend(entry.ends_with("_args").then_some(&l2));
                compute_pipeline_entry(device, &format!("clip fill {entry}"), code, entry, &l)
            })
            .collect();
        let mut todo = vec![];
        (0..levels).for_each(|li| parts(Entered { li, lo: IVec3::ZERO, n: IVec3::splat(NB) }, &mut todo));
        Self { u, stride, uni, st, args, tree, dense, g0, g1, g2, pipes, slots, todo, marked: vec![], paced: false, pace: Pace::new(), entered: vec![], runs_of: vec![], ran: AtomicBool::new(false), runs: false, settled: false }
    }

    /// Whether the windows may move: what entered before is filled, and the passes that fill are there.
    pub fn ready(&mut self) -> bool {
        if self.ran.swap(false, Ordering::Relaxed) {
            self.entered.clear();
            self.marked.clear();
            self.uni.eye[3] = 0.0;
            self.settled |= self.todo.is_empty();
        }
        self.runs = false;
        self.pipes.iter().all(|p| p.get().is_some()) && self.entered.is_empty() && self.todo.is_empty()
    }

    /// Whether the bricks around the start camera are all there.
    pub fn settled(&self) -> bool {
        self.settled
    }

    /// Whether bricks that entered stay unknown after this frame.
    pub fn filling(&self) -> bool {
        !self.todo.is_empty()
    }

    /// A frame's step before its passes: `new` bricks entered the windows, which lie at `lv` (voxel, origin).
    pub fn follow(&mut self, queue: &wgpu::Queue, lv: &[(f32, IVec3)], new: Vec<Entered>, eye: Vec3, cap: u32) {
        if !self.pipes.iter().all(|p| p.get().is_some()) {
            return;
        }
        if self.entered.is_empty() {
            self.entered = new;
            let mut all = vec![];
            self.entered.iter().for_each(|&b| parts(b, &mut all));
            if all.iter().map(|b| b.n.element_product()).sum::<i32>() > self.pace.runs as i32 * RUN {
                let top = lv.len() - 1;
                (self.entered, self.marked) = self.entered.iter().partition(|b| b.li == top);
                all.retain(|b| b.li < top);
                all.sort_by_key(|b| b.li);
                self.todo = all;
            }
            self.paced = !self.todo.is_empty();
            if self.paced {
                let at = self.todo.len() - self.pace.next().min(self.todo.len());
                self.entered.extend(self.todo.split_off(at));
            }
        }
        let cap = cap.min(self.slots);
        // (a brick that waits gets a slot when a window moves, and with it the order changes)
        let recap = cap != self.uni.n[2] || self.uni.eye[3] > 0.0;
        self.runs = !self.entered.is_empty() || !self.marked.is_empty() || recap;
        if !self.runs {
            return;
        }
        // (the coarsest first; a run's boxes lie together, and count their workgroups from its first)
        self.entered.sort_by_key(|b| std::cmp::Reverse(b.li));
        let mut boxes = vec![];
        self.entered.iter().for_each(|&b| parts(b, &mut boxes));
        for (l, &(h, o)) in lv.iter().enumerate() {
            self.uni.lv[l] = [h, CAP * h, 0.0, 0.0];
            self.uni.o[l] = o.extend(0).to_array();
        }
        self.uni.eye = eye.extend(recap as u32 as f32).to_array();
        self.uni.n[2] = cap;
        let base = self.uni.at2[3];
        let (mut rows, mut data) = (Vec::<[i32; 4]>::new(), vec![]);
        self.runs_of.clear();
        let mut runs = vec![];
        if !self.marked.is_empty() {
            runs.push((&self.marked[..], true));
        }
        let mut left = &boxes[..];
        loop {
            // (as many boxes of a level as a run holds)
            let mut bricks = 0;
            let n = left.iter().take_while(|b| b.li == left[0].li && { bricks += b.n.element_product(); bricks <= RUN }).count();
            let (run, rest) = left.split_at(n);
            runs.push((run, false));
            left = rest;
            if left.is_empty() {
                break;
            }
        }
        for (run, mark) in runs {
            let mut uni = self.uni;
            uni.n[3] = run.len() as u32;
            uni.at2[3] = base + rows.len() as u32;
            let mut at = 0;
            for b in run {
                rows.extend([b.lo.extend(b.li as i32).to_array(), b.n.extend(at).to_array()]);
                at += ((b.n + 3) / 4).element_product();
            }
            data.resize(self.runs_of.len() * self.stride as usize, 0u8);
            data.extend_from_slice(bytemuck::bytes_of(&uni));
            self.runs_of.push((at as u32, mark));
        }
        queue.write_buffer(&self.u, 0, &data);
        if !rows.is_empty() {
            queue.write_buffer(&self.tree, 16 * base as u64, bytemuck::cast_slice(&rows));
        }
    }

    /// Before every pass that reads the field. `tex`: the dense samples' texture.
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, tex: &wgpu::Texture) {
        let Some(pipes) = self.pipes.iter().map(|p| p.get()).collect::<Option<Vec<_>>>().filter(|_| self.runs) else { return };
        for (k, &(groups, mark)) in self.runs_of.iter().enumerate() {
            // (the bricks it takes in, 64 a group, in parts; the last one takes what is left, those that waited before too)
            let parts = if mark { 1 } else { (64 * groups).div_ceil(PART).max(1) };
            enc.clear_buffer(&self.st, 0, Some(HEAD as u64 * 4));
            serial_barrier(enc);
            let enter = groups > 0;
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sdf bricks"), timestamp_writes: timer.writes("sdf bricks") });
                pass.set_bind_group(0, &self.g0, &[]);
                pass.set_bind_group(1, &self.g1, &[(k as u64 * self.stride) as u32]);
                let over = |n: u32| (n.min(MAX_GROUPS), n.div_ceil(MAX_GROUPS));
                for (pipe, name) in pipes.iter().zip(PASSES) {
                    if mark != (name == "mark") || name == "enter" && !enter {
                        continue;
                    }
                    pass.set_pipeline(pipe);
                    match name {
                        "mark" | "enter" => {
                            let (x, y) = over(groups);
                            pass.dispatch_workgroups(x, y, 1);
                        }
                        "pages" => pass.dispatch_workgroups(self.uni.at2[0].div_ceil(64), 1, 1),
                        "page_args" | "job_args" => {
                            pass.set_bind_group(2, &self.g2, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                            pass.set_bind_group(2, None, &[]);
                        }
                        "rank_slots" | "evict" => pass.dispatch_workgroups_indirect(&self.args, 32),
                        "rank_bricks" | "give" => pass.dispatch_workgroups_indirect(&self.args, 0),
                        "cut_ranks" => pass.dispatch_workgroups(1, 1, 1),
                        _ if parts > 1 => {}
                        _ => pass.dispatch_workgroups_indirect(&self.args, 16),
                    }
                }
            }
            for i in 0..if parts > 1 { parts } else { 0 } {
                submit_so_far(device, queue, enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sdf bricks"), timestamp_writes: timer.writes("sdf bricks") });
                pass.set_bind_group(0, &self.g0, &[]);
                pass.set_bind_group(1, &self.g1, &[(k as u64 * self.stride) as u32]);
                pass.set_pipeline(&pipes[PASSES.len() - 1]);
                if i + 1 < parts {
                    pass.dispatch_workgroups(PART, 1, 1);
                } else {
                    pass.dispatch_workgroups_indirect(&self.args, 16);
                }
            }
            if self.runs_of.len() > 1 || self.paced {
                submit_so_far(device, queue, enc);
            }
        }
        if self.paced {
            self.pace.sent(queue, (!self.settled).then_some(self.runs_of.len()));
        }
        for b in self.marked.iter().chain(&self.entered) {
            self.copy_dense(enc, tex, b);
        }
        self.ran.store(true, Ordering::Relaxed);
    }

    /// The dense samples of a box of bricks into their texture, whose level's first layer lies again after its last.
    fn copy_dense(&self, enc: &mut wgpu::CommandEncoder, tex: &wgpu::Texture, b: &Entered) {
        let o = IVec3::from_slice(&self.uni.o[b.li][..3]);
        for (lo, n) in dense_boxes(o + b.lo, b.n) {
            let mut copy = |z: u32, to: u32, depth: u32| {
                let at = (((b.li as u64 * DENSE as u64 + z as u64) * DENSE as u64 + lo.y as u64) * ROW) + 2 * lo.x as u64;
                enc.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo { buffer: &self.dense, layout: wgpu::TexelCopyBufferLayout { offset: at, bytes_per_row: Some(ROW as u32), rows_per_image: Some(DENSE as u32) } },
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: lo.x, y: lo.y, z: b.li as u32 * (DENSE as u32 + 1) + to },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: n.x, height: n.y, depth_or_array_layers: depth },
                );
            };
            // (whole layers go together; parts of one layer by layer: wgpu's D3D12 takes a copy's layers to lie the copy's own
            // height apart, whatever rows_per_image says)
            if n.y == DENSE as u32 {
                copy(lo.z, lo.z, n.z);
            } else {
                (lo.z..lo.z + n.z).for_each(|z| copy(z, z, 1));
            }
            if lo.z == 0 {
                copy(0, DENSE as u32, 1);
            }
        }
    }

    /// The bricks that this frame's passes fill.
    pub fn entered(&self) -> &[Entered] {
        &self.entered
    }
}

/// The dense samples (two per axis) of the bricks from `b`, `n` of them, as boxes of texels (lowest, size) of their
/// toroidal store.
fn dense_boxes(b: IVec3, n: IVec3) -> Vec<(bevy::math::UVec3, bevy::math::UVec3)> {
    let parts = [0, 1, 2].map(|a| {
        let (lo, n) = ((2 * b[a]).rem_euclid(DENSE), 2 * n[a]);
        let first = n.min(DENSE - lo);
        [(lo, first), (0, n - first)].into_iter().filter(|p| p.1 > 0).collect::<Vec<_>>()
    });
    let mut out = vec![];
    for &z in &parts[2] {
        for &y in &parts[1] {
            for &x in &parts[0] {
                out.push((IVec3::new(x.0, y.0, z.0).as_uvec3(), IVec3::new(x.1, y.1, z.1).as_uvec3()));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts of a box hold each of its bricks once, none more than a run's, and a window's moves fit LEVEL_RUNS.
    #[test]
    fn parts_fill_the_box() {
        for n in [IVec3::splat(NB), IVec3::new(3, NB, NB), IVec3::new(63, 61, NB), IVec3::new(NB, NB, 1), IVec3::ONE] {
            let mut p = vec![];
            parts(Entered { li: 0, lo: IVec3::new(1, 2, 3), n }, &mut p);
            assert_eq!(p.iter().map(|b| b.n.element_product()).sum::<i32>(), n.element_product());
            assert!(p.iter().all(|b| b.n.min_element() > 0 && b.n.element_product() <= RUN && b.lo.cmpge(IVec3::new(1, 2, 3)).all() && (b.lo + b.n).cmple(n + IVec3::new(1, 2, 3)).all()));
            for (i, a) in p.iter().enumerate() {
                assert!(p[..i].iter().all(|b| (a.lo + a.n).cmple(b.lo).any() || (b.lo + b.n).cmple(a.lo).any()), "{n}: overlap");
            }
            assert!(3 * p.len() <= LEVEL_RUNS, "{n}: {} parts", p.len());
        }
    }

    /// The boxes of the store hold each of a box of bricks' samples once.
    #[test]
    fn dense_boxes_wrap() {
        for (b, n) in [(IVec3::new(-3, 60, 64), IVec3::new(7, 9, 1)), (IVec3::splat(5), IVec3::splat(NB)), (IVec3::ZERO, IVec3::ONE)] {
            let mut got = std::collections::HashSet::new();
            for (lo, n) in dense_boxes(b, n) {
                assert!((lo + n).cmple(bevy::math::UVec3::splat(DENSE as u32)).all());
                for z in 0..n.z {
                    for y in 0..n.y {
                        for x in 0..n.x {
                            assert!(got.insert((lo.x + x, lo.y + y, lo.z + z)), "twice");
                        }
                    }
                }
            }
            let at = |k: IVec3| (2 * b + k).rem_euclid(IVec3::splat(DENSE)).as_uvec3();
            let want: std::collections::HashSet<_> = (0..8 * n.element_product()).map(|i| at(IVec3::new(i % (2 * n.x), i / (2 * n.x) % (2 * n.y), i / (4 * n.x * n.y)))).map(|v| (v.x, v.y, v.z)).collect();
            assert_eq!(got, want);
        }
    }
}
