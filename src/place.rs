//! Places probes on the GPU (shaders/place.wgsl). The CPU moves the ring windows with the camera (rings.rs) and hands over
//! the boxes of cells that entered; the GPU finds the cells near a surface, gives a level's slots to its cells by rank,
//! snaps their probes, links them to their parents and resets their light. All of it happens in the frame the windows move,
//! before any pass that reads a probe, so the cell index, the probes and the links always agree.
//!
//! Where a level has fewer slots than cells near a surface, the rank decides which have one: the last stack's first (what
//! every place falls back on), then those in view, the larger they look the earlier, then the others, the nearer to the view
//! the earlier. A cell without a slot waits, and the lookups read the coarser levels there.

use crate::clip_fill::Pace;
use crate::gpu_util::{layout, src, storage_entry, storage_init, storage_zeroed, uniform_entry, uniform_init, Pipe, Uploads};
use crate::perf::GpuTimer;
use crate::rings::{Entered, RingSet, View, MAX_STACKS};
use crate::scenes::Bounds;
use bevy::math::{IVec3, Vec3};
use bytemuck::{Pod, Zeroable};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;

/// words of the index that are looked through together for cells that wait (place.wgsl PAGE), ranks (BINS), a level's words (LV)
const PAGE: u32 = 256;
const BINS: u32 = 256;
const LV: u32 = 11;
/// cells that `give` takes on at once: each may read the field hundreds of times, so they go to the GPU in submissions of so many
const PART: usize = 4096;
/// place.wgsl LEFT
const LEFT: u8 = 2;
/// most levels of a stack (place.wgsl PlaceU)
const MAX_LEVELS: usize = 16;
/// spacings s0·2^i that the start light may be stored for
pub const SPACINGS: usize = 32;
const _: () = assert!(MAX_STACKS + MAX_LEVELS <= SPACINGS);
/// workgroups along a dispatch axis
const MAX_GROUPS: u32 = 65535;

/// place.wgsl `PlaceU`
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlaceU {
    at: [u32; 4],
    at2: [u32; 4],
    n: [u32; 4],
    f: [f32; 4],
    work: [u32; 4],
    cap: [[u32; 4]; MAX_LEVELS],
    spans: [[u32; 4]; SPACINGS],
}

/// Where the schedule keeps what it knows of a slot, in its buffer: the word it finds set when a slot's links changed (the
/// first slot's), and a slot's own words, which start at zero with a new probe (the first slot's first, how many).
#[derive(Clone, Copy)]
pub struct SlotWords {
    pub links: u32,
    pub first: u32,
    pub words: u32,
}

/// The buffers the placement writes, which the solver's passes read.
pub struct Buffers<'a> {
    pub pn: &'a wgpu::Buffer,
    pub par: &'a wgpu::Buffer,
    pub work: &'a wgpu::Buffer,
    pub irr: &'a wgpu::Buffer,
    pub rad: &'a wgpu::Buffer,
}

pub struct Place {
    u: wgpu::Buffer,
    uni: PlaceU,
    st: wgpu::Buffer,
    /// the part of it that every run starts from zero
    counts: u64,
    args: wgpu::Buffer,
    boxes: wgpu::Buffer,
    /// group 0 (the prelude's bindings that the field's reads need, and the index) and 1
    g0: wgpu::BindGroup,
    g1: wgpu::BindGroup,
    /// group 2: the dispatches' sizes; the links; what a reset writes
    g2: [wgpu::BindGroup; 3],
    pipes: Pipes,
    /// cells that entered and were not handed over yet, and whether `encode` ran since they were
    entered: Vec<Entered>,
    ran: AtomicBool,
    groups: u32,
    /// how many parts the GPU gets through (clip_fill.rs `Pace`), this frame's, and whether their time is taken; the cells
    /// that may still wait at most
    pace: Pace,
    parts: usize,
    timed: bool,
    left: usize,
    /// whether this frame runs (the GPU decides how much there is to do: place.wgsl); the view of the last run, whose eye
    /// the windows follow
    active: bool,
    view: Option<View>,
    /// what the last run left to the next (place.wgsl MET, LEFT): read back when it comes, without a wait.
    /// The runs so far, and of them the last whose windows or view had moved and the one being read back
    back: wgpu::Buffer,
    back_at: Arc<AtomicU8>,
    runs: u64,
    moved_run: u64,
    back_run: u64,
    /// the runs after the last move have settled: none follows until the next
    rest: bool,
    /// the first placement is done
    placed: bool,
}

/// `back_at`: free, copied to (the frame is on its way), being mapped, there to read
const B_FREE: u8 = 0;
const B_COPIED: u8 = 1;
const B_MAPPING: u8 = 2;
const B_THERE: u8 = 3;

struct Pipes {
    enter: Pipe<wgpu::ComputePipeline>,
    pages: Pipe<wgpu::ComputePipeline>,
    page_args: Pipe<wgpu::ComputePipeline>,
    rank_slots: Pipe<wgpu::ComputePipeline>,
    rank_cells: Pipe<wgpu::ComputePipeline>,
    cut: Pipe<wgpu::ComputePipeline>,
    evict: Pipe<wgpu::ComputePipeline>,
    part: Pipe<wgpu::ComputePipeline>,
    give: Pipe<wgpu::ComputePipeline>,
    fresh_args: Pipe<wgpu::ComputePipeline>,
    links: Pipe<wgpu::ComputePipeline>,
    reset: Pipe<wgpu::ComputePipeline>,
}

impl Pipes {
    fn all(&self) -> [&Pipe<wgpu::ComputePipeline>; 12] {
        [&self.enter, &self.pages, &self.page_args, &self.rank_slots, &self.rank_cells, &self.cut, &self.evict, &self.part, &self.give, &self.fresh_args, &self.links, &self.reset]
    }
}

/// Boxes of cells in workgroups of 4³ of them, as place.wgsl reads them; the workgroups in all.
fn tiles(boxes: &[Entered]) -> (Vec<[i32; 4]>, u32) {
    let mut at = 0;
    let rows = boxes.iter().flat_map(|b| {
        let first = at;
        at += ((b.n + 3) / 4).element_product();
        [b.lo.extend(b.e as i32).to_array(), b.n.extend(first).to_array()]
    });
    let rows = rows.collect();
    (rows, at as u32)
}

impl Place {
    /// `g0`: group 0's layout entries and bindings (`GROUP0`). `light`: the start light's rows and their spans (light.rs `rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        prelude: &crate::solver::Prelude,
        g0: (&wgpu::BindGroupLayout, wgpu::BindGroup),
        rings: &RingSet,
        cfg: &crate::scenes::ProbeConfig,
        b: Buffers,
        words: SlotWords,
        light: (Vec<[u32; 4]>, [[u32; 4]; SPACINGS]),
    ) -> Self {
        let cells = rings.entries.iter().map(|e| e.cells()).sum::<usize>() as u32;
        let (levels, slots) = (rings.slots.len() as u32, rings.slots.iter().sum::<usize>() as u32);
        assert!(levels as usize <= MAX_LEVELS, "at most {MAX_LEVELS} levels");
        let pages = cells.div_ceil(PAGE);
        let hist = 2 + LV * levels;
        let wait = hist + 2 * BINS * levels;
        let owner = wait + pages;
        let free = owner + slots;
        let fresh = free + slots;
        let list = fresh + slots;
        // room for every window's first placement and for a move's boxes, then the volumes and the start light
        let n_boxes = 3 * rings.entries.len() as u32;
        let mut boxes = vec![[0i32; 4]; 2 * n_boxes as usize];
        let corner = |v: Vec3| v.extend(0.0).to_array().map(|x| x.to_bits() as i32);
        boxes.extend(cfg.volumes.iter().flat_map(|v: &Bounds| [corner(v.min), corner(v.min + v.size)]));
        let (rows, mut spans) = light;
        spans.iter_mut().for_each(|s| s[0] += boxes.len() as u32);
        boxes.extend(rows.iter().map(|r| r.map(|w| w as i32)));
        let mut uni = PlaceU::zeroed();
        uni.at = [hist, wait, owner, free];
        uni.at2 = [fresh, list, pages, 0];
        uni.n = [cells, 2 * n_boxes, cfg.volumes.len() as u32, slots];
        uni.f = [cfg.s0, cfg.offset, 0.0, 0.0];
        uni.work = [words.links, words.first, words.words, list + pages];
        rings.slots.iter().enumerate().for_each(|(l, &n)| uni.cap[l][0] = n as u32);
        uni.spans = spans;
        let u = uniform_init(device, "place", &uni);
        let st = storage_zeroed(device, "probe slots", (list + pages + 1) as u64 * 4);
        let boxes = storage_init(device, "entered cells", &boxes);
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("place dispatch sizes"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let l1 = layout(device, "place", &[uniform_entry(0), storage_entry(1, false), storage_entry(2, false), storage_entry(3, true)]);
        let l2 = [
            layout(device, "place sizes", &[storage_entry(0, false)]),
            layout(device, "place links", &[storage_entry(1, false), storage_entry(2, false)]),
            layout(device, "place reset", &[storage_entry(2, false), storage_entry(3, false), storage_entry(4, false)]),
        ];
        let bind = |label: &str, l: &wgpu::BindGroupLayout, r: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = r.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: l, entries: &entries })
        };
        let g1 = bind("place", &l1, &[(0, &u), (1, &st), (2, b.pn), (3, &boxes)]);
        let g2 = [
            bind("place sizes", &l2[0], &[(0, &args)]),
            bind("place links", &l2[1], &[(1, b.par), (2, b.work)]),
            bind("place reset", &l2[2], &[(2, b.work), (3, b.irr), (4, b.rad)]),
        ];
        let pipe = |entry: &str, third: Option<usize>| {
            let p = prelude.clone();
            let mut l = vec![g0.0, &l1];
            l.extend(third.map(|i| &l2[i]));
            crate::gpu_util::compute_pipeline_entry(device, &format!("place {entry}"), move || format!("{}\n{}", p.text(), src("place.wgsl")), entry, &l)
        };
        let pipes = Pipes {
            enter: pipe("enter", None),
            pages: pipe("pages", None),
            page_args: pipe("page_args", Some(0)),
            rank_slots: pipe("rank_slots", None),
            rank_cells: pipe("rank_cells", None),
            cut: pipe("cut_levels", None),
            evict: pipe("evict", None),
            part: pipe("part", Some(0)),
            give: pipe("give", None),
            fresh_args: pipe("fresh_args", Some(0)),
            links: pipe("link_slots", Some(1)),
            reset: pipe("reset_slots", Some(2)),
        };
        Self {
            u,
            uni,
            st,
            counts: wait as u64 * 4,
            args,
            boxes,
            g0: g0.1,
            g1,
            g2,
            pipes,
            entered: rings.all(),
            ran: AtomicBool::new(false),
            groups: 0,
            pace: Pace::new(),
            parts: 1,
            timed: false,
            left: 0,
            active: false,
            view: None,
            back: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cells left without a probe"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            back_at: Arc::new(AtomicU8::new(B_FREE)),
            runs: 0,
            moved_run: 0,
            back_run: 0,
            rest: false,
            placed: false,
        }
    }

    /// Group 0's layout: of the prelude's bindings those that reading the field takes, and the probes' words with the index.
    pub fn group0(device: &wgpu::Device, whole: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
        let some: Vec<_> = whole.iter().copied().filter(|e| Self::reads(e.binding)).collect();
        layout(device, "place group0", &some)
    }
    /// Whether group 0 has this binding.
    pub fn reads(binding: u32) -> bool {
        matches!(binding, 0 | 5..=9 | 12..=18)
    }

    /// Whether the passes that place are there.
    pub fn ready(&self) -> bool {
        self.pipes.all().iter().all(|p| p.get().is_some())
    }

    /// Whether the first placement is done.
    pub fn placed(&self) -> bool {
        self.placed
    }

    /// Where the camera was when the windows last followed it.
    pub fn eye(&self) -> Option<Vec3> {
        self.view.map(|v| v.eye)
    }

    /// A frame's step before its passes: moves the windows to the camera and hands over what entered.
    pub fn follow(&mut self, rings: &mut RingSet, view: View, uploads: &mut Uploads) {
        self.active = false;
        if !self.ready() {
            return;
        }
        self.look_back();
        let most = self.pace.next();
        if most == 0 && !self.placed {
            return;
        }
        if self.ran.swap(false, Ordering::Relaxed) {
            self.entered.clear();
            self.left = self.left.saturating_sub(self.parts * PART);
        }
        let first = self.view.is_none();
        if !first && !self.entered.is_empty() {
            // (the last frame was not encoded: its step is still to be taken, where the windows are)
            self.active = true;
            self.share(most);
            return;
        }
        let entered = rings.follow(view.eye);
        if !first {
            self.entered = entered;
        }
        // (the order changes with the cells that enter and with the way the camera looks)
        let slots = self.uni.n[3] as usize;
        self.left = (self.left + self.entered.iter().map(|b| b.n.element_product() as usize).sum::<usize>()).min(slots);
        self.share(most);
        let moved = !self.entered.is_empty() || self.view.map(|v| View { eye: view.eye, ..v }) != Some(view);
        if moved {
            self.rest = false;
            self.moved_run = self.runs + 1;
        }
        self.active = !self.rest;
        self.view = Some(view);
        if moved || self.uni.f[2] > 0.0 {
            self.uni.f[2] = moved as u32 as f32;
            let (rows, groups) = tiles(&self.entered);
            self.groups = groups;
            uploads.write_buffer(&self.boxes, 0, bytemuck::cast_slice(&rows));
            self.uni.at2[3] = self.entered.len() as u32;
            uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
        }
    }

    /// This frame's parts: those that may be needed, at most as many as the GPU gets through, and one while it is busy.
    fn share(&mut self, most: usize) {
        self.parts = self.left.div_ceil(PART).clamp(1, most.max(1));
        self.timed = most > 0 && (self.parts > 1 || !self.placed);
    }

    /// What the runs say of themselves: with nothing left to the next since the last move, they rest.
    fn look_back(&mut self) {
        match self.back_at.load(Ordering::Acquire) {
            B_COPIED => {
                self.back_at.store(B_MAPPING, Ordering::Release);
                let at = self.back_at.clone();
                self.back.slice(..).map_async(wgpu::MapMode::Read, move |r| at.store(if r.is_ok() { B_THERE } else { B_FREE }, Ordering::Release));
            }
            B_THERE => {
                let left = self.back.slice(..).get_mapped_range().map_or(LEFT, |v| v[0]);
                self.back.unmap();
                self.back_at.store(B_FREE, Ordering::Release);
                self.placed |= left & LEFT == 0;
                self.rest = left == 0 && self.back_run >= self.moved_run;
            }
            _ => {}
        }
    }

    /// Before every pass that reads a probe.
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        if !self.active {
            return;
        }
        enc.clear_buffer(&self.st, 0, Some(self.counts));
        crate::gpu_util::serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("place probes"), timestamp_writes: timer.writes("place probes") });
        pass.set_bind_group(0, &self.g0, &[]);
        pass.set_bind_group(1, &self.g1, &[]);
        let p = &self.pipes;
        let set = |pass: &mut wgpu::ComputePass, pipe: &Pipe<wgpu::ComputePipeline>, third: Option<usize>| {
            pass.set_pipeline(&pipe.get().expect("Place::follow saw it"));
            if let Some(i) = third {
                pass.set_bind_group(2, &self.g2[i], &[]);
            }
        };
        let (g0, g1) = (&self.g0, &self.g1);
        fn begin_pass<'a>(enc: &'a mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup, g1: &wgpu::BindGroup) -> wgpu::ComputePass<'a> {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("give probes"), timestamp_writes: timer.writes("give probes") });
            pass.set_bind_group(0, g0, &[]);
            pass.set_bind_group(1, g1, &[]);
            pass
        }
        let over = |n: u32| (n.min(MAX_GROUPS), n.div_ceil(MAX_GROUPS));
        if self.groups > 0 {
            set(&mut pass, &p.enter, None);
            let (x, y) = over(self.groups);
            pass.dispatch_workgroups(x, y, 1);
        }
        set(&mut pass, &p.pages, None);
        pass.dispatch_workgroups(self.uni.at2[2].div_ceil(64), 1, 1);
        set(&mut pass, &p.page_args, Some(0));
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        // (the sizes are read from here on: no group that writes them stays bound)
        let mut pass = begin_pass(enc, timer, g0, g1);
        set(&mut pass, &p.rank_slots, None);
        pass.dispatch_workgroups_indirect(&self.args, 32);
        set(&mut pass, &p.rank_cells, None);
        pass.dispatch_workgroups_indirect(&self.args, 0);
        set(&mut pass, &p.cut, None);
        pass.dispatch_workgroups_indirect(&self.args, 48);
        set(&mut pass, &p.evict, None);
        pass.dispatch_workgroups_indirect(&self.args, 32);
        for i in 0..self.parts {
            set(&mut pass, &p.part, Some(0));
            pass.dispatch_workgroups(1, 1, 1);
            drop(pass);
            pass = begin_pass(enc, timer, g0, g1);
            set(&mut pass, &p.give, None);
            pass.dispatch_workgroups_indirect(&self.args, 0);
            if self.timed {
                drop(pass);
                crate::gpu_util::submit_so_far(device, queue, enc);
                if i + 1 == self.parts {
                    self.pace.sent(queue, (!self.placed).then_some(self.parts));
                }
                pass = begin_pass(enc, timer, g0, g1);
            }
        }
        set(&mut pass, &p.fresh_args, Some(0));
        pass.dispatch_workgroups(1, 1, 1);
        set(&mut pass, &p.links, Some(1));
        pass.dispatch_workgroups_indirect(&self.args, 32);
        set(&mut pass, &p.reset, Some(2));
        pass.dispatch_workgroups_indirect(&self.args, 16);
        drop(pass);
        self.runs += 1;
        if self.back_at.load(Ordering::Acquire) == B_FREE {
            enc.copy_buffer_to_buffer(&self.st, self.uni.work[3] as u64 * 4, &self.back, 0, 4);
            self.back_run = self.runs;
            self.back_at.store(B_COPIED, Ordering::Release);
        }
        self.ran.store(true, Ordering::Relaxed);
    }

    /// The slots' cells on the GPU, a word per slot from this word on: the cell's word in the index + 1, 0 free.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn owners(&self) -> (&wgpu::Buffer, u64) {
        (&self.st, self.uni.at[2] as u64 * 4)
    }
}

/// The entry and the cell (from the anchor) of a word of the index, for windows as they are.
#[cfg(not(target_arch = "wasm32"))]
pub fn cell(rings: &RingSet, word: usize) -> (usize, IVec3) {
    let mut at = word;
    for (e, en) in rings.entries.iter().enumerate() {
        if at < en.cells() {
            let d = en.dims;
            let t = IVec3::new(at as i32 % d.x, at as i32 / d.x % d.y, at as i32 / (d.x * d.y));
            return (e, en.org + (t - en.org).rem_euclid(d));
        }
        at -= en.cells();
    }
    panic!("word {word} is past the index");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box's workgroups follow those of the boxes before it.
    #[test]
    fn boxes_in_tiles() {
        let b = |e, n| Entered { e, lo: IVec3::new(1, 2, 3), n };
        let (rows, n) = tiles(&[b(0, IVec3::new(4, 5, 1)), b(7, IVec3::ONE), b(2, IVec3::splat(9))]);
        assert_eq!(rows, [[1, 2, 3, 0], [4, 5, 1, 0], [1, 2, 3, 7], [1, 1, 1, 2], [1, 2, 3, 2], [9, 9, 9, 3]]);
        assert_eq!(n, 3 + 27);
    }
}
