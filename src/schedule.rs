//! Which probe updates run: the GPU shares out a fixed amount of work each frame (shaders/schedule.wgsl) from the slots, links,
//! marks and changes as it has them, and writes the cascades' segments and every dispatch's size. Nothing is read back. Here:
//! where its words lie in the solver's `work` buffer, what it reads from the CPU (the runs, the directions' cones, the camera,
//! the moving objects) and its passes.

use crate::blocks::Marks;
use crate::gpu_util::*;
use crate::shaders::src;
use crate::solver::{CascadeInfo, EntriesUniform, GI_QUALITY, MAXLV};
use bytemuck::{Pod, Zeroable};

/// Frames over which changed slices spread (cascade.wgsl): one runs at most so many later, where there is work for it.
pub const LATENCY: u32 = 4;
/// Texels per slice, at most, and per sub-unit, the least of a slice that runs by itself
const SLICE: u32 = 64;
pub const SUB_TEXELS: u32 = 8;
/// Words per slice in `need` (cascade.wgsl)
pub const SLICE_WORDS: u32 = 4;
/// The waiting slices (waits.wgsl): in a node, and a node's words
const WAIT_NODE: u32 = 1024;
const WAIT_WORDS: u32 = (WAIT_NODE / 32 + 1) * KEYS + 2;
/// The finest levels, whose probes that nothing visible reads run less often (schedule.wgsl IDLE_SWEEPS)
const IDLE_LEVELS: usize = 2;
/// Words per probe of the schedule's state (schedule.wgsl)
pub const STATE: u32 = 5;
/// Words of schedule.wgsl per run: its masks, the classes counted in them, what `choose` decides, the keys, the lists
const MASKS: u32 = 8;
const CLASSES: u32 = 7;
const GRANT: u32 = 14;
const KEYS: u32 = 20;
const LISTS: u32 = 4;
/// Words of a mask in a node, keys of the near fields, single counters (the last two: the irradiance passes')
const NODE: u32 = 32;
const NEAR_KEYS: u32 = 32;
const COUNTERS: u32 = 9;
/// A run's flags
const FINE: u32 = 1;
const COARSE: u32 = 2;
const MERGES: u32 = 4;
/// The dispatches in `args`: the moving objects' two, the tree's two, the moving objects' first, the cascades', the near fields', the irradiance
/// passes' two, then each run's merge
const A_CELLS: u64 = 0;
const A_REACH: u64 = 1;
const A_NODES: u64 = 2;
const A_LOOK: u64 = 3;
const A_MEET: u64 = 4;
pub const A_CASC: u64 = 5;
pub const A_NEAR: u64 = 6;
pub const A_IRR: u64 = 7;
pub const A_MERGE: u64 = 9;
/// Bytes of a dispatch's size
pub const ARGS: u64 = 12;

/// Slices per probe of an r × r map (level i: r = 4·2^i): at most SLICE texels each, and at least r/4 = 2^i, so a slice is no
/// more than 4 of a sweep step's texels wide at any level.
pub fn units_per_probe(r: u32) -> u32 {
    (r * r / SLICE).max(r / 4).max(1)
}
/// The slices a run of n such probes takes among all levels' (the waiting ones' nodes are one run's each)
pub fn run_units(n: u32, r: u32) -> u32 {
    (n * units_per_probe(r)).next_multiple_of(WAIT_NODE * LATENCY)
}
pub fn unit_texels(r: u32) -> u32 {
    r * r / units_per_probe(r)
}
/// Frames between a level-i probe's near-field traces, by which the overdue are ranked.
fn near_period(i: usize) -> u32 {
    (1u32 << i.min(5)).max(LATENCY)
}

/// A moving object at one pose (ClipFields::moved): its bounding sphere (centre, radius) and its box (centre, unit
/// axes, half extents), both holding it. schedule.wgsl reads it as POSE words.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MovedPose {
    pub c: [f32; 3],
    pub r: f32,
    pub bc: [f32; 3],
    pub ax: [[f32; 3]; 3],
    pub h: [f32; 3],
    /// 1: it holds emitters (scenes/emitters.rs), whose light reaches texels whose rays miss it
    pub glows: f32,
}

/// Where the schedule's words lie in `work`, whose first n_total hold the near fields' list.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    n_total: u32,
    units: u32,
    runs: u32,
    /// per probe a word that is 1 when its links changed though the slot kept its probe (place.wgsl sets it)
    pub sched_at: u32,
    grants: u32,
    masks: u32,
    near: u32,
    sweeps: u32,
    zeroed: u32,
    zeroes: u32,
    waits: u32,
    nodes: u32,
    irr: u32,
    cells: u32,
    tree: [u32; 2],
    room: u32,
    lists: u32,
    /// the first word after them
    pub end: u32,
}

impl Layout {
    /// `runs`: per run its probes and its map's side; `cells`: of the cell index; `marks`: the level entries' blocks
    pub fn new(n_total: u32, units: u32, cells: u32, marks: &Marks, runs: &[(u32, u32)]) -> Self {
        let n = runs.len() as u32;
        let mut at = n_total as u64;
        let mut take = |words: u64| {
            at += words;
            u32::try_from(at - words).expect("the schedule's words beyond 2^32")
        };
        let sched_at = take(n_total as u64 * (1 + STATE as u64));
        let grants = take((n * GRANT + 3) as u64);
        let masks = take(runs.iter().map(|&(p, _)| mask_words(p) as u64).sum());
        // the near fields out of date, a bit per probe (schedule.wgsl near_bits reads a word past the last)
        let near = take(n_total as u64 / 32 + 2);
        // (and behind the sweeps' state the waiting slices', per run and turn)
        let sweeps = take((8 + LATENCY * n) as u64);
        let zeroes = n * (KEYS + LISTS) + NEAR_KEYS + COUNTERS;
        let zeroed = take(zeroes as u64);
        let waits = take(units as u64);
        let nodes = take((units / WAIT_NODE) as u64 * WAIT_WORDS as u64);
        let irr = take(2 * n_total as u64);
        // (what moving objects reach beyond it waits for the sweeps)
        let room = units.max(cells / 64);
        let cells = take(7 * room as u64);
        let tree = [marks.count[1], marks.count[0]].map(|n| take(n as u64));
        // (an entry has one texel at least; a probe of a new cell runs whatever the work; the stacks' top levels have room for the
        // slices of all of them each)
        let (most, tops) = (GI_QUALITY[0].1 as u64, crate::rings::MAX_STACKS as u64);
        let lists = take(most + (tops - 1) * most.div_ceil(SUB_TEXELS as u64) * 2 + runs.iter().map(|r| units_per_probe(r.1)).max().unwrap_or(0) as u64);
        let end = take(0);
        Self { n_total, units, runs: n, sched_at, grants, masks, near, sweeps, zeroed, zeroes, waits, nodes, irr, cells, tree, room, lists, end }
    }
    /// A probe's state words, all 0 for a slot with a new probe (place.wgsl): `first + slot * words` on
    pub fn state(&self) -> (u32, u32) {
        (self.sched_at + self.n_total, STATE)
    }
    /// The irradiance passes' counters and lists: c 0 the level-0 probes', 1 the coarse ones' (`n_total` words each)
    pub fn irr(&self, c: u32) -> (u32, u32) {
        (self.zeroed + self.zeroes - 2 + c, self.irr + c * self.n_total)
    }
    /// cascade.wgsl `Wave` n and m, without the segments' number
    pub fn wave(&self) -> [[u32; 4]; 2] {
        // (the state's last word: schedule.wgsl INTEGRATES)
        [[0, self.waits, self.nodes, 0], [self.state().0 + STATE - 1, self.irr(0).0, self.irr, self.near]]
    }
}

/// Words of a run's masks, of the numbers of their bits and of those per node, for p probes
fn mask_words(p: u32) -> u32 {
    let w = p.div_ceil(32);
    MASKS * w + CLASSES * (1 + w.div_ceil(NODE))
}

/// schedule.wgsl `Run`
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RunUniform {
    a: [u32; 4],
    b: [u32; 4],
    c: [i32; 4],
    d: [u32; 4],
}

/// schedule.wgsl `Sched`
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SchedUniform {
    cam: [f32; 4],
    n: [u32; 4],
    at: [u32; 4],
    slot: [u32; 4],
    lists: [u32; 4],
    more: [u32; 4],
    tree: [u32; 4],
    need: [u32; 4],
    tab: [u32; 4],
    hits: [u32; 4],
    disp: [u32; 4],
    run: [RunUniform; MAXLV],
}

/// The buffers the passes work on.
pub struct Buffers<'a> {
    pub work: &'a wgpu::Buffer,
    pub need: &'a wgpu::Buffer,
    pub pn: &'a wgpu::Buffer,
    pub par: &'a wgpu::Buffer,
    pub entries: &'a wgpu::Buffer,
    /// cascade.wgsl `Wave`, and the cascades' dispatches (`Disp`)
    pub waves: &'a wgpu::Buffer,
    pub disp: &'a wgpu::Buffer,
}

/// The cascades' scratch and lists in `work` (hit_put.wgsl): the scratch, the hits, the seams, their texels, the seams' room;
/// and the bytes between two dispatches' uniforms
pub struct Scratch {
    pub at: u32,
    pub hits: u32,
    pub seams: [u32; 2],
    pub room: u32,
    pub stride: u64,
}

const PASSES: [&str; 16] = ["clear", "movers", "meet", "cells", "reach", "tops", "nodes", "look", "nears", "count", "choose", "place", "emit", "sizes", "waves", "after"];
/// those of them that write the sizes of others' dispatches (group 1)
const SIZERS: usize = 13;

pub struct Schedule {
    u: SchedUniform,
    ub: wgpu::Buffer,
    /// the cones and the emitters, then the poses, for which there is room for `poses`
    table: Vec<[f32; 4]>,
    tab: wgpu::Buffer,
    poses: usize,
    layout: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    out: wgpu::BindGroup,
    pub args: wgpu::Buffer,
    pipes: [Pipe<wgpu::ComputePipeline>; PASSES.len()],
    /// workgroups of `nears` and of `emit`
    groups: u32,
    /// the next frame looks at every block: what the masks say isn't of the frame before
    afresh: bool,
}

impl Schedule {
    /// `runs`: rings.rs `runs`; `index`: the cell index's first word in `need`; `marks`: the level entries' blocks
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &wgpu::Device, at: &Layout, info: &[CascadeInfo], lx: &EntriesUniform, runs: &[usize], emitters: &[[f32; 4]], index: u32, marks: &Marks, b: &Buffers, scr: &Scratch) -> Self {
        let (nls, ne) = (lx.st[0] as usize, info.len());
        let mut u = SchedUniform::zeroed();
        u.n = [runs.len() as u32, 0, 0, at.n_total];
        u.at = [at.sched_at, at.grants, at.zeroed, at.zeroes];
        u.slot = [at.waits, at.nodes, at.units / WAIT_NODE, at.sweeps + 8];
        u.lists = [at.lists, 0, at.irr(0).0, at.irr];
        u.lists[1] = at.cells + 5 * at.room;
        u.more = [at.sweeps, at.cells, at.cells + 2 * at.room, at.room];
        u.tree = [at.tree[0], at.tree[1], marks.first[0][2] as u32, marks.count[2]];
        u.need = [1, index, at.near, scr.at];
        u.hits = [scr.hits, scr.seams[0], scr.seams[1], scr.room];
        u.disp = [scr.stride as u32 / 4, 0, ne as u32, nls as u32];
        let mut table: Vec<[f32; 4]> = vec![];
        let mut maps: Vec<(u32, u32)> = vec![];
        let mut mask = at.masks;
        for (i, &e) in runs.iter().enumerate() {
            let (c, l) = (&info[e], e % nls);
            let cones = maps.iter().find(|m| m.0 == c.r).map(|m| m.1).unwrap_or_else(|| {
                let first = 4 * table.len() as u32;
                table.extend(cones(c.r));
                maps.push((c.r, first));
                first
            });
            let up = crate::rings::parent_entry(e, nls, ne);
            let words = c.n.div_ceil(32);
            let flags = if l < IDLE_LEVELS { FINE } else { 0 } | if l > 0 { COARSE } else { 0 } | if up.is_some() { MERGES } else { 0 };
            u.run[i] = RunUniform {
                a: [lx.a[e][2] as u32, c.n, c.r, lx.c[e][3] as u32],
                b: [words, mask, mask + MASKS * words, flags],
                c: [e as i32, up.unwrap_or(e) as i32, up.map_or(0, |p| lx.a[p][2]), (l + 1 == nls) as i32],
                d: [cones, unit_texels(c.r), units_per_probe(c.r), near_period(l)],
            };
            mask += mask_words(c.n);
        }
        u.tab = [4 * table.len() as u32, emitters.len() as u32, 0, 0];
        table.extend_from_slice(emitters);
        u.tab[2] = 4 * table.len() as u32;

        let layout = layout(device, "schedule", &[storage_entry(0, false), storage_entry(1, false), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), uniform_entry(5), uniform_entry(6)]);
        let out_layout = crate::gpu_util::layout(device, "schedule sizes", &[storage_entry(0, false), storage_entry(1, false), storage_entry(2, false)]);
        let ub = uniform_init(device, "schedule", &u);
        let args = storage_init_usage(device, "schedule dispatches", &vec![0u32; (A_MERGE as usize + runs.len()) * 3], wgpu::BufferUsages::INDIRECT);
        let poses = 16;
        let tab = table_buffer(device, &table, poses);
        let bg = bind(device, &layout, b, &tab, &ub);
        let out = bind_group(device, "schedule sizes", &out_layout, &[b.waves.as_entire_binding(), b.disp.as_entire_binding(), args.as_entire_binding()]);
        let pipes = std::array::from_fn(|i| {
            let both = [&layout, &out_layout];
            compute_pipeline_entry(device, &format!("schedule {}", PASSES[i]), || format!("{}\n{}\n{}", src("schedule.wgsl"), src("blocks.wgsl"), src("waits.wgsl")), PASSES[i], &both[..1 + (i >= SIZERS) as usize])
        });
        let groups = u.run[..runs.len()].iter().map(|r| r.a[1].div_ceil(64 * 32)).sum();
        Self { u, ub, table, tab, poses, layout, bg, out, args, pipes, groups, afresh: true }
    }

    /// This frame's: the eye and how far from it level 0 is active, whether every probe counts as read, the frame's stamp, its
    /// work in cascade texels, and the moving objects (per object its pose at the last frame and at this one).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&mut self, device: &wgpu::Device, uploads: &mut Uploads, b: &Buffers, cam: [f32; 4], all: bool, stamp: u32, work: u32, moved: &[MovedPose]) {
        if moved.len() > self.poses {
            self.poses = moved.len().next_power_of_two();
            self.tab = table_buffer(device, &self.table, self.poses);
            self.bg = bind(device, &self.layout, b, &self.tab, &self.ub);
        }
        uploads.write_buffer(&self.tab, 16 * self.table.len() as u64, bytemuck::cast_slice(moved));
        self.u.cam = cam;
        (self.u.n[1], self.u.n[2]) = (stamp, work.min(GI_QUALITY[0].1));
        self.u.tab[3] = moved.len() as u32;
        self.u.need[0] = (self.afresh || self.u.disp[1] != all as u32) as u32;
        self.afresh = false;
        self.u.disp[1] = all as u32;
        uploads.write_buffer(&self.ub, 0, bytemuck::bytes_of(&self.u));
    }

    /// A frame updates every probe, without it.
    pub fn passed_over(&mut self) {
        self.afresh = true;
    }

    /// Whether its pipelines are there.
    pub fn ready(&self) -> bool {
        self.pipes.iter().all(|p| p.get().is_some())
    }

    /// Chooses the frame's updates; once the cells, slots and links are in place, before the cascades.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("schedule"), timestamp_writes: timer.writes("schedule") });
        pass.set_bind_group(0, &self.bg, &[]);
        let n = |x: u32| Some([x, 1, 1]);
        let words = Some(groups(self.groups));
        let reached = self.u.tab[3] * self.u.disp[2];
        self.run(&mut pass, "clear", n(self.u.at[3].div_ceil(64)), 0);
        if reached > 0 {
            self.run(&mut pass, "movers", Some(groups(reached.div_ceil(64))), 0);
            self.run(&mut pass, "sizes", n(1), 0);
            self.run(&mut pass, "meet", None, A_MEET);
            self.run(&mut pass, "sizes", n(1), 0);
            self.run(&mut pass, "cells", None, A_CELLS);
            self.run(&mut pass, "sizes", n(1), 0);
            self.run(&mut pass, "reach", None, A_REACH);
        }
        self.run(&mut pass, "tops", Some(groups(self.u.tree[3])), 0);
        self.run(&mut pass, "sizes", n(1), 0);
        self.run(&mut pass, "nodes", None, A_NODES);
        self.run(&mut pass, "sizes", n(1), 0);
        self.run(&mut pass, "look", None, A_LOOK);
        self.run(&mut pass, "nears", words, 0);
        self.run(&mut pass, "count", n(self.u.slot[2].div_ceil(64)), 0);
        self.run(&mut pass, "choose", n(1), 0);
        self.run(&mut pass, "place", n(self.u.slot[2]), 0);
        self.run(&mut pass, "emit", words, 0);
        self.run(&mut pass, "waves", n(1), 0);
    }

    /// The sizes of the irradiance passes' dispatches, in the pass that runs them, which then sets its own pipeline and groups.
    pub fn after(&self, pass: &mut wgpu::ComputePass) {
        pass.set_bind_group(0, &self.bg, &[]);
        self.run(pass, "after", Some([1, 1, 1]), 0);
    }

    /// One of PASSES over `n` workgroups, or as many as `args` says at `at`.
    fn run(&self, pass: &mut wgpu::ComputePass, name: &str, n: Option<[u32; 3]>, at: u64) {
        let i = PASSES.iter().position(|p| *p == name).expect("a pass of the schedule");
        let Some(pipe) = self.pipes[i].get() else { return };
        pass.set_pipeline(&pipe);
        if i >= SIZERS {
            pass.set_bind_group(1, &self.out, &[]);
        }
        match n {
            Some([x, y, z]) => pass.dispatch_workgroups(x, y, z),
            None => pass.dispatch_workgroups_indirect(&self.args, at * ARGS),
        }
    }
}

/// n workgroups as a dispatch's size (at most 65535 along x)
fn groups(n: u32) -> [u32; 3] {
    let x = n.min(65535);
    [x, n.div_ceil(x.max(1)), 1]
}

fn table_buffer(device: &wgpu::Device, table: &[[f32; 4]], poses: usize) -> wgpu::Buffer {
    let mut v = bytemuck::cast_slice::<_, f32>(table).to_vec();
    v.resize(v.len() + poses * size_of::<MovedPose>() / 4, 0.0);
    storage_init(device, "schedule table", &v)
}

fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, b: &Buffers, tab: &wgpu::Buffer, ub: &wgpu::Buffer) -> wgpu::BindGroup {
    bind_group(device, "schedule", layout, &[b.work, b.need, b.pn, b.par, tab, ub, b.entries].map(|b| b.as_entire_binding()))
}

/// Per sub-unit of an r × r map the cone that holds its directions: axis, half angle
fn cones(r: u32) -> Vec<[f32; 4]> {
    let at = |x: u32| (x as f32 + 0.5) / r as f32 * 2.0 - 1.0;
    let dirs: Vec<[f32; 3]> = (0..r * r).map(|j| oct_dec(z_dec(j).map(at))).collect();
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let of = |c: &[[f32; 3]]| {
        let m = c.iter().fold([0.0; 3], |a, w| [a[0] + w[0], a[1] + w[1], a[2] + w[2]]);
        let l = dot(m, m).sqrt();
        if l < 1e-3 * c.len() as f32 {
            return [0.0, 0.0, 1.0, std::f32::consts::PI];
        }
        let ax = m.map(|x| x / l);
        let half = c.iter().map(|w| dot(ax, *w).clamp(-1.0, 1.0).acos()).fold(0.0, f32::max);
        [ax[0], ax[1], ax[2], half + 1e-4]
    };
    dirs.chunks(SUB_TEXELS as usize).map(of).collect()
}

/// The place (x, y) of texel j of an octahedral map in the order slices, sub-units and the sweeps' steps count them in,
/// along a Z curve (cascade.wgsl z_dec).
fn z_dec(j: u32) -> [u32; 2] {
    let even = |v: u32| (0..16).fold(0, |a, b| a | (v >> (2 * b) & 1) << b);
    [even(j), even(j >> 1)]
}

/// Octahedral map (common.wgsl oct_dec): e in [-1, 1]² -> unit direction.
fn oct_dec(e: [f32; 2]) -> [f32; 3] {
    let mut v = [e[0], e[1], 1.0 - e[0].abs() - e[1].abs()];
    if v[2] < 0.0 {
        let s = |x: f32| if x >= 0.0 { 1.0 } else { -1.0 };
        v = [(1.0 - v[1].abs()) * s(v[0]), (1.0 - v[0].abs()) * s(v[1]), v[2]];
    }
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / l)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the shaders and this file both spell out is the same.
    #[test]
    fn constants_match_the_shaders() {
        let read = |f: &str| std::fs::read_to_string(format!("{}/src/shaders/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let (s, c, w) = (read("schedule.wgsl"), read("cascade.wgsl"), read("waits.wgsl"));
        for (n, v) in [("SIZES", KEYS / 2 - 1), ("WAIT_TURNS", LATENCY), ("WAIT_NODE", WAIT_NODE)] {
            assert!(w.contains(&format!("const {n}: u32 = {v}u;")), "waits.wgsl {n}");
        }
        let all = [("LATENCY", LATENCY), ("SUB_TEXELS", SUB_TEXELS), ("STATE", STATE), ("DIRS", 16)];
        for (n, v) in all.into_iter().chain([("MASKS", MASKS), ("CLASSES", CLASSES), ("GRANT", GRANT), ("LISTS", LISTS), ("NODE", NODE), ("NEAR_KEYS", NEAR_KEYS)]) {
            assert!(s.contains(&format!("const {n}: u32 = {v}u;")), "schedule.wgsl {n}");
        }
        let l = read("lookup.wgsl");
        for (n, v) in [("SLICE", SLICE), ("SLICE_WORDS", SLICE_WORDS)] {
            assert!(l.contains(&format!("const {n}: u32 = {v}u;")), "lookup.wgsl {n}");
        }
        for (n, v) in all {
            assert!(c.contains(&format!("const {n}: u32 = {v}u;")), "cascade.wgsl {n}");
        }
        for (n, v) in [("A_CELLS", A_CELLS), ("A_REACH", A_REACH), ("A_NODES", A_NODES), ("A_LOOK", A_LOOK), ("A_MEET", A_MEET), ("A_CASC", A_CASC), ("A_NEAR", A_NEAR), ("A_IRR", A_IRR), ("A_MERGE", A_MERGE)] {
            assert!(s.contains(&format!("const {n}: u32 = {v}u;")), "schedule.wgsl {n}");
        }
        assert!(s.contains(&format!("const SCR_WORDS: u32 = {}u;", crate::solver::SCR_WORDS)));
        assert!(s.contains(&format!("const INTEGRATES: u32 = {}u;", STATE - 1)));
        assert_eq!(size_of::<MovedPose>() / 4, 20);
    }

    /// Every direction lies in its sub-unit's cone.
    #[test]
    fn cones_hold_their_directions() {
        for r in [4, 8, 16, 64] {
            let c = cones(r);
            assert_eq!(c.len() as u32, r * r / SUB_TEXELS);
            for j in 0..r * r {
                let d = oct_dec(z_dec(j).map(|x| (x as f32 + 0.5) / r as f32 * 2.0 - 1.0));
                let k = c[(j / SUB_TEXELS) as usize];
                assert!((d[0] * k[0] + d[1] * k[1] + d[2] * k[2]).clamp(-1.0, 1.0).acos() <= k[3]);
            }
        }
    }
}
