//! Camera-relative cascade LOD, CPU side.
//! Level i is updated only for probes within R·2^i + 3·s_i of the camera, plus every linker parent of an active
//! level-(i-1) probe (merging always reads fresh parents). Probes are bucketed into 8³-cell chunks per level so an
//! active set costs ~ the active probes, and it is recomputed only when the camera moved > s0/4.
//! Scheduling: every active probe updates by a sweep (`Sweep`): the 16 directions of the level-0 map one
//! after the other, and for each the texels inside it of its probes, coarse levels to fine. There are two, each at its own pace: one over the probes
//! that something visible reads, so that what is on the screen follows the light whatever else the rings hold, and one over the others, of
//! which a stack's two finest levels take part in one sweep of four (IDLE_SWEEPS). Probes newly active and needed
//! wait for the budget like probes needed again.
//! Contribution (`lodVis`): shaders stamp every probe they read for a visible pixel ("direct"), and every probe
//! read at the hits of a direct probe ("bounce": one bounce deep, so the marks don't spread through all connected
//! space). The stamps come back a few frames later and spread to each probe's linker parents, per class. A probe with
//! no stamp in the last HOLD frames that gets one again updates as a whole, ahead of the sweep. Only direct probes mark
//! their hits.
//! Change (on the GPU, cascade.wgsl): probes are scheduled in slices (units_per_probe). A slice whose update moved its
//! luminance by more than CHANGE_REL of its share of the probe, in that update or since it last counted as changed, or
//! that read probes which changed since its previous update (merge parents, or at its hits), queues itself for the
//! next frame of its LATENCY round-robin slot, in a list the solver runs with that frame's work (the
//! wake lists); the CPU schedule below sets how many slices each wake list may run. So a change is taken up from the frame
//! it happens, with no readback in between, whether a pixel reads the slice's probe or not: light still building through a bounce chain reaches what is visible through probes no
//! pixel reads. One rule covers lights, movers, time and bounce feedback: each shows up as a change in the probes it
//! reaches, and wakes their readers, until a refresh moves a slice by less than the threshold and the chain stops; a
//! still scene queues nothing.
//! A slice updates at its deadline and by the sweep only: its trace is deterministic (no rotating samples), so refreshing a slice
//! whose inputs did not change repeats its last result.
//! Moving objects (`mark_moved`): the texels whose ray over its interval can meet an object that moved since the last
//! frame update whatever their slice's deadline, in runs of SUB_TEXELS (sub-units, a list of their own), while their share
//! of the frame's work holds them: at levels 0-2 in the frame it moved, at coarser levels (rays far from their probe, where the object fills little of what they
//! gather) on a cadence of at most MOVED_LAG frames, each sub-unit on its phase, a move held until its sub-unit runs. A
//! run that changed queues its slice in the wake list like a changed slice, so those texels trace again within LATENCY
//! with the irradiance the move fed (the moving object's light in their second bounce), and its change reaches the
//! probes that merge them through the rule above.
//! Near fields (`near_fields`): a coarse probe's traces when its light or that around it changed or a moving object
//! reached it, at most NEAR_SHARE of the frame's work.
//! Budget: a frame's updates do a fixed amount of work (`schedule`), in cascade texels, near fields included. In
//! order: probes in new cells, coarse levels first, up to NEW_SHARE (each runs whole; until then it is no probe to any
//! reader: ring_reset.wgsl, cascade.wgsl has_light). The texels a moving object reaches take up to MOVED_SHARE,
//! direction range by direction range, and a range larger than that in parts. Probes needed again or newly in range
//! come next (whole probes, coarse levels first, as the finer merge them), in half of what is left if more is wanted. All else goes to where a
//! texel of work brings the most change: the slices that wait in the wake lists, by the size of the change they were found
//! to have (cascade.wgsl wake_key), and the sweeps among them, by the change they find per texel they trace, more the
//! longer ago they last looked. So the sweeps slow down while much is known to have changed, and never stop. The marks read back bring the
//! demand (`wake_dem`) and what the sweeps found. READ_SHARE of the sweeps' part is the read probes'; each goes on from
//! where it stopped, at most SWEEP_DIRS steps a frame; probes that wait to be
//! admitted are in them, so waiting never stops their light. Work left over after it extends the wake grants, so when
//! everything fits nothing queued is cut. A wake list runs its first `LodWork::wake` slices; the rest wait on, in the slot LATENCY
//! frames ahead (wake_order.wgsl).
//! All of it runs off the frame, for the next frames at once (probe_job.rs), with a checkpoint (`Pace::tick`) every STEP
//! probes for the web, where it runs in slices of the frame.
//! CPU cost: the sweep passes over the probes it runs; beside them a list looks only at the probes something happened to
//! (`LodGrid::hot`).

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use crate::job::Pace;
use crate::ray8::{self, Bounds, Rays};
use bevy::math::Vec3;

/// a probe counts as needed if stamped within HOLD frames of the newest stamp the CPU had read back when the marks were
/// taken (covers the 2×2 pixel rotation; readback latency lengthens it by a few frames)
pub const HOLD: u32 = 16;
/// latency target: a slice whose inputs changed updates within this many frames (cascade.wgsl LATENCY; the solver
/// keeps LATENCY + 1 wake lists)
pub const LATENCY: u32 = 4;
/// most texels per slice: one compute workgroup (cascade.wgsl) holds whole slices
const SLICE: u32 = 64;
/// Texels per sub-unit: what a moving object updates (mark_moved), a run of consecutive texels within a slice.
pub const SUB_TEXELS: u32 = 8;
/// Frames a sub-unit a moving object reached may wait for its phase: 2^i / 4 at level i, at most this (60 Hz: 67 ms): levels
/// 0-2 run in the frame of the move, level 3 every 2 frames, coarser ones every MOVED_LAG.
const MOVED_LAG: u32 = 4;
/// Work of a near-field probe in cascade texels: its 64 rays
const NEAR_COST: u64 = 64;
/// The most of a frame's work the near fields of probes not in new cells take (num, den)
const NEAR_SHARE: (u64, u64) = (1, 4);
/// The most of a frame's work the texels moving objects reach take (num, den)
const MOVED_SHARE: (u64, u64) = (3, 8);
/// The change a slice counts as changed from, relative to its light (common.wgsl CHANGE_REL)
const CHANGE_REL: f32 = 0.002;
/// The sizes of change the waiting slices are told apart by, doublings of CHANGE_REL up to all of the light (cascade.wgsl
/// SIZES), and the keys they run in the order of (wake_key): of each size those of probes a pixel reads before the others.
const SIZES: usize = 9;
pub const KEYS: usize = 2 * SIZES;
/// Fixed point of what the sweep found (cascade.wgsl)
const FOUND_Q: f32 = 1024.0;
/// The most the first updates of probes in new cells take (num, den): what the moving objects leave
pub const NEW_SHARE: (u64, u64) = (MOVED_SHARE.1 - MOVED_SHARE.0, MOVED_SHARE.1);
/// The least of the sweeps' part that goes to the probes something visible reads (num, den), as far as they can use it; more where they are
/// more than that of all.
const READ_SHARE: (u64, u64) = (2, 3);
/// A level below IDLE_LEVELS updates the probes that nothing visible reads in one sweep of this many: a pixel or a hit that
/// comes to read one has it updated whole (`LodGrid::pend`), so what they hold only bridges the frames until then.
const IDLE_SWEEPS: u8 = 4;
const IDLE_LEVELS: usize = 2;
/// Slices per probe of an r × r map (level i: r = 4·2^i): at most SLICE texels each, and at least r/4 = 2^i, so a slice is no
/// more than 4 of the sweep's directions wide at any level.
pub fn units_per_probe(r: u32) -> u32 {
    (r * r / SLICE).max(r / 4).max(1)
}
pub fn unit_texels(r: u32) -> u32 {
    r * r / units_per_probe(r)
}

/// Frames between a level-i probe's near-field traces, by which the overdue are ranked.
fn near_period(i: usize) -> u32 {
    (1u32 << i.min(5)).max(LATENCY)
}

/// The phase (0..64) of the probe at p in a grid of spacing s from `min`, by its cell: the cells of the first 1/8 of the
/// phases lie on every second cell along each axis, and so on (an ordered dither), so a part of a level's probes, in
/// the order of their phases, is spread evenly over space.
fn cell_phase(p: [f32; 3], min: [f32; 3], s: f32) -> u8 {
    const RANK: [u8; 8] = [0, 4, 6, 2, 3, 7, 5, 1];
    let c: [i32; 3] = std::array::from_fn(|a| ((p[a] - min[a]) / s).floor() as i32);
    let bits = |b: i32| ((c[0] >> b & 1) | (c[1] >> b & 1) << 1 | (c[2] >> b & 1) << 2) as usize;
    8 * RANK[bits(0)] + RANK[bits(1)]
}

/// Sort list entries by the phase of their probe, keeping the order within a phase.
fn spread(l: &mut Vec<u32>, phase: impl Fn(u32) -> u8) {
    let mut at = [0usize; 65];
    for &e in l.iter() {
        at[phase(e) as usize + 1] += 1;
    }
    for p in 0..64 {
        at[p + 1] += at[p];
    }
    let mut out = vec![0; l.len()];
    for &e in l.iter() {
        let a = &mut at[phase(e) as usize];
        out[*a] = e;
        *a += 1;
    }
    *l = out;
}

/// A level entry's part of its grid.
struct Space {
    s: f32,
    /// its window's origin, and the box whose probes only serve as linker parents (stacks above the first)
    min: [f32; 3],
    inner: Option<([f32; 3], [f32; 3])>,
    /// its probes by chunk of CHUNK³ cells (cs a side), counted from `org` and wrapped around cd per axis: the
    /// window with one chunk to spare on either side, wherever it moved
    cs: f32,
    cd: [usize; 3],
    org: [f32; 3],
    chunks: Vec<Vec<u32>>,
    /// the grid its probes' parents are in
    up: Option<usize>,
    /// its rays (set_shells), for mark_moved
    shell: Option<Shell>,
}

/// The probes of a run (rings.rs `runs`), by the slots of their level: those of every stack, but of a stack's top level
/// that stack's alone (the others' slots are free here).
pub struct LodGrid {
    /// its entries (rings.rs: a level's by stack, or the one top)
    spaces: Vec<Space>,
    /// per probe its space (NO_SPACE: free), and its chunk there and place in it
    of: Vec<u8>,
    at: Vec<[u32; 2]>,
    pos: Vec<[f32; 3]>,
    /// 8 parent indices per probe (slots of the next level), from the linker
    par: Option<Vec<i32>>,
    act: Vec<u32>,
    pub n_act: usize,
    /// per probe: the epoch (update_active) it was last active in; whether its parents' `refs` count it; how many
    /// parent links of active probes lead to it
    act_stamp: Vec<i32>,
    counted: Vec<bool>,
    refs: Vec<u32>,
    /// whether a direct (bit 0) or bounce (bit 1) stamp of the probe, or of one it is a linker parent of, is within HOLD
    /// frames of the newest (apply_marks); and whether the probe counted as needed last frame
    seen: Vec<u8>,
    was_need: Vec<bool>,
    /// how many active probes have no stamp in `seen`
    n_unseen: usize,
    /// slices per probe
    upl: u32,
    /// per probe the newest stamp read back when its light or that around it was last found changed (apply_marks), and
    /// the LOD frame + 1 its near field last traced
    chg: Vec<u32>,
    near_at: Vec<u32>,
    /// the LOD frame + 1 a moving object last came within reach of the probe's near field (mark_moved)
    near_forced: Vec<u32>,
    /// the sub-units (SUB_TEXELS texels; sub_pp per probe) whose rays one reached and that have not run since, alone or
    /// in their slice
    owed: Owed,
    sub_pp: u32,
    /// texels per slice (set_shells), and per probe whether it became needed again and waits for the budget
    ut: u32,
    pend: Vec<bool>,
    /// per probe the epoch in which it is due again because of its parents: they changed, or one of them starts or is due again
    again: Vec<i32>,
    /// per probe: its slot took in a new cell and it has not updated since; its phase (cell_phase)
    new_cell: Vec<bool>,
    phase: Vec<u8>,
    /// the probes `schedule` looks at this frame beside the sweep's: newly active or in a new cell, needed or not needed
    /// since the last frame, `pend` or `owed`; and per probe whether it is among them
    hot: Vec<u32>,
    is_hot: Vec<bool>,
}

/// `LodGrid::of` of a slot without a probe of the grid's
const NO_SPACE: u8 = u8::MAX;

/// The sub-units an entry's probes owe, a bit each, and how many probes owe each (a direction range, the same of every
/// probe): of the probes `counted`, which are the active ones once `schedule` has passed its `hot` probes.
#[derive(Default)]
struct Owed {
    /// sub-units and words per probe
    spp: usize,
    words: usize,
    bits: Vec<u64>,
    counted: Vec<bool>,
    count: Vec<u32>,
}

impl Owed {
    fn new(n: usize, spp: usize) -> Self {
        let words = spp.div_ceil(64);
        Self { spp, words, bits: vec![0; n * words], counted: vec![false; n], count: vec![0; spp] }
    }
    /// How many sub-units probe k does not owe.
    fn free(&self, k: usize) -> usize {
        self.spp - self.bits[k * self.words..(k + 1) * self.words].iter().map(|w| w.count_ones() as usize).sum::<usize>()
    }
    /// Which of probe k's sub-units b.. it owes, as the low `n` bits (within a word).
    fn range(&self, k: usize, b: usize, n: usize) -> u64 {
        self.bits[k * self.words + b / 64] >> (b % 64) & (u64::MAX >> (64 - n))
    }
    fn add(&mut self, k: usize, b: usize) {
        let w = &mut self.bits[k * self.words + b / 64];
        if *w >> (b % 64) & 1 == 0 {
            *w |= 1 << (b % 64);
            self.count[b] += self.counted[k] as u32;
        }
    }
    /// Counts or no longer counts probe k; whether it owes any.
    fn set_counted(&mut self, k: usize, on: bool) -> bool {
        let words = &self.bits[k * self.words..(k + 1) * self.words];
        if std::mem::replace(&mut self.counted[k], on) != on {
            for (i, &w) in words.iter().enumerate() {
                ones(w, |b| {
                    let c = &mut self.count[64 * i + b as usize];
                    *c = if on { *c + 1 } else { *c - 1 };
                });
            }
        }
        words.iter().any(|&w| w != 0)
    }
    /// Probe k's sub-units b.. (n of them, within a word) have run.
    fn clear(&mut self, k: usize, b: usize, n: usize) {
        let ran = self.range(k, b, n);
        self.bits[k * self.words + b / 64] ^= ran << (b % 64);
        if self.counted[k] {
            ones(ran, |i| self.count[b + i as usize] -= 1);
        }
    }
    fn clear_all(&mut self, k: usize) {
        self.set_counted(k, false);
        self.bits[k * self.words..(k + 1) * self.words].fill(0);
    }
}

/// Calls f with the place of each set bit, lowest first.
fn ones(mut w: u64, mut f: impl FnMut(u32)) {
    while w != 0 {
        f(w.trailing_zeros());
        w &= w - 1;
    }
}

/// Puts probe k among the `hot` (LodGrid) if it isn't yet.
fn heat(hot: &mut Vec<u32>, is_hot: &mut [bool], k: u32) {
    if !std::mem::replace(&mut is_hot[k as usize], true) {
        hot.push(k);
    }
}

/// chunk edge in cells
const CHUNK: usize = 8;

/// How far past a moving object's bounding sphere a trace can still read it: the hit tolerance (hit.wgsl trace) and
/// the field's reach past the triangles, with margin.
const MOVED_TOL: f32 = 0.01;

/// An emitter's light goes to the texels around its direction (hit.wgsl emit_texel): those whose centres are within this over
/// the map's side of it, in radians (one texel along each axis of the map, which stretches lengths by less than 3).
const SPLAT: f32 = 2.0 * std::f32::consts::SQRT_2 * 3.0;
/// The part of an interval's start and end by which its emitters may lie outside it (hit.wgsl emit_past).
const SPLAT_PAST: f32 = 0.25;

/// The directions within `half` of `ax`.
#[derive(Clone, Copy)]
struct Cone {
    ax: [f32; 3],
    half: f32,
    sin: f32,
    cos: f32,
}

impl Cone {
    fn new(ax: [f32; 3], half: f32) -> Self {
        Cone { ax, half, sin: half.sin(), cos: half.cos() }
    }
    /// whether it holds a direction within `lim` of `u` (sl, cl: lim's sine and cosine)
    fn near(&self, u: [f32; 3], lim: f32, sl: f32, cl: f32) -> bool {
        let ax = self.ax;
        self.half + lim >= std::f32::consts::PI || ax[0] * u[0] + ax[1] * u[1] + ax[2] * u[2] >= self.cos * cl - self.sin * sl
    }
}

/// A level's rays as cascade.wgsl traces them (thin rays, CASC_CONE 0), over [start, end).
struct Shell {
    start: f32,
    end: f32,
    r: u32,
    dirs: Arc<Dirs>,
}

/// The directions of an r × r octahedral map, by sub-unit (a run of SUB_TEXELS texels in the order of z_dec).
struct Dirs {
    /// per sub-unit its directions' x, y and z, and the cone holding them
    runs: Vec<Rays>,
    cones: Vec<Cone>,
    /// per cell of a NEAR_CELLS² octahedral map and step of an angle up to a right one (NEAR_STEPS): a bit per sub-unit
    /// that may hold a direction within that angle of one in the cell, in `words` words
    near: Vec<u64>,
    words: usize,
}

const NEAR_CELLS: usize = 16;
const NEAR_STEPS: usize = 16;

impl Dirs {
    fn new(r: u32) -> Self {
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // the cone holding a run of directions: their mean's axis, the largest angle from it
        let cone = |sl: &[[f32; 3]], more: f32| {
            let m = sl.iter().fold([0.0; 3], |a, w| [a[0] + w[0], a[1] + w[1], a[2] + w[2]]);
            let l = dot(m, m).sqrt();
            if l < 1e-3 * sl.len() as f32 {
                return Cone::new([0.0, 0.0, 1.0], std::f32::consts::PI);
            }
            let ax = [m[0] / l, m[1] / l, m[2] / l];
            Cone::new(ax, sl.iter().map(|w| dot(ax, *w).clamp(-1.0, 1.0).acos()).fold(0.0, f32::max) + more)
        };
        let at = |x: u32| (x as f32 + 0.5) / r as f32 * 2.0 - 1.0;
        let dirs: Vec<[f32; 3]> = (0..r * r).map(|j| oct_dec(z_dec(j).map(at))).collect();
        let runs = dirs.chunks(SUB_TEXELS as usize).map(|c| std::array::from_fn(|a| std::array::from_fn(|i| c[i][a]))).collect();
        let cones: Vec<Cone> = dirs.chunks(SUB_TEXELS as usize).map(|c| cone(c, 1e-4)).collect();
        let words = cones.len().div_ceil(64);
        let mut near = vec![0u64; NEAR_CELLS * NEAR_CELLS * NEAR_STEPS * words];
        for (c, of) in near.chunks_mut(NEAR_STEPS * words).enumerate() {
            // the cell's directions: a grid of them over it, its edges included, and what lies between those (at most
            // half a step of 1/32 along each axis of the map, which stretches lengths by less than 3)
            let p = |i: usize, k: usize| (i as f32 + k as f32 / 4.0) / NEAR_CELLS as f32 * 2.0 - 1.0;
            let grid: Vec<[f32; 3]> = (0..25).map(|k| oct_dec([p(c % NEAR_CELLS, k % 5), p(c / NEAR_CELLS, k / 5)])).collect();
            let cell = cone(&grid, 0.07);
            for (b, s) in cones.iter().enumerate() {
                let gap = dot(cell.ax, s.ax).clamp(-1.0, 1.0).acos() - cell.half - s.half;
                let first = (gap.max(0.0) / STEP_ANGLE) as usize;
                for m in of.chunks_mut(words).skip(first) {
                    m[b / 64] |= 1 << (b % 64);
                }
            }
        }
        Self { runs, cones, near, words }
    }

    /// The sub-units that may hold a direction within `lim` of u.
    fn near(&self, u: [f32; 3], lim: f32) -> Option<&[u64]> {
        // (beyond a right angle: any)
        if lim > std::f32::consts::FRAC_PI_2 {
            return None;
        }
        let cell = oct_enc(u).map(|e| (((e + 1.0) * 0.5 * NEAR_CELLS as f32) as usize).min(NEAR_CELLS - 1));
        let i = (cell[1] * NEAR_CELLS + cell[0]) * NEAR_STEPS + ((lim / STEP_ANGLE) as usize).min(NEAR_STEPS - 1);
        Some(&self.near[i * self.words..(i + 1) * self.words])
    }
}

/// The place (x, y) of texel j of an octahedral map in the order slices, sub-units and the sweep's directions count them in,
/// along a Z curve (cascade.wgsl z_dec).
fn z_dec(j: u32) -> [u32; 2] {
    let even = |v: u32| (0..16).fold(0, |a, b| a | (v >> (2 * b) & 1) << b);
    [even(j), even(j >> 1)]
}

/// `Dirs::near`'s angle step: step i is for angles up to (i + 1) of them.
const STEP_ANGLE: f32 = std::f32::consts::FRAC_PI_2 / NEAR_STEPS as f32;

/// Octahedral map: unit direction -> e in [-1, 1]² (oct_dec's inverse).
fn oct_enc(v: [f32; 3]) -> [f32; 2] {
    let l = v[0].abs() + v[1].abs() + v[2].abs();
    let (x, y) = (v[0] / l, v[1] / l);
    if v[2] >= 0.0 {
        return [x, y];
    }
    let s = |x: f32| if x >= 0.0 { 1.0 } else { -1.0 };
    [(1.0 - y.abs()) * s(x), (1.0 - x.abs()) * s(y)]
}

/// Octahedral map (common.wgsl oct_dec): e in [-1, 1]² -> unit direction.
fn oct_dec(e: [f32; 2]) -> [f32; 3] {
    let mut v = [e[0], e[1], 1.0 - e[0].abs() - e[1].abs()];
    if v[2] < 0.0 {
        let s = |x: f32| if x >= 0.0 { 1.0 } else { -1.0 };
        v = [(1.0 - v[1].abs()) * s(v[0]), (1.0 - v[0].abs()) * s(v[1]), v[2]];
    }
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

/// `LodGrid::at` of a slot without a probe
const NO_CHUNK: [u32; 2] = [u32::MAX; 2];

/// The chunk coordinate, along an axis, of x (chunks of size cs from org).
fn chunk_at(x: f32, org: f32, cs: f32) -> i64 {
    ((x - org) / cs).floor() as i64
}

/// Run i's level.
fn level(i: usize, nls: usize) -> usize {
    i.min(nls - 1)
}

/// The space of a probe of entry e at p in run i's grid; None: it isn't there, or the slot is free (at rings::FAR).
fn space_of(e: usize, p: [f32; 3], i: usize, nls: usize) -> Option<usize> {
    let here = p[0] < 0.5 * crate::rings::FAR.x && crate::rings::run_of(e, nls) == i;
    here.then_some(if i + 1 < nls { e / nls } else { 0 })
}

/// Adds `by` to the count of each probe the 8 links `par` lead to.
fn add_refs(par: &[i32], refs: &mut [u32], by: i32) {
    for &p in par {
        if p >= 0 {
            refs[p as usize] = refs[p as usize].wrapping_add_signed(by);
        }
    }
}

impl Space {
    fn chunk(&self, c: [i64; 3]) -> usize {
        let [x, y, z]: [usize; 3] = std::array::from_fn(|a| c[a].rem_euclid(self.cd[a] as i64) as usize);
        x + self.cd[0] * (y + self.cd[1] * z)
    }
}

impl LodGrid {
    fn count_unseen(&mut self) {
        self.n_unseen = self.act[..self.n_act].iter().filter(|&&k| self.seen[k as usize] == 0).count();
    }

    /// Puts probe k at p in space `of`, or out of the grid (None).
    fn place(&mut self, k: usize, p: [f32; 3], of: Option<usize>) {
        let [c, i] = std::mem::replace(&mut self.at[k], NO_CHUNK);
        if c != u32::MAX {
            let l = &mut self.spaces[self.of[k] as usize].chunks[c as usize];
            l.swap_remove(i as usize);
            if let Some(&m) = l.get(i as usize) {
                self.at[m as usize][1] = i;
            }
        }
        self.pos[k] = p;
        self.of[k] = of.map_or(NO_SPACE, |j| j as u8);
        if let Some(j) = of {
            let sp = &mut self.spaces[j];
            let c = sp.chunk(std::array::from_fn(|a| chunk_at(p[a], sp.org[a], sp.cs)));
            self.at[k] = [c as u32, sp.chunks[c].len() as u32];
            sp.chunks[c].push(k as u32);
        }
    }

    /// Probe k gets these parents; it counts for them (`refs`) once it is found active again. `hi`: the grids after this one,
    /// grid i.
    fn relink(&mut self, i: usize, hi: &mut [LodGrid], k: usize, idx: Option<[i32; 8]>) {
        let (on, of) = (std::mem::take(&mut self.counted[k]), self.of[k]);
        if self.par.is_none() && idx.is_some() {
            self.par = Some(vec![-1; 8 * self.pos.len()]);
        }
        let Some(par) = &mut self.par else { return };
        let p = &mut par[8 * k..8 * k + 8];
        if let Some(up) = self.spaces.get(of as usize).and_then(|s| s.up).filter(|_| on) {
            add_refs(p, &mut hi[up - i - 1].refs, -1);
        }
        p.copy_from_slice(&idx.unwrap_or([-1; 8]));
    }
}

/// What a run has due (`Lod::schedule`): the probes in new cells that wait for their first update (their slot, whether a
/// pixel reads them), and as list entries the slices of probes needed again.
#[derive(Default)]
struct Due {
    new: Vec<(u32, bool)>,
    pend: Vec<u32>,
}

/// The steps of a sweep: the directions of a stack's level-0 map (4 × 4 texels). On a level above, a step takes one texel of every
/// block of 4 × 4, which is a direction of the map two levels finer: so it looks at every part of what a probe sees.
pub const DIRS: u32 = 16;
/// Most of them a frame runs: a sweep takes LATENCY frames at least.
const SWEEP_DIRS: usize = (DIRS / LATENCY) as usize;

/// The updates every active probe gets, in one sweep after another: DIRS steps, each one texel of every DIRS of every
/// probe of the sweep (of the fine ones that nothing visible reads, a part: IDLE_SWEEPS), the runs in
/// the order they merge, coarse to fine. A step finds the slices whose light changed, by the texels it traces of them, and those run whole
/// among the sweep's, by the size of their change (`schedule`). A frame goes on from here as far as its work reaches.
#[derive(Clone, Copy, Default)]
struct Sweep {
    /// the direction, the run (its place in `Lod::order`) and its next probe
    dir: u32,
    at: usize,
    k: usize,
    /// sweeps so far
    n: u8,
    /// the frames the step before this one and this one began in, and the texels of each so far
    began: [u32; 2],
    done: [u64; 2],
}

impl Sweep {
    /// Frames since the step before this one passed the probes the sweep goes on with.
    fn age(&self, frame: u32) -> f32 {
        let at = (self.done[1] as f32 / self.done[0].max(1) as f32).min(1.0);
        (frame.wrapping_sub(self.began[1]) as f32 + (1.0 - at) * self.began[1].wrapping_sub(self.began[0]) as f32).max(1.0)
    }
}

/// Whether a probe that nothing visible reads runs in sweep `n`, by its phase: of every 2³ cells two in each.
fn idle_turn(phase: u8, n: u8) -> bool {
    (phase >> 4) % IDLE_SWEEPS == n % IDLE_SWEEPS
}

pub struct Lod {
    /// where the sweeps are, that of the probes something visible reads and that of the others (every probe while no marks are known); the
    /// runs in their order, parents before their children
    read: Sweep,
    sweep: Sweep,
    order: Vec<usize>,
    /// per run (rings.rs `runs`)
    pub grids: Vec<LodGrid>,
    /// levels per stack
    nls: usize,
    emitters: Vec<[f32; 4]>,
    s0: f32,
    epoch: i32,
    pub frame: u32,
    pub last_cam: Option<[f32; 3]>,
    last_r: f32,
    /// newest stamp in the latest readback (0 = none yet: everything counts as needed)
    pub ref_stamp: u32,
    /// the marks `seen` was built from (empty: build it from the next)
    marks: Vec<u32>,
    /// per run: the sub-unit (index within a probe) the moved texels go on from
    moved_at: Vec<u32>,
    /// ... and the place in that range its next part starts from ((phase, probe)), when it is larger than its share.
    moved_from: Vec<(u8, u32)>,
    /// `schedule`'s lists, kept for their room; whether its last frame counted every probe as needed
    due: Vec<Due>,
    all_need: bool,
    /// How many more lists follow the next one before anything else changes (`probe_job`): it looks through the `hot`
    /// probes for all of them, and picks their near fields as well, `near_next`, in the order they run (None: the next
    /// list is the first of its kind).
    pub ahead: usize,
    near_next: Option<std::collections::VecDeque<(f32, u32, u32)>>,
    /// The slices that waited in a frame's wake slot when last read back, per run and key: of each of the LATENCY frames a
    /// slice may wait for, apart, as a slice stays with its own until it runs.
    wake_dem: [Vec<[u32; KEYS]>; LATENCY as usize],
    /// What the sweeps find: the change per texel traced (cascade.wgsl wake_found), and the age (`Sweep::age`) of what they
    /// traced then; and for the lists not read back yet, their stamp, the sweeps' texels and that age.
    found: (f32, f32),
    swept: std::collections::VecDeque<(u32, u64, f32)>,
}

/// A moving object at one pose (ClipFields::moved): its bounding sphere (centre, radius) and its box (centre, unit
/// axes, half extents), both holding it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MovedPose {
    pub c: [f32; 3],
    pub r: f32,
    pub bc: [f32; 3],
    pub ax: [[f32; 3]; 3],
    pub h: [f32; 3],
    /// 1: it holds emitters (scenes/emitters.rs), whose light reaches texels whose rays miss it
    pub glows: u32,
}

/// Per-frame work: per run (rings.rs `runs`) a segment (offset, count) of (slice << 2 | needed << 1 | fresh) entries in `list` (slice
/// = probe · slices per probe + slice; level 0 has one per probe), then per run a segment of sub-unit entries
/// (sub-unit << 2 | needed << 1 | fresh; sub-unit = probe · sub-units per probe + sub-unit, of SUB_TEXELS texels),
/// then `dirs`, per run a segment of the sweep's entries and the texels of each (probe · (r² / texels) + direction, with the
/// same bits), then the level-0 irradiance entries (global index << 1), then the coarse probes (levels >= 1, global index << 1):
/// `near` those whose near field traces, and of the `near_irr` from the same offset on, all integrate.
/// `texels`: the cascade texels listed, and the wake lists' expected (their demand within the grants). `wake`: per
/// run the most slices its wake list runs this frame.
#[derive(Default, Debug, PartialEq)]
pub struct LodWork {
    pub texels: u64,
    /// the work given out, in texels, near fields and unused wake grants included: at most the budget, but for new
    /// cells beyond it
    pub work: u64,
    pub wake: Vec<u32>,
    /// the value shaders stamp into the contribution marks this frame
    pub stamp: u32,
    pub seg: Vec<(u32, u32)>,
    pub sub: Vec<(u32, u32)>,
    pub dirs: Vec<(u32, u32, u32)>,
    pub irr: (u32, u32),
    pub near: (u32, u32),
    pub near_irr: u32,
    pub list: Vec<u32>,
}

impl LodWork {
    /// No updates, for n runs: what a frame runs before the first list is there.
    pub fn none(n: usize) -> Self {
        Self { seg: vec![(0, 0); n], sub: vec![(0, 0); n], dirs: vec![(0, 0, 0); n], wake: vec![0; n], ..Default::default() }
    }
}

/// Active-set and list loops pass a checkpoint every this many probes.
const STEP: usize = 2048;
/// `mark_moved`'s, whose probes take longer
const MOVED_STEP: usize = 64;

/// What a level entry's space starts from.
pub struct SpaceInit {
    pub s: f32,
    pub dims: [usize; 3],
    pub min: [f32; 3],
    pub inner: Option<([f32; 3], [f32; 3])>,
}

/// A level's slots at the start.
pub struct SlotsInit<'a> {
    /// position, level entry; free ones at rings::FAR
    pub pos: &'a [[f32; 4]],
    /// 8 parent slots each (None: no parents)
    pub par: Option<Vec<i32>>,
    /// slices per probe
    pub upl: u32,
}

impl Lod {
    /// `entries` by level entry, `levels` by level.
    pub fn new(entries: &[SpaceInit], levels: &[SlotsInit]) -> Self {
        let nls = levels.len();
        let runs = crate::rings::runs(nls, entries.len() / nls);
        let space = |e: usize| {
            let en = &entries[e];
            let cd = en.dims.map(|d| d.div_ceil(CHUNK).max(1) + 2);
            Space {
                s: en.s,
                min: en.min,
                inner: en.inner,
                cs: en.s * CHUNK as f32,
                cd,
                org: en.min,
                chunks: vec![vec![]; cd[0] * cd[1] * cd[2]],
                up: crate::rings::parent_entry(e, nls, entries.len()).map(|p| crate::rings::run_of(p, nls)),
                shell: None,
            }
        };
        let grids: Vec<LodGrid> = runs
            .iter()
            .enumerate()
            .map(|(i, &first)| {
                let of = if first % nls + 1 < nls { (first..entries.len()).step_by(nls).collect() } else { vec![first] };
                let l = &levels[first % nls];
                let n = l.pos.len();
                let mut g = LodGrid {
                    spaces: of.into_iter().map(space).collect(),
                    of: vec![NO_SPACE; n],
                    at: vec![NO_CHUNK; n],
                    pos: vec![crate::rings::FAR.to_array(); n],
                    par: l.par.clone(),
                    act: vec![0; n],
                    n_act: 0,
                    act_stamp: vec![-9; n],
                    counted: vec![false; n],
                    refs: vec![0; n],
                    seen: vec![0; n],
                    was_need: vec![true; n],
                    n_unseen: 0,
                    upl: l.upl,
                    chg: vec![0; n],
                    near_at: vec![0; n],
                    near_forced: vec![0; n],
                    owed: Owed::new(n, 0),
                    ut: SLICE,
                    pend: vec![false; n],
                    new_cell: vec![false; n],
                    again: vec![-9; n],
                    phase: vec![0; n],
                    sub_pp: 0,
                    hot: vec![],
                    is_hot: vec![false; n],
                };
                for (k, p) in l.pos.iter().enumerate() {
                    let at = [p[0], p[1], p[2]];
                    if let Some(j) = space_of(p[3] as usize, at, i, nls) {
                        g.place(k, at, Some(j));
                        g.phase[k] = cell_phase(at, g.spaces[j].min, g.spaces[j].s);
                    } else if let Some(par) = &mut g.par {
                        par[8 * k..8 * k + 8].fill(-1);
                    }
                }
                g
            })
            .collect();
        let s0 = entries.first().map_or(1.0, |e| e.s);
        let n = grids.len();
        Self { read: Sweep::default(), sweep: Sweep::default(), order: (0..n).rev().collect(), grids, nls, emitters: vec![], s0, epoch: 0, frame: 0, last_cam: None, last_r: 0.0, ref_stamp: 0, marks: vec![], moved_at: vec![0; n], moved_from: vec![(0, 0); n], wake_dem: std::array::from_fn(|_| vec![[0; KEYS]; n]), found: (0.0, 1.0), swept: Default::default(), due: vec![], all_need: false, ahead: 0, near_next: None }
    }

    /// Every probe is in a new cell, as when a scene starts.
    pub fn all_new(&mut self) {
        for g in &mut self.grids {
            g.new_cell.iter_mut().zip(&g.of).for_each(|(new, &of)| *new = of != NO_SPACE);
        }
    }

    /// Probe rings: entry e's window moved to `min`.
    pub fn move_window(&mut self, e: usize, min: [f32; 3]) {
        self.space(e).min = min;
        self.last_cam = None;
        self.marks.clear();
    }

    /// Entry e's box whose probes only serve as linker parents (solver.rs inner_box).
    pub fn set_inner(&mut self, e: usize, inner: Option<([f32; 3], [f32; 3])>) {
        self.space(e).inner = inner;
    }

    fn space(&mut self, e: usize) -> &mut Space {
        let i = crate::rings::run_of(e, self.nls);
        &mut self.grids[i].spaces[if i + 1 < self.nls { e / self.nls } else { 0 }]
    }

    /// Probe rings: what changed of level l's slots (rings.rs PoolUpdate). The slots whose probes did (entry, position, normal),
    /// those whose parents did (`linked`), and of all of these the parents (`links`); the slots in `fresh` hold new probes,
    /// which start over (no stamps, never updated: they update as newly active).
    pub fn change(&mut self, l: usize, slots: &[(u32, u32, Vec3, Vec3)], fresh: &[(u32, bool)], linked: impl Iterator<Item = u32> + Clone, links: impl Fn(usize) -> Option<[i32; 8]>) {
        let nls = self.nls;
        let runs = if l + 1 < nls { l..l + 1 } else { l..self.grids.len() };
        for i in runs {
            let (lo, hi) = self.grids.split_at_mut(i + 1);
            let g = &mut lo[i];
            for &(k, e, p, _) in slots {
                let k = k as usize;
                let of = space_of(e as usize, p.to_array(), i, nls);
                g.relink(i, hi, k, links(k).filter(|_| of.is_some()));
                g.place(k, p.to_array(), of);
            }
            for k in linked.clone().map(|k| k as usize) {
                if g.of[k] != NO_SPACE {
                    g.relink(i, hi, k, links(k));
                    g.again[k] = self.epoch + 1; // (the next update_active's)
                }
            }
            for k in fresh.iter().map(|f| f.0 as usize) {
                let Some(sp) = g.spaces.get(g.of[k] as usize) else { continue };
                g.phase[k] = cell_phase(g.pos[k], sp.min, sp.s);
                g.act_stamp[k] = -9;
                g.seen[k] = 0;
                g.was_need[k] = true;
                g.chg[k] = 0;
                g.near_at[k] = 0;
                g.near_forced[k] = 0;
                g.owed.clear_all(k);
                g.pend[k] = false;
                g.new_cell[k] = true;
                g.again[k] = -9;
            }
        }
        self.last_cam = None;
        self.marks.clear();
    }

    /// Per entry its interval [start, end) and octahedral resolution r (solver.rs CascadeInfo), for `mark_moved`.
    pub fn set_shells(&mut self, sh: &[(f32, f32, u32)]) {
        let mut maps: Vec<(u32, Arc<Dirs>)> = vec![];
        for (e, &(start, end, r)) in sh.iter().enumerate() {
            let g = &mut self.grids[crate::rings::run_of(e, self.nls)];
            assert!(r * r / g.upl % SUB_TEXELS == 0, "r = {r}: a slice holds whole sub-units");
            let dirs = match maps.iter().find(|m| m.0 == r) {
                Some(m) => m.1.clone(),
                None => {
                    maps.push((r, Arc::new(Dirs::new(r))));
                    maps.last().unwrap().1.clone()
                }
            };
            g.sub_pp = r * r / SUB_TEXELS;
            g.ut = r * r / g.upl;
            g.owed = Owed::new(g.pos.len(), g.sub_pp as usize);
            self.space(e).shell = Some(Shell { start, end, r, dirs });
        }
    }

    /// The emitters that stand still (centre, radius): an object that moves in front of one changes the texels its light goes to.
    pub fn set_emitters(&mut self, e: Vec<[f32; 4]>) {
        self.emitters = e;
    }

    /// Moving objects this frame: per object its bounds at the last frame's pose and at this frame's (MovedPose). Every
    /// sub-unit of every active probe with a texel whose ray over its interval [start, end) can meet one (within
    /// MOVED_TOL: its sphere and its box), or that an emitter's light goes to which it holds or may hide, updates this frame (`schedule`), and so does the near field (inside its
    /// interval's start) of a probe it reaches. The seams a texel traces at its interval's
    /// ends (to its parents' starts, for its children) are a probe spacing long: a moving object there reaches the
    /// texel through the change rule, as a parent's change does. Call after `update_active`, before `schedule`.
    pub async fn mark_moved(&mut self, poses: &[MovedPose], pace: &Pace) {
        if poses.is_empty() {
            return;
        }
        let stamp = self.frame + 1;
        let epoch = self.epoch;
        let pi = std::f32::consts::PI;
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut near: Vec<&MovedPose> = vec![];
        // the directions about which a probe's texels update: an axis, the angle about it, whether only rays that meet the object count
        let mut cones: Vec<([f32; 3], f32, bool)> = vec![];
        let emitters = &self.emitters;
        let lit = !emitters.is_empty() || poses.iter().any(|m| m.glows != 0);
        let (nls, marked) = (self.nls, self.ref_stamp > 0 && !self.all_need);
        let spaces: Vec<(usize, usize)> = self.grids.iter().enumerate().flat_map(|(i, g)| (0..g.spaces.len()).map(move |j| (i, j))).collect();
        for (i, j) in spaces {
            let g = &mut self.grids[i];
            let sp = &g.spaces[j];
            let Some(sh) = &sp.shell else { continue };
            // (a fine probe that nothing visible reads waits for the sweep, or until something does)
            let idle = level(i, nls) < IDLE_LEVELS && marked;
            let words = g.owed.words;
            let all = u64::MAX >> (words as u32 * 64 - g.sub_pp);
            // chunks within reach of any sphere from the rays' ends (probes lie within their cells), each scanned once
            // (an interval's emitters: a little past its ends)
            let past = if lit { SPLAT_PAST } else { 0.0 };
            let (first, last) = (sh.start * (1.0 - past), sh.end * (1.0 + past));
            let splat = SPLAT / sh.r as f32;
            let reach = last + MOVED_TOL + sp.s;
            let base: [i64; 3] = std::array::from_fn(|a| chunk_at(sp.min[a], sp.org[a], sp.cs) - 1);
            let lo: [i64; 3] =
                std::array::from_fn(|a| poses.iter().map(|m| chunk_at(m.c[a] - m.r - reach, sp.org[a], sp.cs)).min().unwrap().max(base[a]));
            let hi: [i64; 3] = std::array::from_fn(|a| {
                poses.iter().map(|m| chunk_at(m.c[a] + m.r + reach, sp.org[a], sp.cs)).max().unwrap().min(base[a] + sp.cd[a] as i64 - 1)
            });
            for cz in lo[2]..=hi[2] {
                for cy in lo[1]..=hi[1] {
                    for cx in lo[0]..=hi[0] {
                        let ch = sp.chunk([cx, cy, cz]);
                        if sp.chunks[ch].is_empty() {
                            continue;
                        }
                        // the objects whose spheres come within reach of the chunk's box (its probes' positions round
                        // into it, so a little wider)
                        let c = [cx, cy, cz];
                        near.clear();
                        near.extend(poses.iter().filter(|m| {
                            let out: [f32; 3] = std::array::from_fn(|a| {
                                let lo = sp.org[a] + c[a] as f32 * sp.cs;
                                (lo - m.c[a]).max(m.c[a] - lo - sp.cs).max(0.0)
                            });
                            dot(out, out).sqrt() - m.r - MOVED_TOL < last + 0.01 * sp.cs
                        }));
                        if near.is_empty() {
                            continue;
                        }
                        pace.tick().await;
                        for (j, &k) in sp.chunks[ch].iter().enumerate() {
                            if j % MOVED_STEP == MOVED_STEP - 1 {
                                pace.tick().await;
                            }
                            let k = k as usize;
                            if g.act_stamp[k] != epoch || g.new_cell[k] || idle && g.seen[k] == 0 {
                                continue;
                            }
                            // A sub-unit still waiting from an earlier move traces with the objects where they are then:
                            // only the others need the tests below.
                            let mut open = g.owed.free(k);
                            for m in &near {
                                let rr = m.r + MOVED_TOL;
                                // the sphere's centre from the probe
                                let v = sub(m.c, g.pos[k]);
                                let d = dot(v, v).sqrt();
                                if d - rr >= last {
                                    continue;
                                }
                                // the probe in the box's frame, and the box grown by the tolerance
                                let o: [f32; 3] = std::array::from_fn(|a| dot(sub(g.pos[k], m.bc), m.ax[a]));
                                let he: [f32; 3] = std::array::from_fn(|a| m.h[a] + MOVED_TOL);
                                let out: [f32; 3] = std::array::from_fn(|a| (o[a].abs() - he[a]).max(0.0));
                                let box_d = dot(out, out).sqrt();
                                if box_d >= last {
                                    continue;
                                }
                                if (d - rr).max(box_d) < sh.start * (1.0 + past) {
                                    // within the probe's near field (cascade -1 of a coarse probe, near_field.wgsl)
                                    g.near_forced[k] = stamp;
                                    if d + rr < first {
                                        continue;
                                    }
                                }
                                if open == 0 {
                                    continue;
                                }
                                // the angle about the centre's direction within which a ray can pass within rr of it
                                let lim = if d > rr { (rr / d).asin() } else { pi };
                                let un = if d > 0.0 { [v[0] / d, v[1] / d, v[2] / d] } else { [0.0, 0.0, 1.0] };
                                let b = Bounds { v, rr2: rr * rr, o, he, ax: m.ax, start: sh.start, end: sh.end };
                                cones.clear();
                                cones.push(if m.glows != 0 { (un, (lim + splat).min(pi), false) } else { (un, lim, true) });
                                // the emitters it may hide from the probe
                                for e in emitters {
                                    let to = sub([e[0], e[1], e[2]], g.pos[k]);
                                    let far = dot(to, to).sqrt().max(1e-6);
                                    if far - e[3] >= last || far + e[3] < first || d - rr >= far + e[3] {
                                        continue;
                                    }
                                    let ue = to.map(|x| x / far);
                                    let wide = if far > e[3] { (e[3] / far).asin() } else { pi };
                                    if lim + wide >= pi || dot(ue, un) >= (lim + wide).cos() {
                                        cones.push((ue, (wide + splat).min(pi), false));
                                    }
                                }
                                for (&(un, lim, exact), i) in cones.iter().flat_map(|c| (0..words).map(move |i| (c, i))) {
                                    let (sl, cl) = lim.sin_cos();
                                    let may = sh.dirs.near(un, lim);
                                    // (sub_pp is a power of two: only an entry's single word is not whole)
                                    let rest = !g.owed.bits[k * words + i] & all & may.map_or(u64::MAX, |m| m[i]);
                                    let mut ahead = 0;
                                    ones(rest, |j| ahead |= (sh.dirs.cones[64 * i + j as usize].near(un, lim, sl, cl) as u64) << j);
                                    if ahead == 0 {
                                        continue;
                                    }
                                    // those with a ray that meets the sphere and the box over [start, end]
                                    let hit = if exact { ray8::meeting(ahead, &sh.dirs.runs[64 * i..], &b) } else { ahead };
                                    ones(hit, |j| {
                                        g.owed.add(k, 64 * i + j as usize);
                                        open -= 1;
                                        heat(&mut g.hot, &mut g.is_hot, k as u32);
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Recompute the active sets if the camera moved more than s0/4 (or R changed).
    pub async fn update_active(&mut self, cam: [f32; 3], r: f32, pace: &Pace) {
        let moved = self.last_cam.is_none_or(|c| {
            ((cam[0] - c[0]).powi(2) + (cam[1] - c[1]).powi(2) + (cam[2] - c[2]).powi(2)).sqrt() > 0.25 * self.s0
        });
        if !moved && r == self.last_r {
            return;
        }
        self.last_cam = Some(cam);
        self.last_r = r;
        self.epoch += 1;
        let e = self.epoch;
        // finer runs first: a probe is active within its level's range, and as a parent of an active one
        for i in 0..self.grids.len() {
            let (lo_g, hi_g) = self.grids.split_at_mut(i + 1);
            let g = &mut lo_g[i];
            let mut n = 0usize;
            for sp in &g.spaces {
                let mut up = sp.up.map(|p| &mut hi_g[p - i - 1].refs);
                // the level's range: R·2^L for its spacing level L (s = s0·2^L)
                let ri = r * sp.s / self.s0;
                let ra = ri + 3.0 * sp.s;
                let ra2 = ra * ra;
                for (j, &k) in sp.chunks.iter().flatten().enumerate() {
                    if j % STEP == STEP - 1 {
                        pace.tick().await;
                    }
                    let ku = k as usize;
                    let p = g.pos[ku];
                    let d2 = (p[0] - cam[0]).powi(2) + (p[1] - cam[1]).powi(2) + (p[2] - cam[2]).powi(2);
                    let linked = g.refs[ku] > 0;
                    let parent_only = |(lo, hi): ([f32; 3], [f32; 3])| (0..3).all(|a| p[a] > lo[a] && p[a] < hi[a]);
                    let active = linked || (d2 <= ra2 && !sp.inner.is_some_and(parent_only));
                    if active != g.counted[ku] {
                        g.counted[ku] = active;
                        if let (Some(par), Some(refs)) = (&g.par, &mut up) {
                            add_refs(&par[8 * ku..8 * ku + 8], refs, if active { 1 } else { -1 });
                        }
                    }
                    if active {
                        g.act[n] = k;
                        if g.act_stamp[ku] != e - 1 {
                            // newly active: it waits for the budget
                            g.pend[ku] = true;
                            heat(&mut g.hot, &mut g.is_hot, k);
                        }
                        g.act_stamp[ku] = e;
                        n += 1;
                    }
                }
            }
            g.n_act = n;
        }
        // Coarser runs first: a probe that merges into others runs only where one of them has light, or gets it this frame, or
        // where none are to be had (all -1);
        // until then it keeps what light it has, and one that has none is no probe to any lookup (ring_reset.wgsl), so
        // points there read the coarser levels. One whose light is from other parents than it has now, or from before one
        // of them started or was due again, is due again too: its light would else be of a part of them until the sweep comes by.
        for i in (0..self.grids.len()).rev() {
            pace.tick().await;
            let (lo, hi) = self.grids.split_at_mut(i + 1);
            let g = &mut lo[i];
            let mut n = 0;
            for j in 0..g.n_act {
                let k = g.act[j] as usize;
                let up = g.par.as_ref().zip(g.spaces.get(g.of[k] as usize).and_then(|s| s.up));
                let lit = up.is_none_or(|(par, up)| {
                    let (u, par) = (&hi[up - i - 1], &par[8 * k..8 * k + 8]);
                    par.iter().any(|&p| usize::try_from(p).is_ok_and(|p| !u.new_cell[p] || u.act_stamp[p] == e)) || par.iter().all(|&p| p == -1)
                });
                if lit {
                    g.act[n] = k as u32;
                    n += 1;
                    let turns = |(par, up): (&Vec<i32>, usize)| {
                        let u = &hi[up - i - 1];
                        par[8 * k..8 * k + 8].iter().filter_map(|&p| usize::try_from(p).ok()).any(|p| u.act_stamp[p] == e && (u.new_cell[p] && !g.new_cell[k] || u.again[p] == e))
                    };
                    if g.again[k] == e || up.is_some_and(turns) {
                        (g.again[k], g.pend[k]) = (e, true);
                        heat(&mut g.hot, &mut g.is_hot, k as u32);
                    }
                } else {
                    // (newly active when it has one)
                    g.act_stamp[k] = -9;
                }
            }
            g.n_act = n;
            g.count_unseen();
        }
    }

    /// Take the read-back marks (need_bits.wgsl, by global probe index: 2 need bits per probe, spread to linker parents;
    /// a changed bit per probe; the newest stamp). After them the wake slot's counters: per run the slices it
    /// queued (wake_dem). `bases`: per run its level's first probe.
    pub async fn apply_marks(&mut self, words: &[u32], bases: &[u32], n_probes: u32, pace: &Pace) {
        let (bits, rest) = words.split_at(mark_words(n_probes) as usize - 1);
        let (bits, changed) = bits.split_at(n_probes.div_ceil(16) as usize);
        self.ref_stamp = self.ref_stamp.max(rest[0]);
        // (the marks are those of the frame before the one that read them back with its counters)
        let (at, n) = (rest[0] + 1, self.grids.len());
        for (d, c) in self.wake_dem[(at % LATENCY) as usize].iter_mut().zip(rest[1..].chunks_exact(KEYS)) {
            d.copy_from_slice(c);
        }
        if let Some(&f) = rest.get(1 + n * KEYS) {
            while let Some(&(stamp, texels, age)) = self.swept.front().filter(|s| s.0 <= at) {
                if stamp == at && texels > 0 {
                    self.found = (f as f32 / FOUND_Q / texels as f32, age);
                }
                self.swept.pop_front();
            }
        }
        for (g, &b) in self.grids.iter_mut().zip(bases) {
            pace.tick().await;
            let end = b as usize + g.chg.len();
            for (w, &m) in changed.iter().enumerate().take(end.div_ceil(32)).skip(b as usize / 32) {
                let mut m = m;
                while m != 0 {
                    let i = 32 * w + m.trailing_zeros() as usize;
                    m &= m - 1;
                    if (b as usize..end).contains(&i) {
                        g.chg[i - b as usize] = self.ref_stamp;
                    }
                }
            }
        }
        // The hits of a probe's near field read the probes around it: finer ones, whose parent it is, and its neighbours,
        // which share parents with it. So a change goes up to the parents, finer levels first, and from there to all
        // coarse probes that merge them.
        let now = self.ref_stamp;
        for up in [true, false].into_iter().filter(|_| changed.iter().any(|&m| m != 0)) {
            for i in (0..self.grids.len()).filter(|&i| up || level(i, self.nls) != 0) {
                let (lo, hi) = self.grids.split_at_mut(i + 1);
                let c = &mut lo[i];
                let Some(par) = &c.par else { continue };
                for k in 0..c.chg.len() {
                    if k % STEP == STEP - 1 {
                        pace.tick().await;
                    }
                    // (up: from those that changed; down: to those that did not)
                    if (c.chg[k] == now) != up {
                        continue;
                    }
                    let Some(p) = c.spaces.get(c.of[k] as usize).and_then(|sp| sp.up) else { continue };
                    let p = &mut hi[p - i - 1].chg;
                    let mut par = par[k * 8..k * 8 + 8].iter().filter(|&&pk| pk >= 0).map(|&pk| pk as usize);
                    if up {
                        par.for_each(|pk| p[pk] = now);
                    } else if par.any(|pk| p[pk] == now) {
                        c.chg[k] = now;
                    }
                }
            }
        }
        if self.marks == bits {
            return;
        }
        self.marks.clear();
        self.marks.extend_from_slice(bits);
        for (g, &b) in self.grids.iter_mut().zip(bases) {
            pace.tick().await;
            g.seen.fill(0);
            let (b, n) = (b as usize, g.seen.len());
            for w in b / 16..(b + n).div_ceil(16) {
                let mut m = bits[w];
                while m != 0 {
                    let i = m.trailing_zeros() as usize / 2;
                    if let Some(s) = (16 * w + i).checked_sub(b).and_then(|k| g.seen.get_mut(k)) {
                        *s = (m >> (2 * i)) as u8 & 3;
                    }
                    m &= !(3 << (2 * i));
                }
            }
        }
        for i in 0..self.grids.len() {
            let (lo, hi) = self.grids.split_at_mut(i + 1);
            let c = &lo[i];
            let Some(par) = &c.par else { continue };
            pace.tick().await;
            for (k, (&s, &of)) in c.seen.iter().zip(&c.of).enumerate() {
                let Some(up) = c.spaces.get(of as usize).and_then(|sp| sp.up).filter(|_| s != 0) else { continue };
                for &pk in &par[k * 8..k * 8 + 8] {
                    if pk >= 0 {
                        hi[up - i - 1].seen[pk as usize] |= s;
                    }
                }
            }
        }
        for g in &mut self.grids {
            pace.tick().await;
            for (k, (&s, &was)) in g.seen.iter().zip(&g.was_need).enumerate() {
                if (s != 0) != was && g.act_stamp[k] == self.epoch {
                    heat(&mut g.hot, &mut g.is_hot, k as u32);
                }
            }
            g.count_unseen();
        }
    }

    /// This frame's near fields of the coarse probes (global index << 1): those to trace and their count, those in
    /// `new` (new cells whose probes run in this frame) and up to `most` in all, then probes that only integrate: those a moving object reached (their buried
    /// state follows it), and all of them without change marks (`marked` false), which queue them on the GPU otherwise.
    async fn near_fields(&mut self, stamp: u32, marked: bool, new: &[(usize, u32)], bases: &[u32], most: usize, pace: &Pace) -> (Vec<u32>, u32) {
        let (nls, known) = (self.nls, marked && self.ref_stamp > 0);
        let mut list = vec![];
        for &(i, k) in new.iter().filter(|n| level(n.0, nls) != 0) {
            self.grids[i].near_at[k as usize] = stamp;
            list.push((bases[i] + k) << 1);
        }
        // (what an earlier list picked stands: no marks or moves since)
        let next = self.near_next.take();
        let picked = next.is_some();
        // the candidates beside those in new cells: their age in periods, run, probe
        let mut due: Vec<(f32, u32, u32)> = vec![];
        for (i, g) in self.grids.iter_mut().enumerate().filter(|(i, _)| !picked && level(*i, nls) != 0) {
            let p = near_period(level(i, nls));
            for j in 0..g.n_act {
                if j % STEP == STEP - 1 {
                    pace.tick().await;
                }
                let k = g.act[j] as usize;
                if g.new_cell[k] || g.near_at[k] == stamp {
                    continue;
                }
                // out of date once its light or that around it changed (its hits read the light as the frame before left
                // it) or a moving object reached it: due LATENCY frames after its last trace. Its period, by which it is
                // overdue, is its level's, longer where no visible pixel reads it
                let sn = g.seen[k];
                let slow = if !known || sn & 1 != 0 { 1 } else if sn != 0 { 2 } else { 4 };
                let wait = stamp - g.near_at[k];
                if wait >= LATENCY && (!marked || g.chg[k] >= g.near_at[k] || g.near_forced[k] > g.near_at[k]) {
                    due.push((wait as f32 / (p * slow) as f32, i as u32, k as u32));
                }
            }
        }
        if !picked && std::env::var_os("LOD_DEBUG").is_some() {
            eprintln!("NEARDUE {}", due.len()); // TEST
        }
        // the longest overdue first
        let room = most.saturating_sub(list.len());
        let mut next = next.unwrap_or_else(|| {
            let by_age = |a: &(f32, u32, u32), b: &(f32, u32, u32)| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2)));
            let all = room.saturating_add(self.ahead.saturating_mul(most));
            if due.len() > all {
                if all > 0 {
                    due.select_nth_unstable_by(all - 1, by_age);
                }
                due.truncate(all);
            }
            if self.ahead > 0 {
                due.sort_unstable_by(by_age);
            }
            due.into()
        });
        for (_, i, k) in next.drain(..room.min(next.len())) {
            self.grids[i as usize].near_at[k as usize] = stamp;
            list.push((bases[i as usize] + k) << 1);
        }
        self.near_next = (self.ahead > 0).then_some(next);
        let traced = list.len() as u32;
        for (i, g) in self.grids.iter().enumerate().filter(|(i, _)| (!picked || !marked) && level(*i, nls) != 0) {
            for &k in &g.act[..g.n_act] {
                if (!marked || g.near_forced[k as usize] == stamp) && g.near_at[k as usize] != stamp && !g.new_cell[k as usize] {
                    list.push((bases[i] + k) << 1);
                }
            }
        }
        (list, traced)
    }

    /// This frame's work list. `bases[i]` = global index of the first probe of run i's level.
    /// `marked`: the shaders mark what is read and what changed (settings lodVis), without which every probe counts as
    /// needed. `budget`: the frame's work, in cascade texels (a near-field probe counts as NEAR_COST of them), new cells,
    /// moved texels and the wake lists included (None: SWEEP_DIRS of the sweep's directions, everything else uncut).
    pub async fn schedule(&mut self, marked: bool, bases: &[u32], budget: Option<u64>, pace: &Pace) -> LodWork {
        let frame = self.frame;
        self.frame = self.frame.wrapping_add(1);
        let stamp = frame + 1;
        let n = self.grids.len();
        let nls = self.nls;
        let cap = budget.unwrap_or(u64::MAX);
        let share = |x: u64, num: u64, den: u64| (x as u128 * num as u128 / den.max(1) as u128) as u64;
        let again = self.near_next.is_some();
        // Per entry: the probes in new cells and the slices of those needed again, and which probes'
        // `owed` sub-units count, all from the `hot` probes: so a frame looks at what changed and at what it runs.
        let mut due = std::mem::take(&mut self.due);
        due.resize_with(n, Due::default);
        let all_need = !marked || self.ref_stamp == 0;
        let turned = std::mem::replace(&mut self.all_need, all_need) != all_need;
        let epoch = self.epoch;
        // (whether a pixel reads the probe, whether a pixel or a hit does)
        let need_of = |seen: u8| (all_need || seen & 1 != 0, all_need || seen != 0);
        for (g, d) in self.grids.iter_mut().zip(&mut due) {
            if !again {
                (d.new.clear(), d.pend.clear());
            }
            if turned {
                g.act[..g.n_act].iter().for_each(|&k| heat(&mut g.hot, &mut g.is_hot, k));
            }
            // (those still waiting stay; one no longer active comes back when it is again)
            let mut hot = std::mem::take(&mut g.hot);
            let mut stay = if again { hot.len() } else { 0 };
            for j in stay..hot.len() {
                if j % STEP == STEP - 1 {
                    pace.tick().await;
                }
                let ku = hot[j];
                let k = ku as usize;
                g.is_hot[k] = false;
                if g.act_stamp[k] != epoch {
                    g.owed.set_counted(k, false);
                    continue;
                }
                let (direct, need) = need_of(g.seen[k]);
                // (one that nothing reads any more waits for the sweep instead)
                g.pend[k] = need && (g.pend[k] || !g.was_need[k]);
                g.was_need[k] = need;
                let flags = (direct as u32) << 1;
                let units = ku * g.upl..(ku + 1) * g.upl;
                let mut owes = false;
                if g.new_cell[k] {
                    g.owed.clear_all(k);
                    g.owed.set_counted(k, false);
                    d.new.push((ku, direct));
                } else {
                    owes = g.owed.set_counted(k, true);
                    if g.pend[k] {
                        // the whole probe waits for the budget
                        d.pend.extend(units.map(|u| u << 2 | flags));
                    }
                }
                g.is_hot[k] = g.pend[k] || owes || g.new_cell[k];
                if g.is_hot[k] {
                    hot[stay] = ku;
                    stay += 1;
                }
            }
            hot.truncate(stay);
            g.hot = hot;
        }
        pace.tick().await;
        let mut slices: Vec<Vec<u32>> = vec![vec![]; n];
        let mut subs: Vec<Vec<u32>> = vec![vec![]; n];
        // new cells: a finer level's only once no coarser one's wait, which they merge; one probe at least
        let (mut used, mut now) = (0u64, vec![]);
        let mut room = share(cap, NEW_SHARE.0, NEW_SHARE.1);
        for i in (0..n).rev() {
            let g = &mut self.grids[i];
            let c = g.upl as u64 * g.ut as u64;
            let cost = c + if level(i, nls) != 0 { NEAR_COST } else { 0 };
            let fit = ((room / cost) as usize).max(now.is_empty() as usize).min(due[i].new.len());
            for (ku, direct) in due[i].new.drain(..fit) {
                let k = ku as usize;
                g.new_cell[k] = false;
                g.pend[k] &= g.again[k] == epoch; // (it runs now, and once more after a parent that waits)
                slices[i].extend((ku * g.upl..(ku + 1) * g.upl).map(|u| u << 2 | (direct as u32) << 1 | 1));
                now.push((i, ku));
            }
            used += fit as u64 * c;
            room = room.saturating_sub(fit as u64 * cost);
            if !due[i].new.is_empty() {
                break;
            }
        }
        let waiting = due.iter().any(|d| !d.new.is_empty());
        let (near_list, near_n) = self.near_fields(stamp, marked, &now, bases, (share(cap, std::env::var("NF").ok().and_then(|v| v.parse().ok()).unwrap_or(1), NEAR_SHARE.1) / NEAR_COST) as usize, pace).await;
        // (the others' shares are of what the near fields leave, so together they can't take all of it)
        let near_work = near_n as u64 * NEAR_COST;
        let cap = cap.saturating_sub(near_work);
        // The moved sub-units, by their index within the probe (a direction range, the same of every probe), from the
        // entry's cursor on: at most a lag's part of a probe's, and of the entries' MOVED_SHARE of the frame.
        let lag: Vec<u64> = (0..n).map(|i| ((1u32 << level(i, nls).min(5)) / 4).clamp(1, MOVED_LAG) as u64).collect();
        let owed: Vec<u64> = self.grids.iter().map(|g| g.owed.count.iter().map(|&c| c as u64).sum()).collect();
        let want: Vec<u64> = (0..n).map(|i| (owed[i] * SUB_TEXELS as u64).div_ceil(lag[i])).collect();
        let all: u64 = want.iter().sum();
        let room = if budget.is_none() { all } else { all.min(share(cap, MOVED_SHARE.0, MOVED_SHARE.1)) };
        // (what the entries don't want of that share lets a range larger than its entry's part of it run whole)
        let mut spare = if budget.is_none() { u64::MAX / 2 } else { share(cap, MOVED_SHARE.0, MOVED_SHARE.1) - room };
        for i in 0..n {
            let g = &self.grids[i];
            if owed[i] == 0 {
                continue;
            }
            let (spp, words) = (g.sub_pp, g.owed.words);
            let count = |b: u32| g.owed.count[(b % spp) as usize] as u64 * SUB_TEXELS as u64;
            let (most, give) = ((spp as u64).div_ceil(lag[i]) as u32, share(want[i], room, all));
            let (c0, mut m, mut t) = (self.moved_at[i] % spp, 0, 0);
            while m < most && t + count(c0 + m) <= give + if m == 0 { spare } else { 0 } {
                t += count(c0 + m);
                m += 1;
            }
            if m == 0 {
                // a range too large for its share: a part of it, its probes in the order of their cells' phases
                let (w, bit, fit) = (c0 as usize / 64, 1u64 << (c0 % 64), ((give + spare) / SUB_TEXELS as u64).max(1) as usize);
                let mut part: Vec<(u8, u32)> = g.hot.iter().filter(|&&k| g.owed.bits[k as usize * words + w] & bit != 0 && !g.new_cell[k as usize]).map(|&k| (g.phase[k as usize], k)).filter(|&p| p >= self.moved_from[i]).collect();
                pace.tick().await;
                (self.moved_at[i], self.moved_from[i]) = if part.len() > fit { (c0, *part.select_nth_unstable(fit).1) } else { ((c0 + 1) % spp, (0, 0)) };
                part.truncate(fit);
                subs[i].extend(part.iter().map(|&(_, k)| (k * spp + c0) << 2 | (need_of(g.seen[k as usize]).0 as u32) << 1));
                t = part.len() as u64 * SUB_TEXELS as u64;
                spare = spare.saturating_sub(t.saturating_sub(give));
                used += t;
                continue;
            }
            spare = spare.saturating_sub(t.saturating_sub(give));
            let mut mask = vec![0u64; words];
            for b in (c0..c0 + m).map(|b| b % spp) {
                mask[b as usize / 64] |= 1 << (b % 64);
            }
            for (j, &ku) in g.hot.iter().enumerate() {
                if j % STEP == STEP - 1 {
                    pace.tick().await;
                }
                let k = ku as usize;
                if g.new_cell[k] {
                    continue;
                }
                let flags = (need_of(g.seen[k]).0 as u32) << 1;
                for (w, (&x, &m)) in g.owed.bits[k * words..(k + 1) * words].iter().zip(&mask).enumerate() {
                    ones(x & m, |b| subs[i].push((ku * spp + 64 * w as u32 + b) << 2 | flags));
                }
            }
            (self.moved_at[i], self.moved_from[i]) = ((c0 + m) % spp, (0, 0));
            used += t;
        }
        let idle = |i: usize| level(i, nls) < IDLE_LEVELS && !all_need;
        let (mut read, mut rest) = (0u64, 0u64);
        for (i, g) in self.grids.iter().enumerate() {
            let c = (g.upl * g.ut) as u64;
            let unseen = if all_need { g.n_act } else { g.n_unseen };
            read += (g.n_act - unseen) as u64 * c;
            rest += (if idle(i) { unseen / IDLE_SWEEPS as usize } else { unseen }) as u64 * c;
        }
        // (a sweep takes LATENCY frames at least)
        let (most_read, most_rest) = (read.div_ceil(LATENCY as u64), rest.div_ceil(LATENCY as u64));
        // what waits in the wake lists, by key, in texels
        let dem: Vec<[u64; KEYS]> = self.wake_dem[(stamp % LATENCY) as usize].iter().zip(&self.grids).map(|(d, g)| d.map(|d| d as u64 * g.ut as u64)).collect();
        let keys: [u64; KEYS] = std::array::from_fn(|k| dem.iter().map(|d| d[k]).sum());
        let want = keys.iter().sum::<u64>() + most_read + most_rest;
        // probes needed again: as many whole probes as fit beside what the wake lists and the sweeps want, in half of the rest at least
        // (the sweep runs those that wait as well), coarse levels first: the finer merge what these find
        let left = cap.saturating_sub(used);
        let mut room = left - want.min(left / 2);
        for i in (0..n).rev() {
            let (lo, hi) = self.grids.split_at_mut(i + 1);
            let g = &mut lo[i];
            let c = g.upl as u64 * g.ut as u64;
            let upl = g.upl as usize;
            let l = &mut due[i].pend;
            // (those of a parent that waits for its first update come after it)
            let mut later = vec![];
            if let Some(par) = g.par.as_ref().filter(|_| waiting) {
                l.retain(|&e| {
                    let k = ((e >> 2) / g.upl) as usize;
                    let up = g.spaces.get(g.of[k] as usize).and_then(|s| s.up);
                    let waits = up.is_some_and(|up| par[8 * k..8 * k + 8].iter().any(|&p| usize::try_from(p).is_ok_and(|p| hi[up - i - 1].new_cell[p])));
                    if waits {
                        later.push(e);
                    }
                    !waits
                });
            }
            let take = (l.len() / upl).min((room / c) as usize);
            if take * upl < l.len() {
                spread(l, |e| g.phase[((e >> 2) / g.upl) as usize]);
            }
            for &e in &l[..take * upl] {
                g.pend[((e >> 2) / g.upl) as usize] = false;
            }
            slices[i].extend(l.drain(..take * upl));
            l.append(&mut later);
            used += take as u64 * c;
            room -= take as u64 * c;
        }
        // What is left goes to where a texel brings the most change: the slices that wait, by the size of theirs, and the
        // sweeps among them, by what they find per texel. That was found after some frames in which the light could
        // change; it grows with the frames since, and among equals the sweeps go first, as they find as well (a sweep that found nothing knows that nothing changed by CHANGE_REL).
        let age = if read < rest { self.sweep.age(frame) } else { self.read.age(frame) };
        let bid = self.found.0.max(CHANGE_REL) * age / self.found.1;
        let ahead = (0..KEYS).find(|&k| CHANGE_REL * (1 << (k / 2)) as f32 > bid).unwrap_or(KEYS);
        let mut wake = vec![0u64; n];
        let mut left = cap.saturating_sub(used);
        // (the key only part of fits is shared in proportion to the runs' demand)
        let mut grant = |some: std::ops::Range<usize>, left: &mut u64| {
            for k in some.rev() {
                let give = keys[k].min(*left);
                for (w, d) in wake.iter_mut().zip(&dem) {
                    *w += share(d[k], give, keys[k]);
                }
                *left -= give;
            }
        };
        // TEST: SHARE eighths kept for the sweeps; BID=1: more by their bid
        let ev = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (kept, ahead) = ((most_read + most_rest).min(share(left, ev("SHARE", 4), 8)), if ev("BID", 0) == 1 { ahead } else { 0 });
        left -= kept;
        grant(ahead..KEYS, &mut left);
        let part = (left + kept).min(most_read + most_rest);
        left = left + kept - part;
        grant(0..ahead, &mut left);
        let mut wake: Vec<u64> = wake.iter().zip(&self.grids).map(|(&w, g)| w / g.ut as u64).collect();
        let mut texels: u64 = self.grids.iter().zip(&wake).map(|(g, &w)| w * g.ut as u64).sum();
        used += texels;
        // the sweeps: each from where it is, as far as what is left goes, the read probes' with what the other leaves of it
        let first = most_read.min(share(part, ev("RS", READ_SHARE.0), READ_SHARE.1).max(share(part, read, read + rest)));
        let kept_read = most_read.min(part - most_rest.min(part - first));
        let mut dirs: Vec<(u32, Vec<u32>)> = vec![(0, vec![]); n];
        let (mut passed, mut swept) = (0usize, 0u64);
        for (sw, reads) in [(&mut self.sweep, false), (&mut self.read, true)] {
            if reads && read == 0 {
                break;
            }
            let left = cap.saturating_sub(used + if reads { 0 } else { kept_read });
            let mut spent = 0u64;
            for _ in 0..SWEEP_DIRS * n {
                let i = self.order[sw.at];
                let g = &self.grids[i];
                let rr = g.upl * g.ut;
                let t = rr / DIRS;
                let end = g.pos.len();
                while sw.k < end && spent + t as u64 <= left {
                    let k = sw.k;
                    sw.k += 1;
                    passed += 1;
                    if passed % STEP == 0 {
                        pace.tick().await;
                    }
                    if g.act_stamp[k] != epoch || g.new_cell[k] || (!all_need && g.seen[k] != 0) != reads || !reads && idle(i) && !idle_turn(g.phase[k], sw.n) {
                        continue;
                    }
                    let flags = (need_of(g.seen[k]).0 as u32) << 1;
                    dirs[i].1.push((k as u32 * DIRS + sw.dir) << 2 | flags);
                    spent += t as u64;
                    sw.done[1] += t as u64;
                }
                dirs[i].0 = t;
                if sw.k < end {
                    break;
                }
                sw.k = 0;
                sw.at += 1;
                if sw.at == n {
                    sw.at = 0;
                    sw.dir = (sw.dir + 1) % DIRS;
                    sw.n = sw.n.wrapping_add((sw.dir == 0) as u8);
                    (sw.began, sw.done) = ([sw.began[1], frame], [sw.done[1], 0]);
                }
            }
            used += spent;
            swept += spent;
        }
        if marked {
            self.swept.push_back((stamp, swept, age));
        }
        // a slice that runs covers its sub-units
        for (g, l) in self.grids.iter_mut().zip(&slices) {
            pace.tick().await;
            let sps = (g.sub_pp / g.upl) as usize;
            for u in l.iter().map(|e| e >> 2).filter(|_| sps > 0) {
                g.owed.clear((u / g.upl) as usize, (u % g.upl) as usize * sps, sps);
            }
        }
        // what budget is left goes to the wake grants (a slot can hold more than the last one read back), up to every
        // slice of the entry
        for i in 0..n {
            let g = &self.grids[i];
            let all = g.pos.len() as u64 * g.upl as u64;
            let more = (cap.saturating_sub(used) / g.ut.max(1) as u64).min(all.saturating_sub(wake[i]));
            used += more * g.ut as u64;
            wake[i] += more;
        }
        let mut list = Vec::with_capacity(2 * slices.iter().map(Vec::len).sum::<usize>());
        let mut seg = Vec::with_capacity(n);
        for l in &slices {
            seg.push((list.len() as u32, l.len() as u32));
            list.extend_from_slice(l);
            texels += l.len() as u64 * self.grids[seg.len() - 1].ut as u64;
        }
        let mut sub = Vec::with_capacity(n);
        for (g, l) in self.grids.iter_mut().zip(&mut subs) {
            // (a sub-unit whose slice runs is covered by it)
            l.retain(|&e| {
                let (k, b) = (((e >> 2) / g.sub_pp) as usize, ((e >> 2) % g.sub_pp) as usize);
                let owes = g.owed.range(k, b, 1) != 0;
                g.owed.clear(k, b, 1);
                owes
            });
            sub.push((list.len() as u32, l.len() as u32));
            list.extend_from_slice(l);
            texels += l.len() as u64 * SUB_TEXELS as u64;
        }
        let mut dir_seg = Vec::with_capacity(n);
        for (t, l) in &dirs {
            dir_seg.push((list.len() as u32, l.len() as u32, *t));
            list.extend_from_slice(l);
            texels += l.len() as u64 * *t as u64;
        }
        let irr0 = list.len() as u32;
        for i in (0..n).filter(|&i| level(i, nls) == 0) {
            for &e in &slices[i] {
                list.push((bases[i] + (e >> 2)) << 1);
            }
            list.extend(dirs[i].1.iter().map(|&e| (bases[i] + (e >> 2) / DIRS) << 1));
            // a probe's sub-units are consecutive: one entry per probe
            let spp = self.grids[i].sub_pp.max(1);
            let mut last = u32::MAX;
            for &e in &subs[i] {
                let k = (e >> 2) / spp;
                if k != last {
                    list.push((bases[i] + k) << 1);
                    last = k;
                }
            }
        }
        let irr = (irr0, list.len() as u32 - irr0);
        let near0 = list.len() as u32;
        list.extend(near_list);
        let near = (near0, near_n);
        let near_irr = list.len() as u32 - near0;
        self.due = due;
        let wake = wake.iter().map(|&w| w.min(u32::MAX as u64) as u32).collect();
        LodWork { texels, work: used + near_work, wake, stamp, seg, sub, dirs: dir_seg, irr, near, near_irr, list }
    }

    pub fn reset(&mut self) {
        self.last_cam = None;
    }

    /// Run i's active probes, by their slots (probe-age overlay).
    pub fn active(&self, i: usize) -> &[u32] {
        let g = &self.grids[i];
        &g.act[..g.n_act]
    }
}

/// Words of the marks need_bits.wgsl writes for n probes: the need bits, 16 probes to a word, the changed bits,
/// 32 to a word, then the newest stamp.
pub fn mark_words(n: u32) -> u32 {
    n.div_ceil(16) + n.div_ceil(32) + 1
}

/// Ring of staging buffers that read the contribution marks back without stalling (a copy is skipped while every
/// slot is in flight).
pub struct NeedReadback {
    slots: Vec<(wgpu::Buffer, Arc<AtomicU8>)>,
    /// bytes of marks, then of extra words (copy_extra) after them
    size: u64,
    extra: u64,
    /// copy this frame (set by the solver when contribution scheduling is on)
    pub want: bool,
}

const FREE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;

impl NeedReadback {
    /// `n` mark words (the last the newest stamp), then `extra` words (copy_extra).
    pub fn new(device: &wgpu::Device, n: u32, extra: u32) -> Self {
        let (size, extra) = (n as u64 * 4, extra as u64 * 4);
        let slots = (0..3)
            .map(|_| {
                let b = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("probe need readback"),
                    size: (size + extra).max(16),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (b, Arc::new(AtomicU8::new(FREE)))
            })
            .collect();
        Self { slots, size, extra, want: false }
    }

    /// The slot this frame's marks can go to, if any is free and they are wanted.
    pub fn free(&self) -> Option<usize> {
        self.slots.iter().position(|(_, st)| st.load(Ordering::Acquire) == FREE).filter(|_| self.want)
    }

    /// Copy the marks from `src` into free slot `s` (its extra words cleared, for copy_extra).
    pub fn copy(&self, enc: &mut wgpu::CommandEncoder, s: usize, src: &wgpu::Buffer) {
        let (b, st) = &self.slots[s];
        if self.size > 0 {
            enc.copy_buffer_to_buffer(src, 0, b, 0, self.size);
        }
        if self.extra > 0 {
            enc.clear_buffer(b, self.size, Some(self.extra));
        }
        st.store(COPIED, Ordering::Release);
    }

    /// Copy `len` bytes from `src` at `offset` into the extra words (at byte `at` of them) of the slot `copy` returned,
    /// later in the same encoder.
    pub fn copy_extra(&self, enc: &mut wgpu::CommandEncoder, slot: usize, src: &wgpu::Buffer, offset: u64, at: u64, len: u64) {
        assert!(at + len <= self.extra);
        enc.copy_buffer_to_buffer(src, offset, &self.slots[slot].0, self.size + at, len);
    }

    pub fn after_submit(&mut self) {
        for (b, st) in &self.slots {
            if st.load(Ordering::Acquire) == COPIED {
                st.store(MAPPING, Ordering::Release);
                let st = st.clone();
                b.slice(..).map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { MAPPED } else { FREE }, Ordering::Release));
            }
        }
    }

    /// The newest mapped marks (by their newest stamp), with the extra words after them, if any (older mapped slots
    /// are released).
    pub fn take(&mut self) -> Option<Vec<u32>> {
        let mut out = None;
        for (b, st) in &self.slots {
            if st.load(Ordering::Acquire) != MAPPED {
                continue;
            }
            if let Ok(v) = b.slice(..).get_mapped_range() {
                let s: Vec<u32> = bytemuck::cast_slice(&v).to_vec();
                let newest = self.size as usize / 4 - 1;
                if out.as_ref().is_none_or(|o: &Vec<u32>| s[newest] > o[newest]) {
                    out = Some(s);
                }
            }
            b.unmap();
            st.store(FREE, Ordering::Release);
        }
        out
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use bevy::tasks::block_on as now;

    /// Slices tile every probe exactly, and the cascade shader's slice size and workgroup match SLICE (a slice's
    /// change test is one workgroup's reduction).
    #[test]
    fn slices_tile_probes_and_match_the_shader() {
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders/cascade.wgsl")).unwrap() + &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders/common.wgsl")).unwrap();
        for l in [format!("const SIZES: u32 = {SIZES}u;"), format!("const DIRS: u32 = {DIRS}u;"), format!("const FOUND_Q: f32 = {FOUND_Q:.0}.;"), format!("const CHANGE_REL: f32 = {};", CHANGE_REL.to_string().trim_start_matches('0'))] {
            assert!(src.contains(&l), "{l}");
        }
        for r in [4u32, 8, 16, 32, 64] {
            assert_eq!(units_per_probe(r) * unit_texels(r), r * r, "r = {r}");
            assert_eq!(SLICE % unit_texels(r), 0, "r = {r}: a workgroup holds whole slices");
        }
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders/cascade.wgsl")).unwrap();
        assert!(src.contains(&format!("const SLICE: u32 = {SLICE}u;")));
        assert!(src.contains(&format!("@compute @workgroup_size({SLICE})")));
        for r in [4u32, 8, 16, 32, 64] {
            assert!(DIRS % units_per_probe(r).min(DIRS) == 0 && units_per_probe(r) >= r / 4, "r = {r}: whole directions a slice, or whole slices a direction");
        }
    }

    /// One stack of two levels: 10 level-0 probes (r 4, one slice each) and 5 level-1 probes (r 8, two slices).
    /// `n` slices waiting in one key
    fn dem(key: usize, n: u32) -> [u32; KEYS] {
        let mut d = [0; KEYS];
        d[key] = n;
        d
    }

    pub fn two_levels() -> Lod {
        let p0: Vec<[f32; 4]> = (0..10).map(|k| [0.05 + 0.1 * (k % 4) as f32, 0.05, 0.05, 1.0]).collect();
        let p1: Vec<[f32; 4]> = (0..5).map(|k| [0.1 + 0.2 * (k % 2) as f32, 0.1, 0.1, 1.0]).collect();
        let levels = [(0.1, p0.as_slice(), [4, 4, 4], units_per_probe(4)), (0.2, p1.as_slice(), [2, 2, 2], units_per_probe(8))];
        let mut lod = one_stack(&levels);
        lod.set_shells(&[(0.0, 0.2, 4), (0.2, 0.6, 8)]);
        now(lod.update_active([0.0; 3], 10.0, &Pace::free()));
        lod
    }

    /// A stack of these levels (spacing, positions, window, slices per probe) about the origin, without links.
    fn one_stack(levels: &[(f32, &[[f32; 4]], [usize; 3], u32)]) -> Lod {
        let entries: Vec<SpaceInit> = levels.iter().map(|&(s, _, dims, _)| SpaceInit { s, dims, min: [0.0; 3], inner: None }).collect();
        let pos: Vec<Vec<[f32; 4]>> = levels.iter().enumerate().map(|(e, l)| l.1.iter().map(|p| [p[0], p[1], p[2], e as f32]).collect()).collect();
        Lod::new(&entries, &pos.iter().zip(levels).map(|(pos, l)| SlotsInit { pos, par: None, upl: l.3 }).collect::<Vec<_>>())
    }

    /// Level e's window of that stack moves to `min`, and these of its slots (position, normal) change.
    fn reset_entry(lod: &mut Lod, e: usize, min: [f32; 3], slots: &[(u32, Vec3, Vec3)], fresh: &[(u32, bool)]) {
        let slots: Vec<_> = slots.iter().map(|&(k, p, n)| (k, e as u32, p, n)).collect();
        let par = lod.grids[e].par.clone();
        lod.move_window(e, min);
        lod.change(e, &slots, fresh, std::iter::empty(), |k| Some(par.as_ref()?[8 * k..8 * k + 8].try_into().unwrap()));
    }

    /// `schedule` looks at every probe
    fn heat_all(lod: &mut Lod) {
        for g in &mut lod.grids {
            (0..g.pos.len() as u32).for_each(|k| heat(&mut g.hot, &mut g.is_hot, k));
        }
    }

    /// A probe the marks newly name runs as a whole on the next frame, wherever the sweep is.
    #[test]
    fn a_probe_needed_again_runs_next() {
        let mut lod = two_levels();
        now(lod.schedule(true, &[0, 10], None, &Pace::free()));
        for (n, k) in (0..30).map(|n| (n, n * 3 % 10)) {
            now(lod.apply_marks(&[1 << (2 * k), 0, 5 + n, 0, 0], &[0, 10], 15, &Pace::free()));
            let w = now(lod.schedule(true, &[0, 10], None, &Pace::free()));
            let ran: Vec<u32> = w.list[..w.seg[0].1 as usize].iter().map(|e| e >> 2).collect();
            assert!(n == 0 || ran == [k], "step {n}, probe {k}: {ran:?}");
        }
    }

    /// Every frame's work stays within the budget however much is due, at every kind of update but new cells, and uses
    /// it up but for less than a coarse direction.
    #[test]
    fn work_is_fixed() {
        let mut lod = two_levels();
        let w = now(lod.schedule(false, &[0, 10], None, &Pace::free()));
        assert_eq!(w.seg.iter().map(|s| s.1).collect::<Vec<_>>(), [10, 10], "every probe is newly active");
        let b = 260;
        for f in 1..200u32 {
            lod.wake_dem.fill(vec![dem(4, f % 7), dem(4, f % 5)]);
            let w = now(lod.schedule(false, &[0, 10], Some(b), &Pace::free()));
            // (the wake lists take what the sweep can't: at most all their slices)
            assert!(w.work <= b && w.work + 32 > b, "frame {f}: {w:?}");
        }
    }

    /// The work of a frame without a list has what a list's has per level entry (the solver indexes it by entry), all of it
    /// empty.
    #[test]
    fn no_list_still_covers_every_entry() {
        let listed = now(two_levels().schedule(true, &[0, 10], None, &Pace::free()));
        let none = LodWork::none(2);
        // (every field by name: one added per entry has to be looked at here)
        let per_entry = |w: &LodWork| {
            let LodWork { texels: _, work: _, wake, stamp: _, seg, sub, dirs, irr: _, near: _, near_irr: _, list: _ } = w;
            [wake.len(), seg.len(), sub.len(), dirs.len()]
        };
        assert_eq!((per_entry(&listed), per_entry(&none)), ([2; 4], [2; 4]));
        assert!(none.list.is_empty() && (none.texels, none.work, none.irr, none.near, none.near_irr) == (0, 0, (0, 0), (0, 0), 0));
        assert!(none.seg.iter().chain(&none.sub).all(|s| s.1 == 0) && none.dirs.iter().all(|d| d.1 == 0) && none.wake.iter().all(|&w| w == 0));
    }

    /// Probes in new cells run whole, marked fresh, at least one a frame and as many as fit in their share, coarse levels
    /// first; until then nothing else runs them.
    #[test]
    fn new_cells_run_in_turn() {
        let mut lod = two_levels();
        let slots = [1, 3].map(|k| (k, Vec3::from(lod.grids[1].pos[k as usize]), Vec3::Y));
        reset_entry(&mut lod, 1, [0.0; 3], &slots, &[(1, false), (3, false)]);
        now(lod.update_active([0.0; 3], 10.0, &Pace::free()));
        let w = now(lod.schedule(false, &[0, 10], Some(0), &Pace::free()));
        let (o, n) = w.seg[1];
        assert_eq!(w.list[o as usize..(o + n) as usize].iter().map(|e| (e >> 2, e & 1)).collect::<Vec<_>>(), vec![(2, 1), (3, 1)]);
        assert_eq!((w.seg[0].1, w.near.1), (0, 1));
        assert_eq!(now(lod.schedule(false, &[0, 10], Some(0), &Pace::free())).texels, 64);
        assert_eq!(now(lod.schedule(false, &[0, 10], Some(0), &Pace::free())).texels, 0);
        // two coarse ones, of 128 texels each with their near fields, before a fine one of 16
        lod.grids[1].new_cell[1] = true;
        lod.grids[1].new_cell[3] = true;
        lod.grids[0].new_cell[2] = true;
        heat_all(&mut lod);
        let fresh = |w: &LodWork| w.seg.iter().map(|&(o, n)| w.list[o as usize..(o + n) as usize].iter().filter(|&&e| e & 1 != 0).count()).collect::<Vec<_>>();
        let of = |lod: &mut Lod| now(lod.schedule(false, &[0, 10], Some(300), &Pace::free()));
        let w = [of(&mut lod), of(&mut lod), of(&mut lod)];
        // (a coarse probe has two slices, a fine one one)
        assert_eq!(w.iter().map(fresh).collect::<Vec<_>>(), [[0, 2], [1, 2], [0, 0]]);
        let all = |w: &LodWork| (0..2).flat_map(|i| w.list[w.seg[i].0 as usize..(w.seg[i].0 + w.seg[i].1) as usize].iter().map(move |e| (i, e >> 2)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(!all(&w[0]).iter().any(|&(i, u)| i == 0 && u == 2) && !w[0].list[w[0].dirs[0].0 as usize..(w[0].dirs[0].0 + w[0].dirs[0].1) as usize].iter().any(|e| (e >> 2) / DIRS == 2), "probe 2 waits");
    }

    /// A probe that merges into others runs only once one of them has light or gets it in the same frame, or where none are
    /// to be had.
    #[test]
    fn a_probe_waits_for_a_parent_with_light() {
        let pos = [vec![[0.05, 0.05, 0.05, 0.0], [0.15, 0.05, 0.05, 0.0]], vec![[0.1, 0.1, 0.1, 1.0], [0.3, 0.1, 0.1, 1.0]]];
        let link = |p: i32| [p, -1, -1, -1, -1, -1, -1, -1];
        let entries = [(0.1, [4; 3]), (0.2, [2; 3])].map(|(s, dims)| SpaceInit { s, dims, min: [0.0; 3], inner: None });
        let par = Some([link(0), link(-2)].concat());
        let mut lod = Lod::new(&entries, &[SlotsInit { pos: &pos[0], par, upl: units_per_probe(4) }, SlotsInit { pos: &pos[1], par: None, upl: units_per_probe(8) }]);
        lod.set_shells(&[(0.0, 0.2, 4), (0.2, 0.6, 8)]);
        // the level-0 probes a frame runs, over the sweep's whole round
        let ran = |lod: &mut Lod, frames: u32| {
            now(lod.update_active([0.0; 3], 10.0, &Pace::free()));
            let mut all = std::collections::BTreeSet::new();
            for _ in 0..frames {
                let w = now(lod.schedule(true, &[0, 2], None, &Pace::free()));
                let of = |(o, n): (u32, u32), per: u32| w.list[o as usize..(o + n) as usize].iter().map(move |e| (e >> 2) / per).collect::<Vec<_>>();
                all.extend(of(w.seg[0], 1));
                all.extend(of((w.dirs[0].0, w.dirs[0].1), DIRS));
            }
            all.into_iter().collect::<Vec<_>>()
        };
        assert_eq!(ran(&mut lod, 2 * LATENCY), [0], "probe 1's parent is still to come");
        let new = |e: u32, k: u32| [(k, e, Vec3::from_slice(&pos[e as usize][k as usize][..3]), Vec3::Y)];
        lod.change(1, &new(1, 1), &[(1, false)], std::iter::empty(), |_| None);
        lod.change(0, &new(0, 1), &[(1, false)], std::iter::empty(), |_| Some(link(1)));
        assert!(ran(&mut lod, 1).contains(&1), "in the frame its new parent runs");
        lod.change(0, &new(0, 1), &[(1, false)], std::iter::empty(), |_| Some([-1; 8]));
        assert!(ran(&mut lod, 2 * LATENCY).contains(&1), "no parent is to be had");
    }

    /// A probe whose parents change runs whole again, and after it those that merge it, before the sweep comes by.
    #[test]
    fn new_parents_run_their_children_again() {
        let at = |s: f32, l: f32| vec![[0.5 * s, 0.5 * s, 0.5 * s, l], [1.5 * s, 0.5 * s, 0.5 * s, l]];
        let pos = [at(0.1, 0.0), at(0.2, 1.0), at(0.4, 2.0)];
        let link = |p: [i32; 2]| [p[0], p[1], -1, -1, -1, -1, -1, -1];
        let entries = [(0.1, [4; 3]), (0.2, [2; 3]), (0.4, [2; 3])].map(|(s, dims)| SpaceInit { s, dims, min: [0.0; 3], inner: None });
        let par = |a, b| Some([link(a), link(b)].concat());
        let upl = [4, 8, 16].map(units_per_probe);
        let slots = [
            SlotsInit { pos: &pos[0], par: par([0, -1], [1, -1]), upl: upl[0] },
            SlotsInit { pos: &pos[1], par: par([0, -1], [0, -1]), upl: upl[1] },
            SlotsInit { pos: &pos[2], par: None, upl: upl[2] },
        ];
        let mut lod = Lod::new(&entries, &slots);
        lod.set_shells(&[(0.0, 0.2, 4), (0.2, 0.6, 8), (0.6, 1.4, 16)]);
        let whole = |lod: &mut Lod, budget| {
            now(lod.update_active([0.0; 3], 10.0, &Pace::free()));
            let w = now(lod.schedule(true, &[0, 2, 4], budget, &Pace::free()));
            let mut of = [vec![], vec![], vec![]];
            for i in 0..3 {
                let (o, n) = (w.seg[i].0 as usize, w.seg[i].1 as usize);
                of[i] = (0..2).filter(|&k| (0..upl[i]).all(|u| w.list[o..o + n].iter().any(|e| e >> 2 == k * upl[i] + u))).collect::<Vec<u32>>();
            }
            of
        };
        assert_eq!(whole(&mut lod, None), [vec![0, 1], vec![0, 1], vec![0, 1]], "all start");
        lod.grids.iter_mut().for_each(|g| g.seen.fill(1));
        let none: [Vec<u32>; 3] = Default::default();
        assert_eq!(whole(&mut lod, Some(0)), none, "none is due");
        // probe 1 of the middle level gets a second parent
        lod.change(1, &[], &[], std::iter::once(1), |_| Some(link([0, 1])));
        assert_eq!(whole(&mut lod, None), [vec![1], vec![1], Vec::<u32>::new()], "it and what merges it");
        assert_eq!(whole(&mut lod, None), none, "once");
    }

    /// Near fields: a new cell's traces in its first frame, a changed one's LATENCY frames after its last trace, an
    /// unchanged one's not at all.
    #[test]
    fn near_fields_trace_after_changes() {
        let mut lod = two_levels();
        lod.grids[1].new_cell.fill(true);
        let w = now(lod.schedule(true, &[0, 10], None, &Pace::free()));
        assert_eq!((w.near.1, w.near_irr), (5, 5), "every coarse probe is in a new cell");
        lod.grids[1].chg[2] = 2;
        for f in 1..100 {
            let w = now(lod.schedule(true, &[0, 10], None, &Pace::free()));
            let want: &[u32] = if f == LATENCY { &[12 << 1] } else { &[] };
            assert_eq!(&w.list[w.near.0 as usize..], want, "frame {f}");
        }
        // a change in the frame it traced: its hits read the light from before it
        lod.grids[1].chg[2] = lod.grids[1].near_at[2];
        assert_eq!(now(lod.schedule(true, &[0, 10], None, &Pace::free())).near.1, 1);
    }

    /// A change reaches the coarse probes whose near fields can hold it: the changed probe's parents, and the coarse
    /// probes that share one with it.
    #[test]
    fn changes_spread_to_the_probes_around() {
        let slots = [8, 4, 2].map(|n| (0..n).map(|k| [k as f32, 0.0, 0.0, (8 / n as i32).ilog2() as f32]).collect::<Vec<_>>());
        let par = |n: i32| Some((0..n).flat_map(|k| [k / 2; 8]).collect());
        let entries = [1.0, 2.0, 4.0].map(|s| SpaceInit { s, dims: [8; 3], min: [0.0; 3], inner: None });
        let levels = [0, 1, 2].map(|i| SlotsInit { pos: &slots[i], par: if i < 2 { par(8 >> i) } else { None }, upl: units_per_probe(4 << i) });
        let mut lod = Lod::new(&entries, &levels);
        // probe 5 of level 0, whose parent is probe 2 of level 1, and that one's probe 1 of level 2
        now(lod.apply_marks(&[0, 1 << 5, 40, 0, 0, 0], &[0, 8, 12], 14, &Pace::free()));
        let chg: Vec<_> = lod.grids.iter().map(|g| g.chg.clone()).collect();
        assert_eq!(chg, [vec![0, 0, 0, 0, 0, 40, 0, 0], vec![0, 0, 40, 40], vec![0, 40]]);
    }

    /// Probes needed again are admitted as far as the budget goes, whole probes each frame, until none waits.
    #[test]
    fn budget_splits_a_pending_class() {
        let mut lod = two_levels();
        now(lod.schedule(true, &[0, 10], None, &Pace::free()));
        lod.grids[0].act.clear();
        lod.grids[0].n_act = 0;
        lod.grids[1].pend.fill(true);
        heat_all(&mut lod);
        let mut frames = 0;
        while lod.grids[1].pend.contains(&true) {
            frames += 1;
            assert!(frames < 20, "still waiting: {:?}", lod.grids[1].pend);
            let before = lod.grids[1].pend.clone();
            let w = now(lod.schedule(true, &[0, 10], Some(4 * 64), &Pace::free()));
            let ran: Vec<u32> = w.list[w.seg[1].0 as usize..(w.seg[1].0 + w.seg[1].1) as usize].iter().map(|e| e >> 2).collect();
            for (k, _) in before.iter().zip(&lod.grids[1].pend).enumerate().filter(|(_, (b, a))| **b && !**a) {
                assert!(ran.contains(&(2 * k as u32)) && ran.contains(&(2 * k as u32 + 1)), "both slices of probe {k}: {ran:?}");
            }
        }
        assert!(frames >= 2, "four probes' work a frame at most");
    }

    /// The moved sub-units over their share run direction range by direction range, a range larger than the share in parts,
    /// and each once in a cycle.
    #[test]
    fn moved_texels_run_in_turn_within_their_share() {
        let mut lod = two_levels();
        now(lod.schedule(false, &[0, 10], None, &Pace::free()));
        let mut ran = vec![0; 5 * 8];
        // (3/8 of 100 texels a frame: a range of the 5 probes, 40 texels, takes two)
        for _ in 0..2 * 8 {
            (0..5 * 8).for_each(|b| lod.grids[1].owed.add(b / 8, b % 8));
            heat_all(&mut lod);
            let w = now(lod.schedule(false, &[0, 10], Some(100), &Pace::free()));
            assert_eq!(w.sub[0].1, 0);
            assert!(w.sub[1].1 > 0 && w.sub[1].1 as u64 * 8 <= 37, "{w:?}");
            for &e in &w.list[w.sub[1].0 as usize..(w.sub[1].0 + w.sub[1].1) as usize] {
                ran[(e >> 2) as usize] += 1;
            }
        }
        assert!(ran.iter().all(|&r| r == 1), "{ran:?}");
    }

    /// The active sets kept up as slots change hands, links change and the camera moves are those worked out afresh: a
    /// probe within its level's range, or a parent of one, that has a parent itself where it merges into others.
    #[test]
    fn active_sets_follow_changed_slots() {
        let mut lod = two_levels();
        let mut seed = 7u32;
        let mut rnd = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % n
        };
        let mut pos: Vec<Vec<Vec3>> = lod.grids.iter().map(|g| g.pos.iter().map(|&p| p.into()).collect()).collect();
        let mut links = vec![crate::linker::ParentLink { idx: [-1; 8], w: [0.0; 8] }; 10];
        for step in 0..200 {
            // a window that drifts through many chunks (0.8 a side at level 0), one slot free now and then
            let min = step as f32 * 0.07;
            for e in 0..2 {
                let k = rnd(pos[e].len() as u32);
                pos[e][k as usize] = if rnd(4) == 0 { crate::rings::FAR } else { Vec3::new(min + 0.1 * rnd(8) as f32, 0.1 * rnd(4) as f32, 0.05) };
                reset_entry(&mut lod, e, [min, 0.0, 0.0], &[(k, pos[e][k as usize], Vec3::Y)], &[(k, false)]);
            }
            let k = rnd(10) as usize;
            links[k].idx = std::array::from_fn(|_| rnd(7) as i32 - 2);
            // a free slot has no links, and none lead to one
            for (l, p) in links.iter_mut().zip(&pos[0]) {
                l.idx = l.idx.map(|i| if *p == crate::rings::FAR || i >= 0 && pos[1][i as usize] == crate::rings::FAR { -1 } else { i });
            }
            lod.change(0, &[], &[], 0..10, |k| Some(links[k].idx));
            let cam = [min + 0.1 * rnd(6) as f32, 0.0, 0.0];
            let r = [0.1, 0.3][rnd(2) as usize];
            now(lod.update_active(cam, r, &Pace::free()));
            let near = |p: Vec3, s: f32| p.distance(cam.into()) <= r * s / 0.1 + 3.0 * s;
            let a0: Vec<bool> = pos[0].iter().map(|&p| near(p, 0.1)).collect();
            let a1: Vec<bool> = (0..5).map(|k| near(pos[1][k], 0.2) || (0..10).any(|c| a0[c] && links[c].idx.contains(&(k as i32)))).collect();
            // (and a parent to read, which is active with it, or none to be had)
            let a0 = a0.iter().zip(&links).map(|(&a, l)| a && (l.idx.iter().any(|&i| i >= 0) || l.idx == [-1; 8])).collect();
            for (i, want) in [a0, a1].into_iter().enumerate() {
                let mut got = vec![false; want.len()];
                lod.active(i).iter().for_each(|&k| assert!(!std::mem::replace(&mut got[k as usize], true)));
                assert_eq!(got, want, "step {step} level {i}");
            }
        }
    }

    /// Two stacks of two levels share the levels' slots: as slots go from one stack's probe to the other's, the active sets and
    /// what the marks reach are those of a schedule that starts with them, through both tops.
    #[test]
    fn stacks_share_a_levels_slots() {
        // entry e = stack · 2 + level, spacing 0.1 · 2^(stack + level): slots 0..12 of level 0 and 0..8 of level 1
        let spacing = |e: usize| 0.1 * (1 << (e / 2 + e % 2)) as f32;
        let entries = || (0..4).map(|e| SpaceInit { s: spacing(e), dims: [8; 3], min: [0.0; 3], inner: None }).collect::<Vec<_>>();
        let mut seed = 3u32;
        let mut rnd = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % n
        };
        let mut pos: [Vec<[f32; 4]>; 2] = [12, 8].map(|n| vec![[crate::rings::FAR.x; 4]; n]);
        for (l, p) in pos.iter_mut().enumerate() {
            p.iter_mut().for_each(|p| p[3] = l as f32);
        }
        let mut idx: [Vec<[i32; 8]>; 2] = [vec![[-1; 8]; 12], vec![[-1; 8]; 8]];
        let make = |pos: &[Vec<[f32; 4]>; 2], idx: &[Vec<[i32; 8]>; 2]| {
            let mut lod = Lod::new(&entries(), &[0, 1].map(|l| SlotsInit { pos: &pos[l], par: Some(idx[l].concat()), upl: units_per_probe(4 << l) }));
            lod.set_shells(&[(0.0, 0.2, 4), (0.2, 0.6, 8), (0.0, 0.4, 4), (0.4, 1.2, 8)]);
            lod
        };
        let mut lod = make(&pos, &idx);
        assert_eq!(lod.grids.len(), 3);
        let bases = [0, 12, 12];
        let mut spread = 0;
        for step in 0..300u32 {
            let l = rnd(2) as usize;
            let k = rnd(pos[l].len() as u32) as usize;
            let e = 2 * rnd(2) as usize + l;
            let p = if rnd(4) == 0 { crate::rings::FAR } else { Vec3::from([0; 3].map(|_| spacing(e) * (rnd(8) as f32 + 0.5))) };
            pos[l][k] = p.extend(e as f32).to_array();
            // each probe's parents: some of its parent entry's
            let was = idx.clone();
            for (i, l) in (0..2).flat_map(|l| (0..pos[l].len()).map(move |i| (i, l))) {
                let up = crate::rings::parent_entry(pos[l][i][3] as usize, 2, 4).filter(|_| pos[l][i][0] < 1e8);
                let of: Vec<i32> = (0..8).filter(|&q: &usize| up.is_some_and(|u| pos[1][q][0] < 1e8 && pos[1][q][3] as usize == u) && (q + i) % 3 != 0).map(|q| q as i32).collect();
                idx[l][i] = std::array::from_fn(|j| of.get(j).copied().unwrap_or(-1));
            }
            for m in 0..2 {
                let slots: Vec<_> = (m == l).then_some((k as u32, e as u32, p, Vec3::Y)).into_iter().collect();
                let linked: Vec<u32> = (0..idx[m].len()).filter(|&i| idx[m][i] != was[m][i]).map(|i| i as u32).collect();
                lod.change(m, &slots, &slots.iter().map(|s| (s.0, false)).collect::<Vec<_>>(), linked.into_iter(), |i| Some(idx[m][i]));
            }
            let (cam, r) = ([0.1 * rnd(12) as f32, 0.0, 0.0], [0.1, 0.4][rnd(2) as usize]);
            let mut fresh = make(&pos, &idx);
            fresh.grids.iter_mut().zip(&lod.grids).for_each(|(f, g)| f.new_cell.clone_from(&g.new_cell));
            // a readable probe of level 0, and none that no slot holds
            let m = rnd(12);
            let marks = [if pos[0][m as usize][0] < 1e8 { 1 << (2 * m) } else { 0 }, 0, 0, step + 1, 0, 0, 0];
            for l in [&mut lod, &mut fresh] {
                now(l.update_active(cam, r, &Pace::free()));
                now(l.apply_marks(&marks, &bases, 20, &Pace::free()));
            }
            for (i, (a, b)) in lod.grids.iter().zip(&fresh.grids).enumerate() {
                let sorted = |g: &LodGrid| {
                    let mut v = g.act[..g.n_act].to_vec();
                    v.sort_unstable();
                    v
                };
                assert_eq!(sorted(a), sorted(b), "step {step}, run {i}: active");
                assert_eq!((&a.refs, &a.of), (&b.refs, &b.of), "step {step}, run {i}");
                let seen = |g: &LodGrid| (0..g.of.len()).map(|k| if g.of[k] == NO_SPACE { 0 } else { g.seen[k] }).collect::<Vec<_>>();
                assert_eq!(seen(a), seen(b), "step {step}, run {i}: marked");
                spread += (i == 2 && seen(a).iter().any(|&s| s != 0)) as usize;
            }
        }
        assert!(spread > 0, "no mark reached the last top");
    }

    /// The marks read back (need_bits.wgsl) reach the probes and their linker parents, and go when they do.
    #[test]
    fn marks_spread_to_linker_parents() {
        let mut lod = two_levels();
        lod.grids[0].par = Some((0..10).flat_map(|k| [k / 2; 8]).collect());
        // probe 3 of level 0 direct, probe 4 of level 1 bounce; the newest stamp; the wake demand
        // (and what the sweeps of frame 41 found: a change of 1/2 a texel of theirs)
        lod.swept.extend([(40, 64, 2.0), (41, 128, 3.0), (42, 64, 4.0)]);
        let marks = [&[1 << 6 | 2 << 28, 1 << 12, 40][..], &dem(5, 7), &dem(0, 8), &[64 * FOUND_Q as u32]].concat();
        now(lod.apply_marks(&marks, &[0, 10], 15, &Pace::free()));
        assert_eq!((lod.found, lod.swept.len()), ((0.5, 3.0), 1));
        assert_eq!((lod.grids[1].chg.as_slice(), lod.grids[0].chg.iter().max()), (&[0, 0, 40, 0, 0][..], Some(&0)));
        assert_eq!(lod.grids[0].seen, [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(lod.grids[1].seen, [0, 1, 0, 0, 2]);
        assert_eq!((lod.ref_stamp, lod.wake_dem[41 % LATENCY as usize].as_slice()), (40, &[dem(5, 7), dem(0, 8)][..]));
        now(lod.apply_marks(&[0, 0, 41, 0, 0], &[0, 10], 15, &Pace::free()));
        assert!(lod.grids.iter().all(|g| g.seen.iter().all(|&s| s == 0)));
    }

    /// Under a budget that leaves sub-units waiting for many frames, each one a move could have touched runs after it.
    #[test]
    fn a_waiting_sub_unit_covers_later_moves() {
        let mut lod = two_levels();
        // (what one move alone reaches, in a schedule with nothing waiting)
        let reach = |m: &MovedPose| {
            let mut l = two_levels();
            now(l.mark_moved(&[*m], &Pace::free()));
            l.grids.iter().map(owes).collect::<Vec<_>>()
        };
        let mut need: Vec<Vec<bool>> = lod.grids.iter().map(|g| vec![false; g.pos.len() * g.sub_pp as usize]).collect();
        let mut waited = 0;
        for f in 1..80u32 {
            if f < 40 {
                now(lod.mark_moved(&[mover(0.01 * f as f32)], &Pace::free()));
                for (n, r) in need.iter_mut().zip(reach(&mover(0.01 * f as f32))) {
                    n.iter_mut().zip(r).for_each(|(n, r)| *n |= r);
                }
            }
            let w = now(lod.schedule(false, &[0, 10], Some(100), &Pace::free()));
            for (i, (g, n)) in lod.grids.iter().zip(&mut need).enumerate() {
                let of = |(o, l): (u32, u32)| w.list[o as usize..(o + l) as usize].iter().map(|e| (e >> 2) as usize);
                let sps = (g.sub_pp / g.upl) as usize;
                of(w.seg[i]).for_each(|u| n[u * sps..(u + 1) * sps].fill(false));
                of(w.sub[i]).for_each(|b| n[b] = false);
                assert_eq!(&owes(g), n, "frame {f} level {i}: what moves reached and has not run since");
                waited += n.iter().filter(|&&n| n).count();
            }
        }
        assert!(waited > 0, "nothing had to wait");
        assert!(need.iter().flatten().all(|n| !n), "all have run in the end");
    }

    fn mover(x: f32) -> MovedPose {
        let c = [0.1 + x, 0.1, 0.05];
        MovedPose { c, r: 0.08, bc: c, ax: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], h: [0.04; 3], glows: 0 }
    }

    /// An object that holds an emitter, or passes in front of one, reaches the sub-units its rays alone would, and more.
    #[test]
    fn emitters_widen_a_move() {
        let reach = |glows: u32, still: Vec<[f32; 4]>| {
            let mut l = two_levels();
            l.set_emitters(still);
            now(l.mark_moved(&[MovedPose { glows, ..mover(0.1) }], &Pace::free()));
            l.grids.iter().flat_map(owes).collect::<Vec<_>>()
        };
        let rays = reach(0, vec![]);
        let count = |v: &[bool]| v.iter().filter(|&&b| b).count();
        for (what, wide) in [("holds one", reach(1, vec![])), ("in front of one", reach(0, vec![[0.6, 0.1, 0.05, 0.02]]))] {
            assert!(rays.iter().zip(&wide).all(|(r, w)| !r || *w), "{what}: all that the rays reach");
            assert!(count(&wide) > count(&rays), "{what}: {} of {}", count(&wide), count(&rays));
        }
        assert_eq!(reach(0, vec![[9.0, 9.0, 9.0, 0.02]]), rays, "one out of every interval's reach");
    }

    fn owes(g: &LodGrid) -> Vec<bool> {
        (0..g.pos.len() * g.owed.spp).map(|b| g.owed.range(b / g.owed.spp, b % g.owed.spp, 1) != 0).collect()
    }

    /// Scanning only the `hot` probes lists what scanning every probe does, and the counts are those of the active
    /// probes' sub-units, as the active sets change and probes start over.
    #[test]
    fn owed_counts_are_the_active_probes() {
        let (mut a, mut b, mut subs) = (two_levels(), two_levels(), 0);
        for f in 0..60u32 {
            for l in [&mut a, &mut b] {
                now(l.update_active([0.3 * (f / 5 % 4) as f32, 0.0, 0.0], [0.1, 0.4][f as usize / 5 % 2], &Pace::free()));
                if f % 11 == 10 {
                    let k = f % 5;
                    let p = l.grids[1].pos[k as usize].into();
                    let min = l.space(1).min;
                    reset_entry(l, 1, min, &[(k, p, Vec3::Y)], &[(k, false)]);
                    now(l.update_active([0.0; 3], 10.0, &Pace::free()));
                }
                if f % 7 < 3 {
                    now(l.mark_moved(&[mover(0.02 * (f % 40) as f32)], &Pace::free()));
                }
            }
            heat_all(&mut b);
            let cap = Some(if f % 3 == 0 { 0 } else { 400 });
            let (wa, wb) = (now(a.schedule(false, &[0, 10], cap, &Pace::free())), now(b.schedule(false, &[0, 10], cap, &Pace::free())));
            assert_eq!(wa.list, wb.list, "frame {f}");
            subs += wa.sub.iter().map(|s| s.1).sum::<u32>();
            for g in &a.grids {
                let (o, on) = (owes(g), |k: usize| g.act_stamp[k] == a.epoch);
                let count: Vec<u32> = (0..g.owed.spp).map(|b| (0..g.pos.len()).filter(|&k| on(k) && o[k * g.owed.spp + b]).count() as u32).collect();
                assert_eq!(g.owed.count, count, "frame {f}");
            }
        }
        assert!(subs > 0, "the object reaches some sub-unit");
    }

    /// The table of the sub-units about a direction leaves out none whose cone comes within the angle, and few others.
    #[test]
    fn near_directions_miss_none() {
        let mut seed = 5u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        for r in [4, 8, 16, 32, 64] {
            let d = Dirs::new(r);
            let (mut hold, mut listed) = (0, 0);
            for _ in 0..4000 {
                let u = oct_dec([2.0 * rnd() - 1.0, 2.0 * rnd() - 1.0]);
                assert!(oct_dec(oct_enc(u)).iter().zip(u).all(|(a, b)| (a - b).abs() < 1e-5));
                let lim = rnd() * rnd() * std::f32::consts::FRAC_PI_2;
                let m = d.near(u, lim).unwrap();
                for (b, c) in d.cones.iter().enumerate() {
                    let on = m[b / 64] >> (b % 64) & 1 != 0;
                    if c.near(u, lim, lim.sin(), lim.cos()) {
                        assert!(on, "r {r}: sub-unit {b} about {u:?} within {lim}");
                        hold += 1;
                    }
                    listed += on as u32;
                }
            }
            assert!(listed < 4 * hold, "r {r}: {listed} listed for {hold}");
        }
    }

    /// Lists made ahead look through the changed probes once, and hold what those made one by one do (a segment's order
    /// may differ).
    #[test]
    fn lists_ahead_are_the_same() {
        let (mut a, mut b, mut subs, mut waited) = (two_levels(), two_levels(), 0, 0);
        for f in 0..60u32 {
            for l in [&mut a, &mut b] {
                if f % 4 == 0 {
                    now(l.update_active([0.3 * (f / 4 % 4) as f32, 0.0, 0.0], [0.1, 0.4][f as usize / 4 % 2], &Pace::free()));
                    now(l.mark_moved(&[mover(0.005 * f as f32)], &Pace::free()));
                }
            }
            a.ahead = 3 - f as usize % 4;
            // (a budget too small for a near field: those are picked by their age at a batch's first list)
            let [wa, wb] = [&mut a, &mut b].map(|l| now(l.schedule(false, &[0, 10], Some(200), &Pace::free())));
            assert_eq!((wa.near.1, wb.near.1), (0, 0));
            let sorted = |w: &LodWork| {
                let of = |&(o, n): &(u32, u32)| {
                    let mut l = w.list[o as usize..(o + n) as usize].to_vec();
                    l.sort_unstable();
                    l
                };
                w.seg.iter().chain(&w.sub).chain(&w.dirs.iter().map(|d| (d.0, d.1)).collect::<Vec<_>>()).chain([&w.irr, &(w.near.0, w.near_irr)]).map(of).collect::<Vec<_>>()
            };
            assert_eq!((&wa.wake, wa.texels, sorted(&wa)), (&wb.wake, wb.texels, sorted(&wb)), "frame {f}");
            subs += wa.sub.iter().map(|s| s.1).sum::<u32>();
            waited += a.grids.iter().flat_map(|g| &g.pend).filter(|&&p| p).count();
        }
        assert!(subs > 0 && waited > 0, "{subs} moved sub-units ran, {waited} probes waited");
    }

    /// Lists made ahead share the pick of the first: the longest overdue near fields first, each once.
    #[test]
    fn lists_ahead_share_the_near_fields() {
        let run = |lists: usize| {
            let mut lod = two_levels();
            now(lod.apply_marks(&[0x5555_5555, 0, 200, 0, 0], &[0, 10], 15, &Pace::free()));
            (lod.frame, lod.grids[1].near_at, lod.grids[1].chg) = (300, vec![205, 201, 203, 202, 204], vec![205; 5]);
            lod.grids[1].new_cell.fill(false);
            (0..lists)
                .map(|i| {
                    lod.ahead = lists - 1 - i;
                    // (a near field a list: 1/4 of the budget)
                    let w = now(lod.schedule(true, &[0, 10], Some(4 * 64), &Pace::free()));
                    assert_eq!(w.near.1, 1);
                    w.list[w.near.0 as usize] >> 1
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(5), [11, 13, 12, 14, 10]);
        assert_eq!(run(1), [11]);
    }

    /// Wake lists are granted the demand last read back, but for the share the sweep keeps, then whatever budget is left, up
    /// to every slice of the entry.
    #[test]
    fn budget_grants_wake_demand_before_the_sweep() {
        let mut lod = two_levels();
        now(lod.schedule(false, &[0, 10], None, &Pace::free()));
        now(lod.schedule(false, &[0, 10], None, &Pace::free()));
        lod.wake_dem.fill(vec![dem(4, 4), dem(4, 3)]);
        for _ in 0..40 {
            let w = now(lod.schedule(false, &[0, 10], Some((4 * 16 + 3 * 32) * 4), &Pace::free()));
            assert!(w.wake[0] >= 4 && w.wake[1] >= 3, "{:?}", w.wake);
            assert!(w.dirs.iter().any(|d| d.1 > 0), "the sweep gets through: {w:?}");
        }
        let w = now(lod.schedule(false, &[0, 10], None, &Pace::free()));
        assert_eq!(w.wake, vec![10, 10], "without a budget nothing queued is cut");
    }

    /// Slices found to have changed by more than the sweeps find per texel run first, and the sweeps still go round: what they
    /// may find grows while they wait.
    #[test]
    fn found_slices_run_ahead_and_the_sweeps_go_on() {
        let mut lod = two_levels();
        now(lod.schedule(true, &[0, 10], None, &Pace::free()));
        lod.ref_stamp = 1;
        let run = |lod: &mut Lod, key: usize| {
            lod.wake_dem.fill(vec![dem(key, 10); 2]);
            let w = now(lod.schedule(true, &[0, 10], Some(800), &Pace::free()));
            assert!(w.work <= 800);
            (w.wake[0] + w.wake[1], w.dirs.iter().map(|d| d.1 * d.2).sum::<u32>())
        };
        for _ in 0..40 {
            run(&mut lod, 0);
        }
        lod.found = (CHANGE_REL, lod.sweep.age(lod.frame));
        let first: Vec<_> = (0..200).map(|_| run(&mut lod, 2 * 4)).collect();
        assert!(first[0].0 == 20 && first[0].1 > 0 && first[0].1 < first.iter().map(|w| w.1).max().unwrap(), "{first:?}");
        assert!(first.iter().map(|w| w.1).sum::<u32>() as usize > 10 * 200, "{first:?}");
    }

    /// However much moves, the frames leave work to the wake lists and the sweep, and a probe that waits, even one
    /// larger than the waiting probes' share, runs all its slices.
    #[test]
    fn every_kind_gets_a_share_whatever_moves() {
        // 160 probes of 16 texels and 80 of 64
        let grid = |s: f32, w: usize, n: usize| -> Vec<[f32; 4]> { (0..n).map(|k| [s * ((k % w) as f32 + 0.5), s * ((k / w) as f32 + 0.5), 0.05, 1.0]).collect() };
        let (p0, p1) = (grid(0.1, 16, 160), grid(0.2, 8, 80));
        let levels = [(0.1, p0.as_slice(), [16, 10, 1], units_per_probe(4)), (0.2, p1.as_slice(), [8, 10, 1], units_per_probe(8))];
        let mut lod = one_stack(&levels);
        lod.set_shells(&[(0.0, 0.2, 4), (0.2, 0.6, 8)]);
        now(lod.update_active([0.0; 3], 10.0, &Pace::free()));
        now(lod.schedule(false, &[0, 160], None, &Pace::free()));
        assert_eq!((lod.grids[0].n_act, lod.grids[1].n_act), (160, 80));
        let n: Vec<usize> = lod.grids.iter().map(|g| g.pos.len()).collect();
        // (how often each probe's level-0 directions ran)
        let mut ran: Vec<Vec<u32>> = n.iter().map(|&n| vec![0; n * DIRS as usize]).collect();
        // (3/8 of it to what moves; of the rest half to the waiting probes)
        let (budget, mut woken) = (1024, [0; 2]);
        for _ in 0..200 {
            // everything moves, every slice changed, and every probe is needed again
            lod.wake_dem.fill(vec![dem(4, 1000); 2]);
            for (g, &n) in lod.grids.iter_mut().zip(&n) {
                g.pend.fill(true);
                (0..n * g.sub_pp as usize).for_each(|b| g.owed.add(b / g.sub_pp as usize, b % g.sub_pp as usize));
            }
            heat_all(&mut lod);
            let w = now(lod.schedule(false, &[0, 160], Some(budget), &Pace::free()));
            let texels = |s: &[(u32, u32)], t: [u32; 2]| s.iter().zip(t).map(|(s, t)| s.1 * t).sum::<u32>() as u64;
            assert!(w.work <= budget, "{w:?}");
            assert!(texels(&w.sub, [SUB_TEXELS; 2]) > 0, "the moving objects' texels: {w:?}");
            woken.iter_mut().zip(&w.wake).for_each(|(n, &w)| *n += w);
            assert!(texels(&w.seg, [16, 32]) + w.dirs.iter().map(|d| (d.1 * d.2) as u64).sum::<u64>() > 0, "the waiting probes and the sweep: {w:?}");
            for (i, ran) in ran.iter_mut().enumerate() {
                let (o, c) = w.seg[i];
                let per = DIRS / lod.grids[i].upl;
                w.list[o as usize..(o + c) as usize].iter().for_each(|e| ((e >> 2) * per..((e >> 2) + 1) * per).for_each(|d| ran[d as usize] += 1));
                let (o, c, _) = w.dirs[i];
                w.list[o as usize..(o + c) as usize].iter().for_each(|e| ran[(e >> 2) as usize] += 1);
            }
        }
        assert!(woken.iter().all(|&c| c > 0), "the wake lists: {woken:?}");
        for (g, ran) in lod.grids.iter().zip(&ran) {
            assert!(g.act[..g.n_act].iter().flat_map(|&k| k * DIRS..(k + 1) * DIRS).all(|u| ran[u as usize] > 1), "{ran:?}");
        }
    }

    /// Of a fine level, a sweep passes a quarter of the probes that nothing visible reads, another each time, and moving
    /// objects don't list them; those read, and the coarser levels, run in every one.
    #[test]
    fn unread_fine_probes_run_in_one_sweep_of_four() {
        let p: Vec<[f32; 4]> = (0..64).map(|k| [(k % 4) as f32 + 0.5, (k / 4 % 4) as f32 + 0.5, (k / 16) as f32 + 0.5, 1.0].map(|v| v * 0.1)).collect();
        let level = |s| (s, p.as_slice(), [4usize; 3], units_per_probe(4));
        let mut lod = one_stack(&[level(0.1), level(0.1), level(0.1)]);
        lod.set_shells(&[(0.0, 0.2, 4); 3]);
        now(lod.update_active([0.0; 3], 10.0, &Pace::free()));
        let bases = [0, 64, 128];
        now(lod.schedule(true, &bases, None, &Pace::free()));
        // every eighth probe of the finest level is read
        let mut marks = vec![0u32; mark_words(192) as usize + 3];
        (0..64).step_by(8).for_each(|k| marks[k / 16] |= 1 << (2 * (k % 16)));
        marks[mark_words(192) as usize - 1] = 1;
        now(lod.apply_marks(&marks, &bases, 192, &Pace::free()));
        now(lod.schedule(true, &bases, None, &Pace::free()));
        assert_eq!(lod.grids.iter().map(|g| g.n_unseen).collect::<Vec<_>>(), [56, 64, 64]);
        (lod.sweep, lod.read) = Default::default();
        let mut ran = vec![vec![0; 64]; 3];
        while lod.sweep.n < IDLE_SWEEPS {
            let w = now(lod.schedule(true, &bases, None, &Pace::free()));
            for (i, ran) in ran.iter_mut().enumerate() {
                let (o, c, _) = w.dirs[i];
                w.list[o as usize..(o + c) as usize].iter().for_each(|e| ran[((e >> 2) / DIRS) as usize] += 1);
            }
        }
        for (i, ran) in ran.iter().enumerate() {
            for (k, &n) in ran.iter().enumerate() {
                let all = i == 2 || i == 0 && k % 8 == 0;
                assert_eq!(n, DIRS * if all { IDLE_SWEEPS as u32 } else { 1 }, "level {i}, probe {k}");
            }
        }
        let at = MovedPose { c: [0.2; 3], r: 0.1, bc: [0.2; 3], ax: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], h: [0.1; 3], glows: 0 };
        now(lod.mark_moved(&[at], &Pace::free()));
        let owe = |i: usize| (0..64).filter(|&k| lod.grids[i].owed.free(k) < lod.grids[i].sub_pp as usize).collect::<Vec<_>>();
        assert!(!owe(0).is_empty() && owe(0).iter().all(|k| k % 8 == 0) && owe(1).is_empty() && owe(2).len() > owe(0).len());
    }

    /// A sweep runs every direction of every active probe once, direction by direction and for each the parents'
    /// level before the children's, whatever its frames' budget.
    #[test]
    fn a_sweep_runs_every_direction_once() {
        for budget in [24, 60, 1000] {
            let mut lod = two_levels();
            now(lod.schedule(false, &[0, 10], None, &Pace::free()));
            lod.sweep = Sweep::default();
            let mut ran: Vec<(u32, usize, u32)> = vec![];
            for f in 0.. {
                assert!(f < 1000, "the sweep ends");
                let start = lod.sweep.dir;
                let w = now(lod.schedule(false, &[0, 10], Some(budget), &Pace::free()));
                assert!(w.work <= budget && w.seg.iter().all(|s| s.1 == 0), "{:?}", w);
                // (a frame's entries run parents first, whatever the lists' order)
                let mut one: Vec<(u32, usize, u32)> = vec![];
                for i in [1, 0] {
                    let (o, c, t) = w.dirs[i];
                    assert!(c == 0 || t == [1, 4][i]);
                    one.extend(w.list[o as usize..(o + c) as usize].iter().map(|e| ((e >> 2) % DIRS, 1 - i, (e >> 2) / DIRS)));
                }
                one.sort_by_key(|r| (r.0 + DIRS - start) % DIRS);
                ran.extend(one);
                if lod.sweep.dir < start {
                    break;
                }
            }
            let n: Vec<u32> = lod.grids.iter().map(|g| g.n_act as u32).collect();
            assert!(n[0] > 0 && n[1] > 0);
            let one = ((n[0] + n[1]) * DIRS) as usize;
            assert!(ran.len() >= one, "{} of {one}", ran.len());
            // (in this order, each once; what follows is the next sweep's)
            assert!(ran[..one].windows(2).all(|p| p[0] < p[1]), "{ran:?}");
        }
    }

    /// What is read follows the light at its own pace, however many probes nothing reads are held beside it; those still get their sweeps, and
    /// a probe that nothing reads any more doesn't wait with the needed ones.
    #[test]
    fn read_probes_sweep_ahead_of_the_rest() {
        let p: Vec<[f32; 4]> = (0..4096).map(|k| [(k % 16) as f32 + 0.5, (k / 16 % 16) as f32 + 0.5, (k / 256) as f32 + 0.5, 1.0].map(|v| v * 0.1)).collect();
        // (stacks of one level that is not a fine one: none is skipped)
        let level = |r| (0.1, p.as_slice(), [16usize; 3], units_per_probe(r));
        let mut lod = one_stack(&[level(4), level(4), level(8)]);
        lod.set_shells(&[(0.0, 0.2, 4), (0.0, 0.2, 4), (0.2, 0.6, 8)]);
        now(lod.update_active([0.0; 3], 10.0, &Pace::free()));
        let bases = [0, 4096, 8192];
        now(lod.schedule(true, &bases, None, &Pace::free()));
        lod.grids.iter_mut().for_each(|g| g.pend.fill(true));
        heat_all(&mut lod);
        let mut marks = vec![0u32; mark_words(12288) as usize + 3];
        let read = |k: usize| k >= 8192 && k % 32 == 0;
        (0..12288).filter(|&k| read(k)).for_each(|k| marks[k / 16] |= 1 << (2 * (k % 16)));
        marks[mark_words(12288) as usize - 1] = 1;
        now(lod.apply_marks(&marks, &bases, 12288, &Pace::free()));
        // 128 read probes of 64 texels: at most 16 frames for a sweep of theirs, in which the others don't get through once
        let budget = 2 * 1024;
        let mut ran = vec![0u32; 4096];
        for _ in 0..24 {
            let w = now(lod.schedule(true, &bases, Some(budget), &Pace::free()));
            assert!(w.work <= budget, "{w:?}");
            let (o, c, _) = w.dirs[2];
            w.list[o as usize..(o + c) as usize].iter().for_each(|e| ran[((e >> 2) / DIRS) as usize] += 1);
        }
        assert!((0..4096).filter(|&k| read(8192 + k)).all(|k| ran[k] >= DIRS), "{ran:?}");
        assert!((0..4096).filter(|&k| !read(8192 + k)).any(|k| ran[k] > 0) && lod.sweep.n == 0);
        assert!(lod.grids.iter().all(|g| g.pend.iter().enumerate().all(|(k, &p)| !p || g.seen[k] != 0)));
    }

    /// The first eighth of the phases is one cell of every 2³ block.
    #[test]
    fn phases_spread_over_space() {
        let mut seen = [0; 64];
        for c in 0..64 {
            let p = [(c & 3) as f32 + 0.3, (c >> 2 & 3) as f32 + 0.7, (c >> 4) as f32 + 0.5];
            let f = cell_phase(p, [0.0; 3], 1.0);
            seen[f as usize] += 1;
            let q = cell_phase([p[0] + 2.0, p[1], p[2]], [0.0; 3], 1.0);
            assert_eq!(f / 8, q / 8);
        }
        assert_eq!(seen, [1; 64]);
    }
}
