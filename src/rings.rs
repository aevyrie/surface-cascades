//! Probe rings (docs/ALGORITHM.md, "Probe rings"): ring-restarted cascade stacks that follow the camera.
//!
//! Stack j is the cascade of `nls` levels with base spacing sb = s0·2^j; level entry e = j·nls + k has spacing
//! s = sb·2^k on the plain cascade's lattice (cells counted from the scene bounds' corner, the anchor). Lookups read
//! stack j inside its selection box, the camera ± K·sb, crossfading to stack j+1 across a band of BAND_CELLS·sb
//! inside its faces. Entry e stores probes in a window of cells around the camera covering that box, its band and
//! a cell of trilinear support (level 0), widened by one of its own cells above (level 0's parents), plus its lag: the
//! window moves by whole cells when the camera is more than LAG base cells (at least 3/4 of a cell) off its centre. An
//! axis the window spans whole stays put.
//!
//! Each entry keeps a fixed pool of probe slots and a toroidal cell index (world cell a at (a mod dims)): a move frees
//! the slots of the cells that left, and the cells that entered are snapped (`snapper::snap_cell`, the rule that places
//! the whole grid). A cell that comes back while the slot it left is still free takes that slot back (free slots are
//! reused longest-free first), with the same probe, so the slot's light visibility words on the GPU stay valid
//! (`SlotState::Kept`, ring_reset.wgsl). The GPU sees slots as probes; a free slot sits far away, unindexed and unlinked. An
//! entry keeps every snapped cell of its window (`known`) and gives its slots to them by rank (`fit`): free slots
//! first, then, with none free, a cell takes the slot of the resident ranked last if that ranks after it (distance
//! outside the view frustum, then from the eye). An evicted cell stays known and takes a slot back when it ranks high
//! enough again; a point whose cell has no probe reads the coarser levels, up the stack and on through the next stacks'
//! tops (lookup.wgsl `coarser`).
//!
//! No frame waits for any of this. The rings belong to a job (`RingJob`, job.rs) that follows the newest camera
//! (`RingSet::track`) and publishes what it changed in bounded parts (`RingUpdate`): each is complete in itself, its cell
//! index, probes and links agreeing once it is applied whole, so the frame draws with the probes it has and the coarser
//! levels answer where finer ones are still to come. For a camera the job goes through the levels, the coarsest
//! first: it moves the level's window and gives slots to cells it already knows. The rest it snaps in the order in which they
//! are missed (`RingSet::turn`): in view before out of view, and the cells that look biggest beside what the resolution
//! wants there first, so a coarse level comes before a finer one at the same distance and a near level before the same one far
//! off; last what no lookup reads there, and what a view-limited level (below) has out of its slots' reach. A finer
//! level keeps its old window until its turn, so after a jump the light comes back from the coarse levels on while the old
//! place's slots are still being freed. A newer camera takes over between two rounds of snapping; a cell that leaves its
//! window before its turn is never snapped.
//!
//! View-limited entries: a level below ROUND whose intervals end inside its stack's selection box
//! (l0·(2^(k+1) − 1) ≤ K·sb) only gathers light from within the ring, which in-view probes trace in every direction themselves. Its window keeps
//! every snapped cell on the CPU but gives slots only to those inside the view frustum dilated by VIEW_MARGIN of its
//! cells; lookups outside fall back to the coarser levels (lookup.wgsl irr_fallback, as at the scene bounds). The
//! frustum is refitted when the view has turned or moved by REFIT_CELLS of its cells at the window's edge, which leaves
//! VIEW_MARGIN − REFIT_CELLS cells of margin for the time an update takes to reach the frame. Coarser levels stay
//! omnidirectional: hits of in-view probes' rays out of view read them, and a place a turning camera brings into view is
//! lit from them until its finer probes arrive. Env RING_VIEW=0 keeps every level omnidirectional (A/B checks).
//!
//! A stack's top level merges into the next stack's top level (`parent_entry`): the far field keeps the top level's
//! angular resolution, as in the plain cascade, at twice the spacing per stack. The last stack's top traces to the
//! scene diagonal.
//!
//! Env RINGS=0 (identity checks): a scene whose level-0 grid fits SINGLE_CELLS is one stack over its bounds that never
//! moves, the plain cascade.

use crate::job::{Job, Pace};
use crate::light::ProbeData;
use crate::linker::ParentLink;
use crate::scenes::{Bounds, ProbeConfig};
use crate::snapper::{near_block, near_surface, place_level, snap_near, Geometry, Grid, Surface};
use bevy::math::{IVec3, Vec3};
use rayon::prelude::*;

/// how far the camera may move off a window's centre before it moves: this many base cells of the stack, and at
/// least 3/4 of the level's own cell (a window moves by whole cells)
const LAG: f32 = 2.0;
/// largest level-0 grid (cells) kept as a single stack over the scene bounds with RINGS=0
pub const SINGLE_CELLS: f64 = (1u64 << 24) as f64;
/// slots per entry: this many times its initial probes, scaled up by the part of the window outside the scene bounds
/// (a window moving into denser geometry needs more)
const CAP_FACTOR: f32 = 1.25;
/// spare slots at least (a top-level probe of r = 64 is 32 KB of radiance)
const CAP_MIN: usize = 16;
/// How many of the cells near the surface an estimate of an entry's probes snaps (`RingSet::sized`; picked by a hash of the
/// cell, so a regular scene's lattice doesn't alias with it): while the size is far off, and to pick it.
const ESTIMATE_CELLS: [usize; 2] = [2048, 32768];
/// the bytes over the most that fit from which the finer estimates take over
const ESTIMATE_CLOSE: f32 = 1.25;
/// The levels placed before the first frame, coarsest first: as many as have this many cells near the surface.
const FIRST_CELLS: usize = 1 << 15;
/// steps of RingSet::sized's K grid per halving
const K_STEPS: f32 = 64.0;
/// The most an update changes (`RingUpdate`): slots, and links (but for the children of its last changed parent). The
/// texels of its fresh probes are bounded too (`RingJob::follow`): each traces its whole map on the frame it arrives.
const UPDATE_SLOTS: usize = 4096;
const UPDATE_LINKS: usize = 8192;
/// updates published and not yet taken at most; the job waits to publish more
const QUEUED: usize = 2;
/// cells or blocks looked up between two pauses of the sizing (natively, where nothing waits, all)
const GROUP: usize = if cfg!(target_arch = "wasm32") { 256 } else { usize::MAX };
/// chunks snapped between two looks for a newer camera, or on the web's one thread for whether a start has `enough`, and
/// in a start with threads (`RingSet::place`)
const ROUND_CHUNKS: [usize; 2] = [4, 64];
/// with helpers (crew.rs): chunks to a job of theirs (cells near surfaces, which cost the most, lie unevenly); jobs each of
/// them has at once, a few frames' work, so that none runs dry between two looks at the answers; looks in a row that find
/// no answer before the job goes on without them
const CREW_CHUNKS: usize = 2;
const CREW_AHEAD: usize = 8;
const CREW_PATIENCE: usize = 600;

/// The cells the estimates of `RingSet::sized` have snapped, which its first placement takes, by spacing (bits) and cell: those far from the surface
/// (snapper::near_surface) as bits of 8³ blocks, and those near it with their probe (snapper::snap_near)
#[derive(Default)]
struct SnapMemo(std::sync::RwLock<SnapCells>);

#[derive(Default)]
struct SnapCells {
    far: bevy::platform::collections::HashMap<(u32, IVec3), [u64; 8]>,
    near: bevy::platform::collections::HashMap<(u32, IVec3), Option<(Vec3, Vec3)>>,
    /// entries of which every probe is there (`FirstProbes`): their other cells have none
    whole: Vec<usize>,
}

impl SnapCells {
    fn bit(a: IVec3) -> (IVec3, usize) {
        let i = a.rem_euclid(IVec3::splat(8));
        (a.div_euclid(IVec3::splat(8)), (i.x + 8 * (i.y + 8 * i.z)) as usize)
    }
    /// cell a's probe at spacing (bits) s, if it was snapped (Some(None): none)
    fn get(&self, s: u32, a: IVec3) -> Option<Option<(Vec3, Vec3)>> {
        let (b, i) = Self::bit(a);
        if self.far.get(&(s, b)).is_some_and(|w| w[i / 64] >> (i % 64) & 1 == 1) {
            return Some(None);
        }
        self.near.get(&(s, a)).copied()
    }
    /// cell a snapped: near the surface with probe r, else far
    fn put(&mut self, s: u32, a: IVec3, near: bool, r: Option<(Vec3, Vec3)>) {
        if near {
            self.near.insert((s, a), r);
        } else {
            let (b, i) = Self::bit(a);
            self.far.entry((s, b)).or_default()[i / 64] |= 1 << (i % 64);
        }
    }
}

/// The slots of the entries `RingSet::build` makes.
#[derive(Clone, Copy)]
enum Slots<'a> {
    /// from an estimate of their probes that snaps this many of an entry's cells near the surface
    Estimate(usize, &'a SnapMemo),
    /// these
    Known(&'a [u32]),
}

/// The probes of the levels a start places first (`RingSet::snap_first`): per level its entry, and (cell, position, normal)
/// of each.
#[derive(Default, PartialEq)]
pub struct FirstProbes(Vec<(usize, Vec<(IVec3, Vec3, Vec3)>)>);

impl FirstProbes {
    /// For `RingSet::first_from`: per level its entry and its probes' number, then all levels' probes, number by number.
    pub fn bytes(&self) -> Vec<u8> {
        let head = std::iter::once(self.0.len() as u32).chain(self.0.iter().flat_map(|(e, p)| [*e as u32, p.len() as u32]));
        let words = |(a, p, n): &(IVec3, Vec3, Vec3)| [a.to_array().map(|x| x as u32), p.to_array().map(f32::to_bits), n.to_array().map(f32::to_bits)];
        let probes = || self.0.iter().flat_map(|(_, p)| p.iter().map(words));
        head.chain((0..9).flat_map(|i| probes().map(move |w| w[i / 3][i % 3]))).flat_map(u32::to_le_bytes).collect()
    }
}

/// `FirstProbes` and the version of what snaps them, as SIZES (the test `first_probes_output`).
const FIRST: &str = "first probes 2";
/// `RingSet::sizes` and the version of the search that finds them. Any change to what `RingSet::sized` finds for the same
/// inputs changes it (the test `sizes_output` holds a hash of one search's, so a change that does not fails).
const SIZES: &str = "ring sizes 2";
/// a free slot's position: far outside any window
pub const FAR: Vec3 = Vec3::splat(1e9);
/// crossfade band at each selection box face, in base cells of the stack
pub const BAND_CELLS: f32 = 2.0;
/// most stacks (entries.wgsl ring_lo / ring_hi)
pub const MAX_STACKS: usize = 16;
/// view-limited entries: frustum dilation in the level's cells (trilinear support, the parents' support and slack)
const VIEW_MARGIN: f32 = 3.0;
/// view-limited entries: refit when the view has turned or moved by this many of the level's cells at the window's
/// edge (VIEW_MARGIN − REFIT_CELLS cells of margin remain: trilinear support and the parents' support)
const REFIT_CELLS: f32 = 1.0;
/// the first level of a stack that is never view-limited
const ROUND: usize = 2;
/// The camera's view frustum (view-limited entries).
#[derive(Clone, Copy, PartialEq)]
pub struct View {
    pub eye: Vec3,
    pub fw: Vec3,
    pub rt: Vec3,
    pub up: Vec3,
    pub tan_h: f32,
    pub aspect: f32,
}

impl View {
    /// distance of p outside the frustum (side planes through the eye, and the eye's plane); ≤ 0 inside
    fn outside(&self, p: Vec3) -> f32 {
        let d = p - self.eye;
        let z = d.dot(self.fw);
        let (tx, ty) = (self.tan_h * self.aspect, self.tan_h);
        let sx = (d.dot(self.rt).abs() - tx * z) / (1.0 + tx * tx).sqrt();
        let sy = (d.dot(self.up).abs() - ty * z) / (1.0 + ty * ty).sqrt();
        sx.max(sy).max(-z)
    }
}

/// A probe's rank for a slot (lower first): its distance outside the view frustum (0 inside), then from the eye; all
/// equal without a view
fn rank(view: Option<View>, p: Vec3) -> (f32, f32) {
    view.map_or((0.0, 0.0), |v| (v.outside(p).max(0.0), p.distance(v.eye)))
}
fn rank_cmp(a: (f32, f32), b: (f32, f32)) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// When a chunk of cells is snapped (`RingSet::turn`), the first the least.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Turn {
    class: u8,
    /// its spacing beside the one wanted there
    size: f32,
    /// from the camera (m)
    d: f32,
}

impl Eq for Turn {}

impl Ord for Turn {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.class.cmp(&o.class).then(o.size.total_cmp(&self.size)).then(self.d.total_cmp(&o.d))
    }
}

impl PartialOrd for Turn {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// cells along a side of the chunks an entry keeps its snapped cells in
const CHUNK: i32 = 8;

/// An entry's snapped cells with their probes, by chunk of CHUNK³ cells: a refit passes by the chunks whose cells all
/// keep their slots, or all go on without one, so it costs what the view's edge crosses and not the whole window.
#[derive(Default)]
struct Known {
    chunks: std::collections::BTreeMap<[i32; 3], Chunk>,
    n: usize,
}

#[derive(Default)]
struct Chunk {
    cells: Vec<(IVec3, Vec3, Vec3)>,
    /// how many of them have a slot
    held: usize,
    /// a box holding their probes
    lo: Vec3,
    hi: Vec3,
}

impl Known {
    fn key(a: IVec3) -> [i32; 3] {
        a.div_euclid(IVec3::splat(CHUNK)).to_array()
    }
    fn extend(&mut self, cells: impl IntoIterator<Item = (IVec3, Vec3, Vec3)>) {
        for c in cells {
            let ch = self.chunks.entry(Self::key(c.0)).or_insert_with(|| Chunk { lo: c.1, hi: c.1, ..Default::default() });
            (ch.lo, ch.hi) = (ch.lo.min(c.1), ch.hi.max(c.1));
            ch.cells.push(c);
            self.n += 1;
        }
    }
    /// cell a took a slot (1) or gave it up (-1)
    fn hold(&mut self, a: IVec3, by: isize) {
        if let Some(c) = self.chunks.get_mut(&Self::key(a)) {
            c.held = c.held.wrapping_add_signed(by);
        }
    }
    /// Forgets chunk k's cells outside the window (org, dims): they gave up their slots first.
    fn crop(&mut self, k: [i32; 3], org: IVec3, dims: IVec3) {
        let Some(c) = self.chunks.get_mut(&k) else { return };
        let was = c.cells.len();
        c.cells.retain(|w| within(w.0, org, dims));
        self.n -= was - c.cells.len();
        if c.cells.is_empty() {
            self.chunks.remove(&k);
        }
    }
}

/// Cells still to be snapped: per chunk the bits of its cells (x fastest).
#[derive(Default)]
struct Pending {
    chunks: std::collections::BTreeMap<[i32; 3], [u64; 8]>,
}

impl Pending {
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
    /// how many there are
    fn cells(&self) -> usize {
        self.chunks.values().flatten().map(|w| w.count_ones() as usize).sum()
    }
    /// Adds the cells of chunk k that the window (org, dims) holds and the window (old, dims), if any, doesn't, inside grid g.
    fn add(&mut self, k: [i32; 3], org: IVec3, old: Option<IVec3>, dims: IVec3, g: &Grid) {
        if old.is_some_and(|o| chunk_within(k, o, dims)) {
            return;
        }
        let bits = chunk_bits(k, |a| within(a, org, dims) && !old.is_some_and(|o| within(a, o, dims)) && g.contains(a));
        if bits != [0; 8] {
            let c = self.chunks.entry(k).or_default();
            (0..8).for_each(|i| c[i] |= bits[i]);
        }
    }
    /// Forgets the cells outside the window (org, dims).
    fn crop(&mut self, org: IVec3, dims: IVec3) {
        self.chunks.retain(|&k, c| {
            if !chunk_within(k, org, dims) {
                let bits = chunk_bits(k, |a| within(a, org, dims));
                (0..8).for_each(|i| c[i] &= bits[i]);
            }
            *c != [0; 8]
        });
    }
    fn all(&self) -> Vec<IVec3> {
        let mut out = vec![];
        self.chunks.iter().for_each(|(&k, &c)| Self::cells_of(k, c, &mut out));
        out
    }
    /// Takes out chunk k's cells.
    fn take(&mut self, k: [i32; 3], out: &mut Vec<IVec3>) {
        if let Some(c) = self.chunks.remove(&k) {
            Self::cells_of(k, c, out);
        }
    }
    fn cells_of(k: [i32; 3], c: [u64; 8], out: &mut Vec<IVec3>) {
        let o = IVec3::from_array(k) * CHUNK;
        for (i, mut w) in c.into_iter().enumerate() {
            while w != 0 {
                let b = (64 * i) as i32 + w.trailing_zeros() as i32;
                out.push(o + IVec3::new(b % CHUNK, b / CHUNK % CHUNK, b / (CHUNK * CHUNK)));
                w &= w - 1;
            }
        }
    }
}

/// The bits (x fastest) of the cells of chunk k that `of` holds for.
fn chunk_bits(k: [i32; 3], of: impl Fn(IVec3) -> bool) -> [u64; 8] {
    let o = IVec3::from_array(k) * CHUNK;
    let mut c = [0; 8];
    for b in 0..CHUNK * CHUNK * CHUNK {
        if of(o + IVec3::new(b % CHUNK, b / CHUNK % CHUNK, b / (CHUNK * CHUNK))) {
            c[b as usize / 64] |= 1 << (b % 64);
        }
    }
    c
}

/// The chunks that hold a cell of the window (org, dims).
fn window_chunks(org: IVec3, dims: IVec3) -> impl Iterator<Item = [i32; 3]> {
    let lo = org.div_euclid(IVec3::splat(CHUNK));
    let hi = (org + dims - 1).div_euclid(IVec3::splat(CHUNK));
    window_cells(lo, hi - lo + 1).map(|a| a.to_array())
}

/// The chunks with a cell of the window (org, dims) inside grid g that may hold a probe: found from blocks of 2^i chunks
/// down, passing by those the field shows far from every surface. `pause` is awaited between groups of lookups.
async fn near_chunks<S: Surface + ?Sized>(sdf: &S, g: &Grid, org: IVec3, dims: IVec3, pause: &impl AsyncFn()) -> Vec<[i32; 3]> {
    let (lo, hi) = (org.max(IVec3::ZERO), (org + dims).min(g.dims));
    if hi.cmple(lo).any() {
        return vec![];
    }
    let c = IVec3::splat(CHUNK);
    let (lo, hi) = (lo.div_euclid(c), (hi - 1).div_euclid(c) + 1);
    let mut side = ((hi - lo).max_element() as u32).next_power_of_two() as i32;
    let mut at = vec![lo];
    while side > 1 {
        side /= 2;
        let mut near = vec![];
        for group in at.chunks(GROUP / 8) {
            near.par_extend(
                group
                    .par_iter()
                    .flat_map_iter(|&b| (0..8).map(move |j| b + corner(j) * side))
                    .filter(|b| b.cmplt(hi).all() && near_block(sdf, g, *b * CHUNK, side * CHUNK)),
            );
            pause().await;
        }
        at = near;
    }
    at.into_iter().map(|b| b.to_array()).collect()
}

fn within(a: IVec3, org: IVec3, dims: IVec3) -> bool {
    (a - org).cmpge(IVec3::ZERO).all() && (a - org).cmplt(dims).all()
}
/// whether the window holds every cell of chunk k
fn chunk_within(k: [i32; 3], org: IVec3, dims: IVec3) -> bool {
    let a = IVec3::from_array(k) * CHUNK;
    within(a, org, dims) && within(a + CHUNK - 1, org, dims)
}

pub struct Entry {
    pub s: f32,
    /// the level's lattice over the scene bounds (cells a probe may take)
    grid: Grid,
    /// window size (cells) and origin (cells from the anchor)
    pub dims: IVec3,
    pub org: IVec3,
    /// toroidal cell -> slot (-1: no probe)
    pub slot_of: Vec<i32>,
    /// slot -> its cell (from the anchor); None: free
    cell_of: Vec<Option<IVec3>>,
    /// free slots, the longest free first (lazily: a slot taken back by its cell stays listed until popped)
    free: std::collections::VecDeque<u32>,
    n_free: usize,
    /// per free slot: the cell it last held, with that cell's probe (position, normal); `held` maps such cells back
    left: Vec<Option<(IVec3, Vec3, Vec3)>>,
    held: bevy::platform::collections::HashMap<IVec3, u32>,
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    /// per slot: parents in the parent entry (empty for an entry without one)
    pub links: Vec<ParentLink>,
    /// cells that found no free slot (since the start)
    pub overflow: usize,
    /// axes along which the window follows the camera
    moving: [bool; 3],
    /// camera offset from the window's centre (cells) that moves it
    lag: f32,
    /// every snapped cell of the window with its probe: slots hold as many as fit, ranked by the view (`fit`)
    known: Known,
    /// view-limited: slots only for known cells in the dilated frustum
    limited: bool,
    /// the view of the last fit (None: none yet, or fitted without a view)
    last: Option<View>,
    /// cells that entered the window and are still to be snapped
    pending: Pending,
    /// known cells wait for a slot: some found none free, and slots were freed or cells taken in since
    owed: bool,
    /// the last fit left cells it wanted without a slot
    short: bool,
    /// its slots by the parent cell their links start from (empty without a parent entry)
    kids: Kids,
    /// changed since the last update: the window's place, slots (position, normal), toroidal index cells, and slots
    /// whose links may have (each listed once: `marked`)
    moved: bool,
    dirty_slots: Vec<u32>,
    dirty_cells: Vec<u32>,
    dirty_links: Vec<u32>,
    marked: Vec<bool>,
    /// per slot what it took in since the last update
    state: Vec<SlotState>,
}

/// What a slot took in since the last update: nothing, a new probe, or back the one it last held.
#[derive(Clone, Copy, PartialEq, Default)]
enum SlotState {
    #[default]
    Same,
    Fresh,
    Kept,
}

/// An entry's slots listed by the lowest of the 8 parent cells their links lead to (link_base; at its place in the parent
/// entry's toroidal index), so that a parent cell that changes finds the probes that merge it.
#[derive(Default)]
struct Kids {
    first: Vec<i32>,
    next: Vec<i32>,
    prev: Vec<i32>,
    /// slot -> the list it is in (u32::MAX: none)
    at: Vec<u32>,
}

impl Kids {
    fn new(cells: usize, slots: usize) -> Self {
        Self { first: vec![-1; cells], next: vec![-1; slots], prev: vec![-1; slots], at: vec![u32::MAX; slots] }
    }
    fn add(&mut self, k: usize, t: usize) {
        let f = std::mem::replace(&mut self.first[t], k as i32);
        (self.at[k], self.next[k], self.prev[k]) = (t as u32, f, -1);
        if f >= 0 {
            self.prev[f as usize] = k as i32;
        }
    }
    fn remove(&mut self, k: usize) {
        let t = std::mem::replace(&mut self.at[k], u32::MAX);
        if t == u32::MAX {
            return;
        }
        let (p, n) = (self.prev[k], self.next[k]);
        if p >= 0 { self.next[p as usize] = n } else { self.first[t as usize] = n }
        if n >= 0 {
            self.prev[n as usize] = p;
        }
    }
    fn list(&self, t: usize) -> impl Iterator<Item = usize> {
        let mut k = self.first[t];
        std::iter::from_fn(move || {
            let i = usize::try_from(k).ok()?;
            k = self.next[i];
            Some(i)
        })
    }
}

impl Entry {
    fn empty(s: f32, grid: Grid) -> Self {
        Entry {
            s,
            grid,
            dims: IVec3::ONE,
            org: IVec3::ZERO,
            slot_of: vec![-1],
            cell_of: vec![],
            free: Default::default(),
            n_free: 0,
            left: vec![],
            held: Default::default(),
            pos: vec![],
            nrm: vec![],
            links: vec![],
            overflow: 0,
            moving: [false; 3],
            lag: f32::INFINITY,
            known: Known::default(),
            limited: false,
            last: None,
            pending: Default::default(),
            owed: false,
            short: false,
            kids: Kids::default(),
            moved: false,
            dirty_slots: vec![],
            dirty_cells: vec![],
            dirty_links: vec![],
            marked: vec![],
            state: vec![],
        }
    }
    /// Makes room for `cap` slots, all free.
    fn set_cap(&mut self, cap: usize) {
        self.pos = vec![FAR; cap];
        self.nrm = vec![Vec3::ZERO; cap];
        self.cell_of = vec![None; cap];
        self.free = (0..cap as u32).collect();
        self.n_free = cap;
        self.left = vec![None; cap];
        self.state = vec![SlotState::Same; cap];
        self.marked = vec![false; cap];
    }
    /// Slot k's links may have changed (once there are any). Whether it was not listed yet.
    fn mark(&mut self, k: usize) -> bool {
        let new = !self.links.is_empty() && !std::mem::replace(&mut self.marked[k], true);
        if new {
            self.dirty_links.push(k as u32);
        }
        new
    }
    #[cfg(test)]
    fn is_view_limited(&self) -> bool {
        self.limited
    }
    fn tc(&self, a: IVec3) -> usize {
        let t = a.rem_euclid(self.dims);
        (t.x + self.dims.x * (t.y + self.dims.y * t.z)) as usize
    }
    fn inside(&self, a: IVec3) -> bool {
        within(a, self.org, self.dims)
    }
    /// slot of cell a (from the anchor), or -1
    fn slot_at(&self, a: IVec3) -> i32 {
        if self.inside(a) { self.slot_of[self.tc(a)] } else { -1 }
    }
    pub fn cap(&self) -> usize {
        self.pos.len()
    }
    /// slot k's cell, if it holds one
    pub fn cell(&self, k: usize) -> Option<IVec3> {
        self.cell_of[k]
    }
    pub fn count(&self) -> usize {
        self.cap() - self.n_free
    }
    /// window origin offset into the toroidal index (org mod dims), as the shaders apply it
    pub fn torus(&self) -> IVec3 {
        self.org.rem_euclid(self.dims)
    }
    /// A slot for cell a (probe p, n): the slot that last held it with the same probe if it is still free (its data on
    /// the GPU is that probe's), else the slot free the longest.
    fn alloc(&mut self, a: IVec3, p: Vec3, n: Vec3) -> Option<u32> {
        let back = self.held.remove(&a).filter(|&k| self.left[k as usize] == Some((a, p, n)));
        let state = if back.is_some() { SlotState::Kept } else { SlotState::Fresh };
        let k = match back {
            Some(k) => k,
            None => {
                let Some(k) = std::iter::from_fn(|| self.free.pop_front()).find(|&k| self.cell_of[k as usize].is_none()) else {
                    self.overflow += 1;
                    return None;
                };
                if let Some((b, _, _)) = self.left[k as usize] {
                    if self.held.get(&b) == Some(&k) {
                        self.held.remove(&b);
                    }
                }
                k
            }
        };
        self.left[k as usize] = None;
        self.n_free -= 1;
        let t = self.tc(a);
        self.slot_of[t] = k as i32;
        self.cell_of[k as usize] = Some(a);
        self.pos[k as usize] = p;
        self.nrm[k as usize] = n;
        self.state[k as usize] = state;
        self.known.hold(a, 1);
        self.dirty_slots.push(k);
        self.dirty_cells.push(t as u32);
        Some(k)
    }
    /// Frees slot k: the cell it held.
    fn release(&mut self, k: usize) -> Option<IVec3> {
        self.cell_of[k].take().inspect(|&a| {
            let t = self.tc(a);
            self.slot_of[t] = -1;
            // a probe no update has published never reached the GPU: the slot's data there is not its
            if self.state[k] != SlotState::Fresh {
                self.left[k] = Some((a, self.pos[k], self.nrm[k]));
                self.held.insert(a, k as u32);
            }
            self.pos[k] = FAR;
            self.nrm[k] = Vec3::ZERO;
            self.free.push_back(k as u32);
            self.n_free += 1;
            if self.free.len() > 2 * self.cap() {
                // drop the listings of slots taken back (and repeats), keeping the order
                let mut listed = vec![false; self.cap()];
                let cell_of = &self.cell_of;
                self.free.retain(|&j| cell_of[j as usize].is_none() && !std::mem::replace(&mut listed[j as usize], true));
            }
            self.known.hold(a, -1);
            self.dirty_slots.push(k as u32);
            self.dirty_cells.push(t as u32);
        })
    }
}

/// Where the stacks' selection boxes lie for a camera.
#[derive(Clone, Copy)]
pub struct Boxes {
    pub nls: usize,
    pub stacks: usize,
    pub s0: f32,
    /// selection half-extent in base cells
    pub k: f32,
    anchor: Vec3,
    bmax: Vec3,
    /// one stack over the bounds that never moves
    pub single: bool,
}

impl Boxes {
    /// base spacing of stack j
    pub fn sb(&self, j: usize) -> f32 {
        self.s0 * 2f32.powi(j as i32)
    }
    /// stack j's selection box at camera cam (the last stack: everything), and its band; faces beyond the bounds are
    /// open (±1e9)
    pub fn sel_box(&self, j: usize, cam: Vec3) -> (Vec3, Vec3, f32) {
        let band = BAND_CELLS * self.sb(j);
        if self.single || j + 1 == self.stacks {
            return (Vec3::splat(-1e9), Vec3::splat(1e9), band);
        }
        let h = self.k * self.sb(j);
        let lo = Vec3::from_array(std::array::from_fn(|a| if cam[a] - h <= self.anchor[a] { -1e9 } else { cam[a] - h }));
        let hi = Vec3::from_array(std::array::from_fn(|a| if cam[a] + h >= self.bmax[a] { 1e9 } else { cam[a] + h }));
        (lo, hi, band)
    }
}

/// What changed in one entry since the last update; each list sorted by its index, without repeats.
#[derive(Debug, PartialEq)]
pub struct EntryUpdate {
    pub e: usize,
    /// its window's world origin, its offset into the toroidal index, and the scene's lattice in its cells (first and
    /// last cell)
    pub min: Vec3,
    pub torus: IVec3,
    pub lattice: (IVec3, IVec3),
    /// slots: position (FAR: free) and normal
    pub slots: Vec<(u32, Vec3, Vec3)>,
    /// toroidal index cells: the slot, or -1
    pub cells: Vec<(u32, i32)>,
    /// slots' parent links, a change of their parents' included
    pub links: Vec<(u32, ParentLink)>,
    /// the slots that took in a cell, and whether it is the one they last held, with the same probe
    pub fresh: Vec<(u32, bool)>,
    /// the light that slots start with
    pub light: Vec<(u32, ProbeData)>,
}

/// A part of the rings' way to a camera, consistent once applied whole and after the updates before it.
#[derive(Debug, PartialEq)]
pub struct RingUpdate {
    /// the camera it was made for
    pub cam: Vec3,
    pub entries: Vec<EntryUpdate>,
}

/// what the next update holds so far
#[derive(Default, Clone, Copy)]
struct Gathered {
    slots: usize,
    links: usize,
    texels: u64,
}

pub struct RingSet {
    pub boxes: Boxes,
    cfg: ProbeConfig,
    pub entries: Vec<Entry>,
    /// per entry the entries that merge into it
    children: Vec<Vec<usize>>,
    /// the entries, coarsest spacing first
    order: Vec<usize>,
    gathered: Gathered,
    /// what the search for their size snapped (`sized`), until they are placed (`place`)
    snapped: SnapCells,
    /// the light its probes start with, until they have reached a first camera
    light: Option<crate::light::Start>,
}

impl std::ops::Deref for RingSet {
    type Target = Boxes;
    fn deref(&self) -> &Boxes {
        &self.boxes
    }
}

impl RingSet {
    /// `k`: selection half-extent in base cells (main.rs ring_k: where a stack's base spacing projects to the target
    /// probe footprint).
    #[cfg(test)]
    pub fn new<S: Surface + ?Sized>(sdf: &S, bounds: &Bounds, cfg: &ProbeConfig, cam: Vec3, k: f32, view: Option<View>) -> Self {
        bevy::tasks::block_on(async {
            let mut rs = Self::build(sdf, bounds, cfg, cam, k, view, Slots::Estimate(usize::MAX, &SnapMemo::default()), &async || ()).await;
            rs.open(sdf, &async || ()).await;
            rs.place(sdf, cam, view, FirstProbes::default(), || false, &async || ()).await;
            rs
        })
    }

    /// The rings whose buffers fit, `over` (their bytes over the most allowed) at most 1, with the largest selection
    /// half-extent on the grid k·2^(-n/K_STEPS) (n ≥ 0) that fits; no probe placed yet (`place`). The bytes follow from the
    /// entries' slots, which an estimate of their probes sets (ESTIMATE_CELLS; the estimates share the cells they snap), so
    /// what fits here fits. Rough estimates step K down by the bytes' growth with it, a power p (2 at first, a level's
    /// slots growing with its box's area, then measured from the last two sizes), until one is within ESTIMATE_CLOSE; finer
    /// ones bracket the largest fit from there, and bisection finds it. `pause` is awaited between the levels.
    #[allow(clippy::too_many_arguments)]
    pub async fn sized<S: Surface + ?Sized>(
        sdf: &S,
        bounds: &Bounds,
        cfg: &ProbeConfig,
        cam: Vec3,
        k: f32,
        view: Option<View>,
        over: impl Fn(&RingSet) -> f32,
        pause: &impl AsyncFn(),
    ) -> Self {
        let memo = SnapMemo::default();
        let kn = |n: i32| k * 2f32.powf(-n as f32 / K_STEPS);
        // grid step at or below k1 (K never grows past k: n ≥ 0)
        let step = |k1: f32| ((k / k1).log2() * K_STEPS - 1e-3).ceil().max(0.0) as i32;
        let try_n = async |n: i32, cells: usize| {
            let t0 = bevy::platform::time::Instant::now();
            let rs = Self::build(sdf, bounds, cfg, cam, kn(n), view, Slots::Estimate(cells, &memo), pause).await;
            let o = over(&rs);
            println!("probe rings: K {:.1} needs {o:.2} storage bindings ({:.0} ms)", kn(n), t0.elapsed().as_secs_f64() * 1e3);
            (rs, o)
        };
        let [rough, fine] = ESTIMATE_CELLS;
        let (mut last, mut p): (Option<(f32, f32)>, f32) = (None, 2.0);
        let mut n = 0;
        loop {
            let (rs, o) = try_n(n, rough).await;
            if rs.single {
                return rs; // a single stack over the bounds is built whole
            }
            if o <= ESTIMATE_CLOSE {
                break;
            }
            n = step(shrink(&mut last, &mut p, kn(n), o)).max(n + 1);
        }
        // bracket: fits at n_fit, not at n_over (n_over < n_fit)
        let (mut n_over, mut fit): (i32, Option<(i32, RingSet)>) = (-1, None);
        last = None;
        while fit.is_none() {
            let (rs, o) = try_n(n, fine).await;
            if o <= 1.0 {
                fit = Some((n, rs));
            } else {
                assert!(kn(n) >= 4.0, "probe rings: no selection box fits one storage binding");
                n_over = n;
                n = step(shrink(&mut last, &mut p, kn(n), o)).max(n + 1);
            }
        }
        let (mut n_fit, mut best) = fit.unwrap();
        while n_over < 0 && n_fit > 0 {
            let up = step(kn(n_fit) * (1.0 / over(&best)).powf(1.0 / p) * 1.03).min(n_fit - 1);
            let (rs, o) = try_n(up, fine).await;
            if o <= 1.0 {
                (n_fit, best) = (up, rs);
            } else {
                n_over = up;
            }
        }
        while n_fit - n_over > 1 {
            let mid = (n_fit + n_over) / 2;
            let (rs, o) = try_n(mid, fine).await;
            if o <= 1.0 {
                (n_fit, best) = (mid, rs);
            } else {
                n_over = mid;
            }
        }
        best.snapped = memo.0.into_inner().unwrap();
        best
    }

    /// What `sized` found, for `of_sizes`: K, and the entries' slots.
    pub fn sizes(&self) -> Vec<u8> {
        let slots = self.entries.iter().map(|en| en.cap() as u32);
        std::iter::once(self.k.to_bits()).chain(slots).flat_map(u32::to_le_bytes).collect()
    }

    /// The rings `sized` returned for the same inputs, from their `sizes`: without its search. None if they aren't sizes of
    /// such rings.
    #[allow(clippy::too_many_arguments)]
    pub async fn of_sizes<S: Surface + ?Sized>(
        sdf: &S,
        bounds: &Bounds,
        cfg: &ProbeConfig,
        cam: Vec3,
        k: f32,
        view: Option<View>,
        over: impl Fn(&RingSet) -> f32,
        sizes: &[u8],
        pause: &impl AsyncFn(),
    ) -> Option<Self> {
        let w: Vec<u32> = sizes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let (&k1, slots) = w.split_first()?;
        let k1 = f32::from_bits(k1);
        if !(k1 >= 1.0 && k1 <= k) {
            return None;
        }
        let rs = Self::build(sdf, bounds, cfg, cam, k1, view, Slots::Known(slots), pause).await;
        (rs.entries.len() == slots.len() && over(&rs) <= 1.0).then_some(rs)
    }

    /// The name of `sizes` for these inputs of `sized`: `geometry` the hash of what `sdf` is made of, `most` the binding
    /// size `over` measures against.
    pub fn sizes_name(geometry: &blake3::Hash, bounds: &Bounds, cfg: &ProbeConfig, cam: Vec3, k: f32, view: &View, most: f32) -> crate::stored::Name {
        let ProbeConfig { s0, levels, l0, offset, max_ray, volumes } = *cfg;
        let View { eye, fw, rt, up, tan_h, aspect } = *view;
        let boxes: Vec<f32> = std::iter::once(bounds).chain(volumes).flat_map(|b| [b.min, b.size]).flat_map(|v| v.to_array()).collect();
        let opt = |o: Option<f32>| [o.is_some() as u32 as f32, o.unwrap_or(0.0)];
        crate::stored::Name::new(SIZES)
            .hash(geometry)
            .u32s(&[boxes.len() as u32, levels as u32])
            .f32s(&boxes)
            .f32s(&[[s0, offset], opt(l0), opt(max_ray), [k, most], [tan_h, aspect]].concat())
            .f32s(&[cam, eye, fw, rt, up].map(|v| v.to_array()).concat())
    }

    /// Finds the cells a first camera's placement has to snap (`place`).
    pub async fn open<S: Surface + ?Sized>(&mut self, sdf: &S, pause: &impl AsyncFn()) {
        if self.single {
            return;
        }
        for en in &mut self.entries {
            for k in near_chunks(sdf, &en.grid, en.org, en.dims, pause).await {
                en.pending.add(k, en.org, None, en.dims, &en.grid);
            }
        }
        self.start_links();
    }

    /// The levels a start places first, of those `open` found the cells of: the coarsest, FIRST_CELLS together.
    fn first(&self) -> &[usize] {
        let mut n = 0;
        let first = self.order.iter().take_while(|&&e| {
            n += self.entries[e].pending.cells();
            n <= FIRST_CELLS
        });
        &self.order[..first.count().max(1).min(self.order.len())]
    }

    /// The probes of the levels placed first, for `place`.
    pub async fn snap_first<S: Surface + ?Sized>(&self, sdf: &S, pause: &impl AsyncFn()) -> FirstProbes {
        crate::job::in_slices(pause, async |pace| {
            let mut io = Io { pace, ..Io::alone() };
            let cells: Vec<_> = self.first().iter().map(|&e| (e, self.entries[e].pending.all())).collect();
            FirstProbes(self.snap_round(sdf, &cells, &mut io).await)
        })
        .await
    }

    /// `snap_first`'s result for the same rings, from its bytes. None if they aren't the probes of such levels.
    pub fn first_from(&self, b: &[u8]) -> Option<FirstProbes> {
        let w: Vec<u32> = b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let first = self.first();
        let head = w.get(1..1 + 2 * first.len()).filter(|_| w[0] as usize == first.len())?;
        let w = &w[1 + head.len()..];
        let n = w.len() / 9;
        let col = |i: usize, k: usize| w[i * n + k];
        let v = |i: usize, k: usize| Vec3::from_array([0, 1, 2].map(|c| f32::from_bits(col(i + c, k))));
        let mut at = 0;
        let mut levels = vec![];
        for (h, &e) in head.chunks_exact(2).zip(first) {
            let (from, to) = (at, at + h[1] as usize);
            if h[0] as usize != e || to > n {
                return None;
            }
            levels.push((e, (from..to).map(|k| (IVec3::from_array([0, 1, 2].map(|c| col(c, k) as i32)), v(3, k), v(6, k))).collect()));
            at = to;
        }
        (at == n && b.len() == 4 * (1 + head.len() + 9 * n)).then_some(FirstProbes(levels))
    }

    /// The name of `snap_first`'s result for rings of the sizes of this name (`sizes_name`).
    pub fn first_name(sizes: &crate::stored::Name) -> crate::stored::Name {
        crate::stored::Name::new(FIRST).hash(&sizes.finish()).u32s(&[FIRST_CELLS as u32])
    }

    /// Places probes as for a first camera, once `open`, coarse levels first (`track`): those of `first` (`snap_first`),
    /// then the rest until `enough`; what is left is the job's (`RingJob`). `pause` is awaited between slices of the work.
    pub async fn place<S: Surface + ?Sized>(&mut self, sdf: &S, cam: Vec3, view: Option<View>, first: FirstProbes, enough: impl Fn() -> bool + Send + 'static, pause: &impl AsyncFn()) {
        if self.single {
            return;
        }
        let now = self.first().to_vec();
        for (e, probes) in first.0 {
            let s = self.entries[e].grid.s.to_bits();
            self.snapped.near.extend(probes.into_iter().map(|(a, p, n)| ((s, a), Some((p, n)))));
            self.snapped.whole.push(e);
        }
        let all = std::mem::replace(&mut self.order, now);
        crate::job::in_slices(pause, async |pace| {
            let mut io = Io { pace, ..Io::alone() };
            self.track(sdf, cam, view, &mut io).await;
            self.order = all;
            if !enough() {
                io.enough = Some(Box::new(enough));
                self.track(sdf, cam, view, &mut io).await;
            }
        })
        .await;
        self.snapped = SnapCells::default();
        self.start_links();
    }

    /// Probes start with this light until they have reached a first camera. Returns, per entry, what those placed do.
    pub fn light(&mut self, l: crate::light::Light) -> Vec<Vec<(u32, ProbeData)>> {
        self.light = Some(crate::light::Start::new(l, self.entries.iter().map(|e| e.cap())));
        let mut out: Vec<_> = (0..self.entries.len()).rev().map(|e| self.start_light(e, 0..self.entries[e].cap() as u32)).collect();
        out.reverse();
        out
    }

    /// The light that the probes in these slots of entry e start with, once its parents' have theirs.
    fn start_light(&mut self, e: usize, slots: impl Iterator<Item = u32>) -> Vec<(u32, ProbeData)> {
        let Some(l) = &mut self.light else { return vec![] };
        let en = &self.entries[e];
        let up = parent_entry(e, self.boxes.nls, self.entries.len());
        let of = |k: u32| {
            let i = k as usize;
            Some((k, l.probe((e, i), en.s, en.cell_of[i]?, en.nrm[i], up.map(|p| (p, &en.links[i])))?))
        };
        slots.filter_map(of).collect()
    }

    /// The windows for selection half-extent k, their slots as `slots` gives them; a single stack over the bounds (RINGS=0) is placed too.
    #[allow(clippy::too_many_arguments)]
    async fn build<S: Surface + ?Sized>(
        sdf: &S,
        bounds: &Bounds,
        cfg: &ProbeConfig,
        cam: Vec3,
        k: f32,
        view: Option<View>,
        slots: Slots<'_>,
        pause: &impl AsyncFn(),
    ) -> Self {
        let nls = cfg.levels;
        let cells = (bounds.size / cfg.s0).round();
        let rings_off = std::env::var("RINGS").is_ok_and(|v| v == "0");
        let boxes = Boxes { nls, stacks: 1, s0: cfg.s0, k, anchor: bounds.min, bmax: bounds.min + bounds.size, single: false };
        let mut rs = Self { boxes, cfg: *cfg, entries: vec![], children: vec![], order: vec![], gathered: Gathered::default(), snapped: SnapCells::default(), light: None };
        if rings_off && (cells.x as f64) * (cells.y as f64) * (cells.z as f64) <= SINGLE_CELLS {
            rs.boxes.single = true;
            rs.boxes.k = f32::INFINITY;
            rs.entries = (0..nls)
                .map(|kk| {
                    let s = cfg.s0 * 2f32.powi(kk as i32);
                    let grid = Grid::new(bounds, s);
                    let l = crate::job::now(place_level(sdf, &grid, cfg, &crate::job::Pace::free()));
                    let mut cell_of = vec![None; l.pos.len()];
                    let d = l.dims;
                    for (c, &k) in l.index.iter().enumerate() {
                        if k >= 0 {
                            cell_of[k as usize] = Some(IVec3::new((c % d[0]) as i32, ((c / d[0]) % d[1]) as i32, (c / (d[0] * d[1])) as i32));
                        }
                    }
                    Entry {
                        s,
                        grid,
                        dims: grid.dims,
                        org: IVec3::ZERO,
                        slot_of: if l.index.is_empty() { vec![-1] } else { l.index },
                        cell_of,
                        pos: l.pos,
                        nrm: l.nrm,
                        links: vec![],
                        overflow: 0,
                        ..Entry::empty(s, grid)
                    }
                })
                .collect();
            for e in 0..nls {
                rs.link(e);
            }
            return rs;
        }
        // stacks until one selection box spans the bounds from anywhere in them
        let ext = bounds.size.max_element();
        let n_stacks = (0..MAX_STACKS).find(|&j| k * rs.sb(j) >= ext).unwrap_or(MAX_STACKS - 1) + 1;
        rs.boxes.stacks = n_stacks;
        let view_on = !std::env::var("RING_VIEW").is_ok_and(|v| v == "0");
        let l0 = cfg.l0.unwrap_or(1.92 * cfg.s0) / cfg.s0;
        for j in 0..n_stacks {
            let sb = rs.sb(j);
            // coverage radius around the camera: the box, its band and a cell of support (level 0); one of its own
            // cells more above (the parents of level 0's outermost probes; further up, parents missing at the window
            // edge drop out of the link weights, as at the scene bounds)
            let r0 = (k + BAND_CELLS + 1.0) * sb;
            for kk in 0..nls {
                pause().await;
                let s = sb * 2f32.powi(kk as i32);
                let grid = Grid::new(bounds, s);
                let r = if kk == 0 { r0 } else { r0 + s };
                let lag = (LAG * sb / s).max(0.75);
                let half = (r / s + lag + 0.5).ceil() as i32;
                let moving: [bool; 3] = std::array::from_fn(|a| 2 * half < grid.dims[a] + 2);
                let dims = IVec3::from_array(std::array::from_fn(|a| if moving[a] { 2 * half } else { grid.dims[a] }));
                let mut ent = Entry {
                    dims,
                    slot_of: vec![-1; (dims.x * dims.y * dims.z) as usize],
                    moving,
                    lag,
                    ..Entry::empty(s, grid)
                };
                ent.org = rs.want_org(&ent, cam);
                // view-limited: a fine level whose intervals end inside the selection box (the last stack's top at the
                // scene diagonal)
                let limited = view_on && kk < ROUND && (kk + 1 < nls || j + 1 < n_stacks) && l0 * (2f32.powi(kk as i32 + 1) - 1.0) <= k;
                rs.entries.push(ent);
                // slots: CAP_FACTOR × the probes of the window, over the part of it inside the scene bounds (a window
                // starting at the bounds' edge covers more later), and for a view-limited entry the share of those
                // probes that any view can hold (view_bound); CAP_MIN spare
                let e = rs.entries.len() - 1;
                let ent = &mut rs.entries[e];
                ent.limited = limited;
                let (most, memo) = match slots {
                    Slots::Estimate(most, memo) => (most, memo),
                    Slots::Known(caps) => {
                        ent.set_cap(caps.get(e).map_or(0, |&c| c as usize));
                        continue;
                    }
                };
                let (lo, hi) = (ent.org.max(IVec3::ZERO), (ent.org + ent.dims).min(ent.grid.dims));
                let inside = (hi - lo).max(IVec3::ZERO).as_vec3().element_product().max(1.0);
                let near: Vec<IVec3> = near_chunks(sdf, &ent.grid, ent.org, ent.dims, pause)
                    .await
                    .into_iter()
                    .flat_map(|k| {
                        let o = IVec3::from_array(k) * CHUNK;
                        let (a, b) = (o.max(lo), (o + CHUNK).min(hi));
                        window_cells(a, (b - a).max(IVec3::ZERO))
                    })
                    .collect();
                let share = most as f32 / near.len().max(1) as f32;
                let cells: Vec<IVec3> = near.iter().copied().filter(|&a| picked(a, share)).collect();
                let found = rs.snap(sdf, e, &cells, memo, pause).await;
                let ent = &rs.entries[e];
                let mut fill = found.len() as f32 * near.len() as f32 / cells.len().max(1) as f32 * ent.slot_of.len() as f32 / inside;
                if let (true, Some(v)) = (limited, view) {
                    // the eye stays within the lag of the window's centre along its moving axes (then the window
                    // moves), and goes anywhere along an axis the window spans whole
                    let c = rs.anchor + (ent.org.as_vec3() + 0.5 * ent.dims.as_vec3()) * s;
                    let shift = Vec3::from_array(std::array::from_fn(|a| {
                        if ent.moving[a] { (lag + 0.5) * s } else { 0.5 * ent.dims[a] as f32 * s }
                    }));
                    let pts: Vec<Vec3> = found.iter().map(|f| f.1).collect();
                    let most = view_bound(&v, c, shift.length(), &pts, (VIEW_MARGIN + 1.0) * s);
                    fill *= most as f32 / found.len().max(1) as f32;
                }
                rs.entries[e].set_cap(((fill * CAP_FACTOR) as usize).max(CAP_MIN));
            }
        }
        rs
    }

    /// Links every entry in full, and lists what later changes are found by. The entries as they stand are published.
    fn start_links(&mut self) {
        let n = self.entries.len();
        self.children = vec![vec![]; n];
        for e in 0..n {
            self.link(e);
            let Some(pe) = parent_entry(e, self.nls, n) else { continue };
            self.children[pe].push(e);
            let mut kids = Kids::new(self.entries[pe].slot_of.len(), self.entries[e].cap());
            for k in 0..self.entries[e].cap() {
                if self.entries[e].cell_of[k].is_some() {
                    kids.add(k, self.kid_list(self.entries[e].pos[k], pe));
                }
            }
            self.entries[e].kids = kids;
        }
        self.order = (0..n).collect();
        self.order.sort_by(|&a, &b| self.entries[b].s.total_cmp(&self.entries[a].s).then(a.cmp(&b)));
        for en in &mut self.entries {
            en.dirty_slots.clear();
            en.dirty_cells.clear();
            en.dirty_links.clear();
            en.marked.fill(false);
            en.state.fill(SlotState::Same);
        }
        self.gathered = Gathered::default();
    }

    /// The list (Kids) of entry pe's children whose links start where those of a probe at p do.
    fn kid_list(&self, p: Vec3, pe: usize) -> usize {
        let en = &self.entries[pe];
        en.tc(link_base(self.anchor, p, en).0)
    }

    /// Cell a of entry e took a slot or lost it: the links of the probes that merge it may change.
    fn mark_kids(&mut self, e: usize, a: IVec3) {
        let Some(children) = self.children.get(e) else { return };
        for &c in children {
            for j in 0..8 {
                let t = self.entries[e].tc(a - corner(j));
                let en = &mut self.entries[c];
                let kids = std::mem::take(&mut en.kids);
                self.gathered.links += kids.list(t).filter(|&k| en.mark(k)).count();
                en.kids = kids;
            }
        }
    }

    /// Gives cell a of entry e (probe p, n) a slot; false if none is free.
    fn take_slot(&mut self, e: usize, (a, p, n): (IVec3, Vec3, Vec3), io: &Io) -> bool {
        let Some(k) = self.entries[e].alloc(a, p, n) else { return false };
        if !self.children.is_empty() {
            if let Some(pe) = parent_entry(e, self.nls, self.entries.len()) {
                let t = self.kid_list(p, pe);
                self.entries[e].kids.add(k as usize, t);
            }
        }
        self.gathered.links += self.entries[e].mark(k as usize) as usize;
        self.gathered.slots += 1;
        self.gathered.texels += io.probe_texels(e);
        self.mark_kids(e, a);
        true
    }

    /// Frees slot k of entry e.
    fn free_slot(&mut self, e: usize, k: usize) {
        let en = &mut self.entries[e];
        let Some(a) = en.release(k) else { return };
        if !en.kids.at.is_empty() {
            en.kids.remove(k);
        }
        self.gathered.links += en.mark(k) as usize;
        self.gathered.slots += 1;
        self.mark_kids(e, a);
    }

    /// Publishes what is gathered if a slot more, with a new probe of `texels`, would pass an update's bounds.
    async fn room(&mut self, texels: u64, io: &mut Io) {
        let g = self.gathered;
        if io.publishes() && (g.slots >= UPDATE_SLOTS || g.links >= UPDATE_LINKS || (g.texels > 0 && g.texels + texels > io.texels)) {
            self.publish(io).await;
        }
    }

    /// Publishes what is gathered, unless an update waits: it then goes with what comes next, so that a frame that takes
    /// updates slowly gets full ones.
    async fn flush(&mut self, io: &mut Io) {
        if io.publishes() && !io.update_waits() {
            self.publish(io).await;
        }
    }

    /// Publishes what changed since the last update, if anything did.
    async fn publish(&mut self, io: &mut Io) {
        self.gathered = Gathered::default();
        let mut entries = vec![];
        for e in 0..self.entries.len() {
            let en = &self.entries[e];
            if !en.moved && en.dirty_slots.is_empty() && en.dirty_links.is_empty() {
                continue;
            }
            io.pace.tick().await;
            let en = &mut self.entries[e];
            let (slots, cells, marked) = (sorted(&mut en.dirty_slots), sorted(&mut en.dirty_cells), sorted(&mut en.dirty_links));
            en.moved = false;
            let mut fresh = vec![];
            for &k in &slots {
                let st = std::mem::take(&mut en.state[k as usize]);
                if st != SlotState::Same && en.cell_of[k as usize].is_some() {
                    fresh.push((k, st == SlotState::Kept));
                }
            }
            let mut links = vec![];
            if let Some(pe) = parent_entry(e, self.nls, self.entries.len()) {
                let anchor = self.anchor;
                let (lo, hi) = self.entries.split_at_mut(pe);
                let (c, p) = (&mut lo[e], &hi[0]);
                for k in marked {
                    let i = k as usize;
                    c.marked[i] = false;
                    let l = if c.cell_of[i].is_some() { link(anchor, c.pos[i], p) } else { NO_LINK };
                    if l != c.links[i] {
                        c.links[i] = l;
                        links.push((k, l));
                    }
                }
            }
            let en = &self.entries[e];
            entries.push(EntryUpdate {
                e,
                min: self.min(e),
                torus: en.torus(),
                lattice: self.lattice(e),
                slots: slots.iter().map(|&k| (k, en.pos[k as usize], en.nrm[k as usize])).collect(),
                cells: cells.iter().map(|&t| (t, en.slot_of[t as usize])).collect(),
                links,
                fresh,
                light: vec![],
            });
        }
        // (an entry's parents come after it)
        for u in entries.iter_mut().rev() {
            u.light = self.start_light(u.e, u.fresh.iter().filter(|f| !f.1).map(|f| f.0));
        }
        if !entries.is_empty() {
            io.send(Message::Update(RingUpdate { cam: io.cam, entries })).await;
        }
    }

    /// Entry e's slots for its known cells, under view `view`. A view-limited entry wants those in the frustum dilated by
    /// VIEW_MARGIN cells and frees the slots of those more than a cell beyond it; any other entry wants them all. Wanted
    /// cells take free slots, those ranked first (`rank`) first; with none free, a cell takes the slot of the resident
    /// ranked last, if that ranks after it. An evicted cell stays known, so it takes a slot back once it ranks high
    /// enough again; a point whose cell has no probe reads the coarser levels (lookup.wgsl `coarser`).
    async fn fit(&mut self, e: usize, view: Option<View>, io: &mut Io) {
        let px = io.probe_texels(e);
        let en = &mut self.entries[e];
        let s = en.s;
        let (add, keep) = (VIEW_MARGIN * s, (VIEW_MARGIN + 1.0) * s);
        en.last = view;
        en.owed = false;
        let v = view.filter(|_| en.limited);
        // the wanted cells without a slot, by chunk (each chunk's in the order they were snapped), ranked first to last
        // when they don't all fit (a stable sort)
        let mut want: Vec<(IVec3, Vec3, Vec3)> = vec![];
        let mut leave: Vec<usize> = vec![];
        let keys: Vec<[i32; 3]> = en.known.chunks.keys().copied().collect();
        for key in keys {
            io.pace.tick().await;
            let en = &self.entries[e];
            let c = &en.known.chunks[&key];
            // the chunk's probes lie within r of the middle of their box, and so do their distances outside the view
            let (d, r) = v.map_or((f32::NEG_INFINITY, 0.0), |v| (v.outside(0.5 * (c.lo + c.hi)), 0.5 * c.lo.distance(c.hi) + 1e-3 * s));
            if (c.held == c.cells.len() && d + r <= keep) || (c.held == 0 && d - r > add) {
                continue;
            }
            for &w in &c.cells {
                let (k, d) = (en.slot_at(w.0), v.map_or(f32::NEG_INFINITY, |v| v.outside(w.1)));
                if k >= 0 && d > keep {
                    leave.push(k as usize);
                } else if k < 0 && d <= add {
                    want.push(w);
                }
            }
            for k in leave.drain(..) {
                self.room(0, io).await;
                self.free_slot(e, k);
            }
        }
        if want.len() > self.entries[e].n_free {
            want.sort_by(|a, b| rank_cmp(rank(view, a.1), rank(view, b.1)));
        }
        let mut over = vec![];
        for w in want {
            io.pace.tick().await;
            self.room(px, io).await;
            if !self.take_slot(e, w, io) {
                over.push(w);
            }
        }
        self.entries[e].short = !over.is_empty();
        if over.is_empty() {
            return;
        }
        // full: the residents ranked last give their slots to the waiting cells ranked before them (both in order)
        let en = &self.entries[e];
        let mut res: Vec<((f32, f32), usize)> = Vec::with_capacity(en.count());
        for k in 0..en.cap() {
            if k % 256 == 0 {
                io.pace.tick().await;
            }
            if en.cell_of[k].is_some() {
                res.push((rank(view, en.pos[k]), k));
            }
        }
        let last = |a: &((f32, f32), usize), b: &((f32, f32), usize)| rank_cmp(b.0, a.0).then(a.1.cmp(&b.1));
        if over.len() < res.len() {
            res.select_nth_unstable_by(over.len(), last);
            res.truncate(over.len());
        }
        res.sort_by(last);
        for (w, (r, k)) in over.into_iter().zip(res) {
            if rank_cmp(rank(view, w.1), r) != std::cmp::Ordering::Less {
                break;
            }
            io.pace.tick().await;
            self.room(px, io).await;
            self.free_slot(e, k);
            self.room(px, io).await;
            self.take_slot(e, w, io);
        }
    }

    /// How far entry e's slots are behind view v, in cells: how much the view turned or moved at the window's edge since
    /// their last fit. 0 for an entry whose slots don't depend on it: not view-limited, and with a slot for every cell
    /// it holds (short of slots, their ranks pick which cells have one).
    fn behind(&self, e: usize, v: View) -> f32 {
        let en = &self.entries[e];
        if !en.limited && en.known.n <= en.cap() {
            return 0.0;
        }
        let Some(last) = en.last.filter(|l| v.tan_h == l.tan_h && v.aspect == l.aspect) else { return f32::INFINITY };
        let r = 0.5 * en.dims.max_element() as f32;
        let turn = (1.0 - v.fw.dot(last.fw)).max(0.0).sqrt() * std::f32::consts::SQRT_2 * r;
        turn.max(v.eye.distance(last.eye) / en.s)
    }

    pub fn stacks(&self) -> usize {
        self.boxes.stacks
    }
    /// camera offset from entry's window centre, in its cells (0 along axes that stay put)
    fn lag(&self, en: &Entry, cam: Vec3) -> Vec3 {
        let c = (cam - self.anchor) / en.s - en.org.as_vec3() - 0.5 * en.dims.as_vec3();
        Vec3::from_array(std::array::from_fn(|a| if en.moving[a] { c[a] } else { 0.0 }))
    }
    /// window origin (cells) centring the entry's window on the camera along its moving axes
    fn want_org(&self, en: &Entry, cam: Vec3) -> IVec3 {
        let c = ((cam - self.anchor) / en.s - 0.5 * en.dims.as_vec3()).round().as_ivec3();
        IVec3::from_array(std::array::from_fn(|a| if en.moving[a] { c[a] } else { 0 }))
    }
    /// Entry e's lattice over the scene bounds in its window's cells: first and last cell.
    pub fn lattice(&self, e: usize) -> (IVec3, IVec3) {
        let en = &self.entries[e];
        (-en.org, en.grid.dims - IVec3::ONE - en.org)
    }
    /// world origin of entry e's window
    pub fn min(&self, e: usize) -> Vec3 {
        self.anchor + self.entries[e].org.as_vec3() * self.entries[e].s
    }

    /// Probes of these cells of entry e (parallel snap_cell; with a memo, the cells it holds read from it and the rest
    /// added to it): (cell, position, normal). `pause` is awaited between groups of them.
    async fn snap<S: Surface + ?Sized>(&self, sdf: &S, e: usize, cells: &[IVec3], memo: &SnapMemo, pause: &impl AsyncFn()) -> Vec<(IVec3, Vec3, Vec3)> {
        let (g, cfg) = (self.entries[e].grid, &self.cfg);
        // (near the surface, its probe)
        let snap = |a: IVec3| near_surface(sdf, &g, a).map_or((false, None), |d0| (true, snap_near(sdf, &g, cfg, a, d0)));
        let s = g.s.to_bits();
        let known: Vec<Option<Option<(Vec3, Vec3)>>> = {
            let m = memo.0.read().unwrap();
            cells.par_iter().map(|&a| m.get(s, a)).collect()
        };
        let miss: Vec<IVec3> = cells.iter().zip(&known).filter(|k| k.1.is_none()).map(|k| *k.0).collect();
        let mut got: Vec<(bool, Option<(Vec3, Vec3)>)> = Vec::with_capacity(miss.len());
        for group in miss.chunks(GROUP) {
            got.par_extend(group.par_iter().map(|&a| snap(a)));
            pause().await;
        }
        let mut m = memo.0.write().unwrap();
        for (&a, &(near, r)) in miss.iter().zip(&got) {
            m.put(s, a, near, r);
        }
        // in the cells' order: the misses' probes in theirs
        let mut got = got.into_iter();
        cells.iter().zip(known).filter_map(|(&a, k)| k.unwrap_or_else(|| got.next().unwrap().1).map(|(p, n)| (a, p, n))).collect()
    }

    /// Links of every probe of entry e to its parents (trilinear corners in its parent entry, parent_entry).
    fn link(&mut self, e: usize) {
        let Some(pe) = parent_entry(e, self.nls, self.entries.len()) else {
            self.entries[e].links.clear();
            return;
        };
        let (lo, hi) = self.entries.split_at_mut(pe);
        let (c, p) = (&mut lo[e], &hi[0]);
        let anchor = self.boxes.anchor;
        let links: Vec<ParentLink> = c
            .pos
            .par_iter()
            .zip(&c.cell_of)
            .map(|(&q, a)| if a.is_some() { link(anchor, q, p) } else { NO_LINK })
            .collect();
        c.links = links;
    }

    /// Moves entry e's window to the camera if it is more than its lag off centre: frees the slots of the cells that leave
    /// it, then lists those it takes in to be snapped.
    async fn move_window<S: Surface + ?Sized>(&mut self, sdf: &S, e: usize, cam: Vec3, io: &mut Io) {
        let en = &self.entries[e];
        if self.lag(en, cam).abs().max_element() <= en.lag {
            return;
        }
        let (want, old, dims, grid) = (self.want_org(en, cam), en.org, en.dims, en.grid);
        let leaving: Vec<[i32; 3]> = en.known.chunks.keys().copied().filter(|&k| !chunk_within(k, want, dims)).collect();
        for key in leaving {
            io.pace.tick().await;
            let en = &self.entries[e];
            let slots: Vec<usize> = en.known.chunks[&key].cells.iter().filter(|w| !within(w.0, want, dims)).filter_map(|w| usize::try_from(en.slot_at(w.0)).ok()).collect();
            for k in slots {
                self.room(0, io).await;
                self.free_slot(e, k);
            }
            self.entries[e].known.crop(key, want, dims);
        }
        let en = &mut self.entries[e];
        en.pending.crop(want, dims);
        for f in io.flight.iter_mut().filter(|f| f.e == e) {
            let n = f.cells.len();
            f.cells.retain(|&a| within(a, want, dims));
            f.cut |= f.cells.len() < n;
        }
        let en = &mut self.entries[e];
        en.org = want;
        en.moved = true;
        en.owed |= en.short;
        for key in window_chunks(want, dims) {
            io.pace.tick().await;
            if !chunk_within(key, old, dims) && near_block(sdf, &grid, IVec3::from_array(key) * CHUNK, CHUNK) {
                self.entries[e].pending.add(key, want, Some(old), dims, &grid);
            }
        }
    }

    /// A chunk's turn to be snapped (lower first), for a camera and view: first what the view reads, then what lies out of
    /// it, then what no lookup reads there, last what gets no slots there; among those the cells that look biggest beside
    /// what the resolution there wants, then the nearest. A point reads the finest stack whose box holds it, and past that
    /// only the stacks' tops (lookup.wgsl `ring_pick`, `coarser`), and wants spacing `Boxes::k` lets it (viewer::PROBE_PX).
    fn turn(&self, e: usize, key: [i32; 3], cam: Vec3, view: Option<View>) -> Turn {
        let (en, b) = (&self.entries[e], &self.boxes);
        let half = 0.5 * CHUNK as f32 * en.s;
        let c = self.anchor + (IVec3::from_array(key).as_vec3() + 0.5) * CHUNK as f32 * en.s;
        let r = 3f32.sqrt() * half;
        let out = view.is_some_and(|v| v.outside(c) - r - VIEW_MARGIN * en.s > 0.0);
        let (j, k) = (e / b.nls, e % b.nls);
        let unread = j > 0 && k + 1 < b.nls && {
            let (lo, hi, band) = b.sel_box(j - 1, cam);
            // (the outermost cells read there have parents in it)
            let m = band + half + 2.0 * en.s;
            (c - lo).min(hi - c).min_element() > m
        };
        let class = if en.limited && out { 3 } else if unread { 2 } else { out as u8 };
        let d = (c.distance(cam) - r).max(0.0);
        Turn { class, size: en.s / b.s0.max(d / b.k), d }
    }

    /// Brings the rings to camera `cam` with view `view`: each level's window and the slots of the cells it knows, coarse
    /// levels first, and the cells still to be snapped in their `turn`. A level's window moves once none of its cells
    /// would be behind what is still to be snapped. False if a newer camera arrived first: the rings are consistent, and
    /// what is left is found again from there.
    async fn track<S: Surface + ?Sized>(&mut self, sdf: &S, cam: Vec3, view: Option<View>, io: &mut Io) -> bool {
        use std::cmp::Reverse;
        io.cam = cam;
        let order = self.order.clone();
        let alone = ROUND_CHUNKS[!(io.publishes() || io.pace.sliced()) as usize];
        let mut opened = 0;
        let mut todo = std::collections::BinaryHeap::new();
        let mut class = 0;
        loop {
            while let Some(&e) = order.get(opened) {
                let biggest = Turn { class: 0, size: self.entries[e].s / self.s0, d: 0.0 };
                if todo.peek().is_some_and(|Reverse((t, ..)): &Reverse<(Turn, usize, [i32; 3])>| *t < biggest) {
                    break;
                }
                self.move_window(sdf, e, cam, io).await;
                if self.entries[e].owed || view.is_some_and(|v| self.behind(e, v) >= REFIT_CELLS) {
                    self.fit(e, view.or(self.entries[e].last), io).await;
                }
                self.flush(io).await;
                for &key in self.entries[e].pending.chunks.keys() {
                    todo.push(Reverse((self.turn(e, key, cam, view), opened, key)));
                }
                io.pace.tick().await;
                opened += 1;
            }
            // cells that had no free slot take those of worse ones, once the class they were snapped in is done
            let next = todo.peek().map(|Reverse((t, ..))| t.class);
            if next.map_or(io.flight.is_empty(), |n| n != class) {
                for &e in &order[..opened] {
                    if self.entries[e].owed {
                        self.fit(e, view.or(self.entries[e].last), io).await;
                    }
                }
                self.flush(io).await;
            }
            if next.is_none() && io.flight.is_empty() {
                break;
            }
            class = next.unwrap_or(class);
            let mut take = |entries: &mut [Entry], most: usize| {
                let mut work: std::collections::BTreeMap<usize, Vec<IVec3>> = Default::default();
                for _ in 0..most {
                    let Some(Reverse((_, o, key))) = todo.pop() else { break };
                    entries[order[o]].pending.take(key, work.entry(o).or_default());
                }
                work.into_iter().map(|(o, cells)| (order[o], cells)).collect::<Vec<_>>()
            };
            let helpers = io.helpers();
            let found = if helpers > 0 || !io.flight.is_empty() {
                while io.flight.len() < helpers * CREW_AHEAD {
                    let work = take(&mut self.entries, CREW_CHUNKS);
                    if work.is_empty() {
                        break;
                    }
                    for (e, cells) in work {
                        io.send_off(&self.entries[e].grid, e, cells);
                    }
                }
                self.landed(sdf, io).await
            } else {
                let work = take(&mut self.entries, alone);
                self.snap_round(sdf, &work, io).await
            };
            let none = found.is_empty();
            for (e, found) in found {
                self.take_in(e, found, io).await;
            }
            // (a frame that waits takes all there is: it gets fewer, fuller updates)
            let over = io.overtaken();
            if over || !(io.waits || none) {
                self.flush(io).await;
            }
            if over {
                return false;
            }
            if none && !io.flight.is_empty() {
                io.pace.pause().await;
            }
        }
        self.publish(io).await;
        true
    }

    /// What the helpers have answered since the last look, but for cells that have left their window since; snapped here
    /// where no answer will come.
    async fn landed<S: Surface + ?Sized>(&self, sdf: &S, io: &mut Io) -> Vec<(usize, Vec<(IVec3, Vec3, Vec3)>)> {
        use crate::crew::Answer;
        let mut all = vec![];
        for f in std::mem::take(&mut io.flight) {
            let answer = match &mut io.crew {
                Some(c) if !io.waits && io.dry < CREW_PATIENCE => c.take(f.ticket),
                _ => Answer::Lost,
            };
            match answer {
                Answer::Later => io.flight.push(f),
                Answer::Lost => all.push((f.e, self.snap_here(sdf, f.e, &f.cells, &io.pace).await)),
                Answer::Done(b) => {
                    let mut found = crate::snap_work::found(&b);
                    if f.cut {
                        let still: bevy::platform::collections::HashSet<IVec3> = f.cells.iter().copied().collect();
                        found.retain(|w| still.contains(&w.0));
                    }
                    all.push((f.e, found));
                }
            }
        }
        if io.dry >= CREW_PATIENCE {
            io.crew = None;
        }
        io.dry = if all.is_empty() { io.dry + 1 } else { 0 };
        all
    }

    /// The probes of these cells of these entries: per entry (cell, position, normal), in the cells' order.
    async fn snap_round<S: Surface + ?Sized>(&self, sdf: &S, work: &[(usize, Vec<IVec3>)], io: &mut Io) -> Vec<(usize, Vec<(IVec3, Vec3, Vec3)>)> {
        #[cfg(not(target_arch = "wasm32"))]
        if !io.pace.sliced() {
            let one = |(e, cells): &(usize, Vec<IVec3>)| {
                let (near, probe) = self.snaps(sdf, *e);
                (*e, cells.par_iter().filter_map(|&a| near(a)).collect::<Vec<_>>().into_par_iter().filter_map(&probe).collect())
            };
            let all = || work.par_iter().map(one).collect();
            return io.pool.as_ref().map_or_else(all, |p| p.install(all));
        }
        let mut all = vec![];
        for (e, cells) in work {
            all.push((*e, self.snap_here(sdf, *e, cells, &io.pace).await));
        }
        all
    }

    /// Snapping's two parts, for entry e: a cell near a surface, with its probe if it was snapped before, else its
    /// distance; and its probe from that.
    #[allow(clippy::type_complexity)]
    fn snaps<'a, S: Surface + ?Sized>(
        &'a self,
        sdf: &'a S,
        e: usize,
    ) -> (impl Fn(IVec3) -> Option<(IVec3, Result<(Vec3, Vec3), f32>)> + Sync + 'a, impl Fn((IVec3, Result<(Vec3, Vec3), f32>)) -> Option<(IVec3, Vec3, Vec3)> + Sync + 'a) {
        let g = self.entries[e].grid;
        let s = g.s.to_bits();
        let near = move |a: IVec3| match self.snapped.get(s, a) {
            Some(r) => r.map(|r| (a, Ok(r))),
            None if self.snapped.whole.contains(&e) => None,
            None => near_surface(sdf, &g, a).map(|d0| (a, Err(d0))),
        };
        let probe = move |(a, c): (IVec3, Result<(Vec3, Vec3), f32>)| c.ok().or_else(|| snap_near(sdf, &g, &self.cfg, a, c.unwrap_err())).map(|(p, n)| (a, p, n));
        (near, probe)
    }

    /// `snap_round` on this thread, in slices.
    async fn snap_here<S: Surface + ?Sized>(&self, sdf: &S, e: usize, cells: &[IVec3], pace: &Pace) -> Vec<(IVec3, Vec3, Vec3)> {
        let (near, probe) = self.snaps(sdf, e);
        let mut found = vec![];
        for (i, &a) in cells.iter().enumerate() {
            if let Some(c) = near(a) {
                found.extend(probe(c));
                pace.tick().await;
            } else if i % 8 == 0 {
                pace.tick().await;
            }
        }
        found
    }

    /// Entry e takes in snapped cells: a slot for each that its last fit's view wants, while there are free ones.
    async fn take_in(&mut self, e: usize, found: Vec<(IVec3, Vec3, Vec3)>, io: &mut Io) {
        let px = io.probe_texels(e);
        let en = &mut self.entries[e];
        let (v, add) = (en.last.filter(|_| en.limited), VIEW_MARGIN * en.s);
        en.known.extend(found.iter().copied());
        for w in found {
            if v.is_some_and(|v| v.outside(w.1) > add) {
                continue;
            }
            if self.entries[e].n_free == 0 {
                self.entries[e].owed = true;
                continue;
            }
            io.pace.tick().await;
            self.room(px, io).await;
            self.take_slot(e, w, io);
        }
    }

    /// The bytes this state takes, about: what the job holds beside the geometry.
    fn bytes(&self) -> usize {
        use std::mem::size_of;
        let entry = |en: &Entry| {
            let slot = 2 * size_of::<Vec3>() + size_of::<Option<IVec3>>() + 4 + size_of::<Option<(IVec3, Vec3, Vec3)>>() + 2 + 12;
            en.slot_of.len() * 4
                + en.kids.first.len() * 4
                + en.cap() * slot
                + en.links.len() * size_of::<ParentLink>()
                + en.known.chunks.values().map(|c| size_of::<Chunk>() + c.cells.capacity() * size_of::<(IVec3, Vec3, Vec3)>()).sum::<usize>()
        };
        self.entries.iter().map(entry).sum()
    }

    /// Entry e as a snapper level (slots as probes, the toroidal index as the grid index).
    pub fn level(&self, e: usize) -> crate::snapper::Level {
        let en = &self.entries[e];
        crate::snapper::Level {
            s: en.s,
            dims: en.dims.to_array().map(|d| d as usize),
            index: en.slot_of.clone(),
            pos: en.pos.clone(),
            nrm: en.nrm.clone(),
            min: self.min(e),
        }
    }
}

enum Message {
    Update(RingUpdate),
    /// the rings are at the camera of the request with this number
    Settled(u64),
}

struct Request {
    n: u64,
    cam: Vec3,
    view: Option<View>,
    texels: u64,
    /// a frame waits for the result, and takes the updates as they come
    waits: bool,
}

/// A job the helpers have: entry e's cells that are neither pending nor known until its answer comes, without those that have
/// left the window since (`cut`: some have).
struct Flight {
    ticket: u32,
    e: usize,
    cells: Vec<IVec3>,
    cut: bool,
}

/// What `RingSet::track` works with: where its cameras come from and its updates go (`link`; None: nowhere, the rings
/// just change), and its bounds.
struct Io {
    pace: Pace,
    link: Option<(std::sync::mpsc::Receiver<Request>, std::sync::mpsc::SyncSender<Message>)>,
    /// messages sent and not yet taken
    queued: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    newer: Option<Request>,
    /// the other side is gone
    closed: bool,
    /// the request being served: its camera, whether a frame waits for it, and the most texels its updates' probes have
    cam: Vec3,
    waits: bool,
    texels: u64,
    /// whether the rings are to stay as they stand (`RingSet::place`)
    enough: Option<Box<dyn Fn() -> bool + Send>>,
    /// texels of a probe's map, per entry
    probe_texels: Vec<u64>,
    /// helpers that snap where the job runs in slices, the jobs they have, and how many looks in a row found no answer
    crew: Option<Box<dyn crate::crew::Crew>>,
    flight: Vec<Flight>,
    dry: usize,
    /// threads that snap (none: all; in slices, this one)
    #[cfg(not(target_arch = "wasm32"))]
    pool: Option<rayon::ThreadPool>,
}

impl Io {
    /// Without another side.
    fn alone() -> Self {
        Self {
            pace: Pace::free(),
            link: None,
            queued: Default::default(),
            newer: None,
            closed: false,
            cam: Vec3::ZERO,
            waits: false,
            texels: u64::MAX,
            enough: None,
            probe_texels: vec![],
            crew: None,
            flight: vec![],
            dry: 0,
            #[cfg(not(target_arch = "wasm32"))]
            pool: None,
        }
    }
    /// How many helpers can snap now: none while a frame waits, which keeps their answers from coming in.
    fn helpers(&self) -> usize {
        if self.waits { 0 } else { self.crew.as_ref().map_or(0, |c| c.ready()) }
    }
    fn send_off(&mut self, g: &Grid, e: usize, cells: Vec<IVec3>) {
        if let Some(c) = &mut self.crew {
            self.flight.push(Flight { ticket: c.ask(&crate::snap_work::job(g, &cells)), e, cells, cut: false });
        }
    }
    fn publishes(&self) -> bool {
        self.link.is_some()
    }
    fn probe_texels(&self, e: usize) -> u64 {
        self.probe_texels.get(e).copied().unwrap_or(0)
    }
    /// Whether a message waits to be taken. Never while a frame waits: what an update holds then depends on nothing but the
    /// cameras.
    fn update_waits(&self) -> bool {
        !self.waits && self.queued.load(std::sync::atomic::Ordering::Acquire) > 0
    }
    /// Whether a newer request arrived (or none will: the other side is gone), or this one's rings are done `enough`.
    fn overtaken(&mut self) -> bool {
        use std::sync::mpsc::TryRecvError;
        while let Some((requests, _)) = self.link.as_ref().filter(|_| !self.closed) {
            match requests.try_recv() {
                Ok(r) => self.newer = Some(r),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => self.closed = true,
            }
        }
        self.closed || self.newer.is_some() || self.enough.as_ref().is_some_and(|f| f())
    }
    /// The newest request, once there is one; None when the other side is gone.
    async fn request(&mut self) -> Option<Request> {
        use std::sync::mpsc::TryRecvError;
        while !self.overtaken() {
            let r = {
                let (requests, _) = self.link.as_ref()?;
                if self.pace.sliced() { requests.try_recv() } else { requests.recv().map_err(|_| TryRecvError::Disconnected) }
            };
            match r {
                Ok(r) => self.newer = Some(r),
                Err(TryRecvError::Empty) => self.pace.pause().await,
                Err(TryRecvError::Disconnected) => return None,
            }
        }
        self.newer.take().filter(|_| !self.closed)
    }
    /// Sends m once there is room for it.
    async fn send(&mut self, mut m: Message) {
        use std::sync::mpsc::TrySendError;
        self.queued.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        while !self.closed {
            let r = {
                let Some((_, out)) = &self.link else { return };
                if self.pace.sliced() { out.try_send(m) } else { out.send(m).map_err(|e| TrySendError::Disconnected(e.0)) }
            };
            match r {
                Ok(()) => return,
                Err(TrySendError::Full(back)) => {
                    m = back;
                    self.pace.pause().await;
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.closed = true;
                    return;
                }
            }
        }
    }
}

/// The rings, following the newest camera off the frame: on a thread of their own (with a few more that
/// snap), or on the web in slices of the frame's (`poll`), where workers snap (crew.rs) once they are ready.
pub struct RingJob {
    /// None: a single stack, which never moves
    job: Option<Job<()>>,
    requests: std::sync::mpsc::Sender<Request>,
    messages: std::sync::Mutex<std::sync::mpsc::Receiver<Message>>,
    queued: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// the last request: its number, camera and view
    n: u64,
    last: Option<(Vec3, Option<View>, u64)>,
    settled: u64,
}

impl RingJob {
    /// `probe_texels`: texels of a probe's map, per entry.
    pub fn new(rings: RingSet, geo: Geometry, probe_texels: Vec<u64>) -> Self {
        #[cfg(target_arch = "wasm32")]
        let crew = (!rings.single)
            .then(|| crate::snap_work::Snapper::bytes(&geo, &rings.cfg))
            .flatten()
            .and_then(|b| crate::crew::web::Workers::start(&b))
            .map(|c| Box::new(c) as Box<dyn crate::crew::Crew>);
        #[cfg(not(target_arch = "wasm32"))]
        let crew = None;
        Self::on(Job::new("probe rings"), rings, geo, probe_texels, crew)
    }

    fn on(mut job: Job<()>, mut rings: RingSet, geo: Geometry, probe_texels: Vec<u64>, crew: Option<Box<dyn crate::crew::Crew>>) -> Self {
        let (requests, todo) = std::sync::mpsc::channel();
        let (out, messages) = std::sync::mpsc::sync_channel(QUEUED);
        let mut io = Io { link: Some((todo, out)), probe_texels, crew, ..Io::alone() };
        let queued = io.queued.clone();
        println!("probe ring job: {:.1} MB of state", rings.bytes() as f64 / 1048576.0);
        if rings.single {
            return Self { job: None, requests, messages: std::sync::Mutex::new(messages), queued, n: 0, last: None, settled: 0 };
        }
        job.start(move |pace| async move {
            #[cfg(not(target_arch = "wasm32"))]
            if !pace.sliced() {
                let n = (std::thread::available_parallelism().map_or(1, |n| n.get()) / 3).clamp(1, 4);
                io.pool = rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("probe snaps {i}")).build().ok();
            }
            io.pace = pace;
            while let Some(r) = io.request().await {
                (io.waits, io.texels) = (r.waits, r.texels);
                if rings.track(&geo, r.cam, r.view, &mut io).await {
                    rings.light = None;
                    io.send(Message::Settled(r.n)).await;
                }
            }
        });
        Self { job: Some(job), requests, messages: std::sync::Mutex::new(messages), queued, n: 0, last: None, settled: 0 }
    }

    fn ask(&mut self, cam: Vec3, view: Option<View>, texels: u64, waits: bool) {
        // (the job looks for requests only while it has cameras to come: a still one costs it nothing)
        if self.job.is_some() && self.last != Some((cam, view, texels)) {
            self.last = Some((cam, view, texels));
            self.n += 1;
            // fails only if the job panicked, which `poll` reports
            let _ = self.requests.send(Request { n: self.n, cam, view, texels, waits });
        }
    }

    /// The newest camera: the rings go there next. `texels`: the most an update's new probes trace. Never waits.
    pub fn follow(&mut self, cam: Vec3, view: Option<View>, texels: u64) {
        self.ask(cam, view, texels, false);
    }

    /// Runs the job for `ms` where it has no thread (the web).
    pub fn poll(&mut self, ms: f64) {
        if let Some(j) = &mut self.job {
            assert!(j.poll(ms).is_none(), "the ring job ended");
        }
    }

    /// The next update, if one is ready. Never waits.
    pub fn take(&mut self) -> Option<RingUpdate> {
        while let Ok(m) = self.messages.get_mut().unwrap().try_recv() {
            if let Some(u) = self.taken(m) {
                return Some(u);
            }
        }
        None
    }

    fn taken(&mut self, m: Message) -> Option<RingUpdate> {
        self.queued.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        match m {
            Message::Update(u) => Some(u),
            Message::Settled(n) => {
                self.settled = n;
                None
            }
        }
    }

    /// Whether the rings are where the last camera asked for (their updates taken or not).
    pub fn settled(&self) -> bool {
        self.job.is_none() || self.settled == self.n
    }

    /// Whether they have yet to reach a camera.
    pub fn first(&self) -> bool {
        self.settled == 0
    }

    /// Waits until the rings are at this camera: all the updates on the way, the same for the same cameras however long
    /// they take. For scripted runs.
    pub fn settle(&mut self, cam: Vec3, view: Option<View>, texels: u64) -> Vec<RingUpdate> {
        self.ask(cam, view, texels, true);
        let mut out = vec![];
        while !self.settled() {
            let job = self.job.as_mut().unwrap();
            assert!(job.poll(1e3).is_none(), "the ring job ended");
            let m = if job.on_thread() { self.messages.get_mut().unwrap().recv().ok() } else { self.messages.get_mut().unwrap().try_recv().ok() };
            match m {
                Some(m) => out.extend(self.taken(m)),
                None => assert!(!self.job.as_ref().unwrap().on_thread(), "the ring job ended"),
            }
        }
        out
    }
}

/// no parents
const NO_LINK: ParentLink = ParentLink { idx: [-1; 8], w: [0.0; 8] };

/// The entry whose probes are entry e's merge parents (spacing 2×): the next level of its stack; for a stack's top
/// level, the next stack's top level (the same angular resolution); none at the last stack's top.
pub fn parent_entry(e: usize, nls: usize, n: usize) -> Option<usize> {
    let p = if e % nls + 1 < nls { e + 1 } else { e + nls };
    (p < n).then_some(p)
}

/// The most of the probes at `pts` that a view-limited entry holds at once, for any view direction and any eye within
/// `shift` of `eye`: refit keeps the probes within `keep` of the view frustum (View::outside, the distance past its
/// planes). Pushing the planes out by `keep` gives the frustum with its apex moved back along the axis by
/// keep · max(√(1+τ²)/τ) over the half-angle tangents τ, which lies inside the circular cone with the half-angle of
/// the frustum's diagonal from that apex; moving the eye adds `shift`. So a view holds at most the probes within that
/// distance of such a cone from `eye`. The cones of N directions spread over the sphere (a Fibonacci lattice),
/// widened by more than the angle from any direction to the nearest of them, contain the cone of every direction.
fn view_bound(v: &View, eye: Vec3, shift: f32, pts: &[Vec3], keep: f32) -> usize {
    const N: usize = 256;
    let (tx, ty) = (v.tan_h * v.aspect, v.tan_h);
    let m = keep * ((1.0 + tx * tx).sqrt() / tx).max((1.0 + ty * ty).sqrt() / ty) + shift;
    // the farthest any direction lies from its nearest lattice direction is about 0.76 √(4π/N)
    let alpha = tx.hypot(ty).atan() + (4.0 * std::f32::consts::PI / N as f32).sqrt();
    // a probe at distance l and angle β off the axis lies within m of the cone when l ≤ m or β ≤ alpha + asin(m / l)
    let probes: Vec<(Vec3, f32)> = pts
        .iter()
        .map(|&p| {
            let l = p.distance(eye);
            let a = if l <= m { std::f32::consts::PI } else { alpha + (m / l).asin() };
            ((p - eye).normalize_or_zero(), if a >= std::f32::consts::PI { -2.0 } else { a.cos() })
        })
        .collect();
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    (0..N)
        .into_par_iter()
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / N as f32;
            let r = (1.0 - y * y).sqrt();
            let d = Vec3::new(r * (golden * i as f32).cos(), y, r * (golden * i as f32).sin());
            probes.iter().filter(|(u, c)| u.dot(d) >= *c).count()
        })
        .max()
        .unwrap_or(0)
}

/// RingSet::sized: the K whose bytes would be 0.97 of the most allowed, from K k1 with bytes `o` over it, the bytes
/// growing as K^p (p measured from the `last` such pair)
fn shrink(last: &mut Option<(f32, f32)>, p: &mut f32, k1: f32, o: f32) -> f32 {
    if let Some((k0, o0)) = *last {
        let q = (o0 / o).ln() / (k0 / k1).ln();
        *p = if q.is_finite() { q.clamp(1.0, 3.0) } else { *p };
    }
    *last = Some((k1, o));
    k1 * (0.97 / o).powf(1.0 / *p)
}

/// whether an estimate snaps cell a: a hash of it below `share`
fn picked(a: IVec3, share: f32) -> bool {
    let mut h = (a.x as u32 as u64) | (a.y as u32 as u64) << 32;
    h ^= (a.z as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as f32) < share * (1u64 << 24) as f32
}

fn sorted(v: &mut Vec<u32>) -> Vec<u32> {
    let mut v = std::mem::take(v);
    v.sort_unstable();
    v.dedup();
    v
}

fn window_cells(org: IVec3, dims: IVec3) -> impl Iterator<Item = IVec3> {
    (0..dims.z).flat_map(move |z| (0..dims.y).flat_map(move |y| (0..dims.x).map(move |x| org + IVec3::new(x, y, z))))
}

/// the lowest of the 8 cells of entry p whose centres surround q (from the anchor), and q's place among them
fn link_base(anchor: Vec3, q: Vec3, p: &Entry) -> (IVec3, Vec3) {
    let g = (q - anchor) / p.s - 0.5;
    let b = g.floor();
    (b.as_ivec3(), g - b)
}

/// corner j of 8
fn corner(j: i32) -> IVec3 {
    IVec3::new(j & 1, (j >> 1) & 1, j >> 2)
}

/// trilinear parents of a probe at q in entry p (local slot indices, weights normalised over the present ones)
fn link(anchor: Vec3, q: Vec3, p: &Entry) -> ParentLink {
    let (bi, f) = link_base(anchor, q, p);
    let mut l = ParentLink::default();
    for j in 0..8 {
        let o = corner(j);
        let pi = p.slot_at(bi + o);
        let tw = (if o.x == 1 { f.x } else { 1.0 - f.x }) * (if o.y == 1 { f.y } else { 1.0 - f.y }) * (if o.z == 1 { f.z } else { 1.0 - f.z });
        l.idx[j as usize] = pi;
        l.w[j as usize] = if pi >= 0 { tw } else { 0.0 };
    }
    let sw: f32 = l.w.iter().sum();
    if sw > 0.0 {
        l.w.iter_mut().for_each(|w| *w /= sw);
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track<S: Surface + ?Sized>(rs: &mut RingSet, sdf: &S, cam: Vec3, view: Option<View>) {
        assert!(bevy::tasks::block_on(rs.track(sdf, cam, view, &mut Io::alone())));
    }

    /// What the frame holds of the rings: per entry its window's origin, its slots (position, normal), index and links.
    #[derive(PartialEq, Clone)]
    struct Mirror(Vec<(Vec3, Vec<(Vec3, Vec3)>, Vec<i32>, Vec<ParentLink>)>);

    impl Mirror {
        fn of(rs: &RingSet) -> Self {
            Mirror((0..rs.entries.len()).map(|e| (rs.min(e), rs.entries[e].pos.iter().copied().zip(rs.entries[e].nrm.iter().copied()).collect(), rs.entries[e].slot_of.clone(), rs.entries[e].links.clone())).collect())
        }
        fn apply(&mut self, u: &RingUpdate) {
            for en in &u.entries {
                let c = &mut self.0[en.e];
                c.0 = en.min;
                en.slots.iter().for_each(|&(k, p, n)| c.1[k as usize] = (p, n));
                en.cells.iter().for_each(|&(t, k)| c.2[t as usize] = k);
                en.links.iter().for_each(|&(k, l)| c.3[k as usize] = l);
            }
            self.check();
        }
        /// Every slot with a probe is indexed once, no other is, and links lead only to slots with probes.
        fn check(&self) {
            for (e, (_, slots, index, links)) in self.0.iter().enumerate() {
                let mut seen = vec![0; slots.len()];
                index.iter().filter(|&&k| k >= 0).for_each(|&k| seen[k as usize] += 1);
                assert!(slots.iter().zip(&seen).all(|(s, &n)| n == (s.0 != FAR) as i32), "entry {e}: index and slots disagree");
                let Some(p) = parent_entry(e, 3, self.0.len()) else { continue };
                assert!(links.iter().flat_map(|l| l.idx).all(|i| i < 0 || self.0[p].1[i as usize].0 != FAR), "entry {e}: a link to a free slot");
            }
        }
    }

    /// Every entry has a parent entry of twice its spacing, except the last stack's top.
    #[test]
    fn parents_double_the_spacing() {
        let (nls, stacks) = (5, 3);
        let n = nls * stacks;
        let s = |e: usize| 2f32.powi((e / nls + e % nls) as i32);
        for e in 0..n {
            match parent_entry(e, nls, n) {
                Some(p) => assert_eq!(s(p), 2.0 * s(e), "entry {e} -> {p}"),
                None => assert!(e == n - 1, "entry {e} has no parent"),
            }
        }
    }

    /// A scene much wider than high: every entry has probes, also those coarser than the scene is high, and every probe
    /// has a parent (a ray without one would lose the light beyond its interval).
    #[test]
    fn low_wide_scenes_have_every_parent() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| p.y.min((p - Vec3::new(150.0, 5.0, 150.0)).length() - 5.0));
        let bounds = Bounds { min: Vec3::new(0.0, -1.0, 0.0), size: Vec3::new(200.0, 12.0, 200.0) };
        let cfg = ProbeConfig { s0: 0.5, levels: 4, ..Default::default() };
        let mut rs = RingSet::new(&*sdf, &bounds, &cfg, Vec3::new(140.0, 2.0, 140.0), 16.0, None);
        track(&mut rs, &*sdf, Vec3::new(140.0, 2.0, 140.0), None);
        let n = rs.entries.len();
        assert!(rs.entries[n - 1].s > 4.0 * bounds.size.y);
        for (e, en) in rs.entries.iter().enumerate() {
            assert!(en.count() > 0, "entry {e} (spacing {}) has no probe", en.s);
            if parent_entry(e, rs.nls, n).is_some() {
                let lone = en.cell_of.iter().zip(&en.links).filter(|(a, l)| a.is_some() && l.idx.iter().all(|&i| i < 0)).count();
                assert_eq!(lone, 0, "entry {e} (spacing {}): probes without a parent", en.s);
            }
        }
    }

    /// The cells a moved window takes in, chunk by chunk, are those of it (in the grid) the old window doesn't hold.
    #[test]
    fn entered_cells_are_the_new_ones() {
        let (old, d) = (IVec3::new(-3, 2, 5), IVec3::new(17, 9, 12));
        let g = Grid { min: Vec3::ZERO, dims: IVec3::splat(30), s: 1.0 };
        let cells = |p: &mut Pending| {
            let mut v = vec![];
            for k in p.chunks.keys().copied().collect::<Vec<_>>() {
                p.take(k, &mut v);
            }
            assert!(p.is_empty());
            v.sort_by_key(|a| (a.z, a.y, a.x));
            v
        };
        for by in [IVec3::ZERO, IVec3::X, IVec3::new(-2, 0, 0), IVec3::new(3, -1, 2), IVec3::new(19, 0, 0), IVec3::new(-7, 0, 1), IVec3::new(0, 14, 0)] {
            let new: Vec<IVec3> = window_cells(old + by, d).filter(|&a| !within(a, old, d) && g.contains(a)).collect();
            let fill = || {
                let mut p = Pending::default();
                window_chunks(old + by, d).for_each(|k| p.add(k, old + by, Some(old), d, &g));
                p
            };
            assert_eq!(cells(&mut fill()), new, "moved by {by}");
            // what a further move leaves of them
            let org = old + by + IVec3::new(2, 1, -1);
            let mut p = fill();
            p.crop(org, d);
            assert_eq!(cells(&mut p), new.into_iter().filter(|&a| within(a, org, d)).collect::<Vec<_>>());
        }
    }

    /// Rings from the stored result of a search are the search's; what it finds changes only with SIZES, and with any input
    /// its name.
    #[test]
    fn sizes_output() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| (p.y - 0.3).min(Vec3::new(p.x - 5.0, p.y - 0.5, p.z - 5.0).length() - 0.4));
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(40.0, 4.0, 40.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 3, ..Default::default() };
        let v = View { eye: Vec3::new(5.0, 1.0, 5.0), fw: Vec3::X, rt: Vec3::Z, up: Vec3::Y, tan_h: 0.5, aspect: 1.6 };
        let most = 4e6;
        let over = |r: &RingSet| crate::solver::ring_binding_bytes(r).iter().map(|b| b.1 as f32 / most).fold(0.0, f32::max);
        let none = async || ();
        let sizes = |b: &[u8]| bevy::tasks::block_on(RingSet::of_sizes(&*sdf, &bounds, &cfg, v.eye, 64.0, Some(v), over, b, &none));
        let mut found = bevy::tasks::block_on(RingSet::sized(&*sdf, &bounds, &cfg, v.eye, 64.0, Some(v), over, &none));
        assert!(found.k < 64.0 && found.k > 8.0, "K {}: no search", found.k);
        let bytes = found.sizes();
        let mut stored = sizes(&bytes).unwrap();
        assert_eq!(stored.sizes(), bytes);
        // (`found` has the probes its search snapped)
        for rs in [&mut found, &mut stored] {
            bevy::tasks::block_on(async {
                rs.open(&*sdf, &none).await;
                rs.place(&*sdf, v.eye, Some(v), FirstProbes::default(), || false, &none).await;
            });
        }
        assert!(Mirror::of(&found) == Mirror::of(&stored));
        assert!(found.entries.iter().zip(&stored.entries).all(|(a, b)| a.is_view_limited() == b.is_view_limited() && a.dims == b.dims));
        for bad in [&bytes[..bytes.len() - 4], &bytes[..4], &[], &[bytes.clone(), vec![1, 0, 0, 0]].concat()] {
            assert!(sizes(bad).is_none());
        }
        let got = blake3::hash(&bytes).to_hex()[..16].to_string();
        assert_eq!(got, "e6077ebfd8e33b43", "the search's result changed: change SIZES and this hash to {got}");

        let g = blake3::hash(b"geometry");
        let name = |g, b: &Bounds, c: &ProbeConfig, k, v: &View, most| RingSet::sizes_name(g, b, c, v.eye, k, v, most).finish();
        let base = name(&g, &bounds, &cfg, 64.0, &v, most);
        assert_eq!(base, name(&g, &bounds, &cfg, 64.0, &v, most));
        for other in [
            name(&blake3::hash(b"other"), &bounds, &cfg, 64.0, &v, most),
            name(&g, &Bounds { size: bounds.size + 0.1, ..bounds }, &cfg, 64.0, &v, most),
            name(&g, &bounds, &ProbeConfig { s0: 0.26, ..cfg }, 64.0, &v, most),
            name(&g, &bounds, &ProbeConfig { levels: 4, ..cfg }, 64.0, &v, most),
            name(&g, &bounds, &ProbeConfig { l0: Some(0.5), ..cfg }, 64.0, &v, most),
            name(&g, &bounds, &ProbeConfig { max_ray: Some(0.5), ..cfg }, 64.0, &v, most),
            name(&g, &bounds, &ProbeConfig { offset: 0.03, ..cfg }, 64.0, &v, most),
            name(&g, &bounds, &ProbeConfig { volumes: &[Bounds { min: Vec3::ZERO, size: Vec3::ONE }], ..cfg }, 64.0, &v, most),
            name(&g, &bounds, &cfg, 63.0, &v, most),
            name(&g, &bounds, &cfg, 64.0, &View { eye: v.eye + 0.01, ..v }, most),
            name(&g, &bounds, &cfg, 64.0, &View { fw: Vec3::NEG_X, ..v }, most),
            name(&g, &bounds, &cfg, 64.0, &View { tan_h: 0.51, ..v }, most),
            name(&g, &bounds, &cfg, 64.0, &v, 5e6),
        ] {
            assert_ne!(base, other);
        }
    }

    /// Rings placed with stored first probes are those that snap them; the probes change only with FIRST, and with any
    /// input their name.
    #[test]
    fn first_probes_output() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| (p.y - 0.3).min(Vec3::new(p.x - 5.0, p.y - 0.5, p.z - 5.0).length() - 0.4));
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(40.0, 4.0, 40.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 3, ..Default::default() };
        let v = View { eye: Vec3::new(5.0, 1.0, 5.0), fw: Vec3::X, rt: Vec3::Z, up: Vec3::Y, tan_h: 0.5, aspect: 1.6 };
        let none = async || ();
        let open = || {
            bevy::tasks::block_on(async {
                let mut rs = RingSet::build(&*sdf, &bounds, &cfg, v.eye, 32.0, Some(v), Slots::Estimate(usize::MAX, &SnapMemo::default()), &none).await;
                rs.open(&*sdf, &none).await;
                rs
            })
        };
        let place = |mut rs: RingSet, first| {
            bevy::tasks::block_on(rs.place(&*sdf, v.eye, Some(v), first, || false, &none));
            rs
        };
        let bytes = bevy::tasks::block_on(open().snap_first(&*sdf, &none)).bytes();
        let stored = open().first_from(&bytes).unwrap();
        assert!(stored.0.iter().any(|l| !l.1.is_empty()));
        assert_eq!(stored.bytes(), bytes);
        assert!(Mirror::of(&place(open(), stored)) == Mirror::of(&place(open(), FirstProbes::default())));
        for bad in [&bytes[..bytes.len() - 4], &bytes[..4], &[], &[bytes.clone(), vec![0; 36]].concat()] {
            assert!(open().first_from(bad).is_none());
        }
        let got = blake3::hash(&bytes).to_hex()[..16].to_string();
        assert_eq!(got, "0712526960a75ebc", "the first probes changed: change FIRST and this hash to {got}");
        let name = |most| RingSet::first_name(&RingSet::sizes_name(&blake3::hash(b"geometry"), &bounds, &cfg, v.eye, 32.0, &v, most)).finish();
        assert_ne!(name(4e6), name(5e6));
    }

    /// A window that moves snaps the cells it takes in as the whole grid does: after a move, the probes match a fresh
    /// placement of the same window.
    #[test]
    fn moved_windows_match_a_fresh_snap() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| (p.y - 0.3).min(Vec3::new(p.x - 5.0, p.y - 0.5, p.z - 5.0).length() - 0.4));
        let bounds = Bounds { min: Vec3::new(0.0, 0.0, 0.0), size: Vec3::new(40.0, 4.0, 40.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 3, ..Default::default() };
        let mut rs = RingSet::new(&*sdf, &bounds, &cfg, Vec3::new(5.0, 1.0, 5.0), 32.0, None);
        let to = Vec3::new(9.0, 1.0, 13.0);
        track(&mut rs, &*sdf, to, None);
        let fresh = RingSet::new(&*sdf, &bounds, &cfg, to, 32.0, None);
        assert!(rs.stacks() > 1);
        for (a, b) in rs.entries.iter().zip(&fresh.entries) {
            assert_eq!(a.org, b.org);
            let set = |e: &Entry| {
                let mut v: Vec<[i32; 3]> = e.cell_of.iter().flatten().map(|c| c.to_array()).collect();
                v.sort();
                v
            };
            assert_eq!(set(a), set(b));
        }
    }

    /// A view-limited entry holds the snapped cells in its dilated frustum: after turning and moving, every cell of a
    /// fresh placement for that view (and no probe more than a cell past its margin: the hysteresis), so every in-view
    /// cell of a fresh omnidirectional placement.
    #[test]
    fn view_limited_entries_follow_the_frustum() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| (p.y - 0.3).min(Vec3::new(p.x - 5.0, p.y - 0.5, p.z - 5.0).length() - 0.4));
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(40.0, 4.0, 40.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 3, ..Default::default() };
        let view = |eye: Vec3, fw: Vec3| {
            let rt = fw.cross(Vec3::Y).normalize();
            View { eye, fw, rt, up: rt.cross(fw), tan_h: 0.5, aspect: 1.6 }
        };
        let v0 = view(Vec3::new(5.0, 1.0, 5.0), Vec3::X);
        let v1 = view(Vec3::new(9.0, 1.0, 13.0), Vec3::new(-0.6, -0.2, -0.77).normalize());
        let mut rs = RingSet::new(&*sdf, &bounds, &cfg, v0.eye, 32.0, Some(v0));
        assert!(rs.entries.iter().any(|e| e.is_view_limited()));
        for v in [view(v0.eye, Vec3::Z), view(v0.eye, Vec3::NEG_X), v1] {
            track(&mut rs, &*sdf, v.eye, Some(v));
        }
        // each chunk's count of cells with a slot, and the cells' count, are what they count
        for en in &rs.entries {
            assert_eq!(en.known.n, en.known.chunks.values().map(|c| c.cells.len()).sum::<usize>());
            assert!(en.known.chunks.values().all(|c| c.held == c.cells.iter().filter(|w| en.slot_at(w.0) >= 0).count()));
            assert_eq!(en.count(), en.known.chunks.values().map(|c| c.held).sum::<usize>());
        }
        // the links kept up slot by slot match a full relink
        let kept: Vec<Vec<ParentLink>> = rs.entries.iter().map(|e| e.links.clone()).collect();
        for e in 0..rs.entries.len() {
            rs.link(e);
            let same = kept[e].len() == rs.entries[e].links.len()
                && kept[e] == rs.entries[e].links;
            assert!(same, "entry {e}: incremental links differ from a full relink");
        }
        let fresh = RingSet::new(&*sdf, &bounds, &cfg, v1.eye, 32.0, Some(v1));
        let omni = RingSet::new(&*sdf, &bounds, &cfg, v1.eye, 32.0, None);
        let set = |e: &Entry| {
            let mut v: Vec<[i32; 3]> = e.cell_of.iter().flatten().map(|c| c.to_array()).collect();
            v.sort();
            v
        };
        for ((a, b), o) in rs.entries.iter().zip(&fresh.entries).zip(&omni.entries) {
            let (sa, so) = (set(a), set(o));
            assert!(set(b).iter().all(|c| sa.binary_search(c).is_ok()));
            if a.is_view_limited() {
                let keep = (VIEW_MARGIN + 1.0) * a.s;
                assert!(a.cell_of.iter().zip(&a.pos).all(|(c, &p)| c.is_none() || v1.outside(p) <= keep));
            }
            if a.is_view_limited() {
                let s = a.s;
                let inview = |c: &[i32; 3]| v1.outside(rs.anchor + (IVec3::from_array(*c).as_vec3() + 0.5) * s) <= 0.0;
                assert!(so.iter().filter(|c| inview(c)).all(|c| sa.binary_search(c).is_ok()));
                assert!(sa.len() < so.len());
            } else {
                assert_eq!(sa, so);
            }
        }
    }

    /// A view that turns away and back gives the cells it takes back the slots they held, with the same probes (their
    /// light visibility words on the GPU are that probe's: ring_reset.wgsl keeps them).
    #[test]
    fn cells_taken_back_keep_their_slots() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| (p.y - 0.3).min(Vec3::new(p.x - 5.0, p.y - 0.5, p.z - 5.0).length() - 0.4));
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(40.0, 4.0, 40.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 3, ..Default::default() };
        let view = |eye: Vec3, fw: Vec3| {
            let rt = fw.cross(Vec3::Y).normalize();
            View { eye, fw, rt, up: rt.cross(fw), tan_h: 0.5, aspect: 1.6 }
        };
        let v0 = view(Vec3::new(5.0, 1.0, 5.0), Vec3::X);
        let rs = RingSet::new(&*sdf, &bounds, &cfg, v0.eye, 32.0, Some(v0));
        // per slot the probe the GPU's data is for: the last one an update put there
        let mut held = Mirror::of(&rs);
        let mut job = RingJob::on(Job::sliced(), rs, Geometry::field(sdf), vec![], None);
        let mut back = 0;
        for v in [view(v0.eye, Vec3::NEG_X), v0] {
            for en in job.settle(v.eye, Some(v), 1 << 20).iter().flat_map(|u| &u.entries) {
                for &(k, p, n) in en.slots.iter().filter(|s| s.1 != FAR) {
                    let was = std::mem::replace(&mut held.0[en.e].1[k as usize], (p, n));
                    if en.fresh.contains(&(k, true)) {
                        assert_eq!(was, (p, n), "entry {} slot {k}", en.e);
                        back += 1;
                    } else {
                        assert!(en.fresh.contains(&(k, false)), "entry {} slot {k}: a new probe not listed", en.e);
                    }
                }
            }
        }
        assert!(back > 0, "no cell took back its slot");
    }

    /// The job's updates are bounded and each leaves the frame's copy consistent; for the same cameras they are the same
    /// on a thread and in slices, and lead to what tracking in place gives. Cameras that overtake it lose nothing.
    #[test]
    fn the_job_publishes_consistent_parts() {
        let sdf = || -> Box<crate::snapper::SdfFn> { Box::new(|p: Vec3| (p.y - 0.3).min(Vec3::new(p.x - 5.0, p.y - 0.5, p.z - 5.0).length() - 0.4)) };
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(40.0, 4.0, 40.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 3, ..Default::default() };
        let view = |eye: Vec3, fw: Vec3| {
            let rt = fw.normalize().cross(Vec3::Y).normalize();
            View { eye, fw: fw.normalize(), rt, up: rt.cross(fw.normalize()), tan_h: 0.5, aspect: 1.6 }
        };
        let v0 = view(Vec3::new(5.0, 1.0, 5.0), Vec3::X);
        // a turn, a step, a jump across the scene and back near where it began
        let path = [view(v0.eye, Vec3::Z), view(Vec3::new(6.0, 1.0, 6.5), Vec3::Z), view(Vec3::new(35.0, 1.0, 33.0), Vec3::NEG_X), view(Vec3::new(9.0, 1.0, 13.0), Vec3::new(-0.6, -0.2, -0.77))];
        let new = || RingSet::new(&*sdf(), &bounds, &cfg, v0.eye, 32.0, Some(v0));
        let px: Vec<u64> = (0..new().entries.len()).map(|e| 16 << (2 * (e % 3))).collect();
        let limit = 8192;
        let run = |job: Job<()>| {
            let rs = new();
            let mut c = Mirror::of(&rs);
            let mut job = RingJob::on(job, rs, Geometry::field(sdf()), px.clone(), None);
            let mut all = vec![];
            for v in path {
                for u in job.settle(v.eye, Some(v), limit) {
                    assert!(u.entries.iter().map(|e| e.slots.len()).sum::<usize>() <= UPDATE_SLOTS);
                    assert!(u.entries.iter().map(|e| e.fresh.len() as u64 * px[e.e]).sum::<u64>() <= limit);
                    c.apply(&u);
                    all.push(u);
                }
            }
            (all, c)
        };
        let (a, ca) = run(Job::new("test rings"));
        let (b, _) = run(Job::sliced());
        assert!(a.len() > path.len() && a == b);
        let mut rs = new();
        for v in path {
            track(&mut rs, &*sdf(), v.eye, Some(v));
        }
        // the same probes, whatever their slots
        let probes = |c: &Mirror| -> Vec<Vec<[u32; 3]>> {
            c.0.iter().map(|e| { let mut v: Vec<_> = e.1.iter().filter(|s| s.0 != FAR).map(|s| s.0.to_array().map(f32::to_bits)).collect(); v.sort(); v }).collect()
        };
        assert!(probes(&ca) == probes(&Mirror::of(&rs)));

        // live: a camera every slice, never waiting for the last one, in slices of no time
        let rs = new();
        let mut c = Mirror::of(&rs);
        let mut job = RingJob::on(Job::sliced(), rs, Geometry::field(sdf()), px.clone(), None);
        for i in 0..400 {
            let t = i as f32 / 400.0;
            let v = view(path[0].eye.lerp(path[3].eye, t), Vec3::new((6.0 * t).cos(), 0.0, (6.0 * t).sin()));
            job.follow(v.eye, Some(v), limit);
            job.poll(0.0);
            if i % 3 == 0 {
                if let Some(u) = job.take() {
                    c.apply(&u);
                }
            }
        }
        // (from a jump away, so that every window centres on the last camera)
        for v in [path[2], path[3]] {
            job.settle(v.eye, Some(v), limit).iter().for_each(|u| c.apply(u));
        }
        assert!(job.settled() && job.take().is_none());
        // every probe the view needs is there, as in place
        let fresh = Mirror::of(&RingSet::new(&*sdf(), &bounds, &cfg, path[3].eye, 32.0, Some(path[3])));
        for (e, (have, want)) in probes(&c).iter().zip(probes(&fresh)).enumerate() {
            assert!(want.iter().all(|p| have.binary_search(p).is_ok()), "entry {e}");
        }
    }

    /// Chunks are snapped as they are missed: what the view reads first, there coarse before fine and near before far,
    /// and a coarser stack's lower levels inside the finer one's box after all that is read.
    #[test]
    fn missed_cells_come_first() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| p.y);
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(64.0, 8.0, 64.0) };
        let cfg = ProbeConfig { s0: 0.125, levels: 3, ..Default::default() };
        let eye = Vec3::new(32.0, 1.0, 32.0);
        let v = View { eye, fw: Vec3::X, rt: Vec3::Z, up: Vec3::Y, tan_h: 0.5, aspect: 1.6 };
        let rs = RingSet::new(&*sdf, &bounds, &cfg, eye, 64.0, Some(v));
        assert!(rs.stacks() > 2);
        // the turn of entry e's chunk at p
        let turn = |e: usize, p: Vec3| rs.turn(e, ((p - rs.anchor) / (CHUNK as f32 * rs.entries[e].s)).floor().as_ivec3().to_array(), eye, Some(v));
        let (near, far, behind) = (eye + 3.0 * Vec3::X, eye + 7.0 * Vec3::X, eye - 6.0 * Vec3::X);
        assert!(turn(2, near) < turn(1, near) && turn(1, near) < turn(0, near) && turn(0, near) < turn(0, far));
        // (the second stack is read from 8 m on)
        assert!(turn(3, eye + 14.0 * Vec3::X) < turn(2, behind) && turn(2, behind) < turn(3, near));
        // level 0 has no slots behind the eye
        assert!(turn(3, near) < turn(0, behind));
        // a stack's top level is read past it, wherever it is
        assert_eq!(turn(5, near).class, 0);
    }

    /// Helpers that answer late and out of order, lose some jobs or stop answering change nothing about what the rings come
    /// to at a camera: the probes and links are those the job finds alone. Nor do cameras that come while they work.
    #[test]
    fn helpers_change_nothing() {
        use crate::crew::{Answer, Crew};
        use crate::snap_work::Snapper;
        use std::sync::{atomic::{AtomicUsize, Ordering::SeqCst}, Arc};
        struct Fake {
            helper: Snapper,
            jobs: Vec<Option<Vec<u8>>>,
            looks: usize,
            /// each job of this number is lost
            lost: usize,
            /// jobs answered before they answer no more
            until: usize,
            done: Arc<AtomicUsize>,
        }
        impl Crew for Fake {
            fn ready(&self) -> usize {
                2
            }
            fn ask(&mut self, job: &[u8]) -> u32 {
                self.jobs.push(Some(job.to_vec()));
                self.jobs.len() as u32 - 1
            }
            fn take(&mut self, ticket: u32) -> Answer {
                self.looks += 1;
                let i = ticket as usize;
                if i % self.lost == self.lost - 1 {
                    return Answer::Lost;
                }
                if i >= self.until || self.looks % 3 != 0 {
                    return Answer::Later;
                }
                self.done.fetch_add(1, SeqCst);
                Answer::Done(self.helper.run(&self.jobs[i].take().unwrap()).unwrap())
            }
        }
        let bounds = Bounds { min: Vec3::new(-3.0, -1.0, -3.0), size: Vec3::new(6.0, 3.0, 6.0) };
        let cfg = ProbeConfig { s0: 0.0625, levels: 3, ..Default::default() };
        let view = |eye: Vec3, fw: Vec3| {
            let rt = fw.cross(Vec3::Y).normalize();
            View { eye, fw, rt, up: rt.cross(fw), tan_h: 0.5, aspect: 1.6 }
        };
        let v0 = view(Vec3::new(-2.0, 0.8, -2.0), Vec3::X);
        let path = [view(v0.eye, Vec3::Z), view(Vec3::new(1.8, 0.9, 1.0), Vec3::NEG_X), view(Vec3::new(-0.2, 0.5, 1.9), Vec3::NEG_Z)];
        // per entry each probe with its parents', whatever their slots
        let probes = |c: &Mirror| -> Vec<Vec<([u32; 3], Vec<([u32; 3], u32)>)>> {
            let at = |p: Vec3| p.to_array().map(f32::to_bits);
            (0..c.0.len())
                .map(|e| {
                    let mut v: Vec<_> = c.0[e].1.iter().enumerate().filter(|s| s.1.0 != FAR).map(|(k, s)| {
                        let l = parent_entry(e, 3, c.0.len()).map(|_| c.0[e].3[k]).into_iter().flat_map(|l| l.idx.into_iter().zip(l.w)).filter(|l| l.0 >= 0);
                        (at(s.0), l.map(|(i, w)| (at(c.0[parent_entry(e, 3, c.0.len()).unwrap()].1[i as usize].0), w.to_bits())).collect())
                    }).collect();
                    v.sort();
                    v
                })
                .collect()
        };
        let run = |fake: Option<(usize, usize)>, live: bool| {
            let geo = crate::snap_work::tests::geometry(bounds);
            let rs = RingSet::new(&geo, &bounds, &cfg, v0.eye, 12.0, Some(v0));
            let done = Arc::new(AtomicUsize::new(0));
            let crew = fake.map(|(lost, until)| {
                let helper = Snapper::from_bytes(&Snapper::bytes(&geo, &cfg).unwrap()).unwrap();
                Box::new(Fake { helper, jobs: vec![], looks: 0, lost, until, done: done.clone() }) as Box<dyn Crew>
            });
            let mut c = Mirror::of(&rs);
            let mut job = RingJob::on(Job::sliced(), rs, geo, vec![], crew);
            let mut at = vec![];
            for (i, v) in path.into_iter().enumerate() {
                // on the way there a new camera at every look, turning and stepping back too
                for n in (0..60).filter(|_| live) {
                    let t = if n % 7 == 6 { 0.0 } else { n as f32 / 60.0 };
                    let from = if i == 0 { v0 } else { path[i - 1] };
                    let w = view(from.eye.lerp(v.eye, t), Vec3::new((5.0 * t).cos(), 0.0, (5.0 * t).sin()));
                    job.follow(w.eye, Some(w), u64::MAX);
                    job.poll(0.2);
                    if let Some(u) = job.take() {
                        c.apply(&u);
                    }
                }
                // there; then by way of the far corner, so that every window centres on the camera whatever the way
                // here
                let far = view(Vec3::new(2.9 * -v.eye.x.signum(), 0.9, 2.9 * -v.eye.z.signum()), v.fw);
                for w in [v, far, v] {
                    job.follow(w.eye, Some(w), u64::MAX);
                    while !job.settled() {
                        job.poll(1.0);
                        while let Some(u) = job.take() {
                            c.apply(&u);
                        }
                    }
                    assert!(probes(&c).iter().all(|e| e.windows(2).all(|w| w[0].0 != w[1].0)), "a cell has two probes");
                }
                at.push(probes(&c));
            }
            (at, done.load(SeqCst))
        };
        let (alone, _) = run(None, false);
        assert!(alone[0] != alone[1] && alone[1] != alone[2]);
        for (lost, until) in [(usize::MAX, usize::MAX), (3, usize::MAX), (usize::MAX, 5)] {
            let (helped, done) = run(Some((lost, until)), false);
            assert!(done >= 5);
            assert!(helped == alone, "with every {lost}th job lost and {until} answered");
            let (live, _) = run(Some((lost, until)), true);
            // (of the cells up to one farther out than a view takes in, those stay whose slots an earlier view gave them: `fit`)
            let kept = |at: &[Vec<Vec<([u32; 3], Vec<([u32; 3], u32)>)>>]| -> Vec<Vec<Vec<[u32; 3]>>> {
                let near = |v: View, e: usize, p: [u32; 3]| v.outside(Vec3::from_array(p.map(f32::from_bits))) <= VIEW_MARGIN * cfg.s0 * 2f32.powi((e / 3 + e % 3) as i32);
                at.iter().zip(path).map(|(c, v)| c.iter().enumerate().map(|(e, l)| l.iter().map(|p| p.0).filter(|&p| near(v, e, p)).collect()).collect()).collect()
            };
            assert!(kept(&live) == kept(&alone), "with cameras on the way, every {lost}th job lost and {until} answered");
        }
    }

    /// A job whose other side is dropped ends within a round of snapping, also where it has nothing to send.
    #[test]
    fn a_dropped_job_ends_mid_track() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        use std::sync::Arc;
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(40.0, 4.0, 40.0) };
        // every cell near a surface and none in the probe volumes: all are looked at, and give no probes, so no updates
        const NOWHERE: &[Bounds] = &[Bounds { min: Vec3::splat(-9.0), size: Vec3::ONE }];
        let cfg = ProbeConfig { s0: 0.25, levels: 3, volumes: NOWHERE, ..Default::default() };
        let (from, to) = (Vec3::new(5.0, 1.0, 5.0), Vec3::new(35.0, 1.0, 33.0));
        let new = || RingSet::new(&Geometry::field(Box::new(|_: Vec3| 0.1)), &bounds, &cfg, from, 32.0, None);
        let all = Arc::new(AtomicUsize::new(0));
        let count = all.clone();
        track(&mut new(), &Geometry::field(Box::new(move |_: Vec3| { count.fetch_add(1, SeqCst); 0.1 })), to, None);
        // (looked up, reached: the job is in the middle of its first round, where it waits until the drop)
        let (seen, reached, gone) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let sdf = {
            let (seen, reached, gone) = (seen.clone(), reached.clone(), gone.clone());
            move |_: Vec3| {
                seen.fetch_add(1, SeqCst);
                reached.store(true, SeqCst);
                while !gone.load(SeqCst) {
                    std::thread::yield_now();
                }
                0.1
            }
        };
        let mut job = RingJob::on(Job::new("test rings"), new(), Geometry::field(Box::new(sdf)), vec![], None);
        job.follow(to, None, 1 << 20);
        // (the updates that free the old place's slots are taken as they come)
        while !reached.load(SeqCst) {
            job.take();
            std::thread::yield_now();
        }
        drop(job);
        gone.store(true, SeqCst);
        // the geometry goes with the thread
        while Arc::strong_count(&seen) > 1 {
            std::thread::yield_now();
        }
        let (seen, all) = (seen.load(SeqCst), all.load(SeqCst));
        assert!(all > 4 * seen, "{seen} of {all} lookups");
    }
}
