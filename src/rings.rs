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
//! the slots of the cells that left and snaps the cells that entered (`snapper::snap_cell`, the rule that places the
//! whole grid; within a budget a frame, coarsest levels first, the rest left `pending` without a probe for the next
//! frames; the coarsest level snaps all its cells whatever the budget), then relinks the entry and the entries that
//! merge into it. A cell that comes back while the slot it left is still free takes that slot back (free slots are
//! reused longest-free first), with the same probe, so the slot's light visibility words on the GPU stay valid
//! (`take_kept`, ring_reset.wgsl). The GPU sees slots as probes; a free slot sits far away, unindexed and unlinked. An
//! entry keeps every snapped cell of its window (`known`) and gives its slots to them by rank (`fit`): free slots
//! first, then, with none free, a cell takes the slot of the resident ranked last if that ranks after it (distance
//! outside the view frustum, then from the eye). An evicted cell stays known and takes a slot back when it ranks high
//! enough again; a point whose cell has no probe reads the coarser levels, up the stack and on through the next stacks'
//! tops (lookup.wgsl `coarser`). Cells enter the window outside every box a lookup reads, and new slots count as newly
//! active in the LOD, so they update before the camera comes close enough to read them.
//!
//! View-limited entries: a level whose intervals end inside its stack's selection box (l0·(2^(k+1) − 1) ≤ K·sb)
//! only gathers light from within the ring, which in-view probes trace in every direction themselves. Its window keeps
//! every snapped cell on the CPU but gives slots only to those inside the view frustum dilated by VIEW_MARGIN of its
//! cells; lookups outside fall back to the coarser levels (lookup.wgsl irr_fallback, as at the scene bounds). The
//! frustum is refitted when the view has turned or moved by REFIT_CELLS of its cells at the window's edge, which leaves
//! VIEW_MARGIN − REFIT_CELLS cells of margin (under a budget REFITS levels a frame, those farthest behind first, so a
//! fast turn can use up more of it); a refit that changes no slot changes nothing else. Coarser levels stay
//! omnidirectional: hits of in-view probes' rays out of view read them. Env RING_VIEW=0 keeps every level omnidirectional (A/B checks).
//!
//! A stack's top level merges into the next stack's top level (`parent_entry`): the far field keeps the top level's
//! angular resolution, as in the plain cascade, at twice the spacing per stack. The last stack's top traces to the
//! scene diagonal.
//!
//! Env RINGS=0 (identity checks): a scene whose level-0 grid fits SINGLE_CELLS is one stack over its bounds that never
//! moves, the plain cascade.

use crate::linker::ParentLink;
use crate::scenes::{Bounds, ProbeConfig};
use crate::snapper::{near_surface, place_level, snap_near, Grid, Surface};
use bevy::math::{IVec3, Vec3};
use bevy::platform::time::Instant;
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
/// The share of a window's cells an estimate snaps (picked by a hash of the cell, so a regular scene's lattice doesn't
/// alias with it)
const ESTIMATE_SHARE: f32 = 1.0 / 32.0;
/// `RingSet::sized` builds the rings once an estimate's bytes come within this of the most that fit (the estimate
/// reads high by several percent: the most probes a view holds is a maximum over noisy counts)
const ESTIMATE_CLOSE: f32 = 1.25;
/// steps of RingSet::sized's K grid per halving
const K_STEPS: f32 = 64.0;
/// Nominal CPU cost of trying one cell, µs on one thread, and of looking for the probe of one near the surface
/// (snapper::snap_near) at the base spacing s0 (at spacing s, √(s/s0) times that: its searches reach farther). `follow`'s budget counts these, so the same camera
/// path snaps the same cells on any machine.
const SNAP_US: f64 = 1.5;
const NEAR_US: f64 = 14.0;
/// Under a budget `follow` snaps as many cells at once as what is left pays for if each is near the surface, then again
/// with what the others left over, until a round would be under this part of the level's first: small rounds don't
/// pay for sharing them among the threads.
const SNAP_ROUNDS: usize = 8;

/// What `follow` may snap this frame: nominal CPU µs (SNAP_US, NEAR_US), and the texels of the probes the cells
/// give (probe_texels per entry: each new probe traces its whole map on its first update)
pub struct SnapBudget<'a> {
    pub us: f64,
    pub texels: u64,
    pub probe_texels: &'a [u64],
}

/// The cells the builds `RingSet::sized` tries have snapped, by spacing (bits) and cell: those far from the surface
/// (snapper::near_surface) as bits of 8³ blocks, and those near it with their probe (snapper::snap_near)
#[derive(Default)]
struct SnapMemo(std::sync::RwLock<SnapCells>);

#[derive(Default)]
struct SnapCells {
    far: bevy::platform::collections::HashMap<(u32, IVec3), [u64; 8]>,
    near: bevy::platform::collections::HashMap<(u32, IVec3), Option<(Vec3, Vec3)>>,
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
/// most view-limited entries refitted in a frame under a budget (a refit moves slots, and with them uploads, links and
/// the update schedule's lists). The rest wait their turn on the margin that remains, then their edge reads coarser levels.
const REFITS: usize = 2;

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
    /// Forget the cells outside the window (org, dims): they gave up their slots first.
    fn crop(&mut self, org: IVec3, dims: IVec3) {
        let n = &mut self.n;
        self.chunks.retain(|k, c| {
            if !chunk_within(*k, org, dims) {
                let was = c.cells.len();
                c.cells.retain(|w| within(w.0, org, dims));
                *n -= was - c.cells.len();
            }
            !c.cells.is_empty()
        });
    }
}

/// Cells still to be snapped, in the order they entered, as runs along x (first cell, length): a move of the window lists
/// its rows and not its cells, whose number the view's jump to another place makes large.
#[derive(Default)]
struct Pending {
    runs: std::collections::VecDeque<(IVec3, i32)>,
    n: usize,
}

impl Pending {
    fn is_empty(&self) -> bool {
        self.n == 0
    }
    fn extend(&mut self, runs: impl IntoIterator<Item = (IVec3, i32)>) {
        for r in runs {
            self.n += r.1 as usize;
            self.runs.push_back(r);
        }
    }
    /// Forget the cells outside the window (org, dims).
    fn crop(&mut self, org: IVec3, dims: IVec3) {
        self.runs.retain_mut(|(a, len)| {
            let (x0, x1) = (a.x.max(org.x), (a.x + *len).min(org.x + dims.x));
            (a.x, *len) = (x0, x1 - x0);
            *len > 0 && within(*a, org, dims)
        });
        self.n = self.runs.iter().map(|r| r.1 as usize).sum();
    }
    /// The first n cells (n ≤ self.n), taken out.
    fn take(&mut self, n: usize) -> Vec<IVec3> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let (a, len) = self.runs.front_mut().unwrap();
            let k = (*len).min((n - out.len()) as i32);
            out.extend((0..k).map(|x| *a + IVec3::X * x));
            (a.x, *len) = (a.x + k, *len - k);
            if *len == 0 {
                self.runs.pop_front();
            }
        }
        self.n -= n;
        out
    }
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
    /// slots that took back the cell they last held, with the same probe, since the last take_kept
    kept: Vec<u32>,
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
    /// cells that entered the window and are still to be snapped (`follow`), in the order they entered
    pending: Pending,
    /// changed while cells were pending: a refit (view-limited), and the entries that merge into it relinked in full,
    /// owed once they are all snapped
    owed: (bool, bool),
    /// cells that gained or lost their slot since the entries that merge into this one were last linked to it
    changed: Vec<IVec3>,
    /// changed since the last upload (take_dirty): slots (position, normal), toroidal index cells, links
    dirty_slots: Vec<u32>,
    dirty_cells: Vec<u32>,
    dirty_links: Vec<u32>,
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
            kept: vec![],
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
            owed: (false, false),
            changed: vec![],
            dirty_slots: vec![],
            dirty_cells: vec![],
            dirty_links: vec![],
        }
    }
    /// slots (position, normal) and toroidal index cells changed since the last call, sorted and deduplicated
    pub fn take_dirty(&mut self) -> (Vec<u32>, Vec<u32>) {
        (sorted(&mut self.dirty_slots), sorted(&mut self.dirty_cells))
    }
    /// links changed since the last call, sorted and deduplicated
    pub fn take_dirty_links(&mut self) -> Vec<u32> {
        sorted(&mut self.dirty_links)
    }
    /// slots that took back the cell they last held since the last call (their probe is the one they held), sorted
    pub fn take_kept(&mut self) -> Vec<u32> {
        sorted(&mut self.kept)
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
        let k = match back {
            Some(k) => {
                self.kept.push(k);
                k
            }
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
        self.known.hold(a, 1);
        self.changed.push(a);
        self.dirty_slots.push(k);
        self.dirty_cells.push(t as u32);
        Some(k)
    }
    fn release(&mut self, k: usize) {
        if let Some(a) = self.cell_of[k].take() {
            let t = self.tc(a);
            self.slot_of[t] = -1;
            self.left[k] = Some((a, self.pos[k], self.nrm[k]));
            self.held.insert(a, k as u32);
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
            self.changed.push(a);
            self.dirty_slots.push(k as u32);
            self.dirty_cells.push(t as u32);
        }
    }
}

pub struct RingSet {
    pub nls: usize,
    pub s0: f32,
    anchor: Vec3,
    bmax: Vec3,
    cfg: ProbeConfig,
    /// one stack over the bounds that never moves
    pub single: bool,
    /// selection half-extent in base cells
    pub k: f32,
    pub entries: Vec<Entry>,
    /// the last `follow`'s snaps: their nominal CPU µs (SNAP_US, NEAR_US), and the texels of the probes they gave
    pub snapped: (f64, u64),
    /// the last `follow`'s CPU ms: the snaps, the slots' fits (and the windows' moves), the links
    pub ms: [f64; 3],
    /// refits the last `follow` left for the next (REFITS)
    refits_left: bool,
}

impl RingSet {
    /// `k`: selection half-extent in base cells (main.rs ring_k: where a stack's base spacing projects to the target
    /// probe footprint).
    #[cfg(test)]
    pub fn new<S: Surface + ?Sized>(sdf: &S, bounds: &Bounds, cfg: &ProbeConfig, cam: Vec3, k: f32, view: Option<View>) -> Self {
        bevy::tasks::block_on(Self::build(sdf, bounds, cfg, cam, k, view, 1.0, None, &async || ()))
    }

    /// The rings whose buffers fit, `over` (their bytes over the most allowed) at most 1, with the largest selection
    /// half-extent on the grid k·2^(-n/K_STEPS) (n ≥ 0) that fits. Estimates (ESTIMATE_SHARE of each window's cells
    /// snapped, no probes placed or linked) step K down by the bytes' growth with it, a power p (2 at first, a level's
    /// slots growing with its box's area, then measured from the last two sizes), until one is within ESTIMATE_CLOSE;
    /// rings built from there (sharing their snapped cells) bracket the largest fit, and bisection finds it.
    /// `pause` is awaited between the levels.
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
        let try_n = async |n: i32, share: f32| {
            let t0 = bevy::platform::time::Instant::now();
            let rs = Self::build(sdf, bounds, cfg, cam, kn(n), view, share, Some(&memo), pause).await;
            let o = over(&rs);
            let what = if share < 1.0 { "estimate" } else { "built" };
            println!("probe rings: K {:.1} needs {o:.2} storage bindings ({what}, {:.0} ms)", kn(n), t0.elapsed().as_secs_f64() * 1e3);
            (rs, o)
        };
        let (mut last, mut p): (Option<(f32, f32)>, f32) = (None, 2.0);
        let mut n = 0;
        loop {
            let (rs, o) = try_n(n, ESTIMATE_SHARE).await;
            if rs.single {
                return rs; // a single stack over the bounds is built whole either way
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
            let (rs, o) = try_n(n, 1.0).await;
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
            let (rs, o) = try_n(up, 1.0).await;
            if o <= 1.0 {
                (n_fit, best) = (up, rs);
            } else {
                n_over = up;
            }
        }
        while n_fit - n_over > 1 {
            let mid = (n_fit + n_over) / 2;
            let (rs, o) = try_n(mid, 1.0).await;
            if o <= 1.0 {
                (n_fit, best) = (mid, rs);
            } else {
                n_over = mid;
            }
        }
        best
    }

    /// `share` < 1: an estimate (see `sized`)
    #[allow(clippy::too_many_arguments)]
    async fn build<S: Surface + ?Sized>(
        sdf: &S,
        bounds: &Bounds,
        cfg: &ProbeConfig,
        cam: Vec3,
        k: f32,
        view: Option<View>,
        share: f32,
        memo: Option<&SnapMemo>,
        pause: &impl AsyncFn(),
    ) -> Self {
        let nls = cfg.levels;
        let cells = (bounds.size / cfg.s0).round();
        let (anchor, bmax) = (bounds.min, bounds.min + bounds.size);
        let rings_off = std::env::var("RINGS").is_ok_and(|v| v == "0");
        let mut rs = Self { nls, s0: cfg.s0, anchor, bmax, cfg: *cfg, single: false, k, entries: vec![], snapped: (0.0, 0), ms: [0.0; 3], refits_left: false };
        if rings_off && (cells.x as f64) * (cells.y as f64) * (cells.z as f64) <= SINGLE_CELLS {
            rs.single = true;
            rs.k = f32::INFINITY;
            rs.entries = (0..nls)
                .map(|kk| {
                    let s = cfg.s0 * 2f32.powi(kk as i32);
                    let grid = Grid::new(bounds, s);
                    let l = place_level(sdf, &grid, cfg);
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
                        dims: grid.dims.max(IVec3::ONE),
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
                let dims = IVec3::from_array(std::array::from_fn(|a| if moving[a] { 2 * half } else { grid.dims[a].max(1) }));
                let mut ent = Entry {
                    dims,
                    slot_of: vec![-1; (dims.x * dims.y * dims.z) as usize],
                    moving,
                    lag,
                    ..Entry::empty(s, grid)
                };
                ent.org = rs.want_org(&ent, cam);
                // view-limited: its intervals end inside the selection box (the last stack's top at the scene diagonal)
                let limited = view_on && (kk + 1 < nls || j + 1 < n_stacks) && l0 * (2f32.powi(kk as i32 + 1) - 1.0) <= k;
                rs.entries.push(ent);
                // initial fill: every cell of the window. Slots: CAP_FACTOR × that, over the part of the window
                // inside the scene bounds (a window starting at the bounds' edge covers more later), and for a
                // view-limited entry the share of those probes that any view can hold (view_bound); CAP_MIN spare
                let e = rs.entries.len() - 1;
                let ent = &rs.entries[e];
                let cells: Vec<IVec3> = window_cells(ent.org, ent.dims).collect();
                let inside = cells.iter().filter(|&&a| ent.grid.contains(a)).count().max(1);
                let picked: Vec<IVec3> = if share < 1.0 { cells.iter().copied().filter(|&a| picked(a, share)).collect() } else { vec![] };
                let found = rs.snap(sdf, e, if share < 1.0 { &picked } else { &cells }, memo);
                let snapped = if share < 1.0 { found.len() as f32 * cells.len() as f32 / picked.len().max(1) as f32 } else { found.len() as f32 };
                let mut fill = snapped * cells.len() as f32 / inside as f32;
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
                let cap = ((fill * CAP_FACTOR) as usize).max(CAP_MIN);
                let ent = &mut rs.entries[e];
                ent.pos = vec![FAR; cap];
                ent.nrm = vec![Vec3::ZERO; cap];
                ent.cell_of = vec![None; cap];
                ent.free = (0..cap as u32).collect();
                ent.n_free = cap;
                ent.left = vec![None; cap];
                if share < 1.0 {
                    continue;
                }
                ent.known.extend(found);
                ent.limited = limited;
                rs.fit(e, view);
            }
        }
        if share < 1.0 {
            return rs;
        }
        for e in 0..rs.entries.len() {
            rs.link(e);
        }
        for en in &mut rs.entries {
            en.take_dirty();
            en.take_dirty_links();
            en.changed.clear();
        }
        rs
    }

    /// Entry e's slots for its known cells, under view `view`. A view-limited entry wants those in the frustum dilated by
    /// VIEW_MARGIN cells and frees the slots of those more than a cell beyond it; any other entry wants them all. Wanted
    /// cells take free slots, those ranked first (`rank`) first; with none free, a cell takes the slot of the resident
    /// ranked last, if that ranks after it. An evicted cell stays known, so it takes a slot back once it ranks high
    /// enough again; a point whose cell has no probe reads the coarser levels (lookup.wgsl `coarser`). Returns the
    /// slots that took in a cell and whether any slot changed.
    fn fit(&mut self, e: usize, view: Option<View>) -> (Vec<u32>, bool) {
        let en = &mut self.entries[e];
        let s = en.s;
        let (add, keep) = (VIEW_MARGIN * s, (VIEW_MARGIN + 1.0) * s);
        let limited = en.limited;
        en.last = view;
        let mut released = false;
        // the wanted cells without a slot, by chunk (deterministic: each chunk's in the order they were snapped), ranked
        // first to last when they don't all fit (a stable sort)
        let mut want: Vec<(IVec3, Vec3, Vec3)> = vec![];
        let mut leave: Vec<usize> = vec![];
        for c in en.known.chunks.values() {
            let v = view.filter(|_| limited);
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
        }
        for k in leave {
            en.release(k);
            released = true;
        }
        if want.len() > en.n_free {
            want.sort_by(|a, b| rank_cmp(rank(view, a.1), rank(view, b.1)));
        }
        let mut fresh = vec![];
        let mut over = vec![];
        for (a, p, n) in want {
            match en.alloc(a, p, n) {
                Some(k) => fresh.push(k),
                None => over.push((a, p, n)),
            }
        }
        if !over.is_empty() {
            // full: the residents ranked last give their slots to the waiting cells ranked before them (both in order)
            let mut res: Vec<((f32, f32), usize)> = (0..en.cell_of.len()).filter(|&k| en.cell_of[k].is_some()).map(|k| (rank(view, en.pos[k]), k)).collect();
            res.sort_by(|a, b| rank_cmp(b.0, a.0).then(a.1.cmp(&b.1)));
            for ((a, p, n), (r, k)) in over.into_iter().zip(res) {
                if rank_cmp(rank(view, p), r) != std::cmp::Ordering::Less {
                    break;
                }
                en.release(k);
                released = true;
                if let Some(k) = en.alloc(a, p, n) {
                    fresh.push(k);
                }
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        let changed = released || !fresh.is_empty();
        (fresh, changed)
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
        self.entries.len() / self.nls
    }
    /// base spacing of stack j
    pub fn sb(&self, j: usize) -> f32 {
        self.s0 * 2f32.powi(j as i32)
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
    /// stack j's selection box at camera cam (the last stack: everything), and its band; faces beyond the bounds are
    /// open (±1e9)
    pub fn sel_box(&self, j: usize, cam: Vec3) -> (Vec3, Vec3, f32) {
        let band = BAND_CELLS * self.sb(j);
        if self.single || j + 1 == self.stacks() {
            return (Vec3::splat(-1e9), Vec3::splat(1e9), band);
        }
        let h = self.k * self.sb(j);
        let lo = Vec3::from_array(std::array::from_fn(|a| if cam[a] - h <= self.anchor[a] { -1e9 } else { cam[a] - h }));
        let hi = Vec3::from_array(std::array::from_fn(|a| if cam[a] + h >= self.bmax[a] { 1e9 } else { cam[a] + h }));
        (lo, hi, band)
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
    /// added to it): (cell, position, normal).
    fn snap<S: Surface + ?Sized>(&self, sdf: &S, e: usize, cells: &[IVec3], memo: Option<&SnapMemo>) -> Vec<(IVec3, Vec3, Vec3)> {
        let (g, cfg) = (self.entries[e].grid, &self.cfg);
        // (near the surface, its probe)
        let snap = |a: IVec3| near_surface(sdf, &g, a).map_or((false, None), |d0| (true, snap_near(sdf, &g, cfg, a, d0)));
        let Some(memo) = memo else {
            return cells.par_iter().filter_map(|&a| snap(a).1.map(|(p, n)| (a, p, n))).collect();
        };
        let s = g.s.to_bits();
        let known: Vec<Option<Option<(Vec3, Vec3)>>> = {
            let m = memo.0.read().unwrap();
            cells.par_iter().map(|&a| m.get(s, a)).collect()
        };
        let miss: Vec<IVec3> = cells.iter().zip(&known).filter(|k| k.1.is_none()).map(|k| *k.0).collect();
        let got: Vec<(bool, Option<(Vec3, Vec3)>)> = miss.par_iter().map(|&a| snap(a)).collect();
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
        let anchor = self.anchor;
        let links: Vec<ParentLink> = c
            .pos
            .par_iter()
            .zip(&c.cell_of)
            .map(|(&q, a)| if a.is_some() { link(anchor, q, p) } else { ParentLink { idx: [-1; 8], w: [0.0; 8] } })
            .collect();
        let same = |a: &ParentLink, b: &ParentLink| a.idx == b.idx && a.w == b.w;
        if c.links.len() == links.len() {
            c.dirty_links.extend((0..links.len() as u32).filter(|&i| !same(&c.links[i as usize], &links[i as usize])));
        } else {
            c.dirty_links.extend(0..links.len() as u32);
        }
        c.links = links;
    }

    /// Links of entry e's slots in `ks`, and with `parent` of those whose parents include a cell that changed in the
    /// parent entry (`Entry::changed`).
    fn link_slots(&mut self, e: usize, ks: &[u32], parent: bool) {
        let Some(pe) = parent_entry(e, self.nls, self.entries.len()) else { return };
        let (lo, hi) = self.entries.split_at_mut(pe);
        let (c, p) = (&mut lo[e], &hi[0]);
        if c.links.len() != c.pos.len() {
            return self.link(e);
        }
        let anchor = self.anchor;
        let mut ks = ks.to_vec();
        if parent && !p.changed.is_empty() {
            // the lowest corner cells (link_base) of the probes a changed cell is a parent of, by toroidal cell
            let mut near = vec![false; p.slot_of.len()];
            for &a in &p.changed {
                for j in 0..8 {
                    near[p.tc(a - corner(j))] = true;
                }
            }
            let (pos, cell_of) = (&c.pos, &c.cell_of);
            let of = |k: &u32| cell_of[*k as usize].is_some() && near[p.tc(link_base(anchor, pos[*k as usize], p).0)];
            ks.par_extend((0..pos.len() as u32).into_par_iter().with_min_len(4096).filter(of));
        }
        for k in ks {
            let i = k as usize;
            let l = if c.cell_of[i].is_some() { link(anchor, c.pos[i], p) } else { ParentLink { idx: [-1; 8], w: [0.0; 8] } };
            if l.idx != c.links[i].idx || l.w != c.links[i].w {
                c.links[i] = l;
                c.dirty_links.push(k);
            }
        }
    }

    /// Moves every window the camera is more than its lag off centre, then snaps the cells that entered: all of them,
    /// or as many as `budget` allows, the coarsest levels' first (the rest stay `pending`, unindexed, for the next calls:
    /// cells enter the window outside every box a lookup reads, and a lookup where a level has no probe falls back to
    /// the coarser ones). Under fast motion the budget thus goes to the coarse levels, and the fine ones fill in as the
    /// camera slows; a cell that leaves its window before its turn is never snapped. Returns the entries that moved or
    /// took in cells, with the slots that took in a new cell, and the entries relinked (those, or their parent entry).
    pub fn follow<S: Surface + ?Sized>(&mut self, sdf: &S, cam: Vec3, view: Option<View>, budget: Option<SnapBudget>) -> (Vec<(usize, Vec<u32>)>, Vec<usize>) {
        self.snapped = (0.0, 0);
        self.ms = [0.0; 3];
        if self.single {
            return (vec![], vec![]);
        }
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let n = self.entries.len();
        // per entry: whether it changed, the slots that took in a cell
        let mut moved: Vec<Option<Vec<u32>>> = vec![None; n];
        // view-limited entries to refit after the snaps (their window moved, or they took in cells)
        let mut refit = vec![false; n];
        for e in 0..n {
            if self.entries[e].pos.is_empty() {
                continue;
            }
            if self.lag(&self.entries[e], cam).abs().max_element() <= self.entries[e].lag {
                continue;
            }
            let want = self.want_org(&self.entries[e], cam);
            let ent = &mut self.entries[e];
            let old_org = ent.org;
            ent.org = want;
            // free the slots whose cells left the window, and forget the cells that left it
            let left: Vec<IVec3> = ent.known.chunks.iter().filter(|(k, _)| !chunk_within(**k, want, ent.dims)).flat_map(|(_, c)| c.cells.iter().map(|w| w.0)).filter(|&a| !within(a, want, ent.dims)).collect();
            for a in left {
                let slot = ent.slot_of[ent.tc(a)];
                if slot >= 0 && ent.cell_of[slot as usize] == Some(a) {
                    ent.release(slot as usize);
                }
            }
            let d = ent.dims;
            ent.pending.crop(want, d);
            ent.known.crop(want, d);
            refit[e] = ent.limited;
            ent.pending.extend(entered_runs(want, old_org, d));
            moved[e] = Some(vec![]);
        }
        // snap the pending cells, the coarsest levels' first (each finer level's probes merge them as parents)
        let mut order: Vec<usize> = (0..n).filter(|&e| !self.entries[e].pending.is_empty()).collect();
        order.sort_by(|&a, &b| self.entries[b].s.total_cmp(&self.entries[a].s).then(a.cmp(&b)));
        let (mut us_left, mut texels_left) = budget.as_ref().map_or((f64::INFINITY, u64::MAX), |b| (b.us, b.texels));
        let mut taken = 0usize;
        // the coarsest level snaps all its cells whatever the budget: every lookup falls back to it
        let s_top = self.entries.iter().map(|en| en.s).fold(0.0, f32::max);
        'snap: for e in order {
            let pt = budget.as_ref().map_or(0, |b| b.probe_texels[e].max(1));
            let near_us = NEAR_US * ((self.entries[e].s / self.s0) as f64).sqrt();
            let mut first = 0;
            let whole = self.entries[e].s >= s_top;
            while !self.entries[e].pending.is_empty() {
                // each cell takes at most one probe: a chunk never lists more texels than are left (one cell at least
                // a frame, however coarse its probe)
                let fit = if budget.is_some() && !whole { ((us_left.max(0.0) / (SNAP_US + near_us)) as usize).min((texels_left / pt).min(usize::MAX as u64) as usize) } else { usize::MAX };
                let take = fit.max((taken == 0) as usize).min(self.entries[e].pending.n);
                first = first.max(take);
                if take == 0 || (take < self.entries[e].pending.n && take * SNAP_ROUNDS < first) {
                    break 'snap;
                }
                taken += take;
                let cells: Vec<IVec3> = self.entries[e].pending.take(take);
                let t = Instant::now();
                // the cells near the surface, then their probes
                let grid = self.entries[e].grid;
                let near: Vec<(IVec3, f32)> = cells.par_iter().filter_map(|&a| near_surface(sdf, &grid, a).map(|d0| (a, d0))).collect();
                let cfg = &self.cfg;
                let found: Vec<(IVec3, Vec3, Vec3)> = near.par_iter().filter_map(|&(a, d0)| snap_near(sdf, &grid, cfg, a, d0).map(|(p, n)| (a, p, n))).collect();
                self.ms[0] += ms(t);
                let us = take as f64 * SNAP_US + near.len() as f64 * near_us;
                us_left -= us;
                self.snapped.0 += us;
                texels_left = texels_left.saturating_sub(found.len() as u64 * pt);
                self.snapped.1 += found.len() as u64 * pt;
                // a view-limited entry fits once its move's cells are all snapped; any other takes them in as they come
                let ent = &mut self.entries[e];
                ent.known.extend(found);
                if ent.limited {
                    refit[e] = true;
                    moved[e].get_or_insert_with(Vec::new);
                } else {
                    let last = ent.last;
                    let (fresh, _) = self.fit(e, view.or(last));
                    moved[e].get_or_insert_with(Vec::new).extend(fresh);
                }
            }
        }
        // a view-limited entry's refit after a move waits until its pending cells are all snapped (once a move's, not once
        // a frame's share of them); a refit for the view doesn't. Under a budget the entries farthest behind go first,
        // the coarser of equals, REFITS a frame
        let mut due: Vec<(f32, usize)> = vec![];
        for e in (0..n).rev() {
            if self.entries[e].pos.is_empty() {
                continue;
            }
            self.entries[e].owed.0 |= refit[e];
            let owed = self.entries[e].owed.0 && self.entries[e].pending.is_empty();
            let by = view.map_or(0.0, |v| self.behind(e, v));
            if owed || by >= REFIT_CELLS {
                due.push((by + owed as u32 as f32, e));
            }
        }
        due.sort_by(|a, b| b.0.total_cmp(&a.0).then(self.entries[b.1].s.total_cmp(&self.entries[a.1].s)));
        self.refits_left = budget.is_some() && due.len() > REFITS;
        for (_, e) in due.into_iter().take(if budget.is_some() { REFITS } else { usize::MAX }) {
            self.entries[e].owed.0 &= !self.entries[e].pending.is_empty();
            let last = self.entries[e].last;
            let (fresh, changed) = self.fit(e, view.or(last));
            if changed {
                moved[e].get_or_insert_with(Vec::new).extend(fresh);
            }
        }
        // so does the relink of the entries that merge into a changed one
        for e in 0..n {
            self.entries[e].owed.1 |= moved[e].is_some();
        }
        self.ms[1] = ms(t0) - self.ms[0];
        let t1 = Instant::now();
        let nls = self.nls;
        let parents: Vec<usize> = (0..n).filter(|&e| self.entries[e].owed.1 && self.entries[e].pending.is_empty()).collect();
        let moved: Vec<(usize, Vec<u32>)> = moved.into_iter().enumerate().filter_map(|(e, m)| m.map(|m| (e, m))).collect();
        let mut relink: Vec<usize> = moved.iter().map(|m| m.0).chain(parents.iter().flat_map(|&p| (0..n).filter(move |&c| parent_entry(c, nls, n) == Some(p)))).collect();
        relink.sort_unstable();
        relink.dedup();
        for &p in &parents {
            self.entries[p].owed.1 = false;
        }
        // the entries' changed slots, and the probes that merge a cell that changed in the parent entry
        for &e in &relink {
            let ks = self.entries[e].dirty_slots.clone();
            self.link_slots(e, &ks, parent_entry(e, self.nls, n).is_some_and(|p| parents.contains(&p)));
        }
        for &p in &parents {
            self.entries[p].changed.clear();
        }
        self.ms[2] = ms(t1);
        (moved, relink)
    }

    /// Whether a budgeted `follow` left work for the next: cells that entered a window still to be snapped, refits.
    pub fn pending(&self) -> bool {
        self.entries.iter().any(|en| !en.pending.is_empty() || en.owed.0) || self.refits_left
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

/// the cells of the window (org, dims) that the window (old, dims) doesn't hold, in window_cells' order, as runs along x
fn entered_runs(org: IVec3, old: IVec3, dims: IVec3) -> impl Iterator<Item = (IVec3, i32)> {
    let rows = (0..dims.z).flat_map(move |z| (0..dims.y).map(move |y| org + IVec3::new(0, y, z)));
    rows.flat_map(move |r| {
        // the row's part of the old window: none, or [a, b)
        let (a, b) = if within(IVec3::new(old.x, r.y, r.z), old, dims) { ((old.x - r.x).clamp(0, dims.x), (old.x + dims.x - r.x).clamp(0, dims.x)) } else { (0, 0) };
        [(r, a), (r + IVec3::X * b, dims.x - b)]
    })
    .filter(|r| r.1 > 0)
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

    /// The cells a moved window takes in, row by row, are those of it the old window doesn't hold, in its order.
    #[test]
    fn entered_cells_are_the_new_ones() {
        let (old, d) = (IVec3::new(-3, 2, 5), IVec3::new(7, 3, 6));
        for by in [IVec3::ZERO, IVec3::X, IVec3::new(-2, 0, 0), IVec3::new(3, -1, 2), IVec3::new(9, 0, 0), IVec3::new(-7, 0, 1), IVec3::new(0, 4, 0)] {
            let new: Vec<IVec3> = window_cells(old + by, d).filter(|&a| !within(a, old, d)).collect();
            let mut p = Pending::default();
            p.extend(entered_runs(old + by, old, d));
            assert_eq!(p.n, new.len());
            // taken in two parts; then what a further move leaves of them
            let (n, k) = (p.n, p.n / 3);
            assert_eq!([p.take(k), p.take(n - k)].concat(), new, "moved by {by}");
            assert!(p.is_empty() && p.runs.is_empty());
            p.extend(entered_runs(old + by, old, d));
            let org = old + by + IVec3::new(2, 1, -1);
            p.crop(org, d);
            assert_eq!(p.take(p.n), new.into_iter().filter(|&a| within(a, org, d)).collect::<Vec<_>>());
        }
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
        rs.follow(&*sdf, to, None, None);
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
            rs.follow(&*sdf, v.eye, Some(v), None);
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
                && kept[e].iter().zip(&rs.entries[e].links).all(|(a, b)| a.idx == b.idx && a.w == b.w);
            assert!(same, "entry {e}: incremental links differ from a full relink");
        }
        // and under a budget, once every cell is snapped
        let mut rb = RingSet::new(&*sdf, &bounds, &cfg, v0.eye, 32.0, Some(v0));
        let px = vec![16; rb.entries.len()];
        for v in [view(v0.eye, Vec3::Z), v1] {
            rb.follow(&*sdf, v.eye, Some(v), Some(SnapBudget { us: 300.0, texels: u64::MAX, probe_texels: &px }));
        }
        while rb.pending() {
            rb.follow(&*sdf, v1.eye, Some(v1), Some(SnapBudget { us: 300.0, texels: u64::MAX, probe_texels: &px }));
        }
        for e in 0..rb.entries.len() {
            let kept = rb.entries[e].links.clone();
            rb.link(e);
            assert!(kept.iter().zip(&rb.entries[e].links).all(|(a, b)| a.idx == b.idx && a.w == b.w), "entry {e}: links under a budget");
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
        let mut rs = RingSet::new(&*sdf, &bounds, &cfg, v0.eye, 32.0, Some(v0));
        rs.follow(&*sdf, v0.eye, Some(v0), None);
        let held = |rs: &RingSet| -> Vec<Vec<(u32, IVec3, Vec3, Vec3)>> {
            rs.entries.iter().map(|e| (0..e.cap()).filter_map(|k| e.cell_of[k].map(|a| (k as u32, a, e.pos[k], e.nrm[k]))).collect()).collect()
        };
        let before = held(&rs);
        for e in &mut rs.entries {
            e.take_kept();
        }
        rs.follow(&*sdf, v0.eye, Some(view(v0.eye, Vec3::NEG_X)), None);
        rs.follow(&*sdf, v0.eye, Some(v0), None);
        let after = held(&rs);
        let mut back = 0;
        for (e, (b, a)) in before.iter().zip(&after).enumerate() {
            let kept = rs.entries[e].take_kept();
            for k in &kept {
                // a slot taken back holds the cell and probe it held before
                let was = b.iter().find(|h| h.0 == *k).expect("kept slot held no cell before");
                assert_eq!(a.iter().find(|h| h.0 == *k), Some(was), "entry {e} slot {k}");
            }
            back += kept.len();
        }
        assert!(back > 0, "no cell took back its slot");
    }
}
