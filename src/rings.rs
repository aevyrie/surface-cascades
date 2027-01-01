//! Probe rings (docs/ALGORITHM.md, "Probe rings"): ring-restarted cascade stacks that follow the camera.
//!
//! Stack j is the cascade of `nls` levels with base spacing sb = s0·2^j; level entry e = j·nls + k has spacing
//! s = sb·2^k on the plain cascade's lattice (cells counted from the scene bounds' corner, the anchor). Lookups read
//! stack j inside its selection box, the camera ± K·sb at most, crossfading to stack j+1 across the outer share
//! BAND of it. Entry e has a window of cells around the camera covering that box, its band and
//! a cell of trilinear support (level 0), widened by one of its own cells above (level 0's parents), plus its lag: the
//! window moves by whole cells when the camera is more than LAG base cells (at least 3/4 of a cell) off its centre. An
//! axis the window spans whole stays put.
//!
//! Each level keeps a fixed pool of probe slots, which its entries share, one per stack, and each entry a toroidal cell
//! index (world cell a at (a mod dims)). Here are the windows and the pools' sizes; which cells have a probe, where it
//! lies, its slot and its links are the GPU's alone (place.rs): a move hands it the boxes of cells that entered
//! (`RingSet::follow`), and every cell is settled in the frame it enters. A point whose cell has no probe with light reads the
//! coarser levels, up the stack and on through the next stacks' tops (lookup.wgsl `coarser`).
//!
//! A stack's top level merges into the next stack's top level (`parent_entry`): the far field keeps the top level's
//! angular resolution, as in the plain cascade, at twice the spacing per stack. The last stack's top traces to the
//! scene diagonal.
//!
//! Env RINGS=0 (identity checks): a scene whose level-0 grid fits SINGLE_CELLS is one stack over its bounds that never
//! moves, the plain cascade.

use crate::scenes::{Bounds, ProbeConfig};
use crate::snapper::{near_block, near_surface, place_level, snap_near, Empties, Grid, Surface};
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

/// steps of RingSet::sized's K grid per halving
const K_STEPS: f32 = 64.0;

/// cells or blocks looked up between two pauses of the sizing (natively, where nothing waits, all)
const GROUP: usize = if cfg!(target_arch = "wasm32") { 256 } else { usize::MAX };

/// The cells the estimates of `RingSet::sized` have snapped, by spacing (bits) and cell: those far from the surface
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

/// The slots of the levels `RingSet::build` makes.
#[derive(Clone, Copy)]
enum Slots<'a> {
    /// from an estimate of their probes that snaps this many of an entry's cells near the surface
    Estimate(usize, &'a SnapMemo),
    /// these
    Known(&'a [u32]),
}

/// `RingSet::sizes` and the version of the search that finds them. Any change to what `RingSet::sized` finds for the same
/// inputs changes it (the test `sizes_output` holds a hash of one search's, so a change that does not fails).
const SIZES: &str = "ring sizes 5";

/// a free slot's position: far outside any window
pub const FAR: Vec3 = Vec3::splat(1e9);

/// crossfade band inside each selection box face, as a share of the box's half-extent: two stacks' light differs a little,
/// and over a band of a few cells the difference shows as an edge that follows the camera
pub const BAND: f32 = 0.25;

/// cells a window reaches past its selection box, in base cells of the stack
const PAST_CELLS: f32 = 3.0;

/// most stacks (entries.wgsl ring_lo / ring_hi)
pub const MAX_STACKS: usize = 16;

/// The camera's view frustum.
#[derive(Clone, Copy, PartialEq)]
pub struct View {
    pub eye: Vec3,
    pub fw: Vec3,
    pub rt: Vec3,
    pub up: Vec3,
    pub tan_h: f32,
    pub aspect: f32,
}

/// cells along a side of the chunks a window is searched in for surfaces
const CHUNK: i32 = 8;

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

pub struct Entry {
    pub s: f32,
    /// the level's lattice over the scene bounds (cells a probe may take)
    grid: Grid,
    /// window size (cells) and origin (cells from the anchor)
    pub dims: IVec3,
    pub org: IVec3,
    /// axes along which the window follows the camera
    moving: [bool; 3],
    /// camera offset from the window's centre (cells) that moves it
    lag: f32,
}

impl Entry {
    /// Cells of the window.
    pub fn cells(&self) -> usize {
        self.dims.as_usizevec3().element_product()
    }
    /// window origin offset into the toroidal index (org mod dims), as the shaders apply it
    pub fn torus(&self) -> IVec3 {
        self.org.rem_euclid(self.dims)
    }
    /// The cells of the lattice along x and y (the start light's rows: light.rs).
    pub fn lattice_dims(&self) -> IVec3 {
        self.grid.dims
    }
}

/// Cells that entered a window: its entry, the lowest one (counted from the window's corner), and how many along each axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entered {
    pub e: usize,
    pub lo: IVec3,
    pub n: IVec3,
}

/// The cells of the window (org, dims) that the window (old, dims) doesn't hold, in boxes
/// (the lowest cell, counted from the window's corner; the size) that don't overlap.
pub fn entered(org: IVec3, old: IVec3, dims: IVec3) -> Vec<(IVec3, IVec3)> {
    let (mut lo, mut hi) = (IVec3::ZERO, dims);
    let mut out = vec![];
    for i in 0..3 {
        // along axis i the slab that entered; the rest goes on to the next axis
        let by = org[i] - old[i];
        let (mut a, mut b) = (lo, hi);
        if by > 0 {
            a[i] = (dims[i] - by).max(0);
            hi[i] = a[i];
        } else {
            b[i] = (-by).min(dims[i]);
            lo[i] = b[i];
        }
        if a.cmplt(b).all() {
            out.push((a, b - a));
        }
        if lo[i] >= hi[i] {
            break;
        }
    }
    out
}

/// Where the stacks' selection boxes lie for a camera.
#[derive(Clone, Copy)]
pub struct Boxes {
    pub nls: usize,
    pub stacks: usize,
    pub s0: f32,
    /// selection half-extent in base cells that the resolution asks for and the windows cover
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
        let band = BAND * self.k * self.sb(j);
        if self.single || j + 1 == self.stacks {
            return (Vec3::splat(-1e9), Vec3::splat(1e9), band);
        }
        let h = self.k * self.sb(j);
        let lo = Vec3::from_array(std::array::from_fn(|a| if cam[a] - h <= self.anchor[a] { -1e9 } else { cam[a] - h }));
        let hi = Vec3::from_array(std::array::from_fn(|a| if cam[a] + h >= self.bmax[a] { 1e9 } else { cam[a] + h }));
        (lo, hi, band)
    }
}

pub struct RingSet {
    pub boxes: Boxes,
    cfg: ProbeConfig,
    pub entries: Vec<Entry>,
    /// per level its slots
    pub slots: Vec<usize>,
}

impl std::ops::Deref for RingSet {
    type Target = Boxes;
    fn deref(&self) -> &Boxes {
        &self.boxes
    }
}

impl RingSet {

    /// The rings whose buffers fit, `over` (their bytes over the most allowed) at most 1, with the largest selection
    /// half-extent on the grid k·2^(-n/K_STEPS) (n ≥ 0) that fits. The bytes follow from the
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
        over: impl Fn(&RingSet) -> f32,
        pause: &impl AsyncFn(),
    ) -> Self {
        let memo = SnapMemo::default();
        let kn = |n: i32| k * 2f32.powf(-n as f32 / K_STEPS);
        // grid step at or below k1 (K never grows past k: n ≥ 0)
        let step = |k1: f32| ((k / k1).log2() * K_STEPS - 1e-3).ceil().max(0.0) as i32;
        let try_n = async |n: i32, cells: usize| {
            let t0 = bevy::platform::time::Instant::now();
            let rs = Self::build(sdf, bounds, cfg, cam, kn(n), Slots::Estimate(cells, &memo), pause).await;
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
        best
    }

    /// What `sized` found, for `of_sizes`: K, and the levels' slots.
    pub fn sizes(&self) -> Vec<u8> {
        let slots = self.slots.iter().map(|&n| n as u32);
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
        over: impl Fn(&RingSet) -> f32,
        sizes: &[u8],
        pause: &impl AsyncFn(),
    ) -> Option<Self> {
        let w: Vec<u32> = sizes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let (&k1, slots) = w.split_first()?;
        let k1 = f32::from_bits(k1);
        if !(k1 >= 1.0 && k1 <= k) || slots.len() != cfg.levels {
            return None;
        }
        let rs = Self::build(sdf, bounds, cfg, cam, k1, Slots::Known(slots), pause).await;
        (over(&rs) <= 1.0).then_some(rs)
    }

    /// The name of `sizes` for these inputs of `sized`: `geometry` the hash of what `sdf` is made of, `most` the binding
    /// size `over` measures against.
    pub fn sizes_name(geometry: &blake3::Hash, bounds: &Bounds, cfg: &ProbeConfig, cam: Vec3, k: f32, most: f32) -> crate::stored::Name {
        let ProbeConfig { s0, levels, l0, offset, max_ray, volumes } = *cfg;
        let boxes: Vec<f32> = std::iter::once(bounds).chain(volumes).flat_map(|b| [b.min, b.size]).flat_map(|v| v.to_array()).collect();
        let opt = |o: Option<f32>| [o.is_some() as u32 as f32, o.unwrap_or(0.0)];
        crate::stored::Name::new(SIZES)
            .hash(geometry)
            .u32s(&[boxes.len() as u32, levels as u32])
            .f32s(&boxes)
            .f32s(&[[s0, offset], opt(l0), opt(max_ray), [k, most]].concat())
            .f32s(&cam.to_array())
    }

    /// The windows for selection half-extent k, their slots as `slots` gives them, or a single stack over the bounds (RINGS=0).
    #[allow(clippy::too_many_arguments)]
    async fn build<S: Surface + ?Sized>(
        sdf: &S,
        bounds: &Bounds,
        cfg: &ProbeConfig,
        cam: Vec3,
        k: f32,
        slots: Slots<'_>,
        pause: &impl AsyncFn(),
    ) -> Self {
        let nls = cfg.levels;
        let cells = (bounds.size / cfg.s0).round();
        let rings_off = std::env::var("RINGS").is_ok_and(|v| v == "0");
        let boxes = Boxes { nls, stacks: 1, s0: cfg.s0, k, anchor: bounds.min, bmax: bounds.min + bounds.size, single: false };
        let mut rs = Self { boxes, cfg: *cfg, entries: vec![], slots: vec![] };
        if rings_off && (cells.x as f64) * (cells.y as f64) * (cells.z as f64) <= SINGLE_CELLS {
            rs.boxes.single = true;
            rs.boxes.k = f32::INFINITY;
            (rs.entries, rs.slots) = (0..nls)
                .map(|kk| {
                    let grid = Grid::new(bounds, cfg.s0 * 2f32.powi(kk as i32));
                    let n = crate::job::now(place_level(sdf, &grid, cfg, &crate::job::Pace::free())).n();
                    (Entry { s: grid.s, grid, dims: grid.dims, org: IVec3::ZERO, moving: [false; 3], lag: f32::INFINITY }, (n as f32 * CAP_FACTOR) as usize + CAP_MIN)
                })
                .unzip();
            return rs;
        }
        // stacks until one selection box spans the bounds from anywhere in them
        let ext = bounds.size.max_element();
        let n_stacks = (0..MAX_STACKS).find(|&j| k * rs.sb(j) >= ext).unwrap_or(MAX_STACKS - 1) + 1;
        rs.boxes.stacks = n_stacks;
        // per level its slots: together the entries'
        let mut caps = vec![0; nls];
        for j in 0..n_stacks {
            let sb = rs.sb(j);
            // coverage radius around the camera: the box and PAST_CELLS (level 0's cell of trilinear support, the rest
            // spare); one of its own cells more above (the parents of level 0's outermost probes; further up, parents
            // missing at the window edge drop out of the link weights, as at the scene bounds)
            let r0 = (k + PAST_CELLS) * sb;
            for kk in 0..nls {
                pause().await;
                let s = sb * 2f32.powi(kk as i32);
                let grid = Grid::new(bounds, s);
                let r = if kk == 0 { r0 } else { r0 + s };
                let lag = (LAG * sb / s).max(0.75);
                let half = (r / s + lag + 0.5).ceil() as i32;
                let moving: [bool; 3] = std::array::from_fn(|a| 2 * half < grid.dims[a] + 2);
                let dims = IVec3::from_array(std::array::from_fn(|a| if moving[a] { 2 * half } else { grid.dims[a] }));
                let mut ent = Entry { s, grid, dims, org: IVec3::ZERO, moving, lag };
                ent.org = rs.want_org(&ent, cam);
                rs.entries.push(ent);
                // slots: CAP_FACTOR × the probes of the window, over the part of it inside the scene bounds (a window
                // starting at the bounds' edge covers more later); CAP_MIN spare
                let e = rs.entries.len() - 1;
                let ent = &rs.entries[e];
                let Slots::Estimate(most, memo) = slots else { continue };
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
                let fill = found.len() as f32 * near.len() as f32 / cells.len().max(1) as f32 * ent.cells() as f32 / inside;
                caps[kk] += ((fill * CAP_FACTOR) as usize).max(CAP_MIN);
            }
        }
        if let Slots::Known(known) = slots {
            caps = known.iter().map(|&c| c as usize).collect();
        }
        rs.slots = caps;
        rs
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
        let none = Empties::default();
        // (near the surface, its probe)
        let snap = |a: IVec3| near_surface(sdf, &g, a).map_or((false, None), |d0| (true, snap_near(sdf, &g, cfg, a, d0, &none)));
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

    /// Every cell of every window, for the first placement.
    pub fn all(&self) -> Vec<Entered> {
        self.entries.iter().enumerate().map(|(e, en)| Entered { e, lo: IVec3::ZERO, n: en.dims }).collect()
    }

    /// Moves the windows that the camera is more than their lag off centre of to it; the cells that entered them.
    pub fn follow(&mut self, cam: Vec3) -> Vec<Entered> {
        let mut out = vec![];
        for e in 0..self.entries.len() {
            let en = &self.entries[e];
            if self.lag(en, cam).abs().max_element() > en.lag {
                let (want, old, dims) = (self.want_org(en, cam), en.org, en.dims);
                out.extend(entered(want, old, dims).into_iter().map(|(lo, n)| Entered { e, lo, n }));
                self.entries[e].org = want;
            }
        }
        out
    }
}

/// The entry whose probes are entry e's merge parents (spacing 2×): the next level of its stack; for a stack's top
/// level, the next stack's top level (the same angular resolution); none at the last stack's top.
pub fn parent_entry(e: usize, nls: usize, n: usize) -> Option<usize> {
    let p = if e % nls + 1 < nls { e + 1 } else { e + nls };
    (p < n).then_some(p)
}

/// The runs a frame's cascade updates come in (cascade.wgsl), each by an entry of its: a level's entries together, but the
/// stacks' tops, each of which merges into the next, one by one. A run's parents are in a later one.
pub fn runs(nls: usize, stacks: usize) -> Vec<usize> {
    (0..nls - 1).chain((0..stacks).map(|j| (j + 1) * nls - 1)).collect()
}

/// Entry e's place in `runs` (the shaders' run_of).
#[cfg(test)]
pub fn run_of(e: usize, nls: usize) -> usize {
    if e % nls + 1 < nls { e % nls } else { nls - 1 + e / nls }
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

fn window_cells(org: IVec3, dims: IVec3) -> impl Iterator<Item = IVec3> {
    (0..dims.z).flat_map(move |z| (0..dims.y).flat_map(move |y| (0..dims.x).map(move |x| org + IVec3::new(x, y, z))))
}

/// corner j of 8
fn corner(j: i32) -> IVec3 {
    IVec3::new(j & 1, (j >> 1) & 1, j >> 2)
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

    /// Every entry is in one run, its parents in a later one, and no two entries of a run merge.
    #[test]
    fn runs_come_after_their_parents() {
        let (nls, stacks) = (5, 3);
        let runs = runs(nls, stacks);
        assert_eq!(runs.len(), nls - 1 + stacks);
        for e in 0..nls * stacks {
            let i = run_of(e, nls);
            assert_eq!(runs[i] % nls, e % nls);
            assert!(e % nls + 1 < nls || runs[i] == e);
            assert!(parent_entry(e, nls, nls * stacks).is_none_or(|p| run_of(p, nls) > i));
        }
    }

    /// The boxes of a moved window hold each cell it takes in once, and no other.
    #[test]
    fn entered_cells_are_the_new_ones() {
        let (old, d) = (IVec3::new(-3, 2, 5), IVec3::new(17, 9, 12));
        let held = |a: IVec3, o: IVec3| (a - o).cmpge(IVec3::ZERO).all() && (a - o).cmplt(d).all();
        for by in [IVec3::ZERO, IVec3::X, IVec3::new(-2, 0, 0), IVec3::new(3, -1, 2), IVec3::new(19, 0, 0), IVec3::new(-7, 0, 1), IVec3::new(0, 14, 0), IVec3::new(-30, 2, -40)] {
            let org = old + by;
            let order = |v: &mut Vec<IVec3>| v.sort_by_key(|a| (a.z, a.y, a.x));
            let mut new: Vec<IVec3> = window_cells(org, d).filter(|&a| !held(a, old)).collect();
            let mut got: Vec<IVec3> = entered(org, old, d).iter().flat_map(|b| window_cells(org + b.0, b.1)).collect();
            (order(&mut new), order(&mut got));
            assert_eq!(got, new, "moved by {by}");
        }
    }

    /// The windows hold the cells that lookups and merges at the camera need, wherever it goes, and a camera that stays moves none.
    #[test]
    fn windows_follow_the_camera() {
        let sdf: Box<crate::snapper::SdfFn> = Box::new(|p: Vec3| p.y - 0.3);
        let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(400.0, 4.0, 400.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 3, ..Default::default() };
        let mut rs = bevy::tasks::block_on(RingSet::build(&*sdf, &bounds, &cfg, Vec3::splat(5.0), 16.0, Slots::Known(&[64; 3]), &async || ()));
        for cam in [Vec3::new(5.0, 1.0, 5.0), Vec3::new(5.6, 1.0, 5.0), Vec3::new(300.0, 1.0, 17.0), Vec3::new(40.0, 2.0, 390.0)] {
            rs.follow(cam);
            assert_eq!(rs.follow(cam), vec![], "{cam}: a second time");
            for j in 0..rs.stacks() - 1 {
                let (lo, hi, _) = rs.sel_box(j, cam);
                let en = &rs.entries[j * rs.nls];
                let (a, b) = (rs.min(j * rs.nls) + 0.5 * en.s, rs.min(j * rs.nls) + (en.dims.as_vec3() - 0.5) * en.s);
                for i in (0..3).filter(|&i| en.moving[i]) {
                    assert!((a[i] <= lo[i] || lo[i] < -1e8) && (b[i] >= hi[i] || hi[i] > 1e8), "{cam}, stack {j}: window {a} .. {b}, box {lo} .. {hi}");
                }
            }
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
        let over = |r: &RingSet| crate::solver::ring_binding_bytes(r, 5).iter().map(|b| b.1 as f32 / most).fold(0.0, f32::max);
        let none = async || ();
        let sizes = |b: &[u8]| bevy::tasks::block_on(RingSet::of_sizes(&*sdf, &bounds, &cfg, v.eye, 64.0, over, b, &none));
        let found = bevy::tasks::block_on(RingSet::sized(&*sdf, &bounds, &cfg, v.eye, 64.0, over, &none));
        assert!(found.k < 64.0 && found.k > 8.0, "K {}: no search", found.k);
        let bytes = found.sizes();
        let stored = sizes(&bytes).unwrap();
        assert_eq!(stored.sizes(), bytes);
        assert!(found.entries.iter().zip(&stored.entries).all(|(a, b)| a.dims == b.dims));
        for bad in [&bytes[..bytes.len() - 4], &bytes[..4], &[], &[bytes.clone(), vec![1, 0, 0, 0]].concat()] {
            assert!(sizes(bad).is_none());
        }
        let got = blake3::hash(&bytes).to_hex()[..16].to_string();
        assert_eq!(got, "bd6fd97b74b81cb4", "the search's result changed: change SIZES and this hash to {got}");

        let g = blake3::hash(b"geometry");
        let name = |g, b: &Bounds, c: &ProbeConfig, k, cam, most| RingSet::sizes_name(g, b, c, cam, k, most).finish();
        let base = name(&g, &bounds, &cfg, 64.0, v.eye, most);
        assert_eq!(base, name(&g, &bounds, &cfg, 64.0, v.eye, most));
        for other in [
            name(&blake3::hash(b"other"), &bounds, &cfg, 64.0, v.eye, most),
            name(&g, &Bounds { size: bounds.size + 0.1, ..bounds }, &cfg, 64.0, v.eye, most),
            name(&g, &bounds, &ProbeConfig { s0: 0.26, ..cfg }, 64.0, v.eye, most),
            name(&g, &bounds, &ProbeConfig { levels: 4, ..cfg }, 64.0, v.eye, most),
            name(&g, &bounds, &ProbeConfig { l0: Some(0.5), ..cfg }, 64.0, v.eye, most),
            name(&g, &bounds, &ProbeConfig { max_ray: Some(0.5), ..cfg }, 64.0, v.eye, most),
            name(&g, &bounds, &ProbeConfig { offset: 0.03, ..cfg }, 64.0, v.eye, most),
            name(&g, &bounds, &ProbeConfig { volumes: &[Bounds { min: Vec3::ZERO, size: Vec3::ONE }], ..cfg }, 64.0, v.eye, most),
            name(&g, &bounds, &cfg, 63.0, v.eye, most),
            name(&g, &bounds, &cfg, 64.0, v.eye + 0.01, most),
            name(&g, &bounds, &cfg, 64.0, v.eye, 5e6),
        ] {
            assert_ne!(base, other);
        }
    }

}
