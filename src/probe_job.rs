//! The probes' CPU work off the frame: one job at a time (job.rs) takes in what happened since the last (ring updates,
//! read-back marks, the ways of moving objects, the camera) and makes a batch: the buffer writes of the ring updates and
//! the work lists of the next frames (lod.rs). The frame runs the batch's lists one a frame while the next job works
//! (solver.rs `prepare`) and never waits for it: a job that takes longer than its lists last makes the light follow
//! later, not the frame.
//!
//! What makes a late list safe: a batch is applied whole, once the lists before it have run, so no list meets slots it
//! was not made for; a cell new in the index is traced in the frame the index takes it in; and a list counts as run in
//! the first frame it could run in, so what changes until it runs is taken up again by a later one.

use crate::job::Pace;
use crate::light::ProbeData;
use crate::linker::ParentLink;
use crate::lod::{Lod, LodWork, MovedPose, mark_words};
use crate::rings::RingUpdate;
use bevy::math::{IVec3, Vec3};
use bevy::platform::time::Instant;

/// The most frames of work lists in one batch.
pub const MAX_LISTS: usize = 8;

/// The jobs' time per frame on the web, whose build has no thread for them (ms): half of what the frame's other work leaves
/// of the display's period; or SLICE_SHARE of the frame where that is more, and twice that as far as it costs no refresh:
/// up to what is left of the period, or where the other work alone is longer than it. At least SLICE_LEAST, at most
/// SLICE_MOST. In a frame that waits for the GPU for more than a refresh the thread is idle most of the time: IDLE_SHARE of that,
/// at most IDLE_MOST, or the frames would run their lists again and again before the next ones are made.
pub struct Slice {
    /// the display's period, as far as frames have shown it, and the other work of a frame
    period: f64,
    busy: f64,
    pub ms: f64,
}

const SLICE_LEAST: f64 = 1.0;
const SLICE_SHARE: f64 = 0.1;
const SLICE_MOST: f64 = 4.0;
const IDLE_SHARE: f64 = 0.25;
const IDLE_MOST: f64 = 12.0;
/// What the rings' first way to the camera leaves of a frame (ms; `Slice::fill`): for the browser, and a frame longer than
/// the last.
const FILL_SPARE: f64 = 3.0;

/// Bytes of a finished batch's writes the web uploads per ms of the display's period: a queue write of much more can wait
/// for the browser's GPU process.
const UPLOAD_RATE: f64 = 28.0 * 1024.0;

impl Default for Slice {
    fn default() -> Self {
        Self { period: 1e3 / 60.0, busy: 0.0, ms: SLICE_LEAST }
    }
}

impl Slice {
    /// After a frame: its interval, and its work on the thread without the slices (ms).
    pub fn follow(&mut self, interval: f64, busy: f64) {
        // the shortest interval lately; missed frames don't count as a longer period, or they would go on being missed
        self.period = interval.min(self.period * 1.01).clamp(4.0, 1e3 / 60.0);
        self.busy = busy.max(0.9 * self.busy + 0.1 * busy);
        let (left, share) = (self.period - self.busy, SLICE_SHARE * interval);
        let free = if left > 0.0 { left.min(2.0 * share) } else { 2.0 * share };
        self.ms = (0.5 * left).max(share).max(free).clamp(SLICE_LEAST, SLICE_MOST);
        if interval > 2.2 * self.period && self.busy < 0.5 * interval {
            self.ms = self.ms.max((IDLE_SHARE * (interval - self.busy)).min(IDLE_MOST));
        }
    }

    /// The rings' time in this frame after `sliced` ms of the job's. `first`: they have yet to reach a camera, the light
    /// lacks its finer levels, and they take all that the frame leaves but FILL_SPARE, up to half the period.
    pub fn rings(&self, sliced: f64, first: bool) -> f64 {
        let fill = if first { (self.period - self.busy - sliced - FILL_SPARE).min(0.5 * self.period) } else { 0.0 };
        (self.ms - sliced).max(SLICE_LEAST).max(fill)
    }

    /// How many bytes of a finished batch's writes this frame uploads (natively all).
    pub fn upload(&self) -> usize {
        if cfg!(target_arch = "wasm32") { (UPLOAD_RATE * self.period) as usize & !3 } else { usize::MAX }
    }
}

/// What a job works from, gathered by the frames since the last.
pub struct Order {
    pub rings: Vec<RingUpdate>,
    /// the stacks' selection boxes (solver.rs ring_edges), and per entry the box whose probes serve only as parents
    pub edges: Edges,
    pub inner: Vec<Option<([f32; 3], [f32; 3])>>,
    pub marks: Option<Vec<u32>>,
    pub moved: Vec<MovedPose>,
    pub cam: [f32; 3],
    pub r: f32,
    /// (Lod::schedule)
    pub marked: bool,
    pub budget: u64,
    /// the stamp of the first frame its lists can run in, and how many frames of them (0: LOD off, only the rings)
    pub stamp: u32,
    pub lists: usize,
    /// list the active probes as well (probe-age overlay)
    pub track: bool,
    /// when it was gathered
    pub asked: Instant,
}

pub type Edges = ([[f32; 4]; crate::solver::MAXST], [[f32; 4]; crate::solver::MAXST]);

/// Changed cells of the index, and links, less than this apart are written as one run. A smaller gap uploads less in more copies, which
/// are cheap on the web and not in D3D12.
const CELL_GAP: usize = if cfg!(target_arch = "wasm32") { 64 } else { 1024 };
const LINK_GAP: usize = if cfg!(target_arch = "wasm32") { 4 } else { 64 };

/// What a job made: the ring updates' buffer writes, applied in the frame its first list runs, and the lists.
#[derive(Default)]
pub struct Batch {
    pub writes: Writes,
    pub edges: Edges,
    /// the camera and range the active sets are for
    pub cam: [f32; 3],
    pub r: f32,
    pub lists: Vec<LodWork>,
    /// per entry its active probes: how many, and which (`Order::track`: level-local index)
    pub n_act: Vec<u32>,
    pub active: Vec<Vec<u32>>,
    /// when the frame it was made from was
    pub asked: Option<Instant>,
    /// from the job's start to its end (ms; in slices, the time between them included)
    pub ms: f64,
    /// its parts (ms): the ring updates, the active sets, the marks, the moved objects, the lists
    pub parts: [f64; 5],
}

impl Batch {
    /// How many lists the next job makes, when this one took `frames`: one for each of them, but no more than take it as
    /// long as its other parts, so a slow job isn't made slower still by lists for the frames it lasts.
    pub fn next_lists(&self, frames: usize) -> usize {
        let [rest @ .., lists] = self.parts;
        let most = rest.iter().sum::<f64>() * self.lists.len() as f64 / lists.max(1e-6);
        frames.min(most as usize).clamp(1, MAX_LISTS)
    }
}

/// A buffer the rings' data lives in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dst {
    /// positions, then normals of all probes (g_pn)
    Pn,
    /// an entry's positions
    Pos(usize),
    /// the cell index (g_need)
    Index,
    Links,
    /// the probes' irradiance data
    Irr,
}

#[derive(Default)]
pub struct Writes {
    pub data: Vec<u8>,
    /// buffer, byte offset in it, and the bytes of `data`
    pub copies: Vec<(Dst, u64, std::ops::Range<usize>)>,
    /// entries whose window moved: origin, toroidal offset, lattice
    pub windows: Vec<(usize, Vec3, IVec3, (IVec3, IVec3))>,
    /// ring_reset.wgsl's list: (global probe | RESET_KEEP or RESET_LIT, first texel | log2(r) << 28)
    pub resets: Vec<[u32; 2]>,
}

impl Writes {
    fn put<T: bytemuck::Pod>(&mut self, dst: Dst, at: u64, v: &[T]) -> std::ops::Range<usize> {
        let a = self.data.len();
        self.data.extend_from_slice(bytemuck::cast_slice(v));
        self.copies.push((dst, at, a..self.data.len()));
        a..self.data.len()
    }
}

/// Read-back marks (need_bits.wgsl, `Lod::apply_marks`) not yet applied, joined with later ones: the later ones' stamps,
/// and the changes of both.
pub fn merge_marks(old: Option<Vec<u32>>, mut new: Vec<u32>, n_probes: u32) -> Vec<u32> {
    let changed = n_probes.div_ceil(16) as usize..mark_words(n_probes) as usize - 1;
    if let Some(old) = old {
        new[changed.clone()].iter_mut().zip(&old[changed]).for_each(|(n, o)| *n |= o);
    }
    new
}

impl MovedPose {
    /// Bounds holding both: the smallest sphere around the two, and the box along the axes of `o`.
    fn union(&self, o: &MovedPose) -> MovedPose {
        let (a, b) = (Vec3::from(self.c), Vec3::from(o.c));
        let d = (b - a).length();
        let (c, r) = if d + o.r <= self.r {
            (a, self.r)
        } else if d + self.r <= o.r {
            (b, o.r)
        } else {
            let r = 0.5 * (d + self.r + o.r);
            (a + (b - a) * ((r - self.r) / d), r)
        };
        let ax = o.ax.map(Vec3::from);
        let v = Vec3::from(self.bc) - Vec3::from(o.bc);
        // along each axis the extent of this box about its centre, then of both about o's
        let ext: [(f32, f32); 3] = std::array::from_fn(|i| {
            let h: f32 = (0..3).map(|j| ax[i].dot(Vec3::from(self.ax[j])).abs() * self.h[j]).sum();
            let at = ax[i].dot(v);
            ((at - h).min(-o.h[i]), (at + h).max(o.h[i]))
        });
        let bc = (0..3).fold(Vec3::from(o.bc), |p, i| p + ax[i] * (0.5 * (ext[i].0 + ext[i].1)));
        MovedPose { c: c.to_array(), r, bc: bc.to_array(), ax: o.ax, h: ext.map(|(l, u)| 0.5 * (u - l)) }
    }
}

/// The poses moving objects went through over several frames, each object's in turn (`mark_moved`): probes traced in
/// any of them may have met it where it was then.
#[derive(Default)]
pub struct Trails(Vec<Vec<MovedPose>>);

/// the poses of an object past which neighbouring ones are joined, two by two
const MAX_POSES: usize = 8;

/// How much larger than an object the bounds of several of its poses may be, in its radius: poses closer than that
/// count as one.
const JOIN: f32 = 0.1;

/// The most bounds a job tests per object, each of a part of its way: a slow job, whose objects went through many poses,
/// isn't made slower still by them.
const MOST_TESTED: usize = 2;

impl Trails {
    /// Adds a frame's poses (per object its bounds at the frame before, where it was on, then at this one): an object
    /// goes on from its last pose.
    pub fn add(&mut self, new: &[MovedPose]) {
        let mut at = None;
        for m in new {
            if let Some(i) = self.0.iter().position(|t| t.last() == Some(m)) {
                at = Some(i);
            } else if let Some(i) = at.take() {
                self.0[i].push(*m);
            } else {
                at = Some(self.0.len());
                self.0.push(vec![*m]);
            }
        }
        for t in self.0.iter_mut().filter(|t| t.len() > MAX_POSES) {
            let last = t.pop().unwrap();
            *t = t.chunks(2).map(|c| c.iter().skip(1).fold(c[0], |a, b| a.union(b))).chain([last]).collect();
        }
    }

    /// All poses since the last call: an object's neighbouring ones joined while their bounds stay close to its own, then
    /// to at most MOST_TESTED bounds.
    pub fn take(&mut self) -> Vec<MovedPose> {
        let mut out: Vec<MovedPose> = vec![];
        for t in std::mem::take(&mut self.0) {
            let first = out.len();
            for m in &t {
                let u = out[first..].last().map(|l| l.union(m)).filter(|u| u.r <= m.r * (1.0 + JOIN) && (0..3).all(|i| u.h[i] <= m.h[i] + JOIN * m.r));
                match u {
                    Some(u) => *out.last_mut().unwrap() = u,
                    None => out.push(*m),
                }
            }
            let n = out.len() - first;
            if n > MOST_TESTED {
                let parts: Vec<MovedPose> = out[first..].chunks(n.div_ceil(MOST_TESTED)).map(|c| c[1..].iter().fold(c[0], |a, b| a.union(b))).collect();
                out.truncate(first);
                out.extend(parts);
            }
        }
        out
    }
}

/// One entry's ring data as the GPU holds it, and where it lies there.
pub struct RingEntry {
    pub pos: Vec<[f32; 4]>,
    pub nrm: Vec<[f32; 4]>,
    pub links: Vec<ParentLink>,
    /// per cell its global probe, or -1
    pub index: Vec<i32>,
    /// first global probe, first word of the index in g_need, first texel, r, log2(r) for the resets (0: no seam codes)
    pub base: u32,
    pub index_at: u32,
    pub tex: u32,
    pub r: u32,
    pub lr: u32,
}

/// What the jobs work on: it moves into each and comes back with its batch.
pub struct State {
    pub lod: Lod,
    pub rings: Vec<RingEntry>,
    pub bases: Vec<u32>,
    pub n_total: u32,
}

impl State {
    pub async fn run(&mut self, o: Order, pace: &Pace) -> Batch {
        let t0 = Instant::now();
        let (mut parts, mut t) = ([0.0; 5], t0);
        let mut lap = |i: usize| parts[i] = std::mem::replace(&mut t, Instant::now()).elapsed().as_secs_f64() * 1e3;
        let writes = self.follow(&o.rings, pace).await;
        lap(0);
        let lod = &mut self.lod;
        for (g, &inner) in lod.grids.iter_mut().zip(&o.inner) {
            g.inner = inner;
        }
        let mut lists = Vec::with_capacity(o.lists);
        if o.lists == 0 {
            lod.reset();
        } else {
            lod.update_active(o.cam, o.r, pace).await;
            lap(1);
            if let Some(w) = &o.marks {
                lod.apply_marks(w, &self.bases, self.n_total, pace).await;
            }
            lap(2);
            lod.frame = o.stamp - 1;
            lod.mark_moved(&o.moved, pace).await;
            lap(3);
            for i in 0..o.lists {
                lod.ahead = o.lists - 1 - i;
                lists.push(lod.schedule(o.marked, &self.bases, Some(o.budget), pace).await);
            }
            lap(4);
        }
        Batch {
            writes,
            edges: o.edges,
            cam: lod.last_cam.unwrap_or(o.cam),
            r: o.r,
            lists,
            n_act: lod.grids.iter().map(|g| g.n_act as u32).collect(),
            active: if o.track { (0..lod.grids.len()).map(|i| lod.active(i).to_vec()).collect() } else { vec![] },
            asked: Some(o.asked),
            ms: t0.elapsed().as_secs_f64() * 1e3,
            parts,
        }
    }

    /// Takes the ring updates into the schedule and the entries' data, and lists the writes that bring the GPU there:
    /// runs of what changed, merged across small gaps (which rewrite what the GPU holds: fewer, larger writes).
    async fn follow(&mut self, rings: &[RingUpdate], pace: &Pace) -> Writes {
        let mut w = Writes::default();
        let n = self.rings.len();
        // per entry: changed slots, cells, links
        let mut dirty: Vec<[Vec<u32>; 3]> = vec![Default::default(); n];
        for en in rings.iter().flat_map(|u| &u.entries) {
            pace.tick().await;
            self.lod.reset_entry(en.e, en.min.to_array(), &en.slots, &en.fresh);
            self.lod.update_parents(en.e, &en.links);
            let (d, m) = (&mut dirty[en.e], &mut self.rings[en.e]);
            for &(k, p, nrm) in &en.slots {
                m.pos[k as usize] = p.extend(1.0).to_array();
                m.nrm[k as usize] = nrm.extend(0.0).to_array();
                d[0].push(k);
            }
            for &(c, k) in &en.cells {
                m.index[c as usize] = if k < 0 { -1 } else { k + m.base as i32 };
                d[1].push(c);
            }
            for &(k, l) in &en.links {
                m.links[k as usize] = l;
                d[2].push(k);
            }
            for r in runs(&en.light) {
                let v: Vec<_> = en.light[r.clone()].iter().map(|l| crate::light::words(&l.1)).collect();
                w.put(Dst::Irr, (m.base + en.light[r.start].0) as u64 * size_of::<ProbeData>() as u64, &v);
            }
            w.windows.push((en.e, en.min, en.torus, en.lattice));
            let mark = |k: u32, kept: bool| match kept {
                true => crate::solver::RESET_KEEP,
                false if en.light.binary_search_by_key(&k, |l| l.0).is_ok() => crate::solver::RESET_LIT,
                false => 0,
            };
            w.resets.extend(en.fresh.iter().map(|&(k, kept)| [m.base + k | mark(k, kept), m.tex + k * m.r * m.r | m.lr << 28]));
        }
        if rings.len() > 1 {
            // (a slot listed by two updates is reset once, in full if either says so)
            const PROBE: u32 = crate::solver::RESET_PROBE;
            w.resets.sort_unstable_by_key(|&[v, _]| (v & PROBE, v));
            w.resets.dedup_by_key(|v| v[0] & PROBE);
        }
        for (e, (d, m)) in dirty.iter_mut().zip(&self.rings).enumerate() {
            pace.tick().await;
            for l in &mut *d {
                l.sort_unstable();
                l.dedup();
            }
            for r in runs_gap(&d[0], 256) {
                let at = m.base as u64 + r.start as u64;
                let pos = w.put(Dst::Pn, at * 16, &m.pos[r.clone()]);
                w.copies.push((Dst::Pos(e), r.start as u64 * 16, pos));
                w.put(Dst::Pn, (self.n_total as u64 + at) * 16, &m.nrm[r]);
            }
            for r in runs_gap(&d[1], CELL_GAP) {
                w.put(Dst::Index, (m.index_at as u64 + r.start as u64) * 4, &m.index[r]);
            }
            for r in runs_gap(&d[2], LINK_GAP) {
                // (parent indices are the parent entry's slots: cascade.wgsl adds its base)
                w.put(Dst::Links, (m.base as u64 + r.start as u64) * std::mem::size_of::<ParentLink>() as u64, &m.links[r]);
            }
        }
        w
    }
}

/// Ranges of `v`, sorted by slot, whose slots follow one another.
fn runs(v: &[(u32, ProbeData)]) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut at = 0;
    v.chunk_by(|a, b| a.0 + 1 == b.0).map(move |c| {
        at += c.len();
        at - c.len()..at
    })
}

/// Ranges covering the sorted values in `v`, those less than `gap` apart as one.
fn runs_gap(v: &[u32], gap: usize) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = vec![];
    for &k in v {
        let k = k as usize;
        match out.last_mut() {
            Some(r) if k < r.end + gap => r.end = k + 1,
            _ => out.push(k..k + 1),
        }
    }
    out
}

#[cfg(test)]
pub mod tests {
    use super::*;

    fn pose(x: f32) -> MovedPose {
        MovedPose { c: [x, 0.0, 0.0], r: 0.5, bc: [x, 0.0, 0.0], ax: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], h: [0.4, 0.3, 0.2] }
    }

    pub fn state() -> Box<State> {
        let lod = crate::lod::tests::two_levels();
        let entry = |n: usize, cells: usize, base: u32, index_at: u32, r: u32| RingEntry {
            pos: vec![[0.0; 4]; n],
            nrm: vec![[0.0; 4]; n],
            links: vec![ParentLink::default(); n],
            index: vec![-1; cells],
            base,
            index_at,
            tex: base * 16,
            r,
            lr: r.ilog2(),
        };
        Box::new(State { lod, rings: vec![entry(10, 64, 0, 100, 4), entry(5, 8, 10, 164, 8)], bases: vec![0, 10], n_total: 15 })
    }

    pub fn order(stamp: u32, lists: usize) -> Order {
        let p = Vec3::new(0.15, 0.15, 0.05);
        let link = ParentLink { idx: [2, -1, -1, -1, -1, -1, -1, -1], ..Default::default() };
        let en = crate::rings::EntryUpdate {
            e: 0,
            min: Vec3::ZERO,
            torus: IVec3::X,
            lattice: (IVec3::ZERO, IVec3::ONE),
            slots: vec![(3, p, Vec3::Y), (5, p, Vec3::Z)],
            cells: vec![(9, 3), (40, -1)],
            links: vec![(3, link)],
            fresh: vec![(3, false), (5, true)],
            light: vec![(3, [[1.0; 4]; 5])],
        };
        Order {
            rings: vec![RingUpdate { cam: Vec3::ZERO, entries: vec![en] }],
            edges: Default::default(),
            inner: vec![None, None],
            marks: Some(vec![0x5555_5555, 0, 5, 2, 1]),
            moved: vec![pose(0.0), pose(0.1)],
            cam: [0.0; 3],
            r: 10.0,
            marked: true,
            budget: 200,
            stamp,
            lists,
            track: true,
            asked: Instant::now(),
        }
    }

    /// A job stopped at every checkpoint makes the same batches as one run through, and a batch's writes are the ring
    /// update's: the light that slots start with, the changed slots, cells and links where they lie on the GPU, and the resets.
    #[test]
    fn slices_do_not_change_a_batch() {
        let work = |stamp| move |pace: Pace, mut s: Box<State>| async move {
            let b = s.run(order(stamp, 3), &pace).await;
            (s, b)
        };
        let mut cut = crate::job::Job::sliced();
        let (mut a, mut b) = (Some(state()), Some(state()));
        for stamp in [1, 4, 9] {
            let (s, x) = bevy::tasks::block_on(work(stamp)(Pace::free(), a.take().unwrap()));
            a = Some(s);
            let t = b.take().unwrap();
            cut.start(|p| work(stamp)(p, t));
            let mut polls = 1;
            let (s, y) = loop {
                match cut.poll(0.0) {
                    Some(r) => break r,
                    None => polls += 1,
                }
            };
            b = Some(s);
            assert!(polls > 10, "{polls} slices");
            assert_eq!(x.lists, y.lists);
            assert_eq!((&x.writes.data, &x.writes.copies, &x.writes.resets), (&y.writes.data, &y.writes.copies, &y.writes.resets));
            assert_eq!(x.lists.iter().map(|l| l.stamp).collect::<Vec<_>>(), [stamp, stamp + 1, stamp + 2]);
            // the new cells run in the batch's first list
            assert!([3, 5].iter().all(|&k| x.lists[0].list[..x.lists[0].seg[0].1 as usize].iter().any(|e| e >> 2 == k && e & 1 != 0)));
            let w = &x.writes;
            assert_eq!(w.resets, [[3 | crate::solver::RESET_LIT, 3 * 16 | 2 << 28], [5 | crate::solver::RESET_KEEP, 5 * 16 | 2 << 28]]);
            let at: Vec<(Dst, u64, usize)> = w.copies.iter().map(|(d, o, r)| (*d, *o, r.len())).collect();
            assert_eq!(at, [(Dst::Irr, 3 * 80, 80), (Dst::Pn, 48, 48), (Dst::Pos(0), 48, 48), (Dst::Pn, 18 * 16, 48), (Dst::Index, 109 * 4, 32 * 4), (Dst::Links, 3 * 64, 64)]);
        }
    }

    #[test]
    fn lists_take_at_most_half_a_job() {
        let b = |n: usize, rest: f64, lists: f64| Batch { lists: (0..n).map(|_| LodWork::default()).collect(), parts: [0.0, 0.5 * rest, 0.0, 0.5 * rest, lists], ..Default::default() };
        // 2 ms a list
        assert_eq!(b(4, 9.0, 8.0).next_lists(20), 4);
        assert_eq!(b(4, 9.0, 8.0).next_lists(3), 3);
        assert_eq!(b(1, 0.0, 2.0).next_lists(5), 1);
        assert_eq!(b(1, 100.0, 2.0).next_lists(50), MAX_LISTS);
        // (a batch made with LOD off has none)
        assert_eq!(b(0, 1.0, 0.0).next_lists(1), 1);
    }

    /// The slices take part of the time a frame has left, and of one with little left a share.
    #[test]
    fn slices_fill_spare_time() {
        let settle = |interval: f64, busy: f64| {
            let mut s = Slice::default();
            (0..500).for_each(|_| s.follow(interval, busy));
            s.ms
        };
        assert_eq!(settle(16.7, 4.0), SLICE_MOST);
        assert!((settle(10.0, 5.0) - 2.5).abs() < 0.01);
        assert!((settle(16.0, 12.0) - 3.2).abs() < 0.01);
        assert!((settle(16.0, 14.0) - 2.0).abs() < 0.01);
        assert_eq!(settle(8.3, 8.0), SLICE_LEAST);
        // a frame longer than its refresh
        assert!((settle(18.0, 17.0) - 3.6).abs() < 0.01);
        assert!((settle(33.3, 15.0) - 3.33).abs() < 0.01);
        assert_eq!(settle(200.0, 200.0), SLICE_MOST);
        // one that waits for the GPU, and one that only seems to
        assert!((settle(55.0, 15.0) - 10.0).abs() < 0.01);
        assert_eq!(settle(150.0, 15.0), IDLE_MOST);
        assert_eq!(settle(55.0, 30.0), SLICE_MOST);
    }

    /// Until the rings first reach a camera they take what a frame leaves, and never more.
    #[test]
    fn the_first_rings_fill_the_frame() {
        let s = |busy: f64| {
            let mut s = Slice::default();
            (0..500).for_each(|_| s.follow(16.0, busy));
            s
        };
        assert!((s(4.0).rings(3.0, true) - 6.0).abs() < 0.01);
        assert!((s(0.0).rings(0.0, true) - 8.0).abs() < 0.01);
        assert_eq!(s(15.0).rings(2.0, true), SLICE_LEAST);
        assert_eq!(s(4.0).rings(3.0, false), SLICE_LEAST);
        assert_eq!(s(4.0).rings(0.5, false), SLICE_MOST - 0.5);
    }

    /// However many frames an object moved for, its poses stay few and cover everywhere it was.
    #[test]
    fn a_trail_covers_every_pose() {
        let mut t = Trails::default();
        for i in 0..100 {
            t.add(&[pose(i as f32), pose(i as f32 + 1.0), pose(-(i as f32) - 10.0), pose(-(i as f32) - 11.0)]);
        }
        let all = t.take();
        assert!(all.len() <= 2 * MOST_TESTED, "{}", all.len());
        for x in (0..=100).map(|x| x as f32).chain((10..=110).map(|x| -(x as f32))) {
            assert!(all.iter().any(|p| (p.c[0] - x).abs() + 0.5 <= p.r + 1e-3 && (p.bc[0] - x).abs() + 0.4 <= p.h[0] + 1e-3), "pose at {x}");
        }
        assert!(t.take().is_empty());
    }

    /// Poses close together count as one, whose bounds hold them all; poses far apart stay apart.
    #[test]
    fn close_poses_join() {
        let turned = |x: f32, a: f32| {
            let (s, c) = a.sin_cos();
            MovedPose { ax: [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], ..pose(x) }
        };
        let all: Vec<MovedPose> = (0..6).map(|i| turned(0.01 * i as f32, 0.02 * i as f32)).collect();
        let mut t = Trails::default();
        all.windows(2).for_each(|w| t.add(w));
        let got = t.take();
        assert_eq!(got.len(), 1);
        let u = &got[0];
        for m in &all {
            assert!((Vec3::from(u.c) - Vec3::from(m.c)).length() + m.r <= u.r + 1e-5);
            for k in 0..8 {
                let corner = (0..3).fold(Vec3::from(m.bc), |p, i| p + Vec3::from(m.ax[i]) * m.h[i] * if k >> i & 1 == 0 { 1.0 } else { -1.0 });
                let d = corner - Vec3::from(u.bc);
                assert!((0..3).all(|i| d.dot(Vec3::from(u.ax[i])).abs() <= u.h[i] + 1e-5));
            }
        }
        t.add(&[pose(0.0), pose(2.0)]);
        assert_eq!(t.take(), [pose(0.0), pose(2.0)]);
    }

    /// Marks a job has not taken keep their changes; the stamps are the later ones'.
    #[test]
    fn marks_join() {
        // 40 probes: 3 words of stamps, 2 of changes, the newest stamp, one more
        assert_eq!(mark_words(40), 6);
        let j = merge_marks(Some(vec![1, 2, 3, 0b01, 0b10, 7, 9]), vec![4, 0, 6, 0b10, 0, 8, 5], 40);
        assert_eq!(j, [4, 0, 6, 0b11, 0b10, 8, 5]);
    }

    #[test]
    fn runs_merge_across_small_gaps() {
        assert_eq!(runs_gap(&[1, 2, 5, 20], 4), [1..6, 20..21]);
    }
}
