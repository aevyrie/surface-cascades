//! Camera-relative cascade LOD, CPU side.
//! Level i is updated only for probes within R·2^i + 3·s_i of the camera, plus every linker parent of an active
//! level-(i-1) probe (merging always reads fresh parents). Probes are bucketed into 8³-cell chunks per level so an
//! active set costs ~ the active probes, and it is recomputed only when the camera moved > s0/4.
//! Scheduling: level i updates every P = min(32, round(rate^i)) ticks of its clock in P round-robin groups; far non-parent
//! probes (outer half of the range) are slowed by `lodRR` = K more; newly active ("fresh") probes always update.
//! Contribution (`lodVis` = V): shaders stamp every probe they read for a visible pixel ("direct"), and every probe
//! read at the hits of a direct probe ("bounce": one bounce deep, so the marks don't spread through all connected
//! space). The stamps come back a few frames later and spread to each probe's linker parents, per class. Probes with
//! neither stamp in the last HOLD frames update V times slower, bounce-only probes V/4 times slower; a probe that
//! becomes needed again updates next, ahead of the periodic sets. Only direct probes mark their hits.
//! Change (on the GPU, cascade.wgsl): probes are scheduled in slices (units_per_probe). A slice whose update moved its
//! luminance by more than CHANGE_REL of its share of the probe, in that update or since it last counted as changed, or
//! that read probes which changed since its previous update (merge parents, or at its hits), queues itself for the
//! next frame of its LATENCY round-robin slot, in a list the solver dispatches with the slice's level that frame (the
//! wake lists, `wake_args.wgsl`); the CPU schedule below sets the level periods, the visibility slowdowns and how many
//! slices each wake list may run. So a change is taken up from the frame it happens, with no readback in between, and
//! is not slowed for visibility: light still building through a bounce chain reaches what is visible through probes no
//! pixel reads. One rule covers lights, movers, time and bounce feedback: each shows up as a change in the probes it
//! reaches, and wakes their readers, until a refresh moves a slice by less than the threshold and the chain stops; a
//! still scene queues nothing.
//! A slice updates at its deadline only: its trace is deterministic (no rotating samples), so refreshing a slice
//! whose inputs did not change repeats its last result.
//! Moving objects (`mark_moved`): the texels whose ray over its interval can meet an object that moved since the last
//! frame update whatever their slice's deadline, in runs of SUB_TEXELS (sub-units, a list of their own): at levels 0-2
//! in the frame it moved, at coarser levels (rays far from their probe, where the object fills little of what they
//! gather) on a cadence of at most MOVED_LAG frames, each sub-unit on its phase, a move held until its sub-unit runs. A
//! run that changed queues its slice in the wake list like a changed slice, so those texels trace again within LATENCY
//! with the irradiance the move fed (the moving object's light in their second bounce), and its change reaches the
//! probes that merge them through the rule above.
//! Budget: the periods above count ticks of the entry's own round-robin clock, not frames. Each frame the entries' due
//! slices compete for a budget of texels (`schedule`); an entry whose due slices are admitted ticks, the others wait,
//! so under load an entry's periods stretch as a whole and the same slice of every probe still updates on the same
//! tick. Fresh probes (new cells, newly active) and the texels a moving object reaches (on their phase) always run:
//! fresh probes' seam codes and history are invalid until they trace, and their readers merge them. A budgeted ring follow
//! (solver follow_rings) gives the probes it snaps their texels first and the rest goes to the schedule, so new cells
//! stay within it (one cell a frame at least). Probes that became
//! needed again come next (held until admitted, finer levels first), then the slices queued in the wake lists (an
//! entry's demand is as many slices as its slot held when last read back, `wake_dem`; over the budget the entries share
//! what is left in proportion to their demand), then the entries' periodic sets, stalest first (finer levels first among equals); an entry left out for
//! STARVE frames is admitted over the budget. Budget left over after the periodic sets extends the wake grants, so when
//! everything fits nothing queued is cut. A wake list runs its first `LodWork::wake` slices; the rest wait for their
//! next change or their periodic deadline.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// a probe counts as needed if stamped within HOLD frames of the newest stamp the CPU had read back when the marks were
/// taken (covers the 2×2 pixel rotation; readback latency lengthens it by a few frames)
const HOLD: u32 = 16;
/// latency target: a slice whose inputs changed updates within this many frames (cascade.wgsl LATENCY; the solver
/// keeps LATENCY + 1 wake lists)
pub const LATENCY: u32 = 4;
/// most texels per slice: one compute workgroup (cascade.wgsl) holds whole slices
const SLICE: u32 = 64;
/// Texels per sub-unit: what a moving object updates (mark_moved), a run of consecutive texels within a slice.
pub const SUB_TEXELS: u32 = 8;
/// Frames a sub-unit a moving object reached may wait for its phase: a quarter of level i's period at the LOD rate, at
/// most this (60 Hz: 67 ms); at rate 2 levels 0-2 run in the frame of the move, level 3 every 2 frames, coarser ones
/// every MOVED_LAG.
const MOVED_LAG: u32 = 4;
/// frames an entry's periodic set may wait for the budget before it is admitted regardless
const STARVE: u32 = 32;
/// Slices per probe of an r × r map (level i: r = 4·2^i): at most SLICE texels each, and at least r/4 = 2^i, the level's
/// period at rate 2. Slot u + frame then puts slice s of every probe of a level on the same frame, so each frame
/// refreshes the same share of every probe: neighbouring probes never differ in age, which under changing light would
/// show as a probe-scale pattern that moves from frame to frame.
pub fn units_per_probe(r: u32) -> u32 {
    (r * r / SLICE).max(r / 4).max(1)
}
pub fn unit_texels(r: u32) -> u32 {
    r * r / units_per_probe(r)
}

pub struct LodGrid {
    s: f32,
    /// grid origin, and the box whose probes only serve as linker parents (stacks above the first)
    min: [f32; 3],
    inner: Option<([f32; 3], [f32; 3])>,
    cs: f32,
    cd: [usize; 3],
    pos: Vec<[f32; 3]>,
    order: Vec<u32>,
    cstart: Vec<u32>,
    /// 8 parent indices per probe (level i+1), from the linker
    par: Option<Vec<i32>>,
    act: Vec<u32>,
    /// per active entry: bit0 fresh, bit1 far
    flags: Vec<u8>,
    pub n_act: usize,
    act_stamp: Vec<i32>,
    par_stamp: Vec<i32>,
    last_act: Vec<i32>,
    /// whether a direct (bit 0) or bounce (bit 1) stamp of the probe, or of one it is a linker parent of, is within HOLD
    /// frames of the newest (apply_marks); and whether the probe counted as needed last frame
    seen: Vec<u8>,
    was_need: Vec<bool>,
    /// slices per probe; per slice the LOD frame of its last update
    upl: u32,
    upd: Vec<u32>,
    /// the LOD frame + 1 a moving object last came within reach (mark_moved): per probe of its near field, per sub-unit
    /// (SUB_TEXELS texels; sub_pp per probe) of its rays
    near_forced: Vec<u32>,
    sub_forced: Vec<u32>,
    /// per sub-unit the LOD frame + 1 it last ran (listed alone or in its slice), kept while its probe is `owed`: a move
    /// after it is still owed
    sub_done: Vec<u32>,
    /// per probe whether a moving object reached one of its sub-units that may not have run since
    owed: Vec<bool>,
    sub_pp: u32,
    /// texels per slice (set_shells), and per probe whether it became needed again and waits for the budget
    ut: u32,
    pend: Vec<bool>,
    /// the level's rays (set_shells), for mark_moved
    shell: Option<Shell>,
    /// probes scheduled as needed / not needed on the last frame (stats)
    pub n_need: usize,
    pub n_direct: usize,
}

/// chunk edge in cells
const CHUNK: usize = 8;

/// How far past a moving object's bounding sphere a trace can still read it: the hit tolerance (hit.wgsl trace) and
/// the field's reach past the triangles, with margin.
const MOVED_TOL: f32 = 0.01;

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

/// A level's rays as cascade.wgsl traces them (thin rays, CASC_CONE 0): per texel (row-major, slice u holding texels
/// [u span, (u + 1) span)) its direction; per slice and per sub-unit the cone holding their directions.
struct Shell {
    start: f32,
    end: f32,
    dirs: Vec<[f32; 3]>,
    cones: Vec<Cone>,
    sub_cones: Vec<Cone>,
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

/// Probes bucketed by chunk (counting sort): (probe order, per chunk its start in the order).
fn chunk_order(pos: impl Iterator<Item = [f32; 3]>, n: usize, bmin: [f32; 3], cs: f32, cd: [usize; 3]) -> (Vec<u32>, Vec<u32>) {
    let n_c = cd[0] * cd[1] * cd[2];
    let mut cid = vec![0usize; n];
    let mut cstart = vec![0u32; n_c + 1];
    for (k, p) in pos.enumerate() {
        let c: [usize; 3] = std::array::from_fn(|a| (((p[a] - bmin[a]) / cs).floor().max(0.0) as usize).min(cd[a] - 1));
        cid[k] = c[0] + cd[0] * (c[1] + cd[1] * c[2]);
        cstart[cid[k] + 1] += 1;
    }
    for c in 0..n_c {
        cstart[c + 1] += cstart[c];
    }
    let mut fill = cstart[..n_c].to_vec();
    let mut order = vec![0u32; n];
    for k in 0..n {
        order[fill[cid[k]] as usize] = k as u32;
        fill[cid[k]] += 1;
    }
    (order, cstart)
}

pub struct Lod {
    pub grids: Vec<LodGrid>,
    /// levels per stack (level entry e = stack · nls + level); per entry its parent entry (rings::parent_entry) and
    /// its child entries
    nls: usize,
    parent: Vec<Option<usize>>,
    children: Vec<Vec<usize>>,
    s0: f32,
    epoch: i32,
    frame: u32,
    pub last_cam: Option<[f32; 3]>,
    last_r: f32,
    /// newest stamp in the latest readback (0 = none yet: everything counts as needed)
    ref_stamp: u32,
    /// the marks `seen` was built from (empty: build it from the next)
    marks: Vec<u32>,
    /// per entry: its round-robin clock (ticks when its periodic set is admitted) and the LOD frame of its last tick
    clock: Vec<u32>,
    last_tick: Vec<u32>,
    /// per entry: the slices queued in its wake list in the slot last read back (one frame's demand)
    wake_dem: Vec<u32>,
}

/// A moving object at one pose (ClipFields::moved): its bounding sphere (centre, radius) and its box (centre, unit
/// axes, half extents), both holding it.
#[derive(Clone, Copy, Debug)]
pub struct MovedPose {
    pub c: [f32; 3],
    pub r: f32,
    pub bc: [f32; 3],
    pub ax: [[f32; 3]; 3],
    pub h: [f32; 3],
}

/// Per-frame work: per level a segment (offset, count) of (slice << 2 | needed << 1 | fresh) entries in `list` (slice
/// = probe · slices per probe + slice; level 0 has one per probe), then per level a segment of sub-unit entries
/// (sub-unit << 2 | needed << 1 | fresh; sub-unit = probe · sub-units per probe + sub-unit, of SUB_TEXELS texels),
/// then the level-0 irradiance entries (global index << 1), then near-field entries for levels >= 1 (global index << 1).
/// `texels`: the cascade texels listed, and the wake lists' expected (their demand within the grants). `wake`: per
/// entry the most slices its wake list runs this frame.
pub struct LodWork {
    pub texels: u64,
    pub wake: Vec<u32>,
    /// the value shaders stamp into the contribution marks this frame
    pub stamp: u32,
    pub seg: Vec<(u32, u32)>,
    pub sub: Vec<(u32, u32)>,
    pub irr: (u32, u32),
    pub near: (u32, u32),
    pub list: Vec<u32>,
}

impl Lod {
    /// `levels`: per level (spacing, probe positions, grid dims); `parents[i]` = 8 parent indices per level-i probe.
    pub fn new(levels: &[(f32, &[[f32; 4]], [usize; 3], u32)], parents: &[Option<Vec<i32>>], mins: &[[f32; 3]], inner: &[Option<([f32; 3], [f32; 3])>], nls: usize) -> Self {
        let grids: Vec<LodGrid> = levels
            .iter()
            .enumerate()
            .map(|(i, &(s, pos, dims, upl))| {
                let bmin = mins[i];
                let cs = s * CHUNK as f32;
                let cd = dims.map(|d| d.div_ceil(CHUNK).max(1));
                let n = pos.len();
                let (order, cstart) = chunk_order(pos.iter().map(|p| [p[0], p[1], p[2]]), n, bmin, cs, cd);
                LodGrid {
                    s,
                    min: bmin,
                    inner: inner[i],
                    cs,
                    cd,
                    pos: pos.iter().map(|p| [p[0], p[1], p[2]]).collect(),
                    order,
                    cstart,
                    par: parents.get(i).cloned().flatten(),
                    act: vec![0; n],
                    flags: vec![0; n],
                    n_act: 0,
                    act_stamp: vec![-9; n],
                    par_stamp: vec![-9; n],
                    last_act: vec![-9; n],
                    seen: vec![0; n],
                    was_need: vec![true; n],
                    upl,
                    upd: vec![0; n * upl as usize],
                    near_forced: vec![0; n],
                    sub_forced: vec![],
                    sub_done: vec![],
                    owed: vec![false; n],
                    ut: SLICE,
                    pend: vec![false; n],
                    sub_pp: 0,
                    shell: None,
                    n_need: 0,
                    n_direct: 0,
                }
            })
            .collect();
        let s0 = levels.first().map_or(1.0, |l| l.0);
        let n = grids.len();
        let parent: Vec<Option<usize>> = (0..n).map(|e| crate::rings::parent_entry(e, nls, n)).collect();
        let mut children = vec![vec![]; n];
        for (e, p) in parent.iter().enumerate() {
            if let Some(p) = p {
                children[*p].push(e);
            }
        }
        Self { grids, nls, parent, children, s0, epoch: 0, frame: 0, last_cam: None, last_r: 0.0, ref_stamp: 0, marks: vec![], clock: vec![0; n], last_tick: vec![0; n], wake_dem: vec![0; n] }
    }

    /// Probe rings: the parent links of entry e's slots in `ks` changed (`links`: all of its links).
    pub fn update_parents(&mut self, e: usize, ks: &[u32], links: &[crate::linker::ParentLink]) {
        match &mut self.grids[e].par {
            Some(par) if par.len() == 8 * links.len() => {
                for &k in ks {
                    let k = k as usize;
                    par[8 * k..8 * k + 8].copy_from_slice(&links[k].idx);
                }
            }
            par => *par = Some(links.iter().flat_map(|l| l.idx).collect()),
        }
        self.last_cam = None;
        self.marks.clear();
    }

    /// Probe rings: entry e's window moved (rings.rs). New positions and grid origin; the slots in
    /// `fresh` hold new probes, which start over (no stamps, never updated: they update as newly active).
    pub fn reset_entry(&mut self, e: usize, pos: &[bevy::math::Vec3], min: [f32; 3], fresh: &[u32]) {
        let g = &mut self.grids[e];
        g.min = min;
        g.pos = pos.iter().map(|p| p.to_array()).collect();
        let (order, cstart) = chunk_order(g.pos.iter().copied(), g.pos.len(), min, g.cs, g.cd);
        g.order = order;
        g.cstart = cstart;
        let upl = g.upl as usize;
        for &k in fresh {
            let k = k as usize;
            g.act_stamp[k] = -9;
            g.par_stamp[k] = -9;
            g.last_act[k] = -9;
            g.seen[k] = 0;
            g.was_need[k] = true;
            g.upd[k * upl..(k + 1) * upl].fill(0);
            g.near_forced[k] = 0;
            let spp = g.sub_pp as usize;
            g.sub_forced[k * spp..(k + 1) * spp].fill(0);
            g.sub_done[k * spp..(k + 1) * spp].fill(0);
            g.owed[k] = false;
            g.pend[k] = false;
        }
        self.last_cam = None;
        self.marks.clear();
    }

    /// Per entry its interval [start, end) and octahedral resolution r (solver.rs CascadeInfo), for `mark_moved`.
    pub fn set_shells(&mut self, sh: &[(f32, f32, u32)]) {
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let dir = |x: u32, y: u32, n: u32| oct_dec([(x as f32 + 0.5) / n as f32 * 2.0 - 1.0, (y as f32 + 0.5) / n as f32 * 2.0 - 1.0]);
        for (e, &(start, end, r)) in sh.iter().enumerate() {
            let dirs: Vec<[f32; 3]> = (0..r * r).map(|j| dir(j % r, j / r, r)).collect();
            let g = &mut self.grids[e];
            let span = (r * r / g.upl) as usize;
            assert!(span % SUB_TEXELS as usize == 0, "r = {r}: a slice holds whole sub-units");
            // the cone holding a run of directions: their mean's axis, the largest angle from it
            let cone = |sl: &[[f32; 3]]| {
                let m = sl.iter().fold([0.0; 3], |a, w| [a[0] + w[0], a[1] + w[1], a[2] + w[2]]);
                let l = dot(m, m).sqrt();
                if l < 1e-3 * sl.len() as f32 {
                    return Cone::new([0.0, 0.0, 1.0], std::f32::consts::PI);
                }
                let ax = [m[0] / l, m[1] / l, m[2] / l];
                Cone::new(ax, sl.iter().map(|w| dot(ax, *w).clamp(-1.0, 1.0).acos()).fold(0.0, f32::max) + 1e-4)
            };
            let cones = dirs.chunks(span).map(cone).collect();
            let sub_cones = dirs.chunks(SUB_TEXELS as usize).map(cone).collect();
            g.sub_pp = r * r / SUB_TEXELS;
            g.ut = r * r / g.upl;
            g.sub_forced = vec![0; g.pos.len() * g.sub_pp as usize];
            g.sub_done = vec![0; g.pos.len() * g.sub_pp as usize];
            g.shell = Some(Shell { start, end, dirs, cones, sub_cones });
        }
    }

    /// Moving objects this frame: per object its bounds at the last frame's pose and at this frame's (MovedPose). Every
    /// sub-unit of every active probe with a texel whose ray over its interval [start, end) can meet one (within
    /// MOVED_TOL: its sphere and its box) updates this frame (`schedule`), and so does the near field (inside its
    /// interval's start) of a probe it reaches. The seams a texel traces at its interval's
    /// ends (to its parents' starts, for its children) are a probe spacing long: a moving object there reaches the
    /// texel through the change rule, as a parent's change does. Call after `update_active`, before `schedule`.
    pub fn mark_moved(&mut self, poses: &[MovedPose]) {
        if poses.is_empty() {
            return;
        }
        let stamp = self.frame + 1;
        let epoch = self.epoch;
        let pi = std::f32::consts::PI;
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let axpy = |a: [f32; 3], w: [f32; 3], t: f32| [a[0] - w[0] * t, a[1] - w[1] * t, a[2] - w[2] * t];
        for g in &mut self.grids {
            let Some(sh) = &g.shell else { continue };
            let upl = g.upl as usize;
            let spp = g.sub_pp as usize;
            let sps = spp / upl;
            let nt = SUB_TEXELS as usize;
            // chunks within reach of any sphere from the rays' ends (probes lie within their cells), each scanned once
            let reach = sh.end + MOVED_TOL + g.s;
            let lo: Vec<i64> = (0..3)
                .map(|a| poses.iter().map(|m| ((m.c[a] - m.r - reach - g.min[a]) / g.cs).floor()).fold(f32::INFINITY, f32::min).max(0.0) as i64)
                .collect();
            let hi: Vec<i64> = (0..3)
                .map(|a| (poses.iter().map(|m| ((m.c[a] + m.r + reach - g.min[a]) / g.cs).floor()).fold(f32::NEG_INFINITY, f32::max) as i64).min(g.cd[a] as i64 - 1))
                .collect();
            for cz in lo[2]..=hi[2] {
                for cy in lo[1]..=hi[1] {
                    for cx in lo[0]..=hi[0] {
                        let ch = cx as usize + g.cd[0] * (cy as usize + g.cd[1] * cz as usize);
                        for t in g.cstart[ch]..g.cstart[ch + 1] {
                            let k = g.order[t as usize] as usize;
                            if g.act_stamp[k] != epoch {
                                continue;
                            }
                            let b0 = k * spp;
                            for m in poses {
                                let rr = m.r + MOVED_TOL;
                                // the sphere's centre from the probe
                                let v = sub(m.c, g.pos[k]);
                                let d = dot(v, v).sqrt();
                                if d - rr >= sh.end {
                                    continue;
                                }
                                // the probe in the box's frame, and the box grown by the tolerance
                                let o: [f32; 3] = std::array::from_fn(|a| dot(sub(g.pos[k], m.bc), m.ax[a]));
                                let he: [f32; 3] = std::array::from_fn(|a| m.h[a] + MOVED_TOL);
                                let out: [f32; 3] = std::array::from_fn(|a| (o[a].abs() - he[a]).max(0.0));
                                let box_d = dot(out, out).sqrt();
                                if box_d >= sh.end {
                                    continue;
                                }
                                if (d - rr).max(box_d) < sh.start {
                                    // within the probe's near field (cascade -1 of a coarse probe, near_field.wgsl)
                                    g.near_forced[k] = stamp;
                                    if d + rr < sh.start {
                                        continue;
                                    }
                                }
                                // the angle about the centre's direction within which a ray can pass within rr of it
                                let lim = if d > rr { (rr / d).asin() } else { pi };
                                let (sl, cl) = lim.sin_cos();
                                let un = if d > 0.0 { [v[0] / d, v[1] / d, v[2] / d] } else { [0.0, 0.0, 1.0] };
                                // the ray over [start, end] meets the sphere and the box (slabs)
                                let test = |j: usize| {
                                    let w = sh.dirs[j];
                                    let r1 = axpy(v, w, dot(v, w).clamp(sh.start, sh.end));
                                    if dot(r1, r1) >= rr * rr {
                                        return false;
                                    }
                                    let (mut t0, mut t1) = (sh.start, sh.end);
                                    for a in 0..3 {
                                        let wa = dot(w, m.ax[a]);
                                        if wa.abs() < 1e-8 {
                                            if o[a].abs() > he[a] {
                                                return false;
                                            }
                                            continue;
                                        }
                                        let (ta, tb) = ((-he[a] - o[a]) / wa, (he[a] - o[a]) / wa);
                                        t0 = t0.max(ta.min(tb));
                                        t1 = t1.min(ta.max(tb));
                                    }
                                    t0 <= t1
                                };
                                for su in 0..upl {
                                    if !sh.cones[su].near(un, lim, sl, cl) {
                                        continue;
                                    }
                                    for b in su * sps..(su + 1) * sps {
                                        if g.sub_forced[b0 + b] != stamp && sh.sub_cones[b].near(un, lim, sl, cl) && (b * nt..(b + 1) * nt).any(test) {
                                            g.sub_forced[b0 + b] = stamp;
                                            g.owed[k] = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Probe rings: the box of entry e whose probes serve only as linker parents.
    pub fn set_inner(&mut self, e: usize, inner: Option<([f32; 3], [f32; 3])>) {
        // it moves with the camera, so the next active-set update (camera moved) applies it
        self.grids[e].inner = inner;
    }

    /// Recompute the active sets if the camera moved more than s0/4 (or R changed).
    pub fn update_active(&mut self, cam: [f32; 3], r: f32) {
        let moved = self.last_cam.is_none_or(|c| {
            ((cam[0] - c[0]).powi(2) + (cam[1] - c[1]).powi(2) + (cam[2] - c[2]).powi(2)).sqrt() > 0.25 * self.grids[0].s
        });
        if !moved && r == self.last_r {
            return;
        }
        self.last_cam = Some(cam);
        self.last_r = r;
        self.epoch += 1;
        let e = self.epoch;
        for i in 0..self.grids.len() {
            let (lo_g, hi_g) = self.grids.split_at_mut(i);
            let g = &mut hi_g[0];
            // level i's range: R·2^L for its spacing level L (s = s0·2^L)
            let ri = r * g.s / self.s0;
            let ra = ri + 3.0 * g.s;
            let (ra2, far2) = (ra * ra, (0.5 * ri) * (0.5 * ri));
            let mut n = 0usize;
            // every parent of an active child probe (children have lower entry numbers)
            for &ci in &self.children[i] {
                let f = &lo_g[ci];
                if let Some(par) = &f.par {
                    for t in 0..f.n_act {
                        let kb = f.act[t] as usize * 8;
                        for j in 0..8 {
                            let pk = par[kb + j];
                            if pk < 0 {
                                continue;
                            }
                            let pk = pk as usize;
                            g.par_stamp[pk] = e;
                            if g.act_stamp[pk] != e {
                                g.act_stamp[pk] = e;
                                g.act[n] = pk as u32;
                                n += 1;
                            }
                        }
                    }
                }
            }
            let lo: Vec<usize> =
                (0..3).map(|a| ((cam[a] - ra - g.s - g.min[a]) / g.cs).floor().max(0.0) as usize).collect();
            let hi: Vec<i64> = (0..3)
                .map(|a| (((cam[a] + ra + g.s - g.min[a]) / g.cs).floor() as i64).min(g.cd[a] as i64 - 1))
                .collect();
            for cz in lo[2] as i64..=hi[2] {
                for cy in lo[1] as i64..=hi[1] {
                    for cx in lo[0] as i64..=hi[0] {
                        let c = cx as usize + g.cd[0] * (cy as usize + g.cd[1] * cz as usize);
                        for t in g.cstart[c]..g.cstart[c + 1] {
                            let k = g.order[t as usize] as usize;
                            if g.act_stamp[k] == e {
                                continue;
                            }
                            let p = g.pos[k];
                            let d2 = (p[0] - cam[0]).powi(2) + (p[1] - cam[1]).powi(2) + (p[2] - cam[2]).powi(2);
                            let parent_only = g.inner.is_some_and(|(lo, hi)| (0..3).all(|a| p[a] > lo[a] && p[a] < hi[a]));
                            if d2 <= ra2 && !parent_only {
                                g.act_stamp[k] = e;
                                g.act[n] = k as u32;
                                n += 1;
                            }
                        }
                    }
                }
            }
            for t in 0..n {
                let k = g.act[t] as usize;
                let p = g.pos[k];
                let d2 = (p[0] - cam[0]).powi(2) + (p[1] - cam[1]).powi(2) + (p[2] - cam[2]).powi(2);
                let far = g.par_stamp[k] != e && d2 > far2;
                g.flags[t] = (g.last_act[k] != e - 1) as u8 | if far { 2 } else { 0 };
                g.last_act[k] = e;
            }
            g.n_act = n;
        }
    }

    /// The stamps older than this no longer count as needing their probe (the horizon need_bits.wgsl compares with).
    pub fn horizon(&self) -> u32 {
        self.ref_stamp.saturating_sub(HOLD)
    }

    /// Take the read-back marks (need_bits.wgsl: 2 bits per probe by global probe index, then the newest stamp), spread
    /// to linker parents. After them: per level entry the slices its wake list's slot queued (wake_dem).
    pub fn apply_marks(&mut self, words: &[u32], bases: &[u32], n_probes: u32) {
        let (bits, rest) = words.split_at(mark_words(n_probes) as usize - 1);
        self.ref_stamp = self.ref_stamp.max(rest[0]);
        for (d, &c) in self.wake_dem.iter_mut().zip(&rest[1..]) {
            *d = c;
        }
        if self.marks == bits {
            return;
        }
        self.marks.clear();
        self.marks.extend_from_slice(bits);
        for (g, &b) in self.grids.iter_mut().zip(bases) {
            for (i, s) in (b as usize..).zip(&mut g.seen) {
                *s = (bits[i / 16] >> (2 * (i % 16))) as u8 & 3;
            }
        }
        for i in 0..self.grids.len().saturating_sub(1) {
            let Some(pi) = self.parent[i] else { continue };
            let (lo, hi) = self.grids.split_at_mut(pi);
            let (c, p) = (&lo[i], &mut hi[0]);
            let Some(par) = &c.par else { continue };
            for (k, &s) in c.seen.iter().enumerate() {
                if s == 0 {
                    continue;
                }
                for &pk in &par[k * 8..k * 8 + 8] {
                    if pk >= 0 {
                        p.seen[pk as usize] |= s;
                    }
                }
            }
        }
    }

    /// This frame's work list. `bases[i]` = global index of level i's first probe; `near_base` = bases[1].
    /// `vis` = slow-down of probes that reach no visible pixel (0 = off). `budget`: the most cascade texels to list
    /// beyond fresh probes and moved texels, the wake lists' included (None: every due slice, wake lists uncut).
    pub fn schedule(&mut self, rr: u32, rate: f32, vis: u32, bases: &[u32], budget: Option<u64>) -> LodWork {
        let frame = self.frame;
        self.frame = self.frame.wrapping_add(1);
        let stamp = frame + 1;
        let n = self.grids.len();
        // Per entry, by class: Run, always listed (fresh probes; the sub-units a moving object reached and the near
        // fields it reached, in slices not otherwise listed); Pend, probes needed again; Tick, the periodic set due at
        // the entry's next tick. A held class's moved sub-units and near fields go into Run's.
        #[derive(Default, Clone)]
        struct Class {
            slices: Vec<u32>,
            sub: Vec<u32>,
            near: Vec<u32>,
        }
        let mut run: Vec<Class> = vec![Class::default(); n];
        let mut pend: Vec<Class> = vec![Class::default(); n];
        let mut tick: Vec<Class> = vec![Class::default(); n];
        for (i, g) in self.grids.iter_mut().enumerate() {
            let p = rate.powi((i % self.nls) as i32).round().clamp(1.0, 32.0) as u32;
            let pf = p * if rr > 1 { rr } else { 1 };
            // the moved sub-units' cadence: those on this frame's phase (a probe's sub-unit index, as slices share it)
            let lag = (p / 4).clamp(1, MOVED_LAG);
            let spp = g.sub_pp;
            let clock = self.clock[i];
            g.n_need = 0;
            g.n_direct = 0;
            let sps = g.sub_pp / g.upl;
            for t in 0..g.n_act {
                let (f, k) = (g.flags[t], g.act[t]);
                let sn = g.seen[k as usize];
                let direct = vis == 0 || self.ref_stamp == 0 || sn & 1 != 0;
                let need = direct || sn & 2 != 0;
                let woke = need && !g.was_need[k as usize];
                g.was_need[k as usize] = need;
                g.n_need += need as usize;
                g.n_direct += direct as usize;
                let flags = (direct as u32) << 1 | (f & 1) as u32;
                if f & 1 != 0 {
                    g.pend[k as usize] = false;
                    run[i].slices.extend((k * g.upl..(k + 1) * g.upl).map(|u| u << 2 | flags));
                    continue;
                }
                if woke {
                    g.pend[k as usize] = true;
                }
                let moved_near = g.near_forced[k as usize] == stamp;
                if g.owed[k as usize] {
                    let r = (k * spp) as usize..((k + 1) * spp) as usize;
                    g.owed[k as usize] = g.sub_forced[r.clone()].iter().zip(&g.sub_done[r]).any(|(f, d)| f > d);
                }
                let owed = g.owed[k as usize];
                // the sub-units of slice u a moving object reached since they last ran, on this frame's phase
                let moved = |g: &LodGrid, u: u32, out: &mut Vec<u32>| {
                    if !owed {
                        return;
                    }
                    for b in u * sps..(u + 1) * sps {
                        if g.sub_forced[b as usize] > g.sub_done[b as usize] && (b % spp + frame) % lag == 0 {
                            out.push(b << 2 | flags);
                        }
                    }
                };
                if g.pend[k as usize] {
                    // the whole probe waits for the budget
                    let c = &mut pend[i];
                    c.slices.extend((k * g.upl..(k + 1) * g.upl).map(|u| u << 2 | flags));
                    for u in k * g.upl..(k + 1) * g.upl {
                        moved(g, u, &mut c.sub);
                    }
                    if moved_near {
                        c.near.push(k);
                    }
                    continue;
                }
                let base = if f == 2 { pf } else { p };
                let mut first_due = false;
                // the level's period, slowed where no pixel reads the probe (a changing slice also runs from the wake
                // lists, cascade.wgsl, on the LATENCY deadline whatever this period)
                let per = if !need {
                    (base * vis).min(32.max(base))
                } else if !direct {
                    (base * (vis / 4).max(1)).min(16.max(base))   // bounce sources: in between
                } else {
                    base
                };
                for u in k * g.upl..(k + 1) * g.upl {
                    let e = u << 2 | flags;
                    // ticks since its last update
                    let age = clock.wrapping_sub(g.upd[u as usize]);
                    // deadline: its round-robin slot on the entry's clock, or overdue
                    if per <= 1 || (u + clock) % per == 0 || age >= per {
                        tick[i].slices.push(e);
                        moved(g, u, &mut tick[i].sub);
                        first_due |= u == k * g.upl;
                    } else {
                        moved(g, u, &mut run[i].sub);
                    }
                }
                if moved_near {
                    // a probe's near field updates with its first slice
                    if first_due { tick[i].near.push(k) } else { run[i].near.push(k) }
                }
            }
            for t in 0..g.n_act {
                g.flags[t] &= !1; // fresh only on its first frame
            }
        }
        // admission: Run, then Pend (finer levels first) and the wake lists (their demand, or a share of what is left in
        // proportion to it), then the Tick sets, stalest entry first. Pend is admitted probe by probe, as many as fit (an
        // entry's class can be larger than any frame's budget; the rest wait); a Tick set whole (its clock ticks) or held
        let cost = |g: &LodGrid, c: &Class| c.slices.len() as u64 * g.ut as u64;
        let mut used: u64 = self.grids.iter().zip(&run).map(|(g, c)| cost(g, c) + c.sub.len() as u64 * SUB_TEXELS as u64).sum();
        let cap = budget.unwrap_or(u64::MAX);
        let mut by_level: Vec<usize> = (0..n).collect();
        by_level.sort_by_key(|&i| (i % self.nls, i));
        let mut take_pend = vec![0usize; n];   // probes
        let mut wake = vec![0u32; n];
        for &i in &by_level {
            let g = &self.grids[i];
            let c = g.upl as u64 * g.ut as u64;   // a probe's texels
            take_pend[i] = (pend[i].slices.len() / g.upl as usize).min((cap.saturating_sub(used) / c.max(1)) as usize);
            used += take_pend[i] as u64 * c;
        }
        // the wake lists share what is left in proportion to their demand: every level's changes keep moving (a bounce
        // building up runs through the coarse levels' far field as much as through the fine ones)
        let dem: Vec<u64> = (0..n).map(|i| (self.wake_dem[i] as u64).min(self.grids[i].pos.len() as u64 * self.grids[i].upl as u64)).collect();
        let want: u64 = (0..n).map(|i| dem[i] * self.grids[i].ut as u64).sum();
        let left = cap.saturating_sub(used);
        for i in 0..n {
            wake[i] = if want <= left { dem[i] } else { (dem[i] as u128 * left as u128 / want as u128) as u64 } as u32;
            used += wake[i] as u64 * self.grids[i].ut as u64;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(frame.wrapping_sub(self.last_tick[i])), i % self.nls, i));
        let mut take_tick = vec![false; n];
        for &i in &order {
            let c = cost(&self.grids[i], &tick[i]);
            // an empty set ticks the clock: nothing is due at this tick
            if c == 0 || used + c <= cap || frame.wrapping_sub(self.last_tick[i]) >= STARVE {
                used += c;
                take_tick[i] = true;
            }
        }
        // the wake grants: the demand admitted above, as charged, then what budget is left (a slot can hold more than
        // the last one read back), up to every slice of the entry
        let mut texels: u64 = self.grids.iter().zip(&wake).map(|(g, &w)| w as u64 * g.ut as u64).sum();
        for &i in &by_level {
            let g = &self.grids[i];
            let ut = g.ut.max(1) as u64;
            let all = g.pos.len() as u64 * g.upl as u64;
            let more = (cap.saturating_sub(used) / ut).min(all.saturating_sub(wake[i] as u64));
            used += more * ut;
            wake[i] = (wake[i] as u64 + more).min(u32::MAX as u64) as u32;
        }
        // per entry: the slices listed, the sub-units (sorted: a probe's are consecutive) and the moved near fields
        let mut slices: Vec<Vec<u32>> = vec![vec![]; n];
        let mut subs: Vec<Vec<u32>> = vec![vec![]; n];
        let mut nears: Vec<Vec<u32>> = vec![vec![]; n];
        for i in 0..n {
            let g = &mut self.grids[i];
            let clock = self.clock[i];
            // the pending probes admitted (their slices come first), and those that still wait
            let mut held = Class { slices: pend[i].slices.split_off(take_pend[i] * g.upl as usize), ..Default::default() };
            for &e in &pend[i].slices {
                g.pend[((e >> 2) / g.upl) as usize] = false;
            }
            (held.sub, pend[i].sub) = pend[i].sub.iter().partition(|&&e| g.pend[((e >> 2) / g.sub_pp) as usize]);
            (held.near, pend[i].near) = pend[i].near.iter().partition(|&&k| g.pend[k as usize]);
            let (sl, sb, nr) = (&mut slices[i], &mut subs[i], &mut nears[i]);
            let mut r = std::mem::take(&mut run[i]);
            sb.append(&mut r.sub);
            nr.append(&mut r.near);
            // a class listed whole covers its moved sub-units and near fields (a near field updates with its probe's
            // first slice); a held one lists those alone
            let mut put = |c: &mut Class, whole: bool| {
                if whole {
                    sl.append(&mut c.slices);
                } else {
                    sb.append(&mut c.sub);
                    nr.append(&mut c.near);
                }
            };
            put(&mut r, true);
            put(&mut pend[i], true);
            put(&mut held, false);
            put(&mut tick[i], take_tick[i]);
            if take_tick[i] {
                self.clock[i] = clock.wrapping_add(1);
                self.last_tick[i] = frame;
            }
            let sps = g.sub_pp / g.upl;
            for &e in sl.iter() {
                let u = e >> 2;
                g.upd[u as usize] = clock;
                if g.owed[(u / g.upl) as usize] {
                    g.sub_done[(u * sps) as usize..((u + 1) * sps) as usize].fill(stamp);
                }
            }
            for &e in sb.iter() {
                g.sub_done[(e >> 2) as usize] = stamp;
            }
            sb.sort_unstable();
            texels += sl.len() as u64 * g.ut as u64 + sb.len() as u64 * SUB_TEXELS as u64;
        }
        let mut list = Vec::new();
        let mut seg = Vec::with_capacity(n);
        for l in &slices {
            seg.push((list.len() as u32, l.len() as u32));
            list.extend_from_slice(l);
        }
        let mut sub = Vec::with_capacity(n);
        for l in &subs {
            sub.push((list.len() as u32, l.len() as u32));
            list.extend_from_slice(l);
        }
        let irr0 = list.len() as u32;
        for i in (0..n).step_by(self.nls) {
            for &e in &slices[i] {
                list.push((bases[i] + (e >> 2)) << 1);
            }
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
        for i in (0..n).filter(|i| i % self.nls != 0) {
            let upl = self.grids[i].upl;
            for &e in &slices[i] {
                // a probe's near field updates with its first slice (its own period: slices are staggered, so any
                // slice would update it nearly every frame)
                let u = e >> 2;
                if u % upl == 0 {
                    list.push((bases[i] + u / upl) << 1);
                }
            }
            for &k in &nears[i] {
                list.push((bases[i] + k) << 1);
            }
        }
        let near = (near0, list.len() as u32 - near0);
        LodWork { texels, wake, stamp, seg, sub, irr, near, list }
    }

    pub fn reset(&mut self) {
        self.last_cam = None;
    }

    /// Level i's active probes (level-local index) and whether each is far (probe-age overlay).
    pub fn active(&self, i: usize) -> impl Iterator<Item = (u32, bool)> + '_ {
        let g = &self.grids[i];
        g.act[..g.n_act].iter().zip(&g.flags[..g.n_act]).map(|(&k, &f)| (k, f & 2 != 0))
    }
}

/// Words of the marks need_bits.wgsl writes for n probes: 16 probes to a word, then the newest stamp.
pub fn mark_words(n: u32) -> u32 {
    n.div_ceil(16) + 1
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

    /// Copy the extra words from `src` at byte `offset` into the slot `copy` returned, later in the same encoder.
    pub fn copy_extra(&self, enc: &mut wgpu::CommandEncoder, slot: usize, src: &wgpu::Buffer, offset: u64) {
        if self.extra > 0 {
            enc.copy_buffer_to_buffer(src, offset, &self.slots[slot].0, self.size, self.extra);
        }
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
mod tests {
    use super::*;

    /// Slices tile every probe exactly, and the cascade shader's slice size and workgroup match SLICE (a slice's
    /// change test is one workgroup's reduction).
    #[test]
    fn slices_tile_probes_and_match_the_shader() {
        for r in [4u32, 8, 16, 32, 64] {
            assert_eq!(units_per_probe(r) * unit_texels(r), r * r, "r = {r}");
            assert_eq!(SLICE % unit_texels(r), 0, "r = {r}: a workgroup holds whole slices");
        }
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders/cascade.wgsl")).unwrap();
        assert!(src.contains(&format!("const SLICE: u32 = {SLICE}u;")));
        assert!(src.contains(&format!("@compute @workgroup_size({SLICE})")));
        for r in [4u32, 8, 16, 32, 64] {
            assert!(units_per_probe(r) >= r / 4, "r = {r}: at least the level's period (2^i) at rate 2");
        }
    }

    /// One stack of two levels: 10 level-0 probes (r 4, one slice each) and 5 level-1 probes (r 8, two slices).
    fn two_levels() -> Lod {
        let p0: Vec<[f32; 4]> = (0..10).map(|k| [0.05 + 0.1 * (k % 4) as f32, 0.05, 0.05, 1.0]).collect();
        let p1: Vec<[f32; 4]> = (0..5).map(|k| [0.1 + 0.2 * (k % 2) as f32, 0.1, 0.1, 1.0]).collect();
        let levels = [(0.1, p0.as_slice(), [4, 4, 4], units_per_probe(4)), (0.2, p1.as_slice(), [2, 2, 2], units_per_probe(8))];
        let mut lod = Lod::new(&levels, &[None, None], &[[0.0; 3], [0.0; 3]], &[None, None], 2);
        lod.set_shells(&[(0.0, 0.2, 4), (0.2, 0.6, 8)]);
        lod.update_active([0.0; 3], 10.0);
        lod
    }

    /// Fresh probes run whatever the budget; periodic sets wait for it (their clocks don't tick) until they starve;
    /// without a budget every due slice runs.
    #[test]
    fn budget_admits_fresh_and_whole_periodic_sets() {
        let mut lod = two_levels();
        let w = lod.schedule(0, 2.0, 0, &[0, 10], Some(0));
        assert_eq!(w.texels, 10 * 16 + 5 * 64, "fresh probes run over the budget");
        for f in 1..STARVE {
            let w = lod.schedule(0, 2.0, 0, &[0, 10], Some(0));
            assert_eq!(w.texels, 0, "frame {f}: nothing periodic fits a zero budget");
        }
        let w = lod.schedule(0, 2.0, 0, &[0, 10], Some(0));
        assert!(w.seg[0].1 == 10 && w.seg[1].1 > 0, "starved entries run over the budget: {:?}", w.seg);
        // ticks: the first frame's (empty) periodic sets, and the starved ones
        assert_eq!(lod.clock, vec![2, 2]);

        let mut lod = two_levels();
        lod.schedule(0, 2.0, 0, &[0, 10], None);
        for _ in 0..4 {
            let w = lod.schedule(0, 2.0, 0, &[0, 10], None);
            // level 0 every tick; level 1 (period 2) one of its two slices of every probe per tick
            assert_eq!((w.seg[0].1, w.seg[1].1), (10, 5));
        }
        // a budget that fits only level 0's set: level 1 waits, then goes first once it is the stalest
        let w = lod.schedule(0, 2.0, 0, &[0, 10], Some(10 * 16));
        assert_eq!((w.seg[0].1, w.seg[1].1), (10, 0));
        let w = lod.schedule(0, 2.0, 0, &[0, 10], Some(10 * 16));
        assert_eq!((w.seg[0].1, w.seg[1].1), (0, 5), "level 1 waited longer: its set (5 · 32 texels) goes first");
    }

    /// Probes needed again are admitted as far as the budget goes, whole probes each frame, until none waits.
    #[test]
    fn budget_splits_a_pending_class() {
        let mut lod = two_levels();
        lod.schedule(0, 2.0, 0, &[0, 10], None);
        lod.grids[1].pend.fill(true);
        for (slices, left) in [(4, 3), (4, 1), (2, 0)] {
            let w = lod.schedule(0, 2.0, 0, &[0, 10], Some(2 * 64));
            assert_eq!(w.seg[1].1, slices, "two slices a probe");
            assert_eq!(lod.grids[1].pend.iter().filter(|&&p| p).count(), left);
        }
    }

    /// The marks read back (need_bits.wgsl) reach the probes and their linker parents, and go when they do.
    #[test]
    fn marks_spread_to_linker_parents() {
        let mut lod = two_levels();
        lod.grids[0].par = Some((0..10).flat_map(|k| [k / 2; 8]).collect());
        // probe 3 of level 0 direct, probe 4 of level 1 bounce; the newest stamp; the wake demand
        lod.apply_marks(&[1 << 6 | 2 << 28, 40, 7, 8], &[0, 10], 15);
        assert_eq!(lod.grids[0].seen, [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(lod.grids[1].seen, [0, 1, 0, 0, 2]);
        assert_eq!((lod.horizon(), lod.wake_dem.as_slice()), (40 - HOLD, &[7, 8][..]));
        lod.apply_marks(&[0, 41, 0, 0], &[0, 10], 15);
        assert!(lod.grids.iter().all(|g| g.seen.iter().all(|&s| s == 0)));
    }

    /// Scanning only the probes a moving object reached (`owed`) lists what scanning every probe does.
    #[test]
    fn owed_probes_hold_every_moved_sub_unit() {
        let (mut a, mut b, mut subs) = (two_levels(), two_levels(), 0);
        for f in 0..40u32 {
            if f % 7 < 3 {
                let c = [0.1 + 0.02 * f as f32, 0.1, 0.05];
                let m = [MovedPose { c, r: 0.08, bc: c, ax: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], h: [0.04; 3] }];
                a.mark_moved(&m);
                b.mark_moved(&m);
            }
            b.grids.iter_mut().for_each(|g| g.owed.fill(true));
            let cap = Some(if f % 3 == 0 { 0 } else { 400 });
            let (wa, wb) = (a.schedule(0, 16.0, 0, &[0, 10], cap), b.schedule(0, 16.0, 0, &[0, 10], cap));
            assert_eq!(wa.list, wb.list, "frame {f}");
            subs += wa.sub.iter().map(|s| s.1).sum::<u32>();
        }
        assert!(subs > 0, "the object reaches some sub-unit");
    }

    /// Wake lists are granted the demand last read back ahead of the periodic sets, then whatever budget is left, up
    /// to every slice of the entry.
    #[test]
    fn budget_grants_wake_demand_before_periodic_sets() {
        let mut lod = two_levels();
        lod.schedule(0, 2.0, 0, &[0, 10], None);
        lod.wake_dem = vec![4, 3];
        let w = lod.schedule(0, 2.0, 0, &[0, 10], Some(4 * 16 + 3 * 32));
        assert_eq!(w.wake, vec![4, 3]);
        assert_eq!((w.seg[0].1, w.seg[1].1), (0, 0), "the periodic sets wait");
        assert_eq!(w.texels, 4 * 16 + 3 * 32);
        let w = lod.schedule(0, 2.0, 0, &[0, 10], None);
        assert_eq!(w.wake, vec![10, 10], "without a budget nothing queued is cut");
    }
}
