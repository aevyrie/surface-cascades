//! Camera-relative cascade LOD, CPU side.
//! Level i is updated only for probes within R·2^i + 3·s_i of the camera, plus every linker parent of an active
//! level-(i-1) probe (merging always reads fresh parents). Probes are bucketed into 8³-cell chunks per level so an
//! active set costs ~ the active probes, and it is recomputed only when the camera moved > s0/4.
//! Scheduling: level i updates every P = min(32, round(rate^i)) frames in P round-robin groups; far non-parent
//! probes (outer half of the range) are slowed by `lodRR` = K more; newly active ("fresh") probes always update.
//! Contribution (`lodVis` = V): shaders stamp every probe they read for a visible pixel ("direct"), and every probe
//! read at the hits of a direct probe ("bounce": one bounce deep, so the marks don't spread through all connected
//! space). The stamps come back a few frames later and spread to each probe's linker parents, per class. Probes with
//! neither stamp in the last HOLD frames update V times slower, bounce-only probes V/4 times slower; a probe that
//! becomes needed again updates on the next frame. Only direct probes mark their hits.
//! Change: probes are scheduled in slices (units_per_probe). A slice whose merged luminance moved by > 2% of its
//! whole probe's (cascade.wgsl), in one update or since it was last marked, in the last HOLD frames gets period
//! min(P, LATENCY) (LATENCY if no pixel reads it); other slices keep P. A slice that read changed probes (merge
//! parents, or at its hits) blends its rate toward 1/LATENCY by the fraction of its reads that changed. One rule covers lights, movers, time and bounce
//! feedback: each shows up as a change in the probes it reaches, and wakes their readers.
//! A slice updates at its deadline only: its trace is deterministic (no rotating samples), so refreshing a slice
//! whose inputs did not change repeats its last result, and the GPU time is what the schedule requires.
//! Moving objects (`mark_moved`): the texels whose ray over its interval can meet an object that moved since the last
//! frame update in the frame it moved, whatever their slice's deadline, in runs of SUB_TEXELS (sub-units, a list of
//! their own); the change then reaches the probes that merge them through the rule above.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// a probe counts as needed if stamped within HOLD frames of the newest stamp read back (covers the 2×2 pixel
/// rotation; measured in the readback's own frames, so readback latency doesn't matter)
const HOLD: u32 = 16;
/// latency target: a probe whose inputs changed updates within this many frames
const LATENCY: u32 = 4;
/// most texels per slice: one compute workgroup (cascade.wgsl) holds whole slices
const SLICE: u32 = 64;
/// Texels per sub-unit: what a moving object updates (mark_moved), a run of consecutive texels within a slice.
pub const SUB_TEXELS: u32 = 8;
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
    /// latest contribution stamps (LOD frame + 1): direct, bounce; and whether the probe counted as needed last frame
    seen: Vec<[u32; 2]>,
    was_need: Vec<bool>,
    /// slices per probe; per slice: latest changed and woken stamps (woken: stamp << 8 | fraction of its reads that
    /// changed, ×255), and the LOD frame of its last update
    upl: u32,
    useen: Vec<[u32; 2]>,
    upd: Vec<u32>,
    /// the LOD frame + 1 a moving object last came within reach (mark_moved): per probe of its near field, per sub-unit
    /// (SUB_TEXELS texels; sub_pp per probe) of its rays
    near_forced: Vec<u32>,
    sub_forced: Vec<u32>,
    sub_pp: u32,
    /// the level's rays (set_shells), for mark_moved
    shell: Option<Shell>,
    /// probes scheduled as needed / not needed on the last frame (stats)
    pub n_need: usize,
    pub n_direct: usize,
    /// probes known to be changing (stamped), scheduled or not
    pub n_changed: usize,
    pub n_woken: usize,
}

/// chunk edge in cells
const CHUNK: usize = 8;

/// How far past a moving object's bounding sphere a trace can still read it: the hit tolerance (hit.wgsl trace) and
/// the field's reach past the triangles, with margin.
const MOVED_TOL: f32 = 0.01;

/// A level's rays as cascade.wgsl traces them (thin rays, CASC_CONE 0): per texel (row-major, slice u holding texels
/// [u span, (u + 1) span)) its direction; per slice and per sub-unit the cone holding their directions.
struct Shell {
    start: f32,
    end: f32,
    dirs: Vec<[f32; 3]>,
    cones: Vec<([f32; 3], f32)>,
    sub_cones: Vec<([f32; 3], f32)>,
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
}

/// Per-frame work: per level a segment (offset, count) of (slice << 2 | needed << 1 | fresh) entries in `list` (slice
/// = probe · slices per probe + slice; level 0 has one per probe), then per level a segment of sub-unit entries
/// (sub-unit << 2 | needed << 1 | fresh; sub-unit = probe · sub-units per probe + sub-unit, of SUB_TEXELS texels),
/// then the level-0 irradiance entries (global index << 1), then near-field entries for levels >= 1 (global index << 1).
pub struct LodWork {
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
                    seen: vec![[0; 2]; n],
                    was_need: vec![true; n],
                    upl,
                    useen: vec![[0; 2]; n * upl as usize],
                    upd: vec![0; n * upl as usize],
                    near_forced: vec![0; n],
                    sub_forced: vec![],
                    sub_pp: 0,
                    shell: None,
                    n_need: 0,
                    n_direct: 0,
                    n_changed: 0,
                    n_woken: 0,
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
        Self { grids, nls, parent, children, s0, epoch: 0, frame: 0, last_cam: None, last_r: 0.0, ref_stamp: 0 }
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
            g.seen[k] = [0; 2];
            g.was_need[k] = true;
            g.useen[k * upl..(k + 1) * upl].fill([0; 2]);
            g.upd[k * upl..(k + 1) * upl].fill(0);
            g.near_forced[k] = 0;
            let spp = g.sub_pp as usize;
            g.sub_forced[k * spp..(k + 1) * spp].fill(0);
        }
        self.last_cam = None;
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
                    return ([0.0, 0.0, 1.0], std::f32::consts::PI);
                }
                let ax = [m[0] / l, m[1] / l, m[2] / l];
                (ax, sl.iter().map(|w| dot(ax, *w).clamp(-1.0, 1.0).acos()).fold(0.0, f32::max) + 1e-4)
            };
            let cones = dirs.chunks(span).map(cone).collect();
            let sub_cones = dirs.chunks(SUB_TEXELS as usize).map(cone).collect();
            g.sub_pp = r * r / SUB_TEXELS;
            g.sub_forced = vec![0; g.pos.len() * g.sub_pp as usize];
            g.shell = Some(Shell { start, end, dirs, cones, sub_cones });
        }
    }

    /// Moving objects this frame: per object a sphere holding it at this frame's pose and the last frame's (its bounding
    /// sphere grown by how far any of its points moved). Every sub-unit of every active probe with a texel whose ray
    /// over its interval [start, end) can meet one (within MOVED_TOL) updates this frame (`schedule`), and so does
    /// the near field (inside its interval's start) of a probe it reaches. The seams a texel traces at its interval's
    /// ends (to its parents' starts, for its children) are a probe spacing long: a moving object there reaches the
    /// texel through the change rule, as a parent's change does. Call after `update_active`, before `schedule`.
    pub fn mark_moved(&mut self, spheres: &[([f32; 3], f32)]) {
        if spheres.is_empty() {
            return;
        }
        let stamp = self.frame + 1;
        let epoch = self.epoch;
        let pi = std::f32::consts::PI;
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let axpy = |a: [f32; 3], w: [f32; 3], t: f32| [a[0] - w[0] * t, a[1] - w[1] * t, a[2] - w[2] * t];
        // whether a cone (axis, half-angle) holds a direction within lim of un
        let near_cone = |(ax, half): ([f32; 3], f32), un: [f32; 3], lim: f32| half + lim >= pi || dot(ax, un) >= (half + lim).cos();
        for g in &mut self.grids {
            let Some(sh) = &g.shell else { continue };
            let upl = g.upl as usize;
            let spp = g.sub_pp as usize;
            let sps = spp / upl;
            let nt = SUB_TEXELS as usize;
            // chunks within reach of any sphere from the rays' ends (probes lie within their cells), each scanned once
            let reach = sh.end + MOVED_TOL + g.s;
            let lo: Vec<i64> = (0..3)
                .map(|a| spheres.iter().map(|&(c, r)| ((c[a] - r - reach - g.min[a]) / g.cs).floor()).fold(f32::INFINITY, f32::min).max(0.0) as i64)
                .collect();
            let hi: Vec<i64> = (0..3)
                .map(|a| (spheres.iter().map(|&(c, r)| ((c[a] + r + reach - g.min[a]) / g.cs).floor()).fold(f32::NEG_INFINITY, f32::max) as i64).min(g.cd[a] as i64 - 1))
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
                            for &(c, rad) in spheres {
                                let rr = rad + MOVED_TOL;
                                // the sphere's centre from the probe
                                let v = sub(c, g.pos[k]);
                                let d = dot(v, v).sqrt();
                                if d - rr >= sh.end {
                                    continue;
                                }
                                if d - rr < sh.start {
                                    // within the probe's near field (cascade -1 of a coarse probe, near_field.wgsl)
                                    g.near_forced[k] = stamp;
                                    if d + rr < sh.start {
                                        continue;
                                    }
                                }
                                // the angle about the centre's direction within which a ray can pass within rr of it
                                let lim = if d > rr { (rr / d).asin() } else { pi };
                                let un = if d > 0.0 { [v[0] / d, v[1] / d, v[2] / d] } else { [0.0, 0.0, 1.0] };
                                let test = |j: usize| {
                                    let w = sh.dirs[j];
                                    let r1 = axpy(v, w, dot(v, w).clamp(sh.start, sh.end));
                                    dot(r1, r1) < rr * rr
                                };
                                for su in 0..upl {
                                    if !near_cone(sh.cones[su], un, lim) {
                                        continue;
                                    }
                                    for b in su * sps..(su + 1) * sps {
                                        if g.sub_forced[b0 + b] != stamp && near_cone(sh.sub_cones[b], un, lim) && (b * nt..(b + 1) * nt).any(test) {
                                            g.sub_forced[b0 + b] = stamp;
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

    /// Fold read-back stamps in (4 per probe by global probe index, then 4 per slice), then spread the contribution
    /// stamps to linker parents.
    pub fn apply_marks(&mut self, stamps: &[u32], bases: &[u32], n_probes: u32) {
        let (pr, sl) = stamps.split_at((4 * n_probes as usize).min(stamps.len()));
        // stamps: a probe's words 0-2 (word 3 is the light visibility cache), a slice's changed and woken words
        let newest = pr.chunks(4).map(|p| p.iter().take(3).copied().max().unwrap_or(0)).max().unwrap_or(0).max(sl.chunks(4).map(|s| s[0].max(s.get(1).map_or(0, |w| w >> 8))).max().unwrap_or(0));
        self.ref_stamp = self.ref_stamp.max(newest);
        let mut ub = 0usize;
        for (i, g) in self.grids.iter_mut().enumerate() {
            let b = bases[i] as usize;
            for (k, s) in g.seen.iter_mut().enumerate() {
                for c in 0..2 {
                    s[c] = s[c].max(pr.get(4 * (b + k) + c).copied().unwrap_or(0));
                }
            }
            for (u, s) in g.useen.iter_mut().enumerate() {
                for c in 0..2 {
                    s[c] = s[c].max(sl.get(4 * (ub + u) + c).copied().unwrap_or(0));
                }
            }
            ub += g.useen.len();
        }
        for i in 0..self.grids.len().saturating_sub(1) {
            let Some(pi) = self.parent[i] else { continue };
            let (lo, hi) = self.grids.split_at_mut(pi);
            let (c, p) = (&lo[i], &mut hi[0]);
            let Some(par) = &c.par else { continue };
            for (k, &s) in c.seen.iter().enumerate() {
                if s[0] == 0 && s[1] == 0 {
                    continue;
                }
                for &pk in &par[k * 8..k * 8 + 8] {
                    if pk >= 0 {
                        let q = &mut p.seen[pk as usize];
                        *q = [q[0].max(s[0]), q[1].max(s[1])];
                    }
                }
            }
        }
    }

    /// This frame's work list. `bases[i]` = global index of level i's first probe; `near_base` = bases[1].
    /// `vis` = slow-down of probes that reach no visible pixel (0 = off).
    pub fn schedule(&mut self, rr: u32, rate: f32, vis: u32, bases: &[u32]) -> LodWork {
        let frame = self.frame;
        self.frame = self.frame.wrapping_add(1);
        let stamp = frame + 1;
        let horizon = self.ref_stamp.saturating_sub(HOLD);
        // without stamps (contribution scheduling off, or none read back yet) nothing is known to be settled
        let tracked = vis > 0 && self.ref_stamp > 0;
        // per level: the slices at their deadline
        let mut per_level: Vec<Vec<u32>> = vec![vec![]; self.grids.len()];
        // per level: the sub-units a moving object reached in slices not due (mark_moved), and the probes whose near
        // field it reached without their first slice due
        let mut per_sub: Vec<Vec<u32>> = vec![vec![]; self.grids.len()];
        let mut near_moved: Vec<Vec<u32>> = vec![vec![]; self.grids.len()];
        for (i, g) in self.grids.iter_mut().enumerate() {
            let p = rate.powi((i % self.nls) as i32).round().clamp(1.0, 32.0) as u32;
            let pf = p * if rr > 1 { rr } else { 1 };
            g.n_need = 0;
            g.n_direct = 0;
            g.n_changed = 0;
            g.n_woken = 0;
            for t in 0..g.n_act {
                let (f, k) = (g.flags[t], g.act[t]);
                let sn = g.seen[k as usize];
                let direct = vis == 0 || self.ref_stamp == 0 || sn[0] > horizon;
                let need = direct || sn[1] > horizon;
                let woke = need && !g.was_need[k as usize];
                g.was_need[k as usize] = need;
                g.n_need += need as usize;
                g.n_direct += direct as usize;
                let flags = (direct as u32) << 1 | (f & 1) as u32;
                if f & 1 != 0 || woke {
                    for u in k * g.upl..(k + 1) * g.upl {
                        per_level[i].push(u << 2 | flags);
                    }
                    continue;
                }
                let base = if f == 2 { pf } else { p };
                let sps = g.sub_pp / g.upl;
                if g.near_forced[k as usize] == stamp {
                    near_moved[i].push(k);
                }
                for u in k * g.upl..(k + 1) * g.upl {
                    let us = g.useen[u as usize];
                    let changed = tracked && us[0] > horizon;
                    // woken: the fraction of its reads that saw a change
                    let wf = if tracked && us[1] >> 8 > horizon { (us[1] & 255) as f32 / 255.0 } else { 0.0 };
                    g.n_changed += changed as usize;
                    g.n_woken += (wf > 0.0) as usize;
                    let e = u << 2 | flags;
                    // update rate: 1/LATENCY for a slice that changed; a woken one blends its level's rate toward it by
                    // the fraction of its inputs that changed
                    let mut per = if !tracked {
                        base
                    } else if changed {
                        // the latency target; faster (level 0's every frame) only where a pixel reads it
                        if need { base.min(LATENCY) } else { LATENCY }
                    } else {
                        let rate = wf / LATENCY as f32 + (1.0 - wf) / base as f32;
                        ((1.0 / rate).round() as u32).clamp(base.min(LATENCY), base)
                    };
                    if changed {
                        // still changing: bounce light building through it reaches what is visible
                    } else if !need {
                        per = (per * vis).min(32.max(per));
                    } else if !direct {
                        per = (per * (vis / 4).max(1)).min(16.max(per));   // bounce sources: in between
                    }
                    let age = frame.wrapping_sub(g.upd[u as usize]);
                    // deadline: its round-robin slot, or overdue
                    if per <= 1 || (u + frame) % per == 0 || age >= per {
                        per_level[i].push(e);
                        if u == k * g.upl && near_moved[i].last() == Some(&k) {
                            near_moved[i].pop();   // its near field updates with this slice
                        }
                    } else {
                        for b in u * sps..(u + 1) * sps {
                            if g.sub_forced[b as usize] == stamp {
                                per_sub[i].push(b << 2 | flags);
                            }
                        }
                    }
                }
            }
            for t in 0..g.n_act {
                g.flags[t] &= !1; // fresh only on its first frame
            }
        }
        let mut list = Vec::new();
        let mut seg = Vec::with_capacity(self.grids.len());
        for (g, l) in self.grids.iter_mut().zip(per_level) {
            seg.push((list.len() as u32, l.len() as u32));
            for &e in &l {
                g.upd[(e >> 2) as usize] = frame;
            }
            list.extend(l);
        }
        let mut subs = Vec::with_capacity(self.grids.len());
        for l in &per_sub {
            subs.push((list.len() as u32, l.len() as u32));
            list.extend(l);
        }
        let irr0 = list.len() as u32;
        for i in (0..seg.len()).step_by(self.nls) {
            for t in 0..seg[i].1 {
                let e = list[(seg[i].0 + t) as usize];
                list.push((bases[i] + (e >> 2)) << 1);
            }
            // a probe's sub-units are consecutive: one entry per probe
            let spp = self.grids[i].sub_pp.max(1);
            let mut last = u32::MAX;
            for &e in &per_sub[i] {
                let k = (e >> 2) / spp;
                if k != last {
                    list.push((bases[i] + k) << 1);
                    last = k;
                }
            }
        }
        let irr = (irr0, list.len() as u32 - irr0);
        let near0 = list.len() as u32;
        for i in (0..seg.len()).filter(|i| i % self.nls != 0) {
            let (o, m) = seg[i];
            let upl = self.grids[i].upl;
            for t in 0..m {
                // a probe's near field updates with its first slice (its own period: slices are staggered, so any
                // slice would update it nearly every frame)
                let u = list[(o + t) as usize] >> 2;
                if u % upl == 0 {
                    list.push((bases[i] + u / upl) << 1);
                }
            }
            for &k in &near_moved[i] {
                list.push((bases[i] + k) << 1);
            }
        }
        let near = (near0, list.len() as u32 - near0);
        LodWork { stamp, seg, sub: subs, irr, near, list }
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

/// Ring of staging buffers that read the contribution stamps back without stalling (a copy is skipped while every
/// slot is in flight).
pub struct NeedReadback {
    slots: Vec<(wgpu::Buffer, Arc<AtomicU8>)>,
    size: u64,
    /// copy this frame (set by the solver when contribution scheduling is on)
    pub want: bool,
}

const FREE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;

impl NeedReadback {
    pub fn new(device: &wgpu::Device, n: u32) -> Self {
        let size = (n as u64 * 4).max(16);
        let slots = (0..3)
            .map(|_| {
                let b = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("probe need readback"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (b, Arc::new(AtomicU8::new(FREE)))
            })
            .collect();
        Self { slots, size, want: false }
    }

    pub fn copy(&self, enc: &mut wgpu::CommandEncoder, src: &wgpu::Buffer) {
        if !self.want {
            return;
        }
        if let Some((b, st)) = self.slots.iter().find(|(_, st)| st.load(Ordering::Acquire) == FREE) {
            enc.copy_buffer_to_buffer(src, 0, b, 0, self.size);
            st.store(COPIED, Ordering::Release);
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

    /// The newest mapped stamps, if any (older mapped slots are released).
    pub fn take(&mut self) -> Option<Vec<u32>> {
        let mut out = None;
        for (b, st) in &self.slots {
            if st.load(Ordering::Acquire) != MAPPED {
                continue;
            }
            if let Ok(v) = b.slice(..).get_mapped_range() {
                let s: Vec<u32> = bytemuck::cast_slice(&v).to_vec();
                if out.as_ref().is_none_or(|o: &Vec<u32>| s.iter().max() > o.iter().max()) {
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
}
