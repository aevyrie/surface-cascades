//! Camera-relative cascade LOD, CPU side (port of buildLodGrids / computeActive / updateLod in proto/solver.js).
//! Level i is updated only for probes within R·2^i + 3·s_i of the camera, plus every linker parent of an active
//! level-(i-1) probe (merging always reads fresh parents). Probes are bucketed into 8³-cell chunks per level so an
//! active set costs ~ the active probes, and it is recomputed only when the camera moved > s0/4.
//! Scheduling: level i updates every P = min(32, round(rate^i)) frames in P round-robin groups; far non-parent
//! probes (outer half of the range) are slowed by `lodRR` = K more; newly active ("fresh") probes always update.

pub struct LodGrid {
    s: f32,
    cs: f32,
    cd: [usize; 3],
    pos: Vec<[f32; 3]>,
    order: Vec<u32>,
    cstart: Vec<u32>,
    /// 8 parent indices per probe (level i+1), from the linker's plain weights
    par: Option<Vec<i32>>,
    act: Vec<u32>,
    /// per active entry: bit0 fresh, bit1 far
    flags: Vec<u8>,
    pub n_act: usize,
    act_stamp: Vec<i32>,
    par_stamp: Vec<i32>,
    last_act: Vec<i32>,
}

pub struct Lod {
    pub grids: Vec<LodGrid>,
    bmin: [f32; 3],
    epoch: i32,
    frame: u32,
    pub last_cam: Option<[f32; 3]>,
    last_r: f32,
}

/// Per-frame work: per level a segment (offset, count) of (probe << 1 | fresh) entries in `list`, then the level-0
/// irradiance entries (global index << 1), then near-field entries for levels >= 1 (global index << 1).
pub struct LodWork {
    pub seg: Vec<(u32, u32)>,
    pub irr: (u32, u32),
    pub near: (u32, u32),
    pub list: Vec<u32>,
}

impl Lod {
    /// `levels`: per level (spacing, probe positions, grid dims); `parents[i]` = 8 parent indices per level-i probe.
    pub fn new(levels: &[(f32, &[[f32; 4]], [usize; 3])], parents: &[Option<Vec<i32>>], bmin: [f32; 3]) -> Self {
        let grids = levels
            .iter()
            .enumerate()
            .map(|(i, &(s, pos, dims))| {
                const C: usize = 8;
                let cs = s * C as f32;
                let cd = dims.map(|d| d.div_ceil(C).max(1));
                let n_c = cd[0] * cd[1] * cd[2];
                let n = pos.len();
                let mut cid = vec![0usize; n];
                let mut cstart = vec![0u32; n_c + 1];
                for (k, p) in pos.iter().enumerate() {
                    let c: Vec<usize> = (0..3).map(|a| (((p[a] - bmin[a]) / cs).floor().max(0.0) as usize).min(cd[a] - 1)).collect();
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
                LodGrid {
                    s,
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
                }
            })
            .collect();
        Self { grids, bmin, epoch: 0, frame: 0, last_cam: None, last_r: 0.0 }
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
            let ri = r * 2f32.powi(i as i32);
            let ra = ri + 3.0 * g.s;
            let (ra2, far2) = (ra * ra, (0.5 * ri) * (0.5 * ri));
            let mut n = 0usize;
            if let Some(f) = lo_g.last() {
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
                (0..3).map(|a| ((cam[a] - ra - g.s - self.bmin[a]) / g.cs).floor().max(0.0) as usize).collect();
            let hi: Vec<i64> = (0..3)
                .map(|a| (((cam[a] + ra + g.s - self.bmin[a]) / g.cs).floor() as i64).min(g.cd[a] as i64 - 1))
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
                            if d2 <= ra2 {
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

    /// This frame's work list. `bases[i]` = global index of level i's first probe; `near_base` = bases[1].
    pub fn schedule(&mut self, rr: u32, rate: f32, bases: &[u32]) -> LodWork {
        let frame = self.frame;
        self.frame = self.frame.wrapping_add(1);
        let mut list = Vec::new();
        let mut seg = Vec::with_capacity(self.grids.len());
        for (i, g) in self.grids.iter_mut().enumerate() {
            let o = list.len() as u32;
            let p = rate.powi(i as i32).round().clamp(1.0, 32.0) as u32;
            let pf = p * if rr > 1 { rr } else { 1 };
            for t in 0..g.n_act {
                let (f, k) = (g.flags[t], g.act[t]);
                if f & 1 == 0 {
                    let per = if f == 2 { pf } else { p };
                    if per > 1 && (k + frame) % per != 0 {
                        continue;
                    }
                }
                list.push((k << 1) | (f & 1) as u32);
            }
            seg.push((o, list.len() as u32 - o));
            for t in 0..g.n_act {
                g.flags[t] &= !1; // fresh only on its first frame
            }
        }
        let irr0 = list.len() as u32;
        for t in 0..seg[0].1 {
            let e = list[(seg[0].0 + t) as usize];
            list.push((e >> 1) << 1);
        }
        let irr = (irr0, list.len() as u32 - irr0);
        let near0 = list.len() as u32;
        for i in 1..seg.len() {
            let (o, m) = seg[i];
            for t in 0..m {
                let k = list[(o + t) as usize] >> 1;
                list.push((bases[i] + k) << 1);
            }
        }
        let near = (near0, list.len() as u32 - near0);
        LodWork { seg, irr, near, list }
    }

    pub fn reset(&mut self) {
        self.last_cam = None;
    }
}
