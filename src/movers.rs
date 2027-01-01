//! Mover probes: object-space radiance cascades attached to moving objects (`scene.movers`).
//!
//! Load: per mover with a local `sdf` + `bounds` and `probes` set, probes are snapped once in the object's LOCAL frame for mover
//! levels j = 0 .. min(world levels - 1, MAXL) (snapper, spacing s * 2^j with s = `mover.s0` or the scene's s0, each
//! on its own local grid padded by one level-0 cell), stored level-major. Level j has the world cascade's directions
//! and interval, so every ray only covers distances its angular resolution resolves. (A single cascade-0 level
//! traced out to whichever coarse world level had probes near the object aliased small bright sources: a ceiling
//! light hit or missed by one of 16 rays, a different parent level per probe, and the probe grid showed as blocks.)
//! Per frame (`moverProbes`), three compute passes after the solver update (perf label `movers`):
//! 1. link: local -> world by the pose; for the top mover level, 8 parents in world level J (= mover levels) by cell
//!    lookup (visibility-weighted);
//! 2. cascade: all levels in one dispatch, r0 * 2^j directions per side in the OBJECT frame; misses take the level
//!    above's merged radiance (mover level j + 1, or the world parents, through seams), read from the previous frame
//!    (the other half of the buffer); its hits are shaded by hit_shade.wgsl; temporal blend (reset when bounce/light or a mover's on-state changes);
//! 3. irradiance: cosine irradiance about the local normal + L1 SH (local frame) per probe of the level the mover is
//!    read at (its LOD level, `schedule`).
//! They feed pixels on movers and ray hits on them: the viewer's `irr_at` and the hits' bounce begin with `mover_light`
//! (shaders/mover_lookup.wgsl), and the near trace defers mover pixels to it (`mover_index`). The probes also keep the
//! lights' shadow factors, which hits on their mover read (light_vis.wgsl, `mover_factors`). Passes that read
//! neither see the stubs (lookup.wgsl). Which movers are read, and by what, comes back in stamps (`apply_marks`): it
//! sets how often each updates (`schedule`).

/// lookup.wgsl's mover lookups without mover probes; passes that bind the mover probes swap in shaders/mover_lookup.wgsl.
pub const MOVER_STUB: &str = "\
const MV_FIND: i32 = -2;\n\
struct MoverE { e: vec3f, w: f32 }\n\
fn mover_light(p: vec3f, n: vec3f, on: i32, known: bool) -> MoverE { return MoverE(vec3f(0.), 0.); }\n\
fn hit_mover(f: FieldAt, p: vec3f) -> i32 { return -1; }\n\
fn mover_factors(m: i32, p: vec3f, n: vec3f) -> Words { g_pf_ok = false; return Words(); }\n";

use bevy::math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Bounds, MoverDef, Pose, ProbeConfig, Scene, SceneTime};
use crate::snapper::{place_level, Grid, Level};

pub const MAXM: usize = 8;
/// mover cascade levels (the top one merges into the world level above it)
pub const MAXL: usize = 4;
/// slowest LOD update period of a mover level: every 2^MAX_LOD frames (the world's longest period, lod.rs)
const MAX_LOD: u32 = 5;
/// log2 of how much slower a mover nothing reads updates
const UNREAD: i32 = 3;

/// The texels of mover_common.wgsl `mv_due` in blocks of whole workgroups, `count` of them, `wide` workgroups each: `at`
/// the first block's texel (over all levels), `step` from one block to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    mover: u32,
    at: u32,
    step: u32,
    wide: u32,
    count: u32,
}

/// Those of one mover's probes `of` (numbers in the level `lv`: MoverU.lv) that update every 2^e frames.
fn due_run(lv: [u32; 4], of: std::ops::Range<u32>, mover: u32, e: u32, frame: u32) -> Option<Run> {
    let [_, _, first, r] = lv;
    let block = (r * r).max(64);
    let (from, to) = (of.start * r * r / block, (of.end * r * r).div_ceil(block));
    let from = from + (from.wrapping_add(frame).wrapping_neg() & ((1 << e) - 1));
    (from < to).then(|| Run { mover, at: first + from * block, step: block << e, wide: block / 64, count: (to - from).div_ceil(1 << e) })
}

impl Run {
    fn groups(&self) -> u32 {
        self.wide * self.count
    }
    /// It has every texel of its mover's level, `r` among them.
    fn holds(&self, r: &Run) -> bool {
        self.mover == r.mover && self.step == self.wide * 64 && (self.at..self.at + self.step * self.count).contains(&r.at)
    }
}

/// mover_casc.wgsl `Runs`: this frame's, then last frame's to copy, but for the levels that update whole.
fn runs_uniform(due: &[Run], last: &[Run]) -> (RunsUniform, u32) {
    let mut u = RunsUniform::zeroed();
    let mut groups = 0;
    let copies = last.iter().filter(|l| !due.iter().any(|r| r.holds(l)));
    for (i, (r, copy)) in due.iter().map(|r| (r, 0)).chain(copies.map(|r| (r, 1 << 31))).enumerate() {
        u.h[0] += 1;
        u.r[i] = [groups, r.at, r.step, r.wide | r.mover << 8 | copy];
        groups += r.groups();
    }
    u.h[1] = groups;
    (u, groups)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RunsUniform {
    h: [u32; 4],
    r: [[u32; 4]; 2 * MAXM * MAXL],
}

/// Mirrors `MoverU` in shaders/mover_common.wgsl (group 0, binding 11).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MoverUniform {
    pos: [[f32; 4]; MAXM],
    rot: [[[f32; 4]; 3]; MAXM],
    grid: [[f32; 4]; MAXM * MAXL],
    dims: [[i32; 4]; MAXM * MAXL],
    info: [[i32; 4]; MAXM],
    a: [u32; 4],
    b: [f32; 4],
    c: [u32; 4],
    lv: [[u32; 4]; MAXL],
    /// first vec4 of the probes' local pos / normal in g_pn, first probe of their irradiance in g_irr
    off: [u32; 4],
}

/// CPU result of placement (built with the probes, consumed by `MoverGpu::new`).
pub struct MoverInit {
    pub names: Vec<&'static str>,
    pub mats: Vec<f32>,
    /// pose functions of the movers with probes, in mover order
    pub poses: Vec<fn(&SceneTime) -> Pose>,
    /// per mover, per level: (grid min, spacing), (dims, cell offset)
    pub grids: Vec<Vec<([f32; 4], [i32; 4])>>,
    pub cells: Vec<i32>,
    /// 2 per probe, level-major (all movers' level 0 first): local pos (w = mover), local normal (w = level)
    pub loc: Vec<[f32; 4]>,
    /// per level: (first probe, probe count)
    pub levels: Vec<(u32, u32)>,
    pub place_ms: f64,
}

impl MoverInit {
    pub fn probes(&self) -> u32 {
        (self.loc.len() / 2) as u32
    }
    /// level-0 probes (the ones pixels read)
    pub fn probes0(&self) -> u32 {
        self.levels.first().map_or(0, |l| l.1)
    }
}

/// `place`'s probes and the version of what snaps them (snapper.rs place_level, `FieldLib::sample`): any change to what
/// they give changes it.
const PLACED: &str = "mover probes 1";

/// For `levels_from`: the levels' probe numbers, then all levels' probes, number by number: the cell, position and normal.
fn levels_bytes(levels: &[Level]) -> Vec<u8> {
    let cells = levels.iter().flat_map(|l| l.index.iter().enumerate().filter(|c| *c.1 >= 0).map(|c| c.0 as u32));
    let vec = |of: fn(&Level) -> &Vec<Vec3>, c: usize| levels.iter().flat_map(move |l| of(l).iter().map(move |v| v[c].to_bits()));
    let head = levels.iter().map(|l| l.n() as u32);
    head.chain(cells).chain((0..3).flat_map(|c| vec(|l| &l.pos, c))).chain((0..3).flat_map(|c| vec(|l| &l.nrm, c))).flat_map(u32::to_le_bytes).collect()
}

/// The levels on `grids` that `levels_bytes` made these of.
fn levels_from(grids: &[Grid], b: &[u8]) -> Option<Vec<Level>> {
    let w: Vec<u32> = b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let (head, w) = w.split_at_checked(grids.len())?;
    let n = head.iter().map(|&n| n as usize).sum::<usize>();
    if b.len() != 4 * (head.len() + 7 * n) {
        return None;
    }
    let v = |i: usize, k: usize| Vec3::from_array([0, 1, 2].map(|c| f32::from_bits(w[(i + c) * n + k])));
    let mut at = 0;
    let level = |(g, &m): (&Grid, &u32)| {
        let ks = at..at + m as usize;
        at = ks.end;
        let mut index = vec![-1; g.dims.element_product() as usize];
        for (i, k) in ks.clone().enumerate() {
            *index.get_mut(w[k] as usize)? = i as i32;
        }
        let dims = g.dims.to_array().map(|d| d as usize);
        Some(Level { s: g.s, dims, index, pos: ks.clone().map(|k| v(1, k)).collect(), nrm: ks.map(|k| v(4, k)).collect(), min: g.min })
    };
    grids.iter().zip(head).map(level).collect()
}

/// Place each probe-carrying mover's cascade-0 probes in its local frame.
/// `extra` = mesh movers' (mover index, local sdf, local bounds) from the SDF provider.
/// `nl` = world cascade levels: movers get levels 0..min(nl - 1, MAXL), the top one merging into the world level above.
/// `geometry` (sdf.rs `ClipPlan::hash_geometry`) names the probes the web page has stored (stored.rs); `pause` is awaited
/// between slices of the work.
pub async fn place(scene: &Scene, extra: &[crate::sdf::MoverSdf], geometry: Option<blake3::Hash>, nl: usize, pause: &impl AsyncFn()) -> MoverInit {
    let t0 = bevy::platform::time::Instant::now();
    let mut out = MoverInit { names: vec![], mats: vec![], poses: vec![], grids: vec![], cells: vec![], loc: vec![], levels: vec![], place_ms: 0.0 };
    type Sdf = std::sync::Arc<dyn Fn(Vec3) -> f32 + Send + Sync>;
    let list: Vec<(&MoverDef, Sdf, Bounds)> = scene
        .movers
        .iter()
        .enumerate()
        .filter(|(_, m)| m.probes)
        .filter_map(|(i, m)| match (extra.iter().find(|e| e.0 == i), m.sdf, m.bounds) {
            (Some(e), _, _) => Some((m, e.1.clone(), m.bounds.unwrap_or(e.2))),
            (None, Some(f), Some(b)) => Some((m, std::sync::Arc::new(f) as Sdf, b)),
            _ => None,
        })
        .take(MAXM)
        .collect();
    if list.is_empty() {
        return out;
    }
    let nlv = nl.saturating_sub(1).clamp(1, MAXL);
    // level-major: each mover's grid at the level
    let mut grids = vec![];
    for j in 0..nlv {
        for (m, _, b) in &list {
            let s = m.s0.unwrap_or(scene.probes.s0);
            let sj = s * (1 << j) as f32;
            // grid padded by one level-0 cell, aligned to the level's spacing
            let lo = ((b.min - s) / sj + 1e-6).floor();
            let hi = ((b.min + b.size + s) / sj - 1e-6).ceil();
            grids.push(Grid { min: lo * sj, dims: (hi - lo).as_ivec3(), s: sj });
        }
    }
    let offset = |m: &MoverDef| m.offset.unwrap_or(0.02);
    // (a mover whose field is code has no name)
    let named = geometry.filter(|_| list.iter().all(|(m, ..)| extra.iter().any(|e| std::ptr::eq(&scene.movers[e.0], *m))));
    let name = named.map(|g| {
        let grids: Vec<f32> = grids.iter().flat_map(|g| [g.min.x, g.min.y, g.min.z, g.s].into_iter().chain(g.dims.to_array().map(|d| d as f32))).collect();
        let index: Vec<u32> = list.iter().map(|(m, ..)| scene.movers.iter().position(|x| std::ptr::eq(x, *m)).unwrap() as u32).collect();
        let offsets: Vec<f32> = list.iter().map(|(m, ..)| offset(m)).collect();
        crate::stored::Name::new(PLACED).hash(&g).u32s(&[list.len() as u32, nlv as u32]).u32s(&index).f32s(&offsets).f32s(&grids)
    });
    let levels = crate::stored::or(
        "movers' probes",
        name,
        async |b| levels_from(&grids, b),
        async || {
            crate::job::in_slices(pause, async |pace| {
                let mut v = vec![];
                for (g, (m, f, _)) in grids.iter().zip(list.iter().cycle()) {
                    let cfg = ProbeConfig { s0: g.s, levels: 1, offset: offset(m), ..Default::default() };
                    v.push(place_level(&**f, g, &cfg, &pace).await);
                }
                v
            })
            .await
        },
        |l| levels_bytes(l),
    )
    .await;
    out.names = list.iter().map(|l| l.0.name).collect();
    out.mats = list.iter().map(|l| l.0.mat).collect();
    out.poses = list.iter().map(|l| l.0.pose).collect();
    out.grids = vec![vec![]; list.len()];
    for (j, level) in levels.chunks(list.len()).enumerate() {
        let first = (out.loc.len() / 2) as u32;
        for (i, lv) in level.iter().enumerate() {
            let base = (out.loc.len() / 2) as i32;
            let cell_off = out.cells.len() as i32;
            out.cells.extend(lv.index.iter().map(|&k| if k < 0 { -1 } else { k + base }));
            for (p, n) in lv.pos.iter().zip(&lv.nrm) {
                out.loc.push([p.x, p.y, p.z, i as f32]);
                out.loc.push([n.x, n.y, n.z, j as f32]);
            }
            let d = lv.dims.map(|v| v as i32);
            out.grids[i].push(([lv.min.x, lv.min.y, lv.min.z, lv.s], [d[0], d[1], d[2], cell_off]));
        }
        out.levels.push((first, (out.loc.len() / 2) as u32 - first));
    }
    out.place_ms = t0.elapsed().as_secs_f64() * 1e3;
    if !out.names.is_empty() {
        println!("mover probes per level: {:?} ({:.1} ms)", out.levels.iter().map(|l| l.1).collect::<Vec<_>>(), out.place_ms);
    }
    out
}

/// GPU side. Mover probes share the world probes' arrays: local pos / normal follow them in g_pn, irradiance (every
/// level's probes, written for the level each mover is read at) follows theirs in g_irr (the solver allocates both from
/// `pn_at` / `irr_at`).
pub struct MoverGpu {
    pub u: wgpu::Buffer,
    /// 8 vec4 per probe (slot 0 = world pos, w = mover): also the overlay's position source
    pub link: wgpu::Buffer,
    /// radiance, two halves of `texels`: the cascade writes half `cur` and reads the level above (and history) from the other
    /// (as they stood after the last frame but for that frame's updates, which the cascade copies: `due`, `last`)
    rad: wgpu::Buffer,
    cur: usize,
    runs_u: wgpu::Buffer,
    /// the texels this frame updates, and those that the last frame encoded did; the workgroups of both
    now: Vec<Run>,
    last: Vec<Run>,
    groups: u32,
    /// this frame's passes are encoded: the next one writes the other half
    ran: std::sync::atomic::AtomicBool,
    /// per mover: the level its probes were last integrated at
    level: Vec<i32>,
    /// per mover and level: its probes, by number in the level
    of: Vec<[std::ops::Range<u32>; MAXL]>,
    /// radiance texels, all levels
    pub texels: u32,
    /// level-0 probes (the overlay)
    pub m: u32,
    /// probes of all levels
    m_all: u32,
    uni: MoverUniform,
    poses: Vec<fn(&SceneTime) -> Pose>,
    /// per mover: local bounding sphere (centre, radius) of its probes
    spheres: Vec<(Vec3, f32)>,
    /// per mover: the LOD frames its probes were last read for a pixel and at a hit (apply_marks), and the newest stamp
    read: Vec<[u32; 2]>,
    newest: u32,
    /// per mover: the finest level whose radiance is current (the levels below it are not traced)
    fine: Vec<i32>,
    /// per mover: the levels below this one are being brought in, for so many frames more
    bring: Vec<(i32, i32)>,
    /// per mover and level: radiance texels; and those traced this frame, all movers (schedule)
    tex_n: Vec<[u64; MAXL]>,
    pub due: u64,
    /// the most texels that can trace this frame, for the scratch their hits take
    most: u64,
    last_key: Option<Vec<i32>>,
    pub active: bool,
    passes: Option<Passes>,
}

struct Passes {
    link_pipe: Pipe<wgpu::ComputePipeline>,
    casc_pipe: Pipe<wgpu::ComputePipeline>,
    irr_pipe: Pipe<wgpu::ComputePipeline>,
    link_bg: wgpu::BindGroup,
    casc_bg: wgpu::BindGroup,
    hit_bg: wgpu::BindGroup,
    irr_bg: wgpu::BindGroup,
}

impl MoverGpu {
    pub fn new(device: &wgpu::Device, init: Option<&MoverInit>, r0: u32, pn_at: u32, irr_at: u32) -> Self {
        let empty = MoverInit { names: vec![], mats: vec![], poses: vec![], grids: vec![], cells: vec![-1], loc: vec![], levels: vec![], place_ms: 0.0 };
        let mi = init.unwrap_or(&empty);
        let (m, m_all) = (mi.probes0(), mi.probes());
        let mut uni = MoverUniform::zeroed();
        for (i, gl) in mi.grids.iter().enumerate() {
            for (j, g) in gl.iter().enumerate() {
                uni.grid[i * MAXL + j] = g.0;
                uni.dims[i * MAXL + j] = g.1;
            }
            uni.info[i] = [0, 1, 0, 0];
            uni.pos[i][3] = mi.mats[i];
        }
        let spheres = mi
            .grids
            .iter()
            .map(|gl| {
                let (g, d) = gl[0];
                let size = Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32) * g[3];
                (Vec3::new(g[0], g[1], g[2]) + size * 0.5, size.length() * 0.5)
            })
            .collect::<Vec<_>>();
        // level j: r = r0 * 2^j directions per side (the world cascade's), radiance texels from rad_base
        let mut rad_n = 0u64;
        let mut tex_n = vec![[0u64; MAXL]; spheres.len()];
        let mut of = vec![[const { 0..0 }; MAXL]; spheres.len()];
        for (j, &(first, count)) in mi.levels.iter().enumerate() {
            let r = r0 << j;
            uni.lv[j] = [first, count, rad_n as u32, r];
            // (levels start on whole workgroups of mover_casc.wgsl, so one never holds two levels' probes)
            rad_n = (rad_n + count as u64 * (r * r) as u64).next_multiple_of(64);
            for k in 0..count {
                let m = mi.loc[2 * (first + k) as usize][3] as usize;
                tex_n[m][j] += (r * r) as u64;
                let o: &mut std::ops::Range<u32> = &mut of[m][j];
                *o = if o.is_empty() { k } else { o.start }..k + 1;
            }
        }
        uni.a = [mi.grids.len() as u32, 0, 0, 0];
        uni.c = [1, r0, mi.levels.len() as u32, m_all];
        uni.off = [pn_at, irr_at, 0, 0];
        let n = m_all.max(1) as u64;
        Self {
            u: uniform_init(device, "mover u", &uni),
            link: storage_zeroed(device, "mover link", n * 8 * 16),
            rad: storage_zeroed(device, "mover rad", 2 * rad_n.max(1) * 16),
            cur: 0,
            runs_u: uniform_init(device, "mover runs", &RunsUniform::zeroed()),
            now: vec![],
            last: vec![],
            groups: 0,
            ran: false.into(),
            level: vec![-1; spheres.len()],
            of,
            texels: rad_n as u32,
            m,
            m_all,
            uni,
            poses: mi.poses.clone(),
            read: vec![[0; 2]; spheres.len()],
            newest: 0,
            tex_n,
            due: 0,
            most: 0,
            fine: vec![MAXL as i32; spheres.len()],
            bring: vec![(0, 0); spheres.len()],
            spheres,
            last_key: None,
            active: false,
            passes: None,
        }
    }

    /// Pipelines (need the solver prelude and group-0 layout).
    /// `irr`: the probe irradiance buffer (g_irr), which the mover irradiance pass writes from `off[1]`
    pub fn build_passes(&mut self, device: &wgpu::Device, prelude: &crate::solver::Prelude, g0_layout: &wgpu::BindGroupLayout, irr: &wgpu::Buffer, hit: &crate::solver::HitPass) {
        let l1 = layout(device, "mover link g1", &[storage_entry(0, false)]);
        let l2 = layout(device, "mover irr g1", &[storage_entry(0, true), storage_entry(1, false)]);
        let l3 = layout(device, "mover casc g1", &[storage_entry(0, true), storage_entry(1, false), storage_entry(2, false), dyn_uniform_entry(3, crate::solver::DISP_BYTES), uniform_entry(4)]);
        let mk = |label: &str, file: &'static str, l: &wgpu::BindGroupLayout| {
            let p = prelude.clone();
            compute_pipeline(device, label, move || {
                let put = if file == "mover_casc.wgsl" { src("hit_put.wgsl") } else { "".into() };
                format!("{}\n{}\n{put}\n{}", p.text().replace(MOVER_STUB, &src("mover_lookup.wgsl")), src("hit.wgsl"), src(file))
            }, &[g0_layout, l])
        };
        // (made in a scene without movers too: they are the same in every scene, so the next one finds them there)
        let (link_pipe, casc_pipe, irr_pipe) = (mk("mover link", "mover_link.wgsl", &l1), mk("mover cascade", "mover_casc.wgsl", &l3), mk("mover irradiance", "mover_irr.wgsl", &l2));
        if self.m == 0 {
            return;
        }
        self.passes = Some(Passes {
            link_pipe,
            casc_pipe,
            irr_pipe,
            link_bg: bind_group(device, "mover link", &l1, &[self.link.as_entire_binding()]),
            casc_bg: bind_group(device, "mover casc", &l3, &[self.link.as_entire_binding(), self.rad.as_entire_binding(), hit.work(), hit.chunk_binding(), self.runs_u.as_entire_binding()]),
            hit_bg: hit.bind(device, &self.rad),
            irr_bg: bind_group(device, "mover irr", &l2, &[self.rad.as_entire_binding(), irr.as_entire_binding()]),
        });
    }

    /// probes of all levels
    pub fn probes(&self) -> u32 {
        self.m_all
    }

    /// the most workgroups that a frame's cascade can take: every texel's update, and as many copies
    pub fn most_groups(&self) -> u32 {
        let whole = |(i, j): (usize, usize)| due_run(self.uni.lv[j], self.of[i][j].clone(), i as u32, 0, 0).map_or(0, |r| r.groups());
        2 * (0..self.of.len()).flat_map(|i| (0..MAXL).map(move |j| (i, j))).map(whole).sum::<u32>()
    }

    /// Poses + pass parameters for this frame. `on` = state.moverProbes; contact = moverContact (m, 0 = off).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&mut self, uploads: &mut crate::gpu_util::Uploads, t: &SceneTime, on: bool, bounce: bool, temporal: f32, contact: f32) {
        self.active = on && self.m > 0;
        if !self.active {
            self.last_key = None;
            self.uni.a[1] = 0;
            uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
            return;
        }
        let mut key = vec![bounce as i32, t.light_on as i32];
        let mut moved = 0u32;
        for (i, pose) in self.poses.iter().enumerate() {
            let p = pose(t);
            let pos = [p.pos.x, p.pos.y, p.pos.z, self.uni.pos[i][3]];
            let c: Mat3 = p.rot;
            let rot = [c.x_axis.extend(0.0).to_array(), c.y_axis.extend(0.0).to_array(), c.z_axis.extend(0.0).to_array()];
            moved |= ((self.uni.pos[i] != pos || self.uni.rot[i] != rot || self.uni.info[i][1] != p.on as i32) as u32) << i;
            (self.uni.pos[i], self.uni.rot[i]) = (pos, rot);
            self.uni.info[i][1] = p.on as i32;
            key.push(p.on as i32);
        }
        let fresh = self.last_key.as_ref() != Some(&key);
        if fresh {
            self.fine.fill(MAXL as i32);
        }
        if std::mem::take(self.ran.get_mut()) {
            self.cur ^= 1;
            self.last = std::mem::take(&mut self.now);
            for (at, info) in self.level.iter_mut().zip(&self.uni.info) {
                *at = if info[1] != 0 { info[0].min(self.uni.c[2] as i32 - 1) } else { -1 };
            }
        }
        self.uni.off[2] = self.cur as u32 * self.texels;
        self.uni.off[3] = (self.cur ^ 1) as u32 * self.texels;
        self.last_key = Some(key);
        self.uni.a[1] = 1;
        self.uni.a[2] = (contact > 0.0) as u32;
        self.uni.a[3] = moved;
        self.uni.b = [if contact > 0.0 { contact } else { 0.25 }, temporal.clamp(0.0, 0.98), fresh as u32 as f32, 0.0];
        uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// Fold in the read-back stamps (common.wgsl mv_mark_at: per mover the last LOD frames its probes were read for a
    /// pixel and at a hit); `newest`: the newest stamp read back.
    pub fn apply_marks(&mut self, marks: &[u32], newest: u32) {
        self.newest = newest;
        for (r, m) in self.read.iter_mut().zip(marks.chunks(2)) {
            *r = [r[0].max(m[0]), r[1].max(m[1])];
        }
    }

    /// How often each mover's probes update (call every frame, after `prepare`).
    /// Camera-relative LOD as the world's (lod.rs): `lod_r` is the distance where the world's level-0 spacing `s0`
    /// projects to lodPx pixels (None: LOD off), so a mover's level-0 spacing s does at R = lod_r · s / s0. At a
    /// distance d from its bounding sphere the world serves a pixel from level L = ceil(log2(d / R)) (info.x = L, at
    /// most MAX_LOD). The mover is read at its level min(L, top) (mover_common.wgsl mv_lv): the levels below it are
    /// neither traced nor read, and the levels from it up update every 2^(max(j, L) + z) frames (info.z = z). A mover
    /// whose read level drops below the finest level it kept current (none on its first frame, or after a switch of the
    /// lights) updates the levels in between at once, without history, for as many frames as levels, each reading the one
    /// above of the frame before (info.w: the finest level current; 0: none to bring in).
    /// z: 0 where pixels read the mover's probes within HOLD frames, 1 where only ray hits did, UNREAD where nothing
    /// did (a mover behind a wall stays near current, for when it comes into view); then as much more for all of them
    /// as keeps the texels traced per frame within `budget`, however many movers there are.
    pub fn schedule(&mut self, uploads: &mut crate::gpu_util::Uploads, eye: Vec3, lod: Option<(f32, f32)>, budget: u64) {
        (self.due, self.most) = (0, 0);
        if !self.active {
            return;
        }
        let top = self.uni.c[2] as i32 - 1;
        let mut texels: Vec<(i32, usize, usize)> = vec![]; // (period's log2, mover, level) per mover level traced
        let mut now = vec![]; // (mover, level): those traced whole
        let mut whole = 0u32;
        for (i, &(c, r)) in self.spheres.iter().enumerate() {
            let p = Vec3::from_slice(&self.uni.pos[i][..3]);
            let rot = Mat3::from_cols(Vec3::from_slice(&self.uni.rot[i][0][..3]), Vec3::from_slice(&self.uni.rot[i][1][..3]), Vec3::from_slice(&self.uni.rot[i][2][..3]));
            let d = p + rot * c - eye;
            let l = lod.map_or(0, |(lod_r, s0)| {
                let range = lod_r * self.uni.grid[i * MAXL][3] / s0;
                ((d.length() - r).max(0.0) / range).log2().ceil().clamp(0.0, MAX_LOD as f32) as i32
            });
            let read = l.min(top);
            let is_read = |s: u32| self.newest == 0 || s + crate::lod::HOLD > self.newest;
            let z = match self.read[i] {
                [px, _] if is_read(px) => 0,
                [_, hit] if is_read(hit) => 1,
                _ => UNREAD,
            };
            if read < self.fine[i] {
                self.bring[i] = (self.fine[i], self.fine[i].min(top + 1) - read);
            }
            self.fine[i] = read;
            let bring = if self.bring[i].1 > 0 { self.bring[i].0 } else { 0 };
            self.bring[i].1 -= (self.bring[i].1 > 0) as i32;
            self.uni.info[i] = [l, self.uni.info[i][1], z, bring];
            if self.uni.info[i][1] == 0 {
                continue;
            }
            whole |= ((read != self.level[i]) as u32) << i;
            for j in read..=top {
                if j < bring {
                    now.push((i, j as usize));
                } else {
                    texels.push((j.max(l) + z, i, j as usize));
                }
            }
        }
        let total = |z: i32| texels.iter().map(|&(e, i, j)| self.tex_n[i][j] >> (e + z)).sum::<u64>();
        let z = (0..MAX_LOD as i32).find(|&z| total(z) <= budget).unwrap_or(MAX_LOD as i32);
        for info in &mut self.uni.info[..self.spheres.len()] {
            info[2] += z;
        }
        self.due = now.iter().map(|&(i, j)| self.tex_n[i][j]).sum::<u64>() + total(z);
        self.uni.c[0] = self.uni.c[0].wrapping_add(1);
        self.uni.b[3] = whole as f32;
        let all = now.iter().map(|&(i, j)| (0, i, j)).chain(texels.iter().map(|&(e, i, j)| (e + z, i, j)));
        self.now = all.filter_map(|(e, i, j)| due_run(self.uni.lv[j], self.of[i][j].clone(), i as u32, e as u32, self.uni.c[0])).collect();
        self.most = self.now.iter().map(|r| r.groups() as u64 * 64).sum();
        let runs;
        (runs, self.groups) = runs_uniform(&self.now, &self.last);
        uploads.write_buffer(&self.runs_u, 0, bytemuck::bytes_of(&runs));
        uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// `g0` = group 0 with everything real; `g0_irr` = the same with a dummy in place of the irradiance (written here).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup, g0_irr: &wgpu::BindGroup, hit: &crate::solver::HitPass) {
        let (Some(p), true) = (&self.passes, self.active) else { return };
        let (Some(words), Some(link_pipe), Some(casc_pipe), Some(shade), Some(irr_pipe)) = (hit.words.pipe(), p.link_pipe.get(), p.casc_pipe.get(), hit.pipe.get(), p.irr_pipe.get()) else { return };
        // (one workgroup at least: the first chunk brings the links)
        for (rays, at) in hit.chunks(self.groups.max(1) * 64, self.most) {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("movers"), timestamp_writes: timer.writes("movers") });
            hit.start(&mut pass, &words);
            pass.set_bind_group(0, g0, &[]);
            if at == 0 {
                pass.set_pipeline(&link_pipe);
                pass.set_bind_group(1, &p.link_bg, &[]);
                dispatch_1d(&mut pass, self.m_all);
            }
            pass.set_pipeline(&casc_pipe);
            pass.set_bind_group(1, &p.casc_bg, &[at]);
            dispatch_1d(&mut pass, rays);
            drop(pass);
            hit.shade(enc, timer, "movers hits", &shade, g0, &p.hit_bg);
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("movers irr"), timestamp_writes: timer.writes("movers irr") });
        pass.set_pipeline(&irr_pipe);
        pass.set_bind_group(0, g0_irr, &[]);
        pass.set_bind_group(1, &p.irr_bg, &[]);
        dispatch_1d(&mut pass, self.m_all);
        self.ran.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placed_levels_come_back() {
        let ball = |p: Vec3| p.length() - 1.0;
        let grids = [0.25, 0.5].map(|s| Grid::new(&Bounds { min: Vec3::splat(-1.5), size: Vec3::splat(3.0) }, s));
        let levels = grids.map(|g| crate::job::now(place_level(&ball as &crate::snapper::SdfFn, &g, &ProbeConfig { s0: g.s, levels: 1, ..Default::default() }, &crate::job::Pace::free())));
        assert!(levels.iter().all(|l| l.n() > 0));
        let bytes = levels_bytes(&levels);
        for (a, b) in levels.iter().zip(levels_from(&grids, &bytes).unwrap()) {
            assert!((a.s, a.dims, a.min) == (b.s, b.dims, b.min) && a.index == b.index && a.pos == b.pos && a.nrm == b.nrm);
        }
        assert!(levels_from(&grids, &bytes[4..]).is_none());
    }

    /// The texels that the cascade's threads visit are those of mv_due, each once, and with the copies each frame's half
    /// of the radiance has every texel's newest value, also after frames that were not encoded.
    #[test]
    fn runs_visit_what_is_due_and_leave_no_stale_half() {
        // two movers' probes per level, as MoverGpu::new lays them out (r0 = 4)
        let count = [[37u32, 90], [11, 23], [3, 7], [1, 2]];
        let (mut lv, mut n) = ([[0u32; 4]; MAXL], 0);
        for j in 0..MAXL {
            let r = 4 << j;
            lv[j] = [0, count[j][0] + count[j][1], n, r];
            n = (n + (count[j][0] + count[j][1]) * r * r).next_multiple_of(64);
        }
        let of = |i: usize, j: usize| if i == 0 { 0..count[j][0] } else { count[j][0]..count[j][0] + count[j][1] };
        let (mut half, mut truth) = ([vec![0u32; n as usize], vec![0u32; n as usize]], vec![0u32; n as usize]);
        let (mut cur, mut now, mut last, mut ran) = (0, vec![], vec![], false);
        for frame in 1..400u32 {
            if std::mem::take(&mut ran) {
                cur ^= 1;
                last = std::mem::take(&mut now);
            }
            // the periods change now and then, a mover's finest level is not always read, and it is off for a while
            let e = |i: usize, j: usize| (j as u32 + (frame / 50 + i as u32) % 4) * (frame % 97 > 2) as u32;
            let read = |i: usize, j: usize| j >= (frame as usize / 70 + i) % 3 && !(i == 1 && (100..140).contains(&frame));
            let movers = || (0..2).flat_map(|i| (0..MAXL).map(move |j| (i, j))).filter(|&(i, j)| read(i, j));
            now = movers().filter_map(|(i, j)| due_run(lv[j], of(i, j), i as u32, e(i, j), frame)).collect::<Vec<_>>();
            // mover_common.wgsl mv_due
            let owner = |t: u32| {
                let j = (0..MAXL).rev().find(|&j| t >= lv[j][2]).unwrap();
                let k = (t - lv[j][2]) / (lv[j][3] * lv[j][3]);
                (0..2).find(|&i| of(i, j).contains(&k)).map(|i| (i, j))
            };
            let due = |t: u32| owner(t).is_some_and(|(i, j)| read(i, j) && ((t - lv[j][2]) / (lv[j][3] * lv[j][3]).max(64)).wrapping_add(frame) % (1 << e(i, j)) == 0);
            if frame % 11 == 0 {
                continue; // not encoded
            }
            let (u, groups) = runs_uniform(&now, &last);
            let whole = |(i, j): (usize, usize)| due_run(lv[j], of(i, j), i as u32, 0, 0).unwrap().groups();
            assert!(groups <= 2 * (0..2).flat_map(|i| (0..MAXL).map(move |j| (i, j))).map(whole).sum::<u32>());
            let mut seen = vec![0; n as usize];
            for wg in 0..groups {
                let run = u.r[..u.h[0] as usize].iter().rfind(|r| r[0] <= wg).unwrap();
                let (at, wide) = (wg - run[0], run[3] & 255);
                for x in 0..64 {
                    let t = run[1] + at / wide * run[2] + at % wide * 64 + x;
                    if t >= n || owner(t).is_none_or(|(i, _)| i as u32 != run[3] >> 8 & 255) {
                        continue;
                    }
                    if run[3] >> 31 == 1 {
                        if !due(t) {
                            half[cur][t as usize] = half[cur ^ 1][t as usize];
                        }
                    } else {
                        assert!(due(t));
                        seen[t as usize] += 1;
                        half[cur][t as usize] = frame;
                        truth[t as usize] = frame;
                    }
                }
            }
            assert!((0..n).all(|t| seen[t as usize] == due(t) as u32), "frame {frame}");
            assert!(half[cur] == truth, "frame {frame}");
            ran = true;
        }
    }
}
