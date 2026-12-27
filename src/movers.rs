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
fn hit_mover(f: FieldAt) -> i32 { return -1; }\n\
fn mover_factors(m: i32, p: vec3f, n: vec3f) -> Words { g_pf_ok = false; return Words(); }\n";

use bevy::math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Bounds, MoverDef, Pose, ProbeConfig, Scene, SceneTime};
use crate::snapper::{place_level, Grid};

pub const MAXM: usize = 8;
/// mover cascade levels (the top one merges into the world level above it)
pub const MAXL: usize = 4;
/// slowest LOD update period of a mover level: every 2^MAX_LOD frames (the world's longest period, lod.rs)
const MAX_LOD: u32 = 5;
/// log2 of how much slower a mover nothing reads updates
const UNREAD: i32 = 3;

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

/// Place each probe-carrying mover's cascade-0 probes in its local frame.
/// `extra` = mesh movers' (mover index, local sdf, local bounds) from the SDF provider.
/// `nl` = world cascade levels: movers get levels 0..min(nl - 1, MAXL), the top one merging into the world level above.
pub async fn place(scene: &Scene, extra: &[crate::sdf::MoverSdf], nl: usize, pace: &crate::job::Pace) -> MoverInit {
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
    let nlv = nl.saturating_sub(1).clamp(1, MAXL);
    out.grids = vec![vec![]; list.len()];
    for j in 0..nlv {
        let first = (out.loc.len() / 2) as u32;
        for (i, (m, f, b)) in list.iter().enumerate() {
            let s = m.s0.unwrap_or(scene.probes.s0);
            let sj = s * (1 << j) as f32;
            // grid padded by one level-0 cell, aligned to the level's spacing
            let min = ((b.min - s) / sj + 1e-6).floor() * sj;
            let max = ((b.min + b.size + s) / sj - 1e-6).ceil() * sj;
            let gb = Bounds { min, size: max - min };
            let cfg = ProbeConfig { s0: sj, levels: 1, offset: m.offset.unwrap_or(0.02), ..Default::default() };
            let lv = place_level(&**f, &Grid::new(&gb, sj), &cfg, pace).await;
            let base = (out.loc.len() / 2) as i32;
            let cell_off = out.cells.len() as i32;
            out.cells.extend(lv.index.iter().map(|&k| if k < 0 { -1 } else { k + base }));
            for (p, n) in lv.pos.iter().zip(&lv.nrm) {
                out.loc.push([p.x, p.y, p.z, i as f32]);
                out.loc.push([n.x, n.y, n.z, j as f32]);
            }
            let d = lv.dims.map(|v| v as i32);
            out.grids[i].push(([min.x, min.y, min.z, sj], [d[0], d[1], d[2], cell_off]));
            if j == 0 {
                out.names.push(m.name);
                out.mats.push(m.mat);
                out.poses.push(m.pose);
            }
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
    rad: wgpu::Buffer,
    cur: usize,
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
        for (j, &(first, count)) in mi.levels.iter().enumerate() {
            let r = r0 << j;
            uni.lv[j] = [first, count, rad_n as u32, r];
            // (levels start on whole workgroups of mover_casc.wgsl, so one never holds two levels' probes)
            rad_n = (rad_n + count as u64 * (r * r) as u64).next_multiple_of(64);
            for k in first..first + count {
                tex_n[mi.loc[2 * k as usize][3] as usize][j] += (r * r) as u64;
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
        if self.m == 0 {
            return;
        }
        let l1 = layout(device, "mover link g1", &[storage_entry(0, false)]);
        let l2 = layout(device, "mover irr g1", &[storage_entry(0, true), storage_entry(1, false)]);
        let l3 = layout(device, "mover casc g1", &[storage_entry(0, true), storage_entry(1, false), storage_entry(2, false), dyn_uniform_entry(3, crate::solver::DISP_BYTES)]);
        let mk = |label: &str, file: &'static str, l: &wgpu::BindGroupLayout| {
            let p = prelude.clone();
            compute_pipeline(device, label, move || {
                let put = if file == "mover_casc.wgsl" { src("hit_put.wgsl") } else { "".into() };
                format!("{}\n{}\n{put}\n{}", p.text().replace(MOVER_STUB, &src("mover_lookup.wgsl")), src("hit.wgsl"), src(file))
            }, &[g0_layout, l])
        };
        self.passes = Some(Passes {
            link_pipe: mk("mover link", "mover_link.wgsl", &l1),
            casc_pipe: mk("mover cascade", "mover_casc.wgsl", &l3),
            irr_pipe: mk("mover irradiance", "mover_irr.wgsl", &l2),
            link_bg: bind_group(device, "mover link", &l1, &[self.link.as_entire_binding()]),
            casc_bg: bind_group(device, "mover casc", &l3, &[self.link.as_entire_binding(), self.rad.as_entire_binding(), hit.work(), hit.chunk_binding()]),
            hit_bg: hit.bind(device, &self.rad),
            irr_bg: bind_group(device, "mover irr", &l2, &[self.rad.as_entire_binding(), irr.as_entire_binding()]),
        });
    }

    /// probes of all levels
    pub fn probes(&self) -> u32 {
        self.m_all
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
        self.cur ^= 1;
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
        let mut texels: Vec<(i32, u64, u64)> = vec![]; // (period's log2, texels, those of a group) per mover level traced
        let mut now = 0u64;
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
            for j in read..=top {
                let n = self.tex_n[i][j as usize];
                if j < bring {
                    now += n;
                } else {
                    let r = self.uni.lv[j as usize][3] as u64;
                    texels.push((j.max(l) + z, n, (r * r).max(64)));
                }
            }
        }
        let total = |z: i32| texels.iter().map(|&(e, n, _)| n >> (e + z)).sum::<u64>();
        let z = (0..MAX_LOD as i32).find(|&z| total(z) <= budget).unwrap_or(MAX_LOD as i32);
        for info in &mut self.uni.info[..self.spheres.len()] {
            info[2] += z;
        }
        self.due = now + total(z);
        // (mover_common.wgsl mv_due takes whole groups; a level's texels begin and end within one)
        self.most = now + texels.iter().map(|&(e, n, g)| n.min((n / (g << (e + z)) + 2) * g)).sum::<u64>();
        self.uni.c[0] = self.uni.c[0].wrapping_add(1);
        uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// `g0` = group 0 with everything real; `g0_irr` = the same with a dummy in place of the irradiance (written here).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup, g0_irr: &wgpu::BindGroup, hit: &crate::solver::HitPass) {
        let (Some(p), true) = (&self.passes, self.active) else { return };
        let (Some(link_pipe), Some(casc_pipe), Some(shade), Some(irr_pipe)) = (p.link_pipe.get(), p.casc_pipe.get(), hit.pipe.get(), p.irr_pipe.get()) else { return };
        for (rays, at) in hit.chunks(self.texels, self.most) {
            hit.clear(enc);
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("movers"), timestamp_writes: timer.writes("movers") });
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
    }
}
