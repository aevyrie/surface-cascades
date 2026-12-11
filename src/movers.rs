//! Mover probes: object-space cascade-0 probes attached to moving objects (`scene.movers`).
//!
//! Load: per mover with a local `sdf` + `bounds`, cascade-0 probes are snapped once in the object's LOCAL frame
//! (snapper, one level, spacing `mover.s0` or the scene's s0) on a grid padded by one cell, with a local cell grid
//! for lookups. Per frame (`moverProbes`), three compute passes after the solver update (perf label `movers`):
//! 1. link: local -> world by the pose; 8 parents by cell lookup in the finest level >= 1 kept up to date at the
//!    probe (LOD) with trilinear mass >= .1 ('vis' zeroes parents hidden from the probe);
//! 2. cascade: r0 × r0 directions in the OBJECT frame over [0, start of the parent level], misses take the parents'
//!    merged radiance; temporal blend (reset when interp/bounce/light or a mover's on-state changes);
//! 3. irradiance: cosine irradiance about the local normal + L1 SH (local frame) per probe.
//! They feed only pixels: the viewer's `irr_at` ends in `mover_irr` (shaders/mover_lookup.wgsl), and the near
//! trace defers mover pixels to it (`mover_at`). Solver passes see the identity stub (lookup.wgsl).

/// lookup.wgsl's identity mover lookup; passes that bind the mover probes swap in shaders/mover_lookup.wgsl.
pub const MOVER_STUB: &str = "fn mover_irr(p: vec3f, n: vec3f, E: vec3f) -> vec3f { return E; }\nfn mover_at(p: vec3f, n: vec3f) -> bool { return false; }\n";

use bevy::math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Bounds, MoverDef, Pose, ProbeConfig, Scene, SceneTime};
use crate::snapper::place_probes;

pub const MAXM: usize = 8;

/// Mirrors `MoverU` in shaders/mover_common.wgsl (group 0, binding 11).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MoverUniform {
    pos: [[f32; 4]; MAXM],
    rot: [[[f32; 4]; 3]; MAXM],
    grid: [[f32; 4]; MAXM],
    dims: [[i32; 4]; MAXM],
    info: [[i32; 4]; MAXM],
    a: [u32; 4],
    b: [f32; 4],
    c: [u32; 4],
}

/// CPU result of placement (built with the probes, consumed by `MoverGpu::new`).
pub struct MoverInit {
    pub names: Vec<&'static str>,
    pub mats: Vec<f32>,
    /// pose functions of the movers with probes, in mover order
    pub poses: Vec<fn(&SceneTime) -> Pose>,
    pub grids: Vec<([f32; 4], [i32; 4], i32, usize)>,
    pub cells: Vec<i32>,
    /// 2 per probe: local pos (w = mover), local normal
    pub loc: Vec<[f32; 4]>,
    pub place_ms: f64,
}

impl MoverInit {
    pub fn probes(&self) -> u32 {
        (self.loc.len() / 2) as u32
    }
}

/// Place each probe-carrying mover's cascade-0 probes in its local frame.
/// `extra` = mesh movers' (mover index, local sdf, local bounds) from the SDF provider.
pub fn place(scene: &Scene, extra: &[crate::sdf::MoverSdf]) -> MoverInit {
    let t0 = bevy::platform::time::Instant::now();
    let mut out = MoverInit { names: vec![], mats: vec![], poses: vec![], grids: vec![], cells: vec![], loc: vec![], place_ms: 0.0 };
    type Sdf = std::sync::Arc<dyn Fn(Vec3) -> f32 + Send + Sync>;
    let list: Vec<(&MoverDef, Sdf, Bounds)> = scene
        .movers
        .iter()
        .enumerate()
        .filter_map(|(i, m)| match (extra.iter().find(|e| e.0 == i), m.sdf, m.bounds) {
            (Some(e), _, _) => Some((m, e.1.clone(), m.bounds.unwrap_or(e.2))),
            (None, Some(f), Some(b)) => Some((m, std::sync::Arc::new(f) as Sdf, b)),
            _ => None,
        })
        .take(MAXM)
        .collect();
    for (i, (m, f, b)) in list.iter().enumerate() {
        let s = m.s0.unwrap_or(scene.probes.s0);
        let b = *b;
        let min = ((b.min - s) / s + 1e-6).floor() * s;
        let max = ((b.min + b.size + s) / s - 1e-6).ceil() * s;
        let gb = Bounds { min, size: max - min };
        let cfg = ProbeConfig { s0: s, levels: 1, offset: m.offset.unwrap_or(0.02), ..Default::default() };
        let lv = place_probes(&**f, &gb, &cfg).remove(0);
        let base = (out.loc.len() / 2) as i32;
        let cell_off = out.cells.len() as i32;
        out.cells.extend(lv.index.iter().map(|&k| if k < 0 { -1 } else { k + base }));
        for (p, n) in lv.pos.iter().zip(&lv.nrm) {
            out.loc.push([p.x, p.y, p.z, i as f32]);
            out.loc.push([n.x, n.y, n.z, 0.0]);
        }
        let d = lv.dims.map(|v| v as i32);
        out.grids.push(([min.x, min.y, min.z, s], [d[0], d[1], d[2], cell_off], base, lv.pos.len()));
        out.names.push(m.name);
        out.mats.push(m.mat);
        out.poses.push(m.pose);
    }
    out.place_ms = t0.elapsed().as_secs_f64() * 1e3;
    out
}

/// GPU side. Buffers bound in group 0 (uniform, cells, loc, data) are created first so the solver can bind them.
pub struct MoverGpu {
    pub u: wgpu::Buffer,
    pub cells: wgpu::Buffer,
    pub loc: wgpu::Buffer,
    pub data: wgpu::Buffer,
    /// 8 vec4 per probe (slot 0 = world pos, w = mover): also the overlay's position source
    pub link: wgpu::Buffer,
    rad: wgpu::Buffer,
    pub m: u32,
    r0: u32,
    uni: MoverUniform,
    poses: Vec<fn(&SceneTime) -> Pose>,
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
    irr_bg: wgpu::BindGroup,
}

impl MoverGpu {
    pub fn new(device: &wgpu::Device, init: Option<&MoverInit>, r0: u32) -> Self {
        let empty = MoverInit { names: vec![], mats: vec![], poses: vec![], grids: vec![], cells: vec![-1], loc: vec![], place_ms: 0.0 };
        let mi = init.unwrap_or(&empty);
        let m = mi.probes();
        let mut uni = MoverUniform::zeroed();
        for (i, g) in mi.grids.iter().enumerate() {
            uni.grid[i] = g.0;
            uni.dims[i] = g.1;
            uni.info[i] = [g.2, 1, 0, 0];
            uni.pos[i][3] = mi.mats[i];
        }
        uni.a = [mi.grids.len() as u32, 0, 0, m];
        uni.c = [1, r0, 0, 0];
        let n = m.max(1) as u64;
        let cells: &[i32] = if mi.cells.is_empty() { &[-1] } else { &mi.cells };
        let loc = if mi.loc.is_empty() { vec![[0.0f32; 4]; 2] } else { mi.loc.clone() };
        Self {
            u: uniform_init(device, "mover u", &uni),
            cells: storage_init(device, "mover cells", cells),
            loc: storage_init(device, "mover loc", &loc),
            data: storage_zeroed(device, "mover data", n * 5 * 16),
            link: storage_zeroed(device, "mover link", n * 8 * 16),
            rad: storage_zeroed(device, "mover rad", n * (r0 * r0) as u64 * 16),
            m,
            r0,
            uni,
            poses: mi.poses.clone(),
            last_key: None,
            active: false,
            passes: None,
        }
    }

    /// Pipelines (need the solver prelude and group-0 layout).
    pub fn build_passes(&mut self, device: &wgpu::Device, prelude: &crate::solver::Prelude, g0_layout: &wgpu::BindGroupLayout) {
        if self.m == 0 {
            return;
        }
        let l1 = layout(device, "mover link g1", &[storage_entry(0, false)]);
        let l2 = layout(device, "mover casc g1", &[storage_entry(0, true), storage_entry(1, false)]);
        let mk = |label: &str, file: &'static str, l: &wgpu::BindGroupLayout| {
            let p = prelude.clone();
            compute_pipeline(device, label, move || format!("{}\n{}\n{}", p.text(), src("hit.wgsl"), src(file)), &[g0_layout, l])
        };
        self.passes = Some(Passes {
            link_pipe: mk("mover link", "mover_link.wgsl", &l1),
            casc_pipe: mk("mover cascade", "mover_casc.wgsl", &l2),
            irr_pipe: mk("mover irradiance", "mover_irr.wgsl", &l2),
            link_bg: bind_group(device, "mover link", &l1, &[self.link.as_entire_binding()]),
            casc_bg: bind_group(device, "mover casc", &l2, &[self.link.as_entire_binding(), self.rad.as_entire_binding()]),
            irr_bg: bind_group(device, "mover irr", &l2, &[self.rad.as_entire_binding(), self.data.as_entire_binding()]),
        });
    }

    /// Poses + pass parameters for this frame. `on` = state.moverProbes; contact = moverContact (m, 0 = off).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&mut self, queue: &wgpu::Queue, t: &SceneTime, on: bool, interp: u32, bounce: bool, temporal: f32, contact: f32) {
        self.active = on && self.m > 0;
        if !self.active {
            self.last_key = None;
            self.uni.a[1] = 0;
            queue.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
            return;
        }
        let mut key = vec![interp as i32, bounce as i32, t.light_on as i32];
        for (i, pose) in self.poses.iter().enumerate() {
            let p = pose(t);
            self.uni.pos[i] = [p.pos.x, p.pos.y, p.pos.z, self.uni.pos[i][3]];
            let c: Mat3 = p.rot;
            self.uni.rot[i] = [c.x_axis.extend(0.0).to_array(), c.y_axis.extend(0.0).to_array(), c.z_axis.extend(0.0).to_array()];
            self.uni.info[i][1] = p.on as i32;
            key.push(p.on as i32);
        }
        let fresh = self.last_key.as_ref() != Some(&key);
        self.last_key = Some(key);
        self.uni.a[1] = 1;
        self.uni.a[2] = (contact > 0.0) as u32;
        self.uni.b = [if contact > 0.0 { contact } else { 0.25 }, temporal.clamp(0.0, 0.98), fresh as u32 as f32, 0.0];
        self.uni.c[0] = interp;
        queue.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// `g0` = group 0 with everything real; `g0_mv` = the same with a dummy in place of the mover data buffer.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup, g0_mv: &wgpu::BindGroup) {
        let (Some(p), true) = (&self.passes, self.active) else { return };
        let (Some(link_pipe), Some(casc_pipe), Some(irr_pipe)) = (p.link_pipe.get(), p.casc_pipe.get(), p.irr_pipe.get()) else { return };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("movers"), timestamp_writes: timer.writes("movers") });
        pass.set_pipeline(&link_pipe);
        pass.set_bind_group(0, g0, &[]);
        pass.set_bind_group(1, &p.link_bg, &[]);
        dispatch_1d(&mut pass, self.m);
        pass.set_pipeline(&casc_pipe);
        pass.set_bind_group(1, &p.casc_bg, &[]);
        dispatch_1d(&mut pass, self.m * self.r0 * self.r0);
        drop(pass);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("movers irr"), timestamp_writes: None });
        pass.set_pipeline(&irr_pipe);
        pass.set_bind_group(0, g0_mv, &[]);
        pass.set_bind_group(1, &p.irr_bg, &[]);
        dispatch_1d(&mut pass, self.m);
    }
}
