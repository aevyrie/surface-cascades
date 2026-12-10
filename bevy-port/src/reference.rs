//! Path-traced reference + the reference views (port of proto/reference.js and the composite/error parts of
//! proto/viewer.js).
//!
//! - `shaders/reference.wgsl`: progressive path tracer over the scene WGSL + SDF provider (`map()`), accumulating
//!   the running mean of linear radiance per pixel in a storage buffer at `scale` × the view resolution.
//! - Bounded work: bands of rows per frame (one dispatch per band, fresh seed each), sized to a GPU-time budget from
//!   the measured "reference" pass time; tracing stops after `max_samples` passes over the image.
//! - Reset whenever what it sees changes: camera, resolution, depth/scale, scene uniforms (params, lights, light
//!   toggle) and, for scenes that animate through time (`time_dep`), the animation time (`--freeze-time` / Z key).
//! - `shaders/composite.wgsl`: reference / split / diff over the view output (view 1/2/3), and per-8×8-block error
//!   sums read back about twice a second (relL1, MRE, MAE, RMSE as proto's errorStats).

use crate::gpu_util::*;
use crate::perf::{GpuTimer, SharedPerf};
use crate::state::FrameState;
use bevy::math::UVec2;
use bytemuck::{Pod, Zeroable};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

pub const VIEWS: [&str; 4] = ["rc", "reference", "split", "diff"];
const MAX_BANDS: usize = 16;
const BAND_STRIDE: u64 = 256;
const CALIB: u32 = 15;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RefU {
    res: [u32; 2],
    row0: u32,
    rows: u32,
    seed: u32,
    max_depth: i32,
    rr_depth: i32,
    jitter: u32,
    t_max: f32,
    _p: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompU {
    res: [u32; 2],
    ref_res: [u32; 2],
    view: u32,
    diff_mode: u32,
    has_ref: u32,
    _p: u32,
    split: f32,
    diff_scale: f32,
    expo: f32,
    _q: f32,
}

/// Options (proto createReference opts; CLI --ref-*).
#[derive(Clone, Copy)]
pub struct RefOpts {
    pub scale: f32,
    pub budget_ms: f32,
    pub max_samples: u32,
    pub max_depth: i32,
    pub rr_depth: i32,
    pub jitter: bool,
}

impl Default for RefOpts {
    fn default() -> Self {
        Self { scale: 0.5, budget_ms: 8.0, max_samples: 256, max_depth: 6, rr_depth: 3, jitter: false }
    }
}

struct Target {
    res: UVec2,
    ref_res: UVec2,
    acc: wgpu::Buffer,
    bg_trace: wgpu::BindGroup,
    bg_comp: wgpu::BindGroup,
    err: wgpu::Buffer,
    err_read: wgpu::Buffer,
    err_n: u64,
}

pub struct Reference {
    trace_pipe: wgpu::ComputePipeline,
    trace_layout: wgpu::BindGroupLayout,
    comp_pipe: wgpu::ComputePipeline,
    err_pipe: wgpu::ComputePipeline,
    comp_layout: wgpu::BindGroupLayout,
    band_u: wgpu::Buffer,
    comp_u: wgpu::Buffer,
    t_max: f32,
    target: Option<Target>,
    // progressive state
    key: Vec<u32>,
    clear: bool,
    n: u32,
    row: u32,
    seed: u32,
    work_px: f64,
    frames: u32,
    traced: u64,
    bands: Vec<(u32, u32)>,
    // error readback
    err_state: Arc<AtomicU8>,
    err_frame: u32,
    err_pending_n: u32,
    /// this frame: composite (reference views active) / trace
    active: bool,
    pub opts: RefOpts,
}

const FREE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;

impl Reference {
    pub fn new(device: &wgpu::Device, prelude: &str, g0_layout: &wgpu::BindGroupLayout, diag: f32, opts: RefOpts) -> Self {
        let trace_layout = layout(device, "reference g1", &[storage_entry(0, false), dyn_uniform_entry(1, std::mem::size_of::<RefU>() as u64)]);
        let trace_pipe = compute_pipeline(device, "reference", &format!("{prelude}\n{}", include_str!("shaders/reference.wgsl")), &[g0_layout, &trace_layout]);
        let comp_layout = layout(
            device,
            "composite",
            &[storage_tex_entry(0, wgpu::TextureFormat::Rgba16Float), storage_entry(1, true), storage_entry(2, true), uniform_entry(3), storage_entry(4, false)],
        );
        let src = include_str!("shaders/composite.wgsl");
        let comp_pipe = compute_pipeline_entry(device, "composite", src, "main", &[&comp_layout]);
        let err_pipe = compute_pipeline_entry(device, "ref error", src, "err_main", &[&comp_layout]);
        let band_u = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reference bands"),
            size: BAND_STRIDE * MAX_BANDS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let comp_u = uniform_init(device, "composite u", &CompU::zeroed());
        Self {
            trace_pipe,
            trace_layout,
            comp_pipe,
            err_pipe,
            comp_layout,
            band_u,
            comp_u,
            t_max: (diag * 1.5).max(30.0),
            target: None,
            key: vec![],
            clear: true,
            n: 0,
            row: 0,
            seed: 1,
            work_px: 0.0,
            frames: 0,
            traced: 0,
            bands: vec![],
            err_state: Arc::new(AtomicU8::new(FREE)),
            err_frame: 0,
            err_pending_n: 0,
            active: false,
            opts,
        }
    }

    /// Call after the view target is (re)created. `out`/`hdr` = view output image and its linear radiance buffer.
    pub fn set_target(&mut self, device: &wgpu::Device, out: &wgpu::TextureView, hdr: &wgpu::Buffer, res: UVec2) {
        let sc = self.opts.scale.clamp(0.05, 1.0);
        let ref_res = UVec2::new(((res.x as f32 * sc).round() as u32).max(1), ((res.y as f32 * sc).round() as u32).max(1));
        if self.target.as_ref().is_some_and(|t| t.res == res && t.ref_res == ref_res) {
            return;
        }
        let acc = storage_zeroed(device, "reference acc", ref_res.x as u64 * ref_res.y as u64 * 16);
        let bg_trace = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reference g1"),
            layout: &self.trace_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: acc.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.band_u,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<RefU>() as u64),
                    }),
                },
            ],
        });
        let err_n = res.x.div_ceil(8) as u64 * res.y.div_ceil(8) as u64;
        let err = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ref error blocks"),
            size: err_n * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let err_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ref error readback"),
            size: err_n * 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_comp = bind_group(
            device,
            "composite",
            &self.comp_layout,
            &[
                wgpu::BindingResource::TextureView(out),
                hdr.as_entire_binding(),
                acc.as_entire_binding(),
                self.comp_u.as_entire_binding(),
                err.as_entire_binding(),
            ],
        );
        // a mapping of the old readback buffer may still be in flight: start over with a fresh state
        self.err_state = Arc::new(AtomicU8::new(FREE));
        self.target = Some(Target { res, ref_res, acc, bg_trace, bg_comp, err, err_read, err_n });
        self.key.clear();
    }

    /// Plan this frame. `time_dep`: the scene animates through time (reset on time changes).
    pub fn prepare(&mut self, queue: &wgpu::Queue, f: &FrameState, time_dep: bool, perf: &SharedPerf) {
        let Some(t) = &self.target else { return };
        self.active = f.view != 0 && f.debug == 0;
        self.bands.clear();
        let cu = CompU {
            res: t.res.to_array(),
            ref_res: t.ref_res.to_array(),
            view: f.view,
            diff_mode: f.diff_abs as u32,
            has_ref: self.active as u32,
            _p: 0,
            split: f.split * t.res.x as f32,
            diff_scale: if f.diff_scale > 0.0 { f.diff_scale } else { 0.5 },
            expo: f.expo,
            _q: 0.0,
        };
        queue.write_buffer(&self.comp_u, 0, bytemuck::bytes_of(&cu));
        if !self.active {
            return;
        }
        // reset key: everything the traced image depends on
        let mut key: Vec<u32> = vec![];
        let mut put = |v: &[f32]| key.extend(v.iter().map(|x| x.to_bits()));
        put(&f.eye.to_array());
        put(&f.rt.to_array());
        put(&f.up.to_array());
        put(&f.fw.to_array());
        put(&[f.tan_h, f.light_on as u32 as f32, self.opts.max_depth as f32, self.opts.rr_depth as f32, self.opts.jitter as u32 as f32]);
        for p in f.scene.params {
            put(&p.to_array());
        }
        let l = &f.scene.lights;
        put(&l.sun_dir.to_array());
        put(&l.sun_col.to_array());
        for s in &l.spheres {
            put(&s.pos.extend(s.r).to_array());
            put(&s.col.to_array());
        }
        if time_dep {
            put(&[f.time_ms as f32]);
        }
        key.extend([t.ref_res.x, t.ref_res.y]);
        if key != self.key {
            self.key = key;
            self.n = 0;
            self.row = 0;
            self.clear = true;
        }
        // adapt the work to the budget from the measured reference time (proto: synchronous calibration)
        let (w, h) = (t.ref_res.x as f64, t.ref_res.y as f64);
        if self.work_px == 0.0 {
            self.work_px = w * h / 16.0;
        }
        self.frames += 1;
        if self.frames % CALIB == 0 && self.traced > 0 {
            let ms = perf.lock().unwrap().passes.iter().find(|(k, _)| k.1 == "reference").map(|(_, v)| *v).unwrap_or(0.0);
            if ms >= 0.3 {
                let per = self.traced as f64 / CALIB as f64;
                let want = self.opts.budget_ms as f64 * per / ms;
                self.work_px = (self.work_px * 1.5).min(self.work_px * 0.5 + want * 0.5);
            }
            self.traced = 0;
        }
        self.work_px = self.work_px.clamp(w * 4.0, w * h * 2.0);
        if self.n >= self.opts.max_samples {
            return;
        }
        let mut budget_rows = ((self.work_px / w).ceil() as u32).max(8);
        let mut data = vec![0u8; (BAND_STRIDE * MAX_BANDS as u64) as usize];
        while budget_rows > 0 && self.n < self.opts.max_samples && self.bands.len() < MAX_BANDS {
            let rows = budget_rows.min(t.ref_res.y - self.row);
            let u = RefU {
                res: t.ref_res.to_array(),
                row0: self.row,
                rows,
                seed: self.seed,
                max_depth: self.opts.max_depth.clamp(0, 64),
                rr_depth: self.opts.rr_depth,
                jitter: self.opts.jitter as u32,
                t_max: self.t_max,
                _p: [0.0; 3],
            };
            let o = self.bands.len() * BAND_STRIDE as usize;
            data[o..o + std::mem::size_of::<RefU>()].copy_from_slice(bytemuck::bytes_of(&u));
            self.bands.push((self.row, rows));
            self.seed = self.seed.wrapping_add(1);
            self.traced += t.ref_res.x as u64 * rows as u64;
            budget_rows -= rows;
            self.row += rows;
            if self.row >= t.ref_res.y {
                self.row = 0;
                self.n += 1;
            }
        }
        queue.write_buffer(&self.band_u, 0, &data[..self.bands.len() * BAND_STRIDE as usize]);
        let mut p = perf.lock().unwrap();
        p.ref_samples = self.n;
        p.ref_paths = self.work_px.round() as u32;
        p.ref_res = t.ref_res.to_array();
    }

    /// Trace this frame's bands (after the view pass), then composite (before the overlay).
    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup) {
        let Some(t) = &self.target else { return };
        if !self.active {
            return;
        }
        if std::mem::take(&mut self.clear) {
            enc.clear_buffer(&t.acc, 0, None);
        }
        if !self.bands.is_empty() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("reference"), timestamp_writes: timer.writes("reference") });
            pass.set_pipeline(&self.trace_pipe);
            pass.set_bind_group(0, g0, &[]);
            for (i, (_, rows)) in self.bands.iter().enumerate() {
                pass.set_bind_group(1, &t.bg_trace, &[(i as u64 * BAND_STRIDE) as u32]);
                pass.dispatch_workgroups(t.ref_res.x.div_ceil(8), rows.div_ceil(8), 1);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("composite"), timestamp_writes: timer.writes("composite") });
            pass.set_pipeline(&self.comp_pipe);
            pass.set_bind_group(0, &t.bg_comp, &[]);
            pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
        }
        // error statistics about every 30 frames, when the readback buffer is free
        self.err_frame += 1;
        if self.err_frame >= 30 && self.err_state.load(Ordering::Acquire) == FREE {
            self.err_frame = 0;
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ref error"), timestamp_writes: None });
                pass.set_pipeline(&self.err_pipe);
                pass.set_bind_group(0, &t.bg_comp, &[]);
                pass.dispatch_workgroups(t.res.x.div_ceil(8).div_ceil(8), t.res.y.div_ceil(8).div_ceil(8), 1);
            }
            enc.copy_buffer_to_buffer(&t.err, 0, &t.err_read, 0, t.err_n * 16);
            self.err_pending_n = self.n;
            self.err_state.store(COPIED, Ordering::Release);
        }
    }

    /// After submit: map / read the error sums (proto errorStats: relL1, mre, mae, rmse).
    pub fn after_submit(&mut self, perf: &SharedPerf) {
        let Some(t) = &self.target else { return };
        if !self.active {
            perf.lock().unwrap().ref_err = None;
        }
        match self.err_state.load(Ordering::Acquire) {
            COPIED => {
                self.err_state.store(MAPPING, Ordering::Release);
                let st = self.err_state.clone();
                t.err_read.slice(..).map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { MAPPED } else { FREE }, Ordering::Release));
            }
            MAPPED => {
                let mut s = [0f64; 4];
                if let Ok(view) = t.err_read.slice(..).get_mapped_range() {
                    for b in bytemuck::cast_slice::<u8, [f32; 4]>(&view) {
                        for j in 0..4 {
                            s[j] += b[j] as f64;
                        }
                    }
                }
                t.err_read.unmap();
                self.err_state.store(FREE, Ordering::Release);
                let n = (t.res.x * t.res.y) as f64;
                perf.lock().unwrap().ref_err = self.active.then_some([s[0] / s[1].max(1e-9), s[2] / n, s[0] / n, (s[3] / n).sqrt(), self.err_pending_n as f64]);
            }
            _ => {}
        }
    }
}
