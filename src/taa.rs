//! Temporal antialiasing (shaders/taa.wgsl). The view pass traces (or rasterizes) its primary visibility through a
//! sub-pixel offset that cycles through the Halton (2, 3) sequence; this pass resolves those samples into the `hdr`
//! buffer that the tonemapped output, the reference comparison and the dumps read. The view pass writes its samples
//! to `raw`; with TAA off (or in debug views) `raw` is copied to `hdr` unchanged and there is no offset. `hdr` is
//! written only in frames where something reads it.
//!
//! The lens glare (flare.rs) is computed from the samples before this pass, which adds it to them
//! (`1 - k` of a sample's light plus `k` times the glare), so the glare is resolved with the image.

use crate::gpu_util::*;
use bevy::math::{UVec2, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};

/// Length of the jitter cycle (and the most frames a pixel's history averages, taa.wgsl N_MAX).
pub const JITTER_N: u32 = 16;

/// The radical inverse of `i` in base `b`: the Halton sequence's coordinate.
fn halton(mut i: u32, b: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= b as f32;
        r += f * (i % b) as f32;
        i /= b;
    }
    r
}

/// Sample offset of frame `n` in pixels, in [-0.5, 0.5)² (x right, y down).
pub fn jitter(n: u32) -> Vec2 {
    let i = n % JITTER_N + 1;
    Vec2::new(halton(i, 2), halton(i, 3)) - 0.5
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TaaU {
    cam: [[f32; 4]; 4],
    prev: [[f32; 4]; 4],
    res: [f32; 2],
    tan_h: f32,
    expo: f32,
    jit: [f32; 2],
    valid: u32,
    _p0: u32,
    /// the lens glare's share of the light (0: no glare this frame)
    glare: f32,
    /// 1: something reads the resolved radiance this frame
    keep: u32,
    _p: [f32; 2],
}

struct Target {
    res: UVec2,
    /// by which of the two history textures is read (the other is written)
    bg: [wgpu::BindGroup; 2],
}

pub struct Taa {
    layout: wgpu::BindGroupLayout,
    pipe: Pipe<wgpu::ComputePipeline>,
    copy: Pipe<wgpu::ComputePipeline>,
    u: wgpu::Buffer,
    sampler: wgpu::Sampler,
    target: Option<Target>,
    /// resolve this frame
    active: bool,
    /// something reads hdr this frame
    keep: bool,
    /// the camera and settings of the last resolved frame: (eye, rt, up, fw), (resolution, primary mode)
    prev: Option<([Vec3; 4], (UVec2, u32))>,
    rd: usize,
}

impl Taa {
    pub fn new(device: &wgpu::Device) -> Self {
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = layout(
            device,
            "taa",
            &[
                uniform_entry(0),
                tex(1),
                storage_entry(2, false),
                tex(3),
                storage_tex_entry(4, wgpu::TextureFormat::Rgba16Float),
                tex(5),
                sampler_entry(6),
                storage_tex_entry(7, wgpu::TextureFormat::Rgba16Float),
            ],
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("taa"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let source = || format!("{}\n{}", src("camera.wgsl"), src("taa.wgsl"));
        let pipe = compute_pipeline(device, "taa", source, &[&layout]);
        let copy = compute_pipeline_entry(device, "taa copy", source, "copy_main", &[&layout]);
        let u = uniform_init(device, "taa u", &TaaU::zeroed());
        Self { layout, pipe, copy, u, sampler, target: None, active: false, keep: false, prev: None, rd: 0 }
    }

    /// `raw`: the view pass's samples; `hdr`: the resolved image; `out`: the tonemapped output texture; `glare`: the
    /// lens glare (flare.rs) over the image.
    #[allow(clippy::too_many_arguments)]
    pub fn set_target(&mut self, device: &wgpu::Device, raw: &wgpu::TextureView, hdr: &wgpu::Buffer, out: &wgpu::TextureView, glare: &wgpu::TextureView, res: UVec2) {
        let hist = [half_texture(device, "taa history a", res), half_texture(device, "taa history b", res)];
        let bg = [0, 1].map(|rd| {
            bind_group(
                device,
                "taa",
                &self.layout,
                &[
                    self.u.as_entire_binding(),
                    wgpu::BindingResource::TextureView(raw),
                    hdr.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&hist[rd]),
                    wgpu::BindingResource::TextureView(out),
                    wgpu::BindingResource::TextureView(glare),
                    wgpu::BindingResource::Sampler(&self.sampler),
                    wgpu::BindingResource::TextureView(&hist[1 - rd]),
                ],
            )
        });
        self.prev = None;
        self.target = Some(Target { res, bg });
    }

    /// This frame's sample offset (zero when TAA doesn't resolve it) after writing the resolve's uniform.
    /// `active`: TAA on for this frame's image (the shaded view, not a debug view). `glare`: the lens glare's share of
    /// the light this frame (flare.rs prepare). `keep`: something reads the resolved radiance (hdr) this frame.
    pub fn prepare(&mut self, uploads: &mut crate::gpu_util::Uploads, f: &crate::state::FrameState, frame_no: u32, active: bool, glare: f32, keep: bool) -> Vec2 {
        (self.active, self.keep) = (active, keep);
        let Some(t) = &self.target else { return Vec2::ZERO };
        if !active {
            self.prev = None;
            uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&TaaU { res: t.res.as_vec2().to_array(), ..Zeroable::zeroed() }));
            return Vec2::ZERO;
        }
        let cam = [f.eye, f.rt, f.up, f.fw];
        let key = (t.res, f.primary);
        let (pc, valid) = match &self.prev {
            Some((pc, k)) if *k == key => (*pc, 1),
            _ => (cam, 0),
        };
        let jit = jitter(frame_no);
        let v4 = |v: Vec3| v.extend(0.0).to_array();
        let u = TaaU {
            cam: cam.map(v4),
            prev: pc.map(v4),
            res: t.res.as_vec2().to_array(),
            tan_h: f.tan_h,
            expo: f.expo,
            jit: jit.to_array(),
            valid,
            _p0: 0,
            glare,
            keep: keep as u32,
            _p: [0.0; 2],
        };
        uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&u));
        self.rd ^= 1;
        self.prev = Some((cam, key));
        jit
    }

    /// Whether the resolve can run (its pipeline has compiled).
    pub fn ready(&self) -> bool {
        self.pipe.get().is_some()
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        let Some(t) = &self.target else { return };
        let (pipe, label) = if self.active { (&self.pipe, "taa") } else { (&self.copy, "taa copy") };
        let Some(pipe) = pipe.get().filter(|_| self.active || self.keep) else { return };
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(label) });
        pass.set_pipeline(&pipe);
        // (prepare has flipped rd for the next frame)
        pass.set_bind_group(0, &t.bg[self.rd ^ 1], &[]);
        pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
    }
}
