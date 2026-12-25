//! Temporal antialiasing (shaders/taa.wgsl). The view pass traces (or rasterizes) its primary visibility through a
//! sub-pixel offset that cycles through the Halton (2, 3) sequence; this pass resolves those samples into the `hdr`
//! buffer that the tonemapped output, the reference comparison and the dumps read. The view pass writes its samples
//! to `raw`; with TAA off (or in debug views) `raw` is copied to `hdr` unchanged and there is no offset.
//!
//! The lens glare (flare.rs) is computed from the samples before this pass, which adds it to each sample as it reads
//! it (`1 - k` of the sample's light plus `k` times the glare), so the glare is resolved with the image.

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
    rd: u32,
    /// the lens glare's share of the light (0: no glare this frame)
    glare: f32,
    _p: [f32; 3],
}

struct Target {
    res: UVec2,
    bg: wgpu::BindGroup,
    raw: wgpu::Buffer,
    hdr: wgpu::Buffer,
}

pub struct Taa {
    layout: wgpu::BindGroupLayout,
    pipe: Pipe<wgpu::ComputePipeline>,
    u: wgpu::Buffer,
    sampler: wgpu::Sampler,
    target: Option<Target>,
    /// resolve this frame (else copy raw to hdr)
    active: bool,
    /// the camera and settings of the last resolved frame: (eye, rt, up, fw), (resolution, primary mode)
    prev: Option<([Vec3; 4], (UVec2, u32))>,
    rd: u32,
}

impl Taa {
    pub fn new(device: &wgpu::Device) -> Self {
        let glare = wgpu::BindGroupLayoutEntry {
            binding: 5,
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
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_tex_entry(4, wgpu::TextureFormat::Rgba16Float),
                glare,
                sampler_entry(6),
            ],
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("taa glare"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let pipe = compute_pipeline(device, "taa", || format!("{}\n{}", src("camera.wgsl"), src("taa.wgsl")), &[&layout]);
        let u = uniform_init(device, "taa u", &TaaU::zeroed());
        Self { layout, pipe, u, sampler, target: None, active: false, prev: None, rd: 0 }
    }

    /// `raw`: the view pass's samples; `hdr`: the resolved image; `out`: the tonemapped output texture; `glare`: the
    /// lens glare (flare.rs) over the image.
    #[allow(clippy::too_many_arguments)]
    pub fn set_target(&mut self, device: &wgpu::Device, raw: &wgpu::Buffer, hdr: &wgpu::Buffer, out: &wgpu::TextureView, glare: &wgpu::TextureView, res: UVec2) {
        let npx = res.x as u64 * res.y as u64;
        let hist = storage_zeroed(device, "taa history", 2 * npx * 16);
        let bg = bind_group(
            device,
            "taa",
            &self.layout,
            &[
                self.u.as_entire_binding(),
                raw.as_entire_binding(),
                hdr.as_entire_binding(),
                hist.as_entire_binding(),
                wgpu::BindingResource::TextureView(out),
                wgpu::BindingResource::TextureView(glare),
                wgpu::BindingResource::Sampler(&self.sampler),
            ],
        );
        self.prev = None;
        self.target = Some(Target { res, bg, raw: raw.clone(), hdr: hdr.clone() });
    }

    /// This frame's sample offset (zero when TAA doesn't resolve it) after writing the resolve's uniform.
    /// `active`: TAA on for this frame's image (the shaded view, not a debug view). `glare`: the lens glare's share of
    /// the light this frame (flare.rs prepare).
    pub fn prepare(&mut self, uploads: &mut crate::gpu_util::Uploads, f: &crate::state::FrameState, frame_no: u32, active: bool, glare: f32) -> Vec2 {
        self.active = active;
        let Some(t) = &self.target else { return Vec2::ZERO };
        if !active {
            self.prev = None;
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
            rd: self.rd,
            glare,
            _p: [0.0; 3],
        };
        uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&u));
        self.rd ^= 1;
        self.prev = Some((cam, key));
        jit
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        let Some(t) = &self.target else { return };
        match self.pipe.get().filter(|_| self.active) {
            Some(pipe) => {
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("taa"), timestamp_writes: timer.writes("taa") });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &t.bg, &[]);
                pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
            }
            None => enc.copy_buffer_to_buffer(&t.raw, 0, &t.hdr, 0, t.res.x as u64 * t.res.y as u64 * 16),
        }
    }
}
