//! Temporal antialiasing (shaders/taa.wgsl): Bevy's (bevy_anti_alias 0.20 `taa`, MIT OR Apache-2.0), as a compute pass
//! of this renderer. The view pass traces (or rasterizes) its primary visibility through a sub-pixel offset that
//! changes every frame; this pass resolves those samples into the tonemapped output, and into the `hdr` buffer that the
//! reference comparison and the dumps read. The view pass writes its samples to `raw`; with TAA off (or in debug views)
//! `raw` is copied to `hdr` unchanged and there is no offset. `hdr` is written only in frames where something reads it.
//!
//! Motion vectors: the camera's come from the samples' depths, those of movers and skinned bodies from the raster
//! G-buffer (raster.rs).
//!
//! With motion blur in the frame (motion_blur.rs), the resolved image goes to that untonemapped, instead of to the output.
//!
//! The lens glare (flare.rs) is computed from the samples before this pass, which adds it to them
//! (`1 - k` of a sample's light plus `k` times the glare), so the glare is resolved with the image.

use crate::gpu_util::*;
use bevy::math::{UVec2, Vec2};
use bytemuck::{Pod, Zeroable};

/// Sample offsets in pixels (x right, y down): the Halton sequence (2, 3) - 0.5, as Bevy's prepare_taa_jitter has it.
const JITTER: [Vec2; 8] = [
    Vec2::new(0.0, 0.0),
    Vec2::new(0.0, -0.16666666),
    Vec2::new(-0.25, 0.16666669),
    Vec2::new(0.25, -0.3888889),
    Vec2::new(-0.375, -0.055555552),
    Vec2::new(0.125, 0.2777778),
    Vec2::new(-0.125, -0.2777778),
    Vec2::new(0.375, 0.055555582),
];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TaaU {
    /// eye (w: tan_h), rt, up, fw: this frame's and the last one's
    cam: [[f32; 4]; 4],
    prev: [[f32; 4]; 4],
    res: [f32; 2],
    jit: [f32; 2],
    expo: f32,
    /// the lens glare's share of the light (0: no glare this frame)
    glare: f32,
    /// 1: there is a history
    valid: u32,
    /// 1: the camera hasn't moved since the last frame
    still: u32,
    /// 1: something reads the resolved radiance this frame
    keep: u32,
    /// 1: the raster G-buffer is drawn this frame
    moves: u32,
    /// 1: the image shows what became of the history
    show: u32,
    /// 1: the image is written untonemapped, for the motion blur
    linear: u32,
}

struct Target {
    res: UVec2,
    raw: wgpu::TextureView,
    hdr: wgpu::Buffer,
    glare: wgpu::TextureView,
    motion: wgpu::TextureView,
    hist: [wgpu::TextureView; 2],
    /// writing the output, by which of the two history textures is read (the other is written)
    bg: [wgpu::BindGroup; 2],
    /// writing the motion blur's input
    bg_blur: Option<[wgpu::BindGroup; 2]>,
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
    /// the image goes to the motion blur this frame
    blur: bool,
    /// the camera (as TaaU::cam) and settings (resolution, primary mode) of the last resolved frame
    prev: Option<([[f32; 4]; 4], (UVec2, u32))>,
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
                tex(8),
            ],
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("taa"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let source = || format!("{}\n{}\n{}", src("camera.wgsl"), src("glare_up.wgsl"), src("taa.wgsl"));
        let pipe = compute_pipeline(device, "taa", source, &[&layout]);
        // (only with TAA off)
        let copy = lazy_compute_pipeline(device, "taa copy", source, "copy_main", &[&layout]);
        let u = uniform_init(device, "taa u", &TaaU::zeroed());
        Self { layout, pipe, copy, u, sampler, target: None, active: false, keep: false, blur: false, prev: None, rd: 0 }
    }

    /// `raw`: the view pass's samples; `hdr`: the resolved image; `out`: the tonemapped output texture; `glare`: the
    /// lens glare (flare.rs) over the image; `motion`: the G-buffer's motion of moving surfaces (raster.rs).
    #[allow(clippy::too_many_arguments)]
    pub fn set_target(&mut self, device: &wgpu::Device, raw: &wgpu::TextureView, hdr: &wgpu::Buffer, out: &wgpu::TextureView, glare: &wgpu::TextureView, motion: &wgpu::TextureView, res: UVec2) {
        let hist = [half_texture(device, "taa history a", res), half_texture(device, "taa history b", res)];
        let (raw, hdr, glare, motion) = (raw.clone(), hdr.clone(), glare.clone(), motion.clone());
        let bg = self.bind(device, &raw, &hdr, &glare, &motion, &hist, out);
        self.prev = None;
        self.target = Some(Target { res, raw, hdr, glare, motion, hist, bg, bg_blur: None });
    }

    /// `out` is where the image goes: the output, or the motion blur's input.
    #[allow(clippy::too_many_arguments)]
    fn bind(&self, device: &wgpu::Device, raw: &wgpu::TextureView, hdr: &wgpu::Buffer, glare: &wgpu::TextureView, motion: &wgpu::TextureView, hist: &[wgpu::TextureView; 2], out: &wgpu::TextureView) -> [wgpu::BindGroup; 2] {
        [0, 1].map(|rd| {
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
                    wgpu::BindingResource::TextureView(motion),
                ],
            )
        })
    }

    /// The motion blur's input (motion_blur.rs `fit`), None while it is off.
    pub fn set_blur(&mut self, device: &wgpu::Device, scene: Option<&wgpu::TextureView>) {
        let Some(t) = &self.target else { return };
        if scene.is_some() == t.bg_blur.is_some() {
            return;
        }
        let bg = scene.map(|s| self.bind(device, &t.raw, &t.hdr, &t.glare, &t.motion, &t.hist, s));
        self.target.as_mut().unwrap().bg_blur = bg;
    }

    /// This frame's sample offset (zero when TAA doesn't resolve it) after writing the resolve's uniform.
    /// `active`: TAA on for this frame's image (the shaded view, not a debug view). `glare`: the lens glare's share of
    /// the light this frame (flare.rs prepare). `keep`: something reads the resolved radiance (hdr) this frame. `blur`:
    /// the image goes to the motion blur (`set_blur`).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&mut self, uploads: &mut crate::gpu_util::Uploads, f: &crate::state::FrameState, frame_no: u32, active: bool, glare: f32, keep: bool, blur: bool) -> Vec2 {
        (self.active, self.keep, self.blur) = (active, keep, active && blur);
        let Some(t) = &self.target else { return Vec2::ZERO };
        if !active {
            self.prev = None;
            uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&TaaU { res: t.res.as_vec2().to_array(), ..Zeroable::zeroed() }));
            return Vec2::ZERO;
        }
        let cam = [f.eye.extend(f.tan_h), f.rt.extend(0.0), f.up.extend(0.0), f.fw.extend(0.0)].map(|v| v.to_array());
        let key = (t.res, f.primary);
        let (pc, valid) = match &self.prev {
            Some((pc, k)) if *k == key => (*pc, 1),
            _ => (cam, 0),
        };
        let jit = JITTER[frame_no as usize % JITTER.len()];
        let u = TaaU {
            cam,
            prev: pc,
            res: t.res.as_vec2().to_array(),
            jit: jit.to_array(),
            expo: f.expo,
            glare,
            valid,
            still: (cam == pc) as u32,
            keep: keep as u32,
            moves: (f.primary == 2) as u32,
            show: f.taa_show as u32,
            linear: self.blur as u32,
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
        if !self.active && !self.keep { return }
        let (pipe, label) = if self.active { (&self.pipe, "taa") } else { (&self.copy, "taa copy") };
        let Some(pipe) = pipe.get() else { return };
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(label) });
        pass.set_pipeline(&pipe);
        // (prepare has flipped rd for the next frame)
        pass.set_bind_group(0, &t.bg_blur.as_ref().filter(|_| self.blur).unwrap_or(&t.bg)[self.rd ^ 1], &[]);
        pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
    }
}
