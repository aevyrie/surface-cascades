//! Bloom (shaders/bloom.wgsl): a 6-level mip chain built from the view's linear radiance (the hdr buffer), added
//! back without a threshold as mix(c, bloom, k) and tonemapped into the displayed image. The hdr buffer is left as
//! is, so the reference dumps and diff views see the image without bloom; the viewer skips bloom in the reference,
//! split and diff views and in debug views.

use crate::gpu_util::*;
use bevy::math::UVec2;

const LEVELS: usize = 6;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BloomU {
    src_texel: [f32; 2],
    k: f32,
    expo: f32,
    dst: [u32; 2],
    src: [u32; 2],
    levels: f32,
    _p: [f32; 3],
}

pub struct Bloom {
    layout: wgpu::BindGroupLayout,
    down0: Pipe<wgpu::ComputePipeline>,
    down: Pipe<wgpu::ComputePipeline>,
    up: Pipe<wgpu::ComputePipeline>,
    composite: Pipe<wgpu::ComputePipeline>,
    sampler: wgpu::Sampler,
    target: Option<Target>,
}

struct Target {
    res: UVec2,
    /// down passes (LEVELS), then up passes (coarsest-1 .. 0), then the composite: (bind group, dispatch size)
    passes: Vec<(wgpu::BindGroup, UVec2)>,
    /// composite uniform (exposure and strength change per frame)
    comp_u: wgpu::Buffer,
    comp_base: BloomU,
}

impl Bloom {
    pub fn new(device: &wgpu::Device) -> Self {
        let tex = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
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
            "bloom",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                tex(2),
                tex(3),
                sampler_entry(4),
                storage_tex_entry(5, wgpu::TextureFormat::Rgba16Float),
            ],
        );
        let mk = |e: &str| compute_pipeline_entry(device, &format!("bloom {e}"), || src("bloom.wgsl").to_string(), e, &[&layout]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { down0: mk("down0"), down: mk("down"), up: mk("up"), composite: mk("composite"), layout, sampler, target: None }
    }

    /// (Re)build the mip chain for the view's hdr buffer and output texture.
    pub fn set_target(&mut self, device: &wgpu::Device, hdr: &wgpu::Buffer, out: &wgpu::TextureView, res: UVec2) {
        let size = |i: usize| UVec2::new((res.x >> (i + 1)).max(1), (res.y >> (i + 1)).max(1));
        let mk_tex = |label: &str, s: UVec2| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: s.x, height: s.y, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let down: Vec<_> = (0..LEVELS).map(|i| mk_tex("bloom down", size(i))).collect();
        let up: Vec<_> = (0..LEVELS - 1).map(|i| mk_tex("bloom up", size(i))).collect();
        let dummy = mk_tex("bloom dummy", UVec2::ONE);
        let u = |src: UVec2, dst: UVec2| BloomU {
            src_texel: [1.0 / src.x as f32, 1.0 / src.y as f32],
            k: 0.0,
            expo: 1.0,
            dst: dst.to_array(),
            src: src.to_array(),
            levels: LEVELS as f32,
            _p: [0.0; 3],
        };
        let mut passes = Vec::new();
        let bg = |bu: &BloomU, a: &wgpu::TextureView, b: &wgpu::TextureView, dst: &wgpu::TextureView| -> (wgpu::BindGroup, wgpu::Buffer) {
            let ub = uniform_init(device, "bloom u", bu);
            let g = bind_group(
                device,
                "bloom",
                &self.layout,
                &[
                    ub.as_entire_binding(),
                    hdr.as_entire_binding(),
                    wgpu::BindingResource::TextureView(a),
                    wgpu::BindingResource::TextureView(b),
                    wgpu::BindingResource::Sampler(&self.sampler),
                    wgpu::BindingResource::TextureView(dst),
                ],
            );
            (g, ub)
        };
        for i in 0..LEVELS {
            let src = if i == 0 { res } else { size(i - 1) };
            let a = if i == 0 { &dummy } else { &down[i - 1] };
            passes.push((bg(&u(src, size(i)), a, &dummy, &down[i]).0, size(i)));
        }
        for i in (0..LEVELS - 1).rev() {
            let coarser = if i + 1 == LEVELS - 1 { &down[i + 1] } else { &up[i + 1] };
            passes.push((bg(&u(size(i + 1), size(i)), coarser, &down[i], &up[i]).0, size(i)));
        }
        let comp_base = u(size(0), res);
        let (g, comp_u) = bg(&comp_base, &up[0], &dummy, out);
        passes.push((g, res));
        self.target = Some(Target { res, passes, comp_u, comp_base });
    }

    pub fn prepare(&self, queue: &wgpu::Queue, k: f32, expo: f32) {
        if let Some(t) = &self.target {
            queue.write_buffer(&t.comp_u, 0, bytemuck::bytes_of(&BloomU { k, expo, ..t.comp_base }));
        }
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        let Some(t) = &self.target else { return };
        let _ = t.res;
        let (Some(down0), Some(down), Some(up), Some(composite)) = (self.down0.get(), self.down.get(), self.up.get(), self.composite.get()) else { return };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("bloom"), timestamp_writes: timer.writes("bloom") });
        for (i, (g, s)) in t.passes.iter().enumerate() {
            let pipe = match i {
                0 => &down0,
                i if i < LEVELS => &down,
                i if i < 2 * LEVELS - 1 => &up,
                _ => &composite,
            };
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, g, &[]);
            pass.dispatch_workgroups(s.x.div_ceil(8), s.y.div_ceil(8), 1);
        }
    }
}
