//! Small raw-wgpu helpers shared by the solver and viewer passes.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub use crate::shaders::{src, Pipe};

/// Per-frame uniform, mirrors `struct Frame` in shaders/common.wgsl (912 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub sun_dir: [f32; 4],
    pub sun_col: [f32; 4],
    pub light_pos_r: [[f32; 4]; 8],
    pub light_col: [[f32; 4]; 8],
    pub params: [[f32; 4]; 8],
    pub eye: [f32; 4],
    pub rt: [f32; 4],
    pub up: [f32; 4],
    pub fw: [f32; 4],
    pub grid_min: [f32; 4],
    pub grid: [i32; 4],
    pub res: [f32; 2],
    pub tan_h: f32,
    pub expo: f32,
    pub num_lights: u32,
    pub light_on: u32,
    pub bounce: u32,
    /// indirect light in the final shading (0: direct light and emission only)
    pub gi: u32,
    pub direct: u32,
    pub time: f32,
    pub overlay_size: f32,
    pub debug: u32,
    pub overlay_col: [f32; 4],
    pub temporal: f32,
    /// viewer: [bias, t_max, refl]
    pub view: [f32; 3],
    pub sdf_min: [f32; 4],
    pub sdf_ext: [f32; 4],
    /// camera-relative LOD: (camera xyz, R), (on, band, lodHit c0, -)
    pub lod: [f32; 4],
    pub lod2: [f32; 4],
    /// rectangle lights: per light (corner, e1, e2, radiance)
    pub rects: [[f32; 4]; 16],
    pub num_rects: [u32; 4],
    /// x = tan of the sun's angular radius
    pub sun_ext: [f32; 4],
}

pub fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

pub fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn storage_tex_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

pub fn tex3d_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false },
        count: None,
    }
}

pub fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

pub fn layout(device: &wgpu::Device, label: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
}

pub fn bind_group(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, res: &[wgpu::BindingResource]) -> wgpu::BindGroup {
    let entries: Vec<_> = res
        .iter()
        .enumerate()
        .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

/// bind_group, numbering by position but leaving out the binding numbers in `skip` (their entries are placeholders).
pub fn bind_group_skip(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, res: &[wgpu::BindingResource], skip: &[u32]) -> wgpu::BindGroup {
    let entries: Vec<_> = res
        .iter()
        .enumerate()
        .filter(|(i, _)| !skip.contains(&(*i as u32)))
        .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

/// Storage buffer initialised from `data` (padded to at least 16 bytes so empty levels still bind).
pub fn storage_init<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    storage_init_usage(device, label, data, wgpu::BufferUsages::empty())
}

/// storage_init with extra usages (e.g. COPY_SRC for readback)
pub fn storage_init_usage<T: Pod>(device: &wgpu::Device, label: &str, data: &[T], extra: wgpu::BufferUsages) -> wgpu::Buffer {
    let mut bytes = bytemuck::cast_slice::<T, u8>(data).to_vec();
    if bytes.len() < 16 {
        bytes.resize(16, 0);
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
    })
}

pub fn storage_zeroed(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        // COPY_SRC: debug dumps (reference RC_DUMP reads the view's hdr buffer)
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub fn uniform_init<T: Pod>(device: &wgpu::Device, label: &str, data: &T) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(data),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

/// Compute pipeline with entry point `main` from a composed source (see `shaders::Pipe`).
pub fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: impl Fn() -> String + Send + Sync + 'static,
    layouts: &[&wgpu::BindGroupLayout],
) -> Pipe<wgpu::ComputePipeline> {
    compute_pipeline_entry(device, label, source, "main", layouts)
}

pub fn compute_pipeline_entry(
    device: &wgpu::Device,
    label: &str,
    source: impl Fn() -> String + Send + Sync + 'static,
    entry: &str,
    layouts: &[&wgpu::BindGroupLayout],
) -> Pipe<wgpu::ComputePipeline> {
    compute_pipe(device, label, source, entry, layouts, false)
}

/// As [`compute_pipeline_entry`], compiled on its first `get` (passes that only some settings run).
pub fn lazy_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: impl Fn() -> String + Send + Sync + 'static,
    entry: &str,
    layouts: &[&wgpu::BindGroupLayout],
) -> Pipe<wgpu::ComputePipeline> {
    compute_pipe(device, label, source, entry, layouts, true)
}

fn compute_pipe(
    device: &wgpu::Device,
    label: &str,
    source: impl Fn() -> String + Send + Sync + 'static,
    entry: &str,
    layouts: &[&wgpu::BindGroupLayout],
    lazy: bool,
) -> Pipe<wgpu::ComputePipeline> {
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(|l| Some(*l)).collect();
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    let (label_s, entry) = (label.to_string(), entry.to_string());
    let build = move |device: &wgpu::Device, module: &wgpu::ShaderModule| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&label_s),
            layout: Some(&pl),
            module,
            entry_point: Some(&entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    if lazy { Pipe::lazy(device, label, source, build) } else { Pipe::new(device, label, source, build) }
}

/// Uniform buffer binding with a dynamic offset.
pub fn dyn_uniform_entry(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size) },
        count: None,
    }
}

pub fn dispatch_1d(pass: &mut wgpu::ComputePass, count: u32) {
    if count == 0 {
        return;
    }
    let groups = count.div_ceil(64);
    let x = groups.min(65535);
    let y = groups.div_ceil(x);
    pass.dispatch_workgroups(x, y, 1);
}

/// WGSL module, without naga's runtime checks (bounds checks, forced loop bounding): they cost ~20% of the view
/// pass on Metal. All shader loops here are bounded. Env `WGSL_CHECKED=1` restores them.
pub use shader_registry::shader_module;
