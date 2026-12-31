//! Small raw-wgpu helpers shared by the solver and viewer passes.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub use crate::shaders::{src, Pipe};

/// Per-frame uniform, mirrors `struct Frame` in shaders/common.wgsl.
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
    /// camera-relative LOD: (camera xyz, R), (on, band, lodHit c0, -)
    pub lod: [f32; 4],
    pub lod2: [f32; 4],
    pub num_rects: [u32; 4],
    /// x = tan of the sun's angular radius
    pub sun_ext: [f32; 4],
    /// x = Solver::static_lights, y = the frame the moving geometry last changed, z = whether it moves other than
    /// as the mesh movers (Solver::vis_stamps), w = FrameState::now (f32 bits)
    pub static_lights: [u32; 4],
    /// rectangle lights: per light (corner, e1, e2, radiance); last (the shaders declare the scene's tier of them)
    pub rects: [[f32; 4]; 4 * crate::scenes::MAX_RECTS],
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

pub fn cube_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::Cube, multisampled: false },
        count: None,
    }
}

/// A texture of half floats that compute passes write and sample.
pub fn half_texture(device: &wgpu::Device, label: &str, size: bevy::math::UVec2) -> wgpu::TextureView {
    half_texture_for(device, label, size, wgpu::TextureUsages::empty())
}

/// The same, for `more` as well.
pub fn half_texture_for(device: &wgpu::Device, label: &str, size: bevy::math::UVec2, more: wgpu::TextureUsages) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | more,
            view_formats: &[],
        })
        .create_view(&Default::default())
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
    if !perf_serial() {
        return device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
    }
    // serial accounting: a tail no shader reads, which serial_barrier writes
    let at = (std::mem::size_of::<T>() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
    let mut bytes = bytemuck::bytes_of(data).to_vec();
    bytes.resize((at + SERIAL_TAIL) as usize, 0);
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    SERIAL_BUFS.lock().unwrap().push((buf.clone(), at));
    buf
}

/// PERF_SERIAL (accounting runs): every timed pass runs alone. Passes that share no resource may otherwise overlap on
/// the GPU (Metal orders passes by the resources they share), and a pass's timestamps then include the other's work.
/// Here every uniform buffer (uniform_init) gets a tail no shader reads, and serial_barrier, before each timed pass,
/// writes the tails: the write waits for every earlier pass that binds one of them, and every later one waits for
/// the write, so the timed passes, which all bind one, run one after another. Off in normal runs.
pub fn perf_serial() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("PERF_SERIAL").is_some_and(|v| v != "0"))
}
const SERIAL_TAIL: u64 = 16;
static SERIAL_BUFS: std::sync::Mutex<Vec<(wgpu::Buffer, u64)>> = std::sync::Mutex::new(Vec::new());
/// before a timed pass (PERF_SERIAL; else nothing)
pub fn serial_barrier(enc: &mut wgpu::CommandEncoder) {
    if !perf_serial() {
        return;
    }
    for (b, at) in SERIAL_BUFS.lock().unwrap().iter() {
        enc.clear_buffer(b, *at, Some(SERIAL_TAIL));
    }
}

/// Compute pipeline with entry point `main` from a composed source (see `shaders::Pipe`), of which the module holds what the
/// entry point reaches (`shader_registry::prune`).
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
    {
        let mut entries = PIPE_ENTRIES.lock().unwrap();
        if let Err(e) = claim_label(entries.get_or_insert_with(Default::default), label, entry) {
            panic!("{e}");
        }
    }
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(|l| Some(*l)).collect();
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    let (label_s, entry) = (label.to_string(), entry.to_string());
    // only what this entry point reaches, so that scenes that differ elsewhere share the pipeline
    let of = entry.clone();
    let source = move || shader_registry::prune(source(), &of);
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

/// The entry point each compute pipe's label names, for the life of the process. `Pipe` caches pipes by label and
/// source, not entry point: a second entry point of one source under the same label would be handed the first's
/// pipeline, and its dispatches would run the other kernel.
static PIPE_ENTRIES: std::sync::Mutex<Option<std::collections::HashMap<String, String>>> = std::sync::Mutex::new(None);

/// Record that `label` names the pipe of entry point `entry`; an error if it already names another.
fn claim_label(entries: &mut std::collections::HashMap<String, String>, label: &str, entry: &str) -> Result<(), String> {
    match entries.get(label) {
        Some(e) if e != entry => Err(format!("compute pipe '{label}' is entry point '{e}' and '{entry}': each entry point needs a label of its own")),
        Some(_) => Ok(()),
        None => {
            entries.insert(label.to_string(), entry.to_string());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A label names one entry point: the pipe cache keys on it, so reusing it for another would alias the two.
    #[test]
    fn a_label_names_one_entry_point() {
        let mut m = std::collections::HashMap::new();
        assert!(claim_label(&mut m, "flare rows_forward", "rows_forward").is_ok());
        assert!(claim_label(&mut m, "flare rows_forward", "rows_forward").is_ok());
        assert!(claim_label(&mut m, "flare rows_forward", "rows_inverse").is_err());
    }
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

/// A frame's buffer writes, staged together: `write_buffer` keeps the bytes, and `flush` uploads them all with one queue
/// write and copies each to its place at the start of the frame's commands. (A queue write of its own allocates and
/// maps a staging buffer; on D3D12 that costs tens of µs each, whatever its size.) Later writes land over earlier ones;
/// the queue's own writes land before all of them.
#[derive(Default)]
pub struct Uploads {
    buf: Option<wgpu::Buffer>,
    data: Vec<u8>,
    /// source (None: `data`), the offset in it, destination, its offset, bytes
    copies: Vec<(Option<wgpu::Buffer>, u64, wgpu::Buffer, u64, u64)>,
}

impl Uploads {
    /// As `Queue::write_buffer`: offset and length in multiples of 4 bytes.
    pub fn write_buffer(&mut self, dst: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.copies.push((None, self.data.len() as u64, dst.clone(), offset, bytes.len() as u64));
            self.data.extend_from_slice(bytes);
        }
    }

    /// Copy `n` bytes of `src` from `at` on to `dst`, in order with the writes.
    pub fn copy(&mut self, src: &wgpu::Buffer, at: u64, dst: &wgpu::Buffer, offset: u64, n: u64) {
        self.copies.push((Some(src.clone()), at, dst.clone(), offset, n));
    }

    /// Encode what was written since the last flush (before any pass that reads it).
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        if self.copies.is_empty() {
            return;
        }
        let size = self.data.len() as u64;
        if self.buf.as_ref().is_none_or(|b| b.size() < size) {
            self.buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("uploads"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let buf = self.buf.as_ref().unwrap();
        if size > 0 {
            queue.write_buffer(buf, 0, &self.data);
        }
        for (src, at, dst, to, n) in self.copies.drain(..) {
            enc.copy_buffer_to_buffer(src.as_ref().unwrap_or(buf), at, &dst, to, n);
        }
        self.data.clear();
    }
}

/// The GPU's memory in bytes, as its backend reports it: DX12 the adapter's own video memory, Vulkan the largest heap
/// on the device, Metal the most the system recommends the app to use. None: unknown.
#[cfg(not(target_arch = "wasm32"))]
pub fn gpu_memory(adapter: &wgpu::Adapter) -> Option<u64> {
    // SAFETY (all of them): the handles are only read, while the adapter lives
    #[cfg(windows)]
    if let Some(a) = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() } {
        return unsafe { a.raw_adapter().GetDesc1() }.ok().map(|d| d.DedicatedVideoMemory as u64);
    }
    #[cfg(any(windows, target_os = "linux"))]
    if let Some(a) = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() } {
        let m = unsafe { a.shared_instance().raw_instance().get_physical_device_memory_properties(a.raw_physical_device()) };
        // (bit 0: DEVICE_LOCAL)
        return m.memory_heaps_as_slice().iter().filter(|h| h.flags.as_raw() & 1 != 0).map(|h| h.size).max();
    }
    #[cfg(target_os = "macos")]
    if let Some(a) = unsafe { adapter.as_hal::<wgpu::hal::api::Metal>() } {
        use objc2_metal::MTLDevice;
        return Some(a.raw_device().recommendedMaxWorkingSetSize());
    }
    let _ = adapter;
    None
}
