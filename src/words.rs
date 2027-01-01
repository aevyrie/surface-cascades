//! Words the GPU hands from pass to pass: what one counted is the size of a later one's indirect dispatch, and lies in the
//! buffer of its lists, which the later one writes too, so it can't dispatch from there. A dispatch of one thread
//! (words.wgsl), the first of the later pass, brings them over, and one sets a list's counters to 0 in the pass that fills
//! it: a copy or a clear between two passes would end the GPU's work on
//! passes and begin it again (on Metal 16 µs or more each time).

use crate::gpu_util::{bind_group, compute_pipeline, dyn_uniform_entry, layout, storage_entry, storage_init_usage, Pipe, Uploads};
use crate::shaders::src;
use bytemuck::{Pod, Zeroable};

/// What one dispatch does: per copy the first word of `src`, the first of `dst` and how many; then which words of `src` it sets to
/// 0, from one on and how many; the rest 0.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct Moves {
    pub copy: [[u32; 4]; 2],
    pub zero: [[u32; 4]; 3],
}

pub struct Words {
    pipe: Pipe<wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
    stride: u64,
}

/// Some Moves between two buffers.
pub struct WordMoves {
    bg: wgpu::BindGroup,
    u: wgpu::Buffer,
    stride: u64,
}

impl Words {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = layout(device, "words", &[dyn_uniform_entry(0, size_of::<Moves>() as u64), storage_entry(1, false), storage_entry(2, false)]);
        let pipe = compute_pipeline(device, "words", || src("words.wgsl").to_string(), &[&layout]);
        Self { pipe, layout, stride: (size_of::<Moves>() as u64).next_multiple_of(device.limits().min_uniform_buffer_offset_alignment as u64) }
    }
    pub fn pipe(&self) -> Option<wgpu::ComputePipeline> {
        self.pipe.get()
    }
    pub fn moves(&self, device: &wgpu::Device, src: &wgpu::Buffer, dst: &wgpu::Buffer, moves: &[Moves]) -> WordMoves {
        let u = storage_init_usage(device, "words", &table(moves, self.stride), wgpu::BufferUsages::UNIFORM);
        let one = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &u, offset: 0, size: wgpu::BufferSize::new(size_of::<Moves>() as u64) });
        WordMoves { bg: bind_group(device, "words", &self.layout, &[one, src.as_entire_binding(), dst.as_entire_binding()]), u, stride: self.stride }
    }
}

fn table(moves: &[Moves], stride: u64) -> Vec<u8> {
    let mut bytes = vec![];
    for m in moves {
        bytes.resize(bytes.len().next_multiple_of(stride as usize), 0);
        bytes.extend_from_slice(bytemuck::bytes_of(m));
    }
    bytes
}

impl WordMoves {
    /// Other Moves, as many.
    pub fn write(&self, uploads: &mut Uploads, moves: &[Moves]) {
        uploads.write_buffer(&self.u, 0, &table(moves, self.stride));
    }
    /// Do the i-th, in a pass that then sets its own pipeline and groups.
    pub fn run(&self, pass: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, i: usize) {
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &self.bg, &[(i as u64 * self.stride) as u32]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}
