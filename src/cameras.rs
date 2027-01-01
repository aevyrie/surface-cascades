//! The cameras that look at the world (shaders/cameras.wgsl). Probes, slots, lists and field bricks belong to the world;
//! a camera only asks for some of them and ranks them, and the best rank over all cameras counts.

use bytemuck::{Pod, Zeroable};

/// cameras.wgsl `Camera`
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq, Debug)]
pub struct Camera {
    /// w = tan of half the vertical field of view
    pub eye: [f32; 4],
    /// w = a pixel's width over its distance
    pub fw: [f32; 4],
    /// w = width / height
    pub rt: [f32; 4],
    pub up: [f32; 4],
}

impl Camera {
    /// `v` drawn with `rows` rows of pixels.
    pub fn new(v: &crate::rings::View, rows: f32) -> Self {
        Self {
            eye: v.eye.extend(v.tan_h).to_array(),
            fw: v.fw.extend(2.0 * v.tan_h / rows.max(1.0)).to_array(),
            rt: v.rt.extend(v.aspect).to_array(),
            up: v.up.extend(0.0).to_array(),
        }
    }
}

/// The list on the GPU, exactly as long as there are cameras (the shaders go by its length).
pub struct Cameras {
    pub buf: wgpu::Buffer,
    n: usize,
}

impl Cameras {
    pub fn new(device: &wgpu::Device, cams: &[Camera]) -> Self {
        assert!(!cams.is_empty(), "no camera");
        Self { buf: crate::gpu_util::storage_init(device, "cameras", cams), n: cams.len() }
    }

    /// This frame's cameras. Whether `buf` is a new one, to be bound again: their number changed.
    #[must_use]
    pub fn set(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cams: &[Camera]) -> bool {
        if cams.len() != self.n {
            *self = Self::new(device, cams);
            return true;
        }
        queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(cams));
        false
    }
}
