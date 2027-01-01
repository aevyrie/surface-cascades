//! Places probes on the GPU (shaders/place.wgsl): each frame the cells a scrolled ring window takes in are snapped to
//! their surfaces, a level's slots go to its cells by rank, and the links follow. What changed is listed in `Fresh`.

/// The slots that changed this frame, for the passes after the placement: a dispatch's sizes (workgroups of 64, one
/// thread per entry; 1; 1), the number of entries, then the entries: the global probe, with these bits.
pub struct Fresh {
    pub buf: wgpu::Buffer,
}

/// words before `Fresh`'s entries
pub const FRESH_LIST: u32 = 4;
/// the slot took back the cell it last held, with the same probe: its light is its own
pub const FRESH_KEEP: u32 = 1 << 31;
/// it starts with light of its own, yet needs its first update
pub const FRESH_LIT: u32 = 1 << 30;
/// its probe stayed: only its parents changed
pub const FRESH_LINKS: u32 = 1 << 29;
/// the global probe in an entry
pub const FRESH_PROBE: u32 = FRESH_LINKS - 1;

impl Fresh {
    pub fn new(device: &wgpu::Device, probes: u32) -> Self {
        Self {
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fresh slots"),
                size: (FRESH_LIST + probes) as u64 * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }
}
