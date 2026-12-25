//! Lens glare (shaders/flare.wgsl): the view's linear radiance convolved with a lens's point spread function by FFT.
//! It follows bevy_lens_flare (github.com/aevyrie/bevy_lens_flare): the same PSF (`flare/psf.rs`: Fraunhofer
//! diffraction at an n-blade iris with dust and scratches, summed over wavelength, plus a power-law halo for scatter in
//! the glass), the same convolution, the same defaults and its optional firefly clamp. Its ghosts, off by default
//! there, and its Bloom-matching kernel are not part of it.
//!
//! The glare conserves energy: each pixel keeps `1 - k` of its light and the glare carries the other `k`
//! ([`glare_fraction`]: about 1% at the defaults, what a real lens's diffraction puts into its spikes at f/8), so it
//! shows only around sources far brighter than their surroundings. The convolution runs on an N×N grid with the
//! image averaged down into its top-left half and the rest zero, so light doesn't wrap around the screen; its cost
//! doesn't depend on the glare's size.
//!
//! It runs before temporal antialiasing, on the view pass's samples, and TAA (taa.rs) adds the glare as it reads
//! them: the glare goes through TAA's history with the image, so it doesn't pulse with small, very bright lights that
//! TAA doesn't fully settle, and a moving light keeps all of its glare. Most of its cost is the downsample's
//! full-resolution read of the samples; the transforms take about a fifth. With TAA off, `composite` adds it to the
//! hdr buffer and tonemaps. The viewer skips it in the reference, split and diff views and in debug views, so the
//! reference dumps and diff statistics see the image without glare.
//!
//! Fireflies (setting flareFireflies, off by default): the downsample limits each pixel's luminance to the brightest
//! of its eight neighbours', so a lone bright pixel of specular aliasing doesn't spread flickering glare. For
//! viewing without TAA, which otherwise averages them out.

mod psf;

use crate::gpu_util::*;
use bevy::math::UVec2;

/// The side of the square FFT grid. The image fills half of it along its longer side: at 1280×800 a grid texel is
/// 10×10 pixels, which leaves the starburst's core at its smallest (2.44 texels) about 25 pixels across, and the
/// transforms at about 0.07 ms (a 512 grid halves both, at three times the cost).
const N: u32 = 256;
/// The starburst's central disk radius, as a fraction of the image's height (at least about two grid texels).
const STARBURST_SIZE: f32 = 0.004;
/// The share of the glare that is a smooth halo rather than the diffraction starburst.
const HALO: f32 = 0.15;
const HALO_FALLOFF: f32 = 2.5;
/// The lens's f-number, which sets how much light diffraction moves into the spikes.
const F_NUMBER: f32 = 8.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlareU {
    region: [u32; 2],
    res: [u32; 2],
    intensity: f32,
    expo: f32,
    fireflies: u32,
    _p: f32,
}

pub struct Flare {
    layout: wgpu::BindGroupLayout,
    rows_forward: Pipe<wgpu::ComputePipeline>,
    columns_glare: Pipe<wgpu::ComputePipeline>,
    rows_inverse: Pipe<wgpu::ComputePipeline>,
    composite: Pipe<wgpu::ComputePipeline>,
    sampler: wgpu::Sampler,
    target: Option<Target>,
    /// this frame's glare fraction: 0 when the glare doesn't run
    k: f32,
    /// this frame's glare is composited by `encode_composite` (TAA off) rather than by TAA
    composite_on: bool,
}

struct Target {
    res: UVec2,
    /// the image's size in the grid
    region: UVec2,
    /// rows (into grid A) and inverse rows (from grid B into the glare texture); columns (grid A into grid B);
    /// composite
    groups: [wgpu::BindGroup; 3],
    /// the glare over the image region (TAA reads it)
    glare: wgpu::TextureView,
    u: wgpu::Buffer,
    kernel: wgpu::Buffer,
    /// the iris blade count the kernel was built for
    built: Option<u32>,
}

/// The image region's size in an `n` grid: half the grid along the image's longer side.
fn image_region(n: u32, size: UVec2) -> UVec2 {
    let long = n / 2;
    let short = |a: u32, b: u32| ((long * a) as f32 / b as f32).round().max(1.0) as u32;
    if size.x >= size.y { UVec2::new(long, short(size.y, size.x)) } else { UVec2::new(short(size.x, size.y), long) }
}

/// The airy radius of a real lens at `f_number`, as a fraction of the height of a full-frame sensor: 1.22 λ N / 24 mm,
/// at 550 nm.
fn real_airy_fraction(f_number: f32) -> f32 {
    1.22 * 550e-9 * f_number / 0.024
}

/// The share of each pixel's light that goes into the glare. Far from its core, a diffraction pattern holds energy in
/// proportion to its size, so a pattern drawn `k` times larger than a real lens's is weighted by `1 / k` to put the
/// same light into its spikes. The halo is extra, on top of the diffraction. `intensity` 1 matches a real lens.
fn glare_fraction(intensity: f32, region: UVec2) -> f32 {
    let airy = psf::effective_airy_radius(STARBURST_SIZE * region.y as f32, N as usize);
    let drawn = airy / region.y as f32;
    let diffraction = real_airy_fraction(F_NUMBER) / drawn;
    (intensity.max(0.0) * diffraction / (1.0 - HALO)).min(1.0)
}

impl Flare {
    pub fn new(device: &wgpu::Device) -> Self {
        let tex = wgpu::BindGroupLayoutEntry {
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
            "flare",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
                tex,
                sampler_entry(6),
                storage_tex_entry(7, wgpu::TextureFormat::Rgba16Float),
                storage_entry(8, false),
            ],
        );
        let source = || {
            src("flare.wgsl")
                .replace("const N: u32 = 256u;", &format!("const N: u32 = {N}u;"))
                .replace("const LOG2_N: u32 = 8u;", &format!("const LOG2_N: u32 = {}u;", N.trailing_zeros()))
        };
        let mk = |e: &str| compute_pipeline_entry(device, &format!("flare {e}"), source, e, &[&layout]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("flare"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            rows_forward: mk("rows_forward"),
            columns_glare: mk("columns_glare"),
            rows_inverse: mk("rows_inverse"),
            composite: mk("composite"),
            layout,
            sampler,
            target: None,
            k: 0.0,
            composite_on: false,
        }
    }

    /// (Re)build the grids and the glare texture for the view pass's samples (`samples`), the resolved image (`hdr`)
    /// and the output texture. The kernel is built on the first `prepare` with the glare on.
    pub fn set_target(&mut self, device: &wgpu::Device, samples: &wgpu::Buffer, hdr: &wgpu::Buffer, out: &wgpu::TextureView, res: UVec2) {
        let region = image_region(N, res);
        // the image region is at most N / 2 tall, and rows below it stay zero: both grids hold N / 2 rows
        let grid_bytes = (N as u64) * (N as u64) * 16;
        let a = storage_zeroed(device, "flare grid a", grid_bytes / 2);
        let b = storage_zeroed(device, "flare grid b", grid_bytes / 2);
        let kernel = storage_zeroed(device, "flare kernel", (N as u64 / 2 + 1) * N as u64 * 8);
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
        let glare = mk_tex("flare glare", region);
        let dummy = mk_tex("flare dummy", UVec2::ONE);
        let u = uniform_init(device, "flare u", &FlareU { region: region.to_array(), res: res.to_array(), intensity: 0.0, expo: 1.0, fireflies: 0, _p: 0.0 });
        let bg = |data: &wgpu::Buffer, spectrum: &wgpu::Buffer, read: &wgpu::TextureView, write: &wgpu::TextureView| {
            bind_group(
                device,
                "flare",
                &self.layout,
                &[
                    u.as_entire_binding(),
                    samples.as_entire_binding(),
                    data.as_entire_binding(),
                    spectrum.as_entire_binding(),
                    kernel.as_entire_binding(),
                    wgpu::BindingResource::TextureView(read),
                    wgpu::BindingResource::Sampler(&self.sampler),
                    wgpu::BindingResource::TextureView(write),
                    hdr.as_entire_binding(),
                ],
            )
        };
        let groups = [bg(&a, &b, &dummy, &glare), bg(&b, &a, &dummy, &glare), bg(&a, &b, &glare, out)];
        self.target = Some(Target { res, region, groups, glare, u, kernel, built: None });
    }

    /// Per-frame settings; builds the kernel when the glare is on and the iris changed (on the CPU, tens of ms).
    /// `composite`: TAA is off this frame, so `encode_composite` adds the glare. Returns the glare's share of the
    /// light for TAA to add (0 when the glare doesn't run this frame).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&mut self, uploads: &mut crate::gpu_util::Uploads, on: bool, intensity: f32, blades: u32, fireflies: bool, expo: f32, composite: bool) -> f32 {
        self.k = 0.0;
        self.composite_on = false;
        let Some(t) = &mut self.target else { return 0.0 };
        if !on {
            return 0.0;
        }
        if t.built != Some(blades) {
            let settings = psf::GlareSettings {
                aperture: psf::Aperture { blades, ..Default::default() },
                airy_radius: STARBURST_SIZE * t.region.y as f32,
                halo: HALO,
                halo_falloff: HALO_FALLOFF,
            };
            #[cfg(not(target_arch = "wasm32"))]
            let t0 = std::time::Instant::now();
            let kernel = psf::glare_kernel(&settings, N as usize);
            #[cfg(not(target_arch = "wasm32"))]
            bevy::log::info!("flare: glare kernel for a {N}x{N} grid built in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            // columns 0 ..= N / 2, column-major, as half floats: the column pass reads it so
            let n = N as usize;
            let h = |x: f32| half::f16::from_f32(x).to_bits() as u32;
            let packed: Vec<[u32; 2]> = (0..(n / 2 + 1) * n)
                .map(|i| {
                    let k = kernel[(i % n) * n + i / n];
                    [h(k[0]) | h(k[1]) << 16, h(k[2])]
                })
                .collect();
            uploads.write_buffer(&t.kernel, 0, bytemuck::cast_slice(&packed));
            t.built = Some(blades);
        }
        let ready = self.rows_forward.get().is_some() && self.columns_glare.get().is_some() && self.rows_inverse.get().is_some();
        if !ready || (composite && self.composite.get().is_none()) {
            return 0.0;
        }
        let u = FlareU {
            region: t.region.to_array(),
            res: t.res.to_array(),
            intensity: glare_fraction(intensity, t.region),
            expo,
            fireflies: fireflies as u32,
            _p: 0.0,
        };
        uploads.write_buffer(&t.u, 0, bytemuck::bytes_of(&u));
        self.k = u.intensity;
        self.composite_on = composite && u.intensity > 0.0;
        self.k
    }

    /// The glare texture (the image region's glare, which TAA samples); None before `set_target`.
    pub fn glare(&self) -> Option<&wgpu::TextureView> {
        self.target.as_ref().map(|t| &t.glare)
    }

    /// The glare from the view pass's samples, into the glare texture: before TAA.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        let Some(t) = &self.target else { return };
        let (Some(rows_forward), Some(columns_glare), Some(rows_inverse)) = (self.rows_forward.get(), self.columns_glare.get(), self.rows_inverse.get()) else {
            return;
        };
        if self.k <= 0.0 {
            return;
        }
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("flare"), timestamp_writes: timer.writes("flare") });
        // rows below the image region are zero, so only its rows are transformed, forward and back
        pass.set_bind_group(0, &t.groups[0], &[]);
        pass.set_pipeline(&rows_forward);
        pass.dispatch_workgroups(t.region.y, 1, 1);
        // a column and its mirror per workgroup
        pass.set_bind_group(0, &t.groups[1], &[]);
        pass.set_pipeline(&columns_glare);
        pass.dispatch_workgroups(N / 2 + 1, 1, 1);
        pass.set_bind_group(0, &t.groups[0], &[]);
        pass.set_pipeline(&rows_inverse);
        pass.dispatch_workgroups(t.region.y, 1, 1);
    }

    /// With TAA off: the glare added to the hdr buffer and the result tonemapped into the output. After TAA's copy of
    /// the samples into the hdr buffer.
    pub fn encode_composite(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        let (Some(t), Some(composite)) = (&self.target, self.composite.get()) else { return };
        if !self.composite_on {
            return;
        }
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("flare composite"), timestamp_writes: timer.writes("flare composite") });
        pass.set_bind_group(0, &t.groups[2], &[]);
        pass.set_pipeline(&composite);
        pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At f/8 the default glare matches real diffraction with about 1% of the light at 1280×800.
    #[test]
    fn glare_fraction_follows_the_lens() {
        let region = image_region(N, UVec2::new(1280, 800));
        assert_eq!(region, UVec2::new(N / 2, N * 5 / 16));
        let k = glare_fraction(1.0, region);
        let airy = psf::effective_airy_radius(STARBURST_SIZE * region.y as f32, N as usize);
        let matched = k * (1.0 - HALO) * airy / region.y as f32;
        assert!((matched / real_airy_fraction(F_NUMBER) - 1.0).abs() < 1e-4);
        assert!((0.005..0.03).contains(&k), "{k}");
    }
}
