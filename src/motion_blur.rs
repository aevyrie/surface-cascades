//! Motion blur (shaders/motion_blur.wgsl): the reconstruction filter of Bevy's branch `motion-blur-reconstruction-filter`
//! (crates/bevy_post_process/src/motion_blur, MIT OR Apache-2.0) at half resolution, with its velocity history. Each
//! pixel gathers along the fastest motion nearby and along its own, so things blur past their silhouettes, over what is
//! around them, and turning ones along their curve.
//!
//! It runs on the resolved image: TAA (taa.rs) then writes that untonemapped to `scene`, and the last pass here writes
//! the output texture. Its motion is TAA's: the camera's from the samples' distances, movers' and skinned bodies' from
//! the raster G-buffer. In a frame where neither the camera nor anything else moves, and in the first one after a camera
//! cut (`FrameState::cuts`), it doesn't run, and TAA writes the output itself.

use crate::gpu_util::*;
use bevy::math::UVec2;
use bytemuck::{Pod, Zeroable};

/// motion_blur.wgsl TILE_SIZE
const TILE: u32 = 16;
/// The share of a frame that the shutter is open, the most samples per direction, and the longest blur to each side as
/// a share of the image's width: the branch's defaults.
const SHUTTER_ANGLE: f32 = 0.5;
const SAMPLES: u32 = 8;
const MAX_BLUR: f32 = 0.05;

const HALF: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const TILE_DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurU {
    /// eye (w: tan_h), rt, up, fw: this frame's and the last one's
    cam: [[f32; 4]; 4],
    prev: [[f32; 4]; 4],
    res: [f32; 2],
    jit: [f32; 2],
    expo: f32,
    shutter_angle: f32,
    max_blur: f32,
    samples: u32,
    moves: u32,
    /// 1: the history is of the frame before this one
    history: u32,
    _p: [u32; 2],
}

/// What the passes read of the frame and write to.
#[derive(Clone)]
struct Inputs {
    raw: wgpu::TextureView,
    motion: wgpu::TextureView,
    out: wgpu::TextureView,
    res: UVec2,
}

/// The passes' textures, held while the blur is on.
struct Target {
    scene: wgpu::TextureView,
    /// by which of the two histories is read (the other is written)
    history: [wgpu::BindGroup; 2],
    prepare: [wgpu::BindGroup; 2],
    scatter: wgpu::BindGroup,
    cross: wgpu::BindGroup,
    gather: wgpu::BindGroup,
    smooth: wgpu::BindGroup,
    upsample: wgpu::BindGroup,
    neighbor: wgpu::TextureView,
    cross_neighbor: wgpu::TextureView,
    tile_depth: wgpu::TextureView,
    tiles: UVec2,
}

struct Layouts {
    history: wgpu::BindGroupLayout,
    prepare: wgpu::BindGroupLayout,
    scatter: wgpu::BindGroupLayout,
    cross: wgpu::BindGroupLayout,
    gather: wgpu::BindGroupLayout,
    smooth: wgpu::BindGroupLayout,
    upsample: wgpu::BindGroupLayout,
}

pub struct MotionBlur {
    l: Layouts,
    history: Pipe<wgpu::ComputePipeline>,
    prepare: Pipe<wgpu::ComputePipeline>,
    scatter: Pipe<wgpu::RenderPipeline>,
    cross: Pipe<wgpu::RenderPipeline>,
    gather: Pipe<wgpu::ComputePipeline>,
    smooth: Pipe<wgpu::ComputePipeline>,
    upsample: Pipe<wgpu::ComputePipeline>,
    u: wgpu::Buffer,
    sampler: wgpu::Sampler,
    inputs: Option<Inputs>,
    target: Option<Target>,
    /// the last frame's camera (BlurU::cam) and its FrameState::cuts
    prev: Option<([[f32; 4]; 4], u32)>,
    /// blur this frame
    active: bool,
    rd: usize,
}

fn source() -> String {
    format!("{}\n{}", src("camera.wgsl"), src("motion_blur.wgsl"))
}

impl MotionBlur {
    /// Its pipelines compile on the first `ready`.
    pub fn new(device: &wgpu::Device) -> Self {
        let tex = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let compute = wgpu::ShaderStages::COMPUTE;
        // a pass's: the uniform, the textures it reads, those it writes, the sampler
        let mk = |label: &str, reads: &[u32], writes: &[u32], samp: bool| {
            let mut e = vec![uniform_entry(0)];
            e.extend(reads.iter().map(|&b| tex(b, compute)));
            e.extend(samp.then(|| sampler_entry(19)));
            e.extend(writes.iter().map(|&b| storage_tex_entry(b, HALF)));
            layout(device, label, &e)
        };
        let l = Layouts {
            history: mk("blur history", &[1, 2, 5], &[6, 8], false),
            prepare: mk("blur prepare", &[1, 2, 5, 7], &[10, 12], false),
            scatter: layout(device, "blur scatter", &[tex(11, wgpu::ShaderStages::VERTEX)]),
            cross: layout(device, "blur cross scatter", &[tex(11, wgpu::ShaderStages::VERTEX), tex(13, wgpu::ShaderStages::FRAGMENT)]),
            gather: mk("blur gather", &[9, 11, 13, 14, 15], &[20], false),
            smooth: mk("blur smooth", &[9, 13, 15, 16], &[21, 22], true),
            upsample: mk("blur upsample", &[9, 13, 15, 17, 18], &[23], true),
        };
        let pipe = |label: &str, entry: &str, l: &wgpu::BindGroupLayout| lazy_compute_pipeline(device, label, source, entry, &[l]);
        let draw = |label: &'static str, entry: &'static str, l: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(l)], immediate_size: 0 });
            Pipe::lazy(device, label, source, move |device, module| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState { module, entry_point: Some("scatter_vertex"), compilation_options: Default::default(), buffers: &[] },
                    primitive: Default::default(),
                    // (the depth is the speed: each tile keeps the fastest)
                    depth_stencil: Some(wgpu::DepthStencilState { format: TILE_DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Greater), stencil: Default::default(), bias: Default::default() }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState { module, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(HALF.into())] }),
                    multiview_mask: None,
                    cache: None,
                })
            })
        };
        Self {
            history: pipe("blur history", "history_fit", &l.history),
            prepare: pipe("blur prepare", "prepare", &l.prepare),
            scatter: draw("blur scatter", "scatter_fragment", &l.scatter),
            cross: draw("blur cross scatter", "cross_scatter_fragment", &l.cross),
            gather: pipe("blur gather", "gather", &l.gather),
            smooth: pipe("blur smooth", "smooth_low", &l.smooth),
            upsample: pipe("blur upsample", "upsample", &l.upsample),
            l,
            u: uniform_init(device, "blur u", &BlurU::zeroed()),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor { label: Some("blur"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() }),
            inputs: None,
            target: None,
            prev: None,
            active: false,
            rd: 0,
        }
    }

    /// Whether its pipelines have compiled; starts them if nothing has.
    pub fn ready(&self) -> bool {
        // (each `get` starts one)
        [&self.history, &self.prepare, &self.gather, &self.smooth, &self.upsample].iter().filter(|p| p.get().is_some()).count() == 5
            && [&self.scatter, &self.cross].iter().filter(|p| p.get().is_some()).count() == 2
    }

    /// `raw`: the view pass's samples; `motion`: the G-buffer's motion of moving surfaces; `out`: the tonemapped output.
    pub fn set_target(&mut self, raw: &wgpu::TextureView, motion: &wgpu::TextureView, out: &wgpu::TextureView, res: UVec2) {
        self.inputs = Some(Inputs { raw: raw.clone(), motion: motion.clone(), out: out.clone(), res });
        (self.target, self.prev) = (None, None);
    }

    /// Makes the textures while the blur is `on` and lets them go while it is off. Where TAA writes the resolved image for it.
    pub fn fit(&mut self, device: &wgpu::Device, on: bool) -> Option<&wgpu::TextureView> {
        if !on {
            (self.target, self.prev, self.active) = (None, None, false);
        } else if self.target.is_none() {
            self.target = self.inputs.as_ref().map(|i| self.target_for(device, i));
        }
        self.target.as_ref().map(|t| &t.scene)
    }

    fn target_for(&self, device: &wgpu::Device, i: &Inputs) -> Target {
        let (half, tiles) = (i.res.map(|x| x.div_ceil(2)), i.res.map(|x| x.div_ceil(TILE)));
        let tex = |label, size| half_texture(device, label, size);
        let drawn = |label, format, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: tiles.x, height: tiles.y, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let (scene, prepared) = (tex("blur scene", i.res), tex("blur prepared", i.res));
        let hist = [tex("blur history a", half), tex("blur history b", half)];
        let (turns, tile_max) = (tex("blur turns", half), tex("blur tile max", tiles));
        let (gathered, smoothed, layer) = (tex("blur gathered", half), tex("blur smoothed", half), tex("blur layer", half));
        let neighbor = drawn("blur neighbor max", HALF, wgpu::TextureUsages::TEXTURE_BINDING);
        let cross_neighbor = drawn("blur cross neighbor max", HALF, wgpu::TextureUsages::TEXTURE_BINDING);
        let tile_depth = drawn("blur tile depth", TILE_DEPTH, wgpu::TextureUsages::empty());
        let v = wgpu::BindingResource::TextureView;
        let bg = |label, l: &wgpu::BindGroupLayout, e: &[(u32, wgpu::BindingResource)]| {
            let entries: Vec<_> = e.iter().map(|(binding, r)| wgpu::BindGroupEntry { binding: *binding, resource: r.clone() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: l, entries: &entries })
        };
        let u = || (0, self.u.as_entire_binding());
        let samp = || (19, wgpu::BindingResource::Sampler(&self.sampler));
        Target {
            history: [0, 1].map(|rd| bg("blur history", &self.l.history, &[u(), (1, v(&i.raw)), (2, v(&i.motion)), (5, v(&hist[rd])), (6, v(&hist[1 - rd])), (8, v(&turns))])),
            prepare: [0, 1].map(|rd| bg("blur prepare", &self.l.prepare, &[u(), (1, v(&i.raw)), (2, v(&i.motion)), (5, v(&hist[1 - rd])), (7, v(&turns)), (10, v(&prepared)), (12, v(&tile_max))])),
            scatter: bg("blur scatter", &self.l.scatter, &[(11, v(&tile_max))]),
            cross: bg("blur cross scatter", &self.l.cross, &[(11, v(&tile_max)), (13, v(&neighbor))]),
            gather: bg("blur gather", &self.l.gather, &[u(), (9, v(&prepared)), (11, v(&tile_max)), (13, v(&neighbor)), (14, v(&cross_neighbor)), (15, v(&scene)), (20, v(&gathered))]),
            smooth: bg("blur smooth", &self.l.smooth, &[u(), (9, v(&prepared)), (13, v(&neighbor)), (15, v(&scene)), (16, v(&gathered)), samp(), (21, v(&smoothed)), (22, v(&layer))]),
            upsample: bg("blur upsample", &self.l.upsample, &[u(), (9, v(&prepared)), (13, v(&neighbor)), (15, v(&scene)), (17, v(&smoothed)), (18, v(&layer)), samp(), (23, v(&i.out))]),
            scene,
            neighbor,
            cross_neighbor,
            tile_depth,
            tiles,
        }
    }

    /// Whether this frame's image is blurred (`fit` came before). `resolved`: TAA resolves it, with its samples off the pixel
    /// centres by `jit`; `moves`: something other than the camera moved since the last frame.
    pub fn prepare(&mut self, uploads: &mut Uploads, f: &crate::state::FrameState, resolved: bool, moves: bool, jit: bevy::math::Vec2) {
        // (after frames without blur the history holds older motion)
        let ran = std::mem::take(&mut self.active);
        let Some(i) = self.inputs.as_ref().filter(|_| self.target.is_some() && resolved) else {
            self.prev = None;
            return;
        };
        let cam = camera(f);
        let (prev, cuts) = self.prev.replace((cam, f.cuts)).unwrap_or((cam, f.cuts));
        self.active = cuts == f.cuts && (prev != cam || moves);
        if !self.active {
            return;
        }
        let u = BlurU {
            cam,
            prev,
            res: i.res.as_vec2().to_array(),
            jit: jit.to_array(),
            expo: f.expo,
            shutter_angle: SHUTTER_ANGLE,
            max_blur: MAX_BLUR,
            samples: SAMPLES,
            moves: (f.primary == 2) as u32,
            history: ran as u32,
            _p: [0; 2],
        };
        uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&u));
        self.rd ^= 1;
    }

    /// Whether `prepare` will blur this frame's image, given `moves`: nothing moved across a camera cut.
    pub fn blurs(&self, f: &crate::state::FrameState, moves: bool) -> bool {
        self.prev.map_or(moves, |(p, cuts)| cuts == f.cuts && (moves || p != camera(f)))
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        let (Some(t), Some(i), true) = (&self.target, &self.inputs, self.active) else { return };
        let (half, rd) = (i.res.map(|x| x.div_ceil(2)), self.rd);
        let compute = |enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer, label, runs: &[(&Pipe<wgpu::ComputePipeline>, &wgpu::BindGroup, UVec2)]| {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(label) });
            for (pipe, bg, n) in runs {
                let Some(pipe) = pipe.get() else { return };
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, *bg, &[]);
                pass.dispatch_workgroups(n.x, n.y, 1);
            }
        };
        compute(enc, timer, "blur prepare", &[(&self.history, &t.history[rd], half.map(|x| x.div_ceil(TILE))), (&self.prepare, &t.prepare[rd], t.tiles)]);
        for (label, pipe, bg, view) in [("blur scatter", &self.scatter, &t.scatter, &t.neighbor), ("blur cross scatter", &self.cross, &t.cross, &t.cross_neighbor)] {
            let Some(pipe) = pipe.get() else { return };
            serial_barrier(enc);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.tile_depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                timestamp_writes: timer.render_writes(label),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..6 * t.tiles.x * t.tiles.y, 0..1);
        }
        compute(enc, timer, "blur gather", &[(&self.gather, &t.gather, half.map(|x| x.div_ceil(8)))]);
        compute(enc, timer, "blur smooth", &[(&self.smooth, &t.smooth, half.map(|x| x.div_ceil(8)))]);
        compute(enc, timer, "blur upsample", &[(&self.upsample, &t.upsample, i.res.map(|x| x.div_ceil(8)))]);
    }
}

fn camera(f: &crate::state::FrameState) -> [[f32; 4]; 4] {
    [f.eye.extend(f.tan_h), f.rt.extend(0.0), f.up.extend(0.0), f.fw.extend(0.0)].map(|v| v.to_array())
}
