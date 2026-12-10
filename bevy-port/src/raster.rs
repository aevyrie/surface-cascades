//! Mesh G-buffer raster (port of VS_G / FS_G and loadMaterials in proto/viewer.js): primary visibility for mesh
//! scenes. Vertex pulling from storage buffers; writes world position + material id, normal + valid flag, and
//! textured base colour into three Rgba32Float targets that the view pass reads per pixel.
//! Base-colour textures: one sRGB 2D array, every image resized to a common square size (512/256/128 by count,
//! as proto), mipmapped on the CPU, anisotropic filtering.

use crate::gpu_util::*;
use crate::mesh::TriMesh;
use bevy::math::{UVec2, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

/// CPU-side raster payload (built in the main world, uploaded in the render world).
pub struct RasterData {
    /// per vertex (pos, u), (normal, v)
    pub vp: Vec<[f32; 4]>,
    pub vn: Vec<[f32; 4]>,
    /// per triangle (i0, i1, i2, material)
    pub tri: Vec<[u32; 4]>,
    /// per material (baseColorFactor), (texture layer or -1, alpha cutoff or -1, 0, 0)
    pub mats: Vec<[f32; 8]>,
    /// texture array: layer size, mip chain per layer (RGBA8 sRGB)
    pub tex_size: u32,
    pub layers: Vec<Vec<Vec<u8>>>,
}

impl RasterData {
    pub fn from_mesh(m: &TriMesh) -> Self {
        let t0 = bevy::platform::time::Instant::now();
        // smooth normals (area-weighted) where the file has none
        let mut sn = vec![Vec3::ZERO; m.positions.len()];
        for t in &m.indices {
            let [a, b, c] = t.map(|i| m.positions[i as usize]);
            let fnrm = (b - a).cross(c - a);
            for &i in t {
                sn[i as usize] += fnrm;
            }
        }
        let n = m.positions.len();
        let mut vp = Vec::with_capacity(n);
        let mut vn = Vec::with_capacity(n);
        for i in 0..n {
            let p = m.positions[i];
            let uv = m.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let nl = m.normals.get(i).copied().unwrap_or(Vec3::ZERO);
            let nr = if nl != Vec3::ZERO { nl } else { sn[i].normalize_or_zero() };
            vp.push([p.x, p.y, p.z, uv[0]]);
            vn.push([nr.x, nr.y, nr.z, uv[1]]);
        }
        let tri = m.indices.iter().zip(&m.tri_mat).map(|(t, &mt)| [t[0], t[1], t[2], mt as u32]).collect();

        let mut imgs: Vec<usize> = m.materials.iter().filter_map(|x| x.base_tex).filter(|i| m.images.contains_key(i)).collect();
        imgs.sort();
        imgs.dedup();
        let s = if imgs.len() <= 96 { 512 } else if imgs.len() <= 256 { 256 } else { 128 };
        let decoded: Vec<Option<Vec<Vec<u8>>>> = imgs
            .par_iter()
            .map(|i| {
                let img = image::load_from_memory(&m.images[i]).map_err(|e| eprintln!("base colour texture {i}: {e}")).ok()?;
                let mut lv = image::imageops::resize(&img.to_rgba8(), s, s, image::imageops::FilterType::Triangle);
                let mut chain = vec![lv.as_raw().clone()];
                let mut w = s;
                while w > 1 {
                    w /= 2;
                    lv = image::imageops::resize(&lv, w, w, image::imageops::FilterType::Triangle);
                    chain.push(lv.as_raw().clone());
                }
                Some(chain)
            })
            .collect();
        let mut layer_of = std::collections::HashMap::new();
        let mut layers = vec![];
        for (i, d) in imgs.iter().zip(decoded) {
            if let Some(chain) = d {
                layer_of.insert(*i, layers.len() as f32);
                layers.push(chain);
            }
        }
        let mats = m
            .materials
            .iter()
            .map(|x| {
                let f = x.base_color;
                let layer = x.base_tex.and_then(|i| layer_of.get(&i).copied()).unwrap_or(-1.0);
                [f[0], f[1], f[2], f[3], layer, x.alpha_cut, 0.0, 0.0]
            })
            .collect();
        println!("raster: {} base-colour textures ({s}²), {:.0} ms", layers.len(), t0.elapsed().as_secs_f64() * 1e3);
        Self { vp, vn, tri, mats, tex_size: s, layers }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RasterU {
    pub eye: [f32; 4],
    pub rt: [f32; 4],
    pub up: [f32; 4],
    pub fw: [f32; 4],
    /// tan_h, aspect, near, far
    pub proj: [f32; 4],
}

pub const GBUF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

pub struct RasterPass {
    pipe: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    pub u: wgpu::Buffer,
    n_tri: u32,
}

pub struct GBuffer {
    pub res: UVec2,
    pub views: [wgpu::TextureView; 3],
    depth: wgpu::TextureView,
}

impl GBuffer {
    pub fn new(device: &wgpu::Device, res: UVec2) -> Self {
        let mk = |label, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: res.x.max(1), height: res.y.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Self {
            res,
            views: [mk("gbuf pos", GBUF_FORMAT), mk("gbuf nrm", GBUF_FORMAT), mk("gbuf alb", GBUF_FORMAT)],
            depth: mk("gbuf depth", wgpu::TextureFormat::Depth32Float),
        }
    }
}

impl RasterPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, d: &RasterData) -> Self {
        use wgpu::util::DeviceExt;
        let vs = wgpu::ShaderStages::VERTEX;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let buf = |b: u32, vis| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: vs | fs,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            buf(1, vs),
            buf(2, vs),
            buf(3, vs),
            buf(4, fs),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: fs,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry { binding: 6, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        ];
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("raster"), entries: &entries });
        let u = uniform_init(device, "raster u", &RasterU::zeroed());
        let vp = storage_init(device, "raster vp", &d.vp);
        let vn = storage_init(device, "raster vn", &d.vn);
        let tri = storage_init(device, "raster tri", &d.tri);
        let mats = storage_init(device, "raster mats", &d.mats);
        // texture array (1×1 white placeholder when the mesh has no base-colour textures)
        let (s, nl, mips) = if d.layers.is_empty() { (1, 1, 1) } else { (d.tex_size, d.layers.len() as u32, d.layers[0].len() as u32) };
        let mut data = vec![];
        if d.layers.is_empty() {
            data.extend_from_slice(&[255u8; 4]);
        } else {
            for l in &d.layers {
                for m in l {
                    data.extend_from_slice(m);
                }
            }
        }
        let tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("base colour array"),
                size: wgpu::Extent3d { width: s, height: s, depth_or_array_layers: nl },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &data,
        );
        let tv = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("base colour"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let bg = bind_group(
            device,
            "raster",
            &bgl,
            &[
                u.as_entire_binding(),
                vp.as_entire_binding(),
                vn.as_entire_binding(),
                tri.as_entire_binding(),
                mats.as_entire_binding(),
                wgpu::BindingResource::TextureView(&tv),
                wgpu::BindingResource::Sampler(&samp),
            ],
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raster"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/raster.wgsl").into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("raster"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let target = Some(wgpu::ColorTargetState { format: GBUF_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raster"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[target.clone(), target.clone(), target],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipe, bg, u, n_tri: d.tri.len() as u32 }
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer, g: &GBuffer) {
        let att = |v| {
            Some(wgpu::RenderPassColorAttachment {
                view: v,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })
        };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gbuffer"),
            color_attachments: &[att(&g.views[0]), att(&g.views[1]), att(&g.views[2])],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &g.depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes: timer.render_writes("gbuffer"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.draw(0..3 * self.n_tri, 0..1);
    }
}
