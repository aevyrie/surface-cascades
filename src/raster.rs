//! Mesh G-buffer raster: primary visibility for mesh
//! scenes. Vertex pulling from storage buffers; writes world position + material id, normal + valid flag, and
//! textured base colour into three targets (position rgba32f, normal and albedo rgba16f: WebGPU's 32 bytes per sample)
//! that the view pass reads per pixel.
//! Mesh movers are drawn too, from their triangles in their own frame, posed every frame (RasterU.mv): every
//! surface the view shades has the mesh's own position and interpolated normal. Skinned meshes (skin.rs) are drawn
//! last, opaque, by `vs_skin`: linear-blend skinning by the joint matrices of the frame (`set_joints`).
//! Base-colour textures: kept at their own resolution, in sRGB 2D arrays by size (TEX_BUCKETS buckets: square powers
//! of two from TEX_MIN to TEX_MIN << 7; an image is scaled up to the next one that holds it, larger than the last or
//! than the device allows: scaled down), mipmapped on the CPU in linear values, anisotropic filtering. A material
//! records its image's bucket and layer. The G-buffer's textured flag (RasterU.opts.x, setting
//! `textures`) says whether primary pixels take the textured base colour or the material's mean albedo.

use crate::fields::MeshSrc;
use crate::gpu_util::*;
use crate::mesh::TriMesh;
use crate::scenes::{Pose, SceneTime};
use bevy::math::{UVec2, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

/// CPU-side raster payload (built in the main world, uploaded in the render world).
const CLUSTER: u32 = 512;
/// mesh movers drawn (RasterU.mv; raster.wgsl MAXMV)
pub const MAX_MV: usize = 8;
/// base-colour texture buckets (raster.wgsl / reference.wgsl bind one array per bucket): bucket k holds TEX_MIN << k
/// square images
pub const TEX_BUCKETS: usize = 8;
pub const TEX_MIN: u32 = 64;
/// layers per bucket (WebGPU's default maxTextureArrayLayers); an image that doesn't fit moves to the next bucket down
const TEX_LAYERS: usize = 256;

static SMALL_CULL: std::sync::LazyLock<Option<f32>> = std::sync::LazyLock::new(|| std::env::var("RASTER_SMALL").ok().and_then(|v| v.parse().ok()));

#[derive(Clone, Copy)]
pub struct Cluster {
    start: u32,
    end: u32,
    center: Vec3,
    radius: f32,
}

pub struct RasterData {
    /// per vertex (pos, u), (normal, v)
    pub vp: Vec<[f32; 4]>,
    pub vn: Vec<[f32; 4]>,
    /// material per vertex
    pub vmat: Vec<u32>,
    /// 3 per triangle, in cluster order
    pub index: Vec<u32>,
    /// static triangles: [0, n_tri) of the index buffer; the movers' follow
    pub n_tri: u32,
    /// triangles [0, n_opaque) have no alpha cutoff (sorted first)
    pub n_opaque: u32,
    /// the movers' triangles: [n_tri, mv_tri[0]) opaque, [mv_tri[0], mv_tri[1]) alpha-masked
    pub mv_tri: [u32; 2],
    /// pose of each mover (vertex material word bits 16+: mover index + 1)
    pub mv_poses: Vec<fn(&SceneTime) -> Pose>,
    /// spatially coherent triangle ranges with bounding spheres (frustum culling); none straddles n_opaque
    pub clusters: Vec<Cluster>,
    /// per material (baseColorFactor), (texture layer or -1, alpha cutoff or -1, texture bucket, 0)
    pub mats: Vec<[f32; 8]>,
    /// base-colour texture arrays per bucket (TEX_BUCKETS): the mip chain of each layer (RGBA8 sRGB)
    pub buckets: Vec<Vec<Vec<Vec<u8>>>>,
    /// the scene's skinned meshes
    pub skin: Option<crate::skin::SkinRaster>,
}

impl RasterData {
    /// `movers`: the mesh movers' triangles in their own frame and their poses (at most MAX_MV); `skin`: the skinned
    /// meshes.
    pub fn from_mesh(m: &TriMesh, movers: &[(MeshSrc, fn(&SceneTime) -> Pose)], skin: Option<crate::skin::SkinRaster>) -> Self {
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
        let mut vp: Vec<[f32; 4]> = Vec::with_capacity(n);
        let mut vn: Vec<[f32; 4]> = Vec::with_capacity(n);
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
        let top = TEX_MIN << (TEX_BUCKETS - 1);
        // every 16-bit linear value's sRGB code
        let codes: Vec<u8> = (0..=u16::MAX).map(|v| crate::mesh::srgb_encode(v as f32 / 65535.0)).collect();
        // (mip chain from the image's bucket size down to 1, smallest alpha of the source image)
        let decoded: Vec<Option<(Vec<Vec<u8>>, f32)>> = imgs
            .par_iter()
            .map(|i| {
                let img = image::load_from_memory(&m.images[i]).map_err(|e| eprintln!("base colour texture {i}: {e}")).ok()?;
                let src = img.to_rgba8();
                let amin = src.pixels().map(|p| p.0[3]).min().unwrap_or(255) as f32 / 255.0;
                // resized and mipmapped in linear values (16 bits), so every level keeps the image's mean albedo
                let lut: Vec<u16> = (0..256).map(|x| (crate::mesh::srgb(x as f32 / 255.0) * 65535.0 + 0.5) as u16).collect();
                let lin = image::ImageBuffer::<image::Rgba<u16>, _>::from_fn(src.width(), src.height(), |x, y| {
                    let p = src.get_pixel(x, y).0;
                    image::Rgba([lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize], p[3] as u16 * 257])
                });
                let enc = |im: &image::ImageBuffer<image::Rgba<u16>, Vec<u16>>| -> Vec<u8> {
                    let mut out = Vec::with_capacity(im.len());
                    for p in im.pixels() {
                        let c = |v: u16| codes[v as usize];
                        out.extend_from_slice(&[c(p[0]), c(p[1]), c(p[2]), ((p[3] as u32 + 128) / 257) as u8]);
                    }
                    out
                };
                // square power of two holding the image (scaled up, never down unless beyond the largest bucket)
                let s = src.width().max(src.height()).next_power_of_two().clamp(TEX_MIN, top);
                let mut lv = if src.width() == s && src.height() == s { lin } else { image::imageops::resize(&lin, s, s, image::imageops::FilterType::Triangle) };
                let mut chain = vec![enc(&lv)];
                let mut w = s;
                while w > 1 {
                    w /= 2;
                    lv = image::imageops::resize(&lv, w, w, image::imageops::FilterType::Triangle);
                    chain.push(enc(&lv));
                }
                Some((chain, amin))
            })
            .collect();
        // image -> (bucket, layer); a full bucket passes the image to the next one down (its chain without the top mip)
        let mut slot_of = std::collections::HashMap::new();
        let mut buckets: Vec<Vec<Vec<Vec<u8>>>> = vec![vec![]; TEX_BUCKETS];
        let mut amin_of = std::collections::HashMap::new();
        for (i, d) in imgs.iter().zip(decoded) {
            let Some((mut chain, amin)) = d else { continue };
            // chain length = log2(size) + 1, and size = TEX_MIN << k
            let mut k = chain.len() - 1 - TEX_MIN.trailing_zeros() as usize;
            while buckets[k].len() >= TEX_LAYERS && k > 0 {
                chain.remove(0);
                k -= 1;
            }
            if buckets[k].len() >= TEX_LAYERS {
                eprintln!("raster: more than {TEX_LAYERS} base-colour textures of {TEX_MIN}² or less; image {i} left out");
                continue;
            }
            amin_of.insert(*i, amin);
            slot_of.insert(*i, (k as f32, buckets[k].len() as f32));
            buckets[k].push(chain);
        }
        let mats: Vec<[f32; 8]> = m
            .materials
            .iter()
            .map(|x| {
                let f = x.base_color;
                let (bucket, layer) = x.base_tex.and_then(|i| slot_of.get(&i).copied()).unwrap_or((0.0, -1.0));
                // MASK whose alpha can never fall below the cutoff (factor x the texture's smallest alpha): opaque, so
                // it draws without discard (many exported scenes mark every material MASK)
                let amin = f[3] * if layer >= 0.0 { x.base_tex.and_then(|i| amin_of.get(&i).copied()).unwrap_or(0.0) } else { 1.0 };
                let cut = if x.alpha_cut >= 0.0 && amin >= x.alpha_cut { -1.0 } else { x.alpha_cut };
                [f[0], f[1], f[2], f[3], layer, cut, bucket, 0.0]
            })
            .collect();
        let sizes: Vec<String> = buckets.iter().enumerate().filter(|b| !b.1.is_empty()).map(|(k, b)| format!("{}² x {}", TEX_MIN << k, b.len())).collect();
        println!("raster: {} base-colour textures ({}), {:.0} ms", slot_of.len(), sizes.join(", "), t0.elapsed().as_secs_f64() * 1e3);
        // opaque triangles first, alpha-masked last: the opaque draw uses a fragment shader without discard, which keeps
        // early depth / hidden-surface removal on (any discard in the shader turns it off for the whole draw)
        // Within each part, triangles are in Morton order of their centroids and cut into CLUSTER-triangle clusters
        // whose bounds are frustum-culled on the CPU every frame (RasterPass::cull): only visible ranges are drawn.
        let mut tri: Vec<[u32; 4]> = tri;
        let masked = |t: &[u32; 4]| mats.get(t[3] as usize).is_some_and(|m: &[f32; 8]| m[5] >= 0.0);
        let (lo, hi) = vp.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(a, b), v: &[f32; 4]| {
            let p = Vec3::new(v[0], v[1], v[2]);
            (a.min(p), b.max(p))
        });
        let cell = (hi - lo).max(Vec3::splat(1e-6)) / 1023.0;
        let centroid = |t: &[u32; 4]| (0..3).map(|i| Vec3::from_slice(&vp[t[i] as usize][..3])).sum::<Vec3>() / 3.0;
        let spread = |x: u32| {
            let mut x = x & 0x3ff;
            x = (x | (x << 16)) & 0x030000ff;
            x = (x | (x << 8)) & 0x0300f00f;
            x = (x | (x << 4)) & 0x030c30c3;
            (x | (x << 2)) & 0x09249249
        };
        let morton = |t: &[u32; 4]| {
            let q = ((centroid(t) - lo) / cell).as_uvec3();
            spread(q.x) | (spread(q.y) << 1) | (spread(q.z) << 2)
        };
        tri.sort_by_cached_key(|t| (masked(t), morton(t)));
        let n_opaque = tri.iter().take_while(|t| !masked(t)).count() as u32;
        let mut clusters = vec![];
        for (start, end) in [(0, n_opaque), (n_opaque, tri.len() as u32)] {
            let mut i = start;
            while i < end {
                let j = (i + CLUSTER).min(end);
                let (mut a, mut b) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                for t in &tri[i as usize..j as usize] {
                    for k in 0..3 {
                        let p = Vec3::from_slice(&vp[t[k] as usize][..3]);
                        (a, b) = (a.min(p), b.max(p));
                    }
                }
                clusters.push(Cluster { start: i, end: j, center: (a + b) * 0.5, radius: (b - a).length() * 0.5 });
                i = j;
            }
        }
        // indexed draw (the post-transform cache shares vertices): material per vertex, so a vertex used by triangles
        // of different materials is duplicated
        let mut vmat = vec![u32::MAX; vp.len()];
        let mut index = Vec::with_capacity(tri.len() * 3);
        let mut dup = 0usize;
        for t in &tri {
            for k in 0..3 {
                let mut v = t[k] as usize;
                if vmat[v] == u32::MAX {
                    vmat[v] = t[3];
                } else if vmat[v] != t[3] {
                    vp.push(vp[v]);
                    vn.push(vn[v]);
                    vmat.push(t[3]);
                    v = vp.len() - 1;
                    dup += 1;
                }
                index.push(v as u32);
            }
        }
        // vertices in order of first use by the (cluster-ordered) index buffer: vertex fetch stays local in memory
        let mut remap = vec![u32::MAX; vp.len()];
        let (mut vp2, mut vn2, mut vmat2) = (Vec::with_capacity(vp.len()), Vec::with_capacity(vp.len()), Vec::with_capacity(vp.len()));
        for ix in index.iter_mut() {
            let v = *ix as usize;
            if remap[v] == u32::MAX {
                remap[v] = vp2.len() as u32;
                vp2.push(vp[v]);
                vn2.push(vn[v]);
                vmat2.push(vmat[v]);
            }
            *ix = remap[v];
        }
        let (mut vp, mut vn, mut vmat) = (vp2, vn2, vmat2);
        // movers: three vertices per triangle, in the mover's frame; material word = material | (mover + 1) << 16.
        // Opaque triangles first, as for the static ones.
        assert!(movers.len() <= MAX_MV, "more than {MAX_MV} mesh movers");
        let mut mv_tris: Vec<(bool, u32)> = vec![];
        for (k, (s, _)) in movers.iter().enumerate() {
            for (t, &mt) in s.indices.iter().zip(&s.tri_mat) {
                let v0 = vp.len() as u32;
                for &i in t {
                    let (p, n) = (s.positions[i as usize], s.normals.get(i as usize).copied().unwrap_or(Vec3::ZERO));
                    let uv = s.uvs.get(i as usize).copied().unwrap_or([0.0, 0.0]);
                    vp.push([p.x, p.y, p.z, uv[0]]);
                    vn.push([n.x, n.y, n.z, uv[1]]);
                    vmat.push(mt as u32 | (k as u32 + 1) << 16);
                }
                mv_tris.push((mats.get(mt as usize).is_some_and(|m| m[5] >= 0.0), v0));
            }
        }
        mv_tris.sort_by_key(|t| t.0);
        let n_tri = tri.len() as u32;
        let mv_opaque = n_tri + mv_tris.iter().take_while(|t| !t.0).count() as u32;
        index.extend(mv_tris.iter().flat_map(|&(_, v0)| [v0, v0 + 1, v0 + 2]));
        let mv_tri = [mv_opaque, n_tri + mv_tris.len() as u32];
        println!(
            "raster: {} triangles, {} alpha-masked, {} clusters; {dup} vertices duplicated (shared across materials); {} mover triangles",
            tri.len(),
            tri.len() - n_opaque as usize,
            clusters.len(),
            mv_tris.len()
        );
        let mv_poses = movers.iter().map(|m| m.1).collect();
        Self { vp, vn, vmat, index, mats, buckets, n_opaque, clusters, n_tri, mv_tri, mv_poses, skin }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RasterU {
    pub eye: [f32; 4],
    pub rt: [f32; 4],
    pub up: [f32; 4],
    pub fw: [f32; 4],
    /// tan_h, aspect, near, -
    pub proj: [f32; 4],
    /// xy: TAA sample offset in normalized device coordinates
    pub jit: [f32; 4],
    /// x: base-colour textures on (1) or off (0: the G-buffer holds no textured albedo, primary pixels take the
    /// material's mean)
    pub opts: [f32; 4],
    /// per mover: world-from-local rows (rotation | translation); all zero while it is off
    pub mv: [[f32; 4]; 3 * MAX_MV],
}

/// position + material id, normal, albedo + textured flag
pub const GBUF_FORMATS: [wgpu::TextureFormat; 3] = [wgpu::TextureFormat::Rgba32Float, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba16Float];

pub struct RasterPass {
    /// (opaque, alpha-masked)
    pipes: Pipe<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    bg: wgpu::BindGroup,
    pub u: wgpu::Buffer,
    n_tri: u32,
    n_opaque: u32,
    mv_tri: [u32; 2],
    mv_poses: Vec<fn(&SceneTime) -> Pose>,
    ib: wgpu::Buffer,
    clusters: Vec<Cluster>,
    /// visible triangle ranges this frame (merged), from cull()
    draw: Vec<(u32, u32)>,
    /// base-colour texture arrays per bucket (shared with the path-traced reference)
    pub base_tex: Vec<wgpu::TextureView>,
    /// skinned meshes: vertices drawn (3 per triangle), skinning matrices, pipeline
    skin_n: u32,
    joints: wgpu::Buffer,
    skin_pipe: Option<Pipe<wgpu::RenderPipeline>>,
}

/// Layout entry of a base-colour bucket (a filterable 2D array).
pub fn bucket_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

/// The base-colour buckets on the GPU, one sRGB 2D array each (a 1×1 white placeholder for an empty one). A bucket
/// larger than the device's max_texture_dimension_2d starts at the mip that fits. Prints their sizes and memory.
fn upload_buckets(device: &wgpu::Device, queue: &wgpu::Queue, buckets: &[Vec<Vec<Vec<u8>>>]) -> Vec<wgpu::TextureView> {
    use wgpu::util::DeviceExt;
    let max = device.limits().max_texture_dimension_2d;
    let mut bytes = 0usize;
    let mut sizes = vec![];
    let views = buckets
        .iter()
        .enumerate()
        .map(|(k, layers)| {
            let skip = (TEX_MIN << k).trailing_zeros().saturating_sub(max.max(1).ilog2()) as usize;
            let (s, nl, mips) = if layers.is_empty() { (1, 1, 1) } else { ((TEX_MIN << k) >> skip, layers.len() as u32, (layers[0].len() - skip) as u32) };
            let mut data = vec![];
            if layers.is_empty() {
                data.extend_from_slice(&[255u8; 4]);
            } else {
                for l in layers {
                    for m in &l[skip..] {
                        data.extend_from_slice(m);
                    }
                }
                bytes += data.len();
                sizes.push(format!("{s}² x {nl}"));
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
            tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
        })
        .collect();
    if bytes > 0 {
        println!("raster: base-colour arrays {} ({:.1} MB with mips)", sizes.join(", "), bytes as f64 / (1 << 20) as f64);
    }
    views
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
            views: [mk("gbuf pos", GBUF_FORMATS[0]), mk("gbuf nrm", GBUF_FORMATS[1]), mk("gbuf alb", GBUF_FORMATS[2])],
            depth: mk("gbuf depth", wgpu::TextureFormat::Depth32Float),
        }
    }
}

impl RasterPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, d: &RasterData) -> Self {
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
            wgpu::BindGroupLayoutEntry { binding: 5, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            buf(6, vs),
            buf(7, vs),
            buf(8, vs),
        ];
        let entries: Vec<_> = entries.into_iter().chain((0..TEX_BUCKETS as u32).map(|k| bucket_entry(9 + k, fs))).collect();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("raster"), entries: &entries });
        let u = uniform_init(device, "raster u", &RasterU::zeroed());
        let vp = storage_init(device, "raster vp", &d.vp);
        let vn = storage_init(device, "raster vn", &d.vn);
        let tri = storage_init(device, "raster vmat", &d.vmat);
        let ib = wgpu::util::DeviceExt::create_buffer_init(device, &wgpu::util::BufferInitDescriptor { label: Some("raster index"), contents: bytemuck::cast_slice(&d.index), usage: wgpu::BufferUsages::INDEX });
        let mats = storage_init(device, "raster mats", &d.mats);
        // skinned meshes (one-element placeholders without)
        let sk = d.skin.clone().unwrap_or_default();
        let skin_vtx = storage_init(device, "raster skin vtx", if sk.vtx.is_empty() { &[[0f32; 4]][..] } else { &sk.vtx[..] });
        let skin_idx = storage_init(device, "raster skin idx", if sk.idx.is_empty() { &[0u32][..] } else { &sk.idx[..] });
        let joints = storage_init(device, "raster joints", &vec![bevy::math::Mat4::IDENTITY.to_cols_array(); sk.joints.max(1)][..]);
        let tvs = upload_buckets(device, queue, &d.buckets);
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
                wgpu::BindingResource::Sampler(&samp),
                skin_vtx.as_entire_binding(),
                skin_idx.as_entire_binding(),
                joints.as_entire_binding(),
            ]
            .into_iter()
            .chain(tvs.iter().map(wgpu::BindingResource::TextureView))
            .collect::<Vec<_>>(),
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("raster"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let mk_pipe = move |device: &wgpu::Device, module: &wgpu::ShaderModule, label: &str, vs: &str, fs: &str| {
            let target = |format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module, entry_point: Some(fs), compilation_options: Default::default(), targets: &GBUF_FORMATS.map(target) }),
                multiview_mask: None,
                cache: None,
            })
        };
        let skin_pipe = d.skin.is_some().then(|| {
            let mk = mk_pipe.clone();
            Pipe::new(device, "raster skin", || src("raster.wgsl").to_string(), move |device, module| mk(device, module, "raster skin", "vs_skin", "fs_skin"))
        });
        let pipes = Pipe::new(device, "raster", || src("raster.wgsl").to_string(), move |device, module| {
            (mk_pipe(device, module, "raster opaque", "vs", "fs_opaque"), mk_pipe(device, module, "raster masked", "vs", "fs"))
        });
        let all = vec![(0, d.n_tri)];
        Self {
            pipes,
            bg,
            u,
            ib,
            n_tri: d.n_tri,
            n_opaque: d.n_opaque,
            mv_tri: d.mv_tri,
            mv_poses: d.mv_poses.clone(),
            clusters: d.clusters.clone(),
            draw: all,
            base_tex: tvs,
            skin_n: sk.idx.len() as u32,
            joints,
            skin_pipe,
        }
    }

    /// The skinning matrices at time t (joint world × inverse bind, gltf_scene::skin_matrices).
    pub fn set_joints(&self, uploads: &mut crate::gpu_util::Uploads, t: &SceneTime) {
        if self.skin_n > 0 {
            let a: Vec<[f32; 16]> = crate::scenes::gltf_scene::skin_matrices(t).iter().map(|m| m.to_cols_array()).collect();
            uploads.write_buffer(&self.joints, 0, bytemuck::cast_slice(&a));
        }
    }

    /// The movers' world-from-local rows at time t (RasterU.mv).
    pub fn mover_rows(&self, t: &SceneTime) -> [[f32; 4]; 3 * MAX_MV] {
        let mut mv = [[0.0; 4]; 3 * MAX_MV];
        for (k, pose) in self.mv_poses.iter().enumerate() {
            let p = pose(t);
            if p.on {
                for r in 0..3 {
                    mv[3 * k + r] = p.rot.row(r).extend(p.pos[r]).to_array();
                }
            }
        }
        mv
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer, g: &GBuffer) {
        let Some((pipe, pipe_masked)) = self.pipes.get() else { return };
        let att = |v| {
            Some(wgpu::RenderPassColorAttachment {
                view: v,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })
        };
        serial_barrier(enc);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gbuffer"),
            color_attachments: &[att(&g.views[0]), att(&g.views[1]), att(&g.views[2])],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &g.depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes: timer.render_writes("gbuffer"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.bg, &[]);
        pass.set_index_buffer(self.ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.set_pipeline(&pipe);
        // ranges never straddle n_opaque (clusters don't, and merging stops there)
        let (opaque, masked): (Vec<(u32, u32)>, Vec<(u32, u32)>) = self.draw.iter().partition(|r| r.0 < self.n_opaque);
        let skip = std::env::var("RASTER_SKIP").unwrap_or_default();
        // movers: drawn whole (a few clusters at most), after the static triangles
        let mv_opaque = (self.n_tri, self.mv_tri[0]);
        let mv_masked = (self.mv_tri[0], self.mv_tri[1]);
        for &(a, b) in opaque.iter().chain([&mv_opaque]) {
            if skip != "opaque" && b > a { pass.draw_indexed(3 * a..3 * b, 0, 0..1); }
        }
        pass.set_pipeline(&pipe_masked);
        for &(a, b) in masked.iter().chain([&mv_masked]) {
            if skip != "masked" && b > a { pass.draw_indexed(3 * a..3 * b, 0, 0..1); }
        }
        if let Some(p) = self.skin_pipe.as_ref().and_then(|p| p.get()) {
            pass.set_pipeline(&p);
            pass.draw(0..self.skin_n, 0..1);
        }
    }

    /// Frustum-cull the clusters for this camera (proj = tan_h, aspect) and merge the visible ones into draw ranges.
    pub fn cull(&mut self, eye: Vec3, rt: Vec3, up: Vec3, fw: Vec3, tan_h: f32, aspect: f32) {
        if std::env::var_os("RASTER_NOCULL").is_some() {
            self.draw = vec![(0, self.n_opaque), (self.n_opaque, self.n_tri)];
            return;
        }
        let (tx, ty) = (tan_h * aspect, tan_h);
        let planes = [(fw * tx - rt).normalize(), (fw * tx + rt).normalize(), (fw * ty - up).normalize(), (fw * ty + up).normalize(), fw];
        self.draw.clear();
        for c in &self.clusters {
            let d = c.center - eye;
            if planes.iter().any(|n| n.dot(d) < -c.radius) {
                continue;
            }
            if let Some(px) = *SMALL_CULL {
                // experiment: projected radius in pixels (800 px viewport height)
                if c.radius / d.length().max(1e-3) / tan_h * 400.0 < px {
                    continue;
                }
            }
            match self.draw.last_mut() {
                Some(last) if last.1 == c.start && c.start != self.n_opaque => last.1 = c.end,
                _ => self.draw.push((c.start, c.end)),
            }
        }
    }
}
