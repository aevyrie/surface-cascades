//! Path-traced reference + the reference views (composite and error statistics).
//!
//! - `shaders/reference.wgsl`: progressive path tracer, accumulating the running mean of linear radiance per pixel
//!   in a storage buffer at `scale` × the view resolution.
//! - Geometry is the true scene, independent of every real-time acceleration structure (the clipmap, the
//!   per-mesh and mover fields): analytic scenes are sphere-traced through the exact `scene_static ∪ scene_dynamic` of the
//!   scene WGSL; mesh scenes intersect their triangles (static glTF + mesh movers at their current pose) through
//!   exact BVHs (ref_bvh.rs), with alpha-masked materials tested against the base-colour texture as the raster
//!   G-buffer does. The shader is assembled from common + fields + scene_lib + scene WGSL only (no SDF provider,
//!   no lookup), so it is the same whatever field resolution the real-time path runs with.
//! - Bounded work: bands of rows per frame (one dispatch per band; the seed is the pass index), sized to a GPU-time budget from
//!   the measured "reference" pass time; tracing stops after `max_samples` passes over the image.
//! - Reset whenever what it sees changes: camera, resolution, depth/scale, scene uniforms (params, lights, light
//!   toggle) and, for scenes that animate through time (`time_dep`), the animation time (`--freeze-time` / Z key).
//! - `shaders/composite.wgsl`: reference / split / diff over the view output (view 1/2/3), and per-8×8-block error
//!   sums read back about twice a second (relL1, MRE, MAE, RMSE).
//! - Cache (native): the image is a function of a content key (`image_key`: the tracer's parsed module without dead code, traced
//!   geometry, materials and textures, the reset key's camera / uniforms / time, and the sample count), printed as
//!   `REF_KEY`. With `REF_CACHE=dir` a converged accumulation at `dir/<key>.f32` is loaded instead of traced
//!   (`REF_MISS` when there is none); `REF_DUMP=path` writes one once `max_samples` is reached (tools/qgate.py).
//!   `REF_FILE=path` loads that image instead (same layout: the glb views' Cycles references, tools/cycles_ref.py).
//! - `PROBE_REF=N` (native diagnostic): the tracer runs along the cascades' probe rays instead of the camera's and
//!   records their merged radiance alongside (`shaders/probe_ref.wgsl`, `tools/probe_ref.py`), starting after N
//!   frames so the merged side is averaged over converged frames only.

#[path = "ref_bvh.rs"]
mod bvh;

use crate::fields::MeshSrc;
use crate::gpu_util::*;
use crate::perf::{GpuTimer, SharedPerf};
use crate::raster::RasterData;
use crate::scenes::{Pose, Scene, SceneTime};
use crate::state::FrameState;
use bevy::math::{UVec2, Vec3};
use bytemuck::{Pod, Zeroable};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

pub const VIEWS: [&str; 4] = ["rc", "reference", "split", "diff"];
const MAX_BANDS: usize = 16;
const BAND_STRIDE: u64 = 256;
const CALIB: u32 = 15;
/// Path length cap (RF_MAXD in reference.wgsl). Paths end by Russian roulette after `rr_depth`; the cap only bounds
/// the loop: with throughput-driven roulette (survival <= .95) a path reaches it with probability < .95^1000.
pub const MAX_DEPTH: i32 = 1024;
/// mesh movers traced by the reference (RefG.mv)
const MAX_MV: usize = 32;

/// What the reference needs from the scene beyond the shared group 0: its WGSL and its mesh movers.
pub struct RefScene {
    pub wgsl: &'static str,
    pub movers: Vec<RefMover>,
    pub sky: Option<crate::sky::SkyMap>,
}

#[derive(Clone, Copy)]
pub struct RefMover {
    pub mesh: fn() -> MeshSrc,
    pub pose: fn(&SceneTime) -> Pose,
    pub mat: f32,
}

impl RefScene {
    pub fn new(scene: &Scene) -> Self {
        let movers = scene.movers.iter().filter_map(|m| Some(RefMover { mesh: m.mesh?, pose: m.pose, mat: m.mat })).take(MAX_MV).collect();
        Self { wgsl: scene.wgsl, movers, sky: scene.sky }
    }
}

/// The tracer: common + fields + scene_lib + the scene's WGSL + reference.wgsl. No SDF provider: the reference
/// defines the mesh-scene hooks (sdf_baked, mesh_material, sdf_mesh_movers) itself, with no fields behind them.
/// `direct`: first-vertex references (max depth 1) are RC's direct term, so past the first vertex they count the
/// emission of sampled lights (is_direct_light) only; other emitters reach RC through the cascades.
fn tracer_source(scene_wgsl: &str, sky: Option<&crate::sky::SkyMap>, direct: bool) -> String {
    const EM: &str = "    if (dot(mat.em, mat.em) > 0.) {";
    let mut tracer = src("reference.wgsl").to_string();
    assert!(tracer.contains(EM), "emission test missing from reference.wgsl");
    if direct {
        tracer = tracer.replace(EM, "    if (dot(mat.em, mat.em) > 0. && (d == 0 || is_direct_light(id))) {");
    }
    const MV: &str = "fn sdf_mesh_movers(p: vec3f) -> vec2f {";
    let fields = src("fields.wgsl");
    assert!(fields.contains(MV), "sdf_mesh_movers missing from fields.wgsl");
    let fields = fields.replace(MV, "fn sdf_mesh_movers_fields(p: vec3f) -> vec2f {");
    let common = src("common.wgsl");
    assert!(common.contains(crate::solver::COATS0), "COATS line missing from common.wgsl");
    let common = crate::solver::sky_consts(common.replace(crate::solver::COATS0, "const COATS: bool = true;"), sky);
    [&*common, &fields, &src("scene_lib.wgsl"), scene_wgsl, &tracer].join("\n")
}

/// The tracer as naga writes it back after removing everything its entry points don't reach: comments, formatting,
/// and functions or globals the tracer doesn't use (most of common.wgsl) leave the cache key unchanged.
#[cfg(not(target_arch = "wasm32"))]
fn tracer_module(source: &str) -> String {
    let Ok(mut m) = naga::front::wgsl::parse_str(source) else { return source.to_string() };
    naga::compact::compact(&mut m, naga::compact::KeepUnused::No);
    // written back as WGSL (canonical: no comments, spans or formatting), minus the globals nothing reads
    // (compaction drops unused functions but keeps every global)
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
    let Ok(info) = v.validate(&m) else { return source.to_string() };
    let Ok(text) = naga::back::wgsl::write_string(&m, &info, naga::back::wgsl::WriterFlags::empty()) else { return source.to_string() };
    let word = |s: &str, w: &str| s.match_indices(w).filter(|&(i, _)| {
        let ok = |c: Option<char>| !c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        ok(s[..i].chars().next_back()) && ok(s[i + w.len()..].chars().next())
    }).count();
    // a top-level `[@attr ...] var<...> name` whose name occurs nowhere else
    let unused_global = |l: &str| {
        if l.starts_with(char::is_whitespace) {
            return false;   // inside a function
        }
        let mut t = l;
        while let Some(r) = t.strip_prefix('@') {
            t = r.split_once(' ').map_or("", |x| x.1);
        }
        let Some(r) = t.strip_prefix("var") else { return false };
        let r = if r.starts_with('<') { r.split_once('>').map_or("", |x| x.1) } else { r }.trim_start();
        let name: String = r.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        !name.is_empty() && word(&text, &name) == 1
    };
    text.lines().filter(|l| !unused_global(l)).collect::<Vec<_>>().join("\n")
}

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a: stable across builds and platforms (cache keys on disk)
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Geometry header + mover poses (group 1, binding 3).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RefG {
    /// has static mesh, mesh materials, -, mesh movers
    mesh: [u32; 4],
    /// material table, static BVH nodes, static triangles (vec4 offsets into `geo`)
    offs: [u32; 4],
    /// per mover: local-from-world rows (3), (node offset bits, triangle offset bits, on, material id)
    mv: [[f32; 4]; 4 * MAX_MV],
}

/// Octahedral normal, packed like WGSL pack2x16snorm.
fn oct(n: Vec3) -> u32 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-30);
    let s = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
    let (x, y) = if n.z >= 0.0 { (n.x, n.y) } else { ((1.0 - n.y.abs()) * s(n.x), (1.0 - n.x.abs()) * s(n.y)) };
    let q = |v: f32| ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16) as u32;
    q(x) | (q(y) << 16)
}

struct Tri {
    p: [Vec3; 3],
    n: [Vec3; 3],
    uv: [[f32; 2]; 3],
    mat: u32,
}

/// Appends a BLAS: nodes (2 vec4 each), then triangles in BVH order (5 vec4 each):
/// (v0, mat), (e1, uv0.x), (e2, uv0.y), (n0, n1, n2 octahedral, uv1.x), (uv1.y, uv2.x, uv2.y, 0).
/// Returns (node offset, triangle offset, BVH depth).
fn push_blas(data: &mut Vec<[f32; 4]>, tris: &[Tri]) -> (u32, u32, u32) {
    let b = bvh::build(&tris.iter().map(|t| t.p).collect::<Vec<_>>());
    let node_off = data.len() as u32;
    for n in &b.nodes {
        data.push([n[0], n[1], n[2], n[3]]);
        data.push([n[4], n[5], n[6], n[7]]);
    }
    let tri_off = data.len() as u32;
    data.reserve(tris.len() * 5);
    for &k in &b.order {
        let t = &tris[k as usize];
        let (e1, e2) = (t.p[1] - t.p[0], t.p[2] - t.p[0]);
        let nb = t.n.map(|n| f32::from_bits(oct(n)));
        data.push([t.p[0].x, t.p[0].y, t.p[0].z, f32::from_bits(t.mat)]);
        data.push([e1.x, e1.y, e1.z, t.uv[0][0]]);
        data.push([e2.x, e2.y, e2.z, t.uv[0][1]]);
        data.push([nb[0], nb[1], nb[2], t.uv[1][0]]);
        data.push([t.uv[1][1], t.uv[2][0], t.uv[2][1], 0.0]);
    }
    (node_off, tri_off, b.depth)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RefU {
    res: [u32; 2],
    row0: u32,
    rows: u32,
    seed: u32,
    max_depth: i32,
    rr_depth: i32,
    jitter: u32,
    t_max: f32,
    /// base-colour textures on (1) or off (0: every hit takes the material's average albedo)
    tex: u32,
    _p: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompU {
    res: [u32; 2],
    ref_res: [u32; 2],
    view: u32,
    diff_mode: u32,
    has_ref: u32,
    _p: u32,
    split: f32,
    diff_scale: f32,
    expo: f32,
    _q: f32,
}

/// Options (CLI --ref-*).
#[derive(Clone, Copy)]
pub struct RefOpts {
    pub scale: f32,
    pub budget_ms: f32,
    pub max_samples: u32,
    pub max_depth: i32,
    pub rr_depth: i32,
    /// sample positions uniform over each reference pixel (a box pixel filter, what TAA approximates);
    /// off: one position at each pixel centre
    pub jitter: bool,
}

impl Default for RefOpts {
    fn default() -> Self {
        Self { scale: 0.5, budget_ms: 8.0, max_samples: 256, max_depth: MAX_DEPTH, rr_depth: 3, jitter: true }
    }
}

struct Target {
    res: UVec2,
    ref_res: UVec2,
    acc: wgpu::Buffer,
    /// the view's linear radiance (RC_DUMP)
    hdr: wgpu::Buffer,
    bg_trace: wgpu::BindGroup,
    bg_comp: wgpu::BindGroup,
    err: wgpu::Buffer,
    err_read: wgpu::Buffer,
    err_n: u64,
}

/// REF_DUMP / RC_DUMP were written (scripted runs wait for them before exiting)
pub static REF_DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static RC_DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// set by the viewer at the --frames frame: RC_DUMP captures the RC image then
pub static RC_DUMP_NOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// set by a shot script that changed REF_FILE: the reference pass reloads it
pub static REF_RELOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the frame shows one of the reference views (VIEWS past the first).
pub fn shown(f: &FrameState) -> bool {
    f.view != 0 && f.debug == 0
}

pub struct Reference {
    trace_pipe: Pipe<wgpu::ComputePipeline>,
    trace_layout: wgpu::BindGroupLayout,
    comp_pipe: Pipe<wgpu::ComputePipeline>,
    err_pipe: Pipe<wgpu::ComputePipeline>,
    comp_layout: wgpu::BindGroupLayout,
    band_u: wgpu::Buffer,
    comp_u: wgpu::Buffer,
    t_max: f32,
    geo: wgpu::Buffer,
    geo_u: wgpu::Buffer,
    tex: Vec<wgpu::TextureView>,
    samp: wgpu::Sampler,
    refg: RefG,
    movers: Vec<RefMover>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    scene_wgsl: &'static str,
    sky: Option<crate::sky::SkyMap>,
    /// FNV-1a of the traced geometry, materials and textures (cache key; native only)
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    geo_hash: u64,
    /// REF_DUMP=path (native): write the accumulation (f32 rgba, ref_res) once max_samples is reached
    dump: Option<(String, wgpu::Buffer, Arc<AtomicU8>)>,
    /// RC_DUMP=path (native): the RC's linear radiance (f32 rgba, view res) at the --frames frame
    rc_dump: Option<(String, wgpu::Buffer, Arc<AtomicU8>)>,
    target: Option<Target>,
    // progressive state
    key: Vec<u32>,
    clear: bool,
    n: u32,
    row: u32,
    work_px: f64,
    frames: u32,
    /// frames before tracing starts (PROBE_REF=N)
    warmup: u32,
    traced: u64,
    bands: Vec<(u32, u32)>,
    // error readback
    err_state: Arc<AtomicU8>,
    err_frame: u32,
    err_pending_n: u32,
    /// this frame: composite (reference views active) / trace
    active: bool,
    pub opts: RefOpts,
}

const FREE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;
const DONE: u8 = 4;

impl Reference {
    /// `raster`: mesh scenes' triangles + materials and the raster pass's base-colour texture array (shared).
    pub fn new(
        device: &wgpu::Device,
        g0_layout: &wgpu::BindGroupLayout,
        diag: f32,
        opts: RefOpts,
        scene: &RefScene,
        raster: Option<(&RasterData, &Vec<wgpu::TextureView>)>,
    ) -> Self {
        let (scene_wgsl, sky) = (scene.wgsl, scene.sky);
        let direct = opts.max_depth == 1;
        let trace_src = move || tracer_source(scene_wgsl, sky.as_ref(), direct);

        // Geometry: static mesh BVH + one BVH per mesh mover (local frame), materials, all in one storage buffer.
        let t0 = bevy::platform::time::Instant::now();
        let mut data: Vec<[f32; 4]> = vec![];
        let mut refg = RefG::zeroed();
        let mut n_tri = 0;
        let mut depth = 0;
        if let Some((r, _)) = raster {
            refg.mesh[1] = r.mats.len() as u32;
            refg.offs[0] = data.len() as u32;
            for m in &r.mats {
                data.push([m[0], m[1], m[2], m[3]]);
                data.push([m[4], m[5], m[6], m[7]]);
            }
            let v = |i: u32| {
                let (a, b) = (r.vp[i as usize], r.vn[i as usize]);
                (Vec3::new(a[0], a[1], a[2]), Vec3::new(b[0], b[1], b[2]), [a[3], b[3]])
            };
            let tris: Vec<Tri> = r.index[..3 * r.n_tri as usize]
                .chunks_exact(3)
                .map(|ix| {
                    let [(p0, n0, t0), (p1, n1, t1), (p2, n2, t2)] = [v(ix[0]), v(ix[1]), v(ix[2])];
                    let f = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                    let n = [n0, n1, n2].map(|n| if n.length_squared() > 0.0 { n.normalize() } else { f });
                    Tri { p: [p0, p1, p2], n, uv: [t0, t1, t2], mat: r.vmat[ix[0] as usize] & 0xffff }
                })
                .collect();
            if !tris.is_empty() {
                let (no, to, d) = push_blas(&mut data, &tris);
                refg.mesh[0] = 1;
                refg.offs[1] = no;
                refg.offs[2] = to;
                n_tri += tris.len();
                depth = depth.max(d);
            }
        }
        let mut movers = vec![];
        for m in &scene.movers {
            let src = (m.mesh)();
            let tris: Vec<Tri> = src
                .indices
                .iter()
                .map(|ix| {
                    let p = ix.map(|i| src.positions[i as usize]);
                    let f = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
                    let n = ix.map(|i| src.normals.get(i as usize).copied().filter(|n| n.length_squared() > 0.0).unwrap_or(f));
                    Tri { p, n, uv: [[0.0; 2]; 3], mat: m.mat as u32 }
                })
                .collect();
            if tris.is_empty() {
                continue;
            }
            let (no, to, d) = push_blas(&mut data, &tris);
            let k = movers.len();
            refg.mv[4 * k + 3] = [f32::from_bits(no), f32::from_bits(to), 0.0, m.mat];
            movers.push(*m);
            n_tri += tris.len();
            depth = depth.max(d);
        }
        refg.mesh[3] = movers.len() as u32;
        if n_tri > 0 {
            bevy::log::info!(
                "reference: {n_tri} triangles, BVH depth {depth}, {:.1} MB, built in {:.0} ms",
                data.len() as f64 * 16.0 / 1048576.0,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        let lim = device.limits().max_storage_buffer_binding_size as u64;
        if data.len() as u64 * 16 > lim {
            bevy::log::error!("reference: geometry ({} MB) exceeds the storage binding limit ({} MB); tracing analytic geometry only", data.len() * 16 >> 20, lim >> 20);
            data.clear();
            refg.mesh = [0; 4];
            movers.clear();
        }
        let mut geo_hash = 0;
        if cfg!(not(target_arch = "wasm32")) {
            geo_hash = fnv(FNV0, bytemuck::cast_slice(&data));
            geo_hash = fnv(geo_hash, bytemuck::bytes_of(&refg));
            if let Some((r, _)) = raster {
                for mip in r.buckets.iter().flatten().flatten() {
                    geo_hash = fnv(geo_hash, mip);
                }
            }
        }
        let geo = storage_init(device, "reference geometry", &data);
        drop(data);
        let geo_u = uniform_init(device, "reference geometry u", &refg);
        // the raster's base-colour buckets, or 1×1 placeholders
        let tex: Vec<wgpu::TextureView> = match raster {
            Some((_, tv)) => tv.clone(),
            None => (0..crate::raster::TEX_BUCKETS)
                .map(|_| {
                    device
                        .create_texture(&wgpu::TextureDescriptor {
                            label: Some("reference no texture"),
                            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8UnormSrgb,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        })
                        .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
                })
                .collect(),
        };
        let samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("reference base colour"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let trace_layout = layout(
            device,
            "reference g1",
            &[storage_entry(0, false), dyn_uniform_entry(1, std::mem::size_of::<RefU>() as u64), storage_entry(2, true), uniform_entry(3), sampler_entry(5)]
                .into_iter()
                .chain((0..crate::raster::TEX_BUCKETS as u32).map(|k| crate::raster::bucket_entry(6 + k, wgpu::ShaderStages::COMPUTE)))
                .collect::<Vec<_>>(),
        );
        // PROBE_REF=1 (native diagnostic, tools/probe_ref.py): trace the cascades' probe rays instead of the camera's
        let probe_ref = cfg!(not(target_arch = "wasm32")) && std::env::var("PROBE_REF").is_ok();
        let warmup = if probe_ref { std::env::var("PROBE_REF").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 };
        let trace_pipe = if probe_ref {
            let probe_src = move || tracer_source(scene_wgsl, sky.as_ref(), false) + "\n" + &src("entries.wgsl") + "\n" + &src("probe_ref.wgsl");
            lazy_compute_pipeline(device, "probe reference", probe_src, "probe_main", &[g0_layout, &trace_layout])
        } else {
            lazy_compute_pipeline(device, "reference", trace_src, "main", &[g0_layout, &trace_layout])
        };
        let comp_layout = layout(
            device,
            "composite",
            &[storage_tex_entry(0, wgpu::TextureFormat::Rgba16Float), storage_entry(1, true), storage_entry(2, true), uniform_entry(3), storage_entry(4, false)],
        );
        let comp_src = || src("composite.wgsl").to_string();
        // the reference views' passes compile when a reference view is first shown
        let comp_pipe = lazy_compute_pipeline(device, "composite", comp_src, "main", &[&comp_layout]);
        let err_pipe = lazy_compute_pipeline(device, "ref error", comp_src, "err_main", &[&comp_layout]);
        let band_u = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reference bands"),
            size: BAND_STRIDE * MAX_BANDS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let comp_u = uniform_init(device, "composite u", &CompU::zeroed());
        Self {
            trace_pipe,
            trace_layout,
            comp_pipe,
            err_pipe,
            comp_layout,
            band_u,
            comp_u,
            t_max: (diag * 1.5).max(30.0),
            geo,
            geo_u,
            tex,
            samp,
            refg,
            movers,
            scene_wgsl: scene.wgsl,
            sky,
            geo_hash,
            dump: None,
            rc_dump: None,
            target: None,
            key: vec![],
            clear: true,
            n: 0,
            row: 0,
            work_px: 0.0,
            frames: 0,
            warmup,
            traced: 0,
            bands: vec![],
            err_state: Arc::new(AtomicU8::new(FREE)),
            err_frame: 0,
            err_pending_n: 0,
            active: false,
            opts,
        }
    }

    /// Call after the view target is (re)created. `out`/`hdr` = view output image and its linear radiance buffer.
    pub fn set_target(&mut self, device: &wgpu::Device, out: &wgpu::TextureView, hdr: &wgpu::Buffer, res: UVec2) {
        let sc = self.opts.scale.clamp(0.05, 1.0);
        let ref_res = UVec2::new(((res.x as f32 * sc).round() as u32).max(1), ((res.y as f32 * sc).round() as u32).max(1));
        if self.target.as_ref().is_some_and(|t| t.res == res && t.ref_res == ref_res) {
            return;
        }
        let acc = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reference acc"),
            size: ref_res.x as u64 * ref_res.y as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg_trace = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reference g1"),
            layout: &self.trace_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: acc.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.band_u,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<RefU>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 2, resource: self.geo.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.geo_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.samp) },
            ]
            .into_iter()
            .chain(self.tex.iter().enumerate().map(|(k, t)| wgpu::BindGroupEntry { binding: 6 + k as u32, resource: wgpu::BindingResource::TextureView(t) }))
            .collect::<Vec<_>>(),
        });
        let err_n = res.x.div_ceil(8) as u64 * res.y.div_ceil(8) as u64;
        let err = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ref error blocks"),
            size: err_n * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let err_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ref error readback"),
            size: err_n * 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_comp = bind_group(
            device,
            "composite",
            &self.comp_layout,
            &[
                wgpu::BindingResource::TextureView(out),
                hdr.as_entire_binding(),
                acc.as_entire_binding(),
                self.comp_u.as_entire_binding(),
                err.as_entire_binding(),
            ],
        );
        #[cfg(not(target_arch = "wasm32"))]
        if let Ok(path) = std::env::var("REF_DUMP") {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("reference dump"),
                size: ref_res.x as u64 * ref_res.y as u64 * 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.dump = Some((path, buf, Arc::new(AtomicU8::new(FREE))));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Ok(path) = std::env::var("RC_DUMP") {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rc dump"),
                size: res.x as u64 * res.y as u64 * 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.rc_dump = Some((path, buf, Arc::new(AtomicU8::new(FREE))));
        }
        // a mapping of the old readback buffer may still be in flight: start over with a fresh state
        self.err_state = Arc::new(AtomicU8::new(FREE));
        self.target = Some(Target { res, ref_res, acc, hdr: hdr.clone(), bg_trace, bg_comp, err, err_read, err_n });
        self.key.clear();
    }

    /// Content key of the converged image (module docs): the reset key without the tracer's rebuild count, the
    /// tracer source, geometry, t_max and the sample count.
    #[cfg(not(target_arch = "wasm32"))]
    fn image_key(&self) -> String {
        let n = self.key.len() - 1;
        let mut h = fnv(FNV0, bytemuck::cast_slice(&self.key[..n]));
        h = fnv(h, tracer_module(&tracer_source(self.scene_wgsl, self.sky.as_ref(), self.opts.max_depth == 1)).as_bytes());
        if let Some(m) = &self.sky {
            h = fnv(h, m.path.as_bytes());
        }
        h = fnv(h, &self.geo_hash.to_le_bytes());
        h = fnv(h, &self.t_max.to_bits().to_le_bytes());
        h = fnv(h, &self.opts.max_samples.to_le_bytes());
        format!("{h:016x}")
    }

    /// Plan this frame. `time_dep`: the scene animates through time (reset on time changes).
    pub fn prepare(&mut self, queue: &wgpu::Queue, f: &FrameState, time_dep: bool, perf: &SharedPerf) {
        let Some(t) = &self.target else { return };
        self.active = shown(f);
        self.bands.clear();
        let cu = CompU {
            res: t.res.to_array(),
            ref_res: t.ref_res.to_array(),
            view: f.view,
            diff_mode: f.diff_abs as u32,
            has_ref: self.active as u32,
            _p: 0,
            split: f.split * t.res.x as f32,
            diff_scale: if f.diff_scale > 0.0 { f.diff_scale } else { 0.5 },
            expo: f.expo,
            _q: 0.0,
        };
        queue.write_buffer(&self.comp_u, 0, bytemuck::bytes_of(&cu));
        if !self.active {
            return;
        }
        // compile the tracer now (first reference frame), so the key below has its build count
        let _ = self.trace_pipe.get();
        // reset key: everything the traced image depends on
        let mut key: Vec<u32> = vec![];
        let mut put = |v: &[f32]| key.extend(v.iter().map(|x| x.to_bits()));
        put(&f.eye.to_array());
        put(&f.rt.to_array());
        put(&f.up.to_array());
        put(&f.fw.to_array());
        put(&[f.tan_h, f.light_on as u32 as f32, self.opts.max_depth as f32, self.opts.rr_depth as f32, self.opts.jitter as u32 as f32]);
        for p in f.scene.params {
            put(&p.to_array());
        }
        let l = &f.scene.lights;
        put(&l.sun_dir.to_array());
        put(&l.sun_col.to_array());
        for s in &l.spheres {
            put(&s.pos.extend(s.r).to_array());
            put(&s.col.to_array());
        }
        if time_dep {
            put(&[f.time_ms as f32]);
        }
        // textures off: a different image (on keeps the key it has without the setting)
        if !f.textures {
            key.push(u32::MAX);
        }
        // a rebuilt tracer (shader reload) restarts the accumulation
        key.extend([t.ref_res.x, t.ref_res.y, self.trace_pipe.version()]);
        // mesh movers at the current time (their poses are in the key through time_dep: scenes with movers)
        if !self.movers.is_empty() {
            let st = f.scene_time();
            for (k, m) in self.movers.iter().enumerate() {
                let p = (m.pose)(&st);
                for r in 0..3 {
                    let c = p.rot.col(r);
                    self.refg.mv[4 * k + r] = [c.x, c.y, c.z, -c.dot(p.pos)];
                }
                self.refg.mv[4 * k + 3][2] = p.on as u32 as f32;
            }
            queue.write_buffer(&self.geo_u, 0, bytemuck::bytes_of(&self.refg));
        }
        if key != self.key || REF_RELOAD.swap(false, std::sync::atomic::Ordering::SeqCst) {
            self.key = key;
            self.n = 0;
            self.row = 0;
            self.clear = true;
            #[cfg(not(target_arch = "wasm32"))]
            let image_key = self.image_key();
            #[cfg(not(target_arch = "wasm32"))]
            println!("REF_KEY {image_key}");
            #[cfg(not(target_arch = "wasm32"))]
            // REF_FILE: an external reference of this view (tools/cycles_ref.py), else REF_CACHE's entry for the key
            let file = std::env::var("REF_FILE").ok().or_else(|| std::env::var("REF_CACHE").ok().map(|dir| format!("{dir}/{image_key}.f32")));
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(path) = file {
                match std::fs::read(&path) {
                    Err(_) => println!("REF_MISS {path}"),
                    Ok(b) if b.len() as u64 == t.ref_res.x as u64 * t.ref_res.y as u64 * 16 => {
                        queue.write_buffer(&t.acc, 0, &b);
                        let spp = bytemuck::cast_slice::<u8, [f32; 4]>(&b).iter().map(|v| v[3]).fold(f32::INFINITY, f32::min);
                        self.n = self.opts.max_samples.max(spp as u32);
                        self.clear = false;
                        println!("REF_CACHE {path}: {} spp", spp as u32);
                    }
                    Ok(_) => eprintln!("REF_CACHE {path}: size doesn't match the {}x{} reference", t.ref_res.x, t.ref_res.y),
                }
            }
        }
        // adapt the work to the budget from the measured reference time
        let (w, h) = (t.ref_res.x as f64, t.ref_res.y as f64);
        if self.work_px == 0.0 {
            self.work_px = w * h / 16.0;
        }
        self.frames += 1;
        if self.frames % CALIB == 0 && self.traced > 0 {
            let ms = perf.lock().unwrap().passes.iter().find(|(k, _)| k.1 == "reference").map(|(_, v)| *v).unwrap_or(0.0);
            if ms >= 0.3 {
                let per = self.traced as f64 / CALIB as f64;
                let want = self.opts.budget_ms as f64 * per / ms;
                self.work_px = (self.work_px * 1.5).min(self.work_px * 0.5 + want * 0.5);
            }
            self.traced = 0;
        }
        self.work_px = self.work_px.clamp(w * 4.0, w * h * 2.0);
        if self.n >= self.opts.max_samples || self.frames <= self.warmup {
            return;
        }
        let mut budget_rows = ((self.work_px / w).ceil() as u32).max(8);
        let mut data = vec![0u8; (BAND_STRIDE * MAX_BANDS as u64) as usize];
        while budget_rows > 0 && self.n < self.opts.max_samples && self.bands.len() < MAX_BANDS {
            let rows = budget_rows.min(t.ref_res.y - self.row);
            let u = RefU {
                res: t.ref_res.to_array(),
                row0: self.row,
                rows,
                // seed per pass: a pixel's samples don't depend on how passes are cut into bands (deterministic)
                seed: self.n,
                max_depth: self.opts.max_depth.clamp(0, MAX_DEPTH),
                rr_depth: self.opts.rr_depth,
                jitter: self.opts.jitter as u32,
                t_max: self.t_max,
                tex: f.textures as u32,
                _p: [0.0; 2],
            };
            let o = self.bands.len() * BAND_STRIDE as usize;
            data[o..o + std::mem::size_of::<RefU>()].copy_from_slice(bytemuck::bytes_of(&u));
            self.bands.push((self.row, rows));
            self.traced += t.ref_res.x as u64 * rows as u64;
            budget_rows -= rows;
            self.row += rows;
            if self.row >= t.ref_res.y {
                self.row = 0;
                self.n += 1;
            }
        }
        queue.write_buffer(&self.band_u, 0, &data[..self.bands.len() * BAND_STRIDE as usize]);
        let mut p = perf.lock().unwrap();
        p.ref_samples = self.n;
        p.ref_paths = self.work_px.round() as u32;
        p.ref_res = t.ref_res.to_array();
    }

    /// Trace this frame's bands (after the view pass), then composite (before the overlay).
    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, g0: &wgpu::BindGroup) {
        let Some(t) = &self.target else { return };
        if !self.active {
            return;
        }
        let (Some(trace_pipe), Some(comp_pipe), Some(err_pipe)) = (self.trace_pipe.get(), self.comp_pipe.get(), self.err_pipe.get()) else { return };
        if std::mem::take(&mut self.clear) {
            enc.clear_buffer(&t.acc, 0, None);
        }
        if !self.bands.is_empty() {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("reference"), timestamp_writes: timer.writes("reference") });
            pass.set_pipeline(&trace_pipe);
            pass.set_bind_group(0, g0, &[]);
            for (i, (_, rows)) in self.bands.iter().enumerate() {
                pass.set_bind_group(1, &t.bg_trace, &[(i as u64 * BAND_STRIDE) as u32]);
                pass.dispatch_workgroups(t.ref_res.x.div_ceil(8), rows.div_ceil(8), 1);
            }
        }
        {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("composite"), timestamp_writes: timer.writes("composite") });
            pass.set_pipeline(&comp_pipe);
            pass.set_bind_group(0, &t.bg_comp, &[]);
            pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
        }
        // REF_DUMP: the converged accumulation, once
        if let Some((_, buf, st)) = &self.dump {
            if self.n >= self.opts.max_samples && st.load(Ordering::Acquire) == FREE {
                enc.copy_buffer_to_buffer(&t.acc, 0, buf, 0, t.ref_res.x as u64 * t.ref_res.y as u64 * 16);
                st.store(COPIED, Ordering::Release);
            }
        }
        // RC_DUMP: the RC image at the --frames frame, once
        if let Some((_, buf, st)) = &self.rc_dump {
            if RC_DUMP_NOW.load(Ordering::Acquire) && st.load(Ordering::Acquire) == FREE {
                enc.copy_buffer_to_buffer(&t.hdr, 0, buf, 0, t.res.x as u64 * t.res.y as u64 * 16);
                st.store(COPIED, Ordering::Release);
            }
        }
        // error statistics about every 30 frames, when the readback buffer is free
        self.err_frame += 1;
        if self.err_frame >= 30 && self.err_state.load(Ordering::Acquire) == FREE {
            self.err_frame = 0;
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ref error"), timestamp_writes: None });
                pass.set_pipeline(&err_pipe);
                pass.set_bind_group(0, &t.bg_comp, &[]);
                pass.dispatch_workgroups(t.res.x.div_ceil(8).div_ceil(8), t.res.y.div_ceil(8).div_ceil(8), 1);
            }
            enc.copy_buffer_to_buffer(&t.err, 0, &t.err_read, 0, t.err_n * 32);
            self.err_pending_n = self.n;
            self.err_state.store(COPIED, Ordering::Release);
        }
    }

    /// After submit: map / read the error sums (relL1, mre, mae, rmse, gradL1).
    pub fn after_submit(&mut self, perf: &SharedPerf) {
        let Some(t) = &self.target else { return };
        let dumps = [(&self.dump, "REF_DUMP", t.ref_res), (&self.rc_dump, "RC_DUMP", t.res)];
        for (d, name, dres) in dumps {
            let Some((path, buf, st)) = d else { continue };
            match st.load(Ordering::Acquire) {
                COPIED => {
                    st.store(MAPPING, Ordering::Release);
                    let st = st.clone();
                    buf.slice(..).map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { MAPPED } else { FREE }, Ordering::Release));
                }
                MAPPED => {
                    let bytes = buf.slice(..).get_mapped_range().map(|v| v.to_vec()).unwrap_or_default();
                    buf.unmap();
                    st.store(DONE, Ordering::Release);
                    #[cfg(not(target_arch = "wasm32"))]
                    match std::fs::write(path, &bytes) {
                        Ok(()) => {
                            println!("{name} {path}: {}x{} rgba32f, {} spp", dres.x, dres.y, self.n);
                            if name == "REF_DUMP" { &REF_DUMPED } else { &RC_DUMPED }.store(true, Ordering::Release);
                        }
                        Err(e) => eprintln!("{name} {path}: {e}"),
                    }
                    let _ = (path, bytes, name, dres);
                }
                _ => {}
            }
        }
        if !self.active {
            perf.lock().unwrap().ref_err = None;
        }
        match self.err_state.load(Ordering::Acquire) {
            COPIED => {
                self.err_state.store(MAPPING, Ordering::Release);
                let st = self.err_state.clone();
                t.err_read.slice(..).map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { MAPPED } else { FREE }, Ordering::Release));
            }
            MAPPED => {
                // per 8×8 block: (|d|, ref, relative |d|, d²), (Σ rc, Σ ref, pixels, -)
                let mut s = [0f64; 4];
                let mut means = vec![];
                if let Ok(view) = t.err_read.slice(..).get_mapped_range() {
                    for b in bytemuck::cast_slice::<u8, [f32; 8]>(&view) {
                        for j in 0..4 {
                            s[j] += b[j] as f64;
                        }
                        let k = (b[6] as f64).max(1.0);
                        means.push((b[4] as f64 / k, b[5] as f64 / k));
                    }
                }
                // gradient error: relative L1 of the differences between neighbouring block means (rc vs reference);
                // blockiness, probe grids and smeared shadow edges show here when relL1 averages them away
                let ratio = means.iter().map(|m| m.0).sum::<f64>() / means.iter().map(|m| m.1).sum::<f64>().max(1e-9);
                let nbx = t.res.x.div_ceil(8) as usize;
                let (mut ge, mut gr) = (0f64, 0f64);
                for (i, &(a, r)) in means.iter().enumerate() {
                    for j in [i + 1, i + nbx] {
                        if (j == i + 1 && j % nbx == 0) || j >= means.len() {
                            continue;
                        }
                        let (a2, r2) = means[j];
                        if (a2 - a).is_finite() && (r2 - r).is_finite() {
                            ge += ((a2 - a) - (r2 - r)).abs();
                            gr += (r2 - r).abs();
                        }
                    }
                }
                t.err_read.unmap();
                self.err_state.store(FREE, Ordering::Release);
                let n = (t.res.x * t.res.y) as f64;
                perf.lock().unwrap().ref_err = self.active.then_some([s[0] / s[1].max(1e-9), s[2] / n, s[0] / n, (s[3] / n).sqrt(), self.err_pending_n as f64, ge / gr.max(1e-9), ratio]);
            }
            _ => {}
        }
    }
}
