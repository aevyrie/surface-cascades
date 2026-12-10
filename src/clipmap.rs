//! GPU side of the per-mesh fields: the field pool/data (group 0, bindings 15-17), mesh-mover poses, and the
//! camera-centred SDF clipmaps (port of proto/mesh/clipmap.js + the clipmap path of proto/sdf.js).
//!
//! Levels L = 0..NL-1: N³ voxels (N = 128) of h_L = h0·2^L, window = world voxels [o_L, o_L + N) with o_L a multiple
//! of 8, re-centred when the camera is > 8 voxels off centre. Storage is toroidal (world voxel v at slot v mod N),
//! so scrolling only recomposites the slabs that entered the window. All levels share one RG16F 3D texture
//! (N × N × (N+1)·NL; layer N of a level duplicates slot 0). Composite (compute, one dispatch per region): per
//! voxel min over the static instances whose world box (+ cap) overlaps its 8³-voxel brick (CPU BVH lists, rebuilt
//! when the level scrolls) plus the active dynamic instances, clamped to CAP·h_L. A moving instance recomposites
//! (old box ∪ new box) + cap in each level.

use bevy::math::{IVec3, Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

use crate::fields::{inv_rigid, world_box, Bvh, FieldLib};
use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Pose, SceneTime};

pub const CLIP_N: i32 = 128;
const NZ: u32 = CLIP_N as u32 + 1;
const CAP: f32 = 4.0;
const MAXL: usize = 8;
const MAXD: usize = 16;
pub const MAXMV: usize = 8;
const MAX_REGIONS: usize = 128;

/// Mirrors `SdfU` in shaders/fields.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SdfUniform {
    clip_lv: [[f32; 4]; MAXL],
    clip: [f32; 4],
    f_off: [i32; 4],
    f_pool: [f32; 4],
    mv_n: [u32; 4],
    mv: [[f32; 4]; 5 * MAXMV],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompLevel {
    h: f32,
    cap: f32,
    layer0: i32,
    dyn_n: u32,
    dyn_i: [[i32; 4]; 4],
    dyn_min: [[f32; 4]; MAXD],
    dyn_max: [[f32; 4]; MAXD],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Region {
    a: [i32; 4],
    b: [i32; 4],
    _pad: [u32; 56],
}

pub struct ClipCfg {
    pub h0: f32,
    pub levels: usize,
    /// mesh movers composited into the clipmap (proto sdfMovers=clip) or only evaluated directly
    pub movers_in_clip: bool,
    pub cam0: Vec3,
}

pub struct MeshMover {
    pub field: usize,
    pub inst: usize,
    pub mat: f32,
    pub pose: fn(&SceneTime) -> Pose,
    on: bool,
    key: Option<(Vec3, [f32; 9], bool)>,
    inv: [[f32; 4]; 3],
    bmin: Vec3,
    bmax: Vec3,
}

impl MeshMover {
    pub fn new(field: usize, inst: usize, mat: f32, pose: fn(&SceneTime) -> Pose) -> Self {
        Self { field, inst, mat, pose, on: false, key: None, inv: [[0.0; 4]; 3], bmin: Vec3::ZERO, bmax: Vec3::ZERO }
    }
}

/// Built by sdf.rs, consumed by `FieldGpu::new`.
pub struct FieldsInit {
    pub lib: Arc<FieldLib>,
    pub clip: Option<ClipCfg>,
    pub movers: Vec<MeshMover>,
}

struct Level {
    h: f32,
    o: Option<IVec3>,
    u: wgpu::Buffer,
    tab: wgpu::Buffer,
    list: wgpu::Buffer,
    bg: Option<wgpu::BindGroup>,
}

struct Clip {
    tex: wgpu::Texture,
    store_view: wgpu::TextureView,
    levels: Vec<Level>,
    bvh: Bvh,
    statics: Vec<usize>,
    pipe: wgpu::ComputePipeline,
    g0: wgpu::BindGroup,
    l1: wgpu::BindGroupLayout,
    region_u: wgpu::Buffer,
    region_bg: wgpu::BindGroup,
    movers_in_clip: bool,
    /// this frame's regions: (level, a, b)
    regions: Vec<(usize, IVec3, IVec3)>,
}

pub struct FieldGpu {
    pub u: wgpu::Buffer,
    pub pool_view: wgpu::TextureView,
    pub data: wgpu::Buffer,
    /// clipmap texture view for group 0 binding 5 (clipmap mode)
    pub clip_view: Option<wgpu::TextureView>,
    uni: SdfUniform,
    lib: Option<Arc<FieldLib>>,
    inst_data: Vec<[f32; 4]>,
    movers: Vec<MeshMover>,
    clip: Option<Clip>,
    pub last: String,
}

fn rot_key(r: Mat3) -> [f32; 9] {
    r.to_cols_array()
}

impl FieldGpu {
    /// `samp` = group-0 sampler (binding 7). Without fields: 1×1 dummies.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, init: Option<FieldsInit>, samp: &wgpu::Sampler) -> Self {
        use wgpu::util::DeviceExt;
        let mut uni = SdfUniform::zeroed();
        let Some(init) = init else {
            let pool = device.create_texture_with_data(
                queue,
                &tex3d_desc("field pool", [1, 1, 1], wgpu::TextureFormat::Rg8Unorm, wgpu::TextureUsages::empty()),
                Default::default(),
                &[0, 0],
            );
            return Self {
                u: uniform_init(device, "sdf u", &uni),
                pool_view: pool.create_view(&Default::default()),
                data: storage_init(device, "field data", &[[0f32; 4]]),
                clip_view: None,
                uni,
                lib: None,
                inst_data: vec![],
                movers: vec![],
                clip: None,
                last: String::new(),
            };
        };
        let lib = init.lib;
        let g = lib.gpu_data();
        let pool = device.create_texture_with_data(
            queue,
            &tex3d_desc("field pool", g.dims.map(|d| d as u32), wgpu::TextureFormat::Rg8Unorm, wgpu::TextureUsages::empty()),
            Default::default(),
            &g.pool,
        );
        let data = storage_init(device, "field data", &g.data);
        uni.f_off = g.off;
        uni.f_pool = [1.0 / g.dims[0] as f32, 1.0 / g.dims[1] as f32, 1.0 / g.dims[2] as f32, g.py as f32];
        uni.mv_n = [init.movers.len() as u32, 0, 0, 0];
        let u = uniform_init(device, "sdf u", &uni);
        let pool_view = pool.create_view(&Default::default());
        let n_inst = lib.instances.len();
        let inst_data = g.data[..4 * n_inst].to_vec();
        let mut s = Self { u, pool_view, data, clip_view: None, uni, lib: None, inst_data, movers: init.movers, clip: None, last: String::new() };
        if let Some(cfg) = init.clip {
            let nl = cfg.levels.min(MAXL);
            let tex = device.create_texture(&tex3d_desc(
                "clipmap",
                [CLIP_N as u32, CLIP_N as u32, NZ * nl as u32],
                wgpu::TextureFormat::Rg16Float,
                wgpu::TextureUsages::STORAGE_BINDING,
            ));
            let l0 = layout(
                device,
                "clip composite g0",
                &[sampler_entry(7), uniform_entry(15), tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }), storage_entry(17, true)],
            );
            let l1 = layout(
                device,
                "clip composite g1",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rg16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            );
            let l2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("clip region"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Region>() as u64),
                    },
                    count: None,
                }],
            });
            let pipe = compute_pipeline(
                device,
                "clip composite",
                &format!("{}\n{}", include_str!("shaders/fields.wgsl"), include_str!("shaders/clip_composite.wgsl")),
                &[&l0, &l1, &l2],
            );
            let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clip composite g0"),
                layout: &l0,
                entries: &[
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(samp) },
                    wgpu::BindGroupEntry { binding: 15, resource: s.u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&s.pool_view) },
                    wgpu::BindGroupEntry { binding: 17, resource: s.data.as_entire_binding() },
                ],
            });
            let region_u = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("clip regions"),
                size: (MAX_REGIONS * std::mem::size_of::<Region>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let region_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clip region"),
                layout: &l2,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &region_u,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<Region>() as u64),
                    }),
                }],
            });
            let statics: Vec<usize> = (0..lib.instances.len()).filter(|&i| !lib.instances[i].dynamic).collect();
            let bvh = Bvh::new(statics.iter().map(|&i| (lib.instances[i].box_min, lib.instances[i].box_max)).collect());
            let levels = (0..nl)
                .map(|l| Level {
                    h: cfg.h0 * 2f32.powi(l as i32),
                    o: None,
                    u: uniform_init(device, "clip level", &CompLevel::zeroed()),
                    tab: storage_zeroed(device, "clip tab", 4096 * 8),
                    list: storage_zeroed(device, "clip list", 16),
                    bg: None,
                })
                .collect();
            s.clip_view = Some(tex.create_view(&Default::default()));
            let store_view = tex.create_view(&Default::default());
            s.uni.clip = [nl as f32, CAP, cfg.movers_in_clip as u32 as f32, 0.0];
            s.clip = Some(Clip { tex, store_view, levels, bvh, statics, pipe, g0, l1, region_u, region_bg, movers_in_clip: cfg.movers_in_clip, regions: vec![] });
            s.lib = Some(lib);
            // initial poses + full composite around the start camera
            s.prepare(device, queue, &SceneTime { time_ms: 0.0, light_on: true }, cfg.cam0, true);
        } else {
            s.lib = Some(lib);
        }
        s
    }

    pub fn has_clip(&self) -> bool {
        self.clip.is_some()
    }

    /// Per frame, before the solver (proto sdf.update): mesh-mover poses, clipmap scroll / recomposite regions.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, t: &SceneTime, cam: Vec3, force: bool) {
        let Some(lib) = self.lib.clone() else { return };
        // mesh movers -> instances (+ the direct-evaluation uniform block)
        let mut moved: Vec<(Option<(Vec3, Vec3)>, Option<(Vec3, Vec3)>)> = vec![];
        for (k, mv) in self.movers.iter_mut().enumerate() {
            let p = (mv.pose)(t);
            let key = (p.pos, rot_key(p.rot), p.on);
            let f = &lib.fields[mv.field];
            if mv.key != Some(key) {
                let old = mv.on.then_some((mv.bmin, mv.bmax));
                mv.inv = inv_rigid(p.rot, p.pos);
                (mv.bmin, mv.bmax) = world_box(p.rot, p.pos, f.lo, f.hi);
                mv.on = p.on;
                mv.key = Some(key);
                moved.push((old, p.on.then_some((mv.bmin, mv.bmax))));
                let d = [mv.inv[0], mv.inv[1], mv.inv[2], [mv.field as f32, 0.0, 0.0, 0.0]];
                self.inst_data[4 * mv.inst..4 * mv.inst + 4].copy_from_slice(&d);
            }
            let c = (f.lo + f.hi) * 0.5;
            let r = f.ext.length() * 0.5;
            let wc = p.rot * c + p.pos;
            self.uni.mv[5 * k] = mv.inv[0];
            self.uni.mv[5 * k + 1] = mv.inv[1];
            self.uni.mv[5 * k + 2] = mv.inv[2];
            self.uni.mv[5 * k + 3] = [wc.x, wc.y, wc.z, if mv.on { r } else { -1.0 }];
            self.uni.mv[5 * k + 4] = [mv.field as f32, mv.mat, 0.0, 0.0];
        }
        if !moved.is_empty() {
            queue.write_buffer(&self.data, 0, bytemuck::cast_slice(&self.inst_data));
        }
        if let Some(clip) = self.clip.as_mut() {
            clip.regions.clear();
            let dyn_list: Vec<(usize, Vec3, Vec3)> = if clip.movers_in_clip {
                self.movers.iter().filter(|m| m.on).map(|m| (m.inst, m.bmin, m.bmax)).collect()
            } else {
                vec![]
            };
            let mut lists_ms = 0.0;
            for li in 0..clip.levels.len() {
                let lv = &mut clip.levels[li];
                let c = cam / lv.h;
                let snap = |v: f32| 8 * ((v - CLIP_N as f32 / 2.0) / 8.0).round() as i32;
                let o2 = match lv.o {
                    Some(o) if !force => {
                        let mut o = o;
                        for k in 0..3 {
                            if (c[k] - (o[k] as f32 + CLIP_N as f32 / 2.0)).abs() > 8.0 {
                                o[k] = snap(c[k]);
                            }
                        }
                        o
                    }
                    _ => IVec3::new(snap(c.x), snap(c.y), snap(c.z)),
                };
                let old = lv.o;
                // per-level composite parameters (dynamic list changes with movers)
                let mut cu = CompLevel::zeroed();
                cu.h = lv.h;
                cu.cap = CAP * lv.h;
                cu.layer0 = li as i32 * NZ as i32;
                cu.dyn_n = dyn_list.len().min(MAXD) as u32;
                for (k, &(i, mn, mx)) in dyn_list.iter().take(MAXD).enumerate() {
                    cu.dyn_i[k / 4][k % 4] = i as i32;
                    cu.dyn_min[k] = mn.extend(0.0).to_array();
                    cu.dyn_max[k] = mx.extend(0.0).to_array();
                }
                queue.write_buffer(&lv.u, 0, bytemuck::bytes_of(&cu));
                if old == Some(o2) && !force {
                    continue;
                }
                lv.o = Some(o2);
                let t0 = bevy::platform::time::Instant::now();
                rebuild_lists(device, lv, &clip.bvh, &clip.statics, &clip.l1, &clip.store_view);
                lists_ms += t0.elapsed().as_secs_f64() * 1e3;
                let n = IVec3::splat(CLIP_N);
                match old {
                    Some(old) if !force && (o2 - old).abs().max_element() < CLIP_N => {
                        for k in 0..3 {
                            if o2[k] == old[k] {
                                continue;
                            }
                            let (mut a, mut b) = (o2, o2 + n);
                            if o2[k] > old[k] {
                                a[k] = old[k] + CLIP_N;
                            } else {
                                b[k] = old[k];
                            }
                            clip.regions.push((li, a, b));
                        }
                    }
                    _ => clip.regions.push((li, o2, o2 + n)),
                }
            }
            if clip.movers_in_clip {
                for (old, now) in &moved {
                    for li in 0..clip.levels.len() {
                        let h = clip.levels[li].h;
                        let cap = CAP * h;
                        let vox = |(mn, mx): (Vec3, Vec3)| (((mn - cap) / h).floor().as_ivec3(), ((mx + cap) / h).ceil().as_ivec3());
                        let r: Vec<(IVec3, IVec3)> = [*old, *now].into_iter().flatten().map(vox).collect();
                        let vol = |(a, b): (IVec3, IVec3)| (b - a).max(IVec3::ZERO).as_vec3().element_product();
                        if r.len() == 2 {
                            let u = (r[0].0.min(r[1].0), r[0].1.max(r[1].1));
                            if vol(u) <= vol(r[0]) + vol(r[1]) {
                                clip.regions.push((li, u.0, u.1));
                                continue;
                            }
                        }
                        for x in r {
                            clip.regions.push((li, x.0, x.1));
                        }
                    }
                }
            }
            // clamp to the windows and upload
            let levels = &clip.levels;
            clip.regions.retain_mut(|(li, a, b)| {
                let o = levels[*li].o.unwrap();
                *a = a.max(o);
                *b = b.min(o + IVec3::splat(CLIP_N));
                a.cmplt(*b).all()
            });
            clip.regions.truncate(MAX_REGIONS);
            let data: Vec<Region> = clip
                .regions
                .iter()
                .map(|(_, a, b)| Region { a: a.extend(0).to_array(), b: b.extend(0).to_array(), _pad: [0; 56] })
                .collect();
            if !data.is_empty() {
                queue.write_buffer(&clip.region_u, 0, bytemuck::cast_slice(&data));
            }
            for (l, lv) in clip.levels.iter().enumerate() {
                let o = lv.o.unwrap();
                self.uni.clip_lv[l] = [lv.h, o.x as f32, o.y as f32, o.z as f32];
            }
            let vox: i64 = clip.regions.iter().map(|(_, a, b)| (*b - *a).as_i64vec3().element_product()).sum();
            self.last = if clip.regions.is_empty() { String::new() } else { format!("{} regions, {vox} voxels, lists {lists_ms:.1} ms", clip.regions.len()) };
        }
        queue.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// Composite this frame's clipmap regions (before the solver).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let Some(clip) = &self.clip else { return };
        if clip.regions.is_empty() {
            return;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sdf update"), timestamp_writes: timer.writes("sdf update") });
        pass.set_pipeline(&clip.pipe);
        pass.set_bind_group(0, &clip.g0, &[]);
        for (r, (li, a, b)) in clip.regions.iter().enumerate() {
            let Some(bg) = &clip.levels[*li].bg else { continue };
            pass.set_bind_group(1, bg, &[]);
            pass.set_bind_group(2, &clip.region_bg, &[(r * std::mem::size_of::<Region>()) as u32]);
            let n = (*b - *a).as_uvec3();
            pass.dispatch_workgroups(n.x.div_ceil(4), n.y.div_ceil(4), n.z.div_ceil(4));
        }
    }
}

/// CPU brick lists for a level's current window: per 8³-voxel brick (16³ toroidal table) the static instances
/// whose world box (+ cap) overlaps it.
fn rebuild_lists(device: &wgpu::Device, lv: &mut Level, bvh: &Bvh, statics: &[usize], l1: &wgpu::BindGroupLayout, store: &wgpu::TextureView) {
    let o = lv.o.unwrap();
    let (h, cap) = (lv.h, CAP * lv.h);
    let bsz = 8.0 * h;
    let bo = IVec3::new(o.x >> 3, o.y >> 3, o.z >> 3);
    let mut tab = vec![[0i32; 2]; 4096];
    let mut list: Vec<i32> = vec![];
    for z in 0..16 {
        for y in 0..16 {
            for x in 0..16 {
                let wb = bo + IVec3::new(x, y, z);
                let s = wb.rem_euclid(IVec3::splat(16));
                let e = (s.x + 16 * (s.y + 16 * s.z)) as usize;
                let mn = wb.as_vec3() * bsz - cap;
                let mx = (wb + 1).as_vec3() * bsz + cap;
                let off = list.len();
                bvh.overlap(mn, mx, |k| list.push(statics[k] as i32));
                tab[e] = [off as i32, (list.len() - off) as i32];
            }
        }
    }
    if list.is_empty() {
        list.push(0);
    }
    lv.tab = storage_init(device, "clip tab", &tab);
    lv.list = storage_init(device, "clip list", &list);
    lv.bg = Some(bind_group(
        device,
        "clip level",
        l1,
        &[lv.u.as_entire_binding(), lv.tab.as_entire_binding(), lv.list.as_entire_binding(), wgpu::BindingResource::TextureView(store)],
    ));
}

fn tex3d_desc(label: &str, dims: [u32; 3], format: wgpu::TextureFormat, extra: wgpu::TextureUsages) -> wgpu::TextureDescriptor<'_> {
    wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | extra,
        view_formats: &[],
    }
}
