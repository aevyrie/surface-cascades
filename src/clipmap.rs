//! GPU side of the per-mesh fields: the field brick pool and data (group 0, bindings 15-17), mesh-mover poses, the skin
//! volume, and the sparse camera-centred SDF clipmap that rays march (shaders/sdf_clip.wgsl).
//!
//! Clipmap levels L = 0..NL-1: windows of NB³ bricks of 8³ voxels of h_L = h0·2^L, stored toroidally (world brick b
//! at page b mod NB). A level whose window can hold every static instance stays on them; the finer ones follow the
//! camera, re-centred (by whole bricks) when it is more than two bricks off centre. The coarsest level holds them
//! (sdf.rs, `levels_for`), so beyond its window there is nothing. A brick is
//! stored only when some point of it may lie within the band (BAND voxels) of a surface: its page names a slot of
//! the brick pool (9³ voxels: the brick and its neighbours' first layer, so a trilinear read stays in the slot).
//! Every other page holds the union's distance at the brick's centre, a bound for the whole brick (1-Lipschitz).
//! Each level also has a dense grid of the static distance at every fourth voxel (DENSE³ samples over the window,
//! two per brick axis, with no indirection): rays step on its trilinear read, a bound once its interpolation error
//! is taken off, and read the bricks only where that bound comes within the band.
//! Each frame the CPU finds the dirty bricks (those a scrolled window enters, and those within reach of an
//! instance's old or new box when it moved), decides from the instances' CPU fields which need a slot, lists for
//! each the instances that come within the cap of it (BVH over the static instance boxes, plus the movers), and the
//! GPU composites those bricks: per voxel the least distance over the listed instances (clip_composite.wgsl). The
//! cost follows what changed; memory follows the level count and NB.

use bevy::math::{IVec3, Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::sync::Arc;

use crate::field_pool::FieldPool;
use crate::fields::{inv_rigid, world_box, Bvh, FieldLib};
use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Pose, SceneTime};

/// voxels per level window axis, and bricks
pub const CLIP_N: i32 = 512;
const NB: i32 = CLIP_N / 8;
/// most levels
pub const MAXL: usize = 8;
/// a brick is stored where a point of it may come within BAND voxels of a surface
const BAND: f32 = 2.0;
/// an empty page's slot
const EMPTY: u32 = u32::MAX;
/// set in a page word without a slot (slots stay below LIGHT)
const NO_SLOT: u32 = 1 << 31;
/// set in a static page word whose slot may hold a direct light's id (sdf_clip.wgsl shadow_static_id)
const LIGHT: u32 = 1 << 30;

/// dense samples per level window axis: one every 4 voxels
const DENSE: i32 = CLIP_N / 4;

/// d as f16 bits, its magnitude rounded down (still a bound)
fn f16_bound(d: f32) -> u16 {
    let mut h = half::f16::from_f32(d);
    if h.to_f32().abs() > d.abs() {
        h = half::f16::from_bits(h.to_bits() - 1);
    }
    h.to_bits()
}

/// An empty static page: NO_SLOT and the distance d as f16, its magnitude rounded down.
fn empty_page(d: f32) -> u32 {
    NO_SLOT | f16_bound(d) as u32
}
pub const MAXMV: usize = 32;
/// the skin volume reaches this far past the skin segments' bounding spheres (as far as a mover's field, fields::REACH)
const SKIN_MARGIN: f32 = crate::fields::REACH;
/// the skin volume's extent over the rest pose's, room for the other poses (beyond it the voxels grow)
const SKIN_SLACK: f32 = 1.25;

/// Mirrors `SdfU` in shaders/fields.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SdfUniform {
    clip_lv: [[f32; 4]; MAXL],
    clip: [f32; 4],
    /// brick pool: 1 / texels per axis
    clip_pool: [f32; 4],
    /// dense samples: 1 / texels per axis, samples per window axis
    clip_dense: [f32; 4],
    f_off: [i32; 4],
    f_pool: [f32; 4],
    /// mesh movers, first skin segment, the segments' largest offset from the skinned mesh (f32 bits), 1 if a rigid
    /// mover is a direct light
    mv_n: [u32; 4],
    /// skin volume: world corner, voxel size (0: no skin)
    skin_o: [f32; 4],
    /// skin volume: voxels per axis, the skin's material
    skin_n: [f32; 4],
    mv: [[f32; 4]; 5 * MAXMV],
}

/// Mirrors `CompU` in shaders/clip_composite.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompU {
    lv: [[f32; 4]; MAXL],
    pool: [u32; 4],
}

pub struct ClipCfg {
    pub h0: f32,
    pub levels: usize,
    /// mesh movers composited into the clipmap (default) or only evaluated directly
    pub movers_in_clip: bool,
    pub cam0: Vec3,
    /// the static instances' world box
    pub world: (Vec3, Vec3),
}

/// The window of a level of voxel h holding the box `world` (with two bricks to spare on each side), if it can:
/// its origin (world bricks).
fn holding_window(h: f32, world: (Vec3, Vec3)) -> Option<IVec3> {
    let b = 8.0 * h;
    let (lo, hi) = ((world.0 / b).floor().as_ivec3() - 2, (world.1 / b).floor().as_ivec3() + 2);
    // bricks lo ..= hi, centred in [o, o + NB)
    ((hi - lo).max_element() < NB).then(|| (lo + hi + 1 - NB).div_euclid(IVec3::splat(2)))
}

/// Whether a level of voxel h stays on the box `world` (holding it): with level 0 so, the static distance never
/// changes.
pub fn holds_world(h: f32, world: (Vec3, Vec3)) -> bool {
    holding_window(h, world).is_some()
}

/// Levels for voxel h0: up to the first whose window holds the box `world` (at most MAXL).
pub fn levels_for(h0: f32, world: (Vec3, Vec3)) -> usize {
    (1..=MAXL).find(|&nl| holding_window(h0 * 2f32.powi(nl as i32 - 1), world).is_some()).unwrap_or(MAXL)
}

pub struct MeshMover {
    pub field: usize,
    pub inst: usize,
    pub mat: f32,
    /// its surface is a direct light (MoverDef::direct_light)
    pub light: bool,
    pub pose: fn(&SceneTime) -> Pose,
    /// a segment of a skinned mesh (the segments come last)
    pub skin: bool,
    on: bool,
    key: Option<(Vec3, [f32; 9], bool)>,
    inv: [[f32; 4]; 3],
    bmin: Vec3,
    bmax: Vec3,
}

impl MeshMover {
    pub fn new(field: usize, inst: usize, mat: f32, light: bool, pose: fn(&SceneTime) -> Pose, skin: bool) -> Self {
        Self { field, inst, mat, light, pose, skin, on: false, key: None, inv: [[0.0; 4]; 3], bmin: Vec3::ZERO, bmax: Vec3::ZERO }
    }
}

/// Built by sdf.rs, consumed by `FieldGpu::new`.
pub struct FieldsInit {
    pub lib: Arc<FieldLib>,
    pub clip: Option<ClipCfg>,
    pub movers: Vec<MeshMover>,
}

/// The skin volume (skin_vol.wgsl): the skin segments' distance on a world-aligned voxel grid around them, rewritten
/// when they move, so a read of the skin (fields.wgsl sdf_skin) is one texture sample however many segments it has.
struct SkinVol {
    dims: [u32; 3],
    /// voxel size (grows when a pose needs more than the volume holds)
    v0: f32,
    mat: f32,
    store: wgpu::TextureView,
    pipe: Pipe<wgpu::ComputePipeline>,
    g0: wgpu::BindGroup,
    g1: wgpu::BindGroup,
    /// a segment moved since the volume was written
    dirty: bool,
}

fn skin_texture(device: &wgpu::Device, dims: [u32; 3]) -> wgpu::Texture {
    device.create_texture(&tex3d_desc("skin volume", dims, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::STORAGE_BINDING))
}

struct Level {
    h: f32,
    /// window origin (world bricks)
    o: Option<IVec3>,
    /// the origin of a window that holds every static instance: the level stays there
    pinned: Option<IVec3>,
    /// per page (toroidal: world brick b at b mod NB, x fastest), the static instances: their pool slot, or NO_SLOT
    /// with their distance at the brick's centre in the low 16 bits (f16, rounded towards zero)
    page: Vec<u32>,
    /// per page, the movers: their pool slot or NO_SLOT
    mpage: Vec<u32>,
    /// per page kind (static, movers), the page layers (z mod NB) written since the last upload, one bit each
    dirty_z: [u64; 2],
    /// the static instances' distance at dense sample j (world, centre (4j + 2)·h) at j mod DENSE (f16 bits, rounded
    /// towards zero); brick b holds samples 2b + {0, 1}³
    dense: Vec<u16>,
    dense_dirty: bool,
}

/// What a dirty brick needs: a slot with these instances listed, or none (the centre's distance).
enum Brick {
    Empty(f32),
    /// the centre's distance, the instances, whether one of them may be a direct light
    Band(f32, Vec<i32>, bool),
}

/// A dirty brick's static part: what it needs, and its 8 dense samples (x fastest).
type Static = (Brick, [f32; 8]);

struct Clip {
    levels: Vec<Level>,
    bvh: Bvh,
    statics: Vec<usize>,
    /// per instance: one of its field's materials may be a direct light
    light: Vec<bool>,
    page_tex: wgpu::Texture,
    page_view: wgpu::TextureView,
    /// the levels' dense samples: R16Float, DENSE² × DENSE per level, level L's window at z = DENSE·L, laid out from
    /// the window's corner (not toroidally) so that trilinear reads filter in hardware
    dense_tex: wgpu::Texture,
    dense_view: wgpu::TextureView,
    /// brick pool, created at the first composite (its capacity from the bricks the start needs)
    pool: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// bricks along x, y; capacity
    pool_dims: [u32; 3],
    free: Vec<u32>,
    pipe: Pipe<wgpu::ComputePipeline>,
    g0: wgpu::BindGroup,
    l1: wgpu::BindGroupLayout,
    comp_u: wgpu::Buffer,
    jobs_buf: wgpu::Buffer,
    list_buf: wgpu::Buffer,
    g1: Option<wgpu::BindGroup>,
    movers_in_clip: bool,
    /// this frame's composite jobs: (world brick, level), (slot, list offset, count, 0)
    jobs: Vec<[i32; 8]>,
    lists: Vec<i32>,
    /// pool overflows so far (bricks left without a slot)
    overflow: usize,
    /// per level and page: its index in this frame's dirty list (u32::MAX: none)
    marks: Vec<u32>,
    /// update cost since the last report: frames, CPU ms (sum, max), bricks dirty, bricks composited
    stats: (u32, f64, f64, usize, usize),
}

pub struct FieldGpu {
    pub u: wgpu::Buffer,
    pub pool_view: wgpu::TextureView,
    pub data: wgpu::Buffer,
    /// skin volume for group 0 binding 19 (1×1×1 without skin)
    pub skin_view: wgpu::TextureView,
    skin: Option<SkinVol>,
    uni: SdfUniform,
    lib: Option<Arc<FieldLib>>,
    inst_data: Vec<[f32; 4]>,
    /// the fields' pages on the GPU (field_pool.rs)
    fpool: Option<FieldPool>,
    movers: Vec<MeshMover>,
    clip: Option<Clip>,
    pub last: String,
    /// the movers that moved this frame (prepare): per mover a sphere holding it at this frame's pose and the last
    /// frame's (its bounding sphere grown by how far it moved; where it turned on or off, the sphere at the pose it has)
    pub moved: Vec<([f32; 3], f32)>,
}

fn rot_key(r: Mat3) -> [f32; 9] {
    r.to_cols_array()
}

impl FieldGpu {
    /// `samp` = group-0 sampler (binding 7); `lights`: which static material ids are direct lights (solver.rs
    /// static_lights; ids past it count as lights, and an id 0 that is one flags every brick). Without fields: 1×1
    /// dummies.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, init: Option<FieldsInit>, samp: &wgpu::Sampler, lights: &[bool]) -> Self {
        use wgpu::util::DeviceExt;
        let mut uni = SdfUniform::zeroed();
        let Some(init) = init else {
            let pool = device.create_texture_with_data(
                queue,
                &tex3d_desc("field bricks", [1, 1, 1], wgpu::TextureFormat::Rg8Unorm, wgpu::TextureUsages::empty()),
                Default::default(),
                &[0, 0],
            );
            return Self {
                u: uniform_init(device, "sdf u", &uni),
                pool_view: pool.create_view(&Default::default()),
                data: storage_init(device, "field data", &[[0f32; 4]]),
                skin_view: skin_texture(device, [1, 1, 1]).create_view(&Default::default()),
                skin: None,
                uni,
                lib: None,
                inst_data: vec![],
                fpool: None,
                movers: vec![],
                clip: None,
                last: String::new(),
                moved: vec![],
            };
        };
        let lib = init.lib;
        let size = FieldPool::size(&lib);
        let g = lib.gpu_data(size.1);
        let data = storage_init(device, "field data", &g.data);
        uni.f_off = g.off;
        let fpool = FieldPool::new(device, &lib, size, g.dir, g.blocks, &mut uni.f_off, &mut uni.f_pool);
        let first_skin = init.movers.iter().position(|m| m.skin).unwrap_or(init.movers.len());
        assert!(init.movers[first_skin..].iter().all(|m| m.skin), "skin segments must be the last mesh movers");
        assert!(first_skin <= 8, "more than 8 rigid mesh movers (fields.wgsl sdf_mesh_movers)");
        uni.mv_n = [init.movers.len() as u32, first_skin as u32, 0, init.movers[..first_skin].iter().any(|m| m.light) as u32];
        let u = uniform_init(device, "sdf u", &uni);
        let pool_view = fpool.view.clone();
        let n_inst = lib.instances.len();
        let inst_data = g.data[..4 * n_inst].to_vec();
        let mut s = Self {
            u,
            pool_view,
            data,
            skin_view: skin_texture(device, [1, 1, 1]).create_view(&Default::default()),
            skin: None,
            uni,
            lib: None,
            inst_data,
            fpool: Some(fpool),
            movers: init.movers,
            clip: None,
            last: String::new(),
            moved: vec![],
        };
        // the pages that stay resident (the movers' fields, every field's coarsest level; all when they fit)
        s.fpool.as_mut().unwrap().upload(queue, &lib, &s.data);
        if first_skin < s.movers.len() {
            // the volume's voxels per axis: the rest pose's segment spheres with slack, plus the margin
            let rest = SceneTime { time_ms: 0.0, light_on: true, poses: vec![], joints: vec![] };
            let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            for mv in &s.movers[first_skin..] {
                let (p, f) = ((mv.pose)(&rest), &lib.fields[mv.field]);
                let c = p.rot * f.ctr + p.pos;
                (lo, hi) = (lo.min(c - f.rad), hi.max(c + f.rad));
            }
            // twice the segments' finest field voxel (mover fields are baked at half the clipmap's voxel, sdf.rs)
            let v0 = 2.0 * s.movers[first_skin..].iter().map(|m| lib.fields[m.field].h).fold(f32::INFINITY, f32::min);
            let dims = (((hi - lo) * SKIN_SLACK + 2.0 * SKIN_MARGIN) / v0).ceil().max(Vec3::splat(4.0)).as_uvec3().to_array();
            let tex = skin_texture(device, dims);
            s.skin_view = tex.create_view(&Default::default());
            let l0 = layout(
                device,
                "skin volume g0",
                &[sampler_entry(7), uniform_entry(15), tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }), storage_entry(17, true)],
            );
            let l1 = layout(
                device,
                "skin volume g1",
                &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                }],
            );
            let pipe = compute_pipeline(device, "skin volume", || format!("{}\n{}", src("fields.wgsl"), src("skin_vol.wgsl")), &[&l0, &l1]);
            let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("skin volume g0"),
                layout: &l0,
                entries: &[
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(samp) },
                    wgpu::BindGroupEntry { binding: 15, resource: s.u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&s.pool_view) },
                    wgpu::BindGroupEntry { binding: 17, resource: s.data.as_entire_binding() },
                ],
            });
            let store = tex.create_view(&Default::default());
            let g1 = bind_group(device, "skin volume g1", &l1, &[wgpu::BindingResource::TextureView(&store)]);
            let mat = s.movers[first_skin].mat;
            println!("skin volume: {dims:?} voxels of {v0} m");
            s.skin = Some(SkinVol { dims, v0, mat, store, pipe, g0, g1, dirty: true });
        }
        if let Some(cfg) = init.clip {
            let nl = cfg.levels.min(MAXL);
            // the static pages of levels 0..nl, then the movers'
            let page_tex = device.create_texture(&tex3d_desc("clip pages", [NB as u32, NB as u32, (2 * NB as usize * nl) as u32], wgpu::TextureFormat::R32Uint, wgpu::TextureUsages::empty()));
            let dense_tex = device.create_texture(&tex3d_desc("clip dense", [DENSE as u32, DENSE as u32, (DENSE as usize * nl) as u32], wgpu::TextureFormat::R16Float, wgpu::TextureUsages::empty()));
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
            let pipe = compute_pipeline(device, "clip composite", || format!("{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl")), &[&l0, &l1]);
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
            let statics: Vec<usize> = (0..lib.instances.len()).filter(|&i| !lib.instances[i].dynamic).collect();
            let bvh = Bvh::new(statics.iter().map(|&i| (lib.instances[i].box_min, lib.instances[i].box_max)).collect());
            let levels = (0..nl)
                .map(|l| Level {
                    h: cfg.h0 * 2f32.powi(l as i32),
                    o: None,
                    pinned: holding_window(cfg.h0 * 2f32.powi(l as i32), cfg.world),
                    page: vec![empty_page(0.0); (NB * NB * NB) as usize],
                    mpage: vec![EMPTY; (NB * NB * NB) as usize],
                    dirty_z: [u64::MAX; 2],
                    dense: vec![0; (DENSE * DENSE * DENSE) as usize],
                    dense_dirty: true,
                })
                .collect();
            s.uni.clip = [nl as f32, NB as f32, cfg.movers_in_clip as u32 as f32, CAP];
            s.uni.clip_dense = [1.0 / DENSE as f32, 1.0 / DENSE as f32, 1.0 / (DENSE as usize * nl) as f32, DENSE as f32];
            s.clip = Some(Clip {
                levels,
                bvh,
                statics,
                light: lib.instances.iter().map(|i| lights.first() != Some(&false) || lib.mats(i.field).iter().any(|&m| lights.get(m as usize) != Some(&false))).collect(),
                page_view: page_tex.create_view(&Default::default()),
                page_tex,
                dense_view: dense_tex.create_view(&Default::default()),
                dense_tex,
                pool: None,
                pool_dims: [0; 3],
                free: vec![],
                pipe,
                g0,
                l1,
                comp_u: uniform_init(device, "clip composite u", &CompU::zeroed()),
                jobs_buf: storage_zeroed(device, "clip jobs", 32),
                list_buf: storage_zeroed(device, "clip lists", 16),
                g1: None,
                movers_in_clip: cfg.movers_in_clip,
                jobs: vec![],
                lists: vec![],
                overflow: 0,
                marks: vec![u32::MAX; (NB * NB * NB) as usize * nl],
                stats: (0, 0.0, 0.0, 0, 0),
            });
            s.lib = Some(lib);
            // initial poses and every brick around the start camera
            s.prepare(device, queue, &SceneTime { time_ms: 0.0, light_on: true, poses: vec![], joints: vec![] }, cfg.cam0, true);
            let (pages, used, cap) = s.clip_mem_mb().unwrap();
            println!("SDF clipmap memory: page table {pages:.1} MB, brick pool {used:.1} of {cap:.1} MB in use ({})", s.last);
            println!("{}; CPU {:.1} MB of pages decoded", s.fpool.as_ref().unwrap().report(), s.lib.as_ref().unwrap().cache_bytes() as f32 / 1048576.0);
        } else {
            s.lib = Some(lib);
        }
        s
    }

    /// The skin volume's placement for this frame: around the segments' spheres grown by SKIN_MARGIN, its corner on
    /// its voxel lattice; and the segments' largest offset from the skinned mesh at this pose (view.wgsl skin_lift).
    fn place_skin(&mut self, t: &SceneTime) {
        let Some(sk) = self.skin.as_mut() else { return };
        sk.dirty = true;
        let first = self.uni.mv_n[1] as usize;
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for k in (first..self.movers.len()).filter(|&k| self.movers[k].on) {
            let s = self.uni.mv[5 * k + 3];
            let c = Vec3::new(s[0], s[1], s[2]);
            (lo, hi) = (lo.min(c - s[3]), hi.max(c + s[3]));
        }
        self.uni.mv_n[2] = crate::scenes::gltf_scene::skin_rigid_error(t).to_bits();
        if lo.x > hi.x {
            self.uni.skin_o = [0.0; 4];
            return;
        }
        // a voxel of slack on each side for the corner's snap and the voxel centres
        let ext = hi - lo + 2.0 * SKIN_MARGIN;
        let n = Vec3::new(sk.dims[0] as f32, sk.dims[1] as f32, sk.dims[2] as f32);
        let v = sk.v0.max((ext / (n - 2.0)).max_element());
        let o = ((0.5 * (lo + hi) - 0.5 * n * v) / v).floor() * v;
        self.uni.skin_o = [o.x, o.y, o.z, v];
        self.uni.skin_n = [n.x, n.y, n.z, sk.mat];
    }

    pub fn has_clip(&self) -> bool {
        self.clip.is_some()
    }

    /// Per frame, before the solver: mesh-mover poses; the clipmap's window scrolls and the bricks to recomposite.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, t: &SceneTime, cam: Vec3, force: bool) {
        let Some(lib) = self.lib.clone() else { return };
        // mesh movers -> instances (+ the direct-evaluation uniform block); moved rigid movers' old and new spheres
        let first_skin = self.uni.mv_n[1] as usize;
        let mut moved: Vec<(Vec3, f32)> = vec![];
        let mut moved_any = false;
        let mut moved_skin = false;
        self.moved.clear();
        // MOVED_NOW=0: report no motion (A/B): the probes, shadow factors and near field it updates at once then
        // catch up through their change detection and history as they would for a still object
        let track = std::env::var("MOVED_NOW").map_or(true, |v| v != "0");
        for (k, mv) in self.movers.iter_mut().enumerate() {
            let p = (mv.pose)(t);
            let key = (p.pos, rot_key(p.rot), p.on);
            let f = &lib.fields[mv.field];
            let (c, r) = (f.ctr, f.rad);
            // how far any point of the mover moved since the last frame (0: it didn't): its sphere centre's step plus
            // the rotation's change at the sphere's radius (Frobenius norm of the difference, at least the spectral)
            let mut disp = 0.0;
            if mv.key != Some(key) {
                let wc = p.rot * c + p.pos;
                match mv.key {
                    _ if !track => {}
                    Some((pos0, rot0, on0)) if on0 || p.on => {
                        let rot0 = Mat3::from_cols_array(&rot0);
                        let wc0 = rot0 * c + pos0;
                        let dr = (p.rot - rot0).to_cols_array().iter().map(|x| x * x).sum::<f32>().sqrt();
                        disp = if on0 && p.on { (wc - wc0).length() + r * dr } else { f32::MIN_POSITIVE };
                        self.moved.push((if p.on { wc } else { wc0 }.to_array(), r + disp));
                    }
                    _ if p.on => {
                        disp = f32::MIN_POSITIVE;
                        self.moved.push((wc.to_array(), r));
                    }
                    _ => {}
                }
                // the clipmap recomposites around a rigid mover's old and new spheres
                if k < first_skin {
                    let old = self.uni.mv[5 * k + 3];
                    if mv.on {
                        moved.push((Vec3::new(old[0], old[1], old[2]), old[3]));
                    }
                    if p.on {
                        moved.push((wc, r));
                    }
                }
                mv.inv = inv_rigid(p.rot, p.pos);
                (mv.bmin, mv.bmax) = world_box(p.rot, p.pos, f.lo, f.hi);
                mv.on = p.on;
                mv.key = Some(key);
                moved_any = true;
                moved_skin |= mv.skin;
                let d = [mv.inv[0], mv.inv[1], mv.inv[2], [mv.field as f32, 1.0, 0.0, 0.0]];
                self.inst_data[4 * mv.inst..4 * mv.inst + 4].copy_from_slice(&d);
            }
            let wc = p.rot * c + p.pos;
            self.uni.mv[5 * k] = mv.inv[0];
            self.uni.mv[5 * k + 1] = mv.inv[1];
            self.uni.mv[5 * k + 2] = mv.inv[2];
            self.uni.mv[5 * k + 3] = [wc.x, wc.y, wc.z, if mv.on { r } else { -1.0 }];
            self.uni.mv[5 * k + 4] = [mv.field as f32, mv.mat, mv.light as u32 as f32, disp];
        }
        if moved_skin || force {
            self.place_skin(t);
        }
        if moved_any {
            queue.write_buffer(&self.data, 0, bytemuck::cast_slice(&self.inst_data));
        }
        if let Some(clip) = self.clip.as_mut() {
            let t0 = bevy::platform::time::Instant::now();
            // the rigid movers in the clipmap
            let rigid: Vec<Rigid> = if clip.movers_in_clip {
                (0..first_skin)
                    .filter(|&k| self.movers[k].on)
                    .map(|k| {
                        let (m, s) = (&self.movers[k], self.uni.mv[5 * k + 3]);
                        Rigid { inst: m.inst, ctr: Vec3::new(s[0], s[1], s[2]), rad: s[3] }
                    })
                    .collect()
            } else {
                vec![]
            };
            if !clip.movers_in_clip {
                moved.clear();
            }
            let dirty = clip.dirty_bricks(cam, &moved, force);
            let classes: Vec<(Option<Static>, Vec<i32>)> = dirty.par_iter().map(|d| clip.classify(&lib, &rigid, d)).collect();
            if clip.pool.is_none() {
                // capacity: twice what the start needs, at least 8192 bricks, whole 64 × 64 layers
                let need = classes.iter().map(|c| matches!(c.0, Some((Brick::Band(..), _))) as u32 + !c.1.is_empty() as u32).sum::<u32>();
                let layers = (2 * need).max(8192).div_ceil(POOL_XY * POOL_XY);
                clip.pool_dims = [POOL_XY, POOL_XY, layers];
                let tex = device.create_texture(&tex3d_desc(
                    "clip brick pool",
                    [9 * POOL_XY, 9 * POOL_XY, 9 * layers],
                    wgpu::TextureFormat::Rg16Float,
                    wgpu::TextureUsages::STORAGE_BINDING,
                ));
                let view = tex.create_view(&Default::default());
                clip.pool = Some((tex, view));
                clip.free = (0..POOL_XY * POOL_XY * layers).rev().collect();
                let t = [9 * POOL_XY, 9 * POOL_XY, 9 * layers].map(|v| 1.0 / v as f32);
                self.uni.clip_pool = [t[0], t[1], t[2], 0.0];
            }
            let (mut n_band, n_dirty) = (0, dirty.len());
            for (d, (stat, movers)) in dirty.into_iter().zip(classes) {
                let lv = &mut clip.levels[d.li];
                let e = page_index(d.b);
                let zbit = 1u64 << d.b.z.rem_euclid(NB);
                lv.dirty_z[1] |= zbit;
                if stat.is_some() {
                    lv.dirty_z[0] |= zbit;
                }
                // a slot for `list` in page word w, or none (w then holds NO_SLOT)
                let mut put = |list: Vec<i32>, w: &mut u32| -> bool {
                    let old = (*w & NO_SLOT == 0).then_some(*w & !LIGHT);
                    if list.is_empty() {
                        if let Some(o) = old {
                            clip.free.push(o);
                        }
                        *w = EMPTY;
                        return true;
                    }
                    let Some(slot) = old.or_else(|| clip.free.pop()) else {
                        clip.overflow += 1;
                        *w = EMPTY;
                        return false;
                    };
                    *w = slot;
                    clip.jobs.push([d.b.x, d.b.y, d.b.z, d.li as i32, slot as i32, clip.lists.len() as i32, list.len() as i32, 0]);
                    clip.lists.extend(list);
                    n_band += 1;
                    true
                };
                let brick = stat.map(|(brick, ds)| {
                    for (k, v) in ds.into_iter().enumerate() {
                        let j = 2 * d.b + IVec3::new(k as i32 & 1, (k as i32 >> 1) & 1, k as i32 >> 2);
                        lv.dense[dense_index(j)] = f16_bound(v);
                    }
                    lv.dense_dirty = true;
                    brick
                });
                let w = &mut lv.page[e];
                match brick {
                    None => {}
                    Some(Brick::Empty(dc)) => {
                        put(vec![], w);
                        *w = empty_page(dc);
                    }
                    Some(Brick::Band(dc, list, light)) => {
                        // without a slot (the pool is full) the brick keeps its centre's distance, a looser bound
                        if !put(list, w) {
                            *w = empty_page(dc);
                        } else if light {
                            *w |= LIGHT;
                        }
                    }
                }
                put(movers, &mut lv.mpage[e]);
            }
            let nl = clip.levels.len();
            for (li, lv) in clip.levels.iter_mut().enumerate() {
                let o = lv.o.unwrap();
                self.uni.clip_lv[li] = [lv.h, 8.0 * o.x as f32, 8.0 * o.y as f32, 8.0 * o.z as f32];
                if lv.dense_dirty {
                    lv.dense_dirty = false;
                    // from the window's corner: texel t holds sample 2o + t
                    let n = DENSE as usize;
                    let mut texels = vec![0u16; n * n * n];
                    texels.par_chunks_mut(n * n).enumerate().for_each(|(z, layer)| {
                        for (i, t) in layer.iter_mut().enumerate() {
                            *t = lv.dense[dense_index(2 * o + IVec3::new((i % n) as i32, (i / n) as i32, z as i32))];
                        }
                    });
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &clip.dense_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: 0, y: 0, z: (li * n) as u32 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(&texels),
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2 * n as u32), rows_per_image: Some(n as u32) },
                        wgpu::Extent3d { width: n as u32, height: n as u32, depth_or_array_layers: n as u32 },
                    );
                }
                // the runs of written layers
                for (k, z, words) in [(0, li, &lv.page), (1, nl + li, &lv.mpage)] {
                    let mut bits = std::mem::take(&mut lv.dirty_z[k]);
                    while bits != 0 {
                        let z0 = bits.trailing_zeros();
                        let n = (bits >> z0).trailing_ones();
                        bits &= !(((1u128 << (z0 + n)) - 1) as u64);
                        let layer = (NB * NB) as usize;
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &clip.page_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d { x: 0, y: 0, z: (z as i32 * NB) as u32 + z0 },
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&words[z0 as usize * layer..(z0 + n) as usize * layer]),
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * NB as u32), rows_per_image: Some(NB as u32) },
                            wgpu::Extent3d { width: NB as u32, height: NB as u32, depth_or_array_layers: n },
                        );
                    }
                }
            }
            if !clip.jobs.is_empty() {
                // the field pages the jobs read: per listed instance, from the job's level (fields.wgsl field_d's mip)
                if let Some(fp) = self.fpool.as_mut() {
                    for j in &clip.jobs {
                        let (li, h) = (j[3] as usize, clip.levels[j[3] as usize].h);
                        let b = IVec3::new(j[0], j[1], j[2]).as_vec3();
                        let (lo, hi) = ((b * 8.0 + 0.5) * h, (b * 8.0 + 8.5) * h);
                        for &i in &clip.lists[j[5] as usize..(j[5] + j[6]) as usize] {
                            fp.require(&lib, i as usize, lo, hi, li);
                        }
                    }
                    fp.upload(queue, &lib, &self.data);
                }
                clip.upload_jobs(device, queue);
            }
            let used = clip.pool_dims.iter().product::<u32>() as usize - clip.free.len();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let over = if clip.overflow > 0 { format!(" ({} overflowed)", clip.overflow) } else { String::new() };
            self.last = format!("{n_dirty} bricks dirty, {n_band} composited, {used} in the pool{over}, cpu {ms:.1} ms");
            // every STATS_FRAMES frames: the update's average cost
            if !force {
                let st = &mut clip.stats;
                *st = (st.0 + 1, st.1 + ms, st.2.max(ms), st.3 + n_dirty, st.4 + n_band);
                if st.0 == STATS_FRAMES {
                    let n = st.0 as f64;
                    println!(
                        "SDF clipmap updates: {} frames, cpu {:.2} ms avg ({:.2} max), {:.0} bricks dirty and {:.0} composited a frame, {used} in the pool{over}",
                        st.0,
                        st.1 / n,
                        st.2,
                        st.3 as f64 / n,
                        st.4 as f64 / n
                    );
                    *st = (0, 0.0, 0.0, 0, 0);
                }
            }
        }
        queue.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// Composite this frame's dirty bricks (before the solver).
    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        if let Some(sk) = self.skin.as_mut().filter(|sk| sk.dirty) {
            if let Some(pipe) = sk.pipe.get() {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("skin volume"), timestamp_writes: timer.writes("skin volume") });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &sk.g0, &[]);
                pass.set_bind_group(1, &sk.g1, &[]);
                let [x, y, z] = sk.dims;
                pass.dispatch_workgroups(x.div_ceil(4), y.div_ceil(4), z.div_ceil(4));
                sk.dirty = false;
            }
        }
        let Some(clip) = self.clip.as_mut() else { return };
        let (false, Some(pipe), Some(g1)) = (clip.jobs.is_empty(), clip.pipe.get(), clip.g1.as_ref()) else { return };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sdf update"), timestamp_writes: timer.writes("sdf update") });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &clip.g0, &[]);
        pass.set_bind_group(1, g1, &[]);
        let n = clip.jobs.len() as u32;
        pass.dispatch_workgroups(n.min(MAX_WG), n.div_ceil(MAX_WG), 1);
        drop(pass);
        clip.jobs.clear();
        clip.lists.clear();
    }

    /// group 0 bindings 5, 6 and 12 in clipmap mode: the brick pool, the page table and the dense samples
    pub fn clip_views(&self) -> Option<(wgpu::TextureView, wgpu::TextureView, wgpu::TextureView)> {
        let c = self.clip.as_ref()?;
        Some((c.pool.as_ref()?.1.clone(), c.page_view.clone(), c.dense_view.clone()))
    }

    /// (page table and dense samples, brick pool in use, brick pool allocated) MB
    pub fn clip_mem_mb(&self) -> Option<(f32, f32, f32)> {
        let c = self.clip.as_ref()?;
        let mb = 1.0 / 1048576.0;
        let cap = c.pool_dims.iter().product::<u32>() as usize;
        let fixed = c.levels.len() * (c.levels[0].page.len() * 8 + c.levels[0].dense.len() * 2);
        Some((fixed as f32 * mb, ((cap - c.free.len()) * BRICK_BYTES) as f32 * mb, (cap * BRICK_BYTES) as f32 * mb))
    }
}

/// frames between update-cost reports
const STATS_FRAMES: u32 = 240;
/// workgroups along a dispatch axis (WebGPU's maxComputeWorkgroupsPerDimension)
const MAX_WG: u32 = 65535;
/// pool slots along x and y (sdf_clip.wgsl clip_slot)
const POOL_XY: u32 = 64;
/// a slot's bytes (9³ RG16Float texels)
const BRICK_BYTES: usize = 9 * 9 * 9 * 4;
/// composited distances are clamped to CAP voxels (at least the band plus a brick's half diagonal), so the instances
/// listed for a brick are those within CAP voxels of it; a moved mover dirties the bricks within CAP voxels of its
/// old and new spheres
const CAP: f32 = 10.0;
/// from a dense sample to the farthest of the brick's voxels nearest it (the 9³ voxels split in 2³ blocks around the
/// samples: at most 2½ voxels per axis)
const DENSE_REACH: f32 = 4.3302;

/// A brick to recomposite: its level, world brick, and whether its static instances are (else only its movers).
struct Dirty {
    li: usize,
    b: IVec3,
    stat: bool,
}

/// A rigid mover in the clipmap at this frame's pose: its instance and world sphere.
struct Rigid {
    inst: usize,
    ctr: Vec3,
    rad: f32,
}

/// world brick b's page (toroidal), x fastest
fn page_index(b: IVec3) -> usize {
    let s = b.rem_euclid(IVec3::splat(NB));
    (s.x + NB * (s.y + NB * s.z)) as usize
}

/// The box of brick b's voxel centres (with its neighbours' first layer, as its slot holds them) at voxel h.
fn brick_box(b: IVec3, h: f32) -> (Vec3, Vec3) {
    ((b.as_vec3() * 8.0 + 0.5) * h, (b.as_vec3() * 8.0 + 8.5) * h)
}

/// From p to the box (0 inside it).
fn box_dist(p: Vec3, (lo, hi): (Vec3, Vec3)) -> f32 {
    (p - p.clamp(lo, hi)).length()
}

/// world dense sample j's element of Level::dense (toroidal), x fastest
fn dense_index(j: IVec3) -> usize {
    let s = j.rem_euclid(IVec3::splat(DENSE));
    (s.x + DENSE * (s.y + DENSE * s.z)) as usize
}

impl Clip {
    /// The bricks to recomposite: those a level's window scrolls into (all of them when `force`; the static
    /// instances and the movers), and those within CAP voxels of a moved mover's sphere (centre, radius) in a window
    /// (the movers only).
    fn dirty_bricks(&mut self, cam: Vec3, moved: &[(Vec3, f32)], force: bool) -> Vec<Dirty> {
        let mut out: Vec<Dirty> = vec![];
        for li in 0..self.levels.len() {
            let lv = &mut self.levels[li];
            let marks = &mut self.marks[li * (NB * NB * NB) as usize..(li + 1) * (NB * NB * NB) as usize];
            let mut add = |b: IVec3, stat: bool, out: &mut Vec<Dirty>| {
                let e = page_index(b);
                if marks[e] == u32::MAX {
                    marks[e] = out.len() as u32;
                    out.push(Dirty { li, b, stat });
                } else {
                    out[marks[e] as usize].stat |= stat;
                }
            };
            let start = out.len();
            // re-centre (by whole bricks) when the camera is more than two bricks off the window's centre
            let c = cam / (8.0 * lv.h);
            let centre = |v: f32| (v - NB as f32 / 2.0).round() as i32;
            let o2 = match lv.o {
                _ if lv.pinned.is_some() => lv.pinned.unwrap(),
                Some(mut o) if !force => {
                    for k in 0..3 {
                        if (c[k] - (o[k] as f32 + NB as f32 / 2.0)).abs() > 2.0 {
                            o[k] = centre(c[k]);
                        }
                    }
                    o
                }
                _ => IVec3::new(centre(c.x), centre(c.y), centre(c.z)),
            };
            let old = if force { None } else { lv.o };
            lv.o = Some(o2);
            if old != Some(o2) {
                let n = IVec3::splat(NB);
                for z in 0..NB {
                    for y in 0..NB {
                        for x in 0..NB {
                            let b = o2 + IVec3::new(x, y, z);
                            if old.is_none_or(|o| (b - o).cmplt(IVec3::ZERO).any() || (b - o).cmpge(n).any()) {
                                add(b, true, &mut out);
                            }
                        }
                    }
                }
            }
            // CAP voxels, and one for the voxels a brick shares with its lower neighbours
            let reach = (CAP + 1.0) * lv.h;
            for &(ctr, rad) in moved {
                // brick b holds the points (8b + ½ .. 8b + 8½)·h
                let lo = (((ctr - rad - reach) / lv.h - 0.5) / 8.0).floor().as_ivec3().max(o2);
                let hi = (((ctr + rad + reach) / lv.h - 0.5) / 8.0).floor().as_ivec3().min(o2 + NB - 1);
                for z in lo.z..=hi.z {
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            let b = IVec3::new(x, y, z);
                            if box_dist(ctr, brick_box(b, lv.h)) <= rad + reach {
                                add(b, false, &mut out);
                            }
                        }
                    }
                }
            }
            for d in &out[start..] {
                marks[page_index(d.b)] = u32::MAX;
            }
        }
        out
    }

    /// A dirty brick of level li. Its static instances (when `stat`): their union's distance at its 8 dense samples,
    /// and stored (those within CAP voxels of it listed) when a sample is within DENSE_REACH + BAND voxels of the
    /// surface, else their distance at its centre. Its movers: those whose spheres come within CAP voxels of it.
    fn classify(&self, lib: &FieldLib, rigid: &[Rigid], d: &Dirty) -> (Option<Static>, Vec<i32>) {
        let h = self.levels[d.li].h;
        let cap = CAP * h;
        let bx = brick_box(d.b, h);
        let movers = rigid.iter().filter(|m| box_dist(m.ctr, bx) <= m.rad + cap).map(|m| m.inst as i32).collect();
        let (lo, hi) = (bx.0 - cap, bx.1 + cap);
        if !d.stat {
            return (None, movers);
        }
        // the fields read as the composite reads them, from the level's mip
        let at = |c: Vec3| self.bvh.nearest(c, |k| lib.inst_value_mip(self.statics[k], c, d.li), f32::INFINITY);
        let dc = at((d.b.as_vec3() * 8.0 + 4.5) * h);
        // sample 2b + k sits at voxel 8b + 4k + 1½ (centre (4j + 2)·h)
        let ds: [f32; 8] = std::array::from_fn(|k| {
            let k = IVec3::new(k as i32 & 1, (k as i32 >> 1) & 1, k as i32 >> 2);
            at(((d.b * 8 + k * 4).as_vec3() + 2.0) * h)
        });
        if ds.iter().all(|v| v.abs() >= (DENSE_REACH + BAND) * h) {
            return (Some((Brick::Empty(dc), ds)), movers);
        }
        let mut list = vec![];
        self.bvh.overlap(lo, hi, |k| list.push(self.statics[k] as i32));
        let light = list.iter().any(|&i| self.light[i as usize]);
        (Some((Brick::Band(dc, list, light), ds)), movers)
    }

    /// This frame's jobs and lists to the GPU (buffers grow to fit).
    fn upload_jobs(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let jb = (self.jobs.len() * 32) as u64;
        let lb = (self.lists.len().max(1) * 4) as u64;
        let mut rebind = self.g1.is_none();
        if self.jobs_buf.size() < jb {
            self.jobs_buf = storage_zeroed(device, "clip jobs", jb.next_power_of_two());
            rebind = true;
        }
        if self.list_buf.size() < lb {
            self.list_buf = storage_zeroed(device, "clip lists", lb.next_power_of_two());
            rebind = true;
        }
        if rebind {
            let view = &self.pool.as_ref().unwrap().1;
            self.g1 = Some(bind_group(
                device,
                "clip composite g1",
                &self.l1,
                &[self.comp_u.as_entire_binding(), self.jobs_buf.as_entire_binding(), self.list_buf.as_entire_binding(), wgpu::BindingResource::TextureView(view)],
            ));
        }
        queue.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&self.jobs));
        if !self.lists.is_empty() {
            queue.write_buffer(&self.list_buf, 0, bytemuck::cast_slice(&self.lists));
        }
        let mut cu = CompU::zeroed();
        for (l, lv) in self.levels.iter().enumerate() {
            cu.lv[l] = [lv.h, CAP * lv.h, 0.0, 0.0];
        }
        cu.pool = [self.pool_dims[0], self.pool_dims[1], self.jobs.len() as u32, 0];
        queue.write_buffer(&self.comp_u, 0, bytemuck::bytes_of(&cu));
    }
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
