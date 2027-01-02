//! GPU side of the per-mesh fields: the field brick pool and data (group 0, bindings 15-17), mesh-mover poses, and the
//! sparse camera-centred SDF clipmap that rays march (shaders/sdf_clip.wgsl).
//!
//! Clipmap levels L = 0..NL-1: windows of NB³ bricks of 8³ voxels of h_L = h0·2^L, stored toroidally (world brick b
//! at page b mod NB). A level whose window can hold every static instance stays on them; the finer ones follow the
//! camera, re-centred (by whole bricks) when it is more than two bricks off centre. The coarsest level holds them
//! (sdf.rs, `levels_for`), so beyond its window there is nothing. A brick is
//! stored only when some point of it may lie within the band (two voxels) of a surface: its page names a slot of
//! the brick pool (9³ voxels: the brick and its neighbours' first layer, so a trilinear read stays in the slot, at 8
//! bits each: the distance over its cap and the material id). Every other page holds the union's distance at the
//! brick's centre, a bound for the whole brick (1-Lipschitz). The pool is a cache of fixed memory: slots go to the coarsest
//! level's bricks first, then to those nearest the eye (`rank`), and a brick without one reads CLIP_UNFILLED, where
//! lookups take the next coarser level.
//! Each level also has a dense grid of the static distance at every fourth voxel (DENSE³ samples over the window,
//! two per brick axis, with no indirection): rays read it with the brick's page, and step on its trilinear read,
//! a bound once its interpolation error is taken off, where that beats the brick's own bound or, for a stored
//! brick, its distances' cap (CAP).
//! Each frame the windows follow the camera here, and the GPU fills the bricks they take in (clip_fill.rs). The rigid movers
//! have bricks of their own, with page words and a pool beside the static ones (clip_movers.rs). The cost follows what
//! changed; memory follows the level count, NB and the pool's cap.

use bevy::math::{IVec3, Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

use crate::clip_fill::{tree, ClipFill, Entered, Targets};
use crate::clip_movers::{bones, MoverBricks, Rigid, MV_LAYERS, MV_SLOTS, MV_XY};
use crate::skin::{Body, PosedBone};
use crate::field_pool::FieldPool;
use crate::fields::{inv_rigid, world_box, FieldLib, MeshSrc};
use crate::sharp::Faces;
use crate::schedule::MovedPose;
use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Pose, SceneTime};

/// voxels per level window axis, and bricks
pub const CLIP_N: i32 = 512;
pub const NB: i32 = CLIP_N / 8;
/// most levels
pub const MAXL: usize = 8;
/// a movers' page word where none comes within the cap of the brick (sdf_clip.wgsl CLIP_EMPTY)
pub const EMPTY: u32 = u32::MAX;
/// set in a page word without a slot (bit 30, in a static one with a slot: it may hold a direct light's id)
pub const NO_SLOT: u32 = 1 << 31;
/// dense samples per level window axis: one every 4 voxels
pub const DENSE: i32 = CLIP_N / 4;

pub const MAXMV: usize = 32;

/// Mirrors `SdfU` in shaders/fields.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SdfUniform {
    clip_lv: [[f32; 4]; MAXL],
    clip: [f32; 4],
    /// 1 / texels per axis of the brick pool, 1 / layers of the movers' (sdf_clip.wgsl clip_mv)
    clip_pool: [f32; 4],
    /// dense samples: 1 / texels per axis, samples per window axis
    clip_dense: [f32; 4],
    f_off: [i32; 4],
    f_pool: [f32; 4],
    /// mesh movers (at most 8), with the skinned meshes' bodies after them, -, 1 if one is a direct light
    mv_n: [u32; 4],
    mv: [[f32; 4]; 5 * MAXMV],
    glow: [[f32; 4]; crate::skin::MAX_BODIES * crate::skin::MAX_BONES],
}

/// Mirrors `CompU` in shaders/clip_composite.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompU {
    lv: [[f32; 4]; MAXL],
    /// -, the first bone's job
    pool: [u32; 4],
}

pub struct ClipCfg {
    pub h0: f32,
    pub levels: usize,
    /// mesh movers composited into the clipmap (default) or only evaluated directly
    pub movers_in_clip: bool,
    /// the slots hold their corners' records (sharp.rs)
    pub sharp: bool,
    pub cam0: Vec3,
    /// the static instances' world box
    pub world: (Vec3, Vec3),
    /// the brick cache's memory cap, MB (None: render.rs puts the GPU's `default_cap_mb` or `web_cap_mb` here)
    pub cap_mb: Option<f32>,
    /// the most slots the scene can need (`need`, FieldsInit::prepare)
    pub need: u32,
    /// the web: the cache's texture, created ahead (render.rs PoolWait), and the cap it is for
    pub pool: Option<(wgpu::Texture, f32)>,
}

/// The window of a level of voxel h holding the box `world` (with two bricks to spare on each side), if it can:
/// its origin (world bricks).
fn holding_window(h: f32, world: (Vec3, Vec3)) -> Option<IVec3> {
    let b = 8.0 * h;
    let (lo, hi) = ((world.0 / b).floor().as_ivec3() - 2, (world.1 / b).floor().as_ivec3() + 2);
    // bricks lo ..= hi, centred in [o, o + NB)
    ((hi - lo).max_element() < NB).then(|| (lo + hi + 1 - NB).div_euclid(IVec3::splat(2)))
}

/// The origin, along an axis, of the window centred (to a brick) on brick coordinate c.
fn centred(c: f32) -> i32 {
    (c - NB as f32 / 2.0).round() as i32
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
    /// the pixels' shadow marches beside it read its own field (sdf_clip.wgsl `mover_fine`): it holds a thin shell, in voxels at most
    /// half the clipmap's (`set_fine`)
    pub fine: bool,
    /// it holds emitters (scenes/emitters.rs)
    pub glows: bool,
    pub pose: fn(&SceneTime) -> Pose,
    on: bool,
    key: Option<(Vec3, [f32; 9], bool)>,
    inv: [[f32; 4]; 3],
    bmin: Vec3,
    bmax: Vec3,
    /// its bounds where the clipmap holds it
    at: Option<MovedPose>,
}

impl MeshMover {
    pub fn new(field: usize, inst: usize, mat: f32, light: bool, glows: bool, pose: fn(&SceneTime) -> Pose) -> Self {
        Self { field, inst, mat, light, fine: false, glows, pose, on: false, key: None, inv: [[0.0; 4]; 3], bmin: Vec3::ZERO, bmax: Vec3::ZERO, at: None }
    }
    /// Decides `fine`, for a clipmap of finest voxel h0 that holds the movers.
    pub fn set_fine(&mut self, lib: &FieldLib, h0: f32) {
        self.fine = !self.light && 2.0 * lib.fields[self.field].h <= h0 && lib.has_shell(self.field);
    }
}

/// Built by sdf.rs, consumed by `FieldGpu::new`.
pub struct FieldsInit {
    pub lib: Arc<FieldLib>,
    pub clip: Option<ClipCfg>,
    pub movers: Vec<MeshMover>,
    /// the skinned meshes' bodies
    pub bodies: Vec<Body>,
    /// per field of the library, its triangles (None: it has none), taken by `prepare` for
    pub meshes: Vec<Option<MeshSrc>>,
    /// what the composite makes the slots' corners from
    pub faces: Faces,
    /// per instance of the library, whether one of its materials may be a direct light (`prepare`)
    pub light: Vec<bool>,
}

impl FieldsInit {
    /// The brick cache for a cap of mb MB (`try_pool`).
    #[cfg(target_arch = "wasm32")]
    pub fn try_pool(&self, device: &wgpu::Device, mb: f32) -> (wgpu::Texture, impl Future<Output = bool> + use<>) {
        try_pool(device, pool_slots(mb, self.clip.as_ref().map_or(0, |c| c.need), device.limits().max_texture_dimension_3d))
    }

    /// What the GPU needs to fill the clipmap's bricks: the most slots they can take, the triangles of the slots' corners, and
    /// which instances may be direct lights. `lights`: which static material ids are (solver.rs static_lights; ids past it count as lights, and
    /// an id 0 that is one flags every brick).
    pub async fn prepare(&mut self, lights: &[bool], pause: &impl AsyncFn()) {
        for m in std::mem::take(&mut self.meshes) {
            self.faces.add(m.as_ref());
            pause().await;
        }
        let lib = &self.lib;
        if let Some(c) = &mut self.clip {
            c.need = need(c, lib, pause).await;
        }
        self.light = lib.instances.iter().map(|i| lights.first() != Some(&false) || lib.mats(i.field).iter().any(|&m| lights.get(m as usize) != Some(&false))).collect();
    }
}

struct Level {
    h: f32,
    /// window origin (world bricks)
    o: IVec3,
    /// a window that holds every static instance stays
    pinned: bool,
    /// per page (toroidal: world brick b at b mod NB, x fastest), the movers (clip_movers.rs): their slot in the movers'
    /// pool, EMPTY or CLIP_UNFILLED
    mpage: Vec<u32>,
    /// the page layers (z mod NB) written since the last upload, one bit each
    dirty_z: u64,
}

impl Level {
    /// Level li with its window round the start camera.
    fn new(cfg: &ClipCfg, li: usize) -> Self {
        let h = cfg.h0 * 2f32.powi(li as i32);
        let pinned = holding_window(h, cfg.world);
        Self {
            h,
            o: pinned.unwrap_or_else(|| (cfg.cam0 / (8.0 * h)).to_array().map(centred).into()),
            pinned: pinned.is_some(),
            mpage: vec![EMPTY; (NB * NB * NB) as usize],
            dirty_z: u64::MAX,
        }
    }

    /// Moves the window after the camera, by whole bricks, where that is more than two bricks off its centre; the
    /// bricks that entered it, in boxes that don't overlap.
    fn follow(&mut self, li: usize, cam: Vec3) -> Vec<Entered> {
        let (c, old) = (cam / (8.0 * self.h), self.o);
        for k in 0..if self.pinned { 0 } else { 3 } {
            if (c[k] - (self.o[k] as f32 + NB as f32 / 2.0)).abs() > 2.0 {
                self.o[k] = centred(c[k]);
            }
        }
        crate::rings::entered(self.o, old, IVec3::splat(NB)).into_iter().map(|(lo, n)| Entered { li, lo, n }).collect()
    }

    /// The movers' page word of page e, to be uploaded with the frame.
    fn set_word(&mut self, e: u32, w: u32) {
        if self.mpage[e as usize] != w {
            self.mpage[e as usize] = w;
            self.dirty_z |= 1u64 << (e / (NB * NB) as u32);
        }
    }
}

/// A brick's place in the cache's order (lower first to fill, higher first to evict), of nl levels: the coarsest level's
/// first, which every place falls back on; then by the distance from the eye in voxels of the brick's level. So a cache
/// too small for all of them ends every level's detail at the same number of its voxels from the eye, where a voxel has
/// about the same size on the screen, whichever way the view looks: what casts a shadow or bounces light into it is as
/// often outside. The brick a level up that holds a brick comes before it (half as many voxels away or fewer), so
/// detail is only ever given up from the finest level down.
pub fn rank(eye: Vec3, nl: usize, li: usize, h: f32, b: IVec3) -> u64 {
    // (half a voxel wider than the brick, so that a coarser brick's sphere holds those of the bricks inside it)
    let (c, r) = (brick_centre(b, h), 4.5 * 3f32.sqrt() * h);
    let far = ((c - eye).length() - r).max(0.0) / h;
    let up = nl - 1 - li;
    ((up > 0) as u64) << 40 | (far.to_bits() as u64) << 8 | up as u64
}

struct Clip {
    levels: Vec<Level>,
    /// what fills the static bricks on the GPU
    fill: ClipFill,
    page_tex: wgpu::Texture,
    page_view: wgpu::TextureView,
    /// the levels' dense samples: R16Float, DENSE² × (DENSE + 1) per level, sample j (world) at j mod DENSE, with the first
    /// layer again after the last: trilinear reads filter in hardware, across the store's edge in x and y by the
    /// sampler's repeat
    dense_tex: wgpu::Texture,
    dense_view: wgpu::TextureView,
    /// brick pool (`pool_format`, POOL_XY² slots a layer of POOL_Z texels), and its slots
    pool: (wgpu::Texture, wgpu::TextureView),
    slots: u32,
    /// slots in use at most: the cap; and the start's
    cap: u32,
    cap0: u32,
    g0: wgpu::BindGroup,
    l1: wgpu::BindGroupLayout,
    comp_u: wgpu::Buffer,
    jobs_buf: wgpu::Buffer,
    list_buf: wgpu::Buffer,
    g1: Option<wgpu::BindGroup>,
    /// the rigid movers' bricks (none: they are only evaluated directly), their pool (RGBA8Unorm, MV_XY² slots a layer
    /// of 9 texels) and what composites them
    movers: Option<MoverBricks>,
    mv_view: wgpu::TextureView,
    mv_pipe: Pipe<wgpu::ComputePipeline>,
    /// the slots' corners (sharp.rs): REC_TEXELS texels a slot, REC_ROW slots a row, the pool's, then the movers' pool's; and
    /// the triangles the composite makes them from (None: without the setting `sharp`)
    rec_view: wgpu::TextureView,
    faces: Option<wgpu::Buffer>,
    /// the skinned meshes' bones at this frame's pose (PosedBone::rows)
    bones: Vec<[[f32; 4]; 4]>,
}

pub struct FieldGpu {
    pub u: wgpu::Buffer,
    pub pool_view: wgpu::TextureView,
    pub data: wgpu::Buffer,
    uni: SdfUniform,
    lib: Option<Arc<FieldLib>>,
    inst_data: Vec<[f32; 4]>,
    /// the fields' pages on the GPU (field_pool.rs)
    fpool: Option<FieldPool>,
    movers: Vec<MeshMover>,
    /// the skinned meshes' bodies (skin.rs), their bones at this frame's pose and their bounds there
    bodies: Vec<(Body, Vec<PosedBone>, Option<MovedPose>)>,
    clip: Option<Clip>,
    /// the last update's ms per step (PHASES)
    pub parts: [f64; PHASES.len()],
    /// the movers that moved this frame (prepare): per mover its bounds at the last frame's pose and at this frame's
    /// (where it turned on or off, at the pose it has)
    pub moved: Vec<MovedPose>,
    /// a skinned mesh's body moved this frame: the shadow factors follow it at once, the probes in their turns
    pub body_moved: bool,
}

/// A mover's bounds at a pose (rigid: rotation `rot`, then translation `pos`): its bounding sphere and its box.
fn moved_pose(f: &crate::fields::Field, rot: Mat3, pos: Vec3, glows: bool) -> MovedPose {
    MovedPose {
        c: (rot * f.ctr + pos).to_array(),
        r: f.rad,
        bc: (rot * (0.5 * (f.lo + f.hi)) + pos).to_array(),
        ax: [rot.x_axis.to_array(), rot.y_axis.to_array(), rot.z_axis.to_array()],
        h: (0.5 * (f.hi - f.lo)).to_array(),
        glows: glows as u32 as f32,
    }
}

/// A body's bounds: the box of its bones, and the sphere about it.
fn body_pose(b: &[PosedBone]) -> MovedPose {
    let (lo, hi) = b.iter().map(|b| b.bounds()).fold((Vec3::MAX, Vec3::MIN), |(l, h), b| (l.min(b.0), h.max(b.1)));
    let (c, h) = ((0.5 * (lo + hi)).to_array(), 0.5 * (hi - lo));
    MovedPose { c, r: h.length(), bc: c, ax: Mat3::IDENTITY.to_cols_array_2d(), h: h.to_array(), glows: 0.0 }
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
                &tex3d_desc("field bricks", [1, 1, 1], wgpu::TextureFormat::Rg8Unorm, wgpu::TextureUsages::empty()),
                Default::default(),
                &[0, 0],
            );
            return Self {
                u: uniform_init(device, "sdf u", &uni),
                pool_view: pool.create_view(&Default::default()),
                data: storage_init(device, "field data", &[[0f32; 4]]),
                uni,
                lib: None,
                inst_data: vec![],
                fpool: None,
                movers: vec![],
                bodies: vec![],
                clip: None,
                parts: Default::default(),
                moved: vec![],
                body_moved: false,
            };
        };
        let lib = init.lib;
        let size = FieldPool::size(&lib);
        let g = lib.gpu_data(size.1);
        let data = storage_init(device, "field data", &g.data);
        uni.f_off = g.off;
        let fpool = FieldPool::new(device, &lib, size, g.dir, g.blocks, &mut uni.f_off, &mut uni.f_pool);
        assert!(init.movers.len() <= 8, "more than 8 mesh movers (fields.wgsl sdf_mesh_movers)");
        uni.mv_n = [init.movers.len() as u32, 0, 0, init.movers.iter().any(|m| m.light) as u32];
        let u = uniform_init(device, "sdf u", &uni);
        let pool_view = fpool.view.clone();
        let n_inst = lib.instances.len();
        let inst_data = g.data[..4 * n_inst].to_vec();
        let mut s = Self {
            u,
            pool_view,
            data,
            uni,
            lib: None,
            inst_data,
            fpool: Some(fpool),
            movers: init.movers,
            // (they are in the clipmap or nowhere)
            bodies: init.bodies.into_iter().filter(|_| init.clip.as_ref().is_some_and(|c| c.movers_in_clip)).map(|b| (b, vec![], None)).collect(),
            clip: None,
            parts: Default::default(),
            moved: vec![],
            body_moved: false,
        };
        // the pages that stay resident (the movers' fields, every field's coarsest level; all when they fit)
        s.fpool.as_mut().unwrap().upload(queue, &lib, &s.data);
        if let Some(cfg) = init.clip {
            let nl = cfg.levels.min(MAXL);
            // the static pages of levels 0..nl, which the GPU writes, then the movers'
            let page_tex = device.create_texture(&tex3d_desc("clip pages", [NB as u32, NB as u32, (2 * NB as usize * nl) as u32], wgpu::TextureFormat::R32Uint, wgpu::TextureUsages::STORAGE_BINDING));
            let dense_tex = device.create_texture(&tex3d_desc("clip dense", [DENSE as u32, DENSE as u32, ((DENSE as usize + 1) * nl) as u32], wgpu::TextureFormat::R16Float, wgpu::TextureUsages::empty()));
            let l0 = layout(
                device,
                "clip composite g0",
                &[sampler_entry(7), uniform_entry(15), tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }), storage_entry(17, true)],
            );
            // (with their corners' records the slots need the fields' triangles and the records' texture)
            let rec_out = wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: REC_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 },
                count: None,
            };
            let mut e1 = vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: MV_FORMAT, view_dimension: wgpu::TextureViewDimension::D3 },
                    count: None,
                },
            ];
            if cfg.sharp {
                e1.extend([storage_entry(5, true), rec_out]);
            }
            let l1 = layout(device, "clip composite g1", &e1);
            let sharp = cfg.sharp;
            let code = move || format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl"), src(if sharp { "clip_sharp.wgsl" } else { "clip_plain.wgsl" }));
            let mv_pipe = compute_pipeline_entry(device, "clip movers", code, "movers", &[&l0, &l1]);
            let movers = (cfg.movers_in_clip && !(s.movers.is_empty() && s.bodies.is_empty())).then(|| MoverBricks::new(nl));
            let mv_dims = if movers.is_some() { [9 * MV_XY, 9 * MV_XY, 9 * MV_LAYERS] } else { [1; 3] };
            let mv_view = device.create_texture(&tex3d_desc("clip mover bricks", mv_dims, MV_FORMAT, wgpu::TextureUsages::STORAGE_BINDING)).create_view(&Default::default());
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
            let levels: Vec<Level> = (0..nl).map(|li| Level::new(&cfg, li)).collect();
            s.uni.clip = [nl as f32, NB as f32, 0.0, CAP];
            s.uni.clip_dense = [1.0 / DENSE as f32, 1.0 / DENSE as f32, 1.0 / ((DENSE as usize + 1) * nl) as f32, DENSE as f32];
            let (pool_tex, cap_mb) = cfg.pool.unwrap_or_else(|| new_pool(device, cfg.cap_mb.unwrap_or(CLIP_MB), cfg.need));
            let slots = pool_tex.depth_or_array_layers() / POOL_Z * POOL_XY * POOL_XY;
            s.uni.clip_pool = pool_scale(slots);
            s.uni.clip[2] = slots as f32;
            let rows = (slots + if movers.is_some() { MV_SLOTS as u32 } else { 0 }).div_ceil(REC_ROW);
            let recs = device.create_texture(&match sharp {
                true => rec_desc(REC_ROW, rows, wgpu::TextureUsages::STORAGE_BINDING),
                false => rec_desc(1, 1, wgpu::TextureUsages::empty()),
            });
            let faces = sharp.then(|| storage_init(device, "clip faces", &init.faces.data()));
            if let Some(f) = &faces {
                println!("SDF clipmap corners: records {:.1} MB, triangles {:.1} MB", (REC_ROW * REC_TEXELS * 16 * rows) as f32 / 1048576.0, f.size() as f32 / 1048576.0);
            }
            let cap = cap_slots(cap_mb).min(slots);
            let (page_view, rec_view) = (page_tex.create_view(&Default::default()), recs.create_view(&Default::default()));
            let pool = (pool_tex.clone(), pool_tex.create_view(&Default::default()));
            let to = Targets { samp, fields_u: &s.u, field_pool: &s.pool_view, field_data: &s.data, pages: &page_view, pool: &pool.1, corners: faces.as_ref().map(|f| (f, &rec_view)) };
            let fill = ClipFill::new(device, nl, slots, tree(&lib, &init.light), to);
            s.clip = Some(Clip {
                levels,
                fill,
                page_view,
                page_tex,
                dense_view: dense_tex.create_view(&Default::default()),
                dense_tex,
                pool,
                slots,
                cap,
                cap0: cap,
                g0,
                l1,
                comp_u: uniform_init(device, "clip movers u", &CompU::zeroed()),
                jobs_buf: storage_zeroed(device, "clip jobs", 32),
                list_buf: storage_zeroed(device, "clip lists", 16),
                g1: None,
                movers,
                mv_view,
                rec_view,
                faces,
                mv_pipe,
                bones: vec![],
            });
            s.lib = Some(lib);
            let c = s.clip.as_ref().unwrap();
            let mb = |b: u64| b as f32 / 1048576.0;
            println!(
                "SDF clipmap memory: page table {:.1} MB, dense samples {:.1} MB, brick pool {:.1} MB, {} of its {} slots used at most; {}; CPU {:.1} MB of pages decoded",
                mb((nl * 2 * 4 * (NB * NB * NB) as usize) as u64),
                mb((nl * 2 * (DENSE * DENSE * (DENSE + 1)) as usize) as u64),
                mb(c.slots as u64 * BRICK_BYTES as u64),
                c.cap,
                c.slots,
                s.fpool.as_ref().unwrap().report(),
                mb(s.lib.as_ref().unwrap().cache_bytes() as u64)
            );
        } else {
            s.lib = Some(lib);
        }
        s
    }

    /// Whether the field still waits for bricks that entered with a jump (the coarser levels answer there).
    pub fn filling(&self) -> bool {
        self.clip.as_ref().is_some_and(|c| c.fill.filling())
    }

    /// Whether the field is whole around the start camera (probes are placed by it).
    pub fn settled(&self) -> bool {
        self.clip.as_ref().is_none_or(|c| c.fill.settled())
    }

    /// Per frame, before the solver: mesh-mover poses and the movers' bricks, and the clipmap's windows, which follow the eye
    /// `cam`; the GPU fills what entered them in `encode`.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, t: &SceneTime, cam: Vec3) {
        let Some(lib) = self.lib.clone() else { return };
        // mesh movers -> instances (+ the direct-evaluation uniform block); which of them moved
        let mut moved = vec![false; self.movers.len()];
        self.moved.clear();
        // MOVED_NOW=0: report no motion (A/B): the probes and shadow factors it updates at once then
        // catch up through their change detection and history as they would for a still object
        let track = std::env::var("MOVED_NOW").map_or(true, |v| v != "0");
        for (k, mv) in self.movers.iter_mut().enumerate() {
            let p = (mv.pose)(t);
            let key = (p.pos, rot_key(p.rot), p.on);
            let f = &lib.fields[mv.field];
            let (c, r) = (f.ctr, f.rad);
            if mv.key != Some(key) {
                match mv.key {
                    _ if !track => {}
                    Some((pos0, rot0, on0)) if on0 || p.on => {
                        let rot0 = Mat3::from_cols_array(&rot0);
                        if on0 {
                            self.moved.push(moved_pose(f, rot0, pos0, mv.glows));
                        }
                        if p.on {
                            self.moved.push(moved_pose(f, p.rot, p.pos, mv.glows));
                        }
                    }
                    _ if p.on => self.moved.push(moved_pose(f, p.rot, p.pos, mv.glows)),
                    _ => {}
                }
                mv.at = Some(moved_pose(f, p.rot, p.pos, mv.glows));
                mv.inv = inv_rigid(p.rot, p.pos);
                (mv.bmin, mv.bmax) = world_box(p.rot, p.pos, f.lo, f.hi);
                mv.on = p.on;
                mv.key = Some(key);
                moved[k] = true;
                let d = [mv.inv[0], mv.inv[1], mv.inv[2], [mv.field as f32, 1.0, 0.0, 0.0]];
                self.inst_data[4 * mv.inst..4 * mv.inst + 4].copy_from_slice(&d);
            }
            let wc = p.rot * c + p.pos;
            self.uni.mv[5 * k] = mv.inv[0];
            self.uni.mv[5 * k + 1] = mv.inv[1];
            self.uni.mv[5 * k + 2] = mv.inv[2];
            self.uni.mv[5 * k + 3] = [wc.x, wc.y, wc.z, if mv.on { r } else { -1.0 }];
            self.uni.mv[5 * k + 4] = [mv.field as f32, mv.mat, mv.light as u32 as f32, mv.fine as u32 as f32];
        }
        // the skinned meshes' bodies, after the movers
        let n_mv = self.movers.len();
        self.uni.mv_n[1] = (n_mv + self.bodies.len()) as u32;
        self.body_moved = false;
        // (the bodies' own materials follow one another: skin.rs materials)
        self.uni.mv_n[2] = self.bodies.iter().find(|b| b.0.own_mats).map_or(0, |b| b.0.mat);
        let mut glows = 0;
        let m = if self.bodies.is_empty() { vec![] } else { crate::scenes::gltf_scene::skin_matrices(t) };
        for (k, (body, was, at)) in self.bodies.iter_mut().enumerate() {
            let now: Vec<PosedBone> = body.bones.iter().map(|b| b.at(&m)).collect();
            let step = now.iter().zip(&*was).map(|(b, w)| b.moved(w)).fold(0.0, f32::max);
            if body.own_mats {
                for (b, x) in now.iter().zip(&body.bones) {
                    self.uni.glow[glows] = (b.rot * x.glow.truncate()).extend(x.glow.w).to_array();
                    glows += 1;
                }
            }
            if now != *was {
                let to = body_pose(&now);
                self.body_moved = track;
                (*was, *at) = (now, Some(to));
                moved.push(true);
            } else {
                moved.push(false);
            }
            let b = at.unwrap();
            self.uni.mv[5 * (n_mv + k)] = [body.drawn[0] as f32, body.drawn[1] as f32, 0.0, 0.0];
            self.uni.mv[5 * (n_mv + k) + 3] = [b.c[0], b.c[1], b.c[2], b.r];
            self.uni.mv[5 * (n_mv + k) + 4] = [if body.own_mats { body.bones.len() as f32 - 1.0 } else { 0.0 }, body.mat as f32, 0.0, if track { step } else { 0.0 }];
        }
        if moved[..n_mv].contains(&true) {
            queue.write_buffer(&self.data, 0, bytemuck::cast_slice(&self.inst_data));
        }
        if let Some(clip) = self.clip.as_mut() {
            let nl = clip.levels.len();
            let mut ph = [0.0f64; PHASES.len()];
            let mut lap = bevy::platform::time::Instant::now();
            let mut mark = |ph: &mut [f64; PHASES.len()], k: usize| {
                let t = bevy::platform::time::Instant::now();
                ph[k] += (t - lap).as_secs_f64() * 1e3;
                lap = t;
            };
            let new = if clip.fill.ready() { clip.levels.iter_mut().enumerate().flat_map(|(li, l)| l.follow(li, cam)).collect() } else { vec![] };
            let lv: Vec<(f32, IVec3)> = clip.levels.iter().map(|l| (l.h, l.o)).collect();
            clip.fill.follow(queue, &lv, new, cam, clip.cap);
            mark(&mut ph, 0);
            // the field pages that the bricks which entered may read: all are there where they fit
            if let Some(fp) = self.fpool.as_mut() {
                for b in clip.fill.entered() {
                    let (h, o) = lv[b.li];
                    let reach = Vec3::splat(CAP * h);
                    let (lo, hi) = (brick_box(o + b.lo, h).0 - reach, brick_box(o + b.lo + b.n - 1, h).1 + reach);
                    for (i, inst) in lib.instances.iter().enumerate().filter(|i| i.1.box_min.cmple(hi).all() && i.1.box_max.cmpge(lo).all()) {
                        fp.require(&lib, i, lo.max(inst.box_min), hi.min(inst.box_max), b.li);
                    }
                }
                fp.upload(queue, &lib, &self.data);
            }
            mark(&mut ph, 1);
            if let Some(mb) = clip.movers.as_mut() {
                // (not the lamps: sdf_clip.wgsl clip_mv)
                let mut rigid: Vec<Option<Rigid>> = self.movers.iter().zip(&moved).map(|(m, &moved)| m.at.filter(|_| m.on && !m.light).map(|at| Rigid { inst: m.inst as i32, n: 1, at, moved })).collect();
                clip.bones.clear();
                for ((body, now, at), &moved) in self.bodies.iter().zip(&moved[n_mv..]) {
                    let (inst, n) = bones(clip.bones.len(), now.len());
                    clip.bones.extend(now.iter().enumerate().map(|(i, b)| b.rows(body.bone_mat(i))));
                    rigid.push(at.map(|at| Rigid { inst, n, at, moved }));
                }
                mb.update(&lv, &rigid, cam, |li, e, w| clip.levels[li].set_word(e as u32, w));
            }
            mark(&mut ph, 2);
            for (li, lv) in clip.levels.iter_mut().enumerate() {
                let o = lv.o;
                self.uni.clip_lv[li] = [lv.h, 8.0 * o.x as f32, 8.0 * o.y as f32, 8.0 * o.z as f32];
                // the runs of the movers' written layers
                let mut bits = std::mem::take(&mut lv.dirty_z);
                while bits != 0 {
                    let z0 = bits.trailing_zeros();
                    let n = (bits >> z0).trailing_ones();
                    bits &= !(((1u128 << (z0 + n)) - 1) as u64);
                    let layer = (NB * NB) as usize;
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &clip.page_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: 0, y: 0, z: ((nl + li) as i32 * NB) as u32 + z0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(&lv.mpage[z0 as usize * layer..(z0 + n) as usize * layer]),
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * NB as u32), rows_per_image: Some(NB as u32) },
                        wgpu::Extent3d { width: NB as u32, height: NB as u32, depth_or_array_layers: n },
                    );
                }
            }
            if clip.movers.as_ref().is_some_and(|m| !m.jobs.is_empty()) {
                clip.upload_jobs(device, queue);
            }
            mark(&mut ph, 3);
            self.parts = ph;
        }
        queue.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// This frame's static bricks and the movers' (before the solver).
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let Some(clip) = self.clip.as_mut() else { return };
        clip.fill.encode(device, queue, enc, timer, &clip.dense_tex);
        let Some(g1) = clip.g1.as_ref() else { return };
        if let (Some(mb), Some(pipe)) = (clip.movers.as_mut().filter(|m| !m.jobs.is_empty()), clip.mv_pipe.get()) {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("clip movers"), timestamp_writes: timer.writes("clip movers") });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &clip.g0, &[]);
            pass.set_bind_group(1, g1, &[]);
            pass.dispatch_workgroups(mb.jobs.len() as u32, 1, 1);
            mb.jobs.clear();
        }
    }

    /// group 0 bindings 5, 6 and 12 to 14 in clipmap mode: the brick pool, the page table, the dense samples, the
    /// movers' brick pool and the slots' corners
    pub fn clip_views(&self) -> Option<[wgpu::TextureView; 5]> {
        let c = self.clip.as_ref()?;
        Some([c.pool.1.clone(), c.page_view.clone(), c.dense_view.clone(), c.mv_view.clone(), c.rec_view.clone()])
    }

    /// The brick cache's memory cap, MB (None: the start's): at most the pool allocated then (ClipCfg::cap_mb, or all
    /// the scene can need). Lowering it evicts bricks (`rank`'s order); raising it lets more fill.
    pub fn set_cap_mb(&mut self, mb: Option<f32>) {
        let Some(c) = self.clip.as_mut() else { return };
        c.cap = mb.map_or(c.cap0, |mb| cap_slots(mb).min(c.slots));
    }
}

/// the update's steps, timed apart: the windows, the fields' pages, the movers' bricks (clip_movers.rs), their upload
pub const PHASES: [&str; 4] = ["scroll", "pages", "movers", "upload"];
/// pool slots along x and y (sdf_clip.wgsl clip_slot)
const POOL_XY: u32 = 64;
/// a slot's texels along z: two of its nine layers each, the middle one twice (sdf_clip.wgsl clip_vol)
const POOL_Z: u32 = 5;
/// the pool's format: one a shader may write and a sampler filter
pub const fn pool_format() -> wgpu::TextureFormat {
    wgpu::TextureFormat::Rgba8Unorm
}
/// a slot's bytes (its corners' record, with the setting `sharp`, comes on top)
const BRICK_BYTES: usize = 9 * 9 * POOL_Z as usize * 4;
/// the brick cache's memory cap, MB, where the GPU's memory is unknown (`--clip-mb`, setting clipMB)
pub const CLIP_MB: f32 = 128.0;
/// The cap to try where the GPU has no room for one of mb MB (None: nothing less is worth trying).
pub fn fallback_mb(mb: f32) -> Option<f32> {
    [CLIP_MB, CLIP_MB / 2.0].into_iter().find(|&l| l < mb)
}
/// The cap by default on the web, which doesn't tell the GPU's memory: 256 MB, or CLIP_MB at least where the largest
/// buffer the GPU offers is smaller. (The page asks for CLIP_MB on touch devices and with the Low preset.)
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn web_cap_mb(l: &wgpu::Limits) -> f32 {
    let most = l.max_buffer_size.min(l.max_storage_buffer_binding_size as u64);
    (most as f64 / 1048576.0).clamp(CLIP_MB as f64, 256.0) as f32
}
/// The most the cap is by default, MB.
const MOST_MB: f32 = 512.0;
/// The cap by default on a GPU with `memory` bytes: 1/32 of it, from CLIP_MB to MOST_MB.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub fn default_cap_mb(memory: Option<u64>) -> f32 {
    memory.map_or(CLIP_MB, |b| (b as f64 / 32.0 / 1048576.0).clamp(CLIP_MB as f64, MOST_MB as f64) as f32)
}
/// The slots a cap of mb MB holds.
fn cap_slots(mb: f32) -> u32 {
    (mb.max(0.0) as f64 * 1048576.0 / BRICK_BYTES as f64) as u32
}
/// The most slots a scene can need: per level, every brick of its window; of a window that holds the scene and so never
/// moves, those that a surface comes near enough to (clip_fill.wgsl enter), by the bricks that the instances' fields store.
async fn need(c: &ClipCfg, lib: &FieldLib, pause: &impl AsyncFn()) -> u32 {
    // from a brick's outer samples (2 and 6 voxels in), the distance to a surface at which it is stored: DENSE_REACH + BAND
    const REACH: f32 = 4.3302 + 2.0;
    let window = (NB * NB * NB) as u32;
    let levels: Vec<_> = (0..c.levels.min(MAXL)).map(|li| (li, c.h0 * 2f32.powi(li as i32))).map(|(li, h)| (li, h, holding_window(h, c.world))).collect();
    let open = levels.iter().filter(|l| l.2.is_none()).count() as u32 * window;
    if open >= cap_slots(MOST_MB) {
        return open;
    }
    let mut n = open;
    for (li, h, o) in levels.into_iter().filter_map(|(li, h, o)| Some((li, h, o?))) {
        let mut near = vec![0u64; window as usize / 64];
        for i in lib.instances.iter().filter(|i| !i.dynamic) {
            for (lo, hi) in lib.stored(i.field, li) {
                let (lo, hi) = crate::fields::world_box(i.r, i.t, lo, hi);
                let first = ((lo / h - 6.0 - REACH) / 8.0).ceil().as_ivec3() - o;
                let last = ((hi / h - 2.0 + REACH) / 8.0).floor().as_ivec3() - o;
                let (first, last) = (first.max(IVec3::ZERO), last.min(IVec3::splat(NB - 1)));
                for z in first.z..=last.z {
                    for y in first.y..=last.y {
                        for x in first.x..=last.x {
                            let b = (x + NB * (y + NB * z)) as usize;
                            near[b / 64] |= 1 << (b % 64);
                        }
                    }
                }
            }
            pause().await;
        }
        n += near.iter().map(|w| w.count_ones()).sum::<u32>();
    }
    n
}
/// The pool's slots for a cap of mb MB and a scene that can need `need`: whole layers of POOL_XY², at most the 3D texture's
/// depth `lim`.
fn pool_slots(mb: f32, need: u32, lim: u32) -> u32 {
    cap_slots(mb).min(need).div_ceil(POOL_XY * POOL_XY).clamp(1, lim / POOL_Z) * POOL_XY * POOL_XY
}
/// The texels of a pool of `slots`.
fn pool_dims(slots: u32) -> [u32; 3] {
    [9 * POOL_XY, 9 * POOL_XY, POOL_Z * slots / (POOL_XY * POOL_XY)]
}
/// Its uniform, SdfU::clip_pool: one over each of them, and over the movers' pool's layers.
fn pool_scale(slots: u32) -> [f32; 4] {
    let [x, y, z] = pool_dims(slots).map(|v| 1.0 / v as f32);
    [x, y, z, 1.0 / MV_LAYERS as f32]
}
fn pool_texture(device: &wgpu::Device, slots: u32) -> wgpu::Texture {
    device.create_texture(&tex3d_desc("clip brick pool", pool_dims(slots), pool_format(), wgpu::TextureUsages::STORAGE_BINDING))
}
/// A pool of `slots`, and whether the GPU had no room for it (the texture is no good then).
fn try_pool(device: &wgpu::Device, slots: u32) -> (wgpu::Texture, impl Future<Output = bool> + use<>) {
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let tex = pool_texture(device, slots);
    let err = scope.pop();
    (tex, async move { err.await.is_some() })
}
/// The pool for a cap of mb MB and a scene that can need `need` slots, or for the next smaller (`fallback_mb`) while the
/// GPU has no room for it; and that cap. (The web can't wait for the answer here: render.rs PoolWait.)
#[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
fn new_pool(device: &wgpu::Device, mut mb: f32, need: u32) -> (wgpu::Texture, f32) {
    let lim = device.limits().max_texture_dimension_3d;
    #[cfg(not(target_arch = "wasm32"))]
    while let Some(less) = fallback_mb(mb) {
        let (tex, failed) = try_pool(device, pool_slots(mb, need, lim));
        if !bevy::tasks::block_on(failed) {
            return (tex, mb);
        }
        println!("clipmap: no memory for a brick cache of {mb} MB, {less} MB instead");
        mb = less;
    }
    (pool_texture(device, pool_slots(mb, need, lim)), mb)
}
/// the movers' brick pool: the distance and the material id of a slot in its first two channels (a format that
/// WebGPU lets a shader write)
const MV_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// the slots' corners: four words a texel, the texels a slot takes, the slots a row (fields.wgsl REC_ROW)
pub const REC_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;
const REC_TEXELS: u32 = 24;
const REC_ROW: u32 = 128;
/// Their texture, of `rows` rows of `row` slots.
pub fn rec_desc(row: u32, rows: u32, extra: wgpu::TextureUsages) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("clip corners"),
        size: wgpu::Extent3d { width: REC_TEXELS * row, height: rows, depth_or_array_layers: 1 },
        dimension: wgpu::TextureDimension::D2,
        ..tex3d_desc("", [1; 3], REC_FORMAT, extra)
    }
}
/// a page word without a slot yet: the next coarser level answers (sdf_clip.wgsl CLIP_UNFILLED)
pub const CLIP_UNFILLED: u32 = NO_SLOT | 0x7fff;
/// composited distances are clamped to CAP voxels (at least the band plus a brick's half diagonal), so the instances
/// listed for a brick are those within CAP voxels of it
pub const CAP: f32 = 10.0;
/// world brick b's page (toroidal), x fastest
pub fn page_index(b: IVec3) -> usize {
    let s = b.rem_euclid(IVec3::splat(NB));
    (s.x + NB * (s.y + NB * s.z)) as usize
}

/// The box of brick b's voxel centres (with its neighbours' first layer, as its slot holds them) at voxel h.
pub fn brick_box(b: IVec3, h: f32) -> (Vec3, Vec3) {
    ((b.as_vec3() * 8.0 + 0.5) * h, (b.as_vec3() * 8.0 + 8.5) * h)
}

/// Brick b's centre at voxel h.
pub fn brick_centre(b: IVec3, h: f32) -> Vec3 {
    (b.as_vec3() * 8.0 + 4.5) * h
}

impl Clip {
    /// This frame's movers' jobs, lists and uniforms to the GPU (buffers grow to fit).
    fn upload_jobs(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(m) = &self.movers else { return };
        let mut jobs: Vec<[i32; 8]> = m.jobs.iter().map(|j| [j[0], j[1], j[2], j[3], j[4], j[5], j[6], 0]).collect();
        let n_jobs = jobs.len() as u32;
        // the bones' rows after them, each in place of two jobs
        jobs.extend_from_slice(bytemuck::cast_slice(&self.bones));
        let (jb, lb) = ((jobs.len() * 32) as u64, (m.lists.len().max(1) * 4) as u64);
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
            let mut to = vec![(0, self.comp_u.as_entire_binding()), (1, self.jobs_buf.as_entire_binding()), (2, self.list_buf.as_entire_binding()), (4, wgpu::BindingResource::TextureView(&self.mv_view))];
            if let Some(f) = &self.faces {
                to.extend([(5, f.as_entire_binding()), (6, wgpu::BindingResource::TextureView(&self.rec_view))]);
            }
            let entries: Vec<_> = to.into_iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }).collect();
            self.g1 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("clip composite g1"), layout: &self.l1, entries: &entries }));
        }
        queue.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&jobs));
        if !m.lists.is_empty() {
            queue.write_buffer(&self.list_buf, 0, bytemuck::cast_slice(&m.lists));
        }
        let mut cu = CompU::zeroed();
        for (l, lv) in self.levels.iter().enumerate() {
            cu.lv[l] = [lv.h, CAP * lv.h, 0.0, 0.0];
        }
        cu.pool[1] = n_jobs;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The static distance on the borders between bricks (sdf_clip.wgsl clip_at), on every backend and shader compiler there
    /// is: a ramp in 4^3 bricks, each in a slot of its own, read where a border runs and a rounding beside it. A read from
    /// one brick's slot at the other's place is 8 of the ramp's steps off. Needs a GPU: run with --ignored.
    #[test]
    #[ignore]
    fn the_gpu_reads_brick_borders() {
        crate::shaders::tests::init_once();
        let scene = crate::scenes::gltf_scene::WGSL.iter().flatten().next().unwrap();
        let text = crate::solver::Prelude { scene, sdf: "sdf_clip.wgsl", fixed: true, lights: 0, movers_in_clip: false, mover_fine: false, coats: false, sharp: false, sky: None }.text();
        let src = format!("{text}\n@group(1) @binding(0) var<storage, read> t_p: array<vec4f>;\n@group(1) @binding(1) var<storage, read_write> t_d: array<f32>;
@compute @workgroup_size(64) fn read_points(@builtin(global_invocation_id) i: vec3u) {{ var h: f32; var l: i32; t_d[i.x] = clip_dh_l(t_p[i.x].xyz, 0, &h, &l) / h; }}");
        let steps = |v: Vec3| 80.0 + v.element_sum();
        let mut wrong = vec![];
        for (backend, compiler) in [(wgpu::Backends::VULKAN, "fxc"), (wgpu::Backends::METAL, "fxc"), (wgpu::Backends::DX12, "fxc"), (wgpu::Backends::DX12, "dxc")] {
            unsafe { std::env::set_var("WGPU_DX12_COMPILER", compiler) };
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: backend, backend_options: wgpu::BackendOptions::from_env_or_default(), ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
            let Ok(adapter) = bevy::tasks::block_on(instance.request_adapter(&options)) else { continue };
            let (device, queue) = bevy::tasks::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).unwrap();
            let texture = |dims: [u32; 3], format: wgpu::TextureFormat, texel: u32, data: &[u8]| {
                let t = device.create_texture(&tex3d_desc("border test", dims, format, wgpu::TextureUsages::empty()));
                let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(dims[0] * texel), rows_per_image: Some(dims[1]) };
                if !data.is_empty() { queue.write_texture(t.as_image_copy(), data, layout, t.size()); }
                t.create_view(&Default::default())
            };
            let nb = NB as u32;
            let mut pages = vec![CLIP_UNFILLED; (nb * nb * 2 * nb) as usize];
            let (w, mut pool) = (9 * POOL_XY, vec![0u8; (4 * 9 * POOL_XY * 9 * POOL_XY * POOL_Z) as usize]);
            for s in 0..64i32 {
                let b = IVec3::new(s & 3, s >> 2 & 3, s >> 4);
                pages[page_index(b)] = s as u32;
                for v in 0..729 {
                    let l = IVec3::new(v % 9, v / 9 % 9, v / 81);
                    // (layers 0 to 4 in the first two channels, 4 to 8 in the others)
                    for (z, c) in [(l.z, 0), (l.z - 4, 2)].into_iter().filter(|z| (0..5).contains(&z.0)) {
                        pool[4 * ((z as u32 * w + l.y as u32) * w + 9 * s as u32 + l.x as u32) as usize + c] = steps((8 * b + l).as_vec3()) as u8;
                    }
                }
            }
            let (pages, pool) = (texture([nb, nb, 2 * nb], wgpu::TextureFormat::R32Uint, 4, bytemuck::cast_slice(&pages)), texture([w, w, POOL_Z], pool_format(), 4, &pool));
            let n = DENSE as u32;
            let dense = texture([n, n, n + 1], wgpu::TextureFormat::R16Float, 2, &[]);
            // (the shader names the corners' records, which it reads with the setting `sharp` only)
            let rec = device.create_texture(&wgpu::TextureDescriptor { dimension: wgpu::TextureDimension::D2, ..tex3d_desc("border test", [1; 3], REC_FORMAT, wgpu::TextureUsages::empty()) }).create_view(&Default::default());
            let samp = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat, ..Default::default() });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.as_str().into()) });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("read_points"), compilation_options: Default::default(), cache: None });
            let (mut bad, mut all) = (0, 0);
            for h in [0.04f32, 0.08, 0.128, 0.32] {
                let mut u = SdfUniform::zeroed();
                u.clip_lv[0] = [h, 0.0, 0.0, 0.0];
                u.clip = [1.0, NB as f32, 0.0, CAP];
                u.clip_pool = [1.0 / w as f32, 1.0 / w as f32, 1.0 / POOL_Z as f32, 1.0 / 9.0];
                u.clip_dense = [1.0 / n as f32, 1.0 / n as f32, 1.0 / (n + 1) as f32, n as f32];
                let pts: Vec<[f32; 4]> = (0..64 * 9 * 3).map(|i| {
                    let x = |k: f32| 1.0 + 30.0 * (i as f32 * k).fract();
                    let mut p = (Vec3::new(x(0.754_877_7), x(0.569_840_3), x(0.438_579_4)) + 0.5) * h;
                    let on = (8 * (1 + i / 3 % 3)) as f32 + 0.5;
                    p[i % 3] = match i / 9 % 3 { 0 => (on * h).next_down(), 1 => on * h, _ => (on * h).next_up() };
                    [p.x, p.y, p.z, 0.0]
                }).collect();
                let (pb, out) = (storage_init(&device, "points", &pts), storage_zeroed(&device, "read", 4 * pts.len() as u64));
                let res = |layout: u32, of: &[(u32, wgpu::BindingResource)]| device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(layout), entries: &of.iter().map(|(b, r)| wgpu::BindGroupEntry { binding: *b, resource: r.clone() }).collect::<Vec<_>>() });
                let u = uniform_init(&device, "sdf u", &u);
                let g0 = res(0, &[(5, wgpu::BindingResource::TextureView(&pool)), (6, wgpu::BindingResource::TextureView(&pages)), (7, wgpu::BindingResource::Sampler(&samp)), (12, wgpu::BindingResource::TextureView(&dense)), (14, wgpu::BindingResource::TextureView(&rec)), (15, u.as_entire_binding())]);
                let g1 = res(1, &[(0, pb.as_entire_binding()), (1, out.as_entire_binding())]);
                let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: out.size(), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &g0, &[]);
                    pass.set_bind_group(1, &g1, &[]);
                    pass.dispatch_workgroups(pts.len().div_ceil(64) as u32, 1, 1);
                }
                enc.copy_buffer_to_buffer(&out, 0, &back, 0, out.size());
                queue.submit([enc.finish()]);
                back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let got: Vec<f32> = bytemuck::pod_collect_to_vec(&back.slice(..).get_mapped_range().unwrap());
                let off = |p: &[f32; 4], d: f32| (d - (steps(Vec3::new(p[0], p[1], p[2]) / h - 0.5) - 128.0) / 127.0 * CAP).abs();
                bad += pts.iter().zip(&got).filter(|(p, d)| !(off(p, **d) < 0.1)).count();
                all += pts.len();
            }
            println!("BORDERS {:?} {compiler}: {bad} of {all} reads wrong", adapter.get_info().backend);
            wrong.push(bad);
        }
        assert!(wrong.iter().all(|w| *w == 0), "{wrong:?}");
    }

    /// The pool holds the cap's slots, or what the scene needs if that is less.
    #[test]
    fn pool_holds_the_cap_or_the_need() {
        let (layer, window) = (POOL_XY * POOL_XY, (NB * NB * NB) as u32);
        assert_eq!(pool_slots(1e6, window, 2048), window);
        assert_eq!(pool_slots(128.0, 0, 2048), layer);
        assert_eq!(pool_slots(128.0, layer + 1, 2048), 2 * layer);
        for mb in [64.0, 128.0, 384.0, 512.0] {
            let n = pool_slots(mb, 6 * window, 2048);
            assert!(n >= cap_slots(mb) && n < cap_slots(mb) + layer);
        }
        assert_eq!(pool_slots(1e6, u32::MAX, 2048), 2048 / POOL_Z * layer);
    }

    /// 1/32 of the GPU's memory within the limits; the web's by the largest buffer; and what is tried if there is no room.
    #[test]
    fn default_cap_is_a_part_of_the_gpus_memory() {
        let gb = |n: u64| Some(n << 30);
        let caps = [None, gb(1), gb(4), gb(8), gb(12), gb(16), gb(24)].map(default_cap_mb);
        assert_eq!(caps, [128.0, 128.0, 128.0, 256.0, 384.0, 512.0, 512.0]);
        let web = |mb: u64| web_cap_mb(&wgpu::Limits { max_buffer_size: 4 << 30, max_storage_buffer_binding_size: mb << 20, ..Default::default() });
        assert_eq!([64, 128, 200, 256, 2048].map(web), [128.0, 128.0, 200.0, 256.0, 256.0]);
        assert_eq!([512.0, 256.0, 128.0, 64.0].map(fallback_mb), [Some(128.0), Some(128.0), Some(64.0), None]);
    }

    /// The coarsest level's bricks come first in the cache's order, and every other brick comes after the one a level up
    /// that holds it, wherever the eye: a place never has a finer brick and lacks a coarser one.
    #[test]
    fn a_brick_ranks_after_the_coarser_one_around_it() {
        let nl = 5;
        for k in 0..20000i32 {
            let r = |i: i32| ((k * 7 + i) as f32 * 0.754877).fract() * 2.0 - 1.0;
            let eye = 40.0 * Vec3::new(r(0), r(1), r(2));
            let (li, h) = ((k % 4) as usize, 0.04 * 2f32.powi(k % 4));
            let b = (20.0 * Vec3::new(r(6), r(2), r(4)) * (0.1 + (k % 11) as f32)).as_ivec3();
            let up = b.div_euclid(IVec3::splat(2));
            assert!(rank(eye, nl, li + 1, 2.0 * h, up) < rank(eye, nl, li, h, b), "eye {eye} level {li} brick {b}");
            assert!(rank(eye, nl, nl - 1, 0.64, 9 * b) < rank(eye, nl, li, h, b));
        }
    }
}
