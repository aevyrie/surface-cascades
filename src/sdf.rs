//! SDF provider: how the scene's distance field is represented and traced.
//! - Analytic scenes: map() evaluates the scene WGSL's exact `scene_static ∪ scene_dynamic` (sdf_analytic.wgsl);
//!   the snapper/linker evaluate the CPU scene function.
//! - Mesh scenes (`scene.mesh`): the glTF is loaded (mesh.rs); each glTF part gets its own field (fields.rs; pieces of
//!   one solid share it, `solids`; parts
//!   sharing a glTF mesh and scale share one where nothing of theirs is sealed), baked ahead of time
//!   (field_asset.rs), and placed as an instance. The GPU composites the instances' union into a sparse
//!   camera-centred clipmap (clipmap.rs, shaders/sdf_clip.wgsl), which rays march. CPU sdf() evaluates the fields
//!   directly.
//! - Mesh movers: `scene.movers` entries with a `mesh` get a field too (sdf.rs fills their probe sdf/bounds); the
//!   scene WGSL adds `sdf_mesh_movers(p)` to scene_dynamic.
//! Other dynamic objects are analytic (`scene_dynamic`).

use crate::clipmap::{ClipCfg, FieldsInit, MeshMover, CLIP_N};
use crate::fields::{decompose, CpuInstanceSdf, FieldLib, FieldSrc, MeshSrc};
use crate::job::Pace;
use crate::mesh::{load_gltf, MeshMaterial};
use crate::scenes::{Bounds, Scene};
use crate::snapper::{Geometry, MeshSurface};
use bevy::math::{Mat4, Vec3};
use std::path::Path;
use std::sync::Arc;

pub struct SdfProvider {
    /// Shader file (src/shaders) defining `map(p) -> vec2f` (static ∪ dynamic), `calc_n(p)`, `trace(ro, rd, tmin, tmax) -> f32` (-1 = miss),
    /// plus `sdf_baked()`/`mesh_material()` for mesh scenes (the clipmap's static part).
    pub wgsl: &'static str,
    /// CPU static geometry (snapper): the distance, and for mesh scenes the triangles.
    pub sdf: Geometry,
    /// mesh material table (`MeshMaterial::row`: alb.rgb, rough, em.rgb, metal, the coat, and the way it faces)
    pub mesh_mats: Vec<crate::mesh::MatRow>,
    /// mesh scenes: raster data for the viewer's G-buffer
    pub raster: Option<crate::raster::RasterData>,
    /// per-mesh fields (clipmap mode and/or mesh movers)
    pub fields: Option<FieldsInit>,
    /// mesh movers: (mover index, local sdf, local bounds) for their object-space probes
    pub mover_sdfs: Vec<MoverSdf>,
    /// finest SDF voxel (m) for the viewer's normal offset
    pub voxel: Option<f32>,
    /// the static distance never changes with the camera (a clipmap's every level holds the whole scene)
    pub fixed: bool,
    /// the hash of what the static geometry is made of (`ClipPlan::hash_geometry`), if it was asked for
    pub geometry: Option<blake3::Hash>,
}

pub type MoverSdf = (usize, Arc<dyn Fn(Vec3) -> f32 + Send + Sync>, Bounds);

/// Command-line overrides (`--clip-voxel`, `--clip-levels`, `--clip-mb`, `--mesh-voxel`, `--sdf-movers`, `--sharp`).
#[derive(Default, Clone)]
pub struct SdfOpts {
    pub clip_voxel: Option<f32>,
    pub clip_levels: Option<usize>,
    /// the clipmap brick cache's memory cap, MB (None: clipmap.rs default_cap_mb)
    pub clip_mb: Option<f32>,
    pub mesh_voxel: Option<f32>,
    /// mesh movers only evaluated directly (`--sdf-movers direct`)
    pub movers_direct: bool,
    /// the clipmap keeps corners sharp (sharp.rs; `--sharp 1`, setting sharp)
    pub sharp: bool,
}

/// The SDF provider of a scene: ready (analytic scenes), or (mesh scenes) its per-mesh fields still to be loaded
/// (`ClipPlan`).
pub enum SdfPlan {
    Ready(SdfProvider),
    Fields(Box<ClipPlan>),
}

/// `root` = the repository root (mesh paths, assets/..., are relative to it).
/// For mesh scenes this also sets `scene.bounds` from the mesh when the scene leaves it empty (size 0).
/// `pause` is awaited between slices of the work.
pub async fn plan_sdf(scene: &mut Scene, root: &Path, o: &SdfOpts, pause: &impl AsyncFn()) -> SdfPlan {
    let Some(spec) = scene.mesh.clone() else {
        let past = surfaces_past_bounds(&scene.sdf, &scene.bounds, scene.probes.s0);
        if past > 0.0 {
            println!("WARNING: {}: surfaces past the probe bounds on {:.1}% of the bounds faces' cells (no probes there)", scene.key, 100.0 * past);
        }
        return SdfPlan::Ready(SdfProvider {
            wgsl: "sdf_analytic.wgsl",
            sdf: Geometry::field(Box::new(scene.sdf)),
            mesh_mats: vec![],
            raster: None,
            fields: None,
            mover_sdfs: vec![],
            voxel: None,
            fixed: true,
            geometry: None,
        });
    };
    let path = root.join(spec.path);
    let xf = Mat4::from_translation(spec.offset) * Mat4::from_scale(Vec3::splat(spec.scale));
    let mut mesh = load_gltf(&path, spec.gltf_scene, xf, spec.emissive_scale, pause).await.unwrap_or_else(|e| panic!("loading mesh scene: {e}"));
    let copies: Vec<MeshMaterial> = spec.copies.iter().map(|&m| MeshMaterial { facing: Vec3::ZERO, ..mesh.materials[m as usize].clone() }).collect();   // (movers' turn)
    mesh.materials.extend(copies);
    scene.file = mesh.file;
    let (lo, hi) = mesh.aabb();
    println!("mesh bounds: min {lo:?} max {hi:?}");
    if scene.bounds.size.min_element() <= 0.0 {
        // mesh AABB + 5 cm
        let pad = Vec3::splat(0.05);
        scene.bounds = Bounds { min: lo - pad, size: hi - lo + 2.0 * pad };
    }
    let mut outside: Vec<Vec3> = spec.outside.iter().map(|p| Vec3::from_array(*p)).collect();
    outside.push(scene.camera.target);
    outside.extend(scene.camera.eye);
    let mesh_mats: Vec<crate::mesh::MatRow> = mesh.materials.iter().map(MeshMaterial::row).collect();
    if std::env::var("MESH_MATS").is_ok() {
        for (i, m) in mesh.materials.iter().enumerate() {
            println!("mat {i:>3} {:<28} alb {:.3?} rough {:.3} metal {:.3} coat {:.3} rough {:.3}", m.name, m.albedo.to_array(), m.rough, m.metal, m.coat, m.coat_rough);
        }
    }
    let raster_movers: Vec<_> = scene.movers.iter().filter_map(|m| Some(((m.mesh?)(), m.pose))).take(crate::raster::MAX_MV).collect();
    crate::job::in_slices(pause, async |pace| {
        let raster = Some(crate::raster::RasterData::from_mesh(&mut mesh, &raster_movers, crate::scenes::gltf_scene::skin_raster(), &pace).await);
        // the triangles the probes snap to (snapper.rs)
        let surface = Some(MeshSurface::paced(&mesh.positions, &mesh.indices, &mesh.normals, &pace).await);
        let h = probe_voxel(scene.probes.s0);
        SdfPlan::Fields(Box::new(clip_plan(scene, &mesh, &outside, h, o, (mesh_mats, raster, surface), &pace).await))
    })
    .await
}

/// A mesh mover's instance, to be placed once its field is there: (its field's source, mover index, local bounds,
/// material, direct light, holds emitters, pose).
pub struct MoverPlan(usize, usize, Bounds, f32, bool, bool, fn(&crate::scenes::SceneTime) -> crate::scenes::Pose);

fn add_mover_instances(lib: &mut FieldLib, fields: &[usize], mv: &[MoverPlan]) -> Vec<(MeshMover, usize, Bounds)> {
    mv.iter()
        .map(|&MoverPlan(u, i, b, mat, light, glows, pose)| {
            let f = fields[u];
            let inst = lib.add_instance(f, bevy::math::Mat3::IDENTITY, Vec3::ZERO, true);
            (MeshMover::new(f, inst, mat, light, glows, pose), i, b)
        })
        .collect()
}

/// The mesh movers' field sources (one per distinct mesh fn: movers sharing a mesh share the field) and their
/// instances.
fn mesh_mover_srcs(scene: &Scene, ht: f32) -> (Vec<FieldSrc>, Vec<MoverPlan>) {
    let idx: Vec<usize> = scene.movers.iter().enumerate().filter(|(_, m)| m.mesh.is_some()).map(|(i, _)| i).take(crate::clipmap::MAXMV).collect();
    let mut uniq: Vec<(usize, usize)> = vec![]; // (mesh fn address, first mover)
    for &i in &idx {
        let key = scene.movers[i].mesh.unwrap() as usize;
        if !uniq.iter().any(|u| u.0 == key) {
            uniq.push((key, i));
        }
    }
    let mut ext = vec![];
    let srcs: Vec<FieldSrc> = uniq
        .iter()
        .map(|&(_, i)| {
            let mut s = (scene.movers[i].mesh.unwrap())();
            let (lo, hi) = s.positions.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
            ext.push((lo, hi));
            // field material = first mover's id (direct eval uses each mover's own id; clip ids use the field's)
            s.tri_mat.iter_mut().for_each(|m| *m = scene.movers[i].mat as u16);
            let h = ht.min((ht / 4.0).max((hi - lo).max_element() / 24.0));
            FieldSrc { mesh: s, h, outside: vec![], single: true, seen: vec![], xf: (bevy::math::Mat3::IDENTITY, Vec3::ZERO) }
        })
        .collect();
    let mv = idx
        .iter()
        .map(|&i| {
            let m = &scene.movers[i];
            let u = uniq.iter().position(|u| u.0 == m.mesh.unwrap() as usize).unwrap();
            let (lo, hi) = ext[u];
            MoverPlan(u, i, Bounds { min: lo, size: hi - lo }, m.mat, m.direct_light, scene.emitters.iter().any(|e| e.mover == Some(i)), m.pose)
        })
        .collect();
    (srcs, mv)
}

fn mover_sdfs(lib: &Arc<FieldLib>, mv: &[(MeshMover, usize, Bounds)]) -> Vec<MoverSdf> {
    if std::env::var("MV_DEBUG").is_ok() {
        for (m, i, b) in mv {
            let f = &lib.fields[m.field];
            println!("mesh mover {i}: field {} lo {:?} hi {:?} h {} bounds {:?}", m.field, f.lo, f.hi, f.h, b.min);
            for p in [Vec3::new(0.0, 0.78, 0.0), Vec3::new(0.25, 1.0, 0.0), Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 0.3, 0.0)] {
                println!("  d{p:?} = {}", lib.sample(m.field, p));
            }
        }
    }
    mv.iter()
        .map(|(m, i, b)| {
            let (lib, f) = (lib.clone(), m.field);
            (*i, Arc::new(move |p: Vec3| lib.sample(f, p)) as Arc<dyn Fn(Vec3) -> f32 + Send + Sync>, *b)
        })
        .collect()
}

/// Surfaces just past the probe bounds that face the scene's open air: on each bounds face, the fraction of level-0
/// cells where the face cuts through air (the cell centre inside is free) and one of the REACH cells outside is a
/// free surface cell (its centre in air, closer than 0.87 cells to a surface).
/// Probes cover only the bounds, so such a surface (the rim of an open shell, a floor that runs past an opening) has
/// no probe of its own; the bounds must enclose it. Walls whose thickness the bounds end inside are not counted:
/// the cell inside the face is solid there.
pub fn surfaces_past_bounds(sdf: &dyn Fn(Vec3) -> f32, bounds: &Bounds, s0: f32) -> f32 {
    const REACH: i32 = 4;
    let (lo, sz) = (bounds.min, bounds.size);
    let (mut hit, mut tot) = (0usize, 0usize);
    for a in 0..3 {
        for side in [0.0f32, 1.0] {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let (nb, nc) = ((sz[b] / s0).ceil() as usize, (sz[c] / s0).ceil() as usize);
            let out = if side > 0.0 { 1.0 } else { -1.0 };
            for i in 0..nb {
                for j in 0..nc {
                    let mut p = lo;
                    p[a] += side * sz[a];
                    p[b] += (i as f32 + 0.5) * s0;
                    p[c] += (j as f32 + 0.5) * s0;
                    tot += 1;
                    let mut q = p;
                    q[a] -= out * 0.5 * s0;
                    if sdf(q) <= 0.0 {
                        continue;
                    }
                    if (1..=REACH).any(|k| {
                        let mut q = p;
                        q[a] += out * (k as f32 - 0.5) * s0;
                        let d = sdf(q);
                        d > 0.0 && d < 0.87 * s0
                    }) {
                        hit += 1;
                    }
                }
            }
        }
    }
    hit as f32 / tot.max(1) as f32
}

/// Field voxels per level-0 probe spacing: a voxel of 0.64 spacings.
const VOXELS_PER_PROBE: f32 = 1.5625;
/// the clipmap's voxel: what the probes resolve, VOXELS_PER_PROBE per level-0 spacing
pub fn probe_voxel(s0: f32) -> f32 {
    s0 / VOXELS_PER_PROBE
}

/// Mesh scenes: the instances' union, composited into a sparse clipmap (clipmap.rs). Level 0's voxel is `h`; levels are added until one holds every static instance (clipmap::levels_for).
/// The instances' fields: one per glTF part (pieces of one solid count as one part: `solids`), baked in the part's own
/// frame (its glTF mesh's vertices at its scale) at
/// voxel `ht` (finer for small parts), its empty space that reaches no probe volume (in the part's placement) sealed
/// as solid; parts sharing a glTF mesh and scale share a field where nothing of theirs is sealed (they lie wholly
/// inside one probe volume). Such a field is the mesh's whatever its placement, so scenes and layouts that place a mesh
/// at the same scale share its file (field_asset.rs). Mesh movers come first (dynamic instances).
/// The fields are baked ahead of time (field_asset.rs): the plan holds what each is baked from, and `finish` places
/// their instances once they are loaded.
pub struct ClipPlan {
    /// every distinct field's source: the mesh movers' first, then the static parts'
    pub srcs: Vec<FieldSrc>,
    n_mv: usize,
    movers: Vec<MoverPlan>,
    /// static instances: (source, world-from-local rotation, translation)
    inst_of: Vec<(usize, bevy::math::Mat3, Vec3)>,
    n_parts: usize,
    h0: f32,
    /// `--clip-levels` (None: clipmap::levels_for)
    nl: Option<usize>,
    bounds: Bounds,
    cam0: Vec3,
    movers_in_clip: bool,
    sharp: bool,
    clip_mb: Option<f32>,
    mesh_mats: Vec<crate::mesh::MatRow>,
    raster: Option<crate::raster::RasterData>,
    surface: Option<MeshSurface>,
    geometry: Option<blake3::Hash>,
}

/// The parts that make up each solid, in the order of their first parts. A model that splits a solid by material
/// stores its pieces as open meshes, and an open mesh stands in its field as a slab behind its faces: a thin solid's
/// back, taken alone, would fill the space in front of its front. Two parts are pieces of one solid where an open edge
/// of one is an open edge of the other, run the other way round, in the same placement.
async fn solids(local: &[Vec3], indices: &[[u32; 3]], parts: &[crate::mesh::MeshPart], pace: &Pace) -> Vec<Vec<usize>> {
    type Edge = [[u32; 3]; 2];
    let mut placed: std::collections::BTreeMap<[u32; 16], Vec<usize>> = Default::default();
    for (i, p) in parts.iter().enumerate().filter(|(_, p)| p.mesh != usize::MAX) {
        placed.entry(p.matrix.to_cols_array().map(f32::to_bits)).or_default().push(i);
    }
    // for a list of glTF meshes placed alike, each one's solid (its first piece's place in the list)
    let mut known: std::collections::HashMap<Vec<usize>, Vec<usize>> = Default::default();
    let mut first: Vec<usize> = (0..parts.len()).collect();
    for of in placed.values().filter(|of| of.len() > 1) {
        let key: Vec<usize> = of.iter().map(|&i| parts[i].mesh).collect();
        if !known.contains_key(&key) {
            let mut root: Vec<usize> = (0..of.len()).collect();
            let find = |root: &[usize], mut i: usize| {
                while root[i] != i {
                    i = root[i];
                }
                i
            };
            let mut open: std::collections::HashMap<Edge, Vec<usize>> = Default::default();
            for (k, &i) in of.iter().enumerate() {
                pace.tick().await;
                let mut n: std::collections::HashMap<Edge, u32> = Default::default();
                for t in &indices[parts[i].tri0..parts[i].tri0 + parts[i].n_tri] {
                    // + 0: one zero, whatever its sign
                    let p = t.map(|v| (local[v as usize] + 0.0).to_array().map(f32::to_bits));
                    for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
                        match n.get_mut(&[b, a]) {
                            _ if a == b => {}
                            Some(c) if *c > 0 => *c -= 1,
                            _ => *n.entry([a, b]).or_default() += 1,
                        }
                    }
                }
                for (e, _) in n.into_iter().filter(|(_, c)| *c > 0) {
                    for &m in open.get(&[e[1], e[0]]).into_iter().flatten() {
                        let (a, b) = (find(&root, k), find(&root, m));
                        root[a.max(b)] = a.min(b);
                    }
                    open.entry(e).or_default().push(k);
                }
            }
            let of_first = (0..of.len()).map(|k| find(&root, k)).collect();
            known.insert(key.clone(), of_first);
        }
        for (k, &f) in known[&key].iter().enumerate() {
            first[of[k]] = of[f];
        }
    }
    let mut out: Vec<Vec<usize>> = vec![vec![]; parts.len()];
    for (i, &f) in first.iter().enumerate() {
        out[f].push(i);
    }
    out.retain(|s| !s.is_empty());
    out
}

async fn clip_plan(
    scene: &Scene,
    mesh: &crate::mesh::TriMesh,
    outside: &[Vec3],
    h: f32,
    o: &SdfOpts,
    (mesh_mats, raster, surface): (Vec<crate::mesh::MatRow>, Option<crate::raster::RasterData>, Option<MeshSurface>),
    pace: &Pace,
) -> ClipPlan {
    let b = scene.bounds;
    let h0 = o.clip_voxel.or(scene.mesh.as_ref().and_then(|m| m.clip_voxel)).unwrap_or(h);
    let ht = o.mesh_voxel.unwrap_or(h0);
    let (mut srcs, movers) = mesh_mover_srcs(scene, o.mesh_voxel.unwrap_or(ht / 2.0));
    let n_mv = srcs.len();
    let seen: Vec<(Vec3, Vec3)> = scene.probes.volumes.iter().map(|v| (v.min, v.min + v.size)).collect();
    let whole = [crate::mesh::MeshPart { name: "mesh".into(), mesh: usize::MAX, tri0: 0, n_tri: mesh.indices.len(), matrix: Mat4::IDENTITY }];
    let parts = if mesh.parts.is_empty() { &whole[..] } else { &mesh.parts[..] };
    let mut keys: std::collections::HashMap<(Vec<usize>, [i64; 3]), usize> = Default::default();
    let mut inst_of: Vec<(usize, bevy::math::Mat3, Vec3)> = vec![];
    // per vertex of the mesh, the solid (its number + 1) that last took it in, and its place there
    let mut taken = vec![(0u32, 0u32); mesh.positions.len()];
    let solids = solids(&mesh.local, &mesh.indices, parts, pace).await;
    for (pi, solid) in solids.iter().enumerate() {
        pace.tick().await;
        let part = &parts[solid[0]];
        let rigid = decompose(part.matrix).filter(|_| part.mesh != usize::MAX);
        let (r, t, sc) = rigid.unwrap_or((bevy::math::Mat3::IDENTITY, Vec3::ZERO, Vec3::ONE));
        let rt = r.transpose();
        // the scale to the key's precision: the parts of a key bake one field
        let sq = sc.to_array().map(|v| (v * 1e5).round() as i64);
        let sk = Vec3::from_array(sq.map(|v| v as f32 / 1e5));
        // the part's triangles in its own frame: its glTF mesh's vertices at its scale (R · S p + t is its world
        // matrix's M p), so a mesh's field is the same wherever it is placed; without a rigid placement, its world
        // triangles
        let mut pos = vec![];
        let mut idx = vec![];
        let tris = || solid.iter().flat_map(|&i| parts[i].tri0..parts[i].tri0 + parts[i].n_tri);
        for k in tris() {
            idx.push(mesh.indices[k].map(|i| {
                let t = &mut taken[i as usize];
                if t.0 != pi as u32 + 1 {
                    *t = (pi as u32 + 1, pos.len() as u32);
                    pos.push(if rigid.is_some() { sk * mesh.local[i as usize] } else { mesh.positions[i as usize] });
                }
                t.1
            }));
        }
        let (lo, hi) = pos.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
        if !(lo.x <= hi.x) {
            continue;
        }
        // nothing is sealed where the part's box (with the field's margin) lies inside one probe volume
        let (wlo, whi) = crate::fields::world_box(r, t, lo - 0.5, hi + 0.5);
        let open = seen.is_empty() || seen.iter().any(|(a, b)| wlo.cmpge(*a).all() && whi.cmple(*b).all());
        let key = (rigid.is_some() && open).then(|| (solid.iter().map(|&i| parts[i].mesh).collect::<Vec<_>>(), sq));
        let si = match key.as_ref().and_then(|k| keys.get(k).copied()) {
            Some(si) => si,
            None => {
                let h = ht.min((ht / 4.0).max((hi - lo).max_element() / 24.0));
                let src = MeshSrc { name: part.name.clone(), positions: pos, indices: idx, tri_mat: tris().map(|k| mesh.tri_mat[k]).collect(), normals: vec![], uvs: vec![] };
                srcs.push(FieldSrc {
                    mesh: src,
                    h,
                    outside: outside.iter().map(|p| rt * (*p - t)).collect(),
                    single: false,
                    seen: if open { vec![] } else { seen.clone() },
                    xf: (r, t),
                });
                if let Some(k) = key {
                    keys.insert(k, srcs.len() - 1);
                }
                srcs.len() - 1
            }
        };
        inst_of.push((si, r, t));
    }
    let cam0 = scene.camera.eye.unwrap_or(scene.camera.target);
    ClipPlan {
        srcs,
        n_mv,
        movers,
        inst_of,
        n_parts: solids.len(),
        h0,
        nl: o.clip_levels,
        bounds: b,
        cam0,
        movers_in_clip: !o.movers_direct,
        sharp: o.sharp,
        clip_mb: o.clip_mb,
        mesh_mats,
        raster,
        surface,
        geometry: None,
    }
}

impl ClipPlan {
    /// Hashes what the static geometry is made of, for the names of what is computed from it (stored.rs): the fields'
    /// `files` (field_asset.rs `paths` of `srcs`, named by their content), where they are placed and which movers have
    /// them, and the triangles.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub async fn hash_geometry(&mut self, files: &[String], pace: &Pace) {
        let mut h = blake3::Hasher::new();
        let mut file = files.iter();
        for s in &self.srcs {
            h.update(if crate::field_asset::has_triangles(s) { file.next().unwrap().as_bytes() } else { b"none" });
        }
        h.update(bytemuck::cast_slice(&[self.srcs.len() as u32, self.movers.len() as u32, self.inst_of.len() as u32]));
        for (si, r, t) in &self.inst_of {
            h.update(&(*si as u32).to_le_bytes());
            h.update(bytemuck::cast_slice(&r.to_cols_array()));
            h.update(bytemuck::cast_slice(&t.to_array()));
        }
        for MoverPlan(si, i, ..) in &self.movers {
            h.update(bytemuck::cast_slice(&[*si as u32, *i as u32]));
        }
        if let Some(s) = &self.surface {
            s.hash(&mut h, pace).await;
        }
        self.geometry = Some(h.finalize());
    }

    /// The provider, from the fields of `srcs` (in order; None: no triangles).
    pub fn finish(self, builds: Vec<Option<crate::fields::FieldBuild>>) -> SdfProvider {
        assert_eq!(builds.len(), self.srcs.len(), "one field per source");
        let t0 = bevy::platform::time::Instant::now();
        let h0 = self.h0;
        let mut lib = FieldLib::default();
        let fields = lib.add_built(builds);
        // per field its triangles, where the corners are made from them
        let meshes: Vec<Option<MeshSrc>> = self.srcs.into_iter().zip(&fields).filter(|(_, f)| self.sharp && **f != usize::MAX).map(|(s, _)| Some(s.mesh)).collect();
        let n_srcs = fields.len();
        let mut mv = add_mover_instances(&mut lib, &fields, &self.movers);
        for (si, r, t) in self.inst_of.iter() {
            if fields[*si] != usize::MAX {
                lib.add_instance(fields[*si], *r, *t, false);
            }
        }
        // levels are added until one holds every static instance
        let statics = lib.instances.iter().filter(|i| !i.dynamic);
        let world = statics.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, c), i| (a.min(i.box_min), c.max(i.box_max)));
        let nl = self.nl.unwrap_or_else(|| crate::clipmap::levels_for(h0, world));
        let lib = Arc::new(lib);
        if self.movers_in_clip {
            mv.iter_mut().for_each(|m| m.0.set_fine(&lib, h0));
        }
        let b = self.bounds;
        let cpu = CpuInstanceSdf::new(lib.clone(), b.min, b.size);
        let (gpu_mb, cpu_mb) = lib.mem_mb();
        println!(
            "SDF clipmap: voxel {h0:.3} m, {nl} levels of {CLIP_N}^3 (window {:.1} m .. {:.1} m), {} parts -> {} fields, {} instances, {} mesh movers ({} read from their own fields by the pixels' shadow marches); fields {gpu_mb:.1} MB decoded, held as {cpu_mb:.1} MB, {:.0} ms",
            h0 * CLIP_N as f32,
            h0 * CLIP_N as f32 * 2f32.powi(nl as i32 - 1),
            self.n_parts,
            n_srcs - self.n_mv,
            lib.instances.len() - mv.len(),
            mv.len(),
            mv.iter().filter(|m| m.0.fine).count(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        let (mut bodies, mut mesh_mats) = (crate::scenes::gltf_scene::skin_bodies(), self.mesh_mats);
        crate::skin::materials(&mut bodies, &mut mesh_mats);
        for b in bodies.iter().filter(|b| b.own_mats) {
            let sum = |f: &dyn Fn(usize, &crate::skin::Bone) -> f32| b.bones.iter().enumerate().map(|(i, x)| f(i, x)).sum::<f32>();
            let skin = sum(&|_, x| x.surface.iter().map(|s| s.1 * mesh_mats[s.0 as usize][5]).sum());
            let shape = sum(&|i, x| x.area * mesh_mats[b.bone_mat(i) as usize][5]);
            println!("skin: a body's {} bones have their own materials; seen surface {:.3} m2, shapes {:.3} m2; green emission x area: surface {skin:.4}, shapes {shape:.4}", b.bones.len(), sum(&|_, x| x.surface.iter().map(|s| s.1).sum()), sum(&|_, x| x.area));
        }
        // the brick pool holds a material id in 8 bits, 0 for none (clipmap.rs, clip_composite.wgsl)
        assert!(mesh_mats.len() <= 255, "{} materials: the clipmap's slots hold at most 255", mesh_mats.len());
        let mover_sdfs = mover_sdfs(&lib, &mv);
        let cpu = Arc::new(cpu);
        let walked = cpu.clone();
        *crate::walk::FIELD.lock().unwrap() = Some(Arc::new(move |p| walked.eval(p)));
        let sdf = Geometry::fields(cpu, b, self.surface);
        SdfProvider {
            wgsl: "sdf_clip.wgsl",
            sdf,
            mesh_mats,
            raster: self.raster,
            fields: Some(FieldsInit {
                lib,
                clip: Some(ClipCfg { h0, levels: nl, movers_in_clip: self.movers_in_clip, sharp: self.sharp, cam0: self.cam0, world, cap_mb: self.clip_mb, pool: None }),
                movers: mv.into_iter().map(|m| m.0).collect(),
                bodies,
                meshes,
                faces: Default::default(),
                first: None,
            }),
            mover_sdfs,
            voxel: Some(h0),
            fixed: crate::clipmap::holds_world(h0, world),
            geometry: self.geometry,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces of a solid that meet along open edges are one, wherever else its meshes stand; a closed solid, a
    /// copy of a piece and a piece placed elsewhere stay on their own.
    #[test]
    fn pieces_of_a_solid_are_one() {
        let c: Vec<Vec3> = (0..8).map(|i| Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32)).collect();
        let quad = |a, b, c, d| [[a, b, c], [a, c, d]];
        let front = quad(4, 5, 7, 6);
        let rest = [quad(0, 2, 3, 1), quad(0, 1, 5, 4), quad(2, 6, 7, 3), quad(0, 4, 6, 2), quad(1, 3, 7, 5)].concat();
        let (mut idx, mut at) = (vec![], vec![]);
        for m in [&front[..], &rest[..], &[&front[..], &rest[..]].concat(), &front[..]] {
            at.push((idx.len(), m.len()));
            idx.extend_from_slice(m);
        }
        let part = |mesh: usize, x: f32| crate::mesh::MeshPart { name: String::new(), mesh, tri0: at[mesh].0, n_tri: at[mesh].1, matrix: Mat4::from_translation(Vec3::X * x) };
        let of = |parts: &[crate::mesh::MeshPart]| crate::job::now(crate::job::in_slices(&async || (), async |pace| solids(&c, &idx, parts, &pace).await));
        assert_eq!(of(&[part(0, 0.0), part(2, 0.0), part(1, 0.0)]), [vec![0, 2], vec![1]]);
        assert_eq!(of(&[part(0, 0.0), part(1, 0.0), part(0, 9.0), part(1, 9.0)]), [[0, 1], [2, 3]]);
        assert_eq!(of(&[part(0, 0.0), part(1, 1.0)]), [[0], [1]]);
        assert_eq!(of(&[part(0, 0.0), part(3, 0.0)]), [[0], [1]]);
    }
}
