//! SDF provider: how the scene's distance field is represented and traced.
//! - Analytic scenes (default, `--sdf baked`): `scene_static` is baked into a 160-voxel volume (distance and
//!   material id) by a GPU compute pass; the snapper/linker evaluate the CPU scene function directly. `--sdf analytic`
//!   = no bake (map() evaluates the scene WGSL). The viewer's primary rays always use the exact `scene_static`.
//! - Mesh scenes (`scene.mesh`): the glTF is loaded (mesh.rs) and baked into a signed distance volume on the
//!   CPU (bake.rs). The GPU samples it as a linear-filtered R16Float 3D texture (`sdf_baked()` in
//!   shaders/sdf_baked.wgsl); the snapper/linker sample the f32 CPU copy trilinearly.
//! - Clipmap mode (`--sdf clipmap`, mesh scenes only): per-mesh sparse-brick fields
//!   (fields.rs), one per glTF part (parts sharing a glTF mesh + scale share a field), composited at runtime into
//!   camera-centred clipmaps (clipmap.rs). CPU sdf() evaluates the fields directly (BVH + cell lists).
//! - Mesh movers (any mesh mode): `scene.movers` entries with a `mesh` get a field too (sdf.rs fills their probe
//!   sdf/bounds); the scene WGSL adds `sdf_mesh_movers(p)` to scene_dynamic.
//! Other dynamic objects are analytic (`scene_dynamic`), never baked.

use crate::bake::{bake, Volume};
use crate::clipmap::{ClipCfg, FieldsInit, MeshMover, CLIP_N};
use crate::fields::{decompose, CpuInstanceSdf, FieldLib, MeshSrc};
use crate::mesh::{load_gltf, MeshMaterial};
use crate::scenes::{Bounds, Scene};
use crate::snapper::SdfFn;
use bevy::math::{Mat4, Vec3};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// GPU payload of a baked field.
pub struct BakedGpu {
    pub dims: [u32; 3],
    /// distance per voxel; empty (with `mat`) = baked on the GPU from `scene_static` (analytic scenes)
    pub dist: Vec<half::f16>,
    /// material id per voxel
    pub mat: Vec<u32>,
    pub min: Vec3,
    pub h: f32,
    pub ext: Vec3,
}

pub struct SdfProvider {
    /// Shader file (src/shaders) defining `map(p) -> vec2f` (static ∪ dynamic), `calc_n(p)`, `trace(ro, rd, tmin, tmax) -> f32` (-1 = miss),
    /// plus `sdf_baked()`/`mesh_material()` for mesh scenes.
    pub wgsl: &'static str,
    /// CPU distance to static geometry (snapper/linker).
    pub sdf: Box<SdfFn>,
    pub baked: Option<BakedGpu>,
    /// mesh material table (alb.rgb, rough, em.rgb, metal)
    pub mesh_mats: Vec<[f32; 8]>,
    /// mesh scenes: raster data for the viewer's G-buffer
    pub raster: Option<crate::raster::RasterData>,
    /// per-mesh fields (clipmap mode and/or mesh movers)
    pub fields: Option<FieldsInit>,
    /// mesh movers: (mover index, local sdf, local bounds) for their object-space probes
    pub mover_sdfs: Vec<MoverSdf>,
    /// finest SDF voxel (m) for the viewer's normal offset
    pub voxel: Option<f32>,
}

pub type MoverSdf = (usize, Arc<dyn Fn(Vec3) -> f32 + Send + Sync>, Bounds);

/// Command-line overrides (`--sdf`, `--clip-voxel`, `--clip-levels`, `--mesh-voxel`, `--sdf-movers`).
#[derive(Default, Clone)]
pub struct SdfOpts {
    /// "baked" (default) | "analytic" | "hybrid" (analytic scenes) | "clipmap" (mesh scenes)
    pub mode: String,
    pub clip_voxel: Option<f32>,
    pub clip_levels: Option<usize>,
    pub mesh_voxel: Option<f32>,
    /// analytic scenes: baked SDF voxel (m), overriding the scene's `sdf_voxel` (`--sdf-voxel`)
    pub sdf_voxel: Option<f32>,
    /// mesh movers only evaluated directly (`--sdf-movers direct`)
    pub movers_direct: bool,
}

/// `root` = the repository root (mesh paths, assets/..., are relative to it).
/// For mesh scenes this also sets `scene.bounds` from the mesh when the scene leaves it empty (size 0).
/// `analytic` = `--sdf analytic` (no bake, analytic scenes only); default is baked.
pub fn create_sdf(scene: &mut Scene, root: &Path, o: &SdfOpts) -> SdfProvider {
    let analytic = o.mode == "analytic";
    let Some(spec) = scene.mesh.clone() else {
        if o.mode == "clipmap" {
            println!("sdf: clipmap mode needs a mesh scene; using baked");
        }
        if analytic {
            println!("sdf: analytic");
            return SdfProvider {
                wgsl: "sdf_analytic.wgsl",
                sdf: Box::new(scene.sdf),
                baked: None,
                mesh_mats: vec![],
                raster: None,
                fields: None,
                mover_sdfs: vec![],
                voxel: None,
            };
        }
        // voxel: 160 along the scene bounds' longest axis unless set. The domain only sets the baked extent: it is
        // snapped outward to the voxel lattice anchored at the bounds' corner, so the voxels sit where they would in a
        // bake of the bounds alone.
        let h = o.sdf_voxel.or(scene.sdf_voxel).unwrap_or(scene.bounds.size.max_element() / 160.0);
        let b = geometry_domain(scene.sdf, &scene.bounds, scene.probes.s0);
        let past = surfaces_past_bounds(&scene.sdf, &scene.bounds, scene.probes.s0);
        if past > 0.0 {
            println!("WARNING: {}: surfaces past the probe bounds on {:.1}% of the bounds faces' cells (no probes there)", scene.key, 100.0 * past);
        }
        let o0 = scene.bounds.min;
        let lo = o0 + ((b.min - o0) / h).floor() * h;
        let hi = o0 + ((b.min + b.size - o0) / h).ceil() * h;
        let (min, h, dims) = crate::bake::make_grid(lo, hi - lo, 160, Some(h));
        println!("SDF bake (analytic, on the GPU): {}x{}x{} voxels (h = {h:.3} m)", dims[0], dims[1], dims[2]);
        let dims = dims.map(|d| d as u32);
        // no voxel data: the GPU bakes scene_static into the volumes (solver.rs bake_static)
        let baked = BakedGpu { dims, dist: vec![], mat: vec![], min, h, ext: Vec3::from_array(dims.map(|d| d as f32)) * h };
        let mut p = SdfProvider {
            wgsl: "sdf_baked.wgsl",
            sdf: Box::new(scene.sdf),
            baked: Some(baked),
            mesh_mats: vec![],
            raster: None,
            fields: None,
            mover_sdfs: vec![],
            voxel: Some(h),
        };
        if o.mode == "hybrid" {
            println!("sdf: hybrid (baked far, exact scene_static within 2 voxels)");
            p.wgsl = "sdf_hybrid.wgsl";
        }
        return p;
    };
    let path = root.join(spec.path);
    let xf = Mat4::from_translation(spec.offset) * Mat4::from_scale(Vec3::splat(spec.scale));
    let mesh = load_gltf(&path, xf, spec.emissive_scale).unwrap_or_else(|e| panic!("loading mesh scene: {e}"));
    let (lo, hi) = mesh.aabb();
    println!("mesh bounds: min {lo:?} max {hi:?}");
    if scene.bounds.size.min_element() <= 0.0 {
        // mesh AABB + 5 cm
        let pad = Vec3::splat(0.05);
        scene.bounds = Bounds { min: lo - pad, size: hi - lo + 2.0 * pad };
    }
    let (blo, bhi) = (scene.bounds.min, scene.bounds.min + scene.bounds.size);
    let mut outside: Vec<Vec3> = spec.outside.iter().map(|p| Vec3::from_array(*p)).collect();
    outside.push(scene.camera.target);
    outside.extend(scene.camera.eye);
    let mesh_mats: Vec<[f32; 8]> = mesh
        .materials
        .iter()
        .map(|m: &MeshMaterial| {
            [m.albedo.x, m.albedo.y, m.albedo.z, m.rough, m.emission.x, m.emission.y, m.emission.z, m.metal]
        })
        .collect();
    if std::env::var("MESH_MATS").is_ok() {
        for (i, m) in mesh.materials.iter().enumerate() {
            println!("mat {i:>3} {:<28} alb {:.3?} rough {:.3} metal {:.3}", m.name, m.albedo.to_array(), m.rough, m.metal);
        }
    }
    let raster = Some(crate::raster::RasterData::from_mesh(&mesh));
    if o.mode == "clipmap" {
        let mut p = clipmap_provider(scene, &mesh, &outside, o);
        p.mesh_mats = mesh_mats;
        p.raster = raster;
        return p;
    }
    let vol: Arc<Volume> = Arc::new(bake(&mesh, blo, bhi, spec.sdf_res, &outside));
    if std::env::var("SDF_SHADOW").is_ok() {
        shadow_map(&vol);
    }
    let h = vol.h;
    let mut p = baked_provider(vol, mesh_mats);
    p.raster = raster;
    // mesh movers: their own fields, evaluated directly by sdf_mesh_movers()
    if scene.movers.iter().any(|m| m.mesh.is_some()) {
        let mut lib = FieldLib::default();
        let mv = add_mesh_movers(&mut lib, scene, o.mesh_voxel.unwrap_or(h / 2.0));
        let lib = Arc::new(lib);
        p.mover_sdfs = mover_sdfs(&lib, &mv);
        p.fields = Some(FieldsInit { lib, clip: None, movers: mv.into_iter().map(|m| m.0).collect() });
    }
    p
}

/// Mesh movers: one field each (single bake, h grows instead of chunking), dynamic instances first.
/// Returns (mover state, mover index, local bounds).
fn add_mesh_movers(lib: &mut FieldLib, scene: &Scene, ht: f32) -> Vec<(MeshMover, usize, Bounds)> {
    // one field per distinct mesh fn (movers sharing a mesh share the field)
    let idx: Vec<usize> = scene.movers.iter().enumerate().filter(|(_, m)| m.mesh.is_some()).map(|(i, _)| i).take(crate::clipmap::MAXMV).collect();
    let mut uniq: Vec<(usize, usize)> = vec![]; // (mesh fn address, first mover)
    for &i in &idx {
        let key = scene.movers[i].mesh.unwrap() as usize;
        if !uniq.iter().any(|u| u.0 == key) {
            uniq.push((key, i));
        }
    }
    let mut ext = vec![];
    let srcs = uniq
        .iter()
        .map(|&(_, i)| {
            let mut s = (scene.movers[i].mesh.unwrap())();
            let (lo, hi) = s.positions.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
            ext.push((lo, hi));
            // field material = first mover's id (direct eval uses each mover's own id; clip ids use the field's)
            s.tri_mat.iter_mut().for_each(|m| *m = scene.movers[i].mat as u16);
            let h = ht.min((ht / 4.0).max((hi - lo).max_element() / 24.0));
            (s, h, vec![], true)
        })
        .collect();
    let fields = lib.add_meshes(srcs);
    idx.iter()
        .map(|&i| {
            let m = &scene.movers[i];
            let u = uniq.iter().position(|u| u.0 == m.mesh.unwrap() as usize).unwrap();
            let (f, (lo, hi)) = (fields[u], ext[u]);
            let inst = lib.add_instance(f, bevy::math::Mat3::IDENTITY, Vec3::ZERO, true);
            (MeshMover::new(f, inst, m.mat, m.pose), i, Bounds { min: lo, size: hi - lo })
        })
        .collect()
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

/// Bake domain of an analytic scene: the bounding box of its finite geometry plus BAKE_MARGIN level-0 cells, so
/// openings and outer walls past the scene bounds are baked as they are rather than sealed (outside the volume solid
/// stays solid). Surface cells (level-0 cells within reach of a surface) are counted per layer along each axis over a
/// search box around the bounds; an infinite part (a ground plane, a solid that goes on) adds the same count to
/// every layer, so the geometry spans the layers whose count exceeds that of the search box's outermost layer. The
/// search box doubles its padding until the geometry stays clear of its faces.
pub fn geometry_domain(sdf: fn(Vec3) -> f32, bounds: &Bounds, s0: f32) -> Bounds {
    use rayon::prelude::*;
    const BAKE_MARGIN: f32 = 8.0;
    const BLOCK: usize = 16;
    let reach = s0 * 0.87;
    let mut pad = (bounds.size.max_element() / 8.0 / s0).ceil().max(4.0) as usize;
    loop {
        let lo = bounds.min - Vec3::splat(pad as f32 * s0);
        let n: [usize; 3] = std::array::from_fn(|a| (bounds.size[a] / s0).ceil() as usize + 2 * pad);
        let zero = || [vec![0u64; n[0]], vec![0u64; n[1]], vec![0u64; n[2]]];
        let cell = |x: usize, y: usize, z: usize| lo + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * s0;
        // Octree descent from blocks of BLOCK³ cells: a box of cells whose centre is farther from any surface than
        // reach plus the distance to its farthest cell centre has no surface cell (1-Lipschitz) and is skipped;
        // otherwise it is split in eight, down to single cells. Only cells near a surface are evaluated.
        fn visit(r: [Range<usize>; 3], c: &mut [Vec<u64>; 3], at: &dyn Fn(usize, usize, usize) -> Vec3, sdf: fn(Vec3) -> f32, reach: f32, s0: f32) {
            let (c0, c1) = (at(r[0].start, r[1].start, r[2].start), at(r[0].end - 1, r[1].end - 1, r[2].end - 1));
            let d = sdf((c0 + c1) * 0.5).abs();
            if r.iter().all(|r| r.len() == 1) {
                if d < reach {
                    c[0][r[0].start] += 1;
                    c[1][r[1].start] += 1;
                    c[2][r[2].start] += 1;
                }
                return;
            }
            if d >= reach + (c1 - c0).length() * 0.5 + 1e-3 * s0 {
                return;
            }
            let halves = r.clone().map(|r| {
                let m = r.start + r.len().div_ceil(2);
                [r.start..m, m..r.end]
            });
            for k in 0..8 {
                let sub: [Range<usize>; 3] = std::array::from_fn(|a| halves[a][(k >> a) & 1].clone());
                if sub.iter().all(|r| !r.is_empty()) {
                    visit(sub, c, at, sdf, reach, s0);
                }
            }
        }
        let nb: [usize; 3] = std::array::from_fn(|a| n[a].div_ceil(BLOCK));
        let counts = (0..nb[0] * nb[1] * nb[2])
            .into_par_iter()
            .fold(zero, |mut c, b| {
                let b = [b % nb[0], (b / nb[0]) % nb[1], b / (nb[0] * nb[1])];
                visit(std::array::from_fn(|a| b[a] * BLOCK..((b[a] + 1) * BLOCK).min(n[a])), &mut c, &cell, sdf, reach, s0);
                c
            })
            .reduce(zero, |mut a, b| {
                for (u, v) in a.iter_mut().zip(b) {
                    u.iter_mut().zip(v).for_each(|(p, q)| *p += q);
                }
                a
            });
        // per axis: first and last layer with more surface cells than the outermost layer on that side
        let span: [Option<(usize, usize)>; 3] = std::array::from_fn(|a| {
            let c = &counts[a];
            let first = c.iter().position(|&k| k > c[0])?;
            let last = c.iter().rposition(|&k| k > c[n[a] - 1])?;
            Some((first, last))
        });
        let clear = span.iter().zip(n).all(|(sp, na)| sp.is_none_or(|(f, l)| f > 1 && l + 2 < na));
        if !clear && (pad as f32 * s0) < 4.0 * bounds.size.max_element() {
            pad *= 2;
            continue;
        }
        let m = BAKE_MARGIN * s0;
        let (mut min, mut max) = (bounds.min, bounds.min + bounds.size);
        for a in 0..3 {
            // an axis with no finite geometry keeps the bounds
            if let Some((f, l)) = span[a] {
                min[a] = lo[a] + f as f32 * s0 - m;
                max[a] = lo[a] + (l + 1) as f32 * s0 + m;
            }
        }
        println!("bake domain (geometry): min {min:?} max {max:?}");
        return Bounds { min, size: max - min };
    }
}

/// Clipmap mode.
fn clipmap_provider(scene: &Scene, mesh: &crate::mesh::TriMesh, outside: &[Vec3], o: &SdfOpts) -> SdfProvider {
    let t0 = bevy::platform::time::Instant::now();
    let b = scene.bounds;
    let ext = b.size.max_element();
    let h0 = o.clip_voxel.or(scene.mesh.as_ref().and_then(|m| m.clip_voxel)).unwrap_or((ext / 512.0).max(0.01));
    let ht = o.mesh_voxel.unwrap_or(h0);
    let nl = o.clip_levels.unwrap_or_else(|| {
        let mut nl = 1;
        while nl < 8 && (CLIP_N / 2) as f32 * h0 * 2f32.powi(nl as i32 - 1) < ext {
            nl += 1;
        }
        nl
    });
    let mut lib = FieldLib::default();
    let mv = add_mesh_movers(&mut lib, scene, ht);
    let t_mv = t0.elapsed().as_secs_f64() * 1e3;
    // static parts (parts sharing a glTF mesh + scale share one field)
    let whole = [crate::mesh::MeshPart { name: "mesh".into(), mesh: usize::MAX, tri0: 0, n_tri: mesh.indices.len(), matrix: Mat4::IDENTITY }];
    let parts = if mesh.parts.is_empty() { &whole[..] } else { &mesh.parts[..] };
    let mut keys: std::collections::HashMap<(usize, [i64; 3]), usize> = Default::default();
    let mut srcs = vec![];
    let mut inst_of: Vec<(usize, bevy::math::Mat3, Vec3)> = vec![]; // (src index, R, t)
    let mut part_tris = 0;
    for part in parts {
        let (r, t, sc) = decompose(part.matrix).unwrap_or((bevy::math::Mat3::IDENTITY, Vec3::ZERO, Vec3::ONE));
        let key = (part.mesh != usize::MAX).then(|| (part.mesh, sc.to_array().map(|v| (v * 1e5).round() as i64)));
        let si = match key.and_then(|k| keys.get(&k).copied()) {
            Some(si) => si,
            None => {
                // local copy of the part's triangles: R^T (p - t)
                let rt = r.transpose();
                let mut remap = std::collections::HashMap::new();
                let mut pos = vec![];
                let mut idx = vec![];
                for k in part.tri0..part.tri0 + part.n_tri {
                    idx.push(mesh.indices[k].map(|i| {
                        *remap.entry(i).or_insert_with(|| {
                            pos.push(rt * (mesh.positions[i as usize] - t));
                            (pos.len() - 1) as u32
                        })
                    }));
                }
                let (lo, hi) = pos.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
                let h = ht.min((ht / 4.0).max((hi - lo).max_element() / 24.0));
                let src = MeshSrc { name: part.name.clone(), positions: pos, indices: idx, tri_mat: mesh.tri_mat[part.tri0..part.tri0 + part.n_tri].to_vec() };
                srcs.push((src, h, outside.iter().map(|p| rt * (*p - t)).collect(), false));
                part_tris += part.n_tri;
                if let Some(k) = key {
                    keys.insert(k, srcs.len() - 1);
                }
                srcs.len() - 1
            }
        };
        inst_of.push((si, r, t));
    }
    let n_src = srcs.len();
    let fields = lib.add_meshes(srcs);
    for (si, r, t) in inst_of.iter() {
        if fields[*si] != usize::MAX {
            lib.add_instance(fields[*si], *r, *t, false);
        }
    }
    let t_fields = t0.elapsed().as_secs_f64() * 1e3 - t_mv;
    let lib = Arc::new(lib);
    let cpu = CpuInstanceSdf::new(lib.clone(), b.min, b.size);
    let (gpu_mb, cpu_mb) = lib.mem_mb();
    let clip_mb = (CLIP_N * CLIP_N * (CLIP_N + 1)) as f32 * nl as f32 * 4.0 / 1048576.0;
    println!(
        "SDF clipmap: voxel {h0} m, mesh voxel {ht} m, {nl} levels (extent {:.1} m .. {:.1} m), {} parts -> {} fields ({} chunked),          {} instances, {} mesh movers, {} bakes ({:.0} M dense voxels), {} tris, {} bricks; GPU {:.1} MB (clip {clip_mb:.1}, fields {gpu_mb:.1}),          CPU {cpu_mb:.1} MB; movers {t_mv:.0} ms, fields {t_fields:.0} ms",
        h0 * CLIP_N as f32,
        h0 * CLIP_N as f32 * 2f32.powi(nl as i32 - 1),
        parts.len(),
        n_src,
        lib.fields.iter().filter(|f| f.chunks > 1).count(),
        lib.instances.len(),
        mv.len(),
        lib.bakes,
        lib.dense_voxels as f64 / 1e6,
        part_tris,
        lib.n_bricks,
        clip_mb + gpu_mb,
    );
    let cam0 = scene.camera.eye.unwrap_or(scene.camera.target);
    let mover_sdfs = mover_sdfs(&lib, &mv);
    SdfProvider {
        wgsl: "sdf_clip.wgsl",
        sdf: Box::new(move |p| cpu.eval(p)),
        baked: None,
        mesh_mats: vec![],
        raster: None,
        fields: Some(FieldsInit {
            lib,
            clip: Some(ClipCfg { h0, levels: nl, movers_in_clip: !o.movers_direct, cam0 }),
            movers: mv.into_iter().map(|m| m.0).collect(),
        }),
        mover_sdfs,
        voxel: Some(h0),
    }
}

fn baked_provider(vol: Arc<Volume>, mesh_mats: Vec<[f32; 8]>) -> SdfProvider {
    let baked = BakedGpu {
        dims: vol.dims.map(|d| d as u32),
        dist: vol.dist.iter().map(|&d| half::f16::from_f32(d)).collect(),
        mat: vol.mat.iter().map(|&m| m as u32).collect(),
        min: vol.min,
        h: vol.h,
        ext: vol.ext(),
    };
    let v = vol.clone();
    SdfProvider {
        wgsl: "sdf_baked.wgsl",
        sdf: Box::new(move |p| v.sample(p)),
        baked: Some(baked),
        mesh_mats,
        raster: None,
        fields: None,
        mover_sdfs: vec![],
        voxel: Some(vol.h),
    }
}

/// Debug (env SDF_SHADOW): ASCII map of sun visibility on the +z gallery wall of Sponza, marched on the CPU field
/// like soft_shadow (hard version), plus the sample trail of the first lit ray.
fn shadow_map(vol: &Volume) {
    let sun = Vec3::new(0.12, 0.84, -0.53).normalize();
    let mut first = None;
    println!("grid min {:?} h {}", vol.min, vol.h);
    for yi in (0..12).rev() {
        let y = 3.2 + yi as f32 * 0.3;
        let mut line = String::new();
        for xi in 0..60 {
            let x = -14.0 + xi as f32 * 0.25;
            // find wall: march +z from z = 2.9
            let mut p = Vec3::new(x, y, 2.9);
            let mut ok = false;
            for _ in 0..200 {
                let d = vol.sample(p);
                if d < 0.002 { ok = true; break; }
                p.z += d.max(0.002);
                if p.z > 9.0 { break; }
            }
            if !ok { line.push(' '); continue; }
            let ro = p + Vec3::new(0.0, 0.0, -1.0) * 0.057;
            let mut t = 0.01;
            let mut lit = false;
            let mut trail = vec![];
            let mut res: f32 = 1.0;
            for _ in 0..128 {
                let q = ro + sun * t;
                let d = vol.sample(q);
                trail.push((t, d));
                if d < 0.001 { break; }
                res = res.min(d / (0.02 * t));
                t += d.clamp(0.002, 0.5);
                if t >= 30.0 { lit = true; break; }
            }
            let v = if lit { res * res * (3.0 - 2.0 * res) } else { 0.0 };
            if lit && first.is_none() && (y - 3.8).abs() < 0.05 && x > -7.0 { first = Some((ro, trail.clone())); }
            line.push(if v > 0.3 { '#' } else if v > 0.1 { '+' } else if v > 0.02 { '-' } else { '.' });
        }
        println!("y {y:.1} |{line}|");
    }
    if let Some((ro, trail)) = first {
        println!("first lit ray from {ro:?}");
        for (t, d) in trail.iter().filter(|(_, d)| *d < 0.15) {
            println!("   t {t:.3} p {:?} d {d:+.4}", ro + sun * *t);
        }
    }
}

