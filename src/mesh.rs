//! Minimal glTF 2.0 loader -> flat world-space triangle soup + per-material averages.
//!
//! Per glTF material:
//!   albedo   = baseColorFactor.rgb × mean colour of baseColorTexture (sRGB-decoded, over its opaque pixels)
//!   emission = emissiveFactor × average emissiveTexture × KHR_materials_emissive_strength (× emissive_scale)
//!   rough    = roughnessFactor × average G of metallicRoughnessTexture; metal = metallicFactor (default 1) × average B
//! Only the nodes of one glTF scene are read (`pick_scene`). Nodes targeted by an animation (with their subtrees)
//! are left out: they are the scene's movers.
//! Triangles of BLEND materials with alpha < 0.5 or transmission > 0.5 (glass, water) are dropped.

use bevy::math::{Mat4, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct MeshMaterial {
    pub name: String,
    pub albedo: Vec3,
    pub emission: Vec3,
    pub rough: f32,
    pub metal: f32,
    /// raster data (viewer G-buffer): linear baseColorFactor, base-colour image index, TEXCOORD set,
    /// alpha cutoff (MASK: alphaCutoff, BLEND: 0.5, OPAQUE: -1)
    pub base_color: [f32; 4],
    pub base_tex: Option<usize>,
    pub tex_coord: u32,
    pub alpha_cut: f32,
}

/// One glTF node with a mesh: triangles [tri0, tri0 + n_tri) of the flattened arrays, world matrix.
/// Nodes that share a glTF mesh share `mesh` (per-mesh SDF fields are shared between them).
#[derive(Clone, Debug)]
pub struct MeshPart {
    pub name: String,
    pub mesh: usize,
    pub tri0: usize,
    pub n_tri: usize,
    pub matrix: Mat4,
}

pub struct TriMesh {
    pub positions: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
    pub tri_mat: Vec<u16>,
    pub materials: Vec<MeshMaterial>,
    /// raster data: world normals per vertex (zero = absent), base-colour UVs per vertex
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    /// encoded bytes of every image used as a base-colour texture (index = glTF image index)
    pub images: HashMap<usize, Vec<u8>>,
    /// per glTF node with triangles (empty for procedural meshes)
    pub parts: Vec<MeshPart>,
}

impl TriMesh {
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in &self.positions {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        (lo, hi)
    }
}

pub fn srgb(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Linear value to an 8-bit sRGB code.
pub fn srgb_encode(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Average colour of an image over all its pixels (alpha < 0.5 skipped), optionally sRGB-decoded: the mean albedo of
/// a base-colour texture, in linear values (what the GI uses for the textured material).
fn average_image(bytes: &[u8], srgb_decode: bool) -> Option<[f32; 3]> {
    let img = image::load_from_memory(bytes).ok()?.to_rgba8();
    let lut: Vec<f64> = (0..256).map(|x| if srgb_decode { srgb(x as f32 / 255.0) as f64 } else { x as f64 / 255.0 }).collect();
    let (mut r, mut g, mut b, mut w) = (0.0, 0.0, 0.0, 0.0);
    for px in img.pixels() {
        if px[3] < 128 {
            continue;
        }
        r += lut[px[0] as usize];
        g += lut[px[1] as usize];
        b += lut[px[2] as usize];
        w += 1.0;
    }
    Some(if w > 0.0 { [(r / w) as f32, (g / w) as f32, (b / w) as f32] } else { [0.0; 3] })
}

/// The glTF scene named `name` (a scene spec's `#<name>`, scenes::split_spec), else the file's default scene, else its
/// first.
pub fn pick_scene<'a>(doc: &'a gltf::Document, name: Option<&str>) -> Result<gltf::Scene<'a>, String> {
    match name {
        Some(n) => doc.scenes().find(|s| s.name() == Some(n)).ok_or_else(|| format!("glTF: no scene named {n:?}")),
        None => doc.default_scene().or_else(|| doc.scenes().next()).ok_or_else(|| "glTF: no scene".to_string()),
    }
}

/// The nodes of the glTF scene `scene` (pick_scene); `emissive_scale` multiplies every material's emission.
pub fn load_gltf(path: &Path, scene: Option<&str>, transform: Mat4, emissive_scale: f32) -> Result<TriMesh, String> {
    let t0 = bevy::platform::time::Instant::now();
    let raw = crate::assets::read(path)?;
    let gltf = gltf::Gltf::from_slice(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    // buffers through crate::assets (fetched over HTTP on the web); data: URIs via the gltf crate
    let buffers: Vec<Vec<u8>> = gltf
        .document
        .buffers()
        .map(|b| match b.source() {
            gltf::buffer::Source::Bin => gltf.blob.clone().ok_or_else(|| "glb without BIN chunk".to_string()),
            gltf::buffer::Source::Uri(u) if u.starts_with("data:") => {
                gltf::import_buffers(&gltf.document, None, gltf.blob.clone()).map_err(|e| e.to_string()).map(|v| v[b.index()].0.clone())
            }
            gltf::buffer::Source::Uri(u) => crate::assets::read(&base.join(percent_decode(u))),
        })
        .collect::<Result<_, _>>()?;
    let doc = &gltf.document;

    // Average every texture that a material uses (decoded once, in parallel).
    let mut wanted: HashMap<(usize, bool), ()> = HashMap::new();
    for m in doc.materials() {
        let pbr = m.pbr_metallic_roughness();
        if let Some(t) = pbr.base_color_texture() {
            wanted.insert((t.texture().source().index(), true), ());
        }
        if let Some(t) = pbr.metallic_roughness_texture() {
            wanted.insert((t.texture().source().index(), false), ());
        }
        if let Some(t) = m.emissive_texture() {
            wanted.insert((t.texture().source().index(), true), ());
        }
    }
    let images: Vec<_> = doc.images().collect();
    let read_image = |i: usize| -> Option<Vec<u8>> {
        Some(match images[i].source() {
            gltf::image::Source::View { view, .. } => {
                let b = &buffers[view.buffer().index()];
                b[view.offset()..view.offset() + view.length()].to_vec()
            }
            gltf::image::Source::Uri { uri, .. } => {
                let p: PathBuf = base.join(percent_decode(uri));
                crate::assets::read(&p).map_err(|e| eprintln!("glTF: can't read {e}")).ok()?
            }
        })
    };
    let avgs: HashMap<(usize, bool), [f32; 3]> = wanted
        .into_keys()
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter_map(|(i, s)| average_image(&read_image(i)?, s).map(|a| ((i, s), a)))
        .collect();
    let base_imgs: Vec<usize> = {
        let mut v: Vec<usize> = doc
            .materials()
            .filter_map(|m| m.pbr_metallic_roughness().base_color_texture().map(|t| t.texture().source().index()))
            .collect();
        v.sort();
        v.dedup();
        v
    };
    let image_bytes: HashMap<usize, Vec<u8>> = base_imgs.into_par_iter().filter_map(|i| Some((i, read_image(i)?))).collect();

    let mut skip = Vec::new();
    let mut materials: Vec<MeshMaterial> = doc
        .materials()
        .map(|m| {
            let pbr = m.pbr_metallic_roughness();
            let f = pbr.base_color_factor();
            let transmission = m.transmission().map_or(0.0, |t| t.transmission_factor());
            skip.push((m.alpha_mode() == gltf::material::AlphaMode::Blend && f[3] < 0.5) || transmission > 0.5);
            let mut albedo = Vec3::new(f[0], f[1], f[2]);
            let mut rough = pbr.roughness_factor();
            let mut metal = pbr.metallic_factor();
            let mut emission = Vec3::from_array(m.emissive_factor()) * m.emissive_strength().unwrap_or(1.0) * emissive_scale;
            let tex = |t: Option<usize>, s: bool| t.and_then(|i| avgs.get(&(i, s))).map(|a| Vec3::from_array(*a));
            if let Some(a) = tex(pbr.base_color_texture().map(|t| t.texture().source().index()), true) {
                albedo *= a;
            }
            if let Some(a) = tex(pbr.metallic_roughness_texture().map(|t| t.texture().source().index()), false) {
                rough *= a.y;
                metal *= a.z;
            }
            if emission.max_element() > 0.0 {
                if let Some(a) = tex(m.emissive_texture().map(|t| t.texture().source().index()), true) {
                    emission *= a;
                }
            }
            let bct = pbr.base_color_texture();
            let alpha_cut = match m.alpha_mode() {
                gltf::material::AlphaMode::Mask => m.alpha_cutoff().unwrap_or(0.5),
                gltf::material::AlphaMode::Blend => 0.5,
                gltf::material::AlphaMode::Opaque => -1.0,
            };
            MeshMaterial {
                name: m.name().unwrap_or("mat").to_string(),
                albedo,
                emission,
                rough: rough.clamp(0.02, 1.0),
                metal,
                base_color: f,
                base_tex: bct.as_ref().map(|t| t.texture().source().index()),
                tex_coord: bct.as_ref().map_or(0, |t| t.tex_coord()),
                alpha_cut,
            }
        })
        .collect();
    let def_mat = materials.len() as u16;
    materials.push(MeshMaterial {
        name: "default".into(),
        albedo: Vec3::splat(0.8),
        emission: Vec3::ZERO,
        rough: 1.0,
        metal: 0.0,
        base_color: [0.8, 0.8, 0.8, 1.0],
        base_tex: None,
        tex_coord: 0,
        alpha_cut: -1.0,
    });

    let mut out = TriMesh {
        positions: vec![],
        indices: vec![],
        tri_mat: vec![],
        materials,
        normals: vec![],
        uvs: vec![],
        images: image_bytes,
        parts: vec![],
    };
    let mut skipped = 0usize;
    fn visit(
        node: gltf::Node,
        parent: Mat4,
        buffers: &[Vec<u8>],
        skip: &[bool],
        animated: &[bool],
        def_mat: u16,
        out: &mut TriMesh,
        skipped: &mut usize,
    ) {
        if animated[node.index()] {
            return;
        }
        let m = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        // skinned meshes are posed by their joints (scenes/gltf_scene.rs), not static geometry
        if let Some(mesh) = node.mesh().filter(|_| node.skin().is_none()) {
            let name = node.name().or(mesh.name()).map_or_else(|| format!("mesh{}", mesh.index()), str::to_string);
            out.parts.push(MeshPart { name, mesh: mesh.index(), tri0: out.indices.len(), n_tri: 0, matrix: m });
            let flip = m.determinant() < 0.0;
            for prim in mesh.primitives() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let mi = prim.material().index();
                let reader = prim.reader(|b| Some(&buffers[b.index()][..]));
                let Some(pos) = reader.read_positions() else { continue };
                let base = out.positions.len() as u32;
                let nv = pos.len() as u32;
                let idx: Vec<u32> = match reader.read_indices() {
                    Some(i) => i.into_u32().collect(),
                    None => (0..nv).collect(),
                };
                if mi.is_some_and(|i| skip[i]) {
                    *skipped += idx.len() / 3;
                    continue;
                }
                out.positions.extend(pos.map(|p| m.transform_point3(Vec3::from_array(p))));
                let nm = m.inverse().transpose();
                match reader.read_normals() {
                    Some(ns) => out.normals.extend(ns.map(|n| nm.transform_vector3(Vec3::from_array(n)).normalize_or_zero())),
                    None => out.normals.extend((0..nv).map(|_| Vec3::ZERO)),
                }
                let set = mi.map_or(0, |i| out.materials[i].tex_coord);
                match reader.read_tex_coords(set) {
                    Some(uv) => out.uvs.extend(uv.into_f32()),
                    None => out.uvs.extend((0..nv).map(|_| [0.0, 0.0])),
                }
                let mat = mi.map_or(def_mat, |i| i as u16);
                for t in idx.chunks_exact(3) {
                    let (a, b, c) = (base + t[0], base + t[1], base + t[2]);
                    out.indices.push(if flip { [a, c, b] } else { [a, b, c] });
                    out.tri_mat.push(mat);
                }
                out.parts.last_mut().unwrap().n_tri += idx.len() / 3;
            }
        }
        for c in node.children() {
            visit(c, m, buffers, skip, animated, def_mat, out, skipped);
        }
    }
    let scene = pick_scene(doc, scene)?;
    // animated nodes (and what hangs below them) and skinned meshes are movers, not static geometry
    let mut animated = vec![false; doc.nodes().len()];
    for a in doc.animations() {
        for c in a.channels() {
            animated[c.target().node().index()] = true;
        }
    }
    for n in scene.nodes() {
        visit(n, transform, &buffers, &skip, &animated, def_mat, &mut out, &mut skipped);
    }
    out.parts.retain(|p| p.n_tri > 0);
    println!(
        "glTF {}: {} tris, {} verts, {} materials, {} transparent tris skipped, {:.0} ms",
        path.display(),
        out.indices.len(),
        out.positions.len(),
        out.materials.len(),
        skipped,
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(out)
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() + 0 && i + 2 <= b.len() - 1 {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
