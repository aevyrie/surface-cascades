//! Minimal glTF 2.0 loader -> flat world-space triangle soup + per-material averages.
//!
//! Per glTF material:
//!   albedo   = baseColorFactor.rgb × mean colour of baseColorTexture (sRGB-decoded, over its opaque texels)
//!   emission = emissiveFactor × mean emissiveTexture × KHR_materials_emissive_strength (× emissive_scale)
//!   rough    = roughnessFactor × mean G of metallicRoughnessTexture; metal = metallicFactor (default 1) × mean B
//! A texture's mean is over the surface that wears it (texture_means): the texels under the UVs of the material's
//! triangles, each triangle weighted by its area (an atlas holds many materials' parts, each its own mean).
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
    /// per vertex, its position in its glTF mesh's own frame (before the node transforms): per-mesh fields are baked
    /// from these (sdf.rs), so a mesh's field is the same wherever its nodes place it
    pub local: Vec<Vec3>,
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

/// A material's textures that take a mean: base colour, metallic-roughness, emission.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Role {
    Base,
    MetalRough,
    Emission,
}

/// A decoded image: rgba8 texels, rows top first.
struct Texels {
    w: usize,
    h: usize,
    px: Vec<[u8; 4]>,
}

/// Texel coordinate i of a wrapped texture coordinate (glTF samplers: repeat by default).
fn wrap(x: f32, n: usize, mode: gltf::texture::WrappingMode) -> usize {
    let t = x * n as f32;
    let i = t.floor() as i64;
    let n = n as i64;
    (match mode {
        gltf::texture::WrappingMode::ClampToEdge => i.clamp(0, n - 1),
        gltf::texture::WrappingMode::Repeat => i.rem_euclid(n),
        gltf::texture::WrappingMode::MirroredRepeat => {
            let m = i.rem_euclid(2 * n);
            if m < n { m } else { 2 * n - 1 - m }
        }
    }) as usize
}

/// Per material and Role, the mean of its texture over the surface that wears it, in linear values (sRGB-decoded
/// for base colour and emission): every triangle of every mesh primitive of the material, weighted by its area (in
/// its mesh's frame), sampled at a grid of points over its UV triangle (about one per texel it covers, k x k for k up to MAX_K, the
/// grid folded onto the triangle's barycentric half), each point the texel under it. Base-colour texels with alpha
/// under 0.5 are cut out of the surface and left out. A material whose triangles cover no texel (none in the file)
/// has no mean, and takes its factors alone.
fn texture_means(doc: &gltf::Document, buffers: &[Vec<u8>], decoded: &HashMap<usize, Texels>) -> HashMap<(usize, Role), [f32; 3]> {
    const MAX_K: usize = 16;
    let lut_s: Vec<f64> = (0..256).map(|x| srgb(x as f32 / 255.0) as f64).collect();
    let lut_l: Vec<f64> = (0..256).map(|x| x as f64 / 255.0).collect();
    // the textured roles of a material: role, texture, TEXCOORD set
    fn roles<'a>(m: &gltf::Material<'a>) -> Vec<(Role, gltf::Texture<'a>, u32)> {
        let pbr = m.pbr_metallic_roughness();
        let mut v = vec![];
        if let Some(t) = pbr.base_color_texture() {
            v.push((Role::Base, t.texture(), t.tex_coord()));
        }
        if let Some(t) = pbr.metallic_roughness_texture() {
            v.push((Role::MetalRough, t.texture(), t.tex_coord()));
        }
        if let Some(t) = m.emissive_texture() {
            v.push((Role::Emission, t.texture(), t.tex_coord()));
        }
        v
    }
    let prims: Vec<gltf::Primitive> = doc.meshes().flat_map(|m| m.primitives()).filter(|p| p.mode() == gltf::mesh::Mode::Triangles).collect();
    let sums: HashMap<(usize, Role), [f64; 4]> = prims
        .par_iter()
        .map(|prim| {
            let mut acc: HashMap<(usize, Role), [f64; 4]> = HashMap::new();
            let Some(mi) = prim.material().index() else { return acc };
            let reader = prim.reader(|b| Some(&buffers[b.index()][..]));
            let Some(pos) = reader.read_positions().map(|p| p.collect::<Vec<_>>()) else { return acc };
            let idx: Vec<u32> = reader.read_indices().map_or_else(|| (0..pos.len() as u32).collect(), |i| i.into_u32().collect());
            for (role, tex, set) in roles(&prim.material()) {
                let Some(img) = decoded.get(&tex.source().index()) else { continue };
                let uv: Vec<[f32; 2]> = reader.read_tex_coords(set).map_or_else(|| vec![[0.0; 2]; pos.len()], |u| u.into_f32().collect());
                let smp = tex.sampler();
                let (ws, wt) = (smp.wrap_s(), smp.wrap_t());
                let lut = if role == Role::MetalRough { &lut_l } else { &lut_s };
                let a = acc.entry((mi, role)).or_insert([0.0; 4]);
                for t in idx.chunks_exact(3) {
                    let [p0, p1, p2] = [0, 1, 2].map(|j| Vec3::from_array(pos[t[j] as usize]));
                    let area = 0.5 * (p1 - p0).cross(p2 - p0).length() as f64;
                    if !(area > 0.0) {
                        continue;
                    }
                    let [u0, u1, u2] = [0, 1, 2].map(|j| uv[t[j] as usize]);
                    let (e1, e2) = ([u1[0] - u0[0], u1[1] - u0[1]], [u2[0] - u0[0], u2[1] - u0[1]]);
                    let texels = 0.5 * (e1[0] * e2[1] - e1[1] * e2[0]).abs() * (img.w * img.h) as f32;
                    // k x k points over the unit square folded onto the triangle (half of it): k² >= 2 x its texels
                    let k = ((2.0 * texels).sqrt().ceil() as usize).clamp(1, MAX_K);
                    let (mut c, mut n) = ([0.0f64; 3], 0usize);
                    for i in 0..k {
                        for j in 0..k {
                            let (mut s, mut r) = ((i as f32 + 0.5) / k as f32, (j as f32 + 0.5) / k as f32);
                            if s + r > 1.0 {
                                (s, r) = (1.0 - s, 1.0 - r);
                            }
                            let (x, y) = (u0[0] + s * e1[0] + r * e2[0], u0[1] + s * e1[1] + r * e2[1]);
                            let px = img.px[wrap(y, img.h, wt) * img.w + wrap(x, img.w, ws)];
                            if role == Role::Base && px[3] < 128 {
                                continue;
                            }
                            for ch in 0..3 {
                                c[ch] += lut[px[ch] as usize];
                            }
                            n += 1;
                        }
                    }
                    // the triangle's share: its area times the share of its points on the surface (alpha cut-outs)
                    if n > 0 {
                        let w = area / (k * k) as f64;
                        for ch in 0..3 {
                            a[ch] += w * c[ch];
                        }
                        a[3] += w * n as f64;
                    }
                }
            }
            acc
        })
        .reduce(HashMap::new, |mut x, y| {
            for (k, v) in y {
                let e = x.entry(k).or_insert([0.0; 4]);
                for c in 0..4 {
                    e[c] += v[c];
                }
            }
            x
        });
    sums.into_iter().filter(|(_, v)| v[3] > 0.0).map(|(k, v)| (k, [(v[0] / v[3]) as f32, (v[1] / v[3]) as f32, (v[2] / v[3]) as f32])).collect()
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
    // every image a material takes a mean of, decoded once (in parallel), and the means (texture_means)
    let mut used: Vec<usize> = doc
        .materials()
        .flat_map(|m| {
            let pbr = m.pbr_metallic_roughness();
            [pbr.base_color_texture().map(|t| t.texture()), pbr.metallic_roughness_texture().map(|t| t.texture()), m.emissive_texture().map(|t| t.texture())]
        })
        .flatten()
        .map(|t| t.source().index())
        .collect();
    used.sort();
    used.dedup();
    let decoded: HashMap<usize, Texels> = used
        .into_par_iter()
        .filter_map(|i| {
            let img = image::load_from_memory(&read_image(i)?).ok()?.to_rgba8();
            let (w, h) = (img.width() as usize, img.height() as usize);
            Some((i, Texels { w, h, px: img.pixels().map(|p| p.0).collect() }))
        })
        .collect();
    let means = texture_means(doc, &buffers, &decoded);
    drop(decoded);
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
        .enumerate()
        .map(|(mi, m)| {
            let pbr = m.pbr_metallic_roughness();
            let f = pbr.base_color_factor();
            let transmission = m.transmission().map_or(0.0, |t| t.transmission_factor());
            skip.push((m.alpha_mode() == gltf::material::AlphaMode::Blend && f[3] < 0.5) || transmission > 0.5);
            let mut albedo = Vec3::new(f[0], f[1], f[2]);
            let mut rough = pbr.roughness_factor();
            let mut metal = pbr.metallic_factor();
            let mut emission = Vec3::from_array(m.emissive_factor()) * m.emissive_strength().unwrap_or(1.0) * emissive_scale;
            let mean = |r: Role| means.get(&(mi, r)).map(|a| Vec3::from_array(*a));
            if let Some(a) = mean(Role::Base) {
                albedo *= a;
            }
            if let Some(a) = mean(Role::MetalRough) {
                rough *= a.y;
                metal *= a.z;
            }
            if let Some(a) = mean(Role::Emission) {
                emission *= a;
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
        local: vec![],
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
                let pos: Vec<Vec3> = pos.map(Vec3::from_array).collect();
                out.positions.extend(pos.iter().map(|&p| m.transform_point3(p)));
                out.local.extend(pos);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A glb of two triangles sharing one 2x1 atlas (a red texel, a blue one): the first wears the red half as its
    /// base colour, the second the blue half as its emission. Each material's mean is its own half's colour.
    #[test]
    fn texture_means_cover_the_worn_texels() {
        let mut png = vec![];
        let img = image::RgbaImage::from_raw(2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255]).unwrap();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let pos = f32s(&[0., 0., 0., 1., 0., 0., 0., 1., 0.]);
        let uv_red = f32s(&[0.1, 0.1, 0.4, 0.1, 0.1, 0.9]);
        let uv_blue = f32s(&[0.6, 0.1, 0.9, 0.1, 0.6, 0.9]);
        let mut bin = [pos.clone(), uv_red.clone(), uv_blue.clone(), png.clone()].concat();
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let (np, nu) = (pos.len(), uv_red.len());
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0, "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0}, {"mesh": 1}],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]},
                {"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 2}, "material": 1}]}],
            "materials": [
                {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                {"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0]}, "emissiveFactor": [1.0, 1.0, 1.0],
                 "emissiveTexture": {"index": 0}}],
            "textures": [{"source": 0}], "images": [{"bufferView": 3, "mimeType": "image/png"}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": np},
                {"buffer": 0, "byteOffset": np, "byteLength": nu},
                {"buffer": 0, "byteOffset": np + nu, "byteLength": nu},
                {"buffer": 0, "byteOffset": np + 2 * nu, "byteLength": png.len()}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}]
        });
        let mut js = serde_json::to_vec(&json).unwrap();
        while js.len() % 4 != 0 {
            js.push(b' ');
        }
        let total = 12 + 8 + js.len() + 8 + bin.len();
        let mut glb = vec![];
        for w in [0x46546C67u32, 2, total as u32, js.len() as u32, 0x4E4F534A] {
            glb.extend(w.to_le_bytes());
        }
        glb.extend(&js);
        for w in [bin.len() as u32, 0x004E4942] {
            glb.extend(w.to_le_bytes());
        }
        glb.extend(&bin);
        let path = std::env::temp_dir().join(format!("texture_means_{}.glb", std::process::id()));
        std::fs::write(&path, &glb).unwrap();
        let m = load_gltf(&path, None, Mat4::IDENTITY, 1.0).unwrap();
        std::fs::remove_file(&path).ok();
        assert!((m.materials[0].albedo - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5, "{:?}", m.materials[0].albedo);
        assert!((m.materials[1].emission - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-5, "{:?}", m.materials[1].emission);
        assert!((m.materials[1].albedo - Vec3::splat(0.5)).length() < 1e-5);
    }
}
