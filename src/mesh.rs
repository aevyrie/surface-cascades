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

use crate::job::{in_slices, Pace};
use crate::texture::{Images, Texture};
use bevy::math::{Mat4, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct MeshMaterial {
    pub name: String,
    pub albedo: Vec3,
    pub emission: Vec3,
    /// the way all of its emission leaves, where it leaves one way alone (`TriMesh::find_facing`); else zero
    pub facing: Vec3,
    pub rough: f32,
    pub metal: f32,
    /// clear coat over the whole (KHR_materials_clearcoat): how much of it there is, and its roughness
    pub coat: f32,
    pub coat_rough: f32,
    /// how much of a dielectric's reflection it has (KHR_materials_specular's factor; 1 where the file names none)
    pub spec: f32,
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
    /// the base-colour textures (index = glTF image index): the levels of their mip chains, and their smallest alpha
    pub textures: HashMap<usize, (usize, f32)>,
    pub images: Images,
    /// per glTF node with triangles (empty for procedural meshes)
    pub parts: Vec<MeshPart>,
    /// the hash of the glTF file and the version of what finds the textures' means (None: images beside the file)
    pub file: Option<blake3::Hash>,
}

impl TriMesh {
    /// Sets the materials' `facing`: a glow whose triangles all lie one way up, each of their edges shared with another
    /// triangle of its part, covers one side of a solid (a lamp's underside), and none of its light leaves the other way.
    /// A sheet with an open edge glows both ways.
    fn find_facing(&mut self) {
        // per material: the sum of its triangles' normals by area, their area, whether every edge is shared
        let mut sums = vec![(Vec3::ZERO, 0.0f32, true); self.materials.len()];
        let glows = |t: usize| self.materials[self.tri_mat[t] as usize].emission != Vec3::ZERO;
        let at = |i: u32| (self.positions[i as usize] * 1e4).round().as_ivec3();
        for part in &self.parts {
            let tris = part.tri0..part.tri0 + part.n_tri;
            if !tris.clone().any(glows) {
                continue;
            }
            let edges = |t: usize| {
                let c = self.indices[t].map(at);
                [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])].map(|(a, b)| if a.to_array() <= b.to_array() { (a, b) } else { (b, a) })
            };
            let mut shared: HashMap<_, u32> = HashMap::new();
            for t in tris.clone() {
                edges(t).into_iter().for_each(|e| *shared.entry(e).or_default() += 1);
            }
            for t in tris.filter(|&t| glows(t)) {
                let [a, b, c] = self.indices[t].map(|i| self.positions[i as usize]);
                let n = 0.5 * (b - a).cross(c - a);
                let s = &mut sums[self.tri_mat[t] as usize];
                *s = (s.0 + n, s.1 + n.length(), s.2 && edges(t).iter().all(|e| shared[e] > 1));
            }
        }
        for (m, (n, area, closed)) in self.materials.iter_mut().zip(sums) {
            m.facing = if closed && area > 0.0 && n.length() > 0.9999 * area { n.normalize() } else { Vec3::ZERO };
        }
    }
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

/// A material's row of the shaders' table: three vec4.
pub type MatRow = [f32; 12];
/// Whose a material's glow is, a row's last number (common.wgsl `mesh_glow`): 0 the surface's own, which rays take, or
/// that of the small glowing solids (lights.rs) or of the direct lights.
pub const GLOW_SOLIDS: f32 = 1.0;
pub const GLOW_DIRECT: f32 = 2.0;

impl MeshMaterial {
    /// Its row of the shaders' table (common.wgsl `table_material`): albedo, roughness, emission, metal, facing, whose its
    /// glow is (GLOW_*; set by solver.rs build_init). The coat, its roughness and the specular factor are packed into the
    /// roughness and the metal (`pack`).
    pub fn row(&self) -> MatRow {
        let (a, e, f) = (self.albedo, self.emission, self.facing);
        let [rough, metal] = Self::pack([self.rough, self.metal, self.coat, self.coat_rough, self.spec]);
        [a.x, a.y, a.z, rough, e.x, e.y, e.z, metal, f.x, f.y, f.z, 0.0]
    }
    /// A row's packed roughness and metal, of (roughness, metal, coat, coat roughness, specular factor): the coat and its
    /// roughness, in 255ths, are added twice over to the roughness and to the metal, which are at most 1, and what the
    /// factor lacks of 1, in 64ths, 512 times to the metal. Packed values have no mean: take them apart first (`unpack`).
    pub fn pack([rough, metal, coat, coat_rough, spec]: [f32; 5]) -> [f32; 2] {
        let add = |x: f32| if coat > 0.0 { 2.0 * (x * 255.0).round() } else { 0.0 };
        [rough + add(coat.max(1.0 / 255.0)), metal + add(coat_rough) + 512.0 * ((1.0 - spec) * 64.0).round()]
    }
    /// (roughness, metal, coat, coat roughness, specular factor) of a row; without a coat its roughness is 0.
    pub fn unpack(row: &MatRow) -> [f32; 5] {
        let [c, m] = [row[3], row[7]].map(|x| (x * 0.5).floor());
        let dull = (m / 256.0).floor();
        [row[3] - 2.0 * c, row[7] - 2.0 * m, c / 255.0, (m - 256.0 * dull) / 255.0, 1.0 - dull / 64.0]
    }
    /// Whether a row is a coated material's.
    pub fn coated(row: &MatRow) -> bool {
        row[3] >= 2.0
    }
}

/// A material's textures that take a mean: base colour, metallic-roughness, emission.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
enum Role {
    Base,
    MetalRough,
    Emission,
}

/// What a scene's build reads of its textures, which the web page has stored with the scene's fields (stored.rs): it then
/// builds while they decode.
#[derive(Clone, Debug, Default, PartialEq)]
struct Facts {
    /// texture_means, by material and Role
    means: Vec<((usize, Role), [f32; 3])>,
    /// `TriMesh::textures`, by image
    textures: Vec<(usize, usize, f32)>,
}

/// `Facts` and the version of what finds them (texture_means, `Texture::decode`): any change to what they give changes it.
const FACTS: &str = "texture facts 1";

impl Facts {
    /// Words: the number of means, then each mean's material, role and colour, then each texture's image, levels and alpha.
    fn bytes(&self) -> Vec<u8> {
        let means = self.means.iter().flat_map(|((m, r), c)| [*m as u32, *r as u32].into_iter().chain(c.map(f32::to_bits)));
        let textures = self.textures.iter().flat_map(|&(i, n, a)| [i as u32, n as u32, a.to_bits()]);
        std::iter::once(self.means.len() as u32).chain(means).chain(textures).flat_map(u32::to_le_bytes).collect()
    }
    fn from(b: &[u8]) -> Option<Self> {
        let w: Vec<u32> = b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let (&n, w) = w.split_first()?;
        let (means, textures) = w.split_at_checked(5 * n as usize)?;
        let mean = |w: &[u32]| Some(((w[0] as usize, *[Role::Base, Role::MetalRough, Role::Emission].get(w[1] as usize)?), [2, 3, 4].map(|c| f32::from_bits(w[c]))));
        Some(Self {
            means: means.chunks_exact(5).map(mean).collect::<Option<_>>()?,
            textures: textures.chunks_exact(3).map(|w| (w[0] as usize, w[1] as usize, f32::from_bits(w[2]))).collect(),
        })
    }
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
async fn texture_means(doc: &gltf::Document, buffers: &[Vec<u8>], decoded: &HashMap<usize, Texture>, pace: &Pace) -> HashMap<(usize, Role), [f32; 3]> {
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
    // the weighted sums of one primitive's triangles, and their weight
    let prim_sums = async |prim: &gltf::Primitive, pace: &Pace| {
        let mut acc: Vec<((usize, Role), [f64; 4])> = vec![];
        let Some(mi) = prim.material().index() else { return acc };
        let reader = prim.reader(|b| Some(&buffers[b.index()][..]));
        let Some(pos) = reader.read_positions().map(|p| p.collect::<Vec<_>>()) else { return acc };
        let idx: Vec<u32> = reader.read_indices().map_or_else(|| (0..pos.len() as u32).collect(), |i| i.into_u32().collect());
        for (role, tex, set) in roles(&prim.material()) {
            let Some(img) = decoded.get(&tex.source().index()) else { continue };
            let px = img.texels();
            let uv: Vec<[f32; 2]> = reader.read_tex_coords(set).map_or_else(|| vec![[0.0; 2]; pos.len()], |u| u.into_f32().collect());
            let smp = tex.sampler();
            let (ws, wt) = (smp.wrap_s(), smp.wrap_t());
            let lut = if role == Role::MetalRough { &lut_l } else { &lut_s };
            acc.push(((mi, role), [0.0; 4]));
            let a = &mut acc.last_mut().unwrap().1;
            for (n, t) in idx.chunks_exact(3).enumerate() {
                if n % 256 == 0 {
                    pace.tick().await;
                }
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
                        let px = px[wrap(y, img.h, wt) * img.w + wrap(x, img.w, ws)];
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
    };
    let of_prims: Vec<Vec<((usize, Role), [f64; 4])>> = if pace.sliced() {
        let mut v = vec![];
        for p in &prims {
            v.push(prim_sums(p, pace).await);
        }
        v
    } else {
        prims.par_iter().map(|p| crate::job::now(prim_sums(p, &Pace::free()))).collect()
    };
    let mut sums: HashMap<(usize, Role), [f64; 4]> = HashMap::new();
    for (k, v) in of_prims.into_iter().flatten() {
        let e = sums.entry(k).or_insert([0.0; 4]);
        for c in 0..4 {
            e[c] += v[c];
        }
    }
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

/// The nodes of the glTF scene `scene` (pick_scene); `emissive_scale` multiplies every material's emission. `pause` is
/// awaited between slices of the work.
pub async fn load_gltf(path: &Path, scene: Option<&str>, transform: Mat4, emissive_scale: f32, pause: &impl AsyncFn()) -> Result<TriMesh, String> {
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
    pause().await;
    let doc = &gltf.document;

    let mut images = Images::new(doc, base, buffers);
    // what the facts are found from: the file and the buffers beside it (images beside it have no name)
    let name = if images.embedded() {
        let name = in_slices(pause, async |pace| {
            let mut h = blake3::Hasher::new();
            let beside = doc.buffers().filter(|b| matches!(b.source(), gltf::buffer::Source::Uri(_))).map(|b| &images.buffers[b.index()]);
            for file in std::iter::once(&raw).chain(beside) {
                h.update(&(file.len() as u64).to_le_bytes());
                for part in file.chunks(1 << 20) {
                    pace.tick().await;
                    h.update(part);
                }
            }
            crate::stored::Name::new(FACTS).hash(&h.finalize())
        });
        Some(name.await)
    } else {
        None
    };
    let file = name.as_ref().map(crate::stored::Name::finish);
    let facts = crate::stored::or(
        "texture facts",
        name,
        async |b| Facts::from(b),
        async || {
            let all = images.all();
            #[cfg(target_arch = "wasm32")]
            images.start(&all);
            images.decode(&all, pause).await;
            let means = in_slices(pause, async |pace| texture_means(doc, &images.buffers, &images.decoded, &pace).await).await;
            let mut f = Facts { means: means.into_iter().collect(), textures: vec![] };
            f.means.sort_by_key(|m| m.0);
            f.textures = images.decoded.iter().filter(|(_, t)| !t.mips.is_empty()).map(|(&i, t)| (i, t.mips.len(), t.alpha_min)).collect();
            f.textures.sort_by_key(|t| t.0);
            f
        },
        |f| f.bytes(),
    )
    .await;
    let textures: HashMap<_, _> = facts.textures.iter().map(|&(i, n, a)| (i, (n, a))).collect();
    images.decoded.retain(|i, _| textures.contains_key(i));
    #[cfg(target_arch = "wasm32")]
    if images.decoded.is_empty() {
        images.start(&facts.textures.iter().map(|t| t.0).collect::<Vec<_>>());
    }
    let means: HashMap<_, _> = facts.means.into_iter().collect();
    in_slices(pause, async |pace| flatten(doc, path, scene, transform, emissive_scale, &means, textures, images, &pace).await).await.map(|m| TriMesh { file, ..m })
}

/// load_gltf's mesh, from the textures' means and what else TriMesh holds of them.
#[allow(clippy::too_many_arguments)]
async fn flatten(
    doc: &gltf::Document,
    path: &Path,
    scene: Option<&str>,
    transform: Mat4,
    emissive_scale: f32,
    means: &HashMap<(usize, Role), [f32; 3]>,
    textures: HashMap<usize, (usize, f32)>,
    images: Images,
    pace: &Pace,
) -> Result<TriMesh, String> {
    let t0 = bevy::platform::time::Instant::now();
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
            let coating = m.extension_value("KHR_materials_clearcoat");
            let of_coat = |k: &str| coating.and_then(|c| c.get(k)?.as_f64()).unwrap_or(0.0) as f32;
            let coat = of_coat("clearcoatFactor").clamp(0.0, 1.0);
            if coat > 0.0 && coating.is_some_and(|c| ["clearcoatTexture", "clearcoatRoughnessTexture", "clearcoatNormalTexture"].iter().any(|t| c.get(t).is_some())) {
                eprintln!("glTF: material {:?}: its clear coat's textures are left out", m.name());
            }
            let specular = m.specular();
            let spec = specular.as_ref().map_or(1.0, |s| s.specular_factor()).clamp(0.0, 1.0);
            if spec > 0.0 && specular.is_some_and(|s| s.specular_texture().is_some() || s.specular_color_texture().is_some() || s.specular_color_factor() != [1.0; 3]) {
                eprintln!("glTF: material {:?}: its specular colour and textures are left out", m.name());
            }
            let alpha_cut = match m.alpha_mode() {
                gltf::material::AlphaMode::Mask => m.alpha_cutoff().unwrap_or(0.5),
                gltf::material::AlphaMode::Blend => 0.5,
                gltf::material::AlphaMode::Opaque => -1.0,
            };
            MeshMaterial {
                name: m.name().unwrap_or("mat").to_string(),
                albedo,
                emission,
                facing: Vec3::ZERO,
                rough: rough.clamp(0.02, 1.0),
                metal,
                coat,
                coat_rough: of_coat("clearcoatRoughnessFactor").clamp(0.02, 1.0),
                spec,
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
        facing: Vec3::ZERO,
        rough: 1.0,
        metal: 0.0,
        coat: 0.0,
        coat_rough: 0.0,
        spec: 1.0,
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
        textures,
        images,
        parts: vec![],
        file: None,
    };
    let mut skipped = 0usize;
    let scene = pick_scene(doc, scene)?;
    // animated nodes (and what hangs below them) and skinned meshes are movers, not static geometry
    let mut animated = vec![false; doc.nodes().len()];
    for a in doc.animations() {
        for c in a.channels() {
            animated[c.target().node().index()] = true;
        }
    }
    // each node, then its children in order
    let mut todo: Vec<(gltf::Node, Mat4)> = scene.nodes().map(|n| (n, transform)).collect();
    todo.reverse();
    while let Some((node, parent)) = todo.pop() {
        pace.tick().await;
        if animated[node.index()] {
            continue;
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
                let reader = prim.reader(|b| Some(&out.images.buffers[b.index()][..]));
                let Some(pos) = reader.read_positions() else { continue };
                let base = out.positions.len() as u32;
                let nv = pos.len() as u32;
                let idx: Vec<u32> = match reader.read_indices() {
                    Some(i) => i.into_u32().collect(),
                    None => (0..nv).collect(),
                };
                if mi.is_some_and(|i| skip[i]) {
                    skipped += idx.len() / 3;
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
        let at = todo.len();
        todo.extend(node.children().map(|c| (c, m)));
        todo[at..].reverse();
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
    out.find_facing();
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

    /// common.wgsl `table_material` takes a row apart as `row` made it.
    #[test]
    fn a_row_holds_the_coat() {
        for (coat, coat_rough, spec) in [(0.0, 0.5, 1.0), (1.0, 0.04, 1.0), (0.35, 1.0, 0.5), (0.0, 0.5, 0.0)] {
            let m = MeshMaterial { name: String::new(), albedo: Vec3::ONE, emission: Vec3::ZERO, facing: Vec3::ZERO, rough: 0.7029344, metal: 1.0, coat, coat_rough, spec, base_color: [1.0; 4], base_tex: None, tex_coord: 0, alpha_cut: -1.0 };
            let r = m.row();
            let [rough, metal, c, cr, s] = MeshMaterial::unpack(&r);
            assert_eq!(MeshMaterial::coated(&r), coat > 0.0);
            assert!((rough - m.rough).abs() < 4e-5 && metal == m.metal && s == spec);
            assert!(coat == 0.0 && [c, cr] == [0.0; 2] || (c - coat).abs() < 0.002 && (cr - coat_rough).abs() < 0.002);
        }
    }

    /// The Cornell box's matte walls name a specular factor of 0, its metal block none.
    #[test]
    fn a_file_names_its_specular_factor() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/scenes/cornell.glb");
        let mesh = crate::job::now(load_gltf(&path, None, Mat4::IDENTITY, 1.0, &async || ())).unwrap();
        let of = |name: &str| mesh.materials.iter().find(|m| m.name == name).unwrap().spec;
        assert_eq!(of("back"), 0.0);
        assert!(mesh.materials.iter().any(|m| m.spec == 1.0 && m.name != "default"));
    }

    /// A box whose underside glows sends its light down; one that glows all over, or a glowing sheet, no one way.
    #[test]
    fn a_lamps_light_faces_one_way() {
        let corner = |i: u32| Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32 * 0.04, (i >> 2) as f32);
        let faces = [[0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5], [0, 2, 3, 1], [4, 5, 7, 6]];
        let facing = |n: usize, glows: &dyn Fn(usize) -> bool| {
            let dull = MeshMaterial { name: String::new(), albedo: Vec3::ONE, emission: Vec3::ZERO, facing: Vec3::ZERO, rough: 1.0, metal: 0.0, coat: 0.0, coat_rough: 0.0, spec: 1.0, base_color: [1.0; 4], base_tex: None, tex_coord: 0, alpha_cut: -1.0 };
            let lit = MeshMaterial { emission: Vec3::ONE, ..dull.clone() };
            // every face with corners of its own, as exporters write them
            let positions: Vec<Vec3> = faces[..n].iter().flatten().map(|&i| corner(i)).collect();
            let indices: Vec<[u32; 3]> = (0..n as u32).flat_map(|f| [[4 * f, 4 * f + 1, 4 * f + 2], [4 * f, 4 * f + 2, 4 * f + 3]]).collect();
            let mut m = TriMesh {
                local: positions.clone(),
                positions,
                tri_mat: (0..2 * n).map(|t| glows(t / 2) as u16).collect(),
                parts: vec![MeshPart { name: String::new(), mesh: 0, tri0: 0, n_tri: indices.len(), matrix: Mat4::IDENTITY }],
                indices,
                materials: vec![dull, lit],
                normals: vec![],
                uvs: vec![],
                textures: HashMap::new(),
                images: Images::default(), file: None,
            };
            m.find_facing();
            assert_eq!(m.materials[0].facing, Vec3::ZERO);
            m.materials[1].facing
        };
        assert!((facing(6, &|f| f == 0) - Vec3::NEG_Y).length() < 1e-5);
        assert_eq!(facing(6, &|_| true), Vec3::ZERO);
        assert_eq!(facing(1, &|_| true), Vec3::ZERO);
    }

    #[test]
    fn facts_come_back() {
        let f = Facts { means: vec![((0, Role::Base), [0.25, 0.5, 1.0]), ((3, Role::Emission), [0.1, 0.2, 0.3])], textures: vec![(2, 11, 0.0), (5, 7, 1.0)] };
        assert_eq!(Facts::from(&f.bytes()), Some(f));
        assert_eq!(Facts::from(&[9, 0, 0, 0]), None);
    }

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
        let m = crate::job::now(load_gltf(&path, None, Mat4::IDENTITY, 1.0, &async || ())).unwrap();
        std::fs::remove_file(&path).ok();
        assert!((m.materials[0].albedo - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5, "{:?}", m.materials[0].albedo);
        assert!((m.materials[1].emission - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-5, "{:?}", m.materials[1].emission);
        assert!((m.materials[1].albedo - Vec3::splat(0.5)).length() < 1e-5);
    }
}
