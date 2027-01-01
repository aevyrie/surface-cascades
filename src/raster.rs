//! Mesh G-buffer raster: primary visibility for mesh
//! scenes. Vertex pulling from storage buffers; writes world position + material id, normal + valid flag, and
//! textured base colour into three targets (position rgba32f, normal and albedo rgba16f: WebGPU's 32 bytes per sample)
//! that the view pass reads per pixel.
//! Mesh movers are drawn too, from their triangles in their own frame, posed every frame (RasterU.mv): every
//! surface the view shades has the mesh's own position and interpolated normal. Skinned meshes (skin.rs) are drawn
//! last, opaque, by `vs_skin`: linear-blend skinning by the joint matrices of the frame (`set_joints`).
//! Movers and skinned meshes also write their motion since the last frame, from its poses and joint matrices, into a
//! fourth target that temporal antialiasing reads (taa.rs); everything else leaves it at 0.
//! Base-colour textures: kept at their own resolution, in sRGB 2D arrays by size (TEX_BUCKETS buckets: square powers
//! of two from TEX_MIN to TEX_MAX; an image is scaled up to the next one that holds it, larger than the last or
//! than the device allows: scaled down), mipmapped on the CPU in linear values, filtered anisotropically by the shader (raster.wgsl base). A material
//! records its image's bucket and layer. The G-buffer's textured flag (RasterU.opts.x, setting
//! `textures`) says whether primary pixels take the textured base colour or the material's mean albedo.

use crate::fields::MeshSrc;
use crate::gpu_util::*;
use crate::mesh::TriMesh;
use crate::scenes::{Pose, SceneTime};
use crate::texture::{Images, TEX_MAX, TEX_MIN};
use bevy::math::{UVec2, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

/// CPU-side raster payload (built in the main world, uploaded in the render world).
const CLUSTER: u32 = 512;
/// mesh movers drawn (RasterU.mv; raster.wgsl MAXMV)
pub const MAX_MV: usize = 8;
/// base-colour texture buckets (raster.wgsl / reference.wgsl bind one array per bucket): bucket k holds TEX_MIN << k
/// square images
pub const TEX_BUCKETS: usize = (TEX_MAX / TEX_MIN).ilog2() as usize + 1;
/// layers per bucket (WebGPU's default maxTextureArrayLayers); an image that doesn't fit moves to the next bucket down
const TEX_LAYERS: usize = 256;

/// bits of the vertex material word above the material's 16 and the mover's 4
const RANK_SHIFT: u32 = 20;
const MAX_RANK: u32 = 15;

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
    /// material per vertex | (mover + 1) << 16 | the triangle's place in front of those it is coplanar with
    /// (`order_coplanar`) << RANK_SHIFT
    pub vmat: Vec<u32>,
    /// 3 per triangle, in cluster order
    pub index: Vec<u32>,
    /// each static triangle's number in the mesh, until `order_coplanar`
    order: Vec<u32>,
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
    /// base-colour texture arrays per bucket (TEX_BUCKETS): the mip chain of each layer (RGBA8 sRGB); empty until
    /// `fill_textures`
    pub buckets: Vec<Vec<Vec<Vec<u8>>>>,
    /// what fills them: the images, and in the layers' order each one's index, bucket and first mip there
    images: Option<(Images, Vec<(usize, usize, usize)>)>,
    /// the scene's skinned meshes
    pub skin: Option<crate::skin::SkinRaster>,
}

/// Sorts by the low `bits` bits of the keys (.0), equal ones staying in order: a byte at a time, the lowest first.
async fn sort_by_bits(v: &mut Vec<(u32, u32)>, bits: u32, pace: &crate::job::Pace) {
    let mut to = vec![(0, 0); v.len()];
    for shift in (0..bits).step_by(8) {
        let digit = |k: u32| (k >> shift & 255) as usize;
        let mut at = [0usize; 256];
        v.iter().for_each(|e| at[digit(e.0)] += 1);
        let mut sum = 0;
        for a in &mut at {
            sum += std::mem::replace(a, sum);
        }
        for &e in v.iter() {
            let a = &mut at[digit(e.0)];
            to[*a] = e;
            *a += 1;
        }
        std::mem::swap(v, &mut to);
        pace.tick().await;
    }
}

impl RasterData {
    /// `movers`: the mesh movers' triangles in their own frame and their poses (at most MAX_MV); `skin`: the skinned
    /// meshes. Takes the mesh's images, which `fill_textures` decodes.
    pub async fn from_mesh(m: &mut TriMesh, movers: &[(MeshSrc, fn(&SceneTime) -> Pose)], skin: Option<crate::skin::SkinRaster>, pace: &crate::job::Pace) -> Self {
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
        pace.tick().await;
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
        pace.tick().await;
        let tri = m.indices.iter().zip(&m.tri_mat).map(|(t, &mt)| [t[0], t[1], t[2], mt as u32]).collect();

        let mut imgs: Vec<usize> = m.materials.iter().filter_map(|x| x.base_tex).filter(|i| m.textures.contains_key(i)).collect();
        imgs.sort();
        imgs.dedup();
        // image -> (bucket, layer); a full bucket passes the image to the next one down (its chain without the top mip)
        let mut slot_of = std::collections::HashMap::new();
        let mut layers = [0; TEX_BUCKETS];
        let mut from = vec![];
        let mut amin_of = std::collections::HashMap::new();
        for i in &imgs {
            let (levels, amin) = m.textures[i];
            // chain length = log2(size) + 1, and size = TEX_MIN << k
            let size = levels - 1 - TEX_MIN.trailing_zeros() as usize;
            let mut k = size;
            while layers[k] >= TEX_LAYERS && k > 0 {
                k -= 1;
            }
            if layers[k] >= TEX_LAYERS {
                eprintln!("raster: more than {TEX_LAYERS} base-colour textures of {TEX_MIN}² or less; image {i} left out");
                continue;
            }
            amin_of.insert(*i, amin);
            slot_of.insert(*i, (k as f32, layers[k] as f32));
            layers[k] += 1;
            from.push((*i, k, size - k));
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
        let sizes: Vec<String> = layers.iter().enumerate().filter(|b| *b.1 > 0).map(|(k, n)| format!("{}² x {n}", TEX_MIN << k)).collect();
        println!("raster: {} base-colour textures ({}), {:.0} ms", slot_of.len(), sizes.join(", "), t0.elapsed().as_secs_f64() * 1e3);
        // opaque triangles first, alpha-masked last: the opaque draw uses a fragment shader without discard, which keeps
        // early depth / hidden-surface removal on (any discard in the shader turns it off for the whole draw)
        // Within each part, triangles are in Morton order of their centroids and cut into CLUSTER-triangle clusters
        // whose bounds are frustum-culled on the CPU every frame (RasterPass::cull): only visible ranges are drawn.
        let tri: Vec<[u32; 4]> = tri;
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
        pace.tick().await;
        let mut keys: Vec<(u32, u32)> = tri.iter().enumerate().map(|(i, t)| ((masked(t) as u32) << 30 | morton(t), i as u32)).collect();
        pace.tick().await;
        sort_by_bits(&mut keys, 31, pace).await;
        let tri: Vec<[u32; 4]> = keys.iter().map(|&(_, i)| tri[i as usize]).collect();
        let order = keys.into_iter().map(|k| k.1).collect();
        pace.tick().await;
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
        pace.tick().await;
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
        pace.tick().await;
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
        pace.tick().await;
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
        let images = Some((std::mem::take(&mut m.images), from));
        Self { vp, vn, vmat, index, order, mats, buckets: vec![vec![]; TEX_BUCKETS], images, n_opaque, clusters, n_tri, mv_tri, mv_poses, skin }
    }

    /// Decodes the base-colour textures, or takes them from the workers (texture.rs `Images`).
    pub async fn fill_textures(&mut self, pause: &impl AsyncFn()) {
        let Some((mut images, from)) = self.images.take() else { return };
        images.decode(&from.iter().map(|f| f.0).collect::<Vec<_>>(), pause).await;
        for (i, k, first) in from {
            let mut mips = images.decoded.remove(&i).expect("an image that has decoded before").mips;
            self.buckets[k].push(mips.split_off(first));
        }
    }

    /// Gives surfaces at the same place an order, which they have none of by depth: rounding would choose one per pixel
    /// and frame. A triangle's rank (`coplanar_ranks`) goes into its vertices' material words, and raster.wgsl
    /// project_ranked draws it that much nearer. `geometry` (sdf.rs `ClipPlan::hash_geometry`) names the ranks stored
    /// ahead (stored.rs); a page without them draws unranked.
    pub async fn order_coplanar(&mut self, geometry: Option<blake3::Hash>, pause: &impl AsyncFn()) {
        let t0 = bevy::platform::time::Instant::now();
        let order = std::mem::take(&mut self.order);
        let name = match geometry {
            Some(g) => {
                let draws = crate::job::in_slices(pause, async |pace| {
                    let mut h = blake3::Hasher::new();
                    for part in order.chunks(1 << 16) {
                        pace.tick().await;
                        h.update(bytemuck::cast_slice(part));
                    }
                    h.finalize()
                });
                Some(crate::stored::Name::new(RANKS).hash(&g).hash(&draws.await))
            }
            None => None,
        };
        let ranked = crate::stored::or_none("coplanar order", name, async |b| ranked_from(b, order.len()), async || self.ranked(&order), |r| ranked_bytes(r)).await;
        let ranked = ranked.unwrap_or_default();
        // the ranked triangles get vertices of their own
        crate::job::in_slices(pause, async |pace| {
            let mut own = std::collections::HashMap::with_capacity(2 * ranked.len());
            for (k, &(t, rank)) in ranked.iter().enumerate() {
                if k % 1024 == 0 {
                    pace.tick().await;
                }
                for ix in &mut self.index[3 * t as usize..][..3] {
                    let v = *ix as usize;
                    *ix = *own.entry((*ix, rank)).or_insert_with(|| {
                        self.vp.push(self.vp[v]);
                        self.vn.push(self.vn[v]);
                        self.vmat.push(self.vmat[v] | rank << RANK_SHIFT);
                        self.vp.len() as u32 - 1
                    });
                }
            }
        })
        .await;
        let n = ranked.len();
        println!("raster: {n} triangles in front of coplanar ones, {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    }

    /// The triangles of a rank above 0, in the index buffer's order, each with its rank. `order`: their numbers in the
    /// mesh, by which they are ranked.
    fn ranked(&self, order: &[u32]) -> Vec<(u32, u32)> {
        let mut tris = vec![[Vec3::ZERO; 3]; order.len()];
        for (t, &i) in self.index.chunks_exact(3).zip(order) {
            tris[i as usize] = [t[0], t[1], t[2]].map(|v| Vec3::from_slice(&self.vp[v as usize][..3]));
        }
        let ranks = coplanar_ranks(&tris);
        order.iter().enumerate().map(|(t, &i)| (t as u32, ranks[i as usize])).filter(|r| r.1 > 0).collect()
    }
}

/// Triangles to a task of `coplanar_ranks`
const TIE_CHUNK: usize = 4096;
/// How far a surface moves in front of one it is coplanar with, in pixels: twice the 1/256 the rasterizer rounds
/// vertices to, which tilts two triangles' depths apart by as much.
pub const COPLANAR_PX: f32 = 1.0 / 128.0;

/// The stored ranks and the version of the code that computes them. Any change to what `coplanar_ranks` gives for the
/// same triangles, or to `ranked_bytes`, changes it (the test `coplanar_ranks_output` holds a hash of one result, so a
/// change that does not fails).
const RANKS: &str = "coplanar order 1";

/// `RasterData::ranked`'s list for the scene's stored results: per entry the triangles from the one before, and its
/// rank in the low 4 bits, 7 bits to a byte.
fn ranked_bytes(ranked: &[(u32, u32)]) -> Vec<u8> {
    let (mut out, mut last) = (vec![], 0);
    for &(t, rank) in ranked {
        let mut v = (t - last) as u64 * 16 + rank as u64;
        while v > 127 {
            out.push(v as u8 | 128);
            v >>= 7;
        }
        out.push(v as u8);
        last = t;
    }
    out
}

/// The list, of `n` triangles, from its bytes; None if they aren't one's.
fn ranked_from(b: &[u8], n: usize) -> Option<Vec<(u32, u32)>> {
    let (mut out, mut t, mut v, mut shift) = (vec![], 0u64, 0u64, 0);
    for &x in b {
        v |= ((x & 127) as u64) << shift;
        shift += 7;
        if x < 128 {
            t += v >> 4;
            if t >= n as u64 || v & 15 == 0 {
                return None;
            }
            out.push((t as u32, v as u32 & 15));
            (v, shift) = (0, 0);
        } else if shift > 35 {
            return None;
        }
    }
    (shift == 0).then_some(out)
}

/// Each triangle's rank among those it overlaps in one plane: 0, or one more than the highest of the earlier triangles
/// there, so the later one is in front. Coplanar: within 8 roundings of the largest coordinate.
/// A triangle enters the cells its bounds touch in the plane across its normal's largest axis, by its plane's height
/// at the cell's centre; coplanar triangles of a cell meet at one height (or next to a step of it, hence both).
fn coplanar_ranks(tris: &[[Vec3; 3]]) -> Vec<u32> {
    let ext = tris.iter().flatten().fold(0f32, |a, p| a.max(p.abs().max_element()));
    let tol = (8.0 * f32::EPSILON * ext).max(1e-6);
    let step = 16.0 * tol;
    let cell = (ext / 64.0).max(1e-3);
    let at = |i: u32| tris[i as usize];
    let across = |v: Vec3, ax: usize| Vec2::new(v[(ax + 1) % 3], v[(ax + 2) % 3]);
    // (without SSE4.1, f32::floor is a call)
    let floor = |x: f32| {
        let i = x as i32;
        i - (x < i as f32) as i32
    };
    // (cell and height, triangle | axis << 30)
    let mut faces: Vec<(u64, u32)> = (0..tris.len().div_ceil(TIE_CHUNK))
        .into_par_iter()
        .map(|c| {
            let mut out = Vec::with_capacity(2 * TIE_CHUNK);
            for i in (c * TIE_CHUNK) as u32..((c + 1) * TIE_CHUNK).min(tris.len()) as u32 {
                let p = at(i);
                let n = (p[1] - p[0]).cross(p[2] - p[0]);
                let a = n.abs();
                let m = a.max_element();
                if !(m > 0.0) {
                    continue;
                }
                // across a 45 degree face rounding may choose either axis: the lower one until the other is clearly larger
                let ax = if a.x >= 0.999 * m { 0 } else if a.y >= 0.999 * m { 1 } else { 2 };
                let q = p.map(|p| across(p, ax));
                let (lo, hi) = (q[0].min(q[1]).min(q[2]) / cell, q[0].max(q[1]).max(q[2]) / cell);
                let slope = across(n, ax) / n[ax];
                for y in floor(lo.y)..=floor(hi.y) {
                    for x in floor(lo.x)..=floor(hi.x) {
                        let c = (Vec2::new(x as f32, y as f32) + 0.5) * cell;
                        let h = (p[0][ax] - slope.dot(c - q[0])) / step;
                        let k = floor(h);
                        let f = h - k as f32;
                        let key = |k: i32| [x, y, k, ax as i32].iter().fold(0u64, |h, &v| (h ^ v as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29));
                        out.push((key(k), i | (ax as u32) << 30));
                        if f < 0.125 {
                            out.push((key(k - 1), i | (ax as u32) << 30));
                        } else if f > 0.875 {
                            out.push((key(k + 1), i | (ax as u32) << 30));
                        }
                    }
                }
            }
            out
        })
        .flatten_iter()
        .collect();
    faces.par_sort_unstable();
    // the overlapping pairs (later, earlier)
    let mut pairs: Vec<(u32, u32)> = faces
        .par_chunk_by(|a, b| a.0 == b.0)
        .flat_map_iter(|g| {
            let mut out = vec![];
            if g.len() == 1 {
                return out;
            }
            let ax = (g[0].1 >> 30) as usize;
            // each triangle's bounds across the axis
            let g: Vec<(u32, Vec2, Vec2)> = g
                .iter()
                .map(|&(_, i)| {
                    let i = i & 0x3fff_ffff;
                    let q = at(i).map(|p| across(p, ax));
                    (i, q[0].min(q[1]).min(q[2]) + 4.0 * tol, q[0].max(q[1]).max(q[2]))
                })
                .collect();
            for (k, &(j, lo, hi)) in g.iter().enumerate().skip(1) {
                for &(i, l, h) in &g[..k] {
                    if l.x >= hi.x || lo.x >= h.x || l.y >= hi.y || lo.y >= h.y {
                        continue;
                    }
                    let (a, b) = (at(i), at(j));
                    if !overlap(a.map(|p| across(p, ax)), b.map(|p| across(p, ax)), 4.0 * tol) {
                        continue;
                    }
                    // the larger one's plane is the surer
                    let (na, nb) = ((a[1] - a[0]).cross(a[2] - a[0]), (b[1] - b[0]).cross(b[2] - b[0]));
                    let (s, l, n) = if na.length_squared() < nb.length_squared() { (a, b, nb) } else { (b, a, na) };
                    let n = n.normalize_or_zero();
                    if s.iter().all(|&p| (p - l[0]).dot(n).abs() <= tol) {
                        out.push((j, i));
                    }
                }
            }
            out
        })
        .collect();
    pairs.par_sort_unstable();
    let mut rank = vec![0u32; tris.len()];
    for (j, i) in pairs {
        rank[j as usize] = rank[j as usize].max((rank[i as usize] + 1).min(MAX_RANK));
    }
    rank
}

/// Whether two triangles of a plane share an area: no edge of either has the other within `e` of its outer side.
fn overlap(a: [Vec2; 3], b: [Vec2; 3], e: f32) -> bool {
    let apart = |a: &[Vec2; 3], b: &[Vec2; 3]| {
        let s = (a[1] - a[0]).perp_dot(a[2] - a[0]).signum();
        (0..3).any(|k| {
            let d = (a[(k + 1) % 3] - a[k]).normalize_or_zero();
            b.iter().all(|&p| s * d.perp_dot(p - a[k]) <= e)
        })
    };
    !apart(&a, &b) && !apart(&b, &a)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RasterU {
    /// w: tan_h
    pub eye: [f32; 4],
    pub rt: [f32; 4],
    pub up: [f32; 4],
    pub fw: [f32; 4],
    /// tan_h, aspect, near, -
    pub proj: [f32; 4],
    /// xy: TAA sample offset in normalized device coordinates
    pub jit: [f32; 4],
    /// x: base-colour textures on (1) or off (0: the G-buffer holds no textured albedo, primary pixels take the
    /// material's mean); yz: the image's size in pixels
    pub opts: [f32; 4],
    /// the last frame's eye, rt, up, fw
    pub prev_cam: [[f32; 4]; 4],
    /// per mover: world-from-local rows (rotation | translation); all zero while it is off
    pub mv: [[f32; 4]; 3 * MAX_MV],
    /// the same in the last frame
    pub prev_mv: [[f32; 4]; 3 * MAX_MV],
}

/// distance along the pixel's ray; normal, material id + 1 (0: no surface; half floats hold ids below 2048 exactly);
/// albedo + textured flag (in sRGB, as the base-colour textures are stored); the surface's own motion since the last
/// frame, in pixels of its image
pub const GBUF_FORMATS: [wgpu::TextureFormat; 4] =
    [wgpu::TextureFormat::R32Float, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Rg16Float];

/// The kinds of triangles in the index buffer, each drawn by a pipeline of its own: label, vertex and fragment entry
/// points. The pipelines outlive the scene (shaders.rs `Pipe`), so which of them a scene has is not part of any.
const KINDS: [(&str, &str, &str); 4] =
    [("raster opaque", "vs", "fs_opaque"), ("raster masked", "vs", "fs"), ("raster movers", "vs_mover", "fs_moving_opaque"), ("raster masked movers", "vs_mover", "fs_moving")];

pub struct RasterPass {
    /// by `KINDS`; None where the scene has no such triangles
    pipes: [Option<Pipe<wgpu::RenderPipeline>>; 4],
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
    /// cull()'s visible clusters, in one number each to sort by: alpha-masked, distance band, index
    seen: Vec<u64>,
    /// base-colour texture arrays per bucket (shared with the path-traced reference)
    pub base_tex: Vec<wgpu::TextureView>,
    /// skinned meshes: vertices drawn (3 per triangle), the joints' boxes (SkinRaster::boxes), whether the camera may see
    /// one (cull()); skinning matrices, pipeline
    skin_n: u32,
    skin_boxes: Vec<(usize, Vec3, Vec3)>,
    skin_seen: bool,
    /// this frame's matrices, then the last one's
    joints: wgpu::Buffer,
    last_joints: Vec<[f32; 16]>,
    /// the joints' world transforms they are of (SceneTime::joints)
    last_pose: Vec<bevy::math::Mat4>,
    /// where each mover is
    steps: [crate::state::Steps; MAX_MV],
    /// the last frame's uniforms
    last: Option<RasterU>,
    skin_pipe: Option<Pipe<wgpu::RenderPipeline>>,
    /// the materials (RasterData::mats) and their buffer
    mats: Vec<[f32; 8]>,
    mats_buf: wgpu::Buffer,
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
    let max = device.limits().max_texture_dimension_2d;
    let mut bytes = 0usize;
    let mut sizes = vec![];
    let views = buckets
        .iter()
        .enumerate()
        .map(|(k, layers)| {
            let skip = (TEX_MIN << k).trailing_zeros().saturating_sub(max.max(1).ilog2()) as usize;
            let (s, nl, mips) = if layers.is_empty() { (1, 1, 1) } else { ((TEX_MIN << k) >> skip, layers.len() as u32, (layers[0].len() - skip) as u32) };
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("base colour array"),
                size: wgpu::Extent3d { width: s, height: s, depth_or_array_layers: nl },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let write = |layer: usize, mip: usize, texels: &[u8]| {
                let w = s >> mip;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                    texels,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: None },
                    wgpu::Extent3d { width: w, height: w, depth_or_array_layers: 1 },
                );
            };
            if layers.is_empty() {
                write(0, 0, &[255; 4]);
            } else {
                for (i, l) in layers.iter().enumerate() {
                    for (k, m) in l[skip..].iter().enumerate() {
                        write(i, k, m);
                        bytes += m.len();
                    }
                }
                sizes.push(format!("{s}² x {nl}"));
            }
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
    pub views: [wgpu::TextureView; 4],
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
            views: [mk("gbuf dist", GBUF_FORMATS[0]), mk("gbuf nrm", GBUF_FORMATS[1]), mk("gbuf alb", GBUF_FORMATS[2]), mk("gbuf motion", GBUF_FORMATS[3])],
            depth: mk("gbuf depth", wgpu::TextureFormat::Depth32Float),
        }
    }
}

fn raster_src() -> String {
    format!("{}\n{}", src("camera.wgsl"), src("raster.wgsl"))
}

impl RasterPass {
    /// Draws material `id` in the plain albedo `rgb`, without its texture (None: as the scene has it).
    pub fn paint(&self, uploads: &mut crate::gpu_util::Uploads, id: usize, rgb: Option<[f32; 3]>) {
        let Some(&(mut m)) = self.mats.get(id) else { return };
        if let Some(c) = rgb {
            m[..3].copy_from_slice(&c);
            m[4] = -1.0;
        }
        uploads.write_buffer(&self.mats_buf, id as u64 * 32, bytemuck::cast_slice(&m));
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, d: &RasterData) -> Self {
        assert!(d.mats.len() < 2048, "the G-buffer holds material ids below 2048 (GBUF_FORMATS)");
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
        let joints = storage_init(device, "raster joints", &vec![bevy::math::Mat4::IDENTITY.to_cols_array(); 2 * sk.joints.max(1)][..]);
        let tvs = upload_buckets(device, queue, &d.buckets);
        let samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("base colour"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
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
        let pipe = |label: &'static str, vs: &'static str, fs: &'static str| {
            let mk = mk_pipe.clone();
            Pipe::new(device, label, raster_src, move |device, module| mk(device, module, label, vs, fs))
        };
        let skin_pipe = d.skin.is_some().then(|| pipe("raster skin", "vs_skin", "fs_moving_opaque"));
        let drawn = [d.n_opaque > 0, d.n_tri > d.n_opaque, d.mv_tri[0] > d.n_tri, d.mv_tri[1] > d.mv_tri[0]];
        let pipes = std::array::from_fn(|i| drawn[i].then(|| pipe(KINDS[i].0, KINDS[i].1, KINDS[i].2)));
        let all = vec![(0, d.n_tri)];
        Self {
            pipes,
            bg,
            mats: d.mats.clone(),
            mats_buf: mats,
            u,
            ib,
            n_tri: d.n_tri,
            n_opaque: d.n_opaque,
            mv_tri: d.mv_tri,
            mv_poses: d.mv_poses.clone(),
            clusters: d.clusters.clone(),
            draw: all,
            seen: vec![],
            base_tex: tvs,
            skin_n: sk.idx.len() as u32,
            skin_boxes: sk.boxes(),
            skin_seen: true,
            joints,
            last_joints: vec![],
            last_pose: vec![],
            steps: Default::default(),
            last: None,
            skin_pipe,
        }
    }

    /// The skinning matrices at time t (joint world × inverse bind, gltf_scene::skin_matrices).
    pub fn set_joints(&mut self, uploads: &mut crate::gpu_util::Uploads, t: &SceneTime) {
        if self.skin_n > 0 {
            let a: Vec<[f32; 16]> = crate::scenes::gltf_scene::skin_matrices(t).iter().map(|m| m.to_cols_array()).collect();
            let last = if self.last_joints.len() == a.len() { &self.last_joints } else { &a };
            uploads.write_buffer(&self.joints, 0, bytemuck::cast_slice(&a));
            uploads.write_buffer(&self.joints, self.joints.size() / 2, bytemuck::cast_slice(last));
            self.last_joints = a;
            self.last_pose.clone_from(&t.joints);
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

    /// Whether a mover or a skinned mesh moves between the last frame drawn and time t.
    pub fn moves(&self, t: &SceneTime) -> bool {
        self.last.is_some_and(|l| l.mv != self.mover_rows(t)) || self.skin_n > 0 && self.last_pose != t.joints
    }

    /// This frame's uniforms, with the last frame's camera and poses (its own in the first frame). A mover that was off
    /// then, or that its clip put elsewhere by starting over (`loops`: FrameState::loops), has not moved.
    pub fn set_uniforms(&mut self, uploads: &mut crate::gpu_util::Uploads, mut u: RasterU, loops: u32) {
        let last = self.last.replace(u).unwrap_or(u);
        u.prev_cam = [last.eye, last.rt, last.up, last.fw];
        u.prev_mv = last.mv;
        for ((p, m), s) in u.prev_mv.chunks_mut(3).zip(u.mv.chunks(3)).zip(&mut self.steps) {
            let jumps = s.jumps(bevy::math::Vec3::new(m[0][3], m[1][3], m[2][3]), loops);
            if jumps || p.iter().flatten().all(|&x| x == 0.0) {
                p.copy_from_slice(m);
            }
        }
        uploads.write_buffer(&self.u, 0, bytemuck::bytes_of(&u));
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer, g: &GBuffer) {
        // (a pipeline that doesn't build is reported, and nothing is drawn until it does: shaders.rs)
        let pipes = self.pipes.each_ref().map(|p| p.as_ref().map(|p| p.get()));
        if pipes.iter().flatten().any(|p| p.is_none()) {
            return;
        }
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
            color_attachments: &[att(&g.views[0]), att(&g.views[1]), att(&g.views[2]), att(&g.views[3])],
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
        // ranges never straddle n_opaque (clusters don't, and merging stops there)
        let (opaque, masked): (Vec<(u32, u32)>, Vec<(u32, u32)>) = self.draw.iter().partition(|r| r.0 < self.n_opaque);
        let skip = std::env::var("RASTER_SKIP").unwrap_or_default();
        // movers: drawn whole (a few clusters at most), after all static triangles
        let mv_opaque = vec![(self.n_tri, self.mv_tri[0])];
        let mv_masked = vec![(self.mv_tri[0], self.mv_tri[1])];
        for (pipe, (ranges, kind)) in pipes.iter().zip([(opaque, "opaque"), (masked, "masked"), (mv_opaque, "opaque"), (mv_masked, "masked")]) {
            if skip == kind || ranges.iter().all(|&(a, b)| b <= a) {
                continue;
            }
            pass.set_pipeline(pipe.as_ref().and_then(|p| p.as_ref()).expect("a pipeline for each kind of triangle the scene has"));
            for &(a, b) in &ranges {
                if b > a { pass.draw_indexed(3 * a..3 * b, 0, 0..1); }
            }
        }
        if let Some(p) = self.skin_pipe.as_ref().filter(|_| self.skin_seen).and_then(|p| p.get()) {
            pass.set_pipeline(&p);
            pass.draw(0..self.skin_n, 0..1);
        }
    }

    /// Frustum-cull the clusters for this camera (proj = tan_h, aspect) and merge the visible ones into draw ranges, the
    /// nearest first, so that the depth test drops what lies behind them before it is shaded. Distances sort in eight
    /// bands a doubling: clusters next to each other in the index buffer and in one band draw as one range, and every
    /// range costs the CPU. The skinned meshes, at the pose of `set_joints`, are drawn unless all lie outside one plane: a
    /// vertex lies between the places its joints would each put it, so where every joint's box is outside, it is.
    pub fn cull(&mut self, eye: Vec3, rt: Vec3, up: Vec3, fw: Vec3, tan_h: f32, aspect: f32) {
        if std::env::var_os("RASTER_NOCULL").is_some() {
            self.draw = vec![(0, self.n_opaque), (self.n_opaque, self.n_tri)];
            self.skin_seen = true;
            return;
        }
        let (tx, ty) = (tan_h * aspect, tan_h);
        let planes = [(fw * tx - rt).normalize(), (fw * tx + rt).normalize(), (fw * ty - up).normalize(), (fw * ty + up).normalize(), fw];
        self.skin_seen = !outside(&self.skin_boxes, &self.last_joints, eye, &planes);
        self.draw.clear();
        self.seen.clear();
        for (i, c) in self.clusters.iter().enumerate() {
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
            let near = (d.length() - c.radius).max(0.1);
            // (the band: a float's exponent and the first three bits of its fraction)
            self.seen.push(((c.start >= self.n_opaque) as u64) << 63 | ((near.to_bits() >> 20) as u64) << 32 | i as u64);
        }
        self.seen.sort_unstable();
        for &key in &self.seen {
            let c = &self.clusters[key as u32 as usize];
            match self.draw.last_mut() {
                Some(last) if last.1 == c.start && c.start != self.n_opaque => last.1 = c.end,
                _ => self.draw.push((c.start, c.end)),
            }
        }
    }
}

/// Whether the boxes (joint, centre, half size), each at its joint's matrix, all lie outside one of the planes through the eye.
fn outside(boxes: &[(usize, Vec3, Vec3)], joints: &[[f32; 16]], eye: Vec3, planes: &[Vec3]) -> bool {
    planes.iter().any(|n| {
        boxes.iter().all(|&(j, c, h)| {
            let m = bevy::math::Mat4::from_cols_array(&joints[j]);
            let reach = (bevy::math::Mat3::from_mat4(m).transpose() * *n).abs().dot(h);
            n.dot(m.transform_point3(c) - eye) < -reach
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A limb of two joints is outside only where no blend of the places its joints put it is inside.
    #[test]
    fn a_skinned_mesh_is_outside_where_all_its_joints_put_it_outside() {
        use bevy::math::{Mat4, Quat};
        let vertex = |x: f32, w: f32| [[x, 0.0, 0.0, 0.0], [0.0; 4], [0.0, 1.0, 0.0, 0.0], [w, 1.0 - w, 0.0, 0.0], [0.0; 4]];
        let skin = crate::skin::SkinRaster { vtx: [vertex(0.0, 1.0), vertex(1.0, 0.5), vertex(2.0, 0.0)].concat(), idx: vec![0, 1, 2], joints: 2 };
        let boxes = skin.boxes();
        assert_eq!(boxes, [(0, Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0)), (1, Vec3::new(1.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0))]);
        let at = |a: Mat4, b: Mat4| [a.to_cols_array(), b.to_cols_array()];
        let turned = Mat4::from_scale_rotation_translation(Vec3::new(1.0, 3.0, 1.0), Quat::from_rotation_z(1.0), Vec3::new(-5.0, 0.0, 0.0));
        let left = Mat4::from_translation(Vec3::new(-5.0, 0.0, 0.0));
        // (the inside is x > 0)
        for (joints, out) in [(at(left, left), true), (at(left, turned), true), (at(left, Mat4::IDENTITY), false), (at(Mat4::IDENTITY, Mat4::IDENTITY), false)] {
            assert_eq!(outside(&boxes, &joints, Vec3::ZERO, &[Vec3::Y, Vec3::X]), out);
        }
        // a box that reaches across the plane is not outside, and boxes outside different planes are not either
        assert!(!outside(&boxes, &at(Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.0)), left), Vec3::ZERO, &[Vec3::X]));
        assert!(!outside(&boxes, &at(left, Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0))), Vec3::ZERO, &[Vec3::X, -Vec3::X]));
    }

    /// Scenes loaded one after another in one process, with every set of kinds of triangles after every other: each has
    /// a pipeline for just the kinds it draws, that kind's own, compiled once. (wgpu's no-op device: no GPU.)
    #[test]
    fn every_scene_has_the_pipelines_it_draws_with() {
        crate::shaders::tests::init_once();
        let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
        // one triangle of each kind in `set`, by its bits
        let scene = |set: u32| {
            let n = |k: u32| -> u32 { (0..=k).map(|k| set >> k & 1).sum() };
            let index = vec![0; 3 * n(3).max(1) as usize];
            RasterData {
                vp: vec![[0.0; 4]],
                vn: vec![[0.0; 4]],
                vmat: vec![0],
                index,
                order: vec![],
                n_opaque: n(0),
                n_tri: n(1),
                mv_tri: [n(2), n(3)],
                mv_poses: vec![],
                clusters: vec![],
                mats: vec![[0.0; 8]],
                buckets: vec![vec![]; TEX_BUCKETS],
                images: None,
                skin: None,
            }
        };
        for before in 0..16 {
            shader_registry::forget();
            let mut made: [Option<wgpu::RenderPipeline>; 4] = Default::default();
            for set in [before, 15 - before, before] {
                let pass = RasterPass::new(&device, &queue, &scene(set));
                for (k, p) in pass.pipes.iter().enumerate() {
                    let (p, what) = (p.as_ref().and_then(|p| p.get()), format!("{} of scene {set:04b} after {before:04b}", KINDS[k].0));
                    assert_eq!(p.is_some(), set >> k & 1 == 1, "{what}");
                    let Some(p) = p else { continue };
                    assert_eq!(made[k].get_or_insert_with(|| p.clone()), &p, "{what}");
                    assert_eq!(made.iter().flatten().filter(|&m| *m == p).count(), 1, "{what}");
                }
            }
        }
    }

    #[test]
    fn bits_sort_as_a_stable_sort() {
        let mut v: Vec<(u32, u32)> = (0..5000u32).map(|i| (i.wrapping_mul(2654435761) >> 1 & !0xff0, i)).collect();
        v.extend_from_within(..700);
        let mut w = v.clone();
        w.sort_by_key(|e| e.0);
        crate::job::now(super::sort_by_bits(&mut v, 31, &crate::job::Pace::free()));
        assert_eq!(v, w);
    }
    /// A quad (two triangles) at height z, in the plane tilted by `m`.
    fn quad(tris: &mut Vec<[Vec3; 3]>, x: f32, y: f32, w: f32, z: f32, m: f32) {
        let [a, b, c, d] = [(x, y), (x + w, y), (x + w, y + w), (x, y + w)].map(|(x, y)| Vec3::new(x, y, z + m * x));
        tris.extend([[a, b, c], [a, c, d]]);
    }

    #[test]
    fn coplanar_ranks_order_overlaps_only() {
        for m in [0.0, 0.3, 1.0, 5.0] {
            let mut tris = vec![];
            quad(&mut tris, 100.0, 0.0, 8.0, 3.0, m); // the first
            quad(&mut tris, 101.0, 1.0, 0.5, 3.0, m); // on it
            quad(&mut tris, 101.1, 1.1, 0.2, 3.0, m); // on both
            quad(&mut tris, 108.0, 0.0, 8.0, 3.0, m); // beside it, sharing an edge
            quad(&mut tris, 100.0, 0.0, 8.0, 3.01, m); // 1 cm above
            quad(&mut tris, 108.0, 0.0, 8.0, 3.0, m); // the one beside it again
            let r = coplanar_ranks(&tris);
            assert_eq!(r[..2], [0, 0], "slope {m}");
            assert_eq!(r[2..4].iter().max(), Some(&1), "slope {m}");
            assert_eq!(r[4..6].iter().max(), Some(&2), "slope {m}");
            assert_eq!(r[6..10], [0; 4], "slope {m}");
            assert_eq!(r[10], 1, "slope {m}");
        }
    }

    /// The stored list reads back as it was; what it is changes only with RANKS.
    #[test]
    fn coplanar_ranks_output() {
        let mut tris = vec![];
        for i in 0..400u32 {
            let f = |k: u32| (i.wrapping_mul(k) >> 8 & 1023) as f32 / 64.0;
            quad(&mut tris, f(2654435761), f(1597334677), 0.3 + f(3812015801) / 8.0, (i % 3) as f32, (i % 2) as f32 * 0.7);
        }
        let ranked: Vec<_> = (0u32..).zip(coplanar_ranks(&tris)).filter(|r| r.1 > 0).collect();
        assert!(ranked.len() > 100);
        let bytes = ranked_bytes(&ranked);
        assert_eq!(ranked_from(&bytes, tris.len()).as_ref(), Some(&ranked));
        assert_eq!(ranked_from(&[], 0), Some(vec![]));
        assert!(ranked_from(&bytes, ranked.last().unwrap().0 as usize).is_none() && ranked_from(&[&bytes[..], &[128]].concat(), tris.len()).is_none());
        let far = vec![(3, 1), (200_000_000, 15)];
        assert_eq!(ranked_from(&ranked_bytes(&far), 200_000_001), Some(far));
        let got = blake3::hash(&bytes).to_hex()[..16].to_string();
        assert_eq!(got, "2c446920128215ed", "the ranks changed: change RANKS and this hash to {got}");
    }
}
