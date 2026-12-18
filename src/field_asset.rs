//! Per-mesh fields (fields.rs) baked ahead of time, for the clipmap.
//!
//! A field is baked from its source (`FieldSrc`: a part's triangles in its own frame, its voxel, the points known to be
//! empty, the boxes that seal what no probe sees) by fields.rs `build_field`, which `surface-rc --bake-fields` runs
//! over every scene (natively the app runs it too for a file that is missing, loudly). Each field is one file, a KTX2
//! 3D texture with Zstandard supercompression: its brick slots (RG8Unorm, 9 × 9 × 9·slots texels: the brick pool's
//! texel format) in page order, each page's slots a zstd frame of their own (one stream to a KTX2 reader, a page at a
//! time to the app), and in its key/value data the field's frame, levels and palette (JSON) and its pages (fields.rs
//! `Page`: wholly empty outside or inside, or the codes of its bricks and its frame's length; zstd). The bake
//! quantises, so the file holds exactly what the library and the GPU read; the app keeps the pages compressed.
//!
//! A file is named by a hash of everything its bake reads (`field_key`): the source and the bake's code. A changed
//! glTF, scene setting or bake changes the name, so a file is never stale, only missing; parts and scenes whose fields
//! would bake the same share one file.
//!
//! The app reads the files as it reads the scene's glTF (assets.rs: natively from disk, on the web fetched before the
//! scene is built, main.rs web_load), one file per distinct field however many instances place it.

use bevy::math::Vec3;
use std::path::Path;
use std::sync::OnceLock;

use crate::bake::{EMPTY_IN, EMPTY_OUT};
#[cfg(not(target_arch = "wasm32"))]
use crate::fields::build_field;
use crate::fields::{field_grid, level_nb, level_np, Codes, Field, FieldBuild, FieldSrc, Level, Page, PB3, S3};

/// Directory of the baked fields, relative to the asset root (assets/).
pub const FIELD_DIR: &str = "scenes/fields";
/// File extension (a KTX2 container)
pub const EXT: &str = "sdf.ktx2";
/// KTX2 key/value entries: the field's frame, levels and palette (JSON), its pages (the uncompressed length, u32, then
/// zstd: per page a byte, 0 empty outside, 1 inside, 2 neither and then its codes and its frame's length, u32)
const META_KEY: &str = "surface-rc.field";
const PAGES_KEY: &str = "surface-rc.pages";
/// Layout of the file (its key/value data and texels); part of the key
const FORMAT: u32 = 4;

/// Whether the source has a triangle (fields.rs build_field bakes nothing otherwise).
pub fn has_triangles(src: &FieldSrc) -> bool {
    field_grid(src).is_some()
}

/// The code a field's bake runs: bake.rs, and fields.rs's constants and `field_grid` through `build_field` and `paginate`.
fn bake_code() -> &'static [u8] {
    static CODE: OnceLock<Vec<u8>> = OnceLock::new();
    CODE.get_or_init(|| {
        let fields = include_str!("fields.rs");
        let mut code = include_str!("bake.rs").to_string();
        for l in fields.lines().filter(|l| l.starts_with("const ") || l.starts_with("pub const ")) {
            code += l;
            code += "\n";
        }
        let at = fields.find("pub fn field_grid(").expect("fields.rs: field_grid");
        let bf = fields.find("fn paginate(").expect("fields.rs: paginate");
        let end = fields[bf..].find("\n}\n").map_or(fields.len(), |e| bf + e + 3);
        code += &fields[at..end];
        code.into_bytes()
    })
}

/// Hash (hex) of everything the bake of `src` reads: the file's name. Of the empty points, only those in the field's
/// grid count (bake.rs ignores the others), so variants of a scene whose cameras differ share the fields the cameras
/// are not in.
pub fn field_key(src: &FieldSrc) -> String {
    key_with(src, &src.mesh.tri_mat)
}

/// The material ids of `tri_mat` in order of first use.
fn first_use(tri_mat: &[u16]) -> Vec<u16> {
    let mut ids = vec![];
    for &m in tri_mat {
        if !ids.contains(&m) {
            ids.push(m);
        }
    }
    ids
}

/// The key of `src` were its triangles' materials `tri_mat`.
fn key_with(src: &FieldSrc, tri_mat: &[u16]) -> String {
    let mut h = blake3::Hasher::new();
    let f32s = |h: &mut blake3::Hasher, v: &[f32]| {
        h.update(&(v.len() as u64).to_le_bytes());
        for x in v {
            h.update(&x.to_bits().to_le_bytes());
        }
    };
    let vecs = |h: &mut blake3::Hasher, v: &[Vec3]| f32s(h, &v.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>());
    h.update(&FORMAT.to_le_bytes());
    h.update(bake_code());
    let m = &src.mesh;
    vecs(&mut h, &m.positions);
    h.update(&(m.indices.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice(&m.indices));
    h.update(&(tri_mat.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice(tri_mat));
    f32s(&mut h, &[src.h]);
    // bake.rs: a point counts in voxel floor((q - min) / h) when that is in the grid
    let (min, vh, nb) = field_grid(src).unwrap_or((Vec3::ZERO, 1.0, [0; 3]));
    let n = Vec3::new(nb[0] as f32, nb[1] as f32, nb[2] as f32) * 8.0 + 1.0;
    let inside: Vec<Vec3> = src.outside.iter().copied().filter(|q| ((*q - min) / vh).floor().cmpge(Vec3::ZERO).all() && ((*q - min) / vh).floor().cmplt(n).all()).collect();
    vecs(&mut h, &inside);
    h.update(&[src.single as u8]);
    vecs(&mut h, &src.seen.iter().flat_map(|(a, b)| [*a, *b]).collect::<Vec<_>>());
    f32s(&mut h, &src.xf.0.to_cols_array());
    vecs(&mut h, &[src.xf.1]);
    h.finalize().to_hex()[..32].to_string()
}

/// The file of a field, relative to the asset root.
pub fn field_path(key: &str) -> String {
    format!("{FIELD_DIR}/{key}.{EXT}")
}

/// The field as a KTX2 file.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode(b: &FieldBuild) -> Vec<u8> {
    use ktx2::{Format, Header, Index, LevelIndex, SupercompressionScheme};
    let n_slots: usize = b.pages.iter().map(|p| p.n as usize).sum();
    let block = ktx2::dfd::Block::Basic(ktx2::dfd::Basic::from_format(Format::R8G8_UNORM).expect("DFD of R8G8_UNORM").0).to_vec();
    let mut dfd = ((4 + block.len()) as u32).to_le_bytes().to_vec();
    dfd.extend(block);
    let f = &b.f;
    let meta = serde_json::json!({
        "name": f.name, "min": f.min.to_array(), "h": f.h, "dims": f.dims, "lo": f.lo.to_array(), "hi": f.hi.to_array(),
        "ctr": f.ctr.to_array(), "rad": f.rad, "palette": b.palette,
        "levels": f.levels.iter().map(|l| [l.range, l.floor]).collect::<Vec<_>>(),
    });
    let mut pages = vec![];
    for p in &b.pages {
        match p.kind {
            EMPTY_OUT => pages.push(0u8),
            EMPTY_IN => pages.push(1),
            c => {
                pages.push(2);
                pages.extend(b.codes[c as usize]);
                pages.extend(p.len.to_le_bytes());
            }
        }
    }
    let mut pages_kv = (pages.len() as u32).to_le_bytes().to_vec();
    pages_kv.extend(zstd::bulk::compress(&pages, 19).expect("zstd"));
    // key/value entries, sorted by key, each padded to 4 bytes
    let mut kvd = vec![];
    for (k, v) in [("KTXwriter", b"surface-rc field bake\0".to_vec()), (META_KEY, serde_json::to_vec(&meta).unwrap()), (PAGES_KEY, pages_kv)] {
        let n = k.len() + 1 + v.len();
        kvd.extend((n as u32).to_le_bytes());
        kvd.extend(k.as_bytes());
        kvd.push(0);
        kvd.extend(v);
        kvd.resize(kvd.len().next_multiple_of(4), 0);
    }
    let dfd_at = Header::LENGTH + LevelIndex::LENGTH;
    let kvd_at = dfd_at + dfd.len();
    let data_at = kvd_at + kvd.len();
    let header = Header {
        format: Some(Format::R8G8_UNORM),
        type_size: 1,
        pixel_width: 9,
        pixel_height: 9,
        pixel_depth: (9 * n_slots).max(1) as u32,
        layer_count: 0,
        face_count: 1,
        level_count: 1,
        supercompression_scheme: Some(SupercompressionScheme::Zstandard),
        index: Index {
            dfd_byte_offset: dfd_at as u32,
            dfd_byte_length: dfd.len() as u32,
            kvd_byte_offset: kvd_at as u32,
            kvd_byte_length: kvd.len() as u32,
            sgd_byte_offset: 0,
            sgd_byte_length: 0,
        },
    };
    let li = LevelIndex { byte_offset: data_at as u64, byte_length: b.frames.len() as u64, uncompressed_byte_length: (n_slots * S3 * 2) as u64 };
    let mut out = Vec::with_capacity(data_at + b.frames.len());
    out.extend(header.as_bytes());
    out.extend(li.as_bytes());
    out.extend(dfd);
    out.extend(kvd);
    out.extend(&b.frames);
    out
}

/// A field from its KTX2 file (its pages left compressed).
pub fn decode(bytes: &[u8]) -> Result<FieldBuild, String> {
    use std::io::Read;
    let r = ktx2::Reader::new(bytes).map_err(|e| format!("KTX2: {e:?}"))?;
    let hd = r.header();
    if hd.format != Some(ktx2::Format::R8G8_UNORM) || hd.supercompression_scheme != Some(ktx2::SupercompressionScheme::Zstandard) {
        return Err(format!("not a baked field (format {:?}, supercompression {:?})", hd.format, hd.supercompression_scheme));
    }
    let kv = |key: &str| r.key_value_data().find(|(k, _)| *k == key).map(|e| e.1).ok_or(format!("no {key}"));
    let m: serde_json::Value = serde_json::from_slice(kv(META_KEY)?).map_err(|e| e.to_string())?;
    let get = |k: &str| m.get(k).cloned().ok_or(format!("no {k}"));
    let v3 = |k: &str| -> Result<Vec3, String> { serde_json::from_value::<[f32; 3]>(get(k)?).map(Vec3::from_array).map_err(|e| format!("{k}: {e}")) };
    let f = |k: &str| -> Result<f32, String> { serde_json::from_value::<f32>(get(k)?).map_err(|e| format!("{k}: {e}")) };
    let u3 = |k: &str| -> Result<[usize; 3], String> {
        let d: [usize; 3] = serde_json::from_value(get(k)?).map_err(|e| format!("{k}: {e}"))?;
        d.iter().all(|&v| v >= 9 && (v - 1) % 8 == 0).then_some(d).ok_or(format!("{k} {d:?}: not 8·n + 1"))
    };
    let dims = u3("dims")?;
    let lv: Vec<[f32; 2]> = serde_json::from_value(get("levels")?).map_err(|e| format!("levels: {e}"))?;
    if lv.len() < 2 {
        return Err(format!("{} levels", lv.len()));
    }
    // each level's first page
    let nb = dims.map(|d| (d - 1) / 8);
    let mut levels = vec![];
    let mut np = 0;
    for (k, l) in lv.iter().enumerate() {
        levels.push(Level { page: np, range: l[0], floor: l[1] });
        np += level_np(level_nb(nb, k)).iter().product::<usize>();
    }
    let pk = kv(PAGES_KEY)?;
    if pk.len() < 4 {
        return Err("no pages".into());
    }
    let mut raw = vec![0u8; u32::from_le_bytes(pk[..4].try_into().unwrap()) as usize];
    ruzstd::decoding::StreamingDecoder::new(&pk[4..]).map_err(|e| format!("pages: {e}"))?.read_exact(&mut raw).map_err(|e| format!("pages: {e}"))?;
    let (mut pages, mut codes) = (vec![], vec![]);
    let (mut at, mut off) = (0, 0usize);
    while at < raw.len() {
        let kind = raw[at];
        at += 1;
        pages.push(match kind {
            0 => Page { kind: EMPTY_OUT, n: 0, off, len: 0 },
            1 => Page { kind: EMPTY_IN, n: 0, off, len: 0 },
            2 if at + PB3 / 4 + 4 <= raw.len() => {
                let c: Codes = raw[at..at + PB3 / 4].try_into().unwrap();
                let len = u32::from_le_bytes(raw[at + PB3 / 4..at + PB3 / 4 + 4].try_into().unwrap());
                at += PB3 / 4 + 4;
                let n = c.iter().map(|&b| (0..4).filter(|i| b >> (2 * i) & 3 == 2).count() as u32).sum();
                codes.push(c);
                off += len as usize;
                Page { kind: codes.len() as u32 - 1, n, off: off - len as usize, len }
            }
            _ => return Err(format!("page {}: kind {kind}", pages.len())),
        });
    }
    let n: usize = pages.iter().map(|p| p.n as usize).sum();
    let level = r.levels().next().ok_or("no level")?;
    if pages.len() != np || off != level.data.len() || hd.pixel_depth as usize != (9 * n).max(1) || (hd.pixel_width, hd.pixel_height) != (9, 9) {
        return Err(format!("{} pages of {np}, {off} bytes of frames of {}, {n} stored bricks, texture {}x{}x{}", pages.len(), level.data.len(), hd.pixel_width, hd.pixel_height, hd.pixel_depth));
    }
    let palette: Vec<u16> = serde_json::from_value(get("palette")?).map_err(|e| format!("palette: {e}"))?;
    let field = Field {
        name: m["name"].as_str().unwrap_or_default().to_string(),
        min: v3("min")?,
        h: f("h")?,
        dims,
        lo: v3("lo")?,
        hi: v3("hi")?,
        ctr: v3("ctr")?,
        rad: f("rad")?,
        levels,
        pal: 0,
    };
    Ok(FieldBuild { f: field, pages, codes, frames: level.data.to_vec(), palette })
}

/// The bytes of a field file's slots decoded (all of its pages resident), from its header.
#[cfg(not(target_arch = "wasm32"))]
pub fn gpu_bytes(bytes: &[u8]) -> Option<u64> {
    let r = ktx2::Reader::new(bytes).ok()?;
    Some(r.levels().next()?.uncompressed_byte_length)
}

/// The files of `srcs`' fields, relative to the asset root (sources without triangles have none).
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn paths(srcs: &[FieldSrc]) -> Vec<String> {
    srcs.iter().filter(|s| has_triangles(s)).map(|s| field_path(&field_key(s))).collect()
}

/// The fields of `srcs`, in order (None: no triangles), read under the asset root `assets` (assets.rs `read`: on the
/// web, the files `paths` names fetched beforehand). A missing or unreadable file is an error naming it.
pub fn read(srcs: &[FieldSrc], assets: &Path) -> Result<Vec<Option<FieldBuild>>, String> {
    srcs.iter()
        .map(|s| {
            if !has_triangles(s) {
                return Ok(None);
            }
            let p = assets.join(field_path(&field_key(s)));
            let bytes = crate::assets::read(&p)?;
            decode(&bytes).map(Some).map_err(|e| format!("{}: {e}", p.display()))
        })
        .collect()
}

/// Native: bake and write the fields of `srcs` whose files are missing under the asset root `assets` (in parallel).
/// Sources that differ only in their materials' ids (the same mesh in other colours: their triangles' ids relabelled
/// one to one) bake once: the others' fields are that field with its palette relabelled. Returns (files written, files
/// present, bytes of the files).
#[cfg(not(target_arch = "wasm32"))]
pub fn bake_missing(srcs: &[FieldSrc], assets: &std::path::Path) -> (usize, usize, u64) {
    use rayon::prelude::*;
    let todo: Vec<(&FieldSrc, std::path::PathBuf)> =
        srcs.iter().filter(|s| has_triangles(s)).map(|s| (s, assets.join(field_path(&field_key(s))))).collect();
    let missing: Vec<_> = todo.iter().filter(|(_, p)| !p.exists()).collect();
    if let Some((_, p)) = missing.first() {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    }
    // by shape: the key with each triangle's material replaced by its id's rank in first use
    let mut shapes: Vec<(String, Vec<&(&FieldSrc, std::path::PathBuf)>)> = vec![];
    for m in &missing {
        let ids = first_use(&m.0.mesh.tri_mat);
        let ranks: Vec<u16> = m.0.mesh.tri_mat.iter().map(|t| ids.iter().position(|i| i == t).unwrap() as u16).collect();
        let k = key_with(m.0, &ranks);
        match shapes.iter_mut().find(|s| s.0 == k) {
            Some(s) => s.1.push(*m),
            None => shapes.push((k, vec![*m])),
        }
    }
    shapes.par_iter().for_each(|(_, group)| {
        let b = build_field(group[0].0).expect("a source with triangles bakes a field");
        let ids = first_use(&group[0].0.mesh.tri_mat);
        for (s, p) in group {
            let mut v = b.clone();
            // the palette's ids, by rank, in this source's ids (an id no triangle has, the bake's where no triangle is
            // near, stays)
            let own = first_use(&s.mesh.tri_mat);
            v.palette = b.palette.iter().map(|m| ids.iter().position(|i| i == m).map_or(*m, |r| own[r])).collect();
            v.f.name = s.mesh.name.clone();
            let bytes = encode(&v);
            // written whole under a temporary name, then renamed: a reader never sees part of a file
            let tmp = p.with_extension("part");
            std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, p)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        }
    });
    let bytes = todo.iter().map(|(_, p)| std::fs::metadata(p).map_or(0, |m| m.len())).sum();
    (missing.len(), todo.len() - missing.len(), bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::{FieldLib, MeshBuilder};

    #[test]
    fn round_trip() {
        let mut b = MeshBuilder::default();
        b.cube(Vec3::ZERO, Vec3::new(0.5, 0.25, 0.4), 3).sphere(Vec3::new(0.0, 0.6, 0.0), 0.3, 5, 16);
        let src = FieldSrc { mesh: b.build("test"), h: 0.02, outside: vec![Vec3::splat(2.0)], single: false, seen: vec![], xf: (bevy::math::Mat3::IDENTITY, Vec3::ZERO) };
        let s = build_field(&src).unwrap();
        let d = decode(&encode(&s)).unwrap();
        let (a, b) = (&d.f, &s.f);
        assert_eq!((a.name.as_str(), a.min, a.h, a.dims, a.lo, a.hi, a.ctr, a.rad), (b.name.as_str(), b.min, b.h, b.dims, b.lo, b.hi, b.ctr, b.rad));
        assert_eq!(a.levels, b.levels);
        assert_eq!((&d.pages, &d.codes, &d.frames, &d.palette), (&s.pages, &s.codes, &s.frames, &s.palette));
        // the sparse field reads the shapes' distance: inside the cube, on its face, outside near and far; beyond the
        // band within about a voxel of the level whose band reaches the distance
        let mut lib = FieldLib::default();
        lib.add_built(vec![Some(d)]);
        let h = src.h;
        let pts = [(Vec3::new(0.0, -0.1, 0.0), -0.15f32), (Vec3::new(0.5, 0.0, 0.0), 0.0), (Vec3::new(0.56, 0.0, 0.0), 0.06), (Vec3::new(0.45, 0.8, 0.35), 0.304), (Vec3::new(0.7, 0.0, 0.0), 0.2), (Vec3::new(0.0, 0.0, 0.9), 0.5)];
        for (p, want) in pts {
            let got = lib.sample(0, p);
            println!("{p:?}: {got} (want {want})");
            if want.abs() < 3.0 * h {
                assert!((got - want).abs() < 0.2 * h, "{p:?}: {got} vs {want}");
            } else {
                // the level whose band (4 voxels) reaches the distance has a voxel of a quarter to a half of it
                let voxel = want.abs() / 2.0;
                assert!((got.abs() - want.abs()).abs() <= voxel && (got > 0.0) == (want > 0.0), "{p:?}: {got} is more than a voxel ({voxel}) off {want}");
            }
        }
        // from a coarser level k0, within about a voxel of that level (2^k0 h), with the sign
        for k0 in 1..lib.fields[0].levels.len() {
            let voxel = h * (1 << k0) as f32;
            for (p, want) in pts {
                let got = lib.sample_mip(0, p, k0);
                println!("level {k0} {p:?}: {got} (want {want})");
                assert!((got - want).abs() <= voxel.max(want.abs() / 2.0) && (want.abs() < voxel || (got > 0.0) == (want > 0.0)), "level {k0} {p:?}: {got} vs {want}");
            }
        }
        let n: u32 = s.pages.iter().map(|p| p.n).sum();
        println!("{} levels, {n} slots in {} pages for {} level-0 bricks, {} bytes of frames", s.f.levels.len(), s.pages.len(), s.f.dims.map(|d| (d - 1) / 8).iter().product::<usize>(), s.frames.len());
    }
}


