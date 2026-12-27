//! Per-mesh fields (fields.rs) baked ahead of time, for the clipmap.
//!
//! A field is baked from its source (`FieldSrc`: a part's triangles in its own frame, its voxel, the points known to be
//! empty, the boxes that seal what no probe sees) by fields.rs `build_field`, which `surface-rc --bake-fields` runs
//! over every scene (natively the app runs it too for a file that is missing, loudly). Each field is one file, a KTX2
//! 3D texture with Zstandard supercompression: its distinct bricks' slots (RG8Unorm, 9 × 9 × 9·bricks texels: the
//! brick pool's texel format), CHUNK bricks to a zstd frame (one stream to a KTX2 reader, a chunk at a time to the
//! app), and in its key/value data the field's frame, levels and palette (JSON) and its pages (fields.rs `Page`: wholly
//! empty outside or inside, or the codes of its bricks and their distinct bricks' ids; zstd). The bake quantises, so
//! the file holds exactly what the library and the GPU read; the app keeps the chunks compressed.
//!
//! A file is named by a hash of what its bake reads (`field_key`): the source, and BAKE, the bake's version. A changed
//! glTF, scene setting or bake output changes the name, so a file is never stale, only missing; parts and scenes whose
//! fields would bake the same share one file (a mesh's field, baked in its own frame with nothing sealed, is the same
//! wherever it is placed: every layout of a procedural scene reads the same files, scenes/kit_city.rs). The file's
//! layout (FORMAT) is not in the name: `decode` reads each layout it knows, and `bake_missing` rewrites a file of an
//! older one in the current one without baking it.
//!
//! The app reads the files as it reads the scene's glTF (assets.rs: natively from disk, on the web fetched before the
//! scene is built, main.rs web_load), one file per distinct field however many instances place it.

use bevy::math::Vec3;
use std::path::Path;

use crate::bake::{EMPTY_IN, EMPTY_OUT};
#[cfg(not(target_arch = "wasm32"))]
use crate::fields::build_field;
use crate::fields::{field_grid, level_nb, level_np, Codes, Field, FieldBuild, FieldSrc, Level, Page, CHUNK, PB3, S3};

/// Directory of the baked fields, relative to the asset root (assets/).
pub const FIELD_DIR: &str = "scenes/fields";
/// File extension (a KTX2 container)
pub const EXT: &str = "sdf.ktx2";
/// KTX2 key/value entries: the field's frame, levels, palette and FORMAT (JSON); its pages and chunks (the
/// uncompressed length, u32, then zstd: the distinct bricks, u32; per chunk its frame's length, u32; per page a byte, 0
/// empty outside, 1 inside, 2 neither and then its codes; the stored bricks' ids, u32, page by page)
const META_KEY: &str = "surface-rc.field";
const PAGES_KEY: &str = "surface-rc.pages";
/// Layout of the file (its key/value data and texels): not part of the name
const FORMAT: u32 = 5;
/// Version of the bake's output: part of the name. Any change to what `build_field` writes for a source changes it
/// (the test `bake_output` holds a hash of one bake's output: it fails for a change that shows in that bake). Never 13,
/// which names files of another output.
const BAKE: u32 = 12;

/// Whether the source has a triangle (fields.rs build_field bakes nothing otherwise).
pub fn has_triangles(src: &FieldSrc) -> bool {
    field_grid(src).is_some()
}

/// Hash (hex) of what the bake of `src` reads, and its version: the file's name. Of the empty points, only those in the field's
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
    h.update(&BAKE.to_le_bytes());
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
    // the placement is read only to seal (bake.rs seen_xf): a field with nothing sealed is the same wherever it is
    if !src.seen.is_empty() {
        f32s(&mut h, &src.xf.0.to_cols_array());
        vecs(&mut h, &[src.xf.1]);
    }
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
    let n_slots = b.n_bricks as usize;
    let block = ktx2::dfd::Block::Basic(ktx2::dfd::Basic::from_format(Format::R8G8_UNORM).expect("DFD of R8G8_UNORM").0).to_vec();
    let mut dfd = ((4 + block.len()) as u32).to_le_bytes().to_vec();
    dfd.extend(block);
    let f = &b.f;
    let meta = serde_json::json!({
        "name": f.name, "min": f.min.to_array(), "h": f.h, "dims": f.dims, "lo": f.lo.to_array(), "hi": f.hi.to_array(),
        "ctr": f.ctr.to_array(), "rad": f.rad, "palette": b.palette, "format": FORMAT,
        "levels": f.levels.iter().map(|l| [l.range, l.floor]).collect::<Vec<_>>(),
    });
    let mut pages = b.n_bricks.to_le_bytes().to_vec();
    for &(_, l) in &b.chunks {
        pages.extend(l.to_le_bytes());
    }
    for p in &b.pages {
        match p.kind {
            EMPTY_OUT => pages.push(0u8),
            EMPTY_IN => pages.push(1),
            c => {
                pages.push(2);
                pages.extend(b.codes[c as usize]);
            }
        }
    }
    pages.extend(bytemuck::cast_slice(&b.ids));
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

/// A field from its KTX2 file (its chunks left compressed).
pub fn decode(bytes: &[u8]) -> Result<FieldBuild, String> {
    decode_any(bytes).map(|d| d.0)
}

/// A field from its KTX2 file of any layout `decode` knows, in the current one, and the file's layout.
fn decode_any(bytes: &[u8]) -> Result<(FieldBuild, u32), String> {
    use std::io::Read;
    let r = ktx2::Reader::new(bytes).map_err(|e| format!("KTX2: {e:?}"))?;
    let hd = r.header();
    if hd.format != Some(ktx2::Format::R8G8_UNORM) || hd.supercompression_scheme != Some(ktx2::SupercompressionScheme::Zstandard) {
        return Err(format!("not a baked field (format {:?}, supercompression {:?})", hd.format, hd.supercompression_scheme));
    }
    let kv = |key: &str| r.key_value_data().find(|(k, _)| *k == key).map(|e| e.1).ok_or(format!("no {key}"));
    let m: serde_json::Value = serde_json::from_slice(kv(META_KEY)?).map_err(|e| e.to_string())?;
    let format = m.get("format").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    if format != FORMAT {
        return Err(format!("layout {format}, not {FORMAT}"));
    }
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
    let u32_at = |raw: &[u8], at: usize| -> Result<u32, String> { raw.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or("pages: short".to_string()) };
    let n_bricks = u32_at(&raw, 0)?;
    let n_chunks = (n_bricks as usize).div_ceil(CHUNK);
    let mut chunks = vec![];
    let mut off = 0usize;
    for c in 0..n_chunks {
        let len = u32_at(&raw, 4 + 4 * c)?;
        chunks.push((off, len));
        off += len as usize;
    }
    let (mut pages, mut codes) = (vec![], vec![]);
    let (mut at, mut n_ids) = (4 + 4 * n_chunks, 0usize);
    while pages.len() < np {
        let kind = *raw.get(at).ok_or("pages: short")?;
        at += 1;
        pages.push(match kind {
            0 => Page { kind: EMPTY_OUT, n: 0, at: n_ids },
            1 => Page { kind: EMPTY_IN, n: 0, at: n_ids },
            2 if at + PB3 / 4 <= raw.len() => {
                let c: Codes = raw[at..at + PB3 / 4].try_into().unwrap();
                at += PB3 / 4;
                let n = c.iter().map(|&b| (0..4).filter(|i| b >> (2 * i) & 3 == 2).count() as u32).sum();
                codes.push(c);
                n_ids += n as usize;
                Page { kind: codes.len() as u32 - 1, n, at: n_ids - n as usize }
            }
            _ => return Err(format!("page {}: kind {kind}", pages.len())),
        });
    }
    if raw.len() != at + 4 * n_ids {
        return Err(format!("pages: {} bytes for {n_ids} ids after {at}", raw.len()));
    }
    let ids: Vec<u32> = raw[at..].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let level = r.levels().next().ok_or("no level")?;
    if off != level.data.len() || hd.pixel_depth as usize != (9 * n_bricks as usize).max(1) || (hd.pixel_width, hd.pixel_height) != (9, 9) || ids.iter().any(|&i| i >= n_bricks) {
        return Err(format!("{off} bytes of frames of {}, {n_bricks} bricks, texture {}x{}x{}, ids below {}", level.data.len(), hd.pixel_width, hd.pixel_height, hd.pixel_depth, ids.iter().max().map_or(0, |m| m + 1)));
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
    Ok((FieldBuild { f: field, pages, codes, ids, n_bricks, chunks, frames: level.data.to_vec(), palette }, format))
}

/// The bytes of a field file's distinct bricks decoded, from its header.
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
/// one to one) bake once: the others' fields are that field with its palette relabelled. A file present in an older
/// layout is rewritten in the current one (`decode_any`); one that does not decode is baked again. Returns (files
/// baked, files present, bytes of the files).
#[cfg(not(target_arch = "wasm32"))]
pub fn bake_missing(srcs: &[FieldSrc], assets: &std::path::Path) -> (usize, usize, u64) {
    use rayon::prelude::*;
    let todo: Vec<(&FieldSrc, std::path::PathBuf)> =
        srcs.iter().filter(|s| has_triangles(s)).map(|s| (s, assets.join(field_path(&field_key(s))))).collect();
    // present files: rewritten if of an older layout, missing if unreadable
    let fresh: Vec<bool> = todo
        .par_iter()
        .map(|(_, p)| {
            let Ok(bytes) = std::fs::read(p) else { return false };
            match decode_any(&bytes) {
                Ok((_, f)) if f == FORMAT => true,
                Ok((b, _)) => {
                    write(p, &encode(&b));
                    true
                }
                Err(e) => {
                    eprintln!("{}: {e}; baking it again", p.display());
                    false
                }
            }
        })
        .collect();
    let missing: Vec<_> = todo.iter().zip(&fresh).filter(|&(_, &f)| !f).map(|(t, _)| t).collect();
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
            write(p, &encode(&v));
        }
    });
    let bytes = todo.iter().map(|(_, p)| std::fs::metadata(p).map_or(0, |m| m.len())).sum();
    (missing.len(), todo.len() - missing.len(), bytes)
}

/// Write a file whole under a temporary name, then rename it: a reader never sees part of a file.
#[cfg(not(target_arch = "wasm32"))]
fn write(p: &std::path::Path, bytes: &[u8]) {
    let tmp = p.with_extension("part");
    std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, p)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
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
        assert_eq!((&d.pages, &d.codes, &d.ids, d.n_bricks, &d.chunks, &d.frames, &d.palette), (&s.pages, &s.codes, &s.ids, s.n_bricks, &s.chunks, &s.frames, &s.palette));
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
        println!("{} levels, {} stored bricks ({} distinct) in {} pages for {} level-0 bricks, {} bytes of frames", s.f.levels.len(), s.ids.len(), s.n_bricks, s.pages.len(), s.f.dims.map(|d| (d - 1) / 8).iter().product::<usize>(), s.frames.len());
    }

    /// The bake's output for a fixed source: when it changes, BAKE must change (and this hash with it), so files of the
    /// old output are not read as the new.
    #[test]
    fn bake_output() {
        let mut b = MeshBuilder::default();
        b.cube(Vec3::ZERO, Vec3::new(0.5, 0.25, 0.4), 3).sphere(Vec3::new(0.0, 0.6, 0.0), 0.3, 5, 16);
        let src = FieldSrc { mesh: b.build("test"), h: 0.02, outside: vec![Vec3::splat(2.0)], single: false, seen: vec![], xf: (bevy::math::Mat3::IDENTITY, Vec3::ZERO) };
        let s = build_field(&src).unwrap();
        let mut h = blake3::Hasher::new();
        let f = &s.f;
        for v in [f.min, f.lo, f.hi, f.ctr] {
            h.update(bytemuck::cast_slice(&v.to_array()));
        }
        h.update(bytemuck::cast_slice(&[f.h, f.rad]));
        h.update(bytemuck::cast_slice(&f.levels.iter().flat_map(|l| [l.range, l.floor]).collect::<Vec<_>>()));
        h.update(bytemuck::cast_slice(&s.palette));
        for p in &s.pages {
            h.update(&p.kind.to_le_bytes());
        }
        h.update(bytemuck::cast_slice(&s.codes.concat()));
        h.update(bytemuck::cast_slice(&s.ids));
        let mut bricks = vec![];
        for (c, &(o, l)) in s.chunks.iter().enumerate() {
            bricks.extend(crate::fields::decompress(&s.frames[o..o + l as usize], (s.n_bricks as usize - c * CHUNK).min(CHUNK)));
        }
        h.update(bytemuck::cast_slice(&bricks));
        let got = h.finalize().to_hex()[..16].to_string();
        assert_eq!(got, "028fee9f4e2f2b82", "the bake's output changed: change BAKE (field_asset.rs) and this hash to {got}");
    }
}


