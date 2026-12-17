//! Per-mesh fields (fields.rs) baked ahead of time, for the clipmap (`--sdf clipmap`).
//!
//! A field is baked from its source (`FieldSrc`: a part's triangles in its own frame, its voxel, the points known to be
//! empty, the boxes that seal what no probe sees) by fields.rs `build_field`, which `surface-rc --bake-fields` runs
//! over every scene (natively the app runs it too for a file that is missing, loudly). Each field is one file, a KTX2
//! 3D texture with Zstandard supercompression: its brick slots (RG8Unorm, 9 × 9 × 9·slots texels: the brick pool's
//! texel format), and in its key/value data the field's frame, levels and palette (JSON) and its levels' brick tables
//! in level order (2 bits per brick: empty outside, empty inside, or stored; the stored bricks take the slots in
//! order). The bake quantises, so the file holds exactly what the library and the GPU read.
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
use crate::fields::{field_grid, level_nb, Field, FieldBuild, FieldSrc, Level, S3};

/// Directory of the baked fields, relative to the asset root (assets/).
pub const FIELD_DIR: &str = "scenes/fields";
/// File extension (a KTX2 container)
pub const EXT: &str = "sdf.ktx2";
/// KTX2 key/value entries: the field's frame, levels and palette (JSON), its brick tables (2 bits per brick)
const META_KEY: &str = "surface-rc.field";
const TABLE_KEY: &str = "surface-rc.bricks";
/// Layout of the file (its key/value data and texels); part of the key
const FORMAT: u32 = 3;

/// Whether the source has a triangle (fields.rs build_field bakes nothing otherwise).
pub fn has_triangles(src: &FieldSrc) -> bool {
    field_grid(src).is_some()
}

/// The code a field's bake runs: bake.rs, and fields.rs's constants and `field_grid` through `build_field`.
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
        let bf = fields.find("pub fn build_field(").expect("fields.rs: build_field");
        let end = fields[bf..].find("\n}\n").map_or(fields.len(), |e| bf + e + 3);
        code += &fields[at..end];
        code.into_bytes()
    })
}

/// Hash (hex) of everything the bake of `src` reads: the file's name. Of the empty points, only those in the field's
/// grid count (bake.rs ignores the others), so variants of a scene whose cameras differ share the fields the cameras
/// are not in.
pub fn field_key(src: &FieldSrc) -> String {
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
    h.update(&(m.tri_mat.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice(&m.tri_mat));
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

/// Zstandard level of the files: high, as they are written once and downloaded often (the browser decodes any level
/// at the same speed)
#[cfg(not(target_arch = "wasm32"))]
const ZSTD_LEVEL: i32 = 19;

/// The field as a KTX2 file.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode(b: &FieldBuild) -> Vec<u8> {
    use ktx2::{Format, Header, Index, LevelIndex, SupercompressionScheme};
    let mut z = zstd::bulk::Compressor::new(ZSTD_LEVEL).expect("zstd");
    // large fields compress on several threads
    let _ = z.set_parameter(zstd::stream::raw::CParameter::NbWorkers(std::thread::available_parallelism().map_or(1, |n| n.get()) as u32));
    let level = z.compress(bytemuck::cast_slice::<_, u8>(&b.slots)).expect("zstd");
    let block = ktx2::dfd::Block::Basic(ktx2::dfd::Basic::from_format(Format::R8G8_UNORM).expect("DFD of R8G8_UNORM").0).to_vec();
    let mut dfd = ((4 + block.len()) as u32).to_le_bytes().to_vec();
    dfd.extend(block);
    let f = &b.f;
    let meta = serde_json::json!({
        "name": f.name, "min": f.min.to_array(), "h": f.h, "dims": f.dims, "lo": f.lo.to_array(), "hi": f.hi.to_array(),
        "ctr": f.ctr.to_array(), "rad": f.rad, "palette": b.palette,
        "levels": f.levels.iter().map(|l| [l.range, l.floor, l.err]).collect::<Vec<_>>(),
    });
    let mut table = vec![0u8; b.table.len().div_ceil(4)];
    for (k, &e) in b.table.iter().enumerate() {
        let c = match e {
            EMPTY_OUT => 0,
            EMPTY_IN => 1,
            _ => 2,
        };
        table[k / 4] |= c << (2 * (k % 4));
    }
    // key/value entries, sorted by key, each padded to 4 bytes
    let mut kvd = vec![];
    for (k, v) in [("KTXwriter", b"surface-rc field bake\0".to_vec()), (TABLE_KEY, table), (META_KEY, serde_json::to_vec(&meta).unwrap())] {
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
        pixel_depth: (b.slots.len() / 81) as u32,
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
    let li = LevelIndex { byte_offset: data_at as u64, byte_length: level.len() as u64, uncompressed_byte_length: (b.slots.len() * 2) as u64 };
    let mut out = Vec::with_capacity(data_at + level.len());
    out.extend(header.as_bytes());
    out.extend(li.as_bytes());
    out.extend(dfd);
    out.extend(kvd);
    out.extend(level);
    out
}

/// A field from its KTX2 file.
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
    let lv: Vec<[f32; 3]> = serde_json::from_value(get("levels")?).map_err(|e| format!("levels: {e}"))?;
    if lv.len() < 2 {
        return Err(format!("{} levels", lv.len()));
    }
    // each level's first table entry; the coarsest level stores every brick
    let nb = dims.map(|d| (d - 1) / 8);
    let mut levels = vec![];
    let mut nbt = 0;
    for (k, l) in lv.iter().enumerate() {
        levels.push(Level { table: nbt, range: l[0], floor: l[1], err: l[2] });
        nbt += level_nb(nb, k).iter().product::<usize>();
    }
    let top = levels.last().unwrap().table;
    let codes = kv(TABLE_KEY)?;
    if codes.len() < nbt.div_ceil(4) {
        return Err(format!("brick table: {} bytes for {nbt} bricks", codes.len()));
    }
    let mut next = 0u32;
    let table: Vec<u32> = (0..nbt)
        .map(|k| match codes[k / 4] >> (2 * (k % 4)) & 3 {
            0 => EMPTY_OUT,
            1 => EMPTY_IN,
            _ => {
                next += 1;
                next - 1
            }
        })
        .collect();
    let n = next as usize;
    if table[top..].iter().any(|&e| e >= EMPTY_OUT) || hd.pixel_depth as usize != 9 * n || (hd.pixel_width, hd.pixel_height) != (9, 9) {
        return Err(format!("{n} stored bricks (the coarsest level all of its), texture {}x{}x{}", hd.pixel_width, hd.pixel_height, hd.pixel_depth));
    }
    let level = r.levels().next().ok_or("no level")?;
    let mut slots = vec![[0u8; 2]; n * S3];
    let mut dec = ruzstd::decoding::StreamingDecoder::new(level.data).map_err(|e| format!("zstd: {e}"))?;
    dec.read_exact(bytemuck::cast_slice_mut(&mut slots)).map_err(|e| format!("zstd: {e}"))?;
    let palette: Vec<u16> = serde_json::from_value(get("palette")?).map_err(|e| format!("palette: {e}"))?;
    if slots.iter().any(|t| t[1] as usize >= palette.len()) {
        return Err("a palette index past the palette".into());
    }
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
    Ok(FieldBuild { f: field, table, slots, palette })
}

/// The GPU bytes of a field file's field (its brick slots and table), from its header.
#[cfg(not(target_arch = "wasm32"))]
pub fn gpu_bytes(bytes: &[u8]) -> Option<u64> {
    let r = ktx2::Reader::new(bytes).ok()?;
    let meta = r.key_value_data().find(|(k, _)| *k == META_KEY)?.1;
    let m = serde_json::from_slice::<serde_json::Value>(meta).ok()?;
    let dims: [usize; 3] = serde_json::from_value(m.get("dims")?.clone()).ok()?;
    let levels = m.get("levels")?.as_array()?.len();
    let bricks: usize = (0..levels).map(|k| level_nb(dims.map(|d| (d - 1) / 8), k).iter().product::<usize>()).sum();
    Some(r.header().pixel_depth as u64 * 81 * 2 + bricks as u64 * 4)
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
/// Returns (files baked, files present, bytes of the files).
#[cfg(not(target_arch = "wasm32"))]
pub fn bake_missing(srcs: &[FieldSrc], assets: &std::path::Path) -> (usize, usize, u64) {
    use rayon::prelude::*;
    let todo: Vec<(&FieldSrc, std::path::PathBuf)> =
        srcs.iter().filter(|s| has_triangles(s)).map(|s| (s, assets.join(field_path(&field_key(s))))).collect();
    let missing: Vec<_> = todo.iter().filter(|(_, p)| !p.exists()).collect();
    if let Some((_, p)) = missing.first() {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    }
    missing.par_iter().for_each(|(s, p)| {
        let bytes = encode(&build_field(s).expect("a source with triangles bakes a field"));
        // written whole under a temporary name, then renamed: a reader never sees part of a file
        let tmp = p.with_extension("part");
        std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, p)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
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
        assert_eq!((&d.table, &d.slots, &d.palette), (&s.table, &s.slots, &s.palette));
        // the sparse field reads the shapes' distance: inside the cube, on its face, outside near and far; beyond the
        // band a lower bound within about a voxel of the level whose band reaches the distance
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
                // the level whose band (4 voxels) reaches the distance has a voxel of about a quarter of it
                let voxel = want.abs() / 2.0;
                // (the sphere's triangles lie inside it: their distance a little more)
                assert!(got.abs() <= want.abs() + 0.5 * h && (got > 0.0) == (want > 0.0), "{p:?}: {got} is no lower bound of {want}");
                assert!(got.abs() >= want.abs() - voxel, "{p:?}: {got} is more than a voxel ({voxel}) under {want}");
            }
        }
        println!("{} levels, {} slots for {} level-0 bricks", s.f.levels.len(), s.slots.len() / S3, s.f.dims.map(|d| (d - 1) / 8).iter().product::<usize>());
    }
}

