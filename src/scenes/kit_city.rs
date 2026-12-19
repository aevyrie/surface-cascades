//! Bevy city: a procedural city after Bevy's bevy_city example (examples/large_scenes/bevy_city: its block layout,
//! pieces and densities), static and without its cars. A grid of blocks, each with a crossroad at its corner, a road
//! along two of its sides and, by a smooth noise of its position, a forest, houses, mid-rise or high-rise buildings,
//! kitbashed from Kenney's city kits (CC0, assets/third_party/kenney-city), at UNIT metres per kit unit.
//!
//! It is generated at load from a seed and a size (blocks per side): scene `bevy-city` (SEED, SIZE),
//! `bevy-city:<seed>` or `bevy-city:<seed>:<size>`. The generator writes a glb: the kit's
//! (assets/scenes/kenney-city-kit.glb, one mesh per piece and texture: tools/scenes/kenney_city_kit.py) with a node per
//! placed piece, the cameras, a sun and a sky, served from memory (assets.rs `provide`); the scene loads from it as
//! any glTF scene does (gltf_scene.rs, mesh.rs). Every placement of a piece is an instance of the piece's field, baked
//! in the piece's own frame (sdf.rs), so the fields are the kit's whatever the seed and size: `--bake-fields` bakes
//! them from the default city, which places every piece at every scale the layout uses (test
//! `default_city_places_every_piece`).

use bevy::math::{Mat3, Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};

/// The scene key (and its menu entry, scenes::SCENES).
pub const KEY: &str = "bevy-city";
/// The kit the city is built from.
pub const KIT: &str = "assets/scenes/kenney-city-kit.glb";
/// The default city: SIZE × SIZE blocks.
pub const SEED: u64 = 5;
pub const SIZE: u32 = 12;
/// Metres per kit unit: a road tile is UNIT wide, a suburban house about 1.5 UNIT long, a skyscraper 2.9 UNIT tall.
const UNIT: f32 = 8.0;
/// Level-0 probe spacing (m): the kit's finest parts (window frames, fence rails) are about 0.3 m, and a field voxel
/// is 0.64 spacings (sdf.rs), 8 cm.
const PROBE_SPACING: f32 = 0.125;
/// A block's pitch (kit units): its crossroad, then its roads and its lots (Bevy's 5.5 × 4).
const PITCH_X: f32 = 5.5;
const PITCH_Z: f32 = 4.0;

/// The kit's textures by kit (its meshes are `<piece>/<texture>`).
const COMMERCIAL_TEX: &[&str] = &["colormap", "variation-a", "variation-b"];
const SUBURBAN_TEX: &[&str] = &["colormap", "variation-a", "variation-b", "variation-c"];
/// Buildings by density.
const HIGH: &[&str] = &["building-skyscraper-a", "building-skyscraper-b", "building-skyscraper-c", "building-skyscraper-d", "building-skyscraper-e", "building-m", "building-l"];
const MEDIUM: &[&str] = &["building-a", "building-b", "building-c", "building-d", "building-f", "building-g", "building-h"];
const LOW: &[&str] = &[
    "building-type-b", "building-type-c", "building-type-d", "building-type-e", "building-type-f", "building-type-g", "building-type-h", "building-type-i",
    "building-type-k", "building-type-l", "building-type-o", "building-type-u",
];

/// The city of a scene key: (seed, size) for `bevy-city`, `bevy-city:<seed>`, `bevy-city:<seed>:<size>`.
pub fn params(key: &str) -> Option<(u64, u32)> {
    let mut it = key.split(':');
    if it.next()? != KEY {
        return None;
    }
    let seed = it.next().map_or(Some(SEED), |s| s.parse().ok())?;
    let size = it.next().map_or(Some(SIZE), |s| s.parse().ok())?;
    (it.next().is_none() && size >= 1).then_some((seed, size))
}

/// A placed piece: its kit mesh, position (kit units), turn about +y (radians), scale.
#[derive(Clone, Debug)]
pub struct Placed {
    pub mesh: String,
    pub pos: Vec3,
    pub turn: f32,
    pub scale: Vec3,
}

/// SplitMix64: the layout's random numbers, the same on every platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// uniform in [0, 1)
    fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Smooth value noise in [0, 1]: a random value per integer lattice point, blended by smoothstep (Bevy uses OpenSimplex
/// noise, mapped to [0, 1], at the same frequency).
fn noise(seed: u64, x: f32, z: f32) -> f32 {
    let (ix, iz) = (x.floor(), z.floor());
    let at = |i: f32, j: f32| Rng(seed ^ (i as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)).f32();
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v) = (s(x - ix), s(z - iz));
    let a = at(ix, iz) + (at(ix + 1.0, iz) - at(ix, iz)) * u;
    let b = at(ix, iz + 1.0) + (at(ix + 1.0, iz + 1.0) - at(ix, iz + 1.0)) * u;
    a + (b - a) * v
}

/// Buildings of one density drawn from a shuffled deck of every (building, texture), shuffled again when it runs out:
/// every combination comes up as often as the others.
struct Deck {
    all: Vec<String>,
    left: Vec<String>,
}

impl Deck {
    fn new(pieces: &[&str], texs: &[&str]) -> Self {
        Deck { all: pieces.iter().flat_map(|p| texs.iter().map(move |t| format!("{p}/{t}"))).collect(), left: vec![] }
    }

    fn draw(&mut self, rng: &mut Rng) -> String {
        if self.left.is_empty() {
            self.left = self.all.clone();
            for i in (1..self.left.len()).rev() {
                self.left.swap(i, rng.below(i + 1));
            }
        }
        self.left.pop().unwrap()
    }
}

/// The city's pieces: Bevy's spawn_city (generate_city.rs) without the cars, in kit units.
pub fn layout(seed: u64, size: u32) -> Vec<Placed> {
    let mut rng = Rng(seed);
    let noise_seed = rng.next();
    let mut out: Vec<Placed> = vec![];
    let mut put = |mesh: &str, pos: Vec3, turn: f32, scale: Vec3| out.push(Placed { mesh: mesh.into(), pos, turn, scale });
    let [mut high, mut medium, mut low] = [Deck::new(HIGH, COMMERCIAL_TEX), Deck::new(MEDIUM, COMMERCIAL_TEX), Deck::new(LOW, SUBURBAN_TEX)];
    let half = size as i32 / 2;
    for bx in -half..size as i32 - half {
        for bz in -half..size as i32 - half {
            let o = Vec3::new(bx as f32 * PITCH_X, 0.0, bz as f32 * PITCH_Z);
            let at = |x: f32, y: f32, z: f32| o + Vec3::new(x, y, z);
            // the crossroad at the block's corner, a road along x and one along z (one road piece stretched)
            put("road-crossroad-path/colormap", o, 0.0, Vec3::ONE);
            put("road-straight/colormap", at(2.75, 0.0, 0.0), 0.0, Vec3::new(4.5, 1.0, 1.0));
            put("road-straight/colormap", at(0.0, 0.0, 2.0), FRAC_PI_2, Vec3::new(3.0, 1.0, 1.0));
            let density = noise(noise_seed, o.x * 0.025, o.z * 0.025);
            let (forest, low_density, medium_density) = (0.45, 0.6, 0.7);
            // the ground of the lots, grass in forests and suburbs; its top a hair under the roads'
            let tile = if density < low_density { "tile-low/grass" } else { "tile-low/colormap" };
            put(tile, at(2.75, -0.0005, 2.0), 0.0, Vec3::new(4.5, 1.0, 3.0));
            if density < forest {
                for x in 0..=12 {
                    for z in 0..=8 {
                        let p = at(0.75 + x as f32 * 0.325, 0.0, 0.85 + z as f32 * 0.3);
                        match rng.below(3) {
                            1 => put("tree-small/colormap", p, 0.0, Vec3::ONE),
                            2 => put("tree-large/colormap", p, 0.0, Vec3::ONE),
                            _ => {}
                        }
                    }
                }
            } else if density < low_density {
                // houses facing both roads, a fence between their gardens, a row of trees at either end
                for x in 1..=2 {
                    let x = x as f32 * 1.8;
                    put(&low.draw(&mut rng), at(x, 0.0, 1.25), 0.0, Vec3::ONE);
                    put(&low.draw(&mut rng), at(x, 0.0, 2.75), PI, Vec3::ONE);
                }
                for i in 0..=6 {
                    put("fence/colormap", at(2.75, 0.0, 0.75 + i as f32 * 0.4), FRAC_PI_2, Vec3::ONE);
                }
                for z in 0..=8 {
                    let z = 0.75 + z as f32 * 0.3;
                    put("tree-small/colormap", at(0.75, 0.0, z), 0.0, Vec3::ONE);
                    put("tree-small/colormap", at(4.75, 0.0, z), 0.0, Vec3::ONE);
                }
            } else if density < medium_density {
                // two rows of buildings back to back across a fenced stone path lined with trees
                for i in 1..=5 {
                    let x = i as f32 * 0.9;
                    put(&medium.draw(&mut rng), at(x, 0.0, 1.0), 0.0, Vec3::ONE);
                    // two pairs of trees after each building but the last, one pair after it
                    for tx in if i < 5 { &[0.0, 0.5][..] } else { &[0.0][..] } {
                        put("tree-large/colormap", at(tx + x, 0.0, 1.75), 0.0, Vec3::ONE);
                        put("tree-large/colormap", at(tx + x, 0.0, 2.25), 0.0, Vec3::ONE);
                    }
                    put(&medium.draw(&mut rng), at(x, 0.0, 3.0), PI, Vec3::ONE);
                }
                for x in 0..=10 {
                    let x = 0.75 + x as f32 * 0.4;
                    put("path-stones-long/colormap", at(x, 0.02, 2.0), FRAC_PI_2, Vec3::new(1.0, 2.0, 1.0));
                    put("fence/colormap", at(x, 0.02, 1.85), 0.0, Vec3::ONE);
                    put("fence/colormap", at(x, 0.02, 2.15), 0.0, Vec3::ONE);
                }
            } else {
                for x in 0..3 {
                    let x = 1.25 + x as f32 * 1.5;
                    put(&high.draw(&mut rng), at(x, 0.0, 1.25), 0.0, Vec3::ONE);
                    put(&high.draw(&mut rng), at(x, 0.0, 2.75), PI, Vec3::ONE);
                }
            }
        }
    }
    out
}

/// A camera's node rotation: its -z along `fw`, its +y up.
fn look(fw: Vec3) -> Quat {
    let f = fw.normalize();
    let r = f.cross(Vec3::Y).normalize();
    Quat::from_mat3(&Mat3::from_cols(r, r.cross(f), -f))
}

/// The cameras (metres): (name, eye, target). The first is the scene's camera: high above the roofs, so it lies in
/// no piece's field (the bake's empty-space hints, sdf.rs) and the fields are the same for every city.
fn cameras() -> [(&'static str, Vec3, Vec3); 3] {
    let u = UNIT;
    [
        // Bevy's starting view
        ("overview", Vec3::new(15.0, 10.0, 20.0) * u, Vec3::ZERO),
        // down the road along x at z = 0, between the blocks either side of it
        ("street", Vec3::new(0.85 * u, 1.7, 0.2 * u), Vec3::new(5.0 * u, 4.0, -0.1 * u)),
        // over the same road at rooftop height
        ("avenue", Vec3::new(-0.5 * u, 28.0, 0.0), Vec3::new(9.0 * u, 2.0, 2.5 * u)),
    ]
}

/// Write the city's glb (the kit's, with its nodes, cameras, sun and sky) where `read` finds it (assets.rs
/// `provide`), and return its glTF scene spec.
pub fn generate(seed: u64, size: u32) -> &'static str {
    let t0 = bevy::platform::time::Instant::now();
    let kit = crate::assets::read(&crate::assets::file(KIT)).unwrap_or_else(|e| panic!("{e}"));
    let glb = gltf::binary::Glb::from_slice(&kit).unwrap_or_else(|e| panic!("{KIT}: {e}"));
    let mut doc: serde_json::Value = serde_json::from_slice(&glb.json).unwrap_or_else(|e| panic!("{KIT}: {e}"));
    let meshes: std::collections::HashMap<String, usize> =
        doc["meshes"].as_array().into_iter().flatten().enumerate().filter_map(|(i, m)| Some((m["name"].as_str()?.to_string(), i))).collect();
    let v3 = |v: Vec3| serde_json::json!([v.x, v.y, v.z]);
    let q4 = |q: Quat| serde_json::json!([q.x, q.y, q.z, q.w]);
    let mut nodes = vec![];
    let cams = cameras();
    for (name, eye, target) in cams {
        nodes.push(serde_json::json!({"name": name, "camera": 0, "translation": v3(eye), "rotation": q4(look(target - eye))}));
    }
    // the sun: from Bevy's direction (1, 0.15, 1), higher, so the streets have sunlit patches; a clear sky
    let sun = Vec3::new(1.0, 0.8, 1.0).normalize();
    nodes.push(serde_json::json!({"name": "sun", "rotation": q4(Quat::from_rotation_arc(Vec3::Z, sun)), "extensions": {"KHR_lights_punctual": {"light": 0}}}));
    let pieces = layout(seed, size);
    for p in &pieces {
        let m = *meshes.get(&p.mesh).unwrap_or_else(|| panic!("{KIT} has no mesh {:?}", p.mesh));
        nodes.push(serde_json::json!({
            "name": p.mesh, "mesh": m, "translation": v3(p.pos * UNIT), "rotation": q4(Quat::from_rotation_y(p.turn)), "scale": v3(p.scale * UNIT),
        }));
    }
    // the benchmark flies from the street up the avenue to the overview
    let bench: Vec<serde_json::Value> = [1, 2, 0].map(|i| cams[i]).iter().map(|(_, e, t)| serde_json::json!([e.x, e.y, e.z, t.x, t.y, t.z])).collect();
    doc["cameras"] = serde_json::json!([{"type": "perspective", "perspective": {"yfov": 60f32.to_radians(), "znear": 0.05, "zfar": 3000.0, "aspectRatio": 1.6}}]);
    doc["extensions"]["KHR_lights_punctual"] = serde_json::json!({"lights": [{"type": "directional", "color": [1.0, 0.885, 0.73], "intensity": 13.0}]});
    let used = doc["extensionsUsed"].as_array().cloned().unwrap_or_default();
    if !used.iter().any(|e| e == "KHR_lights_punctual") {
        doc["extensionsUsed"] = serde_json::Value::Array([used, vec!["KHR_lights_punctual".into()]].concat());
    }
    let n = nodes.len();
    doc["nodes"] = serde_json::Value::Array(nodes);
    doc["scene"] = 0.into();
    doc["scenes"] = serde_json::json!([{
        "name": format!("{KEY} {seed} {size}"),
        "nodes": (0..n).collect::<Vec<_>>(),
        "extras": {"sky": [0.36, 0.45, 0.63], "exposure": 1.0, "probe_spacing": PROBE_SPACING, "bench": bench},
    }]);
    let json = serde_json::to_vec(&doc).unwrap();
    let bytes = gltf::binary::Glb { header: glb.header, json: json.into(), bin: glb.bin.clone() }.to_vec().unwrap_or_else(|e| panic!("{KEY}: {e}"));
    let spec = format!("assets/scenes/{KEY}-{seed}-{size}.glb");
    crate::assets::provide(&crate::assets::file(&spec), bytes);
    println!("{KEY}: seed {seed}, size {size}: {} pieces, {:.0} ms", pieces.len(), t0.elapsed().as_secs_f64() * 1e3);
    Box::leak(spec.into_boxed_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every piece the layout can place, at every scale it places it at, is placed by the default city, so baking the
    /// default city's fields (`--bake-fields`) bakes every city's; and the kit has a mesh for each.
    #[test]
    fn default_city_places_every_piece() {
        let key = |p: &Placed| (p.mesh.clone(), p.scale.to_array().map(|v| (v * 1e5) as i64));
        let placed: std::collections::BTreeSet<_> = layout(SEED, SIZE).iter().map(key).collect();
        let mut all = std::collections::BTreeSet::new();
        for p in [HIGH, MEDIUM].concat() {
            for t in COMMERCIAL_TEX {
                all.insert(format!("{p}/{t}"));
            }
        }
        for p in LOW {
            for t in SUBURBAN_TEX {
                all.insert(format!("{p}/{t}"));
            }
        }
        // every other piece at the scales the layout uses, from a city of many blocks
        let many: std::collections::BTreeSet<_> = (0..8).flat_map(|s| layout(s, 16)).map(|p| key(&p)).collect();
        let names: std::collections::BTreeSet<String> = many.iter().map(|k| k.0.clone()).collect();
        assert!(all.is_subset(&names), "a layout of many blocks misses {:?}", all.difference(&names).collect::<Vec<_>>());
        let missing: Vec<_> = many.difference(&placed).collect();
        assert!(missing.is_empty(), "the default city ({SEED}, {SIZE}) misses {missing:?}");
        let raw = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KIT)).unwrap();
        let doc = gltf::Gltf::from_slice(&raw).unwrap();
        let kit: std::collections::BTreeSet<String> = doc.meshes().filter_map(|m| m.name().map(String::from)).collect();
        assert!(names.is_subset(&kit), "the kit lacks {:?}", names.difference(&kit).collect::<Vec<_>>());
        let counts = |s: u64, n: u32| {
            let l = layout(s, n);
            let b = l.iter().filter(|p| p.mesh.starts_with("building")).count();
            (l.len(), b)
        };
        println!("default city: {:?} pieces, buildings", counts(SEED, SIZE));
    }

    #[test]
    fn params_of_keys() {
        assert_eq!(params("bevy-city"), Some((SEED, SIZE)));
        assert_eq!(params("bevy-city:7"), Some((7, SIZE)));
        assert_eq!(params("bevy-city:7:4"), Some((7, 4)));
        assert_eq!(params("bevy-city:x"), None);
        assert_eq!(params("bevy-city:1:0"), None);
        assert_eq!(params("city"), None);
    }
}
