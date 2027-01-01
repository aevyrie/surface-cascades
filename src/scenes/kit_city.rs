//! Bevy city: a procedural city after Bevy's bevy_city example (examples/large_scenes/bevy_city: its block layout,
//! pieces and densities), static and without its cars. A grid of blocks, each with a crossroad at its corner, a road
//! along two of its sides and, by a smooth noise of its position, a forest, houses, mid-rise or high-rise buildings,
//! kitbashed from Kenney's city kits (CC0, assets/third_party/kenney-city), at UNIT metres per kit unit, in colours of
//! our own (PAINT).
//!
//! It is generated at load from a seed and a size (blocks per side): scene `bevy-city` (SEED, SIZE),
//! `bevy-city:<seed>` or `bevy-city:<seed>:<size>`; `bevy-city-dusk` is the same city at dusk, with street lamps and lit signs (LOOKS). The generator writes a glb: the kit's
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
/// Kenney's street lamp (City Kit Roads, CC0), in kit units: a post on a square foot, and an arm along -z whose underside ends
/// in a panel.
const LAMP: &[u8] = include_bytes!("../../assets/third_party/kenney-city/city-kit-roads-2.2/light-square.glb");
/// The swatch of its panel in its own kit's colour map.
const LAMP_PANEL: (u32, u32) = (2, 4);
/// Its post's colour (linear): dark iron.
const LAMP_POST: [f32; 4] = [0.05, 0.055, 0.06, 1.0];
/// How far its light reaches (m): bevy's default for a point light.
const LAMP_RANGE: f32 = 20.0;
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

/// A swatch of the kits' colour maps, which are 4 x 8 cells (row, column), each a flat colour on its left half and that
/// colour's gradient on its right.
type Swatch = (u32, u32, [u8; 3]);
/// The cells by what they colour. Buildings: the window frames, ledges and gutters; the walls; the ground floors and flat
/// roofs; the houses' roofs. Roads: the roadway, the pavement and the kerb.
const FRAMES: (u32, u32) = (2, 0);
const WALLS: (u32, u32) = (2, 3);
const BASE: (u32, u32) = (2, 1);
const ROOF: (u32, u32) = (1, 0);
const ROADWAY: (u32, u32) = (3, 7);
const PAVEMENT: (u32, u32) = (3, 1);
const KERB: (u32, u32) = (3, 0);

const fn on(at: (u32, u32), c: [u8; 3]) -> Swatch {
    (at.0, at.1, c)
}

/// The colours (sRGB) that replace the kit's, per texture (`<kit>/<texture>`): bold walls over pale stone streets, which pass
/// the sun's light on to what stands in the shade. What a texture colours has one hue, so that its bounce has it too.
const PAINT: &[(&str, &[Swatch])] = &[
    ("roads/colormap", &[on(ROADWAY, [176, 164, 150]), on(PAVEMENT, [206, 192, 172]), on(KERB, [226, 214, 196])]),
    ("commercial/colormap", &[on(FRAMES, [226, 92, 58]), on(WALLS, [246, 196, 160]), on(BASE, [120, 52, 44])]),
    ("commercial/variation-a", &[on(FRAMES, [244, 236, 220]), on(WALLS, [250, 222, 176]), on(BASE, [70, 120, 128])]),
    ("commercial/variation-b", &[on(FRAMES, [244, 176, 44]), on(WALLS, [252, 226, 160]), on(BASE, [140, 78, 40])]),
    ("suburban/colormap", &[on(FRAMES, [246, 240, 224]), on(WALLS, [250, 236, 210]), on(ROOF, [206, 82, 50])]),
    ("suburban/variation-a", &[on(FRAMES, [232, 108, 104]), on(WALLS, [250, 206, 190]), on(ROOF, [150, 60, 60])]),
    ("suburban/variation-b", &[on(FRAMES, [246, 190, 72]), on(WALLS, [252, 230, 176]), on(ROOF, [190, 86, 44])]),
    ("suburban/variation-c", &[on(FRAMES, [64, 164, 176]), on(WALLS, [198, 232, 226]), on(ROOF, [206, 104, 62])]),
];

/// How the city is lit.
struct Look {
    /// the end of its scene key: `bevy-city<name>`
    name: &'static str,
    /// towards the sun, its colour and its irradiance (W/m²)
    sun: Vec3,
    sun_col: [f32; 3],
    sun_power: f32,
    /// the sky (sky.rs): how much of the light of the photograph `sky_map`
    sky: [f32; 3],
    sky_map: &'static str,
    /// where the photograph has its sun, in degrees about the vertical axis (from +x toward +z): it is turned so that
    /// this stands over the city's
    sky_sun: f32,
    exposure: f32,
    /// the radiances of the lit signs over the pavements, in turn (none: no signs)
    signs: &'static [[f32; 3]],
    /// the radiance of the street lamps' panels (none: no lamps)
    lamps: Option<[f32; 3]>,
}

const LOOKS: &[Look] = &[
    // The sun stands over the streets along x, a little to one side: it lights one row of fronts and a strip of the street,
    // and these the row in the shade. The sky is dim beside it, so the shade takes its colour from the walls around it.
    Look { name: "", sun: Vec3::new(-0.5, 0.95, 0.5), sun_col: [1.0, 0.9, 0.76], sun_power: 15.0, sky: [0.4, 0.4, 0.4], sky_map: "assets/scenes/sky/kloofendal-haze.jpg", sky_sun: 214.2, exposure: 0.9, signs: &[], lamps: None },
    // The last sun on the upper floors under an evening sky, and streets lit by their lamps and signs. The sky is dim enough that the
    // signs' colour shows on the streets from above too. A sign's weakest channel is weak enough to keep its
    // colour in the picture.
    Look {
        name: "-dusk",
        sun: Vec3::new(-0.9, 0.3, 0.3),
        sun_col: [1.0, 0.42, 0.24],
        sun_power: 1.6,
        sky: [0.07, 0.07, 0.08],
        sky_map: "assets/scenes/sky/belfast-sunset.jpg",
        sky_sun: 217.7,
        exposure: 2.2,
        signs: &[[5.0, 0.12, 1.1], [0.08, 1.6, 2.6], [5.0, 0.8, 0.05], [1.1, 0.14, 4.0]],
        lamps: Some([110.0, 62.0, 26.0]),
    },
];

/// The look of a scene key and what follows it: `bevy-city<name>`, `bevy-city<name>:...`.
fn look_of(key: &str) -> Option<(&'static Look, Option<&str>)> {
    let (name, rest) = match key.split_once(':') {
        Some((name, rest)) => (name, Some(rest)),
        None => (key, None),
    };
    let look = LOOKS.iter().find(|l| name.strip_prefix(KEY) == Some(l.name))?;
    Some((look, rest))
}

/// The city of a scene key: (seed, size) for `bevy-city`, `bevy-city:<seed>`, `bevy-city:<seed>:<size>`, and the same after
/// `bevy-city-dusk`.
pub fn params(key: &str) -> Option<(u64, u32)> {
    let mut it = look_of(key)?.1.into_iter().flat_map(|r| r.split(':'));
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

/// A sign's board (kit units): it stands out over the pavement from a building's front, its faces along the street.
const SIGN: Vec3 = Vec3::new(0.05, 0.7, 0.26);

/// The lit signs of a city's pieces, one to every third commercial building: (centre, which colour).
fn signs(pieces: &[Placed], colours: usize) -> Vec<(Vec3, usize)> {
    let of = |p: &Placed, set: &[&str]| p.mesh.split_once('/').is_some_and(|(m, _)| set.contains(&m));
    let fronts = pieces.iter().filter(|p| of(p, HIGH) || of(p, MEDIUM));
    // (the layout goes from one row to the other and back, so a step of three takes both in turn)
    // (every `colours` signs the order moves on by one, so a side of a street gets all the colours)
    fronts
        .step_by(3)
        .enumerate()
        .map(|(i, p)| {
            // the row's fronts stand half a unit from the middle of the road before them
            let road = (p.pos.z / PITCH_Z).round() * PITCH_Z;
            let side = (p.pos.z - road).signum();
            let up = 1.05 + 0.1 * (i % 3) as f32;
            (Vec3::new(p.pos.x + 0.36, up, road + side * (0.54 - 0.5 * SIGN.z)), (i + i / colours) % colours)
        })
        .collect()
}

/// The street lamps of a city of size × size blocks, whatever stands on them: (foot, turn about +y). They stand on the
/// pavements of every road between its crossroads, 1.5 units (12 m) apart, on one side and the other in turn, their arms over
/// the roadway.
fn lamps(size: u32) -> Vec<(Vec3, f32)> {
    let half = size as i32 / 2;
    let blocks = (-half..size as i32 - half).flat_map(|x| (-half..size as i32 - half).map(move |z| Vec3::new(x as f32 * PITCH_X, 0.0, z as f32 * PITCH_Z)));
    let side = |i: i32| if i % 2 == 0 { -1.0f32 } else { 1.0 };
    let (out, up) = (0.45, 0.02); // the middle of the pavement, and its height
    blocks
        .flat_map(|o| {
            let along_x = (0..3).map(move |i| (o + Vec3::new(1.25 + 1.5 * i as f32, up, out * side(i)), if side(i) > 0.0 { 0.0 } else { PI }));
            let along_z = (0..2).map(move |i| (o + Vec3::new(out * side(i), up, 1.25 + 1.5 * i as f32), FRAC_PI_2 * side(i)));
            along_x.chain(along_z)
        })
        .collect()
}

/// The lamp's corners and normals, and the triangles of its post and arm and of its panel.
fn lamp() -> (Vec<Vec3>, Vec<Vec3>, [Vec<u16>; 2]) {
    let gltf::Gltf { document, blob } = gltf::Gltf::from_slice(LAMP).expect("the lamp's glb");
    let prim = document.meshes().next().and_then(|m| m.primitives().next()).expect("the lamp's mesh");
    let r = prim.reader(|_| blob.as_deref());
    let pos = r.read_positions().expect("the lamp's corners").map(Vec3::from_array).collect();
    let nrm = r.read_normals().expect("the lamp's normals").map(Vec3::from_array).collect();
    let uv: Vec<[f32; 2]> = r.read_tex_coords(0).expect("the lamp's texture coordinates").into_f32().collect();
    let idx: Vec<u16> = r.read_indices().expect("the lamp's triangles").into_u32().map(|i| i as u16).collect();
    let mut parts = [vec![], vec![]];
    for t in idx.chunks_exact(3) {
        let [u, v] = [0, 1].map(|k| t.iter().map(|&i| uv[i as usize][k]).sum::<f32>() / 3.0);
        parts[usize::from(((v * 4.0) as u32, (u * 8.0) as u32) == LAMP_PANEL)].extend(t);
    }
    (pos, nrm, parts)
}

/// A closed box of size `s` about the origin: positions, normals, indices.
fn board(s: Vec3) -> (Vec<Vec3>, Vec<Vec3>, Vec<u16>) {
    let (mut pos, mut nrm, mut idx) = (vec![], vec![], vec![]);
    for a in 0..3 {
        for side in [-1.0f32, 1.0] {
            let mut e = [Vec3::ZERO; 3];
            for (k, e) in e.iter_mut().enumerate() {
                e[(a + k) % 3] = 0.5 * s[(a + k) % 3];
            }
            let (n, u, v) = (e[0] * side, e[1] * side, e[2]);
            let k = pos.len() as u16;
            pos.extend([n - u - v, n + u - v, n + u + v, n - u + v]);
            nrm.extend([n.normalize(); 4]);
            idx.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
    }
    (pos, nrm, idx)
}

/// A colour map with some of its swatches painted anew; a gradient keeps its shape.
fn repaint(png: &[u8], paint: &[Swatch]) -> Vec<u8> {
    let mut img = image::load_from_memory_with_format(png, image::ImageFormat::Png).unwrap_or_else(|e| panic!("{KIT}: {e}")).to_rgba8();
    let (w, h) = (img.width() / 8, img.height() / 4);
    for &(row, col, c) in paint {
        let was = *img.get_pixel(col * w + w / 4, row * h + h / 2);
        for y in row * h..(row + 1) * h {
            for x in col * w..(col + 1) * w {
                let p = img.get_pixel_mut(x, y);
                for k in 0..3 {
                    p.0[k] = (c[k] as f32 * p.0[k] as f32 / was.0[k].max(1) as f32).min(255.0) as u8;
                }
            }
        }
    }
    let mut out = std::io::Cursor::new(vec![]);
    img.write_to(&mut out, image::ImageFormat::Png).unwrap_or_else(|e| panic!("{KEY}: {e}"));
    out.into_inner()
}

/// A camera's node rotation: its -z along `fw`, its +y up.
fn aim(fw: Vec3) -> Quat {
    let f = fw.normalize();
    let r = f.cross(Vec3::Y).normalize();
    Quat::from_mat3(&Mat3::from_cols(r, r.cross(f), -f))
}

/// The sun's node rotation: its +z towards the sun (a unit vector). Written out: glam's own sums the squares in another order
/// on each platform, whose last bits then differ, and the start light is found by a hash of the generated file (light.rs), the
/// same on the web as where it is recorded.
fn sun_rotation(sun: Vec3) -> Quat {
    let (x, y, w) = (-sun.y, sun.x, 1.0 + sun.z);
    let l = (x * x + (y * y + w * w)).sqrt();
    Quat::from_xyzw(x / l, y / l, 0.0, w / l)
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
pub fn generate(key: &str) -> &'static str {
    let ((look, _), (seed, size)) = (look_of(key).unwrap(), params(key).unwrap());
    let t0 = bevy::platform::time::Instant::now();
    let kit = crate::assets::read(&crate::assets::file(KIT)).unwrap_or_else(|e| panic!("{e}"));
    let glb = gltf::binary::Glb::from_slice(&kit).unwrap_or_else(|e| panic!("{KIT}: {e}"));
    let mut doc: serde_json::Value = serde_json::from_slice(&glb.json).unwrap_or_else(|e| panic!("{KIT}: {e}"));
    let meshes: std::collections::HashMap<String, usize> =
        doc["meshes"].as_array().into_iter().flatten().enumerate().filter_map(|(i, m)| Some((m["name"].as_str()?.to_string(), i))).collect();
    // the kit's buffer, and after it the painted colour maps and the signs' board
    let mut bin = glb.bin.clone().unwrap_or_default().into_owned();
    let mut view = |doc: &mut serde_json::Value, bytes: &[u8]| {
        bin.resize(bin.len().next_multiple_of(4), 0);
        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
        bin.extend(bytes);
        views.len() - 1
    };
    for i in 0..doc["images"].as_array().map_or(0, |a| a.len()) {
        let Some((_, paint)) = PAINT.iter().find(|p| doc["images"][i]["name"] == p.0) else { continue };
        let v = &doc["bufferViews"][doc["images"][i]["bufferView"].as_u64().unwrap() as usize];
        let (at, len) = (v["byteOffset"].as_u64().unwrap_or(0) as usize, v["byteLength"].as_u64().unwrap() as usize);
        let png = repaint(&glb.bin.as_ref().unwrap()[at..at + len], paint);
        doc["images"][i]["bufferView"] = view(&mut doc, &png).into();
    }
    let v3 = |v: Vec3| serde_json::json!([v.x, v.y, v.z]);
    let q4 = |q: Quat| serde_json::json!([q.x, q.y, q.z, q.w]);
    let mut nodes = vec![];
    let cams = cameras();
    for (name, eye, target) in cams {
        nodes.push(serde_json::json!({"name": name, "camera": 0, "translation": v3(eye), "rotation": q4(aim(target - eye))}));
    }
    let (sun, colour, power) = (look.sun.normalize(), look.sun_col, look.sun_power);
    let sky_map = serde_json::json!({"map": look.sky_map, "turn": sun.z.atan2(sun.x).to_degrees() - look.sky_sun});
    nodes.push(serde_json::json!({"name": "sun", "rotation": q4(sun_rotation(sun)), "extensions": {"KHR_lights_punctual": {"light": 0}}}));
    let pieces = layout(seed, size);
    for p in &pieces {
        let m = *meshes.get(&p.mesh).unwrap_or_else(|| panic!("{KIT} has no mesh {:?}", p.mesh));
        nodes.push(serde_json::json!({
            "name": p.mesh, "mesh": m, "translation": v3(p.pos * UNIT), "rotation": q4(Quat::from_rotation_y(p.turn)), "scale": v3(p.scale * UNIT),
        }));
    }
    let n_lamps = if look.lamps.is_some() { lamps(size).len() } else { 0 };
    // corners, normals and lists of triangles in the file: the first one's accessor, the others after it
    let mut shape = |doc: &mut serde_json::Value, pos: &[Vec3], nrm: &[Vec3], parts: &[Vec<u16>]| {
        let bytes = |v: &[Vec3]| v.iter().flat_map(|p| p.to_array()).flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let (lo, hi) = pos.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let (p, n) = (view(doc, &bytes(pos)), view(doc, &bytes(nrm)));
        let idx: Vec<_> = parts.iter().map(|i| (view(doc, &i.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>()), i.len())).collect();
        let accs = doc["accessors"].as_array_mut().unwrap();
        let a = accs.len();
        accs.push(serde_json::json!({"bufferView": p, "componentType": 5126, "count": pos.len(), "type": "VEC3", "min": v3(lo), "max": v3(hi)}));
        accs.push(serde_json::json!({"bufferView": n, "componentType": 5126, "count": nrm.len(), "type": "VEC3"}));
        accs.extend(idx.iter().map(|(v, n)| serde_json::json!({"bufferView": v, "componentType": 5123, "count": n, "type": "SCALAR"})));
        a
    };
    let glowing = |name: String, c: &[f32; 3]| {
        let most = c.iter().fold(0.0f32, |a, b| a.max(*b));
        serde_json::json!({
            "name": name, "pbrMetallicRoughness": {"baseColorFactor": [0.05, 0.05, 0.05, 1.0], "metallicFactor": 0.0},
            "emissiveFactor": c.map(|x| x / most), "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": most}},
        })
    };
    if !look.signs.is_empty() {
        let (pos, nrm, idx) = board(SIGN);
        let a = shape(&mut doc, &pos, &nrm, &[idx]);
        let first = doc["meshes"].as_array().unwrap().len();
        for (i, c) in look.signs.iter().enumerate() {
            let mats = doc["materials"].as_array_mut().unwrap();
            mats.push(glowing(format!("sign-{i}"), c));
            let m = mats.len() - 1;
            doc["meshes"].as_array_mut().unwrap().push(serde_json::json!({"name": format!("sign/{i}"), "primitives": [{"attributes": {"POSITION": a, "NORMAL": a + 1}, "indices": a + 2, "material": m}]}));
        }
        for (at, c) in signs(&pieces, look.signs.len()) {
            nodes.push(serde_json::json!({"name": "sign", "mesh": first + c, "translation": v3(at * UNIT), "scale": v3(Vec3::splat(UNIT))}));
        }
    }
    if let Some(c) = &look.lamps {
        let (pos, nrm, parts) = lamp();
        let a = shape(&mut doc, &pos, &nrm, &parts);
        let mats = doc["materials"].as_array_mut().unwrap();
        let m = mats.len();
        mats.push(serde_json::json!({"name": "lamp-post", "pbrMetallicRoughness": {"baseColorFactor": LAMP_POST, "metallicFactor": 0.0, "roughnessFactor": 0.5}}));
        mats.push(glowing("lamp-panel".into(), c));
        let of = |k: usize| serde_json::json!({"attributes": {"POSITION": a, "NORMAL": a + 1}, "indices": a + 2 + k, "material": m + k});
        let meshes = doc["meshes"].as_array_mut().unwrap();
        meshes.push(serde_json::json!({"name": "street-lamp", "primitives": [of(0), of(1)]}));
        let mesh = meshes.len() - 1;
        for (at, turn) in lamps(size) {
            nodes.push(serde_json::json!({
                "name": "lamp", "mesh": mesh, "translation": v3(at * UNIT), "rotation": q4(Quat::from_rotation_y(turn)), "scale": v3(Vec3::splat(UNIT)),
                "extras": {"light": "rect", "range": LAMP_RANGE},
            }));
        }
    }
    // the benchmark flies from the street up the avenue to the overview
    let bench: Vec<serde_json::Value> = [1, 2, 0].map(|i| cams[i]).iter().map(|(_, e, t)| serde_json::json!([e.x, e.y, e.z, t.x, t.y, t.z])).collect();
    doc["cameras"] = serde_json::json!([{"type": "perspective", "perspective": {"yfov": 60f32.to_radians(), "znear": 0.05, "zfar": 3000.0, "aspectRatio": 1.6}}]);
    doc["extensions"]["KHR_lights_punctual"] = serde_json::json!({"lights": [{"type": "directional", "color": colour, "intensity": power}]});
    let used = doc["extensionsUsed"].as_array().cloned().unwrap_or_default();
    let ours = ["KHR_lights_punctual", "KHR_materials_emissive_strength"].map(serde_json::Value::from);
    doc["extensionsUsed"] = serde_json::Value::Array([ours.iter().filter(|e| !used.contains(e)).cloned().collect(), used.clone()].concat());
    let n = nodes.len();
    doc["nodes"] = serde_json::Value::Array(nodes);
    doc["scene"] = 0.into();
    doc["scenes"] = serde_json::json!([{
        "name": format!("{KEY} {seed} {size}"),
        "nodes": (0..n).collect::<Vec<_>>(),
        "extras": {"sky": look.sky, "environment": sky_map, "exposure": look.exposure, "probe_spacing": PROBE_SPACING, "bench": bench},
    }]);
    bin.resize(bin.len().next_multiple_of(4), 0);
    doc["buffers"][0]["byteLength"] = bin.len().into();
    let json = serde_json::to_vec(&doc).unwrap();
    let bytes = gltf::binary::Glb { header: glb.header, json: json.into(), bin: Some(bin.into()) }.to_vec().unwrap_or_else(|e| panic!("{KEY}: {e}"));
    let spec = format!("assets/scenes/{KEY}{}-{seed}-{size}.glb", look.name);
    crate::assets::provide(&crate::assets::file(&spec), bytes);
    println!("{KEY}: seed {seed}, size {size}: {} pieces, {n_lamps} lamps, {:.0} ms", pieces.len(), t0.elapsed().as_secs_f64() * 1e3);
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

    /// Every texture and swatch PAINT names is the kit's, and a painted cell's flat half has the new colour.
    #[test]
    fn paint_covers_the_kits_swatches() {
        let raw = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KIT)).unwrap();
        let gltf::Gltf { document, blob } = gltf::Gltf::from_slice(&raw).unwrap();
        for (tex, paint) in PAINT {
            let img = document.images().find(|i| i.name() == Some(tex)).unwrap_or_else(|| panic!("the kit has no {tex}"));
            let gltf::image::Source::View { view, .. } = img.source() else { panic!("{tex} is outside the kit") };
            let png = repaint(&blob.as_ref().unwrap()[view.offset()..view.offset() + view.length()], paint);
            let out = image::load_from_memory(&png).unwrap().to_rgba8();
            for &(row, col, c) in *paint {
                let p = out.get_pixel(col * 64 + 16, row * 128 + 64);
                assert!((0..3).all(|k| p.0[k].abs_diff(c[k]) <= 1), "{tex} {row} {col}: {p:?}, not {c:?}");
            }
        }
    }

    /// The sun's rotation is the same to the last bit on every platform, and turns +z towards the sun.
    #[test]
    fn sun_rotation_is_exact() {
        for (name, bits) in [("", [0xbef386dbu32, 0xbe802c08, 0, 0x3f57e062]), ("-dusk", [0xbe3f5daf, 0xbf0f8643, 0, 0x3f4e8385])] {
            let sun = LOOKS.iter().find(|l| l.name == name).unwrap().sun.normalize();
            let q = sun_rotation(sun);
            assert_eq!(q.to_array().map(f32::to_bits), bits, "{name}: {q:?}");
            assert!((q * Vec3::Z).distance(sun) < 1e-6);
        }
    }

    /// The signs' board faces outwards.
    #[test]
    fn board_faces_out() {
        let (pos, nrm, idx) = board(SIGN);
        for t in idx.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| pos[t[k] as usize]);
            assert!((b - a).cross(c - a).dot(nrm[t[0] as usize]) > 0.0 && a.dot(nrm[t[0] as usize]) > 0.0);
        }
    }

    /// The lamp's panel faces down and is a part of its arm's end; the lamps stand on the pavements, their panels over the roadway.
    #[test]
    fn lamps_light_the_roads() {
        let (pos, _, [post, panel]) = lamp();
        assert!(post.len() > panel.len() && !panel.is_empty());
        let mut mid = Vec3::ZERO;
        for t in panel.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| pos[t[k] as usize]);
            assert!((b - a).cross(c - a).normalize().y < -0.99);
            mid += (a + b + c) / panel.len() as f32;
        }
        let all = lamps(SIZE);
        println!("default city: {} lamps", all.len());
        assert_eq!(all.len(), 5 * (SIZE * SIZE) as usize);
        // from the middle of the nearest road
        let off = |p: Vec3| [(p.x, PITCH_X), (p.z, PITCH_Z)].map(|(v, pitch)| (v - (v / pitch).round() * pitch).abs()).into_iter().fold(f32::MAX, f32::min);
        for (foot, turn) in all {
            let light = foot + Quat::from_rotation_y(turn) * mid;
            assert!((off(foot) - 0.45).abs() < 1e-3 && off(light) < 0.3, "{foot} {light}");
        }
    }

    #[test]
    fn params_of_keys() {
        assert_eq!(params("bevy-city"), Some((SEED, SIZE)));
        assert_eq!(params("bevy-city:7"), Some((7, SIZE)));
        assert_eq!(params("bevy-city:7:4"), Some((7, 4)));
        assert_eq!(params("bevy-city:x"), None);
        assert_eq!(params("bevy-city:1:0"), None);
        assert_eq!(params("city"), None);
        assert_eq!(params("bevy-city-dusk"), Some((SEED, SIZE)));
        assert_eq!(params("bevy-city-dusk:7:4"), Some((7, 4)));
        assert_eq!(params("bevy-city-dawn"), None);
    }
}
