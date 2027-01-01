//! A scene's sky map: the light that comes from beyond the scene, by direction (common.wgsl `sky_light`). A photograph of
//! a sky, equirectangular with straight up in its first row, whose 8 bits hold light in even steps (tools/sky_map.py makes
//! it: the sun taken out, haze below the horizon, its strength 1). A glTF scene names one in its extras:
//! `{"sky": [r, g, b], "environment": {"map": "assets/...jpg", "turn": degrees, "background": [r, g, b]}}`
//! (gltf_scene.rs). The map's light is multiplied by `sky`: the radiance of the uniform sky that would light an upward face
//! as much. `turn` turns the map about the vertical axis, toward a scene's sun (from +x toward +z).
//! `background`: the plain colour that the camera sees in place of the map, which still lights the scene.
//!
//! On the GPU it is a cube map; each level of it is the mean over 2x2 texels of the one before, and a ray or a reflection
//! that stands for a cone of directions reads the level whose texels are as wide.

use bevy::math::{Vec2, Vec3};

/// The map a scene asks for (Scene::sky).
#[derive(Clone, Copy, Debug)]
pub struct SkyMap {
    /// the picture, relative to the repository root
    pub path: &'static str,
    /// what the camera sees where it sees no surface, if not the map
    pub background: Option<[f32; 3]>,
}

/// texels across a face (common.wgsl SKY_TEXEL)
const FACE: usize = 512;
/// the picture's light: 0 to RANGE in even fractions, as log(1 + (K - 1) L / RANGE) / log K (tools/sky_map.py)
const RANGE: f32 = 16.0;
const K: f32 = 256.0;

/// The map ready for the GPU: its levels one after the other, each six faces (+x, -x, +y, -y, +z, -z).
pub struct Cube {
    data: Vec<u8>,
    levels: u32,
}

/// The direction through a point of a face, (0, 0) its first texel's outer corner and (1, 1) its last one's.
fn direction(face: usize, p: Vec2) -> Vec3 {
    let (u, v) = (2.0 * p.x - 1.0, 2.0 * p.y - 1.0);
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
    .normalize()
}

/// Three floats that share an exponent (Rgb9e5Ufloat).
fn rgb9e5(c: Vec3) -> u32 {
    let c = c.clamp(Vec3::ZERO, Vec3::splat(65408.0));
    let m = c.max_element();
    if m < 1e-4 {
        return 0;
    }
    let mut e = (m.log2().floor() as i32).max(-16) + 1;
    if (m / 2f32.powi(e - 9)).round() >= 512.0 {
        e += 1;
    }
    let q = (c / 2f32.powi(e - 9)).round();
    q.x as u32 | (q.y as u32) << 9 | (q.z as u32) << 18 | ((e + 15) as u32) << 27
}

/// The haze below the horizon, without the steps of its 8 bits: means over squares, up to 49 pixels wide, that reach no
/// higher than the horizon.
fn smooth_haze(px: &mut [Vec3], w: usize, h: usize) {
    let r = |y: usize| (y - h / 2).min(h - 1 - y).min(24);
    let mut sums = vec![Vec3::ZERO; w];
    let mut rows = vec![sums.clone()];   // sums down the columns
    for y in h / 2..h {
        let row = &px[y * w..(y + 1) * w];
        let n = 2 * r(y) + 1;
        let mut run = (0..n).map(|i| row[(w + i - r(y)) % w]).sum::<Vec3>();
        for (x, s) in sums.iter_mut().enumerate() {
            *s += run / n as f32;
            run += row[(x + 1 + r(y)) % w] - row[(x + w - r(y)) % w];
        }
        rows.push(sums.clone());
    }
    for y in h / 2..h {
        let (a, b) = (y - r(y) - h / 2, y + r(y) + 1 - h / 2);
        for x in 0..w {
            px[y * w + x] = (rows[b][x] - rows[a][x]) / (b - a) as f32;
        }
    }
}

impl Cube {
    /// Decode the picture `jpg` and lay it on the cube, with breaks between the faces (web).
    pub async fn new(jpg: &[u8], pause: &impl AsyncFn()) -> Result<Self, String> {
        let im = image::load_from_memory(jpg).map_err(|e| e.to_string())?.into_rgb8();
        pause().await;
        let (w, h) = (im.width() as usize, im.height() as usize);
        let light: [f32; 256] = std::array::from_fn(|i| (K.powf(i as f32 / 255.0) - 1.0) / (K - 1.0) * RANGE);
        let mut px: Vec<Vec3> = im.as_raw().chunks_exact(3).map(|c| Vec3::from_array(std::array::from_fn(|k| light[c[k] as usize]))).collect();
        smooth_haze(&mut px, w, h);
        pause().await;
        let at = |x: usize, y: usize| px[y * w + x];
        let of = |d: Vec3| {
            let u = (d.z.atan2(d.x) / std::f32::consts::TAU).rem_euclid(1.0) * w as f32 - 0.5;
            let v = (d.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
            let (x, y) = (u.rem_euclid(w as f32), v as usize);
            let (x0, fx, fy) = (x as usize % w, x.fract(), v.fract());
            let (x1, y1) = ((x0 + 1) % w, (y + 1).min(h - 1));
            at(x0, y).lerp(at(x1, y), fx).lerp(at(x0, y1).lerp(at(x1, y1), fx), fy)
        };
        let mut level: Vec<Vec<Vec3>> = vec![];
        for f in 0..6 {
            level.push((0..FACE * FACE).map(|i| of(direction(f, (Vec2::new((i % FACE) as f32, (i / FACE) as f32) + 0.5) / FACE as f32))).collect());
            pause().await;
        }
        let (mut data, mut levels, mut n) = (vec![], 0, FACE);
        loop {
            data.extend(level.iter().flatten().flat_map(|&c| rgb9e5(c).to_le_bytes()));
            levels += 1;
            if n == 1 {
                break;
            }
            n /= 2;
            for f in &mut level {
                *f = (0..n * n)
                    .map(|i| {
                        let o = i / n * 4 * n + i % n * 2;
                        (f[o] + f[o + 1] + f[o + 2 * n] + f[o + 2 * n + 1]) * 0.25
                    })
                    .collect();
            }
        }
        Ok(Self { data, levels })
    }

    /// The map of the scene, if it has one.
    pub async fn of(sky: Option<&SkyMap>, pause: &impl AsyncFn()) -> Option<Self> {
        let path = crate::assets::file(sky?.path);
        let t0 = bevy::platform::time::Instant::now();
        let bytes = crate::assets::read(&path).unwrap_or_else(|e| panic!("sky map: {e}"));
        let cube = Self::new(&bytes, pause).await.unwrap_or_else(|e| panic!("sky map {}: {e}", path.display()));
        println!("sky map {}: {:.0} ms", path.display(), t0.elapsed().as_secs_f64() * 1e3);
        Some(cube)
    }
}

/// The cube map's texture view (common.wgsl sky_tex); a single black texel a face without one.
pub fn texture(device: &wgpu::Device, queue: &wgpu::Queue, cube: Option<&Cube>) -> wgpu::TextureView {
    let none = Cube { data: vec![0; 24], levels: 1 };
    let (n, cube) = cube.map_or((1, &none), |c| (FACE as u32, c));
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sky map"),
        size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 6 },
        mip_level_count: cube.levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgb9e5Ufloat,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut at = 0;
    for l in 0..cube.levels {
        let n = n >> l;
        let len = (6 * 4 * n * n) as usize;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: l, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &cube.data[at..at + len],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * n), rows_per_image: Some(n) },
            wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 6 },
        );
        at += len;
    }
    tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::Cube), ..Default::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpack(v: u32) -> Vec3 {
        Vec3::new((v & 511) as f32, (v >> 9 & 511) as f32, (v >> 18 & 511) as f32) * 2f32.powi((v >> 27) as i32 - 24)
    }

    #[test]
    fn shared_exponent_keeps_the_light() {
        for c in [Vec3::new(0.2, 0.19, 0.18), Vec3::new(15.99, 3.0, 0.01), Vec3::splat(1.0), Vec3::splat(0.99999), Vec3::ZERO] {
            let d = (unpack(rgb9e5(c)) - c).abs().max_element();
            assert!(d <= c.max_element() / 500.0, "{c} -> {}", unpack(rgb9e5(c)));
        }
    }

    /// The map lights an upward face with 1, a downward one with less, and holds no sun.
    #[test]
    fn map_lights_an_upward_face_with_one() {
        let jpg = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/scenes/sky/kloofendal-partly-cloudy.jpg")).unwrap();
        let cube = crate::job::now(Cube::new(&jpg, &async || ())).unwrap();
        // the level 32 texels across, after the finer ones
        let at: usize = [512usize, 256, 128, 64].iter().map(|n| 6 * n * n).sum();
        let (mut up, mut down) = (0.0, 0.0);
        for f in 0..6 {
            for i in 0..1024 {
                let p = (Vec2::new((i % 32) as f32, (i / 32) as f32) + 0.5) / 32.0;
                let d = direction(f, p);
                let q = 2.0 * p - 1.0;
                let solid = (2.0f32 / 32.0).powi(2) / (1.0 + q.length_squared()).powf(1.5);
                let o = 4 * (at + f * 1024 + i);
                let l = unpack(u32::from_le_bytes(cube.data[o..o + 4].try_into().unwrap())).dot(Vec3::new(0.2126, 0.7152, 0.0722));
                assert!(l < 14.0);
                if d.y > 0.0 { up += l * solid * d.y } else { down -= l * solid * d.y }
            }
        }
        let (up, down) = (up / std::f32::consts::PI, down / std::f32::consts::PI);
        assert!((up - 1.0).abs() < 0.03 && down < 0.8, "up {up}, down {down}");
    }

    /// The cube, turned as common.wgsl `sky_light` turns it, holds the light of tools/sky_directions.json. The Cycles
    /// tools hold their sky to the same values (tools/sky_world.py `check`).
    #[test]
    fn the_sky_stands_where_the_cycles_tools_have_it() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/");
        let table: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{root}tools/sky_directions.json")).unwrap()).unwrap();
        let v3 = |v: &serde_json::Value| Vec3::from_array(std::array::from_fn(|k| v[k].as_f64().unwrap() as f32));
        for t in table.as_array().unwrap() {
            let jpg = std::fs::read(format!("{root}{}", t["environment"]["map"].as_str().unwrap())).unwrap();
            let cube = crate::job::now(Cube::new(&jpg, &async || ())).unwrap();
            let (s, c) = (t["environment"]["turn"].as_f64().unwrap() as f32).to_radians().sin_cos();
            for (d, light) in t["dirs"].as_array().unwrap().iter().zip(t["light"].as_array().unwrap()) {
                let d = v3(d).normalize();
                let d = Vec3::new(c * d.x + s * d.z, d.y, c * d.z - s * d.x);
                // the texel whose direction is nearest
                let near = |f: usize| (0..FACE * FACE).map(move |i| (f * FACE * FACE + i, direction(f, (Vec2::new((i % FACE) as f32, (i / FACE) as f32) + 0.5) / FACE as f32).dot(d)));
                let at = (0..6).flat_map(near).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 * 4;
                let (got, want) = (unpack(u32::from_le_bytes(cube.data[at..at + 4].try_into().unwrap())), v3(light));
                assert!((got - want).abs().max_element() < 0.1 * want.max_element(), "{} toward {d}: {got}, not {want}", t["environment"]);
            }
        }
    }
}
