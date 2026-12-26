//! The scenes' texture images: decoded once each, for the materials' means (mesh.rs) and, with their mips, for the
//! raster's base-colour arrays (raster.rs). On the web workers decode them, where there is enough to decode, with this
//! same code (web::rc_texture, web/textures.js), before the scene is built (`web::prepare`); `load` then hands them out.

use std::sync::LazyLock;

/// The mips' sizes: powers of two from TEX_MIN to TEX_MAX (raster.rs has a texture array per size).
pub const TEX_MIN: u32 = 64;
pub const TEX_MAX: u32 = 8192;

/// A decoded image: rgba8 texels (sRGB as the file has them), rows top first.
pub struct Texture {
    pub w: usize,
    pub h: usize,
    /// the image's texels, where they aren't those of the first mip
    px: Vec<u8>,
    /// the texels scaled to a square power of two that holds the image (TEX_MAX at most), then its mips down to 1 (none:
    /// not asked for)
    pub mips: Vec<Vec<u8>>,
    /// the image's least alpha
    pub alpha_min: f32,
}

/// Every 8-bit sRGB code's linear value in 16 bits.
static LINEAR: LazyLock<Vec<u16>> = LazyLock::new(|| (0..256).map(|x| (crate::mesh::srgb(x as f32 / 255.0) * 65535.0 + 0.5) as u16).collect());
/// Every 16-bit linear value's sRGB code.
static CODES: LazyLock<Vec<u8>> = LazyLock::new(|| (0..=u16::MAX).map(|v| crate::mesh::srgb_encode(v as f32 / 65535.0)).collect());

fn encode(lin: &[u16]) -> Vec<u8> {
    let codes = &*CODES;
    let c = |v: u16| codes[v as usize];
    lin.chunks_exact(4).flat_map(|p| [c(p[0]), c(p[1]), c(p[2]), ((p[3] as u32 + 128) / 257) as u8]).collect()
}

/// An s x s image, whose texel i is `at(i)`, at half the size: `image::imageops::resize` with a triangle filter (test
/// `halving_is_the_filter`), without its two whole-image copies.
fn halve(s: usize, at: impl Fn(usize) -> [u16; 4]) -> Vec<u16> {
    // output i's texels and their weights: 1 3 3 1 of 8, those past the edge left out
    let taps: Vec<(usize, Vec<f32>)> = (0..s / 2)
        .map(|i| {
            let (a, b) = ((2 * i).max(1) - 1, (2 * i + 3).min(s));
            let w: Vec<f32> = (a..b).map(|k| 1.0 - ((k as f32 - (2 * i) as f32 - 0.5) / 2.0).abs()).collect();
            let sum: f32 = w.iter().sum();
            (a, w.iter().map(|x| x / sum).collect())
        })
        .collect();
    let mut out = Vec::with_capacity(s * s);
    let mut row = vec![[0f32; 4]; s];
    for (y, wy) in &taps {
        row.fill([0.0; 4]);
        for (k, w) in wy.iter().enumerate() {
            for (x, r) in row.iter_mut().enumerate() {
                let v = at((y + k) * s + x);
                for c in 0..4 {
                    r[c] += v[c] as f32 * w;
                }
            }
        }
        for (x, wx) in &taps {
            let mut t = [0f32; 4];
            for (v, w) in row[*x..].iter().zip(wx) {
                for c in 0..4 {
                    t[c] += v[c] * w;
                }
            }
            out.extend(t.map(|v| (v + 0.5) as u16)); // (`as` clamps)
        }
    }
    out
}

impl Texture {
    pub fn decode(bytes: &[u8], mips: bool) -> Result<Self, String> {
        let src = image::load_from_memory(bytes).map_err(|e| e.to_string())?.into_rgba8();
        let (w, h) = src.dimensions();
        let alpha_min = src.pixels().map(|p| p.0[3]).min().unwrap_or(255) as f32 / 255.0;
        let mut t = Texture { w: w as usize, h: h as usize, px: vec![], mips: vec![], alpha_min };
        if !mips {
            t.px = src.into_raw();
            return Ok(t);
        }
        // resized and mipmapped in linear values (16 bits), so every level keeps the image's mean albedo
        let lin = |p: &[u8]| [LINEAR[p[0] as usize], LINEAR[p[1] as usize], LINEAR[p[2] as usize], p[3] as u16 * 257];
        // square power of two holding the image (scaled up, never down unless beyond the largest)
        let mut s = w.max(h).next_power_of_two().clamp(TEX_MIN, TEX_MAX) as usize;
        let mut lv: Vec<u16>;
        if (t.w, t.h) == (s, s) {
            t.mips.push(src.into_raw()); // (every code comes back from its linear value: test `codes_come_back`)
            lv = halve(s, |i| lin(&t.mips[0][4 * i..]));
        } else {
            let full = image::ImageBuffer::<image::Rgba<u16>, _>::from_fn(w, h, |x, y| image::Rgba(lin(&src.get_pixel(x, y).0)));
            t.px = src.into_raw();
            let full = image::imageops::resize(&full, s as u32, s as u32, image::imageops::FilterType::Triangle).into_raw();
            t.mips.push(encode(&full));
            lv = halve(s, |i| std::array::from_fn(|c| full[4 * i + c]));
        }
        loop {
            s /= 2;
            t.mips.push(encode(&lv));
            if s == 1 {
                break;
            }
            lv = halve(s, |i| std::array::from_fn(|c| lv[4 * i + c]));
        }
        Ok(t)
    }

    /// The image's own texels, w x h.
    pub fn texels(&self) -> &[[u8; 4]] {
        bytemuck::cast_slice(if self.px.is_empty() { &self.mips[0] } else { &self.px })
    }
}

/// Image `i` of the glTF file at `path`, whose encoded bytes `read` gives; None if it can't be decoded.
pub fn load(path: &std::path::Path, i: usize, mips: bool, read: impl Fn() -> Option<Vec<u8>>) -> Option<Texture> {
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = web::take(path, i) {
        return Some(t);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (path, i);
    Texture::decode(&read()?, mips).map_err(|e| eprintln!("texture {i}: {e}")).ok()
}

/// The images of a glTF file that `load` is asked for, and whether with mips: those of its materials' base colour (with),
/// metallic-roughness and emission.
pub fn used(doc: &gltf::Document) -> std::collections::BTreeMap<usize, bool> {
    let mut out = std::collections::BTreeMap::new();
    for m in doc.materials() {
        let pbr = m.pbr_metallic_roughness();
        for (t, mips) in [(pbr.base_color_texture(), true), (pbr.metallic_roughness_texture(), false), (m.emissive_texture(), false)] {
            if let Some(t) = t {
                *out.entry(t.texture().source().index()).or_insert(false) |= mips;
            }
        }
    }
    out
}

#[cfg(target_arch = "wasm32")]
pub mod web {
    use super::Texture;
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::Mutex;
    use wasm_bindgen::JsCast;

    /// The prepared images, by file and index.
    static READY: Mutex<Option<HashMap<(String, usize), Texture>>> = Mutex::new(None);

    /// Encoded bytes from which a scene's images are worth the workers' start.
    const WORKERS_FROM: usize = 300_000;

    pub fn take(path: &Path, i: usize) -> Option<Texture> {
        READY.lock().unwrap().as_mut()?.remove(&(crate::assets::key(path), i))
    }

    /// Have the page's workers decode the images that the glb at `path` (fetched) uses. An image they don't is decoded
    /// when it is asked for.
    pub async fn prepare(path: &Path) {
        *READY.lock().unwrap() = None;
        let Some(decode) = js_sys::Reflect::get(&js_sys::global(), &"rcTexture".into()).ok().and_then(|f| f.dyn_into::<js_sys::Function>().ok()) else { return };
        let asked = ask(path, &decode).unwrap_or_default();
        let key = crate::assets::key(path);
        for (i, p) in asked {
            // the worker's answer (rc_texture), or null
            let Some(t) = wasm_bindgen_futures::JsFuture::from(p).await.ok().and_then(|a| a.dyn_into::<js_sys::Array>().ok()) else { continue };
            let n = |k: u32| t.get(k).as_f64().unwrap_or(0.0);
            let level = |k: u32| t.get(k).unchecked_into::<js_sys::Uint8Array>().to_vec();
            let tex = Texture { w: n(0) as usize, h: n(1) as usize, alpha_min: n(2) as f32, px: level(3), mips: (4..t.length()).map(level).collect() };
            READY.lock().unwrap().get_or_insert_default().insert((key.clone(), i), tex);
        }
    }

    /// The images asked of `decode`, by index; None if they are few, or the file can't be read (the scene's build says why).
    fn ask(path: &Path, decode: &js_sys::Function) -> Option<Vec<(usize, js_sys::Promise)>> {
        // read in place: the file is tens of megabytes, and an old scene may be drawing
        let files = crate::assets::web::FILES.lock().unwrap();
        let glb = gltf::binary::Glb::from_slice(files.get(&crate::assets::key(path))?).ok()?;
        let doc = gltf::Document::from_json_without_validation(gltf::json::Root::from_slice(&glb.json).ok()?);
        let blob = glb.bin.as_deref()?;
        let images: Vec<_> = super::used(&doc)
            .into_iter()
            .filter_map(|(i, mips)| match doc.images().nth(i)?.source() {
                gltf::image::Source::View { view, .. } if view.buffer().index() == 0 => Some((i, mips, blob.get(view.offset()..view.offset() + view.length())?)),
                _ => None,
            })
            .collect();
        if images.iter().map(|x| x.2.len()).sum::<usize>() < WORKERS_FROM {
            return None;
        }
        let ask = |(i, mips, bytes): (usize, bool, &[u8])| Some((i, decode.call2(&wasm_bindgen::JsValue::NULL, &js_sys::Uint8Array::from(bytes), &mips.into()).ok()?.dyn_into().ok()?));
        Some(images.into_iter().filter_map(ask).collect())
    }

    /// A worker's side of `prepare`: [width, height, least alpha, texels, mips...].
    pub fn decoded(bytes: &[u8], mips: bool) -> Option<js_sys::Array> {
        let t = Texture::decode(bytes, mips).ok()?;
        let out = js_sys::Array::of3(&(t.w as f64).into(), &(t.h as f64).into(), &(t.alpha_min as f64).into());
        for l in std::iter::once(&t.px).chain(&t.mips) {
            out.push(&js_sys::Uint8Array::from(&l[..]));
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_come_back() {
        assert!((0..256).all(|c| CODES[LINEAR[c] as usize] as usize == c));
    }

    #[test]
    fn halving_is_the_filter() {
        let mut r = 1u32;
        for s in [2usize, 4, 64, 256] {
            let im = image::ImageBuffer::<image::Rgba<u16>, _>::from_fn(s as u32, s as u32, |_, _| {
                image::Rgba(std::array::from_fn(|_| {
                    r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                    (r >> 16) as u16
                }))
            });
            let want = image::imageops::resize(&im, s as u32 / 2, s as u32 / 2, image::imageops::FilterType::Triangle);
            let got = halve(s, |i| std::array::from_fn(|c| im.as_raw()[4 * i + c]));
            assert!(got == want.into_raw(), "{s}");
        }
    }
}
