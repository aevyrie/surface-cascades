//! File access for scene assets (glTF, buffers, images). Native: the filesystem. Web: files fetched over HTTP
//! before the scene is built (`prefetch_gltf`), served from memory by the same `read` call. Both: a file the app
//! makes itself (a procedural scene's glb, scenes/kit_city.rs: `provide`), served from memory before either.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The file the app made (`provide`): its `key` and bytes.
static MADE: Mutex<Option<(String, Arc<Vec<u8>>)>> = Mutex::new(None);

/// Normalized key for a path ("a/./b/../c" -> "a/c"; the root of an absolute path left out).
pub fn key(p: &Path) -> String {
    let mut out: Vec<String> = vec![];
    for c in p.components() {
        match c {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::Normal(s) => out.push(s.to_string_lossy().into_owned()),
            _ => {}
        }
    }
    out.join("/")
}

/// A repository asset path (`assets/...`) as `read` takes it: natively under the repository root, on the web relative
/// to the served asset root.
pub fn file(rel: &str) -> PathBuf {
    #[cfg(not(target_arch = "wasm32"))]
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    #[cfg(target_arch = "wasm32")]
    let root = Path::new("");
    root.join(rel)
}

/// Serve `bytes` as the file at `path` (as `file` gives it), in place of the last file provided: one procedural scene
/// is loaded at a time.
pub fn provide(path: &Path, bytes: Vec<u8>) {
    *MADE.lock().unwrap() = Some((key(path), Arc::new(bytes)));
}

/// Read a file (path relative to the asset root, or absolute natively).
pub fn read(path: &Path) -> Result<Vec<u8>, String> {
    let made = MADE.lock().unwrap().as_ref().filter(|m| m.0 == key(path)).map(|m| m.1.clone());
    if let Some(b) = made {
        return Ok(b.to_vec());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        web::FILES
            .lock()
            .unwrap()
            .get(&key(path))
            .cloned()
            .ok_or_else(|| format!("{}: not fetched", path.display()))
    }
}

#[cfg(target_arch = "wasm32")]
pub mod web {
    use super::key;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::{LazyLock, Mutex};
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;

    pub static FILES: LazyLock<Mutex<HashMap<String, Vec<u8>>>> = LazyLock::new(Default::default);

    /// GET `url` as bytes.
    pub async fn fetch(url: &str) -> Result<Vec<u8>, String> {
        let win = web_sys::window().ok_or("no window")?;
        let resp = JsFuture::from(win.fetch_with_str(url)).await.map_err(|e| format!("{url}: {e:?}"))?;
        let resp: web_sys::Response = resp.dyn_into().map_err(|_| "not a Response")?;
        if !resp.ok() {
            return Err(format!("{url}: HTTP {}", resp.status()));
        }
        let buf = JsFuture::from(resp.array_buffer().map_err(|e| format!("{e:?}"))?).await.map_err(|e| format!("{e:?}"))?;
        Ok(js_sys::Uint8Array::new(&buf).to_vec())
    }

    /// Forget every fetched file (once the scene that read them is built).
    pub fn clear() {
        FILES.lock().unwrap().clear();
    }

    /// Fetch a glTF (or .glb) and every external buffer and image it references, into FILES.
    /// `path` is relative to the asset root, which is served at `base_url`.
    pub async fn prefetch_gltf(base_url: &str, path: &Path, status: &dyn Fn(&str)) -> Result<(), String> {
        let url = |p: &Path| format!("{}/{}", base_url.trim_end_matches('/'), key(p));
        status(&format!("fetching {}", path.display()));
        let raw = fetch(&url(path)).await?;
        let json: serde_json::Value = if raw.starts_with(b"glTF") {
            let glb = gltf::binary::Glb::from_slice(&raw).map_err(|e| e.to_string())?;
            serde_json::from_slice(&glb.json).map_err(|e| e.to_string())?
        } else {
            serde_json::from_slice(&raw).map_err(|e| e.to_string())?
        };
        FILES.lock().unwrap().insert(key(path), raw);
        let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let mut uris: Vec<PathBuf> = vec![];
        for k in ["buffers", "images"] {
            for v in json[k].as_array().into_iter().flatten() {
                if let Some(u) = v["uri"].as_str() {
                    if !u.starts_with("data:") {
                        uris.push(dir.join(crate::mesh::percent_decode(u)));
                    }
                }
            }
        }
        fetch_all(base_url, &uris, false, &path.display().to_string(), status).await
    }

    /// Fetch `paths` (relative to the asset root, served at `base_url`) into FILES; each is required.
    pub async fn prefetch(base_url: &str, paths: &[PathBuf], what: &str, status: &dyn Fn(&str)) -> Result<(), String> {
        fetch_all(base_url, paths, true, what, status).await
    }

    /// Fetch `paths` into FILES, 128 requests at a time (small files: a round trip, not their bytes, is what each costs). A path that fails is an error when `required`, else a warning.
    async fn fetch_all(base_url: &str, paths: &[PathBuf], required: bool, what: &str, status: &dyn Fn(&str)) -> Result<(), String> {
        let url = |p: &Path| format!("{}/{}", base_url.trim_end_matches('/'), key(p));
        let n = paths.len();
        let win = web_sys::window().ok_or("no window")?;
        let mut done = 0;
        for chunk in paths.chunks(128) {
            // start every request of the chunk, then wait for all (Promise.all)
            let arr = js_sys::Array::new();
            for p in chunk {
                arr.push(&win.fetch_with_str(&url(p)));
            }
            let resps = JsFuture::from(js_sys::Promise::all(&arr)).await.map_err(|e| format!("{e:?}"))?;
            let resps: js_sys::Array = resps.dyn_into().map_err(|_| "Promise.all")?;
            let bufs = js_sys::Array::new();
            for (i, r) in resps.iter().enumerate() {
                let r: web_sys::Response = r.dyn_into().map_err(|_| "not a Response")?;
                if !r.ok() {
                    let msg = format!("{what}: {}: HTTP {}", chunk[i].display(), r.status());
                    if required {
                        return Err(msg);
                    }
                    web_sys::console::warn_1(&msg.into());
                    bufs.push(&js_sys::Promise::resolve(&wasm_bindgen::JsValue::NULL));
                } else {
                    let p: js_sys::Promise = r.array_buffer().map_err(|e| format!("{e:?}"))?;
                    bufs.push(&p);
                }
            }
            let bufs: js_sys::Array = JsFuture::from(js_sys::Promise::all(&bufs)).await.map_err(|e| format!("{e:?}"))?.dyn_into().map_err(|_| "Promise.all")?;
            for (i, b) in bufs.iter().enumerate() {
                if !b.is_null() {
                    FILES.lock().unwrap().insert(key(&chunk[i]), js_sys::Uint8Array::new(&b).to_vec());
                }
            }
            done += chunk.len();
            status(&format!("fetched {done}/{n} files of {what}"));
        }
        Ok(())
    }
}
