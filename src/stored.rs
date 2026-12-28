//! What a scene's start computes, kept with its baked fields: the page's build runs the start (web/record.mjs) and adds
//! each result to the scene's fields file, under a name that is a hash of everything it is computed from (`Name`),
//! the version of the code that computes it included. A load whose inputs differ (another camera, another setting)
//! finds no result of its name and computes it, so a stored result is never a wrong one, only missing.
//! One that takes the page too long to compute it does without (`or_none`).

/// The hash of a result's inputs.
#[derive(Clone)]
pub struct Name(blake3::Hasher);

impl Name {
    /// `what`: the result and the version of the code that computes it.
    pub fn new(what: &str) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(what.as_bytes());
        Self(h)
    }
    /// With `v`, a part of fixed length or preceded by its length.
    pub fn f32s(mut self, v: &[f32]) -> Self {
        self.0.update(bytemuck::cast_slice(v));
        self
    }
    pub fn u32s(mut self, v: &[u32]) -> Self {
        self.0.update(bytemuck::cast_slice(v));
        self
    }
    pub fn hash(mut self, h: &blake3::Hash) -> Self {
        self.0.update(h.as_bytes());
        self
    }
    pub fn finish(&self) -> blake3::Hash {
        self.0.finalize()
    }
}

/// The result `name` (`what` it is, for the log): what `read` makes of the scene's stored one, else `compute`'s, which
/// `write` gives to the build that records. Natively always computed.
pub async fn or<T>(what: &str, name: Option<Name>, read: impl AsyncFnOnce(&[u8]) -> Option<T>, compute: impl AsyncFnOnce() -> T, write: impl FnOnce(&T) -> Vec<u8>) -> T {
    #[cfg(target_arch = "wasm32")]
    {
        let path = name.map(|n| format!("assets/{}/{}.start", crate::field_asset::FIELD_DIR, &n.finish().to_hex()[..32]));
        let stored = match &path {
            Some(p) => web::get(p).await,
            None => None,
        };
        let stored = match &stored {
            Some(b) => read(b).await,
            None => None,
        };
        web_sys::console::log_1(&format!("{what}: {}", if stored.is_some() { "stored" } else { "not stored" }).into());
        if let Some(r) = stored {
            return r;
        }
        let r = compute().await;
        if let Some(p) = &path {
            web::put(p, || write(&r));
        }
        r
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (what, name, read, write);
        compute().await
    }
}

/// `or` for a result that is too slow to compute as a page loads: without a stored one the page gets None. The build that
/// records computes it, and natively it always is.
pub async fn or_none<T>(what: &str, name: Option<Name>, read: impl AsyncFnOnce(&[u8]) -> Option<T>, compute: impl AsyncFnOnce() -> T, write: impl FnOnce(&T) -> Vec<u8>) -> Option<T> {
    #[cfg(target_arch = "wasm32")]
    let on = web::recording();
    #[cfg(not(target_arch = "wasm32"))]
    let on = true;
    let compute = async || if on { Some(compute().await) } else { None };
    // (written only while a build records, when there is one)
    or(what, name, async |b| read(b).await.map(Some), compute, |r| r.as_ref().map_or(vec![], write)).await
}

/// The scene's start light (light.rs) of this name, if there is one; on the web, if its file has arrived: nothing waits
/// for it.
pub fn light(name: &blake3::Hash) -> Option<Vec<u8>> {
    let path = crate::light::path(name);
    #[cfg(target_arch = "wasm32")]
    {
        let b = web::light(path.to_str()?);
        web_sys::console::log_1(&format!("start light: {}", if b.is_some() { "stored" } else { "not stored" }).into());
        b
    }
    #[cfg(not(target_arch = "wasm32"))]
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).ok()
}

#[cfg(target_arch = "wasm32")]
mod web {
    use wasm_bindgen::{JsCast, JsValue};

    /// What the scene's fields file has at `path`. While a build records, nothing.
    pub async fn get(path: &str) -> Option<Vec<u8>> {
        let r = call("rcStored", &[path.into()])?.dyn_into::<js_sys::Promise>().ok()?;
        let r = wasm_bindgen_futures::JsFuture::from(r).await.ok()?;
        r.dyn_into::<js_sys::Uint8Array>().ok().map(|b| b.to_vec())
    }

    /// What the page has of the scene's light file (web/early.js); a build that records packs the one at `path`.
    pub fn light(path: &str) -> Option<Vec<u8>> {
        call("rcLight", &[path.into()])?.dyn_into::<js_sys::Uint8Array>().ok().map(|b| b.to_vec())
    }

    /// Hands a result to the build that records, if one does.
    pub fn put(path: &str, bytes: impl FnOnce() -> Vec<u8>) {
        if recording() {
            call("rcStore", &[path.into(), js_sys::Uint8Array::from(&bytes()[..]).into()]);
        }
    }

    /// Whether a build records.
    pub fn recording() -> bool {
        function("rcStore").is_some()
    }

    /// The page's function (web/early.js, web/record.mjs), if it has it.
    fn function(name: &str) -> Option<js_sys::Function> {
        js_sys::Reflect::get(&js_sys::global(), &name.into()).ok()?.dyn_into().ok()
    }

    fn call(name: &str, args: &[JsValue]) -> Option<JsValue> {
        function(name)?.apply(&JsValue::NULL, &args.iter().collect::<js_sys::Array>()).ok()
    }
}
