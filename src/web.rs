//! Web build glue: status line, asset base URL, and (see bridge below) the page's control panel.

/// Show a status line in the page (#status), and log it.
pub fn status(msg: &str) {
    web_sys::console::log_1(&msg.into());
    set_status(msg);
}

fn set_status(msg: &str) {
    if let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("status")) {
        el.set_text_content(Some(msg));
        let _ = el.class_list().toggle_with_force("err", msg.starts_with("error"));
    }
}

/// Whether the browser is still compiling pipelines in the background (web/pipelines.js): their passes can't run yet.
pub fn compiling() -> bool {
    js_sys::Reflect::get(&js_sys::global(), &"rcCompiling".into()).is_ok_and(|v| v.is_truthy())
}

/// The scene is gone: its pipelines that haven't started to compile go too, here (the registry's cache) and in the page.
/// What has compiled the page keeps, and gives to a scene that asks for it again.
pub fn forget_compiles() {
    if compiling() {
        shader_registry::forget();
        if let Ok(f) = js_sys::Reflect::get(&js_sys::global(), &"rcForget".into()).and_then(|f| f.dyn_into::<js_sys::Function>()) {
            let _ = f.call0(&wasm_bindgen::JsValue::NULL);
        }
    }
}

/// `f`'s result, or None as soon as `stale` holds when it would go on: `f` is dropped there.
pub async fn unless<T>(stale: impl Fn() -> bool, f: impl std::future::Future<Output = T>) -> Option<T> {
    let mut f = std::pin::pin!(f);
    std::future::poll_fn(|cx| if stale() { std::task::Poll::Ready(None) } else { f.as_mut().poll(cx).map(Some) }).await
}

/// Tell the page whether frames can be drawn while pipelines compile (web/pipelines.js holds them otherwise).
pub fn set_starting(on: bool) {
    let _ = js_sys::Reflect::set(&js_sys::global(), &"rcStarting".into(), &on.into());
}

/// A setting the page gives on its root element (`<html data-NAME="...">`), if any.
pub fn page_attr(name: &str) -> Option<String> {
    web_sys::window()?.document()?.document_element()?.get_attribute(&format!("data-{name}"))
}

/// Base URL that scene asset paths (e.g. `assets/scenes/...`) are relative to: the page's `data-asset-base`
/// (web/index.html gives ".", its own folder, so the site works under any path), else the site root.
pub fn asset_base() -> String {
    page_attr("asset-base").unwrap_or_else(|| "/".into())
}

/// Yield to the browser for one task (lets the status line paint before a long synchronous step).
pub async fn next_frame() {
    timeout(30).await;
}

async fn timeout(ms: i32) {
    let p = js_sys::Promise::new(&mut |resolve, _| {
        if let Some(w) = web_sys::window() {
            let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms);
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(p).await;
}

/// Pauses for a long computation to await as it goes: each yields to the browser if it has run for job.rs SLICE_MS since the
/// last, so the page takes what arrives meanwhile (the GPU device, which the pipelines' compiles wait for).
pub fn pauses() -> impl AsyncFn() {
    use bevy::platform::time::Instant;
    let last = std::cell::Cell::new(Instant::now());
    async move || {
        if last.get().elapsed().as_millis() >= crate::job::SLICE_MS as u128 {
            timeout(0).await;
            last.set(Instant::now());
        }
    }
}

/// Tells the page that no scene is on the screen, so the pipelines needn't start one by one (web/early.js).
pub fn scene_gone() {
    if let Some(f) = js_sys::Reflect::get(&js_sys::global(), &"rcSceneGone".into()).ok().and_then(|f| f.dyn_into::<js_sys::Function>().ok()) {
        let _ = f.call0(&JsValue::NULL);
    }
}

/// The scene can't go on as it is (probe_job.rs `Polled::Lost`): the page loads it again (web/app.js).
pub fn scene_lost() {
    if let Some(f) = js_sys::Reflect::get(&js_sys::global(), &"rcSceneLost".into()).ok().and_then(|f| f.dyn_into::<js_sys::Function>().ok()) {
        let _ = f.call0(&JsValue::NULL);
    }
}

/// How many of the pipelines the page asked for ahead of the renderer (web/early.js) have yet to start compiling.
pub fn compiles_waiting() -> usize {
    let f = js_sys::Reflect::get(&js_sys::global(), &"rcCompilesWaiting".into()).ok().and_then(|f| f.dyn_into::<js_sys::Function>().ok());
    f.and_then(|f| f.call0(&JsValue::NULL).ok()?.as_f64()).map_or(0, |n| n as usize)
}

// ---- bridge for the page's control panel (web/index.html) -------------------------------------------------------
use wasm_bindgen::prelude::*;

/// Queue a runtime setting by its URL name (viewer::apply_setting), e.g. ("view", "split").
#[wasm_bindgen]
pub fn rc_set(key: &str, value: &str) {
    crate::viewer::SETTINGS_QUEUE.lock().unwrap().push((key.to_string(), value.to_string()));
}

/// Latest controls + stats snapshot (JSON); empty until the scene is running.
#[wasm_bindgen]
pub fn rc_state() -> String {
    crate::viewer::UI_STATE.lock().unwrap().clone()
}

/// Whether frames are timed on the GPU, for rc_state's passes and rc_marks (perf.rs TIMED).
#[wasm_bindgen]
pub fn rc_timed(on: bool) {
    crate::perf::TIMED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The times of the frames timed since the last call, four numbers each (perf.rs MARKS); the first call starts it.
#[wasm_bindgen]
pub fn rc_marks() -> Vec<f64> {
    crate::perf::MARKS.lock().unwrap().replace(vec![]).unwrap_or_default().concat()
}

/// The CPU sections of the frames since the last call (perf.rs CPU_FRAMES) as JSON, a list of [name, ms] for
/// each; the first call starts it.
#[wasm_bindgen]
pub fn rc_cpu() -> String {
    serde_json::json!(crate::perf::CPU_FRAMES.lock().unwrap().replace(vec![]).unwrap_or_default()).to_string()
}

/// Load a scene: `args` are its settings as a URL query (`scene=tunnel&nearRays=2`). The first load starts the app;
/// later ones replace the scene in the running app (main.rs web_load, loader.rs). Returns the load's number, which the
/// state (rc_state) carries as `load` once that scene runs.
#[wasm_bindgen]
pub fn rc_load(args: &str) -> u32 {
    crate::web_load(args.to_string())
}

/// Decode a texture image, in a worker (texture.rs, web/textures.js); undefined if it can't be.
#[wasm_bindgen]
pub fn rc_texture(bytes: &[u8], mips: bool) -> Option<js_sys::Array> {
    crate::texture::web::decoded(bytes, mips)
}

/// A worker's side of crew.rs (web/crew.js): its copy of what jobs read, and the jobs.
#[wasm_bindgen]
pub struct RcHelper(Helper);

/// (crew.rs `Kind`)
enum Helper {
    Snap(crate::snap_work::Snapper),
    Probes(Box<crate::probe_job::State>),
}

#[wasm_bindgen]
impl RcHelper {
    #[wasm_bindgen(constructor)]
    pub fn new(kind: u32, data: &[u8]) -> Result<RcHelper, JsValue> {
        let helper = match kind {
            0 => crate::snap_work::Snapper::from_bytes(data).map(Helper::Snap),
            _ => crate::probe_job::Init::from_bytes(data).map(|i| Helper::Probes(Box::new(crate::probe_job::State::new(i)))),
        };
        helper.map(Self).ok_or_else(|| "not a helper's data".into())
    }
    /// A job's answer.
    pub fn run(&mut self, job: &[u8]) -> Option<Vec<u8>> {
        match &mut self.0 {
            Helper::Snap(s) => s.run(job),
            Helper::Probes(s) => s.answer(job),
        }
    }
}

/// Build a scene (`args` as rc_load's) and create the renderer's passes for it on whatever `navigator.gpu` is, without
/// starting the app: web/record.mjs records the pipelines they make.
#[wasm_bindgen]
pub async fn rc_record(args: String) -> Result<(), JsValue> {
    crate::web_record(&args).await.map_err(JsValue::from)
}

/// Scenes as JSON [[key, name, glTF scene spec], ...] with the default scene's key, and the debug view list
/// [[key, name], ...]. Needs no GPU and no started app (web/build.sh writes it to pkg/catalog.json).
#[wasm_bindgen]
pub fn rc_catalog() -> String {
    let scenes: Vec<_> = crate::scenes::SCENES.iter().map(|s| serde_json::json!([s.0, s.1, s.2])).collect();
    let debug: Vec<_> = crate::viewer::DEBUG_KEYS.iter().zip(crate::viewer::DEBUG_VIEWS).map(|(k, n)| serde_json::json!([k, n])).collect();
    serde_json::json!({ "scenes": scenes, "default": crate::scenes::DEFAULT_SCENE, "debug": debug, "views": crate::reference::VIEWS }).to_string()
}

// ---- the scene's GPU memory -------------------------------------------------------------------------------------
// wgpu's WebGPU backend frees nothing when a handle drops: a buffer or texture goes when the browser collects its JS
// object, which can be long after a scene switch. A scope records (weakly) every buffer, texture and query set the
// device makes while it is entered, and destroys those still alive when it drops, so a scene's GPU memory goes with it.
#[wasm_bindgen(inline_js = r#"
const scopes = new Map();
let open = null, next = 1, patched = false;
function patch() {
  if (patched || !globalThis.GPUDevice) return;
  patched = true;
  for (const m of ['createBuffer', 'createTexture', 'createQuerySet']) {
    const make = GPUDevice.prototype[m];
    GPUDevice.prototype[m] = function (...a) {
      const r = make.apply(this, a);
      if (open) {
        open.push(new WeakRef(r));
        // forget the collected ones now and then (resources remade on resize)
        if (open.length % 1024 === 0) { const live = open.filter(w => w.deref()); open.length = 0; open.push(...live); }
      }
      return r;
    };
  }
}
export function gpu_scope_new() { patch(); const id = next++; scopes.set(id, []); return id; }
export function gpu_scope_enter(id) { open = scopes.get(id) ?? null; }
export function gpu_scope_exit() { open = null; }
export function gpu_scope_free(id) { for (const w of scopes.get(id) ?? []) w.deref()?.destroy(); scopes.delete(id); }
"#)]
extern "C" {
    fn gpu_scope_new() -> u32;
    fn gpu_scope_enter(id: u32);
    fn gpu_scope_exit();
    fn gpu_scope_free(id: u32);
}

/// The GPU resources of one scene (render.rs Gi): those made inside `enter` are destroyed when it drops.
pub struct GpuScope(u32);

/// While alive, new GPU resources belong to the scope it entered.
pub struct GpuScopeEntered(());

impl GpuScope {
    pub fn new() -> Self {
        Self(gpu_scope_new())
    }

    pub fn enter(&self) -> GpuScopeEntered {
        gpu_scope_enter(self.0);
        GpuScopeEntered(())
    }
}

impl Drop for GpuScopeEntered {
    fn drop(&mut self) {
        gpu_scope_exit();
    }
}

impl Drop for GpuScope {
    fn drop(&mut self) {
        gpu_scope_free(self.0);
    }
}
