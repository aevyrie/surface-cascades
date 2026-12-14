//! Web build glue: status line, asset base URL, and (see bridge below) the page's control panel.

/// Show a status line in the page (#status), and log it.
pub fn status(msg: &str) {
    web_sys::console::log_1(&msg.into());
    set_status(msg);
}

fn set_status(msg: &str) {
    if let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("status")) {
        el.set_text_content(Some(msg));
    }
}

/// Shader compile progress (shaders::on_progress): the status line counts the compiles the browser has finished
/// of those started so far, and clears when all have finished.
pub fn compile_progress(finished: u32, started: u32) {
    if finished < started {
        set_status(&format!("compiling shaders ({finished} of {started})..."));
    } else {
        web_sys::console::log_1(&format!("{finished} shaders compiled").into());
        set_status("");
    }
}

/// A setting the page gives on its root element (`<html data-NAME="...">`), if any.
pub fn page_attr(name: &str) -> Option<String> {
    web_sys::window()?.document()?.document_element()?.get_attribute(&format!("data-{name}"))
}

/// Base URL that scene asset paths (e.g. `assets/scenes/...`) are relative to: the page's `data-asset-base`
/// (a page served below its site's root, such as a hosted copy, gives "."), else the site root.
pub fn asset_base() -> String {
    page_attr("asset-base").unwrap_or_else(|| "/".into())
}

/// Yield to the browser for one task (lets the status line paint before a long synchronous step).
pub async fn next_frame() {
    let p = js_sys::Promise::new(&mut |resolve, _| {
        if let Some(w) = web_sys::window() {
            let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 30);
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(p).await;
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

/// Scenes as JSON [[key, name], ...] and the debug view list [[key, name], ...].
#[wasm_bindgen]
pub fn rc_catalog() -> String {
    let scenes: Vec<_> = crate::scenes::SCENES.iter().map(|s| serde_json::json!([s.0, s.1])).collect();
    let debug: Vec<_> = crate::viewer::DEBUG_KEYS.iter().zip(crate::viewer::DEBUG_VIEWS).map(|(k, n)| serde_json::json!([k, n])).collect();
    serde_json::json!({ "scenes": scenes, "debug": debug, "views": crate::reference::VIEWS }).to_string()
}
