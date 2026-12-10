//! Web build glue: status line, asset base URL, and (see bridge below) the page's control panel.

/// Show a status line in the page (#status), and log it.
pub fn status(msg: &str) {
    web_sys::console::log_1(&msg.into());
    if let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("status")) {
        el.set_text_content(Some(msg));
    }
}

/// Base URL that scene asset paths (e.g. `assets/sponza/...`) are relative to: the served bevy-port/ folder.
pub fn asset_base() -> String {
    "/".into()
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

/// Queue a runtime setting by its proto URL name (viewer::apply_setting), e.g. ("view", "split").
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
    let scenes: Vec<_> = crate::scenes::registry().iter().map(|s| serde_json::json!([s.key, s.name])).collect();
    let debug: Vec<_> = crate::viewer::DEBUG_KEYS.iter().zip(crate::viewer::DEBUG_VIEWS).map(|(k, n)| serde_json::json!([k, n])).collect();
    serde_json::json!({ "scenes": scenes, "debug": debug, "interp": crate::solver::INTERP_MODES, "views": crate::reference::VIEWS }).to_string()
}
