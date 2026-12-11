//! Shader files: every pipeline takes its WGSL from [`src`], by file name under `src/shaders`, through the
//! `shader-registry` crate (composition, dependency tracking, hot reload).
//!
//! Natively the files are read from the source tree (`$CARGO_MANIFEST_DIR/src/shaders`, else `./src/shaders`).
//! Release and web builds also embed every file, used when the source tree is absent and as the fallback for a
//! file on disk that doesn't build at startup; dev builds don't, so editing a shader never rebuilds Rust.

pub use shader_registry::{error, reload, src, watch, Pipe};

#[cfg(any(not(debug_assertions), target_arch = "wasm32"))]
macro_rules! embedded {
    ($($name:literal),* $(,)?) => { &[$(($name, include_str!(concat!("shaders/", $name)))),*] };
}

#[cfg(any(not(debug_assertions), target_arch = "wasm32"))]
const EMBEDDED: &[(&str, &str)] = embedded!(
    "bloom.wgsl",
    "cascade.wgsl",
    "clip_composite.wgsl",
    "common.wgsl",
    "composite.wgsl",
    "fields.wgsl",
    "hit.wgsl",
    "irradiance.wgsl",
    "lookup.wgsl",
    "mover_casc.wgsl",
    "mover_common.wgsl",
    "mover_irr.wgsl",
    "mover_link.wgsl",
    "mover_lookup.wgsl",
    "near_field.wgsl",
    "overlay.wgsl",
    "probe_ref.wgsl",
    "raster.wgsl",
    "reference.wgsl",
    "scene_lib.wgsl",
    "sdf_analytic.wgsl",
    "sdf_bake_ids.wgsl",
    "sdf_baked.wgsl",
    "sdf_clip.wgsl",
    "sdf_hybrid.wgsl",
    "view.wgsl",
);

#[cfg(all(debug_assertions, not(target_arch = "wasm32")))]
const EMBEDDED: &[(&str, &str)] = &[];

/// Point the registry at the source tree's shader directory (if present) and the embedded copies.
pub fn init() {
    #[cfg(not(target_arch = "wasm32"))]
    let dir = {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
        let cwd = std::path::PathBuf::from("src/shaders");
        [manifest, cwd].into_iter().find(|d| d.join("common.wgsl").is_file())
    };
    #[cfg(target_arch = "wasm32")]
    let dir = None;
    shader_registry::init(dir, EMBEDDED);
}
