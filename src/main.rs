#![recursion_limit = "256"]
//! Surface-attached radiance cascades, a real-time GI renderer on Bevy.
//!
//! Pipeline: scene → sdf → snapper → linker → solver → viewer.
//! Usage: `cargo run --release -- --scene test-room [--scale 1.0] [--novsync]`

mod assets;
mod bake;
mod bloom;
mod clipmap;
mod fields;
mod gpu_util;
mod mesh;
mod movers;
mod linker;
mod lod;
mod perf;
mod raster;
mod reference;
mod render;
mod scenes;
mod sdf;
mod shaders;
mod snapper;
mod solver;
mod state;
mod viewer;
#[cfg(target_arch = "wasm32")]
mod web;

use bevy::prelude::*;
use bevy::render::settings::{RenderCreation, WgpuSettings, WgpuSettingsPriority};
use bevy::render::{RenderApp, RenderPlugin};
use bevy::window::PresentMode;

struct Args {
    scene: String,
    /// uniform scale of the whole scene (scale-invariance test; analytic scenes)
    world_scale: Option<f32>,
    s0: Option<f32>,
    target: Option<[f32; 3]>,
    levels: Option<usize>,
    scale: f32,
    novsync: bool,
    /// `--sdf analytic` (no bake; analytic scenes only)
    sdf: sdf::SdfOpts,
    opts: viewer::CliOpts,
    ref_opts: reference::RefOpts,
    vskip: u32,
    /// --bench all: run every scene's benchmark in turn (child processes)
    bench_all: bool,
}

/// Command-line arguments; on the web, the page URL's query (`?scene=sponza&nearRays=2&view=split`): each
/// parameter becomes `--kebab-name value` (camelCase -> kebab-case), boolean flags only when not "0".
fn cli_args() -> Vec<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::args().skip(1).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        url_args(&web_sys::window().and_then(|w| w.location().search().ok()).unwrap_or_default())
    }
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn url_args(search: &str) -> Vec<String> {
    const BOOL: [&str; 2] = ["novsync", "bake-only"];
    let mut out = vec![];
    for kv in search.trim_start_matches('?').split('&').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        let dec = |s: &str| crate::mesh::percent_decode(&s.replace('+', " "));
        let mut name = String::new();
        for c in dec(k).chars() {
            if c.is_ascii_uppercase() {
                name.push('-');
                name.push(c.to_ascii_lowercase());
            } else {
                name.push(c);
            }
        }
        let v = dec(v);
        if BOOL.contains(&name.as_str()) {
            if v != "0" {
                out.push(format!("--{name}"));
            }
        } else {
            out.push(format!("--{name}"));
            out.push(v);
        }
    }
    out
}

fn parse_args() -> Args {
    let mut a = Args {
        scene: scenes::DEFAULT_SCENE.into(),
        s0: None,
        world_scale: None,
        target: None,
        levels: None,
        scale: 1.0,
        novsync: false,
        sdf: Default::default(),
        opts: viewer::CliOpts { frames: 240, ..Default::default() },
        ref_opts: Default::default(),
        vskip: 0,
        bench_all: false,
    };
    let mut it = cli_args().into_iter();
    fn num<T: std::str::FromStr>(it: &mut impl Iterator<Item = String>, name: &str) -> T {
        it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{name} needs a number"))
    }
    while let Some(arg) = it.next() {
        let o = &mut a.opts;
        match arg.as_str() {
            "--scene" => a.scene = it.next().expect("--scene needs a value"),
            "--scale" => a.scale = num(&mut it, "--scale"),
            "--s0" => a.s0 = Some(num(&mut it, "--s0")),
            "--world-scale" => a.world_scale = Some(num(&mut it, "--world-scale")),
            "--target" => {
                let v: Vec<f32> = it.next().unwrap_or_default().split(',').filter_map(|x| x.parse().ok()).collect();
                assert!(v.len() == 3, "--target needs x,y,z");
                a.target = Some([v[0], v[1], v[2]]);
            }
            "--levels" => a.levels = Some(num(&mut it, "--levels")),
            "--interp" => o.interp = it.next(),
            "--temporal" => o.temporal = Some(num(&mut it, "--temporal")),
            "--probes" => o.probes = Some(num(&mut it, "--probes")),
            "--debug" => {
                let v = it.next().unwrap_or_default();
                o.debug = Some(viewer::DEBUG_KEYS.iter().position(|k| *k == v).map(|i| i as u32).unwrap_or_else(|| v.parse().unwrap_or_else(|_| panic!("--debug: index or one of {:?}", viewer::DEBUG_KEYS))));
            }
            "--bounce" => o.bounce = Some(num::<u8>(&mut it, "--bounce") != 0),
            "--light" => o.light = Some(num::<u8>(&mut it, "--light") != 0),
            "--yaw" => o.yaw = Some(num(&mut it, "--yaw")),
            "--pitch" => o.pitch = Some(num(&mut it, "--pitch")),
            "--dist" => o.dist = Some(num(&mut it, "--dist")),
            "--shot" => o.shot = it.next(),
            "--frames" => o.frames = num(&mut it, "--frames"),
            "--near" => o.near = Some(num(&mut it, "--near")),
            "--near-rays" => o.near_rays = Some(num(&mut it, "--near-rays")),
            "--near-res" => o.near_res = Some(num(&mut it, "--near-res")),
            "--primary" => o.primary_sdf = it.next().as_deref() == Some("sdf"),
            "--lod" => o.lod = Some(num::<u8>(&mut it, "--lod") != 0),
            "--lod-r" => o.lod_r = Some(num(&mut it, "--lod-r")),
            "--lod-rr" => o.lod_rr = Some(num(&mut it, "--lod-rr")),
            "--lod-vis" => o.lod_vis = Some(num(&mut it, "--lod-vis")),
            "--bloom" => o.bloom = Some(num::<u8>(&mut it, "--bloom") != 0),
            "--bloom-k" => o.bloom_k = Some(num(&mut it, "--bloom-k")),
            "--lod-rate" => o.lod_rate = Some(num(&mut it, "--lod-rate")),
            "--movers" => o.movers = Some(num::<u8>(&mut it, "--movers") != 0),
            "--mover-contact" => o.mover_contact = Some(num(&mut it, "--mover-contact")),
            "--lod-hit" => o.lod_hit_c0 = it.next().as_deref() == Some("c0"),
            "--novsync" => a.novsync = true,
            "--sdf" => a.sdf.mode = it.next().unwrap_or_default(),
            "--clip-voxel" => a.sdf.clip_voxel = Some(num(&mut it, "--clip-voxel")),
            "--clip-levels" => a.sdf.clip_levels = Some(num(&mut it, "--clip-levels")),
            "--mesh-voxel" => a.sdf.mesh_voxel = Some(num(&mut it, "--mesh-voxel")),
            "--sdf-movers" => a.sdf.movers_direct = it.next().as_deref() == Some("direct"),
            "--bake-only" => {}
            "--cam" => a.opts.cam = it.next(),
            "--view" => {
                let v = it.next().unwrap_or_default();
                let i = reference::VIEWS.iter().position(|x| *x == v).unwrap_or_else(|| panic!("--view must be one of {:?}", reference::VIEWS));
                a.opts.view = Some(i as u32);
            }
            "--diff" => a.opts.diff_abs = it.next().as_deref() == Some("abs"),
            "--diff-scale" => a.opts.diff_scale = Some(num(&mut it, "--diff-scale")),
            "--split" => a.opts.split = Some(num(&mut it, "--split")),
            "--freeze-time" => a.opts.freeze_time = Some(num(&mut it, "--freeze-time")),
            "--ghost" => a.opts.ghost = it.next(),
            "--ref-scale" => a.ref_opts.scale = num(&mut it, "--ref-scale"),
            "--ref-budget" => a.ref_opts.budget_ms = num(&mut it, "--ref-budget"),
            "--ref-samples" => a.ref_opts.max_samples = num(&mut it, "--ref-samples"),
            "--ref-depth" => a.ref_opts.max_depth = num(&mut it, "--ref-depth"),
            "--vskip" => {
                let v = it.next().expect("--vskip needs a list");
                for k in v.split(',').map(str::trim).filter(|k| !k.is_empty()) {
                    match k {
                        "vis" => a.opts.interp = Some("plain".into()),
                        "refl" => a.opts.no_refl = true,
                        _ => a.vskip |= match k {
                            "sun" => 1, "lights" => 2, "neardl" => 4, "nearirr" => 8, "gloss" => 16,
                            "legacy" => 32, "nearinloop" => 64, "fixednoise" => 128, "count" => 256, "neartr" => 512, "nearhit" => 1024, "nearmiss" => 2048, "neardlall" => 4096, "traceeager" => 8192,
                            _ => panic!("--vskip: unknown '{k}' (sun,lights,neardl,nearirr,gloss,vis,refl,legacy,nearinloop,fixednoise,count,neartr,nearhit,nearmiss,neardlall,traceeager)"),
                        },
                    }
                }
            }
            "--near-dl" => match it.next().as_deref() {
                Some("all") => a.vskip |= 4096,
                Some("one") => {}
                v => panic!("--near-dl all|one, got {v:?}"),
            },
            "--shadow" => match it.next().as_deref() {
                Some("legacy") => a.vskip |= 32,
                Some("new") => {}
                v => panic!("--shadow legacy|new, got {v:?}"),
            },
            "--bench" => match it.next().as_deref() {
                Some("all") => a.bench_all = true,
                Some(v) => a.opts.bench = Some(v.parse().unwrap_or_else(|_| panic!("--bench needs seconds or 'all'"))),
                None => a.opts.bench = Some(10.0),
            },
            "--bench-sec" => a.opts.bench = Some(num(&mut it, "--bench-sec")),
            "--bench-path" => a.opts.bench_path = it.next().unwrap_or_default(),
            "--help" | "-h" => {
                let keys: Vec<_> = scenes::registry().iter().map(|s| s.key).collect();
                println!(
                    "usage: surface-rc [--scene <{}>] [--s0 m] [--levels n] [--scale f] [--novsync] [--sdf baked|analytic|hybrid|clipmap [--clip-voxel m] [--clip-levels n] [--mesh-voxel m] [--sdf-movers clip|direct]] [--interp plain|vis|fix|fix8] [--temporal f]\n  \
                     [--probes level] [--debug 0-8] [--near 0|1|2] [--near-rays n] [--primary exact|sdf]\n  [--lod 0|1] [--lod-r m] [--lod-rr K] [--lod-rate b] [--lod-hit lod|c0] [--movers 0|1] [--mover-contact m] [--bounce 0|1] [--light 0|1] [--target x,y,z] [--yaw f] [--pitch f] [--dist f]\n  \
                     [--cam orbit|fly] [--view rc|reference|split|diff] [--diff rel|abs] [--diff-scale f] [--split 0..1] [--freeze-time ms]\n  \
                     [--ref-scale f] [--ref-budget ms] [--ref-samples n] [--ref-depth n]\n  \
                     [--bench secs|all [--bench-sec secs]]   (camera path benchmark: summary + bench/history.jsonl, exit)\n  \
                     [--shot out.png [--frames n]]   (screenshot after n frames, print GPU timings, exit)",
                    keys.join("|")
                );
                std::process::exit(0);
            }
            // anything else: a runtime setting by its URL name (viewer::apply_setting), checked after setup
            other if other.starts_with("--") => {
                let v = it.next().unwrap_or_default();
                a.opts.settings.push((other.trim_start_matches("--").to_string(), v));
            }
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

#[cfg(not(target_arch = "wasm32"))]
/// `--bench all`: every scene's benchmark in turn, as child processes with the same arguments.
fn bench_all() {
    let secs = std::env::args().skip_while(|a| a != "--bench-sec").nth(1).unwrap_or_else(|| "10".into());
    let mut rest: Vec<String> = vec![];
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--bench" | "--bench-sec" | "--scene" => {
                it.next();
            }
            _ => rest.push(a),
        }
    }
    let exe = std::env::current_exe().expect("current exe");
    let mut summary = vec![];
    for s in scenes::registry() {
        println!("== bench {} ({secs} s)", s.key);
        let out = std::process::Command::new(&exe).args(["--scene", s.key, "--bench", &secs]).args(&rest).output();
        match out {
            Ok(o) => {
                let text = String::from_utf8_lossy(&o.stdout);
                for l in text.lines().filter(|l| l.starts_with("BENCH")) {
                    println!("{l}");
                    if l.starts_with("BENCH-SUMMARY") {
                        summary.push(l.to_string());
                    }
                }
                if !o.status.success() {
                    println!("   {} failed ({})", s.key, o.status);
                }
            }
            Err(e) => println!("   {} failed to start: {e}", s.key),
        }
    }
    println!("== all-scenes benchmark");
    for l in summary {
        println!("{l}");
    }
}

fn main() {
    #[cfg(target_arch = "wasm32")]
    {
        web_main();
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let args = parse_args();
        if args.bench_all {
            bench_all();
            return;
        }
        run(args);
    }
}

/// Web: fetch the scene's glTF files (if any) over HTTP, then run the same setup as natively.
#[cfg(target_arch = "wasm32")]
fn web_main() {
    std::panic::set_hook(Box::new(|info| {
        let msg = info.to_string();
        web_sys::console::error_1(&msg.clone().into());
        web::status(&format!("error: {msg}"));
    }));
    let args = parse_args();
    wasm_bindgen_futures::spawn_local(async move {
        if let Some(scene) = scenes::find(&args.scene) {
            if let Some(spec) = &scene.mesh {
                let r = assets::web::prefetch_gltf(&web::asset_base(), std::path::Path::new(spec.path), &|s| web::status(s)).await;
                if let Err(e) = r {
                    web::status(&format!("error: {e}"));
                    return;
                }
            }
        }
        web::status("building scene (SDF bake, probes)...");
        // let the status line paint before the (synchronous) bake
        web::next_frame().await;
        run(args);
    });
}

/// The WebGPU adapter limits of Chrome on Apple silicon (the deployed web build's main target), measured with
/// `navigator.gpu.requestAdapter()`. Native adapters offer more; constraining to these keeps native and web in step.
fn web_limits() -> bevy::render::settings::WgpuLimits {
    bevy::render::settings::WgpuLimits {
        max_texture_dimension_1d: 16384,
        max_texture_dimension_2d: 16384,
        max_texture_dimension_3d: 2048,
        max_texture_array_layers: 2048,
        max_bind_groups: 4,
        max_bind_groups_plus_vertex_buffers: 24,
        max_bindings_per_bind_group: 1000,
        max_dynamic_uniform_buffers_per_pipeline_layout: 10,
        max_dynamic_storage_buffers_per_pipeline_layout: 8,
        max_sampled_textures_per_shader_stage: 48,
        max_samplers_per_shader_stage: 16,
        max_storage_buffers_per_shader_stage: 10,
        max_storage_textures_per_shader_stage: 8,
        max_uniform_buffers_per_shader_stage: 12,
        max_uniform_buffer_binding_size: 65536,
        max_storage_buffer_binding_size: 4294967292,
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 256,
        max_vertex_buffers: 8,
        max_buffer_size: 4294967292,
        max_vertex_attributes: 30,
        max_vertex_buffer_array_stride: 2048,
        max_inter_stage_shader_variables: 28,
        max_color_attachments: 8,
        max_color_attachment_bytes_per_sample: 128,
        max_compute_workgroup_storage_size: 32768,
        max_compute_invocations_per_workgroup: 1024,
        max_compute_workgroup_size_x: 1024,
        max_compute_workgroup_size_y: 1024,
        max_compute_workgroup_size_z: 64,
        max_compute_workgroups_per_dimension: 65535,
        max_immediate_size: 64,
        ..Default::default()
    }
}

fn run(args: Args) {
    shaders::init();
    let mut scene = scenes::find(&args.scene).unwrap_or_else(|| {
        let keys: Vec<_> = scenes::registry().iter().map(|s| s.key).collect();
        panic!("unknown scene '{}', available: {}", args.scene, keys.join(", "))
    });
    if let Some(k) = args.world_scale {
        scene = scenes::scaled::scaled(scene, k);
    }
    if let Some(t) = args.target {
        scene.camera.target = bevy::math::Vec3::from_array(t);
        scene.camera.eye = None;
    }

    if let Some(s0) = args.s0 {
        scene.probes.s0 = s0;
    }
    if let Some(l) = args.levels {
        scene.probes.levels = l;
    }
    // the repository root: mesh scene paths (assets/...) are relative to it
    #[cfg(not(target_arch = "wasm32"))]
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf(); // scene asset paths are relative to the repository root
    #[cfg(target_arch = "wasm32")]
    let root = std::path::PathBuf::new(); // web: asset paths are relative to the served asset root
    let sdf = sdf::create_sdf(&mut scene, &root, &args.sdf);
    if cli_args().iter().any(|a| a == "--bake-only") {
        return; // debug: SDF bake (+ SDF_SLICES dumps) without opening a window
    }
    let t0 = bevy::platform::time::Instant::now();
    let levels = snapper::place_probes(&*sdf.sdf, &scene.bounds, &scene.probes);
    let t1 = bevy::platform::time::Instant::now();
    let links = linker::link_parents(&levels, &*sdf.sdf, &scene.bounds);
    let t2 = bevy::platform::time::Instant::now();
    let build_ms = (t2 - t0).as_secs_f64() * 1e3;
    println!(
        "probe build {build_ms:.0} ms (snap {:.0} ms, link {:.0} ms); probes per level: {:?}",
        (t1 - t0).as_secs_f64() * 1e3,
        (t2 - t1).as_secs_f64() * 1e3,
        levels.iter().map(|l| l.n()).collect::<Vec<_>>()
    );
    let mut init = solver::build_init(&scene, sdf, &levels, links);
    init.ref_opts = args.ref_opts;
    init.vskip = args.vskip;
    let shot_mode = args.opts.shot.is_some() || args.opts.bench.is_some();
    // scripted runs (shots, benches, ghost tests, fixed frame counts) open without taking focus from the user
    let scripted = shot_mode || args.opts.ghost.is_some() || cli_args().iter().any(|a| a == "--frames");
    if !scripted && cfg!(not(target_arch = "wasm32")) {
        shaders::watch();
    }
    let mut view_cfg = viewer::ViewerConfig::new(&scene, init.info.clone(), args.scale, build_ms, args.opts);
    // scripted runs render headless: no window or surface (an unfocused or occluded window gets its presentation
    // throttled by the OS, which stalls the run); the output image is read back offscreen
    let headless = scripted && cfg!(not(target_arch = "wasm32"));
    view_cfg.headless = headless;
    render::HEADLESS.store(headless, std::sync::atomic::Ordering::Relaxed);

    let frame = state::SharedFrame::default();
    let perf = perf::SharedPerf::default();

    let mut app = App::new();
    let mut plugins = DefaultPlugins.build();
    if headless {
        plugins = plugins.disable::<bevy::winit::WinitPlugin>();
        app.add_plugins(bevy::app::ScheduleRunnerPlugin::run_loop(std::time::Duration::ZERO));
    }
    app.add_plugins(
        plugins
            .set(WindowPlugin {
                primary_window: (!headless).then(|| Window {
                    title: format!("Surface-attached radiance cascades — {}", scene.name),
                    resolution: (viewer::HEADLESS_RES.x, viewer::HEADLESS_RES.y).into(),
                    present_mode: if args.novsync { PresentMode::AutoNoVsync } else { PresentMode::AutoVsync },
                    // web: render into the page's canvas, sized by its container
                    canvas: Some("#bevy".into()),
                    fit_canvas_to_parent: true,
                    prevent_default_event_handling: true,
                    ..default()
                }),
                // headless: no windows, so the app runs until a scripted mode writes AppExit
                exit_condition: if headless { bevy::window::ExitCondition::DontExit } else { bevy::window::ExitCondition::OnAllClosed },
                ..default()
            })
            .set(RenderPlugin {
                // Max adapter features/limits: TIMESTAMP_QUERY for per-pass timings, big storage buffers.
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    priority: WgpuSettingsPriority::Functionality,
                    // native runs get no more than a browser does, so a pipeline that the web build can't create
                    // fails natively too
                    constrained_limits: Some(web_limits()),
                    ..default()
                })),
                ..default()
            }),
    )
    .insert_resource(ClearColor(Color::BLACK))
    .insert_resource(view_cfg)
    .add_plugins(viewer::ViewerPlugin { frame: frame.clone(), perf: perf.clone() })
    .add_plugins(render::GiRenderPlugin { frame, perf });
    app.sub_app_mut(RenderApp).insert_resource(init);
    // a render error (e.g. a pipeline over the device limits) quits with an error status, so scripts and CI notice
    if let AppExit::Error(code) = app.run() {
        std::process::exit(code.get() as i32);
    }
}
