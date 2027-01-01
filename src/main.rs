#![recursion_limit = "256"]
//! Surface-attached radiance cascades, a real-time GI renderer on Bevy.
//!
//! Pipeline: scene → sdf → rings (snapper, linker) → solver → viewer.
//! Usage: `cargo run --release -- --scene test-room [--scale 1.0] [--novsync]`

mod assets;
mod bake;
mod cameras;
mod clip_movers;
mod clip_static;
mod clipmap;
mod crew;
mod field_asset;
mod field_pool;
mod fields;
mod flare;
mod gltf_anim;
mod gpu_util;
#[cfg(not(target_arch = "wasm32"))]
mod gpuq;
mod mesh;
mod movers;
mod linker;
mod job;
mod loader;
mod light;
mod lights;
mod lod;
mod perf;
mod place;
mod probe_job;
mod probe_wire;
mod raster;
mod ray8;
mod reference;
mod render;
mod scenes;
mod sdf;
mod shaders;
#[allow(dead_code)]
mod sharp;
mod skin;
mod sky;
mod snapper;
mod snap_work;
mod rings;
mod solver;
mod state;
mod stored;
mod taa;
mod motion_blur;
mod orb;
mod texture;
mod viewer;
mod walk;
mod words;
#[cfg(target_arch = "wasm32")]
mod web;

use bevy::prelude::*;
use bevy::render::settings::{RenderCreation, WgpuSettings, WgpuSettingsPriority};
use bevy::render::RenderPlugin;
use bevy::window::PresentMode;

struct Args {
    scene: String,
    /// uniform scale of the whole scene (scale-invariance test; analytic scenes)
    world_scale: Option<f32>,
    s0: Option<f32>,
    /// light cells this many times finer than the scene's (or `s0`'s), the field's voxels as they would be without it
    cells: Option<f32>,
    target: Option<[f32; 3]>,
    levels: Option<usize>,
    scale: f32,
    novsync: bool,
    sdf: sdf::SdfOpts,
    opts: viewer::CliOpts,
    ref_opts: reference::RefOpts,
    vskip: u32,
    /// --timing: a scripted run paced as the live app is (render.rs TIMING)
    timing: bool,
    /// --bench all: run every scene's benchmark in turn (child processes)
    bench_all: bool,
    /// --bake-light frames: write the scene's start light after so many frames (light.rs)
    bake_light: Option<u32>,
    /// --check-light frames: as --bake-light, but compared with the stored light, which fails if it is off
    check_light: bool,
    /// the arguments as given
    raw: Vec<String>,
}

#[cfg(not(target_arch = "wasm32"))]
fn cli_args() -> Vec<String> {
    std::env::args().skip(1).collect()
}

/// Arguments from a URL query (web: the page's settings, `scene=tunnel&nearRays=2&view=split`): each parameter becomes
/// `--kebab-name value` (camelCase -> kebab-case), boolean flags only when not "0".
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

/// scripted runs fail after this many seconds without a completed frame (`--watchdog`; slow adapters need more)
static WATCHDOG_S: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(120);

fn parse_args(raw: Vec<String>) -> Args {
    let mut a = Args {
        scene: scenes::DEFAULT_SCENE.into(),
        s0: None,
        cells: None,
        world_scale: None,
        target: None,
        levels: None,
        scale: 1.0,
        novsync: false,
        sdf: Default::default(),
        opts: viewer::CliOpts { frames: 240, ..Default::default() },
        ref_opts: Default::default(),
        vskip: 0,
        timing: false,
        bench_all: false,
        bake_light: None,
        check_light: false,
        raw: raw.clone(),
    };
    let mut it = raw.into_iter();
    fn num<T: std::str::FromStr>(it: &mut impl Iterator<Item = String>, name: &str) -> T {
        it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{name} needs a number"))
    }
    while let Some(arg) = it.next() {
        let o = &mut a.opts;
        match arg.as_str() {
            "--scene" => a.scene = it.next().expect("--scene needs a value"),
            "--scale" => a.scale = num(&mut it, "--scale"),
            "--s0" => a.s0 = Some(num(&mut it, "--s0")),
            "--cells" => a.cells = Some(num(&mut it, "--cells")).filter(|n: &f32| (1.0..=8.0).contains(n)),
            "--world-scale" => a.world_scale = Some(num(&mut it, "--world-scale")),
            "--target" => {
                let v: Vec<f32> = it.next().unwrap_or_default().split(',').filter_map(|x| x.parse().ok()).collect();
                assert!(v.len() == 3, "--target needs x,y,z");
                a.target = Some([v[0], v[1], v[2]]);
            }
            "--levels" => a.levels = Some(num(&mut it, "--levels")),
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
            "--frames" => { o.frames = num(&mut it, "--frames"); o.frames_set = true; }
            "--headless-res" => {
                let v: String = num(&mut it, "--headless-res");
                let (w, h) = v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).expect("--headless-res WxH");
                let _ = viewer::HEADLESS_RES_SET.set(bevy::math::UVec2::new(w, h));
            }
            "--watchdog" => WATCHDOG_S.store(num(&mut it, "--watchdog"), std::sync::atomic::Ordering::Relaxed),
            "--near" => o.near = Some(num(&mut it, "--near")),
            "--near-rays" => o.near_rays = Some(num(&mut it, "--near-rays")),
            "--primary" => o.primary_sdf = it.next().as_deref() == Some("sdf"),
            "--lod" => o.lod = Some(num::<u8>(&mut it, "--lod") != 0),
            "--lod-px" => o.lod_px = Some(num(&mut it, "--lod-px")),
            "--lod-vis" => o.lod_vis = Some(num(&mut it, "--lod-vis")),
            "--movers" => o.movers = Some(num::<u8>(&mut it, "--movers") != 0),
            "--mover-contact" => o.mover_contact = Some(num(&mut it, "--mover-contact")),
            "--lod-hit" => o.lod_hit_c0 = it.next().as_deref() == Some("c0"),
            "--novsync" => a.novsync = true,
            "--timing" => a.timing = true,
            "--clip-voxel" => a.sdf.clip_voxel = Some(num(&mut it, "--clip-voxel")),
            "--clip-levels" => a.sdf.clip_levels = Some(num(&mut it, "--clip-levels")),
            // (`clipMB` in a URL; the setting too, which the page's quality presets change while running)
            "--clip-mb" | "--clip-m-b" => {
                let v = it.next().unwrap_or_default();
                a.sdf.clip_mb = v.parse().ok();
                a.opts.settings.push(("clipMB".into(), v));
            }
            "--mesh-voxel" => a.sdf.mesh_voxel = Some(num(&mut it, "--mesh-voxel")),
            "--sharp" => a.sdf.sharp = num::<u8>(&mut it, "--sharp") != 0,
            "--sdf-movers" => a.sdf.movers_direct = it.next().as_deref() == Some("direct"),
            "--bake-only" => {}
            "--bake-light" => a.bake_light = Some(num(&mut it, "--bake-light")),
            "--check-light" => (a.bake_light, a.check_light) = (Some(num(&mut it, "--check-light")), true),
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
            "--ref-jitter" => a.ref_opts.jitter = num::<u32>(&mut it, "--ref-jitter") != 0,
            "--vskip" => {
                let v = it.next().expect("--vskip needs a list");
                for k in v.split(',').map(str::trim).filter(|k| !k.is_empty()) {
                    match k {
                        "refl" => a.opts.no_refl = true,
                        _ => a.vskip |= match k {
                            "sun" => 1, "lights" => 2, "gloss" => 16,
                            "legacy" => 32, "count" => 256, "neartr" => 512, "nearmiss" => 2048, "traceeager" => 8192, "indirect" => 16384, "tiles" => 32768,
                            _ => panic!("--vskip: unknown '{k}' (sun,lights,gloss,refl,legacy,count,neartr,nearmiss,traceeager,indirect,tiles)"),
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
                let keys: Vec<_> = scenes::SCENES.iter().map(|s| s.0).collect();
                println!(
                    "usage: surface-rc [--scene <{}>] [--s0 m] [--cells n] [--levels n] [--scale f] [--novsync] [--clip-voxel m] [--clip-levels n] [--clip-mb n] [--mesh-voxel m] [--sdf-movers clip|direct] [--sharp 0|1] [--temporal f]\n  \
                     [--probes level] [--debug 0-8] [--near 0|1|2] [--near-rays n] [--primary exact|sdf]\n  [--lod 0|1] [--lod-px px] [--lod-hit lod|c0] [--movers 0|1] [--mover-contact m] [--bounce 0|1] [--light 0|1] [--target x,y,z] [--yaw f] [--pitch f] [--dist f]\n  \
                     [--cam walk|fly|orbit] [--view rc|reference|split|diff] [--diff rel|abs] [--diff-scale f] [--split 0..1] [--freeze-time ms]\n  \
                     [--ref-scale f] [--ref-budget ms] [--ref-samples n] [--ref-depth n] [--ref-jitter 0|1]\n  \
                     [--bench secs|all [--bench-sec secs]]   (camera path benchmark: summary + bench/history.jsonl, exit)\n  \
                     [--bake-fields [scene ...]]   (bake the clipmap's per-mesh fields into assets/scenes/fields, exit)\n  \
                     [--bake-light n]   (write the light the scene starts with, as it is after n frames, to assets/scenes/light, exit; --check-light n: compare it with the one there, exit 1 if that is off)\n  \
                     [--shot out.png [--frames n]]   (screenshot after n frames, print GPU timings, exit; a .shots file: a list of shots in one run;
                     --frames n alone: run n frames, print GPU timings, exit)
                     [--timing]   (scripted runs: paced as the live app, one frame in flight; for frame times, not for image comparisons)\n  \
                     [--headless-res WxH] [--watchdog s]   (scripted runs: output size; seconds without a frame before failing)\n  \
                     [--label name]   (scripted runs: a short name in the GPU queue, default \"<scene> timing\" or \"<scene> render\")",
                    keys.join("|")
                );
                std::process::exit(0);
            }
            // the run's name in the GPU queue (gpu_queue)
            "--label" => {
                it.next();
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
    for &(key, _, _) in scenes::SCENES {
        println!("== bench {key} ({secs} s)");
        let out = std::process::Command::new(&exe).args(["--scene", key, "--bench", &secs]).args(&rest).output();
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
                    println!("   {key} failed ({})", o.status);
                }
            }
            Err(e) => println!("   {key} failed to start: {e}"),
        }
    }
    println!("== all-scenes benchmark");
    for l in summary {
        println!("{l}");
    }
}

/// `--bake-fields [scene ...]`: bake every scene's per-mesh fields that are missing (field_asset.rs) into
/// assets/scenes/fields, one child process per scene (`--scene <key> --bake-only`; a process holds one glTF scene),
/// and print each scene's bake time and file sizes. Baking every scene also removes the files none of them uses.
#[cfg(not(target_arch = "wasm32"))]
fn bake_fields() {
    let given: Vec<String> = std::env::args().skip_while(|a| a != "--bake-fields").skip(1).take_while(|a| !a.starts_with("--")).collect();
    let keys: Vec<String> = if given.is_empty() { scenes::SCENES.iter().map(|s| s.0.to_string()).collect() } else { given.clone() };
    let exe = std::env::current_exe().expect("current exe");
    let t0 = std::time::Instant::now();
    let mut used = std::collections::HashSet::new();
    for key in &keys {
        let t = std::time::Instant::now();
        let out = std::process::Command::new(&exe).args(["--scene", key, "--bake-only"]).stderr(std::process::Stdio::inherit()).output().expect("bake process");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "baking {key} failed ({}):\n{text}", out.status);
        for l in text.lines() {
            if let Some(k) = l.strip_prefix("BAKE-KEYS") {
                used.extend(k.split_whitespace().map(String::from));
            } else if l.starts_with("BAKE ") {
                println!("{l} (process {:.1} s)", t.elapsed().as_secs_f64());
            }
        }
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(field_asset::FIELD_DIR);
    let (mut n, mut bytes, mut removed) = (0, 0, 0);
    for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let key = name.strip_suffix(&format!(".{}", field_asset::EXT));
        if given.is_empty() && !key.is_some_and(|k| used.contains(k)) {
            std::fs::remove_file(e.path()).unwrap_or_else(|err| panic!("{name}: {err}"));
            removed += 1;
        } else if key.is_some() {
            n += 1;
            bytes += e.metadata().map_or(0, |m| m.len());
        }
    }
    println!(
        "BAKE-SUMMARY {} scenes, {n} field files, {:.2} MB in {}; {removed} unused files removed; {:.1} s",
        keys.len(),
        bytes as f64 / 1048576.0,
        dir.display(),
        t0.elapsed().as_secs_f64()
    );
}

fn main() {
    perf::mark_start();
    // web: the page loads scenes (web::rc_load, which starts the app with the first); an instance that only lists the
    // scenes (web::rc_catalog) never does
    #[cfg(target_arch = "wasm32")]
    return;
    #[cfg(not(target_arch = "wasm32"))]
    {
        if std::env::args().any(|a| a == "--bake-fields") {
            bake_fields();
            return;
        }
        let args = parse_args(cli_args());
        if args.bench_all {
            bench_all();
            return;
        }
        gpu_queue(&args);
        shaders::init();
        if args.target.is_some() {
            scenes::gltf_scene::still_camera();
        }
        if let Some(scene) = build_scene(&args) {
            run(args, scene);
        }
    }
}

/// The machine-wide GPU queue (gpuq.rs, render.rs gpu_slot): scripted runs take the GPU in slots of at most 15 s,
/// after their CPU work (scene build, pipeline compiles) and released between frames whenever another frame might not
/// fit. They tell the queue they are its clients at startup and fail without it. Interactive runs (a person at the
/// window) are reported to it as GPU use outside the queue; so are runs under the old lock file
/// (`SURFACE_RC_GPU_LOCKED`) and runs with `SURFACE_RC_GPUQ=off` (machines without gpuq: CI).
#[cfg(not(target_arch = "wasm32"))]
fn gpu_queue(args: &Args) {
    if args.raw.iter().any(|a| a == "--bake-only") {
        return; // CPU only
    }
    let cmd: String = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let label: String = format!("surface-rc {cmd}").chars().take(200).collect();
    let outside = |why: &str| {
        // best effort: logged by the daemon if one runs
        let _ = gpuq::report("unqueued", &format!("{why}: {label}"), false);
    };
    if !scripted(args) {
        let _ = gpuq::report("interactive", &label, false);
        return;
    }
    if std::env::var_os("SURFACE_RC_GPU_LOCKED").is_some() || gpuq::under_lockf() {
        println!("gpu queue: under the old GPU lock (lockf): outside gpuq");
        outside("under the old gpu.lock");
        return;
    }
    if std::env::var("SURFACE_RC_GPUQ").is_ok_and(|v| v == "off") {
        println!("gpu queue: off (SURFACE_RC_GPUQ=off, for machines without gpuq): outside gpuq");
        outside("SURFACE_RC_GPUQ=off");
        return;
    }
    if let Err(e) = gpuq::report("client", &label, true) {
        eprintln!("gpu queue: {e}\nscripted runs take the GPU through gpuq (README \"Scripted runs\")");
        std::process::exit(4);
    }
    // timed runs (benches, --timing, PERF_TRACE) run alone; renders judged by their image share the GPU. The name for the
    // queue's page: --label, or the scene and which of the two it is
    let after = |flag: &str| args.raw.iter().position(|a| a == flag).and_then(|i| args.raw.get(i + 1)).cloned();
    let timed = args.timing || args.opts.bench.is_some() || std::env::var_os("PERF_TRACE").is_some();
    let exclusive = timed || args.opts.shot.is_none();
    let what = if timed { "timing" } else if args.opts.shot.is_some() { "render" } else { "run" };
    let name = after("--label").unwrap_or_else(|| format!("{} {what}", after("--scene").unwrap_or_else(|| "default scene".into())));
    gpuq::set_request(name, exclusive);
    render::queue_gpu(label);
}

/// Web (web::rc_load): load the scene of `query` (the page's settings as a URL query). Its glTF files are fetched over
/// HTTP while the current scene keeps running; then the current scene goes (loader.rs), and the new one is built as
/// natively and installed in the app, or starts the app if this is the first. A later load ends this one at its next
/// await. Returns the load's number (the scene's state carries it as `load`).
#[cfg(target_arch = "wasm32")]
fn web_load(query: String) -> u32 {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static LOADS: AtomicU32 = AtomicU32::new(0);
    static RUNNING: AtomicBool = AtomicBool::new(false);
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            let msg = info.to_string();
            web_sys::console::error_1(&msg.clone().into());
            if msg.contains("Unable to find a GPU") {
                web::status("error: the browser gives this page no GPU, so the scene can't be shown. Quit the browser completely and open it again.");
            } else {
                web::status(&format!("error: {msg}"));
            }
        }));
        shaders::init();
    });
    let n = LOADS.fetch_add(1, Ordering::Relaxed) + 1;
    let load = async move {
        let args = parse_args(url_args(&query));
        web_fetch_glb(&args).await?;
        // the current scene goes before the next is built: the scene globals are then free, and its GPU memory too
        loader::unload();
        while loader::claimed() {
            web::next_frame().await;
        }
        web::scene_gone();
        web::status("building scene (SDF bake, probes)...");
        // let the status line paint first
        web::next_frame().await;
        let pause = web::pauses();
        let mut planned = plan_scene(&args, &pause).await;
        web_fetch_fields(&mut planned, &pause).await?;
        let Some((scene, mut sdf)) = build_sdf(&args, planned) else { return Ok(()) };
        order_coplanar(&mut sdf, &pause).await;
        fill_clipmap(&scene, &mut sdf, &pause).await;
        let probes = place_probes(&args, &scene, &sdf, &pause).await;
        fill_textures(&mut sdf, &pause).await;
        let sky = sky::Cube::of(scene.sky.as_ref(), &pause).await;
        let mut b = finish_build(&args, scene, sdf, probes, sky);
        assets::web::clear();
        b.cfg.load = n;
        if RUNNING.swap(true, Ordering::Relaxed) {
            loader::submit(b);
        } else {
            run(args, b);
        }
        Ok::<_, String>(())
    };
    wasm_bindgen_futures::spawn_local(async move {
        if let Some(Err(e)) = web::unless(|| LOADS.load(Ordering::Relaxed) != n, load).await {
            web::status(&format!("error: {e}"));
        }
    });
    n
}

/// Fetch the scene's glb, which scenes::find reads.
#[cfg(target_arch = "wasm32")]
async fn web_fetch_glb(args: &Args) -> Result<(), String> {
    let Some(path) = scenes::glb_path(&args.scene) else { return Ok(()) };
    let path = std::path::Path::new(scenes::split_spec(path).0);
    assets::web::prefetch_gltf(&web::asset_base(), path, &|s| web::status(s)).await
}

/// Fetch the clipmap's baked fields (field_asset.rs), which build_sdf reads, and hash the geometry, which names what is
/// stored with them; and the sky map.
#[cfg(target_arch = "wasm32")]
async fn web_fetch_fields(planned: &mut Planned, pause: &impl AsyncFn()) -> Result<(), String> {
    if let Some(s) = &planned.scene.sky {
        assets::web::prefetch(&web::asset_base(), &[s.path.into()], "sky map", &|s| web::status(s)).await?;
    }
    let sdf::SdfPlan::Fields(c) = &mut planned.plan else { return Ok(()) };
    let files = field_asset::paths(&c.srcs);
    job::in_slices(pause, async |pace| c.hash_geometry(&files, &pace).await).await;
    let paths: Vec<_> = files.into_iter().map(|p| std::path::Path::new("assets").join(p)).collect();
    let r = assets::web::prefetch(&web::asset_base(), &paths, "baked fields", &|s| web::status(s)).await;
    r.map_err(|e| format!("{e} (`cargo run --release -- --bake-fields` bakes them)"))
}

/// Build the scene of `query` and create the renderer's passes for it, without the app (web::rc_record: the page's
/// build runs this on a stand-in for WebGPU that records the pipelines).
#[cfg(target_arch = "wasm32")]
async fn web_record(query: &str) -> Result<(), String> {
    shaders::init();
    let args = parse_args(url_args(query));
    web_fetch_glb(&args).await?;
    let mut planned = plan_scene(&args, &async || ()).await;
    web_fetch_fields(&mut planned, &async || ()).await?;
    let (scene, mut sdf) = build_sdf(&args, planned).ok_or("no scene")?;
    order_coplanar(&mut sdf, &async || ()).await;
    fill_clipmap(&scene, &mut sdf, &async || ()).await;
    let probes = place_probes(&args, &scene, &sdf, &async || ()).await;
    fill_textures(&mut sdf, &async || ()).await;
    let sky = sky::Cube::of(scene.sky.as_ref(), &async || ()).await;
    let b = finish_build(&args, scene, sdf, probes, sky);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::BROWSER_WEBGPU, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let adapter = instance.request_adapter(&Default::default()).await.map_err(|e| e.to_string())?;
    let limits = adapter.limits().or_worse_values_from(&device_limits());
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits, ..Default::default() }).await.map_err(|e| e.to_string())?;
    let f = viewer::Controls::new(&b.cfg).frame_key(&b.cfg);
    render::passes(&device, &queue, b.init, &f);
    Ok(())
}

/// WebGPU's default limits (what every WebGPU implementation offers without asking for more). Native runs are
/// constrained to them, so anything that runs natively runs on the web, on any GPU.
fn web_limits() -> bevy::render::settings::WgpuLimits {
    bevy::render::settings::WgpuLimits::default()
}

/// The device's limits: WebGPU's defaults, but the buffer sizes the adapter offers (on the web as natively). The
/// buffers sized by the output resolution (the view scratch, the TAA history) grow past the defaults' 256 MB buffer and
/// 128 MB binding at retina resolutions (2560x1600: a 320 MB view scratch); everything sized by the scene keeps to
/// the defaults (the probe rings' planning, `web_limits`).
fn device_limits() -> bevy::render::settings::WgpuLimits {
    bevy::render::settings::WgpuLimits { max_buffer_size: u64::MAX, max_storage_buffer_binding_size: u64::MAX, ..web_limits() }
}

/// Scripted runs: shots, benches, ghost tests, fixed frame counts.
fn scripted(args: &Args) -> bool {
    args.bake_light.is_some() || args.opts.shot.is_some() || args.opts.bench.is_some() || args.opts.ghost.is_some() || args.raw.iter().any(|a| a == "--frames")
}

/// A scene with its glTF loaded and its SDF planned (main.rs `plan_scene`), to be built (`build_sdf`, `order_coplanar`, `fill_clipmap`, `place_probes`, `fill_textures`, `finish_build`).
struct Planned {
    scene: scenes::Scene,
    plan: sdf::SdfPlan,
    /// the repository root (natively; on the web, the served asset root)
    root: std::path::PathBuf,
}

/// Build the scene of `args` on the CPU (glTF, SDF bake, probe rings), ready for the app (loader.rs). None for
/// `--bake-only`. (On the web, web_load takes these steps, with awaits between them.)
#[cfg(not(target_arch = "wasm32"))]
fn build_scene(args: &Args) -> Option<loader::SceneBuild> {
    let (scene, mut sdf) = build_sdf(args, job::now(plan_scene(args, &async || ())))?;
    let probes = bevy::tasks::block_on(async {
        order_coplanar(&mut sdf, &async || ()).await;
        fill_clipmap(&scene, &mut sdf, &async || ()).await;
        let probes = place_probes(args, &scene, &sdf, &async || ()).await;
        fill_textures(&mut sdf, &async || ()).await;
        probes
    });
    let sky = job::now(sky::Cube::of(scene.sky.as_ref(), &async || ()));
    Some(finish_build(args, scene, sdf, probes, sky))
}

/// The scene of `args` with its glTF loaded and its SDF planned.
async fn plan_scene(args: &Args, pause: &impl AsyncFn()) -> Planned {
    let mut scene = scenes::find(&args.scene).unwrap_or_else(|| {
        let keys: Vec<_> = scenes::SCENES.iter().map(|s| s.0).collect();
        panic!("unknown scene '{}', available: {} or a .glb path", args.scene, keys.join(", "))
    });
    pause().await;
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
    let mut sdf_opts = args.sdf.clone();
    if let Some(n) = args.cells {
        sdf_opts.clip_voxel = sdf_opts.clip_voxel.or(scene.mesh.as_ref().and_then(|m| m.clip_voxel)).or(Some(sdf::probe_voxel(scene.probes.s0)));
        scene.probes.s0 /= n;
    }
    if let Some(l) = args.levels {
        scene.probes.levels = l;
    }
    // the repository root: mesh scene paths (assets/...) are relative to it
    #[cfg(not(target_arch = "wasm32"))]
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf(); // scene asset paths are relative to the repository root
    #[cfg(target_arch = "wasm32")]
    let root = std::path::PathBuf::new(); // web: asset paths are relative to the served asset root
    let plan = sdf::plan_sdf(&mut scene, &root, &sdf_opts, pause).await;
    Planned { scene, plan, root }
}

/// The planned scene and its distance field (the clipmap's fields read, natively baked first where missing). None for
/// `--bake-only`.
fn build_sdf(args: &Args, p: Planned) -> Option<(scenes::Scene, sdf::SdfProvider)> {
    let Planned { scene, plan, root } = p;
    let bake_only = args.raw.iter().any(|a| a == "--bake-only");
    let sdf = match plan {
        sdf::SdfPlan::Ready(p) => p,
        sdf::SdfPlan::Fields(c) => {
            let assets_dir = root.join("assets");
            // natively a field file that is missing is baked here, loudly (the web build ships them: web/dist.sh)
            #[cfg(not(target_arch = "wasm32"))]
            {
                let t0 = std::time::Instant::now();
                let (baked, present, bytes) = field_asset::bake_missing(&c.srcs, &assets_dir);
                if baked > 0 && !bake_only {
                    eprintln!(
                        "WARNING: {baked} of {} baked fields were missing from assets/{}: baked them now ({:.1} s). \
                         `cargo run --release -- --bake-fields` bakes every scene's ahead of time.",
                        baked + present,
                        field_asset::FIELD_DIR,
                        t0.elapsed().as_secs_f64()
                    );
                }
                if bake_only {
                    let keys: Vec<String> = c.srcs.iter().filter(|s| field_asset::has_triangles(s)).map(field_asset::field_key).collect();
                    let gpu: u64 = keys
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .iter()
                        .filter_map(|k| field_asset::gpu_bytes(&std::fs::read(assets_dir.join(field_asset::field_path(k))).ok()?))
                        .sum();
                    println!(
                        "BAKE {}: {} fields ({baked} baked, {present} present), files {:.2} MB, GPU {:.1} MB, {:.1} s",
                        args.scene,
                        baked + present,
                        bytes as f64 / 1048576.0,
                        gpu as f64 / 1048576.0,
                        t0.elapsed().as_secs_f64()
                    );
                    println!("BAKE-KEYS {}", keys.join(" "));
                    return None;
                }
            }
            let builds = field_asset::read(&c.srcs, &assets_dir).unwrap_or_else(|e| panic!("baked field: {e}"));
            c.finish(builds)
        }
    };
    if bake_only {
        return None; // debug: SDF bake (+ SDF_SLICES dumps) without opening a window
    }
    Some((scene, sdf))
}

/// The order in which the mesh's coplanar surfaces draw (raster.rs RasterData::order_coplanar).
async fn order_coplanar(sdf: &mut sdf::SdfProvider, pause: &impl AsyncFn()) {
    if let Some(r) = &mut sdf.raster {
        r.order_coplanar(sdf.geometry, pause).await;
    }
}

/// The mesh's base-colour textures (raster.rs RasterData::fill_textures): last, as on the web they decode beside the rest.
async fn fill_textures(sdf: &mut sdf::SdfProvider, pause: &impl AsyncFn()) {
    if let Some(r) = &mut sdf.raster {
        r.fill_textures(pause).await;
    }
}

/// The clipmap's bricks around the initial camera (clipmap.rs FieldsInit::fill_first).
async fn fill_clipmap(scene: &scenes::Scene, sdf: &mut sdf::SdfProvider, pause: &impl AsyncFn()) {
    let t0 = bevy::platform::time::Instant::now();
    let lights = solver::static_lights(&scene.direct_ids, sdf.mesh_mats.len());
    if let Some(f) = &mut sdf.fields {
        f.fill_first(&lights, sdf.geometry, pause).await;
        println!("clipmap: first fill {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
}

/// The movers' probes (movers.rs), and the scene's probe rings around its initial camera (rings.rs), placed in full
/// (scripted runs) or as far as a first frame needs, with the ms the rings took.
async fn place_probes(args: &Args, scene: &scenes::Scene, sdf: &sdf::SdfProvider, pause: &impl AsyncFn()) -> (movers::MoverInit, rings::RingSet, f64) {
    let movers = movers::place(scene, &sdf.mover_sdfs, sdf.geometry, scene.probes.levels, pause).await;
    let t0 = bevy::platform::time::Instant::now();
    // the stacks' boxes reach where their base spacing projects to the target footprint (at the output height)
    let k = viewer::ring_k(args.opts.lod_px.unwrap_or(viewer::PROBE_PX), viewer::headless_res().y as f32, scene.camera.yfov);
    let view = {
        let c = &scene.camera;
        let eye = c.eye.unwrap_or_else(|| c.target + c.dist * bevy::math::Vec3::new(c.yaw.sin() * c.pitch.cos(), c.pitch.sin(), c.yaw.cos() * c.pitch.cos()));
        let fw = (c.target - eye).normalize_or(bevy::math::Vec3::NEG_Z);
        let rt = fw.cross(bevy::math::Vec3::Y).normalize_or(bevy::math::Vec3::X);
        let res = viewer::headless_res().as_vec2();
        rings::View { eye, fw, rt, up: rt.cross(fw), tan_h: (c.yfov * 0.5).tan(), aspect: res.x / res.y }
    };
    // memory bounds the LOD range: where the rings' buffers would exceed one storage binding, the boxes shrink (each
    // stack hands over to the next nearer the camera) until they fit
    let max_bind = web_limits().max_storage_buffer_binding_size as f32;
    let over = |r: &rings::RingSet| solver::ring_binding_bytes(r).iter().map(|b| b.1 as f32 / max_bind).fold(0.0, f32::max);
    let name = sdf.geometry.map(|g| rings::RingSet::sizes_name(&g, &scene.bounds, &scene.probes, view.eye, k, max_bind));
    let mut rings = stored::or(
        "probe rings' sizes",
        name.clone(),
        async |b| rings::RingSet::of_sizes(&sdf.sdf, &scene.bounds, &scene.probes, view.eye, k, over, b, pause).await,
        async || rings::RingSet::sized(&sdf.sdf, &scene.bounds, &scene.probes, view.eye, k, over, pause).await,
        |r| r.sizes(),
    )
    .await;
    let sized_ms = t0.elapsed().as_secs_f64() * 1e3;
    // a live app starts with the coarse levels, and with as much of the rest as is there by the time the pipelines are
    let whole = scripted(args);
    #[cfg(target_arch = "wasm32")]
    let ready = move || !whole && web::compiles_waiting() == 0;
    #[cfg(not(target_arch = "wasm32"))]
    let ready = move || !whole;
    rings.open(&sdf.sdf, pause).await;
    let name = name.as_ref().map(rings::RingSet::first_name);
    let first = stored::or("first probes", name, async |b| rings.first_from(b), async || rings.snap_first(&sdf.sdf, pause).await, |f| f.bytes()).await;
    rings.place(&sdf.sdf, view.eye, Some(view), first, ready, pause).await;
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "probe build {build_ms:.0} ms ({sized_ms:.0} to size it); {} ring stacks of {} levels (K {:.1} cells); probes per level: {:?}; slots {}",
        rings.stacks(),
        rings.nls,
        rings.k,
        rings.pools.iter().map(|p| p.count()).collect::<Vec<_>>(),
        rings.pools.iter().map(|p| p.cap()).sum::<usize>()
    );
    (movers, rings, build_ms)
}

/// The scene ready for the app: its GPU setup data and viewer configuration.
fn finish_build(args: &Args, scene: scenes::Scene, sdf: sdf::SdfProvider, (movers, mut rings, build_ms): (movers::MoverInit, rings::RingSet, f64), sky: Option<sky::Cube>) -> loader::SceneBuild {
    let name = scene.file.zip(scene.mesh.as_ref()).map(|(f, m)| light::Light::name(&f, m, &scene.probes, &scene.bounds));
    #[cfg(not(target_arch = "wasm32"))]
    let bake = args.bake_light.map(|frames| {
        let name = name.expect("a glTF scene");
        light::Bake::new(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(light::path(&name)), name, args.check_light, frames, &rings)
    });
    // (settings that make another light than the one stored)
    let dark = [args.opts.light, args.opts.bounce, args.opts.movers].contains(&Some(false)) || args.bake_light.is_some();
    let light = name.filter(|_| !dark).and_then(|n| light::Light::read(&n, &stored::light(&n)?)).map_or(vec![], |l| rings.light(l));
    let mut init = solver::build_init(&scene, sdf, rings, movers);
    init.light = light;
    init.sky = sky;
    #[cfg(not(target_arch = "wasm32"))]
    {
        init.bake_light = std::sync::Mutex::new(bake);
    }
    init.ref_opts = args.ref_opts;
    init.vskip = args.vskip;
    let mut cfg = viewer::ViewerConfig::new(&scene, init.info.clone(), args.scale, build_ms, args.opts.clone());
    cfg.headless = scripted(args) && cfg!(not(target_arch = "wasm32"));
    // glTF scenes with animations: Bevy plays them, which poses the movers and the camera
    let anim = scene.mesh.as_ref().filter(|m| m.path.ends_with(".glb") && scenes::gltf_scene::animated()).map(|m| {
        let glb = assets::read(&assets::file(m.path)).and_then(|b| gltf_anim::moving_parts(&b)).unwrap_or_else(|e| panic!("{}: {e}", m.path));
        gltf_anim::AnimBuild { path: m.path.to_string(), glb, scene: m.gltf_scene.map(String::from) }
    });
    loader::SceneBuild { init, cfg, anim }
}

fn run(args: Args, scene: loader::SceneBuild) {
    // scripted runs open without taking focus from the user
    let scripted = scripted(&args);
    if !scripted && cfg!(not(target_arch = "wasm32")) {
        shaders::watch();
    }
    #[cfg(not(target_arch = "wasm32"))]
    if scripted {
        // a scripted run that stops producing frames (a deadlock, a hung GPU) fails instead of hanging
        std::thread::spawn(|| {
            // seconds without a completed frame: before the first one (SDF bake, pipeline compiles), then between frames
            let stall = WATCHDOG_S.load(std::sync::atomic::Ordering::Relaxed);
            let (first_s, stall_s) = (600.max(stall), stall);
            let (mut last, mut since) = (0, std::time::Instant::now());
            loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let n = render::RENDER_FRAMES.load(std::sync::atomic::Ordering::Relaxed);
                let limit = if n == 0 { first_s } else { stall_s };
                // time in line for the GPU, or while shaders compile (minutes, cold, on some drivers), is not a stall
                if n != last || render::GPU_WAITING.load(std::sync::atomic::Ordering::Relaxed) || shaders::building() {
                    (last, since) = (n, std::time::Instant::now());
                } else if since.elapsed().as_secs() >= limit {
                    eprintln!("watchdog: no frame completed for {limit} s (after {n} frames)");
                    std::process::exit(3);
                }
            }
        });
    }
    // scripted runs render headless: no window or surface (an unfocused or occluded window gets its presentation
    // throttled by the OS, which stalls the run); the output image is read back offscreen
    let headless = scene.cfg.headless;
    render::HEADLESS.store(headless, std::sync::atomic::Ordering::Relaxed);
    render::TIMING.store(headless && args.timing, std::sync::atomic::Ordering::Relaxed);

    let frame = state::SharedFrame::default();
    let perf = perf::SharedPerf::default();
    let slot = loader::SceneSlot::default();

    let mut app = App::new();
    let mut plugins = DefaultPlugins.build();
    if headless {
        plugins = plugins.disable::<bevy::winit::WinitPlugin>();
        app.add_plugins(bevy::app::ScheduleRunnerPlugin::run_loop(std::time::Duration::ZERO));
    }
    #[cfg(target_arch = "wasm32")]
    {
        // the page's own handler stays, which shows the error on it (web_load)
        plugins = plugins.disable::<bevy::app::PanicHandlerPlugin>();
    }
    app.add_plugins(
        plugins
            .set(WindowPlugin {
                primary_window: (!headless).then(|| Window {
                    title: format!("Surface-attached radiance cascades — {}", scene.cfg.scene_name),
                    resolution: (viewer::headless_res().x, viewer::headless_res().y).into(),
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
                // The adapter's WebGPU features (TIMESTAMP_QUERY for per-pass timings) at WebGPU's default limits,
                // but the adapter's buffer sizes (device_limits).
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    priority: WgpuSettingsPriority::Functionality,
                    // native runs get no more than a browser does (no native-only features, such as storage in
                    // adapter-specific texture formats), so a pipeline that the web build can't create fails natively too
                    disabled_features: Some(bevy::render::settings::WgpuFeatures::all_native_mask()),
                    constrained_limits: Some(device_limits()),
                    ..default()
                })),
                ..default()
            }),
    )
    .insert_resource(ClearColor(Color::BLACK))
    // full rate without the focus too: Bevy's default runs an unfocused window, or a canvas while the page's panel or
    // the address bar has the focus, on a 60 Hz timer. A hidden tab gets no animation frames, so it stops.
    .insert_resource(bevy::winit::WinitSettings::continuous())
    .insert_resource(slot.clone())
    .add_plugins(viewer::ViewerPlugin { frame: frame.clone(), perf: perf.clone() })
    .add_plugins(render::GiRenderPlugin { frame, perf, slot })
    .add_plugins(gltf_anim::GltfAnimPlugin)
    .add_plugins(loader::LoaderPlugin);
    #[cfg(not(target_arch = "wasm32"))]
    if render::GPU_QUEUED.load(std::sync::atomic::Ordering::Relaxed) {
        // the app's clock leaves out the time spent in line for the GPU between slots: a benchmark's camera path and
        // frame intervals, and unfrozen animation, run as if the GPU had been there all along
        app.add_systems(First, queue_clock.before(bevy::time::TimeSystems));
    }
    loader::install(app.world_mut(), scene);
    // a render error (e.g. a pipeline over the device limits) quits with an error status, so scripts and CI notice
    let exit = app.run();
    #[cfg(not(target_arch = "wasm32"))]
    render::release_gpu_slot();
    if let AppExit::Error(code) = exit {
        std::process::exit(code.get() as i32);
    }
}

/// The app's clock without the time spent waiting for GPU slots (main.rs run).
#[cfg(not(target_arch = "wasm32"))]
fn queue_clock(mut s: ResMut<bevy::time::TimeUpdateStrategy>) {
    let now = bevy::platform::time::Instant::now();
    let waited = std::time::Duration::from_nanos(render::GPU_WAITED_NS.load(std::sync::atomic::Ordering::Relaxed));
    *s = bevy::time::TimeUpdateStrategy::ManualInstant(now.checked_sub(waited).unwrap_or(now));
}
