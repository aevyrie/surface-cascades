# surface-cascades

Real-time global illumination with **surface-attached radiance cascades**, in Bevy 0.20 (wgpu 30 compute shaders),
native and web (WebGPU).

```
cargo run --release -- --scene gi-showcase --room leak
cargo run --release -- --help
```

## How it works

`docs/ALGORITHM.md` is the specification: what each part computes and the error it introduces. Changes name
the error they reduce and are measured with `tools/qgate.py` against the path-traced reference.

- **Probes live on surfaces.** Instead of a volume grid, cascade-0 probes are snapped onto the scene's surfaces
  (`snapper.rs`): each sits just off a surface with that surface's normal, so empty space and solid interiors cost
  nothing. Each higher level has coarser spacing; every probe links to up to 8 parents on the level above
  (`linker.rs`, trilinear weights, plus a visibility-masked set).
- **Radiance cascades.** Level i traces rays over the distance interval [start_i, end_i), with 4× the
  directions and a longer interval at each level up. Levels are solved top-down: where a ray's interval misses, it
  takes the merged radiance of its parents in that direction. Hits are shaded with direct light plus the previous
  frame's irradiance at the hit (multi-bounce by feedback).
- **Merge:** where a ray escapes its interval, each of its 8 trilinear parents is reached through the short seam
  from the ray's end to the parent ray's start. A blocked seam (the parent's ray starts behind an occluder) takes
  the occluder's shaded radiance instead; the blocked seams of a texel share one hit.
- **Scheduling.** The probe updates do a fixed amount of work per frame (the GI quality setting `giQuality`: 2^17 cascade
  texels at high, the default; 3·2^15 at medium; 2^16 at low). Every active probe updates at one pace, by a sweep over
  the 16 directions of a level-0 map: one direction after the other, and for each the texels inside it of every active
  probe, coarse levels to fine, so light found by a coarse ray reaches the finest level in the same step. At a lower
  quality a sweep takes more frames. Ahead of the sweep run what changed: texels a moving object reaches, and slices of
  directions (at most 64 each) whose luminance changed by more than 0.2% of their share or that read probes changed
  since their last update. Those queue themselves on the GPU for a frame within the next 4, with no readback in between.
- **Contribution** (`lodVis`): shaders stamp the probes they read for visible pixels, and the probes read at those probes'
  hits (one bounce deep); the stamps are read back a few frames later and spread to linker parents. A probe that is
  stamped again after a while without updates next, ahead of the sweep.
- **Irradiance** is integrated per probe from cascade 0 (cosine irradiance about the probe normal + L1 SH for
  arbitrary normals). Pixels interpolate nearby probes with normal-similarity and plane weights.
- **Near field.** The pixel is cascade −1 over [0, start_1): level 1's merged radiance as if nothing were nearer
  plus a contact term, both found at a fixed number of points per frame on a pixel grid and averaged over each surface
  there, before the view pass, which interpolates them. Each frame's estimate stands alone: no history.
- **Geometry** is a signed distance field: glTF scenes are composited into a camera-centred sparse clipmap from
  per-part brick fields baked ahead of time; the analytic furnace test is traced exactly. Primary visibility for
  meshes is rasterized.
- **Moving objects** carry their own object-space cascades (`movers.rs`): probe levels with the world cascade's
  spacing ratios, directions and intervals, the top one merging into the world level above it. Every lookup on the
  mover, including cascade ray hits, reads its own probes (so a bright mover doesn't light itself through world
  probes), at the level the world's camera-relative LOD serves at its distance; the levels below it are not traced.
- **Skinned meshes** (glTF skins, `skin.rs`) are rasterized with linear-blend skinning from the joint matrices of
  Bevy's animation and lit like any surface; rounded boxes fitted to their bones stand for them in the clipmap, so they
  cast shadows and add bounce (`docs/ALGORITHM.md`, Skinned meshes).
- **Antialiasing.** Primary rays (and the raster G-buffer) are offset within their pixel by an 8-frame Halton
  sequence; `taa.rs`, Bevy's TAA, blends each frame's samples into the history, moved by motion vectors (camera, movers
  and skinned meshes) and clipped to the frame's own 3×3
  neighbourhood, with the lens glare added to its samples, then tonemaps. It antialiases only: the GI it receives is
  already denoised.
- **Reference.** A progressive path tracer (`reference.rs`) traces the true scene (exact analytic SDF, or triangle
  BVHs for meshes), independent of every real-time structure, for split/diff views and error stats.

## Source map

| file | contents |
|---|---|
| `scenes/*.rs` | scenes: CPU SDF + WGSL (`scene_static`, `scene_dynamic`, `material`, `is_direct_light`, `sky`) + per-frame uniforms; `scene_lib.wgsl` shapes and ops |
| `sdf.rs`, `bake.rs`, `fields.rs`, `clipmap.rs`, `mesh.rs` | SDF providers: analytic, brick fields, clipmap; glTF loading and the CPU field bake |
| `field_asset.rs` | per-mesh fields baked ahead of time (KTX2 files), read as the scene's glb is |
| `field_pool.rs` | the fields' pages resident on the GPU: those the clipmap's composite reads, in a pool of fixed size |
| `snapper.rs`, `linker.rs` | probe placement on surfaces; parent links |
| `solver.rs`, `lod.rs` | cascades (all levels traced in one dispatch and their hits shaded in one, then a merge per dependency wave of level entries; all levels in shared storage buffers), irradiance, camera-relative LOD, contribution scheduling |
| `probe_job.rs`, `job.rs` | the probes' CPU work off the frame: ring updates and work lists for the next frames, made on a thread of their own (in slices on the web) |
| `taa.rs` | temporal antialiasing: Bevy's, as a compute pass: jittered primary visibility resolved with motion vectors and a neighbourhood clip |
| `flare.rs`, `flare/psf.rs` | lens glare: the view's samples convolved by FFT with a lens's point spread function, added before TAA |
| `movers.rs` | object-space probes for moving objects |
| `skin.rs` | skinned meshes: raster payload (bind pose, joints, weights), and the bodies of bones rays meet |
| `viewer.rs`, `render.rs`, `main.rs` | view pass (shading, near trace, reflections), controls, render-graph glue, CLI |
| `raster.rs` | raster G-buffer for mesh scenes |
| `ray8.rs` | eight rays at a time against a moving object's bounds: vector instructions on the web (`tools/ray8_check.sh` compares them with the scalar code) |
| `reference.rs`, `ref_bvh.rs` | path-traced reference, error stats |
| `perf.rs` | per-pass GPU timestamps |
| `words.rs` | one-thread dispatches between passes: lists' sizes into indirect dispatches, counters back to 0 |
| `shaders.rs`, `crates/shader-registry` | shader files, pipelines rebuilt when a file they read changes |
| `web.rs`, `web/` | wasm entry, page, control panel |

Shaders are assembled from `common + fields + scene_lib + scene WGSL + sdf provider + mover_common + lookup +
<pass>`. Every pipeline reads its files through `shaders.rs` and the `crates/shader-registry` crate: natively from
`src/shaders`; release and web builds also embed them (used without the source tree, and when a file on disk
doesn't build at startup). Interactive native runs watch the files: saving a `.wgsl` file rebuilds the pipelines
that read it within about half a second. A file that fails to compile keeps the last good pipeline and prints the
error in the terminal and the HUD. The sources don't depend on the scene beyond its WGSL, which glTF scenes share,
and its rect-light count (lights, sky, skins and the direct-light voxel box are uniforms): one WGSL per combination of two features (movers,
surfaces that are direct lights) and rect-light tier (the scene's rect lights rounded up to 4, which sizes the
passes' per-light arrays), so glTF scenes compile at most twelve sets of pipelines, four for scenes of up to 4 rect
lights; pipes are kept per
process by label and source, and a scene loaded after another reuses them, as the browser's shader cache does across
page loads.

## Development

```
cargo install dioxus-cli --version 0.7.12 --locked   # once
./dev.sh cornell                                     # any scene, then any flags
```

`dev.sh` runs a dev build under `dx serve --hot-patch` with the `hotpatch` feature (Bevy's `hotpatching`), so both
shaders and Rust reload live. Saving a `.rs` file patches the running app in a few seconds: every system body and
everything it calls each frame (pass encoding, uniforms, UI), in the main and render worlds. Code that ran once at
startup (scene build, GPU buffers and layouts) keeps its old result, and patches can't change struct layouts:
press `r` in the `dx` terminal to rebuild and restart. The feature is never enabled by release or web builds.
Without `dx`, `cargo run -- --scene cornell` uses the same dev profile (tuned for short incremental rebuilds) with
shader hot reload.

## Controls
The web page has no setting keys (its panel holds every setting); there keys only move the fly camera. Natively:
the camera starts in fly mode, in the zoo on foot (`--cam walk|fly|orbit`; walking: eye height, walls stop it, WASD, shift runs, space jumps, and the mouse looks with no button held: Escape frees it, a click captures it again; on the web page a click or the first step captures it). Otherwise drag to look/orbit, scroll to change speed (fly) or zoom
(orbit). Touch: one finger drags, two pinch to zoom (orbit); the web page shows two thumbsticks, the left one flies (from
orbit too) and the right one looks, faster the farther they are pushed. The orbit turns about the centre of the camera preset's room (a glb camera's `room` box), else of the scene;
switching to orbit picks the room the eye is in. C: fly / orbit camera (fly: WASD, Q/E or space
down/up, shift 4×; in fly mode D moves instead of toggling direct light). X: view (rc / path-traced reference /
split, drag the divider / diff). Y: diff relative / absolute. , and .: diff scale. Z: freeze animation time (lets
the reference converge with moving objects). V: GI on/off (off: direct light only). T: temporal reuse on/off. B: bounce. L: moving lights.
D: direct lights. A: temporal antialiasing (orbit mode; in fly mode A moves). F: freeze GI. R: reflections (high, medium, off). N: near field. M: near-trace rays (1–16). K: primary rays
exact / sdf. G: debug view (shaded, irradiance, lighting, direct, specular, probe normals, probe count, normals,
near-field occlusion, probe levels and cells). P or 1–5: probe overlay (mover probes in magenta). [ ]: exposure. O: LOD.
U: mover probes. I: camera preset (rooms). H: HUD. F12: screenshot. Esc: quit.

**Temporal reuse** (T, `history`): off renders every frame from scratch: no cascade blend. Temporal antialiasing (A, `taa`) is separate: it only antialiases the final image. On: `temporal` is the cascade blend factor.

## Scripted runs
`--shot out.png --frames N` renders N frames, saves a screenshot, prints `PERF` lines with per-pass GPU ms, and
exits. `gpu_total_ms` is the sum of the timed passes; `gpu_frame_ms` the whole frame on the GPU, including the copies and
Bevy's own passes that no pass time counts. `cpu` lines are the frame's CPU sections (`src/perf.rs` lists them).
With `PERF_TRACE` or `--timing`, each line is a mean, p95 and worst over the run's second half (in a `.shots` script, over
the step), with the CPU sections and the frame interval; every pass label seen is listed, so an in-process A/B prints
both sides. With `PERF_TRACE`, `TRACE` lines give the last timed frame's pass timeline. Passes
that share no resource may overlap on the GPU (the `TRACE` timeline shows it), and each one's time then includes the
other's work; `PERF_SERIAL=1` runs every timed pass alone, so each line is that pass's own cost (frames take longer:
use it for accounting, not for frame times). The `PERF mode` line says which mode a run used.
The `PERF conditions` line (`BENCH conditions` for `--bench`) gives the machine's state at the run's gpuq grants, the
worst over its slots: the load average against the CPU count, the GPU's use by others just before, and the power
source (`load 4.1/10, GPU 12% busy, ac`). It ends `NOT COMPARABLE` when the load was above the CPU count or the Mac ran
on battery (the GPU can then run at a fraction of its speed): that run's times don't compare with others'.
`--timing` paces a scripted run as the live app: one frame in flight (the CPU prepares the next frame while the GPU runs
this one, so the frame interval is the slower of the two), and a camera move's CPU work spread over frames. Without it a
`--shot` run waits for the GPU every frame, which makes its images repeatable and its frame interval the sum of CPU and
GPU time. Don't compare images from `--timing` runs.
In a `.shots` script, a step given in seconds (`30s - freeze=0 sway=6`) runs that long: with `freeze=0` the scene's
animation runs, and `sway=<s>` turns and slides the camera about its pose with that period, so `--timing` runs measure
frames with things moving.
Scripted runs (`--frames`, `--shot`, `--bench`, `--ghost`) ignore input and open without taking focus. They render headless at 1280×800 (`--headless-res WxH` sets another size) and fail after 120 s without a completed
frame (`--watchdog s`; time spent waiting for the GPU doesn't count).
A shot to be set beside a Cycles render takes `--flare 0`: Cycles renders have no lens glare, so with it the bright
sources' halos read as a difference. The reference, split and diff views and the reference dumps are already without it.

The GPU is shared machine-wide through gpuq (`~/code/gpuq`, installed with `cargo install --path ~/code/gpuq`; its
README has the protocol), a queue that hands out slots of at most 15 s; a holder still running at 15 s is killed.
Scripted runs are its clients: they register at startup (and fail without gpuq), build the scene and compile
pipelines first, then take a slot before their first frame's GPU work and release it between frames, with the GPU
idle, whenever the next frame might not fit (10 s into the slot, less two of its longest frames). A long run is a
series of slots, and its frames don't depend on where they end: the app's clock leaves out the waits, so benchmark
paths and frame intervals are as without the queue. The run prints `gpu slot: <s>, <n> frames` per slot. Timed runs
(`--bench`, `--timing`, `PERF_TRACE`) take exclusive slots, which run alone; `--shot` renders take shared ones, which a few runs
use at once (`GPUQ_CLASS=exclusive` or `shared` overrides it). The queue shows each run by `--label <name>`, default
`<scene> timing` or `<scene> render`. Interactive runs are reported to gpuq as GPU use outside the queue.
`SURFACE_RC_GPUQ=off` runs without it, for machines without gpuq (CI); runs under the old lock (`lockf` on
`~/.cache/surface-rc/gpu.lock`, or `SURFACE_RC_GPU_LOCKED`) skip it, as that lock is their turn, and are reported as
outside the queue. `gpuq status` shows the holders, the queue and recent kills.

Overrides: `--temporal`, `--history 0|1`, `--probes`, `--debug 0-8`, `--bounce 0|1`,
`--light 0|1`, `--near 0|1|2`, `--near-rays n`, `--contact-detail high|medium` (the near trace's points: at most 256,000 a frame, the default; 1.5 times as far apart), `--primary exact|sdf`,
`--clip-voxel m`, `--clip-levels n`, `--clip-mb n` (the clipmap brick cache's memory cap, MB; by default 1/32 of the GPU's memory, 128 to 512; on the web 256, or 128 on touch devices and where the GPU's largest buffer is smaller), `--mesh-voxel m`, `--sdf-movers clip|direct`, `--sharp 0|1` (the clipmap keeps corners sharp; in a page's address `sharp=1`), `--lod 0|1`, `--lod-r m`, `--lod-hit c0`,
`--lod-px px` (6: level i is active out to where its spacing projects to px pixels), `--gi-quality high|medium|low` (the probe updates' GPU ms per frame: 6, 4, 3), `--shadow-quality high|low|reference|1-8` (direct-light shadows traced on a pixel grid of stride 4, the default; 8; or 1, every pixel; or the stride given; the other pixels take their grid cell's corners' on the same surface), `--lod-vis 0|1` (contribution scheduling, on), `--flare 0|1` (lens glare, on), `--flare-i k` (glare strength, 1), `--flare-blades n` (iris blades, 3), `--taa 0|1` (on),
`--movers 0|1`, `--mover-contact x`, `--textures 0|1` (on: base-colour textures on primary pixels; off: each material's mean albedo, which the GI uses either way), `--target x,y,z` (holds the camera there: a glTF scene's animated camera and presets don't move it), `--yaw/--pitch/--dist`, `--room name`, `--cam orbit|fly`,
`--view rc|reference|split|diff`, `--diff rel|abs`, `--diff-scale f`, `--split 0..1`, `--freeze-time ms`,
`--ref-scale f` (0.5), `--ref-budget ms` (8), `--ref-jitter 0|1` (1: sample positions uniform over each pixel, a box
pixel filter, which TAA approximates; 0: pixel centres), `--ref-samples n` (256), `--ref-depth n` (1024: paths end by Russian
roulette; n surface vertices, the sky seen from all but the last, as RC gathers it through probes), `--vskip list`, `--scale`, `--novsync`, `--hud 0`. Any runtime setting can be given as `--key value`.
`--bake-only` exits after the SDF bake.

- `./shot.sh <name> <args...>` writes `shots/<name>.{png,log}`.
- `--bench secs [--bench-path sweep|orbit|fly]`: camera path with deterministic time; prints per-pass GPU ms
  avg/p50/p95/max, the slowest frames and dropped frames, appends to `bench/history.jsonl`. `--bench all` runs every
  scene. Bench mode keeps one frame in flight (the CPU prepares the next frame while the GPU runs this one) so each is timed;
  `BENCH_PIPELINED=1` doesn't wait.
- `--ghost <mode>:<prefix>`: step response. Converges, applies one change and dumps raw frames after it. Modes:
  `cam` / `cam=<deg>` (turn), `light` (animation +1.5 s), `time=<ms>`, `toggle` (lights), `color=<name>`
  (gi-showcase). `tools/converge.py <prefix>` reports the error above the noise floor and the fraction of the step
  reached 1–32 frames after it. `hold`, `hold=<frame>` and `pan=<deg>` dump 32 consecutive frames
  instead: the camera still from frame 400 or the given frame (GI settling), or turning that many degrees a frame
  (frame-to-frame stability); `step=<ms>` advances the animation by that much a frame. These end with the perf table
  (with `PERF_TRACE`, each pass's mean over the run's second half: the cost of a frame with objects moving).

## Measuring quality
- GPU work runs in slots machine-wide through gpuq (Scripted runs): timed runs hold exclusive slots, so GPU timings
  are clean. The tools start `surface-rc` directly (it queues itself); Blender renders hold a slot per
  render (`blender -b --python tools/gpuq_blender.py --python <script>`); other GPU programs run under
  `gpuq run -- <cmd>`, which holds one slot for the whole command.
- `tools/heavy CMD...`: every heavy job (release build, gate, Blender render, benchmark) runs through it. It waits while the load average is above 8, then runs the command at background priority on the efficiency cores, with cargo and Blender limited to 4 threads, so the machine stays usable.
- `tools/compare.py out.png [--cols N] [--title t] "label=a.png" ...`: a labelled comparison sheet, each panel with its
  label above it; every side-by-side image (renders, references, before and after) is made with it.
- `tools/qgate.py [--quick] [--render-refs] [--scenes a,b] [--spp n] [--json out] [-- <RC args>]`: per view of the scene set, relL1,
  gradL1 (relative L1 of the differences between neighbouring 8×8 block means: blockiness, probe grids, shadow
  edges), ratio (mean RC / mean reference: above 1 is energy gain) and GPU ms. RC and reference are compared over the same
  footprint: the reference is box-filtered per pixel (`--ref-jitter`, Cycles' box filter of width 1) at half
  resolution, and the RC image (antialiased by TAA) is box-filtered over each reference texel. Each view's reference is traced once
  (1024 spp) and cached in `~/.cache/surface-rc/ref` under the renderer's content key of the image (`REF_KEY`,
  `REF_CACHE`, `REF_DUMP`: tracer source, geometry, camera, uniforms, samples), so variants compare against the same
  converged image. A glb view whose Cycles reference isn't cached stops the gate: Blender renders it only with
  `--render-refs`. Each line shows the change of relL1 and gradL1 from `tools/qgate_baseline.json`. `--quick`
  measures 4 views (cornell, cove, leak-closed, sphere) at half the frames for iterating (relL1 within about 0.003
  of a full run); the full gate runs before a commit. It stops when `target/release/surface-rc` was not compiled from
  the checkout's own sources (the renderer prints `BUILD <source hash> <source tree>`, `build.rs`).
- `tools/invariants.py`: the invariants of `docs/ALGORITHM.md`: no energy gain, no probe grid or brightness bias on a
  curved surface (the `sphere` view, `tools/blocky.py`), quality no worse than
  `tools/qgate_baseline.json`, scale invariance (`tools/scale_test.py`: the scene at ×0.01 / ×1 / ×100 via
  `--world-scale`), and no renderer parameters in scenes.
- **Bias:** `REF_DUMP=ref.f32 RC_DUMP=rc.f32` (with `--view diff`) write the linear reference (when it reaches
  `--ref-samples`) and RC image (at `--frames`), rgba32f; compare means per channel. Screenshots are tone-mapped and
  hide large errors in bright regions.
- **glTF scenes against Cycles:** each test scene is a Blender build script (`tools/scenes/<scene>.py`, helpers in
  `tools/scenes/scene_lib.py`) that writes one `.glb` with its geometry, Principled materials, lights, cameras and keyed
  animation: `blender -b --factory-startup --python tools/scenes/cornell.py -- assets/scenes/cornell.glb`. Rectangle
  and sphere lights are emissive geometry tagged `{"light": "rect"|"sphere"}` in the node's extras (glTF has no area or
  sphere lights); the sun is a glTF directional light with irradiance as its intensity. `tools/cycles_ref.py <glb>
  <out_dir> [--time-ms t] [--spp n] [--res WxH]` imports the glb into Blender and renders each camera with Cycles to a
  linear EXR (no denoise, clamp or tone mapping); run it with `--python tools/gpuq_blender.py` first, and keep each
  render within one slot (qgate sizes its sample passes so). `surface-rc --scene assets/scenes/<x>.glb`
  renders the same file (`src/scenes/gltf_scene.rs`: geometry through the mesh-scene bake, the first glTF camera, the
  tagged lights), and `tools/scene_diff.py <cycles.exr> <out_prefix> name=<RC_DUMP .f32 or .exr> ...` (run under
  Blender's Python) prints ratio and relL1 per render and writes a side-by-side with error maps. `tools/qgate.py` measures
  the glb views (`cornell-glb`, `test-room-glb` and their `-direct` views) against Cycles references cached in
  `~/.cache/surface-rc/cycles` by the hash of the glb (rebuilt from its script on every run), `tools/cycles_ref.py` and
  the settings, loaded with `REF_FILE` so the renderer computes the same statistics as for the other views; `-direct`
  references are Cycles' direct light only (`cycles_ref.py --direct`). The glb's animation is played by Bevy
  (`src/gltf_anim.rs`: bevy_gltf clips, paused at the frame time; Bevy is given the glb's nodes and clips only) and poses the animated nodes, which are movers.
  Every glTF camera is a camera preset by node name (`--room <name>`); a camera node's extras `{"room": [min, max]}`
  (six numbers, `scene_lib.camera(..., room=)`) are the box it views, which the orbit camera turns about and zooms
  out to; the first animated camera's preset follows its animation. The glTF scene's extras `{"sky": [r, g, b]}`
  are a uniform sky, `{"bench": [[eye, target], ...]}` (six numbers each) the benchmark's camera keyframes,
  `{"exposure": k}` the default exposure and `{"probe_spacing": m}` the level-0 probe spacing. Empties tagged
  `{"probe_volume": true}` (`scene_lib.probe_volume`) bound where probes go: only surfaces inside their union get
  probes, so the outside of a closed shell gets none, and empty space that reaches no volume is baked solid. Occluders must be at least two SDF voxels and one level-0 probe spacing thick
  (`scene_lib.min_thickness`). Walls, floors, rugs and pictures carry base-colour textures (`scene_lib.material(..., tex=Tex(...))`:
  designed patterns drawn with numpy, such as herringbone, planks, tiles, brick, wallpaper, wainscoting, baseboards,
  rugs and framed pictures; box-projected in world metres or fitted to the object, JPEG inside the glb); Cycles
  renders them from the same file. `assets/scenes/gi-showcase.glb` (`tools/scenes/gi_showcase.py`) is the GI showcase
  block with cameras `cove`, `reflector` and `leak` (qgate views `cove-glb`, `reflector-glb`, `leak-glb`).
  `assets/scenes/city.glb` (`tools/scenes/city.py`) is the large-scale test: a 400 m district at 1:1 scale under a low
  sun, built from an instanced kit, with human-scale pieces (bench, steps, door and window recesses, bollards,
  railing, sign, car) as separate meshes; cameras `street`, `alley`, `courtyard`, `rooftop` (qgate views `city-*`)
  and `fly`, an animated fly-through from the street to the rooftop for benchmarking.
  `assets/scenes/character.glb` (`tools/scenes/character.py`) is the test room with a skinned character who waves,
  crouches and jumps: "Robot RoCKet" by TeKen_art30
  (<https://sketchfab.com/3d-models/robot-rocket-f04d70f5a38943098da45f76e7ebb238>, [CC BY
  4.0](https://creativecommons.org/licenses/by/4.0/)), changed: the mesh simplified to 68,000 triangles, the
  glow of his neon 10 times stronger, and unused bones removed (`tools/scenes/robot_simplify.py`; the result and its `CREDITS.txt` are in
  `assets/third_party/robot-rocket/`), scaled and placed in the scene. One mesh of four materials on 72 joints.
  `tools/bevy-baseline` (a separate crate: `cargo run --release --manifest-path tools/bevy-baseline/Cargo.toml --
  <glb> <camera> <time_ms> <out.f32>`) renders the same glb as stock Bevy 3D would (StandardMaterial, shadowed
  punctual lights, no ambient or GI): an approximation for comparison. Each sphere light gets a point light of the
  same radius and flux; each rect light gets an approximation: a spot light along its normal, a uniform
  65 deg cone carrying the rect's flux (pi L A), with no cosine falloff and point shadow maps instead of area
  shadows.
- `./reftest.sh` checks the reference is bit-identical across field resolutions.
- `./ab.sh` interleaves whole runs for timing A/Bs; `VIEW_AB='from=>to'` compiles a B view pipeline from a text
  substitution (several joined by `&&&`) and alternates it frame by frame (same clocks and contention).
  `BUDGET_AB=<laps>` with `--bench` alternates the path's laps in pairs between the per-frame move budget and doing
  a move's work all at once; each frame logs its side as the CPU section `ab budget off`.

## Web build (wasm32 + WebGPU)

```
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130   # must match Cargo.lock's wasm-bindgen
./web/build.sh              # build to web/pkg and serve (no-cache) on http://localhost:8080
```

Open <http://localhost:8080/web/?scene=cornell> in a browser with WebGPU. `./web/build.sh --no-serve` only builds.
The page loads the wasm with a build id in its URLs, so a rebuilt pkg is never mixed with a cached one.

The page initialises the wasm once and passes it each scene to load (`rc_load`, the scene's settings as a URL
query): the first load starts the app, later ones replace the scene in the running app without a page reload
(`src/loader.rs`: the scene's resources, glTF animation and GPU state go, the window and GPU device stay). The scene
list is `pkg/catalog.json`, which `web/build.sh` writes from the wasm's `rc_catalog` (`web/catalog.mjs`, node), so it
shows at once, and stays when WebGPU is missing or the renderer fails; the panel then says why.

A page can set defaults on its root element: `data-args="scene=cornell"` (settings the URL's parameters override,
e.g. a hosted copy's starting scene), `data-asset-base` (the URL scene files are relative to; `web/index.html` gives
".", the page's own folder, so the staged site works at a domain's root and under any path, and `web/serve.py` serves
the repository's `assets/` at `/web/assets/` as well; without it, the site root) and `data-glb-json` (a host that doesn't serve .glb files: each scene as base64 in
`assets/scenes/<name>.glb.json`, split into `<name>.glb.<i>.json` parts above the host's file size limit; written
by `python3 web/glb_json.py <out> [MiB]`).

**Baked fields.** Mesh scenes' per-mesh distance fields are baked ahead of time, not in the app:
`cargo run --release -- --bake-fields [scene ...]` writes each one that is missing to `assets/scenes/fields/` (one
KTX2 file per field: its narrow-band bricks and coarse grid, RG8Unorm, Zstandard supercompressed, named by a hash of
everything its bake reads: a changed glb, scene setting or bake code names a new file, so a file is never stale) and
prints each scene's bake time and sizes; baking every scene removes the files none uses. The app reads them as it
reads the scene's glb (one file per distinct field, however many instances place it). A missing file stops the web
load with its name; natively the app bakes it before it starts, with a warning. `./web/dist.sh` bakes them and ships
them with the glbs.

**Start light.** `cargo run --release -- --scene <scene> --bake-light 3000 --freeze-time 2500` writes the settled light of a
scene's coarsest probes to `assets/scenes/light/` (`src/light.rs`; needs a GPU), which the scene then starts with. The file
is named by a hash of the glb and all else in the scene that sets its light: after a change the scene starts dark until
it is baked again (delete the old file). `--check-light 3000` in place of `--bake-light` compares the file with what the
renderer makes and fails if there is none for the scene as it is, or if it is more than 3 % off: run it for each scene
that has one before a release, as a change of the renderer's code doesn't rename the file. Both run at the default output
size: the probes the light is stored for depend on the picture's height. `web/record.mjs` packs it (`pkg/scenes/<scene>.light`, up to 60 KB); the page
fetches it beside the scene and uses it if it is there by the time the scene is built.

**Recordings.** The page asks for what a scene's first frame needs as it opens, while the wasm still downloads, and as a
scene is picked from the list, while the renderer builds it: the GPU device, the renderer's compute pipelines and the scene's files (`web/early.js`). `node web/record.mjs dist` (the last
step of `./web/dist.sh`; no GPU) writes each scene's pipelines (`pkg/scenes/<scene>.json`, about 110 KB compressed) and
its baked fields in one file (`.fields`) by building the scene in the wasm on a stand-in for WebGPU. With the fields go
the slowest results of the scene's start (`src/stored.rs`: the probe rings' sizes, their first probes, the movers' probes, the clipmap's first fill, the draw order of coplanar surfaces, the
textures' mean colours), each named by a hash of
all it is computed from and its code's version: a load with another camera or setting finds none and computes them. The draw order
depends on the geometry alone and is too slow for the page: other geometry than the recorded (another city seed) draws without it.
`node web/stored.mjs dist <url>` checks that Chrome computes the same. The renderer asks
for its device, pipelines and files as it does without them, and is given those already under way. Behind a scene on the
screen pipelines start one by one, so their shaders' parsing never holds up its frames for long. A page without
recordings (`web/build.sh`), or with a setting that changes the view's shaders (reflections, debug views), makes and fetches them then. Picking another scene before
the last has loaded ends that one's downloads, its CPU work and its compiles that haven't started.

**Textures.** On the web up to three workers decode a scene's texture images and make their mips, where the images are
more than 300 kB (`web/textures.js`; the same code as natively, `src/texture.rs`), and end when the last is done.
The page builds the scene meanwhile: what the build reads of the images (their mean colours, their mips' number and least alpha) is stored
with the scene. As many fewer pipelines compile, so that the first frame isn't kept waiting for a core.

**Deploy.** `.github/workflows/web.yml` builds the site with `./web/dist.sh` (the wasm build and the native field
bake in parallel jobs) and pushes it to the `web-dist`
branch on pushes to main that touch `src/`, `web/`, `assets/scenes/` or the Cargo files (a newer push cancels a running build).
Netlify publishes that branch as is.

- **Panel and URL.** Every control is a URL parameter (`?scene=gi-showcase&room=leak&view=split&nearRays=8`);
  changes are written back to the URL. CLI flags work as parameters with the `--` dropped. The panel's mode switch
  picks one of three modes, kept in the URL as `ui`: Minimal (no `ui`: scene, room, camera, GI on/off, quality
  Low/High: presets of `lodPx`, `nearRays`, `contactDetail`, `shadowQuality` and `giQuality`, table `QUALITY` in `web/app.js`; a phone starts at Low; `rainbow=0`: the zoo's room 2.1 keeps its red wall (otherwise an LED wall, its colour going round the hues every 12 s, to show how fast the bounced light follows); `cells=2`: light cells half as wide (1 to 8, off by default; the voxels stay as they are; it costs time and memory); `fullRes=1`, switch "Full resolution" on dense screens: draws at the screen's own pixels instead of the page's), Full (`ui=advanced`: every control
  in collapsible groups, and the timing HUD; click the HUD for its details) and Hidden (`ui=hidden`: canvas only, with
  a faint button in the top-left corner to come back; `ui=advanced,hidden` comes back to Full). `ui=hitch` records 15 s of frames and shows what the late ones have in common, and `ui=cost` shows what a frame takes at Low and at High, at Low with one setting changed at a time, and what passes, barriers and large reads cost by themselves, for phones (`web/hitch.js`). The panel title
  collapses the panel to a pill, as it starts on small screens. The UI takes no keys: keys fly the camera, and the
  in-canvas HUD is a switch in the Debug group.
- **GI off** (`gi=0`, key V): final shading without indirect light (probes, near field, reflections), only direct
  light and emission; the probes keep updating, so turning it back on is immediate.
- **Scripting.** `window.rc.set(key, value)`, `rc.state()` (JSON; its GPU times are null, and `passes` empty, unless `rc.timed(true)` or the timing HUD has frames timed), `rc.catalog()`; `rc.lit()` tells
  whether the scene picked last is on the screen with its lighting (while it loads: the scene before it, then its own
  surfaces in even light).
- **Headless screenshots.** `node web/shot.mjs '<query>' out.png [seconds]` drives headless Chrome over DevTools.
- **Limits.** 10 storage buffers per shader stage (group 0 is packed to fit, natively too); no threads (probe
  placement is single-threaded); no filesystem (no bench, shots or dumps); browser shader checks cost about
  1.5–2× on the view pass.

## Scenes
Every scene is one `.glb` in `assets/scenes/`, built in Blender by `tools/scenes/<scene>.py` (see "glTF scenes against
Cycles" above) and committed; `--scene <key>` or `?scene=<key>` loads it, and `--scene <path>.glb` loads any other.
A glb can hold variants of a scene as glTF scenes that share meshes and images: `--scene <path>.glb#<name>` loads
the glTF scene `<name>` (the dioramas' `night`), and the plain path its default scene.

- **gi-showcase**: three rooms where indirect light is the point. Camera presets `--room cove|reflector|leak`,
  `?room=`, I key (native), or "Room" in the panel; each orbits about its own room.
  - **cove**: closed room; sphere lights behind a lip light only the ceiling, everything else is ceiling bounce.
  - **reflector**: closed white room; a sunbeam through a roof slot lands on a tilted orange card turning about the
    vertical (a mover), so its bounce lobe sweeps round the walls.
  - **leak**: two rooms sharing a wall; the east room has no direct light and is fed only through a doorway and a
    slit. A sliding door closes and reopens the doorway.
- **cornell**: Cornell box with a ceiling rectangle light and a blue sphere orbiting under it.
- **test-room**: box room with a ceiling light, a moving orange sphere light and a blue emitter behind a wall stub.
- **window-room**: a room lit only by a clear-day sun and sky through one window: everything but the sunlit patch is
  bounce light.
- **tunnel**: a winding cave lit through its entrance (sky, low sun) opening into a chamber lit by neon strips and a
  circling lantern; its benchmark walks in from outside (the glb's `bench` keyframes).
- **gallery**: showroom of glossy and metal materials under skylight strips and a wall panel (rectangle lights), with
  two moving sphere lights and an emissive cube.
- **house**: two-storey interior lit through two windows; a swinging door, a drifting lamp, a sealed closet that must
  stay black.
- **city**: a 400 m district at 1:1 scale, the large-scale test.
- **street**, **street-night**: "Stylized Little Japanese Town Street" by Michał Solarek
  (<https://sketchfab.com/3d-models/stylized-little-japanese-town-street-200fc33b8a2b4da98e71590feeb255a8>, CC BY 4.0;
  source files in `assets/third_party/japanese-street/`), a lane of houses and shops crossing a canal, about 10 ×
  7.6 × 14 m. By day a mid-morning sun and a clear sky; at night (`street.glb#night`) a faint moon, the paper
  lanterns (the middle one of each stack a sphere light) and glowing windows. Camera presets `lane`, `bridge`,
  `overview` and `fly` (10 s, for benchmarking); qgate views `street-<camera>` and `street-night-<camera>` against
  Cycles (`--scenes street-lane,...`; not in the default gate).
- **inn**, **inn-night**: "Fantasy Game Inn" by sirsaugsage
  (<https://sketchfab.com/3d-models/fantasy-game-inn-192bf30a7e28425ab385aef19769d4b0>, CC BY 4.0; source files in
  `assets/third_party/fantasy-inn/`), a roofless cut-away taproom, about 8 × 4 × 12 m. By day the sun falls into
  the open room; at night (`inn.glb#night`) five candles and a lantern (sphere lights) and the stove's grate light
  it. Camera presets `hall`, `stove`, `overview` and `fly`; qgate views `inn-<camera>` and `inn-night-<camera>`
  (named only, like the street's).
- **tokyo**, **tokyo-night**: "Littlest Tokyo" by Glen Fox (glenatron)
  (<https://sketchfab.com/models/94b24a60dc1b48248de50bf087c0f042>, CC BY 4.0; the three.js examples' copy in
  `assets/third_party/littlest-tokyo/`), a textured street corner with a tram and a lucky cat, about 16 × 13 × 16.5 m.
  By day a low warm sun and a dusk sky; at night (`tokyo.glb#night`) a dim moon, the street lamps (sphere lights), a
  rect light over each lit shop window, and the glowing interiors and paper lanterns. The tram, the cat's paw, a
  hopping sprite, a fan, a sign and two cables are movers; the cat and birds are skinned. Camera presets `street`,
  `corner`, `overview` and `fly`; qgate views `tokyo-<camera>` and `tokyo-night-<camera>` (named only, like the
  street's).
- **picapica**: the mini diorama and a robot of "PICA PICA Assets" by SEED, Electronic Arts
  (<https://github.com/SEED-EA/pica-pica-assets>, **CC BY-NC 4.0: not for commercial use**; source files in
  `assets/third_party/pica-pica/`), put together as in Bevy's Solari example: a sun, a partly cloudy sky, and a robot with
  glowing eyes that drives laps. Camera presets `solari` (that example's view), `eye` and `overview`; qgate views
  `picapica-<camera>` (named only).
- The sky of **picapica** and **bevy-city** (`"environment"` in a scene's extras, `src/sky.rs`): "Kloofendal 48d Partly
  Cloudy (Pure Sky)" by Greg Zaal, sky edits by Jarod Guest (Poly Haven, CC0; `assets/third_party/poly-haven/`), its sun
  taken out: `tools/sky_map.py`. The one of **bevy-city-dusk**, made the same way: "Belfast Sunset (Pure Sky)" by Dimitrios
  Savva and Greg Zaal, sky edits by Jarod Guest (Poly Haven, CC0).
- **bevy-city**: a procedural city after Bevy's `bevy_city` example (`examples/large_scenes/bevy_city`), static and
  without its cars, kitbashed from Kenney's City Kit Commercial, Roads and Suburban (<https://kenney.nl>, CC0; the
  pieces in `assets/third_party/kenney-city/`). Generated at load from a seed and a size (`--scene bevy-city`, 12 × 12
  blocks of seed 5; `bevy-city:<seed>` or `bevy-city:<seed>:<size>` for others): blocks of forest, houses, mid-rise
  or high-rise buildings by a noise of their position, painted in bold colours over pale streets, under a daytime sun. `tools/scenes/kenney_city_kit.py`
  gathers the pieces, unchanged, into `assets/scenes/kenney-city-kit.glb` (a mesh per piece and texture); the
  generator (`src/scenes/kit_city.rs`) places them as glTF nodes, and each piece's field, baked once by
  `--bake-fields`, serves every seed and size. Camera presets `overview` (Bevy's starting view), `street` and
  `avenue`. `bevy-city-dusk` is the same city at dusk: the last sun on the upper floors under an evening
  sky, the streets lit by large signs.
- **zoo**: a hall of numbered test stations, one lighting case each, after Unreal's Content Examples maps. Thirteen
  4 × 4 × 3.5 m bays open onto a 30 m hall through door-sized portals, alternating sides and staggered, so their
  lights stay apart; each has a placard and a floor number. Camera presets: `0-hall`, one per station named by its
  number (`--room 2.4-glossy`), and `fly`, a 30 s walk down the hall (glTF animation). qgate views `zoo-<slug>`
  (`--scenes zoo-corners,...`; not in the default gate) against Cycles.
  - **1.1 Concave corners**: a white room with a corner block: corner darkening, near-field lines along edges.
  - **1.2 Contact**: a sphere and a box on the floor, a square pillar: contact shadows, leaks at the pillar's base.
  - **1.3 Convex edges**: a thick-walled box with a window, seen from outside: rounded convex edges.
  - **1.4 Thin walls**: a partition at exactly the minimum thickness, a bright light in the closed room behind it.
  - **1.5 Fine detail**: a slatted bench, 17 cm steps and a 2.5 cm railing beside large walls: sub-voxel geometry.
  - **2.1 Colour bleeding**: saturated red and green walls facing a white box and sphere.
  - **2.2 Penumbrae**: plates at three heights under an area light and under a small sphere light.
  - **2.3 Sun and sky**: sun and sky through a window: a sunlit patch on the floor and its bounce.
  - **2.4 Glossy and metal**: spheres at roughness 0.05–0.6, metal and dielectric, before dark stripes.
  - **2.5 Emissive surfaces**: a small bright emissive panel (not a tagged light) in a dark bay.
  - **2.6 Cove**: a 0.9-albedo bay lit only by the ceiling's bounce from a light behind a lip.
  - **3.1 Movers**: a sliding door and a sphere light circling a pillar.
  - **3.2 Skinned character**: `character.py`'s robot ("Robot RoCKet" by TeKen_art30, CC BY 4.0, changed: see
    `character.glb` above) waving, crouching and jumping on a plinth.

`furnace` (`src/scenes/furnace.rs`, analytic) is the white furnace test for `tools/qgate.py` and `tools/invariants.py`;
it is not in the menu. Animation: `light` (L) off holds the rest pose; `freeze` / `--freeze-time ms` (Z) pauses or
picks a phase.

## Implementation notes
- **No energy gain.** Bounce light is a feedback loop (hits read the previous frame's irradiance), so every step
  from radiance to irradiance must be non-expansive: probe integration weights each octahedral texel by its true
  solid angle (`oct_texel`), and the L1 SH lookup uses the kernel (1 + n·d)/4, which is never negative and
  integrates to π. A lookup then never exceeds π × the brightest radiance the probe saw, so each bounce scales energy
  by at most the albedo. `tools/invariants.py --only energy` checks it, including the gi-showcase leak room at several
  `--clip-voxel` sizes and the furnace at `--furnace-albedo 0.9` (emission 2 (1 − a), so the exact radiance stays 2).
- **Metal fast math** folds `x != x` to false: NaN tests must check the exponent bits.
- **WGSL `select()` evaluates both sides**: never put an expensive fallback in it.
- Shaders are compiled without naga's runtime checks (about 20% of the view pass on Metal); `WGSL_CHECKED=1`
  restores them.
- **Shader compile time.** GPU compilers inline every call, so a function is compiled once per call site that
  reaches it, and NVIDIA's Direct3D 12 driver, which has the longest compiles, takes time in proportion to the reads of
  the distance field and the probes left after inlining. So the heavy functions have one call site each, and code that
  reads the field or the probes in several places is one loop with one read: the shadow march with its occluders' cross-sections
  (`soft_shadow_cone`), a hit's light and irradiance from the probes (`probe_read`), a normal's taps (`hit_normal`). A
  point's static and dynamic distances share one level search (`field_at`), and what is known of a hit is passed on, not
  read again. The mesh movers' fields are left out of the marches where the clipmap holds the movers
  (`MOVERS_IN_CLIP`). A pass that only reads another's result doesn't carry its code: the passes that trace rays (cascades,
  near fields, mover cascades, near trace, quarter-rate reflections) leave their hits in a buffer, and one pipeline shades
  them all (`hit_shade.wgsl`), a thread per hit; the filter of the near
  trace's points has one of its own (`near_filter_main`). To time a change,
  compare the CPU time of compiles, which other work on the machine distorts much less than their duration. The view pipeline is specialized per
  (debug view, primary mode) and compiled on first use, as are the reference views' and the probe overlay's passes
  (`Pipe::lazy`); the reference's triangle BVH is built then too. Natively each module is compacted to what its entry points reach before the driver compiles it, and
  the pipelines created together compile in parallel, each on a thread of its own, alongside the scene's setup; a
  pipeline's first use waits for its compile.
  Each compile logs its time; `COLD_SHADERS=1` bypasses the driver's shader cache, so the times are those of a first
  run (`COLD_SHADERS=<tag>`: bypasses it the first time the tag is used, for a second scene compiled after a first).
  On the web the browser compiles them in the background (`web/pipelines.js`), several at once, the start view's first
  and then the slowest, from the moment the page opens or the scene is picked where the scene has a recording (`web/early.js`); they leave
  two cores free, for the page and the browser. The page's status line counts them. Until all are ready the page draws the scene's G-buffer in even light, with
  a shader that reads no field, probe or light (view.wgsl `start_main`), so the scene can be moved through at once.
- Static lights (`frame.static_lights`): when no static material is a direct light (the scene's `direct_ids`), soft
  shadows skip material lookups.
- Light visibility cache (`light_vis.wgsl`): each cascade-0 probe proves which lights static geometry blocks for every
  point within one spacing of it, and shading points skip those lights' shadow marches (the march would return 0).
  Bits tested before a light last moved are ignored. Every probe, the movers' own included, also caches each light's shadow factor at its
  position: probe-ray hits evaluate the lights in closed form with those factors interpolated instead of marching.
  Off with clipmaps and scenes whose static SDF is animated; `VIS_CACHE=0` turns it off (A/B).
- Tile shadow clearance (view.wgsl `tile_main`, `tile_light_main`; lookup.wgsl `tile_light`): per 8×8-pixel tile and
  light, a Lipschitz proof that every pixel's shadow march would return exactly 1; those pixels skip the march. Runs
  from the G-buffer (raster primary), before the view pass.
- An interval that starts inside solid counts as a hit, shaded at the face the ray entered through.
- Under vsync the GPU clock drops until the work fills the frame, so GPU ms is not a direct measure of headroom;
  dropped frames are.
- Env: `LOD_DEBUG` per-level active/updated counts; `MV_DEBUG` mesh-mover field samples; `LIGHT_CUT`, `CASC_CONE`,
  `RASTER_SMALL` tuning overrides.

# License

This project is dual licensed:

* MIT License ([LICENSE-MIT](LICENSE-MIT) or [http://opensource.org/licenses/MIT](http://opensource.org/licenses/MIT))
* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or [http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0))

The third-party scenes in `assets/third_party/` keep their own licences (CC0 or CC BY 4.0); each folder's
`CREDITS.txt` names its author, source and licence.

## Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
