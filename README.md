# surface-rc — surface-attached radiance cascades (Bevy)

Surface-attached radiance cascades in Bevy 0.20.1, using wgpu 30 compute shaders.

```
cargo run --release -- --scene test-room
cargo run --release -- --help
```

## History
This started as a port of the WebGL2 prototype `proto/`, which is now retired; this is the only renderer. It was ported up to
proto's final commit `53c9c03`, except d346840's large-scene prototypes (see "Not ported"). Proto is in git history
before its removal. `docs/INTERFACES.md` (proto's module interfaces) and `docs/LARGE_SCENES.md` (measured
large-scene options, ranked) are kept here. "proto" below means that prototype.

## Module map (mirrors the retired proto/)

| proto/              | bevy-port/src/                         | notes |
|---------------------|----------------------------------------|-------|
| scenes/*.js         | scenes/*.rs (CPU SDF + WGSL string)    | `Scene { sdf, wgsl, bind }`; WGSL defines `scene_static/scene_dynamic/material/is_direct_light/sky` |
| scenes/common.js    | scenes/common.rs, shaders/scene_lib.wgsl | `sd_box`, `sd_sphere`, `op_u`; lights go in the `frame` uniform |
| sdf.js              | sdf.rs, shaders/sdf_{baked,hybrid,analytic,bake_ids}.wgsl | `map`, `calc_n`, `trace`; baked field by default (analytic: 160 voxels or `sdf_voxel` over `sdf_bounds`; `--sdf analytic` = proto v1; `--sdf hybrid` = exact `scene_static` within 2 voxels) |
| sdf.js (clipmap)    | sdf.rs, shaders/sdf_clip.wgsl          | `--sdf clipmap` (mesh scenes): per-part fields composited into camera-centred clipmaps |
| mesh/gltf.js, mesh/bake.js | mesh.rs, bake.rs                 | glTF loader (+ normals, UVs, base-colour images, per-node parts); CPU bake (rayon): same grid, bricks, 3D jump flooding, sign vote; `bake_grid` with sign hints for chunked field bakes |
| mesh/fields.js      | fields.rs, shaders/fields.wgsl         | sparse 7-interval brick fields (RG8 pool + indirection), chunked bakes with coarse sign hints, instances, BVH, CPU instance SDF, `MeshBuilder`; `sdf_mesh_movers` |
| mesh/clipmap.js     | clipmap.rs, shaders/clip_composite.wgsl | 128³ toroidal RG16F levels, 8-voxel recentring, slab recomposite on scroll, mover regions (old ∪ new box) |
| movers.js           | movers.rs, shaders/mover_{common,link,casc,irr,lookup}.wgsl | object-space cascade-0 probes for `scene.movers`; viewer swaps the `mover_irr`/`mover_at` stubs in lookup.wgsl |
| viewer.js G-buffer  | raster.rs, shaders/raster.wgsl         | mesh primary visibility: vertex-pulling raster pass, base-colour texture array (512/256/128², mipmapped, aniso 8) |
| snapper.js          | snapper.rs                             | same algorithm |
| linker.js           | linker.rs                              | same; multithreaded; `ParentLink` = 8 idx + 8 w |
| solver.js           | solver.rs, lod.rs, shaders/{lookup,hit,cascade,irradiance,near_field}.wgsl | all levels in shared storage buffers (no atlases); one compute dispatch per cascade; L1-SH fallback; glossy `radiance_at`; camera-relative LOD + lodRate (CPU active sets in 8³ chunks, GPU work lists), near-field pass |
| viewer.js / main.js | viewer.rs, render.rs, main.rs, shaders/{view,overlay}.wgsl | full-window compute image shown through a UI `ImageNode` |
| perf.js             | perf.rs                                | per-pass `timestamp_writes` (real per-pass GPU times on Metal) |
| reference.js        | reference.rs, shaders/{reference,composite}.wgsl | progressive path tracer (same BSDF/NEE/MIS as proto) + reference/split/diff views and error stats |
| main.js benchmark   | viewer.rs (`Bench`), main.rs (`--bench all`) | camera path (scene `camera.bench` keyframes or ±50° sweep), per-pass avg/p50/p95/max, `bench/history.jsonl` |

Shaders are assembled as `common + fields + scene_lib + scene.wgsl + sdf + mover_common + lookup + <pass>`, the same idea as the GLSL prelude.

## Controls
Drag to orbit/look, scroll to zoom (orbit) or change speed (fly). C: orbit / fly camera (fly: WASD, Q/E or space
down/up, shift 4×; in fly mode D moves instead of toggling direct light; scenes with an eye or a > 15 m diagonal start
in fly mode, as proto). X: view (rc / path-traced reference / split, drag the divider / diff). Y: diff relative /
absolute. , and .: diff scale. Z: freeze animation time (lets the reference converge with moving objects). V: interpolation mode (plain/vis/fix/fix8). T: temporal (0/0.5/0.9). B: bounce.
L: moving lights. D: direct lights. F: freeze GI. R: reflection rays. N: near field (probes only / pixel trace
"cascade −1" / SDF AO). M: near-trace rays (1–16). K: primary rays exact (raster for mesh scenes) / sdf.
G: debug view (shaded, irradiance, lighting, direct, specular, probe normals, probe count, normals, near-field
occlusion). P or 1–5: probe overlay (mover probes in magenta). [ ]: exposure. O: LOD. J: LOD rate (1/1.5/2/3^i).
U: mover probes.
H: HUD. F12: screenshot. Esc: quit.

## Scripted runs
`--shot out.png --frames N` renders N frames, saves a screenshot, prints `PERF` lines with per-pass GPU ms, and exits.
Keyboard and mouse input are ignored and the window doesn't take focus. Overrides: `--interp`, `--temporal`, `--probes`,
`--debug 0-8`, `--bounce 0|1`, `--light 0|1`, `--near 0|1|2`, `--near-rays n`, `--near-res 1|2` (2, default: quarter-rate near trace), `--primary exact|sdf`, `--sdf baked|analytic|clipmap`
(`--clip-voxel m`, `--clip-levels n`, `--mesh-voxel m`, `--sdf-movers clip|direct`), `--lod 0|1`, `--lod-r m`, `--lod-rr k`,
`--lod-rate b`, `--lod-hit c0`, `--movers 0|1`, `--mover-contact x`, `--target x,y,z`, `--cam orbit|fly`, `--view rc|reference|split|diff`, `--diff rel|abs`,
`--diff-scale f`, `--split 0..1`, `--freeze-time ms`, `--ref-scale f` (0.5), `--ref-budget ms` (8), `--ref-samples n` (256),
`--ref-depth n` (1024: paths end by Russian roulette), `--vskip list` (proto vskip: sun,lights,neardl,nearirr,gloss,vis,refl,legacy,nearinloop,
fixednoise,count,neartr,nearhit,nearmiss,neardlall,traceeager), `--shadow legacy`, `--near-dl all` (proto nearDL=all:
direct light at every near-trace hit; default: one stochastic hit per pixel per frame), `--yaw/--pitch/--dist`, `--scale`, `--novsync`. `--bake-only` exits after the SDF bake (env `SDF_SLICES=y1,y2`,
`SDF_DEBUG=1`, `SDF_COLUMN=x,z`, `SDF_LEAK=x,y,z`, `MESH_MATS=1` print bake/material diagnostics).

When the window isn't composited (blank capture, e.g. display asleep) the output image is read back from the GPU
and saved without the HUD instead.

`--bench secs` (proto bench=1): warm-up (at least 1 s and 10 timed GPU frames, never logged; frames are tagged
when encoded), then the camera path over `secs` with deterministic time, prints `BENCH`
lines (per-pass GPU ms avg/p50/p95/max, CPU frame; the path repeats back and forth until 60 frames are measured,
and the GPU is waited on every frame so each one is timed) and appends a JSON record to `bench/history.jsonl`, then exits.
`--bench all [--bench-sec s]` runs every scene in turn (child processes, same other arguments) and prints a summary.

`--vskip count --shot out.stats` prints the per-pixel shadow cost counters (steps, dynamic evals, id lookups,
marches) instead of saving an image.

`./shot.sh <name> <args...>` does the same, writing `shots/<name>.{png,log}`.
A blank capture (window not composited yet) is retried for up to 300 frames.

## Web build (wasm32 + WebGPU)

```
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130   # must match Cargo.lock's wasm-bindgen
./web/build.sh              # cargo build --profile web --target wasm32-unknown-unknown, wasm-bindgen → web/pkg, serve
```

Then open <http://localhost:8080/web/?scene=cornell> in Chrome (or any browser with WebGPU).
`./web/build.sh --no-serve` only builds. The server is `python3 -m http.server` on `bevy-port/`. The page is `web/`, and scene
assets are fetched from `assets/`.

- **UI.** `web/index.html` and `web/app.js` give the proto control panel:
  - scene;
  - interpolation, temporal, bounce, light, direct, reflections, near field and rays, movers;
  - LOD range and rates, freeze cascades, exposure;
  - probe overlay, debug view, primary rays;
  - view (rc / reference / split / diff), freeze time, diff mode and scale, split;
  - camera (orbit or fly) and reset.

  The right-hand HUD shows the cascade table, fps and per-pass GPU timestamps. All native keys and mouse controls work in the canvas; `H` toggles the in-canvas HUD. The panel follows changes made by keys.
- **URL.** Every control is a URL parameter with the proto name, for example `?scene=sponza&debug=irr&probes=1&view=split&split=0.3&near=1&nearRays=8&expo=2&cam=fly`. Changes in the panel are written back to the URL, so a reload keeps them. A scene change reloads the page, as in proto. CLI flags also work as parameters, with the leading `--` dropped and camelCase allowed: `?scene=city&sdf=hybrid`.
- **Scripting.** `window.rc.set(key, value)`, `rc.state()` (JSON) and `rc.catalog()`.
- **Headless screenshots.** `node web/shot.mjs '<query>' out.png [seconds]` drives headless Chrome over DevTools, with no dependencies. It prints the page console. `EVAL='<js>'` runs JS halfway through. The `shots/web_*.png` files were made this way.
- **Assets.** Assets are fetched over HTTP before startup: the glTF, its buffers and its images, in parallel. Analytic scenes need nothing.
- **Size.** The wasm is about 56 MB, or 11 MB gzipped. The `web` profile strips it and uses thin LTO; Bevy runs without 3D/PBR, audio, picking or scene.

**Works on the web:** every scene. Sponza and bistro-interior run in real time in Chrome on an M5; bistro-exterior and city run, but slowly. Also all debug views, the probe overlay, the reference / split / diff views, movers, raster primary rays and GPU timestamps (Chrome exposes `timestamp-query`).

**Doesn't work, or differs:**
- **Limits.** WebGPU allows 10 storage buffers per shader stage, and Chrome's adapter offers no more. Group 0 was merged to fit, natively too:
  - probe position, normal and mesh materials are in one `g_pn`;
  - mover cells are in `g_index`;
  - the view history is a single buffer with two halves;
  - view depth is in `hdr.w`.
- **Threads.** Builds and bakes are single-threaded: rayon has no threads on wasm, so SDF bakes and probe placement are slower. City's probe build takes about 2.7 s, and large mesh bakes take seconds to minutes.
- **No static-light probe.** The startup `STATIC_LIGHTS` probe needs a blocking GPU readback, so it is skipped and soft shadows always do the id lookups. They are slower than native on scenes with no static direct lights.
- **Runtime shader checks.** The browser always applies them; native builds skip them. Expect the view pass to be about 1.5–2× native.
- **Native-only tooling.** No `--bench`, `--bench all`, `bench/history.jsonl`, `--shot` or `--bake-only`, since there is no filesystem.
- **Timestamps.** When the browser doesn't expose `timestamp-query`, the HUD says so and shows CPU frame time only.
- **Memory.** wasm32 memory is limited to 4 GB. Bistro-exterior, at 2.8M triangles, fits.

## Scenes
test-room, sponza, cornell, furnace, window-room, courtyard, city, tunnel, house, gallery, foliage, gi-showcase,
bistro-exterior, bistro-interior. Mesh scenes load the glTF from `assets/`, which is gitignored at 3.2 GB:
`assets/sponza/Sponza.gltf`, `assets/bistro/{interior/BistroInterior_Wine,exterior/BistroExterior}.gltf`, and
`assets/bistro-src/` (the original downloads). Nothing is downloaded at runtime.

### GI showcase scene (gi-showcase)
Three analytic rooms in which indirect light is the point (`src/scenes/gi_showcase.rs`). Each has a camera preset:
`--room cove|reflector|leak` (or an index), `?room=` on the web, the I key to cycle, or "Room" in the web panel.
There is no overview preset: the rooms are closed cavities in one solid block, so there is nothing to see from
outside.
- **cove**: a closed room. Three sphere lights sit on a shelf behind a lip at the top of the back wall, so
  they light only the ceiling. Everything else is lit by the ceiling's bounce. The light colour cycles
  white → red → white → blue (4 s each, 1.5 s blends), and the whole room's tint follows it.
- **reflector**: a closed white room. A slanted sunbeam comes through a small roof slot and lands entirely on a
  tilted orange card that turns about the vertical (a mover). The sky is dim, so the card's bounce lobe, sweeping
  round the walls, is nearly all the room's light.
- **leak**: two rooms share a wall. The sun comes through the west room's skylight onto its red floor and
  orange walls. The east room, where the camera is, has no direct light. It is fed only through a doorway and a
  slit, so it glows red. A sliding door closes and reopens the doorway (3 s holds, 2 s slides).

The rooms are 4 m apart, so they stay light-tight from each other. With thinner walls the coarse cascades leak
light between rooms: an interval that starts inside a wall is shaded at the nearest surface, which can belong to
the neighbouring room. The roof top is black for the same reason.

Animation controls (they drive all rooms):
- `light` (L, "Moving objects / lights"): off holds the rest pose (neutral light, card at 0°, door open).
- `freeze` / `--freeze-time ms` (Z, "Freeze time"): pauses, or picks a phase.
- `--gi-speed f` / `?giSpeed=f`: speed multiplier.
- `--gi-color default|cycle|white|red|blue` / `?giColor=`: light colour. The default is `cycle` for the cove
  lights and `white` for the sun.

Screenshots (300 frames): `shots/gi_cove_{white,red,blue}.png` (t = 1, 6, 14 s),
`shots/gi_reflector_{a,b,c}.png` (t = 1, 4, 7.3 s) and `shots/gi_leak_{open,closed}.png` (t = 1, 6.5 s).

`./qgate.sh gi-showcase <spp> --room <room> --ref-depth 32` (t = 1 s). These closed, high-albedo rooms need deep
reference paths; a shallow reference loses several bounces and reads too dark.

| room | relL1 | MRE | note |
|---|---|---|---|
| cove (256 spp, ref reached 127) | 0.351 | 0.62 | right level and tint (standalone: 0.326 / 0.42) |
| reflector (512 spp, ref reached 206) | 0.300 | 0.64 | better than the standalone 0.410 / 0.98, still brighter than the reference |
| leak (512 spp, ref reached 247) | 0.516 | 0.41 | dark room, MAE 0.01; worse than the standalone 0.266 / 0.20 |

The reference didn't reach the requested spp in the frame budget (the GPU was shared), so these numbers are noisy.

Cost: the combined scene has about as many probes as the three standalone rooms together (208k at level 0), and
the cascades update every room's probes each frame. So viewing one room costs about the sum of the three
standalone scenes, roughly 1.7–3.4× one room alone (GPU 95–140 ms at 1280×800 over 300 frames, measured while
the GPU was shared). LOD settings recover some of it: in the reflector view, 168 ms becomes 137 ms with
`--lod-rr 4` and 104 ms with `--lod-r 3 --lod-rr 4`. `ProbeConfig` only carries `lod_r`, so the scene can't set
`lod_rr` itself.

The SDF voxel must stay at 8.125 / 160 m. At 0.04 or 0.045 m, the leak room's bounce diverges to white within
about 150 frames. Changing only the voxel in the old standalone gi-leak reproduced this, so it is a renderer
issue.

## Differences from proto
By design:
- The mesh SDF bake runs on the CPU (rayon) instead of WebGL fragment passes; same grid (`makeGrid`), brick size
  seed band, 3D jump flooding of seed voxels and component sign vote; the seed pass bins triangles into 8³-voxel
  bricks (proto: 4³). Sponza gives the same 302 components; flipped voxels differ by ~0.6% (1 203 149 vs 1 195 485).
- Analytic scenes' baked distance comes from the Rust `sdf` functions (ports of the GLSL); material ids are baked by
  a compute pass from `scene_static`. Field stored as R16Float + R32Uint (proto: one RG16F texture).
- All cascade levels live in storage buffers (no atlases); radiance is filtered with manual bilinear lookups.
- Raster G-buffer is a separate render pass into Rgba32Float targets read by the view compute pass.
- Near-trace history reprojection uses the previous camera basis instead of a VP matrix (same test).
- Near trace: pixels on `scene_dynamic` objects without mover probes also skip it (proto only skips `moverAt` pixels).
- Clipmap composite is one compute dispatch per region (proto: fragment passes per z slice); clipmap levels live in
  one 3D texture of 129-layer slabs, x/y wrap via a Repeat sampler. Brick lists/tables are storage buffers.
- LOD active sets: computed on the CPU, uploaded as one work list per frame (proto: same idea with textures).
- Reference: accumulates in a storage buffer at `--ref-scale` (one dispatch per row band, up to 16 bands a frame)
  and sizes the work from the timestamped "reference" pass (proto: synchronous calibration readbacks). It resets
  on camera/resolution/scene-uniform changes and, for scenes that read `frame.time` or have movers, on time changes
  (freeze with Z / `--freeze-time`). Error stats are read back every 30 frames. Unlike proto it never traces the
  real-time `map()`: analytic scenes are sphere-traced through the exact `scene_static ∪ scene_dynamic`, and mesh
  scenes intersect the glTF and mesh-mover triangles through exact BVHs (`ref_bvh.rs`), with alpha masks and textured
  base colour at every hit. So baked/hybrid/clipmap field errors (sealed openings, leaks, bulges) show up as RC
  error instead of being shared. `./reftest.sh` checks the reference is bit-identical across `--sdf` modes and
  resolutions (seeds are per pass; `REF_DUMP=file` writes the converged accumulation).
- Shaders are compiled without naga's runtime checks (bounds checks, forced loop bounding): ~20% of the view pass
  on Metal. `WGSL_CHECKED=1` restores them.
- The view pipeline is specialized per (debug view, primary mode) like proto's programs, compiled on first use.
- View-pass optimizations beyond proto (same results): the near trace keeps only compacted hits, the misses' uv
  and a miss bitmask per thread (no 16-entry direction/weight arrays copied by value); soft_shadow's id lookup reads
  only the static id; and `STATIC_LIGHTS`: at startup a one-invocation pass runs the scene's `is_direct_light`
  over all static ids, and when none is a light, soft_shadow never looks up ids (sponza view 57 -> 27 ms).
- **Large-scene frame time (60 fps work, native).** Each step was A/B-timed in-process and checked with `qgate.sh`:
  - **Quarter-rate near trace** (`--near-res 2`, the default). The view pass stores each pixel's surface. A half-res pass (`near_main`) traces one pixel per 2×2 quad, rotating through the quad over 4 frames. The next frame's view pass takes the quads around each reprojected pixel, weighted bilinearly and by position/normal match, and falls back to the probes. The per-pixel history accumulates as before.
  - **`direct_spec`** multiplies by the pixel's soft-shadow factors recorded by `direct_light`, instead of tracing a second, hard shadow ray to each light and the sun.
  - **Raster G-buffer.** Triangles are sorted (opaque, then alpha-masked; Morton order within each) into 512-triangle clusters. The clusters are frustum-culled on the CPU every frame (`RASTER_NOCULL=1` turns this off). The opaque range uses a fragment entry without `discard`, which keeps hidden-surface removal on. The draw is indexed, with the material stored per vertex.
  - **Quality gate.** `./qgate.sh <scene> [spp] [args]` prints the RC error against the converged reference, with time frozen and a fixed spp; the reference is deterministic, so results compare across variants. Sponza relL1 is 0.736 before and 0.738 after (MRE 0.474 → 0.399).
  - **Metal fast math** folds `x != x` to false, so NaN tests must check the exponent bits. The reference had NaN pixels for this reason.
  - **WGSL `select()` evaluates both sides.** Never put an expensive fallback in it.
  
  `--bench all --bench-sec 3`, GPU avg / p95 in ms (Apple M5, 1280×800):

  | scene | before | after |
  |---|---|---|
  | sponza | 23.5 | 12.8 / 15.8 |
  | bistro-interior | 18.6 | 14.6 / 16.1 |
  | bistro-exterior | 28.9 | 17.1 / 20.7 |

  Sponza and bistro-interior hold 60 fps. Bistro-exterior's frame time is about 16.8 ms. `bench/history.jsonl` has every scene.
- Profiling: bench mode waits on the GPU every frame, so absolute numbers drift with the GPU's clock state between runs; compare with `./ab.sh` (interleaved runs) or in-process `VIEW_AB`. `VIEW_AB='from=>to'` (and/or `VIEW_WG_B=XxY`, `VIEW_WG=XxY`) compiles a B view pipeline from a text
  substitution and alternates it frame by frame ("view B" in the timings: same clocks and GPU contention).
  `./ab.sh` interleaves whole runs; `python3 bench_table.py <bench log>` makes a per-pass table.
- Env `LOD_DEBUG` prints per-level active/updated counts; `MV_DEBUG` prints mesh-mover field samples.
- Average texture colours come from the `image` crate's 32×32 thumbnail, so material albedo/roughness differ from
  proto by ~1–2%. `metallicFactor` defaults to 0 when absent, as in proto/mesh/gltf.js (glTF spec says 1).

Known differences (not fully explained):
- Sponza, +z gallery wall (default camera): sun rays reach it through ~2 mm gaps between the vault and arches (both
  fields agree: proto's own CPU march gives min d = 0.0019 against the 0.001 hit threshold). Proto's GPU returns 0
  there, the port a few percent, so the wall shows faint sun patches with half-float banding.

Not ported: d346840's large-scene prototypes (clipmap `clipLod`/`clipCull`/`clipR` per-part field resolution and
culling, the glTF texture-average cache, `stopAfter`/load-stage timings, `bakeLog`); web-only pieces (settings
panel/URL state, localStorage benchmark history (here: bench/history.jsonl), WebGL timer-mode fallbacks).
