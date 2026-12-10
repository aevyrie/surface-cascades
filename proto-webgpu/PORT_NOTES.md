# WebGPU port — notes

Port of `../proto/` (WebGL2) to WebGPU/WGSL. Serve with the no-store dev server (Chrome otherwise keeps stale ES
modules): `python3 proto-webgpu/serve.py 8766 proto-webgpu`, open `http://localhost:8766/?scene=<key>` (same URL
parameters as proto/). Scene check: `scene-test.html[?scene=a,b]`. Path tracer check: `reference-test.html`.

## Baseline (what was ported from)

**Synced to proto commit `a730f5a`** ("proto: sdfBounds so baked fields don't seal windows ..."). `.ported-from/` is a
verbatim copy of `git archive a730f5a proto` (assets excluded); scene-test.html compares the WGSL scenes against its GLSL.
To sync: `git log --oneline a730f5a..HEAD -- proto/`, then `git diff a730f5a..HEAD -- proto/`, port each hunk,
refresh `.ported-from/` from the new commit, update this section.

| proto file (at a730f5a) | port |
|---|---|
| INTERFACES.md | contracts followed; WebGPU deltas below |
| gl.js, linker.js, snapper.js | copied verbatim (gl.js only for the WebGL mesh bake and scene-test's GLSL side) |
| mesh/bake.js, mesh/gltf.js, mesh/scene.js | copied verbatim (bake runs in one shared offscreen WebGL2 context) |
| mesh/fields.js | copied + WebGPU additions: `pack()` (pool bytes + vec4 data), `FIELD_DECL_WGSL` / `FIELD_WGSL` |
| mesh/clipmap.js | rewritten: compute-pass composite into a storage texture, same window/scroll/recomposite logic |
| main.js, index.html, perf.js | rewritten (same names); all URL params incl. lod/lodR/lodRR/lodRate/lodHit/near*/movers/moverContact |
| solver.js | rewritten: compute passes; LOD (active lists, per-level rates, round-robin, near field), near-trace helpers |
| movers.js | rewritten: 3 compute passes (link, cascade, irradiance) in one timestamped pass 'movers'; viewer @group(2) |
| viewer.js | rewritten: near trace (cascade -1) with reprojected history, textured raster G-buffer, reference/split/diff + error stats, mover overlay |
| reference.js, reference-test.* | rewritten (compute path tracer; see header of reference.js for deltas) |
| sdf.js | rewritten: baked / hybrid / analytic / clipmap modes, mesh movers (`sdfMeshMovers`, `sdfInMap`), out-of-volume-solid fix, `scene.sdfBounds` |
| scenes/*.js (14) | WGSL ports, all OK vs d6fc5f7 GLSL in scene-test (max diff 0; JS sdf ≤ 1e-5) |
| solver-test.* , mesh/sdf-test.html, .mvtest.js | not ported (use window.rc, solver.readIrr, viewer.errorStats) |

Symlinks: `assets -> ../proto/assets` (glTF data), `orig -> ../proto` (live originals; scene-test `&orig=live`).

### Not ported (as of a730f5a)
- solver-test / sdf-test pages.

## WebGPU deltas vs proto/INTERFACES.md

- Bindings replace texture units: shared `@group(0)` "world" bind group (gpu.js): 0 Frame uniform (lights + scene
  params), 1–4 sdf.js, 5–9 solver.js, 10–11 sdf.js (field brick pool rg8unorm 3D; `SdfX` uniform: field-data
  offsets, clip levels, mesh-mover block). Field data (proto's RGBA32F data texture) is appended to the material
  table storage buffer (binding 3). Pass-specific resources in `@group(1)`.
- `sdf.update(state)` → `sdf.update(enc, state, perf)`: records the clipmap composites into the frame encoder as one
  compute pass 'sdf update' (timestamped; only present on frames that scroll or move a mesh mover — the HUD keeps the
  last value). Clipmap texture: rg16float with 'texture-formats-tier1' (requested when available), else rgba16float.
- Scenes: `glsl` + `bind(gl, prog, state)` → `wgsl` + `uniforms(state) -> { sc: number[], lights }`; scene parameters
  live in `F.sc[0..31]` (vec4f). `material()` returns a `Mat` struct instead of out-params. See scenes/common.js.
- sdf.js: `bind(gl, prog)` → `entries` (bind group entries 1–4). Analytic bake = compute pass into a storage buffer,
  read back once; runtime volume is rg16float (4 B/voxel, linear filtering), as in WebGL. Mesh bake still runs the
  WebGL2 bake (mesh/bake.js) in an offscreen context and uploads the result.
- solver.js: storage buffers only (cell index, probes, irradiance, links, radiance). Radiance is one buffer for all
  levels (`vec2u` = rgba16f packed), ping-ponged for temporal; no "radiance atlas" copy pass any more (lookups read it
  directly, bilinear in direction done manually). `update(encoder, state)` records compute passes. The irradiance
  pass does one invocation per probe (all 5 outputs) instead of one per output.
- perf: `state.perf.begin/end(label)` → `state.perf.pass(label)` returning `timestampWrites` for the pass descriptor.
- viewer: primary visibility always exact (analytic raymarch / mesh raster G-buffer); `state.primary='sdf'` for the
  debug view of what GI sees. Base-colour textures: one rgba8unorm-srgb 2D array, mips made by createImageBitmap
  resizing (no generateMipmap in WebGPU), sampled with textureSampleGrad (uniformity rules). Near-trace history is a
  second colour target of the view pass (rgba32float ping-pong). Reference views read `ref.hdr` (storage buffer)
  directly in the composite; error stats = compute pass over 8×8 blocks, mapped asynchronously (no readPixels stall):
  call `viewer.afterSubmit()` after `queue.submit`.
- solver LOD: no instanced tile draws or copy passes. Each level's cascade pass is one dispatch over an active list
  (`(k<<1)|fresh` in a storage buffer) writing in place into the current radiance buffer (LOD mode has no ping-pong,
  as in proto); irradiance and near-field passes take lists too. Uniform `SolverU` grew `lodCam`, `lodP`.
- movers: viewer-side data in `@group(2)` of the view pipeline (`solver.movers.viewLayout/viewGroup`), so the shared
  world group is unchanged; `solver.lookupWgsl` already contains the movers' `moverIrr`/`moverAt` (or the stub).

## Sync state

- proto/ is under git (repo at the workspace root). Sync history: `.ported-from` pre-dc46eac snapshot →
  `513b354` → `a172633` → `a391f56` → `d6fc5f7` → **`a730f5a`** (2026-12-10, current).
- Ported in this sync: cascade −1 per-pixel near trace (near=0|1|2, nearRays/Dist/Hist/Lv, debug view nearocc),
  camera-relative LOD (lod, lodR, lodRR, lodHit) + per-level rates (lodRate) + LOD near field, object-space mover
  probes (movers.js, moverContact, gradient test in moverAt(p, n), overlay), textured G-buffer (glTF base colour +
  alpha mask + loaded normals), out-of-volume-solid SDF fix, reference.js (path tracer) with reference/split/diff
  views and error stats, scene drift (sponza, courtyard, bistro-exterior, window-room, house, test-room, cornell).

## Checkpoint 1 (2026-12-10)

Working: all 14 scenes load; test-room and sponza verified visually; per-pass timestamp-query timing (not quantized
on this machine). Timings were taken with the GPU shared (lock has 3 slots), so they are inflated:
- test-room 877×990: cascades 4..0 = 7.3 / 11.8 / 10.9 / 10.4 / 8.9 ms, irradiance 1.5, view 38.1, composite 2.7;
  span 106 ms. In an earlier, less-contended run: cascades ≈ 3.0 / 3.1 / 3.7 / 4.1 / 3.9 ms, irradiance 0.8.
- sponza 877×990 (144k c0 probes, 7.0M rays): cascades 48 / 77 / 99 / 104 / 101 ms, irradiance 5.2, view 41.4,
  composite 3.9; span 495 ms.
Timing notes: on Apple GPUs a render pass's begin timestamp is taken when its vertex stage starts (often at frame start),
so perf.js charges each pass from max(begin, end of the previous pass). The mesh G-buffer raster overlaps the compute
passes and keeps its raw duration. The dev server for this folder is a no-store variant of http.server (Chrome cached
modules otherwise).

## Sync to d6fc5f7 — checks (2026-12-10, GPU shared with other agents: timings inflated/noisy)

- scene-test: 14/14 OK vs d6fc5f7 GLSL (max diff 0), JS sdf max 1.05e-5 (city).
- No WebGPU validation errors in cornell, sponza, house runs.
- cornell (877×990, LOD on, near=1, movers on): cascades 4→0 0.12/0.16/0.56/0.71/0.68 ms, irradiance 0.06,
  near field 0.20 + 0.09, movers 0.56, view 5.2, composite 2.3; GPU span 10 ms. LOD stats c1..c4 updated 1/2, 1/4..
  (lodRate 2). vs 256-spp reference (diff view): rel L1 39.3 % (near=1), 48.4 % (near=0), 40.6 % (LOD off) —
  cornell's reference is noisy at 256 spp (small emitter, no NEE), so treat as relative only.
- house (door mover, 1252 mover probes): movers 0.16 ms; split view rel L1 6.9–7.0 % vs ~80–95 spp reference (door
  probes change it by < 0.1 %, as expected for a small object).
- sponza (s0=1, 4 levels, LOD): view pass 12.4 ms near=0, 16.2 ms near=1 with 1 ray, ~58 ms with 4 rays, 22 ms
  near=2 (contended). Base-colour textures load (70 images); curtains/floor textured.

## Sync to a730f5a (0486ff7 + a730f5a)

- Ported: `scene.sdfBounds` (bake region larger than scene.bounds) in sdf.js; house and window-room now bake over the
  whole shell (window-room grid 188×110×162). mesh/bake.js (signHint/surfMin, backward compatible), mesh/fields.js
  copied verbatim. Clipmap mode + mesh movers followed in the next section.
- Check: window-room renders, no WebGPU errors; split view vs 139-spp reference: rel L1 20.6 %.
- GPU lock no longer used (coordinator instruction, 2026-12-10).

## 0486ff7 remainder: clipmap mode + mesh movers (2026-12-10)

- `?sdf=clipmap` (mesh scenes; sdfClip in sponza / bistro-interior / bistro-exterior / mesh-test; ?clipVoxel
  ?meshVoxel ?clipLevels ?sdfMovers=clip|direct) and mesh movers (sponza's two tables, TABLE via MeshBuilder,
  ids 1004/1005, mover probes 64) ported. scene-test: 14/14 OK (WGSL stub gained `sdfMeshMovers`).
- sponza clipmap: 5 levels (5 cm … 80 cm), 72.6k bricks, rg16float clip 40 MB + fields 73 MB, setup 28 s (27 s is the
  WebGL bake of 26 chunks). GPU clipmap vs CPU field sdf() at 4096 random points around the eye (after a scroll):
  near surfaces |Δ|/h level 0 median 0.02, p95 0.27, max 1.1; coarser levels p95 ≤ 1.5 h; no lower-bound violations
  in empty space. Mesh movers (direct field) vs CPU `m.sdf`: max 0.03 h, ids all match. Baked mode tables render
  (raster primary + direct field in sceneDynamic). cornell (analytic, layout change) and mesh-test clipmap: no errors.
- Timings not meaningful in this run (GPU shared: sponza G-buffer raster 85 ms vs ~1 ms normally).

