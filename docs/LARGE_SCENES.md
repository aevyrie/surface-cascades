# Large scenes (Bistro exterior, city): where the cost goes and what to do about it

Date: 2026-12-10. Machine: Apple M5, 16 GB, Chrome (ANGLE/Metal). The GPU was shared with two other agents' render
tests during all of this, so absolute GPU times are inflated (often 2–5×) and should be read as shares. CPU-side
counts (bricks, voxels, sdf() calls, probe counts) are exact and contention-free.

How it was measured:
- Browser: `window.rc.build` (new, main.js) gives per-stage load times and sdf() call counts; `stopAfter=mesh|sdf`
  stops early so big scenes fit a 60 s test. Per-pass frame costs were taken by calling `solver.update` /
  `viewer.render` with a custom `state.perf` that syncs on a 1×1 offscreen FBO. (Note for perf.js 'sync' mode: a
  `readPixels` on the default framebuffer waited ~280 ms for the compositor while the pane was hidden; syncing on a
  private 1×1 FBO costs 0.5 ms. The 'sync' timings in the HUD are dominated by that wait in a hidden pane.)
- Node (no GPU): `loadGltf(..., {textures:false})` + the field-sizing rules of sdf.js/fields.js, with a band-brick
  estimator (triangles sampled at 0.7 h, a brick is kept if its sample box is within 3 h of a surface point). It
  reproduces the real counts: 544,934 bricks for the whole of Bistro at the default settings (reported: 545k), and
  898 / 3,682 bricks for `paris_building_02` at h = 0.4 / 0.2 m (browser bake: 898 / 3,682). So the brick numbers
  below for configurations not run in the browser can be trusted.

## 1. Measured breakdown

### Bistro exterior, baked mode (`sdf=baked`, default)
2.83 M tris, 1,296 glTF parts, 133 materials, 132 base-colour textures (405 images in all, 389 MB of PNG/JPG).

| stage | time | notes |
|---|---|---|
| glTF load | 4.8–6.3 s (0.5 s with the new average cache) | geometry parse is ~0.1 s in Node; 6.1 s of it was decoding ~400 2K images just to average them |
| SDF bake | 10.8 s | bin tris 2.3, upload 2.8, seed 0.26, JFA 1.7, dist 0.2, readback 1.3, sign 0.43, re-upload 1.7; 366×111×388 at **48 cm**, peak transient GPU 336 MB |
| snapper | 0.16 s | 7.9 M sdf() calls (~20 ns each) |
| linker | 1.19 s | 43.4 M sdf() calls, ~310 per probe (8 visibility marches) |
| solver create | 1.5 s | |
| viewer create | 1.4 s | then base-colour textures decode asynchronously |
| **total** | **19.8 s** (≈15 s with the cache) | JS heap 415 MB |

Probes: 139,925 / 29,649 / 6,097 / 1,292 / 236 (s0 = 1 m, 5 levels, top ray end 120 m).

GPU memory (estimated from sizes): SDF volume 60 MB (+60 MB CPU copy); radiance atlases ≈ 61 MB per copy ×3
(`rad`, `radPrev`, `radAll`) ≈ 185 MB + near atlas; raster mesh data ≈ 126 MB of attributes (more with RGBA padding);
base-colour array 132×256² ≈ 46 MB; G-buffer + near-trace history at 1024×768 ≈ 40 MB. ≈ 0.5 GB total.

Per frame, 1024×768, LOD on (R 6 m, lodRate 2), contended GPU, medians of 5:

| pass | ms | | pass | ms |
|---|---|---|---|---|
| cascade 4 | 6.6 | | near field (solver) | 2.9 |
| cascade 3 | 4.3 | | irradiance | 0.7 |
| cascade 2 | 3.0 | | gbuffer (2.8 M tris) | 5.3 |
| cascade 1 | 2.0 | | **view** | **47.9** |
| cascade 0 | 1.4 | | composite | 0.9 |

Solver ≈ 21 ms, of which **cascades 3+4 are half**. LOD off: cascades ≈ 200 ms (LOD is already a 10× win). Active
probes with LOD: c0 854/139,925 (0.6 %), c1 1,268/29,649, c2 1,245/6,097, c3 730/1,292, **c4 236/236 (all)**.

### Bistro exterior, clipmap mode (`sdf=clipmap`, 10 cm finest level)
Could not be run end to end inside 60 s (reported earlier: 218 s bake, 623 MB, 185 ms stalls). Decomposed instead:
- 1,296 parts → **1,296 fields: Bistro has no instancing at all** (every node has its own mesh, already in world
  space), so field sharing buys nothing here.
- **2,496 dense bakes, 2,244 M dense voxels** baked to keep 545k bricks: only **12.4 %** of the baked voxels end up
  in a brick. The JFA + float readback over the dense box is the bake's dominant cost (dense voxels ∝ 1/h³, bricks
  ∝ 1/h²). One building (`paris_building_02`, 44.8k tris, 45 m) on the contended GPU: h = 0.4 m 1.7 s / 898
  bricks; 0.2 m 4.5 s / 3,682; **0.1 m 35.5 s / 14,893** (11 chunk bakes, 53.5 M voxels).
- Where the bricks are, by field extent E:

  | E | fields | bricks | share | bricks/m² |
  |---|---|---|---|---|
  | < 0.5 m | 111 | 1.9k | 0.3 % | 64–90 (h = 2.5 cm) |
  | 0.5–2 m | 386 | 13.1k | 2.4 % | 11–37 |
  | 2–8 m | 521 | 29.1k | 5.3 % | 1–5 |
  | 8–16 m | 107 | 34.8k | 6.4 % | 5.5 |
  | > 16 m | 171 | 466k | **85.5 %** | 4.2 |

  Small props are 38 % of the fields but < 3 % of the bricks; the buildings and street (big flat facades: one
  building with 246 tris has 13.8k bricks) are the bricks. Brick count follows surface area, not triangle count.
- Memory: GPU pool 1 KB/brick (RG8, 8³) ≈ 532 MB + CPU Int16 copy ≈ 532 MB + corner lattices; clip textures 42 MB.
- CPU `sdf()` for snapper/linker: 205 ns per field sample (measured), ~5 candidates per cell → ~1 µs vs 20–27 ns
  baked. With the same 51 M calls, **probe build ≈ 15–60 s** in clipmap mode (vs 1.35 s baked).
- Scroll stalls: the CPU brick-list rebuild is cheap (Node: 1–14 ms per level, 23–31k list entries); per-brick lists
  reach **479 instances at level 4** (217 at level 3). The 185 ms is the GPU composite of the new slabs at coarse
  levels (every voxel evaluates every listed field), plus all levels scrolling in the same frame.

### City (analytic, baked 160 → 44 cm)
sdf 0.65 s, snapper 0.15 s (7.9 M calls), linker 1.13 s (41 M calls), solver 0.07 s, viewer 0.22 s: **2.2 s total**
(Node: 0.11 + 0.73 s). The "city 16 s probe build" in INTERFACES.md is stale. Probes 162k/30k/6.5k/1.3k/204. Per
frame (1420×990, heavily contended): view ≈ 55 %, cascades ≈ 30 % (c1/c2 largest), solver near field ≈ 8 %.

### What this says
1. Baked mode is usable for Bistro (15–20 s load, ~20 ms solver) but at 48 cm the field is too coarse for the near
   field and contact; that is the reason to want clipmap mode.
2. Clipmap mode's cost is dominated by **resolution that is never needed at the same time**: 545k bricks at 10 cm
   for the whole 175×185 m site, while the camera only ever sees a 12.8 m window at 10 cm. Everything downstream
   (218 s bake, 1 GB pool+copy, slow CPU sdf, long composite lists) follows from that.
3. Probe build is only a problem in clipmap mode, and only because the CPU sdf is 40× slower there.
4. Per frame (outside the view pass, which another agent owns), the top two cascades are half the solver.

## 2. Options, ranked by payoff / effort

Numbers are for Bistro exterior unless stated. "Prototyped" = behind a URL toggle now.

### 1. Distance-matched field resolution (per-mesh mips), baked lazily by distance — the big one
Each clip level L (voxel h0·2^L, 128³ window) only needs fields at voxel ≈ h0·2^L. Bake/stream per field (or per
brick) only the mip that the clip level covering it needs.
- **Brick-granular residency** (Node, all five clip levels each composited from the matching mip, only bricks inside
  that level's window): **21–43k bricks resident** at three camera positions, vs 545k (**13–25× fewer**). Memory
  ~20–45 MB GPU instead of 532 MB. Mip chain sizes for the whole scene: 545k / 153k / 46k / 14k bricks at
  10/20/40/80 cm, so keeping the coarse mips of everything resident costs < 75 MB and gives an instant far field.
- **Per-field granularity, static from the initial camera** (prototyped: `clipLod=1`): **85k bricks** (6.4× fewer)
  and **276 M dense voxels** (8× fewer, so ~8× less bake work if voxel-bound: ~27 s from 218 s). Coarser than
  per-brick because the street and big buildings span every level and still bake at 10 cm. Static: if the camera
  later walks up to a far mesh it keeps its coarse field until a re-bake (see "streamed" below).
- Streamed version (not built): per-field mip chain; keep mips ≥ 40 cm of everything resident (cheap, ~60k bricks
  incl. the 20 cm mip, or ~14k at 80 cm only); bake/stream finer mips for fields/chunks that enter level 0/1 windows,
  one chunk per frame (time-sliced, budget ~2–4 ms), evict by LRU. The existing chunking (≤ 24 bricks/axis) is the
  natural streaming unit for the big parts. Needs: brick-pool allocator with free list (fields.js currently
  appends and re-uploads everything), per-field mip table in the data texture, composite picks the mip by level.
- Lumen does exactly this: mesh SDFs are built offline per mesh (resolution scaled by mesh size), stored as sparse
  7³+border bricks with 3 mips; the coarsest mip is always resident and the finer mips stream in by distance. Its
  global SDF clipmaps are then composited from the mip that matches each clipmap's voxel size. SDFGI gets the same
  effect differently: it voxelizes the scene directly into each cascade at that cascade's resolution, so far
  geometry never exists at fine resolution.
- Effort: medium (static per-field: done; streamed per chunk: 1–2 days). Payoff: largest of everything here; it
  also shrinks bake time, memory, CPU sdf candidate sets and composite list lengths.

### 2. Narrow-band baking instead of dense JFA
Bake only the band bricks: the seed pass already knows which 4³ voxel bricks have triangles within reach; compute
exact distances only for bricks within 3 h (brute force over that brick's triangle list) and take sign from the
coarse whole-part bake (`signHint`, already used for chunks) plus the local side. Only 12.4 % of baked voxels are
kept today, and the dense float readback (2.2 G voxels × 8 B) disappears.
- Payoff: ~5–8× less bake work, multiplicative with option 1 (together: ~40–60× less than today).
- Effort: medium (bake.js: a sparse variant of the seed/dist passes writing straight into brick-packed output;
  sign handling is the risky part). Lumen's offline generator does the equivalent (per-brick ray/triangle queries
  with an embree BVH, no dense volume).

### 3. Cache what is baked (IndexedDB), and the glTF texture averages (prototyped)
- **Prototyped: `loadGltf` caches per-texture averages in localStorage. Bistro mesh load 6.3 s → 0.5 s (12×), Sponza
  3.4 s → 0.14 s.** On by default; `avgCache=0` disables. Key = glTF path + image + byte size.
- Field cache: store each field's bricks (Uint8 pool + indirection + corners) in IndexedDB keyed by (glTF URL, part,
  h, bake version). With option 1 a cold start bakes only what is near the camera; a warm start bakes nothing.
  Today's 545k bricks would be ~1 GB in IndexedDB (too much for this machine); with mips/brick residency it is
  ~100–200 MB for the whole mip chain. An offline bake (Node script writing the same files) is the Lumen/UE model
  (DDC); it needs a CPU or headless-GPU bake path.
- Effort: low–medium. Payoff: reloads go from minutes to seconds; no help on first load.

### 4. Lazy probe placement and linking around the camera; GPU linking
- With LOD on, only 0.6 % of cascade-0 probes and 4–20 % of c1/c2 are active. The solver already buckets probes
  into 8³-cell chunks per level; snapping + linking per chunk on first activation (plus the parents' chunks)
  would make probe build ∝ active set: ~1–2 % of today's sdf() calls up front, the rest amortised as the camera
  moves (one chunk ~ 512 cells, a few ms even with the clipmap CPU sdf).
- GPU linker: visibility for (child, parent) pairs is one short ray each (1.1 M rays for Bistro); a fragment pass
  using `trace()` does it in a few ms. In clipmap mode the GPU field is camera-local, which fits lazy linking
  (link only what is inside the clip windows, the same region LOD needs).
- Payoff: clipmap-mode probe build 15–60 s → < 1 s; baked mode 1.35 s → ~0.1 s. Memory for probe arrays and
  radiance atlases could also become ∝ active set (today the atlases hold all 178k probes, ~185 MB).
- Effort: medium (snapper/linker are easy; the solver's fixed-size atlases and index textures need an allocator).
  SDFGI/DDGI-style volumes avoid this by being camera-relative grids from the start.

### 5. Cap the top cascade's range, with a far-field fallback
c3 + c4 are ~50 % of solver time; c4 (236 probes × 4,096 rays, interval 28.8–120 m) is always fully active and its
rays are the longest. Cap `maxRay` at ~50–60 m (≈ 2× c3's end) and beyond it return `sky(d)` × a far visibility
term from the coarse field (e.g. a horizon/height map or the coarsest clip level, one cheap lookup), or drop c4 and
let c3's misses read that far field. Expected: solver −25–40 %. Lumen traces the global SDF to ~200 m then falls back
to the skylight (or HLOD "far field" traces); SDFGI's last cascade misses go straight to the sky. Effort: low
(solver-owned: request in INTERFACES).

### 6. Amortise clipmap scrolling (removes the 185 ms stalls)
- Never scroll more than one level per frame; slice a level's slab over several frames (lookups already fall back
  to the coarser level, so a level that lags by ≤ 8 voxels is harmless if its window origin is only advanced once
  the slab is done).
- Sort each brick's instance list by box distance and stop when the box distance exceeds the cap (most of the 479
  entries at level 4 are far beyond 4 voxels); or composite level L ≥ 2 from level L−1 + coarse mips only.
- With option 1 each instance at a coarse level is a coarse mip (fewer texture fetches per voxel).
- Effort: low–medium (clipmap.js). Godot SDFGI updates one cascade per frame; Lumen caches clipmap pages and
  updates a bounded number per frame.

### 7. Cull or cap small meshes (prototyped: `clipCull=k`)
- Measured: meshes < 2 m are 2.7 % of the bricks, < 4 m 5.2 %. Culling meshes smaller than 4 voxels of their clip
  level drops 60–75 % of the fields (Node: 1,296 → 345–800 depending on camera) but only ~1–3 % of the bricks.
- Also worth capping the *upper* end of per-mesh resolution: small props get h down to h0/4 (2.5 cm) and 64–90
  bricks/m² vs 4/m² for buildings; capping at h0/2 roughly halves their (small) share.
- Payoff: fewer bakes (1,626 → 776 with `clipLod=1&clipCull=4`), shorter composite lists, fewer CPU sdf candidates;
  little memory. Lumen does the same in its global SDF (objects below a size threshold relative to the clipmap voxel
  are not merged into it; they are still traced as mesh SDFs near the camera). Effort: done.

### 8. Quantization
- GPU pool: 8-bit distance over ±8 h (0.063 h steps) + 8-bit local material per sample = 2 B/sample. Moving the
  material to a per-brick id (or a 4×4×4 sub-block) halves the pool; 6-bit distance over ±4 h is still finer than
  the 1/8-voxel trace step floor but saves little over 8-bit.
- The CPU Int16 copy is as large as the GPU pool (1 KB/brick). Dropping it (probe build on the GPU, option 4) or
  storing the same 8-bit encoding halves total memory.
- 8³ samples per 7³ intervals is a 1.49× storage overhead for filtering seams; fine to keep.
- Payoff ≤ 2× each, cheap. Hardware block compression (BC4 for 3D textures etc.) is a later implementation detail
  once the representation is settled.

### 9. Sparse hierarchy (NanoVDB-like) instead of flat bricks
Fields are already two-level sparse (dense indirection + 8³ leaves). The indirection is small next to the leaves
(it is the 12 % brick fill of the dense box, ~8 B per brick slot), so a deeper tree mainly saves the far bricks'
constants and corner lattices. The waste here is leaf count at the wrong resolution, which mips fix. Low payoff for
the complexity; revisit only for very large single parts (the 161 m street field).

### 10. Brick deduplication
Measured on four Bistro fields at 20 cm (exact match of the 8-bit GPU encoding): street 17.5 % duplicates,
buildings 2.3 % and 8 %, a tree 0 %. Plane-fitted bricks (error < 0.07 h): 1–13 % (single-sided facades give
V-shaped |d| bricks, not planar ones). Low payoff; skip.

### 11. Mesh LOD / impostors for the raster pass
G-buffer for 2.8 M tris costs ~5 ms of a ~75 ms frame here. Worth it later (meshoptimizer-style simplification per
part, chosen by distance), not now; viewer-owned.

### 12. Texture downscaling
The viewer already resizes base colour to 256² (46 MB). The remaining cost is decoding 389 MB of 2K PNG/JPG twice
(loader averages: fixed by the cache, option 3; viewer upload: async, still ~400 full decodes). Offline 256² copies
(or a KTX2 atlas) would remove that. Low effort, modest payoff (load time, CPU memory spikes).

### 13. Workers
WebGL bakes are GPU work on the main context; the CPU stages (triangle binning 2.3 s, brick compression, sign flood
fill, upload packing) can move to workers. Better: make baking incremental (option 1's per-chunk time slicing) so
nothing large ever runs in one frame.

### Suggested order
1 (streamed, per chunk) + 3 (field cache) + 2 (narrow band) for the SDF; 4 (lazy + GPU linking) for probes; 5 for
per-frame solver cost; 6 when walking around in clipmap mode. 7, 8 are cheap side wins; 9–10 not worth it.

## 3. Prototypes (URL toggles)

| toggle | effect | measured |
|---|---|---|
| (default on) glTF texture-average cache, `avgCache=0` off | skips decoding images on reload | Bistro mesh load 6.3 s → 0.5 s; Sponza 3.4 s → 0.14 s |
| `sdf=clipmap&clipLod=1` | per-part voxel ≥ voxel of the clip level that reaches it from the initial camera | Bistro: 545k → 85k bricks, 2,244 M → 276 M dense voxels, 2,496 → 1,626 bakes (Node counts; the estimator matches browser bakes exactly). One building: 35.5 s at 10 cm vs 4.5 s at 20 cm vs 1.7 s at 40 cm. End-to-end time not measured: even this exceeds 60 s on the shared GPU (the street and nearby buildings still bake at 10 cm). |
| `clipCull=4` | drop parts < 4 voxels of their level | 1,296 → 446 fields, bakes 1,626 → 776, bricks −0.4 % |
| `clipR=<m>` | measurement aid: only parts near the camera | |
| `bakeLog=1` | bake progress in the console | |
| `stopAfter=mesh\|sdf`, `window.rc.build` | stage timings | |

Limitations of `clipLod`: static (from `scene.camera.eye`/`target` at load), whole-field granularity, no re-bake when
the camera approaches a coarse field. It is the measurement of option 1's lower bound, not the final design.
