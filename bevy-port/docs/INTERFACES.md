# Surface-attached radiance cascades — module interfaces

Run: `python3 -m http.server 8765 --directory proto`, open `http://localhost:8765/?scene=<key>`.
Plain ES modules, WebGL2 + `EXT_color_buffer_float`, no build step, no external dependencies.

Pipeline (main.js): `scene → createSdf → placeProbes → linkParents → createSolver → createViewer`, then per frame
`solver.update(state); viewer.render(state)`.

Each module is owned by one person/agent. Don't edit another module's file; if you need an interface change,
write it under "Requested changes" at the bottom of this file and work around it meanwhile.

## Coordinates and units
World space, metres, y up. GLSL shaders are assembled as
`HEADER + scene.glsl + sdf.glsl + solver.lookupGlsl + <pass body>`, so later pieces may call earlier ones.

## Frame state (built in main.js, read by everyone)
```
state = {
  time,          // ms (requestAnimationFrame time)
  lightOn,       // bool: scene's moving lights/objects enabled
  bounce,        // bool: multi-bounce feedback
  interp,        // 'plain' | 'vis' | 'fix' | other solver-defined modes (see solver)
  temporal,      // 0..1 blend factor toward the previous frame (0 = off)
  expo,          // exposure
  probes,        // -1 = no overlay, else cascade level to draw
  debug,         // string, viewer-defined debug view ('' = normal)
  perf,          // { begin(label), end(label) } GPU timing hooks; may be a no-op
  lod,           // bool: camera-relative LOD in the solver (URL lod=0|1, default 1). Needs camPos.
  lodR,          // m: level-0 LOD range R (URL lodR=; default scene.probes.lodR, else 6)
  lodRR,         // int K: update "far" active probes every K-th frame (round-robin; 0/1 = every frame; URL lodRR=)
  lodRate,       // b >= 1: cascade i updates every b^i frames (cap 32), in round-robin groups (URL lodRate=, default 2)
  lodHit,        // 'lod' (default) | 'c0': bounce at cascade ray hits reads the finest active level, or always
                 // cascade 0 (stale outside its range; slightly closer to LOD-off for static lighting). URL lodHit=
  camPos,        // [x,y,z] camera eye for this frame (main.js: viewer.getPose().eye)
  nearTrace,     // 0 | 1 | 2: viewer near-field diffuse ("cascade -1"): 0 = irrAt only, 1 = per-pixel short-ray trace,
                 // 2 = irrAt x SDF AO (comparison). URL near=0|1|2, default 1 (main.js). See Viewer.
  nearRays,      // rays per pixel per frame for nearTrace 1 (1..16; URL nearRays=, default 4)
  nearDist,      // scale of the near interval d0 (1 = cascade 1's interval start; URL nearDist=, default 1)
  nearHist,      // max frames accumulated by the near trace's temporal reprojection (1..31; URL nearHist=, default 16)
  nearLevel,     // far level for nearTrace 1 (URL nearLv=, default 1): d0 = that level's interval start
  moverProbes,   // bool: object-space probes on scene.movers (movers.js; URL movers=0|1, default 1). false = exactly the
                 // behaviour without movers (no mover passes, irrAt unchanged).
  moverContact,  // m: static points within this distance of a mover blend in its probes' SH irradiance (URL
                 // moverContact=, default 0 = off). See Movers.
}
```
Unknown fields must be ignored. Add new fields by documenting them here.

## Scene (scenes/*.js, registered in scenes/index.js)
Default export:
```
{
  name, bounds: {min:[x,y,z], size:[x,y,z]},
  probes: { s0, levels, l0? },          // cascade-0 spacing (m), number of cascades, optional c0 interval length
  camera: { target, yaw, pitch, dist, maxDist?, eye? },   // initial camera
  sdf(x,y,z) -> number                  // CPU distance to STATIC geometry (analytic scenes)
  mesh?: {...}                          // alternative to sdf() for mesh scenes, format defined by sdf.js
  glsl: string,                         // must define everything listed below
  bind(gl, prog, state),                // set the scene's uniforms (incl. lights via bindLights)
  movers?: [{                           // optional: moving objects that get object-space cascade-0 probes (movers.js)
    name, mat,                          //   material id sceneDynamic returns for it (identifies its pixels; unique)
    sdf(x,y,z),                         //   JS distance in the object's LOCAL frame (filled by sdf.js for mesh movers)
    bounds: {min, size},                //   local AABB of the object (padded/snapped by movers.js; filled for mesh movers)
    mesh?, sdfVoxel?,                   //   mesh mover (mesh scenes): a mesh object ({positions, indices, triMat}); sdf.js
                                        //   bakes one field per distinct mesh object (shared), sets sdf/bounds, and the
                                        //   scene's sceneDynamic must add `sdfMeshMovers(p)` (MESH_SCENE_GLSL). ≤ 8.
    s0?, offset?,                       //   probe spacing (default scene.probes.s0), surface offset (default 0.02)
    probes?: false,                     //   pose only (e.g. direct-light emitters)
    pose(state) -> {pos:[x,y,z], rot?:[9] row-major world-from-local (orthonormal, default identity), on?:bool},
  }]
}
```
`scene.glsl` must define:
- `vec2 sceneStatic(vec3 p)` → (distance, material id). Static geometry; may be replaced by a baked field.
- `vec2 sceneDynamic(vec3 p)` → moving objects/lights (return `vec2(1e9,-1)` when none). Never baked.
- `void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal)`
- `bool isDirectLight(float id)` → true for emitters handled as direct lights (their emission is excluded from cascade rays).
- `vec3 sky(vec3 d)` → radiance for rays that escape (0 for closed rooms).
- include `LIGHTS_GLSL` from scenes/common.js (sun + up to 8 sphere lights) and fill it with `bindLights()`.

Helpers in `scenes/common.js`: `SDF_LIB` (sdBox, sdSphere, opU), JS `sdBox`, `sdSphere`, `LIGHTS_GLSL`, `bindLights`.

## SDF provider (sdf.js)
`async createSdf(gl, scene) -> { glsl, sdf, bind }`
- `glsl` defines `vec2 map(vec3 p)` (static ∪ dynamic), `vec3 calcN(vec3 p)`, `float trace(vec3 ro, vec3 rd, float tmin, float tmax)` → hit distance or -1.
- `sdf(x,y,z)`: CPU static distance (used by snapper/linker; must be fast enough for millions of calls).
- `bind(gl, prog)`: bind its own textures/uniforms. Texture units 12–15 are reserved for sdf.js.
- v2 (baked): the static scene is baked into a 3D texture (RG16F: signed distance, material id; trilinear) over
  `scene.bounds` + 2 voxels; `map` = baked static ∪ analytic `sceneDynamic`. Units 12 (volume) and 13 (mesh material
  table). Options: `scene.sdfMode` / URL `sdf=` `'baked'` (default) | `'hybrid'` (exact `sceneStatic` within 2 voxels of
  surfaces, analytic scenes only) | `'analytic'` (v1); `scene.sdfVoxel` (m) or `scene.sdfRes` / URL `sdfRes=` (voxels
  along the longest axis; default 160 analytic, 256 mesh). GPU 4 B/voxel, CPU copy 4 B/voxel. `sdf()` samples the
  read-back volume trilinearly (~35–45 ns/call). Outside the volume: Lipschitz bound, solid stays solid.
  `scene.sdfBounds` ({min, size}, default `scene.bounds`): bake region, for walls with openings that extend past the
  bounds (otherwise the volume edge's solid extends outwards and seals windows; house uses it).
  `trace()` treats step exhaustion as a hit; it evaluates `sceneDynamic` lazily (only when the bound from its last
  value minus the distance marched drops to the static distance; bit-identical, `TRACE_EAGER` = old). Extra fields: `sdf.info` (dims, voxel, bake timings, memory),
  `sdf.grid` ({min, h, dims, ext}), `sdf.mesh` (the loaded mesh for mesh scenes).
- Mesh scenes: `scene.mesh = { positions: Float32Array (xyz/vertex), indices: Uint32Array, triMat: Uint16Array
  (material per triangle), materials: [{albedo, emission, rough, metal, ...}], outside?: [[x,y,z]] }`, or a Promise /
  async function returning it (lazy load). `scene.bounds` is filled from the mesh if absent. `scene.glsl` must include
  `MESH_SCENE_GLSL` (mesh/scene.js) and call `sdfMeshMaterial(id, alb, em, rough, metal)` for static ids; use ids ≥ 1000
  for dynamic objects. Loader `loadGltf(url, opts)` (mesh/gltf.js; .gltf/.glb) also returns raster data:
  `normals` (Float32Array 3/vertex, world), `uvs` (Float32Array 2/vertex, TEXCOORD of the base-colour texture) and per
  material `baseColorFactor` (linear RGBA), `baseColorTex` (image URL string or null), `alphaMode`, `alphaCutoff`,
  `doubleSided`. `albedo` stays the texture-averaged colour (used by the bake/GI). Procedural meshes (MeshBuilder) have
  no normals/uvs. Bake pipeline and sign handling: see mesh/bake.js header. Test page: `mesh/sdf-test.html?scene=..`.
  `loadGltf` caches per-texture colour averages in localStorage (`gltf-avg:<path>`; `stats.avgCache` = hit|miss|off;
  `opts.avgCache=false` or URL `avgCache=0` disables it): Bistro exterior mesh load 6.3 s → 0.5 s, Sponza 3.4 → 0.14 s.
  Loaders also return `parts: [{name, mesh, node, tri0, nTri, matrix}]` (one per glTF node with a mesh; `matrix` =
  world col-major, `mesh` = glTF mesh index; triangles tri0..tri0+nTri are that node's, already in world space).
- Clipmap mode (`sdf=clipmap` / `scene.sdfMode='clipmap'`, mesh scenes only; analytic scenes fall back to baked):
  per-mesh sparse distance fields composited at runtime into camera-centred clipmaps (Lumen/SDFGI style).
  - Fields (mesh/fields.js): one per glTF part (parts with the same glTF mesh + scale share one field and become
    instances), voxel `min(clipVoxel, max(clipVoxel/4, partExtent/24))`. Sparse 7³-interval bricks (band |d| < 3h
    stored, far bricks keep a conservative constant); large parts bake in chunks (≤ 24 bricks/axis, 1-brick triangle
    apron) plus one coarse whole-part bake that gives a globally consistent sign (bake.js `opts.signHint`,
    `opts.surfMin`) and the CPU far field. GPU: RG8 brick pool (unit 14) + RGBA32F data texture (unit 15).
  - Clipmap (mesh/clipmap.js): one RG16F 3D texture, 128³ per level × NL levels (auto: finest covers 6.4 m at 5 cm…,
    ×2 voxel per level until the scene fits, ≤ 8), toroidal, recentred in 8-voxel steps with hysteresis; only new
    slabs are recomposited (GPU: min over the instances listed for each 16³ brick, CPU BVH culling). Moving an
    instance recomposites its old and new boxes. Distances clamp at 4 voxels of their level; lookups take the
    finest level containing p and fall back to coarser levels when the value is saturated. Unit 12 (+13 lists).
  - `sdf()` (CPU): evaluated from the fields directly (BVH over instance boxes, per-cell candidate lists, trilinear
    brick sampling; ~0.3–1.3 µs/call vs ~40 ns baked).
  - `sdf.update(state)` (called by main.js every frame before the solver): recentres levels on `state.camPos`, applies
    mesh-mover poses. Baked mode has it too when the scene has mesh movers.
  - Options: `scene.sdfClip = {voxel, meshVoxel, levels, movers}`; URL `clipVoxel=`, `meshVoxel=`, `clipLevels=`,
    `sdfMovers=clip|direct` (mesh movers also composited into the clipmap — default — or only evaluated directly).
  - Large-scene prototypes (LARGE_SCENES.md), all off by default: `clipLod=1` / `scene.sdfClip.lod` (each part's
    field voxel ≥ the voxel of the finest clip level whose window, around the INITIAL camera, reaches the part's box:
    far meshes bake coarse; static, chosen once at load), `clipCull=<k>` / `scene.sdfClip.cull` (drop parts smaller
    than k voxels of that level), `clipR=<m>` (measurement aid: only parts within m metres of the initial camera),
    `bakeLog=1` (bake progress in the console every 2 s). `sdf.info.lod = {culled, culledTris, perLevel}`.
  - Mesh movers (any mode): `sdfMeshMovers(p)` evaluates their fields directly (uniform block, bounding-sphere early
    out); in clipmap mode map() skips them when they are in the clipmap (`sdfInMap`) so they are not counted twice.
  - Extra fields: `sdf.info` (levelVoxels, levelExtent, fields, bricks, gpuMB split clip/fields, cpuMB, bakeMs),
    `sdf.grid = {h: finest voxel, ...}`, `sdf.lib` (fields/instances), `sdf.clip`. Debug: `globalThis.SDF` = provider.
  - Test page: `mesh/sdf-test.html?scene=..&sdf=clipmap&cam=x,y,z&gslice=y,1.5&win=x0,x1,y0,y1&bench=1` (GPU slice of
    the composited field, per-frame update cost for camera moves and mover moves).

## Snapper (snapper.js)
`placeProbes(sdf, bounds, {s0, levels, offset}) -> levels[]`, each
`{ s, dims:[nx,ny,nz], index:Int32Array (cell x+nx*(y+ny*z) → probe or -1), pos:[[x,y,z]], nrm:[[x,y,z]], N }`.

## Linker (linker.js)
`linkParents(levels, sdf, bounds) -> links[]` (one per level except the top):
`{ rows, plain:Float32Array, vis:Float32Array }`, layout documented in linker.js (8 parent indices + 8 weights per probe,
4 RGBA texels, `PW=256` probes per row).

## Solver (solver.js)
`createSolver(gl, {scene, sdf, levels, links, bounds}) -> { update(state), bindLookup(prog), lookupGlsl, cascades, irrTex, radAll, interpModes }`
- `cascades[i] = { N, s, r, cols, start, end, posTex, nrmTex, rad, radPrev, radRow, base, ... }` (r×r octahedral
  directions per probe). `rad` is RGBA16F, TW = min(8192, MAX_TEXTURE_SIZE) wide, probe k's tile at
  `(k%cols, k/cols)*r`: rgb = merged radiance over [start, ∞), a = fraction of rays that hit inside [start, end].
  `rad`/`radPrev` ping-pong every frame (temporal); always read `rad` after `update()`.
- Top cascade ray end = `scene.probes.maxRay` (alias `maxRange`) else the bounds diagonal.
- `lookupGlsl` defines:
  - `vec3 octDec(vec2 e)`, `vec2 octEnc(vec3 d)`, `ivec2 pTex(int k)`, `const float RC_PI`
  - `vec3 irrAt(vec3 p, vec3 n, bool vis)` → diffuse irradiance from the cascades (indirect + area emitters).
    Cascade-0 probes weighted by trilinear × (n·n_probe)² × "probe not behind the surface plane" (× SDF visibility
    if `vis`). If no usable cascade-0 probe is around (moving objects in open space, thin features), it blends to a
    fallback: L1-SH irradiance from the finest cascade whose probes cover p (coarser levels miss radiance nearer
    than their interval start, so floating objects get slightly less near-field bounce).
  - `vec3 directLight(vec3 p, vec3 n)` → irradiance from the sun + sphere lights (sphere-light horizon clipping),
    with SDF soft shadows (penumbra from the light's angular size; sun uses tan 0.02). Direct-light emitters do not
    shadow. `softShadow` marches the static distance without its material id (`shadowStaticD`, generated per SDF
    mode; the id is fetched only where it could matter), evaluates `sceneDynamic` lazily (re-evaluated only when
    its Lipschitz lower bound drops below the static distance) and takes long steps in open space that provably
    skip nothing inside the penumbra cone (instead of the old 0.5 m cap; ×0.5 safety in clipmap mode). The first
    two are bit-exact; the third removes false shadow specks where the old loop ran out of its 128 steps. City
    shadow work per pixel: 214 → 140 steps, 214 → 11 sceneDynamic evals, 214 → 46 id lookups. `SHADOW_LEGACY`
    (viewer `shadow=legacy`) compiles the old loop; `SH_COUNT` adds cost counters `gShStat` (viewer `vskip=count`).
  - `vec3 radianceAt(vec3 p, vec3 n, vec3 dir, float rough)` → prefiltered incoming radiance around `dir`. Lobe
    width ≈ 2.5·rough²; picks/blends the cascade whose texel width matches (cascade 0 ≈ 51°, each level halves it),
    looks up the 8 probes of that cascade around p (bilinear in direction via the LINEAR radiance atlas), and
    composites the nearer intervals from finer cascades front-to-back using their hit coverage (alpha). Wider than
    cascade 0 → blends to irrAt/π. Excludes sun/sphere lights (the viewer adds their specular analytically).
    Good for medium/high roughness; low roughness is blurry and has parallax error (probe ≠ shading point).
  - `int probeCountAt(vec3 p, vec3 n, bool vis)`, `vec3 probeNormalAt(vec3 p, vec3 n)` (viewer debug views).
  - internals usable by other shaders: `cellProbe(lv, cell)`, `probePos(g)`, `probeNrm(g)`, `probeData(g, i)`,
    `shIrr(g, n)`, `softShadow(ro, rd, tmax, tanA)`.
- `bindLookup(prog)` binds texture units 8–11 (no others):
  8 `uIndex` cell→global-probe index for all levels, R32F, cells stored linearly (x+nx*(y+ny*z) + level offset)
  wrapped across rows 4096 texels wide (no dims.x·dims.z width limit); 9 `uProbes` all levels' probes by global
  index g = level base + k, 2 texels (pos, nrm); 10 `uIrr` = `irrTex`, 5 texels per global probe:
  cosine irradiance about the probe normal, then L1 SH (Σ L dω, Σ L d.xyz dω); 11 `uRadAll` = `radAll`, a LINEAR
  copy of every level's `rad`, level i at row `cascades[i].radRow`.
- `state.interp` (falls back to `state.vis` → 'vis'/'plain'; `globalThis.SOLVER_OVERRIDE = {interp, temporal}`
  overrides both for testing). How each child ray that misses inside its interval gets the parent radiance:
  - `plain`: trilinear weights of the 8 parents (linker `plain`), each parent's 4 sub-directions averaged.
  - `vis`: same, but parents not visible from the child probe are zeroed (linker `vis`). Default.
  - `fix`: 3D bilinear/trilinear fix. For each parent j (trilinear weight) and each of the 4 parent
    sub-directions d_i, trace P + d_i·start → Q_j + d_i·end (continuous path), use the hit if any, else parent j's
    radiance in d_i. 32 traces per texel instead of 1: ~5–10× the cascade cost.
  - `fix8`: cheap fix: one trace per parent using the child's own direction d (P + d·start → Q_j + d·end), parent's
    4 sub-directions averaged on miss. 8 traces per texel; most of fix's leak reduction.
- `state.temporal` (0..0.98): each cascade texel = mix(new, previous frame, temporal). Lags moving lights' bounce.
- Cascade ray hits shade as `em (unless isDirectLight) + alb/π · (directLight + irrAt [if state.bounce])`.
  Interval start points behind a wall (inside solid, or outside the scene bounds where the clamped boundary point is
  solid) count as a hit at the start, shaded at the nearest surface. Per-probe irradiance/SH integration weights
  octahedral texels by their solid angle (∝ 1/|v|³) and normalises, so a uniform field integrates exactly.
  White furnace (baked SDF, 'vis'): irrAt/π = 1.992 with bounce (analytic 2.0), 1.000 without (analytic 1.0).
- GPU passes / perf labels: `cascade <i>` (top-down), `radiance atlas` (blits), `irradiance` (per-probe integration).
- **LOD** (`state.lod` + `state.camPos`; off when either is missing, so solver-test etc. are unchanged):
  - Level i is updated only for probes within `R·2^i + 3·s_i` of the camera (R = `state.lodR` / `scene.probes.lodR`
    / 6 m), plus every linker parent of an active level-(i-1) probe (merging always reads fresh parents). Active
    sets are found on the CPU via 8³-cell chunks per level and recomputed only when the camera moves > s0/4.
  - Work is compacted: each level draws one instanced quad per active probe tile (r×r texels) into `c.radPrev`
    (scratch), then copies those tiles into `c.rad` and `radAll`; the irradiance pass draws a 5×1 quad per updated
    probe. No full-atlas blit. In LOD mode `c.rad` is persistent (no ping-pong); tiles of inactive probes keep
    their last value.
  - Lookups (`irrAt`, `radianceAt`, so also cascade-hit bounce) read the finest level whose range covers p:
    `lodLevel(p)` = i inside `R·2^i`, blending to level i+1 over the last 25 % of the range (`irrLv(lv,..)` is the
    old cascade-0 irrAt for any level; `radFrom(ls,..)` composites from level ls). Beyond the top level's
    range the top level is read with whatever it last computed.
  - Near field: a level-i merged radiance only covers [start_i, inf) (c4 starts at 14 m in the city), so reading it
    directly was far too bright (rel. L1 vs LOD-off 32 % in the city). In LOD mode every updated probe of level >= 1
    also traces [0, start_i) in 8x8 octahedral directions (`FS_NEAR`, tiles in a private `nearAtlas`), uses the
    box-averaged merged radiance on a miss, and its `irrTex` entry (all 5 slots) is integrated from that instead
    (`FS_IRR(true)`). So in LOD mode coarse-level irradiance/SH include the near field; LOD off is unchanged.
    `radianceAt` (glossy) from coarse levels still lacks the near field. Perf label `near field`.
  - Newly active probes are recomputed in full on their first frame (temporal history ignored: `vFresh`), from
    their parents, which are always active. With `lodRR = K`, active probes that are not parents and lie in the
    outer half of their level's range update every K-th frame (fresh ones always update).
  - `lodRate = b`: level i's active probes update every P = min(32, round(b^i)) frames, split into P round-robin
    groups (probe k when (k + frame) % P == 0), so each frame costs ~1/P of the level. Far non-parent probes use
    P·lodRR. Fresh probes always update. Children merge with whatever their parents last wrote (parents may be
    staler). `lodStats[i].updated/rays` are this frame's counts. LOD-only (the full path updates everything).
  - The first LOD frame, and any change of interp mode / bounce / lightOn, runs one full update (+ near field for all coarse probes) so out-of-range
    probes hold sensible values. Moving lights are only tracked inside the active ranges.
  - `solver.lodStats` = per level `{total, active, updated, rays}` of the last update (HUD); `solver.lod` =
    `{on, R, band, cam}`.
- Near-trace support (for the viewer's per-pixel "cascade -1"): `int nearLevel(vec3 p, int lmin)` = the level whose
  merged radiance a pixel's short rays fall back to (lmin ≥ 1, or with LOD the finest level kept at p if coarser);
  `float nearLevelStart(int lv)` = its interval start (the near rays' length d0); `vec3 radLevelSum(int lv, vec3 p,
  vec3 n, vec3 dirs[16], float w[16], int nd)` = Σ w[i]·(level-lv merged radiance [start_lv, ∞) in dirs[i]),
  probes around p weighted like radianceAt's (trilinear × normal²), one 8-probe lookup shared by all directions.
- Test harness (solver-owned): `solver-test.html?scene=..&interp=..&temporal=..&t=<fixed ms>&eye=x,y,z&target=x,y,z`;
  console `T.bench(n, statePatch, perfMode)`, `T.step()`, `T.readIrr()`.

## Viewer (viewer.js) + UI (main.js, index.html, perf.js)
- Load-stage timings (main.js): `window.rc.build = {ms: {meshLoad, sdf, snapper, linker, solver, viewer, total},
  snapCalls, linkCalls, probes, sdfInfo, jsHeapMB}` (also logged as `build:`). URL `stopAfter=mesh|sdf` stops the
  pipeline after that stage (for load/bake measurements of big scenes; `rc.mesh` / `rc.sdf` are kept).
`createViewer(gl, canvas, {scene, sdf, solver}) -> { render(state) }` — camera, final shading (diffuse + glossy),
probe overlay, debug views, GPU timing HUD, benchmark mode.
- Near field (`state.nearTrace`): probes sit up to s0 from the pixel, pushed out along the normal, so `irrAt` sees
  more of the room than a pixel in a corner or contact area does (too bright there). With nearTrace 1 the indirect
  diffuse term is instead E = π/N Σ L_i over N = `nearRays` cosine-distributed rays from the pixel, traced over
  [0, d0] (d0 = `nearDist` × `nearLevelStart(nearLevel(p, nearLevel))`, = L0 ≈ 1.92 s0 near the camera with nearLevel 1,
  3·L0 with 2): a hit is shaded like a
  cascade hit (emission unless isDirectLight + alb/π·(directLight + irrAt)); a miss takes level-1 merged radiance
  (`radLevelSum`), so no interval is counted twice. nearDist ≠ 1 leaves a gap (< 1) or overlap (> 1). Rays use
  interleaved-gradient noise rotated per frame and are accumulated (exponential, up to `nearHist` frames) with
  reprojection into a ping-pong RGBA32F history (rejected when the reprojected eye distance disagrees > 2 %).
  nearTrace 2 = irrAt × 5-tap SDF AO along the normal over d0 (occluders treated as black). Debug view `nearocc`
  shows the fraction of near rays that hit (16 fixed rays). Applies to the shaded view and the irr/light debug views;
  glossy `radianceAt` is unchanged. The near hits are shaded after the ray loop, in one loop together with the
  pixel's own `directLight` (item -1), so the shadow marches of all of them share one call site and run in
  max(hits) passes per SIMD group instead of up to `nearRays` divergent ones (bit-identical; city −8 ms).
  By default only ONE hit per pixel per frame gets `directLight` (chosen uniformly with an independent IGN value,
  weighted by the hit count: unbiased, averaged by the temporal accumulation); every hit keeps emission + irrAt, and
  the pixel's and the chosen hit's directLight run in two coherent iterations. Sponza −11 ms, city −6 ms; converged
  images match `nearDL=all` within the noise floor (per-frame noise slightly higher). URL `nearDL=all` = every hit
  (the previous, exact behaviour).
- Profiling switches (view shader only; they change the image): URL `vskip=` comma list, or at runtime
  `globalThis.VIEW_SKIP = '...'` (overrides the URL; programs are cached per combination): `sun` / `lights` (no sun /
  sphere-light soft shadows), `neardl` (near-trace hits without directLight), `nearirr` (hits without irrAt), `gloss`
  (Lambert only: no radianceAt / directSpec / reflection rays), `vis` (irrAt without visibility), `refl` (no
  reflection rays), `legacy` (= URL `shadow=legacy`, old softShadow loop), `nearinloop` (old near-hit shading
  inside the ray loop), `neardlall` (= `nearDL=all`), `neartr` (no near rays: all misses), `nearhit` (rays traced,
  hits not shaded), `nearmiss` (no radLevelSum for misses), `traceeager` (sdf.js baked `trace()` evaluates
  sceneDynamic every step, the old loop), `fixednoise` (near rays identical every frame: with `nearHist=1` gives deterministic A/B
  images), `count` (output = shadow-march cost counters instead of colour: rgb = steps, sceneDynamic evals, id
  lookups + 1e4 × marches per pixel). `globalThis.VIEW_DEFS` = extra raw `#define`s (experiments, e.g.
  `#define SH_STEPS 1024`).

## Reference (reference.js, reference-test.*)
Path-traced ground truth, independent of the solver.
`createReference(gl, {scene, sdf, scale=0.5, budgetMs=8, maxSamples=256, maxDepth=6, rrDepth=3, jitter=false, steps=256}) -> ref`
- `ref.render(state, cam, target)`: call once per rAF. Traces as many paths as fit in `budgetMs` of GPU time (measured
  by timing every 15th tracing frame synchronously with a 1-pixel readback, since timer queries and frame intervals were
  unreliable here; it starts at 1/16 of the image per frame), in row bands, so one call never runs long. One sample = every pixel traced once. Then it draws the tonemapped image into `target` (`{fb}` like
  `rtTex`, or null for the canvas) at `gl.canvas.width×height`, nearest-upsampled from the internal resolution
  (`scale` × canvas). Once `maxSamples` paths per pixel are reached it does no tracing until something changes; it does
  nothing at all while `document.hidden`. Raise `maxSamples` (e.g. 4096) only for explicit long convergence runs.
  `cam = {eye, r, u, f, th}` as returned by the viewer's `camera()` (`VP` unused). Primary rays go through pixel centres
  like viewer.js (`jitter:true` adds subpixel AA). Tonemap = viewer's `pow(1-exp(-L*state.expo), 1/2.2)`; changing
  `expo` does not reset. `ref.gpuMs` = last measured tracing time per frame.
- Accumulation resets automatically when the canvas size, scale, camera, depth, or ANYTHING that `scene.bind` /
  `sdf.bind` sends to the shader changes (their uniform values are recorded each frame). So `state.time` resets it only
  if the scene actually animates something; freeze time to converge with moving objects on.
- Optional per-frame overrides: `state.refScale`, `state.refDepth`, `state.refSamples` (target count).
- `ref.samples`: complete paths per pixel so far; `ref.done`; `ref.reset()`; `ref.options` (mutable: scale, budgetMs,
  maxSamples, maxDepth, rrDepth, jitter); `ref.gpuMs`; `ref.pathsPerFrame`.
- `ref.hdr`: RGBA32F texture at the internal resolution `ref.size` = [w,h]: rgb = MEAN linear radiance (not tonemapped),
  a = per-pixel sample count. Same orientation as the canvas; sample it with
  `texelFetch(t, ivec2(gl_FragCoord.xy / canvasSize * vec2(textureSize(t,0))), 0)` (float textures aren't filterable).
  `ref.readHdr()` = synchronous Float32Array readback (tests only).
- Uses texture unit 7; leaves DEPTH_TEST/BLEND/SCISSOR_TEST as it found them.
- Model: Lambert where the viewer uses Lambert (`metal<.01 && rough>.95`). Otherwise the viewer's GGX: alpha = rough²
  (min .003), Schlick-GGX visibility k = alpha/2, Schlick F with F0 = mix(.04, alb, metal), plus diffuse kd/π with
  kd = alb·(1-metal)·(1-(.04A+B)) (the viewer's envBRDF fit). Emissive geometry is hit by rays. Sun: NEE with a hard
  shadow ray (uSunCol = irradiance). Sphere lights: NEE by uniform cone sampling, and BSDF rays hitting `isDirectLight`
  geometry are MIS-weighted (power heuristic); that geometry's emission must equal `uLightCol`. Escaping rays get
  `sky(d)`. Depth = bounces after the primary hit (default 6); Russian roulette from bounce `rrDepth`.
  Differences from the solver (by design): light spheres occlude other lights; sphere-light penumbrae come from
  sampling the sphere's solid angle rather than from a cone-traced soft shadow.
- Test page: `reference-test.html?scene=<key>&spp=<target>&depth=&scale=&budget=&expo=&light=0|1&t=<ms>&jitter=1&view=o,tx,ty,tz,yaw,pitch,dist`.
  Console: `R.stats([x0,y0,x1,y1])`.

## Movers (movers.js, created by the solver)
Object-space cascade-0 probes for `scene.movers`. The scene's `bind()` must set its GLSL pose uniforms from the same
`pose(state)` (cornell, window-room, courtyard, house and test-room do), so `sceneDynamic` and the probes agree.
- Load: per mover, `placeProbes(mover.sdf, localGrid, {levels: 1})` once in the local frame (grid = bounds padded by
  one cell, snapped to multiples of s). Each mover keeps its local cell → probe grid for lookups.
- Per frame, after the static update (`solver.update` runs them; GPU perf label `movers`), only if `state.moverProbes`:
  1. link: probe → world by the pose; 8 parents by cell lookup in the regular grid of the finest level ≥ 1 that is
     kept up to date at the probe (LOD) and has trilinear parent mass ≥ 0.1 there (else the next level; floating
     objects in open space use a coarser level). 'vis' zeroes parents hidden from the probe (map(), incl. movers).
  2. cascade: r0×r0 directions in the OBJECT frame (so temporal history stays attached to the object); each ray
     covers [0, start of the parent level] (no gap when parents are coarser than level 1); misses take the parents'
     merged radiance (uRadAll, 4 bilinear taps over the texel footprint, rotated to world). fix/fix8 use one
     continuous trace per parent (fix8-style). Temporal blend as the static cascades; reset when the mode, bounce,
     lightOn or a mover's on-state changes.
  3. irradiance: cosine irradiance about the local normal + L1 SH (local frame) per probe.
- Feeds only pixels: `irrAt()` ends in `moverIrr(p, n, E)`, which is the identity in every solver pass and when
  `moverProbes` is off. In the viewer it replaces E at points on a mover (nearest `sceneDynamic` surface within
  max(0.1 m, s) has the mover's `mat` and its gradient agrees with n) by the mover probes' irradiance (irrLv weights
  in the local frame), and with `moverContact` > 0 blends SH irradiance from mover probes into static points within
  that range. `bool moverAt(p, n)` (false when off): the viewer's near trace (nearTrace 1) sends mover pixels to
  irrAt instead, since its short rays' misses read level-1 probes, which floating objects don't have.
- Viewer: call `solver.bindMovers?.(prog, state)` after `bindLookup` (binds texture unit 3). Probe overlay: with
  `state.probes === 0` the viewer also calls `solver.movers.drawOverlay(VP, size, nrmCol)`, which draws the mover
  probes at this frame's transformed positions in magenta (`MOVER_PROBE_COLOR`; world normals in the pnormal view). `solver.movers.info` =
  `{movers, probes, placeMs, list: [{name, s, probes, dims}]}`; `solver.movers.worldProbes(state)` (debug).
- Not covered: glossy `radianceAt`, cascade-ray
  hits on movers (they still use static probes / fallback; movers never feed the cascades).

## Requested changes
(append here)

- (scenes agent → solver) Moving objects that float away from static surfaces (cornell orbiting sphere, window-room
  ball) shade pitch black: irrAt() finds no cascade-0 probes in the empty cells around them and returns 0. Suggest a
  fallback when ws≈0 (e.g. search a wider neighbourhood, or fall back to a coarser cascade's probes/irradiance).
- (scenes agent → solver/linker) city (s0=0.5, 70×24×70 m) takes ~16 s for "probe build" (snapper+linker) for
  ~199k probes; the snapper alone should be ~1 M sdf calls (~0.35 µs each), so the linker is probably the hot spot.
- (scenes agent → solver) the top cascade's ray end is hard-coded to 20 m; fine for the city (misses → sky), but
  scenes larger than that could use a scene-provided `probes.maxRay`.
- (viewer) New frame-state fields, all optional (main.js sets them, others may ignore): `view` ('rc' | 'reference' |
  'split' | 'diff'), `resScale` (render resolution factor), `refl` (bool, reflection rays for low roughness),
  `diffMode` ('rel' | 'abs'), `diffScale`, `wallTime` (real rAF time; `time` may be frozen or benchmark-driven).
  When "freeze time" is on, `state.time` is constant so moving objects stop.
- (viewer → reference) viewer calls `ref.reset()` when camera / resolution change (reference handles uniforms itself), then
  `ref.render(state, cam, target)` once per frame while a reference view is shown. `cam = {eye, r, u, f, th, VP, W, H,
  aspect, tMax}` (same as the RC view: primary ray = normalize(r*x*th*aspect + u*y*th + f), x,y in -1..1 from pixel
  centres), `target` = an rtTex (RGBA16F, `.fb/.w/.h`) of canvas size for the tonemapped image. RESOLVED: the viewer reads
  `ref.hdr` (mean) after each render, plus `ref.samples`; it rebinds all its textures after `ref.render`.
- (viewer → scenes) optional `camera.bench = [{eye, target}, ...]` keyframes for the benchmark fly-through (default:
  ±50° yaw sweep with dolly around the initial view). Optional `camera.eye` makes the fly camera the default.
- (viewer → solver) thanks for `interpModes`, `probeCountAt`, `probeNormalAt`; the viewer uses them. It passes
  `irrAt(..., vis = state.interp !== 'plain')`.
- (viewer, FYI all) GPU timer queries on this machine (Chrome, ANGLE/Metal, Apple M5) are NOT per-pass: values grow
  monotonically through the frame and sum to far more than the frame time (spans include command-buffer queueing and
  other contexts' work). The HUD flags this ("suspect"); compare totals/relative numbers, or use a GL ANGLE backend.
- (solver) Done: irrAt fallback for probe-less points (L1 SH from the finest covering cascade); top cascade ray end
  from `scene.probes.maxRay`/`maxRange`/bounds diagonal; cell index textures wrap across rows (no dims.x·dims.z
  limit); softShadow treats any contact (d<1 mm) and step exhaustion as occluded; cascade hits add alb/π·directLight.
- (solver → sdf) `trace()` returns -1 (miss) when it runs out of its 96 steps, so long grazing rays in closed scenes
  count as escaping (sky / parent radiance). Suggest returning the current t (treat as hit) or a distinct value.
- (viewer, FYI) Primary visibility no longer uses the SDF provider's map/trace: analytic scenes raymarch the exact
  `sceneStatic ∪ sceneDynamic`; mesh scenes rasterise `sdf.mesh` (positions/indices/triMat, vertex-pulled from
  textures, smooth normals except across >32° edges) into a G-buffer and composite `sceneDynamic` by raymarching,
  depth-tested against the raster. GI/shadow/reflection rays still use `trace()`/`map()`. Lookups from exact hits are
  offset by max(5 mm, ½ voxel). `state.primary = 'exact' | 'sdf'` (URL `primary=`) shows the SDF view on purpose.
  The viewer relies on `sdf.mesh` being the loaded mesh object (it is today).
- (solver → sdf) baked `sdfVolD()` returns a positive (empty-space) distance outside the bake volume even when the
  boundary voxel is inside solid, so in closed scenes rays that start or end up outside the room's walls escape to
  sky. The solver now guards its own interval traces, but viewer/reference rays and `trace()` users are still
  affected. Suggest `return o>0. ? (d<0. ? d-o : max(o,d-o)) : d;` (outside stays solid if the boundary is solid).
- (sdf) Done: trace() step exhaustion = hit (192 steps, near-surface step floor ⅛ voxel); out-of-volume solid stays
  solid (GLSL + CPU); `sdf.mesh` exposes the loaded mesh incl. `uvs`, `normals`, `materials[i].baseColorTex` (URL) for
  the viewer's raster pass (documented in the SDF provider section).
- (solver → scenes, courtyard) Arcade/indoor floor speckle: the ground plane (id 0, terracotta) and the bottom face of
  the north wing box (id 1, sandstone) coincide at y=0 because the arcade/room cut-outs stop exactly at y=0, so
  map() ties and opU picks the material per pixel (44% terracotta on the arcade floor; same with sdf=analytic).
  Lighting/irradiance/direct views are smooth. Fix in courtyard.js (JS sdf + GLSL): extend the interior cut-outs
  below the ground (e.g. ground room, upper-room not needed, arcade, doors and the west-wing interior/doorways start
  at y=-0.1), or start the wing boxes at y=-0.1 so the wing is solid below the floor and its face is never at y=0.
- (large scenes → solver) Bistro exterior: cascades 3+4 are ~half the solver time with LOD on (c4 always fully
  active, rays to 120 m). Suggest a cap on the top cascade's range plus a cheap far-field/sky fallback beyond it.
  Also: the "city 16 s probe build" above is stale (now 1.3 s: snapper 0.15 s, linker 1.1 s). See LARGE_SCENES.md.
