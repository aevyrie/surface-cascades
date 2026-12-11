# Algorithm

What each part computes, the approximation it makes, and the error that approximation introduces. A change to the
renderer names the error term it reduces (E1–E9 below) and shows it against the path-traced reference:
`tools/qgate.py` (relL1, gradL1 and the brightness ratio per view of the scene set) and `tools/invariants.py`.

## Quantity estimated

Outgoing radiance at the primary hit x toward the eye:

    L(x, ωo) = Le(x) + ∫ f(x, ωi, ωo) Li(x, ωi) cos θi dωi

The integral splits into direct light (analytic lights, sun) and indirect light. Indirect diffuse is the
irradiance E(x, n), estimated from radiance cascades. Indirect specular is the cascade radiance in the reflected
lobe, with an optional reflection ray. Li at a ray hit q is the hit's emission plus its direct light plus its
diffuse bounce, ρ/π · E(q, n_q). E(q) is read from the previous frame's probes, so each frame adds one bounce.

## Geometry

The scene is a signed distance field (SDF): `scene_static` ∪ `scene_dynamic` from the scene's WGSL. All secondary
rays sphere-trace an approximation of it: a baked volume of voxel size h for analytic scenes, or a clipmap of
mesh fields for mesh scenes. Primary visibility is exact: analytic SDF tracing, or the raster G-buffer for
meshes.

- **E1, SDF approximation.** Hits and normals are off by O(h). Walls thinner than about 2h open or close, which
  causes leaks or false occlusion.

## Probes and cascades

Level i has probes snapped to surfaces on a grid of spacing sᵢ = s₀·2ⁱ (`snapper.rs`), offset along the normal.
Each probe stores rᵢ² = (4·2ⁱ)² octahedral directions. For each direction it traces the interval
[tᵢ, tᵢ₊₁), with tᵢ = l₀(2ⁱ − 1) and l₀ = 1.92·s₀. The top level ends at the scene diagonal; beyond it is the sky.
The merge combines a probe's own interval with radiance from the 8 trilinear parent probes of level i+1
(`linker.rs`) wherever its ray escapes. Irradiance (cosine-weighted about the probe normal, plus L1 SH) is
integrated per probe, each octahedral texel weighted by its solid angle. Lookups at a point weight nearby probes by
trilinear weight × normal agreement; where no probe's normal agrees, the L1 SH is evaluated with the kernel
(1 + n·d)/4.

- **E2, angular discretisation.** Each texel averages a solid angle of about 4π/rᵢ². Small, bright sources
  alias between texels: blocky reflections, shadow banding.
- **E3, spatial interpolation.** Lookups between probes mix probes that see different things. Parallax errors
  and leaks occur across walls, and the probe grid can show.
- **E4, merge.** Beyond tᵢ₊₁ a probe uses its parents' radiance, measured from positions up to sᵢ₊₁ away. That
  gives parallax (wrong direction or occluder) and visibility error (a parent behind a wall). The merge mode
  decides how the gap between the child's interval end and each parent is closed (`cascade.wgsl`):
  - **plain:** the parents' radiance, weighted.
  - **vis:** the same, with parent weights masked by visibility on the CPU.
  - **fix / fix8:** a per-parent ray from the child's interval start to the parent's interval start (fix uses the
    parent's 4 sub-directions, fix8 the child direction). Shadows interpolate continuously between probes.
  - **seam:** the child's own interval traced once. Where it escapes, a short seam ray runs from its end to each
    parent's interval start.
- **E5, probe placement bias.** The probe offset and the primary-hit bias move the estimate off the surface
  (contact darkening, light creeping under occluders).

## Near field (per pixel)

Probes are too coarse for contact lighting. Each pixel traces its own rays over [0, t_k), where k is the lowest
level active at the pixel (at least 1). Misses take level k's merged radiance. The same is done on the solver
side for coarse probes (`near_field.wgsl`). By default it runs at quarter rate, with reprojected history.

- **E6, estimator noise.** A few stochastic rays per pixel; history trades noise for lag (E7).

## Moving objects

Movers carry their own level-0 probes in the object's frame (`movers.rs`). Their intervals run up to the start of
the world level they merge into, and they are re-linked to world parents every frame.

## Scheduling and time

Level i updates within camera range R·2ⁱ, round-robin every rateⁱ frames (`lod.rs`). Probes that no visible pixel
reads update less often. Bounces arrive one per frame. Pixel history holds up to 31 frames, with a neighbourhood
clip.

- **E7, temporal lag.** After a change, stale probes and history delay convergence. The step response is
  measured with `--ghost` and `tools/converge.py`.

## Direct light

Sphere lights and the sun are shaded analytically with SDF soft shadows (cone sphere-tracing).

- **E8, shadow approximation.** Penumbrae are estimated from the SDF's minimum distance along the ray, so their
  width and contact hardness are approximate. E1 adds to this.

## Feedback

Bounce recursion through probes is a fixed-point iteration. It converges only if each probe reads back no more
energy than it emitted.

- **E9, energy gain.** Leaks, interpolation overshoot and double counting between the near field and probes can
  push the iteration above 1 (runaway brightness). Invariant: no energy gain, with E ≤ the reference's in a
  closed white furnace. Every radiance-to-irradiance step is non-expansive (E ≤ π × the largest radiance it reads), so
  the loop gain is at most the albedo: texel weights are true solid angles (their weighted directions sum to zero, so
  a uniform field has no band-1 term), and the SH kernel (1 + n·d)/4 is never negative and integrates to π (the
  clamped-cosine L1 kernel 1/4 + n·d/2 reaches 1.125 π).

## Invariants (automated)

- **No energy gain** (furnace).
- **Continuous irradiance**, no visible probe grid.
- **Scale invariance:** `tools/scale_test.py`, the same image at ×0.01 / ×1 / ×100.
- **No per-scene renderer settings:** scenes provide geometry, materials, lights and animation only.
