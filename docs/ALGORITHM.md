# Algorithm

What each part computes, the approximation it makes, and the error that approximation introduces. A change to the
renderer names the error term it reduces (E1–E14 below) and shows it against the path-traced reference:
`tools/qgate.py` (relL1, gradL1 and the brightness ratio per view of the scene set) and `tools/invariants.py`.

## Quantity estimated

Outgoing radiance at the primary hit x toward the eye:

    L(x, ωo) = Le(x) + ∫ f(x, ωi, ωo) Li(x, ωi) cos θi dωi

The integral splits into direct light (analytic lights, sun) and indirect light. Indirect diffuse is the
irradiance E(x, n), estimated from radiance cascades. Indirect specular is the radiance prefiltered over the
reflected GGX lobe: a cone trace near the surface, cascade radiance beyond (Specular lobe). Li at a ray hit q is the hit's emission plus ρ/π times
the light reaching it, direct and bounce irradiance E(q, n_q). ρ is the pixel's BRDF reflecting light taken as uniform
about n_q back along the ray: the diffuse lobe's kd plus the split-sum specular weight F0·A + B (`hit_albedo`), so a
metal reflects by its Fresnel colour and has no diffuse lobe; a dielectric's specular lobe is scaled by its
`KHR_materials_specular` factor (1 where the file names none; 0: its diffuse lobe alone; `gloss`).
A pixel whose dielectric lobe is too wide for the cascades' directions (`lobe_lf`) takes this ρ too, of direct and indirect light (`lambert`).
What the reflection cone meets is simpler: albedo · (1 − metal / 2), one flat tone darker than the metal it stands for.
E(q) is read from the previous frame's probes, so each frame adds one bounce.

## Geometry

The scene is a signed distance field (SDF): `scene_static` ∪ `scene_dynamic` from the scene's WGSL. All secondary
rays sphere-trace it: the analytic furnace test its exact SDF; glTF scenes a clipmap of voxel size h = s₀/1.5625
(what the level-0 probes resolve) composited from per-mesh fields (docs/plans/instance-fields.md; empty space that
reaches none of the scene's probe volumes, such as the outside of a closed shell, is baked solid, as is space
between coincident faces of touching solids). A field is baked in its mesh's own frame, from the glTF mesh's
vertices at its node's scale, and placed by the node's rotation and translation: nodes that place one mesh at one
scale, with nothing of theirs sealed, are instances of one field, the same in any scene or layout (a procedural
city's pieces are baked once for every seed). A model that splits a solid by material stores its pieces as open meshes;
those in one placement whose open edges meet, run opposite ways, are baked as the one solid they make up (sdf.rs
`solids`). Every face stands in the fields as at least a slab behind it, 1.75
voxels of the level deep (fields.rs `SHELL`). A sample the bake leaves outside though it lies behind its nearest face,
within 45° of the face's normal, takes the signed distance of the slab from that face, so a single-sided sheet or an
open shell is a slab behind its faces that wraps round its edges. A sample in front of its nearest face and in the
prism of a farther face roughly opposite it (bake.rs `BEHIND`) lies past a solid as thick as the two faces' distances
differ, and a sample inside a solid in the prism of the face opposite its nearest lies between faces as far apart as
its two distances add up to; a solid thinner than the slab is widened about its middle to the slab's depth, inside as
well as out, each face moving out by half the difference and its middle reading half the slab (fields.rs `shell`). A narrow band of distances holds a sheet or a solid thinner than a voxel as a dip
that need not go below zero, so a single-sided sheet, an open shell or a thin board would let light through; with the
slabs it blocks rays as it does in the scene, whatever its thickness. The slab is deeper than a voxel's diagonal, so
every cell a flat face cuts reads the face's own plane as its zero. Its depth follows the voxel, so
the voxel also sets how well open sheets and wires block light. Space behind a closed solid's faces is inside it
already, so solids thicker than the slab keep their shape, and a sheet's front, where light and the camera arrive,
stays where it is. Only a farther face's own prism counts, and only an opposite face's: the 45° round a face's edge
would reach its neighbours' fronts (the floor under a box's bottom face), and a box's side faces hold the space just
above its top in their prisms. The slab is level 0's at every level: a coarser level bounds level 0's field (the
lookup reaches it only beyond level 0's band), so a solid that is thin only against the coarser voxel keeps its
shape there. A coarser level's sample takes the slab only beyond level 0's half diagonal from the surface, where level
0's nearest sample gives it the right side: nearer, a sample just inside a solid can read as outside and behind its
face. A slab lies within its depth of the triangles, so only an empty brick beside a brick holding slab can be nearer
to it than the level's empty-space floor: such bricks are marked (a page code of their own) and read the floor less
the slab's depth, still going on to coarser levels. Every other empty brick keeps the exact floor, and the field's
bounds are the mesh's grown by the slab's depth.
A pixel whose offset point reads inside the field lies on a sheet's back (half a voxel deep there) or on a widened thin
solid's face (at most 0.375), told apart halfway between. On a back its field lookups start the slab's depth farther
out; on a widened face in proportion to its depth, so that the farthest widened is cleared by half a voxel as any other
face is (`sdf_clip.wgsl` `shell_lift`, `view.wgsl` `px_bias`). If the point farther out is inside as well, the solid is
another one resting on the surface, not a slab, and the lookups stay at the offset point. Each ray sample reads a dense grid of the static distance at every fourth
voxel (less its interpolation error, a bound) together with its brick's page, and steps on the larger bound: the
dense one beats a stored brick's distance only past the bricks' distance cap; their steps are 1.5 times the distance, back to plain steps where the longer step's empty ball leaves a gap. The GPU fills the
bricks (clip_fill.wgsl): the CPU only moves the windows with the camera and hands over the boxes of bricks that entered.
For each, in the frame it enters and before any pass reads the field, a walk of the static instances' tree, nearest child
first, finds the union's distance at its centre and at its dense samples. Where a group of 4³ bricks, or one brick, is 7 of
its radii from every surface, the distance at its centre bounds all of it. A brick with no point in the band holds that
bound; any other waits for a slot, and until it has one lookups take the next coarser level. Every brick that gets a
slot is composited in the same frame, so the field is whole again in the frame the camera moves in. What a jump brings in is
spread over frames, as many bricks at once as the GPU gets through: until a brick is measured lookups take the next coarser
level there too, and the probe windows follow the camera once the field is whole. At the start the
windows fill in parts, the coarsest first, as many a frame as the GPU gets through, and the first lit frame comes when all are filled.

The bricks that need a slot (those within the band of a surface) share a brick cache of fixed memory, a plain cap
(`--clip-mb`, setting clipMB at run time; by default 1/32 of the GPU's memory, from 128 to 512 MB, and 128 MB where
that is unknown; on the web, which doesn't tell it, 256 MB, less where the GPU's largest buffer is smaller, and 128 MB
on touch devices and with the Low preset; 128 MB, then 64, if the GPU has no room for it). It is allocated as the
scene loads, no larger than the levels' windows. A slot holds the brick's distances over its cap and its material ids at 8 bits
each (RGBA8, two of its nine layers in a texel, filtered in hardware). A brick that a window takes in drops the one it replaces at once, slots included;
until it is filled and given a slot its page reads unfilled, and every lookup there takes the next coarser level,
whose window holds the point too, and the coarsest level's are filled first. Slots go to the waiting bricks in an order (`rank`): the coarsest level's first, which every place
falls back on, then all others by their distance from the eye, counted in voxels of their own level. A cache too small
for all of them thus ends each level's detail at the same number of its voxels from the eye, where a voxel has about
the same size on the screen, and a brick always comes after the coarser one around it. The view's direction plays no
part: what casts a shadow or bounces light into the view is as often outside it. With none free, a brick takes the
slot of the resident brick that comes last in that order, if that comes after it. Counts by rank find
the place in the order where the slots run out, in each frame a window moves. Lowering the cap evicts the same way: a place gives up its finest
detail first. Primary visibility is exact: the raster G-buffer for meshes, moving ones drawn from their own triangles
at the current pose, skinned ones skinned in the vertex stage, unless every joint's box around the vertices it moves lies
outside one plane of the view (analytic SDF tracing for the furnace), through a
sub-pixel offset that changes every frame (Antialiasing). A pixel's surface point and shading normal are the mesh's:
its position and interpolated vertex normal. The G-buffer keeps, per pixel, the distance along the pixel's ray (32-bit
float; the point is rebuilt from it), the normal and material id (half floats), the albedo (8 bits in sRGB, as the
textures store it) and the motion of what moves (Antialiasing). The raster depth is reversed (near over distance, in
32-bit floats), so surfaces separate at the same fraction of their distance everywhere, about 1e-7. Surfaces at the
same place have no order by depth, so the scene's build gives them one: each static triangle is ranked over the
earlier ones it overlaps in one plane (`raster.rs` `coplanar_ranks`), and a ranked surface takes the depth of a plane
1/128 of a pixel, plus the rounding of positions, nearer along its normal per rank (`raster.wgsl` `project_ranked`):
more than rounding can tilt two triangles of a plane apart, and too little to bring a hidden surface into view. All
other triangles keep their exact depth. The web page has the ranks stored with the scene's fields (src/stored.rs) and
never computes them: geometry other than the recorded draws unranked there.

- **E1, SDF approximation.** Hits and normals are off by O(h). Gaps narrower than about 2h close. An open
  surface's back side is 1.75 voxels thicker than it is: its occlusion reaches that far behind it and, behind its
  edges, past them; a solid thinner than that reaches past each face by half the difference. On a sheet's back or a
  widened face, contact shadows within that depth are missed.

## Materials

A glTF material's base colour is its baseColorFactor times its baseColorTexture. Primary pixels take it per pixel:
the raster G-buffer samples the texture at the surface (each image at its own resolution, in sRGB arrays by
power-of-two size, mipmapped in linear values, trilinear, with up to 8 samples along the pixel's footprint) and the pixel shades with that albedo. Everything else that needs an
albedo (the voxel materials, probe-ray, near-trace and reflection hits, light visibility) takes the material's mean
albedo: the factor times the texture's mean in linear values over the surface that wears it, the texels under the
UVs of the material's triangles, each triangle weighted by its area (`mesh.rs`; an atlas holds many materials'
parts, each its own mean; the web page has the means stored with the scene's fields). A textured emission takes its mean the same way. With the setting
`textures` off, primary pixels take that mean too; the GI is the same either way, so the image keeps its light
budget and its average brightness. The path-traced reference samples the texture at every hit (all of them, or
none with `textures` off).

**Clear coat** (KHR_materials_clearcoat, factor and roughness per material; its textures are left out). A coat is a GGX lobe of
F0 = 0.04 over the rest of the material, on static, moving and skinned meshes. All under it, the emission too, loses the coat's
directional albedo toward the viewer, c · (0.04 A + B) at the coat's roughness (`coat_albedo`), as Cycles layers it. The coat takes
the pixel's traced reflection; the lobe under it, usually far wider, reads the probes' merged radiance alone
(Specular lobe), at quarter rate where the reflections are, so a coated pixel traces one cone like any other. Where neighbouring pixels' normals differ by over 3°, as on a
thin rim, the coat's lobe is as wide as that spread, or a lamp's reflection there would sparkle (`rough_px`): times N·V twice at
a graze, where the spread turns the reflection less and a wide cone would meet the surface beside it, and with the strength of the
coat's own roughness. A ray hit adds the coat's albedo to the
share it reflects (`hit_albedo`). The table of materials holds the coat in the spare bits of roughness and metal (`mesh.rs`
`MeshMaterial::row`), and scenes without coats compile none of this.

- **E13, mean albedo at secondary hits.** Light a surface sends into the GI is its mean albedo times the light
  reaching it, where it is the texture times that light: their correlation across the surface (a bright patch on a
  dark part of the texture) is lost. Zero for textures that vary independently of the lighting at the probes'
  scale, such as the test scenes' tile, plank and wallpaper patterns.

## Probes and cascades

Level i has probes snapped to surfaces on a grid of spacing sᵢ = s₀·2ⁱ (`place.wgsl`), offset along the normal (2 cm,
or half the free space along the normal where less: in the crevice where an object touches a surface the probe sits
between the two): one
per grid cell whose centre lies in empty space at most sᵢ from a surface (every column of cells along the axis
nearest the surface normal has one). A cell's surface point is found in the static field as sampled
(`place.wgsl` `near_surface`): down its slope from the centre. That ends on no surface where the distance has no slope: in the
middle of a slab, or between the bars of a railing finer than the field's voxels, which the field holds as a dip that reaches no
surface. Then it is the nearest surface along the axes from the centre, so that a floor beside a railing has its probes. The
normal is the field's slope there, from points an eighth of a voxel to each side: wider ones would span a concave edge (a wall
meeting the floor) and mix its two faces; closer ones read the same value, as textures are filtered in steps of 1/256 of a
voxel, and the cell would have no probe. The probe sits where the field's free space begins in front of the point, plus the
offset. Where a surface meets another in a concave corner (an object
resting on a floor), that column's empty cell is nearer the other surface; the column's cell on the solid side, within sᵢ of the
surface, then takes the probe, when the empty cell one step along its normal holds none facing the same way (within
60°). Only the column's solid cell nearest the surface does: one whose next cell along the normal lies no farther
out than its probe (a centre on the surface or behind it) leaves the probe to that cell. So every
surface has a facing probe in each column up to the corner. Probes go only inside the scene's probe volumes
when it has any (boxes that bound the surfaces a camera can see; the field and tracing cover the whole scene). The
clipmap has 1.56 voxels per s₀ (h = 0.64·s₀), so the snapped surfaces are resolved.
Each probe stores rᵢ² = (4·2ⁱ)² octahedral directions. For each direction it traces the interval
[tᵢ, tᵢ₊₁), with tᵢ = l₀(2ⁱ − 1) and l₀ = 1.92·s₀. The top level ends at the scene diagonal; beyond it is the sky.
Every level's grid has at least one cell along each axis, however coarse: a level spaced wider than the scene is high
still holds probes, so the chain of parents reaches the level that sees the sky.
The sky is one colour in every direction or a map (`sky.rs`): a photograph as a cube map, scaled by the scene's `sky` and
turned about the vertical axis. Its sun is taken out of the picture, since the scene's own sun light stands for it. Whatever
reads the map reads the level whose texels are as wide as the cone of directions it stands for: an octahedral texel of r × r
(√(4π)/r), a specular lobe (2.5 α, at least a pixel), a pixel of the background. So nothing about it is noisy, and it is as
steady as the directions are. A scene may show a plain colour behind it instead (`SKY_BACK`); the map lights it all the same.
The merge combines a probe's own interval with radiance from the 8 trilinear parent probes of level i+1
(`linker.rs`) wherever its ray escapes. Irradiance (cosine-weighted about the probe normal, plus L1 SH) is
integrated per probe, each octahedral texel weighted by its solid angle. Lookups at a point weight nearby probes by
trilinear weight, minus probes behind the surface. Of each probe's weight, the share its normal agrees with the
surface's (n·nₚ, squared) takes its cosine irradiance, the rest its L1 SH evaluated at the surface normal with the
kernel (1 + n·d)/4. So the lookup stays a full trilinear interpolation where few probes face the surface, as under
an object resting on another, whose cells' probes face the floor or the room: normalising over the few facing
probes would let whichever has the most weight take over a cell-sized patch. Where the weights sum below 0.1, the
result fades to that L1 SH from the finest levels whose probes on the surface's side cover the point, each level
taking the share their trilinear weight covers. Being on the surface's side here means at most a quarter of the
stack's base spacing s_b behind the surface plane (fading out by three quarters), at every level: walls are at least
s₀ thick (`scene_lib.min_thickness`), so in stack 0 the fallback never reads a probe on a wall's other side, however
coarse the level, and a surface with no probe on its side (the outside of a closed shell, outside every probe volume)
gets no probe light. In the view the near trace stands in for it, as where a surface's own probes are still on the way:
a grid point with no probe on its side at any level traces one ray straight ahead, over two spacings of the stack's top
level, and takes the irradiance there of the probes on this side of the surface it lands on, their L1 SH evaluated at the point's own
normal. Nothing solid lies between, and a surface that faces nothing within that reach stays dark. The specular lobe's radiance beyond its traced interval reads probes by the same test. Grid cells past the scene bounds clamp to the grid's
edge, so surfaces just outside the bounds use the outermost probes.

- **E2, angular discretisation.** Each texel averages a solid angle of about 4π/rᵢ². Small, bright sources
  alias between texels: blocky reflections, shadow banding. A probe's irradiance integrates cosine × radiance
  over its level-0 map, and level 0's 4 × 4 texels are about 50° across: a texel's mean radiance times its centre
  cosine over-counts bright content that sits off-centre (a lit ceiling at grazing angles, the room around a small
  object). So the merge into level 0 weights each parent texel by its solid angle times the cosine about the
  probe's normal, and the irradiance pass weights each level-0 texel by its mean cosine (`texel_cos`). Their product
  is the cosine integral at level 1's 8 × 8 resolution, with no extra rays; world and mover probes share it. It
  brought the cove's energy ratio from 1.14 to 1.07 (relL1 0.179 to 0.138). The texels' own hits keep the 4 × 4
  weighting.
- **E3, spatial interpolation.** Lookups between probes mix probes that see different things. Parallax errors
  and leaks occur across walls, and the probe grid can show. Under a resting object few of a cell's probes face
  the surface below it (or the object's underside); the SH share (above) keeps the lookup a continuous
  interpolation there, smooth but biased toward what probes facing elsewhere see.
- **E4, merge.** Beyond tᵢ₊₁ a probe uses its parents' radiance, measured from positions up to sᵢ₊₁ away. That
  gives parallax (wrong direction or occluder) and visibility error (a parent behind a wall). The merge closes
  the gap between the child's interval end e and each parent's interval start with a seam ray (`cascade.wgsl`);
  a blocked seam replaces that parent's radiance with the occluder's. A parent whose interval start for d lies
  inside solid holds no radiance along d: it is left out and the remaining parents' weights are renormalised (only
  when every parent's start is inside solid does the texel take the occluder its seam meets). A seam inside the
  empty balls around its two ends (|e − Q − d·tᵢ₊₁| ≤ the sum of their radii) needs no trace. The child texel reads
  the parent's 2 × 2 texels, whose rays start at Q + d′·tᵢ₊₁ for their own directions d′, up to a quarter texel off
  d: each is reached from Q + d·tᵢ₊₁ by a second seam (shorter, the angular offset times tᵢ₊₁; none inside the
  empty ball there), blocked ones again taking the occluder's radiance. Without it a parent beside a wall reads the
  far side through the texels whose start the central seam doesn't see. A second seam depends only on the parent
  probe and the child direction, not on the child, so each parent texel's is traced once, in the parent's own pass,
  and stored in its texel (15 bits: clear, or the hit distance in 1/32765 of the seam's length) for all its
  children. It is traced on the static field where the moving objects' distance at the seam's start exceeds the
  static one by 3× the seam's length (along the seam the moving field then stays above the static one, so the trace
  is the static field's); it holds until the probe's slot takes in a new cell. A child reads it where the same holds
  now, and traces the seam itself elsewhere. Against trilinear weights alone, CPU visibility masks and continuous per-parent paths, seams
  give the lowest relL1, gradient error and energy error on the scene set (mean relL1 0.189 against 0.199-0.294)
  at 1.4× the cost of unmasked weights (continuous paths: 3.5-15×).
  The parallax shows along concave edges. Near a ceiling, a wall probe's parents in the cell above lie in solid and
  carry no weight, so the merge reads parents up to a cell lower on the wall. These see more of the lit room and
  less of the ceiling. On test-room-glb the first bounce on the wall 10-60 cm below the ceiling is 15-19% above
  Cycles. The error enters through the top level's merge (1 m spacing): with that level's probes tracing to the
  scene diagonal instead, the band drops to 3-5%. Cornell's wall-ceiling edges show the same error. Continuing the
  child's own ray over the parent's interval for every texel removes part of it, but it costs 20% of the cascade
  passes and moves error elsewhere. A cheaper candidate would do the same only for the share of parents that are
  missing in front of the child's surface plane, flagged per child by the linker: then the extra trace runs only
  near concave edges and probe-volume edges.
- **E5, probe placement bias.** The probe offset and the primary-hit bias move the estimate off the surface
  (contact darkening, light creeping under occluders).

### Probe rings

A level's probes cost rᵢ² = 16·4ⁱ texels each, and a level covering an area A at spacing sᵢ holds A/sᵢ² of them,
so every level costs the same, ∝ A/s₀², when all levels cover the same area. That area cannot be the world: a
4 km plane at s₀ = 6.25 cm is ~4·10⁹ level-0 probes. Nor can coarser levels simply reach farther (level i over
k·sᵢ around the camera): the count per level is then constant and the texels grow 4× per level.

So far surfaces restart the cascade at a coarser spacing (`rings.rs`). Stack j is the whole cascade scaled by 2ʲ:
base spacing s_b = s₀·2ʲ, intervals from l₀·2ʲ, r = 4·2ᵏ at its level k, each level on the plain cascade's lattice.
Lookups read stack j inside its selection box, the camera ± K·s_b. K is the distance, in base cells, at which a
base cell projects to the probe footprint lodPx (`viewer::PROBE_PX`, 6 pixels; the LOD below uses the same
constant): K = H / (lodPx · 2·tan(fov/2)) at view height H, so a stack covers the distances where its base spacing
is the finest the screen can resolve, and the next stack takes over where the screen shrinks it below lodPx. Across the outer quarter of
box j (`rings.rs` BAND; faces beyond the scene bounds are open) every lookup crossfades to stack j+1: irradiance, radiance,
the cached direct light at probe-ray hits, and the viewer's near trace (it traces to the farther of the two stacks'
near distances, counts each hit for each stack whose distance it falls within, and mixes the two stacks' merged
radiance with the band weight). No lookup switches stacks at a box face; the box moves with the camera, so a fixed
point fades between stacks as the camera moves. Within a stack the camera-distance LOD (below) picks the level.
The hits of the viewer's near trace read fewer levels (`READ_NEAR` in lookup.wgsl): in the band each hit reads one of the two
stacks, as many the next one as its weight says, and a level whose probes weigh a hundredth there answers without the
coarser ones, where other reads take a tenth. A pixel averages many hits, which smooths the steps this leaves.
A stack's top level merges into the next stack's top level (the same r, twice the spacing), so the far field keeps
the top level's angular resolution, as in the plain cascade; the last stack's top traces to the scene's diagonal.
Stacks are added until a box reaches across the scene; a scene within K·s₀ is one stack, the plain cascade.

Every level's cells go on past the far sides of the scene bounds until a centre lies beyond them (`snapper.rs` Grid::new).
A cell's probe goes to the surface nearest its centre, so a thin solid that ends at the bounds, such as a table top, has
probes on its end only where a centre lies in front of it. Without them its fine probes' parents lie on its other faces,
and the links to those, through the solid, are blocked.

Each level of a stack stores probes in a window of its cells around the camera: the box, its band and a cell of
trilinear support at level 0, a parent cell wider per level up (every probe's parents are stored), plus two cells of
slack. The window moves by whole cells when the camera is more than two base cells (at least ¾ of its own cell) off
its centre; an axis it spans whole stays put. The cells a move takes in are then snapped, and have no probe until they
are: a lookup where a level has no probe falls back to the coarser levels, up its stack and on through the next
stacks' top levels, whose last holds the scene.

The GPU places the probes (place.wgsl), in the frame the windows move: after the clipmap's bricks and before any pass reads
a probe. The CPU moves the windows (rings.rs) and hands over the boxes of cells that entered. A cell that entered gives
up what its page held before, then walks the field from its centre to the nearest surface; one with a surface within
reach waits for a slot.
Each level's slots are one pool shared by all stacks, a cache over those cells. Cells and slots are ranked: the coarsest
stack's come first, whatever the view; then those in view, the larger the cell looks; then the others, the nearer to the
view. Counts by rank give the rank at which the slots run out. Slots past it are freed, and the
waiting cells before it get the free ones, the lowest ranks first. They get them 4096 at a time, each time a submission of its own, as
many a frame as the GPU gets through; the others wait for a later frame. The first lit frame comes once the first placement is done. So what lies farthest out of view gives way first, and the last stack always has
all its probes. The ranks are taken anew when cells enter a window and when the camera turns. A cell without a slot is marked, and lookups there fall
back to the coarser levels. Slots that changed, and the probes whose parents did, then get their links anew, and a new
slot's light starts empty; the schedule (below) updates those first.
Each (stack, level) pair thus holds about (2K)² × surface density
probes with the same texel count, so probe memory, the probe count the scheduler walks and the cascade passes grow
with the number of stacks, log₂(scene size / K·s₀), not with the scene's area.

**The light a start has.** A scene may have the settled light of its coarsest probes stored (light.rs): of as many spacings,
coarsest first, as have at most 16000 cells together around the scene's camera. It is kept by spacing and cell, 7 bytes each: the
integral of the probe's radiance over directions (rgb9e5), and that integral's first moment over its luminance, one for all
channels (3 × 8 bits). Where several stacks have a cell, the brightest is kept: a probe that is only a parent, or isn't kept
up to date, misses light. Until the probes have reached a first camera, each starts with its cell's light, else with its
parents' by its link weights, in place of none; the first frames' rays read it at their hits. Every probe is traced as
without it, so the light settles to the same, and a wrong value costs time only. The file is named by a hash of the
glTF file and the scene's probe settings and starts with that name; one of another name is ignored, and with the lights, the
bounce or the movers off none is read. On the web nothing waits for it: a start that comes before the file has none.

Memory bounds the LOD range. The radiance, the near-field tiles and the need stamps with the cell index are each one
storage binding, at most WebGPU's default `max_storage_buffer_binding_size` (128 MB) on every device. (The device
has the adapter's buffer sizes, which only the buffers sized by the output resolution use: the view scratch of a
2560x1600 output is 320 MB.)
Where the windows of that K would exceed it (dense geometry over a box much wider than the camera's height: the
city), K is the largest on the grid K₀·2^(−n/64) whose bindings all fit: each stack hands over to the next nearer the
camera, so only those scenes read coarser probes at the far end of each box. The search (rings.rs `RingSet::sized`)
shrinks K by the square root of the excess (slots grow with the box's area) on estimates of the levels' probes: the field
at a block's centre bounds how near any of its cells comes to a surface, which leaves out most of a window; of the
cells left, an estimate snaps at most 2048 a level while K is far off, then at most 32768 to bracket the largest
fit and bisect to it. The estimates set the slots, so what fits by them fits, and a K far too wide is never
placed. The first placement takes the probes the estimates snapped and snaps the rest. An estimate too low by a few
percent costs slots of the 25% spare, not memory. For a scene as it opens the web
page has K and the slots stored with the scene's fields (src/stored.rs), named by a hash of what the search reads; any
other camera or setting searches.

Every level is stored all round the camera, in view or not: what a turn or a step back brings into view has its fine light
already, and rays that leave the view read the same levels there as in view. Out of view a stack's levels 0 and 1, the ones
that mostly pixels read, cost less: their cells there are placed last, and the probes of them that nothing visible reads
update a quarter as often (Scheduling, below). A lookup or a
merge that finds no probe of a level at a point takes the next level of the stack up, the same fallback as at a
window's edge. Cells that enter are new slots like any
other (below): every slice is due, so they trace and merge their parents in the frame they enter.

Each level keeps a fixed pool of probe slots (1.25× its first fill, 16 spare at least for each stack), and each window a toroidal cell index
(world cell a at a mod dims, offset per level in the shaders), so a move frees the slots of the cells that left and
snaps the cells that entered (a cell's probe
depends only on the geometry at it and at its neighbour along the normal). Nothing is reordered and no radiance moves.
A probe whose parents change, because one took a slot or gave it up, or got its first light, runs whole again, and so do the
probes that merge it: a neighbour with other parents would else differ from it until the sweep has passed both. A merge takes only
parents that have run in their slot: the light a scene starts with is irradiance, and their radiance is not theirs until then.
Where a probe's parents are all still to come (without a slot: the links say so), it waits for one with its first update; one that has light goes on within its rays' reach. A cell counts as to come only while
its level has a slot left for it in the order the slots are given in; past that it is no parent, and the others around the child share its weight. Where there are none and none will
come (no surface in the parent level's cells around it, outside that level's window, or no slot for any), the probe merges into none: its rays go on to where the last
stack's top's end, and what they hit is lit by the finest level that has probes there. A moving object past its level's reach changes it with its next turn in the sweep.
The start light is stored for the cells of the coarsest spacings only. A finer probe is not given any from them: it waits for its first update like any other, and lookups
read the coarser probes in its place, by the side and the normal of the surface they light. The first probes of a scene are new ones too.

A probe's light can miss some: that of its parents without a slot or without light, and what the others miss of theirs, up to the last
stack's top, by their link weights. Each slice keeps its own share (cascade.wgsl `miss_now`), as its probe's slices update at different times: a merge
weighs a parent by what it misses in the texel's directions, and what reads all directions at once by the slice that misses most (lookup.wgsl `probe_miss`).
While more parents are missing than when a slice's share was taken, what it holds stands in for those that went: with a share b stored and a there now, its light from
beyond its rays' reach is (a · the parents' + (b − a) · what it holds) / b. Each update replaces a part, so a still scene ends at the light of the parents left; without any it keeps what it holds.
A texel that holds light from within its own ray's reach, a hit's or an emitter's, has a bit that says so beside its seam code: when its ray meets nothing any more, none of that stands in for the parents. Where the next level has no probes around it and none to come, nothing is missing: the probe's own rays go on.
Merges, rays and the eye weigh it by what is left (`probe_in`), and its level covers as much less, so the coarser levels give the rest.

What the eye sees of a new probe fades in with the light of its updates (`probe_in`): the pixel's irradiance, its
near trace's merged light, the reflections, and the light of the surfaces both traces hit. A slot that takes in a new
probe is marked as without light (the last word of its cosine irradiance, which also marks buried probes), and no lookup
reads it, the solver's own included, until its first update: that traces the whole probe, all its slices in one frame,
and writes in the mark's place how much of its light is missing, and that all of it was so far (so a parent that arrives later comes in the same way). A probe that stops being buried arrives then too; one that has light
already, the scene's stored start light, arrives as its slot is reset. A probe that is a share r of the way in weighs r times as much as it will against the other
probes of its level, and the level covers twice the weighted mean of those shares of what it will cover, at most all of it (so a
cell with old probes among the new needs no coarser level, and reads none), so the picture
goes over from what the coarser levels, or the neighbours that were there, showed. Where no other probe is there, the
new one counts in full at once: the fallback divides by what it found. Once all its light is in, the factor is exactly 1. The solver's own
rays and merges take what there is of a probe's light at once, without the fade, so the light it settles to does not depend on when probes arrived. Not faded: probes that go,
shadow factors a new probe gets later than its light, and changes of the
distance field.
A probe that has light goes over to each update's light in the time that update took to come (common.wgsl `ease_at`): beside
its new sums it keeps what was shown when they came, and the eye reads between the two, so light that changes moves
instead of stepping at the updates' pace. The solver's reads take the new sums.
Cells enter outside every box a lookup reads, and new slots count as newly active probes, which the scheduler
always updates: they trace their own interval and merge their parents' radiance before the camera comes close
enough to read them.

Level entries are numbered stack · levels + level. Global probes are the levels' slots, one level after the other, level 0 first (its probes
carry the light visibility cache, and the irradiance pass), the others after
(near-field tiles). A probe's position holds its entry (g_pn w). Probes of stack j > 0 deep inside box j − 1 (past its band and two cells) update only as linker
parents, but for its top level's: where a finer level has no probe, lookups fall back to the coarser stacks' tops. Every level merges into the next level of its stack; a stack's top level merges into the next stack's top
level (`rings::parent_entry`: the same directions at twice the spacing, so one parent texel per child texel), whose
window covers it. Only the last stack's top level traces to the scene diagonal. The specular lobe's levels run up to
its stack's top; a lobe narrower than that traces its cone to the end of the ray. Mover probes merge into stack 0,
their top level into the world level of twice its spacing.
With RINGS=0 a scene whose level-0 grid fits 2²⁴ cells is one fixed stack over its bounds, for identity checks.

## Near field (per pixel)

Probes are too coarse for contact lighting. The pixel is cascade level −1: it covers [0, t_k), where k is the
lowest level active at the pixel (at least 1), and merges with level k beyond. Its irradiance is

    E = U + (π/N) Σ_hits (L_hit − L_k(d))

U is the cosine irradiance of level k's merged radiance as if every ray missed: each level-k probe stores it about
its own normal, scaled to the pixel normal by the ratio of its L1-SH irradiance there and at its own normal, with
the probe weights of the irradiance lookup. Each of the N cosine rays that hits within t_k replaces the merged
radiance in its direction with the hit's, so one interval partition is counted once. A ray is a cone as wide as its share of
the hemisphere and counts by the share of it that is covered, found as a light's soft shadow is: what it meets fades in and
out, where a ray that only hits or misses would draw the edge of a small bright thing as steps. The limits of its
march's steps grow with t_k (`g_sh_u`), so it takes about as many samples at a far point, whose t_k is metres, as at a near one. The merged radiance the hits
remove is capped at U: they sample part of the hemisphere U integrates, and where the probes' normals differ from the
pixel's (a corner) U's L1-SH transfer can read below the hits' texels. Where the level-k probes facing the pixel carry
under a tenth of the trilinear weight of the cell's probes (an outward face whose cell's probes all face elsewhere,
a contact cell whose probes sit under an object), U and the hits' merged radiance fade to the probes in front of
the surface, by trilinear weight; with none
there (a face over open space) the radiance beyond t_k is 0. A cell can reach through a wall into the next room. So where
a point's rays hit something, a level-k probe loses its weight if the distance field at any of three points on
the straight way to it (a quarter, half and three quarters) lies inside a solid, deeper than half the size of the field's
cells at the point; in full where a quarter of the rays' light is covered, and in proportion below that. A wall thinner than the
gaps between these points, or than about a cell of the field, can still be missed. A hit is shaded with the material of the surface the ray
meets, as a specular hit is (`hit_id`, below): in the gap under a resting object, narrower than a voxel, the field's
nearest-voxel material switches between the object's and the floor's in voxel-sized blocks, which the hits would
carry into the contact shadow as tinted patches. Along the edge of a face that glows, the voxels hold its
material beside the plain sides of the same solid too. Where all of a material's glow faces one way and closes a solid off (a lamp's
underside: `TriMesh::find_facing`), no ray that meets it from behind takes its emission (`glow_faces`). Rays start where the distance field is at least twice
the hit tolerance: at a concave edge the offset pixel can lie closer than that to the other face. Where it lies inside
another solid, the gap between the two is narrower than the offset (half a voxel), and neither the field nor the probes
resolve the light in it: E is scaled by 1 − o·min(d / b, 1), with d the point's depth in the solid, b the offset and o =
max(−∇d·n, 0) how squarely the solid faces the surface. So it falls to 0 where the two touch, and a wall beside the
surface (o = 0) leaves it as it is. The solver traces [0, start) for coarse probes too (Coarse probes' near fields, below). The rays run
before the view pass, from this frame's G-buffer, whatever moves, at the pixels of a grid of stride
s = c·max(2, √(pixels / 256,000)) (c, setting `contactDetail`: high, the default, 1; medium 1.5), so at no more than a
fixed number of points per frame whatever the resolution. Nothing in it changes from frame to
frame, so a still view's contact term is the same every frame. The points repeat 9 ray patterns over 3×3 tiles, together a
stratified set of 9 times the rays. Each point reads the level-k probes (U and the L_k its hits remove) not at its own
place but up to half a cell away along the surface, each pattern at its own offset, or as far as a ray along the surface
gets, so not past a wall. Normalised over the few probes that face the surface, the trilinear weights jump from cell to
cell, and on the face between two cells they leave everything to the probes in that face, however little those face
the surface: read in one place, that is a line along every such face on a small object, in the colour of what is
beside it. The 9 offsets stratify a cell's extent, so their mean reads the probes through the weights spread over a cell.

`near_filter_main` averages E over the points around each point by a tent 3 points wide each way (weights 1, 2, 3, 2, 1
along each axis), and a pixel interpolates the 4 filtered points around it. A pattern comes back every third point, so
under a tent of that width it is interpolated linearly and all patterns weigh alike everywhere: neither a pattern nor
its places show. A narrower box that also weighs them alike holds each pattern's value over two points of every three
and shows a contact shadow's edge as steps. Only the points on the same surface count (within its tangent
plane, however far along it: seen at a flat angle neighbouring points lie far apart; fading out to nothing at normals
37° apart), and each by the share of its trilinear weight whose probes
face the surface plus 0.05, so that a contact shadow whose points have no such probes blends into the light beside it; a point without probes on the surface's side adds nothing to E and lowers its coverage (E9). Where no point is on the pixel's surface, a part narrower than the grid, it takes the nearest within
t_k that faces its way (normals within 60°), and where there is none the probes' irradiance.

E is the frame's own: every pattern's part is in each pixel's average, so nothing is left for a history to average, and
a contact shadow neither trails what casts it nor lags the light.

- **E6, estimator noise.** The contact term is an average over 9 N fixed directions (36 at the default 4 rays per point):
  the edge of a near occluder's shadow has that many faint steps, each a ramp 6 s pixels wide. Beside an edge, where some of the tent's points lie on
  another surface, the patterns no longer weigh alike and a trace of the 3 s pixel tile can show.
- **E6b, contact blur.** The tent and the interpolation spread the estimate over up to 6 s pixels of its surface (a
  standard deviation of 1.2 s): a contact shadow is that much
  wider, and lighter at its line, than the traced one (s = 2 at 1280×800; medium: 3).

### Coarse probes' near fields

A level-i probe's merged radiance covers [start_i, ∞). Lookups that read level i for all light (hits, pixels beyond the
finer level) need [0, start_i) as well: `near_field.wgsl` traces 8 × 8 octahedral directions over it and stores each
hit's radiance, and nothing where a ray misses. The probe's integration (`near_irr.wgsl`, one workgroup per probe)
takes a hit's radiance from that tile and a miss's from the probe's merged radiance in the same solid angle.

The two run on different terms. A probe integrates in the frame any of its slices changes (the GPU queues it as the
slice runs), so light from beyond start is never late. Its rays are traced only to keep the hits current: near fields
take at most a quarter of the frame's fixed work (`schedule.wgsl` NEAR_SHARE; at high 512 of them), whatever the scene. A new probe's traces with its first update,
as part of that update's work. The quarter is for the probes whose near field is out of date, because
their light or that around them changed since its last trace or because a moving object reached it: each is due 4 frames
after its last trace at the earliest, and the rest do not trace. A probe's light changed when one of its slices did, or
when its near field's hits changed what it integrates to (by the same limit). Each such mark goes
on to the changed probe's parents, a level a frame, and to every coarse probe that shares one
with it: the probes whose near fields read it. When more are due than fit, those overdue by the most of their own
periods go first and the others wait.

## Small glowing solids

A probe's rays land .3 to .6 m apart (for a level-0 spacing of .2 m) whatever the level: a texel is as wide as its interval is
far. A glowing thing smaller than that is met by one ray of one probe, which then takes the whole texel for it, and by none of the
next probe's. So the light of small glowing solids is found from their shape (`scenes/emitters.rs`, `hit.wgsl`): closed surfaces,
still or on a moving object, that glow all over with one material without a texture, each described by the box around it and cut into at most 8
patches of 1.5 level-0 spacings. A larger one is met by enough rays. A hit's material tells whether its glow is theirs, so
all of a material's glow has to qualify. No ray of
a probe or of the near trace takes their emission; the reflection cone's do, for it shows their shape.

They are records in the table of lights (`lights.rs`), which the shaders read behind the materials: centre, half axes, material.
Each keeps its number, and the CPU writes a record again when it changes, so one on a moving object is in the world's frame like
the rest. A material's row tells whose its glow is: its own, the glowing solids' or the direct lights'.

- **A probe's texel** (`emit_texel`) gets a patch's solid angle over its own, times the patch's radiance. The solid angle is
  that of the outline of the patch's box as seen from the probe, times the share of it the solid fills: all for a
  box, an ellipsoid's outline for a ball, and between the two by the solid's surface over its box's (`emit_fill`). It goes to the four texels around the patch's
  direction by bilinear weights, so as the probe's place changes the light moves smoothly between them and none is lost. One ray to the patch
  finds whether it is seen.
- **A near-field point** (`emit_near`) adds the irradiance of the boxes' faces in closed form (Lambert's, as for the
  rectangle lights), each patch in soft shadow. A pass of its own does it (`near_emit_main`), which runs only in scenes that have such
  solids; all scenes share one set of shaders.

A patch belongs to the interval its distance lies in. The intervals share it across half the distance of each boundary, by weights that
sum to 1, so neither a probe nor a pixel drops it at once.

When something moves, the probes update the texels whose rays can meet it (Moving objects). An emitter's light also goes to texels whose
rays miss it: where an object that holds one moves, the texels within one of its directions update as well, and where any object
moves between a probe and an emitter that stands still, those around the emitter's direction (`schedule.wgsl` `reach`).

- **E14, small glowing solids.** Their light at the probes is as blurred in direction as the texels, and a shadow of theirs beyond the
  near field as wide as the probes' spacing. A reflection beyond the cone's interval shows them two texels wide. Behind an emitter on a moving object that itself
  stands still, the shadow of another moving object follows at the sweep's pace.

## Moving objects

Movers carry their own level-0 probes in the object's frame (`movers.rs`; the web page has them stored with the scene's
fields, src/stored.rs). Their intervals run up to the start of
the world level they merge into, and they are re-linked to world parents every frame: only the parents the probe
sees, and a probe that sees none traces its rays to the end of the world's last interval rather than read light from
the other side of a wall or of the mover itself. A probe that lies inside another solid (a sliding door's back face
where it overlaps the wall, a box's underside on the floor) is buried: its rays would start inside that solid, so
neither lookups nor the mover's finer levels read it. Out in the open again it has no light until its next update, and none is not black: until then
lookups and the finer levels take their other probes, and where a pixel has none the world's. A probe whose parents all have none merges
the world's probes of the same level in their place, as the top level always does, so its first update gives it its light without waiting for the levels above, which update more rarely. So with world probes inside a moving object (a closed door
over the floor's probes) or inside static solid (snapped where a partition's end runs into a wall): lookups skip them, decided each time the probe integrates. A mover that reflects nothing
(every material black, such as a moving sphere light) gets no probes: its radiance is its emission.

A point on a mover finds the mover, and so its probes, by the material id that the distance field gives there. A mover's
whole field has one id, its first material's, and no other mover's or skinned body's is the same: a mover that shares
its first material with one before it, or with a body, gets a copy of the material under an id of its own when the scene
loads (`gltf_scene.rs` `own_materials`), so the lookup needs no test of place.

A mover is read, by pixels and by ray hits on it, at one level: L, the world level whose range R·2ᴸ (Scheduling and
time, for the mover's level-0 spacing) reaches the mover's bounding sphere, at most its top level. That is the
spacing the world serves at that distance. Its levels below L are neither traced nor read; level L's rays start at the
probe, the others' at their interval. Level j ≥ L updates every 2^(max(j, L) + z) frames. z is 0 for a mover whose
probes a pixel read lately, 1 where only ray hits did, and 3 where nothing did (a mover behind a wall stays near
current, for when it comes into view): lookups stamp the mover they read, and the stamps come back with the world
probes'. Then z grows for all movers together until the texels they trace in a frame fit a 16th of the high quality's
GI budget, whatever the quality (`MOVER_TEXELS`), so their cost has a ceiling however many there are. Levels a mover
comes to be read at finer than those it kept current are brought in at once.

A frame visits only what is due. The renderer lists the due texels as runs of workgroups (`due_run`), the cascade is
dispatched for those, and a probe whose texels wait keeps its irradiance. The radiance is in two halves, one read while
the other is written, so the runs of the frame before come again as copies: after them both halves hold every texel's
last update. The halves swap only when the passes ran.

The clipmap holds the rigid movers too, apart from the static instances (`clip_movers.rs`): the bricks within the
distance cap of a mover's box have slots in a pool of the movers' own, and a brick no mover comes that near bounds
their distance by the cap. When a mover moves, the CPU lists the bricks it is near now, and one compute dispatch writes
their distances from the movers' fields straight into the pool (RGBA8, a format WebGPU lets shaders write), so a frame
costs one command however many bricks change; bricks whose movers all stand still keep theirs. The pool's 8192 slots
bound that cost: they go in the brick cache's order, and a brick left without
one takes the next coarser level. A voxel holds one distance, the nearest mover's, so the moving lamps are not in the
pool: they would hide the distance to a body behind them, and with it that body's shade. Shadow rays leave the lamps
out, the other rays read them as the spheres they are.
A shell thinner than a clipmap voxel's diagonal (a robot's 9 mm body, which its own field holds as a slab of 20 mm) can
fall between the pool's samples, and light through it. So where a pixel's shadow march reads the pool within two voxels
of a rigid mover, it takes the distance from the own fields of the thin shells the point is beside (`mover_fine`). Those
are the movers whose field holds a back shell in voxels at most half the clipmap's (`MeshMover` `fine`): a solid mover, or
one so large that its field is no finer, gains nothing and costs nothing. The probes' shadow factors and the ray hits read
the pool alone, so the light they gather in a thin mover's shade keeps what the gaps let through.

**Skinned meshes** (glTF skins, `skin.rs`) are drawn from their own triangles: the raster pass skins them in the vertex
stage (`raster.wgsl` `vs_skin`), each vertex Σ wⱼ Mⱼ v with Mⱼ the joint's world transform from the animation times its
inverse bind matrix (a rigid mesh hanging from a joint, such as a helmet, is drawn with them, every vertex on that joint
with weight 1), so the G-buffer has the exact skinned surface, and its pixels are shaded like any surface's. To every
ray they are bodies of bones. For each joint that moves some vertices most, a rectangle grown by a radius (a capsule for
a limb, a plate with round edges for a flat part) is fitted at load to points spread evenly over their surface at rest
that show from outside (`Outside`: near the front of a depth map along one of 26 directions; a core inside a shell takes
no thickness from it): along their principal axes, of a few lengths, widths and thicknesses the ones that hold the most,
drawn in until it lies inside the skin (a surface point inside its own bone would lie in its shadow) and carried on past
a joint for as long as it stays there. Joints that hang from one another are of one body, so a mesh of several animals
is several (the largest eight). A body holds at most 24 bones: of more, the smallest at an end join the bone they hang
from, as fingers the hand (whose shape is the larger of the fits with and without them). A body is one more mover in the
clipmap: the composite takes the least distance over its bones, at the joints' poses of the frame. Shadow rays, the near
trace, probe rays and reflections meet it there; a hit has the material of most of its vertices, or, on a body of
several materials, one of the bone's own (`skin.rs` `materials`): the area means of its surface's colours, roughness,
metal and coat, each on its own (the coat's roughness by its coat too), and an emission that sends off the bone's
shape the power of the surface's glowing parts, so a coloured limb tints what it is near and a glowing strip lights
it. The glow faces the way the strips do (`glow`): a point of the shape with normal n
sends a share (1 + g·n) / (1 + g·m) of it, with g = M⁻¹(p − m), at most 1 long, where p is the strips' mean normal by the
light they send and m and M the means of n and n nᵀ over the shape: never less than nothing, the same in all, and even
where strips go all round. A hit reads the world's probes, their irradiance and their
shadow factors. When it moves, the shadow factors it reaches update at once, and probes meet it in their turns: a body's
many poses would double the search for the rays that reach a moving object (`mark_moved`), and every other mover's light
would wait for it. A lookup skips a probe that a body holds in this frame (`body_holds`), whatever the probe's last
update said.

- **E12, bones for skins.** The rays meet the bones, a little inside the skin and without its detail: a shadow is
  narrower by about a tenth of the limb, and creases, fingers and cloth that no joint moves have no shadow of their
  own. A body has no probes: its pixels read the world's.
- **E12b, a body's glow on itself.** Rays meet a bone's glow spread over its shape, and a point on a bone cannot see that
  bone, so a strip does not light the shell beside it. The world's probes stand too far apart to hold a glow a few
  centimetres wide: the brightest third of a robot's teal parts gets .38 (zoo 3.2) and .63 (character) of the reference's light.
- **E12c, blotches beside small glowing bones.** The near trace's directions are fixed, so a small bright bone, such as a
  shin with a lamp, is met from some surface points and missed from their neighbours. The floor beside the robot's feet
  (zoo 3.2) shows faint patches, 2 % of its brightness on average and a tenth at most, that keep their place while the
  feet stand.

## Scheduling and time

A level of spacing s₀·2ᴸ (in any ring stack) is active within camera range R·2ᴸ (`schedule.wgsl`). R is where the level-0
spacing s₀ projects to `lodPx` pixels (6): R = s₀·H / (lodPx · 2·tan(fov/2)), so each level covers the same
screen footprint at any scene scale or resolution.

The active probes update by a sweep of 16 steps, all at one pace but the probes of a stack's two finest levels that
nothing visible reads (mostly those out of view), which take part in one sweep of four, two cells of every 2³ in each. A
step traces one texel of every 4 × 4 block of every active probe's map (4ⁱ texels of a level-i probe), an entry after
the entry it merges into. The maps are taken along a Z curve, so a block is one direction of the map two levels finer, and the 1 in 16
is that, not a setting: at every level a step looks once into each part of what the probe sees that the level two below tells apart. At
level 0 a step is one of its 16 directions. So a step finds most of what changed, and what it finds runs next, whole. Probes next to each other
are refreshed in the same directions within a few frames, so they hardly differ in age. A probe that comes to be read
updates whole, ahead of the sweep. A frame runs at most 4
steps; where its work holds less, it stops at a probe, and the next frame goes on from there.

What was found to have changed runs in slices of a probe's directions: at most 64 each, at least 2ⁱ slices per
level-i probe.
A slice whose luminance changed (by more than 0.2% of its own or of
its probe's mean slice, in one update or by drift since it last changed) is refreshed again, whether or not a visible pixel reads it (bounce light
building through probes no pixel reads reaches the ones that are read). What the probes it reads changed by counts by what it did to the slice's own light:
each bounce keeps a part of the last, so a change ends where nobody could see it. A new probe's slices run a second time, as what they read may have been new too. Of a slice the sweep traced some texels of, their change counts as the slice's. The GPU
decides this as the slice runs, and a still scene queues nothing. A waiting slice has a size: the change it still has to follow, relative to
its light, by doublings from the 0.2 % on. For a slice traced in part that is the change found; for one traced whole, what
it may move by in the next 4 frames at the pace it changed since its last update. The largest run first and of one size those of probes a pixel
reads; of the last size that fits only in part each run (rings.rs `runs`) gets the same part; the others wait on. The waiting slices are bits, one mask per size (`waits.wgsl`): a node holds 1024 slices of one level with the
number that wait under each size, so choosing looks at the nodes alone, and only the masks of sizes that run are read. Every fourth slice shares a node, and a node has its turn
every 4 frames. A moving object updates what it reaches in
the frame it moves: its bounds at the last frame's pose and at this one's mark the runs of 8 texels of every active probe (but the finest levels' unread ones) with a
ray that passes through them within its interval (tested exactly, after a cone test per run), and make the near field of a probe
whose interval start encloses part of them out of date. The probes around each pose are found down the tree of blocks (below), so the cost follows what the object reaches. The seams a texel traces at its interval's ends are a probe spacing long; an
object there reaches the texel through the change rule, as a parent's change does. The marked runs wait before every found change, out of turn, and
update without the rest of the slice; a run counts as changed against the same limit as a slice. A changed run queues
its slice as a changed slice does, so the texels the object reached trace again within the 4-frame
deadline, their hits shaded by the irradiance the move has fed since: the object's light arrives in their second
bounce with no pass of its own. The probes that merge those, and read them at their hits, follow by the change rule. A
slice updates on its turn and by the sweep only: its
trace is deterministic, so refreshing unchanged inputs would repeat its last result.

The probe updates do a fixed amount of work per frame, counted in cascade texels (`giQuality`: 2^17 at high, 3·2^15 at medium, 2^16 at low), whatever the scene, the
camera or the time a frame takes; a near field counts as its 64 rays. Every kind of update is taken from it, and every kind can be cut to what is left:
- The coarse probes' near fields that are due, up to a quarter of the frame (Coarse probes' near fields). The halves below are of what they leave.
- The sweeps get half, as far as they can use it (all their directions in 4 frames): they find what changed.
- What follows changes gets the other half: the probes of new cells, and the slices that wait. Whatever one half doesn't use goes to the other.
- New cells' probes run whole, their near fields included, and have half of that half, or what the waiting slices leave. Those that something visible
  reads go before the others, and of each the coarse levels first: a finer level's run once no coarser one waits, since they merge what those find
  (a probe's read mark goes on to its parents, so those are among the read ones). One runs at least. Until its first update a probe is none to the lookups (or shows the
  start light it came with) and to the merges (cascade.wgsl `has_light`), and nothing else updates it.
- The waiting slices are those found changed, those a moving object reaches, which come before all others, and all slices of a probe whose links changed, whose
  parent started after it, or that something reads again after the sweeps passed it by.
- Of the sweeps' work two
  thirds go to the one over the probes that
  something visible reads (a pixel, or a hit of a probe a pixel reads, and their merge parents), as far as it can use them, or those probes' part of all the texels if that is more, and the rest to the one over the others: the read ones are few beside what the rings hold all round the
  camera, so what is on the screen follows the light soon even at `giQuality` low. They pass the
  waiting probes too, so waiting never stops a probe's light.

The GPU chooses them itself, each frame, from the slots, links, marks and changes as it has them (`schedule.wgsl`, `schedule.rs`); nothing is read
back, and the CPU gives it only the camera, the poses of what moved and the frame's work.

What a probe is due for is worked out only where it may have changed. Each level entry's window is cut into blocks of 4³ cells, aligned to
the world; 4³ blocks make a node, 4³ nodes a top (`blocks.wgsl`). Each block, node and top keeps, per kind of change, the newest frame in
which one happened in it: a cell got a probe, a probe is read again or started, its parents are others or started. Whoever makes
the change marks the block and what is above it, and the changes a probe passes on mark the blocks of its parents, or of the
probes that merge it. The schedule starts at the tops and goes down only into what has a mark newer than its last look. What changes with time alone (marks run out after 16 frames and more, the camera moves away), and that light changed
around a probe's parents, is found by turns: every node that holds a probe is looked at once in 8 frames. A coarse probe whose own light changed has its near field's bit set at
once, without a look. Each moving object goes down the same tree by itself, to the nodes, blocks and probes it reaches. A mark made after the look of a frame counts in the next.

Per level it keeps a bit per probe for each
kind of update, from frame to frame, and the number of bits per node of 1024 probes; one thread shares the work out from those numbers and finds by them
the probes where a sweep starts and ends; then a thread per 32 probes writes the lists. The dispatches of the cascades, the near fields and
the irradiance take their sizes from those lists. The frame that is the first, or in which the bounce or the lights are switched, updates every probe instead.

All of a frame's updates, of every level entry, run as
one range of workgroups through five kernels, because a pass lasts until its slowest ray is done: one pass over all levels
takes little longer than one over the longest rays. Only the sum over a texel's parents needs the levels in order, so
- the trace runs on the whole range: each texel's interval, and which of its seams need a march (most end inside the empty
  balls at their ends), which it lists;
- the marches run on the listed seams. A texel needs from none to 40, of 1 to 192 steps, so threads that each marched a
  texel's seams would mostly wait for the longest of their group (in city four fifths of the steps paid for). Instead a
  thread takes every Tth seam of the list, about 16 of them, and every 4 steps goes on to its next one if its march has
  ended. The list has room for a million, two per ray traced at once, which only a load or a jump of the camera
  exceeds; a texel whose seams don't fit marches them in the next kernel, with the same result;
- the texels with listed seams take the results: which parent texels their merge reaches, stored as bits, and their one
  hit to shade;
- the shading runs on all listed hits, one per invocation: direct light from the visibility cache (the lights whose
  cached factor is not 0), bounce from the probes' irradiance of the last frame;
- the merge runs in dependency waves, top-down, a run after those it merges into (rings.rs `runs`: each level of all stacks together, but
  the stacks' tops, which merge into each other, one by one): it adds the parents' texels to
  the texel's own, blends into the history and accounts the slices' changes, with no field reads.
Bounces arrive one per frame.

A full update, which lights a scene at its start, is cut into steps, and each step is a submission of its own, so that no
job holds the GPU for long on any device: first the probes' shadow factors, 2^16 marches a step, then the cascades, 2^14
texels a step, each through the five kernels, parents' texels first, then the near fields and the irradiance. A frame takes as
many steps as the measured time of the last ones lets it, from one on (`Pace`, clip_fill.rs), and none while the GPU is
still at the last frame's. Until the last step is done the view shows the start light. The field's bricks are composited in parts
the same way.

- **E7, temporal lag.** After a change, stale probes delay convergence. The step response is
  measured with `--ghost` and `tools/converge.py`.

## Antialiasing

A pixel's value is the radiance averaged over its area. One primary ray per pixel point-samples
that average, so geometric edges and small highlights alias. Temporal antialiasing (`taa.rs`, `taa.wgsl`) spreads the
samples over frames. It is Bevy's (`bevy_anti_alias`), as a compute pass. Frame n's primary rays pass through one of 8
offsets from their pixel centres (Halton(2, 3) − ½), in the exact SDF trace and in the raster G-buffer alike, and the
shaded samples s, with the lens glare added, are resolved into the displayed image:

    C_n(x) = clip(C_{n-1}(x + m)) · (1 − a) + T(s_n(x)) · a,   T(c) = c·e / (1 + max(c·e)),   a = clamp(1 / k, .015, .1)

The blend and the history are in the reversible tonemap T (e: the exposure), so one very bright sample can't outweigh
the others at an edge; the result goes back through T⁻¹ to the image's own tonemap. An edge between surfaces of very
different brightness so settles darker than its average radiance. k, the confidence in the history, grows by 10 a frame
while the pixel's motion is under .01 pixels and is 1 while it moves: a moving pixel averages about 10 frames, a still
one about 67.

The motion m is that of the nearest surface among the pixel and the four 2 pixels off its corners, so an edge's
history follows the foreground. It has two parts. The camera's is the surface point, rebuilt from the sample's distance,
projected into the last frame's image (`camera.wgsl`); it is exactly 0 while the camera rests. The surface's own is a
target of the raster G-buffer (two half floats, in pixels): movers and skinned bodies write how far each point moved
in the last camera's image between the last frame's pose or joint matrices and this one's (`raster.wgsl` `moving`).
Static triangles are drawn first and don't write it, so it costs them only its clear. The exact SDF trace (the furnace)
has the camera's part alone.

The history is read with a 5-sample Catmull-Rom filter (exact at texel centres: a still camera doesn't blur) and clipped
to the mean ± 1 standard deviation of the frame's own 3×3 neighbourhood, in YCoCg of T, toward its centre. So history
only ever moves toward what the current frame shows nearby; a disocclusion or a change in lighting
replaces it at once instead of ghosting. It is not rejected by depth: at an edge the jittered sample
alternates between the two surfaces, so a depth test would restart exactly the pixels that need the average. History from
outside the image is dropped. The history holds half floats, each result rounded to the nearest: a blend that would move
a pixel by less than half a step leaves it, so a still pixel can rest up to 33 steps (.016 of T's range near white)
from its average.

**Motion blur** (`motion_blur.rs`, `motion_blur.wgsl`; the reconstruction filter of Bevy's branch
`motion-blur-reconstruction-filter`, after McGuire et al. 2012 and Guertin et al. 2014) runs on the resolved image,
before its tonemap, in frames where the camera or an object moved; in the others, and in the first one after the camera
jumps (to a preset, or where its clip starts over), TAA writes the output itself. Each pixel's motion is TAA's, both
parts, of the pixel's own surface; the shutter is open for half a frame, centred on it, and a blur reaches at most 5% of
the image's width to each side. A mover that a clip puts elsewhere by starting over has no motion in that frame. The
motion of the last frames bends the path of what turns. The fastest motion of each 16×16 tile is spread over the tiles
its blur reaches, twice: the second time for motions across the first. At half resolution each pixel then gathers along
the fastest motion nearby and along its own, weighting each sample by whether its path crosses the pixel and by which of
the two is in front; the result is averaged along the blur and laid over the full image, whose still pixels keep their
detail. The sample pattern is the same in every frame.

**Shot balls** (`orb.rs`, `orb.wgsl`): a glowing ball shot from the camera falls, bounces off the scene's static
distance field and is gone after 5 s; up to four fly at once, and another shot takes the place of the oldest. Their
colours take turns, all of the same luminance. Each is one more sphere light of the frame, lit and shadowed as the
others, in the place the table of lights keeps for it its whole flight. A pass draws the balls over the view pass's samples where the
G-buffer has nothing in front of them, and writes their motion. Reflections don't show them, they throw no shadow and
they pass through each other and through moving objects.

TAA is antialiasing only. The GI estimate feeds it already denoised and fixed in time: probes are per-pixel
noise-free, and the near field is traced in fixed patterns, with its own reprojected
history and clip (E6). Debug views show the samples without TAA.
The reference traces each pixel with positions uniform over its area (a box filter; Cycles references use a
box filter of width 1), and `tools/qgate.py` compares RC and reference over the same footprint: the RC image
box-filtered over each reference texel.

- **E10, pixel reconstruction.** Without TAA, aliasing at edges and highlights. With it, under motion the
  history is resampled each frame (slight blur) and clipped (edges that move flicker by up to the clip width);
  a disoccluded pixel's history is the clipped old surface, so its edges stay less smooth for a few frames.

## Lens glare

The displayed image is the radiance convolved with a camera lens's point spread function (`flare.rs`,
`flare.wgsl`; the method of bevy_lens_flare), then tonemapped. The PSF is Fraunhofer diffraction at the iris: the
squared magnitude of the Fourier transform of an n-blade aperture with dust and scratches, summed over 16
wavelengths (each a copy scaled by λ/550 nm, weighted by the CIE matching functions in linear sRGB), plus a
power-law halo (falloff r^−2.5, 15% of the glare) for scatter in the glass. It is built on the CPU when the iris
changes. Each frame the view pass's samples, before TAA, are averaged into the top-left half of a 256×256 grid
(zero elsewhere, so light doesn't wrap around; a texel is 10×10 pixels at 1280×800) and convolved in three passes,
each line's FFT held in workgroup memory and transformed with radix-4 butterflies: the image's rows forward; each column of frequencies with its mirror column (the packed red and
green channels separate only with the spectrum at −k) forward, times the kernel's spectrum, and back; the rows
back. Each pixel keeps 1 − k of its light and the glare carries k, with k set so the spikes
hold what a real f/8 lens's diffraction puts there (about 1% of the light): glare moves light and adds none, so it
shows around sources far brighter than their surroundings and nowhere else. TAA adds the glare to the samples (a
pixel's 3×3 neighbourhood takes the glare at the pixel), so the glare is resolved with the image: it doesn't pulse with small, very bright lights that TAA doesn't
fully settle, and lights that move keep their glare. With TAA off the glare has its own composite. An option
(flareFireflies) limits each pixel's luminance in the glare's input to its brightest neighbour's, so a lone flickering
highlight spreads no flickering glare without TAA. The reference, split and diff views, which the statistics and dumps
come from, are without glare.

## Direct light

Sphere lights, rectangle lights and the sun are shaded analytically with SDF soft shadows (cone sphere-tracing). A
pixel's irradiance and highlights are evaluated at its exact surface point and normal; only the shadow march, which
runs in the distance field, starts above it: by half a voxel (the field may place the surface that far off) plus the
1 cm lift that points on the field's own surface (ray hits, probes) use. The
sun's cone has its angular diameter, from the light node's extras {"sun_angle": radians} (glTF has no sun size; Cycles
reads the same value), the real sun's 0.53° by default. The
march places the nearest occluder's edge across the light's disc, signed in units of the cone's radius, and the
visible fraction is the share of the disc that edge leaves, so the penumbra is centred on the geometric shadow edge.
Where the ray toward the centre is clear, the edge is at the ray's closest approach to a surface (the outer half of
the penumbra). Where it passes through solid, the march walks through each solid run, and the visible fraction is the
share of the disc outside the run's silhouette seen along the ray (the inner half). Lateral exits from the ray are
found in four directions 90° apart, each sampled at the cone's rim and halfway, in two cross-sections of the run (a
quarter of the way in from where the ray enters and leaves it, the crossings interpolated between samples, so the
estimate does not depend on where the steps fall); each direction keeps the farther exit, since a run through a
tilted slab casts a silhouette wider than any one cross-section. An exit lies where the distance, taken linear between
the ray (one more sample per cross-section), the halfway point and the rim, crosses zero. The two nearest exits fit a
straight edge, and the opposite direction fits the far edge of a bar narrower than the disc; the open shares on either
side add. The far edge takes the outermost place its samples allow instead, because a cross-section through a solid's
corner also ends on the far side, where the silhouette goes on. The second nearest exit counts less the nearer it lies
to the rim, and nothing there, where it is lost from sight: the share has no step.
The disc has the light's solid angle. A rectangle is longer one way than the other: its cross-sections are sampled along its
own two edges as seen from the point, each to its own length (an ellipse of the rectangle's area), and the disc counts as
blocked at once only by solid deeper than the longer one. The outer half of its penumbra is that of the round disc.
Its rays end short of it, where the cone's rim comes within half a slab of the rectangle's plane (`rect_short`): the field widens a lamp's thin housing to
the slab's depth about its middle, and so its face by up to that. So neither the housing nor the ceiling a lamp lies in
shade the lamp's own light, but at most halfway: a point that sees the rectangle all but edge-on can miss an occluder in the farther half; it gets
little light from it. The wider cone of a shadow seen in a blurred reflection ends that much earlier.
A ray can meet several occluders: solid runs, and closest approaches after which the edge gives back more than 0.02 of
the disc. Each covers a share of the disc on one side: a run's nearest exits tell the open side, and for a closest
approach four samples at the rim do, taken only when it isn't the ray's only occluder or the ray goes on past it. What
stays covered at the widest opening between two of them counts once: they may be one occluder, and so a second approach
to the same surface fades in from nothing. The rest of the smaller share is joined by the angle between the open sides:
on the same side it lies behind the larger one and adds nothing, at right angles it covers its share of what the larger
one leaves open, and on opposite sides it adds in full, as far as anything is open. So one march per light gives the
shadow of a ball on a box, or of two bars.

The march reads the field, so a shadow has the shape of the field's surfaces, and those lose their sharp edges: a
distance sampled at voxels and read linearly between them, once in the mesh's field and once more in the clipmap, cuts
an edge or a corner by up to about a voxel. The light's edge moves out by .4 to .8 of a voxel (3 to 6 cm on the floor of
the zoo's sun room, whose voxels are 8 cm), and a shadow's corner is rounded by as much. The voxel is that of the level
the occluder is read at, which grows with its distance from the camera, so far shadows are cut by about as many pixels
as near ones. Where the penumbra is wider than that it hides the cut.

That is the pixels' march (`dl_cone`, view.wgsl). The shadow factors kept at probes, and the hits that march their own,
take a coarser one (`soft_shadow_cone`, lookup.wgsl): their light is read a cell away. It takes every light as a round
disc, and an exit no farther than an open sample's position minus its distance. It bounds what several occluders cover:
the disc's visible share lies between one minus the sum of their shares (they cover disjoint parts of it) and the least
visible share of any one of them (nested parts). Where those bounds are within 0.2, the factor is their middle;
otherwise the cones of four sub-discs (radius 0.675 of the disc's, centres at 0.49 of it), started just before the first
close approach, are averaged. They skip the longest stretch of the ray over which the main march proves, from its own
samples and the field's Lipschitz bound, that every point of theirs keeps its radius (and 1 mm) of distance.
In the open the march steps by the distance, but at least half of the cone's radius (2 mm to 3 cm): closer samples
would resolve an occluder's edge finer than the cone is wide. Where it has more clearance than the cone's radius it steps 1.5 times
the excess, and goes back to the plain step where the next sample's excess doesn't reach back over the rest. A ray
at a small angle a to a surface takes about 1 / a samples however it steps; after 128 in the open, what it hasn't reached counts as open.
Inside solid the march steps at most 3 cm, under half of an open surface's slab in the fields (1.75 voxels, 7 cm at a
4 cm voxel) and half the thinnest closed wall scenes are built with (`scene_lib.min_thickness`, at least 6.25 cm), so
a run through either keeps a sample inside it. A point deeper inside solid than the cone's radius blocks the whole disc.
The receiver lies on a surface, so outside every solid: a ray that starts inside one starts in the margin by which the
field there is wider than the scene (a thin solid's slab, or a coarse level's error, as beside a window's bar far away),
and the march goes on 0.7 of that level's voxel along the ray. A solid that reaches so far covers the point still; the
proofs below that a tile's rays are all blocked count only solid beyond that stretch. A recess whose shaded
part is narrower than about a voxel of the level it is read at loses that shadow.
A light's unoccluded irradiance counts only its part above the receiver's horizon, so its shadow is the visible share
of that part. A cone toward a light near the horizon reaches below the receiver's own plane, which the march reads as
an occluder covering exactly the part below the horizon; the share that plane alone would leave (it lies the lift plus
t (n · l) below the ray at t, least at the ray's end) is divided out. That quotient is right for an occluder on the
plane's side (it covers the horizon's part and more) and for one elsewhere (it covers a part disjoint from it). Where
the receiver is smaller than its plane (a box's face below its top edge) the march sees less of it, and the quotient
is capped at 1. The proved cases keep their meaning: a march that returns 1 or 0 still does after the division. The
shadow factors probes record for other points (`light_vis.wgsl`) keep the bare march, since those points' normals differ.
A flat emitter of another shape (a lamp's round lens) is lit as the smallest rectangle around it, with its radiance
scaled by the emitter's area over the rectangle's, so the light's power is the emitter's; the shapes differ only
within about the emitter's own size of it.
Emitters that the scene file tags are such lights, and so are untagged flat ones (`gltf_scene.rs` `Glow`): a glowing primitive that is a
rectangle, doesn't move, has no emission texture and has something close behind all of it (within a tenth of its shorter side), since
the light shines one way and a free sheet both. A hit's material tells whether its glow is a light's, so all of a material's glow
has to qualify. Where there are more than fit, the materials with the brightest rectangle (radiance times area) go first, and one whose
rectangles don't all fit is left out for the next. Those left out light the scene as every other glowing surface does (Small
glowing solids, below, or by the rays that meet them, with the blur and the loss of a small bright source that the cascades have, E2).
Untagged rectangles make at most 12 lights; tagged ones and spheres as many as the scene has.

**Which lights reach a place** (`light_map.wgsl`, `light_lists.wgsl`, `lights.rs`). All lights lie in one table: the sun,
the spheres, the rectangles, then four places for shot balls. A light keeps its number in it. Each has a range, as in Bevy: a
property of the light, past which it gives nothing, and toward which its light fades by Bevy's window (1 - (d / range)⁴)².
The scene file may give it (extras {"range": metres}); a light without one gets, once, when it is made, the distance at
which its full power gives a surface facing it an irradiance of 0.004. Dimming, switching or colouring a light leaves its range as
it is, and nothing about the camera or its exposure enters.
Each block of 4³ cells of a level entry's window (Scheduling and time) keeps a record of the lights that reach it. A
light reaches a block whose box, half a cell wider each way for the probes that a hit in it reads, lies within its range and, for a
rectangle, in front of its plane. The records stay in place as the window moves and are kept from frame to frame. Every frame, once the probes are placed, a thread per node
of the tree of blocks (4³ blocks) finds whether one of its blocks may have work (`light_walk.wgsl`): its entry's window moved, a light that changed reaches it or
did, a moving object is there, or its marks say that a cell got a probe or a probe's march told something new. Only the blocks of those nodes are looked at, a thread each: whether the block came into the window, whether
a changed light reaches it or did, and whether its probes
found a light in sight for the first time. Only then the block ranks its lights anew, from a mask it keeps with a bit per light. So while
the lights and the camera stand still no block is looked at, whatever the number of lights, and a moving light costs the blocks it reaches. Hits, probes and visible pixels all read the record of the finest block they lie in.
A block's record gives the lights slots, the bit or byte by which the shadow masks and factors know them: as many as the
scene has lights, at most 23 (compiled in, so the passes' per-light arrays hold no more, and where a slot for each is enough, no pass looks for lights past them). Where more lights reach a
block, the strongest of those in sight take the slots and the rest stand past them. A light is in sight of a block once a march from one of its
probes has found it so, since the block came into its window, and always while it moves; the marches note it, a bit per block and
light. It only orders the lights: one behind a wall, which would fill a slot with zeros, leaves it to a fainter one that shines there. Each of those is evaluated on its own, and they share one shadow
factor, which every probe keeps beside the slots': the share of their light that comes through at the probe, each marched. So none of them shines
through a wall, but one that is blocked where another isn't is dimmed with it instead of shadowed alone. At a visible pixel a light's own factor
fades into the shared one as its strength there falls to that of the strongest listed light in sight (full from 1.25 times it), so no shadow
jumps where the next block picks other lights. What reads them gets those in sight alone, as a short list of up to 16 in the record, or past that by
walking the block's mask of them (a word per 32 lights of the scene, little beside the more than 16 lights found in it). So a hit or a pixel
pays for the lights that shine where it is. A coarse block that many lights shine in still has them all evaluated.
In the same pass a block's record stops giving the lights that none of its probes sees, by their shadow factors of the last frame
(`light_sight.wgsl`): hits and pixels there don't evaluate them, and the shadow grid keeps their factor as 0. A probe sees a light where its march through the
static field alone leaves some of it. What moves only adds shadow, so the word holds whatever moves. It is looked at where
something says so: a record made anew, a cell that got a probe, a probe in or next to the block that saw or lost a light or tested one for the first time,
and, as long as it is there, a moving object. The lights past the slots go by whether a march ever found them in sight. In doubt a light stays: one that
moves, one that a probe of the block hasn't tested since the lights last changed (every probe of a block that is read gets tested, read itself or not), all of a block
without probes, and all of one that a moving object touches, whose surfaces the block's probes don't stand for. The probes of the cells next to the block count
too, as its edge reads them.
A light takes the slot of its number modulo their count unless a stronger one has it, so neighbouring blocks mostly agree. Where they don't, a
record's signature differs, and a reader takes from a probe, a corner of the shadow grid or a tile's proof only the slots
that stand for the same light there; a light whose factor it can't get that way is marched. A probe whose block gives a slot to
another light forgets the old one's factor and marches the new one's.
Every march is a thread of its own, those to the lights past the slots too, and the list of a frame's marches is bounded (one per two
factors that the probes keep). A probe whose marches find no room in it keeps what it has, and asks again.
A rectangle's unoccluded irradiance is Lambert's closed form for a polygon clipped to the receiver's hemisphere (each
edge's θ/sin θ from Hill and Heitz's fit, as the highlights' LTC integral takes it, within 1e-4 of the exact form; a
rectangle wholly above the horizon, the common case, needs no clip); its
shadow is a cone toward its centre with the penumbra of a disc of the same solid angle: its area seen at the angle
between the ray and its normal. Seen edge-on, from a wall just below a ceiling light, it is a thin sliver in the
ceiling's plane, and a disc of its whole area would reach past that plane, where the ceiling around the light would
read as an occluder and darken the wall along the ceiling. These lights' surfaces are the
scene's `is_direct_light` ids: rays that hit them drop their emission, so light reaches surfaces only through this
next-event term. The shadow march passes through them, so near a surface it needs the surface's material id, which
the clipmap takes from one of the 8 voxels around the sample. A scene none of whose static surfaces is a direct
light skips that lookup, and a brick none of whose instances has a light's material is flagged in its page word, so
a sample there is known to be no light from the page read alone. Other
emissive geometry is light the cascades gather like any other radiance.

A sun ray runs to where it leaves the scene's bounds, past which nothing casts a shadow (`lookup.wgsl` `sun_end`): the
march and the tiles' proofs below all take that end.

A light's shadow march returns 0 when its segment from the shading point toward the light's centre passes a point
deeper inside solid than the cone's radius there. That is proved per screen tile and light (`lookup.wgsl`
`tile_blocked`): some point of the tile's axis lies so deep in static solid that every pixel's ray passes one that
deep. Those pixels skip the march, and the skip returns what the march would.
Probes' shadow factors are facts about the static geometry, so they stay valid while it stays the
same: a clipmap window moving with the camera changes which level answers a point, not what is there. The cache is off
where the static SDF is animated.

The opposite case, a march that returns exactly 1, is proved per screen tile and light before the view pass (from the
G-buffer), so those pixels skip the march; the skip, too, returns what the march would. A tile holds 8×8 of the pixels
that march: on the shadow grid (below) 8s × 8s pixels, its ball bounding the grid pixels' ray origins alone. The march
returns 1 when every sample of its ray keeps at least the cone's radius (and 1 mm) of distance. The tile's ray origins
lie in a ball of radius ρ, so every pixel's ray, and the distance it needs, lie within a radius r(s) of one axis ray
from the ball's centre toward the light. Toward the sun r(s) = ρ + 1 mm + κs (κ bounds every pixel's cone slope).
The rays toward a sphere or rectangle light converge on its centre X, at distance D from the axis's origin: each
pixel's ray at the fraction s/D of its way to X lies within ρ(1 − s/D) of the axis at s, where its cone's radius is
at most K s/D (K bounds the cone slope times the distance to X; for a rectangle that product is the disc's radius
times the square root of the cosine at which the pixel sees it, so K takes the largest cosine any ray from the ball
can have), so r(s) = ρ(1 − s/D) + 1 mm + K s/D. Along the axis the field's Lipschitz bound covers that radius: each
distance sample proves the axis clear up to the next step, like a sphere trace whose surface is pushed out by the
growing radius. Next to the tile its own surface lies within that radius, so the first stretch is proved instead by
one empty ball above the tile (the largest of four, along its mean normal), as far as every pixel's cone still lies
inside it. Where the axis meets a light's own surface it steps through as the march does. A proof that fails (a
contact, a nearby occluder, a penumbra, a ray grazing its own surface) or is still running after 24 steps leaves the
tile's pixels to march, so contact shadows and penumbrae are always the march's. Their marches still skip the stretch
the proof did cover: where no empty ball covers the start, the axis is sphere-traced (proving nothing) to the first
point whose distance covers the radius, and the proof runs from there to where it fails (short of any light's surface
it stepped through). Every sample a march would take in that stretch keeps the distance it needs, so it could change
nothing (the march does not skip while it tracks a minimum below the cone's radius, whose rise it must see), and the
march spends its steps near the receiver and the occluder instead of on the open stretch between. The proofs run one thread per tile
and light. The same thread proves, for the tile and light, that the moving objects that occlude stay clear of every
cone the tile's pixels march: the axis is cone-marched on their distance field alone with a
radius that holds all of those cones (r(s) with the bound on their slope, a rectangle's by its longer axis, plus 0.004). Its
pixels' marches toward that light then read the static field only, as a probe's do where its cones are proved clear
(below): no moving object can enter their cones.
It also proves the other side, that every pixel's march returns 0: the march returns 0 at its first solid sample
deeper than its cone's radius r, and next to any point it passes it has a sample within half of max(r, 3 cm) (inside
solid it steps less than that unless it is already that deep; outside, where it may step farther than the distance, it
steps at most half of r and 3 cm). So an axis point
of static solid whose depth exceeds ρ(1 − s/D) + r + (½ + T) max(r, 3 cm) (T: the slope bound, r = K s/D, toward the
sun ρ and T s) blocks every pixel, if the march's next sample still lies short of every ray's end, the point is no
light's surface, and no moving object comes within the samples' reach. The axis is walked through the first two solid
runs it meets. Blocked lights take shadow factor 0 without a march; this covers the walls between rooms that are too
thin for the probes' larger balls (below) to prove.

A pixel's direct light and its highlights are shaded in passes of their own before the view pass, which adds them
to the pixel's indirect and reflected light. The first (`view.wgsl` `dl_main`, `dl_ray_main`, `dl_sum_main`, below) march the shadows and keep each
light's shadow factor and the irradiance they let through; they run on a grid of pixels (setting `shadowQuality`: stride 4 by default, one pixel in 16; low
8; reference 1, every pixel). Above 1920x1080 the stride widens, to 8 at most, so that the grid keeps at most 130,000
points and the marches cost the same at any resolution (a stride given as a number is used as it is). The last
(`dl_fill_main`) runs on every pixel without a
march: a pixel visits each light once, takes its factor, and adds its irradiance and highlight. A light whose factor is 0
is not evaluated, so a pixel pays for the lights that reach it. Of the specular lobe the highlights need only the end
of its traced interval, which comes from the cascade's level starts without tracing the lobe. The fill keeps the
factors in vectors, picks bytes by shifts, and reads the LTC table once per pixel and lobe for all rectangles. The sun
and the spheres go through one call (GPU compilers inline each); under a clear coat a light's direction and half vector
serve both lobes, and both take a rectangle through one call.

The view itself runs in two passes. Most pixels need no probe and no ray of their own: the near trace's points around them
cover their whole irradiance, and the reflections traced at quarter rate give their lobe's light. A short pass
(`quick_main`) writes these and lists the others per tile of 8x8 pixels, and the full pass (`main`) goes over the list. One program
for both would hold the registers of its rarest path at every pixel. For the short pass the near trace's filter (`near_full_main`)
gives a point the probes' irradiance for the share of its own that no probe covers, instead of each pixel there. Both
compile last, and until they have, the full pass goes over every pixel: no picture waits for them.

A pixel takes each light's factor from the four grid pixels at the corners of its cell, weighted bilinearly, over the
corners on its own surface (within the stride's pixel footprints of its plane, normals within 25°); a pixel
with none is marched itself (below). A marched factor is divided by the share of the cone above the receiver's plane, which
differs from pixel to pixel on a curved surface, so the corners hand over each factor times their own plane's share and
the pixel divides by its own. Only the corners that evaluated a light count for it (a proof that it is blocked counts,
as factor 0); a light below a corner's horizon or too faint there is unknown to that corner. A light that reaches a
pixel though no corner knows it (a sliver beside an edge, the last rows of the screen, whose cells have corners outside
it) is dark if a corner's surface blocks it: a ledge or a window reveal narrower than the grid, on a wall that faces
away from the light. The ray toward the light meets that corner's plane, and the G-buffer shows the surface there
(`dl_behind`). Else it takes its factor from the probes, as probe-ray hits do (below); on a moving rigid object, or
where no probe covers the pixel, it is unshadowed. The grid is the same every frame.

Most cells need no visit to any light: where a cell's four corners lie on one surface, with normals within 11°, no shadow edge
is listed for it (below) and the corners' irradiance differs by at most 10%, a matte pixel takes that irradiance itself,
interpolated between the corners (`dl_smooth`), if it lies on their plane (within the stride's footprints) and its normal
within 2° of theirs interpolated. Light that varies smoothly by a tenth across a cell departs from its interpolation by
far less than that. Every other pixel, and every glossy one, whose highlights need each light's factor, visits the lights.

Interpolated from the grid, a shadow edge narrower than a cell would turn into steps a cell long. So between those two
passes the cells such an edge may cross are refined. `dl_edge_main` lists, with the lights concerned, each cell whose
4x4 corners (its own and those around them: an edge's faint rim reaches into cells whose own corners agree) have factors
for a light that differ by more than 0.35, and each whose own corners lie on different surfaces (a contact shadow along
the crease can be thinner than a cell), where that can make more than 3% of the direct light there; not lights weak
enough to take the probes' factors (below), which both the grid and its cells do (not on moving objects: the probes
around them stand in the room or in the object itself). The marching passes, run again, march these lights at the listed
cells' own pixels. The tile's proofs are used where the pixel's ray starts inside the tile's ball. The fill then takes
such a cell's samples in place of its corners. Where every pixel of the listed cells would take more than 131,072
samples, they are spaced by the least number of pixels that stays below that, in all cells alike and at most half a
cell, and the fill interpolates between them, also across the borders of neighbouring refined cells. Where the samples
around a pixel, on its own surface, differ for a light by more than 0.35, a shadow's edge runs between them, and where
it does can't be told from them: interpolated, it would be a blur or a step that moves with TAA's offset from frame to
frame. Such pixels march those lights themselves (below). Every listed cell is refined, with 2x2 samples at least, also where that
takes more: the list is in the order the cells arrive, which changes from frame to frame, so any that were left out
would be others each frame, and the shadow edges of a still picture would flicker. An image of up to 480,000 pixels
marches every pixel of its listed cells: strips a pixel wide are common in it, and which of them samples farther apart
meet would change with TAA's offset. The grid bounds the cost: four samples for each of its points. (Only past 16.7
million pixels, or at a stride given as a number, can that be more than the lists hold; then the cells beyond them keep
the grid's corners.) The lights that aren't marched there take the grid corners' factor.

The samples can't tell a pixel its light in two cases: where those on its surface disagree (above), and where none of its
corners lies on its surface. The latter is so on strips narrower than the samples are apart (a window's frame, a kerb,
everything far down a street): their corners lie on other surfaces, and on others in the next frame, as TAA's offset has it. So
`dl_fill_main`, which goes over every pixel, lists those of both kinds that such a light reaches. The three marching passes run
once more, over these pixels, as over the grid's, and then `dl_fill_main` over them, which gives them their light. Their rays graze what
throws the shadow and would creep along it, so they step by at least two pixels' width at the receiver, and after 32
samples answer by what they have met.

A light whose unshadowed irradiance at a grid pixel is at most 5% / N of that of the N lights reaching it takes its
shadow factor from the probes, as probe-ray hits do (below), instead of a march. Together such lights make at most 5% of
what the N can give, so their coarser shadows can move the pixel's direct light by no more than that. Lights proved
blocked count too: otherwise the choice, and with it the light's shadow, would change from one tile to the next.

What a point can cost is bounded. It marches at most four lights (`shadowQuality` reference: all), the
strongest by the irradiance they would give it unshadowed. The others take the probes' factors as well, never a march of their
own. So that no shadow jumps where two lights change places in that order, as the camera or a light moves, a light's own
factor counts by how far its strength lies above that of the strongest light left out: not at all at the same strength, alone
from 1.25 times that on; the probes' factor makes up the rest. Whether a light is proved blocked or clear doesn't enter, for the
reason above. On a moving object, and where no probe covers the point, its strongest
lights count whole and the others take the mean factor of those, weighted by strength.

A pixel's marches run side by side. A pass lasts as long as its slowest thread, and a thread that marched all of a pixel's lights
in turn would take several times the longest march. So `dl_main` finds the factors known without a march and lists the
marches left, one entry per pixel and light; `dl_ray_main`, dispatched over the list, does one per thread; `dl_sum_main` gathers a
pixel's factors. As the lights per point are bounded, the list has room for all of them.

The hits of every ray pass (cascades, coarse probes' near fields, mover cascades, near trace, reflections) are shaded
in one place (`hit_shade.wgsl`): the pass that traces stores each hit's point, direction and weight, and a dispatch right
after it, one thread per hit, adds the hit's light times its weight to the ray's result.

Light reaching a probe ray's hit, or a hit of the viewer's near trace, only feeds indirect light, a probe-resolution
quantity, so hits don't march shadow rays: every probe stores each light's soft-shadow factor at its position (every
light, below its surface's horizon too; movers included). While hits read a probe, each frame checks what changed for
it: a light whose cones a moving object that occludes moved within reach of (its bounding
sphere grown by how far it moved, against the cones' widest radius about the axis) has its factor marched again, and
so has a light that moves and reaches the probe, on the probe's turn, one frame in 4, and once more when it comes to rest; the others hold as they are.
A block's record says when a light that reaches it last moved or came to rest, so a light costs only the probes of the blocks that it reaches. The marches go on a list, one per probe and light, that a pass runs in parallel; then each
probe with work takes in its factors. A probe that
comes to be read (new, or not read for 16 frames) has all its factors refreshed, spread over 4 frames.
At such a refresh, the distance field of the moving objects that occlude (moving direct lights don't: the march steps
through them) is first cone-marched alone along each static light's shadow ray with its Lipschitz bound (as for the
specular lobe), over a cone wide enough for the march's sub-cones. Where it clears them, the march reads the static field only, so the factor depends only on the probe's slot, the light and the
static field: it is kept as it is, exactly, until the slot takes in a new cell, the light moves, or a moving object
comes within reach of the cones (then the march reads both fields). A hit evaluates
every light itself, unshadowed in closed form, and takes each one's shadow factor interpolated from the probes: from
the levels of its ring stack finest first, each taking the share its irradiance weight covers (trilinear × normal
similarity: a probe's factor of a light below its own surface's horizon is that surface's shadow), as the irradiance
fallback reads them. A probe ray's hit stands for the surface up to where its
neighbours' hits take over: 3.5 t / r across for a ray of length t out of r × r, and 1 / cos times that (at most 5) along
the ray's direction in the surface, cos the surface's slant to the ray. Where that is wider than the probes' own interpolation (two
base spacings), the hit takes the mean of the factors at the hit and at four points spread over that footprint (each the one of the probe in its cell, or on a moving object interpolated as at the hit), so a sunlit patch narrower than it
adds its share to the rays near it instead of all to the one that meets it. Whether the ray meets the surface at all, and what
the surface gives off, is still decided at one point (E2). Where no probe there
faces the hit's way (edges, undersides, small parts), a second pass
weighs each probe by its trilinear weight alone, among those that see the hit: in front of the hit's surface plane,
and the hit in front of the probe's, both within a quarter of the stack's base spacing (as the irradiance fallback),
so never a probe across a wall. The lights past a block's slots take their shared factor from those of these probes that know it, and where none does the
hit marches them. A hit on a rigid moving object takes the factors from the object's own probes, the
same way: the level the object is read at, then its coarser ones for the share that level leaves uncovered, with the weights
of their irradiance, and where none faces the hit's way the second pass over the same levels: the world's probes sit on the static surfaces, and their shadow says nothing of a
mover's surface (a sunlit card turning in a dark room lies in the shadow of every probe around it). A mover's probes
move with it, so while it moves all the factors that hits read there are marched again, each probe's one frame in 4. Only where no probe
covers it with a current cache does a hit march its lights.

- **E8, shadow approximation.** Penumbrae are estimated from straight edges: the SDF's minimum distance along
  the ray outside occluders, and two cross-sections of each occluder the ray passes through, so at corners (two
  edges meeting in the disc), or where several occluders share the disc, their width is approximate; several
  occluders are joined by the angle between their open sides, not by their outlines (at probes: bounded, or summed over
  four sub-discs). A rectangle's penumbra is an ellipse's where the
  ray passes through an occluder and a disc's outside. Measured against
  Cycles direct-only references (qgate's `-glb-direct` views). The reference tracer's sun is a delta light, so
  against it the sun's penumbra (angular radius 0.02) reads as error in the sun-lit `*-direct` views. At probe-ray
  hits and the specular cone's hits, direct light is interpolated from cascade-0 probes, so shadow edges and light
  falloff within a cell are smoothed over its probes. Where a reflection would show the probes' grid in a shadow's edge,
  its hits evaluate the lights themselves and march those whose factors around them are neither all 0 nor all 1 and that
  give a tenth or more of the light there (`hit_light`), once each, through a cone wider by the radius the reflection blurs over there, at most
  half the probe spacing, so the edge is as soft as the reflection up to that; of several
  occluders the most covering one counts. This is
  done on surfaces up to a roughness of about 0.3, less up to 0.4, while that radius is
  less than the probe spacing, less up to twice it (`lobe_sharp`). Falloff stays smoothed, and so do the edges in rougher
  reflections and on moving objects. E1 adds to this.

## Specular lobe

The split-sum specular term needs the incoming radiance averaged over the reflected GGX lobe about R = reflect(−V, n).
Its width is taken as the lobe's full width at half maximum, 2.5 α (α = roughness²). Like the near field, the lobe is
split by distance at the start t_c of a cascade level c: the level whose direction texel (0.89 / 2ᶜ rad) is as wide
as the lobe, c = log2(0.89 / 2.5 α), fractional, clamped to the level kept at the pixel. Beyond t_c the lobe reads
level c's merged radiance in direction R; a fractional c interpolates both t_c and the radiance between the two levels
around it. In direction each probe's map is reconstructed with the quadratic B-spline over the 3 × 3 texels around R,
continued across the octahedral map's folded edges (the lower hemisphere's planes x = 0 and y = 0, where neighbouring
directions lie on mirrored points of one edge), smooth in R (bilinear interpolation of texels as wide as the lobe would draw the texel grid into every high-contrast
edge as star-shaped isolines). In space the read is trilinear over the 8 probes of the pixel's cell, weighted by
normal similarity. A level without a probe there on the surface's side (new cells whose probes are still on their way)
leaves its share to the pixel's irradiance over π, which falls back to coarser levels: smooth light. A
coarser level's radiance would not do, as it starts beyond the walls nearer than its start. Where no probe of any level lies on the surface's
side (an object in motion that faces the open), the irradiance has no light either, and the cone below runs on to t_max: sky where it
meets nothing, and what it meets otherwise, so a closed room lets no sky in. Lights it meets beyond t_c stay with `direct_spec`. Over [0, t_c) a cone of half-angle 1.25 α is sphere-traced along R, and with the near trace on over at least the
pixel's near field, [0, start of the near level), as the diffuse near trace: so a lobe wider than the near level's
texel (rough metal) is occluded by geometry nearer than the probes' spacing, such as the floor where the object rests.
The radiance beyond is still level c's, whose texels match the lobe; the cone's occluders replace the share of it
they cover. Near a contact the cone's edge-share coverage over-occludes: the underside of gallery's rough metal sphere
(roughness 0.65) resting on its plinth reads 13–17% darker than Cycles over the lowest tenth of its radius. Moving objects are
first cone-marched alone along R (balls of their distance field that contain the cone's cross-section): when a few
steps clear [0, t_c), no moving object can be hit or enter the cone, and the trace reads the static field only. Along
the march x = d / r is the distance over the cone's radius r = 1.25 α t, signed: inside solid the march walks on (steps
of the depth, at least r / 2) until the axis is r deep or leaves the solid; its last sample is at t_c. Between two
samples outside solid no surface comes nearer the axis than the radius of the circle where their empty balls meet,
and x takes that radius there, so x stays continuous in R where the samples step past an edge's closest approach.
Static surfaces count up to the ray's exit from the clipmap's coarsest window, which holds them all: past it the
field's distance is to the window, whose faces a wide cone would seem to graze.
A surface covers the share 1 − smoothstep(−1,
1, x) of the lobe at x's least value, the share of the cone's disc that a straight edge at x leaves: half where the
axis grazes it, all of it once the axis is r inside, so a reflected silhouette is blurred across r on both sides
(which also hides the field's voxel-scale waviness along a rotated edge). Up to two surfaces, front to back: the first dip of x below 1, then the least x beyond it. A surface is shaded
where the axis entered it, or at the surface point nearest the axis's closest approach (emission, direct light with
probe-interpolated visibility, cascade irradiance), with the material of the surface the ray meets: of the voxels
around the hit, the one nearest a surface among those whose own surface faces the ray (the
distance's slope along R at the voxel, from its neighbours of the same material, is negative). The field's own
material lookup, the voxel nearest any surface, can name a surface that faces away: where an object rests on a floor,
the gap between them is narrower than a voxel and its voxels hold both, so a mirror sphere would reflect the floor
under it in its own material. Since t_c · 0.89 / 2ᶜ ≈ 1.7 s₀ at every level, the traced cone ends
where its footprint reaches the probes' resolution: a mirror traces to t_max (the sky beyond), and rougher lobes trace
shorter rays. Lobes wider than level 0's texel fade to the irradiance E / π. The analytic lights split the same way:
a light nearer than t_c reflects through the cone (its surface's emission), one beyond it through the analytic GGX
highlight (`direct_spec`), as the cascades beyond t_c drop `is_direct_light` emission; a band of ±20% of t_c blends
the two.
Under a clear coat the pixel's own lobe has no cone (but with `refl` full): it takes level c's merged radiance uncovered, and every analytic
light as a highlight, near ones too. What it misses is the surfaces nearer than t_c: little for a rough base, whose t_c is about the probes'
spacing; a base as smooth as its coat shows them in the coat's reflection only.
The pixel weights the lobe's radiance by the split-sum environment BRDF, F0·A + B, and its irradiance by kd = albedo ·
(1 − metal) · (1 − (0.04 A + B)). A and B (`env_brdf`) are a least-squares polynomial fit, in roughness and √NoV,
to the single-scattering GGX integral with the reference's separable Smith G, within 0.03 everywhere; Karis' closed
form reads 15-20% low at roughness 0.3-0.5, which darkens metals both in view and in the light they bounce (ray hits
reflect by the same weights, `hit_albedo`).

On the raster G-buffer the traced lobe is evaluated at one pixel of every 2 × 2 (`spec_main`); a pixel takes the bilinear
mean of those around it on its own surface. On a sharp mirror that turns by more than its lobe's width between them (a
wire, a bolt's head), or where none lies on its surface, that mean is dashed, so such a pixel traces its own lobe:
`spec_list_main` lists them, up to three pixels in one quad of eight, and `spec_main` goes over the quads and the list
in one dispatch. Past that share a pixel takes the mean.

- **E11, specular prefiltering.** The traced part blurs only occluder silhouettes (cone coverage across the
  silhouette, a disc of the lobe's half maximum rather than GGX's long tails); detail on a hit surface, such as a
  shadow edge, stays sharp over a footprint up to about 1.7 s₀. Beyond t_c the blur is level c's texel convolved with
  the B-spline (σ ≈ 1.4 α, wider than the cone's), with the parallax of E4: the probes read sit up to a spacing
  s_c ≈ 0.7 t_c from the pixel (no seam rays), so a coarse level's probes around an object smaller than their spacing
  see it from their own positions.
  Beyond t_c, a rectangle light's highlight is GGX integrated over its polygon with linearly transformed cosines
  (Heitz et al. 2016; the fitted tables bevy_pbr ships); a sphere light's and the sun's are GGX widened by their
  angular radius (roughness α + r / 2d, α + tan θ / 2). All take the pixel's own soft shadow toward the light's
  centre, the one its diffuse term uses.
  Where the normal turns within the pixel, the sun's and the spheres' highlights are the mean of the material's own
  lobe over the pixel's normals (`ggx_px`, `ggx_mean`; for lobes narrower than α = .25, within 45° of the half
  vector). The four neighbours of the same surface in the G-buffer give the rectangle of slopes the pixel covers, and
  GGX integrates over it exactly: over slopes it is the form factor of a rectangle at distance α. On a small or
  strongly curved smooth part a single normal would otherwise meet a light by chance, in single frames and at many
  times the pixel's mean, and the lens glare would spread that flash. The light over the whole part stays the same.
  The traced reflection, the rectangles' highlights and a clear coat's lobe are widened by the turn instead (`rough_px`:
  the less turned neighbour along each axis, so a flat face beside a crease keeps its lobe), and so is every highlight
  on a part no wider than a pixel, such as a bevel seen from afar.
  A ray hit reflects the mean radiance of its hemisphere (E / π) through its specular weight, not the radiance about
  its mirror direction: a glossy hit's view-dependent reflection is lost, its energy kept.

## Feedback

Bounce recursion through probes is a fixed-point iteration. It converges only if each probe reads back no more
energy than it emitted.

- **E9, energy gain.** Leaks, interpolation overshoot and double counting between the near field and probes can
  push the iteration above 1 (runaway brightness). Invariant: no energy gain, with E ≤ the reference's in a
  closed white furnace. Every radiance-to-irradiance step is non-expansive (E ≤ π × the largest radiance it reads), so
  the loop gain is at most the albedo: texel weights are true solid angles (their weighted directions sum to zero, so
  a uniform field has no band-1 term), and the SH kernel (1 + n·d)/4 is never negative and integrates to π (the
  clamped-cosine L1 kernel 1/4 + n·d/2 reaches 1.125 π). The level-0 cosine weighting (E2) keeps this: the merged
  radiance is a weighted mean of parent texels, and each texel's cosine weight is its true mean cosine.
  Probes stand in only for surfaces they face. Where the near trace's probe terms (the open merged irradiance and
  the merged radiance its hits occlude) have little weight from probes on the surface's side (a wall thinner than a
  cell, a face no probe snapped to; their coverage, `near_cov`, is under a tenth of the cell's trilinear weight), the
  near estimate blends toward the probes' irradiance with its own fallback. Probes cover the scene
  bounds only, so the bounds enclose every surface that faces the scene's open air (an open shell's rim, a floor
  running past an opening); loading an analytic scene warns when surfaces lie past them (`surfaces_past_bounds`).

## Open problems

- **Settling from load.** Each slice update adds one bounce, and the texel budget bounds how many slices update a
  frame, so after load or a room switch the light builds up over as many sweeps of the active texels as the scene
  needs bounces. At 2^17 texels a frame gallery comes within 2% of its converged image in
  240 frames, and the high-albedo stress cases take far longer: gi-showcase's cove (5.1M active texels) 3840,
  furnace-0.9 1920 (`--ghost settle`, `tools/settle.py`); the time scales with the budget. A candidate is an
  irradiance accelerator: each probe keeps its texels' hits (the probe nearest each hit and its direct light) and
  iterates the irradiance gathers alone, many times a frame and without tracing, so the cascade's sweeps start from a
  nearly converged bounce field and only refine it.

## Invariants (automated)

- **No energy gain** (furnace).
- **Continuous irradiance**, no visible probe grid.
- **Scale invariance:** `tools/scale_test.py`, the same image at ×0.01 / ×1 / ×100.
- **No per-scene renderer settings:** scenes provide geometry, materials, lights and animation only.
