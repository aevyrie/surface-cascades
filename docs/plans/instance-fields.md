# Instance fields

The scene is a set of instances: a mesh's own distance field (with material ids) placed by a rigid transform. Fields are baked once per mesh and shared by its instances. A moving object is an instance whose
transform changes; probes stay in world space and snap to the union of the instances. Rays never march the
instances: the GPU composites their union into a sparse clipmap around the camera, and rays march that.

## Per-mesh fields

Sparse grids in the mesh's frame (fields.rs), as Lumen's mesh distance fields: over the mesh's box plus two voxels,
only the bricks of 8³ cells within a narrow band (four voxels) of the surface are stored, each a slot of 9³ samples
(its own and the next brick's first layer), RG8Unorm (signed distance over ±band, material as an index into the
field's palette). Coarser levels (voxel 2h, 4h, …, the same band in their own voxels, signed as level 0) store the
same, and the coarsest (at most two bricks per axis) every brick. A read starts at a level (the clipmap level that
composites it: fields read at their voxel times 2^L, movers at level 0) and takes the first level from there that
stores the point and reads below its band's edge, at least the band of each level passed, with the first level's sign.
Reads are trilinear between exact samples at every level, so within about a voxel of the
level whose band reaches the distance, at every distance. Outside its box a field reads max(o, |d(l)| − o) at the nearest box
point l (o = |q − l|), a lower bound continuous with the inside. Memory follows the surface area. Voxel: the probes'
(VOXELS_PER_PROBE per level-0 spacing), finer for small meshes, whatever the mesh's size. Scale is baked into the field. Each glTF part
is sealed in its own placement (space that reaches no probe volume is solid); parts lying wholly inside one probe
volume need no sealing and share a field per (mesh, scale).

Pages: a level's bricks in pages of 8³ bricks, each wholly empty (outside or inside) or its bricks' codes and its
slots as a zstd frame of its own, so a page decodes alone. The library keeps the pages compressed (the files' bytes);
the CPU decodes those it reads into a cache of bounded size, and the GPU (field_pool.rs) holds in a pool of fixed size
the pages this frame's composite jobs read: per job and listed instance, its field's pages from the job's level to
the coarsest that the brick covers. The clipmap keeps what it composites, so no page is needed after its jobs ran;
the least recently read are dropped when the pool is full. A page directory per level (always resident, an entry per
page) names a resident page's block (per brick: its slot, or empty outside or inside), or that the page is wholly
empty or not resident (a read goes on to the next level). Movers' fields and every field's coarsest level stay
resident; a scene whose pages fit the pool is resident whole.

Baking (`build_field`) is CPU-only and separate from the upload (`FieldLib::gpu_data`, field_pool.rs), so
fields baked offline load into the same library.

## Clipmap

Levels L = 0..NL−1 (clipmap.rs, sdf_clip.wgsl): windows of 64³ bricks of 8³ voxels of h0·2^L, stored toroidally.
Level 0's voxel is s₀/1.5625 (what the level-0 probes resolve); levels are added until one window holds every static instance. That level stays
on them; finer ones follow the camera, re-centred by whole bricks. A scene that fits level 0's window (about 20 m at
4 cm voxels) is held whole at the finest voxel.

- Sparse: a page table (per level and brick) names a slot in a brick pool, or holds the union's distance d_c at the
  brick's centre c. A brick gets a slot only when its centre is within half its diagonal plus the band (two voxels)
  of a surface; elsewhere |d(p)| ≥ |d_c| − |p − c| (with d_c's sign) bounds every point of it by at least the band.
- Slots hold 9³ voxels (the brick and its neighbours' first layer), so a trilinear read stays in one slot: a sample
  is one page read and one filtered read, at the finest level whose window holds the point.
- Composite (clip_composite.wgsl): one workgroup per brick, each voxel the least of the instances listed for the
  brick (those whose boxes come within the cap, ten voxels, found through a BVH over the static instance boxes, plus
  the rigid movers), clamped to the cap; the material id is the nearest instance's. A field's read can
  exceed the way to the surface, so beyond the band, where a ray steps by it, a voxel keeps what the reads say for
  sure (fields.rs `sure`), as the dense samples do.
- Incremental: a frame recomposites only the bricks a scrolled window enters and those within the cap of a moved
  mover's old or new bounding sphere. An empty brick away from those keeps a d_c from an earlier frame; a mover that
  moved since is bounded by its sphere there (sdf_clip.wgsl `clip_movers_bound`). Under the frame's CPU budget
  (ALGORITHM.md, Probe rings) the bricks a scroll enters are classified a share a frame, coarse levels first; until
  then, and until the brick cache gives them a slot, their pages read unfilled and the next coarser level answers.
- Memory: the page table is 64³·NL·8 bytes; the pool is a brick cache of fixed memory (ALGORITHM.md, Geometry),
  slots of 9³ RG8 texels.

Skinned meshes have no field: the movers' composite evaluates their bones (ALGORITHM.md, Skinned meshes).

## Correctness

Every read bounds the union's distance from below: stored voxels are the union up to the f16 and trilinear error
(clamped to the cap) and empty pages a 1-Lipschitz bound. Beyond the coarsest window, which holds every static instance, a read is the distance to the window. Hit ids and
materials read the stored voxels (sdf_clip.wgsl hit_id).
