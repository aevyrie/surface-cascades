// Which blocks the light passes look at this frame, by the nodes of the tree of blocks (blocks.wgsl): a thread per node, which puts it on
// a list if a block in it may have work; the list's pass then runs a workgroup per node, a thread per block. Twice a
// frame: `lists` for light_lists.wgsl, `sight` for light_sight.wgsl. So where no light changes and no shadow factor says anything
// new, no block is looked at.
@group(1) @binding(1) var<storage, read_write> sizes: array<atomic<u32>>;   // the two passes' dispatches

// Whether the ball (radius 0: everything; below 0: nothing) reaches into a node's blocks. Its places may hold blocks of both
// ends of the window, so each of the 4 along an axis is asked for itself. Half a cell more, as light_lists.wgsl's boxes
fn touches(e: i32, n: vec3i, ball: vec4f) -> bool {
  if (ball.w <= 0.) { return ball.w == 0.; }
  let B = block_dims(e); let s = lvx.c[e].x; let o = lvx.d[e].xyz - s * (vec3f(block_org(e)) + .5);
  var hit = vec3u(0u);
  for (var j = 0; j < 4; j++) {
    let m = 4 * n + j; let lo = o + s * f32(BLOCK) * vec3f(block_here(e, m)); let hi = lo + s * f32(BLOCK + 1);
    hit |= select(vec3u(0u), vec3u(1u), m < B) & select(vec3u(0u), vec3u(1u), ball.xyz + ball.w >= lo) & select(vec3u(0u), vec3u(1u), ball.xyz - ball.w <= hi);
  }
  return all(hit != vec3u(0u));
}
fn ball_of(Q: Light) -> vec4f {
  if (Q.kind == LIGHT_NONE) { return vec4f(0., 0., 0., -1.); }
  return vec4f(light_mid(Q), select(Q.range, 0., Q.kind == LIGHT_SUN));
}
fn list(l: u32, node: u32) { atomicStore(&used[node_list(l) + atomicAdd(&sizes[3u * l], 1u)], node); }

// the i-th node of all entries': its place, its entry (-1: there are no more)
fn node_of(i: u32) -> vec4i {
  var j = i32(i);
  for (var e = 0; e < lvl.num.x; e++) {
    let D = tree_dims(e, 1); let n = D.x * D.y * D.z;
    if (j < n) { return vec4i(j % D.x, (j / D.x) % D.y, j / (D.x * D.y), e); }
    j -= n;
  }
  return vec4i(-1);
}

// A node is due if its entry's window moved, if a march found a light in sight of a block for the first time last frame, or if a
// light that changed reaches it or did. The world's record is, whenever a light changed
@compute @workgroup_size(64)
fn lists(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = flat_id(gid, nwg); let n = n_changed();
  if (i == 0u) { if (every() || n > 0u) { list(0u, THE_WORLD); } return; }
  let T = node_of(i - 1u); let e = T.w; if (e < 0) { return; }
  var due = every() || ((atomicLoad(&used[5u + (u32(e) >> 5u)]) >> (u32(e) & 31u)) & 1u) != 0u;
  if (!due) { due = newest(tree_at(e, 1, T.xyz), 1u << u32(M_FACTORS)) + 1u >= u32(frame.lod2.w); }
  for (var j = 0u; j < n; j++) {
    if (due) { break; }
    let w = WAS_AT + WAS * j;
    let was = bitcast<vec4f>(vec4u(atomicLoad(&used[w + 1u]), atomicLoad(&used[w + 2u]), atomicLoad(&used[w + 3u]), atomicLoad(&used[w + 4u])));
    due = touches(e, T.xyz, was) || touches(e, T.xyz, ball_of(light_at(atomicLoad(&used[w]))));
  }
  if (due) { list(0u, node_pack(T)); }
}

// A node is due if its marks say so (light_used.wgsl), or if a moving object is there
@compute @workgroup_size(64)
fn sight(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let T = node_of(flat_id(gid, nwg)); let e = T.w; if (e < 0) { return; }
  var due = all_due() || sight_due(tree_at(e, 1, T.xyz));
  for (var j = 0u; j < su.mv_n.y; j++) {
    if (due) { break; }
    let S = su.mv[5u * j + 3u]; due = S.w >= 0. && touches(e, T.xyz, vec4f(S.xyz, S.w + MOVER_PAST));
  }
  if (due) { list(1u, node_pack(T)); }
}
