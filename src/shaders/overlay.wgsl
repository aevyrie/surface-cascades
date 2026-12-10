// Probe overlay: splat each probe of the selected cascade as a disc, depth-tested against the view pass.
@group(1) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var<storage, read> depth: array<vec4f>;   // the view's hdr buffer: w = view depth
@group(1) @binding(2) var<storage, read> o_pos: array<vec4f>;
// mover = 1: o_pos is the mover link buffer (8 vec4 per probe, slot 0 = world pos, w = mover), drawn in col.rgb at
// size col.w, skipping probes of inactive movers (proto movers.drawOverlay, MOVER_PROBE_COLOR)
struct OvParams { n: u32, mover: u32, _p1: u32, _p2: u32, col: vec4f }
@group(1) @binding(3) var<uniform> ov: OvParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = flat_id(gid, nwg);
  if (k >= ov.n) { return; }
  let res = frame.res;
  let mover = ov.mover != 0u;
  let pk = o_pos[select(k, 8u * k, mover)];
  if (mover && mu.info[i32(pk.w + .5)].y == 0) { return; }
  let col = select(frame.overlay_col.rgb, ov.col.rgb, mover);
  let v = pk.xyz - frame.eye.xyz;
  let z = dot(v, frame.fw.xyz);
  if (z < .02) { return; }
  let x = dot(v, frame.rt.xyz) / (z * frame.tan_h * res.x / res.y);
  let y = dot(v, frame.up.xyz) / (z * frame.tan_h);
  let c = vec2f((x * .5 + .5) * res.x, (.5 - y * .5) * res.y);
  let dist = length(v);
  let rad = select(frame.overlay_size, ov.col.w, mover) * .5;
  let R = i32(ceil(rad));
  for (var dy = -R; dy <= R; dy++) {
    for (var dx = -R; dx <= R; dx++) {
      let q = vec2i(floor(c)) + vec2i(dx, dy);
      let o = vec2f(q) + .5 - c;
      if (dot(o, o) > rad * rad) { continue; }
      if (q.x < 0 || q.y < 0 || f32(q.x) >= res.x || f32(q.y) >= res.y) { continue; }
      if (dist > depth[u32(q.y) * u32(res.x) + u32(q.x)].w + .005) { continue; }
      textureStore(out_tex, q, vec4f(col, 1.));
    }
  }
}
