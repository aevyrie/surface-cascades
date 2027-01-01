// Probe overlay: splat each probe of the selected cascade as a disc, depth-tested against the view pass.
@group(1) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var<storage, read> depth: array<vec4f>;   // the view's hdr buffer: w = view depth
@group(1) @binding(2) var<storage, read> o_pos: array<vec4f>;
// mover = 1: o_pos is the mover link buffer (8 vec4 per probe, slot 0 = world pos, w = mover), drawn in col.rgb at
// size col.w, skipping probes of inactive movers (colour: MOVER_PROBE_COLOR in viewer.rs); else it is g_pn, and col.x the level entry whose probes are drawn, its level's from `base` on
// age = 1: colour by update age instead (o_age, per global probe from `base`: bits 0-9 frames since the last update,
// 10 active; for movers `base` holds that state word itself)
struct OvParams { n: u32, mover: u32, base: u32, age: u32, col: vec4f }
@group(1) @binding(3) var<uniform> ov: OvParams;
@group(1) @binding(4) var<storage, read> o_age: array<u32>;

// Scheduler view: white on the frame a probe updates, then yellow -> red -> magenta -> blue over 64 frames (log
// scale); dark grey when inactive (outside the LOD range: not updated at all).
fn age_col(s: u32) -> vec3f {
  if ((s & 1024u) == 0u) { return vec3f(.12); }
  let a = f32(s & 1023u);
  var c = vec3f(1.);
  if (a > 0.) {
    let t = clamp(log2(a) / 6., 0., 1.);
    let k = array<vec3f, 4>(vec3f(1., .9, .1), vec3f(1., .25, 0.), vec3f(.8, 0., .6), vec3f(.15, .25, 1.));
    let x = t * 3.; let i = min(u32(x), 2u);
    c = mix(k[i], k[i + 1u], x - f32(i));
  }
  return c;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = flat_id(gid, nwg);
  if (k >= ov.n) { return; }
  let res = frame.res;
  let mover = ov.mover != 0u;
  let pk = o_pos[select(ov.base + k, 8u * k, mover)];
  if (mover && mu.info[i32(pk.w + .5)].y == 0) { return; }
  if (!mover && (pk.w != ov.col.x || pk.x > 1e8)) { return; }   // (another stack's, or a free slot)
  var col = select(frame.overlay_col.rgb, ov.col.rgb, mover);
  if (ov.age != 0u) { if (mover) { col = age_col(ov.base); } else { col = age_col(o_age[ov.base + k]); } }
  let v = pk.xyz - frame.eye.xyz;
  let z = dot(v, frame.fw.xyz);
  if (z < .02) { return; }
  let x = dot(v, frame.rt.xyz) / (z * frame.tan_h * res.x / res.y);
  let y = dot(v, frame.up.xyz) / (z * frame.tan_h);
  let c = vec2f((x * .5 + .5) * res.x, (.5 - y * .5) * res.y);
  let dist = length(v);
  let rad = select(frame.overlay_size, ov.col.w, mover) * .5;
  let R = i32(ceil(rad));
  let near = dist - .005 - .001 * dist;   // (depths are half floats)
  for (var dy = -R; dy <= R; dy++) {
    for (var dx = -R; dx <= R; dx++) {
      let q = vec2i(floor(c)) + vec2i(dx, dy);
      let o = vec2f(q) + .5 - c;
      if (dot(o, o) > rad * rad) { continue; }
      if (q.x < 0 || q.y < 0 || f32(q.x) >= res.x || f32(q.y) >= res.y) { continue; }
      if (near > depth[u32(q.y) * u32(res.x) + u32(q.x)].w) { continue; }
      textureStore(out_tex, q, vec4f(col, 1.));
    }
  }
}
