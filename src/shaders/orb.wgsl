// The glowing ball in flight (orb.rs): drawn over the view pass's samples where nothing is in front of it, with its own
// motion since the last frame for taa.wgsl and motion_blur.wgsl. Prepended: camera.wgsl.
struct OrbU {
  eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f,                       // this frame's camera; eye.w = tan_h
  prev_eye: vec4f, prev_rt: vec4f, prev_up: vec4f, prev_fw: vec4f,   // the last one's
  pos: vec4f,     // w = radius
  last: vec4f,    // where it was in the last frame
  col: vec4f,     // radiance
  res: vec2f,
  jit: vec2f,     // the samples' offset from the pixel centres (taa.rs)
}
@group(0) @binding(0) var<uniform> ou: OrbU;
@group(0) @binding(1) var dist: texture_2d<f32>;   // the G-buffer's: distance along the pixel's ray, 0 where there is none

// the whole image: the scissor leaves the ball's part
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

struct Out { @location(0) light: vec4f, @location(1) motion: vec2f }

@fragment
fn fs(@builtin(position) at: vec4f) -> Out {
  let rd = cam_dir(at.xy + ou.jit, ou.res, ou.eye.w, ou.rt.xyz, ou.up.xyz, ou.fw.xyz);
  let c = ou.pos.xyz - ou.eye.xyz; let b = dot(c, rd); let m = c - rd * b;
  let h = ou.pos.w * ou.pos.w - dot(m, m);
  let t = b - sqrt(max(h, 0.));
  let front = textureLoad(dist, vec2i(at.xy), 0).x;
  if (h <= 0. || t <= 0.) { discard; }
  if (front > 0. && front < t) { discard; }
  // as raster.wgsl `moving`: where the point was, less where it would have been had it not moved
  let p = ou.eye.xyz + rd * t; let q = p + ou.last.xyz - ou.pos.xyz;
  let now = cam_px(p, ou.prev_eye.xyz, ou.prev_rt.xyz, ou.prev_up.xyz, ou.prev_fw.xyz, ou.res, ou.prev_eye.w);
  let was = cam_px(q, ou.prev_eye.xyz, ou.prev_rt.xyz, ou.prev_up.xyz, ou.prev_fw.xyz, ou.res, ou.prev_eye.w);
  return Out(vec4f(ou.col.xyz, t), select(vec2f(6e4), clamp(was.xy - now.xy, vec2f(-6e4), vec2f(6e4)), was.z > 0.));
}
