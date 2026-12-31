// Temporal antialiasing (taa.rs): Bevy's, as a compute pass. Each frame's primary rays go through another sub-pixel
// position; this pass blends the frame's sample into the pixel's history, moved along the motion vector of the nearest
// surface around it and clipped to the spread of the frame's own 3x3 neighbourhood.
// The motion vector is the camera's (reprojection of the pixel's surface point, camera.wgsl) plus the surface's own,
// which the raster G-buffer holds for movers and skinned bodies (raster.wgsl).
// The lens glare (flare.wgsl) is added to the samples: `1 - glare` of their light plus `glare` times the glare texture
// at the pixel (a texel of it spans many pixels), so the glare is resolved with the image.
// Prepended: camera.wgsl.
//
// From bevy_anti_alias 0.20 taa/taa.wesl (MIT OR Apache-2.0); its references:
// https://www.elopezr.com/temporal-aa-and-the-quest-for-the-holy-trail
// http://behindthepixels.io/assets/files/TemporalAA.pdf
// http://leiy.cc/publications/TAA/TAA_EG2020_Talk.pdf
// https://advances.realtimerendering.com/s2014/index.html#_HIGH-QUALITY_TEMPORAL_SUPERSAMPLING
struct TaaU {
  eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f,                   // this frame's camera; eye.w = tan_h
  prev_eye: vec4f, prev_rt: vec4f, prev_up: vec4f, prev_fw: vec4f,   // the last one's
  res: vec2f,
  jit: vec2f,        // this frame's sample offset (pixels)
  expo: f32,
  glare: f32,        // the lens glare's share of the light (0: none this frame)
  valid: u32,        // 1: `hist` holds the previous frame's resolve
  still: u32,        // 1: the camera is where it was in the last frame
  keep: u32,         // 1: something reads the resolved radiance (`hdr`) this frame
  moves: u32,        // 1: the raster G-buffer was drawn this frame, so `motion` is of it
  show: u32,         // 1: colour the image by what became of the history: green blended, red none, blue off the image
  linear: u32,       // 1: `out_tex` is the motion blur's input (motion_blur.wgsl), which tonemaps the image
}
@group(0) @binding(0) var<uniform> tu: TaaU;
@group(0) @binding(1) var raw: texture_2d<f32>;                      // view pass output: jittered samples, w = depth
@group(0) @binding(2) var<storage, read_write> hdr: array<vec4f>;    // resolved linear radiance, w = depth
// the last frame's result and this one's: (resolved colour, tonemapped; confidence)
@group(0) @binding(3) var hist: texture_2d<f32>;
@group(0) @binding(7) var hist_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;
// the lens glare over the image (flare.rs), bilinear
@group(0) @binding(5) var glare_tex: texture_2d<f32>;
@group(0) @binding(6) var samp: sampler;
// how far the surface at the pixel moved since the last frame, in pixels of the last image (raster.wgsl)
@group(0) @binding(8) var motion: texture_2d<f32>;

// How much of the current sample is blended in: without confidence in the history, and at least
const DEFAULT_HISTORY_BLEND_RATE: f32 = .1;
const MIN_HISTORY_BLEND_RATE: f32 = .015;

fn display(c: vec3f) -> vec3f { return 1. - exp(-c * tu.expo); }   // (view.wgsl tonemap)

// Samples are blended tonemapped, in units of the exposure, and the result is mapped back
// (https://gpuopen.com/learn/optimized-reversible-tonemapper-for-resolve).
fn max3(x: vec3f) -> f32 { return max(x.r, max(x.g, x.b)); }
fn tonemap(c: vec3f) -> vec3f { let e = max(c, vec3f(0.)) * tu.expo; return e / (max3(e) + 1.); }
// (the floor: a light's history rounds to 1 in half floats)
fn reverse_tonemap(c: vec3f) -> vec3f { return c / max(1. - max3(c), 1e-5) / tu.expo; }

// The following 3 functions are from Playdead (MIT-licensed)
// https://github.com/playdeadgames/temporal/blob/master/Assets/Shaders/TemporalReprojection.shader
fn rgb_to_ycocg(c: vec3f) -> vec3f {
  return vec3f(c.r / 4. + c.g / 2. + c.b / 4., c.r / 2. - c.b / 2., -c.r / 4. + c.g / 2. - c.b / 4.);
}
fn ycocg_to_rgb(c: vec3f) -> vec3f { return saturate(vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z)); }
fn clip_towards_aabb_center(c: vec3f, lo: vec3f, hi: vec3f) -> vec3f {
  let p = .5 * (hi + lo); let e = .5 * (hi - lo) + .00000001;
  let v = c - p; let m = max3(abs(v / e));
  if (m > 1.) { return p + v / m; }
  return c;
}

// the pixel's light with the glare, tonemapped
fn sample_at(q: vec2i, glare: vec3f) -> vec3f {
  return tonemap(textureLoad(raw, clamp(q, vec2i(0), vec2i(tu.res) - 1), 0).rgb * (1. - tu.glare) + glare);
}
fn depth_at(q: vec2i) -> f32 { return textureLoad(raw, q, 0).w; }

// The history at image position q: 5-sample Catmull-Rom (https://gist.github.com/TheRealMJP/c83b8c0f46b63f3a88a5986f4fa982b1),
// without the corners
// (https://www.activision.com/cdn/research/Dynamic_Temporal_Antialiasing_and_Upsampling_in_Call_of_Duty_v4.pdf#page=68)
fn hist_uv(x: f32, y: f32) -> vec3f { return textureSampleLevel(hist, samp, vec2f(x, y) / tu.res, 0.).rgb; }
fn hist_at(q: vec2f) -> vec3f {
  let b = floor(q - .5) + .5; let f = q - b;
  let w0 = f * (-.5 + f * (1. - .5 * f));
  let w1 = 1. + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (.5 + f * (2. - 1.5 * f));
  let w3 = f * f * (-.5 + .5 * f);
  let w12 = w1 + w2;
  let p0 = b - 1.; let p3 = b + 2.; let p12 = b + w2 / w12;
  return hist_uv(p12.x, p0.y) * w12.x * w0.y
       + hist_uv(p0.x, p12.y) * w0.x * w12.y
       + hist_uv(p12.x, p12.y) * w12.x * w12.y
       + hist_uv(p3.x, p12.y) * w3.x * w12.y
       + hist_uv(p12.x, p3.y) * w12.x * w3.y;
}
// c as the nearest half float. The history is stored as such, and a store may cut the last bits off instead: each
// frame's result feeds the next, so that would darken a still image step by step.
fn to_half(c: vec3f) -> vec3f { return bitcast<vec3f>((bitcast<vec3u>(c) + 0x1000u) & vec3u(0xffffe000u)); }

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (f32(gid.x) >= tu.res.x || f32(gid.y) >= tu.res.y) { return; }
  let ip = vec2i(gid.xy); let last = vec2i(tu.res) - 1;
  var glare = vec3f(0.);
  if (tu.glare > 0.) { glare = tu.glare * textureSampleLevel(glare_tex, samp, (vec2f(ip) + .5) / tu.res, 0.).rgb; }
  let depth = depth_at(ip);
  var color = sample_at(ip, glare);
  var confidence = 1. / MIN_HISTORY_BLEND_RATE;
  var kind = vec3f(1., .2, .2);
  if (tu.valid != 0u) {
    // the motion of the nearest of 5 samples (reduces aliasing on the edges of moving objects)
    var cp = ip; var cd = depth;
    for (var j = 0; j < 4; j++) {
      let q = clamp(ip + vec2i(4 * (j & 1) - 2, 4 * (j >> 1) - 2), vec2i(0), last); let d = depth_at(q);
      if (d < cd) { cp = q; cd = d; }
    }
    var mv = vec2f(0.); var seen = true;   // (where it was) - (where it is), pixels
    if (tu.moves != 0u) { mv = textureLoad(motion, cp, 0).xy; }
    if (tu.still == 0u) {
      let ps = vec2f(cp) + .5 + tu.jit;
      let p = tu.eye.xyz + cam_dir(ps, tu.res, tu.eye.w, tu.rt.xyz, tu.up.xyz, tu.fw.xyz) * cd;
      let pp = cam_px(p, tu.prev_eye.xyz, tu.prev_rt.xyz, tu.prev_up.xyz, tu.prev_fw.xyz, tu.res, tu.prev_eye.w);
      mv += pp.xy - ps; seen = pp.z > 0.;
    }
    let hp = vec2f(ip) + .5 + mv;
    if (seen && all(hp >= vec2f(0.)) && all(hp <= tu.res)) {
      // constrain the history with 3x3 YCoCg variance clipping (reduces ghosting)
      // https://developer.download.nvidia.com/gameworks/events/GDC2016/msalvi_temporal_supersampling.pdf
      var m1 = vec3f(0.); var m2 = vec3f(0.);
      for (var j = 0; j < 9; j++) {
        var s = color; if (j != 4) { s = sample_at(ip + vec2i(j % 3, j / 3) - 1, glare); }
        let y = rgb_to_ycocg(s); m1 += y; m2 += y * y;
      }
      let mean = m1 / 9.; let sd = sqrt(max(m2 / 9. - mean * mean, vec3f(0.)));
      let h = ycocg_to_rgb(clip_towards_aabb_center(rgb_to_ycocg(hist_at(hp)), mean - sd, mean + sd));
      // the longer the pixel has not moved, the more of its history it keeps (https://hhoppe.com/supersample.pdf, section 4.1)
      confidence = select(1., textureLoad(hist, ip, 0).w + 10., all(abs(mv) < vec2f(.01)));
      color = mix(h, color, clamp(1. / confidence, MIN_HISTORY_BLEND_RATE, DEFAULT_HISTORY_BLEND_RATE));
      kind = vec3f(.2, 1., .2);
    } else { confidence = 1.; kind = vec3f(.2, .2, 1.); }   // it was off the image
  }
  textureStore(hist_out, ip, vec4f(to_half(color), min(confidence, 1e4)));
  var c = reverse_tonemap(color);
  if (tu.show != 0u) { c *= kind; }
  if (tu.keep != 0u) { hdr[gid.y * u32(tu.res.x) + gid.x] = vec4f(c, depth); }
  if (tu.linear == 0u) { c = display(c); }
  textureStore(out_tex, ip, vec4f(c, 1.));
}

// TAA off: the samples are the image
@compute @workgroup_size(8, 8)
fn copy_main(@builtin(global_invocation_id) gid: vec3u) {
  if (f32(gid.x) >= tu.res.x || f32(gid.y) >= tu.res.y) { return; }
  hdr[gid.y * u32(tu.res.x) + gid.x] = textureLoad(raw, vec2i(gid.xy), 0);
}
