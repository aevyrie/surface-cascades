// Temporal antialiasing (taa.rs): resolves the view pass's jittered samples into the displayed image.
// Each frame the primary rays go through a different sub-pixel position of their pixel (Halton 2,3); this pass
// blends the frame's sample into the pixel's history, reprojected through the camera (camera.wgsl, the same
// reprojection as the near-field history), so a static view converges to the pixel's average over its area: a box
// pixel filter, which the reference uses too. History that doesn't belong to the pixel (disocclusion, lighting
// changes, moving objects) is clipped to the spread of the frame's own 3x3 neighbourhood. It isn't rejected by depth:
// at an edge the jittered sample alternates between the two surfaces, and a depth test would keep restarting it.
// The lens glare (flare.wgsl) is added to the samples: `1 - glare` of their light plus `glare` times the glare texture
// at the pixel (a texel of it spans many pixels), so the glare is resolved with the image.
// Prepended: camera.wgsl.
struct TaaU {
  eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f,                   // this frame's camera
  prev_eye: vec4f, prev_rt: vec4f, prev_up: vec4f, prev_fw: vec4f,
  res: vec2f, tan_h: f32, expo: f32,
  jit: vec2f,        // this frame's sample offset (pixels)
  valid: u32,        // 1: the history half `rd` holds the previous frame's resolve for this camera and view
  _p0: u32,
  glare: f32,        // the lens glare's share of the light (0: none this frame)
  keep: u32,         // 1: something reads the resolved radiance (`hdr`) this frame
  _p1: f32, _p2: f32,
}
@group(0) @binding(0) var<uniform> tu: TaaU;
@group(0) @binding(1) var raw: texture_2d<f32>;                      // view pass output: jittered samples, w = depth
@group(0) @binding(2) var<storage, read_write> hdr: array<vec4f>;    // resolved linear radiance, w = depth
// the last frame's result and this one's: (resolved rgb, frames accumulated)
@group(0) @binding(3) var hist: texture_2d<f32>;
@group(0) @binding(7) var hist_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;
// the lens glare over the image (flare.rs), bilinear
@group(0) @binding(5) var glare_tex: texture_2d<f32>;
@group(0) @binding(6) var samp: sampler;

// frames a pixel's history averages at most: the Halton cycle (taa.rs JITTER_N)
const N_MAX: f32 = 16.;

fn lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }
fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * tu.expo); }
// Neighbourhood statistics and the clip are taken in YCoCg of the linear radiance. (On an exposure-compressed colour
// they would bias the result: compression is concave, so with noisy samples the clipped history lands below the
// neighbourhood's mean radiance.)
fn ycocg(c: vec3f) -> vec3f { return vec3f(.25 * c.r + .5 * c.g + .25 * c.b, .5 * c.r - .5 * c.b, -.25 * c.r + .5 * c.g - .25 * c.b); }
fn rgb(q: vec3f) -> vec3f { return max(vec3f(q.x + q.y - q.z, q.x + q.z, q.x - q.y - q.z), vec3f(0.)); }
// c as the nearest half float. The history is stored as such, and a store may cut the last bits off instead: each
// frame's result feeds the next, so that would darken a still image step by step.
fn to_half(c: vec3f) -> vec3f { return bitcast<vec3f>((bitcast<vec3u>(c) + 0x1000u) & vec3u(0xffffe000u)); }
// Catmull-Rom weights of the 4 texels around a sample at fraction f past the second one
fn cr(f: f32) -> vec4f {
  return vec4f(f * (-.5 + f * (1. - .5 * f)), 1. + f * f * (-2.5 + 1.5 * f), f * (.5 + f * (2. - 1.5 * f)), f * f * (-.5 + .5 * f));
}
// The history at image position q: Catmull-Rom over the 4x4 texels around it (sharp under motion; exact at texel
// centres). The two inner texels' weights are of one sign, so along each axis one bilinear read takes both.
fn hist_at(q: vec2f) -> vec3f {
  let hp = q - .5; let b = floor(hp); let wx = cr(hp.x - b.x); let wy = cr(hp.y - b.y);
  let ix = wx.y + wx.z; let iy = wy.y + wy.z;
  let ax = vec3f(ix, wx.x, wx.w); let ay = vec3f(iy, wy.x, wy.w);
  let px = b.x + .5 + vec3f(wx.z / ix, -1., 2.); let py = b.y + .5 + vec3f(wy.z / iy, -1., 2.);
  var H = vec3f(0.);
  for (var j = 0; j < 9; j++) {
    let x = j % 3; let y = j / 3;
    H += ax[x] * ay[y] * textureSampleLevel(hist, samp, vec2f(px[x], py[y]) / tu.res, 0.).rgb;
  }
  return H;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (f32(gid.x) >= tu.res.x || f32(gid.y) >= tu.res.y) { return; }
  let ip = vec2i(gid.xy); let last = vec2i(tu.res) - 1;
  // 3x3 neighbourhood: moments and bounds of the samples, and the nearest surface (its motion moves the pixel, so
  // an edge's history follows the foreground); x: the pixel's own sample
  var x = vec4f(0.);
  var m1 = vec3f(0.); var m2 = vec3f(0.); var lo = vec3f(1e9); var hi = vec3f(-1e9);
  var dmin = 1e30; var omin = vec2i(0);
  var g = vec3f(0.);
  if (tu.glare > 0.) { g = tu.glare * textureSampleLevel(glare_tex, samp, (vec2f(ip) + .5) / tu.res, 0.).rgb; }
  for (var j = 0; j < 9; j++) {
    let o = vec2i(j % 3, j / 3) - 1;
    var s = textureLoad(raw, clamp(ip + o, vec2i(0), last), 0);
    s = vec4f(s.rgb * (1. - tu.glare) + g, s.w);
    if (j == 4) { x = s; }
    let y = ycocg(s.rgb);
    m1 += y; m2 += y * y; lo = min(lo, y); hi = max(hi, y);
    if (s.w < dmin) { dmin = s.w; omin = o; }
  }
  let mu = m1 / 9.; let sd = sqrt(max(m2 / 9. - mu * mu, vec3f(0.)));
  var c = x.rgb; var cnt = 1.;
  if (tu.valid != 0u) {
    // the nearest surface's point, from its sample's ray and depth, in the previous image
    let ps = vec2f(ip + omin) + .5 + tu.jit;
    let p = tu.eye.xyz + cam_dir(ps, tu.res, tu.tan_h, tu.rt.xyz, tu.up.xyz, tu.fw.xyz) * dmin;
    let pp = cam_px(p, tu.prev_eye.xyz, tu.prev_rt.xyz, tu.prev_up.xyz, tu.prev_fw.xyz, tu.res, tu.tan_h);
    let pv = vec2f(ip) + .5 + (pp.xy - ps);            // this pixel's centre, moved as that surface moved
    if (pp.z > 0. && all(pv >= vec2f(0.)) && all(pv < tu.res)) {
      let n0 = textureLoad(hist, vec2i(floor(pv)), 0).w;   // frames the history there holds (0: none)
      if (n0 >= 1.) {
        let H = max(hist_at(pv), vec3f(0.));
        // clip toward the neighbourhood mean into its variance box (1 standard deviation, within the min/max)
        let yh = ycocg(H);
        let bl = max(mu - sd, lo); let bh = min(mu + sd, hi);
        let ctr = .5 * (bl + bh); let ext = max(.5 * (bh - bl), vec3f(1e-6));
        let v = yh - ctr; let k = max(abs(v.x) / ext.x, max(abs(v.y) / ext.y, abs(v.z) / ext.z));
        var Hc = H;
        if (k > 1.) { Hc = rgb(ctr + v / k); }
        cnt = min(n0 + 1., N_MAX);
        c = mix(Hc, x.rgb, 1. / cnt);
      }
    }
  }
  c = to_half(min(c, vec3f(6e4)));
  textureStore(hist_out, ip, vec4f(c, cnt));
  if (tu.keep != 0u) { hdr[gid.y * u32(tu.res.x) + gid.x] = vec4f(c, x.w); }
  textureStore(out_tex, ip, vec4f(tonemap(c), 1.));
}

// TAA off: the samples are the image
@compute @workgroup_size(8, 8)
fn copy_main(@builtin(global_invocation_id) gid: vec3u) {
  if (f32(gid.x) >= tu.res.x || f32(gid.y) >= tu.res.y) { return; }
  hdr[gid.y * u32(tu.res.x) + gid.x] = textureLoad(raw, vec2i(gid.xy), 0);
}
