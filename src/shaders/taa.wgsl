// Temporal antialiasing (taa.rs): resolves the view pass's jittered samples into the displayed image.
// Each frame the primary rays go through a different sub-pixel position of their pixel (Halton 2,3); this pass
// blends the frame's sample into the pixel's history, reprojected through the camera (camera.wgsl, the same
// reprojection as the near-field history), so a static view converges to the pixel's average over its area: a box
// pixel filter, which the reference uses too. History that doesn't belong to the pixel (disocclusion, lighting
// changes, moving objects) is clipped to the spread of the frame's own 3x3 neighbourhood. It isn't rejected by depth:
// at an edge the jittered sample alternates between the two surfaces, and a depth test would keep restarting it.
// Prepended: camera.wgsl.
struct TaaU {
  eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f,                   // this frame's camera
  prev_eye: vec4f, prev_rt: vec4f, prev_up: vec4f, prev_fw: vec4f,
  res: vec2f, tan_h: f32, expo: f32,
  jit: vec2f,        // this frame's sample offset (pixels)
  valid: u32,        // 1: the history half `rd` holds the previous frame's resolve for this camera and view
  rd: u32,           // history half read this frame (the other is written)
}
@group(0) @binding(0) var<uniform> tu: TaaU;
@group(0) @binding(1) var<storage, read> raw: array<vec4f>;          // view pass output: jittered samples, w = depth
@group(0) @binding(2) var<storage, read_write> hdr: array<vec4f>;    // resolved linear radiance, w = depth
// two halves of npx: (resolved rgb, frames accumulated)
@group(0) @binding(3) var<storage, read_write> hist: array<vec4f>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;

// frames a pixel's history averages at most: the Halton cycle (taa.rs JITTER_N)
const N_MAX: f32 = 16.;

fn lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }
fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * tu.expo); }
// Neighbourhood statistics and the clip are taken on y = e c / (1 + e lum(c)) (e = exposure), in YCoCg: about the
// displayed brightness, so a bright sub-pixel highlight doesn't stretch the clip box over everything around it.
// The blend itself is linear (the converged image is the box-filtered radiance, as the reference's).
fn compress(c: vec3f) -> vec3f {
  let y = c * tu.expo / (1. + tu.expo * lum(c));
  return vec3f(.25 * y.r + .5 * y.g + .25 * y.b, .5 * y.r - .5 * y.b, -.25 * y.r + .5 * y.g - .25 * y.b);
}
fn expand(q: vec3f) -> vec3f {
  let y = max(vec3f(q.x + q.y - q.z, q.x + q.z, q.x - q.y - q.z), vec3f(0.));
  return y / (tu.expo * max(1. - lum(y), 1e-3));
}
fn at(p: vec2i) -> vec4f {
  let q = clamp(p, vec2i(0), vec2i(tu.res) - 1);
  return raw[u32(q.y) * u32(tu.res.x) + u32(q.x)];
}
fn hist_at(p: vec2i) -> vec4f {
  let q = clamp(p, vec2i(0), vec2i(tu.res) - 1);
  return hist[tu.rd * u32(tu.res.x * tu.res.y) + u32(q.y) * u32(tu.res.x) + u32(q.x)];
}
// Catmull-Rom weights of the 4 texels around a sample at fraction f past the second one
fn cr(f: f32) -> vec4f {
  return vec4f(f * (-.5 + f * (1. - .5 * f)), 1. + f * f * (-2.5 + 1.5 * f), f * (.5 + f * (2. - 1.5 * f)), f * f * (-.5 + .5 * f));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (f32(gid.x) >= tu.res.x || f32(gid.y) >= tu.res.y) { return; }
  let ip = vec2i(gid.xy); let di = gid.y * u32(tu.res.x) + gid.x;
  let x = raw[di];
  // 3x3 neighbourhood: moments and bounds of the samples, and the nearest surface (its motion moves the pixel, so
  // an edge's history follows the foreground)
  var m1 = vec3f(0.); var m2 = vec3f(0.); var lo = vec3f(1e9); var hi = vec3f(-1e9);
  var dmin = 1e30; var omin = vec2i(0);
  for (var j = 0; j < 9; j++) {
    let o = vec2i(j % 3, j / 3) - 1;
    let s = at(ip + o);
    let y = compress(s.rgb);
    m1 += y; m2 += y * y; lo = min(lo, y); hi = max(hi, y);
    if (s.w < dmin) { dmin = s.w; omin = o; }
  }
  let mu = m1 / 9.; let sd = sqrt(max(m2 / 9. - mu * mu, vec3f(0.)));
  var c = x.rgb; var cnt = 1.;
  if (tu.valid != 0u) {
    // the nearest surface's point, from its sample's ray and depth, in the previous image
    let ps = vec2f(ip + omin) + .5 + tu.jit;
    let p = tu.eye.xyz + cam_dir(ps, tu.res, tu.tan_h, tu.rt.xyz, tu.up.xyz, tu.fw.xyz) * min(dmin, 1e9);
    let pp = cam_px(p, tu.prev_eye.xyz, tu.prev_rt.xyz, tu.prev_up.xyz, tu.prev_fw.xyz, tu.res, tu.tan_h);
    let pv = vec2f(ip) + .5 + (pp.xy - ps);            // this pixel's centre, moved as that surface moved
    if (pp.z > 0. && all(pv >= vec2f(0.)) && all(pv < tu.res)) {
      let n0 = hist_at(vec2i(floor(pv))).w;   // frames the history there holds (0: none)
      if (n0 >= 1.) {
        // history at pv: Catmull-Rom over the 4x4 texels around it (sharp under motion; exact at texel centres)
        let hp = pv - .5; let b = vec2i(floor(hp)); let wx = cr(hp.x - f32(b.x)); let wy = cr(hp.y - f32(b.y));
        var H = vec3f(0.);
        for (var j = 0; j < 16; j++) {
          let o = vec2i(j & 3, j >> 2);
          H += wx[o.x] * wy[o.y] * hist_at(b + o - 1).rgb;
        }
        // clip toward the neighbourhood mean into its variance box (1 standard deviation, within the min/max)
        let yh = compress(max(H, vec3f(0.)));
        let bl = max(mu - sd, lo); let bh = min(mu + sd, hi);
        let ctr = .5 * (bl + bh); let ext = max(.5 * (bh - bl), vec3f(1e-6));
        let v = yh - ctr; let k = max(abs(v.x) / ext.x, max(abs(v.y) / ext.y, abs(v.z) / ext.z));
        var Hc = max(H, vec3f(0.));
        if (k > 1.) { Hc = expand(ctr + v / k); }
        cnt = min(n0 + 1., N_MAX);
        c = mix(Hc, x.rgb, 1. / cnt);
      }
    }
  }
  c = min(c, vec3f(6e4));
  hist[(1u - tu.rd) * u32(tu.res.x * tu.res.y) + di] = vec4f(c, cnt);
  hdr[di] = vec4f(c, x.w);
  textureStore(out_tex, ip, vec4f(tonemap(c), 1.));
}
