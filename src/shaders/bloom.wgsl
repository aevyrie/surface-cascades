// Bloom on the view's linear radiance (bloom.rs). A mip chain at 1/2 .. 1/64 resolution: `down0` reads the hdr
// buffer (4x4 block as four 2x2 boxes, Karis-weighted so isolated bright pixels don't flicker), `down` is the 13-tap
// filter on the previous level, `up` adds the tent-filtered coarser level to each level's own, and `composite` blends
// the result into the image without a threshold, energy-conserving (mix(c, bloom, k)), and tonemaps it.
struct BU { src_texel: vec2f, k: f32, expo: f32, dst: vec2u, src: vec2u, levels: f32, _p0: f32, _p1: f32, _p2: f32 }
@group(0) @binding(0) var<uniform> bu: BU;
@group(0) @binding(1) var<storage, read> hdr: array<vec4f>;
@group(0) @binding(2) var tex_a: texture_2d<f32>;   // down: previous level; up: coarser up level; composite: up 0
@group(0) @binding(3) var tex_b: texture_2d<f32>;   // up: this level's down
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var dst: texture_storage_2d<rgba16float, write>;

fn px(p: vec2i) -> vec3f {
  let q = clamp(p, vec2i(0), vec2i(bu.src) - 1);
  return min(hdr[u32(q.y) * bu.src.x + u32(q.x)].rgb, vec3f(6e4));
}
fn karis(c: vec3f) -> f32 { return 1. / (1. + dot(c, vec3f(.2126, .7152, .0722))); }

@compute @workgroup_size(8, 8)
fn down0(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= bu.dst)) { return; }
  let o = vec2i(gid.xy) * 2 - 1;
  var acc = vec3f(0.); var ws = 0.;
  for (var j = 0; j < 4; j++) {
    let b = o + 2 * vec2i(j & 1, j >> 1);
    let c = .25 * (px(b) + px(b + vec2i(1, 0)) + px(b + vec2i(0, 1)) + px(b + vec2i(1, 1)));
    let w = karis(c); acc += w * c; ws += w;
  }
  textureStore(dst, gid.xy, vec4f(acc / ws, 1.));
}

fn s(uv: vec2f, o: vec2f) -> vec3f { return textureSampleLevel(tex_a, samp, uv + o * bu.src_texel, 0.).rgb; }

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= bu.dst)) { return; }
  let uv = (vec2f(gid.xy) + .5) / vec2f(bu.dst);
  let c = s(uv, vec2f(0.));
  let inner = s(uv, vec2f(-1., -1.)) + s(uv, vec2f(1., -1.)) + s(uv, vec2f(-1., 1.)) + s(uv, vec2f(1., 1.));
  let outer = s(uv, vec2f(-2., -2.)) + s(uv, vec2f(2., -2.)) + s(uv, vec2f(-2., 2.)) + s(uv, vec2f(2., 2.));
  let edge = s(uv, vec2f(-2., 0.)) + s(uv, vec2f(2., 0.)) + s(uv, vec2f(0., -2.)) + s(uv, vec2f(0., 2.));
  textureStore(dst, gid.xy, vec4f(.125 * c + .125 * inner + .03125 * outer + .0625 * edge, 1.));
}

fn tent(uv: vec2f) -> vec3f {
  return (4. * s(uv, vec2f(0.))
    + 2. * (s(uv, vec2f(-1., 0.)) + s(uv, vec2f(1., 0.)) + s(uv, vec2f(0., -1.)) + s(uv, vec2f(0., 1.)))
    + s(uv, vec2f(-1., -1.)) + s(uv, vec2f(1., -1.)) + s(uv, vec2f(-1., 1.)) + s(uv, vec2f(1., 1.))) / 16.;
}

@compute @workgroup_size(8, 8)
fn up(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= bu.dst)) { return; }
  let uv = (vec2f(gid.xy) + .5) / vec2f(bu.dst);
  textureStore(dst, gid.xy, vec4f(textureLoad(tex_b, gid.xy, 0).rgb + tent(uv), 1.));
}

fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * bu.expo); }

@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= bu.dst)) { return; }
  let uv = (vec2f(gid.xy) + .5) / vec2f(bu.dst);
  let c = hdr[gid.y * bu.dst.x + gid.x].rgb;
  let b = tent(uv) / bu.levels;   // up 0 sums all levels: their mean
  textureStore(dst, gid.xy, vec4f(tonemap(mix(c, b, bu.k)), 1.));
}
