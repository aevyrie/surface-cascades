// Lens glare by FFT convolution of the view's linear radiance (flare.rs), as in bevy_lens_flare.
//
// Its input is the view pass's samples, before temporal antialiasing (the `samples` texture, TAA's input). The grid is
// N x N with the image region (averaged down from the samples) in its top left corner; the rest is zero, which keeps
// the circular convolution from wrapping light around the screen's edges. Red and green are packed into one complex
// number (R + iG), blue into another (B + 0i), so one complex FFT transforms all three channels. Every frame:
// 1. `rows_forward`: each row of the image region is averaged down and transformed along x. Rows below the region
//    are zero and never stored: the result is N columns of H = N / 2 values, stored column by column.
// 2. `columns_glare`: each workgroup takes a column of frequencies kx and its mirror column -kx, transforms both
//    along y, multiplies them by the glare kernel's spectrum (separating red from green needs the spectrum at -k,
//    which is in the mirror column), transforms both back and stores the image region's rows.
// 3. `rows_inverse`: each row of the image region is transformed back along x and written to the glare texture.
// 4. Each sample keeps `1 - intensity` of its light and gets `intensity` times the glare (bilinear from the region).
//    `intensity` is the glare's share of the light, set from the lens's diffraction (flare.rs glare_fraction). TAA
//    does this as it reads its samples (taa.wgsl), so the glare goes through its history with the image; with TAA
//    off, `composite` does it on the hdr buffer and tonemaps into the displayed image.
//
// With `fireflies` set, the downsample limits each pixel's luminance to the brightest of its eight neighbours': a lone
// bright pixel (specular aliasing, which comes and goes from frame to frame) spreads no more glare than its
// surroundings, while a light more than a pixel across keeps all of its own.
//
// Each FFT is held in workgroup memory and transformed after a bit-reversed load with Cooley-Tukey butterflies, two
// radix-2 stages at a time as one radix-4 stage: a thread loads four elements, does both stages' butterflies on them
// in registers and stores them back, which halves the trips through workgroup memory and the barriers. The
// downsample, the multiply and the copy into the texture are done in the FFT passes' loads and stores, the spectrum
// never leaves workgroup memory, and every pass reads its input contiguously (the transposes are in the stores).

const N: u32 = 256u;      // flare.rs sets N
const LOG2_N: u32 = 8u;   // flare.rs sets LOG2_N
// threads per workgroup
const H: u32 = N / 2u;
// radix-4 butterflies per line and stage
const Q: u32 = N / 4u;
const PI: f32 = 3.141592653589793;

struct FU { region: vec2u, res: vec2u, intensity: f32, expo: f32, fireflies: u32, _p: f32 }
@group(0) @binding(0) var<uniform> fu: FU;
// the view pass's samples (rgb, w = depth)
@group(0) @binding(1) var samples: texture_2d<f32>;
// rows_forward: the row transforms, column-major (kx * H + y); columns_glare: the column results, row-major
// (y * N + kx)
@group(0) @binding(2) var<storage, read_write> data: array<vec4f>;
// the previous pass's `data`
@group(0) @binding(3) var<storage, read> src: array<vec4f>;
// the glare kernel's spectrum, columns 0 ..= N / 2 (kx * N + ky; the rest follow from K(-k) = K(k)): real, one
// half float per channel, (r, g) and (b, 0)
@group(0) @binding(4) var<storage, read> glare_kernel: array<vec2u>;
@group(0) @binding(5) var glare_tex: texture_2d<f32>;
@group(0) @binding(6) var samp: sampler;
// rows_inverse: the glare texture; composite: the displayed image
@group(0) @binding(7) var dst: texture_storage_2d<rgba16float, write>;
// composite (TAA off): the resolved image, which it adds the glare to
@group(0) @binding(8) var<storage, read_write> hdr: array<vec4f>;

// two lines: [0, N) and [N, 2N)
var<workgroup> lines: array<vec4f, 2u * N>;

fn complex_mul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Both complex numbers of `v` times `w`.
fn times(w: vec2f, v: vec4f) -> vec4f { return vec4f(complex_mul(w, v.xy), complex_mul(w, v.zw)); }

// The bit-reversed position of element `i`.
fn slot(i: u32) -> u32 { return reverseBits(i) >> (32u - LOG2_N); }

// Transforms the first `count` (1 or 2) lines, each loaded in bit-reversed order. `sign` is -1 for the forward
// transform and 1 for the inverse; the inverse's 1 / N scale is left to the caller's store. Thread `t` does radix-4
// group `t % Q` of line `t / Q`; with one line, threads Q and up only wait at the barriers. An odd last radix-2 stage
// (LOG2_N odd) is done alone.
fn butterflies(sign: f32, t: u32, count: u32) {
  workgroupBarrier();
  let g = t % Q;
  let base = (t / Q) * N;
  let busy = t < count * Q;
  var half = 1u;
  // the stages of span `half` and `2 half`, over blocks of `4 half` elements
  for (; 2u * half < N; half <<= 2u) {
    if (busy) {
      let k = g & (half - 1u);
      let i = base + ((g - k) << 2u) + k;
      let angle = sign * PI * f32(k) / f32(2u * half);
      let w2 = vec2f(cos(angle), sin(angle));
      let w1 = complex_mul(w2, w2);
      let a0 = lines[i];
      let a1 = times(w1, lines[i + half]);
      let a2 = lines[i + 2u * half];
      let a3 = times(w1, lines[i + 3u * half]);
      let b0 = a0 + a1;
      let b1 = a0 - a1;
      let b2 = times(w2, a2 + a3);
      // the second pair's twiddle is a quarter turn further on
      let b3 = times(complex_mul(w2, vec2f(0., sign)), a2 - a3);
      lines[i] = b0 + b2;
      lines[i + 2u * half] = b0 - b2;
      lines[i + half] = b1 + b3;
      lines[i + 3u * half] = b1 - b3;
    }
    workgroupBarrier();
  }
  for (; half < N; half <<= 1u) {
    if (busy) {
      for (var b = g; b < N / 2u; b += Q) {
        let k = b & (half - 1u);
        let i0 = base + ((b - k) << 1u) + k;
        let angle = sign * PI * f32(k) / f32(half);
        let c = times(vec2f(cos(angle), sin(angle)), lines[i0 + half]);
        let a = lines[i0];
        lines[i0] = a + c;
        lines[i0 + half] = a - c;
      }
    }
    workgroupBarrier();
  }
}

fn lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }

// Sample `p`'s light, clamped like the tonemap's input, so one non-finite sample can't spread over the whole spectrum.
fn sample_at(p: vec2u) -> vec3f { return clamp(textureLoad(samples, p, 0).rgb, vec3f(0.), vec3f(6e4)); }

// Pixel `p`'s light for the glare: with `fireflies`, its luminance at most its brightest neighbour's.
fn pixel(p: vec2u) -> vec3f {
  let c = sample_at(p);
  if (fu.fireflies == 0u) { return c; }
  var brightest = 0.;
  for (var j = 0u; j < 9u; j++) {
    let q = vec2i(p) + vec2i(i32(j % 3u), i32(j / 3u)) - 1;
    if (j != 4u && all(q >= vec2i(0)) && all(q < vec2i(fu.res))) { brightest = max(brightest, lum(sample_at(vec2u(q)))); }
  }
  return c * min(1., brightest / max(lum(c), 1e-6));
}

// The image averaged over grid texel `t` of the image region: the mean of the pixels whose block it is (the blocks
// partition the image, so every pixel's light enters the grid once). A bilinear read at the corner between four pixels
// is their mean; an odd block's last column and row are read at their pixels' centres, and count half.
fn downsample(t: vec2u) -> vec4f {
  let lo = t * fu.res / fu.region;
  let hi = max((t + 1u) * fu.res / fu.region, lo + 1u);
  let step = select(2u, 1u, fu.fireflies != 0u);
  var c = vec3f(0.);
  for (var y = lo.y; y < hi.y; y += step) {
    for (var x = lo.x; x < hi.x; x += step) {
      let p = vec2u(x, y); let n = min(hi - p, vec2u(step));
      if (step == 1u) { c += pixel(p); continue; }
      let s = textureSampleLevel(samples, samp, (vec2f(p) + .5 * vec2f(n)) / vec2f(fu.res), 0.).rgb;
      c += clamp(s, vec3f(0.), vec3f(6e4)) * f32(n.x * n.y);
    }
  }
  let n = hi - lo;
  return vec4f(c / f32(n.x * n.y), 0.);
}

@compute @workgroup_size(H, 1, 1)
fn rows_forward(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let y = group.x;
  for (var x = t; x < N; x += H) {
    var value = vec4f(0.);
    if (x < fu.region.x) { value = downsample(vec2u(x, y)); }
    lines[slot(x)] = value;
  }
  butterflies(-1., t, 1u);
  for (var k = t; k < N; k += H) { data[k * H + y] = lines[k]; }
}

// Spectrum `s` at k times the glare kernel's spectrum `k`, with `sm` the spectrum at -k. The red and green channels
// share one complex FFT but have different kernels. Both kernels are real and symmetric, so with X the packed
// spectrum and X' = conj(X(-k)):
//   R(k) = (X + X') / 2,   G(k) = (X - X') / 2i
//   R K_r + i G K_g = X (K_r + K_g) / 2 + X' (K_r - K_g) / 2
fn kernel_at(i: u32) -> vec4f {
  let p = glare_kernel[i];
  return vec4f(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn times_glare(s: vec4f, sm: vec4f, k: vec4f) -> vec4f {
  let conj_sm = vec2f(sm.x, -sm.y);
  let rg = s.xy * (k.r + k.g) * .5 + conj_sm * (k.r - k.g) * .5;
  return vec4f(rg, s.zw * k.b);
}

// Workgroups 0 ..= N / 2: column a (line 0) and its mirror column b = -a (line 1; columns 0 and N / 2 are their own
// mirrors).
@compute @workgroup_size(H, 1, 1)
fn columns_glare(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let a = group.x;
  let b = (N - a) % N;
  for (var y = t; y < N; y += H) {
    var va = vec4f(0.);
    var vb = vec4f(0.);
    if (y < fu.region.y) { va = src[a * H + y]; vb = src[b * H + y]; }
    lines[slot(y)] = va;
    lines[N + slot(y)] = vb;
  }
  butterflies(-1., t, 2u);
  // each thread multiplies frequencies t and t + H of both columns: (a, k) mirrors (b, -k), so column b's kernel is
  // column a's read at -k
  let k0 = t;
  let k1 = t + H;
  let m0 = (N - k0) % N;
  let m1 = N - k1;
  let pa0 = times_glare(lines[k0], lines[N + m0], kernel_at(a * N + k0));
  let pa1 = times_glare(lines[k1], lines[N + m1], kernel_at(a * N + k1));
  let pb0 = times_glare(lines[N + k0], lines[m0], kernel_at(a * N + m0));
  let pb1 = times_glare(lines[N + k1], lines[m1], kernel_at(a * N + m1));
  workgroupBarrier();
  lines[slot(k0)] = pa0;
  lines[slot(k1)] = pa1;
  lines[N + slot(k0)] = pb0;
  lines[N + slot(k1)] = pb1;
  butterflies(1., t, 2u);
  // only the image region's rows are transformed back
  for (var y = t; y < fu.region.y; y += H) {
    data[y * N + a] = lines[y] * (1. / f32(N));
    if (b != a) { data[y * N + b] = lines[N + y] * (1. / f32(N)); }
  }
}

@compute @workgroup_size(H, 1, 1)
fn rows_inverse(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let y = group.x;
  for (var k = t; k < N; k += H) { lines[slot(k)] = src[y * N + k]; }
  butterflies(1., t, 1u);
  for (var x = t; x < fu.region.x; x += H) {
    // real parts: red and blue; imaginary part of the first: green
    let value = lines[x] * (1. / f32(N));
    textureStore(dst, vec2u(x, y), vec4f(max(value.xyz, vec3f(0.)), 1.));
  }
}

fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * fu.expo); }

// TAA off: the glare added to the hdr buffer (as taa.wgsl adds it to its samples), and the result tonemapped into the
// displayed image.
@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= fu.res)) { return; }
  let i = gid.y * fu.res.x + gid.x;
  let s = hdr[i];
  let uv = (vec2f(gid.xy) + .5) / vec2f(fu.res);
  let glare = textureSampleLevel(glare_tex, samp, uv, 0.).rgb;
  let c = s.rgb * (1. - fu.intensity) + glare * fu.intensity;
  hdr[i] = vec4f(c, s.w);
  textureStore(dst, gid.xy, vec4f(tonemap(c), 1.));
}
