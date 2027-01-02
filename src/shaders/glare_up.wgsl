// The lens glare (flare.wgsl) scaled up to the image: a texel of it spans many pixels (24 at 3056 across), where bilinear
// reads show as creases along its texels. A cubic B-spline has none (its slope and curvature are continuous) and never
// overshoots; in four bilinear reads, each placed between two texels by their weights.
fn glare_up(tex: texture_2d<f32>, s: sampler, uv: vec2f) -> vec3f {
  let n = vec2f(textureDimensions(tex)); let g = uv * n - .5; let c = floor(g); let t = g - c;
  let w0 = (1. - t) * (1. - t) * (1. - t) / 6.; let w1 = (4. - 3. * t * t * (2. - t)) / 6.;
  let w3 = t * t * t / 6.; let lo = w0 + w1; let hi = 1. - lo; let w2 = hi - w3;
  let a = (c - .5 + w1 / lo) / n; let b = (c + 1.5 + w3 / hi) / n;
  return lo.y * (lo.x * textureSampleLevel(tex, s, vec2f(a.x, a.y), 0.).rgb + hi.x * textureSampleLevel(tex, s, vec2f(b.x, a.y), 0.).rgb)
       + hi.y * (lo.x * textureSampleLevel(tex, s, vec2f(a.x, b.y), 0.).rgb + hi.x * textureSampleLevel(tex, s, vec2f(b.x, b.y), 0.).rgb);
}
