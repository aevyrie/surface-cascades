fn sd_box(p: vec3f, b: vec3f) -> f32 { let q = abs(p) - b; return length(max(q, vec3f(0.))) + min(max(q.x, max(q.y, q.z)), 0.); }
fn sd_sphere(p: vec3f, r: f32) -> f32 { return length(p) - r; }
// union keeping the material id of the closer surface
fn op_u(a: vec2f, b: vec2f) -> vec2f { return select(b, a, a.x < b.x); }
// GLSL mod(): x - y*floor(x/y) (WGSL `%` truncates toward zero)
fn mod_f(x: f32, y: f32) -> f32 { return x - y * floor(x / y); }
fn sd_capsule(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 { let pa = p - a; let ba = b - a; let h = clamp(dot(pa, ba) / dot(ba, ba), 0., 1.); return length(pa - ba * h) - r; }
// torus in the xz plane, axis y
fn sd_torus(p: vec3f, big_r: f32, r: f32) -> f32 { return length(vec2f(length(p.xz) - big_r, p.y)) - r; }
