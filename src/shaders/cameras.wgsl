// The cameras that look at the world this frame (cameras.rs). What the world holds (cells, probes, slots, lists, field
// bricks) belongs to none of them: each only asks for some of it, and a thing's place in an order is its best over all
// cameras. A pass that reads them declares the binding as `cams`: var<storage, read> of array<Camera>.
struct Camera {
  eye: vec4f,   // w = tan of half the vertical field of view
  fw: vec4f,    // w = a pixel's width over its distance
  rt: vec4f,    // w = width / height
  up: vec4f,
}
// How far p lies outside camera c's frustum (its side planes through the eye, and the eye's plane): <= 0 inside.
fn cam_outside(c: Camera, p: vec3f) -> f32 {
  let d = p - c.eye.xyz; let z = dot(d, c.fw.xyz); let t = vec2f(c.eye.w * c.rt.w, c.eye.w);
  let s = (abs(vec2f(dot(d, c.rt.xyz), dot(d, c.up.xyz))) - t * z) / sqrt(1. + t * t);
  return max(max(s.x, s.y), -z);
}
// The least over the cameras: how far a ball of radius r at p lies outside the frustum (0: in some view), and how far
// p is from the eye.
fn cams_outside(p: vec3f, r: f32) -> f32 {
  var o = 1e30;
  for (var i = 0u; i < arrayLength(&cams); i++) { o = min(o, cam_outside(cams[i], p) - r); }
  return max(o, 0.);
}
fn cams_distance(p: vec3f) -> f32 {
  var d = 1e30;
  for (var i = 0u; i < arrayLength(&cams); i++) { d = min(d, distance(p, cams[i].eye.xyz)); }
  return d;
}
