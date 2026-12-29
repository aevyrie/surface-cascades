// Pinhole camera shared by the view pass, the raster and the TAA resolve (view.wgsl, raster.wgsl, taa.wgsl): the ray through a point of
// the image, and a world point's position in another frame's image (reprojection). Image positions are continuous
// pixel coordinates, x right and y down, pixel i covering [i, i + 1). tan_h: tangent of the half vertical field of
// view; rt, up, fw: the camera's basis.
fn cam_dir(px: vec2f, res: vec2f, tan_h: f32, rt: vec3f, up: vec3f, fw: vec3f) -> vec3f {
  let uv = vec2f(px.x / res.x, 1. - px.y / res.y) * 2. - 1.;
  return normalize(rt * (uv.x * tan_h * res.x / res.y) + up * (uv.y * tan_h) + fw);
}
// image position of p seen from eye (xy) and its depth along fw (z; z <= 0: behind the camera, xy meaningless)
fn cam_px(p: vec3f, eye: vec3f, rt: vec3f, up: vec3f, fw: vec3f, res: vec2f, tan_h: f32) -> vec3f {
  let d = p - eye; let z = dot(d, fw);
  let sx = dot(d, rt) / (z * tan_h * res.x / res.y); let sy = dot(d, up) / (z * tan_h);
  return vec3f(vec2f(sx * .5 + .5, .5 - sy * .5) * res, z);
}
