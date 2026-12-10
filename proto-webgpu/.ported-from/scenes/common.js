// Shared helpers for scenes: SDF primitives (JS + GLSL with identical behaviour) and the light uniforms.
import { U } from '../gl.js';

export function sdBox(px, py, pz, bx, by, bz) {
  const qx = Math.abs(px) - bx, qy = Math.abs(py) - by, qz = Math.abs(pz) - bz;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, Math.max(qy, qz)), 0);
}
export function sdSphere(px, py, pz, r) { return Math.hypot(px, py, pz) - r; }

export const SDF_LIB = `
float sdBox(vec3 p, vec3 b){vec3 q=abs(p)-b;return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.);}
float sdSphere(vec3 p, float r){return length(p)-r;}
// union keeping the material id of the closer surface
vec2 opU(vec2 a, vec2 b){return a.x<b.x?a:b;}
`;

// Direct lights. Every scene includes this (via SDF_LIB users) and fills it in bind() with bindLights().
//  - Sun: uSunDir points toward the sun; uSunCol is irradiance on a surface facing it (0 = no sun).
//  - Sphere lights: small emitters lit directly (shadow rays) instead of through the cascades, to avoid
//    aliasing. uLightPosR = (center, radius), uLightCol = emitted radiance.
// Scenes also define `bool isDirectLight(float id)` so cascade rays that hit a sphere light don't count
// its emission (it is already added directly).
export const LIGHTS_GLSL = `
uniform vec3 uSunDir; uniform vec3 uSunCol;
#define MAX_LIGHTS 8
uniform int uNumLights; uniform vec4 uLightPosR[MAX_LIGHTS]; uniform vec3 uLightCol[MAX_LIGHTS];
`;

// lights: { sunDir:[x,y,z], sunCol:[r,g,b], spheres:[{pos:[x,y,z], r, col:[r,g,b]}] }
export function bindLights(gl, prog, lights) {
  gl.uniform3fv(U(gl, prog, 'uSunDir'), lights.sunDir || [0, 1, 0]);
  gl.uniform3fv(U(gl, prog, 'uSunCol'), lights.sunCol || [0, 0, 0]);
  const s = (lights.spheres || []).slice(0, 8);
  gl.uniform1i(U(gl, prog, 'uNumLights'), s.length);
  if (s.length) {
    gl.uniform4fv(U(gl, prog, 'uLightPosR'), s.flatMap(l => [...l.pos, l.r]));
    gl.uniform3fv(U(gl, prog, 'uLightCol'), s.flatMap(l => l.col));
  }
}
