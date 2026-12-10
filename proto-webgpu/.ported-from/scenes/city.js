// City block grid for performance: 70 m × 70 m, 5×5 blocks on a 14 m pitch with 4–7 m streets between them.
// Each block has one hollow building (5 variants, 8–20 m tall) with floor slabs every 4 m, window bands on the
// upper floors and an open ground-floor storefront through both long sides, so you can see (and the cascades
// must light) the interiors. Two variants have rough metallic cladding (steel, copper) for glossy tests.
// Moving (state.lightOn): 6 cars (rough metallic paint) driving the streets and 4 small coloured sphere lights
// (direct, isDirectLight) drifting over intersections at 6-8 m. Sun + sky.
//
// Distance field: domain repetition over the block grid. Each evaluation looks at the point's own block and
// its 3 nearest neighbours (2×2); every building sits ≥ 2 m inside its 14 m cell, so anything farther is at
// least (distance to the 2×2 region's edge + 2 m) away, which we use as an upper cap. JS and GLSL are the
// same code path. Walls/slabs are 0.4 m thick, thinner than s0, so expect some leaks into interiors.
//
// Probes: s0 = 0.5 m → cascade-0 grid 140×48×140 (0.94 M cells). See the stats table for probe counts.
import { sdBox, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

const mod = (a, b) => a - b * Math.floor(a / b);
const P = 14, N = 5, X0 = -35;
const HX = [5, 4, 4.5, 3.5, 5], HZ = [4, 5, 3.5, 5, 4.5], HH = [8, 16, 12, 20, 8];
const variant = (ix, iz) => (ix * 3 + iz * 5 + ix * iz) % 5;
const SUN = (() => { const v = [0.45, 0.8, 0.35], l = Math.hypot(...v); return v.map(c => c / l); })();

// One building in block-local coordinates (qx, qz relative to the block centre; y absolute).
function bld(qx, y, qz, v) {
  const hx = HX[v], hz = HZ[v], H = HH[v], t = 0.4;
  const o = sdBox(qx, y - H * 0.5, qz, hx, H * 0.5, hz);
  const inr = sdBox(qx, y - (H - t) * 0.5, qz, hx - t, (H - t) * 0.5, hz - t);
  let d = Math.max(o, -inr);
  d = Math.min(d, Math.max(Math.abs(mod(y + 2, 4) - 2) - t * 0.5, inr));                        // floor slabs
  d = Math.max(d, -sdBox(qx, y - 1.6, qz, hx - 1, 1.6, hz + 1));                                  // storefront
  const wy = Math.abs(mod(y, 4) - 2.2) - 0.8;
  const wz = Math.max(Math.max(Math.abs(mod(qx + 1.25, 2.5) - 1.25) - 0.7, wy),
    Math.max(Math.max(hz - t - 0.05 - Math.abs(qz), Math.abs(qx) - (hx - 0.8)), 3.9 - y));
  const wx = Math.max(Math.max(Math.abs(mod(qz + 1.25, 2.5) - 1.25) - 0.7, wy),
    Math.max(Math.max(hx - t - 0.05 - Math.abs(qx), Math.abs(qz) - (hz - 0.8)), 3.9 - y));
  return Math.max(d, -Math.min(wz, wx));                                                          // windows
}
function cellBld(ix, iz, x, y, z) {
  if (ix < 0 || iz < 0 || ix >= N || iz >= N) return 1e9;
  return bld(x - (X0 + (ix + 0.5) * P), y, z - (X0 + (iz + 0.5) * P), variant(ix, iz));
}
function city(x, y, z) {
  const gx = (x - X0) / P, gz = (z - X0) / P;
  const ix = Math.floor(gx), iz = Math.floor(gz);
  const jx = gx - ix > 0.5 ? ix + 1 : ix - 1, jz = gz - iz > 0.5 ? iz + 1 : iz - 1;
  let d = Math.min(cellBld(ix, iz, x, y, z), cellBld(jx, iz, x, y, z), cellBld(ix, jz, x, y, z), cellBld(jx, jz, x, y, z));
  const bx = P * (0.5 + Math.abs(gx - ix - 0.5)), bz = P * (0.5 + Math.abs(gz - iz - 0.5));
  return Math.min(d, Math.min(bx, bz) + 2);
}

// Streets run along x = X0 + k*P and z = X0 + k*P, k = 1..4.
const CARS = [
  { ax: 0, lane: -21 + 1.0, speed: 6, off: 0, col: 0 },
  { ax: 0, lane: 7 - 1.0, speed: -5, off: 20, col: 1 },
  { ax: 0, lane: 21 + 1.0, speed: 7, off: 45, col: 2 },
  { ax: 1, lane: -7 + 1.0, speed: 5.5, off: 10, col: 3 },
  { ax: 1, lane: 7 - 1.0, speed: -6.5, off: 33, col: 4 },
  { ax: 1, lane: 21 + 1.0, speed: 4.5, off: 55, col: 5 },
];
const DRONES = [
  { c: [-7, 7], col: [60, 15, 50] }, { c: [7, -7], col: [10, 45, 60] },
  { c: [7, 21], col: [70, 35, 8] }, { c: [-21, -7], col: [50, 50, 45] },
];

function movers(time) {
  const s = time * 0.001;
  const cars = CARS.map(c => {
    const u = X0 + mod(c.speed * s + c.off, 2 * -X0);
    return c.ax === 0 ? [u, c.lane, 0, c.col] : [c.lane, u, 1, c.col];
  });
  const lights = DRONES.map((d, i) => ({
    pos: [d.c[0] + 1.5 * Math.cos(s * 0.5 + i), 7 + Math.sin(s * 0.9 + 2 * i), d.c[1] + 1.5 * Math.sin(s * 0.5 + i)],
    r: 0.3, col: d.col,
  }));
  return { cars, lights };
}

export default {
  name: 'City (perf)',
  bounds: { min: [-35, -0.25, -35], size: [70, 24, 70] },
  probes: { s0: 0.5, levels: 5 },
  camera: { target: [0, 3, 0], yaw: 0.7, pitch: 0.45, dist: 32, maxDist: 70 },

  sdf(x, y, z) { return Math.min(y, city(x, y, z)); },

  glsl: SDF_LIB + LIGHTS_GLSL + `
uniform vec4 uCars[6]; uniform bool uMove;
// ids: 0 ground, 1 buildings, 10+i cars, 20+i sphere lights
const float HX[5]=float[5](5.,4.,4.5,3.5,5.), HZ[5]=float[5](4.,5.,3.5,5.,4.5), HH[5]=float[5](8.,16.,12.,20.,8.);
int variant(int ix,int iz){ return (ix*3+iz*5+ix*iz)%5; }
float bld(vec3 q, int v){
  float hx=HX[v], hz=HZ[v], H=HH[v], t=.4;
  float o=sdBox(q-vec3(0,H*.5,0),vec3(hx,H*.5,hz));
  float inr=sdBox(q-vec3(0,(H-t)*.5,0),vec3(hx-t,(H-t)*.5,hz-t));
  float d=max(o,-inr);
  d=min(d,max(abs(mod(q.y+2.,4.)-2.)-t*.5,inr));
  d=max(d,-sdBox(q-vec3(0,1.6,0),vec3(hx-1.,1.6,hz+1.)));
  float wy=abs(mod(q.y,4.)-2.2)-.8;
  float wz=max(max(abs(mod(q.x+1.25,2.5)-1.25)-.7,wy),max(max(hz-t-.05-abs(q.z),abs(q.x)-(hx-.8)),3.9-q.y));
  float wx=max(max(abs(mod(q.z+1.25,2.5)-1.25)-.7,wy),max(max(hx-t-.05-abs(q.x),abs(q.z)-(hz-.8)),3.9-q.y));
  return max(d,-min(wz,wx));
}
float cellBld(int ix,int iz,vec3 p){
  if(ix<0||iz<0||ix>=5||iz>=5) return 1e9;
  return bld(vec3(p.x-(-35.+(float(ix)+.5)*14.),p.y,p.z-(-35.+(float(iz)+.5)*14.)),variant(ix,iz));
}
float city(vec3 p){
  float gx=(p.x+35.)/14., gz=(p.z+35.)/14.;
  int ix=int(floor(gx)), iz=int(floor(gz));
  int jx=gx-float(ix)>.5?ix+1:ix-1, jz=gz-float(iz)>.5?iz+1:iz-1;
  float d=min(min(cellBld(ix,iz,p),cellBld(jx,iz,p)),min(cellBld(ix,jz,p),cellBld(jx,jz,p)));
  float bx=14.*(.5+abs(gx-float(ix)-.5)), bz=14.*(.5+abs(gz-float(iz)-.5));
  return min(d,min(bx,bz)+2.);
}
vec2 sceneStatic(vec3 p){ return opU(vec2(p.y,0.),vec2(city(p),1.)); }
float car(vec3 p, vec4 c){
  vec3 q=p-vec3(c.x,0,c.y); if(c.z>.5) q.xz=q.zx;
  return min(sdBox(q-vec3(0,.55,0),vec3(1.9,.3,.75))-.1,sdBox(q-vec3(-.2,1.05,0),vec3(1.,.25,.65))-.08);
}
vec2 sceneDynamic(vec3 p){
  if(!uMove) return vec2(1e9,-1.);
  vec2 r=vec2(1e9,-1.);
  for(int i=0;i<6;i++) r=opU(r,vec2(car(p,uCars[i]),10.+float(i)));
  for(int i=0;i<MAX_LIGHTS;i++){ if(i>=uNumLights) break; r=opU(r,vec2(sdSphere(p-uLightPosR[i].xyz,uLightPosR[i].w),20.+float(i))); }
  return r;
}
const vec3 CARCOL[6]=vec3[6](vec3(.8,.05,.04),vec3(.05,.2,.8),vec3(.95,.75,.1),vec3(.1,.6,.2),vec3(.9,.9,.9),vec3(.9,.4,.05));
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.6); em=vec3(0); rough=1.; metal=0.;
  float gx=(p.x+35.)/14., gz=(p.z+35.)/14.;
  int ix=clamp(int(floor(gx)),0,4), iz=clamp(int(floor(gz)),0,4), v=variant(ix,iz);
  vec3 q=vec3(p.x-(-35.+(float(ix)+.5)*14.),p.y,p.z-(-35.+(float(iz)+.5)*14.));
  float hx=HX[v], hz=HZ[v], H=HH[v];
  bool inFoot=abs(q.x)<hx && abs(q.z)<hz;
  if(id<.5){
    if(inFoot) alb=vec3(.55,.42,.3);                                       // interior floor
    else if(abs(q.x)<hx+1.5 && abs(q.z)<hz+1.5) alb=vec3(.55,.54,.5);      // sidewalk
    else alb=vec3(.13,.13,.14);                                            // asphalt
  } else if(id<1.5){
    float o=sdBox(q-vec3(0,H*.5,0),vec3(hx,H*.5,hz));
    const vec3 PAL[5]=vec3[5](vec3(.72,.7,.66),vec3(.6,.61,.64),vec3(.7,.45,.35),vec3(.92,.62,.5),vec3(.82,.8,.74));
    alb=PAL[v];
    if(o>-.05 && (v==1||v==3)){ metal=1.; rough=v==1?.4:.3; }               // cladding on the outer skin only
    else if(o<=-.05) alb=vec3(.75,.73,.7);                                  // interiors: light plaster
  } else if(id<19.5){
    int i=int(id-9.5); alb=CARCOL[i]; metal=1.; rough=.3;
  } else { alb=vec3(0); em=uLightCol[int(id-19.5)]; }
}
bool isDirectLight(float id){ return id>19.5; }
vec3 sky(vec3 d){
  if(d.y<0.) return vec3(.25,.24,.22);
  return mix(vec3(.8,.88,1.)*1.3,vec3(.3,.5,1.),sqrt(d.y));
}
`,

  bind(gl, prog, state) {
    const m = movers(state.time);
    gl.uniform4fv(gl.getUniformLocation(prog, 'uCars'), m.cars.flat());
    gl.uniform1i(gl.getUniformLocation(prog, 'uMove'), state.lightOn ? 1 : 0);
    bindLights(gl, prog, { sunDir: SUN, sunCol: [5, 4.7, 4.2], spheres: state.lightOn ? m.lights : [] });
  },
};
