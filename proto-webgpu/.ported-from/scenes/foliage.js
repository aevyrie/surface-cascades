// Foliage stress test: a garden clearing full of thin, small geometry.
//  - two trees: capsule trunks/branches/twigs + canopies made of thousands of thin leaf plates
//    (domain-repeated, ~1.6 cm thick, thinner than the probe offset) bounded by sphere clusters
//  - two porous hedges (leaf plates around a thin solid core)
//  - a pergola: posts, beams, 3 cm roof slats, a 2.4 cm side lattice and a vine layer on top
//  - a red bench, a stone patio + stepping stones, a brass ball on a stone pedestal (glossy metal)
//  - sun through the canopy + blue sky light
// Animated when state.lightOn: a low leafy branch sways (dynamic occluder over the grass/path) and a lantern
// (sphere light) swings on a thin rope under the pergola.
// Questions: how do probe counts scale with foliage surface area, and how bad are leaks/holes on thin geometry?
import { sdBox, sdSphere, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

// ---------- JS SDF (must match the GLSL below) ----------
function sdCapsule(px, py, pz, ax, ay, az, bx, by, bz, r) {
  const pax = px - ax, pay = py - ay, paz = pz - az, bax = bx - ax, bay = by - ay, baz = bz - az;
  const h = Math.min(Math.max((pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz), 0), 1);
  return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - r;
}
const CA = Math.cos(0.5), SA = Math.sin(0.5), CB = Math.cos(0.3), SB = Math.sin(0.3);
// Repeated thin leaf plates on a staggered grid of spacing c, each tilted by fixed angles.
function leafGrid(x, y, z, c, hx, hy, hz) {
  const iy = Math.floor(y / c + 0.5);
  const sx = x + 0.5 * c * (((iy % 2) + 2) % 2);
  let qx = sx - c * Math.floor(sx / c + 0.5), qy = y - c * iy, qz = z - c * Math.floor(z / c + 0.5);
  const rx = CA * qx + SA * qy, ry = -SA * qx + CA * qy; qx = rx; qy = ry;
  const ry2 = CB * qy + SB * qz, rz = -SB * qy + CB * qz; qy = ry2; qz = rz;
  return sdBox(qx, qy, qz, hx, hy, hz);
}
function treeA(x, y, z) { // [wood, leaves]
  let w = sdCapsule(x, y, z, -2.2, -0.2, -1.5, -2.2, 2.4, -1.5, 0.15);
  w = Math.min(w, sdCapsule(x, y, z, -2.2, 1.9, -1.5, -1.4, 2.9, -1.1, 0.06));
  w = Math.min(w, sdCapsule(x, y, z, -2.2, 2.1, -1.5, -2.9, 3.0, -2.1, 0.06));
  w = Math.min(w, sdCapsule(x, y, z, -2.2, 2.4, -1.5, -2.0, 3.5, -0.7, 0.05));
  w = Math.min(w, sdCapsule(x, y, z, -1.4, 2.9, -1.1, -1.0, 3.4, -1.4, 0.025));
  w = Math.min(w, sdCapsule(x, y, z, -2.9, 3.0, -2.1, -3.2, 3.6, -1.6, 0.025));
  w = Math.min(w, sdCapsule(x, y, z, -2.0, 3.5, -0.7, -2.4, 4.0, -0.5, 0.02));
  const b = Math.min(sdSphere(x + 1.4, y - 3.2, z + 1.1, 1.05), sdSphere(x + 2.8, y - 3.3, z + 2.0, 1.0),
    sdSphere(x + 2.1, y - 3.8, z + 0.7, 0.9));
  const l = b > 0.2 ? b : Math.max(leafGrid(x, y, z, 0.2, 0.08, 0.008, 0.06), b);
  return [w, l];
}
function treeB(x, y, z) {
  let w = sdCapsule(x, y, z, 2.6, -0.2, -2.4, 2.6, 1.9, -2.4, 0.13);
  w = Math.min(w, sdCapsule(x, y, z, 2.6, 1.5, -2.4, 1.8, 2.4, -1.8, 0.05));
  w = Math.min(w, sdCapsule(x, y, z, 2.6, 1.9, -2.4, 3.2, 2.8, -2.6, 0.05));
  w = Math.min(w, sdCapsule(x, y, z, 2.6, 1.9, -2.4, 2.5, 3.0, -2.0, 0.045));
  const b = Math.min(sdSphere(x - 1.8, y - 2.7, z + 1.8, 0.9), sdSphere(x - 3.1, y - 3.0, z + 2.6, 1.0),
    sdSphere(x - 2.5, y - 3.4, z + 2.1, 0.9));
  const l = b > 0.2 ? b : Math.max(leafGrid(x, y, z, 0.2, 0.08, 0.008, 0.06), b);
  return [w, l];
}
function hedge(x, y, z) {
  const b = Math.min(sdBox(x, y - 0.65, z + 4.3, 4.4, 0.65, 0.35), sdBox(x + 4.3, y - 0.45, z - 0.0, 0.3, 0.45, 3.6));
  const core = Math.min(sdBox(x, y - 0.55, z + 4.3, 4.3, 0.55, 0.12), sdBox(x + 4.3, y - 0.35, z, 0.1, 0.35, 3.5));
  const l = b > 0.2 ? b : Math.max(leafGrid(x, y, z, 0.16, 0.065, 0.007, 0.05), b);
  return Math.min(core, l);
}
function pergola(x, y, z) { // wood frame + lattice + vines -> [wood, vines]
  const ax = Math.abs(x - 1.5) - 1.2, az = Math.abs(z - 1.2) - 1.0;
  let w = sdBox(ax, y - 1.2, az, 0.06, 1.2, 0.06);                                 // posts
  w = Math.min(w, sdBox(x - 1.5, y - 2.42, az, 1.45, 0.08, 0.05));                  // beams
  const sx = x - 0.25 * Math.min(Math.max(Math.floor(x / 0.25 + 0.5), 1), 11);
  w = Math.min(w, sdBox(sx, y - 2.54, z - 1.2, 0.02, 0.04, 1.15));                  // roof slats
  const ly = y - 1.3, lz = z - 1.2;
  const ry = ly - 0.2 * Math.floor(ly / 0.2 + 0.5), rz = lz - 0.2 * Math.floor(lz / 0.2 + 0.5);
  let lat = Math.min(sdBox(x - 2.7, ry, 0, 0.012, 0.012, 1), sdBox(x - 2.7, 0, rz, 0.012, 1, 0.012));
  lat = Math.max(lat, sdBox(x - 2.7, ly, lz, 0.02, 1.0, 1.0));                       // side lattice
  w = Math.min(w, lat);
  const vb = sdBox(x - 1.0, y - 2.68, z - 1.2, 0.75, 0.1, 1.0);
  const v = vb > 0.2 ? vb : Math.max(leafGrid(x, y, z, 0.18, 0.07, 0.007, 0.055), vb);
  return [w, v];
}
function bench(x, y, z) {
  const ax = Math.abs(x - 1.5) - 0.7;
  let d = sdBox(x - 1.5, y - 0.45, z - 1.5, 0.8, 0.03, 0.22);
  d = Math.min(d, sdBox(ax, y - 0.22, z - 1.5, 0.04, 0.22, 0.2));
  d = Math.min(d, sdBox(ax, y - 0.62, z - 1.74, 0.035, 0.2, 0.02));
  d = Math.min(d, sdBox(x - 1.5, y - 0.62, z - 1.74, 0.8, 0.04, 0.015));
  d = Math.min(d, sdBox(x - 1.5, y - 0.78, z - 1.74, 0.8, 0.04, 0.015));
  return d;
}
function stones(x, y, z) {
  let d = sdBox(x - 1.5, y - 0.02, z - 1.2, 1.35, 0.02, 1.15);                       // patio
  const k = Math.min(Math.max(Math.floor((z - 2.75) / 0.5 + 0.5), 0), 3);
  const cx = 1.5 + 0.35 * Math.sin(k * 1.1 + 0.5);
  d = Math.min(d, sdBox(x - cx, y - 0.01, z - 2.75 - 0.5 * k, 0.24, 0.01, 0.15) - 0.02); // stepping stones
  d = Math.min(d, sdBox(x + 0.8, y - 0.35, z - 1.6, 0.1, 0.35, 0.1));               // pedestal
  return d;
}

// ---------- animation ----------
function anim(state) {
  const t = state.time * 0.001, on = !!state.lightOn;
  const sway = on ? 0.35 * Math.sin(t * 1.3) + 0.08 * Math.sin(t * 3.7) : 0;
  const th = 0.45 * Math.sin(t * 1.6);
  const lantern = [1.0 + Math.sin(th), 2.5 - Math.cos(th), 1.2];
  return { on, sway, lantern };
}

export default {
  name: 'Foliage garden',
  bounds: { min: [-5, 0, -5], size: [10, 5, 10] },
  probes: { s0: 0.125, levels: 5 },
  camera: { target: [0, 1.6, -0.8], yaw: 0.55, pitch: 0.3, dist: 9.5, maxDist: 25 },

  sdf(x, y, z) {
    let d = y;
    const a = treeA(x, y, z), b = treeB(x, y, z), p = pergola(x, y, z);
    d = Math.min(d, a[0], a[1], b[0], b[1], hedge(x, y, z), p[0], p[1], bench(x, y, z), stones(x, y, z));
    d = Math.min(d, sdSphere(x + 0.8, y - 0.92, z - 1.6, 0.22));
    return d;
  },

  glsl: SDF_LIB + LIGHTS_GLSL + `
uniform bool uLightOn; uniform float uSway; uniform vec3 uLantern;
// ids: 0 grass, 1 bark, 2 canopy leaves, 3 hedge, 4 pergola wood, 5 red bench, 6 stone, 7 swaying-branch leaves,
//      8 lantern (direct light), 9 brass ball, 10 pergola vines
float sdCapsule(vec3 p, vec3 a, vec3 b, float r){vec3 pa=p-a,ba=b-a;float h=clamp(dot(pa,ba)/dot(ba,ba),0.,1.);return length(pa-ba*h)-r;}
float leafGrid(vec3 p, float c, vec3 h){
  float iy=floor(p.y/c+.5);
  float sx=p.x+.5*c*mod(iy,2.);
  vec3 q=vec3(sx-c*floor(sx/c+.5), p.y-c*iy, p.z-c*floor(p.z/c+.5));
  const float CA=cos(.5), SA=sin(.5), CB=cos(.3), SB=sin(.3);
  q.xy=vec2(CA*q.x+SA*q.y, -SA*q.x+CA*q.y);
  q.yz=vec2(CB*q.y+SB*q.z, -SB*q.y+CB*q.z);
  return sdBox(q,h);
}
vec2 treeA(vec3 p){
  float w=sdCapsule(p,vec3(-2.2,-.2,-1.5),vec3(-2.2,2.4,-1.5),.15);
  w=min(w,sdCapsule(p,vec3(-2.2,1.9,-1.5),vec3(-1.4,2.9,-1.1),.06));
  w=min(w,sdCapsule(p,vec3(-2.2,2.1,-1.5),vec3(-2.9,3.0,-2.1),.06));
  w=min(w,sdCapsule(p,vec3(-2.2,2.4,-1.5),vec3(-2.0,3.5,-.7),.05));
  w=min(w,sdCapsule(p,vec3(-1.4,2.9,-1.1),vec3(-1.0,3.4,-1.4),.025));
  w=min(w,sdCapsule(p,vec3(-2.9,3.0,-2.1),vec3(-3.2,3.6,-1.6),.025));
  w=min(w,sdCapsule(p,vec3(-2.0,3.5,-.7),vec3(-2.4,4.0,-.5),.02));
  float b=min(min(sdSphere(p-vec3(-1.4,3.2,-1.1),1.05),sdSphere(p-vec3(-2.8,3.3,-2.0),1.0)),sdSphere(p-vec3(-2.1,3.8,-.7),.9));
  float l=b>.2?b:max(leafGrid(p,.2,vec3(.08,.008,.06)),b);
  return vec2(w,l);
}
vec2 treeB(vec3 p){
  float w=sdCapsule(p,vec3(2.6,-.2,-2.4),vec3(2.6,1.9,-2.4),.13);
  w=min(w,sdCapsule(p,vec3(2.6,1.5,-2.4),vec3(1.8,2.4,-1.8),.05));
  w=min(w,sdCapsule(p,vec3(2.6,1.9,-2.4),vec3(3.2,2.8,-2.6),.05));
  w=min(w,sdCapsule(p,vec3(2.6,1.9,-2.4),vec3(2.5,3.0,-2.0),.045));
  float b=min(min(sdSphere(p-vec3(1.8,2.7,-1.8),.9),sdSphere(p-vec3(3.1,3.0,-2.6),1.0)),sdSphere(p-vec3(2.5,3.4,-2.1),.9));
  float l=b>.2?b:max(leafGrid(p,.2,vec3(.08,.008,.06)),b);
  return vec2(w,l);
}
float hedge(vec3 p){
  float b=min(sdBox(p-vec3(0,.65,-4.3),vec3(4.4,.65,.35)),sdBox(p-vec3(-4.3,.45,0),vec3(.3,.45,3.6)));
  float core=min(sdBox(p-vec3(0,.55,-4.3),vec3(4.3,.55,.12)),sdBox(p-vec3(-4.3,.35,0),vec3(.1,.35,3.5)));
  float l=b>.2?b:max(leafGrid(p,.16,vec3(.065,.007,.05)),b);
  return min(core,l);
}
vec2 pergola(vec3 p){
  float ax=abs(p.x-1.5)-1.2, az=abs(p.z-1.2)-1.0;
  float w=sdBox(vec3(ax,p.y-1.2,az),vec3(.06,1.2,.06));
  w=min(w,sdBox(vec3(p.x-1.5,p.y-2.42,az),vec3(1.45,.08,.05)));
  float sx=p.x-.25*clamp(floor(p.x/.25+.5),1.,11.);
  w=min(w,sdBox(vec3(sx,p.y-2.54,p.z-1.2),vec3(.02,.04,1.15)));
  float ly=p.y-1.3, lz=p.z-1.2;
  float ry=ly-.2*floor(ly/.2+.5), rz=lz-.2*floor(lz/.2+.5);
  float lat=min(sdBox(vec3(p.x-2.7,ry,0.),vec3(.012,.012,1.)),sdBox(vec3(p.x-2.7,0.,rz),vec3(.012,1.,.012)));
  lat=max(lat,sdBox(vec3(p.x-2.7,ly,lz),vec3(.02,1.,1.)));
  w=min(w,lat);
  float vb=sdBox(p-vec3(1.0,2.68,1.2),vec3(.75,.1,1.0));
  float v=vb>.2?vb:max(leafGrid(p,.18,vec3(.07,.007,.055)),vb);
  return vec2(w,v);
}
float bench(vec3 p){
  float ax=abs(p.x-1.5)-.7;
  float d=sdBox(p-vec3(1.5,.45,1.5),vec3(.8,.03,.22));
  d=min(d,sdBox(vec3(ax,p.y-.22,p.z-1.5),vec3(.04,.22,.2)));
  d=min(d,sdBox(vec3(ax,p.y-.62,p.z-1.74),vec3(.035,.2,.02)));
  d=min(d,sdBox(p-vec3(1.5,.62,1.74),vec3(.8,.04,.015)));
  d=min(d,sdBox(p-vec3(1.5,.78,1.74),vec3(.8,.04,.015)));
  return d;
}
float stones(vec3 p){
  float d=sdBox(p-vec3(1.5,.02,1.2),vec3(1.35,.02,1.15));
  float k=clamp(floor((p.z-2.75)/.5+.5),0.,3.);
  float cx=1.5+.35*sin(k*1.1+.5);
  d=min(d,sdBox(p-vec3(cx,.01,2.75+.5*k),vec3(.24,.01,.15))-.02);
  d=min(d,sdBox(p-vec3(-.8,.35,1.6),vec3(.1,.35,.1)));
  return d;
}
vec2 sceneStatic(vec3 p){
  vec2 r=vec2(p.y,0.);
  vec2 a=treeA(p), b=treeB(p), g=pergola(p);
  r=opU(r,vec2(a.x,1.)); r=opU(r,vec2(a.y,2.));
  r=opU(r,vec2(b.x,1.)); r=opU(r,vec2(b.y,2.));
  r=opU(r,vec2(hedge(p),3.));
  r=opU(r,vec2(g.x,4.)); r=opU(r,vec2(g.y,10.));
  r=opU(r,vec2(bench(p),5.));
  r=opU(r,vec2(stones(p),6.));
  r=opU(r,vec2(sdSphere(p-vec3(-.8,.92,1.6),.22),9.));
  return r;
}
vec2 sceneDynamic(vec3 p){
  // low branch off tree A, rotating about the trunk (y axis) by uSway
  vec3 piv=vec3(-2.2,1.3,-1.5);
  vec3 q=p-piv; float c=cos(uSway), s=sin(uSway);
  q.xz=vec2(c*q.x-s*q.z, s*q.x+c*q.z); q+=piv;
  vec2 r=vec2(sdSphere(q-vec3(-1.3,1.6,-.4),1.6),7.);   // bound of the whole branch
  if(r.x<.2){
    float w=min(sdCapsule(q,piv,vec3(-.9,1.6,0.),.035),sdCapsule(q,vec3(-.9,1.6,0.),vec3(-.6,1.9,.3),.02));
    float lb=sdSphere(q-vec3(-.8,1.75,.15),.5);
    float l=lb>.2?lb:max(leafGrid(q,.18,vec3(.07,.007,.055)),lb);
    r=opU(vec2(w,1.),vec2(l,7.));
  }
  if(uLightOn){
    r=opU(r,vec2(sdSphere(p-uLantern,.08),8.));
    r=opU(r,vec2(sdCapsule(p,vec3(1.0,2.5,1.2),uLantern+vec3(0,.08,0),.006),4.));
  }
  return r;
}
float fhash(vec3 c){return fract(sin(dot(c,vec3(12.9898,78.233,37.719)))*43758.5453);}
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.7); em=vec3(0); rough=1.; metal=0.;
  float h=fhash(floor(p*5.));
  if(id<.5){ alb=mix(vec3(.14,.27,.07),vec3(.22,.3,.1),h); }
  else if(id<1.5){ alb=vec3(.25,.17,.11); }
  else if(id<2.5){ alb=mix(vec3(.1,.28,.05),vec3(.32,.4,.08),h); rough=.8; }
  else if(id<3.5){ alb=mix(vec3(.06,.2,.04),vec3(.1,.26,.06),h); }
  else if(id<4.5){ alb=vec3(.55,.42,.3); }
  else if(id<5.5){ alb=vec3(.75,.08,.06); rough=.6; }
  else if(id<6.5){ alb=mix(vec3(.45,.44,.42),vec3(.58,.56,.52),h); rough=.9; }
  else if(id<7.5){ alb=vec3(.35,.5,.1); rough=.8; }
  else if(id<8.5){ alb=vec3(0); em=vec3(1.,.6,.25)*15.; }
  else if(id<9.5){ alb=vec3(.95,.7,.35); rough=.3; metal=1.; }
  else { alb=mix(vec3(.15,.35,.08),vec3(.4,.3,.1),h); rough=.8; }
}
bool isDirectLight(float id){ return id>7.5 && id<8.5; }
vec3 sky(vec3 d){
  if(d.y<0.) return vec3(.12,.11,.09);
  return mix(vec3(.8,.88,1.)*1.1, vec3(.25,.45,.9), pow(d.y,.6));
}
`,

  bind(gl, prog, state) {
    const a = anim(state);
    gl.uniform1i(gl.getUniformLocation(prog, 'uLightOn'), a.on ? 1 : 0);
    gl.uniform1f(gl.getUniformLocation(prog, 'uSway'), a.sway);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uLantern'), a.lantern);
    const sd = [0.35, 0.85, 0.4], l = Math.hypot(...sd);
    bindLights(gl, prog, {
      sunDir: sd.map(v => v / l),
      sunCol: [4.0, 3.6, 3.0],
      spheres: a.on ? [{ pos: a.lantern, r: 0.08, col: [15, 9, 3.75] }] : [],
    });
  },
};
