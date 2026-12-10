// Path-traced ground-truth reference renderer. See INTERFACES.md, "Reference".
//
// Progressive unidirectional path tracer over scene.glsl + sdf.glsl (sphere tracing map()), independent of the
// solver. Conventions match the solver/viewer:
//  - Lambert (metal<.01 && rough>.95): f = alb/π.
//  - Otherwise the viewer's model: GGX (alpha = rough², min .003), Schlick-GGX visibility (k = alpha/2), Schlick F
//    with F0 = mix(.04, alb, metal), plus a diffuse lobe kd/π with kd = alb·(1-metal)·(1 - (.04·A + B)), where
//    (A,B) is the same split-sum envBRDF fit the viewer uses.
//  - Emissive geometry (material em) is hit by rays. Sun (delta) and sphere lights use next-event estimation with
//    hard shadow rays; sphere lights hit by BSDF rays (isDirectLight ids) are MIS-weighted (power heuristic)
//    against uniform cone sampling. Escaping rays return sky(d).
//  - Accumulates the running MEAN of linear radiance in RGBA32F (rgb = mean, a = per-pixel sample count): each pass
//    reads tex A, writes a band of rows into tex B, and the band is blitted back into A.
//  - Bounded work: an ~8 ms/frame GPU budget (timer queries, frame-interval fallback) split into row bands, a target
//    sample count after which no tracing is done, nothing at all while document.hidden, lower internal resolution.
import { HEADER, VS_FULL, program, U } from './gl.js';

const FS_TRACE = `
uniform vec2 uRfRes; uniform vec3 uRfEye, uRfRt, uRfUp, uRfFw; uniform float uRfTanH, uRfTMax;
uniform int uRfMaxDepth, uRfRRDepth; uniform uint uRfSeed; uniform bool uRfJitter;
uniform sampler2D uRfAccum;
out vec4 rfOut;
const float RF_PI=3.14159265;

uint rfS;
uint rfPcg(uint v){ uint s=v*747796405u+2891336453u; uint w=((s>>((s>>28u)+4u))^s)*277803737u; return (w>>22u)^w; }
float rfRnd(){ rfS=rfPcg(rfS); return float(rfS>>8u)*(1./16777216.); }

void rfOnb(vec3 n, out vec3 t, out vec3 b){
  float s=n.z>=0.?1.:-1., a=-1./(s+n.z), c=n.x*n.y*a;
  t=vec3(1.+s*n.x*n.x*a, s*c, -s*n.x); b=vec3(c, s+n.y*n.y*a, -n.y);
}

// Sphere tracing with the same hit threshold as sdf.js trace(), but more steps (ground truth).
float rfMarch(vec3 ro, vec3 rd, float tmax, out float id){
  float t=0.; id=-1.;
  for(int i=0;i<RF_STEPS;i++){
    vec2 h=map(ro+rd*t);
    if(h.x<.002){ id=h.y; return t; }
    t+=h.x; if(t>tmax) return -1.;
  }
  vec2 h=map(ro+rd*t);                  // out of steps: accept a near-miss as a hit (grazing rays)
  if(h.x<.02){ id=h.y; return t; }
  return -1.;
}
// Visibility toward sphere light (c,R) along l; tl = distance to its surface. Reaching the light's own
// geometry counts as visible; anything else (incl. other light spheres) occludes.
bool rfLightVis(vec3 ro, vec3 l, float tl, vec3 c, float R){
  float t=0.;
  for(int i=0;i<RF_STEPS;i++){
    vec3 q=ro+l*t; float d=map(q).x;
    if(d<.002) return length(q-c)<R+.02;
    t+=d; if(t>tl+.01) return true;
  }
  return true;
}

vec2 rfEnvBRDF(float rough, float NoV){
  const vec4 c0=vec4(-1.,-.0275,-.572,.022), c1=vec4(1.,.0425,1.04,-.04);
  vec4 r=rough*c0+c1; float a004=min(r.x*r.x,exp2(-9.28*NoV))*r.x+r.y;
  return vec2(-1.04,1.04)*a004+r.zw;
}
float rfD(float NoH, float a){ float a2=a*a, d=NoH*NoH*(a2-1.)+1.; return a2/(RF_PI*d*d); }
float rfG1(float NoX, float a){ float a2=a*a; return 2.*NoX/(NoX+sqrt(a2+(1.-a2)*NoX*NoX)); }
float rfLum(vec3 c){ return dot(c,vec3(.2126,.7152,.0722)); }

struct RfSurf { vec3 n, V, kd, F0; float a, pSpec, NoV; bool lam; };

RfSurf rfSetup(vec3 n, vec3 V, vec3 alb, float rough, float metal){
  RfSurf s; s.n=n; s.V=V; s.NoV=max(dot(n,V),1e-3);
  s.lam = metal<.01 && rough>.95;
  s.a=max(rough*rough,.003); s.F0=mix(vec3(.04),alb,metal);
  if(s.lam){ s.kd=alb; s.pSpec=0.; return s; }
  vec2 ab=rfEnvBRDF(rough,s.NoV); vec3 specW=s.F0*ab.x+ab.y;
  s.kd=alb*(1.-metal)*(1.-(.04*ab.x+ab.y));
  float ls=rfLum(specW), ld=rfLum(s.kd);
  s.pSpec = ld<=1e-6 ? 1. : clamp(ls/(ls+ld),.05,.95);
  return s;
}
// f·cos and the sampling pdf (solid angle) for direction L.
void rfEval(RfSurf s, vec3 L, out vec3 fc, out float pdf){
  fc=vec3(0); pdf=0.;
  float NoL=dot(s.n,L); if(NoL<=0.) return;
  fc=s.kd/RF_PI*NoL; float pd=NoL/RF_PI;
  if(s.lam){ pdf=pd; return; }
  vec3 h=normalize(s.V+L); float NoH=max(dot(s.n,h),0.), VoH=max(dot(s.V,h),0.);
  float D=rfD(NoH,s.a), k=s.a*.5;
  float vis=.25/((NoL*(1.-k)+k)*(s.NoV*(1.-k)+k));
  vec3 F=s.F0+(1.-s.F0)*pow(1.-VoH,5.);
  fc+=D*vis*F*NoL;
  float ps=D*rfG1(s.NoV,s.a)/(4.*s.NoV);           // VNDF pdf of the reflected direction
  pdf=(1.-s.pSpec)*pd+s.pSpec*ps;
}
vec3 rfSample(RfSurf s){
  vec3 t,b; rfOnb(s.n,t,b);
  if(s.lam || rfRnd()>=s.pSpec){
    float r1=rfRnd(), r2=rfRnd(), r=sqrt(r1), ph=2.*RF_PI*r2;
    return normalize(t*r*cos(ph)+b*r*sin(ph)+s.n*sqrt(max(0.,1.-r1)));
  }
  // GGX visible-normal sampling (Heitz 2018)
  float a=s.a;
  vec3 Ve=normalize(vec3(dot(s.V,t),dot(s.V,b),max(dot(s.V,s.n),1e-4)));
  vec3 Vh=normalize(vec3(a*Ve.x,a*Ve.y,Ve.z));
  float lsq=Vh.x*Vh.x+Vh.y*Vh.y;
  vec3 T1=lsq>0.?vec3(-Vh.y,Vh.x,0)*inversesqrt(lsq):vec3(1,0,0), T2=cross(Vh,T1);
  float r=sqrt(rfRnd()), ph=2.*RF_PI*rfRnd();
  float t1=r*cos(ph), t2=r*sin(ph), sv=.5*(1.+Vh.z);
  t2=(1.-sv)*sqrt(max(0.,1.-t1*t1))+sv*t2;
  vec3 Nh=t1*T1+t2*T2+sqrt(max(0.,1.-t1*t1-t2*t2))*Vh;
  vec3 Ne=normalize(vec3(a*Nh.x,a*Nh.y,max(1e-6,Nh.z)));
  vec3 h=t*Ne.x+b*Ne.y+s.n*Ne.z;
  return reflect(-s.V,h);
}

// Solid-angle pdf of uniform cone sampling of sphere light j from x (0 if inside).
float rfLightPdf(vec3 x, int j){
  vec4 L4=uLightPosR[j]; float D=length(L4.xyz-x), R=L4.w;
  if(D<=R) return 0.;
  float s2=R*R/(D*D), om=s2/(1.+sqrt(max(0.,1.-s2)));
  return 1./(2.*RF_PI*om);
}
int rfFindLight(vec3 p){
  int j=-1; float best=.05;
  for(int i=0;i<MAX_LIGHTS;i++){
    if(i>=uNumLights) break;
    float d=abs(length(p-uLightPosR[i].xyz)-uLightPosR[i].w);
    if(d<best){ best=d; j=i; }
  }
  return j;
}

vec3 rfPath(vec3 ro, vec3 rd){
  vec3 L=vec3(0), thr=vec3(1), pPrev=ro; float pdfPrev=0.;
  for(int d=0; d<=RF_MAXD; d++){
    if(d>uRfMaxDepth) break;
    float id; float t=rfMarch(ro,rd,uRfTMax,id);
    if(t<0.){ L+=thr*sky(rd); break; }
    vec3 p=ro+rd*t, n=calcN(p);
    vec3 alb,em; float rough,metal; material(p,id,alb,em,rough,metal);
    if(dot(em,em)>0.){
      float w=1.;
      if(d>0 && isDirectLight(id)){
        int j=rfFindLight(p);
        if(j>=0){ float pl=rfLightPdf(pPrev,j); w=pdfPrev*pdfPrev/max(pdfPrev*pdfPrev+pl*pl,1e-30); }
      }
      L+=thr*em*w;
    }
    if(d==uRfMaxDepth) break;
    vec3 V=-rd;
    RfSurf s=rfSetup(n,V,alb,rough,metal);
    if(s.lam && dot(alb,alb)<=0.) break;
    vec3 q=p+n*.01, fc; float pb;
    // sun (delta light): uSunCol is irradiance on a surface facing it
    if(dot(uSunCol,uSunCol)>0.){
      vec3 l=normalize(uSunDir);
      rfEval(s,l,fc,pb);
      float sid;
      if(dot(fc,fc)>0. && rfMarch(q,l,uRfTMax,sid)<0.) L+=thr*uSunCol*fc;
    }
    // sphere lights: uniform cone sampling, MIS with BSDF sampling
    for(int i=0;i<MAX_LIGHTS;i++){
      if(i>=uNumLights) break;
      vec3 c=uLightPosR[i].xyz; float R=uLightPosR[i].w;
      vec3 w=c-q; float D=length(w); if(D<=R*1.001) continue;
      w/=D;
      float s2=R*R/(D*D), om=s2/(1.+sqrt(max(0.,1.-s2)));
      float cosT=1.-rfRnd()*om, sinT=sqrt(max(0.,1.-cosT*cosT)), ph=2.*RF_PI*rfRnd();
      vec3 tt,bb; rfOnb(w,tt,bb);
      vec3 l=normalize(tt*sinT*cos(ph)+bb*sinT*sin(ph)+w*cosT);
      rfEval(s,l,fc,pb);
      if(dot(fc,fc)<=0.) continue;
      float tc=D*dot(w,l), h2=D*D-tc*tc, tl=tc-sqrt(max(R*R-h2,0.));
      if(!rfLightVis(q,l,tl,c,R)) continue;
      float pl=1./(2.*RF_PI*om), wm=pl*pl/(pl*pl+pb*pb);
      L+=thr*uLightCol[i]*fc*(wm/pl);
    }
    // continue the path
    vec3 Ln=rfSample(s);
    rfEval(s,Ln,fc,pb);
    if(pb<=1e-8 || dot(fc,fc)<=0.) break;
    thr*=fc/pb;
    if(d>=uRfRRDepth){
      float pr=min(max(thr.r,max(thr.g,thr.b)),.95);
      if(rfRnd()>=pr) break;
      thr/=pr;
    }
    pPrev=q; pdfPrev=pb; ro=q; rd=Ln;
  }
  return L;
}

void main(){
  uvec2 ip=uvec2(gl_FragCoord.xy);
  rfS=rfPcg(ip.x+rfPcg(ip.y+rfPcg(uRfSeed)));
  vec2 px=gl_FragCoord.xy; if(uRfJitter) px+=vec2(rfRnd(),rfRnd())-.5;
  vec2 uv=px/uRfRes*2.-1.;
  vec3 rd=normalize(uRfRt*uv.x*uRfTanH*uRfRes.x/uRfRes.y+uRfUp*uv.y*uRfTanH+uRfFw);
  vec3 L=rfPath(uRfEye,rd);
  if(any(isnan(L))||any(isinf(L))) L=vec3(0);
  vec4 prev=texelFetch(uRfAccum,ivec2(gl_FragCoord.xy),0);
  float n=prev.a;
  rfOut=vec4(n<.5 ? L : prev.rgb+(L-prev.rgb)/(n+1.), n+1.);
}`;

// Same tonemap as viewer.js: c = 1 - exp(-L·expo), then gamma 1/2.2. Nearest upsampling from the internal resolution.
const FS_SHOW = HEADER + `
uniform sampler2D uRfAccum; uniform float uExpo; uniform vec2 uOutRes; out vec4 o;
void main(){
  ivec2 sz=textureSize(uRfAccum,0);
  ivec2 ip=min(ivec2(gl_FragCoord.xy/uOutRes*vec2(sz)),sz-1);
  vec3 c=texelFetch(uRfAccum,ip,0).rgb;
  c=1.-exp(-max(c,0.)*uExpo); o=vec4(pow(c,vec3(1./2.2)),1);
}`;

const ACC_UNIT = 7;
const MAXD = 64;

function accTex(gl, w, h) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  t.fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
  t.w = w; t.h = h;
  return t;
}

// Wraps gl so that every uniform*/bindTexture call made by scene.bind/sdf.bind is recorded into `sig`; the joined
// signature changes whenever anything the scene feeds the shader changes (time, toggles, moving lights...).
function recordingGl(gl, sig) {
  const ids = new WeakMap(); let nid = 0;
  const idOf = o => { if (!o) return 0; if (!ids.has(o)) ids.set(o, ++nid); return ids.get(o); };
  const cache = new Map();
  return new Proxy(gl, {
    get(t, k) {
      const v = t[k];
      if (typeof v !== 'function') return v;
      let f = cache.get(k);
      if (!f) {
        if (typeof k === 'string' && k.startsWith('uniform')) {
          // locations from getUniformLocation are fresh objects each call; call order identifies them
          f = (loc, ...a) => { sig.push(k); for (const x of a) { if (x && typeof x === 'object' && 'length' in x) sig.push(...x); else sig.push(x); } return v.call(t, loc, ...a); };
        } else if (k === 'bindTexture') {
          f = (tg, tex) => { sig.push('T', idOf(tex)); return v.call(t, tg, tex); };
        } else f = v.bind(t);
        cache.set(k, f);
      }
      return f;
    },
  });
}

export function createReference(gl, { scene, sdf, scale = 0.5, budgetMs = 8, maxSamples = 256, maxDepth = 6, rrDepth = 3,
  jitter = false, steps = 256 } = {}) {
  const pTrace = program(gl, VS_FULL, HEADER + scene.glsl + sdf.glsl + `#define RF_STEPS ${steps}\n#define RF_MAXD ${MAXD}\n` + FS_TRACE);
  const pShow = program(gl, VS_FULL, FS_SHOW);
  const diag = Math.hypot(...scene.bounds.size), tMax = Math.max(30, diag * 1.5);
  const sig = [], rgl = recordingGl(gl, sig);
  const opt = { scale, budgetMs, maxSamples, maxDepth, rrDepth, jitter };
  let A = null, B = null, W = 0, H = 0, n = 0, row = 0, seed = 1, lastKey = '';
  let workPx = 0;             // pixels (paths) to trace per frame; adapted to the budget
  let gpuMs = 0, frames = 0;
  // Every CALIB-th tracing frame is timed synchronously (1-px readback, trace, readback). Timer queries and frame intervals
  // proved unreliable (ANGLE/Metal timer spans, and frame intervals dominated by other GPU load).
  const CALIB = 15;

  function ensure(w, h) {
    if (A && w === W && h === H) return;
    for (const t of [A, B]) if (t) { gl.deleteFramebuffer(t.fb); gl.deleteTexture(t); }
    W = w; H = h; A = accTex(gl, W, H); B = accTex(gl, W, H); clear();
  }
  function clear() {
    n = 0; row = 0;
    if (!A) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, A.fb);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
  }
  function drawFull(fb, w, h) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.viewport(0, 0, w, h);
    gl.bindVertexArray(gl.fullVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  // Real GPU sync: a 1-pixel readback waits for all queued work (gl.finish() doesn't in Chrome).
  const px1 = new Float32Array(4);
  function sync() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, A.fb);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, px1);
  }

  // Number of pixels to trace this frame (starts at 1/16 of the image, then follows the measured cost).
  function plan() {
    if (!workPx) workPx = W * H / 16;
    workPx = Math.max(W * 4, Math.min(W * H * 2, workPx));
    return workPx;
  }

  // state: frame state (INTERFACES.md). cam: {eye, r, u, f, th} from the viewer's camera(). target: {fb} or null.
  function render(state, cam, target = null) {
    if (typeof document !== 'undefined' && document.hidden) return;
    const OW = gl.canvas.width, OH = gl.canvas.height;
    const sc = Math.min(1, Math.max(0.05, state.refScale ?? opt.scale));
    ensure(Math.max(1, Math.round(OW * sc)), Math.max(1, Math.round(OH * sc)));
    const depth = Math.min(MAXD, Math.max(0, (state.refDepth ?? opt.maxDepth) | 0));
    const target_n = state.refSamples ?? opt.maxSamples;
    const depthWas = gl.isEnabled(gl.DEPTH_TEST), blendWas = gl.isEnabled(gl.BLEND), scissorWas = gl.isEnabled(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);

    gl.useProgram(pTrace);
    sig.length = 0;
    scene.bind(rgl, pTrace, state);
    sdf.bind(rgl, pTrace);
    const key = [W, H, ...cam.eye, ...cam.r, ...cam.u, ...cam.f, cam.th, depth, opt.rrDepth, opt.jitter, sig.join(',')].join('|');
    if (key !== lastKey) { lastKey = key; clear(); }

    if (n < target_n) {
      const p = pTrace;
      gl.uniform2f(U(gl, p, 'uRfRes'), W, H);
      gl.uniform3fv(U(gl, p, 'uRfEye'), cam.eye); gl.uniform3fv(U(gl, p, 'uRfRt'), cam.r);
      gl.uniform3fv(U(gl, p, 'uRfUp'), cam.u); gl.uniform3fv(U(gl, p, 'uRfFw'), cam.f);
      gl.uniform1f(U(gl, p, 'uRfTanH'), cam.th); gl.uniform1f(U(gl, p, 'uRfTMax'), tMax);
      gl.uniform1i(U(gl, p, 'uRfMaxDepth'), depth); gl.uniform1i(U(gl, p, 'uRfRRDepth'), opt.rrDepth);
      gl.uniform1i(U(gl, p, 'uRfJitter'), opt.jitter ? 1 : 0);
      gl.uniform1i(U(gl, p, 'uRfAccum'), ACC_UNIT);
      let budgetRows = Math.max(8, Math.ceil(plan() / W)), traced = 0;
      const calib = frames++ % CALIB === 0;
      let t0 = 0;
      if (calib) { sync(); t0 = performance.now(); }
      gl.enable(gl.SCISSOR_TEST);
      while (budgetRows > 0 && n < target_n) {
        const h = Math.min(budgetRows, H - row);
        gl.activeTexture(gl.TEXTURE0 + ACC_UNIT); gl.bindTexture(gl.TEXTURE_2D, A);
        gl.uniform1ui(U(gl, p, 'uRfSeed'), seed++ >>> 0);
        gl.scissor(0, row, W, h);
        drawFull(B.fb, W, H);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, B.fb);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, A.fb);
        gl.blitFramebuffer(0, row, W, row + h, 0, row, W, row + h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
        traced += W * h; budgetRows -= h; row += h;
        if (row >= H) { row = 0; n++; }
      }
      gl.disable(gl.SCISSOR_TEST);
      if (calib) {
        sync(); const ms = performance.now() - t0;
        // Readings under ~0.3 ms for a real batch are implausible (sync didn't wait); never grow on them.
        if (ms >= 0.3) {
          gpuMs = ms;
          const want = opt.budgetMs * traced / ms;
          workPx = Math.min(workPx * 1.5, frames === 1 ? want : workPx * 0.5 + want * 0.5);
        }
      }
    }

    gl.useProgram(pShow);
    gl.activeTexture(gl.TEXTURE0 + ACC_UNIT); gl.bindTexture(gl.TEXTURE_2D, A);
    gl.uniform1i(U(gl, pShow, 'uRfAccum'), ACC_UNIT);
    gl.uniform1f(U(gl, pShow, 'uExpo'), state.expo ?? 1);
    gl.uniform2f(U(gl, pShow, 'uOutRes'), OW, OH);
    drawFull(target ? target.fb : null, OW, OH);
    if (depthWas) gl.enable(gl.DEPTH_TEST);
    if (blendWas) gl.enable(gl.BLEND);
    if (scissorWas) gl.enable(gl.SCISSOR_TEST);
  }

  // Accumulated HDR image as Float32Array RGBA (rgb = mean radiance, a = samples), rows bottom-up. Synchronous; tests only.
  function readHdr() {
    if (!A) return null;
    const out = new Float32Array(W * H * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, A.fb);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.FLOAT, out);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return out;
  }

  return {
    render,
    reset() { lastKey = ''; clear(); frames = 0; },
    readHdr,
    get samples() { return n; },                // complete passes: every pixel has at least this many paths
    get done() { return n >= opt.maxSamples; },
    get hdr() { return A; },                    // RGBA32F, rgb = mean linear radiance, a = per-pixel sample count
    get size() { return [W, H]; },              // internal (scaled) resolution of hdr
    get gpuMs() { return gpuMs; },              // last measured GPU ms of the tracing work (sampled every 15 frames)
    get pathsPerFrame() { return Math.round(workPx); },
    options: opt,                               // mutable: scale, budgetMs, maxSamples, maxDepth, rrDepth, jitter
  };
}
