// Mover probes: object-space cascade-0 probes attached to moving objects (scene.movers). See INTERFACES.md "Movers".
//
// Load: per mover, cascade-0 probes are snapped once in the object's LOCAL frame against its local JS SDF
// (snapper.js, one level, spacing mover.s0 ?? scene.probes.s0), with a local cell grid for lookups.
// Per frame (state.moverProbes), three GPU passes after the solver's update:
//   1. link:     local -> world by the pose; 8 parents = cell lookup in the regular grid of the finest level >= 1 that
//                is kept up to date at the probe (LOD) and has parents there (trilinear mass >= .1, else the next
//                level); 'vis' zeroes parents not visible from the probe (map(), so the mover itself occludes).
//   2. cascade:  r0 x r0 octahedral directions in the OBJECT frame (history stays attached to the object). Each ray
//                is traced over [0, start of the parent level] (no gap when parents come from level > 1) and on a
//                miss takes the parents' merged radiance (4 bilinear taps over the texel footprint, world direction).
//                Modes fix/fix8: one continuous trace per parent (fix8-style). Temporal blend with the previous frame.
//   3. irradiance: cosine irradiance about the local normal + L1 SH (local frame) per probe, into the lookup atlas.
// They feed only pixels (viewer irrAt via moverIrr), never the cascades.
import { VS_FULL, program, U, dataTex, rtTex, bindT } from './gl.js';
import { PW } from './linker.js';
import { placeProbes } from './snapper.js';

const MAXM = 8, MAXLV = 8, MW = PW * 5, MCOLS = 64;

// Solver passes (and scenes without movers) get this: irrAt unchanged.
export const MOVER_STUB = `
vec3 moverIrr(vec3 p, vec3 n, vec3 E){ return E; }
bool moverAt(vec3 p, vec3 n){ return false; }
`;

const COMMON = `
uniform int uM; uniform vec4 uMvPos[${MAXM}]; uniform mat3 uMvRot[${MAXM}];
`;

// Pass 1: per probe 8 texels: 0 world pos (w = mover), 1 world normal, 2-3 parent globals, 4-5 weights, 6 (level, Lend).
const FS_LINK = `
${COMMON}
uniform sampler2D uLoc; uniform int uModeM;
out vec4 o;
void main(){
  ivec2 tc=ivec2(gl_FragCoord.xy); int k=tc.y*${PW}+tc.x/8, slot=tc.x%8;
  if(k>=uM){o=vec4(0);return;}
  vec4 lp=texelFetch(uLoc,ivec2((k%${PW})*2,k/${PW}),0), ln=texelFetch(uLoc,ivec2((k%${PW})*2+1,k/${PW}),0);
  int m=int(lp.w+.5); mat3 R=uMvRot[m];
  vec3 P=uMvPos[m].xyz+R*lp.xyz;
  if(slot==0){o=vec4(P,lp.w);return;}
  if(slot==1){o=vec4(normalize(R*ln.xyz),0);return;}
  if(slot==7){o=vec4(0);return;}
  int lv0=max(1,int(ceil(lodLevel(P)-.001)));
  float idx[8]=float[8](-1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.), w[8], wv[8]; int lv=-1; float sw=0., sv=0.;
  for(int l=1;l<${MAXLV};l++){
    if(l>=uNumLv) break;
    if(l<min(lv0,uNumLv-1)) continue;
    float s=uLvC[l].x; vec3 g=(P-uGridMin)/s-.5; ivec3 b=ivec3(floor(g)); vec3 f=g-floor(g);
    sw=0.; sv=0.;
    for(int j=0;j<8;j++){
      ivec3 oo=ivec3(j&1,(j>>1)&1,j>>2);
      int pk=cellProbe(l,b+oo);
      vec3 tw=mix(1.-f,f,vec3(oo)); float tri=tw.x*tw.y*tw.z;
      idx[j]=float(pk); w[j]=pk>=0?tri:0.; wv[j]=w[j];
      if(uModeM==1 && pk>=0){
        vec3 dv=probePos(pk)-P; float L=length(dv);
        if(L>1e-3 && trace(P,dv/L,0.,L-.01)>=0.) wv[j]=0.;
      }
      sw+=w[j]; sv+=wv[j];
    }
    lv=l;
    if(sw>=.1) break;
  }
  if(slot==6){o=vec4(float(lv),lv>0?uLvC[lv].y:uLvC[0].z,0,0);return;}
  for(int j=0;j<8;j++){ w[j]=sw>0.?w[j]/sw:0.; wv[j]=sv>0.?wv[j]/sv:w[j]; }
  if(uModeM==1) for(int j=0;j<8;j++) w[j]=wv[j];
  if(slot==2) o=vec4(idx[0],idx[1],idx[2],idx[3]);
  else if(slot==3) o=vec4(idx[4],idx[5],idx[6],idx[7]);
  else if(slot==4) o=vec4(w[0],w[1],w[2],w[3]);
  else o=vec4(w[4],w[5],w[6],w[7]);
}`;

// Pass 2: mover cascade 0. Tile per probe (uRM x uRM) at (k%uColsM, k/uColsM); texel = LOCAL octahedral direction.
const FS_CASC = hit => `
${COMMON}
uniform sampler2D uLink, uPrevM; uniform int uModeM, uRM, uColsM; uniform float uTemporalM, uFresh;
out vec4 o;
${hit}
vec4 lk(int k,int s){ return texelFetch(uLink,ivec2((k%${PW})*8+s,k/${PW}),0); }
// Merged radiance [start_lv, inf) of level-lv probe g around world directions ds (box over the child's texel).
vec3 parentRad(int lv, int g, vec3 ds[4]){
  ivec4 A=uLvA[lv]; float r=float(A.x); int pk=g-A.w;
  vec2 tl=vec2(pk%A.y,pk/A.y)*r+vec2(0,A.z); vec3 s=vec3(0);
  for(int i=0;i<4;i++){ vec2 uv=clamp((octEnc(ds[i])*.5+.5)*r,.5,r-.5); s+=textureLod(uRadAll,(tl+uv)/uRadSize,0.).rgb; }
  return s*.25;
}
void main(){
  ivec2 tc=ivec2(gl_FragCoord.xy), tile=tc/uRM; int k=tile.y*uColsM+tile.x;
  if(k>=uM){o=vec4(0);return;}
  vec2 uv=vec2(tc-tile*uRM)+.5; float r=float(uRM);
  vec4 p0=lk(k,0), inf=lk(k,6);
  int m=int(p0.w+.5); mat3 R=uMvRot[m]; vec3 P=p0.xyz;
  vec3 d=normalize(R*octDec(uv/r*2.-1.));
  vec3 ds[4];
  for(int i=0;i<4;i++) ds[i]=normalize(R*octDec((uv+vec2(i&1,i>>1)*.5-.25)/r*2.-1.));
  int lv=int(inf.x+(inf.x<0.?-.5:.5)); float Lend=inf.y;
  vec4 i0=lk(k,2), i1=lk(k,3), w0=lk(k,4), w1=lk(k,5);
  float idx[8]=float[8](i0.x,i0.y,i0.z,i0.w,i1.x,i1.y,i1.z,i1.w), ww[8]=float[8](w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w);
  float wsum=0.; for(int j=0;j<8;j++) if(idx[j]>=0.) wsum+=ww[j];
  vec3 L=vec3(0); float a=0.;
  if(lv>0 && uModeM>=2 && wsum>0.){
    for(int j=0;j<8;j++){
      if(idx[j]<0. || ww[j]<=0.) continue;
      int g=int(idx[j]+.5);
      vec3 v=probePos(g)+d*Lend-P; float len=length(v); v/=max(len,1e-5);
      vec3 q; float t=len>1e-4?traceI(P,v,0.,len,q):-1.;
      if(t>=0.){ L+=ww[j]*shadeHit(q); a+=ww[j]; } else L+=ww[j]*parentRad(lv,g,ds);
    }
  } else {
    vec3 q; float t=traceI(P,d,0.,Lend,q);
    if(t>=0.){ L=shadeHit(q); a=1.; }
    else if(lv>0){
      for(int j=0;j<8;j++){ if(idx[j]<0. || ww[j]<=0.) continue; L+=ww[j]*parentRad(lv,int(idx[j]+.5),ds); }
    } else L=sky(d);
  }
  o=mix(vec4(L,a),texelFetch(uPrevM,tc,0),uTemporalM*(1.-uFresh));
}`;

// Pass 3: per-probe integration in the local frame (same weights as the solver's FS_IRR) into the lookup atlas rows
// [uRowC, ...): 5 texels per probe: cosine irradiance about the local normal, then L1 SH (local directions).
const FS_IRR = `
uniform sampler2D uRadM, uLoc; uniform int uM, uRM, uColsM, uRowC;
out vec4 o;
void main(){
  ivec2 tc=ivec2(gl_FragCoord.xy); int k=(tc.y-uRowC)*${PW}+tc.x/5, slot=tc.x%5;
  if(k>=uM){o=vec4(0);return;}
  vec3 n=texelFetch(uLoc,ivec2((k%${PW})*2+1,k/${PW}),0).xyz;
  int r=uRM; ivec2 tile=ivec2(k%uColsM,k/uColsM)*r;
  vec3 E=vec3(0); float W=0.;
  for(int y=0;y<r;y++)for(int x=0;x<r;x++){
    vec2 e=(vec2(x,y)+.5)/float(r)*2.-1.;
    float l1=length(vec3(e,1.-abs(e.x)-abs(e.y)));
    vec3 d=octDec(e); float om=1./(l1*l1*l1);
    float w=slot==0?max(dot(n,d),0.):slot==1?1.:d[slot-2];
    E+=texelFetch(uRadM,tile+ivec2(x,y),0).rgb*w*om;
    W+=(slot==0?max(dot(n,d),0.):1.)*om;
  }
  o=vec4(W>0.?E*(slot==0?RC_PI:4.*RC_PI)/W:vec3(0),1);
}`;

// Viewer-side lookup (appended to solver.lookupGlsl when the scene has movers). irrAt() calls moverIrr(p, n, E).
const LOOKUP = `
uniform sampler2D uMvTex; uniform bool uMvOn; uniform int uMvN, uMvRowB, uMvRowC, uMvContact; uniform float uMvRange;
uniform vec4 uMvP[${MAXM}];     // world position, w = material id
uniform mat3 uMvR[${MAXM}];     // world-from-local rotation
uniform vec4 uMvGrid[${MAXM}];  // local grid min, spacing
uniform ivec4 uMvDims[${MAXM}]; // nx, ny, nz, cell offset
uniform ivec4 uMvInfo[${MAXM}]; // probe base, active, -, -
int mvCell(int m, ivec3 c){
  ivec4 D=uMvDims[m];
  if(any(lessThan(c,ivec3(0)))||any(greaterThanEqual(c,D.xyz))) return -1;
  int li=D.w+c.x+D.x*(c.y+D.y*c.z);
  float f=texelFetch(uMvTex,ivec2(li%${MW},li/${MW}),0).r;
  return f<0.?-1:int(f+.5);
}
vec4 mvLoc(int k,int i){ return texelFetch(uMvTex,ivec2((k%${PW})*2+i,uMvRowB+k/${PW}),0); }
vec4 mvData(int k,int i){ return texelFetch(uMvTex,ivec2((k%${PW})*5+i,uMvRowC+k/${PW}),0); }
// Irradiance at local point pl / normal nl from mover m's probes. sh=false: like irrLv (cosine irradiance about the
// probe normal, normal-similarity^2 x trilinear x plane test); sh=true: L1 SH at nl, trilinear x front-of-point.
// wr = usable weight (coverage).
vec3 mvIrr(int m, vec3 pl, vec3 nl, bool sh, out float wr){
  float s=uMvGrid[m].w;
  vec3 g=(pl-uMvGrid[m].xyz)/s-.5; ivec3 b=ivec3(floor(g)); vec3 f=g-floor(g);
  vec3 acc=vec3(0); float ws=0.; wr=0.;
  for(int j=0;j<8;j++){
    ivec3 o=ivec3(j&1,(j>>1)&1,j>>2);
    int k=mvCell(m,b+o); if(k<0) continue;
    vec3 pp=mvLoc(k,0).xyz, pn=mvLoc(k,1).xyz;
    vec3 tw=mix(1.-f,f,vec3(o)); float tri=tw.x*tw.y*tw.z, w;
    if(sh){
      w=tri*smoothstep(-s,0.,dot(pp-pl,nl));
      wr+=w; acc+=w*max(.25*mvData(k,1).rgb+.5*(mvData(k,2).rgb*nl.x+mvData(k,3).rgb*nl.y+mvData(k,4).rgb*nl.z),0.); ws+=w;
    } else {
      float nd=max(dot(nl,pn),0.);
      w=tri*nd*nd*smoothstep(-.75*s,-.25*s,dot(pp-pl,nl));
      wr+=w; w+=1e-4*tri; acc+=w*mvData(k,0).rgb; ws+=w;
    }
  }
  return ws>0.?acc/ws:vec3(0);
}
// Index of the active mover whose surface p (normal n) is on, else -1: the nearest sceneDynamic surface is within
// max(.1 m, s), has the mover's material id, and its gradient agrees with n (so static points at a contact are not
// taken). dist = that distance. moverAt(p, n): the viewer's near trace defers such pixels to irrAt (mover probes).
int moverIndex(vec3 p, vec3 n, out float dist){
  dist=1e9; if(!uMvOn) return -1;
  vec2 dy=sceneDynamic(p); dist=dy.x;
  for(int m=0;m<${MAXM};m++){
    if(m>=uMvN) break;
    if(uMvInfo[m].y==0 || abs(dy.y-uMvP[m].w)>.5) continue;
    if(dy.x>=max(.1,uMvGrid[m].w)) return -1;
    vec2 e=vec2(.002,0);
    vec3 g=vec3(sceneDynamic(p+e.xyy).x-sceneDynamic(p-e.xyy).x,sceneDynamic(p+e.yxy).x-sceneDynamic(p-e.yxy).x,
                sceneDynamic(p+e.yyx).x-sceneDynamic(p-e.yyx).x);
    return dot(g,n)>.7*length(g) ? m : -1;
  }
  return -1;
}
bool moverAt(vec3 p, vec3 n){ float d; return moverIndex(p,n,d)>=0; }
// Points on a mover use its probes.
// uMvContact: static points within uMvRange of a mover also blend in its probes' SH irradiance.
vec3 moverIrr(vec3 p, vec3 n, vec3 E){
  if(!uMvOn) return E;
  float dist; int m=moverIndex(p,n,dist); float wr;
  if(m>=0){
    mat3 Rt=transpose(uMvR[m]);
    vec3 Em=mvIrr(m,Rt*(p-uMvP[m].xyz),Rt*n,false,wr);
    return mix(E,Em,clamp(wr/.1,0.,1.));
  }
  if(uMvContact==0) return E;
  vec2 dy=sceneDynamic(p);
  if(dy.x>=uMvRange) return E;
  for(int k=0;k<${MAXM};k++){
    if(k>=uMvN) break;
    if(uMvInfo[k].y==0 || abs(dy.y-uMvP[k].w)>.5) continue;
    mat3 Rt=transpose(uMvR[k]);
    vec3 Em=mvIrr(k,Rt*(p-uMvP[k].xyz),Rt*n,true,wr);
    return mix(E,Em,clamp(wr/.1,0.,1.)*(1.-smoothstep(0.,uMvRange,dy.x)));
  }
  return E;
}
`;

// Probe overlay: one point per mover probe at its current world position (link pass output), skipped when its mover
// is off. Colour uCol, or the world normal with uNrmCol.
const VS_OVL = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D uLink; uniform mat4 uVP; uniform float uSize; uniform vec3 uCol; uniform bool uNrmCol; uniform int uAct[${MAXM}];
out vec3 vCol;
void main(){ int k=gl_VertexID; ivec2 t=ivec2((k%${PW})*8,k/${PW});
  vec4 p=texelFetch(uLink,t,0); vCol=uNrmCol?texelFetch(uLink,t+ivec2(1,0),0).xyz*.5+.5:uCol;
  gl_Position=uAct[int(p.w+.5)]!=0?uVP*vec4(p.xyz,1):vec4(2,2,2,1); gl_PointSize=uSize; }`;
const FS_OVL = `#version 300 es
precision highp float; in vec3 vCol; out vec4 o;
void main(){ vec2 c=gl_PointCoord*2.-1.; if(dot(c,c)>1.) discard; o=vec4(vCol,1); }`;
export const MOVER_PROBE_COLOR = [1, 0.2, 0.85];

function rt32(gl, w, h) {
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

const ID3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
// Row-major world-from-local 3x3 -> column-major for uniformMatrix3fv.
const colMajor = r => [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]];

export function createMovers(gl, { scene, cascades, bindLookup, sdf, bounds, prelude, hitGlsl }) {
  const all = (scene.movers || []).slice(0, MAXM);
  const list = all.filter(m => m.probes !== false && typeof m.sdf === 'function' && m.bounds);
  const none = { glsl: MOVER_STUB, update() {}, bind() {}, info: { movers: all.length, probes: 0, list: [] } };
  if (!list.length) return none;

  // ---- placement (local frame, once) ----
  const t0 = performance.now();
  const grids = [], lpos = [], lnrm = [], mid = [];
  let cells = 0;
  list.forEach((m, i) => {
    const s = m.s0 ?? scene.probes.s0, b = m.bounds;
    const min = b.min.map(v => Math.floor((v - s) / s + 1e-6) * s);
    const max = b.min.map((v, a) => Math.ceil((v + b.size[a] + s) / s - 1e-6) * s);
    const gb = { min, size: max.map((v, a) => v - min[a]) };
    const [lv] = placeProbes(m.sdf, gb, { s0: s, levels: 1, offset: m.offset ?? 0.02 });
    grids.push({ s, min, dims: lv.dims, cellOff: cells, base: lpos.length, N: lv.N, index: lv.index, name: m.name || 'mover ' + i });
    cells += lv.dims[0] * lv.dims[1] * lv.dims[2];
    lv.pos.forEach((p, k) => { lpos.push(p); lnrm.push(lv.nrm[k]); mid.push(i); });
  });
  const M = lpos.length, placeMs = performance.now() - t0;
  if (!M) return none;

  // ---- textures ----
  const rows = Math.ceil(M / PW);
  const loc = new Float32Array(PW * 2 * rows * 4);
  for (let k = 0; k < M; k++) loc.set([...lpos[k], mid[k], ...lnrm[k], 0], ((k / PW | 0) * PW * 2 + (k % PW) * 2) * 4);
  const locTex = dataTex(gl, PW * 2, rows, loc, gl.RGBA32F, gl.RGBA);
  // Lookup atlas (viewer, unit 3): rows [0,hA) local cell -> global mover probe (r), [rowB,+rows) local pos/nrm,
  // [rowC,+rows) per-probe irradiance (rendered each frame).
  const hA = Math.max(1, Math.ceil(cells / MW)), rowB = hA, rowC = hA + rows;
  const lookTex = rt32(gl, MW, rowC + rows);
  const cellData = new Float32Array(hA * MW * 4).fill(-1);
  grids.forEach(g => { for (let j = 0; j < g.index.length; j++) { const v = g.index[j]; cellData[(g.cellOff + j) * 4] = v < 0 ? -1 : v + g.base; } });
  gl.bindTexture(gl.TEXTURE_2D, lookTex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MW, hA, gl.RGBA, gl.FLOAT, cellData);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rowB, PW * 2, rows, gl.RGBA, gl.FLOAT, loc);
  const linkTex = rt32(gl, PW * 8, rows);
  const r0 = cascades[0].r, radH = Math.ceil(M / MCOLS) * r0;
  const rad = [rtTex(gl, MCOLS * r0, radH), rtTex(gl, MCOLS * r0, radH)];
  let cur = 0;

  const pLink = program(gl, VS_FULL, prelude + FS_LINK);
  const pCasc = program(gl, VS_FULL, prelude + FS_CASC(hitGlsl));
  const pIrr = program(gl, VS_FULL, prelude + FS_IRR);

  const posArr = new Float32Array(MAXM * 4), rotArr = new Float32Array(MAXM * 9), gridArr = new Float32Array(MAXM * 4);
  const dimsArr = new Int32Array(MAXM * 4), infoArr = new Int32Array(MAXM * 4);
  grids.forEach((g, i) => {
    gridArr.set([...g.min, g.s], i * 4); dimsArr.set([...g.dims, g.cellOff], i * 4); infoArr.set([g.base, 1, 0, 0], i * 4);
  });
  let active = false, lastKey = null;
  const MODE = { plain: 0, vis: 1, fix: 2, fix8: 3 };

  function setPoses(state) {
    list.forEach((m, i) => {
      const p = m.pose(state) || {};
      posArr.set([...(p.pos || [0, 0, 0]), m.mat ?? -1], i * 4);
      rotArr.set(colMajor(p.rot || ID3), i * 9);
      infoArr[i * 4 + 1] = p.on === false ? 0 : 1;
    });
  }
  function common(prog, state) {
    gl.useProgram(prog);
    scene.bind(gl, prog, state); sdf.bind(gl, prog); bindLookup(prog);
    gl.uniform1i(U(gl, prog, 'uM'), M);
    gl.uniform4fv(U(gl, prog, 'uMvPos'), posArr);
    gl.uniformMatrix3fv(U(gl, prog, 'uMvRot'), false, rotArr);
  }
  function quad(target, y0, w, h) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
    gl.viewport(0, y0, w, h);
    gl.bindVertexArray(gl.fullVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function update(state) {
    if (!state.moverProbes) { active = false; lastKey = null; return; }
    const perf = state.perf || { begin() {}, end() {} };
    const ov = globalThis.SOLVER_OVERRIDE || {};
    const interp = ov.interp ?? state.interp ?? (state.vis === false ? 'plain' : 'vis');
    const mode = MODE[interp] ?? 1;
    const temporal = Math.min(0.98, Math.max(0, +(ov.temporal ?? state.temporal ?? 0) || 0));
    setPoses(state);
    const key = [mode, !!state.bounce, !!state.lightOn, ...Array.from(infoArr)].join();
    const fresh = key !== lastKey ? 1 : 0; lastKey = key;
    gl.disable(gl.DEPTH_TEST);
    perf.begin('movers');
    // 1. transform + parent links
    common(pLink, state);
    bindT(gl, pLink, 'uLoc', 2, locTex);
    gl.uniform1i(U(gl, pLink, 'uModeM'), mode);
    quad(linkTex, 0, linkTex.w, linkTex.h);
    // 2. cascade-0 interval + merge with parents
    const out = rad[cur ^ 1], prev = rad[cur];
    common(pCasc, state);
    bindT(gl, pCasc, 'uLink', 0, linkTex); bindT(gl, pCasc, 'uPrevM', 1, prev);
    gl.uniform1i(U(gl, pCasc, 'uModeM'), mode); gl.uniform1i(U(gl, pCasc, 'uRM'), r0); gl.uniform1i(U(gl, pCasc, 'uColsM'), MCOLS);
    gl.uniform1f(U(gl, pCasc, 'uTemporalM'), temporal); gl.uniform1f(U(gl, pCasc, 'uFresh'), fresh);
    gl.uniform1i(U(gl, pCasc, 'uBounce'), state.bounce ? 1 : 0);
    gl.uniform3fv(U(gl, pCasc, 'uBMin'), bounds.min);
    gl.uniform3fv(U(gl, pCasc, 'uBMax'), bounds.min.map((v, i) => v + bounds.size[i]));
    quad(out, 0, out.w, out.h);
    cur ^= 1;
    // 3. per-probe irradiance into the lookup atlas
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, null);
    gl.useProgram(pIrr);
    bindT(gl, pIrr, 'uRadM', 1, out); bindT(gl, pIrr, 'uLoc', 2, locTex);
    gl.uniform1i(U(gl, pIrr, 'uM'), M); gl.uniform1i(U(gl, pIrr, 'uRM'), r0); gl.uniform1i(U(gl, pIrr, 'uColsM'), MCOLS);
    gl.uniform1i(U(gl, pIrr, 'uRowC'), rowC);
    quad(lookTex, rowC, PW * 5, rows);
    for (let u = 0; u <= 2; u++) { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, null); }
    perf.end('movers');
    active = true;
  }

  // Viewer: bind after solver.bindLookup(prog). Uses texture unit 3.
  function bind(prog, state) {
    const on = active && !!(state ? state.moverProbes : true);
    gl.uniform1i(U(gl, prog, 'uMvOn'), on ? 1 : 0);
    bindT(gl, prog, 'uMvTex', 3, lookTex);
    if (!on) return;
    gl.uniform1i(U(gl, prog, 'uMvN'), list.length);
    gl.uniform1i(U(gl, prog, 'uMvRowB'), rowB); gl.uniform1i(U(gl, prog, 'uMvRowC'), rowC);
    const contact = +(state?.moverContact ?? 0) || 0;
    gl.uniform1i(U(gl, prog, 'uMvContact'), contact > 0 ? 1 : 0);
    gl.uniform1f(U(gl, prog, 'uMvRange'), contact > 0 ? contact : 0.25);
    gl.uniform4fv(U(gl, prog, 'uMvP'), posArr);
    gl.uniformMatrix3fv(U(gl, prog, 'uMvR'), false, rotArr);
    gl.uniform4fv(U(gl, prog, 'uMvGrid'), gridArr);
    gl.uniform4iv(U(gl, prog, 'uMvDims'), dimsArr);
    gl.uniform4iv(U(gl, prog, 'uMvInfo'), infoArr);
  }

  // Viewer probe overlay (cascade 0): draws the mover probes as they were transformed by this frame's update().
  let pOvl = null;
  function drawOverlay(VP, size, nrmCol = false, col = MOVER_PROBE_COLOR) {
    if (!active) return;
    pOvl = pOvl || program(gl, VS_OVL, FS_OVL);
    gl.useProgram(pOvl);
    gl.bindVertexArray(gl.emptyVao);
    bindT(gl, pOvl, 'uLink', 0, linkTex);
    gl.uniformMatrix4fv(U(gl, pOvl, 'uVP'), false, VP);
    gl.uniform1f(U(gl, pOvl, 'uSize'), size);
    gl.uniform3fv(U(gl, pOvl, 'uCol'), col);
    gl.uniform1i(U(gl, pOvl, 'uNrmCol'), nrmCol ? 1 : 0);
    gl.uniform1iv(U(gl, pOvl, 'uAct'), Int32Array.from({ length: MAXM }, (_, i) => infoArr[i * 4 + 1]));
    gl.drawArrays(gl.POINTS, 0, M);
  }

  // World positions of mover probes for the current pose (debug / tests).
  function worldProbes(state) {
    setPoses(state);
    return lpos.map((p, k) => {
      const i = mid[k], r = rotArr.subarray(i * 9, i * 9 + 9), o = posArr.subarray(i * 4, i * 4 + 3);
      return [0, 1, 2].map(a => o[a] + r[a] * p[0] + r[3 + a] * p[1] + r[6 + a] * p[2]);
    });
  }

  return {
    glsl: LOOKUP, update, bind, worldProbes, drawOverlay, linkTex, lookTex, get rad() { return rad[cur]; },
    info: { movers: all.length, probes: M, placeMs: Math.round(placeMs),
      list: grids.map(g => ({ name: g.name, s: g.s, probes: g.N, dims: g.dims })) },
  };
}
