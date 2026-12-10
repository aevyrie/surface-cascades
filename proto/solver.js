// Solver: traces and merges the cascades top-down, then integrates irradiance per cascade-0 probe.
// Also provides the lookups the viewer (and bounce light) use: irrAt, directLight, radianceAt. See INTERFACES.md.
import { HEADER, VS_FULL, program, U, dataTex, rtTex, bindT, drawFull } from './gl.js';
import { PW } from './linker.js';
import { createMovers, MOVER_STUB } from './movers.js';

const MAXLV = 8;
const IW = 4096;   // index atlas width; cells are stored linearly and wrap across rows (no dims.x*dims.z limit)
const NOPERF = { begin() {}, end() {} };
// Merge/interpolation modes (state.interp). See INTERFACES.md "Solver" for what each does.
export const INTERP_MODES = ['plain', 'vis', 'fix', 'fix8'];

// Utilities + lookups. Requires SCENE_GLSL and sdf.glsl before it.
// Texture units: 8 cell->probe index atlas (all levels), 9 probe atlas (pos,nrm; all levels),
// 10 cascade-0 irradiance, 11 radiance atlas (all levels, merged, LINEAR filtered).
const LOOKUP_GLSL = `
const float RC_PI=3.14159265;
vec3 octDec(vec2 e){
  vec3 v=vec3(e,1.-abs(e.x)-abs(e.y));
  if(v.z<0.) v.xy=(1.-abs(v.yx))*vec2(v.x>=0.?1.:-1.,v.y>=0.?1.:-1.);
  return normalize(v);
}
vec2 octEnc(vec3 v){
  v/=abs(v.x)+abs(v.y)+abs(v.z);
  return v.z>=0.?v.xy:(1.-abs(v.yx))*vec2(v.x>=0.?1.:-1.,v.y>=0.?1.:-1.);
}
ivec2 pTex(int k){return ivec2(k%${PW},k/${PW});}
uniform sampler2D uIndex, uProbes, uIrr, uRadAll;
uniform vec3 uGridMin; uniform int uNumLv; uniform vec2 uRadSize;
uniform ivec4 uLvA[${MAXLV}];   // (r, cols, radiance-atlas row offset, global probe base)
uniform ivec4 uLvB[${MAXLV}];   // (nx, ny, nz, index-atlas linear offset)
uniform vec4  uLvC[${MAXLV}];   // (spacing, start, end, -)

// Global probe index (level base + local) of grid cell c in level lv, or -1.
int cellProbe(int lv, ivec3 c){
  ivec4 B=uLvB[lv];
  if(any(lessThan(c,ivec3(0)))||any(greaterThanEqual(c,B.xyz))) return -1;
  int li=B.w+c.x+B.x*(c.y+B.y*c.z);                // linear cell index, wrapped across rows of width IW
  float f=texelFetch(uIndex,ivec2(li%${IW},li/${IW}),0).r;
  return f<0.?-1:int(f+.5);
}
vec3 probePos(int g){return texelFetch(uProbes,ivec2((g%${PW})*2,g/${PW}),0).xyz;}
vec3 probeNrm(int g){return texelFetch(uProbes,ivec2((g%${PW})*2+1,g/${PW}),0).xyz;}

// Per-probe integrated data (irrTex, all levels, global index g): 5 texels at ((g%PW)*5 + i, g/PW):
// i=0 cosine irradiance about the probe normal, i=1 sum L dω, i=2..4 sum L d.xyz dω (L1 SH, any normal).
vec4 probeData(int g, int i){ return texelFetch(uIrr,ivec2((g%${PW})*5+i,g/${PW}),0); }
vec3 shIrr(int g, vec3 n){
  return max(.25*probeData(g,1).rgb+.5*(probeData(g,2).rgb*n.x+probeData(g,3).rgb*n.y+probeData(g,4).rgb*n.z),0.);
}
// Camera-relative LOD (see INTERFACES.md "Solver / LOD"). With uLod on, level i is only kept up to date within
// uLodR*2^i of uLodCam; lookups read the finest level whose range covers p, blending to the next level over the
// last uLodBand fraction of each range. lodLevel() is 0 everywhere when LOD is off.
uniform int uLod; uniform vec3 uLodCam; uniform float uLodR, uLodBand;
float lodLevel(vec3 p){
  if(uLod==0) return 0.;
  float d=length(p-uLodCam), Ri=uLodR;
  for(int i=0;i<${MAXLV};i++){
    if(i>=uNumLv-1) return float(i);
    if(d<Ri) return float(i)+smoothstep(Ri*(1.-uLodBand),Ri,d);
    Ri*=2.;
  }
  return float(uNumLv-1);
}
// Fallback for points with no usable probe of level lv0 nearby (e.g. moving objects in open space): L1-SH irradiance
// from the finest level >= lv0 whose probes cover the point (coarser levels miss radiance nearer than their interval start).
vec3 irrFallback(vec3 p, vec3 n, int lv0){
  vec3 best=vec3(0);
  for(int lv=0;lv<${MAXLV};lv++){
    if(lv>=uNumLv) break;
    if(lv<lv0) continue;
    float s=uLvC[lv].x;
    vec3 g=(p-uGridMin)/s-.5; ivec3 b=ivec3(floor(g)); vec3 f=g-floor(g);
    vec3 acc=vec3(0); float ws=0.;
    for(int j=0;j<8;j++){
      ivec3 o=ivec3(j&1,(j>>1)&1,j>>2);
      int k=cellProbe(lv,b+o); if(k<0) continue;
      vec3 tw=mix(1.-f,f,vec3(o)); float tri=tw.x*tw.y*tw.z;
      float fr=smoothstep(-s,0.,dot(probePos(k)-p,n));   // prefer probes in front of the surface
      float w=tri*(.05+fr);
      acc+=w*shIrr(k,n); ws+=w;
    }
    if(ws>0.) best=acc/ws;
    if(ws>.15) return best;
  }
  return best;
}
// Diffuse irradiance at surface point p with normal n, blended from nearby probes of level lv
// (normal-similarity^2 x trilinear, minus probes well behind the surface plane; optional visibility test).
vec3 irrLv(int lv, vec3 p, vec3 n, bool vis){
  float s0=uLvC[lv].x;
  vec3 g=(p-uGridMin)/s0-.5; ivec3 b=ivec3(floor(g)); vec3 f=g-floor(g);
  vec3 acc=vec3(0); float ws=0., wr=0.;
  for(int j=0;j<8;j++){
    ivec3 o=ivec3(j&1,(j>>1)&1,j>>2);
    int k=cellProbe(lv,b+o); if(k<0) continue;
    vec3 pp=probePos(k), pn=probeNrm(k);
    vec3 tw=mix(1.-f,f,vec3(o)); float tri=tw.x*tw.y*tw.z;
    float nd=max(dot(n,pn),0.);
    float w=tri*nd*nd*smoothstep(-.75*s0,-.25*s0,dot(pp-p,n));
    if(vis && w>0.){
      vec3 a=p+n*.02; vec3 dv=pp-a; float L=length(dv);
      if(L>.02 && trace(a,dv/L,0.,L-.01)>=0.) w=0.;
    }
    wr+=w; w+=1e-4*tri;
    acc+=w*probeData(k,0).rgb; ws+=w;
  }
  vec3 E=ws>0.?acc/ws:vec3(0);
  if(wr<.1) E=mix(irrFallback(p,n,lv),E,wr/.1);
  return E;
}
// Cascade-0 irradiance (or, with LOD, the finest active level at p, blended across range boundaries).
vec3 moverIrr(vec3 p, vec3 n, vec3 E);   // movers.js: viewer-side mover probes (identity in solver passes)
vec3 irrAt(vec3 p, vec3 n, bool vis){
  float lo=lodLevel(p); int la=int(lo); float fb=lo-float(la);
  vec3 E=irrLv(la,p,n,vis);
  if(fb>.001) E=mix(E,irrLv(min(la+1,uNumLv-1),p,n,vis),fb);
  return moverIrr(p,n,E);
}

// Debug helpers for the viewer: number of usable cascade-0 probes around p, and the nearest probe's normal.
int probeCountAt(vec3 p, vec3 n, bool vis){
  vec3 g=(p-uGridMin)/uLvC[0].x-.5; ivec3 b=ivec3(floor(g)); int cnt=0;
  for(int j=0;j<8;j++){
    int k=cellProbe(0,b+ivec3(j&1,(j>>1)&1,j>>2)); if(k<0) continue;
    vec3 pp=probePos(k); if(dot(n,probeNrm(k))<=0.) continue;
    if(vis){ vec3 a=p+n*.02; vec3 dv=pp-a; float L=length(dv); if(L>.02 && trace(a,dv/L,0.,L-.01)>=0.) continue; }
    cnt++;
  }
  return cnt;
}
vec3 probeNormalAt(vec3 p, vec3 n){
  vec3 g=(p-uGridMin)/uLvC[0].x-.5; ivec3 b=ivec3(floor(g)); float best=1e9; vec3 r=vec3(0);
  for(int j=0;j<8;j++){
    int k=cellProbe(0,b+ivec3(j&1,(j>>1)&1,j>>2)); if(k<0) continue;
    float d=length(probePos(k)-p); if(d<best){ best=d; r=probeNrm(k); }
  }
  return r;
}

// Soft shadow toward a light: cone march, penumbra from the light's angular radius tanA (outer penumbra only).
// Any surface contact (d < 1 mm) is fully occluded; running out of steps before tmax counts as occluded.
// Direct-light emitters are transparent to it (they are the lights themselves).
// Speed-ups over the old loop (marching map() with steps capped at 0.5 m; SHADOW_LEGACY selects it):
// - the static distance is read without its material id (shadowStaticD, defined per SDF mode by createSolver; the
//   baked id costs 8 texel fetches); the id is looked up only where it could change the result (a static surface
//   closer than both 1 cm and the current penumbra radius).
// - sceneDynamic (moving objects, light spheres; ~12 primitives in the city) is evaluated lazily: its value at the
//   last evaluation minus the distance marched since is a lower bound (1-Lipschitz), and while that bound exceeds
//   the static distance the minimum is the static distance, so it is not re-evaluated.
// - in open space the step is not capped at 0.5 m: it may go up to u = (d - tanA t)/(1 + tanA) (< d), the longest
//   step over which every skipped point provably stays outside the penumbra cone (d - u >= tanA (t + u)), so it
//   cannot lower res (clipmap SDF: SH_LIP = 0.5 x d, its level seams are not 1-Lipschitz). The old loop's 0.5 m cap
//   also ran grazing rays out of their 128 steps (counted as occluded: false shadow specks on ledges); the new
//   one matches the old loop run with 1024 steps far more closely than the old loop itself does.
#ifdef SH_COUNT
vec4 gShStat=vec4(0);   // viewer cost counter (vskip=count): steps, sceneDynamic evals, id lookups, marches
#define SH_CNT(c) gShStat.c+=1.;
#else
#define SH_CNT(c)
#endif
#ifndef SH_STEPS
#define SH_STEPS 128
#endif
float softShadow(vec3 ro, vec3 rd, float tmax, float tanA){
  float res=1., t=.01; tanA=max(tanA,.004); SH_CNT(w)
#ifndef SHADOW_LEGACY
  vec2 dyn=vec2(-1e9); float tE=0.;
#endif
  for(int i=0;i<SH_STEPS;i++){
    vec3 q=ro+rd*t; SH_CNT(x)
#ifdef SHADOW_LEGACY
    vec2 h=map(q); SH_CNT(y) SH_CNT(z)
#else
    float ds=shadowStaticD(q); vec2 h;
    if(dyn.x-(t-tE)<=ds){ dyn=shadowDyn(q); tE=t; SH_CNT(y) }
    if(dyn.x-(t-tE)<=ds) h=dyn;                                           // dynamic is (or may be) nearest: exact
    else if(ds<max(.01,res*tanA*t)){ h=vec2(ds,map(q).y); SH_CNT(z) } else h=vec2(ds,-1e9);           // -1e9: id irrelevant here (never a light)
#endif
    float d=h.x;
    if(h.y==-1e9 || !isDirectLight(h.y)){
      if(d<.001) return 0.;
      res=min(res,d/(tanA*t));
    } else d=max(d,.01);
#ifdef SHADOW_LEGACY
    t+=clamp(d,.002,.5);
#else
#ifndef SH_LONG
#define SH_LONG(d,t) (SH_LIP*d-tanA*t)/(1.+tanA)
#endif
    t+=max(clamp(d,.002,.5),SH_LONG(d,t));   // open space: long steps that skip nothing inside the cone
#endif
    if(t>=tmax) return res*res*(3.-2.*res);
  }
  return 0.;
}
// Illuminance factor of a sphere light (radiance 1) with horizon clipping (Frostbite, Lagarde & de Rousiers 2014).
float sphereIllum(float cosT, float sinA){
  float s2=sinA*sinA;
  if(cosT*cosT>s2) return RC_PI*s2*max(cosT,0.);
  float sinT=sqrt(max(1.-cosT*cosT,1e-6));
  float x=sqrt(max(1./s2-1.,1e-6)), y=clamp(-x*cosT/sinT,-1.,1.);
  float st=sinT*sqrt(1.-y*y);
  return max((cosT*acos(y)-x*st)*s2+atan(st/x),0.);
}
// Irradiance from the sun + sphere lights (LIGHTS_GLSL), with SDF soft shadows.
vec3 directLight(vec3 p, vec3 n){
  vec3 E=vec3(0); vec3 ro=p+n*.01;
  if(dot(uSunCol,uSunCol)>0.){
    vec3 l=normalize(uSunDir); float c=dot(n,l);
#ifdef SKIP_SUNSH
    if(c>0.) E+=uSunCol*c;
#else
    if(c>0.) E+=uSunCol*c*softShadow(ro,l,30.,.02);
#endif
  }
  for(int i=0;i<MAX_LIGHTS;i++){
    if(i>=uNumLights) break;
    vec3 lv=uLightPosR[i].xyz-p; float D=length(lv), R=uLightPosR[i].w; vec3 l=lv/D;
    float sinA=min(R/max(D,1e-3),.999);
    float f=sphereIllum(dot(n,l),sinA);
    if(f<=0.) continue;
#ifdef SKIP_LIGHTSH
    E+=uLightCol[i]*f;
#else
    E+=uLightCol[i]*f*softShadow(ro,l,max(D-R,.01),sinA/sqrt(1.-sinA*sinA));
#endif
  }
  return E;
}

// Radiance from level lv around dir at p (bilinear in direction, normal-weighted trilinear over 8 probes).
// rgb = merged radiance [start_lv, inf), a = fraction of rays that hit inside [start_lv, end_lv].
vec4 radLevel(int lv, vec3 p, vec3 n, vec3 dir){
  ivec4 A=uLvA[lv]; float r=float(A.x);
  vec2 uv=clamp((octEnc(dir)*.5+.5)*r,.5,r-.5);
  vec3 g=(p-uGridMin)/uLvC[lv].x-.5; ivec3 b=ivec3(floor(g)); vec3 f=g-floor(g);
  vec4 acc=vec4(0); float ws=0.;
  for(int j=0;j<8;j++){
    ivec3 o=ivec3(j&1,(j>>1)&1,j>>2);
    int gk=cellProbe(lv,b+o); if(gk<0) continue;
    int k=gk-A.w;
    vec3 tw=mix(1.-f,f,vec3(o)); float tri=tw.x*tw.y*tw.z;
    float nd=max(dot(n,probeNrm(gk)),0.);
    float w=tri*nd*nd+1e-4*tri;
    vec2 tl=vec2(k%A.y,k/A.y)*r+vec2(0,A.z);
    acc+=w*textureLod(uRadAll,(tl+uv)/uRadSize,0.); ws+=w;
  }
  return ws>0.?acc/ws:vec4(0);
}
// Prefiltered incoming radiance around dir (rough 0..1). Picks/blends the cascade whose texel width matches the
// lobe; nearer intervals come from finer-spaced (lower) cascades, composited front-to-back by their hit coverage.
// radFrom starts the composite at level ls (LOD: finer levels are stale there) and never picks a level below it.
vec3 radFrom(int ls, vec3 p, vec3 n, vec3 dir, float lf){
  float lc=clamp(lf,float(ls),float(uNumLv-1));
  int c0=int(floor(lc)), c1=min(c0+1,uNumLv-1); float fr=lc-float(c0);
  vec3 acc=vec3(0), r0=vec3(0), r1=vec3(0); float T=1.;
  for(int lv=0;lv<${MAXLV};lv++){
    if(lv<ls) continue;
    if(lv>c1) break;
    vec4 s=radLevel(lv,p,n,dir);
    if(lv==c0) r0=acc+T*s.rgb;
    if(lv==c1){ r1=acc+T*s.rgb; break; }
    acc+=T*s.a*s.rgb; T*=1.-s.a;
  }
  return mix(r0,r1,fr);
}
vec3 radianceAt(vec3 p, vec3 n, vec3 dir, float rough){
  float a=rough*rough, lobe=max(2.5*a,.01);       // full lobe width (rad)
  float lf=log2(.89/lobe);                         // .89 rad ~ texel width at r=4 (cascade 0)
  float lo=lodLevel(p); int la=int(lo); float fb=lo-float(la);
  vec3 Lr=radFrom(la,p,n,dir,lf);
  if(fb>.001) Lr=mix(Lr,radFrom(min(la+1,uNumLv-1),p,n,dir,lf),fb);
  if(lf<0.) Lr=mix(Lr,irrAt(p,n,false)/RC_PI,clamp(-lf,0.,1.));
  return Lr;   // sun/sphere lights are NOT included (viewer adds their specular analytically)
}
// Per-pixel near trace ("cascade -1", viewer state.nearTrace): the pixel traces [0, start of level nearLevel(p)]
// itself and takes the radiance from beyond that interval from this level's merged radiance (rgb of rad =
// [start_lv, inf)), so no interval is counted twice. Level lmin (normally 1); with LOD at least the finest level kept at p.
int nearLevel(vec3 p, int lmin){ return clamp(max(int(lodLevel(p)),lmin),1,max(uNumLv-1,1)); }
float nearLevelStart(int lv){ return uLvC[lv].y; }
// Sum_i w[i] * (level-lv merged radiance in direction dirs[i]) at surface point p (normal n), i < nd <= 16.
// Probes weighted as in radLevel (trilinear x normal-similarity^2); the 8-probe lookup is shared by all directions.
vec3 radLevelSum(int lv, vec3 p, vec3 n, vec3 dirs[16], float w[16], int nd){
  ivec4 A=uLvA[lv]; float r=float(A.x);
  vec2 uv[16];
  for(int i=0;i<16;i++){ if(i>=nd) break; uv[i]=clamp((octEnc(dirs[i])*.5+.5)*r,.5,r-.5); }
  vec3 g=(p-uGridMin)/uLvC[lv].x-.5; ivec3 b=ivec3(floor(g)); vec3 f=g-floor(g);
  vec3 acc=vec3(0); float ws=0.;
  for(int j=0;j<8;j++){
    ivec3 o=ivec3(j&1,(j>>1)&1,j>>2);
    int gk=cellProbe(lv,b+o); if(gk<0) continue;
    int k=gk-A.w;
    vec3 tw=mix(1.-f,f,vec3(o)); float tri=tw.x*tw.y*tw.z;
    float nd2=max(dot(n,probeNrm(gk)),0.);
    float wp=tri*nd2*nd2+1e-4*tri;
    vec2 tl=vec2(k%A.y,k/A.y)*r+vec2(0,A.z);
    vec3 s=vec3(0);
    for(int i=0;i<16;i++){ if(i>=nd) break; if(w[i]>0.) s+=w[i]*textureLod(uRadAll,(tl+uv[i])/uRadSize,0.).rgb; }
    acc+=wp*s; ws+=wp;
  }
  return ws>0.?acc/ws:vec3(0);
}
`;

// Ray-hit helpers shared by the cascade and LOD near-field passes.
const HIT_GLSL = `
uniform bool uBounce; uniform vec3 uBMin, uBMax;
uniform bool uLodHitC0;   // LOD: bounce at ray hits reads cascade-0 irradiance everywhere (stale outside its range)
// Interval trace. A start point behind a wall (the interval skips the wall) counts as a hit at the start: inside
// solid, or outside the scene bounds where the boundary is solid (a baked SDF reports empty space outside its
// volume, which made those rays escape to sky = 0 and lose energy in closed scenes).
float traceI(vec3 ro, vec3 rd, float tmin, float tmax, out vec3 q){
  vec3 A=ro+rd*tmin;
  vec3 c=clamp(A,uBMin+1e-3,uBMax-1e-3);
  if(map(c).x<0. && (c!=A || tmin>0.)){ q=c; return tmin; }
  float t=trace(ro,rd,tmin,tmax); q=ro+rd*max(t,0.); return t;
}
// Outgoing radiance at a ray hit: emission (minus direct lights) + diffuse direct light + bounce.
// Points inside solid (from traceI) are first pushed back onto the nearest surface.
vec3 shadeHit(vec3 q){
  for(int i=0;i<4;i++){ float d=map(q).x; if(d>-.003) break; q-=calcN(q)*d; }
  vec2 m=map(q); vec3 alb,em; float ro,me; material(q,m.y,alb,em,ro,me);
  vec3 L=isDirectLight(m.y)?vec3(0):em;
  if(dot(alb,alb)>0.){
    vec3 n=calcN(q);
    vec3 E=directLight(q,n);
    if(uBounce) E+=uLodHitC0?irrLv(0,q+n*.01,n,false):irrAt(q+n*.01,n,false);
    L+=alb*E/RC_PI;
  }
  return L;
}
`;

const FS_CASCADE = tiles => `
${tiles ? 'in float vFresh;   // 1 = probe just became active: ignore its stale history' : 'const float vFresh=0.;'}
uniform sampler2D uPos, uParent, uUpper, uUpperPos, uPrev;
uniform int uR, uCols, uN, uUR, uUCols, uMode;
uniform float uStart, uEnd, uTemporal; uniform bool uHasUpper;
out vec4 o;
${HIT_GLSL}
vec3 upperTexel(int pk, ivec2 puv){ return texelFetch(uUpper,ivec2(pk%uUCols,pk/uUCols)*uUR+puv,0).rgb; }
void main(){
  ivec2 tc=ivec2(gl_FragCoord.xy); ivec2 tile=tc/uR; int k=tile.y*uCols+tile.x;
  if(k>=uN){o=vec4(0);return;}
  ivec2 uv=tc-tile*uR;
  vec3 d=octDec((vec2(uv)+.5)/float(uR)*2.-1.);
  vec3 P=texelFetch(uPos,pTex(k),0).xyz;
  vec3 L=vec3(0); float a=0.;
  float idx[8]=float[8](-1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.), ww[8]=float[8](0.,0.,0.,0.,0.,0.,0.,0.); float wsum=0.;
  if(uHasUpper){
    ivec2 bt=ivec2((k%${PW})*4,k/${PW});
    vec4 i0=texelFetch(uParent,bt,0), i1=texelFetch(uParent,bt+ivec2(1,0),0);
    vec4 w0=texelFetch(uParent,bt+ivec2(2,0),0), w1=texelFetch(uParent,bt+ivec2(3,0),0);
    idx=float[8](i0.x,i0.y,i0.z,i0.w,i1.x,i1.y,i1.z,i1.w);
    ww=float[8](w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w);
    for(int j=0;j<8;j++) if(idx[j]>=0.) wsum+=ww[j];
  }
  ivec2 puv=uv*2;
  if(uHasUpper && uMode>=2 && wsum>0.){
    // Bilinear/trilinear fix: per parent, trace P+d*start -> Q+d*end so the path is continuous, then
    // composite with that parent's radiance. Mode 2: 4 parent sub-directions, mode 3: child direction only.
    for(int j=0;j<8;j++){
      if(idx[j]<0. || ww[j]<=0.) continue;
      int pk=int(idx[j]+.5);
      vec3 Q=texelFetch(uUpperPos,pTex(pk),0).xyz;
      if(uMode==2){
        vec3 Lj=vec3(0); float aj=0.;
        for(int i=0;i<4;i++){
          ivec2 so=ivec2(i&1,i>>1);
          vec3 di=octDec((vec2(puv+so)+.5)/float(uUR)*2.-1.);
          vec3 A=P+di*uStart, v=Q+di*uEnd-A; float len=length(v); v/=max(len,1e-5);
          vec3 q; float t=len>1e-4?traceI(A,v,0.,len,q):-1.;
          if(t>=0.){ Lj+=shadeHit(q); aj+=1.; } else Lj+=upperTexel(pk,puv+so);
        }
        L+=ww[j]*.25*Lj; a+=ww[j]*.25*aj;
      } else {
        vec3 A=P+d*uStart, v=Q+d*uEnd-A; float len=length(v); v/=max(len,1e-5);
        vec3 q; float t=len>1e-4?traceI(A,v,0.,len,q):-1.;
        if(t>=0.){ L+=ww[j]*shadeHit(q); a+=ww[j]; }
        else L+=ww[j]*.25*(upperTexel(pk,puv)+upperTexel(pk,puv+ivec2(1,0))+upperTexel(pk,puv+ivec2(0,1))+upperTexel(pk,puv+ivec2(1,1)));
      }
    }
  } else {
    vec3 q; float t=traceI(P,d,uStart,uEnd,q);
    if(t>=0.){ L=shadeHit(q); a=1.; }
    else if(uHasUpper){
      for(int j=0;j<8;j++){
        if(idx[j]<0. || ww[j]<=0.) continue;
        int pk=int(idx[j]+.5);
        L+=ww[j]*.25*(upperTexel(pk,puv)+upperTexel(pk,puv+ivec2(1,0))+upperTexel(pk,puv+ivec2(0,1))+upperTexel(pk,puv+ivec2(1,1)));
      }
    } else L=sky(d);
  }
  o=mix(vec4(L,a),texelFetch(uPrev,tc,0),uTemporal*(1.-vFresh));
}`;

// Per-probe integration for every level (global index), reading the merged radiance atlas. See probeData().
const FS_IRR = near => `
uniform int uNTot;${near ? '\nuniform sampler2D uNear; uniform int uNearBase, uNearCols;   // LOD near-field tiles (levels >= 1)' : ''}
out vec4 o;
void main(){
  ivec2 tc=ivec2(gl_FragCoord.xy); int g=tc.y*${PW}+tc.x/5, slot=tc.x%5;
  if(g>=uNTot){o=vec4(0);return;}
  int lv=0; for(int i=1;i<${MAXLV};i++) if(i<uNumLv && g>=uLvA[i].w) lv=i;
  ivec4 A=uLvA[lv]; int k=g-A.w, r=A.x;
  ivec2 tile=ivec2(k%A.y,k/A.y)*r+ivec2(0,A.z);
  ${near ? `r=${RN}; int j=g-uNearBase; tile=ivec2(j%uNearCols,j/uNearCols)*r;` : ''}
  vec3 n=probeNrm(g);
  // Octahedral texels are not equal-area: weight by the texel solid angle ~ 1/|v|^3 (v on the L1 octahedron) and
  // normalise so a uniform field integrates exactly (slot 0: E = pi * cosine-weighted mean radiance).
  vec3 E=vec3(0); float W=0.;
  for(int y=0;y<r;y++)for(int x=0;x<r;x++){
    vec2 e=(vec2(x,y)+.5)/float(r)*2.-1.;
    float l1=length(vec3(e,1.-abs(e.x)-abs(e.y)));
    vec3 d=octDec(e); float om=1./(l1*l1*l1);
    float w=slot==0?max(dot(n,d),0.):slot==1?1.:d[slot-2];
    E+=texelFetch(${near ? 'uNear' : 'uRadAll'},tile+ivec2(x,y),0).rgb*w*om;
    W+=(slot==0?max(dot(n,d),0.):1.)*om;
  }
  o=vec4(W>0.?E*(slot==0?RC_PI:4.*RC_PI)/W:vec3(0),1);
}`;

// LOD near field. A level-i probe's merged radiance covers [start_i, inf) only; when pixels read level i directly
// (outside level i-1's range) the missing [0, start_i) matters (c4 starts at 14 m in the city). For every updated
// probe of level >= 1: trace [0, start) in RN x RN octahedral directions; on a miss use the stored merged radiance
// (box average of the level's r/RN x r/RN texels for that direction). FS_IRR(true) then integrates these tiles.
const RN = 8;
const FS_NEAR = `
${HIT_GLSL}
uniform int uNearBase, uNearCols; out vec4 o;
void main(){
  ivec2 tc=ivec2(gl_FragCoord.xy), tile=tc/${RN}, uv=tc-tile*${RN};
  int g=uNearBase+tile.y*uNearCols+tile.x;
  int lv=0; for(int i=1;i<${MAXLV};i++) if(i<uNumLv && g>=uLvA[i].w) lv=i;
  ivec4 A=uLvA[lv]; int k=g-A.w, r=A.x, b=max(r/${RN},1);
  vec3 d=octDec((vec2(uv)+.5)/${RN}.*2.-1.);
  vec3 q; float t=traceI(probePos(g),d,0.,uLvC[lv].y,q);
  vec3 L=vec3(0);
  if(t>=0.) L=shadeHit(q);
  else {
    ivec2 t0=ivec2(k%A.y,k/A.y)*r+ivec2(0,A.z)+uv*b;
    for(int y=0;y<b;y++) for(int x=0;x<b;x++) L+=texelFetch(uRadAll,t0+ivec2(x,y),0).rgb;
    L/=float(b*b);
  }
  o=vec4(L,1);
}`;

// LOD: instanced tiles. One instance per probe to update, value (index<<1)|fresh; draws the probe's tile at
// (index%uCols, index/uCols)*uTile + uOff in a uDst-sized target. Named aP so gl.js binds it to attribute 0.
const VS_TILE = `#version 300 es
in int aP;
uniform int uTCols; uniform ivec2 uTile, uOff; uniform vec2 uDst;
out float vFresh;
void main(){
  int v=gl_VertexID, k=aP>>1; vFresh=float(aP&1);
  vec2 c=vec2((v==1||v==2||v==4)?1.:0.,(v==2||v==4||v==5)?1.:0.);
  vec2 px=vec2(ivec2(k%uTCols,k/uTCols)*uTile+uOff)+c*vec2(uTile);
  gl_Position=vec4(px/uDst*2.-1.,0,1);
}`;
const FS_COPY = HEADER + `
uniform sampler2D uSrc; uniform ivec2 uOff; in float vFresh; out vec4 o;
void main(){ o=texelFetch(uSrc,ivec2(gl_FragCoord.xy)-uOff,0); }`;

// CPU side of the LOD: per level, probes bucketed into chunks of 8^3 cells so the active set for a camera position
// is found by visiting only nearby chunks (cost ~ active probes, not scene size).
function buildLodGrids(levels, links, bounds) {
  return levels.map((lv, i) => {
    const C = 8, cs = lv.s * C, cd = lv.dims.map(d => Math.max(1, Math.ceil(d / C)));
    const nC = cd[0] * cd[1] * cd[2], N = lv.N;
    const pos = new Float32Array(N * 3), cid = new Int32Array(N), cstart = new Int32Array(nC + 1);
    for (let k = 0; k < N; k++) {
      const p = lv.pos[k]; pos.set(p, k * 3);
      const c = [0, 1, 2].map(a => Math.min(cd[a] - 1, Math.max(0, Math.floor((p[a] - bounds.min[a]) / cs))));
      cid[k] = c[0] + cd[0] * (c[1] + cd[1] * c[2]); cstart[cid[k] + 1]++;
    }
    for (let c = 0; c < nC; c++) cstart[c + 1] += cstart[c];
    const fill = cstart.slice(0, nC), order = new Int32Array(N);
    for (let k = 0; k < N; k++) order[fill[cid[k]]++] = k;
    let par = null;                                   // 8 parent indices per probe (level i+1), from the linker
    if (links[i]) {
      par = new Int32Array(N * 8);
      const t = links[i].plain;
      for (let k = 0; k < N; k++) {
        const b = ((k / PW | 0) * PW * 4 + (k % PW) * 4) * 4;
        for (let j = 0; j < 8; j++) par[k * 8 + j] = t[b + j];
      }
    }
    return { s: lv.s, cs, cd, N, pos, order, cstart, par,
      act: new Int32Array(N), flags: new Uint8Array(N), nAct: 0,       // active list; flags bit0 fresh, bit1 far
      actStamp: new Int32Array(N).fill(-9), parStamp: new Int32Array(N).fill(-9), lastAct: new Int32Array(N).fill(-9) };
  });
}

function linearFilter(gl, t) {
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
}

// Static-only distance and dynamic (d, id) for softShadow, per SDF provider mode (see softShadow).
function shadowMapGlsl(sdfGlsl) {
  const clip = /float clipDH\(/.test(sdfGlsl);
  const stat = /float sdfStaticD\(/.test(sdfGlsl) ? 'return sdfStaticD(p);'
    : clip ? 'float h; int lv; return clipDH(p,h,lv);' : 'return sceneStatic(p).x;';
  return `
float shadowStaticD(vec3 p){ ${stat} }
const float SH_LIP=${clip ? '.5' : '1.'};   // trust in the distance for softShadow's long steps (clipmap: level seams)
vec2 shadowDyn(vec3 p){ ${clip ? 'sdfInMap=true; vec2 r=sceneDynamic(p); sdfInMap=false; return r;' : 'return sceneDynamic(p);'} }
`;
}

export function createSolver(gl, { scene, sdf, levels, links, bounds }) {
  const LOOKUP = shadowMapGlsl(sdf.glsl) + LOOKUP_GLSL;
  if (levels.length > MAXLV) throw new Error('solver supports at most ' + MAXLV + ' levels');
  const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  const TW = Math.min(8192, maxTex);                  // radiance texture width (power of two)
  const prelude = HEADER + scene.glsl + sdf.glsl + LOOKUP + MOVER_STUB;
  const L0 = scene.probes.l0 ?? levels[0].s * 1.92;
  // Top cascade ray end: scene-provided, else the bounds diagonal.
  const maxRay = scene.probes.maxRay ?? scene.probes.maxRange ?? Math.hypot(...bounds.size);
  const pCasc = program(gl, VS_FULL, prelude + FS_CASCADE(false));
  const pIrr = program(gl, VS_FULL, prelude + FS_IRR(false));
  const pCascT = program(gl, VS_TILE, prelude + FS_CASCADE(true));
  const pIrrT = program(gl, VS_TILE, prelude + FS_IRR(false));
  const pNear = program(gl, VS_TILE, prelude + FS_NEAR);
  const pIrrNear = program(gl, VS_TILE, prelude + FS_IRR(true));
  const pCopy = program(gl, VS_TILE, FS_COPY);

  // Per-level GPU data and layout.
  let radRow = 0, base = 0;
  const cascades = levels.map((lv, i) => {
    const rows = Math.ceil(lv.N / PW);
    const pos = new Float32Array(PW * rows * 4), nrm = new Float32Array(PW * rows * 4);
    lv.pos.forEach((p, k) => pos.set([p[0], p[1], p[2], 1], k * 4));
    lv.nrm.forEach((n, k) => nrm.set([n[0], n[1], n[2], 0], k * 4));
    const r = 4 * Math.pow(2, i);                     // octahedral map resolution (r*r directions)
    const cols = TW / r;                              // probes per row in the radiance texture
    const start = L0 * (Math.pow(2, i) - 1);
    const end = i === levels.length - 1 ? maxRay : L0 * (Math.pow(2, i + 1) - 1);
    const h = Math.max(1, Math.ceil(lv.N / cols)) * r;
    const c = {
      N: lv.N, s: lv.s, r, cols, start, end,
      posTex: dataTex(gl, PW, rows, pos, gl.RGBA32F, gl.RGBA),
      nrmTex: dataTex(gl, PW, rows, nrm, gl.RGBA32F, gl.RGBA),
      // Ping-pong pair (temporal); `rad` is always the latest. rgb = merged radiance, a = hit coverage in own interval.
      rad: rtTex(gl, TW, h), radPrev: rtTex(gl, TW, h),
      radRow, base,                                   // offsets in the radiance atlas / global probe list
    };
    radRow += h; base += lv.N;
    if (links[i]) {
      c.parPlain = dataTex(gl, PW * 4, links[i].rows, links[i].plain, gl.RGBA32F, gl.RGBA);
      c.parVis = dataTex(gl, PW * 4, links[i].rows, links[i].vis, gl.RGBA32F, gl.RGBA);
    }
    return c;
  });
  const nTot = base;
  if (radRow > maxTex || Math.ceil(nTot / PW) > maxTex)
    throw new Error(`too many probes for the solver's texture layout (radiance atlas ${radRow} rows, max ${maxTex})`);

  // Probe atlas (all levels, global index): 2 texels per probe, (pos, nrm).
  const pRows = Math.ceil(nTot / PW);
  const pa = new Float32Array(PW * 2 * pRows * 4);
  levels.forEach((lv, i) => {
    for (let k = 0; k < lv.N; k++) {
      const g = cascades[i].base + k, o = ((g / PW | 0) * PW * 2 + (g % PW) * 2) * 4, p = lv.pos[k], n = lv.nrm[k];
      pa.set([p[0], p[1], p[2], 1, n[0], n[1], n[2], 0], o);
    }
  });
  const probeTex = dataTex(gl, PW * 2, pRows, pa, gl.RGBA32F, gl.RGBA);

  // Cell -> global probe index atlas, all levels: level i's cells are stored linearly (x + nx*(y + ny*z)) starting at
  // idxOff_i, wrapped across rows of IW texels, so huge grids only grow the height.
  const idxOff = []; let nCells = 0;
  levels.forEach(lv => { idxOff.push(nCells); nCells += lv.dims[0] * lv.dims[1] * lv.dims[2]; });
  if (nCells >= 2 ** 31) throw new Error('cell grid too large for int indexing');
  const idxH = Math.ceil(nCells / IW);
  if (idxH > maxTex) throw new Error(`cell index atlas needs ${idxH} rows > MAX_TEXTURE_SIZE ${maxTex}; use a sparse layout`);
  const idx = new Float32Array(IW * idxH).fill(-1);
  levels.forEach((lv, i) => {
    const b = cascades[i].base, o = idxOff[i];
    for (let j = 0; j < lv.index.length; j++) { const v = lv.index[j]; idx[o + j] = v < 0 ? -1 : v + b; }
  });
  const indexTex = dataTex(gl, IW, idxH, idx, gl.R32F, gl.RED);

  // Radiance atlas: copy of every level's merged radiance, LINEAR filtered for radianceAt.
  const radAll = rtTex(gl, TW, radRow);
  linearFilter(gl, radAll);
  const irrTex = rtTex(gl, PW * 5, Math.ceil(nTot / PW));   // per-probe data, see probeData() in LOOKUP_GLSL

  const lvA = new Int32Array(MAXLV * 4), lvB = new Int32Array(MAXLV * 4), lvC = new Float32Array(MAXLV * 4);
  cascades.forEach((c, i) => {
    lvA.set([c.r, c.cols, c.radRow, c.base], i * 4);
    lvB.set([...levels[i].dims, idxOff[i]], i * 4);
    lvC.set([c.s, c.start, c.end, 0], i * 4);
  });

  // Bind everything LOOKUP_GLSL needs. Uses texture units 8-11.
  function bindLookup(prog, irr = irrTex) {
    bindT(gl, prog, 'uIndex', 8, indexTex);
    bindT(gl, prog, 'uProbes', 9, probeTex);
    bindT(gl, prog, 'uIrr', 10, irr);
    bindT(gl, prog, 'uRadAll', 11, radAll);
    gl.uniform3fv(U(gl, prog, 'uGridMin'), bounds.min);
    gl.uniform1i(U(gl, prog, 'uNumLv'), cascades.length);
    gl.uniform2f(U(gl, prog, 'uRadSize'), radAll.w, radAll.h);
    gl.uniform4iv(U(gl, prog, 'uLvA'), lvA);
    gl.uniform4iv(U(gl, prog, 'uLvB'), lvB);
    gl.uniform4fv(U(gl, prog, 'uLvC'), lvC);
    gl.uniform1i(U(gl, prog, 'uLod'), lod.on ? 1 : 0);
    gl.uniform3fv(U(gl, prog, 'uLodCam'), lod.cam);
    gl.uniform1f(U(gl, prog, 'uLodR'), lod.R);
    gl.uniform1f(U(gl, prog, 'uLodBand'), lod.band);
  }

  const MODE = { plain: 0, vis: 1, fix: 2, fix8: 3 };

  // ---- camera-relative LOD state (see INTERFACES.md "Solver / LOD") ----
  const urlQ = typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams();
  const lodRDefault = +(scene.probes.lodR ?? urlQ.get('lodR') ?? 6) || 6;
  const lod = { on: false, cam: [0, 0, 0], R: lodRDefault, band: 0.25, epoch: 0, frame: 0, lastCam: null, lastR: 0,
    fullKey: null, grids: null };
  const inst = new Int32Array(3 * nTot + 16);         // instance values for one frame (all levels + irradiance)
  // Near-field tiles (RN x RN per probe) for levels >= 1, indexed by g - nearBase.
  const nearBase = cascades.length > 1 ? cascades[1].base : nTot, nearCols = TW / RN;
  const nearAtlas = rtTex(gl, TW, Math.max(1, Math.ceil((nTot - nearBase) / nearCols)) * RN);
  const instBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.bufferData(gl.ARRAY_BUFFER, inst.byteLength, gl.DYNAMIC_DRAW);
  const instVao = gl.createVertexArray();
  gl.bindVertexArray(instVao);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribIPointer(0, 1, gl.INT, 0, 0);
  gl.vertexAttribDivisor(0, 1);
  gl.bindVertexArray(gl.fullVao);
  const fullStats = () => cascades.map(c => ({ total: c.N, active: c.N, updated: c.N, rays: c.N * c.r * c.r }));
  let lodStats = fullStats();

  // Active set per level: probes within R*2^i (+ footprint margin) of the camera, plus every parent of an active
  // finer probe (so merging always reads fresh parents). Recomputed only when the camera moved.
  function computeActive(cam, R) {
    const G = lod.grids || (lod.grids = buildLodGrids(levels, links, bounds));
    const e = ++lod.epoch;
    for (let i = 0; i < G.length; i++) {
      const g = G[i], Ri = R * 2 ** i, Ra = Ri + 3 * g.s, Ra2 = Ra * Ra, far2 = (0.5 * Ri) ** 2;
      let n = 0;
      const add = k => { g.actStamp[k] = e; g.act[n++] = k; };
      if (i > 0 && G[i - 1].par) {                    // parents of the finer level's active probes
        const f = G[i - 1];
        for (let t = 0; t < f.nAct; t++) {
          const kb = f.act[t] * 8;
          for (let j = 0; j < 8; j++) {
            const pk = f.par[kb + j]; if (pk < 0) continue;
            g.parStamp[pk] = e; if (g.actStamp[pk] !== e) add(pk);
          }
        }
      }
      const lo = [0, 1, 2].map(a => Math.max(0, Math.floor((cam[a] - Ra - g.s - bounds.min[a]) / g.cs)));
      const hi = [0, 1, 2].map(a => Math.min(g.cd[a] - 1, Math.floor((cam[a] + Ra + g.s - bounds.min[a]) / g.cs)));
      for (let cz = lo[2]; cz <= hi[2]; cz++) for (let cy = lo[1]; cy <= hi[1]; cy++) for (let cx = lo[0]; cx <= hi[0]; cx++) {
        const c = cx + g.cd[0] * (cy + g.cd[1] * cz);
        for (let t = g.cstart[c], te = g.cstart[c + 1]; t < te; t++) {
          const k = g.order[t];
          if (g.actStamp[k] === e) continue;
          const dx = g.pos[k * 3] - cam[0], dy = g.pos[k * 3 + 1] - cam[1], dz = g.pos[k * 3 + 2] - cam[2];
          if (dx * dx + dy * dy + dz * dz <= Ra2) add(k);
        }
      }
      for (let t = 0; t < n; t++) {
        const k = g.act[t];
        const dx = g.pos[k * 3] - cam[0], dy = g.pos[k * 3 + 1] - cam[1], dz = g.pos[k * 3 + 2] - cam[2];
        const far = g.parStamp[k] !== e && dx * dx + dy * dy + dz * dz > far2;
        g.flags[t] = (g.lastAct[k] !== e - 1 ? 1 : 0) | (far ? 2 : 0);
        g.lastAct[k] = e;
      }
      g.nAct = n;
    }
  }

  // Draw one instanced tile pass: n instances from `inst` starting at element `off`.
  function drawTiles(prog, target, off, n, cols, tile, dstOff) {
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
    gl.viewport(0, 0, target.w, target.h);
    gl.uniform1i(U(gl, prog, 'uTCols'), cols);
    gl.uniform2i(U(gl, prog, 'uTile'), tile[0], tile[1]);
    gl.uniform2i(U(gl, prog, 'uOff'), dstOff[0], dstOff[1]);
    gl.uniform2f(U(gl, prog, 'uDst'), target.w, target.h);
    gl.vertexAttribIPointer(0, 1, gl.INT, 0, off * 4);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, n);
  }

  function setCascadeUniforms(prog, state, mode, temporal) {
    gl.useProgram(prog);
    scene.bind(gl, prog, state); sdf.bind(gl, prog); bindLookup(prog);
    gl.uniform1i(U(gl, prog, 'uBounce'), state.bounce ? 1 : 0);
    gl.uniform1i(U(gl, prog, 'uLodHitC0'), lod.on && state.lodHit === 'c0' ? 1 : 0);
    gl.uniform1i(U(gl, prog, 'uMode'), mode);
    gl.uniform1f(U(gl, prog, 'uTemporal'), temporal);
    gl.uniform3fv(U(gl, prog, 'uBMin'), bounds.min);
    gl.uniform3fv(U(gl, prog, 'uBMax'), bounds.min.map((v, i) => v + bounds.size[i]));
  }
  function setLevelUniforms(prog, i, mode, prev) {
    const c = cascades[i], up = cascades[i + 1];
    bindT(gl, prog, 'uPos', 0, c.posTex);
    bindT(gl, prog, 'uParent', 1, up ? (mode === 1 ? c.parVis : c.parPlain) : c.posTex);
    bindT(gl, prog, 'uUpper', 2, up ? up.rad : c.posTex);
    bindT(gl, prog, 'uUpperPos', 3, up ? up.posTex : c.posTex);
    bindT(gl, prog, 'uPrev', 4, prev);
    gl.uniform1i(U(gl, prog, 'uR'), c.r); gl.uniform1i(U(gl, prog, 'uCols'), c.cols); gl.uniform1i(U(gl, prog, 'uN'), c.N);
    gl.uniform1i(U(gl, prog, 'uUR'), up ? up.r : 1); gl.uniform1i(U(gl, prog, 'uUCols'), up ? up.cols : 1);
    gl.uniform1f(U(gl, prog, 'uStart'), c.start); gl.uniform1f(U(gl, prog, 'uEnd'), c.end);
    gl.uniform1i(U(gl, prog, 'uHasUpper'), up ? 1 : 0);
  }
  const unbindRad = () => { for (let u = 2; u <= 4; u++) { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, null); } };

  // Every probe of every level (the original path; also used to (re)fill everything before/after LOD frames).
  function updateFull(state, perf, mode, temporal) {
    setCascadeUniforms(pCasc, state, mode, temporal);
    for (let i = cascades.length - 1; i >= 0; i--) {
      const c = cascades[i];
      const prev = c.rad, out = c.radPrev;
      setLevelUniforms(pCasc, i, mode, prev);
      perf.begin('cascade ' + i);
      drawFull(gl, out, out.w, out.h);
      perf.end('cascade ' + i);
      c.rad = out; c.radPrev = prev;
    }
    unbindRad();

    perf.begin('radiance atlas');
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, radAll.fb);
    for (const c of cascades) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, c.rad.fb);
      gl.blitFramebuffer(0, 0, c.rad.w, c.rad.h, 0, c.radRow, c.rad.w, c.radRow + c.rad.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    perf.end('radiance atlas');

    // Per-probe irradiance + L1 SH for all levels. irrTex is the target, so bind a different texture to uIrr.
    gl.useProgram(pIrr);
    scene.bind(gl, pIrr, state); sdf.bind(gl, pIrr); bindLookup(pIrr, cascades[0].posTex);
    gl.uniform1i(U(gl, pIrr, 'uNTot'), nTot);
    perf.begin('irradiance');
    drawFull(gl, irrTex, irrTex.w, irrTex.h);
    perf.end('irradiance');
  }

  // Near-field passes for m coarse probes: inst[jOff..] = (g - nearBase) << 1, inst[gOff..] = g << 1 (uploaded).
  function drawNear(state, perf, jOff, gOff, m) {
    if (!m) return;
    gl.bindVertexArray(instVao);
    perf.begin('near field');
    gl.useProgram(pNear);
    scene.bind(gl, pNear, state); sdf.bind(gl, pNear); bindLookup(pNear);
    gl.uniform1i(U(gl, pNear, 'uBounce'), state.bounce ? 1 : 0);
    gl.uniform1i(U(gl, pNear, 'uLodHitC0'), lod.on && state.lodHit === 'c0' ? 1 : 0);
    gl.uniform3fv(U(gl, pNear, 'uBMin'), bounds.min);
    gl.uniform3fv(U(gl, pNear, 'uBMax'), bounds.min.map((v, i) => v + bounds.size[i]));
    gl.uniform1i(U(gl, pNear, 'uNearBase'), nearBase); gl.uniform1i(U(gl, pNear, 'uNearCols'), nearCols);
    drawTiles(pNear, nearAtlas, jOff, m, nearCols, [RN, RN], [0, 0]);
    gl.useProgram(pIrrNear);
    scene.bind(gl, pIrrNear, state); sdf.bind(gl, pIrrNear); bindLookup(pIrrNear, cascades[0].posTex);
    bindT(gl, pIrrNear, 'uNear', 5, nearAtlas);
    gl.uniform1i(U(gl, pIrrNear, 'uNTot'), nTot);
    gl.uniform1i(U(gl, pIrrNear, 'uNearBase'), nearBase); gl.uniform1i(U(gl, pIrrNear, 'uNearCols'), nearCols);
    drawTiles(pIrrNear, irrTex, gOff, m, PW, [5, 1], [0, 0]);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, null);
    perf.end('near field');
    gl.bindVertexArray(gl.fullVao);
  }
  // After a full update with LOD wanted: near field for every coarse probe, so out-of-range ones are sensible too.
  function nearAll(state, perf) {
    const m = nTot - nearBase;
    for (let t = 0; t < m; t++) { inst[t] = t << 1; inst[m + t] = (nearBase + t) << 1; }
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, inst, 0, 2 * m);
    drawNear(state, perf, 0, m, m);
  }

  // LOD path: only the active (and, with round-robin, scheduled) probes. c.rad is persistent; c.radPrev is scratch:
  // new tiles are rendered into it, then copied into c.rad and the radiance atlas (no full-atlas blit).
  // Per-level rate: level i updates every rate^i frames (capped at 32); its active probes are split into that many
  // round-robin groups (k % period), one group per frame, so the per-frame cost is even. Far non-parent probes
  // (lodRR = K) are additionally slowed by K. Fresh (newly active) probes always update. Children merge with
  // whatever their (possibly staler) parents last wrote.
  function updateLod(state, perf, mode, temporal, rr, rate) {
    const G = lod.grids, frame = lod.frame++;
    let n = 0;
    const seg = [];
    for (let i = 0; i < G.length; i++) {
      const g = G[i], o = n, P = Math.min(32, Math.round(rate ** i)), PF = P * (rr > 1 ? rr : 1);
      for (let t = 0; t < g.nAct; t++) {
        const f = g.flags[t], k = g.act[t];
        if (!(f & 1)) {
          const per = f === 2 ? PF : P;
          if (per > 1 && (k + frame) % per !== 0) continue;
        }
        inst[n++] = (k << 1) | (f & 1);
      }
      seg.push([o, n - o]);
      for (let t = 0; t < g.nAct; t++) g.flags[t] &= ~1;              // fresh only on its first frame
    }
    // Irradiance instances: level 0 via FS_IRR (global g); levels >= 1 via the near-field passes (j, then g).
    const irrOff = n;
    for (let t = 0; t < seg[0][1]; t++) inst[n++] = (inst[seg[0][0] + t] >> 1) << 1;
    const irrEnd = n, jOff = n;
    for (let i = 1; i < G.length; i++) {
      const [o, m] = seg[i], b = cascades[i].base - nearBase;
      for (let t = 0; t < m; t++) inst[n++] = (b + (inst[o + t] >> 1)) << 1;
    }
    const nNear = n - jOff, gOff = n;
    for (let t = 0; t < nNear; t++) inst[n++] = inst[jOff + t] + (nearBase << 1);
    lodStats = cascades.map((c, i) => ({ total: c.N, active: G[i].nAct, updated: seg[i][1], rays: seg[i][1] * c.r * c.r }));

    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, inst, 0, n);
    gl.bindVertexArray(instVao);

    setCascadeUniforms(pCascT, state, mode, temporal);
    for (let i = cascades.length - 1; i >= 0; i--) {
      const c = cascades[i], [o, m] = seg[i];
      if (!m) continue;
      gl.useProgram(pCascT);
      setLevelUniforms(pCascT, i, mode, c.rad);
      perf.begin('cascade ' + i);
      drawTiles(pCascT, c.radPrev, o, m, c.cols, [c.r, c.r], [0, 0]);
      unbindRad();
      gl.useProgram(pCopy);
      bindT(gl, pCopy, 'uSrc', 0, c.radPrev);
      drawTiles(pCopy, c.rad, o, m, c.cols, [c.r, c.r], [0, 0]);
      drawTiles(pCopy, radAll, o, m, c.cols, [c.r, c.r], [0, c.radRow]);
      perf.end('cascade ' + i);
    }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, null);

    if (irrEnd > irrOff) {
      gl.useProgram(pIrrT);
      scene.bind(gl, pIrrT, state); sdf.bind(gl, pIrrT); bindLookup(pIrrT, cascades[0].posTex);
      gl.uniform1i(U(gl, pIrrT, 'uNTot'), nTot);
      perf.begin('irradiance');
      drawTiles(pIrrT, irrTex, irrOff, irrEnd - irrOff, PW, [5, 1], [0, 0]);
      perf.end('irradiance');
    }
    drawNear(state, perf, jOff, gOff, nNear);
    gl.bindVertexArray(gl.fullVao);
  }

  function update(state) {
    const perf = state.perf || NOPERF;
    // Testing hook: globalThis.SOLVER_OVERRIDE = { interp, temporal } overrides state (until the UI exists).
    const ov = globalThis.SOLVER_OVERRIDE || {};
    const interp = ov.interp ?? state.interp ?? (state.vis === false ? 'plain' : 'vis');
    const mode = MODE[interp] ?? 1;
    const temporal = Math.min(0.98, Math.max(0, +(ov.temporal ?? state.temporal ?? 0) || 0));
    gl.disable(gl.DEPTH_TEST);

    const cam = state.camPos;
    const wantLod = !!(state.lod && cam && cascades.length > 1);
    // Anything that changes the lighting everywhere invalidates the out-of-range probes: refill them once.
    const key = [mode, !!state.bounce, !!state.lightOn].join();
    if (!wantLod || key !== lod.fullKey) {
      lod.on = false;
      updateFull(state, perf, mode, temporal);
      if (wantLod) nearAll(state, perf);
      lod.fullKey = wantLod ? key : null;            // entering LOD later refills (incl. near field) once
      lodStats = fullStats();
      if (!wantLod) lod.lastCam = null;
      return;
    }
    const R = Math.max(0.25, +state.lodR || lodRDefault);
    const moved = !lod.lastCam || Math.hypot(cam[0] - lod.lastCam[0], cam[1] - lod.lastCam[1], cam[2] - lod.lastCam[2]) > 0.25 * cascades[0].s;
    if (moved || R !== lod.lastR) {
      computeActive(cam, R);
      lod.lastCam = [...cam]; lod.lastR = R;
    }
    lod.on = true; lod.cam = lod.lastCam; lod.R = R;
    updateLod(state, perf, mode, temporal, Math.max(0, state.lodRR | 0), Math.max(1, +(state.lodRate ?? 1) || 1));
  }

  // Mover probes (movers.js): object-space cascade-0 probes, updated after the static cascades, read only by pixels.
  const movers = createMovers(gl, { scene, cascades, bindLookup, sdf, bounds, prelude, hitGlsl: HIT_GLSL });
  return { update: st => { update(st); movers.update(st); }, bindMovers: movers.bind, movers,
    bindLookup, lookupGlsl: LOOKUP + movers.glsl, cascades, irrTex, radAll, interpModes: INTERP_MODES,
    get lodStats() { return lodStats; },             // per level {total, active, updated, rays} for the last update
    get lod() { return { on: lod.on, R: lod.R, band: lod.band, cam: lod.cam }; } };
}
