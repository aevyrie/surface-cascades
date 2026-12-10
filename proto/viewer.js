// Viewer: camera (orbit + fly), final shading (diffuse + glossy), probe overlay, debug views. See INTERFACES.md.
import { HEADER, VS_FULL, program, U, bindT, drawFull, rtTex } from './gl.js';
import { PW } from './linker.js';

// Debug views (state.debug). Key -> [label, DBG id]. '' = normal shading.
export const DEBUG_VIEWS = {
  '': ['shaded', 0],
  irr: ['irradiance (cascades only)', 1],
  light: ['lighting (white albedo)', 2],
  direct: ['direct light only', 3],
  spec: ['specular only', 7],
  pnormal: ['cascade-0 probe normals', 4],
  count: ['valid probe count', 5],
  normal: ['surface normals', 6],
  nearocc: ['near-field occlusion (hits within d0)', 8],
};

// Fallback helpers for the probe debug views, used only when the solver doesn't provide them.
// Relies on the current solver internals (cellIdx, uP0Pos, uP0Nrm, uS0, uGridMin); if those change and the solver
// doesn't define probeCountAt/probeNormalAt, the debug program fails to compile and the view reports that.
const PROBE_DEBUG_FALLBACK = `
int probeCountAt(vec3 p, vec3 n, bool vis){
  vec3 g=(p-uGridMin)/uS0-.5; ivec3 b=ivec3(floor(g)); int cnt=0;
  for(int j=0;j<8;j++){
    ivec3 o=ivec3(j&1,(j>>1)&1,j>>2);
    float kf=cellIdx(b+o); if(kf<0.) continue;
    int k=int(kf+.5);
    vec3 pp=texelFetch(uP0Pos,pTex(k),0).xyz, pn=texelFetch(uP0Nrm,pTex(k),0).xyz;
    if(dot(n,pn)<=0.) continue;
    if(vis){ vec3 a=p+n*.02; vec3 dv=pp-a; float L=length(dv); if(L>.02 && trace(a,dv/L,0.,L-.01)>=0.) continue; }
    cnt++;
  }
  return cnt;
}
vec3 probeNormalAt(vec3 p, vec3 n){
  vec3 g=(p-uGridMin)/uS0-.5; ivec3 b=ivec3(floor(g)); float best=1e9; vec3 r=vec3(0);
  for(int j=0;j<8;j++){
    ivec3 o=ivec3(j&1,(j>>1)&1,j>>2);
    float kf=cellIdx(b+o); if(kf<0.) continue;
    int k=int(kf+.5);
    vec3 pp=texelFetch(uP0Pos,pTex(k),0).xyz; float d=length(pp-p);
    if(d<best){ best=d; r=texelFetch(uP0Nrm,pTex(k),0).xyz; }
  }
  return r;
}
`;

const FS_SHOW = `
uniform vec2 uRes; uniform vec3 uEye, uRt, uUp, uFw; uniform float uTanH, uExpo, uTMax, uReflMax; uniform mat4 uVP;
uniform bool uVis, uRefl; uniform float uBias;
uniform sampler2D uGPos, uGNrm, uGAlb;   // mesh G-buffer (PRIMARY==2): world pos + material id, normal + valid flag
layout(location=0) out vec4 o;
const float PI=3.14159265;

vec3 tonemap(vec3 c){ c=1.-exp(-max(c,0.)*uExpo); return pow(c,vec3(1./2.2)); }

// Karis' analytic fit of the split-sum environment BRDF: spec = F0*x + y.
vec2 envBRDF(float rough, float NoV){
  const vec4 c0=vec4(-1.,-.0275,-.572,.022), c1=vec4(1.,.0425,1.04,-.04);
  vec4 r=rough*c0+c1; float a004=min(r.x*r.x,exp2(-9.28*NoV))*r.x+r.y;
  return vec2(-1.04,1.04)*a004+r.zw;
}

// GGX highlight from the sun and sphere lights (with shadow rays). Sphere size widens the lobe (Karis).
vec3 directSpec(vec3 p, vec3 n, vec3 V, vec3 F0, float rough){
  float a=max(rough*rough,.003), NoV=max(dot(n,V),1e-3), k=a*.5;
  vec3 acc=vec3(0);
  for(int i=0;i<MAX_LIGHTS;i++){
    if(i>=uNumLights) break;
    vec4 L4=uLightPosR[i]; vec3 dl=L4.xyz-p; float d=length(dl); vec3 l=dl/d;
    float NoL=dot(n,l); if(NoL<=0.) continue;
    float aa=min(1.,a+L4.w/(2.*d)), en=(a*a)/(aa*aa);
    vec3 h=normalize(l+V); float NoH=max(dot(n,h),0.), VoH=max(dot(V,h),0.);
    float dd=NoH*NoH*(aa*aa-1.)+1., D=aa*aa/(PI*dd*dd)*en;
    float vis=.25/((NoL*(1.-k)+k)*(NoV*(1.-k)+k));
    vec3 F=F0+(1.-F0)*pow(1.-VoH,5.);
    vec3 E=uLightCol[i]*PI*L4.w*L4.w/(d*d)*NoL;
    if(trace(p+n*.01,l,0.,d-L4.w-.02)>=0.) continue;
    acc+=D*vis*F*E;
  }
  if(dot(uSunCol,uSunCol)>0.){
    vec3 l=normalize(uSunDir); float NoL=dot(n,l);
    if(NoL>0. && trace(p+n*.01,l,0.,uTMax)<0.){
      vec3 h=normalize(l+V); float NoH=max(dot(n,h),0.), VoH=max(dot(V,h),0.);
      float dd=NoH*NoH*(a*a-1.)+1., D=a*a/(PI*dd*dd);
      float vis=.25/((NoL*(1.-k)+k)*(NoV*(1.-k)+k));
      acc+=D*vis*(F0+(1.-F0)*pow(1.-VoH,5.))*uSunCol*NoL;
    }
  }
  return acc;
}

// Diffuse-only shading of a secondary hit (reflection rays).
vec3 shadeHit(vec3 ro, vec3 rd){
  float t=trace(ro,rd,0.,uTMax);
  if(t<0.) return sky(rd);
  vec3 q=ro+rd*t; vec2 m=map(q); vec3 n=calcN(q); vec3 alb,em; float ro2,me;
  material(q,m.y,alb,em,ro2,me);
  vec3 qn=q+n*.005;
  return em+alb*(1.-me*.5)/PI*(irrAt(qn,n,uVis)+directLight(qn,n));
}

// ---- near-field indirect diffuse ("cascade -1", state.nearTrace) ---------------------------------------------
// uNear 0: irrAt (probes only). 1: the pixel traces uNearRays cosine rays over [0, d0], d0 = uNearDist x start of
// level nearLevel(p) (= cascade 1's interval start); hits are shaded like cascade hits, misses take that level's
// merged radiance from beyond d0 (radLevelSum). Interleaved-gradient noise rotated per frame, accumulated over
// frames with reprojection (history in uNearHist, written to the second output). 2: irrAt x SDF ambient occlusion.
uniform int uNear, uNearRays, uFrame, uNearHistMax, uNearLv; uniform float uNearDist;
uniform sampler2D uNearHist; uniform bool uNearHistOk; uniform mat4 uPrevVP; uniform vec3 uPrevEye;
layout(location=1) out vec4 oHist;
vec4 gHist=vec4(0,0,0,-1);   // (accumulated E, encoded eye distance*1024*32 + history count), a<0 = none
vec3 gDirect; bool gHasDirect=false;   // pixel's directLight, when the near trace already computed it
float ign(vec2 px){ return fract(52.9829189*fract(dot(px,vec2(.06711056,.00583715)))); }
vec3 nearHitRadiance(vec3 q){
  vec2 m=map(q); vec3 alb,em; float ro,me; material(q,m.y,alb,em,ro,me);
  vec3 L=isDirectLight(m.y)?vec3(0):em;
  if(dot(alb,alb)>0.){
    vec3 nq=calcN(q), qn=q+nq*.01, E=vec3(0);
#ifndef SKIP_NEARDL
    E+=directLight(qn,nq);
#endif
#ifndef SKIP_NEARIRR
    E+=irrAt(qn,nq,false);
#endif
    L+=alb/PI*E;
  }
  return L;
}
// Returns irradiance; occ = fraction of the (cosine-distributed) rays that hit within d0.
vec3 nearTrace(vec3 pn, vec3 n, int nr, float rot1, float rot2, float rot3, out float occ){
  int lv=nearLevel(pn,uNearLv); float d0=uNearDist*nearLevelStart(lv);
  vec3 t=normalize(abs(n.y)<.999?cross(n,vec3(0,1,0)):cross(n,vec3(1,0,0))), b=cross(n,t);
  vec3 dirs[16]; float w[16]; vec3 Lh=vec3(0); float nh=0.;
#ifndef NEAR_INLOOP
  vec3 hq[16]; int nq=0;   // hits, shaded after the loop (see below)
#endif
  for(int i=0;i<16;i++){
    w[i]=0.; dirs[i]=n;
    if(i>=nr) continue;
    float u=(float(i)+rot1)/float(nr), ph=6.2831853*fract(float(i)*.618034+rot2), r=sqrt(u);
    vec3 d=normalize(t*(r*cos(ph))+b*(r*sin(ph))+n*sqrt(max(1.-u,0.)));
    dirs[i]=d;
#ifdef SKIP_NEARTR
    float h=-1.;
#else
    float h=trace(pn,d,0.,d0);
#endif
#ifdef NEAR_INLOOP
    if(h>=0.){ Lh+=nearHitRadiance(pn+d*h); nh+=1.; } else w[i]=1.;
#else
    if(h>=0.){ hq[nq]=pn+d*h; nq++; nh+=1.; } else w[i]=1.;
#endif
  }
#ifndef NEAR_INLOOP
  // Shading the hits in a compacted loop (k-th hit of each pixel together) instead of inside the ray loop: the
  // shading (directLight's shadow marches) then runs in max(hits) rather than up to nr divergent passes per SIMD
  // group. Same result (summation order only). NEAR_INLOOP = the old structure.
  // The pixel's own directLight is item -1 of the same loop (one directLight call site for pixel + hits, run by
  // every lane at k=-1); shade() picks it up from gDirect. Bit-identical to calling directLight at each site.
#ifdef NEAR_DL_ALL
  for(int k=-1;k<16;k++){
    if(k>=nq) break;
    vec3 sp=pn, sn=n, alb=vec3(1), L=vec3(0);
#ifdef SKIP_NEARHIT
    if(k>=0) break;
#endif
    if(k>=0){
      vec3 q=hq[k]; vec2 m=map(q); vec3 em; float ro,me; material(q,m.y,alb,em,ro,me);
      L=isDirectLight(m.y)?vec3(0):em;
      sn=calcN(q); sp=q+sn*.01;
    }
    if(dot(alb,alb)>0.){
      vec3 Ed=vec3(0);
#ifdef SKIP_NEARDL
      if(k<0)
#endif
      Ed=directLight(sp,sn);
      if(k<0){ gDirect=Ed; gHasDirect=true; }
      else {
#ifndef SKIP_NEARIRR
        Ed+=irrAt(sp,sn,false);
#endif
        L+=alb/PI*Ed;
      }
    }
    Lh+=L;
  }
#else
  // directLight (the shadow marches) for ONE hit per pixel per frame, chosen uniformly by rot3 and weighted by the
  // hit count: an unbiased estimate of the sum over hits that the temporal accumulation averages out. Every hit
  // still gets its emission + irrAt. The pixel's own directLight and the chosen hit's share one call site (two
  // coherent iterations) instead of up to nr divergent ones. NEAR_DL_ALL (URL nearDL=all) = every hit, exact.
  int js=min(int(rot3*float(nq)),nq-1); vec3 jp=pn, jn=n, ja=vec3(0);
  for(int k=0;k<16;k++){
    if(k>=nq) break;
#ifdef SKIP_NEARHIT
    break;
#endif
    vec3 q=hq[k], alb, em; vec2 m=map(q); float ro,me; material(q,m.y,alb,em,ro,me);
    vec3 L=isDirectLight(m.y)?vec3(0):em;
    if(dot(alb,alb)>0.){
      vec3 sn=calcN(q), sp=q+sn*.01;
#ifndef SKIP_NEARIRR
      L+=alb/PI*irrAt(sp,sn,false);
#endif
      if(k==js){ jp=sp; jn=sn; ja=alb/PI*float(nq); }
    }
    Lh+=L;
  }
  for(int k=-1;k<1;k++){
    if(k==0 && dot(ja,ja)==0.) break;
    vec3 Ed=vec3(0);
#ifdef SKIP_NEARDL
    if(k<0)
#endif
    Ed=directLight(k<0?pn:jp,k<0?n:jn);
    if(k<0){ gDirect=Ed; gHasDirect=true; } else Lh+=ja*Ed;
  }
#endif
#endif
  occ=nh/float(nr);
  vec3 Lf=nh<float(nr)?radLevelSum(lv,pn,n,dirs,w,nr):vec3(0);
#ifdef SKIP_NEARMISS
  Lf=vec3(0);
#endif
  return PI*(Lh+Lf)/float(nr);
}
// Classic 5-tap SDF ambient occlusion along the normal over [0, d0] (comparison mode; treats occluders as black).
float sdfAO(vec3 pn, vec3 n){
  float d0=uNearDist*nearLevelStart(nearLevel(pn,uNearLv)), occ=0.;
  for(int k=1;k<=5;k++){ float h=d0*float(k)/5.; occ+=clamp((h-map(pn+n*h).x)/h,0.,1.); }
  return 1.-.5*occ/5.;
}
vec3 nearIndirect(vec3 p, vec3 pn, vec3 n){
  if(uNear==0 || uNumLv<2 || moverAt(pn,n)) return irrAt(pn,n,uVis);   // movers.js: mover pixels use mover probes
  if(uNear==2) return irrAt(pn,n,uVis)*sdfAO(pn,n);
  vec2 px=gl_FragCoord.xy; float fr=5.588238*float(uFrame%64), occ;
#ifdef NEAR_FIXED_NOISE
  fr=0.;   // vskip=fixednoise: same rays every frame (deterministic A/B image comparisons)
#endif
  vec3 E=nearTrace(pn,n,clamp(uNearRays,1,16),ign(px+fr),ign(px.yx+vec2(17,59)+fr),ign(px*vec2(1,-1)+vec2(97,1023)+1.7*fr),occ);
  float cnt=0.; vec3 H=vec3(0);
  if(uNearHistOk){                                   // reproject: same surface point seen last frame?
    vec4 c=uPrevVP*vec4(p,1);
    if(c.w>0.){
      ivec2 q=ivec2(floor((c.xy/c.w*.5+.5)*uRes));
      if(all(greaterThanEqual(q,ivec2(0))) && all(lessThan(q,ivec2(uRes)))){
        vec4 h=texelFetch(uNearHist,q,0);
        float dn=length(p-uPrevEye);
        if(h.a>=0. && abs(floor(h.a/32.)/1024.-dn)<.01+.02*dn){ cnt=mod(h.a,32.); H=h.rgb; }
      }
    }
  }
  cnt=min(cnt+1.,float(uNearHistMax));
  E=mix(H,E,1./cnt);
  gHist=vec4(E,floor(length(p-uEye)*1024.+.5)*32.+cnt);
  return E;
}

// Returns outgoing radiance; spec/diffuse split also written to outputs for the debug views.
vec3 gAlb; bool gHasAlb=false;   // textured base colour from the G-buffer (overrides material() albedo)
vec3 shade(vec3 p, vec3 rd, vec3 n, float id, out vec3 specOut){
  vec3 alb,em; float rough,metal; material(p,id,alb,em,rough,metal);
  if(gHasAlb) alb=gAlb;
  vec3 pn=p+n*uBias;   // primary hits are on the exact surface; the GI/shadow field may be offset by ~½ voxel
  vec3 E=nearIndirect(p,pn,n);
  E+=gHasDirect?gDirect:directLight(pn,n);
  specOut=vec3(0);
  if(metal<.01 && rough>.95) return em+alb/PI*E;      // plain Lambert: the documented convention
#ifdef SKIP_GLOSS
  return em+alb/PI*E;
#endif
  vec3 V=-rd; float NoV=max(dot(n,V),1e-3);
  vec3 F0=mix(vec3(.04),alb,metal);
  vec2 ab=envBRDF(rough,NoV); vec3 specW=F0*ab.x+ab.y;
  vec3 kd=alb*(1.-metal)*(1.-(.04*ab.x+ab.y));         // energy left for the diffuse lobe
  vec3 R=reflect(rd,n);
  vec3 Li=radianceAt(pn,n,R,rough);
  float w=0.;
  if(uRefl && rough<uReflMax){
    w=1.-smoothstep(uReflMax*.25,uReflMax,rough);
    Li=mix(Li,shadeHit(pn+n*.01,R),w);
  }
  specOut=specW*Li+directSpec(pn,n,V,F0,rough)*(1.-w);
  return em+kd/PI*E+specOut;
}

// ---- primary visibility ------------------------------------------------------------------------------------
// PRIMARY 0: exact analytic sceneStatic ∪ sceneDynamic (the solver may use a baked field; the viewer doesn't)
// PRIMARY 1: the SDF provider's map/trace (what GI rays see; debug "primary: sdf")
// PRIMARY 2: rasterised mesh G-buffer + raymarched sceneDynamic, depth-tested against the raster
vec2 vOpU(vec2 a, vec2 b){ return a.x<b.x?a:b; }
vec2 vMap(vec3 p){ return vOpU(sceneStatic(p), sceneDynamic(p)); }
vec3 vNrm(vec3 p){ vec2 e=vec2(.0005,0); return normalize(vec3(vMap(p+e.xyy).x-vMap(p-e.xyy).x,vMap(p+e.yxy).x-vMap(p-e.yxy).x,vMap(p+e.yyx).x-vMap(p-e.yyx).x)); }
float vTrace(vec3 ro, vec3 rd, float tmax){
  float t=0.;
  for(int i=0;i<256;i++){ float d=vMap(ro+rd*t).x; if(d<.0005*max(1.,t)) return t; t+=d; if(t>tmax) return -1.; }
  return t;
}
vec3 dNrm(vec3 p){ vec2 e=vec2(.0005,0); return normalize(vec3(sceneDynamic(p+e.xyy).x-sceneDynamic(p-e.xyy).x,sceneDynamic(p+e.yxy).x-sceneDynamic(p-e.yxy).x,sceneDynamic(p+e.yyx).x-sceneDynamic(p-e.yyx).x)); }
float dTrace(vec3 ro, vec3 rd, float tmax){
  float t=0.;
  for(int i=0;i<128;i++){ float d=sceneDynamic(ro+rd*t).x; if(d<.0005*max(1.,t)) return t; t+=d; if(t>tmax) return -1.; }
  return -1.;
}
bool primaryHit(vec3 ro, vec3 rd, out vec3 p, out vec3 n, out float id){
#if PRIMARY==1
  float t=trace(ro,rd,0.,uTMax); if(t<0.) return false;
  p=ro+rd*t; id=map(p).y; n=calcN(p); return true;
#elif PRIMARY==0
  float t=vTrace(ro,rd,uTMax); if(t<0.) return false;
  p=ro+rd*t; id=vMap(p).y; n=vNrm(p); return true;
#else
  ivec2 px=ivec2(gl_FragCoord.xy);
  vec4 g=texelFetch(uGPos,px,0), gn=texelFetch(uGNrm,px,0);
  float tr=gn.w>0. ? length(g.xyz-ro) : uTMax;
  float td=dTrace(ro,rd,tr);
  if(td>=0.){ p=ro+rd*td; id=sceneDynamic(p).y; n=dNrm(p); return true; }
  if(gn.w<=0.) return false;
  p=g.xyz; n=gn.xyz; id=g.w;
  vec4 ga=texelFetch(uGAlb,px,0); gHasAlb=ga.w>.5; gAlb=ga.rgb;
  return true;
#endif
}

vec3 hue(float h){ return clamp(abs(fract(h+vec3(0,2./3.,1./3.))*6.-3.)-1.,0.,1.); }

void main(){
  vec2 uv=gl_FragCoord.xy/uRes*2.-1.;
  vec3 rd=normalize(uRt*uv.x*uTanH*uRes.x/uRes.y+uUp*uv.y*uTanH+uFw);
  vec3 p, n; float id; oHist=vec4(0,0,0,-1);
  if(!primaryHit(uEye,rd,p,n,id)){ o=vec4(DBG==0?sky(rd):vec3(.05,0,.05),1); return; }
  vec2 m=vec2(0,id); vec3 pb=p+n*uBias;
  vec3 c, sp;
#if DBG==0
  c=shade(p,rd,n,m.y,sp);              // linear HDR; tonemapped in the composite pass
#elif DBG==1
  c=tonemap(nearIndirect(p,pb,n)/PI);
#elif DBG==2
  c=tonemap((nearIndirect(p,pb,n)+directLight(pb,n))/PI);
#elif DBG==3
  c=tonemap(directLight(pb,n)/PI);
#elif DBG==4
  vec3 pn=probeNormalAt(pb,n);
  c=dot(pn,pn)>0. ? (pn*.5+.5)*(.35+.65*max(dot(pn,n),0.)) : vec3(1,0,1);
  if(dot(pn,pn)>0. && dot(pn,n)<.5) c=mix(c,vec3(1,0,0),.6*(1.-smoothstep(0.,.5,dot(pn,n)))); // mismatched normals in red
#elif DBG==5
  int k=probeCountAt(pb,n,uVis);
  c=k==0?vec3(1,0,0):hue(.08+.58*float(k-1)/7.);   // 0 red (hole), 1 orange ... 8 blue
  c*=.55+.45*max(dot(n,normalize(vec3(.3,1,.5))),0.);
#elif DBG==6
  c=n*.5+.5;
#elif DBG==7
  shade(p,rd,n,m.y,sp); c=tonemap(sp);
#elif DBG==8
  float occ; nearTrace(pb,n,16,.5,.5,.5,occ); c=vec3(occ);   // near-field hit fraction within d0 (16 fixed rays)
#endif
  oHist=gHist;
#ifdef SH_COUNT
  c=gShStat.xyz; c.z+=1e4*gShStat.w;   // cost counter: shadow steps, dynamic evals, id lookups + 1e4 x marches
#endif
  vec4 cp=uVP*vec4(p,1);
  o=vec4(c,clamp(cp.z/cp.w*.5+.5,0.,1.));   // alpha = window depth, written to the depth buffer by the composite
}`;

// Mesh G-buffer by vertex pulling: draw 3*triangles vertices, no attributes.
// uTri: RGBA32I per triangle (i0, i1, i2, material); uVPos / uVNrm: RGBA32F per vertex. All TW texels wide.
const VS_G = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp isampler2D;
uniform isampler2D uTri; uniform sampler2D uVPos, uVNrm; uniform mat4 uVP; uniform int uTW;
out vec3 vP; out vec3 vN; out vec2 vUv; flat out float vMat;
void main(){
  int t=gl_VertexID/3, c=gl_VertexID-3*t;
  ivec4 tr=texelFetch(uTri,ivec2(t%uTW,t/uTW),0);
  int vi=c==0?tr.x:(c==1?tr.y:tr.z);
  ivec2 vc=ivec2(vi%uTW,vi/uTW);
  vec4 a=texelFetch(uVPos,vc,0), b=texelFetch(uVNrm,vc,0);   // (pos, u), (normal, v)
  vP=a.xyz; vN=b.xyz; vUv=vec2(a.w,b.w); vMat=float(tr.w);
  gl_Position=uVP*vec4(vP,1);
}`;
// Material table uMat: 2 texels per material: (baseColorFactor rgba), (texture layer or -1, alpha cutoff or -1, -, -).
const FS_G = `#version 300 es
precision highp float; precision highp sampler2D; precision highp sampler2DArray;
in vec3 vP; in vec3 vN; in vec2 vUv; flat in float vMat; uniform vec3 uEye;
uniform sampler2D uMat; uniform sampler2DArray uTex; uniform bool uHasMat;
layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; layout(location=2) out vec4 o2;
void main(){
  vec4 alb=vec4(0); float flag=0.;
  if(uHasMat){
    int m=int(vMat+.5); vec4 f=texelFetch(uMat,ivec2(2*m,0),0), x=texelFetch(uMat,ivec2(2*m+1,0),0);
    if(x.x>=0.){ alb=f*texture(uTex,vec3(vUv,x.x)); flag=1.; }
    else alb=f;
    if(x.y>=0. && alb.a<x.y) discard;                  // alphaMode MASK (and BLEND treated as MASK 0.5)
  }
  vec3 nf=normalize(cross(dFdx(vP),dFdy(vP)));
  if(dot(nf,uEye-vP)<0.) nf=-nf;                       // two-sided: face the viewer
  vec3 ns=vN; float l=length(ns); ns=l>0.?ns/l:nf; if(dot(ns,nf)<0.) ns=-ns;
  vec3 n=dot(ns,nf)>.5?ns:nf;                          // vertex normals unless they disagree badly with the face
  o0=vec4(vP,vMat); o1=vec4(n,1); o2=vec4(alb.rgb,flag);
}`;

// Composite: RC (linear HDR, or display colour for debug views) / reference / split / diff -> canvas.
const FS_COMP = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D uHdr, uRef, uRefLdr;
uniform int uView, uDiffMode; uniform bool uTone, uHasRef, uRefIsLdr;
uniform float uExpo, uSplit, uRefScale, uDiffScale;
out vec4 o;
vec3 tonemap(vec3 c){ c=1.-exp(-max(c,0.)*uExpo); return pow(c,vec3(1./2.2)); }
float lum(vec3 c){ return dot(c,vec3(.2126,.7152,.0722)); }
// the reference may render at a lower resolution than the canvas: map canvas pixel -> reference texel
ivec2 rpx(sampler2D t, ivec2 p){ ivec2 s=textureSize(t,0); return min(ivec2(vec2(p)*vec2(s)/vec2(textureSize(uHdr,0))),s-1); }
vec3 refLin(ivec2 p){ return texelFetch(uRef,rpx(uRef,p),0).rgb*uRefScale; }
vec3 refDisp(ivec2 p){ return uRefIsLdr ? texelFetch(uRefLdr,rpx(uRefLdr,p),0).rgb : tonemap(refLin(p)); }
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy); vec4 h=texelFetch(uHdr,p,0);
  vec3 c=uTone?tonemap(h.rgb):h.rgb;
  if(uHasRef){
    if(uView==1) c=refDisp(p);
    else if(uView==2){ if(gl_FragCoord.x>uSplit) c=refDisp(p); if(abs(gl_FragCoord.x-uSplit)<1.) c=vec3(1); }
    else if(uView==3 && !uRefIsLdr){
      vec3 r=refLin(p); float d=lum(h.rgb)-lum(r);
      float e=(uDiffMode==0 ? abs(d)/(lum(r)+.01) : abs(d))/uDiffScale;
      // grey context from the reference; red = RC too bright, blue = RC too dark
      c=mix(vec3(lum(tonemap(r))*.35), d>0. ? vec3(1.,.3,.1) : vec3(.15,.5,1.), clamp(e,0.,1.));
      if(e>1.) c=mix(c,vec3(1),clamp(e-1.,0.,1.)*.6);   // saturate past the scale toward white
    }
  }
  o=vec4(c,1); gl_FragDepth=h.a;
}`;

// Error statistics: each fragment sums an 8x8 block. Out = (Σ|Δlum|, Σref lum, Σ|Δ|/(ref+.01), ΣΔ²).
const FS_ERR = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D uHdr, uRef; uniform float uRefScale; uniform ivec2 uSize;
out vec4 o;
float lum(vec3 c){ return dot(c,vec3(.2126,.7152,.0722)); }
void main(){
  ivec2 b=ivec2(gl_FragCoord.xy)*8; vec4 s=vec4(0);
  for(int y=0;y<8;y++) for(int x=0;x<8;x++){
    ivec2 p=b+ivec2(x,y); if(p.x>=uSize.x||p.y>=uSize.y) continue;
    float a=lum(texelFetch(uHdr,p,0).rgb), r=lum(texelFetch(uRef,min(ivec2(vec2(p)*vec2(textureSize(uRef,0))/vec2(uSize)),textureSize(uRef,0)-1),0).rgb*uRefScale), d=abs(a-r);
    s+=vec4(d,r,d/(r+.01),d*d);
  }
  o=s;
}`;

const VS_PTS = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D uPos, uNrm; uniform mat4 uVP; uniform float uSize; uniform vec3 uCol; uniform bool uNrmCol;
out vec3 vCol;
void main(){int k=gl_VertexID; ivec2 t=ivec2(k%${PW},k/${PW}); vec3 p=texelFetch(uPos,t,0).xyz;
  vCol=uNrmCol?texelFetch(uNrm,t,0).xyz*.5+.5:uCol;
  gl_Position=uVP*vec4(p,1); gl_PointSize=uSize;}`;
const FS_PTS = `#version 300 es
precision highp float; in vec3 vCol; out vec4 o;
void main(){vec2 c=gl_PointCoord*2.-1.; if(dot(c,c)>1.) discard; o=vec4(vCol,1);}`;

const PROBE_COLORS = [[.1, .9, .6], [.6, .55, 1], [1, .45, .25], [1, .8, .2], [1, 1, 1], [.9, .3, .9], [.3, .9, .9]];
const PROBE_SIZES = [3, 4, 6, 8, 12, 14, 16];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function mul(A, B) { const C = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += A[k * 4 + r] * B[c * 4 + k]; C[c * 4 + r] = s; } return C; }
// Direction from the target toward the eye for orbit angles; the fly camera looks along its negation.
const dirOf = (yaw, pitch) => [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)];
const r4 = x => Math.round(x * 1e4) / 1e4;

const NOPERF = { begin() {}, end() {} };

export const VIEWS = ['rc', 'reference', 'split', 'diff'];

// Float RGBA32F render target with its own framebuffer (needs EXT_color_buffer_float, required by gl.js anyway).
function hdrTarget(gl, w, h) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  t.fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
  t.w = w; t.h = h;
  return t;
}
const free = (gl, t) => { if (t) { gl.deleteFramebuffer(t.fb); gl.deleteTexture(t); } };

// opts.createReference: optional factory from reference.js (createReference(gl, {scene, sdf})), created lazily the
// first time a view other than 'rc' is shown.
export function createViewer(gl, canvas, { scene, sdf, solver, createReference }) {
  const head = HEADER + scene.glsl + sdf.glsl + solver.lookupGlsl;
  const hasProbeDbg = /\bprobeCountAt\s*\(/.test(solver.lookupGlsl) && /\bprobeNormalAt\s*\(/.test(solver.lookupGlsl);
  // Primary visibility: exact geometry (analytic map or rasterised mesh) unless state.primary === 'sdf'.
  const mesh = sdf.mesh || (scene.mesh && scene.mesh.positions ? scene.mesh : null);
  const exactPrim = mesh ? 2 : 0;
  // Offset for GI/shadow lookups from an exact hit: the baked field's surface can sit ~½ voxel away.
  const voxel = sdf.grid?.h || 0;
  // Profiling switches (see INTERFACES.md, Viewer): URL vskip=sun,lights,neardl,nearirr,gloss,vis,refl,legacy,...
  // or globalThis.VIEW_SKIP = 'sun,lights' at runtime. Defines SKIP_* in the view shader (directLight honours
  // SKIP_SUNSH / SKIP_LIGHTSH, only in viewer programs).
  const SKIP_DEF = { sun: 'SKIP_SUNSH', lights: 'SKIP_LIGHTSH', neardl: 'SKIP_NEARDL', nearirr: 'SKIP_NEARIRR', gloss: 'SKIP_GLOSS', legacy: 'SHADOW_LEGACY', count: 'SH_COUNT', nearinloop: 'NEAR_INLOOP', fixednoise: 'NEAR_FIXED_NOISE',
    neartr: 'SKIP_NEARTR', nearhit: 'SKIP_NEARHIT', nearmiss: 'SKIP_NEARMISS', neardlall: 'NEAR_DL_ALL', traceeager: 'TRACE_EAGER' };
  // URL shadow=legacy: the old softShadow loop in the view pass (solver.js; compare cost/image).
  const up = new URLSearchParams(location.search);
  const urlSkip = [up.get('vskip'), up.get('shadow') === 'legacy' && 'legacy', up.get('nearDL') === 'all' && 'neardlall'].filter(Boolean).join(',');
  const skipList = () => String(globalThis.VIEW_SKIP ?? urlSkip).split(',').map(s => s.trim()).filter(Boolean);
  const progs = new Map();          // `${DBG}:${PRIMARY}:${defines}` -> program | Error
  function prog(dbg, prim, defs = '') {
    const key = dbg + ':' + prim + ':' + defs;
    if (!progs.has(key)) {
      const extra = (dbg === 4 || dbg === 5) && !hasProbeDbg ? PROBE_DEBUG_FALLBACK : '';
      try { progs.set(key, program(gl, VS_FULL, HEADER + defs + head.slice(HEADER.length) + `#define DBG ${dbg}\n#define PRIMARY ${prim}\n` + extra + FS_SHOW)); }
      catch (e) { console.warn('view program', key, 'unavailable:', e.message); progs.set(key, e); }
    }
    return progs.get(key);
  }
  prog(0, exactPrim);

  // Mesh upload for the G-buffer (vertex pulling from textures; smooth vertex normals computed here).
  const TW = 4096;
  let gMesh = null, gbuf = null, pG = null;
  if (mesh) {
    const P = mesh.positions, I = mesh.indices, nv = P.length / 3, nt = I.length / 3;
    const N = new Float32Array(nv * 3), MN = mesh.normals, UV = mesh.uvs;
    for (let t = 0; t < nt; t++) {
      const a = I[3 * t] * 3, b = I[3 * t + 1] * 3, c = I[3 * t + 2] * 3;
      const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
      const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;   // area-weighted
      for (const k of [a, b, c]) { N[k] += nx; N[k + 1] += ny; N[k + 2] += nz; }
    }
    const rowsV = Math.ceil(nv / TW), rowsT = Math.ceil(nt / TW);
    const vp = new Float32Array(TW * rowsV * 4), vn = new Float32Array(TW * rowsV * 4), tri = new Int32Array(TW * rowsT * 4);
    for (let i = 0; i < nv; i++) {
      // loaded normals when present (zero = absent for that vertex), else the recomputed smooth ones
      const useM = MN && (MN[3 * i] || MN[3 * i + 1] || MN[3 * i + 2]), S = useM ? MN : N;
      vp.set([P[3 * i], P[3 * i + 1], P[3 * i + 2], UV ? UV[2 * i] : 0], 4 * i);
      vn.set([S[3 * i], S[3 * i + 1], S[3 * i + 2], UV ? UV[2 * i + 1] : 0], 4 * i);
    }
    for (let t = 0; t < nt; t++) tri.set([I[3 * t], I[3 * t + 1], I[3 * t + 2], mesh.triMat ? mesh.triMat[t] : 0], 4 * t);
    const tex = (w, h, internal, format, type, data) => {
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      return t;
    };
    gMesh = { nt, pos: tex(TW, rowsV, gl.RGBA32F, gl.RGBA, gl.FLOAT, vp), nrm: tex(TW, rowsV, gl.RGBA32F, gl.RGBA, gl.FLOAT, vn),
      tri: tex(TW, rowsT, gl.RGBA32I, gl.RGBA_INTEGER, gl.INT, tri) };
    pG = program(gl, VS_G, FS_G);
    loadMaterials(mesh.materials || []);
  }

  // Base-colour textures -> one sRGB texture array (images resized to a common square size, mipmapped), loaded
  // asynchronously; until then the G-buffer uses baseColorFactor (and the shading falls back to material()).
  function loadMaterials(mats) {
    if (!mats.some(m => m.baseColorFactor || m.baseColorTex)) return;
    const urls = [...new Set(mats.map(m => m.baseColorTex).filter(Boolean))];
    const S = urls.length <= 96 ? 512 : urls.length <= 256 ? 256 : 128;
    const table = () => {
      const d = new Float32Array(mats.length * 8);
      mats.forEach((m, i) => {
        const f = m.baseColorFactor || [...(m.albedo || [1, 1, 1]), 1];
        const layer = m.baseColorTex && gMesh.layers?.has(m.baseColorTex) ? gMesh.layers.get(m.baseColorTex) : -1;
        const cut = m.alphaMode === 'MASK' ? (m.alphaCutoff ?? 0.5) : m.alphaMode === 'BLEND' ? 0.5 : -1;
        d.set([f[0], f[1], f[2], f[3] ?? 1, layer, cut, 0, 0], 8 * i);
      });
      if (gMesh.mat) gl.deleteTexture(gMesh.mat);
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, mats.length * 2, 1, 0, gl.RGBA, gl.FLOAT, d);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gMesh.mat = t;
    };
    table();
    if (!urls.length) return;
    const arr = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, arr);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, Math.log2(S) + 1, gl.SRGB8_ALPHA8, S, S, urls.length);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    if (aniso) gl.texParameterf(gl.TEXTURE_2D_ARRAY, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    const layers = new Map(); let done = 0;
    urls.forEach((url, i) => {
      fetch(url).then(r => r.blob())
        .then(b => createImageBitmap(b, { resizeWidth: S, resizeHeight: S, resizeQuality: 'high', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }))
        .then(img => {
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, arr);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
          gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, S, S, 1, gl.RGBA, gl.UNSIGNED_BYTE, img);
          img.close?.(); layers.set(url, i);
        })
        .catch(e => console.warn('base colour texture failed', url, e))
        .finally(() => {
          if (++done < urls.length) return;
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, arr); gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
          gMesh.tex = arr; gMesh.layers = layers; table();
          console.log(`viewer: ${layers.size}/${urls.length} base-colour textures loaded (${S}²)`);
        });
    });
  }
  let emptyArr = null;
  if (mesh) {   // 1-layer placeholder so the sampler2DArray is always complete
    emptyArr = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D_ARRAY, emptyArr);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  }
  function gbufferFor(W, H) {
    if (gbuf && gbuf.w === W && gbuf.h === H) return gbuf;
    if (gbuf) { gl.deleteFramebuffer(gbuf.fb); gl.deleteTexture(gbuf.pos); gl.deleteTexture(gbuf.nrm); gl.deleteTexture(gbuf.alb); gl.deleteRenderbuffer(gbuf.depth); }
    const mk = () => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, W, H, 0, gl.RGBA, gl.FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST); return t; };
    const g = { w: W, h: H, pos: mk(), nrm: mk(), alb: mk(), depth: gl.createRenderbuffer(), fb: gl.createFramebuffer() };
    gl.bindRenderbuffer(gl.RENDERBUFFER, g.depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, W, H);
    gl.bindFramebuffer(gl.FRAMEBUFFER, g.fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, g.pos, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, g.nrm, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, g.alb, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, g.depth);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
    return (gbuf = g);
  }
  function drawGbuffer(cam, W, H) {
    const g = gbufferFor(W, H);
    gl.bindFramebuffer(gl.FRAMEBUFFER, g.fb);
    gl.viewport(0, 0, W, H);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 2, [0, 0, 0, 0]); gl.clearBufferfv(gl.DEPTH, 0, [1]);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.disable(gl.CULL_FACE);
    gl.useProgram(pG);
    gl.bindVertexArray(gl.emptyVao);
    bindT(gl, pG, 'uVPos', 0, gMesh.pos); bindT(gl, pG, 'uVNrm', 1, gMesh.nrm); bindT(gl, pG, 'uTri', 2, gMesh.tri);
    gl.uniform1i(U(gl, pG, 'uTW'), TW);
    gl.uniform1i(U(gl, pG, 'uHasMat'), gMesh.mat ? 1 : 0);
    if (gMesh.mat) bindT(gl, pG, 'uMat', 3, gMesh.mat);
    bindT(gl, pG, 'uTex', 4, gMesh.tex || emptyArr, gl.TEXTURE_2D_ARRAY);
    gl.uniformMatrix4fv(U(gl, pG, 'uVP'), false, cam.VP); gl.uniform3fv(U(gl, pG, 'uEye'), cam.eye);
    gl.drawArrays(gl.TRIANGLES, 0, gMesh.nt * 3);
    gl.disable(gl.DEPTH_TEST);
    return g;
  }
  const pPts = program(gl, VS_PTS, FS_PTS);
  const pComp = program(gl, VS_FULL, FS_COMP);
  const pErr = program(gl, VS_FULL, FS_ERR);
  let hdr = null, refOut = null, errT = null, errBuf = null;
  // Near trace (state.nearTrace === 1): ping-pong history targets + framebuffers writing hdr (0) and history (1).
  let nearH = null, nearFb = null, nearCur = 0, nearFrame = 0, nearPrev = null, nearKey = '';
  const nearDummy = hdrTarget(gl, 1, 1);   // bound to uNearHist when the history is unused (never a render target here)
  function nearTargets(W, H) {
    if (nearH && nearH[0].w === W && nearH[0].h === H) return;
    if (nearH) { nearH.forEach(t => free(gl, t)); nearFb.forEach(f => gl.deleteFramebuffer(f)); }
    nearH = [hdrTarget(gl, W, H), hdrTarget(gl, W, H)];
    nearFb = nearH.map(t => {
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, hdr, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, t, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      return fb;
    });
    nearPrev = null;
  }
  let ref = null, refErr = '', refKey = '', errStats = null, errT0 = 0;
  let split = 0.5, splitDrag = false;
  function ensureRef() {
    if (ref || refErr) return ref;
    if (!createReference) { refErr = 'reference.js not available'; return null; }
    try { ref = createReference(gl, { scene, sdf }); }
    catch (e) { console.error(e); refErr = 'reference failed: ' + (e.message || e); }
    return ref;
  }
  // Linear HDR texture of the reference: prefer a documented mean texture, else a running sum divided by samples.
  function refHdr() {
    if (!ref) return null;
    if (ref.hdrTex) return { tex: ref.hdrTex, scale: ref.hdrIsSum ? 1 / Math.max(1, ref.samples) : 1 };
    const t = ref.meanTex ?? ref.accumTex ?? ref.accum ?? ref.hdr;
    if (!t || !(t instanceof WebGLTexture)) return null;
    const sum = ref.hdrIsSum ?? (t === ref.accumTex || t === ref.accum);
    return { tex: t, scale: sum ? 1 / Math.max(1, ref.samples) : 1 };
  }

  const B = scene.bounds, diag = Math.hypot(...B.size);
  const tMax = Math.max(30, diag * 1.5);

  // ---- camera ------------------------------------------------------------------------------------------------
  const cam0 = scene.camera;
  function initialPose() {
    const target = [...cam0.target];
    let yaw = cam0.yaw ?? 0, pitch = cam0.pitch ?? 0, dist = cam0.dist ?? 2;
    let eye;
    if (cam0.eye) {
      const d = sub(cam0.eye, target); dist = Math.hypot(...d) || dist;
      yaw = Math.atan2(d[0], d[2]); pitch = Math.asin(Math.max(-1, Math.min(1, d[1] / dist)));
      eye = [...cam0.eye];
    } else eye = add(target, dirOf(yaw, pitch), dist);
    return { mode: cam0.eye || diag > 15 ? 'fly' : 'orbit', target, yaw, pitch, dist, eye };
  }
  let pose = initialPose();
  const maxDist = cam0.maxDist ?? Math.max(pose.dist * 1.05, 0.5);
  let speed = Math.max(0.5, diag / 12), locked = false, changed = false;
  const keys = new Set();

  function syncEye() { if (pose.mode === 'orbit') pose.eye = add(pose.target, dirOf(pose.yaw, pose.pitch), pose.dist); }
  function setMode(m) {
    if (m === pose.mode || (m !== 'fly' && m !== 'orbit')) return;
    syncEye();
    if (m === 'orbit') {        // orbit around the point we're looking at, at the current distance
      pose.dist = Math.min(maxDist, Math.max(0.2, pose.dist));
      pose.target = add(pose.eye, dirOf(pose.yaw, pose.pitch), -pose.dist);
    }
    pose.mode = m; changed = true;
  }

  let drag = null, viewMode = 'rc';
  const nearSplit = e => viewMode === 'split' && Math.abs(e.clientX - canvas.getBoundingClientRect().left - split * canvas.clientWidth) < 8;
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId); canvas.focus();
    if (nearSplit(e)) splitDrag = true; else drag = [e.clientX, e.clientY];
  });
  canvas.addEventListener('pointermove', e => {
    canvas.style.cursor = splitDrag || nearSplit(e) ? 'ew-resize' : '';
    if (splitDrag) { split = Math.max(0, Math.min(1, (e.clientX - canvas.getBoundingClientRect().left) / canvas.clientWidth)); changed = true; return; }
    if (!drag || locked) return;
    pose.yaw -= (e.clientX - drag[0]) * 0.005;
    pose.pitch = Math.max(-1.5, Math.min(1.5, pose.pitch + (e.clientY - drag[1]) * 0.005));
    drag = [e.clientX, e.clientY]; changed = true;
  });
  canvas.addEventListener('pointerup', () => { drag = null; splitDrag = false; });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    if (locked) return;
    if (pose.mode === 'orbit') pose.dist = Math.max(0.2, Math.min(maxDist, pose.dist * Math.exp(e.deltaY * 0.001)));
    else speed = Math.max(0.05, Math.min(500, speed * Math.exp(-e.deltaY * 0.001)));
    changed = true;
  }, { passive: false });
  const typing = e => /INPUT|SELECT|TEXTAREA/.test(e.target.tagName);
  window.addEventListener('keydown', e => { if (!typing(e) && !e.metaKey && !e.ctrlKey) keys.add(e.code); });
  window.addEventListener('keyup', e => keys.delete(e.code));
  window.addEventListener('blur', () => keys.clear());

  let lastT = 0;
  function moveFly(now) {
    const dt = lastT ? Math.min(0.1, (now - lastT) / 1000) : 0; lastT = now;
    if (locked || pose.mode !== 'fly' || !keys.size) return;
    const f = dirOf(pose.yaw, pose.pitch).map(x => -x), r = norm(cross(f, [0, 1, 0]));
    let m = [0, 0, 0];
    if (keys.has('KeyW')) m = add(m, f); if (keys.has('KeyS')) m = add(m, f, -1);
    if (keys.has('KeyD')) m = add(m, r); if (keys.has('KeyA')) m = add(m, r, -1);
    if (keys.has('KeyE') || keys.has('Space')) m[1] += 1; if (keys.has('KeyQ')) m[1] -= 1;
    if (!dot(m, m)) return;
    const v = speed * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 4 : 1) * dt;
    pose.eye = add(pose.eye, norm(m), v); changed = true;
  }

  function camera(aspect) {
    syncEye();
    const eye = pose.eye, f = dirOf(pose.yaw, pose.pitch).map(x => -x);
    const r = norm(cross(f, [0, 1, 0])), u = cross(r, f);
    const V = new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, eye), -dot(u, eye), dot(f, eye), 1]);
    const th = Math.tan(35 * Math.PI / 180), n = 0.02, fa = tMax * 1.5, ff = 1 / th;
    const P = new Float32Array([ff / aspect, 0, 0, 0, 0, ff, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]);
    return { eye, r, u, f, th, VP: mul(P, V) };
  }

  // Benchmark path, u in [0,1]. scene.camera.bench = [{eye, target}, ...] keyframes overrides the default,
  // which sweeps the initial view ±50° around its target with a gentle dolly and tilt.
  function benchPose(u) {
    const kf = cam0.bench;
    if (Array.isArray(kf) && kf.length > 1) {
      const x = u * (kf.length - 1), i = Math.min(kf.length - 2, Math.floor(x)), t = x - i;
      const s = t * t * (3 - 2 * t), a = kf[i], b = kf[i + 1];
      const eye = a.eye.map((v, j) => v + (b.eye[j] - v) * s), tg = a.target.map((v, j) => v + (b.target[j] - v) * s);
      const d = sub(eye, tg), L = Math.hypot(...d);
      return { mode: 'fly', eye, target: tg, dist: L, yaw: Math.atan2(d[0], d[2]), pitch: Math.asin(d[1] / L) };
    }
    const p0 = initialPose(), w = 2 * Math.PI * u;
    const yaw = p0.yaw + 0.87 * Math.sin(w), pitch = p0.pitch + 0.12 * Math.sin(2 * w);
    const dist = p0.dist * (0.85 + 0.15 * Math.cos(w));
    return { mode: 'orbit', target: p0.target, yaw, pitch, dist, eye: add(p0.target, dirOf(yaw, pitch), dist) };
  }

  // ---- render ------------------------------------------------------------------------------------------------
  // state: see INTERFACES.md. Viewer-only extras: resScale (render resolution factor), refl (reflection rays),
  // view ('rc' | 'reference' | 'split' | 'diff'), diffMode ('rel' | 'abs'), diffScale (error mapped to full colour).
  let lastErr = '', lastCam = null;
  function render(state) {
    const perf = state.perf || NOPERF;
    moveFly(state.wallTime ?? state.time);
    const sc = state.resScale || 1;
    const W = Math.max(1, Math.round(canvas.clientWidth * sc)), H = Math.max(1, Math.round(canvas.clientHeight * sc));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    if (!hdr || hdr.w !== W || hdr.h !== H) {
      free(gl, hdr); hdr = hdrTarget(gl, W, H);
      if (nearH) { nearH.forEach(t => free(gl, t)); nearFb.forEach(f => gl.deleteFramebuffer(f)); nearH = null; }
      free(gl, errT); errT = hdrTarget(gl, Math.ceil(W / 8), Math.ceil(H / 8)); errBuf = new Float32Array(errT.w * errT.h * 4);
      if (refOut) { free(gl, refOut); refOut = null; }
    }
    const cam = camera(W / H);
    Object.assign(cam, { W, H, aspect: W / H, tMax });
    lastCam = cam;
    const dv = DEBUG_VIEWS[state.debug] || DEBUG_VIEWS[''];
    const prim = state.primary === 'sdf' ? 1 : exactPrim;
    const skip = skipList();
    const defs = skip.filter(k => SKIP_DEF[k]).map(k => `#define ${SKIP_DEF[k]}\n`).join('') + (globalThis.VIEW_DEFS || '');   // VIEW_DEFS: raw #defines (experiments)
    let p = prog(dv[1], prim, defs);
    lastErr = '';
    if (p instanceof Error) { lastErr = `debug view "${state.debug}" unavailable (see console)`; p = prog(0, prim, defs); }
    const vis = (state.interp ? state.interp !== 'plain' : !!state.vis) && !skip.includes('vis');

    // 0. Mesh scenes: rasterise the G-buffer (exact triangles) for primary visibility.
    let g = null;
    if (prim === 2) { perf.begin('gbuffer'); g = drawGbuffer(cam, W, H); perf.end('gbuffer'); }

    // 1. RC image -> HDR float target (rgb = linear radiance, a = depth).
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(p);
    if (g) { bindT(gl, p, 'uGPos', 5, g.pos); bindT(gl, p, 'uGNrm', 6, g.nrm); bindT(gl, p, 'uGAlb', 7, g.alb); }
    gl.uniform1f(U(gl, p, 'uBias'), prim === 1 ? 0.005 : Math.max(0.005, 0.5 * voxel));
    scene.bind(gl, p, state); sdf.bind(gl, p); solver.bindLookup(p);
    solver.bindMovers?.(p, state);   // mover probes (movers.js), texture unit 3
    gl.uniform2f(U(gl, p, 'uRes'), W, H);
    gl.uniform3fv(U(gl, p, 'uEye'), cam.eye); gl.uniform3fv(U(gl, p, 'uRt'), cam.r);
    gl.uniform3fv(U(gl, p, 'uUp'), cam.u); gl.uniform3fv(U(gl, p, 'uFw'), cam.f);
    gl.uniform1f(U(gl, p, 'uTanH'), cam.th); gl.uniform1f(U(gl, p, 'uExpo'), state.expo ?? 1);
    gl.uniform1f(U(gl, p, 'uTMax'), tMax); gl.uniform1f(U(gl, p, 'uReflMax'), 0.4);
    gl.uniformMatrix4fv(U(gl, p, 'uVP'), false, cam.VP);
    gl.uniform1i(U(gl, p, 'uVis'), vis ? 1 : 0); gl.uniform1i(U(gl, p, 'uRefl'), state.refl === false || skip.includes('refl') ? 0 : 1);
    // Near-field trace ("cascade -1"): state.nearTrace 0 off | 1 trace | 2 SDF AO; nearRays, nearDist, nearHist.
    const nearMode = +(state.nearTrace ?? 0) || 0;
    gl.uniform1i(U(gl, p, 'uNear'), nearMode);
    gl.uniform1i(U(gl, p, 'uNearRays'), Math.max(1, Math.min(16, Math.round(state.nearRays || 4))));
    gl.uniform1f(U(gl, p, 'uNearDist'), state.nearDist || 1);
    gl.uniform1i(U(gl, p, 'uNearLv'), Math.max(1, Math.round(state.nearLevel || 1)));
    gl.uniform1i(U(gl, p, 'uNearHistMax'), Math.max(1, Math.min(31, Math.round(state.nearHist ?? 16))));
    gl.uniform1i(U(gl, p, 'uFrame'), nearFrame++);
    let target = hdr;
    if (nearMode === 1) {
      nearTargets(W, H);
      const key = JSON.stringify([state.nearRays, state.nearDist, state.nearLevel, dv[1], prim]);
      if (key !== nearKey) { nearKey = key; nearPrev = null; }
      const prev = nearCur; nearCur ^= 1;
      bindT(gl, p, 'uNearHist', 4, nearH[prev]);
      gl.uniform1i(U(gl, p, 'uNearHistOk'), nearPrev ? 1 : 0);
      gl.uniformMatrix4fv(U(gl, p, 'uPrevVP'), false, nearPrev ? nearPrev.VP : cam.VP);
      gl.uniform3fv(U(gl, p, 'uPrevEye'), nearPrev ? nearPrev.eye : cam.eye);
      target = { fb: nearFb[nearCur] };
      nearPrev = { VP: cam.VP, eye: [...cam.eye] };
    } else { nearPrev = null; bindT(gl, p, 'uNearHist', 4, nearDummy); }
    perf.begin('view');
    drawFull(gl, target, W, H);
    perf.end('view');

    // 2. Reference (progressive), only while a view needs it. Reset whenever what it sees changes.
    viewMode = VIEWS.includes(state.view) ? state.view : 'rc';
    let rh = null;
    const wantRef = viewMode !== 'rc' && dv[1] === 0;
    if (wantRef && ensureRef()) {
      if (!refOut) { refOut = rtTex(gl, W, H); refKey = ''; }
      // reference.js also resets itself on any scene/sdf uniform change (so time only matters if something moves)
      const key = JSON.stringify([cam.eye, cam.f, W, H]);
      if (key !== refKey) { refKey = key; try { ref.reset(); } catch (e) { console.error(e); } }
      try {
        ref.render(state, cam, refOut);       // times itself as 'reference'
        rh = refHdr();
      } catch (e) { console.error(e); refErr = 'reference failed: ' + (e.message || e); ref = null; }
    }

    // 3. Composite to the canvas (writes depth for the probe overlay).
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.ALWAYS);
    gl.clear(gl.DEPTH_BUFFER_BIT | gl.COLOR_BUFFER_BIT);
    gl.useProgram(pComp);
    bindT(gl, pComp, 'uHdr', 0, hdr);
    bindT(gl, pComp, 'uRef', 1, rh ? rh.tex : hdr);
    bindT(gl, pComp, 'uRefLdr', 2, refOut || hdr);
    const hasRef = !!(wantRef && ref && (rh || refOut));
    gl.uniform1i(U(gl, pComp, 'uView'), VIEWS.indexOf(viewMode));
    gl.uniform1i(U(gl, pComp, 'uTone'), dv[1] === 0 ? 1 : 0);
    gl.uniform1i(U(gl, pComp, 'uHasRef'), hasRef ? 1 : 0);
    gl.uniform1i(U(gl, pComp, 'uRefIsLdr'), rh ? 0 : 1);
    gl.uniform1f(U(gl, pComp, 'uRefScale'), rh ? rh.scale : 1);
    gl.uniform1f(U(gl, pComp, 'uExpo'), state.expo ?? 1);
    gl.uniform1f(U(gl, pComp, 'uSplit'), split * W);
    gl.uniform1i(U(gl, pComp, 'uDiffMode'), state.diffMode === 'abs' ? 1 : 0);
    gl.uniform1f(U(gl, pComp, 'uDiffScale'), state.diffScale || 0.5);
    perf.begin('composite');
    drawFull(gl, null, W, H);
    perf.end('composite');
    if (hasRef && viewMode === 'diff' && !rh) lastErr = 'diff needs the reference HDR texture (not exposed yet)';

    // 4. Error statistics (diff/split views), read back at most every 500 ms (readPixels stalls).
    const now = performance.now();
    if (hasRef && rh && (viewMode === 'diff' || viewMode === 'split') && now - errT0 > 500) {
      errT0 = now;
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(pErr);
      bindT(gl, pErr, 'uHdr', 0, hdr); bindT(gl, pErr, 'uRef', 1, rh.tex);
      gl.uniform1f(U(gl, pErr, 'uRefScale'), rh.scale); gl.uniform2i(U(gl, pErr, 'uSize'), W, H);
      drawFull(gl, errT, errT.w, errT.h);
      gl.readPixels(0, 0, errT.w, errT.h, gl.RGBA, gl.FLOAT, errBuf);
      const t = [0, 0, 0, 0];
      for (let i = 0; i < errBuf.length; i += 4) for (let j = 0; j < 4; j++) t[j] += errBuf[i + j];
      const n = W * H;
      errStats = { relL1: t[0] / Math.max(1e-9, t[1]), mre: t[2] / n, mae: t[0] / n, rmse: Math.sqrt(t[3] / n), samples: ref.samples };
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.enable(gl.DEPTH_TEST);
    }
    if (!hasRef || !rh) errStats = null;

    const lvl = state.probes;
    if (lvl >= 0 && solver.cascades[lvl]) {
      const c = solver.cascades[lvl];
      gl.depthFunc(gl.LEQUAL);
      gl.useProgram(pPts);
      gl.bindVertexArray(gl.emptyVao);
      bindT(gl, pPts, 'uPos', 0, c.posTex);
      bindT(gl, pPts, 'uNrm', 1, c.nrmTex);
      gl.uniformMatrix4fv(U(gl, pPts, 'uVP'), false, cam.VP);
      gl.uniform1f(U(gl, pPts, 'uSize'), (PROBE_SIZES[lvl] ?? 16) * sc);
      gl.uniform3fv(U(gl, pPts, 'uCol'), PROBE_COLORS[lvl] ?? [1, 1, 1]);
      gl.uniform1i(U(gl, pPts, 'uNrmCol'), state.debug === 'pnormal' ? 1 : 0);
      perf.begin('overlay');
      gl.drawArrays(gl.POINTS, 0, c.N);
      if (lvl === 0) solver.movers?.drawOverlay?.(cam.VP, (PROBE_SIZES[0] + 1) * sc, state.debug === 'pnormal');   // movers.js
      perf.end('overlay');
    }
  }

  return {
    render,
    get error() { return lastErr; },
    get camera() { return lastCam; },        // {eye, r, u, f, th, VP, W, H, aspect, tMax} as passed to the reference
    get reference() { return ref; },
    get referenceError() { return refErr; },
    get samples() { return ref ? ref.samples ?? 0 : 0; },
    get errorStats() { return errStats; },    // {relL1, mre, mae, rmse, samples} in diff/split views, else null
    get hdr() { return hdr; },                // RC linear HDR (rgb) + depth (a), RGBA32F
    get primaryModes() { return mesh ? ['exact (raster)', 'sdf'] : ['exact', 'sdf']; },
    get split() { return split; }, set split(v) { split = Math.max(0, Math.min(1, +v || 0.5)); },
    resetReference() { refKey = ''; },
    // Swap the reference factory (e.g. a late-loaded or mock reference.js); the reference is recreated on demand.
    setReferenceFactory(f) { createReference = f; ref = null; refErr = ''; refKey = ''; free(gl, refOut); refOut = null; },
    get mode() { return pose.mode; },
    setMode,
    reset() { pose = initialPose(); changed = true; },
    lock(v) { locked = v; keys.clear(); },
    getPose() { syncEye(); return structuredClone(pose); },
    setPose(p) { pose = structuredClone(p); },
    benchPose,
    // Compact pose string for the URL, and back.
    serialize() {
      syncEye();
      return pose.mode === 'orbit'
        ? ['o', ...pose.target, pose.yaw, pose.pitch, pose.dist].map(v => typeof v === 'number' ? r4(v) : v).join(',')
        : ['f', ...pose.eye, pose.yaw, pose.pitch].map(v => typeof v === 'number' ? r4(v) : v).join(',');
    },
    deserialize(s) {
      const a = String(s || '').split(','), v = a.slice(1).map(Number);
      if (v.some(isNaN)) return;
      if (a[0] === 'o' && v.length === 6) { pose = { ...pose, mode: 'orbit', target: v.slice(0, 3), yaw: v[3], pitch: v[4], dist: v[5] }; syncEye(); }
      if (a[0] === 'f' && v.length === 5) pose = { ...pose, mode: 'fly', eye: v.slice(0, 3), yaw: v[3], pitch: v[4] };
    },
    takeChanged() { const c = changed; changed = false; return c; },
    get speed() { return speed; },
  };
}
