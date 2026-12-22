#!/usr/bin/env python3
"""Real-time Schwarzschild null-geodesic ray tracer (CUDA via CuPy)."""
from __future__ import annotations

import argparse
import dataclasses
import functools
import math
import os
import re
import struct
import time
import warnings
import zlib

import numpy as np

import gr_physics as phys

__version__ = "0.8.0"

COLOR_MODES = ("gray", "blackbody", "classic")
ORDER_LIMITS = ((0, "PRIMARY"), (1, "PRIMARY+SECONDARY"), (11, "ALL"))
DEFAULT_TURBULENCE = 0.5
DEFAULT_BLOOM = 0.15
MAX_RENDER_SIDE = 16384
MAX_TABLE_BYTES = 4 * 1024**3
# Large supersampled stills are split into launches of this many rays, which
# keeps each one far below the 2 s limit of the Windows GPU watchdog.
RAYS_PER_LAUNCH = 1 << 26

# Geodesic tables are built once, in double precision, and stored as float32.
# Their rows (impact parameters) come from RayGrid in gr_physics.
TABLE_CUDA = r"""
__device__ inline void rk4(double& u,double& v,const double h){
 const double k1u=v,k1v=3.0*u*u-u;
 const double u2=u+0.5*h*k1u,v2=v+0.5*h*k1v,k2u=v2,k2v=3.0*u2*u2-u2;
 const double u3=u+0.5*h*k2u,v3=v+0.5*h*k2v,k3u=v3,k3v=3.0*u3*u3-u3;
 const double u4=u+h*k3u,v4=v+h*k3v,k4u=v4,k4v=3.0*u4*u4-u4;
 u+=(h/6.0)*(k1u+2.0*k2u+2.0*k3u+k4u);
 v+=(h/6.0)*(k1v+2.0*k2v+2.0*k3v+k4v);
}

// Sky transfer: the orbital angle at which each escaping ray leaves through
// the background sphere (u_bg = 0: infinity).
extern "C" __global__
void build_transfer(float* phi_exit,const double* impact,const int n,
 const double r_cam,const double u_bg,const double step,const int max_steps){
 const int i=blockDim.x*blockIdx.x+threadIdx.x; if(i>=n)return;
 const double b=impact[i];
 double u=1.0/r_cam;
 double v=sqrt(fmax(0.0,1.0/(b*b)-u*u+2.0*u*u*u));
 for(int it=0;it<max_steps;++it){
  double nu=u,nv=v; rk4(nu,nv,step);
  if(nu<=u_bg&&nv<0.0){
   // Interpolate the crossing inside the step; rounding it to a whole
   // step would shear the lensed sky into visible stairs.
   phi_exit[i]=(float)(((double)it+(u-u_bg)/(u-nu))*step);
   return;
  }
  u=nu; v=nv;
 }
}

// Path cache: u(phi)=1/r along each ray and the light travel time from the
// camera, dt/dphi = 1/(b u^2 (1-2u)), by Simpson's rule.  u=0 marks "no data".
extern "C" __global__
void build_path_table(float* path,float* delay,const double* impact,
 const int nray,const int nphi,const int store_every,
 const double r_cam,const double disk_rout,const double step){
 const int i=blockDim.x*blockIdx.x+threadIdx.x; if(i>=nray)return;
 const double b=impact[i],uout=1.0/disk_rout;
 float* row=path+(long long)i*nphi;
 float* trow=delay+(long long)i*nphi;
 double u=1.0/r_cam,t=0.0;
 double v=sqrt(fmax(0.0,1.0/(b*b)-u*u+2.0*u*u*u));
 double rate=1.0/(b*u*u*(1.0-2.0*u));
 row[0]=(float)u;
 int s=1;
 const int maxit=(nphi-1)*store_every;
 for(int it=1;it<=maxit;++it){
  double nu=u,nv=v; rk4(nu,nv,step);
  if(!isfinite(nu)||nu>=0.5)return;
  if(nu<0.5*uout&&nv<0.0)return;  // receding beyond 2 r_out: never comes back
  const double um=0.5*(u+nu)+0.125*step*(v-nv);
  const double nrate=1.0/(b*nu*nu*(1.0-2.0*nu));
  t+=(step/6.0)*(rate+4.0/(b*um*um*(1.0-2.0*um))+nrate);
  u=nu; v=nv; rate=nrate;
  if(it%store_every==0){row[s]=(float)u;trow[s]=(float)t;++s;}
 }
}
"""

COMMON_CUDA = r"""
__device__ inline float clampf(float x,float lo,float hi){return fminf(hi,fmaxf(lo,x));}

__device__ inline float srgb_oetf(float c){
 c=clampf(c,0.0f,1.0f);
 return (c<=0.0031308f)?12.92f*c:1.055f*powf(c,1.0f/2.4f)-0.055f;
}

__device__ inline unsigned char encode8(float c){return (unsigned char)(255.0f*srgb_oetf(c)+0.5f);}
"""

# The only declaration of the per-frame parameters: struct_dtype() derives the
# matching NumPy record from this text.
SCENE_CUDA = r"""
struct Scene{
 const unsigned char* sky; const float* srgb_lut; int sw,sh;
 const float* pexit; int tn; float exit_scale;                // sky transfer table
 const float* path; const float* delay; int nray,ncapt,nphi;  // orbit tables
 float inv_dphi,phimax,critical,inv_floor,capt_scale,esc_scale;
 const float* rim_lut; int nrim; float b_rim;
 const float* flux_lut; int nflux;
 const float* bb_lut; int nbb; float bb_lnT0,bb_inv_dlnT,bb_lnY_ref;
 const float* turb_lut; int turb_nr,turb_naz,turb_cycle;
 float turb_phase,turb_sigma,turb_life,turb_lnr_period;
 float er[3],rt[3],up[3];
 float rcam,fcam,rin,rout,disk_sin_half,rotation_sign,tmax,exposure;
 int disk_on,grid_on,rel_on,limb_on,order_debug,g_debug,color_mode,max_order;
 int w,h,ssaa; float tanx,tany;
 unsigned char* out; float* linear;                           // linear=0: 8-bit output
};
"""

RENDER_CUDA = SCENE_CUDA + COMMON_CUDA + r"""
#define PI 3.14159265358979323846f
#define LIMB_K 2.06f
#define RING_BAND 2.5f  // pixels
#define RING_SSAA 8

// The two table rows around one ray and the weight of the second.
struct Orbit{const float* a; const float* b; const float* ta; const float* tb; float f;};

// Mirrors RayGrid.position in gr_physics: rows are uniform in
// ln|theta-critical| and never interpolate across the critical ray.
__device__ Orbit select_orbit(const Scene& S,float theta){
 const float d=theta-S.critical;
 const float x=logf(fmaxf(1.0f,fabsf(d)*S.inv_floor));
 const int last=(d<0.0f)?S.ncapt-1:S.nray-1;
 const float pos=(d<0.0f)?fmaxf(0.0f,(float)last-x*S.capt_scale)
                         :fminf((float)last,(float)S.ncapt+x*S.esc_scale);
 const int i0=min((int)pos,last),i1=min(i0+1,last);
 Orbit o;
 o.a=S.path+(long long)i0*S.nphi; o.b=S.path+(long long)i1*S.nphi;
 o.ta=S.delay+(long long)i0*S.nphi; o.tb=S.delay+(long long)i1*S.nphi;
 o.f=pos-i0;
 return o;
}

// Bilinear lookup of u=1/r at orbital angle ph, and optionally of the light
// travel time; 0 means the ray was captured or left the disk region earlier.
__device__ float path_u(const Scene& S,const Orbit& o,float ph,float* delay){
 const float x=ph*S.inv_dphi;
 const int j=(int)x;
 if(ph<0.0f||j>=S.nphi-1)return 0.0f;
 const float g=x-j;
 float f=o.f;
 float a=o.a[j]*(1.0f-g)+o.a[j+1]*g,b=o.b[j]*(1.0f-g)+o.b[j+1]*g;
 const int in_a=o.a[j]>0.0f&&o.a[j+1]>0.0f,in_b=o.b[j]>0.0f&&o.b[j+1]>0.0f;
 if(!(in_a&&in_b)){
  // One of the two rows has ended: use the nearer one alone.
  if(!(f<0.5f?in_a:in_b))return 0.0f;
  f=(f<0.5f)?0.0f:1.0f;
 }
 if(delay)*delay=(o.ta[j]*(1.0f-g)+o.ta[j+1]*g)*(1.0f-f)+(o.tb[j]*(1.0f-g)+o.tb[j+1]*g)*f;
 return a*(1.0f-f)+b*f;
}

// Angle at which a ray with b < b_rim first reaches the outer disk radius.
__device__ float rim_angle(const Scene& S,float b){
 const float x=sqrtf(clampf(1.0f-b/S.b_rim,0.0f,1.0f))*(S.nrim-1);
 const int i=min((int)x,S.nrim-2);
 const float f=x-i;
 return S.rim_lut[i]*(1.0f-f)+S.rim_lut[i+1]*f;
}

// First intersection with the annulus rin <= r <= rout while the ray is
// inside one angular slab [ph0,ph1] of the disk wedge.  Entering the slab
// inside the annulus is a hit on the upper/lower face at that radius;
// entering the annulus radially while inside the slab is a hit on the
// outer or inner rim.  Returns -1 once the ray has ended.
__device__ int annulus_first_hit(const Scene& S,const Orbit& o,float ph0,float ph1,float* rr,float* ph){
 if(ph1<ph0)return 0;
 const float uout=1.0f/S.rout,uin=1.0f/S.rin;
 float ua=path_u(S,o,ph0,0);
 if(ua<=0.0f)return -1;
 *ph=ph0;
 if(ua>=uout&&ua<=uin){*rr=1.0f/ua;return 1;}
 if(ph1<=ph0)return 0;

 const int nseg=min(32,max(4,(int)((ph1-ph0)*8.0f)+1));
 const float d=(ph1-ph0)/(float)nseg;
 for(int seg=1;seg<=nseg;++seg){
  const float ub=path_u(S,o,ph0+d*(float)seg,0);
  if(ub<=0.0f)return -1;
  const float edge=(ua<uout&&ub>=uout)?uout:(ua>uin&&ub<=uin)?uin:0.0f;
  if(edge>0.0f){
   *rr=1.0f/edge;
   *ph=ph0+d*((float)(seg-1)+(edge-ua)/(ub-ua));
   return 1;
  }
  ua=ub;
 }
 return 0;
}

// Linear-sRGB radiance of a blackbody at T, normalised so that a blackbody
// at the disk's peak temperature has unit luminance.
__device__ void blackbody(const Scene& S,float T,float* c){
 float x=(logf(fmaxf(T,1.0f))-S.bb_lnT0)*S.bb_inv_dlnT;
 if(x<0.0f){c[0]=c[1]=c[2]=0.0f;return;}
 x=fminf(x,(float)(S.nbb-1)-1.0e-3f);
 int i=(int)x;
 float f=x-i;
 const float* p=S.bb_lut+4*i;
 float Y=expf(fminf(60.0f,p[3]*(1.0f-f)+p[7]*f-S.bb_lnY_ref));
 c[0]=(p[0]*(1.0f-f)+p[4]*f)*Y;
 c[1]=(p[1]*(1.0f-f)+p[5]*f)*Y;
 c[2]=(p[2]*(1.0f-f)+p[6]*f)*Y;
}

__device__ inline void set_srgb8(float* c,float r,float g,float b){
 c[0]=powf(r/255.0f,2.2f); c[1]=powf(g/255.0f,2.2f); c[2]=powf(b/255.0f,2.2f);
}

__device__ float turbulence_sample(const Scene& S,float lnr,float az,int generation){
 const unsigned int n=(unsigned int)generation;
 const float x=(lnr/S.turb_lnr_period+(float)(n*2654435769u)*2.3283064365e-10f)*S.turb_nr;
 const float y=(az/(2.0f*PI)+(float)(n*3242174889u)*2.3283064365e-10f)*S.turb_naz;
 const float x0=floorf(x),y0=floorf(y),fx=x-x0,fy=y-y0;
 int i0=(int)x0%S.turb_nr,j0=(int)y0%S.turb_naz;
 if(i0<0)i0+=S.turb_nr;
 if(j0<0)j0+=S.turb_naz;
 const int j1=(j0+1==S.turb_naz)?0:j0+1;
 const float* a=S.turb_lut+i0*S.turb_naz;
 const float* b=S.turb_lut+((i0+1==S.turb_nr)?0:i0+1)*S.turb_naz;
 return (a[j0]*(1.0f-fy)+a[j1]*fy)*(1.0f-fx)+(b[j0]*(1.0f-fy)+b[j1]*fy)*fx;
}

// Flux factor of the pattern carried by the gas, at the time the light left
// it.  Mirrors disk_turbulence and turbulent_flux_factor in gr_physics.
__device__ float turbulence_factor(const Scene& S,float rr,float az,float delay){
 const float omega=S.rotation_sign*powf(rr,-1.5f),lnr=logf(rr);
 float total=0.0f,variance=0.0f;
 for(int layer=0;layer<2;++layer){
  const float phase=S.turb_phase-delay/S.turb_life+0.5f*layer;
  const float cycle=floorf(phase),age=phase-cycle;
  float weight=sinf(PI*age);
  weight*=weight;
  total+=weight*turbulence_sample(S,lnr,az-omega*age*S.turb_life,2*(S.turb_cycle+(int)cycle)+layer);
  variance+=weight*weight;
 }
 return expf(S.turb_sigma*(total/sqrtf(variance)-0.5f*S.turb_sigma));
}

// Display-linear colour of a disk surface point.
__device__ void shade_disk(const Scene& S,float rr,int order,int rim,float lambda,float b,float az,float delay,float* c){
 if(S.order_debug){
  if(order==0)set_srgb8(c,45,255,80);
  else if(order==1)set_srgb8(c,255,55,220);
  else if(order==2)set_srgb8(c,45,190,255);
  else if(order==3)set_srgb8(c,255,185,35);
  else set_srgb8(c,235,235,235);
  return;
 }

 // Novikov-Thorne flux, normalised to its peak (table built on the CPU).
 float t=clampf((rr-S.rin)/(S.rout-S.rin),0.0f,1.0f)*(S.nflux-1);
 int i=min((int)t,S.nflux-2);
 float f=t-i;
 float q=S.flux_lut[i]*(1.0f-f)+S.flux_lut[i+1]*f;
 if(q<=0.0f){c[0]=c[1]=c[2]=0.0f;return;}

 // Circular-geodesic emitter, static observer:
 //   g = nu_obs/nu_emit = sqrt(1-3/r) / [sqrt(f_cam) (1 - Omega lambda)],
 //   Omega = +/- r^(-3/2).
 float omega=S.rotation_sign*powf(rr,-1.5f);
 float g_true=sqrtf(fmaxf(1.0e-8f,1.0f-3.0f/rr))/(sqrtf(S.fcam)*fmaxf(1.0e-6f,1.0f-omega*lambda));
 float g=S.rel_on?clampf(g_true,0.05f,4.0f):1.0f;

 if(S.g_debug){
  // g=1 white, blueshift towards blue, redshift towards red.
  if(g>=1.0f){float s=fminf(1.0f,(g-1.0f)/0.6f);set_srgb8(c,255.0f*(1.0f-s),255.0f*(1.0f-0.35f*s),255.0f);}
  else{float s=fminf(1.0f,(1.0f-g)/0.5f);set_srgb8(c,255.0f,255.0f*(1.0f-0.65f*s),255.0f*(1.0f-s));}
  return;
 }

 if(S.turb_sigma>0.0f)q*=turbulence_factor(S,rr,az,delay);

 // Limb darkening needs the emission angle in the gas rest frame:
 // cos = p_n/nu_emit, where p_n is the photon momentum along the surface
 // normal (unit energy at infinity).  Upper/lower faces: p_n = |p_theta|/r
 // with p_theta^2 = b^2 - lambda^2 at the equator.  Outer rim: the radial
 // component, p_n = sqrt(1 - f b^2/r^2)/sqrt(f) with f = 1 - 2/r.
 float limb=1.0f;
 if(S.limb_on){
  float fr=1.0f-2.0f/rr;
  float pn=rim?sqrtf(fmaxf(0.0f,1.0f-fr*b*b/(rr*rr))/fr)
              :sqrtf(fmaxf(0.0f,b*b-lambda*lambda))/rr;
  float cosem=pn*(S.rel_on?g_true*sqrtf(S.fcam):sqrtf(fr));
  limb=(1.0f+LIMB_K*fminf(1.0f,cosem))/(1.0f+LIMB_K*2.0f/3.0f);
 }

 if(S.color_mode==1){
  // The observed spectrum of a blackbody is exactly a blackbody at g*T
  // (I_nu/nu^3 is invariant), so no separate g^4 factor is applied here.
  float rgb[3];
  blackbody(S,S.tmax*powf(q,0.25f)*g,rgb);
  for(int k=0;k<3;++k)c[k]=1.0f-expf(-S.exposure*limb*rgb[k]);
  return;
 }

 // Bolometric intensity transforms as g^4.
 float g2=g*g;
 float mapped=1.0f-expf(-S.exposure*limb*q*g2*g2);
 if(S.color_mode==0){c[0]=c[1]=c[2]=mapped;return;}

 // Hand-painted warm palette with a restrained Doppler tint.
 float heat=powf(q,0.35f);
 float cr=1.0f,cg=0.58f+0.28f*heat,cb=0.14f+0.08f*heat;
 if(S.rel_on){
  float s=fminf(1.0f,fabsf(log2f(g))/0.8f);
  if(g>=1.0f){cr*=1.0f-0.10f*s;cg=fminf(1.0f,cg+0.04f*s);cb=fminf(1.0f,cb+0.18f*s);}
  else{cg*=1.0f-0.10f*s;cb*=1.0f-0.25f*s;}
 }
 c[0]=powf(cr,2.2f)*mapped; c[1]=powf(cg,2.2f)*mapped; c[2]=powf(cb,2.2f)*mapped;
}

// Lensed star field (and optional coordinate grid) for a ray that escapes.
__device__ void shade_sky(const Scene& S,float theta,float tx,float ty,float tz,float* c){
 c[0]=c[1]=c[2]=0.0f;
 if(theta<S.critical)return;  // black-hole shadow

 // The exit angle grows like -ln(theta-critical), i.e. linearly in the row.
 const float pos=fminf(logf(fmaxf(1.0f,(theta-S.critical)*S.inv_floor))*S.exit_scale,(float)(S.tn-1));
 const int i0=min((int)pos,S.tn-2);
 const float f=pos-i0,ph=S.pexit[i0]*(1.0f-f)+S.pexit[i0+1]*f;
 float sp,cp;
 sincosf(ph,&sp,&cp);
 float dx=cp*S.er[0]+sp*tx;
 float dy=cp*S.er[1]+sp*ty;
 float dz=cp*S.er[2]+sp*tz;

 // Sky texture pole = disk axis (+y); longitude from +z towards +x.
 float lat=asinf(clampf(dy,-1.0f,1.0f));
 float lon=atan2f(dx,dz);
 float xf=(lon/(2.0f*PI)+0.5f)*S.sw-0.5f;
 float yf=(0.5f-lat/PI)*S.sh-0.5f;
 float x0f=floorf(xf),y0f=floorf(yf);
 int x0=((int)x0f)%S.sw; if(x0<0)x0+=S.sw;
 int x1=x0+1; if(x1>=S.sw)x1=0;
 int y0=max(0,min(S.sh-1,(int)y0f));
 int y1=max(0,min(S.sh-1,(int)y0f+1));
 float wx=xf-x0f,wy=yf-y0f;
 const unsigned char* p00=S.sky+((long long)y0*S.sw+x0)*3;
 const unsigned char* p10=S.sky+((long long)y0*S.sw+x1)*3;
 const unsigned char* p01=S.sky+((long long)y1*S.sw+x0)*3;
 const unsigned char* p11=S.sky+((long long)y1*S.sw+x1)*3;
 for(int k=0;k<3;++k){
  float top=S.srgb_lut[p00[k]]*(1.0f-wx)+S.srgb_lut[p10[k]]*wx;
  float bot=S.srgb_lut[p01[k]]*(1.0f-wx)+S.srgb_lut[p11[k]]*wx;
  c[k]=top*(1.0f-wy)+bot*wy;
 }

 if(S.grid_on){
  // 15-degree graticule drawn in source-sky angles, so lensing magnifies
  // and distorts the lines exactly like the stars.
  const float spacing=PI/12.0f,halfwidth=0.0022f;
  float dlat=fabsf(lat-roundf(lat/spacing)*spacing);
  float mer=(fabsf(lat)>1.44f)?0.5f*PI:spacing;  // thin out meridians at the poles
  float dlon=fabsf(lon-roundf(lon/mer)*mer)*cosf(lat);
  float d=fminf(dlat,dlon);
  float a=1.0f-clampf((d-0.4f*halfwidth)/(0.6f*halfwidth),0.0f,1.0f);
  c[0]=fmaxf(c[0],0.016f*a); c[1]=fmaxf(c[1],0.020f*a); c[2]=fmaxf(c[2],0.040f*a);
 }
}

// Display-linear colour seen along one camera-plane sample.
__device__ void trace(const Scene& S,float px,float py,float* c){
 // The camera looks straight at the hole, so the image-plane offset (px,py) is
 // the whole transverse part of the backward ray.  Taking theta directly from
 // it keeps full float precision next to the critical ray.
 const float rho=sqrtf(px*px+py*py),theta=atanf(rho);
 const float qx=(rho>0.0f)?px/rho:1.0f,qy=(rho>0.0f)?py/rho:0.0f;
 const float tx=qx*S.rt[0]+qy*S.up[0],ty=qx*S.rt[1]+qy*S.up[1],tz=qx*S.rt[2]+qy*S.up[2];

 // Conserved quantities per unit energy of the FORWARD photon: total impact
 // parameter b and angular momentum about the disk axis.
 const float b=S.rcam/sqrtf(S.fcam)*rho/sqrtf(1.0f+rho*rho);
 const float lambda=-b*(S.er[2]*tx-S.er[0]*tz);

 if(S.disk_on&&b<S.b_rim){  // otherwise the periapsis lies outside the disk
  // Height above the disk plane along the ray: n_y(phi)=A cos(phi)+B sin(phi).
  // The opaque wedge |n_y| <= sin(half-opening) is the union of slabs of
  // half-width halfw around the plane crossings c0 + k*pi.  A ray whose
  // orbital plane lies inside the wedge gets halfw = pi/2: the slabs tile
  // every angle, so the edge-on view needs no special case.
  const float A=S.er[1],B=ty,amp=sqrtf(A*A+B*B),sh=S.disk_sin_half;
  if(amp>1.0e-8f||sh>0.0f){
   const float halfw=(sh>0.0f)?((amp<=sh)?0.5f*PI:asinf(sh/amp)):0.0f;
   float c0=atan2f(-A,B);
   if(c0>0.5f*PI)c0-=PI; else if(c0<=-0.5f*PI)c0+=PI;

   const Orbit orbit=select_orbit(S,theta);
   const float phit=rim_angle(S,b);
   int order=0;
   for(int k=0;k<16;++k){
    const float center=c0+(float)k*PI,end=fminf(center+halfw,S.phimax);
    float start=center-halfw;
    if(start>=S.phimax||order>S.max_order)break;
    if(end>1.0e-6f){
     // A camera inside the wedge starts in a slab (start < 0 <= end).
     start=fmaxf(start,0.0f);
     float rr=S.rout,ph=phit;
     // The camera is outside r_out, so the ray is outside it until phit:
     // crossing r_out inside a slab is a hit on the outer rim.
     const int rim=halfw>0.0f&&phit>=start&&phit<=end;
     const int hit=rim?1:annulus_first_hit(S,orbit,start,end,&rr,&ph);
     if(hit<0)break;
     if(hit){
      float az=0.0f,delay=0.0f;
      if(S.turb_sigma>0.0f){
       const float cp=cosf(ph),sp=sinf(ph);
       az=atan2f(cp*S.er[0]+sp*tx,cp*S.er[2]+sp*tz);
       path_u(S,orbit,ph,&delay);
      }
      shade_disk(S,rr,order,rim,lambda,b,az,delay,c);
      return;
     }
    }
    if(center>1.0e-6f)++order;
   }
  }
 }

 shade_sky(S,theta,tx,ty,tz,c);
}

extern "C" __global__
void render(const Scene S,const int first){
 const int id=first+blockDim.x*blockIdx.x+threadIdx.x;
 if(id>=S.w*S.h)return;

 const int x=id%S.w,y=id/S.w;
 // Disk images of order >= 2 are rings beside the critical ray, each about as
 // wide as its distance from it.  Those thinner than a pixel, which a coarse
 // grid would break into dashes, therefore all lie in a band of a few pixels.
 const float ox=(((float)x+0.5f)/(float)S.w*2.0f-1.0f)*S.tanx;
 const float oy=(1.0f-((float)y+0.5f)/(float)S.h*2.0f)*S.tany;
 const int ring=fabsf(sqrtf(ox*ox+oy*oy)-tanf(S.critical))<RING_BAND*2.0f*S.tany/(float)S.h;
 const int ssaa=ring?max(S.ssaa,RING_SSAA):S.ssaa;

 // Supersample and average in linear light before the single sRGB encode.
 // The grid is sheared so that all samples differ in both x and y: thin
 // features stay even when they run along the pixel rows or columns.
 float acc[3]={0.0f,0.0f,0.0f};
 for(int sy=0;sy<ssaa;++sy){
  for(int sx=0;sx<ssaa;++sx){
   const float fx=((float)x+((float)sx+((float)sy+0.5f)/(float)ssaa)/(float)ssaa)/(float)S.w;
   const float fy=((float)y+((float)sy+((float)sx+0.5f)/(float)ssaa)/(float)ssaa)/(float)S.h;
   float c[3];
   trace(S,(fx*2.0f-1.0f)*S.tanx,(1.0f-fy*2.0f)*S.tany,c);
   acc[0]+=c[0];acc[1]+=c[1];acc[2]+=c[2];
  }
 }
 const float norm=1.0f/(float)(ssaa*ssaa);
 for(int k=0;k<3;++k){
  if(S.linear)S.linear[id*3+k]=acc[k]*norm;
  else S.out[id*3+k]=encode8(acc[k]*norm);
 }
}
"""

# Image-space passes: bloom (reference: apply_bloom in gr_physics) and the
# resampling of a finished frame to the window size.
POST_CUDA = COMMON_CUDA + f"#define DOWN {phys.BLOOM_DOWNSAMPLE}\n" + r"""
// Inverse of the exposure curve c = 1-exp(-L).
__device__ inline float radiance(float c){return -log1pf(-fminf(c,0.999999f));}

extern "C" __global__
void bloom_down(const float* linear,const int w,const int h,float* low,const int lw,const int lh){
 const int id=blockDim.x*blockIdx.x+threadIdx.x; if(id>=lw*lh)return;
 const int x0=(id%lw)*DOWN,y0=(id/lw)*DOWN,x1=min(x0+DOWN,w),y1=min(y0+DOWN,h);
 float acc[3]={0.0f,0.0f,0.0f};
 for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x)for(int k=0;k<3;++k)acc[k]+=radiance(linear[(y*w+x)*3+k]);
 for(int k=0;k<3;++k)low[id*3+k]=acc[k]/(float)((x1-x0)*(y1-y0));
}

// One axis of a Gaussian, renormalised at the borders: out = keep*out + gain*blur.
extern "C" __global__
void bloom_blur(const float* in,float* out,const float* weight,const int radius,
 const int w,const int h,const int vertical,const float keep,const float gain){
 const int id=blockDim.x*blockIdx.x+threadIdx.x; if(id>=w*h)return;
 const int at=vertical?id/w:id%w,size=vertical?h:w,stride=vertical?w:1;
 float acc[3]={0.0f,0.0f,0.0f},norm=0.0f;
 for(int d=max(-radius,-at);d<=min(radius,size-1-at);++d){
  const float g=weight[abs(d)];
  const float* p=in+(id+d*stride)*3;
  acc[0]+=g*p[0];acc[1]+=g*p[1];acc[2]+=g*p[2];norm+=g;
 }
 for(int k=0;k<3;++k)out[id*3+k]=(keep>0.0f?keep*out[id*3+k]:0.0f)+gain*acc[k]/norm;
}

extern "C" __global__
void bloom_compose(const float* linear,const float* halo,const int lw,const int lh,
 const float strength,unsigned char* out,const int w,const int h){
 const int id=blockDim.x*blockIdx.x+threadIdx.x; if(id>=w*h)return;
 const float x=clampf(((float)(id%w)+0.5f)/DOWN-0.5f,0.0f,(float)(lw-1));
 const float y=clampf(((float)(id/w)+0.5f)/DOWN-0.5f,0.0f,(float)(lh-1));
 const int x0=(int)x,y0=(int)y,x1=min(x0+1,lw-1),y1=min(y0+1,lh-1);
 const float fx=x-x0,fy=y-y0;
 for(int k=0;k<3;++k){
  const float top=halo[(y0*lw+x0)*3+k]*(1.0f-fx)+halo[(y0*lw+x1)*3+k]*fx;
  const float bottom=halo[(y1*lw+x0)*3+k]*(1.0f-fx)+halo[(y1*lw+x1)*3+k]*fx;
  const float L=radiance(linear[id*3+k]);
  out[id*3+k]=encode8(1.0f-expf(-(L+strength*(top*(1.0f-fy)+bottom*fy-L))));
 }
}

// Tent filter in linear light, written as BGRA: bilinear when enlarging,
// area-weighted when shrinking, exact at equal size.
extern "C" __global__
void resample(const unsigned char* in,const int w,const int h,const float* srgb_lut,
 unsigned char* out,const int ow,const int oh){
 const int id=blockDim.x*blockIdx.x+threadIdx.x; if(id>=ow*oh)return;
 const float sx=(float)w/ow,sy=(float)h/oh,rx=fmaxf(1.0f,sx),ry=fmaxf(1.0f,sy);
 const float cx=((float)(id%ow)+0.5f)*sx-0.5f,cy=((float)(id/ow)+0.5f)*sy-0.5f;
 float acc[3]={0.0f,0.0f,0.0f},norm=0.0f;
 for(int y=(int)ceilf(cy-ry);y<=(int)floorf(cy+ry);++y){
  const float gy=1.0f-fabsf(y-cy)/ry;
  const unsigned char* row=in+(long long)max(0,min(h-1,y))*w*3;
  for(int x=(int)ceilf(cx-rx);x<=(int)floorf(cx+rx);++x){
   const float g=gy*(1.0f-fabsf(x-cx)/rx);
   const unsigned char* p=row+max(0,min(w-1,x))*3;
   acc[0]+=g*srgb_lut[p[0]];acc[1]+=g*srgb_lut[p[1]];acc[2]+=g*srgb_lut[p[2]];norm+=g;
  }
 }
 for(int k=0;k<3;++k)out[id*4+2-k]=encode8(acc[k]/norm);
 out[id*4+3]=255;
}
"""


def struct_dtype(source: str) -> np.dtype:
    """NumPy record with the memory layout of a C struct that consists of
    pointers, ints, floats and arrays of them."""
    fields = []
    body = re.sub(r"//.*", "", source[source.index("{") + 1:source.rindex("}")])
    for declaration in filter(str.strip, body.split(";")):
        ctype, names = re.fullmatch(r"\s*((?:const )?(?:unsigned )?\w+\*?)\s+(.+)", declaration).groups()
        kind = np.uint64 if ctype.endswith("*") else {"int": np.int32, "float": np.float32}[ctype]
        for name in names.split(","):
            base, _, count = name.strip().rstrip("]").partition("[")
            fields.append((base, kind, (int(count),)) if count else (base, kind))
    return np.dtype(fields, align=True)


@dataclasses.dataclass
class View:
    """Everything that can change between frames."""
    yaw: float = 0.0
    pitch: float = math.radians(22.0)
    fov: float = 60.0
    grid: bool = True
    disk: bool = True
    color_mode: int = 1
    thick: bool = True
    half_opening_deg: float = 0.25
    relativity: bool = True
    rotation_sign: float = 1.0
    limb_darkening: bool = True
    g_map: bool = False
    order_colors: bool = False
    max_order: int = 11
    exposure: float = 1.5
    tmax: float = 4500.0
    ssaa: int = 1
    turbulence: float = 0.0  # rms of ln(flux); 0 = smooth, stationary disk
    time: float = 0.0  # observer time in M, only used by the turbulence
    bloom: float = 0.0  # fraction of the light scattered into glare


class RendererUnavailable(RuntimeError):
    """CuPy, the CUDA driver or a CUDA device is missing."""


def import_cupy():
    try:
        with warnings.catch_warnings():
            # The pip-installed CUDA libraries are found without CUDA_PATH.
            warnings.filterwarnings("ignore", message="CUDA path could not be detected")
            import cupy
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return cupy
        reason = "no CUDA device found"
    except Exception as error:  # missing package, driver or DLL
        reason = f"{type(error).__name__}: {error}"
    raise RendererUnavailable(
        f"rendering needs an NVIDIA GPU and CuPy ({reason}).\n"
        "Install the packages with: py -m pip install -r requirements.txt\n"
        "The physics checks run without a GPU: gr_raytracer.py --validate")


class Renderer:
    def __init__(self, a, log=print):
        cp = self.cp = import_cupy()
        self.a = a
        name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
        self.gpu = name.decode() if isinstance(name, bytes) else str(name)

        tables = cp.RawModule(code=TABLE_CUDA)
        post = cp.RawModule(code=POST_CUDA)
        self._render = cp.RawKernel(RENDER_CUDA, "render")
        self._bloom_down, self._bloom_blur, self._bloom_compose, self._resample = (
            post.get_function(f) for f in ("bloom_down", "bloom_blur", "bloom_compose", "resample"))
        i32, f64 = np.int32, np.float64

        t = time.perf_counter()
        self.sky_grid = phys.RayGrid(a.camera_r, a.transfer_rays)
        self.pexit = cp.zeros(a.transfer_rays, cp.float32)
        u_bg = 0.0 if math.isinf(a.background_r) else 1.0 / a.background_r
        self._launch(tables.get_function("build_transfer"), a.transfer_rays,
                     self.pexit, cp.asarray(self.sky_grid.impacts()), i32(a.transfer_rays), f64(a.camera_r),
                     f64(u_bg), f64(a.step), i32(int(100.0 * math.pi / a.step)))
        cp.cuda.Stream.null.synchronize()
        log(f"Sky transfer: {time.perf_counter() - t:.2f}s")

        t = time.perf_counter()
        self.path_grid = phys.RayGrid(a.camera_r, a.path_rays, captured=a.path_rays // 4)
        self.dphi = a.step * a.store_every
        self.nphi = int(a.path_phi_max / self.dphi) + 1
        self.path = cp.zeros((a.path_rays, self.nphi), cp.float32)
        self.delay = cp.zeros((a.path_rays, self.nphi), cp.float32)
        self._launch(tables.get_function("build_path_table"), a.path_rays,
                     self.path, self.delay, cp.asarray(self.path_grid.impacts()), i32(a.path_rays), i32(self.nphi),
                     i32(a.store_every), f64(a.camera_r), f64(a.disk_rout), f64(a.step), threads=128)
        cp.cuda.Stream.null.synchronize()
        log(f"Path cache: {(self.path.nbytes + self.delay.nbytes) / 1024**2:.1f} MiB, {a.path_rays}x{self.nphi}, "
            f"built in {time.perf_counter() - t:.2f}s")

        self.rim_lut = cp.asarray(phys.build_rim_lut(a.camera_r, a.disk_rout))
        self.flux_lut = cp.asarray(phys.build_flux_lut(a.disk_rin, a.disk_rout))
        self.turb_lut = cp.asarray(phys.build_turbulence_lut(a.seed))
        bb, bb_ln_t0, bb_dln_t = phys.build_blackbody_lut()
        self.bb_lut = cp.asarray(bb)
        self._bb_ref = (None, 0.0)
        self.srgb_lut = cp.asarray(phys.srgb_decode_lut())

        t = time.perf_counter()
        self.sky = cp.asarray(phys.make_sky_texture(a.seed))
        log(f"Sky texture: {self.sky.shape[1]}x{self.sky.shape[0]}, generated in {time.perf_counter() - t:.2f}s")

        self.scene = np.zeros((), struct_dtype(SCENE_CUDA))
        self._set_scene(
            sky=self.sky, srgb_lut=self.srgb_lut, sw=self.sky.shape[1], sh=self.sky.shape[0],
            pexit=self.pexit, tn=a.transfer_rays, exit_scale=self.sky_grid.escaping_scale,
            path=self.path, delay=self.delay, nray=a.path_rays, ncapt=self.path_grid.captured, nphi=self.nphi,
            inv_dphi=1.0 / self.dphi, phimax=(self.nphi - 1) * self.dphi,
            critical=self.path_grid.critical, inv_floor=1.0 / self.path_grid.floor,
            capt_scale=self.path_grid.captured_scale, esc_scale=self.path_grid.escaping_scale,
            rim_lut=self.rim_lut, nrim=self.rim_lut.size, b_rim=phys.rim_impact(a.disk_rout),
            flux_lut=self.flux_lut, nflux=self.flux_lut.size,
            bb_lut=self.bb_lut, nbb=self.bb_lut.shape[0], bb_lnT0=bb_ln_t0, bb_inv_dlnT=1.0 / bb_dln_t,
            turb_lut=self.turb_lut, turb_nr=self.turb_lut.shape[0], turb_naz=self.turb_lut.shape[1],
            turb_life=phys.TURBULENCE_LIFETIME, turb_lnr_period=phys.TURBULENCE_LN_R_PERIOD,
            rcam=a.camera_r, fcam=1.0 - 2.0 / a.camera_r, rin=a.disk_rin, rout=a.disk_rout)
        self._host = {}
        self.set_resolution(a.render_width, a.render_height)

    def _launch(self, kernel, count: int, *args, threads: int = 256) -> None:
        kernel(((count + threads - 1) // threads,), (threads,), args)

    def _set_scene(self, **values) -> None:
        for name, value in values.items():
            self.scene[name] = value.data.ptr if isinstance(value, self.cp.ndarray) else value

    def set_resolution(self, width: int, height: int) -> None:
        self.w, self.h = width, height
        self.out = self.cp.empty((height, width, 3), self.cp.uint8)
        self.bloom_weights = [self.cp.asarray(w) for w in phys.bloom_weights(height)]

    def _bb_log_luminance_ref(self, tmax: float) -> float:
        if self._bb_ref[0] != tmax:
            self._bb_ref = (tmax, phys.blackbody_log_luminance(tmax))
        return self._bb_ref[1]

    def trace(self, v: View) -> None:
        """Trace one frame.  It stays on the GPU until :meth:`read` or
        :meth:`present`."""
        cp = self.cp
        er, _, right, up = phys.camera_basis(v.yaw, v.pitch)
        tan_y = math.tan(math.radians(v.fov) / 2.0)
        # Split the clock in double precision, so long runs do not lose any.
        cycle, phase = divmod(v.time / phys.TURBULENCE_LIFETIME, 1.0)
        linear = cp.empty((self.h, self.w, 3), cp.float32) if v.bloom > 0.0 else None
        self._set_scene(
            er=er, rt=right, up=up, w=self.w, h=self.h, ssaa=v.ssaa, tanx=tan_y * self.w / self.h, tany=tan_y,
            disk_on=v.disk, grid_on=v.grid, rel_on=v.relativity, limb_on=v.limb_darkening,
            order_debug=v.order_colors, g_debug=v.g_map, color_mode=v.color_mode, max_order=v.max_order,
            disk_sin_half=math.sin(math.radians(v.half_opening_deg)) if v.thick else 0.0,
            rotation_sign=v.rotation_sign, tmax=v.tmax, bb_lnY_ref=self._bb_log_luminance_ref(v.tmax),
            exposure=v.exposure, turb_sigma=v.turbulence, turb_cycle=int(cycle), turb_phase=phase,
            out=self.out, linear=0 if linear is None else linear)
        scene = self.scene[()]
        pixels, threads = self.w * self.h, 256
        chunk = max(1, RAYS_PER_LAUNCH // (v.ssaa * v.ssaa * threads)) * threads
        for first in range(0, pixels, chunk):
            self._launch(self._render, min(chunk, pixels - first), scene, np.int32(first), threads=threads)
        if linear is not None:
            self._bloom(linear, v.bloom)

    def _bloom(self, linear, strength: float) -> None:
        cp, i32, f32 = self.cp, np.int32, np.float32
        n = phys.BLOOM_DOWNSAMPLE
        size = i32(-(-self.w // n)), i32(-(-self.h // n))
        count = int(size[0]) * int(size[1])
        low, scratch, halo = (cp.empty((count, 3), cp.float32) for _ in range(3))
        self._launch(self._bloom_down, count, linear, i32(self.w), i32(self.h), low, *size)
        for i, weights in enumerate(self.bloom_weights):
            radius = i32(weights.size - 1)
            self._launch(self._bloom_blur, count, low, scratch, weights, radius, *size, i32(0), f32(0.0), f32(1.0))
            self._launch(self._bloom_blur, count, scratch, halo, weights, radius, *size, i32(1),
                         f32(i > 0), f32(1.0 / len(self.bloom_weights)))
        self._launch(self._bloom_compose, self.w * self.h, linear, halo, *size, f32(strength),
                     self.out, i32(self.w), i32(self.h))

    def _to_host(self, array, use: str) -> np.ndarray:
        """Copy to a reused page-locked buffer, which is several times faster
        than pageable memory.  The next call with the same ``use`` overwrites it."""
        buffer = self._host.get(use)
        if buffer is None or buffer.size < array.size:
            memory = self.cp.cuda.alloc_pinned_memory(array.nbytes)
            buffer = self._host[use] = np.frombuffer(memory, np.uint8, array.size)
        view = buffer[:array.size].reshape(array.shape)
        array.get(out=view)
        return view

    def read(self) -> np.ndarray:
        """The traced frame as (h, w, 3) uint8 sRGB, valid until the next read."""
        return self._to_host(self.out, "read")

    def present(self, size: tuple[int, int]) -> np.ndarray:
        """The traced frame resampled to ``size`` (width, height) as (h, w, 4)
        BGRA, the native layout of 32-bit displays; valid until the next call."""
        i32 = np.int32
        frame = self.cp.empty((size[1], size[0], 4), self.cp.uint8)
        self._launch(self._resample, size[0] * size[1], self.out, i32(self.w), i32(self.h), self.srgb_lut,
                     frame, i32(size[0]), i32(size[1]))
        return self._to_host(frame, "present")

    def render(self, v: View) -> np.ndarray:
        """Render one frame and return it as an independent (h, w, 3) array."""
        self.trace(v)
        return self.read().copy()


def write_png(path: str, rgb: np.ndarray) -> None:
    """Minimal 8-bit RGB PNG writer, so headless output does not need pygame."""
    height, width, _ = rgb.shape
    rows = np.empty((height, 1 + width * 3), np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = rgb.reshape(height, -1)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
                + chunk(b"IEND", b""))


def run_validations() -> None:
    """Analytical and convergence checks that need neither CUDA nor pygame."""
    checks: list[tuple[str, bool, str]] = []

    er, fw, rt, up = phys.camera_basis(0.73, -0.31)
    frame = np.array([fw, rt, up])
    checks.append(("camera basis", np.allclose(frame @ frame.T, np.eye(3), atol=1e-12)
                   and np.allclose(fw, -er), f"max |F F^T - 1| = {np.abs(frame @ frame.T - np.eye(3)).max():.1e}"))

    captured = phys.integrate_null_geodesic(phys.B_CRIT * 0.999, step=0.002)
    escaped = phys.integrate_null_geodesic(phys.B_CRIT * 1.001, step=0.002)
    checks.append(("critical capture split", not captured["escaped"] and bool(escaped["escaped"]),
                   f"0.999 b_c escaped={captured['escaped']}, 1.001 b_c escaped={escaped['escaped']}"))
    checks.append(("RK4 first integral", float(escaped["invariant_error"]) < 1.0e-10,
                   f"max error = {float(escaped['invariant_error']):.2e}"))

    worst_phi = worst_r = 0.0
    for b in (5.3, 6.0, 10.0, 20.0):
        ray = phys.integrate_null_geodesic(b, step=0.003)
        worst_phi = max(worst_phi, abs(float(ray["phi"]) - phys.exit_angle_quadrature(b)))
        worst_r = max(worst_r, abs(float(ray["r_min"]) - phys.periapsis_radius(b)))
    checks.append(("exit angle vs quadrature", worst_phi < 1.0e-7, f"max |dphi| = {worst_phi:.2e} rad"))
    checks.append(("periapsis vs cubic root", worst_r < 1.0e-7, f"max |dr| = {worst_r:.2e} M"))

    b = 1000.0
    series = 4.0 / b + 15.0 * math.pi / (4.0 * b * b)
    checks.append(("weak-field deflection", abs(phys.deflection_angle(b) - series) < 1.0e-7,
                   f"{phys.deflection_angle(b):.9f} vs 4/b + 15pi/4b^2 = {series:.9f}"))

    r_peak, _ = phys.flux_peak()
    flux_ok = phys.disk_flux_profile(phys.ISCO_R) == 0.0 and abs(r_peak - 9.5509) < 1.0e-3
    flux_ok &= abs(phys.novikov_thorne_flux(1.0e6) * 8.0e18 * math.pi / 3.0 - 1.0) < 5.0e-3
    checks.append(("Novikov-Thorne flux", bool(flux_ok), f"peak at r = {r_peak:.4f} M"))

    gp = phys.schwarzschild_g_factor(10.0, 3.0, rotation_sign=1.0)
    gm = phys.schwarzschild_g_factor(10.0, 3.0, rotation_sign=-1.0)
    mirrored = phys.schwarzschild_g_factor(10.0, -3.0, rotation_sign=1.0)
    checks.append(("rotation reversal", gp > gm and abs(gm - mirrored) < 1e-14, f"g+ = {gp:.6f}, g- = {gm:.6f}"))

    x, y = phys.blackbody_chromaticity(6500.0)
    checks.append(("blackbody chromaticity", abs(x - 0.3135) < 2e-3 and abs(y - 0.3237) < 2e-3,
                   f"6500 K -> (x, y) = ({x:.4f}, {y:.4f})"))

    radius, delay = phys.trace_to_angle(8.0, 0.5, step=0.002)
    reference = phys.travel_time_quadrature(8.0, 30.0, radius)
    checks.append(("light travel time", abs(delay - reference) < 1.0e-6, f"{delay:.8f} vs quadrature {reference:.8f} M"))

    failed = []
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            failed.append(name)
    if failed:
        raise SystemExit("Validation failed: " + ", ".join(failed))
    print(f"All {len(checks)} Schwarzschild validation checks passed.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time Schwarzschild null-geodesic ray tracer")
    g = p.add_argument_group("output")
    g.add_argument("--render-width", type=int, default=1920)
    g.add_argument("--render-height", type=int, default=1080)
    g.add_argument("--window-width", type=int, help="default: render size, fitted to the desktop")
    g.add_argument("--window-height", type=int)
    g.add_argument("--ssaa", type=int, choices=(1, 2, 3, 4),
                   help="supersampling factor per axis (default: 1, or 3 for --snapshot)")
    g.add_argument("--fps-limit", type=int, default=144)
    g.add_argument("--mouse-sensitivity", type=float, default=0.004)

    g = p.add_argument_group("scene")
    g.add_argument("--camera-r", type=float, default=30.0, help="static camera radius in M")
    g.add_argument("--background-r", type=float, default=math.inf,
                   help="radius of the star sphere in M (default: inf, stars at infinity)")
    g.add_argument("--disk-rin", type=float, default=phys.ISCO_R, help="inner disk radius, >= 6 M")
    g.add_argument("--disk-rout", type=float, default=20.0)
    g.add_argument("--disk-half-opening-deg", type=float, default=0.25)
    g.add_argument("--tmax", type=float, default=View.tmax,
                   help="peak disk temperature in K for the blackbody mode")
    g.add_argument("--exposure", type=float, default=View.exposure)
    g.add_argument("--turbulence", type=float, nargs="?", const=DEFAULT_TURBULENCE, default=0.0, metavar="SIGMA",
                   help="orbiting brightness pattern on the disk; SIGMA is the rms of ln(flux) "
                        f"(default: off; {DEFAULT_TURBULENCE} if given without a value)")
    g.add_argument("--time", type=float, default=0.0, help="observer time in M of the turbulence pattern")
    g.add_argument("--time-scale", type=float, default=20.0, help="speed of the interactive animation in M per second")
    g.add_argument("--bloom", type=float, nargs="?", const=DEFAULT_BLOOM, default=0.0, metavar="STRENGTH",
                   help="fraction of the light scattered into glare "
                        f"(default: off; {DEFAULT_BLOOM} if given without a value)")
    g.add_argument("--seed", type=int, default=7, help="seed of the star field and the turbulence")

    g = p.add_argument_group("initial view (also used by --snapshot and the benchmark)")
    g.add_argument("--fov", type=float, default=60.0, help="vertical field of view in degrees")
    g.add_argument("--start-azimuth", type=float, default=0.0)
    g.add_argument("--start-elevation", type=float, default=22.0)
    g.add_argument("--color-mode", choices=COLOR_MODES, default="blackbody")
    g.add_argument("--thin-disk", action="store_true", help="razor-thin disk instead of the wedge")
    g.add_argument("--no-disk", action="store_true")
    g.add_argument("--no-grid", action="store_true")
    g.add_argument("--no-relativity", action="store_true", help="disable Doppler and gravitational shifts")
    g.add_argument("--no-limb-darkening", action="store_true")
    g.add_argument("--retrograde", action="store_true", help="reverse the disk rotation")
    g.add_argument("--g-map", action="store_true", help="show the frequency-shift map")
    g.add_argument("--order-colors", action="store_true", help="colour disk images by order")
    g.add_argument("--max-order", type=int, default=11, help="highest disk image order to draw")

    g = p.add_argument_group("geodesic tables")
    g.add_argument("--transfer-rays", type=int, default=65536)
    g.add_argument("--path-rays", type=int, default=8192)
    g.add_argument("--path-phi-max", type=float, default=12.0 * math.pi)
    g.add_argument("--store-every", type=int, default=4)
    g.add_argument("--step", type=float, default=0.003, help="RK4 step in orbital angle (rad)")

    g = p.add_argument_group("headless modes")
    g.add_argument("--validate", action="store_true", help="run CPU analytical/convergence checks and exit")
    g.add_argument("--snapshot", metavar="PNG", help="render one frame to this PNG path and exit")
    g.add_argument("--benchmark-frames", type=int, default=0, help="render N off-screen GPU frames and exit")
    g.add_argument("--benchmark-warmup", type=int, default=3, help="warm-up frames before benchmarking")
    return p


def check_args(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    for name, value in vars(a).items():
        endless = name == "background_r" and value == math.inf
        if isinstance(value, float) and not math.isfinite(value) and not endless:
            p.error(f"--{name.replace('_', '-')} must be a finite number")
    if a.disk_rin < phys.ISCO_R:
        p.error("--disk-rin must be >= 6 M: the circular-orbit disk model ends at the ISCO")
    if a.disk_rout <= a.disk_rin:
        p.error("--disk-rout must exceed --disk-rin")
    if a.camera_r <= a.disk_rout:
        p.error("--camera-r must exceed --disk-rout: the camera has to be outside the disk")
    if a.background_r <= a.camera_r:
        p.error("--background-r must exceed --camera-r")
    if not 0.0 <= a.disk_half_opening_deg <= 5.0:
        p.error("--disk-half-opening-deg must be in [0, 5]")
    if not all(16 <= side <= MAX_RENDER_SIDE for side in (a.render_width, a.render_height)):
        p.error(f"render width and height must be in [16, {MAX_RENDER_SIDE}]")
    if not all(side is None or side >= 64 for side in (a.window_width, a.window_height)):
        p.error("window width and height must be at least 64")
    if not 5.0 <= a.fov <= 120.0:
        p.error("--fov must be in [5, 120] degrees")
    if not -90.0 <= a.start_elevation <= 90.0:
        p.error("--start-elevation must be in [-90, 90] degrees")
    if a.step <= 0.0 or a.step > 0.02 or a.store_every < 1:
        p.error("--step must be in (0, 0.02] and --store-every >= 1")
    if a.transfer_rays < 1024 or a.path_rays < 1024 or a.path_phi_max < math.pi:
        p.error("table sizes are too small (need >= 1024 rays and --path-phi-max >= pi)")
    if max(a.transfer_rays, 2 * a.path_rays * (a.path_phi_max / (a.step * a.store_every) + 1)) * 4 > MAX_TABLE_BYTES:
        p.error(f"geodesic tables would exceed {MAX_TABLE_BYTES // 1024**3} GiB; reduce the ray counts or "
                "--path-phi-max, or raise --step or --store-every")
    if not 500.0 <= a.tmax <= 1.0e5 or a.exposure <= 0.0:
        p.error("--tmax must be in [500, 1e5] K and --exposure positive")
    if not 0.0 <= a.turbulence <= 2.0 or not 0.0 <= a.bloom <= 1.0 or a.time_scale < 0.0:
        p.error("--turbulence must be in [0, 2], --bloom in [0, 1] and --time-scale non-negative")
    if a.benchmark_frames < 0 or a.benchmark_warmup < 0 or a.max_order < 0 or a.fps_limit < 0 or a.seed < 0:
        p.error("frame counts, --max-order, --fps-limit and --seed must be non-negative")
    if a.snapshot is not None:
        # Fail before the tables are built, not after the frame is rendered.
        if not a.snapshot.lower().endswith(".png"):
            p.error("--snapshot writes PNG files: the path must end in .png")
        if not os.path.isdir(os.path.dirname(os.path.abspath(a.snapshot))):
            p.error(f"--snapshot folder does not exist: {os.path.dirname(a.snapshot)}")


def view_from_args(a: argparse.Namespace) -> View:
    return View(
        yaw=math.radians(a.start_azimuth), pitch=math.radians(a.start_elevation), fov=a.fov,
        grid=not a.no_grid, disk=not a.no_disk, color_mode=COLOR_MODES.index(a.color_mode),
        thick=not a.thin_disk, half_opening_deg=a.disk_half_opening_deg,
        relativity=not a.no_relativity, rotation_sign=-1.0 if a.retrograde else 1.0,
        limb_darkening=not a.no_limb_darkening, g_map=a.g_map, order_colors=a.order_colors,
        max_order=a.max_order, exposure=a.exposure, tmax=a.tmax, ssaa=a.ssaa or 1,
        turbulence=a.turbulence, time=a.time, bloom=a.bloom)


def run_headless(a: argparse.Namespace) -> None:
    renderer = Renderer(a)
    view = view_from_args(a)
    if a.snapshot:
        still = dataclasses.replace(view, ssaa=a.ssaa or 3)
        write_png(a.snapshot, renderer.render(still))
        print(f"Snapshot: {a.snapshot} ({renderer.w}x{renderer.h}, SSAA {still.ssaa}x{still.ssaa})")
    if not a.benchmark_frames:
        return
    for _ in range(a.benchmark_warmup):
        renderer.render(view)
    timings = []
    for i in range(a.benchmark_frames):
        view.yaw = math.radians(a.start_azimuth) + 0.12 * i / max(1, a.benchmark_frames - 1)
        t = time.perf_counter()
        renderer.trace(view)
        renderer.read()
        timings.append((time.perf_counter() - t) * 1000.0)
    values = np.asarray(timings)
    print(f"GPU: {renderer.gpu}")
    print(f"Benchmark: {renderer.w}x{renderer.h}, SSAA {view.ssaa}x{view.ssaa}, {a.benchmark_frames} frames, "
          f"median {np.median(values):.2f} ms ({1000.0 / np.median(values):.1f} FPS), "
          f"p95 {np.percentile(values, 95):.2f} ms, min {values.min():.2f} ms")


def wrap_segments(segments, text_width, limit: float) -> list[str]:
    """Join HUD segments with ' | ', breaking lines wider than ``limit``."""
    lines: list[str] = []
    used, separator = 0, text_width(" | ")
    for segment in segments:
        width = text_width(segment)
        if lines and used + separator + width <= limit:
            lines[-1] += f" | {segment}"
            used += separator + width
        else:
            lines.append(segment)
            used = width
    return lines


HELP_SEGMENTS = (
    "LMB/WSQE/arrows orbit", "wheel FOV", "C color", "-/= exposure", ",/. Tmax", "J shifts", "V spin", "L limb",
    "H thickness", "Z/X H/R", "T turbulence", "Space pause", "PgUp/PgDn speed", "B bloom", "D disk", "G grid",
    "K g-map", "O order colors", "P order limit", "A SSAA", "F1-F4 resolution", "F12 screenshot", "Tab HUD",
    "R reset", "Esc quit")


def run_interactive(a: argparse.Namespace) -> None:
    import pygame

    renderer = Renderer(a)
    pygame.init()
    # Default window: the render size, shrunk (keeping its aspect ratio) until
    # it fits the desktop with room for the title bar and taskbar.
    desktop_w, desktop_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desktop_w / a.render_width, max(240, desktop_h - 90) / a.render_height)
    win_w = a.window_width or max(320, int(a.render_width * fit))
    win_h = a.window_height or max(180, int(a.render_height * fit))
    window = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    pygame.display.set_caption(f"Schwarzschild GR ray tracer v{__version__}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)

    home = view_from_args(a)
    view = dataclasses.replace(home)
    order_limits = [limit for limit, _ in ORDER_LIMITS]
    toggles = {pygame.K_g: "grid", pygame.K_d: "disk", pygame.K_h: "thick", pygame.K_j: "relativity",
               pygame.K_l: "limb_darkening", pygame.K_k: "g_map", pygame.K_o: "order_colors"}
    presets = {pygame.K_F1: (640, 360), pygame.K_F2: (960, 540), pygame.K_F3: (1280, 720), pygame.K_F4: (1920, 1080)}
    drag = paused = False
    show_hud = True
    time_scale = a.time_scale
    notice, notice_until = "", 0.0
    last_state = last_shown = surface = None
    render_ms = 0.0

    def set_drag(active: bool) -> None:
        nonlocal drag
        drag = active
        pygame.event.set_grab(active)
        pygame.mouse.set_visible(not active)
        pygame.mouse.get_rel()

    # Most of the HUD is the same in every frame.
    text_width = functools.lru_cache(maxsize=512)(lambda text: font.size(text)[0])

    @functools.lru_cache(maxsize=64)
    def render_text(text: str):
        return font.render(text, True, (0, 0, 0)), font.render(text, True, (235, 235, 235))

    print("GPU:", renderer.gpu)
    renderer.trace(view)  # compile and warm the render kernel

    running = True
    while running:
        dt = min(clock.tick(a.fps_limit) / 1000.0, 0.05)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                # The typed character finds -, = and + on every keyboard layout.
                key, text = e.key, getattr(e, "unicode", "")
                if key == pygame.K_ESCAPE:
                    running = False
                elif key == pygame.K_r:
                    view.yaw, view.pitch, view.fov = home.yaw, home.pitch, home.fov
                    view.exposure, view.tmax = home.exposure, home.tmax
                elif key in toggles:
                    setattr(view, toggles[key], not getattr(view, toggles[key]))
                elif key == pygame.K_c:
                    view.color_mode = (view.color_mode + 1) % len(COLOR_MODES)
                elif key == pygame.K_z:
                    view.half_opening_deg = max(0.05, view.half_opening_deg - 0.05)
                elif key == pygame.K_x:
                    view.half_opening_deg = min(5.0, view.half_opening_deg + 0.05)
                elif key == pygame.K_v:
                    view.rotation_sign = -view.rotation_sign
                elif key == pygame.K_p:
                    at = order_limits.index(view.max_order) if view.max_order in order_limits else -1
                    view.max_order = order_limits[(at + 1) % len(order_limits)]
                elif key == pygame.K_a:
                    view.ssaa = view.ssaa % 3 + 1
                elif key == pygame.K_t:
                    view.turbulence = 0.0 if view.turbulence else a.turbulence or DEFAULT_TURBULENCE
                elif key == pygame.K_SPACE:
                    paused = not paused
                elif key == pygame.K_PAGEUP:
                    time_scale = min(500.0, max(1.0, time_scale * 1.5))
                elif key == pygame.K_PAGEDOWN:
                    time_scale = max(1.0, time_scale / 1.5)
                elif key == pygame.K_b:
                    view.bloom = 0.0 if view.bloom else a.bloom or DEFAULT_BLOOM
                elif key in (pygame.K_MINUS, pygame.K_KP_MINUS) or text == "-":
                    view.exposure = max(0.05, view.exposure / 1.15)
                elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS) or text in ("=", "+"):
                    view.exposure = min(50.0, view.exposure * 1.15)
                elif key == pygame.K_COMMA:
                    view.tmax = max(1500.0, view.tmax - 250.0)
                elif key == pygame.K_PERIOD:
                    view.tmax = min(40000.0, view.tmax + 250.0)
                elif key == pygame.K_TAB:
                    show_hud = not show_hud
                elif key == pygame.K_F12:
                    name = time.strftime("screenshot_%Y%m%d_%H%M%S.png")
                    write_png(name, renderer.read())
                    notice, notice_until = f"saved {name}", time.perf_counter() + 2.5
                elif key in presets:
                    renderer.set_resolution(*presets[key])
                    renderer.trace(view)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                set_drag(True)
            elif e.type == pygame.WINDOWFOCUSLOST or (e.type == pygame.MOUSEBUTTONUP and e.button == 1):
                if drag:
                    set_drag(False)
            elif e.type == pygame.MOUSEWHEEL:
                view.fov = float(np.clip(view.fov - e.y * 2.5, 15.0, 110.0))

        keys = pygame.key.get_pressed()
        speed = math.radians(65.0) * dt
        if keys[pygame.K_q] or keys[pygame.K_LEFT]:
            view.yaw -= speed
        if keys[pygame.K_e] or keys[pygame.K_RIGHT]:
            view.yaw += speed
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            view.pitch += speed
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            view.pitch -= speed
        if drag:
            mx, my = pygame.mouse.get_rel()
            sensitivity = a.mouse_sensitivity * view.fov / 60.0
            view.yaw -= mx * sensitivity
            view.pitch += my * sensitivity
        view.pitch = float(np.clip(view.pitch, math.radians(-85.0), math.radians(85.0)))
        view.yaw = (view.yaw + math.pi) % (2.0 * math.pi) - math.pi
        if view.turbulence and not paused:
            view.time += time_scale * dt

        # Present letterboxed, so resizing the window never stretches the
        # image.  A still scene is neither traced nor resampled again.
        win_w, win_h = window.get_size()
        scale = min(win_w / renderer.w, win_h / renderer.h)
        shown = (max(1, round(renderer.w * scale)), max(1, round(renderer.h * scale)))
        state = (dataclasses.astuple(view), renderer.w, renderer.h)
        if state != last_state or shown != last_shown:
            t = time.perf_counter()
            if state != last_state:
                renderer.trace(view)
            surface = pygame.image.frombuffer(renderer.present(shown), shown, "BGRA")
            surface.set_alpha(None)  # opaque: blitting is a plain copy
            render_ms = (time.perf_counter() - t) * 1000.0
            last_state, last_shown = state, shown
        window.fill((0, 0, 0))
        window.blit(surface, ((win_w - shown[0]) // 2, (win_h - shown[1]) // 2))

        if show_hud:
            on = lambda flag: "ON" if flag else "OFF"
            order_name = dict(ORDER_LIMITS).get(view.max_order, f"UP TO {view.max_order}")
            status = [
                f"Schwarzschild GR v{__version__}", renderer.gpu, f"{clock.get_fps():5.1f} FPS",
                f"render {render_ms:5.2f} ms", f"{renderer.w}x{renderer.h} SSAA {view.ssaa}x",
                f"camera {a.camera_r:.1f}M  az {math.degrees(view.yaw):+.1f}  el {math.degrees(view.pitch):+.1f}"
                f"  FOV {view.fov:.1f}",
                f"disk {on(view.disk)} [{a.disk_rin:.1f}M, {a.disk_rout:.1f}M] "
                + (f"H/R {math.tan(math.radians(view.half_opening_deg)):.4f}" if view.thick else "razor-thin"),
                f"spin {'+' if view.rotation_sign > 0 else '-'}Y",
                f"color {COLOR_MODES[view.color_mode].upper()}", f"Tmax {view.tmax:.0f} K",
                f"exposure {view.exposure:.2f}", f"shifts {on(view.relativity)}",
                f"limb darkening {on(view.limb_darkening)}", f"orders {order_name}", f"bloom {on(view.bloom)}",
                f"turbulence {on(view.turbulence)}"
                + (f"  t {view.time:.0f}M  {'paused' if paused else format(time_scale, '.0f') + 'M/s'}"
                   if view.turbulence else "")]
            status += ["g-map"] * view.g_map + ["order colors"] * view.order_colors
            lines = [line for group in (status, HELP_SEGMENTS)
                     for line in wrap_segments(group, text_width, win_w - 16)]
            if time.perf_counter() < notice_until:
                lines.append(notice)
            y = 8
            for text in lines:
                shadow, front = render_text(text)
                window.blit(shadow, (9, y + 1))
                window.blit(front, (8, y))
                y += 19
        pygame.display.flip()
    pygame.quit()


def main(argv=None) -> None:
    parser = build_parser()
    a = parser.parse_args(argv)
    check_args(parser, a)
    if a.validate:
        run_validations()
        return
    try:
        run_headless(a) if a.snapshot or a.benchmark_frames else run_interactive(a)
    except RendererUnavailable as error:
        raise SystemExit(f"gr_raytracer: {error}") from None


if __name__ == "__main__":
    main()
