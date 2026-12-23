#include "tq_viterbi.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml.h"
#include "ggml-common.h"
enum { NS = 65536, T = 32, G = 128 };
static float CB[4096]; static uint16_t I0[NS], I1[NS]; static int ready;
__attribute__((constructor)) static void init(void){
  for(int i=0;i<4096;i++) CB[i]=ggml_fp16_to_fp32(tq2t_lut_f16[i]);
  for(uint32_t s=0;s<NS;s++){ I0[s]=tq2t_hyb_index(2*s); I1[s]=tq2t_hyb_index(2*s+1); } ready=1; }
typedef struct { float V[NS], M[NS]; uint16_t back[T][NS/64]; int I032[NS], I132[NS]; float E[T][NS]; } work;

// Ein Durchlauf. m<0: offener Pfad, sonst Anfang und Ende auf Ueberlappung m festgelegt (tail-biting).
static float run(work*k,int K,int m,uint16_t*st){
  const int ng=NS>>K, nk=1<<K;            // ng Ueberlappungswerte, nk neue Codes
  float g[NS/64];
  for(int i=0;i<ng;i++) g[i]=(m<0||i==m)?0.f:1e30f;
  for(int t=0;t<T;t++){
    if(t){ // bester Vorgaenger: s = h<<(16-K) | r
      for(int r=0;r<ng;r++) g[r]=FLT_MAX;
      uint16_t*bk=k->back[t]; int b32[NS/64]; memset(b32,0,sizeof(int)*ng);
      for(int h=0;h<nk;h++){ const float*v=k->V+(size_t)h*ng;
        for(int r=0;r<ng;r++){ int c=v[r]<g[r]; g[r]=c?v[r]:g[r]; b32[r]=c?h:b32[r]; } }
      for(int r=0;r<ng;r++) bk[r]=b32[r];
    }
    const float*e=k->E[t];
    for(int r=0;r<ng;r++){ float a=g[r]; float*v=k->V+(size_t)r*nk; const float*er=e+(size_t)r*nk; for(int c=0;c<nk;c++) v[c]=a+er[c]; }
  }
  float best=FLT_MAX; int bs=0;
  for(int s=0;s<NS;s++) if((m<0||(s&(ng-1))==m)&&k->V[s]<best){best=k->V[s];bs=s;}
  for(int t=T-1;t>=0;t--){ st[t]=bs; if(t){int r=bs>>K; bs=(k->back[t][r]<<(16-K))|r;} }
  return best;
}
static void errs(work*k,const float*y,const float*w){
  for(int t=0;t<T;t++){ float A[2048],B[2048]; const float*p=y+4*t,*q=w+4*t;
    for(int i=0;i<2048;i++){ float a=p[0]-CB[2*i],b=p[1]-CB[2*i+1],c=p[2]-CB[2*i],d=p[3]-CB[2*i+1]; A[i]=q[0]*a*a+q[1]*b*b; B[i]=q[2]*c*c+q[3]*d*d; }
    float*e=k->E[t]; for(int s=0;s<NS;s++) e[s]=A[k->I032[s]]+B[k->I132[s]]; } }
size_t tq_viterbi_encode(const float*x,const float*w,size_t n,int K,int iters,void*out){
  work*k=aligned_alloc(64,(sizeof(work)+63)/64*64); uint8_t*o=out; const size_t bs=2+4*K;
  for(int s=0;s<NS;s++){k->I032[s]=I0[s];k->I132[s]=I1[s];}
  float ones[G]; for(int i=0;i<G;i++)ones[i]=1;
  for(size_t i=0;i<n;i+=G,x+=G,o+=bs){
    const float*ww=w?w+i%n:ones; memset(o,0,bs);
    double ss=0; for(int j=0;j<G;j++) ss+=x[j]*x[j]; if(ss==0) continue;
    float d=sqrt(ss/G); double be=DBL_MAX;
    for(int it=0;it<iters;it++){
      float y[G]; for(int j=0;j<G;j++) y[j]=x[j]/d;
      errs(k,y,ww); uint16_t s0[T],s1[T],*st=s1; int ng=NS>>K;
      run(k,K,-1,s0);
      // Kandidaten fuer den Ringschluss: Ende und Anfang des offenen Pfads
      float e1=run(k,K,s0[T-1]&(ng-1),s1); uint16_t s2[T]; float e2=run(k,K,s0[0]>>K,s2); if(e2<e1) st=s2;
      double xc=0,cc=0; float c[G];
      for(int t=0;t<T;t++){ int a=I0[st[t]],b=I1[st[t]]; c[4*t]=CB[2*a];c[4*t+1]=CB[2*a+1];c[4*t+2]=CB[2*b];c[4*t+3]=CB[2*b+1]; }
      for(int j=0;j<G;j++){xc+=ww[j]*x[j]*c[j];cc+=ww[j]*c[j]*c[j];}
      uint16_t h=ggml_fp32_to_fp16(xc/cc); float dq=ggml_fp16_to_fp32(h); double e=0; for(int j=0;j<G;j++){double r=x[j]-dq*c[j];e+=ww[j]*r*r;}
      if(e<be){ be=e; memset(o,0,bs); memcpy(o,&h,2); uint8_t*q=o+2;
        for(int t=0;t<T;t++){ unsigned v=st[t]&((1<<K)-1); if(K==8) q[t]=v; else for(int b=0;b<K;b++){int p=(31-t)*K+b; q[p>>3]|=((v>>b)&1)<<(p&7);} } }
      d=dq; if(!(d>0)) break;
    } }
  free(k); return n/G*bs; }
