/* isoclass.c - enumerate the F_p-isomorphism classes of smooth plane quartics.
 *
 * Strategy (per A.V. Sutherland):
 *   1. Enumerate the NF (9-param) and C2 (8-param) families, which together cover
 *      every smooth plane quartic up to isomorphism (NF = trivial-automorphism
 *      stratum, C2 = its complement closure).
 *   2. For each smooth model compute an iso-INVARIANT signature
 *        key = ( N1=#X(Fp), N2=#X(Fp^2), N3=#X(Fp^3), tagsig ),
 *      where tagsig hashes the multiset of tangent-line intersection tags over the
 *      F_p-points.  Bucket by key in per-thread hash tables, then merge.
 *   3. For one representative per class compute |Aut_PGL(C)| (Fp frame count, with
 *      an Fp^3/Frobenius fallback for curves with <4 general-position Fp-points).
 *      Orbit size in forms = |GL_3(Fp)| / |Aut_PGL|.
 *
 * Certificate of CORRECTNESS + COMPLETENESS: sum_{classes} 1/|Aut_PGL| = p^6 + 1
 * (equivalently sum of orbit sizes = |GL_3(Fp)|*(p^6+1) = #smooth forms).  Equality
 * proves (a) the key separated all classes and (b) NF u C2 missed nothing.
 *
 * Build: gcc -O3 -march=native -fopenmp -DPCOUNT_NO_MAIN -I. isoclass.c \
 *        q16.o mpzpolyutil.o cstd.o polyparse.o -lgmp -lm -o isoclass
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#ifndef PCOUNT_NO_MAIN
#define PCOUNT_NO_MAIN
#endif
#ifndef NO_INSTR
#define QISO_INSTR 1     /* rdtsc cost instrumentation (qiso.h counters + tables below) */
#endif
#include "pcount.c"      /* pcd_t, pcd_init, pcount_N3_simd; pulls qfields/quartic/b32 */
#include "qfrob.h"       /* q_rational_points, q_point_tag, q_count_aut (+ fallback) */
#include "do.h"          /* Dixmier I3 (coefficient invariant) */
#include "n1dot.h"       /* dot-product #X(Fp): the -T mode's pre-filter */
#include "isoclass.h"    /* the exported isoclass_run entry point */
#include "spqhw.h"       /* 32-lane Hasse-Witt batch: the -T HW pre-filter */
#include "spqfilt.h"     /* (c1,c2,c3)-mod-p admissible-set test for it */

static inline double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9; }

/* ---------------- per-class record + concurrent-free per-thread hash ---------------- */
typedef struct { uint32_t N1,N2; uint32_t N3; uint32_t nflex; uint32_t doinv; uint64_t tagsig; } zkey_t;
#define ISO_SAT_K (1<<30)                          /* saturation DISABLED: certify every match by
   iso-test (a size-1 bin can still hold non-Fp-iso curves with isogenous Jacobians in the same
   Fpbar-class). The refined tags keep each iso-test cheap, so per-model testing is affordable. */
typedef struct {
    zkey_t key; uint8_t rep[15]; uint64_t count;   /* count = #family models in this class */
    long aut; int next;                            /* next: chain of same-key distinct classes */
    int sat;                                       /* head-of-chain: consec. matches while singleton */
} cls_t;
typedef struct { cls_t*v; uint64_t*slot; size_t cap,mask,n; } htab_t;

static inline uint64_t key_hash(const zkey_t*k){
    uint64_t h=1469598103934665603ull;
    h=(h^k->N1)*1099511628211ull; h=(h^k->N2)*1099511628211ull;
    h=(h^k->N3)*1099511628211ull; h=(h^k->nflex)*1099511628211ull; h=(h^k->doinv)*1099511628211ull; h=(h^k->tagsig)*1099511628211ull; return h;
}
static inline int key_eq(const zkey_t*a,const zkey_t*b){
    return a->N1==b->N1&&a->N2==b->N2&&a->N3==b->N3&&a->nflex==b->nflex&&a->doinv==b->doinv&&a->tagsig==b->tagsig;
}
static void ht_init(htab_t*h,size_t cap){
    size_t c=16; while(c<cap)c<<=1; cap=c;       /* cap MUST be a power of two: probing is
       (s+1)&mask.  A non-pow2 cap (p=11 run, 2026-06-10: cap=2^19+16) makes the mask reach
       only 32 slots and the probe cycle in a 16-slot group -> infinite loop on insert. */
    h->cap=cap;h->mask=cap-1;h->n=0;
    h->v=malloc(sizeof(cls_t)*cap); h->slot=malloc(sizeof(uint64_t)*cap);
    for(size_t i=0;i<cap;i++)h->slot[i]=0; }     /* slot[i]=0 empty, else 1+index */
static void ht_grow(htab_t*h){ size_t nc=h->cap*2; uint64_t*ns=malloc(sizeof(uint64_t)*nc);
    for(size_t i=0;i<nc;i++)ns[i]=0; size_t nm=nc-1;
    char*pointed=calloc(h->n,1); for(size_t i=0;i<h->n;i++) if(h->v[i].next>=0) pointed[h->v[i].next]=1;
    for(size_t i=0;i<h->n;i++){ if(pointed[i])continue;               /* only chain HEADS get a slot */
        size_t s=key_hash(&h->v[i].key)&nm; while(ns[s])s=(s+1)&nm; ns[s]=i+1; }
    free(pointed); free(h->slot); h->slot=ns; h->cap=nc; h->mask=nm; h->v=realloc(h->v,sizeof(cls_t)*nc); }
static cls_t* ht_find(htab_t*h,const zkey_t*k){
    size_t s=key_hash(k)&h->mask;
    while(h->slot[s]){ cls_t*c=&h->v[h->slot[s]-1]; if(key_eq(&c->key,k))return c; s=(s+1)&h->mask; }
    return NULL;
}
/* find-or-insert by EXACT key (one record per key); used for the coverage probe set. */
static cls_t* ht_upsert(htab_t*h,const zkey_t*k,const uint8_t rep[15],int*isnew){
    if(h->n*4>=h->cap*3) ht_grow(h);
    size_t s=key_hash(k)&h->mask;
    while(h->slot[s]){ cls_t*c=&h->v[h->slot[s]-1]; if(key_eq(&c->key,k)){*isnew=0;return c;} s=(s+1)&h->mask; }
    cls_t*c=&h->v[h->n]; c->key=*k; memcpy(c->rep,rep,15); c->count=0; c->aut=0; c->next=-1; h->slot[s]=++h->n; *isnew=1; return c;
}
/* find-or-insert by ISO CLASS: same key may hold several classes, chained via .next.
 * Walk the chain, iso-test rep against each; on match return it, else append new class. */
static cls_t* ht_upsert_iso(htab_t*h,const zkey_t*k,const uint8_t rep[15],const field_t*F){
    if(h->n*4>=h->cap*3) ht_grow(h);
    size_t s=key_hash(k)&h->mask;
    uint32_t rf[15]; for(int i=0;i<15;i++)rf[i]=rep[i];
    while(h->slot[s]){ cls_t*c=&h->v[h->slot[s]-1];
        if(key_eq(&c->key,k)){
            /* singleton-bin saturation: after SAT_K consecutive matches with no 2nd class,
             * trust the key for this bin (skip the iso-test). Mass certificate catches misses. */
            if(c->next<0 && c->sat>=ISO_SAT_K) return c;
            for(cls_t*e=c;;e=&h->v[e->next]){
                uint32_t ef[15]; for(int i=0;i<15;i++)ef[i]=e->rep[i];
                if(q_isiso(rf,ef,F)){ if(c->next<0)c->sat++; return e; }
                if(e->next<0){ cls_t*nw=&h->v[h->n]; nw->key=*k; memcpy(nw->rep,rep,15); nw->count=0; nw->aut=0; nw->next=-1; nw->sat=0;
                    e->next=(int)h->n; h->n++; c->sat=0; return nw; }
            }
        }
        s=(s+1)&h->mask; }
    cls_t*c=&h->v[h->n]; c->key=*k; memcpy(c->rep,rep,15); c->count=0; c->aut=0; c->next=-1; c->sat=0; h->slot[s]=++h->n; return c;
}

/* append a KNOWN-DISTINCT class under its key (chained by exact key, no iso-test) */
static cls_t* ht_append(htab_t*h,const zkey_t*k,const uint8_t rep[15],uint64_t count,long aut){
    if(h->n*4>=h->cap*3) ht_grow(h);
    size_t s=key_hash(k)&h->mask;
    while(h->slot[s]){ cls_t*c=&h->v[h->slot[s]-1];
        if(key_eq(&c->key,k)){ cls_t*e=c; while(e->next>=0)e=&h->v[e->next];
            cls_t*nw=&h->v[h->n]; nw->key=*k; memcpy(nw->rep,rep,15); nw->count=count; nw->aut=aut; nw->next=-1;
            e->next=(int)h->n; h->n++; return nw; }
        s=(s+1)&h->mask; }
    cls_t*c=&h->v[h->n]; c->key=*k; memcpy(c->rep,rep,15); c->count=count; c->aut=aut; c->next=-1; h->slot[s]=++h->n; return c;
}

/* reservoir: keep up to R distinct forms per key (no iso-test) for deferred clustering.
 * Used to route the (rare) no-frame curves so they never trigger the per-model Fp^3
 * fallback; the bounded samples are iso-clustered once, after enumeration. */
static void rt_add(htab_t*h,const zkey_t*k,const uint8_t rep[15],int R){
    if(h->n*4>=h->cap*3) ht_grow(h);
    size_t s=key_hash(k)&h->mask;
    while(h->slot[s]){ cls_t*c=&h->v[h->slot[s]-1];
        if(key_eq(&c->key,k)){ int len=1; cls_t*e=c;
            for(;;){ if(memcmp(e->rep,rep,15)==0) return; if(e->next<0)break; e=&h->v[e->next]; len++; }
            if(len<R){ cls_t*nw=&h->v[h->n]; nw->key=*k; memcpy(nw->rep,rep,15); nw->count=0; nw->aut=0; nw->next=-1; e->next=(int)h->n; h->n++; }
            return; }
        s=(s+1)&h->mask; }
    cls_t*c=&h->v[h->n]; c->key=*k; memcpy(c->rep,rep,15); c->count=0; c->aut=0; c->next=-1; h->slot[s]=++h->n;
}

/* flat source record for the parallel merge */
typedef struct { zkey_t key; uint8_t rep[15]; uint64_t count; uint64_t h; } src_t;
static int src_cmp(const void*A,const void*B){ const src_t*a=A,*b=B;
    if(a->h!=b->h) return a->h<b->h?-1:1;
    if(a->key.N1!=b->key.N1)return a->key.N1<b->key.N1?-1:1;
    if(a->key.N2!=b->key.N2)return a->key.N2<b->key.N2?-1:1;
    if(a->key.N3!=b->key.N3)return a->key.N3<b->key.N3?-1:1;
    if(a->key.nflex!=b->key.nflex)return a->key.nflex<b->key.nflex?-1:1;
    if(a->key.doinv!=b->key.doinv)return a->key.doinv<b->key.doinv?-1:1;
    if(a->key.tagsig!=b->key.tagsig)return a->key.tagsig<b->key.tagsig?-1:1;
    return 0;
}
typedef struct { zkey_t key; uint8_t rep[15]; uint64_t count; } clsrec_t;
typedef struct { clsrec_t*v; size_t n,cap; } cvec_t;
static void cv_push(cvec_t*c,const zkey_t*k,const uint8_t rep[15],uint64_t count){
    if(c->n>=c->cap){ c->cap=c->cap?c->cap*2:1024; c->v=realloc(c->v,sizeof(clsrec_t)*c->cap); }
    c->v[c->n].key=*k; memcpy(c->v[c->n].rep,rep,15); c->v[c->n].count=count; c->n++;
}

/* ---------------- lightweight rdtsc instrumentation (per-thread, <0.1% overhead) -------------
 * Answers "where does the time go": per-component cycle totals inside classify(), a log2
 * histogram of per-iso-op cycles (tests the "rare hard cases dominate" hypothesis), the
 * prep-vs-frame-search split inside q_is_isomorphic (quantifies the tag-caching win), the
 * Fp^3-fallback share, and the hardest individual cases (rep printed for post-mortem). */
enum { I_DISC,I_PTS,I_TAGS,I_DO,I_N2,I_N3,I_HW,I_ISO,I_RT,I_CLU,I_AUT,I_NC };
static const char*INAME[I_NC]={"disc-check","fp-points","tags+lines","dixmier-ohno","N2-count",
                               "N3-count","hw-batch","iso-upsert","resv-add","cluster-iso","aut-count"};
#define HARDK 4
typedef struct {
    uint64_t cyc[I_NC],calls[I_NC];
    uint64_t hist[48],hist_cyc[48];            /* log2 buckets of per-iso-op cycles */
    uint64_t prep,search,frames,isocalls,rej,fbcalls,fbcyc;   /* flushed from qiso.h */
    uint64_t models,smoothc;
    uint64_t hard_cyc[HARDK]; uint8_t hard_rep[HARDK][15]; uint32_t hard_n1[HARDK];
    char pad[64];                              /* keep threads off each other's lines */
} instr_t;
static instr_t *IT; static int IT_N;
static __thread instr_t *TI;
static inline void it_hist(instr_t*ti,int comp,uint64_t dt,const uint8_t rep[15],uint32_t n1){
    ti->cyc[comp]+=dt; ti->calls[comp]++;
    int b=63-__builtin_clzll(dt|1); if(b>47)b=47; ti->hist[b]++; ti->hist_cyc[b]+=dt;
    int w=0; for(int i=1;i<HARDK;i++) if(ti->hard_cyc[i]<ti->hard_cyc[w])w=i;
    if(dt>ti->hard_cyc[w]){ ti->hard_cyc[w]=dt; if(rep)memcpy(ti->hard_rep[w],rep,15); ti->hard_n1[w]=n1; }
}
static inline void it_flush_qi(void){ if(!TI)return;
    TI->prep+=qi_prep_cyc; TI->search+=qi_search_cyc; TI->frames+=qi_frames; TI->isocalls+=qi_calls;
    TI->rej+=qi_rej_n1; TI->fbcalls+=qi_fb_calls; TI->fbcyc+=qi_fb_cyc;
    qi_prep_cyc=qi_search_cyc=qi_frames=qi_calls=qi_rej_n1=qi_fb_calls=qi_fb_cyc=0;
}
static void instr_report(const char*phase,double wall){
    if(!IT)return;
    instr_t S; memset(&S,0,sizeof S);
    for(int t=0;t<IT_N;t++){ instr_t*a=&IT[t];
        for(int k=0;k<I_NC;k++){S.cyc[k]+=a->cyc[k];S.calls[k]+=a->calls[k];}
        for(int b=0;b<48;b++){S.hist[b]+=a->hist[b];S.hist_cyc[b]+=a->hist_cyc[b];}
        S.prep+=a->prep;S.search+=a->search;S.frames+=a->frames;S.isocalls+=a->isocalls;S.rej+=a->rej;
        S.fbcalls+=a->fbcalls;S.fbcyc+=a->fbcyc;S.models+=a->models;S.smoothc+=a->smoothc; }
    uint64_t tot=0; for(int k=0;k<I_NC;k++)tot+=S.cyc[k]; if(!tot)tot=1;
    fprintf(stderr,"[instr] ===== %s: wall=%.1fs models=%llu smooth=%llu (%.2f%%) =====\n",
        phase,wall,(unsigned long long)S.models,(unsigned long long)S.smoothc,
        S.models?100.0*S.smoothc/S.models:0.0);
    fprintf(stderr,"[instr] %-13s %14s %12s %8s %10s\n","component","calls","Gcycles","%cyc","cyc/call");
    for(int k=0;k<I_NC;k++){ if(!S.calls[k])continue;
        fprintf(stderr,"[instr] %-13s %14llu %12.1f %7.2f%% %10llu\n",INAME[k],(unsigned long long)S.calls[k],
            S.cyc[k]/1e9,100.0*S.cyc[k]/tot,(unsigned long long)(S.cyc[k]/S.calls[k])); }
    if(S.isocalls)
        fprintf(stderr,"[instr] q_isiso: calls=%llu n1-rej=%llu frames-verified=%llu prep=%.1fG search=%.1fG (prep=%.1f%% of iso)  fp3-fallback: calls=%llu cyc=%.1fG\n",
            (unsigned long long)S.isocalls,(unsigned long long)S.rej,(unsigned long long)S.frames,
            S.prep/1e9,S.search/1e9,100.0*S.prep/(double)(S.prep+S.search+1),
            (unsigned long long)S.fbcalls,S.fbcyc/1e9);
    uint64_t hc=0,hcyc=0; for(int b=0;b<48;b++){hc+=S.hist[b];hcyc+=S.hist_cyc[b];}
    if(hc){ fprintf(stderr,"[instr] iso-op cycles, log2 buckets (count / %%ops / %%cyc / cum%%cyc):\n");
        uint64_t cum=0;
        for(int b=0;b<48;b++){ if(!S.hist[b])continue; cum+=S.hist_cyc[b];
            fprintf(stderr,"[instr]   2^%-2d %13llu %7.3f%% %7.3f%% %7.3f%%\n",b,(unsigned long long)S.hist[b],
                100.0*S.hist[b]/hc,100.0*S.hist_cyc[b]/hcyc,100.0*cum/hcyc); } }
    for(int r=0;r<10;r++){ int bt=-1,bw=0; uint64_t best=0;
        for(int t=0;t<IT_N;t++)for(int w=0;w<HARDK;w++) if(IT[t].hard_cyc[w]>best){best=IT[t].hard_cyc[w];bt=t;bw=w;}
        if(bt<0||!best)break; instr_t*a=&IT[bt];
        fprintf(stderr,"[instr] hard#%d cyc=%llu N1=%u rep=",r+1,(unsigned long long)best,a->hard_n1[bw]);
        for(int j=0;j<15;j++)fprintf(stderr,"%u%s",a->hard_rep[bw][j],j<14?",":"\n");
        a->hard_cyc[bw]=0; }
    for(int t=0;t<IT_N;t++) memset(&IT[t],0,sizeof(instr_t));   /* phases report separately */
}

/* ---------------- exact certificate arithmetic ----------------
 * sum of orbit sizes |GL3|*(p^6+1) ~ p^15 overflows uint64 at p=23 (2.5e20; p=19
 * squeaks by at 1.43e19 < 2^64) -> accumulate and compare in unsigned __int128.
 * The mass certificate sum 1/|Aut| = p^6+1 is checked as an EXACT integer identity:
 * with L = lcm of the occurring |Aut| values (<= 2016 for plane quartics),
 *   sum_a cnt[a]*(L/a) == L*(p^6+1).  No floating tolerance. */
typedef unsigned __int128 u128;
static char* u128_str(u128 v,char buf[48]){ char*e=buf+47; *e=0; if(!v)*--e='0';
    while(v){ *--e=(char)('0'+(int)(v%10)); v/=10; } return e; }
static uint64_t gcd64(uint64_t a,uint64_t b){ while(b){ uint64_t t=a%b; a=b; b=t; } return a; }
/* exact mass check over an |Aut| histogram cnt[1..MAXA-1]; 1 = identity holds */
static int mass_exact_check(const uint64_t*cnt,int MAXA,uint64_t target){
    uint64_t L=1; for(int a=1;a<MAXA;a++) if(cnt[a]) L=L/gcd64(L,(uint64_t)a)*(uint64_t)a;
    u128 num=0; for(int a=1;a<MAXA;a++) if(cnt[a]) num += (u128)cnt[a]*(L/(uint64_t)a);
    return num == (u128)L*target;
}

/* ---------------- iso-invariant geometric signatures ---------------- */
/* Hessian determinant det(d^2 f) at P; P on C is a flex iff this vanishes. */
static uint32_t q_hessian_det(const uint32_t f[15],uint32_t X,uint32_t Y,uint32_t Z,const field_t*F){
    uint32_t p=F->p; uint32_t xp[5],yp[5],zp[5]; xp[0]=yp[0]=zp[0]=1%p;
    for(int i=1;i<5;i++){xp[i]=fp_mul(xp[i-1],X,F);yp[i]=fp_mul(yp[i-1],Y,F);zp[i]=fp_mul(zp[i-1],Z,F);}
    uint32_t fxx=0,fyy=0,fzz=0,fxy=0,fxz=0,fyz=0;
    for(int m=0;m<15;m++){ if(!f[m])continue; int a=QMON[m][0],b=QMON[m][1],c=QMON[m][2]; uint32_t cm=f[m];
        if(a>=2){ uint32_t t=fp_mul(cm,(uint32_t)((a*(a-1))%p),F); t=fp_mul(t,fp_mul(fp_mul(xp[a-2],yp[b],F),zp[c],F),F); fxx=fp_add(fxx,t,p); }
        if(b>=2){ uint32_t t=fp_mul(cm,(uint32_t)((b*(b-1))%p),F); t=fp_mul(t,fp_mul(fp_mul(xp[a],yp[b-2],F),zp[c],F),F); fyy=fp_add(fyy,t,p); }
        if(c>=2){ uint32_t t=fp_mul(cm,(uint32_t)((c*(c-1))%p),F); t=fp_mul(t,fp_mul(fp_mul(xp[a],yp[b],F),zp[c-2],F),F); fzz=fp_add(fzz,t,p); }
        if(a>=1&&b>=1){ uint32_t t=fp_mul(cm,(uint32_t)((a*b)%p),F); t=fp_mul(t,fp_mul(fp_mul(xp[a-1],yp[b-1],F),zp[c],F),F); fxy=fp_add(fxy,t,p); }
        if(a>=1&&c>=1){ uint32_t t=fp_mul(cm,(uint32_t)((a*c)%p),F); t=fp_mul(t,fp_mul(fp_mul(xp[a-1],yp[b],F),zp[c-1],F),F); fxz=fp_add(fxz,t,p); }
        if(b>=1&&c>=1){ uint32_t t=fp_mul(cm,(uint32_t)((b*c)%p),F); t=fp_mul(t,fp_mul(fp_mul(xp[a],yp[b-1],F),zp[c-1],F),F); fyz=fp_add(fyz,t,p); }
    }
    uint32_t d=fp_sub(fp_mul(fxx,fp_sub(fp_mul(fyy,fzz,F),fp_mul(fyz,fyz,F),p),F),
                      fp_mul(fxy,fp_sub(fp_mul(fxy,fzz,F),fp_mul(fyz,fxz,F),p),F),p);
    d=fp_add(d,fp_mul(fxz,fp_sub(fp_mul(fxy,fyz,F),fp_mul(fyy,fxz,F),p),F),p);
    return d;
}
/* type of line PQ meeting C: residual quadratic H(t)=f(P+tQ)/t has the 2 non-{P,Q}
 * intersection points; classify by (double / 2-rational / conjugate) and whether P is
 * a residual root.  An iso maps lines to lines preserving this, so the multiset over
 * rational-point pairs is an iso-invariant. */
static int q_line_type(const uint32_t f[15],const uint32_t P[3],const uint32_t Q[3],const field_t*F){
    uint32_t p=F->p; uint32_t inv2=fp_inv(2%p,F),inv6=fp_inv(6%p,F);
    uint32_t G1,G2,G3,Pt[3];
    for(int j=0;j<3;j++)Pt[j]=fp_add(P[j],Q[j],p);            G1=qeval_fp(f,Pt[0],Pt[1],Pt[2],F);
    for(int j=0;j<3;j++)Pt[j]=fp_add(P[j],fp_mul(2%p,Q[j],F),p); G2=qeval_fp(f,Pt[0],Pt[1],Pt[2],F);
    for(int j=0;j<3;j++)Pt[j]=fp_add(P[j],fp_mul(3%p,Q[j],F),p); G3=qeval_fp(f,Pt[0],Pt[1],Pt[2],F);
    uint32_t g3=fp_mul(fp_add(fp_sub(G3,fp_mul(3%p,G2,F),p),fp_mul(3%p,G1,F),p),inv6,F);
    uint32_t g2=fp_sub(fp_mul(fp_sub(G2,fp_mul(2%p,G1,F),p),inv2,F),fp_mul(3%p,g3,F),p);
    uint32_t g1=fp_sub(fp_sub(G1,g2,p),g3,p);
    if(g3!=0){ uint32_t disc=fp_sub(fp_mul(g2,g2,F),fp_mul(fp_mul(4%p,g3,F),g1,F),p);
        int r=(disc==0)?2:(fp_is_sq(disc,F)?3:0); return 10+r+(g1==0?4:0); }
    if(g2!=0) return 20+(g1==0?4:0);
    return 30+(g1==0?1:0);
}

/* ---------------- per-model classification ---------------- */
typedef struct { field_t F; pcd_t pd; prime_data_u16_t qd; uint64_t pinv; uint32_t p; } ctx_t;

/* returns 1 if smooth (key filled), 0 if singular; *noframe set iff <4 gen-pos Fp-points */
/* ---- target filter (-T a1,a2[,twist]): restrict the census to classes whose
 * (N1,N2,N3) matches a triple of L_X = L_A * L_E for the genus-2 target
 * (p,a1,a2): a1_X = a1+b, a2_X = a2+a1*b+p, a3_X = 2p*a1+b*a2, |b| <= 2 sqrt p
 * (mk_target.awk convention); twist also admits (-a1_X, a2_X, -a3_X).
 * The tests run inside classify() as staged early-outs (N1, then N2, then N3),
 * so the expensive tag/DO/iso machinery only ever sees compatible models --
 * this is what makes BERG-family sweeps at p = 19..31 cheap. */
static int tgt_on=0;
static uint8_t tgt_n1ok[65536];
static uint64_t tgt_k12[4096]; static int tgt_n12=0;
static uint64_t tgt_k123[4096]; static int tgt_n123=0;
static int tgt_cmp64(const void*a,const void*b){
    uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b; return x<y?-1:(x>y?1:0); }
static int tgt_in(const uint64_t*v,int n,uint64_t k){
    int lo=0,hi=n-1; while(lo<=hi){ int m=(lo+hi)/2;
        if(v[m]==k)return 1; if(v[m]<k)lo=m+1; else hi=m-1; } return 0; }
/* the -T Hasse-Witt pre-filter: batch-computed
 * Lp mod p vs the admissible set, in FRONT of classify()'s ~22k-cyc disc
 * check.  Census-invariant: an ok lane outside the set is either smooth and
 * exactly incompatible (classify would reject at N2/N3) or singular (classify
 * would reject at disc); ok=0 lanes take the unfiltered path.  classify()
 * itself is untouched. */
int isoclass_nohw=0;                /* A/B lever (isoclass.h; g3match_spq --nohw) */
static int hwq_on=0;                /* this run uses the pre-filter */
static spqfilt_t hwq_filt;          /* admissible (c1,c2,c3) mod p (built in tgt_init) */
static spqhw_batch hwq_proto;       /* single-threaded init; threads memcpy */

#define TGT_BFREE LLONG_MIN   /* no fixed elliptic trace (the free b window) */
static void tgt_init(uint32_t p,long long a1,long long a2,int twist,long long bfix){
    long long B=0; while((B+1)*(B+1)<=4*(long long)p)B++;
    spqf_init(&hwq_filt,p);
    for(long long b=-B;b<=B;b++)for(int s=0;s<(twist?2:1);s++){
        if(bfix!=TGT_BFREE&&b!=bfix) continue;   /* --E: single b (s covers the joint flip) */
        long long A1=a1+b, A2=a2+a1*b+p, A3=2*(long long)p*a1+b*a2;
        if(s){ A1=-A1; A3=-A3; }
        long long N1=(long long)p+1+A1;
        long long N2=(long long)p*p+1-(A1*A1-2*A2);
        long long N3=(long long)p*p*p+1+3*A3+A1*A1*A1-3*A1*A2;
        if(N1<0||N1>=65536||N2<0||N3<0)continue;
        tgt_n1ok[N1]=1;
        tgt_k12[tgt_n12++]=((uint64_t)N1<<24)|(uint64_t)N2;             /* N2 < 2^24 (p<=251) */
        tgt_k123[tgt_n123++]=((uint64_t)N1<<48)|((uint64_t)N2<<24)|(uint64_t)N3;  /* N3 < 2^24 */
        spqf_add(&hwq_filt,A1,A2,A3);   /* same triples, reduced mod p */
    }
    qsort(tgt_k12,tgt_n12,8,tgt_cmp64); qsort(tgt_k123,tgt_n123,8,tgt_cmp64);
    spqf_seal(&hwq_filt);
    tgt_on=1;
    if(bfix!=TGT_BFREE)
        fprintf(stderr,"target filter: (p,a1,a2)=(%u,%lld,%lld) twist=%d -> %d triples (--E fixed b=%lld)\n",
            p,a1,a2,twist,tgt_n123,bfix);
    else
    fprintf(stderr,"target filter: (p,a1,a2)=(%u,%lld,%lld) twist=%d -> %d triples (b in [-%lld,%lld])%s\n",
        p,a1,a2,twist,tgt_n123,B,B,tgt_n1ok[0]?"  (N1=0 allowed)":"");
}

static n1d_t tgt_n1d;     /* -T mode: dot-product N1 (485 cyc at p=19 vs 91k
                             for the point-enumerating q_rational_points and
                             22k for the discriminant): runs FIRST, so the
                             whole pipeline only ever sees window-compatible
                             models (incl. the disc check) */
static int classify(const ctx_t*C,const uint32_t f[15],zkey_t*key,uint8_t rep[15],int*noframe){
    instr_t*ti=TI; uint64_t t0=ti?__rdtsc():0;
    if(ti)ti->models++;
    uint32_t tN1=0,tN2=0,tN3=0; int have23=0;
    if(tgt_on){
        tN1=n1d_count(f,&tgt_n1d);
        if(tN1>=65536||!tgt_n1ok[tN1]){
            if(ti){ti->cyc[I_PTS]+=__rdtsc()-t0;ti->calls[I_PTS]++;} return 0; }
    }
    long lf[15]; for(int i=0;i<15;i++)lf[i]=f[i];
    if(!b32_plane_quartic_discriminant_nonzero(lf,C->p,C->pinv)){
        if(ti){ti->cyc[I_DISC]+=__rdtsc()-t0;ti->calls[I_DISC]++;} return 0; }
    if(ti){ uint64_t t=__rdtsc(); ti->cyc[I_DISC]+=t-t0; ti->calls[I_DISC]++; ti->smoothc++; t0=t; }
    if(tgt_on){            /* N2/N3 + tests ahead of points/tags/DO */
        uint16_t tfc[15]; for(int i=0;i<15;i++)tfc[i]=f[i];
        tN2=count_quartic_fp2_u16(tfc,(prime_data_u16_t*)&C->qd);
        if(!tgt_in(tgt_k12,tgt_n12,((uint64_t)tN1<<24)|(uint64_t)tN2)){
            if(ti){ti->cyc[I_PTS]+=__rdtsc()-t0;ti->calls[I_PTS]++;} return 0; }
        tN3=(uint32_t)pcount_N3_simd(f,&C->pd);
        if(!tgt_in(tgt_k123,tgt_n123,((uint64_t)tN1<<48)|((uint64_t)tN2<<24)|(uint64_t)tN3)){
            if(ti){ti->cyc[I_PTS]+=__rdtsc()-t0;ti->calls[I_PTS]++;} return 0; }
        have23=1;
    }
    uint32_t P[256][3]; int nP=q_rational_points(f,&C->F,P);
    if(noframe){ int idx[4]; *noframe = !q_genpos4(P,nP,&C->F,idx); }
    if(ti){ uint64_t t=__rdtsc(); ti->cyc[I_PTS]+=t-t0; ti->calls[I_PTS]++; t0=t; }
    /* per-point tangent tags (multiset) + rational-flex count (Hessian vanishes) */
    int tg[256]; int nflex=0;
    for(int i=0;i<nP;i++){ tg[i]=q_point_tag(f,P[i],&C->F);
        if(q_hessian_det(f,P[i][0],P[i][1],P[i][2],&C->F)==0) nflex++; }
    for(int i=0;i<nP;i++)for(int j=i+1;j<nP;j++) if(tg[j]<tg[i]){int s=tg[i];tg[i]=tg[j];tg[j]=s;}
    uint64_t sig=1469598103934665603ull; for(int i=0;i<nP;i++) sig=(sig^(uint32_t)tg[i])*1099511628211ull;
    /* secant-line-type signature: commutative (multiset) hash over rational-point pairs.
     * q_line_type is asymmetric in (P,Q) (the g1==0 incidence flag), so symmetrize.
     * p<5: q_line_type divides by inv6 (6 == 0 mod 3) -> invalid; leave lsig=0,
     * consistent with the all-zero point tags at p<5. */
    uint64_t lsig=0;
    if(C->p>=5) for(int i=0;i<nP;i++)for(int j=i+1;j<nP;j++){
        int s1=q_line_type(f,P[i],P[j],&C->F), s2=q_line_type(f,P[j],P[i],&C->F);
        int sym=(s1<s2)?(s1*1000+s2):(s2*1000+s1);
        uint64_t x=(uint64_t)(sym+1)*0x9e3779b97f4a7c15ull; x^=x>>29; lsig+=x; }
    sig ^= lsig*1099511628211ull;
    if(ti){ uint64_t t=__rdtsc(); ti->cyc[I_TAGS]+=t-t0; ti->calls[I_TAGS]++; t0=t; }
    /* absolute Dixmier invariants e_k = I_k^9 / disc^w_k (weights 1,2,3,4,5,6; disc=2^14*Delta,
     * the constant cancels). DO invariants divide by 2,3 -> only valid for p>=5; for p<5 set
     * doinv=0 (the zeta+tag key + mode-2 iso-test still resolve all classes). */
    uint32_t doinv=0;
    if(C->p>=5){
        uint32_t i3=do_I3(f,&C->F), i6=do_I6(f,&C->F), i9,i12,i15,i18; do_I9_18(f,&C->F,&i9,&i12,&i15,&i18);
        uint32_t disc=b32_plane_quartic_disc_value(lf,C->p,C->pinv);
        uint32_t dinv=disc?fp_inv(disc,&C->F):0; const field_t*Fp=&C->F; uint32_t pp=C->p;
        uint32_t dpow[7]; dpow[0]=1%pp; for(int w=1;w<7;w++)dpow[w]=fp_mul(dpow[w-1],dinv,Fp);
        uint32_t e3=fp_mul(fp_pow(i3,9,Fp),dpow[1],Fp);
        uint32_t e6=fp_mul(fp_pow(i6,9,Fp),dpow[2],Fp);
        uint32_t e9=fp_mul(fp_pow(i9,9,Fp),dpow[3],Fp);
        uint32_t e12=fp_mul(fp_pow(i12,9,Fp),dpow[4],Fp);
        uint32_t e15=fp_mul(fp_pow(i15,9,Fp),dpow[5],Fp);
        uint32_t e18=fp_mul(fp_pow(i18,9,Fp),dpow[6],Fp);
        doinv=((((e3*pp+e6)*pp+e9)*pp+e12)*pp+e15)*pp+e18;   /* < p^6 < 2^32 */
    }
    if(ti){ uint64_t t=__rdtsc(); ti->cyc[I_DO]+=t-t0; ti->calls[I_DO]++; t0=t; }
    key->N1=nP;
    if(have23){ key->N2=tN2; key->N3=tN3; }
    else {
        uint16_t fc[15]; for(int i=0;i<15;i++)fc[i]=f[i];
        key->N2=count_quartic_fp2_u16(fc,(prime_data_u16_t*)&C->qd);
        if(ti){ uint64_t t=__rdtsc(); ti->cyc[I_N2]+=t-t0; ti->calls[I_N2]++; t0=t; }
        /* pcount_N3_simd is valid for all p >= 3: at p=3 it routes internally to the
         * full monic-cubic tables (char 3 admits no depression; the old gamma path
         * divided by 27 == 0 mod 3 -- the root cause of the p=3 census over-count). */
        key->N3=(uint32_t)pcount_N3_simd(f,&C->pd);
    }
    key->nflex=(uint32_t)nflex; key->doinv=doinv; key->tagsig=sig;
    if(ti){ uint64_t t=__rdtsc(); ti->cyc[I_N3]+=t-t0; ti->calls[I_N3]++; }
    for(int i=0;i<15;i++)rep[i]=f[i];
    return 1;
}

/* ---------------- families: emit each model to a thread-local sink ---------------- */
/* NF: f0=1,f3=1,f7=1, f1=f2=f4=0; free f5,f6,f8,f9,f10..f14 (9 params) */
/* C2: f0=1, f1=f2=f6=f7=f8=f9=0; free f3,f4,f5,f10..f14 (8 params)     */
/* BERG (fam&4): Bergstrom's 10 rational-point normal forms (distributiong3.tex,
 *   Prop. [Bergstrom]), <=7 free coeffs, hitting every smooth quartic with an
 *   F_p-point, char!=2,3.  Monomial order matches f[] (paper m_k = f[k-1]).
 * C2R  (fam&8): x^4+x^2 q2(y,z)+q4(y,z) with q2 normalized into its 5 classes
 *   under GL2(y,z) x scalings: {0, y^2, eps y^2, yz, y^2-eps z^2} (eps a fixed
 *   nonsquare); q4 free (p^5).  Hits every class with an F_p-rational involution.
 * STRATA (fam&16): representative families for the |Aut|>2 strata (p>=7,
 *   distributiong3.tex thm:smallstrata) + exceptional pointless curves
 *   (p=7: the 8 trivial-Aut pointless classes from the validated NF+C2 census;
 *    p=11: the paper's unique exceptional pointless F_11 curve). */

static const uint32_t EXC_P7[8][15]={
    {1,0,0,1,0,0,5,1,5,1,1,2,2,1,2},{1,0,0,1,0,0,5,1,5,1,1,4,6,3,1},
    {1,0,0,1,0,6,0,1,5,3,2,2,5,6,2},{1,0,0,1,0,6,5,1,2,5,6,4,3,0,3},
    {1,0,0,1,0,5,0,1,2,4,6,0,4,4,3},{1,0,0,1,0,0,5,1,5,2,1,3,0,2,3},
    {1,0,0,1,0,5,0,1,2,4,3,6,2,5,1},{1,0,0,1,0,5,0,1,2,6,3,3,2,4,5}};
static const uint32_t EXC_P11[1][15]={{7,3,10,10,10,6,0,7,1,4,9,5,8,9,9}};

/* shared per-model handling for the family enumerators (classify + route) */
static inline void process_model_direct(const ctx_t*C0,const uint32_t f[15],htab_t*h,htab_t*r,
                                 int mode,int RESV,uint64_t*smooth){
    zkey_t key; uint8_t rep[15]; int nofr=0;
    if(!classify(C0,f,&key,rep,(mode>=2)?&nofr:NULL)) return;
    (*smooth)++;
    if(mode>=2){
        if(nofr){ uint64_t u0=__rdtsc(); rt_add(r,&key,rep,RESV);
                  if(TI){TI->cyc[I_RT]+=__rdtsc()-u0; TI->calls[I_RT]++;} }
        else { uint64_t u0=__rdtsc(); cls_t*cl=ht_upsert_iso(h,&key,rep,&C0->F);
               if(TI)it_hist(TI,I_ISO,__rdtsc()-u0,rep,key.N1); cl->count++; }
    } else { int nw; cls_t*cl=ht_upsert(h,&key,rep,&nw); cl->count++; }
}
/* per-thread HW pre-filter queue: N1-window survivors park here; one 32-lane
 * batch decides them, survivors take process_model_direct unchanged.  The
 * routing context (h/r/smooth incl. the REDUCTION-private smooth counter) is
 * captured per push, so every queue MUST be drained before its parallel
 * region ends (hwq_drain_thread next to it_flush_qi at every region end). */
typedef struct {
    int n;
    uint32_t f[SPQHW_B][15];
    const ctx_t*C0; htab_t*h,*r; int mode,RESV; uint64_t*smooth;
    uint32_t n1_seen,n1_rej; int n1_skip;   /* adaptive: drop the n1d pre-check when
        it rejects < 1/8 of models (measured over the first 4096) -- at wide-open
        N1 windows (a1 ~ 0) the ~0.3-2k-cyc dot product costs more than the
        (1-pass)*batch work it saves.  Census-invariant either way: the batch
        verdict + classify tail subsume the window test. */
    spqhw_batch hb;
} hwq_t;
static hwq_t *HWQ; static int HWQ_N;
static __thread hwq_t *TQ;
static void hwq_flush(hwq_t*Q){
    int n=Q->n; Q->n=0;
    if(!n) return;
    uint64_t t0=TI?__rdtsc():0;
    for(int s=0;s<n;s++){ long gf[15]; for(int q=0;q<15;q++)gf[q]=(long)Q->f[s][q];
        spqhw_batch_add(&Q->hb,gf); }
    spqhw_batch_flush(&Q->hb);
    if(TI){ TI->cyc[I_HW]+=__rdtsc()-t0; TI->calls[I_HW]+=n; }
    for(int s=0;s<n;s++){
        if(Q->hb.ok[s]&&!spqf_pass(&hwq_filt,Q->hb.c123[s][0],Q->hb.c123[s][1],Q->hb.c123[s][2])){
            if(TI)TI->models++;     /* dropped pre-classify: keep the models total honest */
            continue;
        }
        process_model_direct(Q->C0,Q->f[s],Q->h,Q->r,Q->mode,Q->RESV,Q->smooth);
    }
}
static inline void hwq_drain_thread(void){ if(TQ&&TQ->n)hwq_flush(TQ); }
static inline void process_model(const ctx_t*C0,const uint32_t f[15],htab_t*h,htab_t*r,
                                 int mode,int RESV,uint64_t*smooth){
    hwq_t*Q=TQ;
    if(!hwq_on||!Q){ process_model_direct(C0,f,h,r,mode,RESV,smooth); return; }
    /* the cheap N1-window dot product first (as in classify's -T path), so the
     * batch only ever holds window-compatible models -- unless the window has
     * measured wide-open (n1_skip), where the pre-check is pure overhead */
    if(!Q->n1_skip){
        uint64_t t0=TI?__rdtsc():0;
        uint32_t tN1=n1d_count(f,&tgt_n1d);
        int rej=(tN1>=65536||!tgt_n1ok[tN1]);
        Q->n1_seen++; if(rej)Q->n1_rej++;
        if(Q->n1_seen==4096&&Q->n1_rej*8<Q->n1_seen) Q->n1_skip=1;
        if(rej){
            if(TI){TI->cyc[I_PTS]+=__rdtsc()-t0;TI->calls[I_PTS]++;TI->models++;} return; }
        if(TI){TI->cyc[I_PTS]+=__rdtsc()-t0;TI->calls[I_PTS]++;}
    }
    Q->C0=C0; Q->h=h; Q->r=r; Q->mode=mode; Q->RESV=RESV; Q->smooth=smooth;
    memcpy(Q->f[Q->n],f,sizeof(uint32_t[15]));
    if(++Q->n==SPQHW_B) hwq_flush(Q);
}
static inline uint32_t modp(long long x,uint32_t p){ long long r=x%(long long)p; return (uint32_t)(r<0?r+(long long)p:r); }

/* 1 if the families `fam` meet every class compatible with the -T spec at p.  BERG needs an
 * F_p-point: pointless classes are covered by NF+C2 (mask 3), and with mask 28 only at p = 7
 * and 11 (the STRATA lists; at p = 5 mask 28 misses all 12).  So the answer is 0 exactly when
 * the target admits N1 = 0 and the families have neither.  Same spec parsing and b window as
 * tgt_init; a NULL spec (the full census, certified by its mass check) gives 1. */
int isoclass_covers(uint32_t p,int fam,const char*tspec){
    if(!tspec) return 1;
    if((fam&3)==3||((fam&28)==28&&(p==7||p==11))) return 1;
    long long a1=0,a2=0,bfix=TGT_BFREE; int twist=0;
    if(sscanf(tspec,"%lld,%lld,%d,%lld",&a1,&a2,&twist,&bfix)<4) bfix=TGT_BFREE;
    long long B=0; while((B+1)*(B+1)<=4*(long long)p)B++;
    for(long long b=-B;b<=B;b++)for(int s=0;s<(twist?2:1);s++){
        if(bfix!=TGT_BFREE&&b!=bfix) continue;
        long long A1=a1+b; if(s) A1=-A1;
        if((long long)p+1+A1==0) return 0;
    }
    return 1;
}

/* ============================ library entry ============================
 * The full census / target enumeration (see isoclass.h).  Serial-reentrant:
 * called repeatedly in-process by g3match_spq (one call per constraint prime),
 * so -T globals are reset on entry, per-run allocations are freed on exit,
 * and the caller's OpenMP thread count is restored. */
int isoclass_run(uint32_t p,int fam,int nth,int mode,const char*dumpf,
                 const char*tspec,const char*opath,const char*patchout,
                 size_t clcap,FILE*log,double*forms_out,
                 unsigned long long*nclasses_out){
    if(!log)log=stdout;
    if(forms_out)*forms_out=0;
    if(nclasses_out)*nclasses_out=0;
    int rc=0, omp_prev=omp_get_max_threads();
    if(!nth)nth=omp_prev;
    /* fam: bit0=NF, bit1=C2, 4=BERG, 8=C2R, 16=STRATA */
    /* reset the -T globals: a prior in-process call may have set them */
    if(tgt_on)n1d_free(&tgt_n1d);
    tgt_on=0; tgt_n12=0; tgt_n123=0; memset(tgt_n1ok,0,sizeof tgt_n1ok);
    hwq_on=0;
    if(tspec){ long long ta1=0,ta2=0,tbf=TGT_BFREE; int ttw=0;
        if(sscanf(tspec,"%lld,%lld,%d,%lld",&ta1,&ta2,&ttw,&tbf)<4) tbf=TGT_BFREE;
        tgt_init(p,ta1,ta2,ttw,tbf);
        /* a target admitting N1 = 0 would lose the pointless classes silently: refuse */
        if(!isoclass_covers(p,fam,tspec)){
            fprintf(stderr,"isoclass: the target admits pointless curves (N1 = 0) at p=%u, which family "
                "mask %d does not cover (mask 3, NF+C2, does)\n",p,fam);
            tgt_on=0; return 3; }
        n1d_init(&tgt_n1d,p); }
    /* -T HW pre-filter: batch Lp mod p vs the admissible set ahead of the
     * ~22k-cyc disc check (census-invariant; see the hwq block above) */
    if(SPQF_SIMD_OK&&tgt_on&&!isoclass_nohw&&spqf_eligible(p)){
        spqhw_batch_init(&hwq_proto,p);   /* single-threaded: builds the fixed tables */
        hwq_proto.noscalar=1;             /* unnormalizable lanes -> ok=0 -> exact path */
        hwq_on=1;
        fprintf(stderr,"target filter: HW pre-filter ON (batched Lp mod p, %d admissible triples)\n",
            hwq_filt.n);
    }
    omp_set_num_threads(nth);
    double t0=now();

    ctx_t C0; field_init(&C0.F,p); C0.p=p; C0.pinv=b32_minv2(p);
    pcd_init(&C0.pd,p,1); prime_data_u16_init(&C0.qd,p);
    /* per-thread contexts share field math but need their own pcd/qd? pcd/qd are read-only
       after init -> safe to share.  We share one ctx. */

    uint64_t GLp = (uint64_t)(p*p*p-1)*(p*p*p-p)*(p*p*p-p*p);
    uint64_t p6 = (uint64_t)p*p*p*p*p*p;
    fprintf(stderr,"p=%u  |GL3|=%llu  p^6+1=%llu  threads=%d  families=%s%s%s%s%s\n",
        p,(unsigned long long)GLp,(unsigned long long)(p6+1),nth,
        (fam&1)?"NF":"",(fam&2)?"+C2":"",(fam&4)?"+BERG":"",(fam&8)?"+C2R":"",(fam&16)?"+STRATA":"");

    /* ---- mode 3: load a reps file, PATCH any classes the census missed (found by random
     * sampling), recompute the EXACT mass.  Non-disruptive completion of a finished census. */
    if(mode==3){
        size_t initcap=1; while(initcap < 2*p6+400000)initcap<<=1;   /* generous: no grow during || patch */
        htab_t M; ht_init(&M,initcap);
        FILE*g=fopen(dumpf,"r"); if(!g){fprintf(stderr,"cannot open %s\n",dumpf);return 1;}
        char line[512]; size_t loaded=0;
        while(fgets(line,sizeof line,g)){ uint32_t f[15]; char*q=line; for(int i=0;i<15;i++){f[i]=strtol(q,&q,10);q++;}
            zkey_t key; uint8_t rep[15]; if(!classify(&C0,f,&key,rep,NULL))continue;
            ht_append(&M,&key,rep,1,0); loaded++; }
        fclose(g); fprintf(stderr,"loaded %zu reps\n",loaded);
        /* patch: sample random smooth forms; add any class not iso to its bin (or to patches) */
        uint8_t (*patch)[15]=malloc(sizeof(uint8_t[15])*100000); long npatch=0;
        uint64_t xs=0x1234567 ^ ((uint64_t)p<<40); long dry=0;
        for(long round=0; round<2000 && dry<6; round++){ long newc=0;
            #pragma omp parallel reduction(+:newc)
            { TI=NULL; TQ=NULL;   /* no instrumentation here (and never a stale pointer on reentry) */
              uint64_t s=xs^(0x9e3779b97f4a7c15ull*(omp_get_thread_num()+1+round*131));
              #pragma omp for schedule(dynamic,256)
              for(int t=0;t<200000;t++){ uint32_t f[15]; for(int i=0;i<15;i++){s^=s<<13;s^=s>>7;s^=s<<17;f[i]=s%p;}
                zkey_t key; uint8_t rep[15]; if(!classify(&C0,f,&key,rep,NULL))continue;
                cls_t*c=ht_find(&M,&key); int hit=0;
                if(c)for(cls_t*e=c;e;e=(e->next>=0?&M.v[e->next]:NULL)){ uint32_t ef[15];for(int i=0;i<15;i++)ef[i]=e->rep[i]; if(q_isiso(f,ef,&C0.F)){hit=1;break;} }
                if(hit)continue;
                #pragma omp critical
                { cls_t*c2=ht_find(&M,&key); int h2=0;
                  if(c2)for(cls_t*e=c2;e;e=(e->next>=0?&M.v[e->next]:NULL)){ uint32_t ef[15];for(int i=0;i<15;i++)ef[i]=e->rep[i]; if(q_isiso(f,ef,&C0.F)){h2=1;break;} }
                  if(!h2){ ht_append(&M,&key,rep,1,0); if(npatch<100000)memcpy(patch[npatch++],rep,15); newc++; } }
              } }
            if(newc==0)dry++; else dry=0;
            fprintf(stderr,"  patch round %ld: +%ld new (total patched=%ld)\n",round,newc,npatch);
        }
        long double mass=0.0L; u128 totalForms=0; uint64_t mh3[8192]={0}; int bad3=0;
        #pragma omp parallel for schedule(dynamic,64)
        for(size_t i=0;i<M.n;i++){ uint32_t f[15];for(int j=0;j<15;j++)f[j]=M.v[i].rep[j]; M.v[i].aut=q_count_aut(f,&C0.F); }
        for(size_t i=0;i<M.n;i++){ long a=M.v[i].aut; if(a<1||a>=8192){bad3++;continue;}
            mass+=1.0L/(long double)a; totalForms+=GLp/(uint64_t)a; mh3[a]++; }
        char ub1[48],ub2[48];
        fprintf(log,"=== p=%u PATCHED census ===\n",p);
        fprintf(log,"classes (loaded+patched)     : %zu  (loaded %zu, patched +%ld)\n",M.n,loaded,npatch);
        fprintf(log,"mass  sum 1/|Aut_PGL|        : %.6Lf   (target p^6+1 = %llu)\n",mass,(unsigned long long)(p6+1));
        fprintf(log,"sum orbit sizes (forms)      : %s  (target %s)\n",u128_str(totalForms,ub1),u128_str((u128)GLp*(p6+1),ub2));
        fprintf(log,"MASS CERTIFICATE             : %s\n",(!bad3 && mass_exact_check(mh3,8192,p6+1))?"PASS (exact integer identity)":"FAIL");
        if(patchout){ FILE*o=fopen(patchout,"w"); if(o){ for(size_t i=0;i<M.n;i++){for(int j=0;j<15;j++)fprintf(o,"%u%s",M.v[i].rep[j],j<14?",":"");
            fprintf(o," | %u %u %u | aut=%ld orbit=%llu\n",M.v[i].key.N1,M.v[i].key.N2,M.v[i].key.N3,M.v[i].aut,M.v[i].aut>0?(unsigned long long)(GLp/(uint64_t)M.v[i].aut):0ull);} fclose(o); } }
        free(patch); free(M.v); free(M.slot);
        omp_set_num_threads(omp_prev);
        return 0;
    }

    int NT=omp_get_max_threads();
    int RESV=12;                               /* reservoir size: distinct no-frame forms per key per thread */
    htab_t*ht=malloc(sizeof(htab_t)*NT);       /* frame classes (iso-clustered per thread) */
    htab_t*rt=malloc(sizeof(htab_t)*NT);       /* no-frame reservoir samples */
    size_t initcap=1; while(initcap < p6+16) initcap<<=1; if(initcap>(1u<<26))initcap=1u<<26;
    for(int t=0;t<NT;t++){ ht_init(&ht[t], (p<=7)? (size_t)1<<16 : initcap/4);
                           ht_init(&rt[t], (size_t)1<<14); }
    IT_N=NT; IT=calloc(NT,sizeof(instr_t));
    if(hwq_on){ HWQ=aligned_alloc(64,sizeof(hwq_t)*NT); HWQ_N=NT;
        for(int t=0;t<NT;t++){ HWQ[t].n=0; HWQ[t].n1_seen=HWQ[t].n1_rej=0; HWQ[t].n1_skip=0;
            memcpy(&HWQ[t].hb,&hwq_proto,sizeof(spqhw_batch)); } }

    uint64_t smoothNF=0,smoothC2=0,smoothBG=0,smoothC2R=0,smoothST=0;
    const uint64_t outer_tot=(uint64_t)p*p*p*p;   /* progress: collapse(4) outer iterations */
    /* ---- NF family ---- */
    if(fam&1){
        uint64_t prog=0; double et0=now();
        #pragma omp parallel reduction(+:smoothNF)
        {
            int tid=omp_get_thread_num(); htab_t*h=&ht[tid],*r=&rt[tid];
            TI=&IT[tid]; TQ=hwq_on?&HWQ[tid]:NULL;
            #pragma omp for collapse(4) schedule(dynamic,4)
            for(uint32_t a=0;a<p;a++)
            for(uint32_t b=0;b<p;b++)
            for(uint32_t c=0;c<p;c++)
            for(uint32_t d=0;d<p;d++){
              uint32_t f[15]; f[0]=1%p;f[1]=0;f[2]=0;f[3]=1%p;f[4]=0;f[7]=1%p;
              f[5]=a; f[6]=b; f[8]=c; f[9]=d;
              for(uint32_t e=0;e<p;e++){ f[10]=e;
              for(uint32_t g=0;g<p;g++){ f[11]=g;
              for(uint32_t i2=0;i2<p;i2++){ f[12]=i2;
              for(uint32_t jj=0;jj<p;jj++){ f[13]=jj;
              for(uint32_t kk=0;kk<p;kk++){ f[14]=kk;
                  process_model(&C0,f,h,r,mode,RESV,&smoothNF);
              }}}}}
              uint64_t v;
              #pragma omp atomic capture
              v=++prog;
              if((v&255)==0||v==outer_tot){ double el=now()-et0;
                  fprintf(stderr,"  [NF %5.1f%%] %llu/%llu outer, elapsed %.0fs, ETA %.0fs\n",
                      100.0*v/outer_tot,(unsigned long long)v,(unsigned long long)outer_tot,
                      el,el*(double)(outer_tot-v)/(double)v); }
            }
            hwq_drain_thread();
            it_flush_qi();
        }
    }
    /* ---- C2 family ---- */
    if(fam&2){
        uint64_t prog=0; double et0=now();
        #pragma omp parallel reduction(+:smoothC2)
        {
            int tid=omp_get_thread_num(); htab_t*h=&ht[tid],*r=&rt[tid];
            TI=&IT[tid]; TQ=hwq_on?&HWQ[tid]:NULL;
            #pragma omp for collapse(4) schedule(dynamic,4)
            for(uint32_t a=0;a<p;a++)
            for(uint32_t b=0;b<p;b++)
            for(uint32_t c=0;c<p;c++)
            for(uint32_t e=0;e<p;e++){
              uint32_t f[15]; f[0]=1%p;f[1]=0;f[2]=0;f[6]=0;f[7]=0;f[8]=0;f[9]=0;
              f[3]=a; f[4]=b; f[5]=c; f[10]=e;
              for(uint32_t g=0;g<p;g++){ f[11]=g;
              for(uint32_t i2=0;i2<p;i2++){ f[12]=i2;
              for(uint32_t jj=0;jj<p;jj++){ f[13]=jj;
              for(uint32_t kk=0;kk<p;kk++){ f[14]=kk;
                  process_model(&C0,f,h,r,mode,RESV,&smoothC2);
              }}}}
              uint64_t v;
              #pragma omp atomic capture
              v=++prog;
              if((v&255)==0||v==outer_tot){ double el=now()-et0;
                  fprintf(stderr,"  [C2 %5.1f%%] %llu/%llu outer, elapsed %.0fs, ETA %.0fs\n",
                      100.0*v/outer_tot,(unsigned long long)v,(unsigned long long)outer_tot,
                      el,el*(double)(outer_tot-v)/(double)v); }
            }
            hwq_drain_thread();
            it_flush_qi();
        }
    }
    /* ---- BERG: 10 Bergstrom rational-point normal forms (<=7 free coeffs) ---- */
    if(fam&4){
        /* one[]: coeffs fixed to 1; freei[0..nf-1]: indices of the free coefficients */
        static const struct { uint8_t one[15]; uint8_t freei[7]; uint8_t nf; } BG[10]={
            {{0,0,0,0,0,0,0,1,0,0,0,0,1,1,0},{0,1,3,5,6,10,11},7},  /* m8=m13=m14=1 */
            {{0,0,0,0,0,0,1,0,0,0,0,0,1,1,0},{0,1,3,5,10,11,0},6},  /* m7=m13=m14=1 */
            {{0,0,0,0,0,0,0,0,0,0,0,0,1,1,0},{0,1,3,5,10,11,0},6},  /* m13=m14=1 */
            {{0,0,0,0,0,0,1,1,0,0,0,0,0,1,0},{0,1,3,5,10,11,0},6},  /* m7=m8=m14=1 */
            {{0,0,0,0,0,0,0,1,0,0,0,0,0,1,0},{0,1,3,5,10,11,0},6},  /* m8=m14=1 */
            {{1,0,0,0,0,0,0,0,0,0,0,0,0,1,0},{1,3,5,6,10,11,0},6},  /* m1=m14=1 */
            {{0,0,0,0,0,0,0,0,0,0,0,0,0,1,0},{1,3,5,6,10,11,0},6},  /* m14=1 */
            {{0,0,1,0,0,0,0,0,1,0,0,0,0,1,0},{3,6,7,10,11,12,0},6}, /* m3=m9=m14=1 */
            {{0,0,1,0,0,0,0,0,0,0,0,0,0,1,0},{3,6,7,10,11,12,0},6}, /* m3=m14=1 */
            {{1,0,0,0,0,0,0,0,0,0,0,0,0,1,0},{3,4,6,7,10,11,0},6},  /* m1=m14=1 */
        };
        for(int bg=0;bg<10;bg++){
            uint64_t prog=0; double et0=now(); const int nf=BG[bg].nf;
            #pragma omp parallel reduction(+:smoothBG)
            {
                int tid=omp_get_thread_num(); htab_t*h=&ht[tid],*r=&rt[tid];
                TI=&IT[tid]; TQ=hwq_on?&HWQ[tid]:NULL;
                #pragma omp for collapse(4) schedule(dynamic,4)
                for(uint32_t a=0;a<p;a++)
                for(uint32_t b=0;b<p;b++)
                for(uint32_t c=0;c<p;c++)
                for(uint32_t d=0;d<p;d++){
                    uint32_t f[15]; for(int k=0;k<15;k++)f[k]=BG[bg].one[k];
                    f[BG[bg].freei[0]]=a; f[BG[bg].freei[1]]=b;
                    f[BG[bg].freei[2]]=c; f[BG[bg].freei[3]]=d;
                    if(nf==7){
                        for(uint32_t e=0;e<p;e++){ f[BG[bg].freei[4]]=e;
                        for(uint32_t g=0;g<p;g++){ f[BG[bg].freei[5]]=g;
                        for(uint32_t h2=0;h2<p;h2++){ f[BG[bg].freei[6]]=h2;
                            process_model(&C0,f,h,r,mode,RESV,&smoothBG);
                        }}}
                    } else {
                        for(uint32_t e=0;e<p;e++){ f[BG[bg].freei[4]]=e;
                        for(uint32_t g=0;g<p;g++){ f[BG[bg].freei[5]]=g;
                            process_model(&C0,f,h,r,mode,RESV,&smoothBG);
                        }}
                    }
                    if(bg==0){ uint64_t v;
                        #pragma omp atomic capture
                        v=++prog;
                        if((v&255)==0||v==outer_tot){ double el=now()-et0;
                            fprintf(stderr,"  [BERG1 %5.1f%%] %llu/%llu outer, elapsed %.0fs, ETA %.0fs\n",
                                100.0*v/outer_tot,(unsigned long long)v,(unsigned long long)outer_tot,
                                el,el*(double)(outer_tot-v)/(double)v); } }
                }
                hwq_drain_thread();
                it_flush_qi();
            }
            fprintf(stderr,"  [BERG %d/10] done %.1fs (cum smooth=%llu)\n",bg+1,now()-et0,
                (unsigned long long)smoothBG);
        }
    }
    /* ---- C2R: x^4 + x^2 q2 + q4, q2 in its 5 normalized classes, q4 free ---- */
    if(fam&8){
        uint32_t eps=0; for(uint32_t t=2;t<p;t++) if(!fp_is_sq(t,&C0.F)){eps=t;break;}
        const uint32_t q2s[5][3]={{0,0,0},{1,0,0},{eps,0,0},{0,1,0},{1,0,p-eps}};
        #pragma omp parallel reduction(+:smoothC2R)
        {
            int tid=omp_get_thread_num(); htab_t*h=&ht[tid],*r=&rt[tid];
            TI=&IT[tid]; TQ=hwq_on?&HWQ[tid]:NULL;
            #pragma omp for collapse(3) schedule(dynamic,4)
            for(uint32_t qi=0;qi<5;qi++)
            for(uint32_t e=0;e<p;e++)
            for(uint32_t g=0;g<p;g++){
                uint32_t f[15]={0}; f[0]=1%p;
                f[3]=q2s[qi][0]; f[4]=q2s[qi][1]; f[5]=q2s[qi][2];
                f[10]=e; f[11]=g;
                for(uint32_t i2=0;i2<p;i2++){ f[12]=i2;
                for(uint32_t jj=0;jj<p;jj++){ f[13]=jj;
                for(uint32_t kk=0;kk<p;kk++){ f[14]=kk;
                    process_model(&C0,f,h,r,mode,RESV,&smoothC2R);
                }}}
            }
            hwq_drain_thread();
            it_flush_qi();
        }
        fprintf(stderr,"  [C2R] done (smooth=%llu)\n",(unsigned long long)smoothC2R);
    }
    /* ---- STRATA: |Aut|>2 representative families (p>=7) + exceptional pointless ---- */
    if(fam&16){
        htab_t*h0=&ht[0],*r0=&rt[0]; TI=&IT[0]; uint32_t f[15];
        /* D4-A(a,b,c) — the 3-parameter Galois-descended D4 family */
        #pragma omp parallel reduction(+:smoothST)
        { int tid=omp_get_thread_num(); htab_t*h=&ht[tid],*r=&rt[tid]; TI=&IT[tid]; TQ=hwq_on?&HWQ[tid]:NULL;
          #pragma omp for collapse(2) schedule(dynamic,1)
          for(uint32_t ua=0;ua<p;ua++)
          for(uint32_t ub=0;ub<p;ub++)
          for(uint32_t uc=0;uc<p;uc++){
            long long a=ua,b=ub,c=uc,a2=a*a,a3=a2*a,a4=a3*a,a5=a4*a,b2=b*b,b3=b2*b,c2=c*c,c3=c2*c;
            uint32_t g[15];
            g[0]=modp(a+3,p);
            g[1]=modp(4*a2-8*b+4*a,p);
            g[2]=modp(12*c+4*b,p);
            g[3]=modp(6*a3-18*a*b+18*c+2*a2,p);
            g[4]=modp(12*a*c+4*a*b,p);
            g[5]=modp(6*b*c+2*b2,p);
            g[6]=modp(4*a4-16*a2*b+8*b2+16*a*c+2*a*b-6*c,p);
            g[7]=modp(12*a2*c-24*b*c+2*a2*b-4*b2+6*a*c,p);
            g[8]=modp(36*c2+2*a*b2-4*a2*c+6*b*c,p);
            g[9]=modp(4*b2*c-8*a*c2+2*a*b*c-6*c2,p);
            g[10]=modp(a5-5*a3*b+5*a*b2+5*a2*c-5*b*c+b2-2*a*c,p);
            g[11]=modp(4*a3*c-12*a*b*c+12*c2+4*a2*c-8*b*c,p);
            g[12]=modp(6*a*c2+a2*b2-2*b3-2*a3*c+4*a*b*c+9*c2,p);
            g[13]=modp(4*b*c2+4*b2*c-8*a*c2,p);
            g[14]=modp(b3*c-3*a*b*c2+3*c3+a2*c2-2*b*c2,p);
            process_model(&C0,g,h,r,mode,RESV,&smoothST);
          }
          hwq_drain_thread();
          it_flush_qi();
        }
        TI=&IT[0]; TQ=hwq_on?&HWQ[0]:NULL;
        for(uint32_t ua=0;ua<p;ua++)for(uint32_t ub=0;ub<p;ub++){   /* 2-param families */
            long long a=ua,b=ub,a2=a*a,a3=a2*a,a4=a3*a,a5=a4*a,b2=b*b;
            /* D4-B(a,b) */
            memset(f,0,sizeof f); f[0]=1%p; f[3]=2%p; f[4]=modp(2*a,p); f[5]=modp(a2-2*b,p);
            f[10]=ua%p; f[11]=modp(4*(a2-2*b),p); f[12]=modp(6*(a3-3*a*b),p);
            f[13]=modp(4*(a4-4*a2*b+2*b2),p); f[14]=modp(a5-5*a3*b+5*a*b2,p);
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
            /* C3-A(a,b): x^3 z + y^4 + a y^2 z^2 + a y z^3 + b z^4 */
            memset(f,0,sizeof f); f[2]=1%p; f[10]=1%p; f[12]=ua; f[13]=ua; f[14]=ub;
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
            /* D8(a,b): x^4 + x^2 y z + y^4 + a y^2 z^2 + b z^4 */
            memset(f,0,sizeof f); f[0]=1%p; f[4]=1%p; f[10]=1%p; f[12]=ua; f[14]=ub;
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
            /* S3(a,b): x^3 z + y^3 z + x^2 y^2 + a x y z^2 + b z^4 */
            memset(f,0,sizeof f); f[2]=1%p; f[11]=1%p; f[3]=1%p; f[8]=ua; f[14]=ub;
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
        }
        for(uint32_t ua=0;ua<p;ua++){                                /* 1-param families */
            /* C3-B(a): x^3 z + y^4 + a y z^3 + a z^4 */
            memset(f,0,sizeof f); f[2]=1%p; f[10]=1%p; f[13]=ua; f[14]=ua;
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
            /* C6(a): x^3 z + a y^4 + a y^2 z^2 + z^4 */
            memset(f,0,sizeof f); f[2]=1%p; f[10]=ua; f[12]=ua; f[14]=1%p;
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
            /* G16(a): x^4 + y^3 z + a y z^3 + a z^4 */
            memset(f,0,sizeof f); f[0]=1%p; f[11]=1%p; f[13]=ua; f[14]=ua;
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
            /* S4(a): x^4+y^4+z^4 + a(x^2y^2 + y^2z^2 + x^2z^2) */
            memset(f,0,sizeof f); f[0]=1%p; f[10]=1%p; f[14]=1%p; f[3]=ua; f[5]=ua; f[12]=ua;
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
        }
        /* 0-param: C9, G48, G96, G168 (p!=7) */
        memset(f,0,sizeof f); f[1]=1%p; f[11]=1%p; f[14]=1%p;            /* x^3y+y^3z+z^4 */
        process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
        memset(f,0,sizeof f); f[0]=1%p; f[11]=1%p; f[14]=p-1;            /* x^4+y^3z-z^4 */
        process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
        memset(f,0,sizeof f); f[0]=1%p; f[10]=1%p; f[14]=1%p;            /* Fermat */
        process_model(&C0,f,h0,r0,mode,RESV,&smoothST);
        if(p!=7){ memset(f,0,sizeof f); f[1]=1%p; f[11]=1%p; f[9]=1%p;   /* Klein */
            process_model(&C0,f,h0,r0,mode,RESV,&smoothST); }
        /* exceptional pointless curves */
        if(p==7)  for(int i=0;i<8;i++) process_model(&C0,EXC_P7[i],h0,r0,mode,RESV,&smoothST);
        if(p==11) for(int i=0;i<1;i++) process_model(&C0,EXC_P11[i],h0,r0,mode,RESV,&smoothST);
        hwq_drain_thread(); TQ=NULL;
        it_flush_qi();
        fprintf(stderr,"  [STRATA] done (smooth=%llu)\n",(unsigned long long)smoothST);
    }
    double t1=now();
    fprintf(stderr,"enumeration done in %.1fs ; smooth NF=%llu C2=%llu BERG=%llu C2R=%llu STRATA=%llu\n",
        t1-t0,(unsigned long long)smoothNF,(unsigned long long)smoothC2,
        (unsigned long long)smoothBG,(unsigned long long)smoothC2R,(unsigned long long)smoothST);
    instr_report("enumeration",t1-t0);

    /* ---- merge per-thread tables into M ---- */
    htab_t M; ht_init(&M,initcap);
    if(mode>=2){
        /* parallel merge: gather frame classes (ht) + no-frame reservoir samples (rt),
         * sort by key, iso-cluster each key-group */
        size_t S=0; for(int t=0;t<NT;t++) S+=ht[t].n+rt[t].n;
        src_t*src=malloc(sizeof(src_t)*S); size_t si=0;
        for(int t=0;t<NT;t++){ for(size_t i=0;i<ht[t].n;i++){ cls_t*c=&ht[t].v[i];
            src[si].key=c->key; memcpy(src[si].rep,c->rep,15); src[si].count=c->count; src[si].h=key_hash(&c->key); si++; }
          for(size_t i=0;i<rt[t].n;i++){ cls_t*c=&rt[t].v[i];
            src[si].key=c->key; memcpy(src[si].rep,c->rep,15); src[si].count=c->count; src[si].h=key_hash(&c->key); si++; } }
        qsort(src,S,sizeof(src_t),src_cmp);
        size_t*G=malloc(sizeof(size_t)*(S+1)); size_t ng=0;
        for(size_t i=0;i<S;){ size_t j=i+1; while(j<S&&key_eq(&src[j].key,&src[i].key))j++; G[ng++]=i; i=j; } G[ng]=S;
        cvec_t*cv=calloc(NT,sizeof(cvec_t));
        size_t CLCAP=clcap?clcap:120;              /* cap samples/group (strided); -c flag */
        #pragma omp parallel for schedule(dynamic,16)
        for(size_t g=0;g<ng;g++){ int tid=omp_get_thread_num(); cvec_t*out=&cv[tid];
            TI=&IT[tid];
            size_t lo=G[g],hi=G[g+1],n=hi-lo, base=out->n;
            size_t stride=(n>CLCAP)?(n/CLCAP):1, done=0;
            for(size_t i=lo;i<hi&&done<CLCAP;i+=stride,done++){ uint32_t rf[15]; for(int q=0;q<15;q++)rf[q]=src[i].rep[q];
                int found=-1; uint64_t u0=__rdtsc();
                for(size_t c=base;c<out->n;c++){ uint32_t ef[15]; for(int q=0;q<15;q++)ef[q]=out->v[c].rep[q];
                    if(q_isiso(rf,ef,&C0.F)){ found=(int)c; break; } }
                it_hist(TI,I_CLU,__rdtsc()-u0,src[i].rep,src[i].key.N1);
                if(found>=0) out->v[found].count+=src[i].count;
                else cv_push(out,&src[i].key,src[i].rep,src[i].count);
            }
            it_flush_qi();
        }
        free(src); free(G);
        for(int t=0;t<NT;t++) for(size_t i=0;i<cv[t].n;i++) ht_append(&M,&cv[t].v[i].key,cv[t].v[i].rep,cv[t].v[i].count,0);
        for(int t=0;t<NT;t++) free(cv[t].v); free(cv);
    } else {
        /* trust merge: combine per-thread tables by EXACT strong key (no iso-test) */
        for(int t=0;t<NT;t++) for(size_t i=0;i<ht[t].n;i++){ int nw; cls_t*d=ht_upsert(&M,&ht[t].v[i].key,ht[t].v[i].rep,&nw); d->count+=ht[t].v[i].count; }
    }
    double tm=now();
    fprintf(stderr,"merged: %zu distinct classes (mode=%d) in %.1fs\n",M.n,mode,tm-t1);

    /* ---- |Aut_PGL| per class, mass + total certificates (mode>=1) ---- */
    long*aut=malloc(sizeof(long)*M.n);
    long double mass=0.0L; u128 totalForms=0; long minaut=1<<30,maxaut=0; int badaut=0;
    uint64_t mh[8192]={0};                       /* |Aut| histogram for the exact mass cert */
    if(mode>=1){
        #pragma omp parallel for schedule(dynamic,64)
        for(size_t i=0;i<M.n;i++){ uint32_t f[15]; for(int j=0;j<15;j++)f[j]=M.v[i].rep[j];
            TI=&IT[omp_get_thread_num()];
            uint64_t u0=__rdtsc();
            aut[i]=q_count_aut(f,&C0.F);
            it_hist(TI,I_AUT,__rdtsc()-u0,M.v[i].rep,M.v[i].key.N1); it_flush_qi(); }
        double t2=now();
        for(size_t i=0;i<M.n;i++){ long a=aut[i]; if(a<1){badaut++;continue;}
            mass += 1.0L/(long double)a; totalForms += GLp/(uint64_t)a;
            if(a<8192)mh[a]++; else badaut++;    /* |Aut_PGL|<=168 for quartics; >=8192 = bug */
            if(a<minaut)minaut=a; if(a>maxaut)maxaut=a; }
        fprintf(stderr,"|Aut| computed in %.1fs ; bad-aut(-1)=%d\n",t2-tm,badaut);
        instr_report("cluster+aut",t2-t1);
    } else for(size_t i=0;i<M.n;i++)aut[i]=0;

    /* out-params: the numbers the in-process caller (cf_enumerate) needs --
     * enumeration size (sum of orbit sizes) and class count */
    if(forms_out)*forms_out=(double)(uint64_t)(totalForms>>64)*18446744073709551616.0
                           +(double)(uint64_t)totalForms;
    if(nclasses_out)*nclasses_out=(unsigned long long)M.n;
    if(tgt_on){
        /* target mode: the census covers only the compatible stratum -- the
         * global certificates do not apply.  Headline = forms to enumerate. */
        char ub[48];
        fprintf(log,"=== p=%u TARGET-compatible census (mode=%d) ===\n",p,mode);
        fprintf(log,"compatible classes           : %zu\n",M.n);
        fprintf(log,"compatible FORMS sum |orbit| : %s   <- enumeration size for this prime\n",
            u128_str(totalForms,ub));
        fprintf(log,"density of p^15              : %.6f%%\n",
            100.0*(double)(unsigned long long)(totalForms>(u128)~0ull?~0ull:(uint64_t)totalForms)/pow((double)p,15.0));
        if(opath){
            FILE*o=fopen(opath,"w");
            if(!o){ fprintf(stderr,"isoclass: cannot write reps to %s\n",opath); rc=1; }
            else {
            fprintf(o,"# F_p-isomorphism classes of smooth plane quartics over F_%u compatible with -T target\n",p);
            fprintf(o,"# format:  c0,..,c14 : N1 N2 N3 : a1 a2 a3 : |Aut_PGL|\n");
            for(size_t i=0;i<M.n;i++){
                long long N1=M.v[i].key.N1,N2=M.v[i].key.N2,N3=M.v[i].key.N3;
                long long A1=N1-(long long)p-1;
                long long A2=(N2-((long long)p*p+1)+A1*A1)/2;
                long long A3=(N3-((long long)p*p*p+1)-A1*A1*A1+3*A1*A2)/3;
                for(int j=0;j<15;j++)fprintf(o,"%u%s",M.v[i].rep[j],j<14?",":"");
                fprintf(o," : %lld %lld %lld : %lld %lld %lld : %ld\n",N1,N2,N3,A1,A2,A3,aut[i]);
            }
            int werr=ferror(o);   /* before fclose, which frees the stream */
            if(fclose(o)||werr){ fprintf(stderr,"isoclass: error writing reps to %s\n",opath); rc=1; }
            else fprintf(stderr,"wrote %zu compatible class reps to %s\n",M.n,opath);
            }
        }
    }
    fprintf(log,"=== p=%u isomorphism-class census (mode=%d) ===\n",p,mode);
    fprintf(log,"classes (distinct keys)      : %zu\n",M.n);
    fprintf(log,"smooth models enumerated     : NF=%llu  C2=%llu  BERG=%llu  C2R=%llu  STRATA=%llu  total=%llu\n",
        (unsigned long long)smoothNF,(unsigned long long)smoothC2,(unsigned long long)smoothBG,
        (unsigned long long)smoothC2R,(unsigned long long)smoothST,
        (unsigned long long)(smoothNF+smoothC2+smoothBG+smoothC2R+smoothST));
    if(mode>=1){
    int massPass = !badaut && mass_exact_check(mh,8192,p6+1);
    char ub1[48],ub2[48];
    fprintf(log,"|Aut_PGL| range              : [%ld, %ld]\n",minaut,maxaut);
    fprintf(log,"mass  sum 1/|Aut_PGL|        : %.6Lf   (target p^6+1 = %llu)\n",mass,(unsigned long long)(p6+1));
    fprintf(log,"sum orbit sizes (forms)      : %s\n",u128_str(totalForms,ub1));
    if(!tgt_on){
    fprintf(log,"target |GL3|*(p^6+1)         : %s\n",u128_str((u128)GLp*(p6+1),ub2));
    fprintf(log,"MASS CERTIFICATE             : %s\n", massPass?"PASS (exact integer identity)":"FAIL (deficit/excess)");
    fprintf(log,"FORM CERTIFICATE             : %s\n", (totalForms==(u128)GLp*(p6+1))?"PASS":"FAIL");
    } else fprintf(log,"(global certificates skipped: target-filtered partial census;\n the random-sampling coverage probe below validates the compatible stratum)\n");
    { fprintf(log,"|Aut_PGL| histogram          :"); for(int a=1;a<8192;a++) if(mh[a])fprintf(log," %d:%llu",a,(unsigned long long)mh[a]); fprintf(log,"\n"); }
    }

    /* ---- coverage + undersplit probe: uniform-random smooth forms vs the found set ---- */
    {
        uint64_t xs=0x243f6a8885a308d3ull ^ ((uint64_t)p<<32);
        long covered=0,misskey=0,undersplit=0,nf_skip=0,nf_under=0,nsm=0,frtested=0;
        long und_by_n1[64]={0}; int NSAMP=400000, NF_CAP=400;   /* cap slow no-frame fallback tests/thread */
        #pragma omp parallel reduction(+:covered,misskey,undersplit,nf_skip,nf_under,nsm,frtested)
        {
            TI=NULL; TQ=NULL;   /* probe is uninstrumented (and never a stale pointer on reentry) */
            uint64_t s=xs ^ (0x9e3779b97f4a7c15ull*(omp_get_thread_num()+1)); int nftested=0;
            #pragma omp for schedule(dynamic,512)
            for(int t=0;t<NSAMP;t++){
                uint32_t f[15]; s^=s<<13;s^=s>>7;s^=s<<17; for(int i=0;i<15;i++){s^=s<<13;s^=s>>7;s^=s<<17; f[i]=s%p;}
                zkey_t key; uint8_t rep[15]; if(!classify(&C0,f,&key,rep,NULL)) continue; nsm++;
                cls_t*c=ht_find(&M,&key);
                if(!c){ misskey++; continue; }                      /* key absent => class missing */
                int noframe=(q_count_aut_fp(f,&C0.F)<0);
                if(noframe){ if(nftested>=NF_CAP){ nf_skip++; continue; } nftested++; } else frtested++;
                int hit=0;
                for(cls_t*e=c;e;e=(e->next>=0?&M.v[e->next]:NULL)){
                    uint32_t ef[15]; for(int i=0;i<15;i++)ef[i]=e->rep[i];
                    if(q_isiso(f,ef,&C0.F)){hit=1;break;} }
                if(!hit){ undersplit++; if(key.N1<64){
                        #pragma omp atomic
                        und_by_n1[key.N1]++;
                    } if(noframe)nf_under++; }
                else covered++;
            }
        }
        long tested=covered+undersplit;
        fprintf(log,"\n--- coverage probe (%ld random smooth forms; %ld iso-tested, %ld no-frame skipped) ---\n",nsm,tested,nf_skip);
        fprintf(log,"missing key (class absent)   : %ld (%.3f%%)\n",misskey,100.0*misskey/nsm);
        fprintf(log,"undersplit (key shared,!iso) : %ld of %ld tested (%.3f%%)   [no-frame: %ld]\n",undersplit,tested,100.0*undersplit/tested,nf_under);
        fprintf(log,"undersplit  by N1   :"); for(int i=0;i<64;i++) if(und_by_n1[i])fprintf(log," %d:%ld",i,und_by_n1[i]); fprintf(log,"\n");
    }

    /* optional dump of class reps + zeta + |Aut| */
    if(dumpf){ FILE*g=fopen(dumpf,"w");
        if(!g){ fprintf(stderr,"isoclass: cannot write dump to %s\n",dumpf); rc=1; }
        else {
        for(size_t i=0;i<M.n;i++){ for(int j=0;j<15;j++)fprintf(g,"%u%s",M.v[i].rep[j],j<14?",":"");
            fprintf(g," | %u %u %u | aut=%ld orbit=%llu models=%llu\n",
                M.v[i].key.N1,M.v[i].key.N2,M.v[i].key.N3,aut[i],
                aut[i]>0?(unsigned long long)(GLp/(uint64_t)aut[i]):0ull,(unsigned long long)M.v[i].count); }
        fclose(g); fprintf(stderr,"dumped reps to %s\n",dumpf); } }
    /* ---- per-run teardown: in-process callers must not leak, and the caller's
     * OpenMP pool size must survive the call.  (The per-prime pcd tables have no
     * free -- a few MB once per prime per process, tolerated.) */
    for(int t=0;t<NT;t++){ free(ht[t].v); free(ht[t].slot); free(rt[t].v); free(rt[t].slot); }
    free(ht); free(rt);
    free(M.v); free(M.slot);
    free(aut);
    free(IT); IT=NULL; IT_N=0; TI=NULL;
    if(HWQ){ free(HWQ); HWQ=NULL; HWQ_N=0; } hwq_on=0;
    if(tgt_on){ n1d_free(&tgt_n1d); tgt_on=0; tgt_n12=0; tgt_n123=0; memset(tgt_n1ok,0,sizeof tgt_n1ok); }
    prime_data_u16_free(&C0.qd); pcd_free(&C0.pd);
    omp_set_num_threads(omp_prev);
    return rc;
}

#ifndef ISOCLASS_NO_MAIN
static void usage(void){
    fprintf(stderr,
"usage: isoclass <p> [fam] [threads] [mode] [dumpf] [patchout] [options]\n"
"  enumerate the F_p-isomorphism classes of smooth plane quartics (census with\n"
"  exact mass/form certificates), or -- with -T -- only the classes compatible\n"
"  with a genus-2 target (p,a1,a2), the g3match_spq rep enumerator.\n"
"positionals:\n"
"  p         the prime (required)\n"
"  fam       family bitmask: 1=NF 2=C2 4=BERG 8=C2R 16=STRATA (default 3; use 28\n"
"            = BERG+C2R+STRATA for -T runs, valid for p >= 7; with -T, if the\n"
"            target admits N1 = 0, 28 is refused except at p = 7, 11 (exit 3):\n"
"            BERG misses the pointless curves)\n"
"  threads   OpenMP threads (default: all)\n"
"  mode      0=trust keys (no |Aut|)  1=trust keys + |Aut| + certificates\n"
"            2=iso-split (exact classes; the -T default)  3=patch a dumpf census\n"
"  dumpf     mode<=2: write all class reps here; mode 3: census file to patch\n"
"  patchout  mode 3 only: write the patched census here\n"
"options:\n"
"  -T a1,a2[,twist]   restrict to classes compatible with the target (p,a1,a2);\n"
"                     twist=1 also admits -a1.  Enables the staged N1/N2/N3\n"
"                     early-outs that make p=19..31 sizing runs cheap.\n"
"  -o reps.txt        write the compatible class reps (c0..c14 : N1 N2 N3 :\n"
"                     a1 a2 a3 : |Aut|) -- the file g3match_spq loads\n"
"  -c cap             cluster-stage samples per key-group (default 120)\n"
"  -nohw              disable the -T Hasse-Witt (Lp mod p) pre-filter (A/B)\n"
"  -h, --help         this text\n"
"exit codes: 0 ok, 1 runtime failure (unwritable output, bad census file), 2 usage,\n"
"  3 the families do not cover the target's classes (pointless curves; use fam 3)\n");
}
int main(int argc,char**argv){
    /* target-mode example (sizing a 1274 search at p=19):
     *   ./isoclass 19 28 0 2 -T 3,8 -o reps19_t1274.txt        (exact sign)
     *   ./isoclass 19 28 0 2 -T 3,8,1 -o ...                   (+/- a1)     */
    char*pos[8]={0}; int npos=0; char*tspec=NULL,*opath=NULL; size_t clcap=0;
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"-T")&&i+1<argc)tspec=argv[++i];
        else if(!strcmp(argv[i],"-nohw"))isoclass_nohw=1;
        else if(!strcmp(argv[i],"-o")&&i+1<argc)opath=argv[++i];
        else if(!strcmp(argv[i],"-c")&&i+1<argc)clcap=(size_t)atoll(argv[++i]);
        else if(!strcmp(argv[i],"-h")||!strcmp(argv[i],"--help")){ usage(); return 0; }
        else if(argv[i][0]=='-'&&argv[i][1]){
            fprintf(stderr,"unknown option %s\n",argv[i]); usage(); return 2; }
        else if(npos<8)pos[npos++]=argv[i];
    }
    if(!npos){ usage(); return 2; }
    uint32_t p=(uint32_t)atoi(pos[0]);
    int fam=npos>1?atoi(pos[1]):3;
    int nth=npos>2?atoi(pos[2]):0;
    int mode=npos>3?atoi(pos[3]):1;
    char*dumpf=npos>4?pos[4]:NULL;
    char*patchout=npos>5?pos[5]:NULL;
    if(p<2){ fprintf(stderr,"bad prime %s\n",pos[0]); usage(); return 2; }
    return isoclass_run(p,fam,nth,mode,dumpf,tspec,opath,patchout,clcap,stdout,NULL,NULL);
}
#endif /* ISOCLASS_NO_MAIN */
