/* orbit.h - fast enumeration of the full form-orbit
 *
 *     U(g) = { lambda * (g.M) : lambda in F_p^*, M in GL_3(F_p) }
 *
 * of a plane quartic g over F_p (the set of ALL models of the curve X_g,
 * including scalar rescalings), plus stored-list and sieve builders for the
 * CRT search.  Convention matches gl15.h: (g.M)(v) = g(Mv), rows of M are the
 * variable images.
 *
 * PARAMETERIZATION (exactly |Aut_PGL(g)|-to-1 onto U(g)):
 *   row0 = r0, first nonzero coordinate = 1          (p^2+p+1 choices)
 *   row1 = r1 not in span(r0)                        (p^3-p)
 *   row2 = (u,v,t) not in span(r0,r1)                (p^3-p^2)
 *   lambda in F_p^*                                  (p-1)
 * Total emitted per rep = |PGL3|*(p-1) = |GL3|, independent of Aut -- a built-in
 * test invariant; distinct forms = |GL3|/|Aut_PGL| (the census "orbit=" field).
 *
 * SPEED: for fixed (r0,r1,u,v) the 15 coefficients of g.M are polynomials of
 * degree <=4 in t, so the innermost t-loop advances by a forward-difference
 * table (4 fifteen-wide mod-adds per step, no multiplies); lambda-multiples are
 * one further mod-add each.  Per-(u,v) setup (~1k mult-adds) comes from a
 * 35-slot tensor T[k,i,j] built once per (r0,r1):
 *   g.M = sum_c L2^c * S_c(L0,L1),  L2 = u x + v y + t z
 *       = sum_{i+j+k<=4} u^i v^j t^k * T[k,i,j],   T 15-vectors over F_p.
 * Emission is BATCHED per (u,v): cb(forms,n,ctx), forms[i][16] with lane 15 = 0
 * and 64-byte stride -- one AVX-512 zmm load per element for downstream CRT.
 *
 * Singular / rank-deficient M never arise: t with det M(t)=0 (det is linear in
 * t along the row2 line) is skipped, which is exactly the span(r0,r1) exclusion.
 */
#ifndef ORBIT_H
#define ORBIT_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qfields.h"
#include "gl15.h"

typedef void (*orbit_cb)(const uint32_t (*forms)[16], int n, void *ctx);

static inline uint32_t orb_add(uint32_t a,uint32_t b,uint32_t p){ uint32_t c=a+b; return c>=p?c-p:c; }
static inline uint32_t orb_sub(uint32_t a,uint32_t b,uint32_t p){ return a>=b?a-b:a+p-b; }

/* |GL3(Fp)| and the (r0,r1raw) pair space for thread slicing */
static inline uint64_t orbit_gl3(uint32_t p){ uint64_t q=(uint64_t)p*p*p; return (q-1)*(q-p)*(q-(uint64_t)p*p); }
static inline uint64_t orbit_pairs(uint32_t p){ return (uint64_t)(p*p+p+1)*p*p*p; }

/* decode normalized r0 (first nonzero coord = 1) from index 0..p^2+p */
static inline void orbit_r0(uint32_t idx,uint32_t p,uint32_t r0[3]){
    if(idx<p*p){ r0[0]=1; r0[1]=idx/p; r0[2]=idx%p; }
    else if(idx<p*p+p){ r0[0]=0; r0[1]=1; r0[2]=idx-p*p; }
    else { r0[0]=0; r0[1]=0; r0[2]=1; }
}

/* ---- core enumerator over a slice [lo,hi) of the (r0,r1raw) pair space ----
 * Emits, for every valid M in the slice and every lambda, the form lambda*(g.M).
 * Returns the number of forms emitted (= |GL3| * nreps... for a full sweep:
 * sum over slices = |GL3|).  Batches are per (u,v): up to p*(p-1) forms each. */
/* ---------------- signed-permutation symmetry reduction ----------------
 * The order-48 group W of signed permutation matrices preserves the height
 * of the symmetric lift, so single-prime candidates come in W-orbits
 * (generically 48 = 24 effective row symmetries x 2 global sign; -I acts
 * trivially on quartics).  Enumerating coset representatives:
 *   sigma acts on parameters by r0 -> proj(r0 sigma) and, for the row-0
 *   normalization scalar lambda, (r1,r2) -> lambda^{-1} (r1 sigma, r2 sigma)
 *   (scaling the whole matrix by lambda^{-1} rescales the form by lambda^4,
 *   absorbed by the l-sweep).  Restrict r0 to W-orbit reps on P^2 and r1 to
 *   stabilizer-canonical vectors; r2 stays free (residual duplication for
 *   nontrivial (r0,r1) stabilizers is sound).  Global sign: l <= (p-1)/2.
 * Activate by setting orbit_wsym (+ orbit_lhalf) around the OUTER stream
 * only -- inner lists and sieve bitmaps must stay complete. */
typedef struct {
    uint32_t p,np2; uint64_t p3w;
    uint8_t *r0ok;                 /* [np2] canonical rep flags */
    uint64_t *r1ok;                /* [np2][p3w] canonical-r1 bitmaps */
} wsym_t;
static const int WSYM_PERM[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
static inline void wsym_apply(const uint32_t r[3],int pi,int sm,uint32_t p,uint32_t o[3]){
    for(int j=0;j<3;j++){ uint32_t v=r[WSYM_PERM[pi][j]];
        o[j]=((sm>>j)&1)?(v?p-v:0):v; }
}
static inline uint32_t wsym_r0enc(const uint32_t r[3],const field_t*F){
    uint32_t p=F->p,u[3]; int k=r[0]?0:(r[1]?1:2);
    uint32_t inv=fp_inv(r[k],F);
    for(int i=0;i<3;i++)u[i]=fp_mul(r[i],inv,F);
    if(u[0]==1)return u[1]*p+u[2];
    if(u[1]==1)return p*p+u[2];
    return p*p+p;
}
static void wsym_init(wsym_t*W,uint32_t p,const field_t*F){
    W->p=p; W->np2=p*p+p+1;
    uint64_t p3=(uint64_t)p*p*p; W->p3w=(p3+63)/64;
    W->r0ok=calloc(W->np2,1);
    W->r1ok=calloc((size_t)W->np2*W->p3w,8);
    uint64_t nr0=0,nr1=0;
    for(uint32_t i=0;i<W->np2;i++){
        uint32_t r[3]; orbit_r0(i,p,r);
        uint32_t mn=UINT32_MAX;
        for(int pi=0;pi<6;pi++)for(int sm=0;sm<8;sm++){
            uint32_t o[3]; wsym_apply(r,pi,sm,p,o);
            uint32_t e=wsym_r0enc(o,F); if(e<mn)mn=e;
        }
        if(mn!=i)continue;
        W->r0ok[i]=1; nr0++;
        /* stabilizer elements (pi,sm,lambda): r sigma = lambda r exactly */
        int spi[48],ssm[48]; uint32_t sli[48]; int ns=0;
        for(int pi=0;pi<6;pi++)for(int sm=0;sm<8;sm++){
            uint32_t o[3]; wsym_apply(r,pi,sm,p,o);
            if(wsym_r0enc(o,F)!=i)continue;
            int k=r[0]?0:(r[1]?1:2);
            uint32_t lam=fp_mul(o[k],fp_inv(r[k],F),F);
            spi[ns]=pi; ssm[ns]=sm; sli[ns]=fp_inv(lam,F); ns++;
        }
        uint64_t*row=W->r1ok+(size_t)i*W->p3w;
        if(ns<=2){ memset(row,0xFF,W->p3w*8); nr1+=p3; continue; }  /* only +-id */
        for(uint64_t j=0;j<p3;j++){
            uint32_t v[3]={(uint32_t)(j/((uint64_t)p*p)),(uint32_t)((j/p)%p),(uint32_t)(j%p)};
            uint64_t mn1=UINT64_MAX;
            for(int s=0;s<ns;s++){
                uint32_t o[3]; wsym_apply(v,spi[s],ssm[s],p,o);
                for(int q=0;q<3;q++)o[q]=fp_mul(o[q],sli[s],F);
                uint64_t e=((uint64_t)o[0]*p+o[1])*p+o[2];
                if(e<mn1)mn1=e;
            }
            if(mn1==j){ row[j>>6]|=1ull<<(j&63); nr1++; }
        }
    }
    fprintf(stderr,"  wsym p=%u: %llu canonical r0 of %u; r1 kept %.4f%%\n",
        p,(unsigned long long)nr0,W->np2,
        100.0*nr1/((double)W->np2*p*p*p));
}
static void wsym_free(wsym_t*W){ free(W->r0ok); free(W->r1ok); W->r0ok=NULL; W->r1ok=NULL; }
static const wsym_t*orbit_wsym=NULL;   /* set around the OUTER stream only */
static int orbit_lhalf=0;

static uint64_t orbit_run(const uint32_t g[15],const field_t*F,uint64_t lo,uint64_t hi,
                          orbit_cb cb,void*ctx){
    const uint32_t p=F->p; const uint64_t p3=(uint64_t)p*p*p;
    uint64_t emitted=0;
    uint32_t (*buf)[16]=malloc(sizeof(uint32_t[16])*p*(p-1));
    /* per-(r0,r1) tensor: T[k][i][j] is a 15-vector; valid for i+j+k<=4 */
    uint32_t T[5][5][5][15];
    uint32_t P0[5][15],P1[5][15],S[5][15];     /* L0^a, L1^b, S_c */
    uint32_t r0[3],r1[3],M0[3][3],M1[3][3];
    uint32_t prevr0=UINT32_MAX; uint64_t prevr1=UINT64_MAX;
    const uint32_t one=1%p;

    for(uint64_t pair=lo;pair<hi;pair++){
        uint32_t r0i=(uint32_t)(pair/p3); uint64_t r1raw=pair%p3;
        if(orbit_wsym){                       /* signed-permutation reduction */
            if(!orbit_wsym->r0ok[r0i])continue;
            const uint64_t*wrow=orbit_wsym->r1ok+(size_t)r0i*orbit_wsym->p3w;
            if(!((wrow[r1raw>>6]>>(r1raw&63))&1))continue;
        }
        orbit_r0(r0i,p,r0);
        r1[0]=(uint32_t)(r1raw/((uint64_t)p*p)); r1[1]=(uint32_t)((r1raw/p)%p); r1[2]=(uint32_t)(r1raw%p);
        /* skip r1 in span(r0): r1 == c*r0 with c = r1[k0], k0 = leading index of r0 */
        { int k0 = r0[0]?0:(r0[1]?1:2); uint32_t c=r1[k0]; int dep=1;
          for(int i=0;i<3;i++) if(r1[i]!=fp_mul(c,r0[i],F)){dep=0;break;}
          if(dep) continue; }
        /* ---- build T tensor for this (r0,r1) (skip if unchanged r0) ---- */
        if(r0i!=prevr0||r1raw!=prevr1){
            prevr0=r0i; prevr1=r1raw;
            memset(P0[0],0,sizeof P0[0]); P0[0][0]=one;
            memset(P1[0],0,sizeof P1[0]); P1[0][0]=one;
            P0[1][0]=r0[0];P0[1][1]=r0[1];P0[1][2]=r0[2];
            P1[1][0]=r1[0];P1[1][1]=r1[1];P1[1][2]=r1[2];
            for(int a=2;a<=4;a++){ gl_formmul(P0[a],P0[a-1],P0[1],a-1,1,F);
                                   gl_formmul(P1[a],P1[a-1],P1[1],a-1,1,F); }
            for(int c=0;c<=4;c++) memset(S[c],0,sizeof(uint32_t)*GL_MC[4-c]);
            for(int j=0;j<15;j++){ if(!g[j])continue;
                int a=QMON[j][0],b=QMON[j][1],c=QMON[j][2];
                uint32_t tmp[15]; gl_formmul(tmp,P0[a],P1[b],a,b,F);   /* degree a+b = 4-c */
                for(int m=0;m<GL_MC[4-c];m++) S[c][m]=fp_add(S[c][m],fp_mul(g[j],tmp[m],F),p);
            }
            memset(T,0,sizeof T);
            for(int c=0;c<=4;c++){
                for(int i=0;i<=c;i++)for(int j2=0;j2+i<=c;j2++){ int k=c-i-j2;
                    /* multinomial c!/(i! j2! k!) mod p */
                    static const int FACT[5]={1,1,2,6,24};
                    uint32_t mn=(uint32_t)(FACT[c]/(FACT[i]*FACT[j2]*FACT[k]))%p;
                    if(!mn)continue;
                    for(int m=0;m<GL_MC[4-c];m++){ if(!S[c][m])continue;
                        int al,be; gl_mdec(m,4-c,&al,&be); int ga=4-c-al-be;
                        int tgt=gl_midx(al+i,be+j2,4); (void)ga;
                        T[k][i][j2][tgt]=fp_add(T[k][i][j2][tgt],fp_mul(mn,S[c][m],F),p);
                    }
                }
            }
            for(int i=0;i<3;i++){ M0[0][i]=r0[i]; M0[1][i]=r1[i]; M1[0][i]=r0[i]; M1[1][i]=r1[i]; }
        }
        /* ---- (u,v) loop; t innermost with difference stepping ---- */
        for(uint32_t u=0;u<p;u++)for(uint32_t v=0;v<p;v++){
            /* det(M(t)) = d0 + t*dslope (linear in t): evaluate at t=0,1 */
            M0[2][0]=u;M0[2][1]=v;M0[2][2]=0; M1[2][0]=u;M1[2][1]=v;M1[2][2]=one;
            uint32_t d0=gl_mat3_det(M0,F), d1=gl_mat3_det(M1,F);
            uint32_t ds=orb_sub(d1,d0,p);
            uint32_t tbad=p;                       /* p = no bad t */
            if(ds==0){ if(d0==0) continue;          /* whole line in span: skip (u,v) */ }
            else tbad=fp_mul(orb_sub(0,d0,p),fp_inv(ds,F),F);
            /* E_k = sum_{i,j} u^i v^j T[k][i][j]   (k = t-exponent) */
            uint32_t up[5],vp[5]; up[0]=one;vp[0]=one;
            for(int i=1;i<5;i++){ up[i]=fp_mul(up[i-1],u,F); vp[i]=fp_mul(vp[i-1],v,F); }
            uint32_t E[5][15];
            for(int k=0;k<5;k++){ memset(E[k],0,sizeof E[k]);
                for(int i=0;i+k<5;i++)for(int j2=0;i+j2+k<5;j2++){
                    uint32_t s=fp_mul(up[i],vp[j2],F); if(!s)continue;
                    const uint32_t*Tv=T[k][i][j2];
                    for(int m=0;m<15;m++) if(Tv[m]) E[k][m]=fp_add(E[k][m],fp_mul(s,Tv[m],F),p);
                }
            }
            /* values H_m = h(t=m), m=0..4 (Horner), then forward differences */
            uint32_t D[5][15];
            for(int m=0;m<5;m++){ uint32_t mm=(uint32_t)m%p;
                for(int q2=0;q2<15;q2++){ uint32_t s=E[4][q2];
                    s=orb_add(fp_mul(s,mm,F),E[3][q2],p);
                    s=orb_add(fp_mul(s,mm,F),E[2][q2],p);
                    s=orb_add(fp_mul(s,mm,F),E[1][q2],p);
                    s=orb_add(fp_mul(s,mm,F),E[0][q2],p);
                    D[m][q2]=s; } }
            for(int r=1;r<5;r++) for(int m=4;m>=r;m--)
                for(int q2=0;q2<15;q2++) D[m][q2]=orb_sub(D[m][q2],D[m-1][q2],p);
            /* now D[0]=h(0), D[r]=Delta^r h(0); step: D0+=D1; D1+=D2; D2+=D3; D3+=D4 */
            int nb=0;
            uint32_t lmax=orbit_lhalf?(p-1)/2:(p-1);
            for(uint32_t t=0;t<p;t++){
                if(t!=tbad){
                    uint32_t *h=D[0];
                    uint32_t w[16]; for(int q2=0;q2<15;q2++)w[q2]=h[q2]; w[15]=0;
                    for(uint32_t l=1;l<=lmax;l++){
                        uint32_t *o=buf[nb++];
                        for(int q2=0;q2<15;q2++)o[q2]=w[q2];
                        o[15]=0;
                        if(l<lmax) for(int q2=0;q2<15;q2++) w[q2]=orb_add(w[q2],h[q2],p);
                    }
                }
                if(t+1<p){
                    for(int q2=0;q2<15;q2++){
                        D[0][q2]=orb_add(D[0][q2],D[1][q2],p);
                        D[1][q2]=orb_add(D[1][q2],D[2][q2],p);
                        D[2][q2]=orb_add(D[2][q2],D[3][q2],p);
                        D[3][q2]=orb_add(D[3][q2],D[4][q2],p);
                    }
                }
            }
            if(nb){ cb((const uint32_t(*)[16])buf,nb,ctx); emitted+=(uint64_t)nb; }
        }
    }
    free(buf);
    return emitted;
}

/* ---------------- stored list (inner-orbit traversal lists) ----------------
 * 64-byte stride, 64-byte aligned: one element = one aligned zmm load. */
typedef struct { uint32_t (*v)[16]; uint64_t n,cap; } olist_t;
static void olist_cb(const uint32_t (*forms)[16],int n,void*ctx){
    olist_t*L=ctx; memcpy(L->v+L->n,forms,sizeof(uint32_t[16])*(size_t)n); L->n+=(uint64_t)n;
}
/* enumerate U(g) into a fresh list (cap = |GL3|; duplicates iff |Aut|>1) */
static olist_t orbit_store(const uint32_t g[15],const field_t*F){
    olist_t L; L.cap=orbit_gl3(F->p); L.n=0;
    L.v=aligned_alloc(64,sizeof(uint32_t[16])*L.cap);
    orbit_run(g,F,0,orbit_pairs(F->p),olist_cb,&L);
    return L;
}

/* ---------------- packing (p<=13: 4 bits/coeff -> 60-bit key) ---------------- */
static inline uint64_t orbit_pack(const uint32_t f[15]){
    uint64_t k=0; for(int i=14;i>=0;i--) k=(k<<4)|(uint64_t)f[i]; return k;
}
/* sort + dedup a stored list in place (p<=13; packed-key order, lossless unpack).
 * Removes the |Aut_PGL|>1 duplicate emissions; any traversal order is valid. */
static int olist_cmp_u64(const void*a,const void*b){
    uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b; return x<y?-1:(x>y?1:0); }
static uint64_t olist_dedup(olist_t*L,uint32_t p){
    if(p>13||L->n==0) return L->n;
    uint64_t*k=malloc(sizeof(uint64_t)*L->n);
    for(uint64_t i=0;i<L->n;i++) k[i]=orbit_pack(L->v[i]);
    qsort(k,L->n,sizeof(uint64_t),olist_cmp_u64);
    uint64_t m=0;
    for(uint64_t i=0;i<L->n;i++){
        if(i&&k[i]==k[i-1])continue;
        uint64_t key=k[i];
        for(int q=0;q<15;q++){ L->v[m][q]=(uint32_t)(key&15); key>>=4; }
        L->v[m][15]=0; m++;
    }
    free(k); L->n=m; return m;
}

/* ---------------- sieve, p>=5: blocked Bloom (1 cache line/query) + exact hash ---- */
typedef struct {
    uint64_t *bl;  uint64_t bllines;   /* Bloom: bllines 64-byte lines (pow2) */
    uint64_t *tab; uint64_t mask,n;    /* open-addressing exact set (pow2), empty=UINT64_MAX */
    uint32_t p;
} osv_t;
static inline uint64_t osv_mix(uint64_t x){    /* splitmix64 finalizer */
    x+=0x9e3779b97f4a7c15ull; x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull; return x^(x>>31);
}
static void osv_init(osv_t*s,uint32_t p,uint64_t expect){
    s->p=p;
    uint64_t lines=64; while(lines*512 < expect*16) lines<<=1;    /* ~16 bits/key */
    uint64_t cap=64; while(cap < 2*expect) cap<<=1;
    /* GUARD: a raw orbit-set sieve materializes EVERY form of every compatible class
     * (~orbit_gl3(p)*nreps).  For p>=7 with many classes this explodes -- e.g. ~1.7e10
     * forms at p=7 wants a 256GB table -- which used to OOM-segfault inside the malloc
     * below.  Such primes must use the p^9 NORMALIZED sieve instead; abort cleanly here
     * rather than crash (soundness: a crash mid-sweep reads as an opaque ERROR). */
    uint64_t bytes = cap*8 + lines*64;
    if(bytes > (1ull<<35)){   /* > 32 GB: infeasible raw sieve */
        fprintf(stderr,"osv_init: p=%u expect=%llu needs %.0f GB (cap=%llu) -- infeasible; raw "
            "orbit-set sieves are only sane for p<=5, use the normalized sieve for p>=7\n",
            p,(unsigned long long)expect,bytes/1e9,(unsigned long long)cap);
        exit(2);
    }
    s->bllines=lines; s->bl=calloc(lines*8,sizeof(uint64_t));
    s->mask=cap-1; s->n=0; s->tab=malloc(sizeof(uint64_t)*cap);
    if(!s->bl||!s->tab){ fprintf(stderr,"osv_init: OOM at p=%u (%.1f GB)\n",p,bytes/1e9); exit(2); }
    memset(s->tab,0xff,sizeof(uint64_t)*cap);
}
static void osv_free(osv_t*s){ free(s->bl); free(s->tab); }
/* 4 bit positions inside one 512-bit line, line chosen by high bits */
static inline void osv_bloomset(osv_t*s,uint64_t h){
    uint64_t*line=s->bl+8*((h>>36)&(s->bllines-1));
    line[(h>>0)&7] |= 1ull<<((h>>3)&63);
    line[(h>>9)&7] |= 1ull<<((h>>12)&63);
    line[(h>>18)&7]|= 1ull<<((h>>21)&63);
    line[(h>>27)&7]|= 1ull<<((h>>30)&63);
}
static inline int osv_bloomtest(const osv_t*s,uint64_t h){
    const uint64_t*line=s->bl+8*((h>>36)&(s->bllines-1));
    return ((line[(h>>0)&7] >>((h>>3)&63))&1) & ((line[(h>>9)&7] >>((h>>12)&63))&1)
         & ((line[(h>>18)&7]>>((h>>21)&63))&1) & ((line[(h>>27)&7]>>((h>>30)&63))&1);
}
/* returns 1 if key was new */
static int osv_add(osv_t*s,uint64_t key){
    uint64_t h=osv_mix(key); osv_bloomset(s,h);
    uint64_t i=h&s->mask;
    while(s->tab[i]!=UINT64_MAX){ if(s->tab[i]==key)return 0; i=(i+1)&s->mask; }
    s->tab[i]=key; s->n++; return 1;
}
/* exact membership: Bloom prefilter (1 line), then hash confirm on maybe */
static inline int osv_test(const osv_t*s,uint64_t key){
    uint64_t h=osv_mix(key);
    if(!osv_bloomtest(s,h)) return 0;
    uint64_t i=h&s->mask;
    while(s->tab[i]!=UINT64_MAX){ if(s->tab[i]==key)return 1; i=(i+1)&s->mask; }
    return 0;
}
static inline int osv_test_form(const osv_t*s,const uint32_t f[15]){ return osv_test(s,orbit_pack(f)); }
/* sieve-building callback */
static void osv_cb(const uint32_t (*forms)[16],int n,void*ctx){
    osv_t*s=ctx; for(int i=0;i<n;i++) osv_add(s,orbit_pack(forms[i]));
}

/* ---------------- sieve, p<=3: flat bitmap over p^15 forms ---------------- */
#include <sys/mman.h>
typedef struct { uint64_t *bits; uint64_t nbits; uint32_t p; } obm_t;
static void obm_init(obm_t*b,uint32_t p){
    b->p=p; b->nbits=1; for(int i=0;i<15;i++)b->nbits*=p;
    size_t sz=((b->nbits+63)/64)*sizeof(uint64_t);
    /* 2MB-aligned + MADV_HUGEPAGE: the bitmap is probed at random (e.g. 3.8GB
     * at p_sv=5) -- without huge pages every probe pays a 4K page walk */
    size_t asz=(sz+(2u<<20)-1)&~(size_t)((2u<<20)-1);
    b->bits=aligned_alloc(2u<<20,asz);
    madvise(b->bits,asz,MADV_HUGEPAGE);
    /* parallel zero-fill: pre-faults the 3.8GB (p=5) across all cores instead
     * of one thread serializing the page faults during startup */
    uint64_t w=asz/sizeof(uint64_t);
    #pragma omp parallel for schedule(static)
    for(uint64_t i=0;i<w;i++) b->bits[i]=0;
}
static void obm_free(obm_t*b){ free(b->bits); }
static inline uint64_t obm_index(const uint32_t f[15],uint32_t p){
    uint64_t x=0; for(int i=14;i>=0;i--) x=x*p+f[i]; return x;
}
static inline void obm_set(obm_t*b,const uint32_t f[15]){
    uint64_t x=obm_index(f,b->p); b->bits[x>>6]|=1ull<<(x&63);
}
static inline int obm_test(const obm_t*b,const uint32_t f[15]){
    uint64_t x=obm_index(f,b->p); return (int)((b->bits[x>>6]>>(x&63))&1);
}
static void obm_cb(const uint32_t (*forms)[16],int n,void*ctx){
    obm_t*b=ctx; for(int i=0;i<n;i++) obm_set(b,forms[i]);
}
/* atomic bit-OR: the set is the order-independent UNION of all orbit forms,
 * so a relaxed atomic OR lets many threads fill one shared bitmap with an
 * identical result.  Used by obm_fill_parallel. */
static void obm_cb_atomic(const uint32_t (*forms)[16],int n,void*ctx){
    obm_t*b=ctx;
    for(int i=0;i<n;i++){ uint64_t x=obm_index(forms[i],b->p);
        __atomic_fetch_or(&b->bits[x>>6],1ull<<(x&63),__ATOMIC_RELAXED); }
}
/* parallel fill: split the (rep, pair-chunk) space across threads so the
 * O(10s) single-threaded 3.8GB sieve-5 build (and sieve-3) saturates all
 * cores -- killing the startup window in which the other cores sit idle.
 * Output is byte-identical to a serial obm_cb fill (union is order-free). */
static void obm_fill_parallel(obm_t*b,uint32_t (*reps)[16],uint64_t nr,const field_t*F){
    uint64_t tot=orbit_pairs(F->p);
    uint64_t CH=tot<4096?(tot<256?16:256):4096;   /* chunk so rep*nchunks >> cores */
    uint64_t nch=(tot+CH-1)/CH;
    #pragma omp parallel for collapse(2) schedule(dynamic,1)
    for(uint64_t r=0;r<nr;r++)
        for(uint64_t c=0;c<nch;c++){
            uint64_t lo=c*CH,hi=lo+CH; if(hi>tot)hi=tot;
            orbit_run(reps[r],F,lo,hi,obm_cb_atomic,b);
        }
}
static uint64_t obm_popcount(const obm_t*b){
    uint64_t c=0,w=(b->nbits+63)/64; for(uint64_t i=0;i<w;i++)c+=(uint64_t)__builtin_popcountll(b->bits[i]); return c;
}
#endif /* ORBIT_H */

