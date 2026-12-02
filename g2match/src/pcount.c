/* pcount.c - fast PER-CURVE point counting #X(Fp), #X(Fp^3) for smooth plane
 * quartics, p up to ~73, by the transform->cubic-in-x->cubic-root-table method
 * (the same idea as count_quartic_fp2_u16, which we reuse for #X(Fp^2)).
 *
 * Field-general cubic root counting (NOT the F_{p^2}-specialized count_cubic_at):
 * over F_p / F_{p^3}, -3 and other F_p elements are not automatically squares,
 * so we use the general formulas and validate against brute force.
 *
 * Build (see Makefile target): needs qfields.h, quartic.h + count_quartic_fp2_u16.
 */
#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "qfields.h"
#include "quartic.h"
#include "mpzpolyutil.h"
#include "b32.h"
#if SIMD512_AVX512
#include "quartic_simd.h"   /* simd_base_t, vmod_p */
#endif

/* ---------------- extra F_{p^3} helpers (qfields.h has add/sub/mul/scal) ---------------- */
static fp3 fp3_one(const field_t*F){ return fp3_mk(1%F->p,0,0); }
static fp3 fp3_pow(fp3 x,uint64_t e,const field_t*F){ fp3 r=fp3_one(F); while(e){ if(e&1)r=fp3_mulf(r,x,F); x=fp3_mulf(x,x,F); e>>=1;} return r; }
static fp3 fp3_inv(fp3 x,const field_t*F){ uint64_t q=(uint64_t)F->p*F->p*F->p; return fp3_pow(x,q-2,F); }
static fp3 fp3_neg(fp3 x,const field_t*F){ return fp3_mk(fp_neg(x.a0,F->p),fp_neg(x.a1,F->p),fp_neg(x.a2,F->p)); }
static inline uint32_t fp3enc(fp3 x,uint32_t p){ return x.a0 + x.a1*p + x.a2*p*p; }

/* ---------------- per-prime data ---------------- */
typedef struct {
    field_t F; uint32_t p;
    uint8_t *issq;    /* size p   : issq[a]=1 iff a is a square in Fp (issq[0]=1)        */
    uint8_t *cub1;    /* size p   : #roots in Fp of generic depressed cubic by gamma     */
    uint8_t *issq3;   /* size p^3 : squareness in Fp^3 (enc index)                       */
    uint8_t *cub3;    /* size p^3 : #roots in Fp^3 of generic depressed cubic by gamma   */
    fp3 wp, w2p;      /* w^p, w^{2p}: Frobenius images of the F_{p^3} basis              */
    uint32_t *finv;   /* size p   : finv[a] = a^{-1} mod p (finv[0]=0), for SIMD gather  */
    uint16_t finv16[96];/* finv as uint16 (padded) for VPERMI2W/VPERMW norm-inverse lookup */
    uint8_t *cubf1;   /* p==3 only, size 27   : #roots in F_3  of monic x^3+ax^2+bx+c   */
    uint8_t *cubf3;   /* p==3 only, size 27^3 : #roots in F_27 of monic x^3+ax^2+bx+c   */
} pcd_t;

/* F_{p^3} Frobenius x -> x^p (Fp-linear: fixes Fp, maps w->w^p, w^2->w^{2p}) */
static inline fp3 fp3_frob(fp3 x,const pcd_t*pd){
    const field_t*F=&pd->F;
    fp3 r=fp3_mk(x.a0,0,0);
    r=fp3_addf(r,fp3_scal(pd->wp,x.a1,F),F);
    r=fp3_addf(r,fp3_scal(pd->w2p,x.a2,F),F);
    return r;
}
/* fast inverse: a^{-1} = a^{p+p^2} / N(a), N(a)=a*a^p*a^{p^2} in Fp */
static inline fp3 fp3_inv_fast(fp3 x,const pcd_t*pd){
    const field_t*F=&pd->F;
    fp3 xp=fp3_frob(x,pd), xpp=fp3_frob(xp,pd);
    fp3 t=fp3_mulf(xp,xpp,F);          /* a^{p+p^2} */
    fp3 N=fp3_mulf(x,t,F);             /* norm, lies in Fp (N.a1=N.a2=0) */
    return fp3_scal(t,fp_inv(N.a0,F),F);
}

/* ---- cubic root count over Fp ----
 * #roots in Fp of c3 x^3 + c2 x^2 + c1 x + c0.  Generic case via cub1[gamma]. */
static int count_cubic_fp(uint32_t c3,uint32_t c2,uint32_t c1,uint32_t c0,const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p;
    if(c3==0){
        if(c2==0){ if(c1==0) return c0==0?(int)p:0; return 1; }
        uint32_t disc=fp_sub(fp_mul(c1,c1,F),fp_mul(fp_mul(4%p,c2,F),c0,F),p);
        if(disc==0)return 1; return pd->issq[disc]?2:0;
    }
    if(p==3){   /* char 3: the depression x -> x - c2/(3 c3) does not exist; the
                   gamma = Bt^2/(27 At^3) classification divides by 27 == 0.
                   Use the full monic-cubic table instead. */
        uint32_t i=fp_inv(c3,F);
        uint32_t a=fp_mul(c2,i,F),b=fp_mul(c1,i,F),c=fp_mul(c0,i,F);
        return pd->cubf1[(a*3u+b)*3u+c];
    }
    uint32_t At=fp_sub(fp_mul(fp_mul(3%p,c1,F),c3,F),fp_mul(c2,c2,F),p);
    uint32_t c2sq=fp_mul(c2,c2,F);
    uint32_t Bt=fp_add(fp_mul(2%p,fp_mul(c2sq,c2,F),F),
                       fp_sub(fp_mul(27%p,fp_mul(c0,fp_mul(c3,c3,F),F),F),
                              fp_mul(9%p,fp_mul(fp_mul(c1,c2,F),c3,F),F),p),p);
    if(At==0){
        if(Bt==0)return 1;
        if((p-1)%3!=0)return 1;                 /* cubing is a bijection */
        uint32_t nb=fp_neg(Bt,p);
        return fp_pow(nb,(p-1)/3,F)==1?3:0;
    }
    if(Bt==0){ uint32_t m3=fp_neg(fp_mul(3%p,At,F),p); return pd->issq[m3]?3:1; }
    uint32_t At3=fp_mul(fp_mul(At,At,F),At,F);
    uint32_t denom=fp_mul(27%p,At3,F);
    uint32_t gamma=fp_mul(fp_mul(Bt,Bt,F),fp_inv(denom,F),F);
    return pd->cub1[gamma];
}

/* ---- cubic root count over Fp^3 ---- */
static int count_cubic_fp3(fp3 c3,fp3 c2,fp3 c1,fp3 c0,const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p; uint64_t q=(uint64_t)p*p*p;
    if(fp3_iszero(c3)){
        if(fp3_iszero(c2)){ if(fp3_iszero(c1)) return fp3_iszero(c0)?(int)(p*p*p):0; return 1; }
        fp3 disc=fp3_subf(fp3_mulf(c1,c1,F),fp3_scal(fp3_mulf(c2,c0,F),4%p,F),F);
        if(fp3_iszero(disc))return 1; return pd->issq3[fp3enc(disc,p)]?2:0;
    }
    if(p==3){   /* char 3: no depression; full monic table over F_27 */
        fp3 i=fp3_inv_fast(c3,pd);
        fp3 a=fp3_mulf(c2,i,F),b=fp3_mulf(c1,i,F),c=fp3_mulf(c0,i,F);
        return pd->cubf3[((uint64_t)fp3enc(a,p)*27u+fp3enc(b,p))*27u+fp3enc(c,p)];
    }
    fp3 At=fp3_subf(fp3_scal(fp3_mulf(c1,c3,F),3%p,F),fp3_mulf(c2,c2,F),F);
    fp3 c2sq=fp3_mulf(c2,c2,F);
    fp3 Bt=fp3_addf(fp3_scal(fp3_mulf(c2sq,c2,F),2%p,F),
                    fp3_subf(fp3_scal(fp3_mulf(c0,fp3_mulf(c3,c3,F),F),27%p,F),
                             fp3_scal(fp3_mulf(fp3_mulf(c1,c2,F),c3,F),9%p,F),F),F);
    if(fp3_iszero(At)){
        if(fp3_iszero(Bt))return 1;
        if((q-1)%3!=0)return 1;
        fp3 nb=fp3_neg(Bt,F);
        return fp3_iszero(fp3_subf(fp3_pow(nb,(q-1)/3,F),fp3_one(F),F))?3:0;
    }
    if(fp3_iszero(Bt)){ fp3 m3=fp3_neg(fp3_scal(At,3%p,F),F); return pd->issq3[fp3enc(m3,p)]?3:1; }
    fp3 At3=fp3_mulf(fp3_mulf(At,At,F),At,F);
    fp3 denom=fp3_scal(At3,27%p,F);
    fp3 gamma=fp3_mulf(fp3_mulf(Bt,Bt,F),fp3_inv_fast(denom,pd),F);
    return pd->cub3[fp3enc(gamma,p)];
}

/* ---- table builders ---- */
/* #roots in Fp of x^3+Ax+B by brute (table build only) */
static int rootcount_monic_fp(uint32_t A,uint32_t B,const field_t*F){ uint32_t p=F->p; int c=0;
    for(uint32_t t=0;t<p;t++){ uint32_t v=fp_add(fp_add(fp_mul(fp_mul(t,t,F),t,F),fp_mul(A,t,F),p),B,p); if(v==0)c++; } return c; }

/* poly (deg<=2 over Fp^3) ops mod (x^3+Ax+B); for the Fp^3 cubic table via Frobenius */
typedef struct { fp3 c[3]; } poly3f;
static poly3f p3_mulx(poly3f u,fp3 A,fp3 B,const field_t*F){ /* *x mod (x^3+Ax+B) */
    poly3f r; fp3 hi=u.c[2];
    r.c[0]=fp3_neg(fp3_mulf(hi,B,F),F);
    r.c[1]=fp3_subf(u.c[0],fp3_mulf(hi,A,F),F);
    r.c[2]=u.c[1];
    return r;
}
static poly3f p3_sq(poly3f u,fp3 A,fp3 B,const field_t*F){ /* u^2 mod (x^3+Ax+B) */
    fp3 g0=u.c[0],g1=u.c[1],g2=u.c[2];
    fp3 g0g1=fp3_mulf(g0,g1,F), g1g2=fp3_mulf(g1,g2,F), g0g2=fp3_mulf(g0,g2,F);
    fp3 cst=fp3_subf(fp3_mulf(g0,g0,F),fp3_scal(fp3_mulf(g1g2,B,F),2%F->p,F),F);
    fp3 lin=fp3_subf(fp3_subf(fp3_scal(g0g1,2%F->p,F),fp3_scal(fp3_mulf(g1g2,A,F),2%F->p,F),F),
                     fp3_mulf(fp3_mulf(g2,g2,F),B,F),F);
    fp3 quad=fp3_subf(fp3_addf(fp3_scal(g0g2,2%F->p,F),fp3_mulf(g1,g1,F),F),
                      fp3_mulf(fp3_mulf(g2,g2,F),A,F),F);
    poly3f r; r.c[0]=cst; r.c[1]=lin; r.c[2]=quad; return r;
}
/* #roots in Fp^3 of x^3+Ax+B via disc-square + Frobenius split test */
static int rootcount_monic_fp3(fp3 A,fp3 B,const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p; uint64_t q=(uint64_t)p*p*p;
    fp3 A3=fp3_mulf(fp3_mulf(A,A,F),A,F), B2=fp3_mulf(B,B,F);
    fp3 disc=fp3_subf(fp3_neg(fp3_scal(A3,4%p,F),F),fp3_scal(B2,27%p,F),F);
    if(fp3_iszero(disc)) return fp3_iszero(A)?1:2;
    if(!pd->issq3[fp3enc(disc,p)]) return 1;
    /* disc square: 0 or 3 roots; split iff x^q == x mod (x^3+Ax+B) */
    poly3f r; r.c[0]=fp3_mk(0,0,0); r.c[1]=fp3_one(F); r.c[2]=fp3_mk(0,0,0); /* x */
    int top=63-__builtin_clzll(q);
    for(int b=top-1;b>=0;b--){ r=p3_sq(r,A,B,F); if((q>>b)&1) r=p3_mulx(r,A,B,F); }
    /* r = x^q mod f; compare to x */
    fp3 X1=fp3_one(F); (void)X1;
    int isx = r.c[0].a0==0&&r.c[0].a1==0&&r.c[0].a2==0
           && r.c[1].a0==(1%p)&&r.c[1].a1==0&&r.c[1].a2==0
           && r.c[2].a0==0&&r.c[2].a1==0&&r.c[2].a2==0;
    return isx?3:0;
}

static uint32_t find_nonsquare_fp(const field_t*F){ for(uint32_t a=2;a<F->p;a++) if(!fp_is_sq(a,F))return a; return 0; }

static void pcd_init(pcd_t*pd,uint32_t p,int do_fp3){
    field_init(&pd->F,p); pd->p=p; const field_t*F=&pd->F;
    /* issq (Fp) */
    pd->issq=calloc(p,1); pd->issq[0]=1;
    for(uint32_t a=1;a<p;a++) pd->issq[fp_mul(a,a,F)]=1;
    /* cub1 (Fp) by brute */
    pd->cub1=calloc(p,1);
    uint32_t nsr=find_nonsquare_fp(F);
    for(int which=0;which<2;which++){ uint32_t A=which?nsr:(1%p); if(p==2&&which)break;
        for(uint32_t B=0;B<p;B++){ if(A==0&&B==0)continue;
            uint32_t A3=fp_mul(fp_mul(A,A,F),A,F); if(A3==0)continue;
            /* gamma for x^3+Ax+B equals Bt^2/(27At^3) with At=3A,Bt=27B, i.e. B^2/A^3 */
            uint32_t g=fp_mul(fp_mul(B,B,F),fp_inv(A3,F),F);
            pd->cub1[g]=(uint8_t)rootcount_monic_fp(A,B,F);
        } }
    pd->issq3=NULL; pd->cub3=NULL; pd->cubf1=NULL; pd->cubf3=NULL;
    if(p==3){   /* char 3: full monic-cubic root-count table over F_3 */
        pd->cubf1=calloc(27,1);
        for(uint32_t a=0;a<3;a++)for(uint32_t b=0;b<3;b++)for(uint32_t c=0;c<3;c++){
            int n=0;
            for(uint32_t x=0;x<3;x++){
                uint32_t x2=fp_mul(x,x,F);
                uint32_t v=fp_add(fp_add(fp_add(fp_mul(x2,x,F),fp_mul(a,x2,F),p),fp_mul(b,x,F),p),c,p);
                if(v==0)n++; }
            pd->cubf1[(a*3u+b)*3u+c]=(uint8_t)n; }
    }
    /* Frobenius basis images for fast Fp^3 inverse */
    pd->wp =fp3_pow(fp3_mk(0,1%p,0),p,F);
    pd->w2p=fp3_pow(fp3_mk(0,0,1%p),p,F);
    /* Fp inverse table for SIMD gather (+ uint16 copy for register-permute lookup) */
    pd->finv=malloc(p*sizeof(uint32_t)); pd->finv[0]=0;
    for(uint32_t a=1;a<p;a++) pd->finv[a]=fp_inv(a,F);
    for(uint32_t a=0;a<96;a++) pd->finv16[a]=(a<p)?(uint16_t)pd->finv[a]:0;
    if(do_fp3){
        uint64_t M=(uint64_t)p*p*p;
        pd->issq3=calloc(M+4,1); pd->issq3[0]=1;   /* +4 pad for SIMD 32-bit gather */
        for(uint32_t a0=0;a0<p;a0++)for(uint32_t a1=0;a1<p;a1++)for(uint32_t a2=0;a2<p;a2++){
            fp3 x=fp3_mk(a0,a1,a2); if(fp3_iszero(x))continue; fp3 s=fp3_mulf(x,x,F); pd->issq3[fp3enc(s,p)]=1; }
        pd->cub3=calloc(M+4,1);   /* +4 pad for SIMD 32-bit gather */
        /* nonsquare rep in Fp3 */
        fp3 nsr3=fp3_mk(0,0,0); for(uint32_t a0=0;a0<p&&fp3_iszero(nsr3);a0++)for(uint32_t a1=0;a1<p&&fp3_iszero(nsr3);a1++)for(uint32_t a2=0;a2<p;a2++){ fp3 x=fp3_mk(a0,a1,a2); if(fp3_iszero(x))continue; if(!pd->issq3[fp3enc(x,p)]){nsr3=x;break;} }
        for(int which=0;which<2;which++){ fp3 A=which?nsr3:fp3_one(F);
            for(uint32_t b0=0;b0<p;b0++)for(uint32_t b1=0;b1<p;b1++)for(uint32_t b2=0;b2<p;b2++){
                fp3 B=fp3_mk(b0,b1,b2); if(fp3_iszero(A)&&fp3_iszero(B))continue;
                fp3 A3=fp3_mulf(fp3_mulf(A,A,F),A,F); if(fp3_iszero(A3))continue;
                fp3 g=fp3_mulf(fp3_mulf(B,B,F),fp3_inv_fast(A3,pd),F);  /* gamma = B^2/A^3 */
                pd->cub3[fp3enc(g,p)]=(uint8_t)rootcount_monic_fp3(A,B,pd);
            } }
        if(p==3){   /* char 3: full monic-cubic root-count table over F_27 */
            pd->cubf3=calloc(27u*27u*27u,1);
            for(uint32_t ia=0;ia<27;ia++)for(uint32_t ib=0;ib<27;ib++)for(uint32_t ic=0;ic<27;ic++){
                fp3 a=fp3_mk(ia%3,(ia/3)%3,ia/9),b=fp3_mk(ib%3,(ib/3)%3,ib/9),c=fp3_mk(ic%3,(ic/3)%3,ic/9);
                int n=0;
                for(uint32_t ix=0;ix<27;ix++){ fp3 x=fp3_mk(ix%3,(ix/3)%3,ix/9);
                    fp3 v=fp3_addf(fp3_addf(fp3_addf(fp3_mulf(fp3_mulf(x,x,F),x,F),
                        fp3_mulf(a,fp3_mulf(x,x,F),F),F),fp3_mulf(b,x,F),F),c,F);
                    if(fp3_iszero(v))n++; }
                pd->cubf3[((uint64_t)fp3enc(a,p)*27u+fp3enc(b,p))*27u+fp3enc(c,p)]=(uint8_t)n; }
        }
    }
}
static void pcd_free(pcd_t*pd){ free(pd->issq);free(pd->cub1);free(pd->issq3);free(pd->cub3);free(pd->finv);free(pd->cubf1);free(pd->cubf3); }

/* ---------------- transform (copied/adapted from quartic_u16.c, over Fp) ---------------- */
static const uint8_t MON15[15][3]={{4,0,0},{3,1,0},{3,0,1},{2,2,0},{2,1,1},{2,0,2},{1,3,0},{1,2,1},{1,1,2},{1,0,3},{0,4,0},{0,3,1},{0,2,2},{0,1,3},{0,0,4}};
static const int MON_COUNT[]={1,3,6,10,15};
static inline int mon_idx(int i,int j,int d){ int di=d-i; return di*(di+1)/2+(di-j); }
static void mon_decode(int idx,int d,int*pi,int*pj){ int di=0; while((di+1)*(di+2)/2<=idx)di++; *pi=d-di; int w=idx-di*(di+1)/2; *pj=di-w; }
static void poly_mul(uint32_t*out,const uint32_t*a,const uint32_t*b,int da,int db,const field_t*F){
    int dc=da+db; for(int i=0;i<MON_COUNT[dc];i++)out[i]=0;
    for(int ia=0;ia<MON_COUNT[da];ia++){ if(!a[ia])continue; int i1,j1; mon_decode(ia,da,&i1,&j1);
        for(int ib=0;ib<MON_COUNT[db];ib++){ if(!b[ib])continue; int i2,j2; mon_decode(ib,db,&i2,&j2);
            int ic=mon_idx(i1+i2,j1+j2,dc); out[ic]=fp_add(out[ic],fp_mul(a[ia],b[ib],F),F->p); } }
}
static void transform_f(uint32_t fp[15],const uint32_t f[15],uint32_t M[3][3],const field_t*F){
    uint32_t Xp[5][15]={{0}},Yp[5][15]={{0}},Zp[5][15]={{0}}; Xp[0][0]=Yp[0][0]=Zp[0][0]=1%F->p;
    Xp[1][0]=M[0][0];Xp[1][1]=M[0][1];Xp[1][2]=M[0][2];
    Yp[1][0]=M[1][0];Yp[1][1]=M[1][1];Yp[1][2]=M[1][2];
    Zp[1][0]=M[2][0];Zp[1][1]=M[2][1];Zp[1][2]=M[2][2];
    for(int d=2;d<=4;d++){ poly_mul(Xp[d],Xp[d-1],Xp[1],d-1,1,F); poly_mul(Yp[d],Yp[d-1],Yp[1],d-1,1,F); poly_mul(Zp[d],Zp[d-1],Zp[1],d-1,1,F); }
    uint32_t acc[15]={0},t1[15],t2[15];
    for(int idx=0;idx<15;idx++){ if(!f[idx])continue; int i=MON15[idx][0],j=MON15[idx][1],k=MON15[idx][2];
        poly_mul(t1,Xp[i],Yp[j],i,j,F); poly_mul(t2,t1,Zp[k],i+j,k,F);
        for(int qi=0;qi<15;qi++)acc[qi]=fp_add(acc[qi],fp_mul(f[idx],t2[qi],F),F->p); }
    for(int qi=0;qi<15;qi++)fp[qi]=acc[qi];
}
static int find_fp_point(const uint32_t f[15],const field_t*F,uint32_t pt[3]){
    uint32_t p=F->p;
    for(uint32_t x=0;x<p;x++)for(uint32_t y=0;y<p;y++) if(qeval_fp(f,x,y,1,F)==0){pt[0]=x;pt[1]=y;pt[2]=1;return 1;}
    for(uint32_t x=0;x<p;x++) if(qeval_fp(f,x,1,0,F)==0){pt[0]=x;pt[1]=1;pt[2]=0;return 1;}
    if(qeval_fp(f,1,0,0,F)==0){pt[0]=1;pt[1]=0;pt[2]=0;return 1;}
    return 0;
}
static void make_M_fp(uint32_t M[3][3],uint32_t pt[3],const field_t*F){ uint32_t p=F->p;
    static const uint8_t cands[7][3]={{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,0,1},{0,1,1},{1,1,1}};
    M[0][0]=pt[0];M[1][0]=pt[1];M[2][0]=pt[2];
    for(int i2=0;i2<7;i2++)for(int i3=0;i3<7;i3++){
        M[0][1]=cands[i2][0];M[1][1]=cands[i2][1];M[2][1]=cands[i2][2];
        M[0][2]=cands[i3][0];M[1][2]=cands[i3][1];M[2][2]=cands[i3][2];
        long det=(long)M[0][0]*((long)M[1][1]*M[2][2]-(long)M[1][2]*M[2][1])
                -(long)M[0][1]*((long)M[1][0]*M[2][2]-(long)M[1][2]*M[2][0])
                +(long)M[0][2]*((long)M[1][0]*M[2][1]-(long)M[1][1]*M[2][0]);
        if(det%(long)p)return;
    }
}

/* ---------------- per-curve counts ---------------- */
/* N1 = #X(Fp).  Returns -1 if no Fp point (then #X(Fp)=0 is returned as 0). */
static long pcount_N1(const uint32_t f[15],const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p, pt[3], fp[15], M[3][3];
    if(!find_fp_point(f,F,pt)) return 0;   /* no Fp point => 0 */
    make_M_fp(M,pt,F); transform_f(fp,f,M,F);  /* fp[0]==0 */
    long aff=0;
    for(uint32_t y=0;y<p;y++){
        uint32_t y2=fp_mul(y,y,F),y3=fp_mul(y2,y,F),y4=fp_mul(y2,y2,F);
        uint32_t c3=fp_add(fp_mul(fp[1],y,F),fp[2],p);
        uint32_t c2=fp_add(fp_add(fp_mul(fp[3],y2,F),fp_mul(fp[4],y,F),p),fp[5],p);
        uint32_t c1=fp_add(fp_add(fp_add(fp_mul(fp[6],y3,F),fp_mul(fp[7],y2,F),p),fp_mul(fp[8],y,F),p),fp[9],p);
        uint32_t c0=fp_add(fp_add(fp_add(fp_add(fp_mul(fp[10],y4,F),fp_mul(fp[11],y3,F),p),fp_mul(fp[12],y2,F),p),fp_mul(fp[13],y,F),p),fp[14],p);
        aff+=count_cubic_fp(c3,c2,c1,c0,pd);
    }
    long line=count_cubic_fp(fp[1],fp[3],fp[6],fp[10],pd);
    return aff+line+1;
}
/* N3 = #X(Fp^3).  Uses an Fp transform (curve has Fp coeffs); requires an Fp point. */
static long pcount_N3(const uint32_t f[15],const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p, pt[3], fp[15], M[3][3];
    if(!find_fp_point(f,F,pt)) return brute_N3(f,F);  /* rare (small p only) */
    make_M_fp(M,pt,F); transform_f(fp,f,M,F);
    /* lift fp[] coeffs to Fp^3 constants */
    long aff=0;
    for(uint32_t a0=0;a0<p;a0++)for(uint32_t a1=0;a1<p;a1++)for(uint32_t a2=0;a2<p;a2++){
        fp3 y=fp3_mk(a0,a1,a2);
        fp3 y2=fp3_mulf(y,y,F),y3=fp3_mulf(y2,y,F),y4=fp3_mulf(y2,y2,F);
        fp3 c3=fp3_addf(fp3_scal(y,fp[1],F),fp3_mk(fp[2],0,0),F);
        fp3 c2=fp3_addf(fp3_addf(fp3_scal(y2,fp[3],F),fp3_scal(y,fp[4],F),F),fp3_mk(fp[5],0,0),F);
        fp3 c1=fp3_addf(fp3_addf(fp3_addf(fp3_scal(y3,fp[6],F),fp3_scal(y2,fp[7],F),F),fp3_scal(y,fp[8],F),F),fp3_mk(fp[9],0,0),F);
        fp3 c0=fp3_addf(fp3_addf(fp3_addf(fp3_addf(fp3_scal(y4,fp[10],F),fp3_scal(y3,fp[11],F),F),fp3_scal(y2,fp[12],F),F),fp3_scal(y,fp[13],F),F),fp3_mk(fp[14],0,0),F);
        aff+=count_cubic_fp3(c3,c2,c1,c0,pd);
    }
    long line=count_cubic_fp3(fp3_mk(fp[1],0,0),fp3_mk(fp[3],0,0),fp3_mk(fp[6],0,0),fp3_mk(fp[10],0,0),pd);
    return aff+line+1;
}

/* ================ SIMD #X(Fp^3): 16-wide y0 sweep over Fp^3 ================ */
#if SIMD512_AVX512
typedef struct { __m512i a0,a1,a2; } v3;
static inline __m512i vaddp(__m512i a,__m512i b,__m512i p){ __m512i s=_mm512_add_epi32(a,b); __mmask16 m=_mm512_cmpge_epu32_mask(s,p); return _mm512_mask_sub_epi32(s,m,s,p);}
static inline __m512i vsubp(__m512i a,__m512i b,__m512i p){ __mmask16 m=_mm512_cmplt_epu32_mask(a,b); __m512i s=_mm512_sub_epi32(a,b); return _mm512_mask_add_epi32(s,m,s,p);}
static inline v3 v3_addf(v3 x,v3 y,__m512i p){ return (v3){vaddp(x.a0,y.a0,p),vaddp(x.a1,y.a1,p),vaddp(x.a2,y.a2,p)}; }
static inline v3 v3_subf(v3 x,v3 y,__m512i p){ return (v3){vsubp(x.a0,y.a0,p),vsubp(x.a1,y.a1,p),vsubp(x.a2,y.a2,p)}; }
static inline v3 v3_smul(v3 x,__m512i s,simd_base_t*b){ return (v3){vmod_p(_mm512_mullo_epi32(x.a0,s),b),vmod_p(_mm512_mullo_epi32(x.a1,s),b),vmod_p(_mm512_mullo_epi32(x.a2,s),b)}; }
static inline v3 v3_mul(v3 x,v3 y,simd_base_t*b,__m512i c0,__m512i c1){
    __m512i p0=_mm512_mullo_epi32(x.a0,y.a0);
    __m512i p1=_mm512_add_epi32(_mm512_mullo_epi32(x.a0,y.a1),_mm512_mullo_epi32(x.a1,y.a0));
    __m512i p2=_mm512_add_epi32(_mm512_add_epi32(_mm512_mullo_epi32(x.a0,y.a2),_mm512_mullo_epi32(x.a1,y.a1)),_mm512_mullo_epi32(x.a2,y.a0));
    __m512i p3=_mm512_add_epi32(_mm512_mullo_epi32(x.a1,y.a2),_mm512_mullo_epi32(x.a2,y.a1));
    __m512i p4=_mm512_mullo_epi32(x.a2,y.a2);
    __m512i p3r=vmod_p(p3,b), p4r=vmod_p(p4,b);
    __m512i r0=vmod_p(_mm512_add_epi32(p0,_mm512_mullo_epi32(c0,p3r)),b);
    __m512i r1=vmod_p(_mm512_add_epi32(_mm512_add_epi32(p1,_mm512_mullo_epi32(c1,p3r)),_mm512_mullo_epi32(c0,p4r)),b);
    __m512i r2=vmod_p(_mm512_add_epi32(p2,_mm512_mullo_epi32(c1,p4r)),b);
    return (v3){r0,r1,r2};
}
static inline __mmask16 v3_isz(v3 x){ return _mm512_cmpeq_epi32_mask(x.a0,_mm512_setzero_si512())&_mm512_cmpeq_epi32_mask(x.a1,_mm512_setzero_si512())&_mm512_cmpeq_epi32_mask(x.a2,_mm512_setzero_si512()); }

/* Frobenius x->x^p (Fp-linear): r=(a0,0,0)+a1*wp+a2*w2p, wp/w2p broadcast components */
typedef struct { __m512i wp0,wp1,wp2,w2p0,w2p1,w2p2; } frobc;
static inline v3 v3_frob(v3 x,const frobc*fc,simd_base_t*b){
    __m512i r0=vmod_p(_mm512_add_epi32(x.a0,_mm512_add_epi32(_mm512_mullo_epi32(x.a1,fc->wp0),_mm512_mullo_epi32(x.a2,fc->w2p0))),b);
    __m512i r1=vmod_p(_mm512_add_epi32(_mm512_mullo_epi32(x.a1,fc->wp1),_mm512_mullo_epi32(x.a2,fc->w2p1)),b);
    __m512i r2=vmod_p(_mm512_add_epi32(_mm512_mullo_epi32(x.a1,fc->wp2),_mm512_mullo_epi32(x.a2,fc->w2p2)),b);
    return (v3){r0,r1,r2};
}
/* inverse: a^{-1} = a^{p+p^2}/N(a), N=a*a^p*a^{p^2} in Fp; finv gathered */
static inline v3 v3_inv(v3 x,const frobc*fc,const uint32_t*finv,simd_base_t*b,__m512i c0,__m512i c1){
    v3 xp=v3_frob(x,fc,b), xpp=v3_frob(xp,fc,b);
    v3 t=v3_mul(xp,xpp,b,c0,c1);
    v3 N=v3_mul(x,t,b,c0,c1);                 /* norm in Fp = N.a0 */
    __m512i ninv=_mm512_i32gather_epi32(N.a0,(const int*)finv,4);
    return (v3){vmod_p(_mm512_mullo_epi32(t.a0,ninv),b),vmod_p(_mm512_mullo_epi32(t.a1,ninv),b),vmod_p(_mm512_mullo_epi32(t.a2,ninv),b)};
}

/* Norm-inverse via register permute instead of the finv gather (~17% of N3).
 * The finv table (p entries) is held in registers: mode 1 (p<=64) one VPERMI2W
 * over fA|fB (64 entries); mode 2 (64<p<=96) adds a VPERMW over fC + blend.
 * Indices = the per-lane Fp norm N.a0 (each < p), packed to uint16. */
#if SIMD512_AVX512
static inline __m512i v3_finv_perm(__m512i Na0,__m512i fA,__m512i fB,__m512i fC,int mode){
    __m512i idx=_mm512_castsi256_si512(_mm512_cvtepi32_epi16(Na0));   /* 16 uint16 indices, low lanes */
    __m512i r=_mm512_permutex2var_epi16(fA,idx,fB);                   /* finv[idx & 63] */
    if(mode==2){
        __m512i hi=_mm512_permutexvar_epi16(idx,fC);                  /* finv[64 + (idx & 31)] */
        __mmask32 m=_mm512_cmpge_epu16_mask(idx,_mm512_set1_epi16(64));
        r=_mm512_mask_blend_epi16(m,r,hi);
    }
    return _mm512_cvtepu16_epi32(_mm512_castsi512_si256(r));
}
#endif
static inline v3 v3_inv_p(v3 x,const frobc*fc,__m512i fA,__m512i fB,__m512i fC,int mode,const uint32_t*finv,simd_base_t*b,__m512i c0,__m512i c1){
    v3 xp=v3_frob(x,fc,b), xpp=v3_frob(xp,fc,b);
    v3 t=v3_mul(xp,xpp,b,c0,c1);
    v3 N=v3_mul(x,t,b,c0,c1);
    __m512i ninv;
#if SIMD512_AVX512
    if(mode) ninv=v3_finv_perm(N.a0,fA,fB,fC,mode);
    else
#endif
    { (void)fA;(void)fB;(void)fC;(void)mode; ninv=_mm512_i32gather_epi32(N.a0,(const int*)finv,4); }
    return (v3){vmod_p(_mm512_mullo_epi32(t.a0,ninv),b),vmod_p(_mm512_mullo_epi32(t.a1,ninv),b),vmod_p(_mm512_mullo_epi32(t.a2,ninv),b)};
}

/* SIMD per-curve #X(Fp^3) (p odd, fp^3 gather index < 2^31, i.e. p<=1290). */
static long pcount_N3_simd32(const uint32_t f[15],const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p, pt[3], fp[15], M[3][3];
    if(!find_fp_point(f,F,pt)) return pcount_N3(f,pd);  /* rare: no Fp point */
    make_M_fp(M,pt,F); transform_f(fp,f,M,F);
    simd_base_t B; B.p_vec=_mm512_set1_epi32((int)p); B.r_vec=_mm512_setzero_si512();
    B.pinv32_vec=_mm512_set1_epi32((int)(uint32_t)((((uint64_t)1)<<32)/p));
    B.zero_vec=_mm512_setzero_si512(); B.mask_hi32x64=_mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    simd_base_t*b=&B; __m512i p_vec=B.p_vec, pp=_mm512_set1_epi32((int)(p*p));
    __m512i c0v=_mm512_set1_epi32((int)F->c0), c1v=_mm512_set1_epi32((int)F->c1);
    frobc fc={_mm512_set1_epi32((int)pd->wp.a0),_mm512_set1_epi32((int)pd->wp.a1),_mm512_set1_epi32((int)pd->wp.a2),
              _mm512_set1_epi32((int)pd->w2p.a0),_mm512_set1_epi32((int)pd->w2p.a1),_mm512_set1_epi32((int)pd->w2p.a2)};
    __m512i F1=_mm512_set1_epi32(fp[1]),F2=_mm512_set1_epi32(fp[2]),F3=_mm512_set1_epi32(fp[3]),F4=_mm512_set1_epi32(fp[4]),
            F5=_mm512_set1_epi32(fp[5]),F6=_mm512_set1_epi32(fp[6]),F7=_mm512_set1_epi32(fp[7]),F8=_mm512_set1_epi32(fp[8]),
            F9=_mm512_set1_epi32(fp[9]),F10=_mm512_set1_epi32(fp[10]),F11=_mm512_set1_epi32(fp[11]),F12=_mm512_set1_epi32(fp[12]),
            F13=_mm512_set1_epi32(fp[13]),F14=_mm512_set1_epi32(fp[14]);
    __m512i three=_mm512_set1_epi32(3%p),two=_mm512_set1_epi32(2%p),s27=_mm512_set1_epi32(27%p),s9=_mm512_set1_epi32(9%p);
    __m512i offs=_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0), bytemask=_mm512_set1_epi32(0xFF);
    /* norm-inverse via register permute (finv held in fA|fB|fC); mode by p */
    __m512i fA=_mm512_setzero_si512(),fB=fA,fC=fA; int invmode=0;
#if SIMD512_AVX512
    fA=_mm512_loadu_si512(pd->finv16); fB=_mm512_loadu_si512(pd->finv16+32); fC=_mm512_loadu_si512(pd->finv16+64);
    invmode=(p<=64)?1:(p<=96?2:0);   /* the register finv table holds 96
        entries: p=97 norms reach 96 and MUST take the gather path (mode 0).
        (bug: was unconditionally mode 2 -> wrong inverse whenever a lane's
        denominator norm hit 96, i.e. ~81% of curves at p=97 mis-counted) */
#endif
    long total=0;
    for(uint32_t a2=0;a2<p;a2++)for(uint32_t a1=0;a1<p;a1++){
        for(uint32_t a0=0;a0<p;a0+=16){
            uint32_t lanes=(a0+16<=p)?16:(p-a0); __mmask16 vm=(lanes==16)?0xFFFF:(__mmask16)((1u<<lanes)-1);
            v3 y={_mm512_add_epi32(_mm512_set1_epi32((int)a0),offs),_mm512_set1_epi32((int)a1),_mm512_set1_epi32((int)a2)};
            v3 y2=v3_mul(y,y,b,c0v,c1v), y3=v3_mul(y2,y,b,c0v,c1v), y4=v3_mul(y2,y2,b,c0v,c1v);
            v3 c3=v3_smul(y,F1,b); c3.a0=vaddp(c3.a0,F2,p_vec);
            v3 c2=v3_addf(v3_smul(y2,F3,b),v3_smul(y,F4,b),p_vec); c2.a0=vaddp(c2.a0,F5,p_vec);
            v3 c1=v3_addf(v3_addf(v3_smul(y3,F6,b),v3_smul(y2,F7,b),p_vec),v3_smul(y,F8,b),p_vec); c1.a0=vaddp(c1.a0,F9,p_vec);
            v3 c0=v3_addf(v3_addf(v3_addf(v3_smul(y4,F10,b),v3_smul(y3,F11,b),p_vec),v3_smul(y2,F12,b),p_vec),v3_smul(y,F13,b),p_vec); c0.a0=vaddp(c0.a0,F14,p_vec);
            v3 c1c3=v3_mul(c1,c3,b,c0v,c1v), c2sq=v3_mul(c2,c2,b,c0v,c1v);
            v3 At=v3_subf(v3_smul(c1c3,three,b),c2sq,p_vec);
            v3 c2cu=v3_mul(c2sq,c2,b,c0v,c1v), c3sq=v3_mul(c3,c3,b,c0v,c1v), c0c3sq=v3_mul(c0,c3sq,b,c0v,c1v);
            v3 c1c2=v3_mul(c1,c2,b,c0v,c1v), c1c2c3=v3_mul(c1c2,c3,b,c0v,c1v);
            v3 Bt=v3_subf(v3_addf(v3_smul(c2cu,two,b),v3_smul(c0c3sq,s27,b),p_vec),v3_smul(c1c2c3,s9,b),p_vec);
            __mmask16 special=(v3_isz(c3)|v3_isz(At)|v3_isz(Bt))&vm;
            __mmask16 generic=vm&~special;
            /* generic: gamma = Bt^2/(27 At^3) */
            v3 At3=v3_mul(v3_mul(At,At,b,c0v,c1v),At,b,c0v,c1v);
            v3 denom=v3_smul(At3,s27,b);
            v3 dinv=v3_inv_p(denom,&fc,fA,fB,fC,invmode,pd->finv,b,c0v,c1v);
            v3 gamma=v3_mul(v3_mul(Bt,Bt,b,c0v,c1v),dinv,b,c0v,c1v);
            __m512i idx=_mm512_add_epi32(gamma.a0,_mm512_add_epi32(_mm512_mullo_epi32(gamma.a1,p_vec),_mm512_mullo_epi32(gamma.a2,pp)));
            __m512i raw=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),generic,idx,pd->cub3,1);
            total+=(long)_mm512_reduce_add_epi32(_mm512_and_si512(raw,bytemask));
            if(special){ uint32_t ya0[16]; _mm512_storeu_si512(ya0,y.a0);
                for(int l=0;l<16;l++) if((special>>l)&1){ fp3 yy=fp3_mk(ya0[l]%p,a1,a2);
                    fp3 yy2=fp3_mulf(yy,yy,F),yy3=fp3_mulf(yy2,yy,F),yy4=fp3_mulf(yy2,yy2,F);
                    fp3 d3=fp3_addf(fp3_scal(yy,fp[1],F),fp3_mk(fp[2],0,0),F);
                    fp3 d2=fp3_addf(fp3_addf(fp3_scal(yy2,fp[3],F),fp3_scal(yy,fp[4],F),F),fp3_mk(fp[5],0,0),F);
                    fp3 d1=fp3_addf(fp3_addf(fp3_addf(fp3_scal(yy3,fp[6],F),fp3_scal(yy2,fp[7],F),F),fp3_scal(yy,fp[8],F),F),fp3_mk(fp[9],0,0),F);
                    fp3 d0=fp3_addf(fp3_addf(fp3_addf(fp3_addf(fp3_scal(yy4,fp[10],F),fp3_scal(yy3,fp[11],F),F),fp3_scal(yy2,fp[12],F),F),fp3_scal(yy,fp[13],F),F),fp3_mk(fp[14],0,0),F);
                    total+=count_cubic_fp3(d3,d2,d1,d0,pd); } }
        }
    }
    total+=count_cubic_fp3(fp3_mk(fp[1],0,0),fp3_mk(fp[3],0,0),fp3_mk(fp[6],0,0),fp3_mk(fp[10],0,0),pd);
    return total+1;
}

/* ============ batched-inverse 32-bit SIMD #X(Fp^3) (for p>13) ============
 * VERDICT (measured): this REGRESSES and is NOT used by the dispatcher.  It is gated
 * behind -DPCOUNT_BATCH_INVERSE and kept only for reference/reproducibility (build
 * with that flag, then `pcount 3` for the A/B).  In controlled single-path timing it
 * runs ~5-8% slower than the fused pcount_N3_simd32; it never wins.
 * Why batching the inverse does not pay off, even though the per-tile Fp^3 inverse is
 * ~33% of the kernel: it does not cut multiplies (the Frobenius inverse is already
 * ~3 v3_muls, which the batch merely replaces with ~3 v3_muls), and its two-pass
 * structure defers the cub3 gather into a light backward loop, exposing that gather's
 * latency that the fused kernel hides under each tile's arithmetic; plus the per-tile
 * buffer store/load traffic.  The inverse's gather (~17% of N3) is instead attacked
 * directly and profitably by the register-permute lookup (v3_inv_p, ~1.03x).
 *
 * Identical math to pcount_N3_simd32, but the per-tile Fp^3 inverse is amortized by
 * Montgomery batch inversion across a window of WIN3 tiles:
 *   forward : pre[t]=run; run *= denom_safe[t]      (denom_safe=1 on masked lanes)
 *   once    : invrun = v3_inv(run)                  (ONE true inverse per window)
 *   backward: dinv_t = invrun*pre[t]; invrun *= denom_safe[t]; gamma=Bt^2*dinv_t
 * Each lane is an independent stream; substituting 1 for masked/degenerate lanes
 * keeps run nonzero and yields denom_safe[t]^{-1} locally per tile (telescoping). */
#ifdef PCOUNT_BATCH_INVERSE
#define WIN3 128
static long pcount_N3_simd32_batch(const uint32_t f[15],const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p, pt[3], fp[15], M[3][3];
    if(!find_fp_point(f,F,pt)) return pcount_N3(f,pd);
    make_M_fp(M,pt,F); transform_f(fp,f,M,F);
    simd_base_t B; B.p_vec=_mm512_set1_epi32((int)p); B.r_vec=_mm512_setzero_si512();
    B.pinv32_vec=_mm512_set1_epi32((int)(uint32_t)((((uint64_t)1)<<32)/p));
    B.zero_vec=_mm512_setzero_si512(); B.mask_hi32x64=_mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    simd_base_t*b=&B; __m512i p_vec=B.p_vec, pp=_mm512_set1_epi32((int)(p*p));
    __m512i c0v=_mm512_set1_epi32((int)F->c0), c1v=_mm512_set1_epi32((int)F->c1);
    frobc fc={_mm512_set1_epi32((int)pd->wp.a0),_mm512_set1_epi32((int)pd->wp.a1),_mm512_set1_epi32((int)pd->wp.a2),
              _mm512_set1_epi32((int)pd->w2p.a0),_mm512_set1_epi32((int)pd->w2p.a1),_mm512_set1_epi32((int)pd->w2p.a2)};
    __m512i F1=_mm512_set1_epi32(fp[1]),F2=_mm512_set1_epi32(fp[2]),F3=_mm512_set1_epi32(fp[3]),F4=_mm512_set1_epi32(fp[4]),
            F5=_mm512_set1_epi32(fp[5]),F6=_mm512_set1_epi32(fp[6]),F7=_mm512_set1_epi32(fp[7]),F8=_mm512_set1_epi32(fp[8]),
            F9=_mm512_set1_epi32(fp[9]),F10=_mm512_set1_epi32(fp[10]),F11=_mm512_set1_epi32(fp[11]),F12=_mm512_set1_epi32(fp[12]),
            F13=_mm512_set1_epi32(fp[13]),F14=_mm512_set1_epi32(fp[14]);
    __m512i three=_mm512_set1_epi32(3%p),two=_mm512_set1_epi32(2%p),s27=_mm512_set1_epi32(27%p),s9=_mm512_set1_epi32(9%p);
    __m512i offs=_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0), bytemask=_mm512_set1_epi32(0xFF);
    __m512i one0=_mm512_set1_epi32((int)(1%p)), zero=_mm512_setzero_si512();
    /* per-window buffers (streaming; prefetcher-friendly) */
    static __thread v3 pre[WIN3], dnm[WIN3], bt2[WIN3];
    static __thread uint16_t a0b[WIN3], a1b[WIN3], a2b[WIN3];
    static __thread __mmask16 genm[WIN3], specm[WIN3];
    uint32_t nb=(p+15)/16;                 /* a0-blocks per (a2,a1) row */
    uint64_t T=(uint64_t)p*p*nb;            /* total tiles */
    long total=0;
    for(uint64_t ws=0; ws<T; ws+=WIN3){
        uint64_t we=ws+WIN3; if(we>T)we=T; int W=(int)(we-ws);
        v3 run={one0,zero,zero};
        /* ---- forward pass ---- */
        for(int w=0; w<W; w++){
            uint64_t n=ws+w; uint32_t a0b_blk=(uint32_t)(n%nb), a1=(uint32_t)((n/nb)%p), a2=(uint32_t)(n/((uint64_t)nb*p));
            uint32_t a0=a0b_blk*16; uint32_t lanes=(a0+16<=p)?16:(p-a0);
            __mmask16 vm=(lanes==16)?0xFFFF:(__mmask16)((1u<<lanes)-1);
            v3 y={_mm512_add_epi32(_mm512_set1_epi32((int)a0),offs),_mm512_set1_epi32((int)a1),_mm512_set1_epi32((int)a2)};
            v3 y2=v3_mul(y,y,b,c0v,c1v), y3=v3_mul(y2,y,b,c0v,c1v), y4=v3_mul(y2,y2,b,c0v,c1v);
            v3 c3=v3_smul(y,F1,b); c3.a0=vaddp(c3.a0,F2,p_vec);
            v3 c2=v3_addf(v3_smul(y2,F3,b),v3_smul(y,F4,b),p_vec); c2.a0=vaddp(c2.a0,F5,p_vec);
            v3 c1=v3_addf(v3_addf(v3_smul(y3,F6,b),v3_smul(y2,F7,b),p_vec),v3_smul(y,F8,b),p_vec); c1.a0=vaddp(c1.a0,F9,p_vec);
            v3 c0=v3_addf(v3_addf(v3_addf(v3_smul(y4,F10,b),v3_smul(y3,F11,b),p_vec),v3_smul(y2,F12,b),p_vec),v3_smul(y,F13,b),p_vec); c0.a0=vaddp(c0.a0,F14,p_vec);
            v3 c1c3=v3_mul(c1,c3,b,c0v,c1v), c2sq=v3_mul(c2,c2,b,c0v,c1v);
            v3 At=v3_subf(v3_smul(c1c3,three,b),c2sq,p_vec);
            v3 c2cu=v3_mul(c2sq,c2,b,c0v,c1v), c3sq=v3_mul(c3,c3,b,c0v,c1v), c0c3sq=v3_mul(c0,c3sq,b,c0v,c1v);
            v3 c1c2=v3_mul(c1,c2,b,c0v,c1v), c1c2c3=v3_mul(c1c2,c3,b,c0v,c1v);
            v3 Bt=v3_subf(v3_addf(v3_smul(c2cu,two,b),v3_smul(c0c3sq,s27,b),p_vec),v3_smul(c1c2c3,s9,b),p_vec);
            __mmask16 special=(v3_isz(c3)|v3_isz(At)|v3_isz(Bt))&vm;
            __mmask16 generic=vm&~special;
            v3 At3=v3_mul(v3_mul(At,At,b,c0v,c1v),At,b,c0v,c1v);
            v3 denom=v3_smul(At3,s27,b);
            v3 Btsq=v3_mul(Bt,Bt,b,c0v,c1v);
            /* denom_safe = generic? denom : 1  (so masked lanes don't corrupt the product) */
            v3 ds={_mm512_mask_blend_epi32(generic,one0,denom.a0),
                   _mm512_mask_blend_epi32(generic,zero,denom.a1),
                   _mm512_mask_blend_epi32(generic,zero,denom.a2)};
            pre[w]=run; run=v3_mul(run,ds,b,c0v,c1v);
            dnm[w]=ds; bt2[w]=Btsq; genm[w]=generic; specm[w]=special;
            a0b[w]=(uint16_t)a0; a1b[w]=(uint16_t)a1; a2b[w]=(uint16_t)a2;
        }
        /* ---- one inverse for the whole window ---- */
        v3 invrun=v3_inv(run,&fc,pd->finv,b,c0v,c1v);
        /* ---- backward pass ---- */
        for(int w=W-1; w>=0; w--){
            v3 dinv=v3_mul(invrun,pre[w],b,c0v,c1v);
            invrun=v3_mul(invrun,dnm[w],b,c0v,c1v);
            v3 gamma=v3_mul(bt2[w],dinv,b,c0v,c1v);
            __m512i idx=_mm512_add_epi32(gamma.a0,_mm512_add_epi32(_mm512_mullo_epi32(gamma.a1,p_vec),_mm512_mullo_epi32(gamma.a2,pp)));
            __m512i raw=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),genm[w],idx,pd->cub3,1);
            total+=(long)_mm512_reduce_add_epi32(_mm512_and_si512(raw,bytemask));
            __mmask16 special=specm[w];
            if(special){ uint32_t a0=a0b[w],a1=a1b[w],a2=a2b[w];
                for(int l=0;l<16;l++) if((special>>l)&1){ fp3 yy=fp3_mk((a0+l)%p,a1,a2);
                    fp3 yy2=fp3_mulf(yy,yy,F),yy3=fp3_mulf(yy2,yy,F),yy4=fp3_mulf(yy2,yy2,F);
                    fp3 d3=fp3_addf(fp3_scal(yy,fp[1],F),fp3_mk(fp[2],0,0),F);
                    fp3 d2=fp3_addf(fp3_addf(fp3_scal(yy2,fp[3],F),fp3_scal(yy,fp[4],F),F),fp3_mk(fp[5],0,0),F);
                    fp3 d1=fp3_addf(fp3_addf(fp3_addf(fp3_scal(yy3,fp[6],F),fp3_scal(yy2,fp[7],F),F),fp3_scal(yy,fp[8],F),F),fp3_mk(fp[9],0,0),F);
                    fp3 d0=fp3_addf(fp3_addf(fp3_addf(fp3_addf(fp3_scal(yy4,fp[10],F),fp3_scal(yy3,fp[11],F),F),fp3_scal(yy2,fp[12],F),F),fp3_scal(yy,fp[13],F),F),fp3_mk(fp[14],0,0),F);
                    total+=count_cubic_fp3(d3,d2,d1,d0,pd); } }
        }
    }
    total+=count_cubic_fp3(fp3_mk(fp[1],0,0),fp3_mk(fp[3],0,0),fp3_mk(fp[6],0,0),fp3_mk(fp[10],0,0),pd);
    return total+1;
}
#endif /* PCOUNT_BATCH_INVERSE */

/* ============ 16-bit/32-wide SIMD #X(Fp^3) for small primes (p<=31) ============
 * Same algorithm as pcount_N3_simd32 but packs 32 Fp^3 y0-values per vector in
 * uint16 lanes.  Two speedups over the 32-bit kernel beyond the 2x lane count:
 *   - the Fp inverse of the Fp^3 norm becomes a VPERMW register permute (no gather);
 *   - the cub3 byte-table lookup uses two i32 gathers (16-bit gamma index widened
 *     to 32-bit via cvtepu16 on each 256-bit half).
 * Range p<=31 is bounded (in increasing order of slack) by: the single-register
 * VPERMW finv table (32 entries, so the Fp norm index < p must be < 32 => p<=31);
 * then the 16-bit cub3 index gamma.a0+gamma.a1*p+gamma.a2*p^2 ~ p^3 < 2^16 => p<=37;
 * then arithmetic overflow r1,r2 <= 4(p-1)^2 < 2^16 => p<=128.  NOT bounded by any
 * p^4: the y^4 etc. coefficients are reduced mod p immediately, never held raw.
 * p<=31 also keeps the p^3-byte cub3 table L1-resident (31^3 ~ 29KB).  Measured
 * ~3.7x (p=31) to ~5.9x (p=17) over the 32-bit kernel; ~4x for the CRT primes 11,13.
 * Dispatched from pcount_N3_simd for p<=31; p>31 keeps the 32-bit kernel. */
#if SIMD512_AVX512
typedef struct { __m512i a0,a1,a2; } v3w;
/* 16-bit Barrett reduce of a in [0,2^16): q=floor(a*M/2^16) with M=floor(2^16/p)
 * satisfies floor(a/p)-1<=q<=floor(a/p), so a-q*p in [0,2p): one cond. subtract. */
static inline __m512i vmod16(__m512i a,__m512i M16,__m512i p16){
    __m512i q=_mm512_mulhi_epu16(a,M16);
    __m512i r=_mm512_sub_epi16(a,_mm512_mullo_epi16(q,p16));
    __mmask32 m=_mm512_cmpge_epu16_mask(r,p16);
    return _mm512_mask_sub_epi16(r,m,r,p16);
}
static inline __m512i vaddp16(__m512i a,__m512i b,__m512i p16){ __m512i s=_mm512_add_epi16(a,b); __mmask32 m=_mm512_cmpge_epu16_mask(s,p16); return _mm512_mask_sub_epi16(s,m,s,p16);}
static inline __m512i vsubp16(__m512i a,__m512i b,__m512i p16){ __mmask32 m=_mm512_cmplt_epu16_mask(a,b); __m512i s=_mm512_sub_epi16(a,b); return _mm512_mask_add_epi16(s,m,s,p16);}
static inline v3w v3w_addf(v3w x,v3w y,__m512i p16){ return (v3w){vaddp16(x.a0,y.a0,p16),vaddp16(x.a1,y.a1,p16),vaddp16(x.a2,y.a2,p16)}; }
static inline v3w v3w_subf(v3w x,v3w y,__m512i p16){ return (v3w){vsubp16(x.a0,y.a0,p16),vsubp16(x.a1,y.a1,p16),vsubp16(x.a2,y.a2,p16)}; }
static inline v3w v3w_smul(v3w x,__m512i s,__m512i M16,__m512i p16){ return (v3w){vmod16(_mm512_mullo_epi16(x.a0,s),M16,p16),vmod16(_mm512_mullo_epi16(x.a1,s),M16,p16),vmod16(_mm512_mullo_epi16(x.a2,s),M16,p16)}; }
static inline v3w v3w_mul(v3w x,v3w y,__m512i M16,__m512i p16,__m512i c0,__m512i c1){
    __m512i p0=_mm512_mullo_epi16(x.a0,y.a0);
    __m512i p1=_mm512_add_epi16(_mm512_mullo_epi16(x.a0,y.a1),_mm512_mullo_epi16(x.a1,y.a0));
    __m512i p2=_mm512_add_epi16(_mm512_add_epi16(_mm512_mullo_epi16(x.a0,y.a2),_mm512_mullo_epi16(x.a1,y.a1)),_mm512_mullo_epi16(x.a2,y.a0));
    __m512i p3=_mm512_add_epi16(_mm512_mullo_epi16(x.a1,y.a2),_mm512_mullo_epi16(x.a2,y.a1));
    __m512i p4=_mm512_mullo_epi16(x.a2,y.a2);
    __m512i p3r=vmod16(p3,M16,p16), p4r=vmod16(p4,M16,p16);
    __m512i r0=vmod16(_mm512_add_epi16(p0,_mm512_mullo_epi16(c0,p3r)),M16,p16);
    __m512i r1=vmod16(_mm512_add_epi16(_mm512_add_epi16(p1,_mm512_mullo_epi16(c1,p3r)),_mm512_mullo_epi16(c0,p4r)),M16,p16);
    __m512i r2=vmod16(_mm512_add_epi16(p2,_mm512_mullo_epi16(c1,p4r)),M16,p16);
    return (v3w){r0,r1,r2};
}
static inline __mmask32 v3w_isz(v3w x){ __m512i z=_mm512_setzero_si512(); return _mm512_cmpeq_epi16_mask(x.a0,z)&_mm512_cmpeq_epi16_mask(x.a1,z)&_mm512_cmpeq_epi16_mask(x.a2,z); }
typedef struct { __m512i wp0,wp1,wp2,w2p0,w2p1,w2p2; } frobw;
static inline v3w v3w_frob(v3w x,const frobw*fc,__m512i M16,__m512i p16){
    __m512i r0=vmod16(_mm512_add_epi16(x.a0,_mm512_add_epi16(_mm512_mullo_epi16(x.a1,fc->wp0),_mm512_mullo_epi16(x.a2,fc->w2p0))),M16,p16);
    __m512i r1=vmod16(_mm512_add_epi16(_mm512_mullo_epi16(x.a1,fc->wp1),_mm512_mullo_epi16(x.a2,fc->w2p1)),M16,p16);
    __m512i r2=vmod16(_mm512_add_epi16(_mm512_mullo_epi16(x.a1,fc->wp2),_mm512_mullo_epi16(x.a2,fc->w2p2)),M16,p16);
    return (v3w){r0,r1,r2};
}
/* inverse a^{-1}=a^{p+p^2}/N(a); N=a*a^p*a^{p^2} in Fp; finv via VPERMW (table in 1 reg) */
static inline v3w v3w_inv(v3w x,const frobw*fc,__m512i finv_vec,__m512i M16,__m512i p16,__m512i c0,__m512i c1){
    v3w xp=v3w_frob(x,fc,M16,p16), xpp=v3w_frob(xp,fc,M16,p16);
    v3w t=v3w_mul(xp,xpp,M16,p16,c0,c1);
    v3w N=v3w_mul(x,t,M16,p16,c0,c1);
    __m512i ninv=_mm512_permutexvar_epi16(N.a0,finv_vec);
    return (v3w){vmod16(_mm512_mullo_epi16(t.a0,ninv),M16,p16),vmod16(_mm512_mullo_epi16(t.a1,ninv),M16,p16),vmod16(_mm512_mullo_epi16(t.a2,ninv),M16,p16)};
}

static long pcount_N3_simd16(const uint32_t f[15],const pcd_t*pd){
    const field_t*F=&pd->F; uint32_t p=F->p, pt[3], fp[15], M[3][3];
    if(!find_fp_point(f,F,pt)) return pcount_N3(f,pd);
    make_M_fp(M,pt,F); transform_f(fp,f,M,F);
    __m512i p16=_mm512_set1_epi16((short)p);
    __m512i M16=_mm512_set1_epi16((short)(uint16_t)(65536u/p));
    __m512i pp16=_mm512_set1_epi16((short)(p*p));
    __m512i c0v=_mm512_set1_epi16((short)F->c0), c1v=_mm512_set1_epi16((short)F->c1);
    frobw fc={_mm512_set1_epi16((short)pd->wp.a0),_mm512_set1_epi16((short)pd->wp.a1),_mm512_set1_epi16((short)pd->wp.a2),
              _mm512_set1_epi16((short)pd->w2p.a0),_mm512_set1_epi16((short)pd->w2p.a1),_mm512_set1_epi16((short)pd->w2p.a2)};
    uint16_t finvbuf[32]; for(int i=0;i<32;i++) finvbuf[i]=(i<(int)p)?(uint16_t)pd->finv[i]:0;
    __m512i finv_vec=_mm512_loadu_si512(finvbuf);
    __m512i F1=_mm512_set1_epi16(fp[1]),F2=_mm512_set1_epi16(fp[2]),F3=_mm512_set1_epi16(fp[3]),F4=_mm512_set1_epi16(fp[4]),
            F5=_mm512_set1_epi16(fp[5]),F6=_mm512_set1_epi16(fp[6]),F7=_mm512_set1_epi16(fp[7]),F8=_mm512_set1_epi16(fp[8]),
            F9=_mm512_set1_epi16(fp[9]),F10=_mm512_set1_epi16(fp[10]),F11=_mm512_set1_epi16(fp[11]),F12=_mm512_set1_epi16(fp[12]),
            F13=_mm512_set1_epi16(fp[13]),F14=_mm512_set1_epi16(fp[14]);
    __m512i three=_mm512_set1_epi16(3%p),two=_mm512_set1_epi16(2%p),s27=_mm512_set1_epi16(27%p),s9=_mm512_set1_epi16(9%p);
    __m512i bytemask=_mm512_set1_epi32(0xFF);
    /* decode tables: lane i (within an a2-slice) has y=(a0=i%p, a1=i/p, a2) */
    uint32_t p2=p*p, padded=((p2+31)/32)*32;   /* p<=31 => p2<=961 => padded<=992 */
    uint16_t dec0[992],dec1[992]; memset(dec0,0,sizeof dec0); memset(dec1,0,sizeof dec1);
    for(uint32_t i=0;i<p2;i++){ dec0[i]=(uint16_t)(i%p); dec1[i]=(uint16_t)(i/p); }
    (void)padded;
    long total=0;
    for(uint32_t a2=0;a2<p;a2++){
        __m512i ya2=_mm512_set1_epi16((short)a2);
        for(uint32_t base=0;base<p2;base+=32){
            uint32_t lanes=(base+32<=p2)?32:(p2-base);
            __mmask32 vm=(lanes==32)?0xFFFFFFFFu:((1u<<lanes)-1u);
            v3w y={_mm512_loadu_si512(dec0+base),_mm512_loadu_si512(dec1+base),ya2};
            v3w y2=v3w_mul(y,y,M16,p16,c0v,c1v), y3=v3w_mul(y2,y,M16,p16,c0v,c1v), y4=v3w_mul(y2,y2,M16,p16,c0v,c1v);
            v3w c3=v3w_smul(y,F1,M16,p16); c3.a0=vaddp16(c3.a0,F2,p16);
            v3w c2=v3w_addf(v3w_smul(y2,F3,M16,p16),v3w_smul(y,F4,M16,p16),p16); c2.a0=vaddp16(c2.a0,F5,p16);
            v3w c1=v3w_addf(v3w_addf(v3w_smul(y3,F6,M16,p16),v3w_smul(y2,F7,M16,p16),p16),v3w_smul(y,F8,M16,p16),p16); c1.a0=vaddp16(c1.a0,F9,p16);
            v3w c0=v3w_addf(v3w_addf(v3w_addf(v3w_smul(y4,F10,M16,p16),v3w_smul(y3,F11,M16,p16),p16),v3w_smul(y2,F12,M16,p16),p16),v3w_smul(y,F13,M16,p16),p16); c0.a0=vaddp16(c0.a0,F14,p16);
            v3w c1c3=v3w_mul(c1,c3,M16,p16,c0v,c1v), c2sq=v3w_mul(c2,c2,M16,p16,c0v,c1v);
            v3w At=v3w_subf(v3w_smul(c1c3,three,M16,p16),c2sq,p16);
            v3w c2cu=v3w_mul(c2sq,c2,M16,p16,c0v,c1v), c3sq=v3w_mul(c3,c3,M16,p16,c0v,c1v), c0c3sq=v3w_mul(c0,c3sq,M16,p16,c0v,c1v);
            v3w c1c2=v3w_mul(c1,c2,M16,p16,c0v,c1v), c1c2c3=v3w_mul(c1c2,c3,M16,p16,c0v,c1v);
            v3w Bt=v3w_subf(v3w_addf(v3w_smul(c2cu,two,M16,p16),v3w_smul(c0c3sq,s27,M16,p16),p16),v3w_smul(c1c2c3,s9,M16,p16),p16);
            __mmask32 special=(v3w_isz(c3)|v3w_isz(At)|v3w_isz(Bt))&vm;
            __mmask32 generic=vm&~special;
            v3w At3=v3w_mul(v3w_mul(At,At,M16,p16,c0v,c1v),At,M16,p16,c0v,c1v);
            v3w denom=v3w_smul(At3,s27,M16,p16);
            v3w dinv=v3w_inv(denom,&fc,finv_vec,M16,p16,c0v,c1v);
            v3w gamma=v3w_mul(v3w_mul(Bt,Bt,M16,p16,c0v,c1v),dinv,M16,p16,c0v,c1v);
            __m512i idx=_mm512_add_epi16(gamma.a0,_mm512_add_epi16(_mm512_mullo_epi16(gamma.a1,p16),_mm512_mullo_epi16(gamma.a2,pp16)));
            __m512i idxlo=_mm512_cvtepu16_epi32(_mm512_castsi512_si256(idx));
            __m512i idxhi=_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(idx,1));
            __m512i rawlo=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),(__mmask16)generic,idxlo,pd->cub3,1);
            __m512i rawhi=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),(__mmask16)(generic>>16),idxhi,pd->cub3,1);
            total+=(long)_mm512_reduce_add_epi32(_mm512_and_si512(rawlo,bytemask));
            total+=(long)_mm512_reduce_add_epi32(_mm512_and_si512(rawhi,bytemask));
            if(special){
                for(int l=0;l<32;l++) if((special>>l)&1u){ fp3 yy=fp3_mk(dec0[base+l],dec1[base+l],a2);
                    fp3 yy2=fp3_mulf(yy,yy,F),yy3=fp3_mulf(yy2,yy,F),yy4=fp3_mulf(yy2,yy2,F);
                    fp3 d3=fp3_addf(fp3_scal(yy,fp[1],F),fp3_mk(fp[2],0,0),F);
                    fp3 d2=fp3_addf(fp3_addf(fp3_scal(yy2,fp[3],F),fp3_scal(yy,fp[4],F),F),fp3_mk(fp[5],0,0),F);
                    fp3 d1=fp3_addf(fp3_addf(fp3_addf(fp3_scal(yy3,fp[6],F),fp3_scal(yy2,fp[7],F),F),fp3_scal(yy,fp[8],F),F),fp3_mk(fp[9],0,0),F);
                    fp3 d0=fp3_addf(fp3_addf(fp3_addf(fp3_addf(fp3_scal(yy4,fp[10],F),fp3_scal(yy3,fp[11],F),F),fp3_scal(yy2,fp[12],F),F),fp3_scal(yy,fp[13],F),F),fp3_mk(fp[14],0,0),F);
                    total+=count_cubic_fp3(d3,d2,d1,d0,pd); } }
        }
    }
    total+=count_cubic_fp3(fp3_mk(fp[1],0,0),fp3_mk(fp[3],0,0),fp3_mk(fp[6],0,0),fp3_mk(fp[10],0,0),pd);
    return total+1;
}
#endif /* SIMD512_AVX512 */

/* dispatcher: 16-bit/32-wide kernel for p<=13, 32-bit/16-wide kernel for p>13 */
static long pcount_N3_simd(const uint32_t f[15],const pcd_t*pd){
    if(pd->p==3) return pcount_N3(f,pd);   /* char 3: scalar slices via the full-cubic
                                              table (the SIMD gamma kernels depress) */
#if SIMD512_AVX512
    if(pd->p<=31) return pcount_N3_simd16(f,pd);   /* 32-wide kernel; bound = VPERMW finv (32 entries) */
#endif
    return pcount_N3_simd32(f,pd);
}
#endif /* SIMD512_AVX512 */

/* ---------------- validation + benchmark main ---------------- */
#ifndef PCOUNT_NO_MAIN
static uint64_t xs=88172645463325252ull;
static inline uint64_t xr(void){xs^=xs<<13;xs^=xs>>7;xs^=xs<<17;return xs;}
static inline uint64_t rdtsc(void){ unsigned hi,lo; __asm__ __volatile__("lfence;rdtsc":"=a"(lo),"=d"(hi)); return ((uint64_t)hi<<32)|lo; }

int main(int argc,char**argv){
    int mode = argc>1?atoi(argv[1]):0;  /* 0=validate, 1=bench */
    if(mode==0){
        uint32_t primes[]={5,7,11,13,17,19,23};
        for(int pi=0;pi<7;pi++){ uint32_t p=primes[pi]; field_t F; field_init(&F,p);
            pcd_t pd; pcd_init(&pd,p,1);
            prime_data_u16_t qd; prime_data_u16_init(&qd,p);
            int b1=0,b3=0,b2=0,n=300;
            for(int t=0;t<n;t++){ uint32_t f[15]; uint16_t fc[15]; for(int i=0;i<15;i++){f[i]=xr()%p;fc[i]=f[i];}
                long N1=pcount_N1(f,&pd), B1=brute_N1(f,&F);
                long N3=pcount_N3(f,&pd), B3=brute_N3(f,&F);
                long N2=count_quartic_fp2_u16(fc,&qd), B2=brute_N2(f,&F);
                if(N1!=B1){if(b1<3)printf("  p=%u N1 fast=%ld brute=%ld\n",p,N1,B1);b1++;}
                if(N3!=B3){if(b3<3)printf("  p=%u N3 fast=%ld brute=%ld\n",p,N3,B3);b3++;}
                if(N2!=B2){if(b2<3)printf("  p=%u N2 ref=%ld brute=%ld\n",p,N2,B2);b2++;}
            }
            printf("p=%2u  N1:%d/%d  N2:%d/%d  N3:%d/%d  ok\n",p,n-b1,n,n-b2,n,n-b3,n);
            fflush(stdout); pcd_free(&pd); prime_data_u16_free(&qd);
        }
    } else if(mode==2){
        /* fast validation: N1 vs brute for all primes<=73; N3 vs brute for p<=13 */
        uint32_t primes[]={5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73};
        int NP=sizeof(primes)/sizeof(primes[0]);
        for(int pi=0;pi<NP;pi++){ uint32_t p=primes[pi]; field_t F; field_init(&F,p);
            pcd_t pd; pcd_init(&pd,p,1);
            int b1=0,bss=0,b3=0,n=200,n3=(p<=13)?60:0;
            for(int t=0;t<n;t++){ uint32_t f[15]; for(int i=0;i<15;i++)f[i]=xr()%p;
                long N1=pcount_N1(f,&pd),B1=brute_N1(f,&F); if(N1!=B1){if(b1<3)printf("  p=%u N1 %ld!=%ld\n",p,N1,B1);b1++;}
                long N3s=pcount_N3(f,&pd), N3v=pcount_N3_simd(f,&pd);   /* SIMD vs scalar, all primes */
                if(N3s!=N3v){if(bss<3)printf("  p=%u N3 simd=%ld scalar=%ld\n",p,N3v,N3s);bss++;}
                if(t<n3){ long B3=brute_N3(f,&F); if(N3s!=B3){if(b3<3)printf("  p=%u N3 %ld!=brute %ld\n",p,N3s,B3);b3++;} }
            }
            printf("p=%2u N1:%d/%d  N3simd==scalar:%d/%d  N3==brute:%d/%d\n",p,n-b1,n,n-bss,n,n3-b3,n3); fflush(stdout); pcd_free(&pd);
        }
    } else if(mode==1){
        /* baseline: median single-thread cycles per random SMOOTH quartic */
        uint32_t primes[]={2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73};
        int NP=sizeof(primes)/sizeof(primes[0]);
        int B = argc>2?atoi(argv[2]):64;      /* smooth curves per prime */
        int M = 7;                            /* batch repeats (min taken) */
        printf("# per-curve single-thread cycles (median over %d smooth curves, min of %d batches)\n",B,M);
        printf("# %-4s %12s %12s %12s\n","p","N1=#X(Fp)","N2=#X(Fp2)","N3=#X(Fp3)");
        for(int pi=0;pi<NP;pi++){ uint32_t p=primes[pi]; field_t F; field_init(&F,p);
            uint64_t pinv=b32_minv(p);
            pcd_t pd; int havepd=(p>=5); if(havepd) pcd_init(&pd,p,1);
            prime_data_u16_t qd; prime_data_u16_init(&qd,p);
            /* generate B smooth curves */
            uint32_t (*C)[15]=malloc(sizeof(*C)*B); uint16_t (*Cc)[15]=malloc(sizeof(*Cc)*B);
            for(int i=0;i<B;i++){ for(;;){ long lf[15]; uint32_t f[15];
                for(int k=0;k<15;k++){f[k]=xr()%p; lf[k]=f[k];}
                if(b32_plane_quartic_discriminant_nonzero(lf,p,pinv)){ for(int k=0;k<15;k++){C[i][k]=f[k];Cc[i][k]=f[k];} break; } } }
            volatile uint64_t acc=0;
            uint64_t best1=~0ull,best2=~0ull,best3=~0ull;
            for(int m=0;m<M;m++){
                uint64_t t0=rdtsc();
                for(int i=0;i<B;i++) acc+= (p<5)? brute_N1(C[i],&F) : pcount_N1(C[i],&pd);
                uint64_t c1=rdtsc()-t0; if(c1<best1)best1=c1;
                t0=rdtsc();
                for(int i=0;i<B;i++) acc+= count_quartic_fp2_u16(Cc[i],&qd);
                uint64_t c2=rdtsc()-t0; if(c2<best2)best2=c2;
                t0=rdtsc();
                for(int i=0;i<B;i++) acc+= (p<5)? brute_N3(C[i],&F) : pcount_N3_simd(C[i],&pd);
                uint64_t c3=rdtsc()-t0; if(c3<best3)best3=c3;
            }
            printf("  %-4u %12.0f %12.0f %12.0f\n",p,(double)best1/B,(double)best2/B,(double)best3/B);
            fflush(stdout);
            free(C);free(Cc); if(havepd)pcd_free(&pd); prime_data_u16_free(&qd);
        }
        (void)0;
    } else if(mode==3){
#if SIMD512_AVX512 && defined(PCOUNT_BATCH_INVERSE)
        /* A/B: #X(Fp^3) fused kernel (permute inverse) vs the batched-inverse kernel.
         * Documents the task-(3) result: Montgomery batch inversion REGRESSES (its
         * two-pass structure defers the cub3 gather into a light backward loop,
         * exposing that gather's latency that the fused kernel hides under each tile's
         * arithmetic; plus per-tile buffer store/load traffic).  NOTE: this same-binary
         * A/B inflates the gap vs controlled single-path timing (TIMINGS.md); both
         * directions agree that batching never wins.  Also checks the kernels agree. */
        uint32_t primes[]={17,19,23,29,31,37,41,43,47,53,59,61,67,71,73};
        int NP=sizeof(primes)/sizeof(primes[0]);
        int B=argc>2?atoi(argv[2]):64, Mb=5;
        printf("# N3 fused(permute) vs batched inverse, cycles/curve (min of %d batches, %d curves)\n",Mb,B);
        printf("# %-4s %14s %14s %9s\n","p","fused","batched","ratio");
        for(int pi=0;pi<NP;pi++){ uint32_t p=primes[pi]; field_t F; field_init(&F,p);
            uint64_t pinv=b32_minv(p); pcd_t pd; pcd_init(&pd,p,1);
            uint32_t (*C)[15]=malloc(sizeof(*C)*B);
            for(int i=0;i<B;i++){ for(;;){ long lf[15]; uint32_t f[15];
                for(int k=0;k<15;k++){f[k]=xr()%p; lf[k]=f[k];}
                if(b32_plane_quartic_discriminant_nonzero(lf,p,pinv)){ for(int k=0;k<15;k++)C[i][k]=f[k]; break; } } }
            int bad=0; for(int i=0;i<B;i++) if(pcount_N3_simd32(C[i],&pd)!=pcount_N3_simd32_batch(C[i],&pd)) bad++;
            volatile uint64_t acc=0; uint64_t bestf=~0ull,bestb=~0ull;
            /* measure each kernel in its OWN phase (no alternation) to avoid cross-eviction */
            for(int i=0;i<B;i++) acc+=pcount_N3_simd32(C[i],&pd);            /* warmup */
            for(int m=0;m<Mb;m++){ uint64_t t0=rdtsc();
                for(int i=0;i<B;i++) acc+=pcount_N3_simd32(C[i],&pd);
                uint64_t cf=rdtsc()-t0; if(cf<bestf)bestf=cf; }
            for(int i=0;i<B;i++) acc+=pcount_N3_simd32_batch(C[i],&pd);     /* warmup */
            for(int m=0;m<Mb;m++){ uint64_t t0=rdtsc();
                for(int i=0;i<B;i++) acc+=pcount_N3_simd32_batch(C[i],&pd);
                uint64_t cb=rdtsc()-t0; if(cb<bestb)bestb=cb; }
            printf("  %-4u %14.0f %14.0f %8.3fx%s\n",p,(double)bestf/B,(double)bestb/B,
                   (double)bestb/bestf, bad?"  MISMATCH!":"");
            fflush(stdout); free(C); pcd_free(&pd);
        }
#endif
    }
    return 0;
}
#endif /* PCOUNT_NO_MAIN */
