/* qfields.h - small finite field arithmetic for F_p, F_{p^2}, F_{p^3}
 * and reference (brute-force) point counting of plane quartics.
 *
 * Curve coefficients are always in F_p (15 of them, graded-lex order matching
 * quartic.h / MON15). Point counts are taken over F_p, F_{p^2}, F_{p^3}.
 *
 * Used both as a reference oracle (validation) and to build root-count tables.
 */
#ifndef QFIELDS_H
#define QFIELDS_H
#include <stdint.h>
#include <string.h>

/* ---- F_p (p a small odd prime, p^4 fits in 32 bits for p<=215; we use 64-bit products) ---- */
typedef struct { uint32_t p; uint64_t pinv; uint32_t r2; /*qnr for Fp2*/ uint32_t c0,c1; /*Fp3: w^3=c1*w+c0*/ } field_t;

static inline uint32_t fp_red(uint64_t a, uint32_t p, uint64_t pinv){
    uint64_t q=(uint64_t)(((__uint128_t)a*pinv)>>64); a-=q*p; if(a>=p)a-=p; return (uint32_t)a;
}
static inline uint32_t fp_mul(uint32_t a,uint32_t b,const field_t*F){ return fp_red((uint64_t)a*b,F->p,F->pinv); }
static inline uint32_t fp_add(uint32_t a,uint32_t b,uint32_t p){ uint32_t c=a+b; return c>=p?c-p:c; }
static inline uint32_t fp_sub(uint32_t a,uint32_t b,uint32_t p){ return a>=b?a-b:a+p-b; }
static inline uint32_t fp_neg(uint32_t a,uint32_t p){ return a?p-a:0; }
static uint32_t fp_pow(uint32_t a,uint64_t e,const field_t*F){ uint32_t r=1%F->p; while(e){ if(e&1)r=fp_mul(r,a,F); a=fp_mul(a,a,F); e>>=1;} return r; }
static inline uint32_t fp_inv(uint32_t a,const field_t*F){ return fp_pow(a,F->p-2,F); }

/* ---- F_{p^2} = F_p[i]/(i^2 - r2), element a+b i ---- */
typedef struct { uint32_t a,b; } fp2;
static inline fp2 fp2_mk(uint32_t a,uint32_t b){ fp2 x={a,b}; return x; }
static inline int  fp2_iszero(fp2 x){ return x.a==0&&x.b==0; }
static inline fp2 fp2_addf(fp2 x,fp2 y,const field_t*F){ return fp2_mk(fp_add(x.a,y.a,F->p),fp_add(x.b,y.b,F->p)); }
static inline fp2 fp2_subf(fp2 x,fp2 y,const field_t*F){ return fp2_mk(fp_sub(x.a,y.a,F->p),fp_sub(x.b,y.b,F->p)); }
static inline fp2 fp2_mulf(fp2 x,fp2 y,const field_t*F){
    uint32_t ac=fp_mul(x.a,y.a,F), bd=fp_mul(x.b,y.b,F), ad=fp_mul(x.a,y.b,F), bc=fp_mul(x.b,y.a,F);
    return fp2_mk(fp_add(ac,fp_mul(bd,F->r2,F),F->p), fp_add(ad,bc,F->p));
}
static inline fp2 fp2_scal(fp2 x,uint32_t s,const field_t*F){ return fp2_mk(fp_mul(x.a,s,F),fp_mul(x.b,s,F)); }

/* ---- F_{p^3} = F_p[w]/(w^3 - c1 w - c0), element a0 + a1 w + a2 w^2 ---- */
typedef struct { uint32_t a0,a1,a2; } fp3;
static inline fp3 fp3_mk(uint32_t a0,uint32_t a1,uint32_t a2){ fp3 x={a0,a1,a2}; return x; }
static inline int  fp3_iszero(fp3 x){ return x.a0==0&&x.a1==0&&x.a2==0; }
static inline fp3 fp3_addf(fp3 x,fp3 y,const field_t*F){ return fp3_mk(fp_add(x.a0,y.a0,F->p),fp_add(x.a1,y.a1,F->p),fp_add(x.a2,y.a2,F->p)); }
static inline fp3 fp3_subf(fp3 x,fp3 y,const field_t*F){ return fp3_mk(fp_sub(x.a0,y.a0,F->p),fp_sub(x.a1,y.a1,F->p),fp_sub(x.a2,y.a2,F->p)); }
static inline fp3 fp3_mulf(fp3 x,fp3 y,const field_t*F){
    uint32_t p0=fp_mul(x.a0,y.a0,F);
    uint32_t p1=fp_add(fp_mul(x.a0,y.a1,F),fp_mul(x.a1,y.a0,F),F->p);
    uint32_t p2=fp_add(fp_add(fp_mul(x.a0,y.a2,F),fp_mul(x.a1,y.a1,F),F->p),fp_mul(x.a2,y.a0,F),F->p);
    uint32_t p3=fp_add(fp_mul(x.a1,y.a2,F),fp_mul(x.a2,y.a1,F),F->p);
    uint32_t p4=fp_mul(x.a2,y.a2,F);
    /* w^3 = c1 w + c0 ; w^4 = c1 w^2 + c0 w */
    uint32_t r0=fp_add(p0,fp_mul(p3,F->c0,F),F->p);
    uint32_t r1=fp_add(fp_add(p1,fp_mul(p3,F->c1,F),F->p),fp_mul(p4,F->c0,F),F->p);
    uint32_t r2=fp_add(p2,fp_mul(p4,F->c1,F),F->p);
    return fp3_mk(r0,r1,r2);
}
static inline fp3 fp3_scal(fp3 x,uint32_t s,const field_t*F){ return fp3_mk(fp_mul(x.a0,s,F),fp_mul(x.a1,s,F),fp_mul(x.a2,s,F)); }

/* field setup: choose qnr r2 for Fp2 and irreducible depressed cubic w^3 = c1 w + c0 for Fp3 */
static int fp_is_sq(uint32_t a,const field_t*F){ if(a==0)return 1; return fp_pow(a,(F->p-1)/2,F)==1; }
static void field_init(field_t*F,uint32_t p){
    F->p=p; F->pinv=(~(uint64_t)0)/p;
    /* qnr */
    F->r2=0; for(uint32_t r=2;r<p;r++){ if(!fp_is_sq(r,F)){ F->r2=r; break; } }
    if(p==2)F->r2=0; /* not used for p=2 in this module */
    /* irreducible depressed cubic x^3 - c1 x - c0 : need no roots in Fp.
       search small (c1,c0). x^3 - c1 x - c0 = 0 has no solution. */
    F->c0=F->c1=0;
    for(uint32_t s=1;s<p && !(F->c0||F->c1);s++){       /* try c1 then c0 outer by total */
      for(uint32_t cc1=0;cc1<p && !(F->c0||F->c1);cc1++){
        for(uint32_t cc0=1;cc0<p;cc0++){
            /* test x^3 - cc1 x - cc0 irreducible: no root */
            int hasroot=0;
            for(uint32_t x=0;x<p;x++){ uint32_t x3=fp_mul(fp_mul(x,x,F),x,F);
                uint32_t v=fp_sub(fp_sub(x3,fp_mul(cc1,x,F),p),cc0,p); if(v==0){hasroot=1;break;} }
            if(!hasroot){ F->c1=cc1; F->c0=cc0; break; }
        }
      }
      (void)s; break; /* single pass over (cc1,cc0) is enough */
    }
}

/* ===== reference brute-force point counts of f (15 F_p coeffs) ===== */
/* monomial exponents (i,j,k) for x^i y^j z^k, i+j+k=4 */
static const uint8_t QMON[15][3]={
    {4,0,0},{3,1,0},{3,0,1},{2,2,0},{2,1,1},{2,0,2},
    {1,3,0},{1,2,1},{1,1,2},{1,0,3},
    {0,4,0},{0,3,1},{0,2,2},{0,1,3},{0,0,4}};

static inline uint32_t qeval_fp(const uint32_t f[15],uint32_t x,uint32_t y,uint32_t z,const field_t*F){
    uint32_t xp[5],yp[5],zp[5]; xp[0]=yp[0]=zp[0]=1%F->p;
    for(int i=1;i<5;i++){xp[i]=fp_mul(xp[i-1],x,F);yp[i]=fp_mul(yp[i-1],y,F);zp[i]=fp_mul(zp[i-1],z,F);}
    uint32_t s=0;
    for(int i=0;i<15;i++){ if(!f[i])continue; uint32_t t=fp_mul(f[i],xp[QMON[i][0]],F); t=fp_mul(t,yp[QMON[i][1]],F); t=fp_mul(t,zp[QMON[i][2]],F); s=fp_add(s,t,F->p);}
    return s;
}
static inline fp2 qeval_fp2(const uint32_t f[15],fp2 x,fp2 y,fp2 z,const field_t*F){
    fp2 xp[5],yp[5],zp[5]; xp[0]=yp[0]=zp[0]=fp2_mk(1%F->p,0);
    for(int i=1;i<5;i++){xp[i]=fp2_mulf(xp[i-1],x,F);yp[i]=fp2_mulf(yp[i-1],y,F);zp[i]=fp2_mulf(zp[i-1],z,F);}
    fp2 s=fp2_mk(0,0);
    for(int i=0;i<15;i++){ if(!f[i])continue; fp2 t=fp2_mulf(xp[QMON[i][0]],yp[QMON[i][1]],F); t=fp2_mulf(t,zp[QMON[i][2]],F); t=fp2_scal(t,f[i],F); s=fp2_addf(s,t,F);}
    return s;
}
static inline fp3 qeval_fp3(const uint32_t f[15],fp3 x,fp3 y,fp3 z,const field_t*F){
    fp3 xp[5],yp[5],zp[5]; xp[0]=yp[0]=zp[0]=fp3_mk(1%F->p,0,0);
    for(int i=1;i<5;i++){xp[i]=fp3_mulf(xp[i-1],x,F);yp[i]=fp3_mulf(yp[i-1],y,F);zp[i]=fp3_mulf(zp[i-1],z,F);}
    fp3 s=fp3_mk(0,0,0);
    for(int i=0;i<15;i++){ if(!f[i])continue; fp3 t=fp3_mulf(xp[QMON[i][0]],yp[QMON[i][1]],F); t=fp3_mulf(t,zp[QMON[i][2]],F); t=fp3_scal(t,f[i],F); s=fp3_addf(s,t,F);}
    return s;
}

static uint32_t brute_N1(const uint32_t f[15],const field_t*F){
    uint32_t p=F->p,c=0;
    for(uint32_t x=0;x<p;x++)for(uint32_t y=0;y<p;y++) if(qeval_fp(f,x,y,1,F)==0)c++;
    for(uint32_t x=0;x<p;x++) if(qeval_fp(f,x,1,0,F)==0)c++;
    if(qeval_fp(f,1,0,0,F)==0)c++;
    return c;
}
static uint32_t brute_N2(const uint32_t f[15],const field_t*F){
    uint32_t p=F->p,c=0;
    for(uint32_t xa=0;xa<p;xa++)for(uint32_t xb=0;xb<p;xb++){ fp2 x=fp2_mk(xa,xb);
        for(uint32_t ya=0;ya<p;ya++)for(uint32_t yb=0;yb<p;yb++){ fp2 y=fp2_mk(ya,yb);
            if(fp2_iszero(qeval_fp2(f,x,y,fp2_mk(1%p,0),F)))c++; } }
    for(uint32_t xa=0;xa<p;xa++)for(uint32_t xb=0;xb<p;xb++){ fp2 x=fp2_mk(xa,xb);
        if(fp2_iszero(qeval_fp2(f,x,fp2_mk(1%p,0),fp2_mk(0,0),F)))c++; }
    if(fp2_iszero(qeval_fp2(f,fp2_mk(1%p,0),fp2_mk(0,0),fp2_mk(0,0),F)))c++;
    return c;
}
static uint32_t brute_N3(const uint32_t f[15],const field_t*F){
    uint32_t p=F->p,c=0;
    for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++)for(uint32_t d=0;d<p;d++){ fp3 x=fp3_mk(a,b,d);
      for(uint32_t e=0;e<p;e++)for(uint32_t g=0;g<p;g++)for(uint32_t h=0;h<p;h++){ fp3 y=fp3_mk(e,g,h);
        if(fp3_iszero(qeval_fp3(f,x,y,fp3_mk(1%p,0,0),F)))c++; } }
    for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++)for(uint32_t d=0;d<p;d++){ fp3 x=fp3_mk(a,b,d);
        if(fp3_iszero(qeval_fp3(f,x,fp3_mk(1%p,0,0),fp3_mk(0,0,0),F)))c++; }
    if(fp3_iszero(qeval_fp3(f,fp3_mk(1%p,0,0),fp3_mk(0,0,0),fp3_mk(0,0,0),F)))c++;
    return c;
}
#endif
