/* qtables.h - fast point counting via depressed-quartic root-count tables.
 *
 * For the f0=1 patch (x^4 coefficient = 1), f(x,y,1) is monic of degree 4 in x:
 *     x^4 + b(y) x^3 + c(y) x^2 + d(y) x + e(y).
 * For each y0 in K the number of affine points (x,y0) is the number of distinct
 * roots in K of that quartic, which depends only on its depressed form
 * (P,Q,R) after x -> t - b/4.  We precompute a table  #roots(P,Q,R)  over K.
 *
 *   tableFp  : K = F_p          size p^3
 *   tableFp2 : K = F_{p^2}      size p^6      (index encodes each of P,Q,R in [0,p^2))
 *
 * N(K) = sum_{y0 in K} table[depress(x-quartic at y0)] + table[depress(line quartic)]
 * where the line quartic is X^4+f1 X^3+f3 X^2+f6 X+f10 (points [X:1:0]).
 */
#ifndef QTABLES_H
#define QTABLES_H
#include "qfields.h"
#include <stdlib.h>

typedef struct {
    field_t F;
    uint32_t p;
    /* rational depression constants reduced mod p */
    uint32_t s_inv2, s_inv4, s_inv8, s_inv16, s_3inv8, s_3inv256;
    uint8_t *tabFp;    /* size p^3 */
    uint8_t *tabFp2;   /* size p^6 */
    uint8_t *tabFp3;   /* size p^9 */
    uint32_t *y2a,*y2b; /* all p^2 F_{p^2} values (a,b), padded to mult of 16 */
    uint32_t ny2;       /* = p*p */
} qtab_t;

/* count distinct roots in F_p of t^4 + P t^2 + Q t + R */
static int q_rootcount_fp(uint32_t P,uint32_t Q,uint32_t R,const field_t*F){
    uint32_t p=F->p; int c=0;
    for(uint32_t t=0;t<p;t++){
        uint32_t t2=fp_mul(t,t,F), t4=fp_mul(t2,t2,F);
        uint32_t v=fp_add(fp_add(t4,fp_mul(P,t2,F),p),fp_add(fp_mul(Q,t,F),R,p),p);
        if(v==0)c++;
    }
    return c;
}
/* count distinct roots in F_{p^2} of t^4 + P t^2 + Q t + R */
static int q_rootcount_fp2(fp2 P,fp2 Q,fp2 R,const field_t*F){
    uint32_t p=F->p; int c=0;
    for(uint32_t ta=0;ta<p;ta++)for(uint32_t tb=0;tb<p;tb++){
        fp2 t=fp2_mk(ta,tb), t2=fp2_mulf(t,t,F), t4=fp2_mulf(t2,t2,F);
        fp2 v=fp2_addf(fp2_addf(t4,fp2_mulf(P,t2,F),F),fp2_addf(fp2_mulf(Q,t,F),R,F),F);
        if(fp2_iszero(v))c++;
    }
    return c;
}

/* count distinct roots in F_{p^3} of t^4 + P t^2 + Q t + R */
static int q_rootcount_fp3(fp3 P,fp3 Q,fp3 R,const field_t*F){
    uint32_t p=F->p; int c=0;
    for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++)for(uint32_t d=0;d<p;d++){
        fp3 t=fp3_mk(a,b,d), t2=fp3_mulf(t,t,F), t4=fp3_mulf(t2,t2,F);
        fp3 v=fp3_addf(fp3_addf(t4,fp3_mulf(P,t2,F),F),fp3_addf(fp3_mulf(Q,t,F),R,F),F);
        if(fp3_iszero(v))c++;
    }
    return c;
}
static void qtab_init3(qtab_t*T,uint32_t p,int build_fp2,int build_fp3){
    field_init(&T->F,p); T->p=p;
    const field_t*F=&T->F;
    uint32_t i2=fp_inv(2,F);
    T->s_inv2=i2;
    T->s_inv4=fp_mul(i2,i2,F);
    T->s_inv8=fp_mul(T->s_inv4,i2,F);
    T->s_inv16=fp_mul(T->s_inv8,i2,F);
    uint32_t i256=fp_mul(T->s_inv16,T->s_inv16,F); /* inv16^2 = inv256 */
    T->s_3inv8=fp_mul(3%p,T->s_inv8,F);
    T->s_3inv256=fp_mul(3%p,i256,F);
    /* tableFp (size p^3) */
    uint64_t n3=(uint64_t)p*p*p;
    T->tabFp=malloc(n3);
    for(uint32_t P=0;P<p;P++)for(uint32_t Q=0;Q<p;Q++)for(uint32_t R=0;R<p;R++)
        T->tabFp[(P*p+Q)*p+R]=(uint8_t)q_rootcount_fp(P,Q,R,F);
    /* tableFp2 (size p^6) */
    T->tabFp2=NULL;
    if(build_fp2){
        uint32_t M=p*p; uint64_t n6=(uint64_t)M*M*M;
        T->tabFp2=malloc(n6+8);   /* +pad for SIMD 32-bit gather at max index */
        #pragma omp parallel for schedule(dynamic,1)
        for(uint32_t Pi=0;Pi<M;Pi++){ fp2 P=fp2_mk(Pi/p,Pi%p);
          for(uint32_t Qi=0;Qi<M;Qi++){ fp2 Q=fp2_mk(Qi/p,Qi%p);
            for(uint32_t Ri=0;Ri<M;Ri++){ fp2 R=fp2_mk(Ri/p,Ri%p);
                T->tabFp2[((uint64_t)Pi*M+Qi)*M+Ri]=(uint8_t)q_rootcount_fp2(P,Q,R,F);
            }}}
    }
    /* tableFp3 (size p^9) */
    T->tabFp3=NULL;
    if(build_fp3){
        uint32_t M=p*p*p; uint64_t n9=(uint64_t)M*M*M;
        T->tabFp3=malloc(n9+8);   /* +pad for SIMD 32-bit gather at max index */
        #pragma omp parallel for schedule(dynamic,1)
        for(uint32_t Pi=0;Pi<M;Pi++){ fp3 P=fp3_mk(Pi%p,(Pi/p)%p,Pi/(p*p));
          for(uint32_t Qi=0;Qi<M;Qi++){ fp3 Q=fp3_mk(Qi%p,(Qi/p)%p,Qi/(p*p));
            for(uint32_t Ri=0;Ri<M;Ri++){ fp3 R=fp3_mk(Ri%p,(Ri/p)%p,Ri/(p*p));
                T->tabFp3[((uint64_t)Pi*M+Qi)*M+Ri]=(uint8_t)q_rootcount_fp3(P,Q,R,F);
            }}}
    }
    /* F_{p^2} y-list for dense SIMD packing */
    T->ny2=p*p; uint32_t pad=((T->ny2+15)/16)*16;
    T->y2a=malloc(pad*sizeof(uint32_t)); T->y2b=malloc(pad*sizeof(uint32_t));
    uint32_t idx=0; for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++){ T->y2a[idx]=a; T->y2b[idx]=b; idx++; }
    for(;idx<pad;idx++){ T->y2a[idx]=0; T->y2b[idx]=0; }
}
static void qtab_init(qtab_t*T,uint32_t p,int build_fp2){ qtab_init3(T,p,build_fp2,0); }
static void qtab_free(qtab_t*T){ free(T->tabFp); free(T->tabFp2); free(T->tabFp3); free(T->y2a); free(T->y2b); T->tabFp=T->tabFp2=T->tabFp3=NULL; }

/* depress monic quartic (b,c,d,e) over F_p -> (P,Q,R), return table value */
static inline int qlook_fp(const qtab_t*T,uint32_t b,uint32_t c,uint32_t d,uint32_t e){
    const field_t*F=&T->F; uint32_t p=T->p;
    uint32_t b2=fp_mul(b,b,F), b3=fp_mul(b2,b,F), b4=fp_mul(b2,b2,F);
    uint32_t P=fp_sub(c,fp_mul(T->s_3inv8,b2,F),p);
    uint32_t Q=fp_add(fp_sub(d,fp_mul(T->s_inv2,fp_mul(b,c,F),F),p),fp_mul(T->s_inv8,b3,F),p);
    uint32_t R=fp_sub(fp_add(fp_sub(e,fp_mul(T->s_inv4,fp_mul(b,d,F),F),p),
                             fp_mul(T->s_inv16,fp_mul(b2,c,F),F),p),
                      fp_mul(T->s_3inv256,b4,F),p);
    return T->tabFp[(P*p+Q)*p+R];
}
static inline int qlook_fp2(const qtab_t*T,fp2 b,fp2 c,fp2 d,fp2 e){
    const field_t*F=&T->F; uint32_t p=T->p, M=p*p;
    fp2 b2=fp2_mulf(b,b,F), b3=fp2_mulf(b2,b,F), b4=fp2_mulf(b2,b2,F);
    fp2 P=fp2_subf(c,fp2_scal(b2,T->s_3inv8,F),F);
    fp2 Q=fp2_addf(fp2_subf(d,fp2_scal(fp2_mulf(b,c,F),T->s_inv2,F),F),fp2_scal(b3,T->s_inv8,F),F);
    fp2 R=fp2_subf(fp2_addf(fp2_subf(e,fp2_scal(fp2_mulf(b,d,F),T->s_inv4,F),F),
                            fp2_scal(fp2_mulf(b2,c,F),T->s_inv16,F),F),
                   fp2_scal(b4,T->s_3inv256,F),F);
    uint32_t Pi=P.a*p+P.b, Qi=Q.a*p+Q.b, Ri=R.a*p+R.b;
    return T->tabFp2[((uint64_t)Pi*M+Qi)*M+Ri];
}
static inline uint32_t fp3_enc(fp3 x,uint32_t p){ return x.a0 + x.a1*p + x.a2*p*p; }
static inline int qlook_fp3(const qtab_t*T,fp3 b,fp3 c,fp3 d,fp3 e){
    const field_t*F=&T->F; uint32_t p=T->p, M=p*p*p;
    fp3 b2=fp3_mulf(b,b,F), b3=fp3_mulf(b2,b,F), b4=fp3_mulf(b2,b2,F);
    fp3 P=fp3_subf(c,fp3_scal(b2,T->s_3inv8,F),F);
    fp3 Q=fp3_addf(fp3_subf(d,fp3_scal(fp3_mulf(b,c,F),T->s_inv2,F),F),fp3_scal(b3,T->s_inv8,F),F);
    fp3 R=fp3_subf(fp3_addf(fp3_subf(e,fp3_scal(fp3_mulf(b,d,F),T->s_inv4,F),F),
                            fp3_scal(fp3_mulf(b2,c,F),T->s_inv16,F),F),
                   fp3_scal(b4,T->s_3inv256,F),F);
    uint32_t Pi=fp3_enc(P,p), Qi=fp3_enc(Q,p), Ri=fp3_enc(R,p);
    return T->tabFp3[((uint64_t)Pi*M+Qi)*M+Ri];
}

/* fast N1 for f0=1 curve (f[0]==1) */
static uint32_t fast_N1(const uint32_t f[15],const qtab_t*T){
    const field_t*F=&T->F; uint32_t p=T->p, n=0;
    for(uint32_t y=0;y<p;y++){
        uint32_t b=fp_add(fp_mul(f[1],y,F),f[2],p);
        uint32_t c=fp_add(fp_add(fp_mul(f[3],fp_mul(y,y,F),F),fp_mul(f[4],y,F),p),f[5],p);
        uint32_t y2=fp_mul(y,y,F),y3=fp_mul(y2,y,F),y4=fp_mul(y2,y2,F);
        uint32_t d=fp_add(fp_add(fp_add(fp_mul(f[6],y3,F),fp_mul(f[7],y2,F),p),fp_mul(f[8],y,F),p),f[9],p);
        uint32_t e=fp_add(fp_add(fp_add(fp_add(fp_mul(f[10],y4,F),fp_mul(f[11],y3,F),p),fp_mul(f[12],y2,F),p),fp_mul(f[13],y,F),p),f[14],p);
        n+=qlook_fp(T,b,c,d,e);
    }
    /* line z=0: X^4+f1 X^3+f3 X^2+f6 X+f10 */
    n+=qlook_fp(T,f[1],f[3],f[6],f[10]);
    return n;
}
/* fast N2 for f0=1 curve */
static uint32_t fast_N2(const uint32_t f[15],const qtab_t*T){
    const field_t*F=&T->F; uint32_t p=T->p, n=0;
    for(uint32_t ya=0;ya<p;ya++)for(uint32_t yb=0;yb<p;yb++){
        fp2 y=fp2_mk(ya,yb);
        fp2 b=fp2_addf(fp2_scal(y,f[1],F),fp2_mk(f[2],0),F);
        fp2 y2=fp2_mulf(y,y,F),y3=fp2_mulf(y2,y,F),y4=fp2_mulf(y2,y2,F);
        fp2 c=fp2_addf(fp2_addf(fp2_scal(y2,f[3],F),fp2_scal(y,f[4],F),F),fp2_mk(f[5],0),F);
        fp2 d=fp2_addf(fp2_addf(fp2_addf(fp2_scal(y3,f[6],F),fp2_scal(y2,f[7],F),F),fp2_scal(y,f[8],F),F),fp2_mk(f[9],0),F);
        fp2 e=fp2_addf(fp2_addf(fp2_addf(fp2_addf(fp2_scal(y4,f[10],F),fp2_scal(y3,f[11],F),F),fp2_scal(y2,f[12],F),F),fp2_scal(y,f[13],F),F),fp2_mk(f[14],0),F);
        n+=qlook_fp2(T,b,c,d,e);
    }
    n+=qlook_fp2(T,fp2_mk(f[1],0),fp2_mk(f[3],0),fp2_mk(f[6],0),fp2_mk(f[10],0));
    return n;
}
/* fast N3 for f0=1 curve (requires tabFp3 built) */
static uint32_t fast_N3(const uint32_t f[15],const qtab_t*T){
    const field_t*F=&T->F; uint32_t p=T->p, n=0;
    for(uint32_t a=0;a<p;a++)for(uint32_t bb=0;bb<p;bb++)for(uint32_t cc=0;cc<p;cc++){
        fp3 y=fp3_mk(a,bb,cc);
        fp3 y2=fp3_mulf(y,y,F),y3=fp3_mulf(y2,y,F),y4=fp3_mulf(y2,y2,F);
        fp3 b=fp3_addf(fp3_scal(y,f[1],F),fp3_mk(f[2],0,0),F);
        fp3 c=fp3_addf(fp3_addf(fp3_scal(y2,f[3],F),fp3_scal(y,f[4],F),F),fp3_mk(f[5],0,0),F);
        fp3 d=fp3_addf(fp3_addf(fp3_addf(fp3_scal(y3,f[6],F),fp3_scal(y2,f[7],F),F),fp3_scal(y,f[8],F),F),fp3_mk(f[9],0,0),F);
        fp3 e=fp3_addf(fp3_addf(fp3_addf(fp3_addf(fp3_scal(y4,f[10],F),fp3_scal(y3,f[11],F),F),fp3_scal(y2,f[12],F),F),fp3_scal(y,f[13],F),F),fp3_mk(f[14],0,0),F);
        n+=qlook_fp3(T,b,c,d,e);
    }
    n+=qlook_fp3(T,fp3_mk(f[1],0,0),fp3_mk(f[3],0,0),fp3_mk(f[6],0,0),fp3_mk(f[10],0,0));
    return n;
}
#endif
