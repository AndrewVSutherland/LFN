/* do.h - Dixmier-Ohno invariants of a ternary quartic over F_p (p>=5), transcribed
 * from Magma's DixmierOhnoInvariants.m (Girard-Ritzenthaler-Kohel-Lercier-Sijsling).
 * Normalized coefficients a0..p0 (Salmon p.78); I3 explicit, I6 = 6x6 determinant.
 * Validated against Magma (do_magma_check). Weights: I3->1, I6->2, I27->9 (=deg/3);
 * absolute iso-invariants: I3^2/I6, I3^9/I27.
 */
#ifndef DO_H
#define DO_H
#include <stdint.h>
#include "qfields.h"
#include "do_rhotau.h"

/* normalized coeffs, QMON order f[]: 0:x4 1:x3y 2:x3z 3:x2y2 4:x2yz 5:x2z2 6:xy3
 *  7:xy2z 8:xyz2 9:xz3 10:y4 11:y3z 12:y2z2 13:yz3 14:z4.  Returns a0,b0,...,n0,p0. */
static void do_coeffs(const uint32_t f[15],const field_t*F,uint32_t*a0,uint32_t*b0,uint32_t*c0,
    uint32_t*d0,uint32_t*e0,uint32_t*f0,uint32_t*g0,uint32_t*h0,uint32_t*i0,uint32_t*j0,
    uint32_t*k0,uint32_t*l0,uint32_t*m0,uint32_t*n0,uint32_t*p0){
    uint32_t i4=fp_inv(4%F->p,F),i6=fp_inv(6%F->p,F),i12=fp_inv(12%F->p,F);
    *a0=f[0];               *b0=fp_mul(f[1],i4,F);  *c0=fp_mul(f[3],i6,F);
    *d0=fp_mul(f[6],i4,F);  *e0=f[10];              *f0=fp_mul(f[2],i4,F);
    *g0=fp_mul(f[4],i12,F); *h0=fp_mul(f[7],i12,F); *i0=fp_mul(f[11],i4,F);
    *j0=fp_mul(f[5],i6,F);  *k0=fp_mul(f[8],i12,F); *l0=fp_mul(f[12],i6,F);
    *m0=fp_mul(f[9],i4,F);  *n0=fp_mul(f[13],i4,F); *p0=f[14];
}

/* small helpers */
static inline uint32_t dm(uint32_t a,uint32_t b,const field_t*F){return fp_mul(a,b,F);}
static inline uint32_t dm3(uint32_t a,uint32_t b,uint32_t c,const field_t*F){return fp_mul(fp_mul(a,b,F),c,F);}

/* I3 (classical, Magma DixmierInvariant i=3, no integral normalization) */
static uint32_t do_I3(const uint32_t f[15],const field_t*F){
    uint32_t p=F->p,a0,b0,c0,d0,e0,f0,g0,h0,i0,j0,k0,l0,m0,n0,p0;
    do_coeffs(f,F,&a0,&b0,&c0,&d0,&e0,&f0,&g0,&h0,&i0,&j0,&k0,&l0,&m0,&n0,&p0);
    uint32_t s=dm3(a0,e0,p0,F);
    uint32_t t1=fp_add(fp_add(dm3(a0,l0,l0,F),dm3(e0,j0,j0,F),p),dm3(p0,c0,c0,F),p);
    s=fp_add(s,dm(3%p,t1,F),p);
    uint32_t t2=fp_add(dm3(b0,i0,m0,F),dm3(f0,d0,n0,F),p);
    s=fp_add(s,dm(4%p,t2,F),p);
    uint32_t t3=fp_add(fp_add(dm3(a0,i0,n0,F),dm3(e0,f0,m0,F),p),dm3(p0,b0,d0,F),p);
    s=fp_sub(s,dm(4%p,t3,F),p);
    s=fp_add(s,dm(6%p,dm3(c0,j0,l0,F),F),p);
    uint32_t t4=fp_add(fp_add(dm3(c0,k0,k0,F),dm3(j0,h0,h0,F),p),dm3(l0,g0,g0,F),p);
    s=fp_add(s,dm(12%p,t4,F),p);
    s=fp_sub(s,dm(12%p,dm3(g0,h0,k0,F),F),p);
    uint32_t t5=dm3(b0,k0,l0,F); t5=fp_add(t5,dm3(f0,h0,l0,F),p); t5=fp_add(t5,dm3(d0,k0,j0,F),p);
    t5=fp_add(t5,dm3(i0,g0,j0,F),p); t5=fp_add(t5,dm3(m0,h0,c0,F),p); t5=fp_add(t5,dm3(n0,g0,c0,F),p);
    s=fp_sub(s,dm(12%p,t5,F),p);
    uint32_t t6=fp_add(fp_add(dm3(g0,d0,m0,F),dm3(h0,n0,b0,F),p),dm3(k0,f0,i0,F),p);
    s=fp_add(s,dm(12%p,t6,F),p);
    return s;
}

/* generic NxN determinant mod p (Gaussian) */
static uint32_t do_detN(uint32_t*M,int n,const field_t*F){
    uint32_t p=F->p,det=1%p;
    for(int j=0;j<n;j++){ int piv=j; while(piv<n&&M[piv*n+j]==0)piv++; if(piv==n)return 0;
        if(piv!=j){ for(int k=0;k<n;k++){uint32_t t=M[j*n+k];M[j*n+k]=M[piv*n+k];M[piv*n+k]=t;} det=fp_neg(det,p);}
        uint32_t pv=M[j*n+j]; det=fp_mul(det,pv,F); uint32_t pvi=fp_inv(pv,F);
        for(int i=j+1;i<n;i++){ uint32_t fi=M[i*n+j]; if(!fi)continue; uint32_t fac=fp_mul(fi,pvi,F);
            for(int k=j;k<n;k++) M[i*n+k]=fp_sub(M[i*n+k],fp_mul(fac,M[j*n+k],F),p); } }
    return det;
}

/* I6 = det of the 6x6 Dixmier matrix in a0..p0 (Magma i=6) */
static uint32_t do_I6(const uint32_t f[15],const field_t*F){
    uint32_t a0,b0,c0,d0,e0,f0,g0,h0,i0,j0,k0,l0,m0,n0,p0;
    do_coeffs(f,F,&a0,&b0,&c0,&d0,&e0,&f0,&g0,&h0,&i0,&j0,&k0,&l0,&m0,&n0,&p0);
    uint32_t M[36]={
        a0,c0,j0,g0,f0,b0,
        c0,e0,l0,i0,h0,d0,
        j0,l0,p0,n0,m0,k0,
        g0,i0,n0,l0,k0,h0,
        f0,h0,m0,k0,j0,g0,
        b0,d0,k0,h0,g0,c0};
    return do_detN(M,6,F);
}

/* I9,I12,I15,I18 from the Rho (out[0..5]) and Tau (out[6..11]) conics (Magma convention) */
static void do_I9_18(const uint32_t f[15],const field_t*F,uint32_t*I9,uint32_t*I12,uint32_t*I15,uint32_t*I18){
    uint32_t p=F->p, o[12]; do_rhotau(f,F,o);
    uint32_t A2=o[0],B2=o[1],C2=o[2],D2=o[3],E2=o[4],F2=o[5];
    uint32_t A1=o[6],B1=o[7],C1=o[8],D1=o[9],E1=o[10],F1=o[11];
    /* I9 = A1A2+2B1B2+C1C2+2D1D2+2E1E2+F1F2 */
    uint32_t s=dm(A1,A2,F); s=fp_add(s,dm(2%p,dm(B1,B2,F),F),p); s=fp_add(s,dm(C1,C2,F),p);
    s=fp_add(s,dm(2%p,dm(D1,D2,F),F),p); s=fp_add(s,dm(2%p,dm(E1,E2,F),F),p); s=fp_add(s,dm(F1,F2,F),p); *I9=s;
    /* I12 = det[A2,B2,D2;B2,C2,E2;D2,E2,F2] */
    { uint32_t M[9]={A2,B2,D2,B2,C2,E2,D2,E2,F2}; *I12=do_detN(M,3,F); }
    /* I15 = det[A1,B1,D1;B1,C1,E1;D1,E1,F1] */
    { uint32_t M[9]={A1,B1,D1,B1,C1,E1,D1,E1,F1}; *I15=do_detN(M,3,F); }
    /* I18 */
    uint32_t t;
    uint32_t r=dm(fp_sub(dm(E1,E1,F),dm(C1,F1,F),p), fp_sub(dm(E2,E2,F),dm(C2,F2,F),p), F);
    t=dm(fp_sub(dm(B1,F1,F),dm(D1,E1,F),p), fp_sub(dm(B2,F2,F),dm(D2,E2,F),p), F); r=fp_add(r,dm(2%p,t,F),p);
    t=dm(fp_sub(dm(D1,D1,F),dm(A1,F1,F),p), fp_sub(dm(D2,D2,F),dm(A2,F2,F),p), F); r=fp_add(r,t,p);
    t=dm(fp_sub(dm(C1,D1,F),dm(B1,E1,F),p), fp_sub(dm(C2,D2,F),dm(B2,E2,F),p), F); r=fp_add(r,dm(2%p,t,F),p);
    t=dm(fp_sub(dm(A1,E1,F),dm(B1,D1,F),p), fp_sub(dm(A2,E2,F),dm(B2,D2,F),p), F); r=fp_add(r,dm(2%p,t,F),p);
    t=dm(fp_sub(dm(B1,B1,F),dm(A1,C1,F),p), fp_sub(dm(B2,B2,F),dm(A2,C2,F),p), F); r=fp_add(r,t,p);
    *I18=r;
}
#endif /* DO_H */
