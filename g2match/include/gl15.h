/* gl15.h - action of GL(3,p) on degree-4 ternary forms (plane quartics) as a
 * 15x15 matrix over F_p, via the action on the 15 degree-4 monomials.
 *
 * Convention: a 3x3 matrix M acts on a form f by  (f.M)(v) = f(M v),  v=(x,y,z)^T.
 * So the new variable images are the ROWS of M:  x' = M[0]·(x,y,z), etc., and
 *   (f.M)_i = sum_j A(M)_{ij} f_j   where column j of A(M) = coeffs of
 *   monomial_j(M v) = (M[0]·v)^a (M[1]·v)^b (M[2]·v)^c,  (a,b,c)=QMON[j].
 * This map is an ANTI-homomorphism: A(M1 M2) = A(M2) A(M1)  (since f.(M1 M2) =
 * (f.M1).M2).  Orbits {f.M : M in GL_3} are unaffected by this.
 *
 * Monomial order = QMON (graded, x-deg desc then y-deg desc), matching qfields.h.
 */
#ifndef GL15_H
#define GL15_H
#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#include <stdint.h>
#include <string.h>
#include "qfields.h"   /* field_t, fp_mul/add, QMON, qeval_fp */

/* monomial count per degree 0..4 and index of (i,j) within degree d */
static const int GL_MC[5]={1,3,6,10,15};
static inline int gl_midx(int i,int j,int d){ int di=d-i; return di*(di+1)/2+(di-j); }
static inline void gl_mdec(int idx,int d,int*pi,int*pj){ int di=0; while((di+1)*(di+2)/2<=idx)di++; *pi=d-di; int w=idx-di*(di+1)/2; *pj=di-w; }

/* multiply homogeneous forms a (deg da) * b (deg db) -> out (deg da+db), mod p */
static void gl_formmul(uint32_t*out,const uint32_t*a,const uint32_t*b,int da,int db,const field_t*F){
    int dc=da+db; for(int i=0;i<GL_MC[dc];i++)out[i]=0;
    for(int ia=0;ia<GL_MC[da];ia++){ if(!a[ia])continue; int i1,j1; gl_mdec(ia,da,&i1,&j1);
        for(int ib=0;ib<GL_MC[db];ib++){ if(!b[ib])continue; int i2,j2; gl_mdec(ib,db,&i2,&j2);
            int ic=gl_midx(i1+i2,j1+j2,dc); out[ic]=fp_add(out[ic],fp_mul(a[ia],b[ib],F),F->p); } }
}

/* Build A(M) (15x15) from a 3x3 matrix M (M[row][col]); A stored row-major A[15*i+j]. */
static void gl_mat3_to_mat15(const uint32_t M[3][3],uint32_t A[225],const field_t*F){
    /* linear forms L0,L1,L2 = rows of M, as degree-1 forms (3 coeffs over x,y,z) */
    uint32_t P[3][5][15]; /* P[r][a] = (row r linear form)^a, degree a */
    for(int r=0;r<3;r++){
        memset(P[r][0],0,sizeof P[r][0]); P[r][0][0]=1%F->p;          /* L^0 = 1 */
        P[r][1][0]=M[r][0]; P[r][1][1]=M[r][1]; P[r][1][2]=M[r][2];   /* L^1 = row */
        for(int a=2;a<=4;a++) gl_formmul(P[r][a],P[r][a-1],P[r][1],a-1,1,F);
    }
    for(int j=0;j<15;j++){
        int a=QMON[j][0],b=QMON[j][1],c=QMON[j][2];
        uint32_t t1[15],colj[15];
        gl_formmul(t1,P[0][a],P[1][b],a,b,F);
        gl_formmul(colj,t1,P[2][c],a+b,c,F);   /* degree 4, 15 coeffs */
        for(int i=0;i<15;i++) A[15*i+j]=colj[i];
    }
}

/* reference 15x15 matvec mod p:  out = A f  */
static void gl_mat15_vec(const uint32_t A[225],const uint32_t f[15],uint32_t out[15],const field_t*F){
    for(int i=0;i<15;i++){ uint32_t s=0; const uint32_t*row=A+15*i;
        for(int j=0;j<15;j++) if(row[j]&&f[j]) s=fp_add(s,fp_mul(row[j],f[j],F),F->p);
        out[i]=s; }
}

#if SIMD512_AVX512
#include "quartic_simd.h"   /* simd_base_t, vmod_p */
/* column-major pack: Acol[j] holds A[i][j] for i=0..14 in 32-bit lanes 0..14 (lane15=0) */
static inline void gl_mat15_cols(const uint32_t A[225],__m512i Acol[15]){
    for(int j=0;j<15;j++){ uint32_t col[16]; for(int i=0;i<15;i++)col[i]=A[15*i+j]; col[15]=0; Acol[j]=_mm512_loadu_si512(col); }
}
/* out = A f  via 15 broadcast multiply-accumulates (acc < 15 p^2 < 2^32 for p<=16383),
 * then one Barrett reduction.  Result written to out[0..14] (out[15]=0). */
static inline void gl_matvec_simd(const __m512i Acol[15],const uint32_t f[15],simd_base_t*b,uint32_t out[16]){
    __m512i acc=_mm512_setzero_si512();
    for(int j=0;j<15;j++) acc=_mm512_add_epi32(acc,_mm512_mullo_epi32(Acol[j],_mm512_set1_epi32((int)f[j])));
    _mm512_storeu_si512(out,vmod_p(acc,b));
}
#endif

/* ---- 3x3 matrix utilities over F_p ---- */
static void gl_mat3_mul(const uint32_t A[3][3],const uint32_t B[3][3],uint32_t C[3][3],const field_t*F){
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){ uint32_t s=0;
        for(int k=0;k<3;k++) s=fp_add(s,fp_mul(A[i][k],B[k][j],F),F->p); C[i][j]=s; }
}
static uint32_t gl_mat3_det(const uint32_t M[3][3],const field_t*F){
    uint32_t p=F->p;
    uint32_t a=fp_mul(M[0][0],fp_sub(fp_mul(M[1][1],M[2][2],F),fp_mul(M[1][2],M[2][1],F),p),F);
    uint32_t b=fp_mul(M[0][1],fp_sub(fp_mul(M[1][0],M[2][2],F),fp_mul(M[1][2],M[2][0],F),p),F);
    uint32_t c=fp_mul(M[0][2],fp_sub(fp_mul(M[1][0],M[2][1],F),fp_mul(M[1][1],M[2][0],F),p),F);
    return fp_add(fp_sub(a,b,p),c,p);
}
/* primitive root mod p (small p) */
static uint32_t gl_primroot(uint32_t p){
    if(p==2)return 1;
    for(uint32_t g=2;g<p;g++){ uint32_t o=1,x=g; while(x!=1){x=(uint32_t)((uint64_t)x*g%p);o++;} if(o==p-1)return g; }
    return 0;
}
/* A standard generating set for GL(3,p): transvection I+E01, the 3-cycle perm,
 * and diag(g,1,1) with g a primitive root. (Transvections+perm generate SL_3;
 * the diagonal supplies all determinants.) */
static int gl3_generators(uint32_t G[][3][3],uint32_t p){
    uint32_t g=gl_primroot(p); int n=0;
    /* transvection */
    uint32_t t[3][3]={{1,1,0},{0,1,0},{0,0,1}}; memcpy(G[n++],t,sizeof t);
    /* 3-cycle permutation (x->y->z->x): rows are images */
    uint32_t c[3][3]={{0,1,0},{0,0,1},{1,0,0}}; memcpy(G[n++],c,sizeof c);
    /* diagonal with primitive root */
    uint32_t d[3][3]={{g%p,0,0},{0,1%p,0},{0,0,1%p}}; memcpy(G[n++],d,sizeof d);
    return n; /* 3 generators */
}
#endif /* GL15_H */
