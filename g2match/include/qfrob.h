/* qfrob.h - Fp^3 / Frobenius fallback for the F_p-isomorphism test and
 * automorphism count, used when a smooth plane quartic has <4 general-position
 * F_p-points (about 20% of curves at p=5, falling below 0.3% by p>=11).
 *
 * An F_p-isomorphism M is F_p-rational, hence commutes with Frobenius phi.  Pin M
 * with a frame of 4 general-position F_p^3-points on C1, one of which (Q) has a full
 * size-3 Frobenius orbit {Q, phiQ, phi^2 Q}: then M.phiQ = phi(M.Q), so the image of
 * the whole orbit is determined by the single image point Q'=M.Q.  We enumerate
 * (Q', R') over C2's F_p^3-points, solve the frame map M over F_p^3, REQUIRE M to
 * descend to F_p (proportional to an F_p-matrix), and check A(M)f2 ~ f1 over F_p.
 * Descent + A(M)f2~f1 makes it sound for any 4th point R, so this also covers the
 * pointless curves (0 F_p-points).  Counting all such M gives |Aut_PGL(C)|.
 */
#ifndef QFROB_H
#define QFROB_H
#include <stdint.h>
#include <string.h>
#include "qaut.h"

/* ---- F_p^3 scalar helpers (qfields.h has add/sub/mul/scal) ---- */
static inline fp3 q3_one(const field_t*F){ return fp3_mk(1%F->p,0,0); }
static inline int  q3_iszero(fp3 x){ return x.a0==0&&x.a1==0&&x.a2==0; }
static inline int  q3_eq(fp3 a,fp3 b){ return a.a0==b.a0&&a.a1==b.a1&&a.a2==b.a2; }
static fp3 q3_pow(fp3 x,uint64_t e,const field_t*F){ fp3 r=q3_one(F); while(e){ if(e&1)r=fp3_mulf(r,x,F); x=fp3_mulf(x,x,F); e>>=1;} return r; }
static fp3 q3_inv(fp3 x,const field_t*F){ uint64_t q=(uint64_t)F->p*F->p*F->p; return q3_pow(x,q-2,F); }

/* Frobenius x -> x^p on F_p^3 (F_p-linear: a0+a1 w+a2 w^2 -> a0 + a1 w^p + a2 w^{2p}) */
typedef struct { fp3 wp, w2p; } frob3_t;
static void frob3_init(frob3_t*fr,const field_t*F){
    fr->wp  = q3_pow(fp3_mk(0,1%F->p,0),F->p,F);   /* w^p   */
    fr->w2p = q3_pow(fp3_mk(0,0,1%F->p),F->p,F);   /* w^{2p} = (w^2)^p */
}
static inline fp3 q3_frob(fp3 x,const frob3_t*fr,const field_t*F){
    fp3 r=fp3_mk(x.a0,0,0);
    r=fp3_addf(r,fp3_scal(fr->wp,x.a1,F),F);
    r=fp3_addf(r,fp3_scal(fr->w2p,x.a2,F),F);
    return r;
}

/* projective point over F_p^3 (3 fp3 coords); normalize first nonzero coord to 1 */
static void q3_normalize(fp3 v[3],const field_t*F){
    int k=-1; for(int i=0;i<3;i++) if(!q3_iszero(v[i])){k=i;break;} if(k<0)return;
    fp3 inv=q3_inv(v[k],F); for(int i=0;i<3;i++) v[i]=fp3_mulf(v[i],inv,F);
}
static int q3_pt_eq(const fp3 a[3],const fp3 b[3]){ for(int i=0;i<3;i++) if(!q3_eq(a[i],b[i]))return 0; return 1; }
static void q3_frob_pt(const fp3 v[3],fp3 out[3],const frob3_t*fr,const field_t*F){
    for(int i=0;i<3;i++) out[i]=q3_frob(v[i],fr,F); q3_normalize(out,F);
}
/* det of three column vectors over F_p^3 */
static fp3 q3_det3(const fp3 a[3],const fp3 b[3],const fp3 c[3],const field_t*F){
    fp3 t1=fp3_mulf(a[0],fp3_subf(fp3_mulf(b[1],c[2],F),fp3_mulf(b[2],c[1],F),F),F);
    fp3 t2=fp3_mulf(b[0],fp3_subf(fp3_mulf(a[1],c[2],F),fp3_mulf(a[2],c[1],F),F),F);
    fp3 t3=fp3_mulf(c[0],fp3_subf(fp3_mulf(a[1],b[2],F),fp3_mulf(a[2],b[1],F),F),F);
    return fp3_subf(fp3_addf(t1,t3,F),t2,F);
}
/* 3x3 inverse over F_p^3 via adjugate/det; returns 0 if singular */
static int q3_matinv3(const fp3 M[3][3],fp3 Inv[3][3],const field_t*F){
    fp3 col0[3]={M[0][0],M[1][0],M[2][0]},col1[3]={M[0][1],M[1][1],M[2][1]},col2[3]={M[0][2],M[1][2],M[2][2]};
    fp3 d=q3_det3(col0,col1,col2,F); if(q3_iszero(d))return 0; fp3 di=q3_inv(d,F);
    fp3 C[3][3];
    C[0][0]=fp3_subf(fp3_mulf(M[1][1],M[2][2],F),fp3_mulf(M[1][2],M[2][1],F),F);
    C[0][1]=fp3_subf(fp3_mulf(M[1][2],M[2][0],F),fp3_mulf(M[1][0],M[2][2],F),F);
    C[0][2]=fp3_subf(fp3_mulf(M[1][0],M[2][1],F),fp3_mulf(M[1][1],M[2][0],F),F);
    C[1][0]=fp3_subf(fp3_mulf(M[0][2],M[2][1],F),fp3_mulf(M[0][1],M[2][2],F),F);
    C[1][1]=fp3_subf(fp3_mulf(M[0][0],M[2][2],F),fp3_mulf(M[0][2],M[2][0],F),F);
    C[1][2]=fp3_subf(fp3_mulf(M[0][1],M[2][0],F),fp3_mulf(M[0][0],M[2][1],F),F);
    C[2][0]=fp3_subf(fp3_mulf(M[0][1],M[1][2],F),fp3_mulf(M[0][2],M[1][1],F),F);
    C[2][1]=fp3_subf(fp3_mulf(M[0][2],M[1][0],F),fp3_mulf(M[0][0],M[1][2],F),F);
    C[2][2]=fp3_subf(fp3_mulf(M[0][0],M[1][1],F),fp3_mulf(M[0][1],M[1][0],F),F);
    for(int i=0;i<3;i++)for(int j=0;j<3;j++) Inv[i][j]=fp3_mulf(C[j][i],di,F);
    return 1;
}
static void q3_matvec(const fp3 M[3][3],const fp3 v[3],fp3 out[3],const field_t*F){
    for(int i=0;i<3;i++) out[i]=fp3_addf(fp3_addf(fp3_mulf(M[i][0],v[0],F),fp3_mulf(M[i][1],v[1],F),F),fp3_mulf(M[i][2],v[2],F),F);
}
static void q3_mat_mul(const fp3 A[3][3],const fp3 B[3][3],fp3 C[3][3],const field_t*F){
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){ fp3 s=fp3_mk(0,0,0);
        for(int k=0;k<3;k++) s=fp3_addf(s,fp3_mulf(A[i][k],B[k][j],F),F); C[i][j]=s; }
}
/* projective frame map over F_p^3: unique M (up to scale) with M.P_i ~ Q_i, 1 if ok */
static int q3_frame_map(const fp3 P[4][3],const fp3 Q[4][3],fp3 M[3][3],const field_t*F){
    fp3 L[3][3]={{P[0][0],P[1][0],P[2][0]},{P[0][1],P[1][1],P[2][1]},{P[0][2],P[1][2],P[2][2]}},Li[3][3];
    if(!q3_matinv3(L,Li,F))return 0; fp3 c[3]; q3_matvec(Li,P[3],c,F);
    if(q3_iszero(c[0])||q3_iszero(c[1])||q3_iszero(c[2]))return 0;
    fp3 T[3][3]={{Q[0][0],Q[1][0],Q[2][0]},{Q[0][1],Q[1][1],Q[2][1]},{Q[0][2],Q[1][2],Q[2][2]}},Ti[3][3];
    if(!q3_matinv3(T,Ti,F))return 0; fp3 d[3]; q3_matvec(Ti,Q[3],d,F);
    if(q3_iszero(d[0])||q3_iszero(d[1])||q3_iszero(d[2]))return 0;
    fp3 Lp[3][3],Rp[3][3];
    for(int i=0;i<3;i++)for(int k=0;k<3;k++){ Lp[i][k]=fp3_mulf(c[k],P[k][i],F); Rp[i][k]=fp3_mulf(d[k],Q[k][i],F); }
    fp3 Lpi[3][3]; if(!q3_matinv3(Lp,Lpi,F))return 0;
    q3_mat_mul(Rp,Lpi,M,F);
    return !q3_iszero(q3_det3((fp3[3]){M[0][0],M[1][0],M[2][0]},(fp3[3]){M[0][1],M[1][1],M[2][1]},(fp3[3]){M[0][2],M[1][2],M[2][2]},F));
}
/* does M (over F_p^3) descend to F_p (proportional to an F_p-matrix)?  If so fill M0. */
static int q3_descend(const fp3 M[3][3],uint32_t M0[3][3],const field_t*F){
    int ki=-1,kj=-1; for(int i=0;i<3&&ki<0;i++)for(int j=0;j<3;j++) if(!q3_iszero(M[i][j])){ki=i;kj=j;break;}
    if(ki<0)return 0; fp3 inv=q3_inv(M[ki][kj],F);
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){ fp3 e=fp3_mulf(M[i][j],inv,F); if(e.a1||e.a2)return 0; M0[i][j]=e.a0; }
    return 1;
}

static int q3_is_sq(fp3 a,const field_t*F){ if(q3_iszero(a))return 1; uint64_t e=((uint64_t)F->p*F->p*F->p-1)/2; return q3_eq(q3_pow(a,e,F),q3_one(F)); }
static inline fp3 q3_neg(fp3 x,const field_t*F){ return fp3_mk(fp_neg(x.a0,F->p),fp_neg(x.a1,F->p),fp_neg(x.a2,F->p)); }

/* Per-point iso-invariant tag over F_p^3 (O(1), no scan): along the tangent at P,
 * h(t)=f(P+tR)=c2 t^2+c3 t^3+c4 t^4; encode the intersection multiplicity at P (2/3/4),
 * the multiplicity at the R-direction point (t=infinity), and the splitting type of the
 * residual quadratic c4 t^2+c3 t+c2 (double / split / inert).  An isomorphism maps P to a
 * point with the same tag, so restricting image candidates to matching tags is sound. */
static int q3_point_tag(const uint32_t f[15],const fp3 P[3],const field_t*F){
    uint32_t p=F->p;
    fp3 pw[3][5]; for(int v=0;v<3;v++){pw[v][0]=q3_one(F);for(int k=1;k<5;k++)pw[v][k]=fp3_mulf(pw[v][k-1],P[v],F);}
    fp3 g[3]={fp3_mk(0,0,0),fp3_mk(0,0,0),fp3_mk(0,0,0)};
    for(int i=0;i<15;i++){ if(!f[i])continue; int a=QMON[i][0],b=QMON[i][1],c=QMON[i][2];
        if(a){ uint32_t s=fp_mul((uint32_t)(a%p),f[i],F); g[0]=fp3_addf(g[0],fp3_scal(fp3_mulf(fp3_mulf(pw[0][a-1],pw[1][b],F),pw[2][c],F),s,F),F); }
        if(b){ uint32_t s=fp_mul((uint32_t)(b%p),f[i],F); g[1]=fp3_addf(g[1],fp3_scal(fp3_mulf(fp3_mulf(pw[0][a],pw[1][b-1],F),pw[2][c],F),s,F),F); }
        if(c){ uint32_t s=fp_mul((uint32_t)(c%p),f[i],F); g[2]=fp3_addf(g[2],fp3_scal(fp3_mulf(fp3_mulf(pw[0][a],pw[1][b],F),pw[2][c-1],F),s,F),F); } }
    int k=!q3_iszero(g[0])?0:(!q3_iszero(g[1])?1:2); fp3 gki=q3_inv(g[k],F);
    fp3 bas[2][3]; int nb=0;
    for(int i=0;i<3&&nb<2;i++){ if(i==k)continue; fp3 v[3]={fp3_mk(0,0,0),fp3_mk(0,0,0),fp3_mk(0,0,0)};
        v[i]=q3_one(F); v[k]=fp3_mulf(q3_neg(g[i],F),gki,F); memcpy(bas[nb++],v,sizeof v); }
    /* R = kernel vector not proportional to P */
    fp3 R[3]; int useb=0;
    { fp3*bb=bas[0]; int par=1; for(int i=0;i<3&&par;i++)for(int j=i+1;j<3;j++) if(!q3_iszero(fp3_subf(fp3_mulf(bb[i],P[j],F),fp3_mulf(bb[j],P[i],F),F))){par=0;break;} useb=par?1:0; }
    memcpy(R,bas[useb],sizeof R);
    fp3 P1[3],P2[3],P3[3]; for(int v=0;v<3;v++){P1[v]=fp3_addf(P[v],R[v],F);P2[v]=fp3_addf(P[v],fp3_scal(R[v],2%p,F),F);P3[v]=fp3_addf(P[v],fp3_scal(R[v],3%p,F),F);}
    fp3 q1=qeval_fp3(f,P1[0],P1[1],P1[2],F), q2=fp3_scal(qeval_fp3(f,P2[0],P2[1],P2[2],F),fp_inv(4%p,F),F), q3=fp3_scal(qeval_fp3(f,P3[0],P3[1],P3[2],F),fp_inv(9%p,F),F);
    fp3 inv2=fp3_mk(fp_inv(2%p,F),0,0);
    fp3 c4=fp3_mulf(fp3_addf(fp3_subf(q1,fp3_scal(q2,2%p,F),F),q3,F),inv2,F);
    fp3 c3=fp3_subf(fp3_subf(q2,q1,F),fp3_scal(c4,3%p,F),F);
    fp3 c2=fp3_subf(fp3_subf(q1,c3,F),c4,F);
    /* tangent meets C in a degree-4 divisor; tag = role-INDEPENDENT (partition of 4 +
     * rationality of the residual).  H(u,t)=c2 u^2 t^2+c3 u t^3+c4 t^4 = t^2(c4 t^2+c3 t u+c2 u^2). */
    int c2z=q3_iszero(c2),c3z=q3_iszero(c3),c4z=q3_iszero(c4);
    if(c2z&&c3z) return 4000;                 /* P has mult 4: partition {4} */
    if(c2z)      return 3000;                  /* P mult 3, one rational residual: {3,1} */
    /* P mult 2; residual quadratic c4 t^2+c3 t u+c2 u^2 (c2!=0 so neither residual is P) */
    if(c4z) return 2110;                       /* one residual at R, one finite: {2,1,1} split */
    { fp3 disc=fp3_subf(fp3_mulf(c3,c3,F),fp3_scal(fp3_mulf(c2,c4,F),4%p,F),F);
      return q3_iszero(disc)?2200:(q3_is_sq(disc,F)?2110:2011); }  /* {2,2} / {2,1,1}split / {2,1,1}inert */
}

/* enumerate projective F_p^3-points of f=0 (normalized). pts holds up to cap points.
 * Fast path: for each y, slice f(x,y,1) into a quartic A4 x^4+...+A0 in x (coeffs built
 * once per y), then Horner-evaluate over all x (4 mults instead of a full 15-term eval). */
static int q3_rational_points(const uint32_t f[15],const field_t*F,fp3 (*pts)[3],int cap){
    uint32_t p=F->p; int n=0;
    fp3 one=q3_one(F),zero=fp3_mk(0,0,0);
    for(uint32_t e=0;e<p;e++)for(uint32_t g=0;g<p;g++)for(uint32_t h=0;h<p;h++){ fp3 y=fp3_mk(e,g,h);
        fp3 y2=fp3_mulf(y,y,F),y3=fp3_mulf(y2,y,F),y4=fp3_mulf(y2,y2,F);   /* z=1 slice coeffs */
        fp3 A4=fp3_mk(f[0]%p,0,0);
        fp3 A3=fp3_addf(fp3_scal(y,f[1],F),fp3_mk(f[2]%p,0,0),F);
        fp3 A2=fp3_addf(fp3_addf(fp3_scal(y2,f[3],F),fp3_scal(y,f[4],F),F),fp3_mk(f[5]%p,0,0),F);
        fp3 A1=fp3_addf(fp3_addf(fp3_addf(fp3_scal(y3,f[6],F),fp3_scal(y2,f[7],F),F),fp3_scal(y,f[8],F),F),fp3_mk(f[9]%p,0,0),F);
        fp3 A0=fp3_addf(fp3_addf(fp3_addf(fp3_addf(fp3_scal(y4,f[10],F),fp3_scal(y3,f[11],F),F),fp3_scal(y2,f[12],F),F),fp3_scal(y,f[13],F),F),fp3_mk(f[14]%p,0,0),F);
        for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++)for(uint32_t d=0;d<p;d++){ fp3 x=fp3_mk(a,b,d);
            fp3 v=fp3_addf(fp3_mulf(fp3_addf(fp3_mulf(fp3_addf(fp3_mulf(fp3_addf(fp3_mulf(A4,x,F),A3,F),x,F),A2,F),x,F),A1,F),x,F),A0,F);
            if(fp3_iszero(v)){ if(n<cap){pts[n][0]=x;pts[n][1]=y;pts[n][2]=one;} n++; } } }
    for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++)for(uint32_t d=0;d<p;d++){ fp3 x=fp3_mk(a,b,d);
        if(fp3_iszero(qeval_fp3(f,x,one,zero,F))){ if(n<cap){pts[n][0]=x;pts[n][1]=one;pts[n][2]=zero;} n++; } }
    if(fp3_iszero(qeval_fp3(f,one,zero,zero,F))){ if(n<cap){pts[n][0]=one;pts[n][1]=zero;pts[n][2]=zero;} n++; }
    return n;
}

#define QFROB_CAP 16384   /* must exceed max #X(F_p^3) ~ p^3+1+6p^{3/2}: p=13 needs ~2530,
                             p=17 ~5340 (4096 was TOO SMALL -> -1 -> q_brute_Sf disaster),
                             p=19 ~7420, p=23 ~12840.  16384 covers p<=23. */
/* Build source frame [Q, phiQ, phi^2 Q, R] of 4 general-position F_p^3-points on C1, Q a
 * degree-3 point; PREFER Q and R with rare tags (small image slots). Returns 1 + tags. */
static int q3_source_frame(const uint32_t f[15],const field_t*F,const frob3_t*fr,
                           fp3 (*pts)[3],int nP,const int*tags,fp3 Src[4][3],int*tagQ,int*tagR){
    int dt[64],dc[64],nd=0;                                /* distinct tags + counts */
    for(int i=0;i<nP;i++){ int t=tags[i],fnd=0; for(int d=0;d<nd;d++)if(dt[d]==t){dc[d]++;fnd=1;break;} if(!fnd&&nd<64){dt[nd]=t;dc[nd]=1;nd++;} }
    static __thread int ord[QFROB_CAP];
    for(int i=0;i<nP;i++)ord[i]=i;
    /* selection-ish: order by ascending tag frequency */
    for(int i=0;i<nP;i++){ int fi=1; for(int d=0;d<nd;d++)if(dt[d]==tags[ord[i]]){fi=dc[d];break;}
        for(int j=i+1;j<nP;j++){ int fj=1; for(int d=0;d<nd;d++)if(dt[d]==tags[ord[j]]){fj=dc[d];break;}
            if(fj<fi){int s=ord[i];ord[i]=ord[j];ord[j]=s;fi=fj;} } }
    for(int oi=0;oi<nP;oi++){ int i=ord[oi];
        fp3 Q[3]; memcpy(Q,pts[i],sizeof Q);
        fp3 Q1[3],Q2[3]; q3_frob_pt(Q,Q1,fr,F); q3_frob_pt(Q1,Q2,fr,F);
        if(q3_pt_eq(Q,Q1)||q3_pt_eq(Q,Q2)||q3_pt_eq(Q1,Q2)) continue;
        if(q3_iszero(q3_det3(Q,Q1,Q2,F))) continue;
        for(int oj=0;oj<nP;oj++){ int j=ord[oj];
            fp3 R[3]; memcpy(R,pts[j],sizeof R);
            if(q3_pt_eq(R,Q)||q3_pt_eq(R,Q1)||q3_pt_eq(R,Q2)) continue;
            if(q3_iszero(q3_det3(Q,Q1,R,F))||q3_iszero(q3_det3(Q,Q2,R,F))||q3_iszero(q3_det3(Q1,Q2,R,F))) continue;
            memcpy(Src[0],Q,sizeof Q);memcpy(Src[1],Q1,sizeof Q1);memcpy(Src[2],Q2,sizeof Q2);memcpy(Src[3],R,sizeof R);
            *tagQ=tags[i]; *tagR=tags[j]; return 1;
        }
    }
    return 0;
}

/* core: enumerate F_p-rational M with A(M)f2 ~ f1, via the Frobenius frame on C1, with the
 * image search pruned by F_p^3 point-tags (Q' must have tag(Q), R' must have tag(R)).
 * count==0 -> 1 on first witness (Mout) / 0 / -1 no frame; count!=0 -> #such M (|Aut|). */
static long q_match_fpk_x(const uint32_t f1[15],const uint32_t f2[15],const field_t*F,uint32_t Mout[3][3],int count,int prune){
    frob3_t fr; frob3_init(&fr,F);
    int same = (memcmp(f1,f2,15*sizeof(uint32_t))==0);
    fp3 (*P1)[3]=malloc(sizeof(fp3[3])*QFROB_CAP), (*P2)[3]=same?NULL:malloc(sizeof(fp3[3])*QFROB_CAP);
    int n1=q3_rational_points(f1,F,P1,QFROB_CAP); int n2=same?n1:q3_rational_points(f2,F,P2,QFROB_CAP);
    if(same) P2=P1;
    if(n1>QFROB_CAP||n2>QFROB_CAP){ free(P1);if(!same)free(P2); return -1; }
    int *t1=malloc(sizeof(int)*n1); for(int i=0;i<n1;i++)t1[i]=q3_point_tag(f1,P1[i],F);
    int *t2=same?t1:malloc(sizeof(int)*n2); if(!same) for(int j=0;j<n2;j++)t2[j]=q3_point_tag(f2,P2[j],F);
    fp3 Src[4][3]; int tagQ,tagR;
    if(!q3_source_frame(f1,F,&fr,P1,n1,t1,Src,&tagQ,&tagR)){ free(P1);if(!same){free(P2);free(t2);} free(t1); return -1; }
    long cnt=0; uint32_t Mf[15];
    for(int iq=0;iq<n2;iq++){ if(prune&&t2[iq]!=tagQ) continue;            /* prune: Q' has tag(Q) */
        fp3 Qp[3]; memcpy(Qp,P2[iq],sizeof Qp);
        fp3 Qp1[3],Qp2[3]; q3_frob_pt(Qp,Qp1,&fr,F); q3_frob_pt(Qp1,Qp2,&fr,F);
        if(q3_pt_eq(Qp,Qp1)||q3_pt_eq(Qp,Qp2)||q3_pt_eq(Qp1,Qp2)) continue;
        if(q3_iszero(q3_det3(Qp,Qp1,Qp2,F))) continue;
        for(int ir=0;ir<n2;ir++){ if(prune&&t2[ir]!=tagR) continue;        /* prune: R' has tag(R) */
            fp3 Rp[3]; memcpy(Rp,P2[ir],sizeof Rp);
            if(q3_pt_eq(Rp,Qp)||q3_pt_eq(Rp,Qp1)||q3_pt_eq(Rp,Qp2)) continue;
            if(q3_iszero(q3_det3(Qp,Qp1,Rp,F))||q3_iszero(q3_det3(Qp,Qp2,Rp,F))||q3_iszero(q3_det3(Qp1,Qp2,Rp,F))) continue;
            fp3 Img[4][3]; memcpy(Img[0],Qp,sizeof Qp);memcpy(Img[1],Qp1,sizeof Qp1);memcpy(Img[2],Qp2,sizeof Qp2);memcpy(Img[3],Rp,sizeof Rp);
            fp3 M[3][3]; if(!q3_frame_map(Src,Img,M,F)) continue;
            uint32_t M0[3][3]; if(!q3_descend(M,M0,F)) continue;
            uint32_t A[225]; gl_mat3_to_mat15(M0,A,F); gl_mat15_vec(A,f2,Mf,F);
            if(q_proportional(Mf,f1,F)){
                if(!count){ if(Mout)memcpy(Mout,M0,sizeof(uint32_t[3][3])); free(P1);if(!same){free(P2);free(t2);} free(t1); return 1; }
                cnt++;
            }
        }
    }
    free(P1);if(!same){free(P2);free(t2);} free(t1);
    return count?cnt:0;
}
/* |Aut|: f1==f2 so automorphisms provably preserve tags -> pruned count is EXACT.
 * iso-test (f1!=f2): tag is iso-invariant up to rare edge cases, so prune first; only if it
 * finds NO witness do we re-run UNPRUNED to rule out a tag-induced false negative. */
static long q_match_fpk(const uint32_t f1[15],const uint32_t f2[15],const field_t*F,uint32_t Mout[3][3],int count){
    if(count) return q_match_fpk_x(f1,f2,F,Mout,1,0);          /* |Aut| UNPRUNED = exact (per-class) */
    long r=q_match_fpk_x(f1,f2,F,Mout,0,1); if(r!=0) return r; /* iso: pruned found it / no frame */
    return q_match_fpk_x(f1,f2,F,Mout,0,0);                    /* pruned said 0 -> verify unpruned */
}

/* |Aut_PGL(C)| via the Fp^3/Frobenius frame (works for any smooth quartic). */
static long q_count_aut_fpk(const uint32_t f[15],const field_t*F){ return q_match_fpk(f,f,F,NULL,1); }
/* Fp-isomorphism test via the Fp^3/Frobenius frame: 1 iso (Mout filled), 0 not, -1 no frame. */
static int  q_isiso_fpk(const uint32_t f1[15],const uint32_t f2[15],const field_t*F,uint32_t Mout[3][3]){ return (int)q_match_fpk(f1,f2,F,Mout,0); }

/* brute-force over GL_3(Fp): #{M : A(M)f2 ~ f1} = |S(f)| (= (p-1)|Aut_PGL| when f1==f2).
 * count==0 -> 1 on first witness (Mout), else 0.  Only feasible/used for small p (<=5),
 * as a robust fallback when the Fp^3/Frobenius frame can't be built (happens at p=3). */
static long q_brute_Sf(const uint32_t f1[15],const uint32_t f2[15],const field_t*F,uint32_t Mout[3][3],int count){
    uint32_t p=F->p; long cnt=0; uint32_t e[9]; for(int i=0;i<9;i++)e[i]=0; uint32_t Mf[15];
    for(;;){ uint32_t M[3][3]; for(int i=0;i<9;i++)M[i/3][i%3]=e[i];
        if(gl_mat3_det(M,F)!=0){ uint32_t A[225]; gl_mat3_to_mat15(M,A,F); gl_mat15_vec(A,f2,Mf,F);
            if(q_proportional(Mf,f1,F)){ if(!count){ if(Mout)memcpy(Mout,M,sizeof(uint32_t[3][3])); return 1; } cnt++; } }
        int k=0; while(k<9){ if(++e[k]<p)break; e[k++]=0; } if(k==9)break; }
    return count?cnt:0;
}
/* unified: |Aut_PGL| using the Fp frame when available, else Fp^3 fallback, else brute (small p) */
static long q_count_aut(const uint32_t f[15],const field_t*F){
    long a=q_count_aut_fp(f,F); if(a>=0) return a;
    a=q_count_aut_fpk(f,F); if(a>=0) return a;
    return q_brute_Sf(f,f,F,NULL,1)/(long)(F->p-1);   /* |Aut_PGL| = |S(f)|/(p-1) */
}
/* unified Fp-isomorphism test: Fp frame, else Fp^3/Frobenius fallback, else brute (small p). */
static int q_isiso(const uint32_t f1[15],const uint32_t f2[15],const field_t*F){
    uint32_t M[3][3]; int r=q_is_isomorphic(f1,f2,F,M); if(r>=0) return r;
#ifdef QISO_INSTR
    uint64_t fbt=__rdtsc(); qi_fb_calls++;
    r=q_isiso_fpk(f1,f2,F,M); qi_fb_cyc+=__rdtsc()-fbt;
    if(r>=0) return r;
    fbt=__rdtsc(); r=(int)q_brute_Sf(f1,f2,F,M,0); qi_fb_cyc+=__rdtsc()-fbt;
    return r;
#else
    r=q_isiso_fpk(f1,f2,F,M); if(r>=0) return r;
    return (int)q_brute_Sf(f1,f2,F,M,0);
#endif
}
#endif /* QFROB_H */
