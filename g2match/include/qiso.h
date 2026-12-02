/* qiso.h - explicit F_p-isomorphism test for smooth plane quartics, ported from
 * spq_isomorphism.py (Stoll's method with the scheme-point step replaced by a finite
 * search over rational-point correspondences, which makes the unknown matrix M linear).
 *
 * Every iso of smooth plane quartics is induced by M in GL_3 (canonical embedding).
 * A projective map is pinned down by images of 4 general-position points.  So: fix 4
 * general-position F_p-points on C1, try mapping them to 4 on C2, solve the projective
 * frame equation for M, and VERIFY  f2 o M ~ f1  (i.e. A(M)*f2 proportional to f1, where
 * A(M)=subst_matrix(M)=gl_mat3_to_mat15(M); the DIRECTION matters).
 *
 * Returns: 1 = isomorphic (M witness in *Mout), 0 = not, -1 = no rational-point frame
 * available (caller should use the Fp^k / flex fallback).  Sound: 1 only with a witness.
 * Complete when C1 has >=4 rational points in general position.
 */
#ifndef QISO_H
#define QISO_H
#include <stdint.h>
#include <string.h>
#include "qfields.h"
#include "gl15.h"

#ifdef QISO_INSTR
#include <x86intrin.h>
/* per-thread iso-test instrumentation; the driver flushes these into its own table */
static __thread uint64_t qi_calls,qi_rej_n1,qi_prep_cyc,qi_search_cyc,qi_frames,qi_fb_calls,qi_fb_cyc;
#endif

/* 3x3 inverse mod p (adjugate/det); returns 0 if singular */
static int q_matinv3(const uint32_t M[3][3],uint32_t Inv[3][3],const field_t*F){
    uint32_t p=F->p; uint32_t d=gl_mat3_det(M,F); if(d==0)return 0; uint32_t di=fp_inv(d,F);
    uint32_t Cof[3][3];   /* Cof[i][j] = (-1)^{i+j} minor_ij */
    Cof[0][0]=fp_sub(fp_mul(M[1][1],M[2][2],F),fp_mul(M[1][2],M[2][1],F),p);
    Cof[0][1]=fp_sub(fp_mul(M[1][2],M[2][0],F),fp_mul(M[1][0],M[2][2],F),p);
    Cof[0][2]=fp_sub(fp_mul(M[1][0],M[2][1],F),fp_mul(M[1][1],M[2][0],F),p);
    Cof[1][0]=fp_sub(fp_mul(M[0][2],M[2][1],F),fp_mul(M[0][1],M[2][2],F),p);
    Cof[1][1]=fp_sub(fp_mul(M[0][0],M[2][2],F),fp_mul(M[0][2],M[2][0],F),p);
    Cof[1][2]=fp_sub(fp_mul(M[0][1],M[2][0],F),fp_mul(M[0][0],M[2][1],F),p);
    Cof[2][0]=fp_sub(fp_mul(M[0][1],M[1][2],F),fp_mul(M[0][2],M[1][1],F),p);
    Cof[2][1]=fp_sub(fp_mul(M[0][2],M[1][0],F),fp_mul(M[0][0],M[1][2],F),p);
    Cof[2][2]=fp_sub(fp_mul(M[0][0],M[1][1],F),fp_mul(M[0][1],M[1][0],F),p);
    for(int i=0;i<3;i++)for(int j=0;j<3;j++) Inv[i][j]=fp_mul(Cof[j][i],di,F);  /* adj=Cof^T */
    return 1;
}
/* 3x3 times 3-vector (column) */
static void q_matvec3(const uint32_t M[3][3],const uint32_t v[3],uint32_t out[3],const field_t*F){
    uint32_t p=F->p; for(int i=0;i<3;i++) out[i]=fp_add(fp_add(fp_mul(M[i][0],v[0],F),fp_mul(M[i][1],v[1],F),p),fp_mul(M[i][2],v[2],F),p);
}
/* det of three column vectors */
static uint32_t q_det3cols(const uint32_t a[3],const uint32_t b[3],const uint32_t c[3],const field_t*F){
    uint32_t M[3][3]={{a[0],b[0],c[0]},{a[1],b[1],c[1]},{a[2],b[2],c[2]}}; return gl_mat3_det(M,F);
}

/* projective F_p-points on f=0, normalized (first nonzero coord = 1). pts[][3], returns count. */
static int q_rational_points(const uint32_t f[15],const field_t*F,uint32_t pts[][3]){
    uint32_t p=F->p; int n=0;
    for(uint32_t y=0;y<p;y++)for(uint32_t z=0;z<p;z++) if(qeval_fp(f,1,y,z,F)==0){pts[n][0]=1;pts[n][1]=y;pts[n][2]=z;n++;}
    for(uint32_t z=0;z<p;z++) if(qeval_fp(f,0,1,z,F)==0){pts[n][0]=0;pts[n][1]=1;pts[n][2]=z;n++;}
    if(qeval_fp(f,0,0,1,F)==0){pts[n][0]=0;pts[n][1]=0;pts[n][2]=1;n++;}
    return n;
}
/* first 4 points (indices) with no 3 collinear; returns 1 and fills idx[4], else 0 */
static int q_genpos4(uint32_t pts[][3],int n,const field_t*F,int idx[4]){
    for(int a=0;a<n;a++)for(int b=a+1;b<n;b++)
      for(int c=b+1;c<n;c++){ if(q_det3cols(pts[a],pts[b],pts[c],F)==0)continue;
        for(int d=c+1;d<n;d++){
            if(q_det3cols(pts[a],pts[b],pts[d],F)==0)continue;
            if(q_det3cols(pts[a],pts[c],pts[d],F)==0)continue;
            if(q_det3cols(pts[b],pts[c],pts[d],F)==0)continue;
            idx[0]=a;idx[1]=b;idx[2]=c;idx[3]=d; return 1;
        } }
    return 0;
}
/* projective frame map: unique M (up to scale) with M P_i ~ Q_i for general-position frames.
 * Returns 1 and fills M (nonsingular), else 0. */
static int q_frame_map(const uint32_t P[4][3],const uint32_t Q[4][3],uint32_t M[3][3],const field_t*F){
    uint32_t p=F->p;
    uint32_t L[3][3]={{P[0][0],P[1][0],P[2][0]},{P[0][1],P[1][1],P[2][1]},{P[0][2],P[1][2],P[2][2]}},Li[3][3];
    if(!q_matinv3(L,Li,F))return 0; uint32_t c[3]; q_matvec3(Li,P[3],c,F);
    if(c[0]==0||c[1]==0||c[2]==0)return 0;
    uint32_t T[3][3]={{Q[0][0],Q[1][0],Q[2][0]},{Q[0][1],Q[1][1],Q[2][1]},{Q[0][2],Q[1][2],Q[2][2]}},Ti[3][3];
    if(!q_matinv3(T,Ti,F))return 0; uint32_t d[3]; q_matvec3(Ti,Q[3],d,F);
    if(d[0]==0||d[1]==0||d[2]==0)return 0;
    uint32_t Lp[3][3],Rp[3][3];
    for(int i=0;i<3;i++)for(int k=0;k<3;k++){ Lp[i][k]=fp_mul(c[k],P[k][i],F); Rp[i][k]=fp_mul(d[k],Q[k][i],F); }
    uint32_t Lpi[3][3]; if(!q_matinv3(Lp,Lpi,F))return 0;
    gl_mat3_mul(Rp,Lpi,M,F);
    return gl_mat3_det(M,F)!=0;
}
/* are 15-vectors w,fv proportional over F_p (both nonzero)? */
static int q_proportional(const uint32_t w[15],const uint32_t f[15],const field_t*F){
    uint32_t p=F->p; int j=-1; for(int i=0;i<15;i++) if(f[i]){j=i;break;} if(j<0)return 0;
    if(w[j]==0){ for(int i=0;i<15;i++) if(w[i])return 0; return 0; }  /* w must be nonzero with w[j]!=0 */
    for(int i=0;i<15;i++) if(fp_sub(fp_mul(w[i],f[j],F),fp_mul(f[i],w[j],F),p)!=0)return 0;
    return 1;
}

/* Per-point iso-invariant: the partition of intersection multiplicities of the tangent
 * line T_P with C at its F_p-rational points.  An isomorphism maps P -> phi(P) preserving
 * tangents and intersection multiplicities, so tag(P,C1)==tag(phi(P),C2) is necessary --
 * restricting image candidates to matching tags collapses the frame search.  (p<5: 0.) */
static int q_point_tag(const uint32_t f[15],const uint32_t P[3],const field_t*F){
    uint32_t p=F->p; if(p<5) return 0;
    uint32_t pw[3][5]; for(int v=0;v<3;v++){pw[v][0]=1%p;for(int k=1;k<5;k++)pw[v][k]=fp_mul(pw[v][k-1],P[v],F);}
    uint32_t g[3]={0,0,0};   /* gradient of f at P (tangent line direction) */
    for(int i=0;i<15;i++){ if(!f[i])continue; int a=QMON[i][0],b=QMON[i][1],c=QMON[i][2];
        if(a) g[0]=fp_add(g[0],fp_mul(fp_mul(a%p,f[i],F),fp_mul(fp_mul(pw[0][a-1],pw[1][b],F),pw[2][c],F),F),p);
        if(b) g[1]=fp_add(g[1],fp_mul(fp_mul(b%p,f[i],F),fp_mul(fp_mul(pw[0][a],pw[1][b-1],F),pw[2][c],F),F),p);
        if(c) g[2]=fp_add(g[2],fp_mul(fp_mul(c%p,f[i],F),fp_mul(fp_mul(pw[0][a],pw[1][b],F),pw[2][c-1],F),F),p); }
    int k=g[0]?0:(g[1]?1:2); uint32_t gki=fp_inv(g[k],F);  /* kernel basis of g (the tangent line) */
    uint32_t bas[2][3]; int nb=0;
    for(int i=0;i<3 && nb<2;i++){ if(i==k)continue; uint32_t v[3]={0,0,0}; v[i]=1%p; v[k]=fp_mul(fp_neg(g[i],p),gki,F);
        memcpy(bas[nb++],v,sizeof v); }
    /* R = a kernel vector independent from P */
    uint32_t R[3]; int useb=0;
    { uint32_t*b=bas[0]; int par=1; for(int i=0;i<3&&par;i++)for(int j=i+1;j<3;j++) if(fp_sub(fp_mul(b[i],P[j],F),fp_mul(b[j],P[i],F),p)){par=0;break;} useb=par?1:0; }
    memcpy(R,bas[useb],sizeof R);
    /* h(t)=f(P+tR)=c2 t^2 + c3 t^3 + c4 t^4 (c0=f(P)=0, c1=g.R=0); get c2,c3,c4 from h(1),h(2),h(3) */
    uint32_t P1[3],P2[3],P3[3]; for(int v=0;v<3;v++){P1[v]=fp_add(P[v],R[v],p);P2[v]=fp_add(P[v],fp_mul(2%p,R[v],F),p);P3[v]=fp_add(P[v],fp_mul(3%p,R[v],F),p);}
    uint32_t q1=qeval_fp(f,P1[0],P1[1],P1[2],F), q2=fp_mul(qeval_fp(f,P2[0],P2[1],P2[2],F),fp_inv(4%p,F),F), q3=fp_mul(qeval_fp(f,P3[0],P3[1],P3[2],F),fp_inv(9%p,F),F);
    uint32_t inv2=fp_inv(2%p,F);
    uint32_t c4=fp_mul(fp_add(fp_sub(q1,fp_mul(2%p,q2,F),p),q3,p),inv2,F);   /* (q1-2q2+q3)/2 */
    uint32_t c3=fp_sub(fp_sub(q2,q1,p),fp_mul(3%p,c4,F),p);                  /* (q2-q1)-3c4 */
    uint32_t c2=fp_sub(fp_sub(q1,c3,p),c4,p);
    /* multiplicities of h at each finite t0 (via derivatives) + at infinity (R) */
    int mult[8],nm=0;
    for(uint32_t t0=0;t0<p;t0++){
        uint32_t t2=fp_mul(t0,t0,F),t3=fp_mul(t2,t0,F),t4=fp_mul(t2,t2,F);
        uint32_t h0=fp_add(fp_add(fp_mul(c2,t2,F),fp_mul(c3,t3,F),p),fp_mul(c4,t4,F),p);
        if(h0)continue;
        uint32_t d1=fp_add(fp_add(fp_mul(fp_mul(2%p,c2,F),t0,F),fp_mul(fp_mul(3%p,c3,F),t2,F),p),fp_mul(fp_mul(4%p,c4,F),t3,F),p);
        uint32_t d2=fp_add(fp_add(fp_mul(2%p,c2,F),fp_mul(fp_mul(6%p,c3,F),t0,F),p),fp_mul(fp_mul(12%p,c4,F),t2,F),p);
        uint32_t d3=fp_add(fp_mul(6%p,c3,F),fp_mul(fp_mul(24%p,c4,F),t0,F),p);
        int m=d1?1:(d2?2:(d3?3:4)); if(nm<8)mult[nm++]=m;
    }
    int minf = c4?0:(c3?1:2); if(minf&&nm<8) mult[nm++]=minf;
    /* sort descending and pack (mults <=4) */
    for(int i=0;i<nm;i++)for(int j=i+1;j<nm;j++)if(mult[j]>mult[i]){int s=mult[i];mult[i]=mult[j];mult[j]=s;}
    int tag=0; for(int i=0;i<nm&&i<4;i++) tag=tag*8+mult[i]; return tag;
}

/* P-centric type of the line PQ meeting C: residual quadratic c4 t^2+c3 t+c2 of
 * h(t)=f(P+tQ) (the 2 non-{P,Q} intersection points); split type + P-incidence. Iso-invariant. */
static int q_iline(const uint32_t f[15],const uint32_t P[3],const uint32_t Q[3],const field_t*F){
    uint32_t p=F->p; uint32_t inv2=fp_inv(2%p,F),inv6=fp_inv(6%p,F);
    uint32_t G1,G2,G3,Pt[3];
    for(int j=0;j<3;j++)Pt[j]=fp_add(P[j],Q[j],p);             G1=qeval_fp(f,Pt[0],Pt[1],Pt[2],F);
    for(int j=0;j<3;j++)Pt[j]=fp_add(P[j],fp_mul(2%p,Q[j],F),p); G2=qeval_fp(f,Pt[0],Pt[1],Pt[2],F);
    for(int j=0;j<3;j++)Pt[j]=fp_add(P[j],fp_mul(3%p,Q[j],F),p); G3=qeval_fp(f,Pt[0],Pt[1],Pt[2],F);
    uint32_t g3=fp_mul(fp_add(fp_sub(G3,fp_mul(3%p,G2,F),p),fp_mul(3%p,G1,F),p),inv6,F);
    uint32_t g2=fp_sub(fp_mul(fp_sub(G2,fp_mul(2%p,G1,F),p),inv2,F),fp_mul(3%p,g3,F),p);
    uint32_t g1=fp_sub(fp_sub(G1,g2,p),g3,p);
    if(g3!=0){ uint32_t disc=fp_sub(fp_mul(g2,g2,F),fp_mul(fp_mul(4%p,g3,F),g1,F),p);
        int r=(disc==0)?1:(fp_is_sq(disc,F)?2:3); return 10+r+(g1==0?4:0); }
    if(g2!=0) return 20+(g1==0?4:0);
    return 30+(g1==0?1:0);
}
/* Refined per-point tags: base tangent-tag, refined by the order-independent multiset of
 * (secant type to Q, base-tag of Q) over all other rational points Q.  Iso-invariant, and
 * fine enough to make the frame-search slots ~singletons (no nP^4 blow-up). */
static void q_compute_tags(const uint32_t f[15],uint32_t P[][3],int nP,const field_t*F,int tags[]){
    if(F->p<5){ for(int i=0;i<nP;i++)tags[i]=0; return; }   /* q_iline divides by 6: invalid for p<5 */
    int base[256]; for(int i=0;i<nP;i++) base[i]=q_point_tag(f,P[i],F);
    for(int i=0;i<nP;i++){ uint64_t acc=0;
        for(int j=0;j<nP;j++){ if(j==i)continue; int lt=q_iline(f,P[i],P[j],F);
            uint64_t x=((uint64_t)lt*1000003u + (uint32_t)base[j])*0x9e3779b97f4a7c15ull; x^=x>>29; acc+=x; }
        uint64_t h=((uint64_t)(uint32_t)base[i])*1099511628211ull ^ acc; h^=h>>31;
        tags[i]=(int)(h&0x7fffffff); }
}

/* main test. Mout (3x3) receives a witness with f2 o M ~ f1 when return==1.
 * Returns 1=iso, 0=not, -1=no rational-point frame (use fallback). */
static int q_is_isomorphic(const uint32_t f1[15],const uint32_t f2[15],const field_t*F,uint32_t Mout[3][3]){
    uint32_t p=F->p;
#ifdef QISO_INSTR
    uint64_t qt0=__rdtsc(); qi_calls++;
#endif
    uint32_t P[200][3],Q[200][3]; int nP=q_rational_points(f1,F,P), nQ=q_rational_points(f2,F,Q);
    if(nP!=nQ){
#ifdef QISO_INSTR
        qi_rej_n1++; qi_prep_cyc+=__rdtsc()-qt0;
#endif
        return 0; }
    /* tags of all points; choose the 4 general-position frame points with the RAREST tags
     * (small tag-classes -> small image slots on C2). */
    int *tP=malloc(sizeof(int)*nP),*tagQ=malloc(sizeof(int)*nQ);
    q_compute_tags(f1,P,nP,F,tP);    /* refined tags -> tiny frame slots (no nP^4 blow-up) */
    q_compute_tags(f2,Q,nQ,F,tagQ);
    int *freq=malloc(sizeof(int)*nP); for(int i=0;i<nP;i++){freq[i]=0;for(int j=0;j<nP;j++)if(tP[j]==tP[i])freq[i]++;}
    int *ord=malloc(sizeof(int)*nP); for(int i=0;i<nP;i++)ord[i]=i;
    for(int i=0;i<nP;i++)for(int j=i+1;j<nP;j++)if(freq[ord[j]]<freq[ord[i]]){int s=ord[i];ord[i]=ord[j];ord[j]=s;}
    int ip[4],got=0;   /* greedily take rare-tag points keeping general position */
    for(int oi=0;oi<nP && got<4;oi++){ int cand=ord[oi]; int ok=1;
        for(int a=0;a<got&&ok;a++)for(int b=a+1;b<got&&ok;b++) if(q_det3cols(P[ip[a]],P[ip[b]],P[cand],F)==0)ok=0;
        if(ok) ip[got++]=cand; }
    int tagP[4]; uint32_t P4[4][3];
    if(got<4){ int idx[4]; if(!q_genpos4(P,nP,F,idx)){free(tP);free(tagQ);free(freq);free(ord);
#ifdef QISO_INSTR
        qi_prep_cyc+=__rdtsc()-qt0;
#endif
        return -1;} for(int i=0;i<4;i++)ip[i]=idx[i]; }
    for(int i=0;i<4;i++){ memcpy(P4[i],P[ip[i]],sizeof P4[i]); tagP[i]=tP[ip[i]]; }
    free(tP);free(freq);free(ord);
    int slot[4][200],ns[4]; for(int i=0;i<4;i++){ ns[i]=0; for(int j=0;j<nQ;j++) if(tagQ[j]==tagP[i]) slot[i][ns[i]++]=j; }
#ifdef QISO_INSTR
    { uint64_t qt1=__rdtsc(); qi_prep_cyc+=qt1-qt0; qt0=qt1; }
#endif
    uint32_t Mf2[15];
    for(int ia=0;ia<ns[0];ia++){ int a=slot[0][ia];
      for(int ib=0;ib<ns[1];ib++){ int b=slot[1][ib]; if(b==a)continue;
        for(int ic=0;ic<ns[2];ic++){ int c=slot[2][ic]; if(c==a||c==b)continue; if(q_det3cols(Q[a],Q[b],Q[c],F)==0)continue;
          for(int id=0;id<ns[3];id++){ int d=slot[3][id]; if(d==a||d==b||d==c)continue;
            if(q_det3cols(Q[a],Q[b],Q[d],F)==0||q_det3cols(Q[a],Q[c],Q[d],F)==0||q_det3cols(Q[b],Q[c],Q[d],F)==0)continue;
            uint32_t Q4[4][3]; memcpy(Q4[0],Q[a],sizeof Q4[0]);memcpy(Q4[1],Q[b],sizeof Q4[1]);
            memcpy(Q4[2],Q[c],sizeof Q4[2]);memcpy(Q4[3],Q[d],sizeof Q4[3]);
            uint32_t M[3][3]; if(!q_frame_map(P4,Q4,M,F))continue;
#ifdef QISO_INSTR
            qi_frames++;
#endif
            uint32_t A[225]; gl_mat3_to_mat15(M,A,F); gl_mat15_vec(A,f2,Mf2,F);
            if(q_proportional(Mf2,f1,F)){ memcpy(Mout,M,sizeof(uint32_t[3][3])); free(tagQ);
#ifdef QISO_INSTR
                qi_search_cyc+=__rdtsc()-qt0;
#endif
                return 1; }
        } } } }
    free(tagQ);
#ifdef QISO_INSTR
    qi_search_cyc+=__rdtsc()-qt0;
#endif
    return 0;
}
#endif /* QISO_H */
