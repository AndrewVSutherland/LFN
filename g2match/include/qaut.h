/* qaut.h - count the Fp-automorphism group of a smooth plane quartic, and an
 * Fp^3 / Frobenius fallback for the (rare) curves with <4 general-position Fp-points.
 *
 * |Aut_PGL(C)| = #{ M in PGL_3(Fp) : f o M ~ f } is computed by FRAME COUNTING:
 * fix 4 general-position Fp-points P4 on C; every projective automorphism M is
 * determined by the ordered projective image tuple M.P4, which (since M preserves
 * tangents) consists of rational points whose point-tags match those of P4.  So we
 * enumerate ordered tag-matched general-position image tuples Q4, solve the frame
 * map M, and count those with A(M)f ~ f.  The identity is the tuple Q4=P4, counted
 * once -- so the count is exactly |Aut_PGL| (a PROJECTIVE count; scalar matrices all
 * collapse to the identity tuple).  Orbit size in forms = |GL_3(Fp)| / |Aut_PGL|.
 */
#ifndef QAUT_H
#define QAUT_H
#include <stdint.h>
#include <string.h>
#include "qiso.h"

/* |Aut_PGL(C)| via an Fp-rational frame.  Returns the count >=1, or -1 if C has
 * <4 general-position Fp-points (caller uses q_count_aut_fpk). */
static long q_count_aut_fp(const uint32_t f[15],const field_t*F){
    uint32_t P[200][3]; int nP=q_rational_points(f,F,P);
    int *tP=malloc(sizeof(int)*nP);
    q_compute_tags(f,P,nP,F,tP);     /* refined tags -> small frame slots */
    int *freq=malloc(sizeof(int)*nP); for(int i=0;i<nP;i++){freq[i]=0;for(int j=0;j<nP;j++)if(tP[j]==tP[i])freq[i]++;}
    int *ord=malloc(sizeof(int)*nP); for(int i=0;i<nP;i++)ord[i]=i;
    for(int i=0;i<nP;i++)for(int j=i+1;j<nP;j++)if(freq[ord[j]]<freq[ord[i]]){int s=ord[i];ord[i]=ord[j];ord[j]=s;}
    int ip[4],got=0;
    for(int oi=0;oi<nP && got<4;oi++){ int cand=ord[oi]; int ok=1;
        for(int a=0;a<got&&ok;a++)for(int b=a+1;b<got&&ok;b++) if(q_det3cols(P[ip[a]],P[ip[b]],P[cand],F)==0)ok=0;
        if(ok) ip[got++]=cand; }
    if(got<4){ int idx[4]; if(!q_genpos4(P,nP,F,idx)){free(tP);free(freq);free(ord);return -1;} for(int i=0;i<4;i++)ip[i]=idx[i]; }
    int tagP[4]; uint32_t P4[4][3];
    for(int i=0;i<4;i++){ memcpy(P4[i],P[ip[i]],sizeof P4[i]); tagP[i]=tP[ip[i]]; }
    int slot[4][200],ns[4]; for(int i=0;i<4;i++){ ns[i]=0; for(int j=0;j<nP;j++) if(tP[j]==tagP[i]) slot[i][ns[i]++]=j; }
    free(tP);free(freq);free(ord);
    long cnt=0; uint32_t Mf[15];
    for(int ia=0;ia<ns[0];ia++){ int a=slot[0][ia];
      for(int ib=0;ib<ns[1];ib++){ int b=slot[1][ib]; if(b==a)continue;
        for(int ic=0;ic<ns[2];ic++){ int c=slot[2][ic]; if(c==a||c==b)continue; if(q_det3cols(P[a],P[b],P[c],F)==0)continue;
          for(int id=0;id<ns[3];id++){ int d=slot[3][id]; if(d==a||d==b||d==c)continue;
            if(q_det3cols(P[a],P[b],P[d],F)==0||q_det3cols(P[a],P[c],P[d],F)==0||q_det3cols(P[b],P[c],P[d],F)==0)continue;
            uint32_t Q4[4][3]; memcpy(Q4[0],P[a],sizeof Q4[0]);memcpy(Q4[1],P[b],sizeof Q4[1]);
            memcpy(Q4[2],P[c],sizeof Q4[2]);memcpy(Q4[3],P[d],sizeof Q4[3]);
            uint32_t M[3][3]; if(!q_frame_map(P4,Q4,M,F))continue;
            uint32_t A[225]; gl_mat3_to_mat15(M,A,F); gl_mat15_vec(A,f,Mf,F);
            if(q_proportional(Mf,f,F)) cnt++;
        } } } }
    return cnt;
}
#endif /* QAUT_H */
