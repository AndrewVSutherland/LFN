/* n2simd.h - 16-bit/32-wide AVX-512 #X(Fp^2) kernel for plane quartics,
 * the Fp^2 analogue of pcount_N3_simd16 (see pcount.c).
 *
 * Structure: transform f so [1:0:0] is on X (fp[0]=0); for each y in Fp^2
 * (32 lanes of (a0,a1) with y = a0 + a1*w, w^2 = r a fixed Fp nonresidue)
 * the affine slice f(x,y,1) is a CUBIC in x; its Fp^2 root count is
 * cub2[gamma] with gamma = Bt^2/(27 At^3) for the depressed invariants
 * At = 3 c1 c3 - c2^2,  Bt = 2 c2^3 + 27 c0 c3^2 - 9 c1 c2 c3
 * (the count of a monic x^3+Ax+B over a field depends only on B^2/A^3).
 * Special lanes (c3=0, At=0 or Bt=0, ~3/p^2 of lanes) and the z=0 line are
 * counted by brute evaluation over Fp^2.  Total = sum + line + 1.
 *
 * Fp^2 inverse is conj/norm: (a+bw)^p = a-bw, N = a^2 - r b^2 in Fp, and
 * 1/N is a single-register VPERMW (=> p <= 31, same ceiling as the N3
 * kernel; 16-bit arithmetic is exact since 2(p-1)^2 < 2^16).
 * p >= 5 only (the depression divides by 27); battery uses the exact
 * g3_n2_p3 at p=3.  Returns -1 if X has no Fp point (caller falls back
 * to count_quartic_fp2_u16).
 *
 * The context holds only scalars/pointers (it lives inside malloc'd
 * containers); SIMD constants are built on the stack per call.
 * Include after pcount.c (uses field_t, fp_*, find_fp_point, make_M_fp,
 * transform_f, and the v3w16 helpers vmod16/vaddp16/vsubp16).
 */
#ifndef N2SIMD_H
#define N2SIMD_H
#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#if SIMD512_AVX512

typedef struct {
    uint32_t p, r;                /* Fp^2 = Fp[w], w^2 = r (nonresidue) */
    field_t F;
    uint16_t finv16[32];          /* Fp inverse (VPERMW table) */
    uint8_t *cub2;                /* p^2 (+pad): roots of generic depressed cubic by gamma */
    uint8_t *issq2;               /* p^2: squares in Fp^2 (closed-form edge cases) */
    uint16_t dec0[992],dec1[992]; /* lane i -> y=(i%p, i/p), padded to 32 */
} n2d_t;

typedef struct { uint32_t a,b; } n2fp2;
static inline n2fp2 n2_mk(uint32_t a,uint32_t b){ return (n2fp2){a,b}; }
static inline int n2_isz(n2fp2 x){ return x.a==0&&x.b==0; }
static inline n2fp2 n2_add(n2fp2 x,n2fp2 y,const field_t*F){ return (n2fp2){fp_add(x.a,y.a,F->p),fp_add(x.b,y.b,F->p)}; }
static inline n2fp2 n2_sub(n2fp2 x,n2fp2 y,const field_t*F){ uint32_t p=F->p; return (n2fp2){fp_add(x.a,p-y.a==p?0:p-y.a,p),fp_add(x.b,p-y.b==p?0:p-y.b,p)}; }
static inline n2fp2 n2_mul(n2fp2 x,n2fp2 y,uint32_t r,const field_t*F){
    uint32_t a=fp_add(fp_mul(x.a,y.a,F),fp_mul(r,fp_mul(x.b,y.b,F),F),F->p);
    uint32_t b=fp_add(fp_mul(x.a,y.b,F),fp_mul(x.b,y.a,F),F->p);
    return (n2fp2){a,b};
}
static inline n2fp2 n2_scal(n2fp2 x,uint32_t s,const field_t*F){ return (n2fp2){fp_mul(x.a,s,F),fp_mul(x.b,s,F)}; }
static inline uint32_t n2_enc(n2fp2 x,uint32_t p){ return x.a+x.b*p; }

/* #roots in Fp^2 of c3 x^3 + c2 x^2 + c1 x + c0 by brute (special lanes,
 * line, and table build double-checks); handles degree < 3 uniformly */
static int n2_cubic_brute(n2fp2 c3,n2fp2 c2,n2fp2 c1,n2fp2 c0,uint32_t r,const field_t*F){
    uint32_t p=F->p; int n=0;
    for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++){
        n2fp2 x=n2_mk(a,b);
        n2fp2 v=n2_add(n2_mul(n2_add(n2_mul(n2_add(n2_mul(c3,x,r,F),c2,F),x,r,F),c1,F),x,r,F),c0,F);
        if(n2_isz(v))n++;
    }
    return n;
}

/* x^e in Fp^2 (edge cases only) */
static n2fp2 n2_pow(n2fp2 x,uint64_t e,uint32_t r,const field_t*F){
    n2fp2 acc=n2_mk(1%F->p,0);
    while(e){ if(e&1)acc=n2_mul(acc,x,r,F); x=n2_mul(x,x,r,F); e>>=1; }
    return acc;
}
static inline n2fp2 n2_inv(n2fp2 x,uint32_t r,const field_t*F){   /* conj/norm */
    uint32_t p=F->p;
    uint32_t N=fp_add(fp_mul(x.a,x.a,F),p-fp_mul(r,fp_mul(x.b,x.b,F),F),p);
    uint32_t Ni=fp_inv(N,F);
    return n2_mk(fp_mul(x.a,Ni,F),fp_mul(x.b?p-x.b:0,Ni,F));
}
/* #roots in Fp^2 of c3 x^3 + c2 x^2 + c1 x + c0, closed form (mirror of
 * count_cubic_fp3); for p != 3, 3 | p^2-1 always, so At=0,Bt!=0 is a cube test */
static int n2_count_cubic(n2fp2 c3,n2fp2 c2,n2fp2 c1,n2fp2 c0,const n2d_t*d){
    const field_t*F=&d->F; uint32_t p=d->p,r=d->r; uint64_t q=(uint64_t)p*p;
    if(n2_isz(c3)){
        if(n2_isz(c2)){ if(n2_isz(c1)) return n2_isz(c0)?(int)q:0; return 1; }
        n2fp2 disc=n2_sub(n2_mul(c1,c1,r,F),n2_scal(n2_mul(c2,c0,r,F),4%p,F),F);
        if(n2_isz(disc))return 1; return d->issq2[n2_enc(disc,p)]?2:0;
    }
    n2fp2 At=n2_sub(n2_scal(n2_mul(c1,c3,r,F),3%p,F),n2_mul(c2,c2,r,F),F);
    n2fp2 c2sq=n2_mul(c2,c2,r,F);
    n2fp2 Bt=n2_sub(n2_add(n2_scal(n2_mul(c2sq,c2,r,F),2%p,F),
                           n2_scal(n2_mul(c0,n2_mul(c3,c3,r,F),r,F),27%p,F),F),
                    n2_scal(n2_mul(n2_mul(c1,c2,r,F),c3,r,F),9%p,F),F);
    if(n2_isz(At)){
        if(n2_isz(Bt))return 1;
        n2fp2 nb=n2_sub(n2_mk(0,0),Bt,F);
        n2fp2 t=n2_pow(nb,(q-1)/3,r,F);
        return (t.a==1%p&&t.b==0)?3:0;
    }
    if(n2_isz(Bt)){ n2fp2 m3=n2_sub(n2_mk(0,0),n2_scal(At,3%p,F),F); return d->issq2[n2_enc(m3,p)]?3:1; }
    n2fp2 At3=n2_mul(n2_mul(At,At,r,F),At,r,F);
    n2fp2 denom=n2_scal(At3,27%p,F);
    n2fp2 gamma=n2_mul(n2_mul(Bt,Bt,r,F),n2_inv(denom,r,F),r,F);
    return d->cub2[n2_enc(gamma,p)];
}

static void n2d_init(n2d_t*d,uint32_t p){
    d->p=p; field_init(&d->F,p); const field_t*F=&d->F;
    uint32_t r=0; for(uint32_t a=2;a<p;a++) if(!fp_is_sq(a,F)){r=a;break;}
    d->r=r;
    d->finv16[0]=0; for(uint32_t a=1;a<p&&a<32;a++) d->finv16[a]=(uint16_t)fp_inv(a,F);
    for(uint32_t a=p;a<32;a++) d->finv16[a]=0;
    uint32_t p2=p*p;
    d->cub2=calloc(p2+4,1);                  /* +4 pad for SIMD 32-bit gather */
    /* squares in Fp^2 (kept: closed-form edge cases) + nonsquare rep */
    uint8_t *issq2=calloc(p2,1); issq2[0]=1;
    for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++){ n2fp2 x=n2_mk(a,b); if(n2_isz(x))continue;
        issq2[n2_enc(n2_mul(x,x,r,F),p)]=1; }
    n2fp2 nsr2=n2_mk(0,0); for(uint32_t i=1;i<p2&&n2_isz(nsr2);i++) if(!issq2[i]) nsr2=n2_mk(i%p,i/p);
    d->issq2=issq2;
    memset(d->dec0,0,sizeof d->dec0); memset(d->dec1,0,sizeof d->dec1);
    for(uint32_t i=0;i<p2;i++){ d->dec0[i]=(uint16_t)(i%p); d->dec1[i]=(uint16_t)(i/p); }
    n2fp2 one=n2_mk(1%p,0);
    for(int which=0;which<2;which++){ n2fp2 A=which?nsr2:one;
        for(uint32_t b0=0;b0<p;b0++)for(uint32_t b1=0;b1<p;b1++){
            n2fp2 B=n2_mk(b0,b1); if(n2_isz(B)&&n2_isz(A))continue;
            n2fp2 A3=n2_mul(n2_mul(A,A,r,F),A,r,F); if(n2_isz(A3))continue;
            /* gamma = B^2/A^3; inverse of A3 = conj/norm */
            uint32_t N=fp_add(fp_mul(A3.a,A3.a,F),p-fp_mul(r,fp_mul(A3.b,A3.b,F),F),p);
            uint32_t Ni=fp_inv(N,F);
            n2fp2 A3i=n2_mk(fp_mul(A3.a,Ni,F),fp_mul(p-A3.b==p?0:p-A3.b,Ni,F));
            n2fp2 g=n2_mul(n2_mul(B,B,r,F),A3i,r,F);
            d->cub2[n2_enc(g,p)]=(uint8_t)n2_cubic_brute(one,n2_mk(0,0),A,B,r,F);
        } }
}
static void n2d_free(n2d_t*d){ free(d->cub2); free(d->issq2); }

typedef struct { __m512i a,b; } v2w;
static inline v2w v2w_addf(v2w x,v2w y,__m512i p16){ return (v2w){vaddp16(x.a,y.a,p16),vaddp16(x.b,y.b,p16)}; }
static inline v2w v2w_subf(v2w x,v2w y,__m512i p16){ return (v2w){vsubp16(x.a,y.a,p16),vsubp16(x.b,y.b,p16)}; }
static inline v2w v2w_smul(v2w x,__m512i s,__m512i M16,__m512i p16){
    return (v2w){vmod16(_mm512_mullo_epi16(x.a,s),M16,p16),vmod16(_mm512_mullo_epi16(x.b,s),M16,p16)}; }
static inline v2w v2w_mul(v2w x,v2w y,__m512i rv,__m512i M16,__m512i p16){
    /* (x.a y.a + r * (x.b y.b mod p)) , (x.a y.b + x.b y.a): both < 2(p-1)^2 < 2^16 */
    __m512i bb=vmod16(_mm512_mullo_epi16(x.b,y.b),M16,p16);
    __m512i a=vmod16(_mm512_add_epi16(_mm512_mullo_epi16(x.a,y.a),_mm512_mullo_epi16(rv,bb)),M16,p16);
    __m512i b=vmod16(_mm512_add_epi16(_mm512_mullo_epi16(x.a,y.b),_mm512_mullo_epi16(x.b,y.a)),M16,p16);
    return (v2w){a,b};
}
static inline __mmask32 v2w_isz(v2w x){ __m512i z=_mm512_setzero_si512();
    return _mm512_cmpeq_epi16_mask(x.a,z)&_mm512_cmpeq_epi16_mask(x.b,z); }
/* inverse: conj/norm, norm in Fp, 1/N by VPERMW */
static inline v2w v2w_inv(v2w x,__m512i rv,__m512i finv_vec,__m512i M16,__m512i p16){
    __m512i a2=vmod16(_mm512_mullo_epi16(x.a,x.a),M16,p16);
    __m512i rb2=vmod16(_mm512_mullo_epi16(rv,vmod16(_mm512_mullo_epi16(x.b,x.b),M16,p16)),M16,p16);
    __m512i N=vsubp16(a2,rb2,p16);
    __m512i ninv=_mm512_permutexvar_epi16(N,finv_vec);
    __m512i negb=vsubp16(_mm512_setzero_si512(),x.b,p16);
    return (v2w){vmod16(_mm512_mullo_epi16(x.a,ninv),M16,p16),vmod16(_mm512_mullo_epi16(negb,ninv),M16,p16)};
}

/* #X(Fp^2), 5 <= p <= 31; -1 if X has no Fp point (caller falls back).
 * pt0: known rational point on f (e.g. from n1d_count_pt), or NULL /
 * pt0[2]==UINT32_MAX to search here. */
static long pcount_N2_simd16(const uint32_t f[15],const n2d_t*d,const uint32_t*pt0){
    const field_t*F=&d->F; uint32_t p=d->p, r=d->r, pt[3], fp[15], M[3][3];
    if(pt0&&pt0[2]!=UINT32_MAX){ pt[0]=pt0[0]; pt[1]=pt0[1]; pt[2]=pt0[2]; }
    else if(!find_fp_point(f,F,pt)) return -1;
    make_M_fp(M,pt,F); transform_f(fp,f,M,F);
    __m512i p16=_mm512_set1_epi16((short)p);
    __m512i M16=_mm512_set1_epi16((short)(uint16_t)(65536u/p));
    __m512i rv=_mm512_set1_epi16((short)r);
    __m512i finv_vec=_mm512_loadu_si512(d->finv16);
    __m512i F1=_mm512_set1_epi16(fp[1]),F2=_mm512_set1_epi16(fp[2]),F3=_mm512_set1_epi16(fp[3]),F4=_mm512_set1_epi16(fp[4]),
            F5=_mm512_set1_epi16(fp[5]),F6=_mm512_set1_epi16(fp[6]),F7=_mm512_set1_epi16(fp[7]),F8=_mm512_set1_epi16(fp[8]),
            F9=_mm512_set1_epi16(fp[9]),F10=_mm512_set1_epi16(fp[10]),F11=_mm512_set1_epi16(fp[11]),F12=_mm512_set1_epi16(fp[12]),
            F13=_mm512_set1_epi16(fp[13]),F14=_mm512_set1_epi16(fp[14]);
    __m512i three=_mm512_set1_epi16(3%p),two=_mm512_set1_epi16(2%p),s27=_mm512_set1_epi16(27%p),s9=_mm512_set1_epi16(9%p);
    __m512i bytemask=_mm512_set1_epi32(0xFF);
    uint32_t p2=p*p;
    const uint16_t*dec0=d->dec0,*dec1=d->dec1;
    long total=0;
    for(uint32_t base=0;base<p2;base+=32){
        uint32_t lanes=(base+32<=p2)?32:(p2-base);
        __mmask32 vm=(lanes==32)?0xFFFFFFFFu:((1u<<lanes)-1u);
        v2w y={_mm512_loadu_si512(dec0+base),_mm512_loadu_si512(dec1+base)};
        v2w y2=v2w_mul(y,y,rv,M16,p16), y3=v2w_mul(y2,y,rv,M16,p16), y4=v2w_mul(y2,y2,rv,M16,p16);
        v2w c3=v2w_smul(y,F1,M16,p16); c3.a=vaddp16(c3.a,F2,p16);
        v2w c2=v2w_addf(v2w_smul(y2,F3,M16,p16),v2w_smul(y,F4,M16,p16),p16); c2.a=vaddp16(c2.a,F5,p16);
        v2w c1=v2w_addf(v2w_addf(v2w_smul(y3,F6,M16,p16),v2w_smul(y2,F7,M16,p16),p16),v2w_smul(y,F8,M16,p16),p16); c1.a=vaddp16(c1.a,F9,p16);
        v2w c0=v2w_addf(v2w_addf(v2w_addf(v2w_smul(y4,F10,M16,p16),v2w_smul(y3,F11,M16,p16),p16),v2w_smul(y2,F12,M16,p16),p16),v2w_smul(y,F13,M16,p16),p16); c0.a=vaddp16(c0.a,F14,p16);
        v2w c1c3=v2w_mul(c1,c3,rv,M16,p16), c2sq=v2w_mul(c2,c2,rv,M16,p16);
        v2w At=v2w_subf(v2w_smul(c1c3,three,M16,p16),c2sq,p16);
        v2w c2cu=v2w_mul(c2sq,c2,rv,M16,p16), c3sq=v2w_mul(c3,c3,rv,M16,p16), c0c3sq=v2w_mul(c0,c3sq,rv,M16,p16);
        v2w c1c2=v2w_mul(c1,c2,rv,M16,p16), c1c2c3=v2w_mul(c1c2,c3,rv,M16,p16);
        v2w Bt=v2w_subf(v2w_addf(v2w_smul(c2cu,two,M16,p16),v2w_smul(c0c3sq,s27,M16,p16),p16),v2w_smul(c1c2c3,s9,M16,p16),p16);
        __mmask32 special=(v2w_isz(c3)|v2w_isz(At)|v2w_isz(Bt))&vm;
        __mmask32 generic=vm&~special;
        v2w At3=v2w_mul(v2w_mul(At,At,rv,M16,p16),At,rv,M16,p16);
        v2w denom=v2w_smul(At3,s27,M16,p16);
        v2w dinv=v2w_inv(denom,rv,finv_vec,M16,p16);
        v2w gamma=v2w_mul(v2w_mul(Bt,Bt,rv,M16,p16),dinv,rv,M16,p16);
        __m512i idx=_mm512_add_epi16(gamma.a,_mm512_mullo_epi16(gamma.b,p16));
        __m512i idxlo=_mm512_cvtepu16_epi32(_mm512_castsi512_si256(idx));
        __m512i idxhi=_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(idx,1));
        __m512i rawlo=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),(__mmask16)generic,idxlo,d->cub2,1);
        __m512i rawhi=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),(__mmask16)(generic>>16),idxhi,d->cub2,1);
        total+=(long)_mm512_reduce_add_epi32(_mm512_and_si512(rawlo,bytemask));
        total+=(long)_mm512_reduce_add_epi32(_mm512_and_si512(rawhi,bytemask));
        if(special){
            for(int l=0;l<32;l++) if((special>>l)&1u){
                n2fp2 yy=n2_mk(dec0[base+l],dec1[base+l]);
                n2fp2 yy2=n2_mul(yy,yy,r,F),yy3=n2_mul(yy2,yy,r,F),yy4=n2_mul(yy2,yy2,r,F);
                n2fp2 d3=n2_add(n2_scal(yy,fp[1],F),n2_mk(fp[2],0),F);
                n2fp2 d2=n2_add(n2_add(n2_scal(yy2,fp[3],F),n2_scal(yy,fp[4],F),F),n2_mk(fp[5],0),F);
                n2fp2 d1=n2_add(n2_add(n2_add(n2_scal(yy3,fp[6],F),n2_scal(yy2,fp[7],F),F),n2_scal(yy,fp[8],F),F),n2_mk(fp[9],0),F);
                n2fp2 d0=n2_add(n2_add(n2_add(n2_add(n2_scal(yy4,fp[10],F),n2_scal(yy3,fp[11],F),F),n2_scal(yy2,fp[12],F),F),n2_scal(yy,fp[13],F),F),n2_mk(fp[14],0),F);
                total+=n2_count_cubic(d3,d2,d1,d0,d); } }
    }
    /* line z=0 (cubic in x at y=1) + the point [1:0:0] */
    total+=n2_count_cubic(n2_mk(fp[1],0),n2_mk(fp[3],0),n2_mk(fp[6],0),n2_mk(fp[10],0),d);
    return total+1;
}
#endif /* SIMD512_AVX512 */
#endif /* N2SIMD_H */
