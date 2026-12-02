/* n1dot.h - AVX-512 #X(Fp) by the monomial dot-product (transpose) method,
 * extracted from n1simd.c for the search battery.
 *
 * Per prime, precompute the 15 x (p^2+p+1) matrix M[i][j] = monomial_i(point_j)
 * mod p; then #X(Fp)(f) = #{ j : sum_i f_i*M[i][j] == 0 mod p }.  No rational
 * point, no transform, no branches: uniform for every curve (incl. singular).
 * Measured vs scalar pcount_N1: 20x at p=13, ~4x at p=73 (n1simd bench).
 *
 * The struct holds only scalars (it lives inside malloc'd containers, which
 * are not 64B-aligned); the SIMD constants are built on the stack per call.
 *
 * Include after pcount.c (uses QMON, simd_base_t, vmod_p from quartic_simd.h).
 */
#ifndef N1DOT_H
#define N1DOT_H

typedef struct { uint32_t p, np, npad, pinv32; uint32_t *M; } n1d_t;

static void n1d_init(n1d_t*d, uint32_t p){
    d->p=p; d->np=p*p+p+1; d->npad=((d->np+15)/16)*16;
    d->pinv32=(uint32_t)((((uint64_t)1)<<32)/p);
    d->M=aligned_alloc(64, (size_t)15*d->npad*sizeof(uint32_t));
    memset(d->M,0,(size_t)15*d->npad*sizeof(uint32_t));
    /* projective points: z=1 (p^2), z=0,y=1 (p), [1:0:0] (1) -- cold init,
     * plain % arithmetic */
    uint32_t j=0, pts[3];
    #define N1D_ADDPT(X,Y,Z) do{ pts[0]=(X);pts[1]=(Y);pts[2]=(Z); \
        for(int i=0;i<15;i++){ uint64_t v=1%p; \
            for(int e=0;e<QMON[i][0];e++) v=v*pts[0]%p; \
            for(int e=0;e<QMON[i][1];e++) v=v*pts[1]%p; \
            for(int e=0;e<QMON[i][2];e++) v=v*pts[2]%p; \
            d->M[(size_t)i*d->npad + j]=(uint32_t)v; } j++; }while(0)
    for(uint32_t x=0;x<p;x++)for(uint32_t y=0;y<p;y++) N1D_ADDPT(x,y,1);
    for(uint32_t x=0;x<p;x++) N1D_ADDPT(x,1,0);
    N1D_ADDPT(1,0,0);
    #undef N1D_ADDPT
}
static void n1d_free(n1d_t*d){ free(d->M); }

/* count + first rational point (pt[2]=UINT32_MAX if none): the zero lanes ARE
 * the points, so a downstream transform-based kernel (N2/N3) gets its base
 * point for free instead of paying find_fp_point (~1.6k cyc at p=13).
 * Point order matches n1d_init: j<p^2 -> (j/p, j%p, 1); then (j-p^2,1,0); then (1,0,0). */
static inline uint32_t n1d_count_pt(const uint32_t f[15], const n1d_t*d, uint32_t pt[3]){
    uint32_t total=0, np=d->np, npad=d->npad, p=d->p, first=UINT32_MAX;
    simd_base_t B;
    B.p_vec=_mm512_set1_epi32((int)p);
    B.r_vec=_mm512_setzero_si512();
    B.pinv32_vec=_mm512_set1_epi32((int)d->pinv32);
    B.zero_vec=_mm512_setzero_si512();
    B.mask_hi32x64=_mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    __m512i F[15]; for(int i=0;i<15;i++)F[i]=_mm512_set1_epi32((int)f[i]);
    for(uint32_t blk=0; blk<npad; blk+=16){
        __m512i acc=_mm512_setzero_si512();
        const uint32_t*base=d->M+blk;
        for(int i=0;i<15;i++){
            __m512i m=_mm512_load_si512((const void*)(base + (size_t)i*npad));
            acc=_mm512_add_epi32(acc,_mm512_mullo_epi32(F[i],m));
        }
        __m512i r=vmod_p(acc,&B);
        __mmask16 z=_mm512_cmpeq_epi32_mask(r,B.zero_vec);
        uint32_t valid = (blk+16<=np)?0xFFFFu : ((1u<<(np-blk))-1);
        uint32_t zz=(uint32_t)z & valid;
        if(zz&&first==UINT32_MAX) first=blk+(uint32_t)__builtin_ctz(zz);
        total += _mm_popcnt_u32(zz);
    }
    if(first==UINT32_MAX){ pt[0]=pt[1]=0; pt[2]=UINT32_MAX; }
    else if(first<p*p){ pt[0]=first/p; pt[1]=first%p; pt[2]=1; }
    else if(first<p*p+p){ pt[0]=first-p*p; pt[1]=1; pt[2]=0; }
    else { pt[0]=1; pt[1]=0; pt[2]=0; }
    return total;
}
static inline uint32_t n1d_count(const uint32_t f[15], const n1d_t*d){
    simd_base_t B;
    B.p_vec=_mm512_set1_epi32((int)d->p);
    B.r_vec=_mm512_setzero_si512();
    B.pinv32_vec=_mm512_set1_epi32((int)d->pinv32);
    B.zero_vec=_mm512_setzero_si512();
    B.mask_hi32x64=_mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    uint32_t total=0, np=d->np, npad=d->npad;
    __m512i F[15]; for(int i=0;i<15;i++)F[i]=_mm512_set1_epi32((int)f[i]);
    for(uint32_t blk=0; blk<npad; blk+=16){
        __m512i acc=_mm512_setzero_si512();
        const uint32_t*base=d->M+blk;
        for(int i=0;i<15;i++){
            __m512i m=_mm512_load_si512((const void*)(base + (size_t)i*npad));
            acc=_mm512_add_epi32(acc,_mm512_mullo_epi32(F[i],m));
        }
        __m512i r=vmod_p(acc,&B);
        __mmask16 z=_mm512_cmpeq_epi32_mask(r,B.zero_vec);
        uint32_t valid = (blk+16<=np)?0xFFFFu : ((1u<<(np-blk))-1);
        total += _mm_popcnt_u32((uint32_t)z & valid);
    }
    return total;
}
#endif /* N1DOT_H */
