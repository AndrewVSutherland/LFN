/* quartic_simd.h - AVX-512 primitives shared by quartic_u8.c and quartic_u16.c.
 *
 * Provides:
 *   vfp2_t          - SIMD vector of 16 fp2_t elements (a and b split across
 *                     two zmm registers).
 *   simd_base_t     - shared SIMD context (Barrett constants and broadcasts).
 *   vmod_p          - 32-bit-lane Barrett reduction.
 *   vfp2_add/sub/mul/smul - elementwise fp2 operations on 16 lanes.
 *
 * The u8 and u16 paths define their own outer context structs containing
 * 'simd_base_t base' as the first field plus additional tables (fp_inv,
 * cubic, fp2_inv_tbl); SIMD primitive call sites pass '&ctx->base'.
 *
 * Uses AVX-512F/BW/DQ/VL, or their AVX2/SSE2 versions (simd512.h).  No IFMA dependency.
 */

#ifndef QUARTIC_SIMD_H
#define QUARTIC_SIMD_H

#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#include <stdint.h>

typedef struct { __m512i a, b; } vfp2_t;

typedef struct {
    __m512i p_vec;          /* broadcast p              */
    __m512i r_vec;           /* broadcast r (Fp non-residue used for Fp^2) */
    __m512i pinv32_vec;     /* broadcast floor(2^32/p)  */
    __m512i zero_vec;        /* broadcast 0             */
    __m512i mask_hi32x64;    /* 0xFFFFFFFF00000000 in each 64-bit lane */
} simd_base_t;

static inline __m512i vmod_p(__m512i a, simd_base_t *c) {
    __m512i mul_lo = _mm512_mul_epu32(a, c->pinv32_vec);
    __m512i a_hi   = _mm512_srli_epi64(a, 32);
    __m512i pi_hi  = _mm512_srli_epi64(c->pinv32_vec, 32);
    __m512i mul_hi = _mm512_mul_epu32(a_hi, pi_hi);
    __m512i q_lo   = _mm512_srli_epi64(mul_lo, 32);
    __m512i q_hi   = _mm512_and_si512(mul_hi, c->mask_hi32x64);
    __m512i q      = _mm512_or_si512(q_lo, q_hi);
    __m512i qp     = _mm512_mullo_epi32(q, c->p_vec);
    __m512i r      = _mm512_sub_epi32(a, qp);
    __mmask16 m    = _mm512_cmpge_epu32_mask(r, c->p_vec);
    return _mm512_mask_sub_epi32(r, m, r, c->p_vec);
}

static inline vfp2_t vfp2_add(vfp2_t x, vfp2_t y, simd_base_t *c) {
    __m512i na = _mm512_add_epi32(x.a, y.a);
    __m512i nb = _mm512_add_epi32(x.b, y.b);
    __mmask16 ma = _mm512_cmpge_epu32_mask(na, c->p_vec);
    __mmask16 mb = _mm512_cmpge_epu32_mask(nb, c->p_vec);
    return (vfp2_t){_mm512_mask_sub_epi32(na, ma, na, c->p_vec),
                    _mm512_mask_sub_epi32(nb, mb, nb, c->p_vec)};
}

static inline vfp2_t vfp2_sub(vfp2_t x, vfp2_t y, simd_base_t *c) {
    __mmask16 ma = _mm512_cmplt_epu32_mask(x.a, y.a);
    __mmask16 mb = _mm512_cmplt_epu32_mask(x.b, y.b);
    __m512i na = _mm512_sub_epi32(x.a, y.a);
    __m512i nb = _mm512_sub_epi32(x.b, y.b);
    return (vfp2_t){_mm512_mask_add_epi32(na, ma, na, c->p_vec),
                    _mm512_mask_add_epi32(nb, mb, nb, c->p_vec)};
}

static inline vfp2_t vfp2_mul(vfp2_t x, vfp2_t y, simd_base_t *c) {
    __m512i ac  = _mm512_mullo_epi32(x.a, y.a);
    __m512i bd  = _mm512_mullo_epi32(x.b, y.b);
    __m512i ad  = _mm512_mullo_epi32(x.a, y.b);
    __m512i bc  = _mm512_mullo_epi32(x.b, y.a);
    __m512i bdr = _mm512_mullo_epi32(bd, c->r_vec);
    return (vfp2_t){vmod_p(_mm512_add_epi32(ac, bdr), c),
                    vmod_p(_mm512_add_epi32(ad, bc),  c)};
}

/* Multiply by an Fp scalar broadcast in s_vec. */
static inline vfp2_t vfp2_smul(vfp2_t x, __m512i s_vec, simd_base_t *c) {
    return (vfp2_t){vmod_p(_mm512_mullo_epi32(x.a, s_vec), c),
                    vmod_p(_mm512_mullo_epi32(x.b, s_vec), c)};
}

#endif /* QUARTIC_SIMD_H */
