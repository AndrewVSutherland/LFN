// simd512_bw.h -- _mm512_permutex2var_epi8 (AVX-512 VBMI) from AVX-512 F and BW instructions, for
// AVX-512 CPUs without VBMI (e.g. Skylake-SP, Cascade Lake); simd512.h maps the intrinsic onto it.
#ifndef SIMD512_BW_H
#define SIMD512_BW_H

#include <immintrin.h>

// byte i of the result is byte (idx_i & 127) of the 128-byte table a:b.  Bits 4..6 of idx_i choose one
// of the 8 16-byte lanes of the table, and bits 0..3 a byte in it: each lane is broadcast to all four
// 128-bit lanes, looked up with vpshufb and merged where bits 4..6 select it.
static inline __m512i bw_mm512_permutex2var_epi8 (__m512i a, __m512i idx, __m512i b)
{
    __m512i lo = _mm512_and_si512 (idx, _mm512_set1_epi8 (15));
    __m512i hi = _mm512_and_si512 (_mm512_srli_epi16 (idx, 4), _mm512_set1_epi8 (7));
    __m512i r = _mm512_setzero_si512 ();
#define BW_LANE(L, src) \
    r = _mm512_mask_shuffle_epi8 (r, _mm512_cmpeq_epi8_mask (hi, _mm512_set1_epi8 (L)), \
                                  _mm512_shuffle_i32x4 (src, src, ((L) & 3) * 0x55), lo)
    BW_LANE (0, a); BW_LANE (1, a); BW_LANE (2, a); BW_LANE (3, a);
    BW_LANE (4, b); BW_LANE (5, b); BW_LANE (6, b); BW_LANE (7, b);
#undef BW_LANE
    return r;
}

#endif
