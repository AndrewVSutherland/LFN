// simd512_test.c -- compare each emulated intrinsic in simd512_emu.h, and the AVX-512 BW version of
// _mm512_permutex2var_epi8 in simd512_bw.h, with the AVX-512 instruction.
//
// Needs a CPU with AVX-512 F/BW/VL/DQ/VBMI; build and run with "make test-simd" (see ../Makefile).  For every
// intrinsic g2match, g3match_hyp and g3match_spq use, random inputs (biased toward 0, 0x7fff, 0x8000, 0xffff and the 32-bit
// analogues, with shift counts past the lane width and empty, full and random masks) must give
// bit-identical results.
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include "simd512_emu.h"
#include "simd512_bw.h"

#define TRIALS 200000

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd (void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static void rnd_bytes (void *p, int n)
{
    static const uint32_t special[] = { 0, 1, 2, 0x7fff, 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000u, 0xffffffffu };
    uint32_t *w = p;
    for ( int i = 0 ; i < n/4 ; i++ ) {
        uint64_t r = rnd ();
        switch ( r & 7 ) {
        case 0: w[i] = special[(r >> 8) % 10]; break;
        case 1: w[i] = (uint32_t)((r >> 8) & 0xffff) | (uint32_t)special[(r >> 32) % 10] << 16; break;
        case 2: w[i] = (uint32_t)(r >> 8) & 0xff; break;
        default: w[i] = (uint32_t)(r >> 16);
        }
    }
}

static inline __m512i rv512 (void) { uint32_t w[16]; rnd_bytes (w, 64); return _mm512_loadu_si512 (w); }
static inline __m256i rv256 (void) { uint32_t w[8]; rnd_bytes (w, 32); return _mm256_loadu_si256 ((__m256i *)w); }
static inline __m128i rv128 (void) { uint32_t w[4]; rnd_bytes (w, 16); return _mm_loadu_si128 ((__m128i *)w); }
static inline uint32_t rmask (void) { uint64_t r = rnd (); return (r & 3) == 0 ? 0 : (r & 3) == 1 ? 0xffffffffu : (uint32_t)(r >> 32); }
static inline unsigned rcount (int lim) { return (unsigned)(rnd () % (unsigned)lim); }

// reinterpret between the AVX-512 and emulated types
#define E512(v) ({ __m512i t_ = (v); emu_m512i e_; memcpy (&e_, &t_, 64); e_; })
#define E256(v) ({ __m256i t_ = (v); emu_m256i e_; memcpy (&e_, &t_, 32); e_; })

static long nfail = 0;
static void check (const char *name, const void *x, const void *y, int n, long t)
{
    if ( memcmp (x, y, n) ) { if ( nfail < 20 ) printf ("MISMATCH %s (trial %ld)\n", name, t); nfail++; }
}
#define CHECK(name, r, e) do { __typeof__(r) r_ = (r); __typeof__(e) e_ = (e); check (name, &r_, &e_, sizeof(r_), t); } while (0)

int main (void)
{
    static int32_t buf[4096];
    for ( int i = 0 ; i < 4096 ; i++ ) buf[i] = (int32_t)rnd ();
    for ( long t = 0 ; t < TRIALS ; t++ ) {
        __m512i a = rv512 (), b = rv512 (), c = rv512 ();
        __m256i a2 = rv256 ();
        __m128i a1 = rv128 ();
        uint32_t k = rmask ();
        unsigned s32 = rcount (40), s16 = rcount (20), s64 = rcount (72);
        int w[16]; rnd_bytes (w, 64);
        short h = (short)rnd ();

        CHECK ("setzero_si512", _mm512_setzero_si512 (), emu_mm512_setzero_si512 ());
        CHECK ("set1_epi32", _mm512_set1_epi32 (w[0]), emu_mm512_set1_epi32 (w[0]));
        CHECK ("set1_epi16", _mm512_set1_epi16 (h), emu_mm512_set1_epi16 (h));
        CHECK ("setr_epi32", _mm512_setr_epi32 (w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]),
               emu_mm512_setr_epi32 (w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]));
        CHECK ("loadu_si512", _mm512_loadu_si512 ((char *)buf + (t & 63)), emu_mm512_loadu_si512 ((char *)buf + (t & 63)));
        CHECK ("load_si512", _mm512_load_si512 (buf + 16*(t & 15)), emu_mm512_load_si512 (buf + 16*(t & 15)));
        { char m1[80], m2[80]; rnd_bytes (m1, 80); memcpy (m2, m1, 80);
          _mm512_storeu_si512 (m1 + (t & 15), a); emu_mm512_storeu_si512 (m2 + (t & 15), E512 (a)); check ("storeu_si512", m1, m2, 80, t); }
        { __m512i m1[2], m2[2]; m1[1] = m2[1] = b;
          _mm512_store_si512 (m1, a); emu_mm512_store_si512 (m2, E512 (a)); check ("store_si512", m1, m2, 128, t); }
        { char m1[80], m2[80]; rnd_bytes (m1, 80); memcpy (m2, m1, 80);
          _mm512_mask_storeu_epi16 (m1 + (t & 15), k, a); emu_mm512_mask_storeu_epi16 (m2 + (t & 15), k, E512 (a)); check ("mask_storeu_epi16", m1, m2, 80, t); }
        { char m1[48], m2[48]; rnd_bytes (m1, 48); memcpy (m2, m1, 48);
          _mm256_mask_storeu_epi16 (m1 + (t & 15), (__mmask16)k, a2); emu_mm256_mask_storeu_epi16 (m2 + (t & 15), (emu_mmask16)k, E256 (a2)); check ("mm256_mask_storeu_epi16", m1, m2, 48, t); }
        { __m512i ix = _mm512_and_si512 (b, _mm512_set1_epi32 (1023)); int sc = 1 << (t & 3); __m512i r;
          switch ( sc ) {
          case 1: r = _mm512_mask_i32gather_epi32 (c, (__mmask16)k, ix, buf, 1); break;
          case 2: r = _mm512_mask_i32gather_epi32 (c, (__mmask16)k, ix, buf, 2); break;
          case 4: r = _mm512_mask_i32gather_epi32 (c, (__mmask16)k, ix, buf, 4); break;
          default: r = _mm512_mask_i32gather_epi32 (c, (__mmask16)k, ix, buf, 8);
          }
          CHECK ("mask_i32gather_epi32", r, emu_mm512_mask_i32gather_epi32 (E512 (c), (emu_mmask16)k, E512 (ix), buf, sc)); }

        CHECK ("add_epi32", _mm512_add_epi32 (a, b), emu_mm512_add_epi32 (E512 (a), E512 (b)));
        CHECK ("sub_epi32", _mm512_sub_epi32 (a, b), emu_mm512_sub_epi32 (E512 (a), E512 (b)));
        CHECK ("mullo_epi32", _mm512_mullo_epi32 (a, b), emu_mm512_mullo_epi32 (E512 (a), E512 (b)));
        CHECK ("mask_sub_epi32", _mm512_mask_sub_epi32 (c, (__mmask16)k, a, b), emu_mm512_mask_sub_epi32 (E512 (c), (emu_mmask16)k, E512 (a), E512 (b)));
        CHECK ("srli_epi32", _mm512_srli_epi32 (a, s32), emu_mm512_srli_epi32 (E512 (a), s32));
        { __m512i cnt = _mm512_and_si512 (b, _mm512_set1_epi32 ((t & 1) ? 63 : 0x7fffffff));
          CHECK ("sllv_epi32", _mm512_sllv_epi32 (a, cnt), emu_mm512_sllv_epi32 (E512 (a), E512 (cnt))); }
        CHECK ("cmpge_epu32_mask", _mm512_cmpge_epu32_mask (a, b), emu_mm512_cmpge_epu32_mask (E512 (a), E512 (b)));
        CHECK ("mask_test_epi32_mask", _mm512_mask_test_epi32_mask ((__mmask16)k, a, b), emu_mm512_mask_test_epi32_mask ((emu_mmask16)k, E512 (a), E512 (b)));
        CHECK ("mask_blend_epi32", _mm512_mask_blend_epi32 ((__mmask16)k, a, b), emu_mm512_mask_blend_epi32 ((emu_mmask16)k, E512 (a), E512 (b)));
        CHECK ("reduce_add_epi32", _mm512_reduce_add_epi32 (a), emu_mm512_reduce_add_epi32 (E512 (a)));

        CHECK ("add_epi16", _mm512_add_epi16 (a, b), emu_mm512_add_epi16 (E512 (a), E512 (b)));
        CHECK ("sub_epi16", _mm512_sub_epi16 (a, b), emu_mm512_sub_epi16 (E512 (a), E512 (b)));
        CHECK ("mullo_epi16", _mm512_mullo_epi16 (a, b), emu_mm512_mullo_epi16 (E512 (a), E512 (b)));
        CHECK ("mulhi_epu16", _mm512_mulhi_epu16 (a, b), emu_mm512_mulhi_epu16 (E512 (a), E512 (b)));
        CHECK ("mask_add_epi16", _mm512_mask_add_epi16 (c, k, a, b), emu_mm512_mask_add_epi16 (E512 (c), k, E512 (a), E512 (b)));
        CHECK ("mask_sub_epi16", _mm512_mask_sub_epi16 (c, k, a, b), emu_mm512_mask_sub_epi16 (E512 (c), k, E512 (a), E512 (b)));
        CHECK ("mask_set1_epi16", _mm512_mask_set1_epi16 (c, k, h), emu_mm512_mask_set1_epi16 (E512 (c), k, h));
        CHECK ("slli_epi16", _mm512_slli_epi16 (a, s16), emu_mm512_slli_epi16 (E512 (a), s16));
        CHECK ("cmpge_epu16_mask", _mm512_cmpge_epu16_mask (a, b), emu_mm512_cmpge_epu16_mask (E512 (a), E512 (b)));
        CHECK ("cmpgt_epu16_mask", _mm512_cmpgt_epu16_mask (a, b), emu_mm512_cmpgt_epu16_mask (E512 (a), E512 (b)));
        CHECK ("cmpneq_epi16_mask", _mm512_cmpneq_epi16_mask (a, (t & 1) ? b : a), emu_mm512_cmpneq_epi16_mask (E512 (a), E512 ((t & 1) ? b : a)));
        CHECK ("permutexvar_epi16", _mm512_permutexvar_epi16 (b, a), emu_mm512_permutexvar_epi16 (E512 (b), E512 (a)));

        CHECK ("and_si512", _mm512_and_si512 (a, b), emu_mm512_and_si512 (E512 (a), E512 (b)));
        CHECK ("or_si512", _mm512_or_si512 (a, b), emu_mm512_or_si512 (E512 (a), E512 (b)));
        CHECK ("srli_epi64", _mm512_srli_epi64 (a, s64), emu_mm512_srli_epi64 (E512 (a), s64));
        CHECK ("slli_epi64", _mm512_slli_epi64 (a, s64), emu_mm512_slli_epi64 (E512 (a), s64));
        CHECK ("mul_epu32", _mm512_mul_epu32 (a, b), emu_mm512_mul_epu32 (E512 (a), E512 (b)));

        CHECK ("castsi512_si256", _mm512_castsi512_si256 (a), emu_mm512_castsi512_si256 (E512 (a)));
        CHECK ("extracti64x4_epi64(0)", _mm512_extracti64x4_epi64 (a, 0), emu_mm512_extracti64x4_epi64 (E512 (a), 0));
        CHECK ("extracti64x4_epi64(1)", _mm512_extracti64x4_epi64 (a, 1), emu_mm512_extracti64x4_epi64 (E512 (a), 1));
        CHECK ("cvtepi16_epi32", _mm512_cvtepi16_epi32 (a2), emu_mm512_cvtepi16_epi32 (E256 (a2)));
        CHECK ("cvtepu8_epi32", _mm512_cvtepu8_epi32 (a1), emu_mm512_cvtepu8_epi32 (a1));
        CHECK ("cvtepu32_epi64", _mm512_cvtepu32_epi64 (a2), emu_mm512_cvtepu32_epi64 (E256 (a2)));

        // the further intrinsics of g3match_hyp
        __m256i b2 = rv256 (), c2 = rv256 ();
        CHECK ("mm256_setzero_si256", _mm256_setzero_si256 (), emu_mm256_setzero_si256 ());
        CHECK ("mm256_set1_epi16", _mm256_set1_epi16 (h), emu_mm256_set1_epi16 (h));
        { short e[16]; rnd_bytes (e, 32);
          CHECK ("mm256_setr_epi16", _mm256_setr_epi16 (e[0],e[1],e[2],e[3],e[4],e[5],e[6],e[7],e[8],e[9],e[10],e[11],e[12],e[13],e[14],e[15]),
                 emu_mm256_setr_epi16 (e[0],e[1],e[2],e[3],e[4],e[5],e[6],e[7],e[8],e[9],e[10],e[11],e[12],e[13],e[14],e[15])); }
        CHECK ("mm256_loadu_si256", _mm256_loadu_si256 ((__m256i *)((char *)buf + (t & 63))), emu_mm256_loadu_si256 ((char *)buf + (t & 63)));
        CHECK ("mm256_load_si256", _mm256_load_si256 ((__m256i *)(buf + 8*(t & 15))), emu_mm256_load_si256 (buf + 8*(t & 15)));
        { int r = 0, e = 0;
          switch ( t & 15 ) {   // the index of _mm256_extract_epi16 must be a constant
#define EXT(i) case i: r = _mm256_extract_epi16 (a2, i); e = emu_mm256_extract_epi16 (E256 (a2), i); break;
          EXT(0) EXT(1) EXT(2) EXT(3) EXT(4) EXT(5) EXT(6) EXT(7) EXT(8) EXT(9) EXT(10) EXT(11) EXT(12) EXT(13) EXT(14) EXT(15)
#undef EXT
          }
          CHECK ("mm256_extract_epi16", r, e); }
        { __m512i ix = _mm512_and_si512 (b, _mm512_set1_epi32 (1023)); int sc = 1 << (t & 3); __m512i r;
          switch ( sc ) {
          case 1: r = _mm512_i32gather_epi32 (ix, buf, 1); break;
          case 2: r = _mm512_i32gather_epi32 (ix, buf, 2); break;
          case 4: r = _mm512_i32gather_epi32 (ix, buf, 4); break;
          default: r = _mm512_i32gather_epi32 (ix, buf, 8);
          }
          CHECK ("i32gather_epi32", r, emu_mm512_i32gather_epi32 (E512 (ix), buf, sc)); }
        CHECK ("mm256_add_epi16", _mm256_add_epi16 (a2, b2), emu_mm256_add_epi16 (E256 (a2), E256 (b2)));
        CHECK ("mm256_sub_epi16", _mm256_sub_epi16 (a2, b2), emu_mm256_sub_epi16 (E256 (a2), E256 (b2)));
        CHECK ("mm256_mullo_epi16", _mm256_mullo_epi16 (a2, b2), emu_mm256_mullo_epi16 (E256 (a2), E256 (b2)));
        CHECK ("mm256_mulhi_epu16", _mm256_mulhi_epu16 (a2, b2), emu_mm256_mulhi_epu16 (E256 (a2), E256 (b2)));
        CHECK ("min_epu16", _mm512_min_epu16 (a, b), emu_mm512_min_epu16 (E512 (a), E512 (b)));
        CHECK ("mm256_mask_sub_epi16", _mm256_mask_sub_epi16 (c2, (__mmask16)k, a2, b2), emu_mm256_mask_sub_epi16 (E256 (c2), (emu_mmask16)k, E256 (a2), E256 (b2)));
        CHECK ("mask_blend_epi16", _mm512_mask_blend_epi16 (k, a, b), emu_mm512_mask_blend_epi16 (k, E512 (a), E512 (b)));
        CHECK ("mm256_mask_mov_epi16", _mm256_mask_mov_epi16 (c2, (__mmask16)k, a2), emu_mm256_mask_mov_epi16 (E256 (c2), (emu_mmask16)k, E256 (a2)));
        CHECK ("mm256_maskz_mov_epi16", _mm256_maskz_mov_epi16 ((__mmask16)k, a2), emu_mm256_maskz_mov_epi16 ((emu_mmask16)k, E256 (a2)));
        CHECK ("maskz_set1_epi16", _mm512_maskz_set1_epi16 (k, h), emu_mm512_maskz_set1_epi16 (k, h));
        CHECK ("cmpeq_epi16_mask", _mm512_cmpeq_epi16_mask (a, (t & 1) ? b : a), emu_mm512_cmpeq_epi16_mask (E512 (a), E512 ((t & 1) ? b : a)));
        CHECK ("cmpgt_epi16_mask", _mm512_cmpgt_epi16_mask (a, b), emu_mm512_cmpgt_epi16_mask (E512 (a), E512 (b)));
        CHECK ("mm256_cmpge_epu16_mask", _mm256_cmpge_epu16_mask (a2, b2), emu_mm256_cmpge_epu16_mask (E256 (a2), E256 (b2)));
        CHECK ("test_epi32_mask", _mm512_test_epi32_mask (a, b), emu_mm512_test_epi32_mask (E512 (a), E512 (b)));
        CHECK ("mm256_permutexvar_epi16", _mm256_permutexvar_epi16 (b2, a2), emu_mm256_permutexvar_epi16 (E256 (b2), E256 (a2)));
        CHECK ("cvtepu16_epi32", _mm512_cvtepu16_epi32 (a2), emu_mm512_cvtepu16_epi32 (E256 (a2)));
        CHECK ("cvtepu8_epi16", _mm512_cvtepu8_epi16 (a2), emu_mm512_cvtepu8_epi16 (E256 (a2)));

        // the further intrinsics of g3match_spq
        long long q = (long long)rnd ();
        CHECK ("set1_epi64", _mm512_set1_epi64 (q), emu_mm512_set1_epi64 (q));
        CHECK ("set1_epi8", _mm512_set1_epi8 ((char)h), emu_mm512_set1_epi8 ((char)h));
        CHECK ("set_epi32", _mm512_set_epi32 (w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]),
               emu_mm512_set_epi32 (w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]));
        { __m256i m1[2], m2[2]; m1[1] = m2[1] = b2;
          _mm256_store_si256 (m1, a2); emu_mm256_store_si256 (m2, E256 (a2)); check ("mm256_store_si256", m1, m2, 64, t); }
        { char m1[40], m2[40]; rnd_bytes (m1, 40); memcpy (m2, m1, 40);
          _mm_mask_storeu_epi16 (m1 + (t & 15), (__mmask8)k, a1); emu_mm_mask_storeu_epi16 (m2 + (t & 15), (emu_mmask8)k, a1); check ("mm_mask_storeu_epi16", m1, m2, 40, t); }
        CHECK ("mm_popcnt_u32", _mm_popcnt_u32 (k), emu_mm_popcnt_u32 (k));
        CHECK ("mm256_min_epu16", _mm256_min_epu16 (a2, b2), emu_mm256_min_epu16 (E256 (a2), E256 (b2)));
        CHECK ("min_epu64", _mm512_min_epu64 (a, b), emu_mm512_min_epu64 (E512 (a), E512 (b)));
        CHECK ("maddubs_epi16", _mm512_maddubs_epi16 (a, b), emu_mm512_maddubs_epi16 (E512 (a), E512 (b)));
        CHECK ("slli_epi32", _mm512_slli_epi32 (a, s32), emu_mm512_slli_epi32 (E512 (a), s32));
        { __m512i cnt = _mm512_and_si512 (b, _mm512_set1_epi32 ((t & 1) ? 63 : 0x7fffffff));
          CHECK ("srlv_epi32", _mm512_srlv_epi32 (a, cnt), emu_mm512_srlv_epi32 (E512 (a), E512 (cnt))); }
        CHECK ("mask_mov_epi16", _mm512_mask_mov_epi16 (c, k, a), emu_mm512_mask_mov_epi16 (E512 (c), k, E512 (a)));
        CHECK ("maskz_mov_epi32", _mm512_maskz_mov_epi32 ((__mmask16)k, a), emu_mm512_maskz_mov_epi32 ((emu_mmask16)k, E512 (a)));
        { __mmask16 x = (__mmask16)k, y = (__mmask16)(k >> 16);
          CHECK ("kand", (uint16_t)_mm512_kand (x, y), emu_mm512_kand (x, y));
          CHECK ("kandn", (uint16_t)_mm512_kandn (x, y), emu_mm512_kandn (x, y));
          CHECK ("kor", (uint16_t)_mm512_kor (x, y), emu_mm512_kor (x, y));
          CHECK ("kor_mask16", (uint16_t)_kor_mask16 (x, y), emu_kor_mask16 (x, y)); }
        CHECK ("castsi512_si128", _mm512_castsi512_si128 (a), emu_mm512_castsi512_si128 (E512 (a)));
        CHECK ("mm256_castsi256_si128", _mm256_castsi256_si128 (a2), emu_mm256_castsi256_si128 (E256 (a2)));
        CHECK ("mm256_extracti128_si256(0)", _mm256_extracti128_si256 (a2, 0), emu_mm256_extracti128_si256 (E256 (a2), 0));
        CHECK ("mm256_extracti128_si256(1)", _mm256_extracti128_si256 (a2, 1), emu_mm256_extracti128_si256 (E256 (a2), 1));
        { __m128i b1 = rv128 ();
          CHECK ("mm256_set_m128i", _mm256_set_m128i (a1, b1), emu_mm256_set_m128i (a1, b1));
          // the casts to 512 bits leave the new lanes undefined: compare the defined ones
          { __m512i r = _mm512_castsi128_si512 (a1); emu_m512i e = emu_mm512_castsi128_si512 (a1); check ("castsi128_si512", &r, &e, 16, t); }
          { __m512i r = _mm512_castsi256_si512 (a2); emu_m512i e = emu_mm512_castsi256_si512 (E256 (a2)); check ("castsi256_si512", &r, &e, 32, t); }
          CHECK ("broadcast_i32x4", _mm512_broadcast_i32x4 (a1), emu_mm512_broadcast_i32x4 (a1));
          switch ( t & 3 ) {   // the immediates must be constants
          case 0: CHECK ("inserti32x4", _mm512_inserti32x4 (a, b1, 0), emu_mm512_inserti32x4 (E512 (a), b1, 0)); break;
          case 1: CHECK ("inserti32x4", _mm512_inserti32x4 (a, b1, 1), emu_mm512_inserti32x4 (E512 (a), b1, 1)); break;
          case 2: CHECK ("inserti32x4", _mm512_inserti32x4 (a, b1, 2), emu_mm512_inserti32x4 (E512 (a), b1, 2)); break;
          default: CHECK ("inserti32x4", _mm512_inserti32x4 (a, b1, 3), emu_mm512_inserti32x4 (E512 (a), b1, 3)); } }
        switch ( t & 3 ) {
        case 0: CHECK ("shuffle_i32x4", _mm512_shuffle_i32x4 (a, b, 0x4e), emu_mm512_shuffle_i32x4 (E512 (a), E512 (b), 0x4e)); break;
        case 1: CHECK ("shuffle_i32x4", _mm512_shuffle_i32x4 (a, b, 0xb1), emu_mm512_shuffle_i32x4 (E512 (a), E512 (b), 0xb1)); break;
        case 2: CHECK ("shuffle_i32x4", _mm512_shuffle_i32x4 (a, b, 0x1b), emu_mm512_shuffle_i32x4 (E512 (a), E512 (b), 0x1b)); break;
        default: CHECK ("shuffle_i32x4", _mm512_shuffle_i32x4 (a, b, 0xe4), emu_mm512_shuffle_i32x4 (E512 (a), E512 (b), 0xe4)); }
        CHECK ("cvtepi32_epi16", _mm512_cvtepi32_epi16 (a), emu_mm512_cvtepi32_epi16 (E512 (a)));
        CHECK ("cvtepi32_epi8", _mm512_cvtepi32_epi8 (a), emu_mm512_cvtepi32_epi8 (E512 (a)));
        CHECK ("cvtepi64_epi16", _mm512_cvtepi64_epi16 (a), emu_mm512_cvtepi64_epi16 (E512 (a)));
        CHECK ("permutex2var_epi16", _mm512_permutex2var_epi16 (a, c, b), emu_mm512_permutex2var_epi16 (E512 (a), E512 (c), E512 (b)));
        CHECK ("permutex2var_epi8", _mm512_permutex2var_epi8 (a, c, b), emu_mm512_permutex2var_epi8 (E512 (a), E512 (c), E512 (b)));
        CHECK ("permutex2var_epi8 (BW)", _mm512_permutex2var_epi8 (a, c, b), bw_mm512_permutex2var_epi8 (a, c, b));
        CHECK ("add_epi64", _mm512_add_epi64 (a, b), emu_mm512_add_epi64 (E512 (a), E512 (b)));
        CHECK ("sub_epi64", _mm512_sub_epi64 (a, b), emu_mm512_sub_epi64 (E512 (a), E512 (b)));
        CHECK ("mullo_epi64", _mm512_mullo_epi64 (a, b), emu_mm512_mullo_epi64 (E512 (a), E512 (b)));
        CHECK ("add_epi8", _mm512_add_epi8 (a, b), emu_mm512_add_epi8 (E512 (a), E512 (b)));
        CHECK ("sub_epi8", _mm512_sub_epi8 (a, b), emu_mm512_sub_epi8 (E512 (a), E512 (b)));
        CHECK ("min_epu8", _mm512_min_epu8 (a, b), emu_mm512_min_epu8 (E512 (a), E512 (b)));
        CHECK ("madd_epi16", _mm512_madd_epi16 (a, b), emu_mm512_madd_epi16 (E512 (a), E512 (b)));
        CHECK ("unpacklo_epi32", _mm512_unpacklo_epi32 (a, b), emu_mm512_unpacklo_epi32 (E512 (a), E512 (b)));
        CHECK ("unpackhi_epi32", _mm512_unpackhi_epi32 (a, b), emu_mm512_unpackhi_epi32 (E512 (a), E512 (b)));
        CHECK ("unpacklo_epi64", _mm512_unpacklo_epi64 (a, b), emu_mm512_unpacklo_epi64 (E512 (a), E512 (b)));
        CHECK ("unpackhi_epi64", _mm512_unpackhi_epi64 (a, b), emu_mm512_unpackhi_epi64 (E512 (a), E512 (b)));
        CHECK ("mask_add_epi32", _mm512_mask_add_epi32 (c, (__mmask16)k, a, b), emu_mm512_mask_add_epi32 (E512 (c), (emu_mmask16)k, E512 (a), E512 (b)));
        CHECK ("mask_sub_epi64", _mm512_mask_sub_epi64 (c, (__mmask8)k, a, b), emu_mm512_mask_sub_epi64 (E512 (c), (emu_mmask8)k, E512 (a), E512 (b)));
        { __m512i bb = (t & 1) ? b : a;
          CHECK ("cmpeq_epi32_mask", _mm512_cmpeq_epi32_mask (a, bb), emu_mm512_cmpeq_epi32_mask (E512 (a), E512 (bb)));
          CHECK ("cmpgt_epi32_mask", _mm512_cmpgt_epi32_mask (a, b), emu_mm512_cmpgt_epi32_mask (E512 (a), E512 (b)));
          CHECK ("cmplt_epi32_mask", _mm512_cmplt_epi32_mask (a, b), emu_mm512_cmplt_epi32_mask (E512 (a), E512 (b)));
          CHECK ("cmplt_epu32_mask", _mm512_cmplt_epu32_mask (a, bb), emu_mm512_cmplt_epu32_mask (E512 (a), E512 (bb)));
          CHECK ("cmpeq_epu16_mask", _mm512_cmpeq_epu16_mask (a, bb), emu_mm512_cmpeq_epu16_mask (E512 (a), E512 (bb)));
          CHECK ("cmpneq_epu16_mask", _mm512_cmpneq_epu16_mask (a, bb), emu_mm512_cmpneq_epu16_mask (E512 (a), E512 (bb)));
          CHECK ("cmplt_epu16_mask", _mm512_cmplt_epu16_mask (a, bb), emu_mm512_cmplt_epu16_mask (E512 (a), E512 (bb)));
          CHECK ("cmpeq_epu64_mask", _mm512_cmpeq_epu64_mask (a, bb), emu_mm512_cmpeq_epu64_mask (E512 (a), E512 (bb)));
          CHECK ("cmpneq_epu64_mask", _mm512_cmpneq_epu64_mask (a, bb), emu_mm512_cmpneq_epu64_mask (E512 (a), E512 (bb)));
          CHECK ("cmpge_epu64_mask", _mm512_cmpge_epu64_mask (a, bb), emu_mm512_cmpge_epu64_mask (E512 (a), E512 (bb))); }
    }
    printf ("simd512_test: 121 intrinsics and the BW permutex2var_epi8 x %d random trials, %ld mismatches\n", TRIALS, nfail);
    return nfail != 0;
}
