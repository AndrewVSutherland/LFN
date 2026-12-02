// simd512_emu.h -- the AVX-512 intrinsics that g2match and g3match_hyp use, built from AVX2 or SSE2.
//
// emu_<name> has the semantics of the Intel intrinsic <name>, lane by lane.  simd512.h maps the
// intrinsic names onto these when the target lacks AVX-512 F/BW/VL, and tests/simd512_test.c
// compares each one with the AVX-512 instruction on random inputs, for both chunk widths.
//
// A 512-bit value is a struct of EMU_NV chunks of EMU_VB bytes: two AVX2 registers when the target
// has AVX2, else four SSE2 registers (SSE2 is part of every x86-64 CPU); a 256-bit value is half as
// many.  The 256-bit intrinsics are emulated too, since __m256i is mapped onto emu_m256i.
// Element-wise operations are GCC vector operations on the chunks, which compile to the SSE2/AVX2
// instructions; wide multiplies, conversions and permutes call the SSE2/AVX2 intrinsics.  An
// AVX-512 mask is an integer: a compare collects the sign bits of its lanes (movemask), and a
// masked operation expands the bits back into lanes and blends.  The gathers and the masked stores
// go lane by lane.
#ifndef SIMD512_EMU_H
#define SIMD512_EMU_H

#if !defined(__x86_64__)
#error "simd512_emu.h needs an x86-64 target"
#endif

#include <stdint.h>
#include <string.h>
#include <x86intrin.h>   // <immintrin.h> and the rest, all before simd512.h's macros

#if !defined(EMU_VB)    // tests/simd512_test.c builds both widths
#if defined(__AVX2__)
#define EMU_VB 32
#else
#define EMU_VB 16
#endif
#endif
#if EMU_VB == 32 && !defined(__AVX2__)
#error "EMU_VB=32 needs AVX2"
#endif
#define EMU_NV (64 / EMU_VB)    // chunks in 512 bits
#define EMU_CH512 EMU_NV
#define EMU_CH256 (EMU_NV / 2)  // chunks in 256 bits
#define EMU_L64 (EMU_VB / 8)    // 64-bit lanes per chunk
#define EMU_L32 (EMU_VB / 4)    // 32-bit lanes per chunk
#define EMU_L16 (EMU_VB / 2)    // 16-bit lanes per chunk

typedef uint64_t emu_c64 __attribute__ ((vector_size (EMU_VB)));    // chunk, with lane views
typedef uint32_t emu_c32 __attribute__ ((vector_size (EMU_VB)));
typedef uint16_t emu_c16 __attribute__ ((vector_size (EMU_VB)));
typedef uint8_t emu_c8 __attribute__ ((vector_size (EMU_VB)));
typedef int32_t emu_s32 __attribute__ ((vector_size (EMU_VB)));
typedef int16_t emu_s16 __attribute__ ((vector_size (EMU_VB)));

typedef struct { emu_c64 v[EMU_CH512]; } emu_m512i;
typedef struct { emu_c64 v[EMU_CH256]; } emu_m256i;
typedef uint8_t emu_mmask8;
typedef uint16_t emu_mmask16;
typedef uint32_t emu_mmask32;

#define EMU_C32(x) ((emu_c32)(x))
#define EMU_C16(x) ((emu_c16)(x))
#define EMU_C8(x) ((emu_c8)(x))
#define EMU_S32(x) ((emu_s32)(x))
#define EMU_S16(x) ((emu_s16)(x))
#define EMU_C64(x) ((emu_c64)(x))

// a chunk as an operand of the SSE2/AVX2 intrinsics, which have the same names apart from the prefix
#if EMU_VB == 32
typedef __m256i emu_x;
#define EMU_I(name) _mm256_##name
#else
typedef __m128i emu_x;
#define EMU_I(name) _mm_##name
#endif
#define EMU_X(c) ((emu_x)(c))

// ---- masks <-> lane vectors

// (a vector plus a scalar adds the scalar to every lane, which compiles to a broadcast)
static inline emu_c32 emu_dup32 (uint32_t a) { emu_c32 z = {0}; return z + a; }
static inline emu_c16 emu_dup16 (uint16_t a) { emu_c16 z = {0}; return z + a; }
static inline emu_c64 emu_bit64 (void) { emu_c64 b = {0}; for ( int i = 0 ; i < EMU_L64 ; i++ ) b[i] = 1u << i; return b; }
static inline emu_c32 emu_bit32 (void) { emu_c32 b = {0}; for ( int i = 0 ; i < EMU_L32 ; i++ ) b[i] = 1u << i; return b; }
static inline emu_c16 emu_bit16 (void) { emu_c16 b = {0}; for ( int i = 0 ; i < EMU_L16 ; i++ ) b[i] = (uint16_t)(1u << i); return b; }

// lane i of chunk j is all ones iff bit i of k, counting lanes from chunk 0, is set
static inline emu_c64 emu_lanes64 (uint32_t k, int j)
    { emu_c64 b = emu_bit64 (), z = {0}; return (emu_c64)(((z + (k >> (j*EMU_L64))) & b) == b); }
static inline emu_c32 emu_lanes32 (uint32_t k, int j)
    { emu_c32 b = emu_bit32 (); return (emu_c32)((emu_dup32 (k >> (j*EMU_L32)) & b) == b); }
static inline emu_c16 emu_lanes16 (uint32_t k, int j)
    { emu_c16 b = emu_bit16 (); return (emu_c16)((emu_dup16 ((uint16_t)(k >> (j*EMU_L16))) & b) == b); }

// the sign bits of the lanes of a, lane 0 of chunk 0 first (signed saturation keeps the sign)
static inline uint32_t emu_bits64 (emu_m512i a)
{
    uint32_t m = 0;
    for ( int j = 0 ; j < EMU_CH512 ; j++ )
#if EMU_VB == 32
        m |= (uint32_t)_mm256_movemask_pd (_mm256_castsi256_pd (EMU_X (a.v[j]))) << (4*j);
#else
        m |= (uint32_t)_mm_movemask_pd (_mm_castsi128_pd (EMU_X (a.v[j]))) << (2*j);
#endif
    return m;
}

static inline uint32_t emu_bits32 (emu_m512i a)
{
#if EMU_VB == 32
    return (uint32_t)_mm256_movemask_ps (_mm256_castsi256_ps (EMU_X (a.v[0])))
         | (uint32_t)_mm256_movemask_ps (_mm256_castsi256_ps (EMU_X (a.v[1]))) << 8;
#else
    return (uint32_t)_mm_movemask_epi8 (_mm_packs_epi16 (_mm_packs_epi32 (EMU_X (a.v[0]), EMU_X (a.v[1])),
                                                         _mm_packs_epi32 (EMU_X (a.v[2]), EMU_X (a.v[3]))));
#endif
}

static inline uint32_t emu_bits16 (emu_m512i a)
{
#if EMU_VB == 32    // packs interleaves the 128-bit halves of its operands; vpermq restores the order
    return (uint32_t)_mm256_movemask_epi8 (_mm256_permute4x64_epi64 (_mm256_packs_epi16 (EMU_X (a.v[0]), EMU_X (a.v[1])), 0xd8));
#else
    return (uint32_t)_mm_movemask_epi8 (_mm_packs_epi16 (EMU_X (a.v[0]), EMU_X (a.v[1])))
         | (uint32_t)_mm_movemask_epi8 (_mm_packs_epi16 (EMU_X (a.v[2]), EMU_X (a.v[3]))) << 16;
#endif
}

static inline uint32_t emu_bits16_256 (emu_m256i a)
{
#if EMU_VB == 32
    return (uint32_t)_mm_movemask_epi8 (_mm_packs_epi16 (_mm256_castsi256_si128 (EMU_X (a.v[0])), _mm256_extracti128_si256 (EMU_X (a.v[0]), 1)));
#else
    return (uint32_t)_mm_movemask_epi8 (_mm_packs_epi16 (EMU_X (a.v[0]), EMU_X (a.v[1])));
#endif
}

// the bytes of y where m is all ones, else those of x (each byte of m all ones or zero)
static inline emu_c64 emu_blend (emu_c64 x, emu_c64 y, emu_c64 m)
{
#if EMU_VB == 32
    return EMU_C64 (_mm256_blendv_epi8 (EMU_X (x), EMU_X (y), EMU_X (m)));
#else
    return (y & m) | (x & ~m);
#endif
}

// ---- set, load, store, extract

static inline emu_m512i emu_mm512_setzero_si512 (void)
    { emu_m512i r; for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (emu_dup32 (0)); return r; }
static inline emu_m256i emu_mm256_setzero_si256 (void)
    { emu_m256i r; for ( int j = 0 ; j < EMU_CH256 ; j++ ) r.v[j] = EMU_C64 (emu_dup32 (0)); return r; }

static inline emu_m512i emu_mm512_set1_epi32 (int a)
    { emu_m512i r; for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (emu_dup32 ((uint32_t)a)); return r; }

static inline emu_m512i emu_mm512_set1_epi16 (short a)
    { emu_m512i r; for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (emu_dup16 ((uint16_t)a)); return r; }
static inline emu_m256i emu_mm256_set1_epi16 (short a)
    { emu_m256i r; for ( int j = 0 ; j < EMU_CH256 ; j++ ) r.v[j] = EMU_C64 (emu_dup16 ((uint16_t)a)); return r; }

static inline emu_m512i emu_mm512_setr_epi32 (int e0, int e1, int e2, int e3, int e4, int e5, int e6, int e7,
                                              int e8, int e9, int e10, int e11, int e12, int e13, int e14, int e15)
{
    int32_t e[16] = { e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15 };
    emu_m512i r; memcpy (&r, e, 64); return r;
}

static inline emu_m256i emu_mm256_setr_epi16 (short e0, short e1, short e2, short e3, short e4, short e5, short e6, short e7,
                                              short e8, short e9, short e10, short e11, short e12, short e13, short e14, short e15)
{
    int16_t e[16] = { e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15 };
    emu_m256i r; memcpy (&r, e, 32); return r;
}

static inline emu_m512i emu_mm512_loadu_si512 (void const *p) { emu_m512i r; memcpy (&r, p, 64); return r; }
static inline emu_m512i emu_mm512_load_si512 (void const *p) { emu_m512i r; memcpy (&r, p, 64); return r; }
static inline emu_m256i emu_mm256_loadu_si256 (void const *p) { emu_m256i r; memcpy (&r, p, 32); return r; }
static inline emu_m256i emu_mm256_load_si256 (void const *p) { emu_m256i r; memcpy (&r, p, 32); return r; }
static inline void emu_mm512_storeu_si512 (void *p, emu_m512i a) { memcpy (p, &a, 64); }
static inline void emu_mm512_store_si512 (void *p, emu_m512i a) { memcpy (p, &a, 64); }

// lane imm mod 16, zero-extended
static inline int emu_mm256_extract_epi16 (emu_m256i a, int imm)
    { uint16_t x[16]; memcpy (x, &a, 32); return x[imm & 15]; }

// store the 16-bit lanes of x[0..8n) that k selects: 16 bytes at a time where k selects all 8 lanes
// of a group, else lane by lane (no byte that k does not select is read or written)
static inline void emu_mask_store16 (char *p, uint32_t k, uint16_t const *x, int n)
{
    for ( int g = 0 ; g < n ; g++, k >>= 8 ) {
        uint32_t b = k & 0xff;
        if ( b == 0xff ) { memcpy (p + 16*g, x + 8*g, 16); continue; }
        for ( ; b ; b &= b - 1 ) { int i = __builtin_ctz (b); memcpy (p + 16*g + 2*i, x + 8*g + i, 2); }
    }
}

static inline void emu_mm512_mask_storeu_epi16 (void *p, emu_mmask32 k, emu_m512i a)
    { uint16_t x[32]; memcpy (x, &a, 64); emu_mask_store16 (p, k, x, 4); }

static inline void emu_mm256_mask_storeu_epi16 (void *p, emu_mmask16 k, emu_m256i a)
    { uint16_t x[16]; memcpy (x, &a, 32); emu_mask_store16 (p, k, x, 2); }

// lanes with k set load the 32-bit word at base + vindex*scale, the others keep src
static inline emu_m512i emu_mm512_mask_i32gather_epi32 (emu_m512i src, emu_mmask16 k, emu_m512i vindex,
                                                        void const *base, int scale)
{
    uint32_t r[16]; int32_t ix[16]; memcpy (r, &src, 64); memcpy (ix, &vindex, 64);
    for ( int i = 0 ; i < 16 ; i++ )
        if ( (k >> i) & 1 ) memcpy (r + i, (const char *)base + (int64_t)ix[i]*scale, 4);
    emu_m512i v; memcpy (&v, r, 64); return v;
}

static inline emu_m512i emu_mm512_i32gather_epi32 (emu_m512i vindex, void const *base, int scale)
{
    uint32_t r[16]; int32_t ix[16]; memcpy (ix, &vindex, 64);
    for ( int i = 0 ; i < 16 ; i++ ) memcpy (r + i, (const char *)base + (int64_t)ix[i]*scale, 4);
    emu_m512i v; memcpy (&v, r, 64); return v;
}

// ---- element-wise operations, chunk by chunk, for 512 (w = 512) and 256 bits (w = 256)

#define EMU_OP2(w, name, view, op) \
static inline emu_m##w##i emu_mm##w##_##name (emu_m##w##i a, emu_m##w##i b) \
    { emu_m##w##i r; for ( int j = 0 ; j < EMU_CH##w ; j++ ) r.v[j] = EMU_C64 (view (a.v[j]) op view (b.v[j])); return r; }
EMU_OP2 (512, add_epi32, EMU_C32, +)
EMU_OP2 (512, sub_epi32, EMU_C32, -)
EMU_OP2 (512, mullo_epi32, EMU_C32, *)
EMU_OP2 (512, add_epi16, EMU_C16, +)
EMU_OP2 (512, sub_epi16, EMU_C16, -)
EMU_OP2 (512, mullo_epi16, EMU_C16, *)
EMU_OP2 (512, and_si512, EMU_C64, &)
EMU_OP2 (512, or_si512, EMU_C64, |)
EMU_OP2 (256, add_epi16, EMU_C16, +)
EMU_OP2 (256, sub_epi16, EMU_C16, -)
EMU_OP2 (256, mullo_epi16, EMU_C16, *)
#undef EMU_OP2

// the same with an SSE2/AVX2 intrinsic: the high halves of the 16x16-bit products, and the 64-bit
// products of the low halves of the 64-bit lanes
#define EMU_OPI(w, name) \
static inline emu_m##w##i emu_mm##w##_##name (emu_m##w##i a, emu_m##w##i b) \
    { emu_m##w##i r; for ( int j = 0 ; j < EMU_CH##w ; j++ ) r.v[j] = EMU_C64 (EMU_I (name) (EMU_X (a.v[j]), EMU_X (b.v[j]))); return r; }
EMU_OPI (512, mulhi_epu16)
EMU_OPI (512, mul_epu32)
EMU_OPI (256, mulhi_epu16)
#undef EMU_OPI

// the unsigned minimum: a - (a - b saturated at 0) without SSE4.1's pminuw
static inline emu_m512i emu_mm512_min_epu16 (emu_m512i a, emu_m512i b)
{
    emu_m512i r;
    for ( int j = 0 ; j < EMU_CH512 ; j++ )
#if EMU_VB == 32
        r.v[j] = EMU_C64 (_mm256_min_epu16 (EMU_X (a.v[j]), EMU_X (b.v[j])));
#else
        r.v[j] = EMU_C64 (_mm_sub_epi16 (EMU_X (a.v[j]), _mm_subs_epu16 (EMU_X (a.v[j]), EMU_X (b.v[j]))));
#endif
    return r;
}

// shifts by a count in a register, which give 0 for counts past the lane width, as AVX-512 does
#define EMU_SHIFT(name, iname) \
static inline emu_m512i emu_mm512_##name (emu_m512i a, unsigned int imm) \
{ \
    emu_m512i r; __m128i n = _mm_cvtsi32_si128 ((int)imm); \
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (EMU_I (iname) (EMU_X (a.v[j]), n)); \
    return r; \
}
EMU_SHIFT (srli_epi32, srl_epi32)
EMU_SHIFT (slli_epi16, sll_epi16)
EMU_SHIFT (srli_epi64, srl_epi64)
EMU_SHIFT (slli_epi64, sll_epi64)
#undef EMU_SHIFT

// shift counts above 31 give 0
static inline emu_m512i emu_mm512_sllv_epi32 (emu_m512i a, emu_m512i count)
{
    emu_m512i r;
#if EMU_VB == 32
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (_mm256_sllv_epi32 (EMU_X (a.v[j]), EMU_X (count.v[j])));
#else
    emu_c32 m31 = emu_dup32 (31);
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) {
        emu_c32 c = EMU_C32 (count.v[j]);
        r.v[j] = EMU_C64 ((EMU_C32 (a.v[j]) << (c & m31)) & (emu_c32)(c <= m31));
    }
#endif
    return r;
}

// ---- masked operations and masks

#define EMU_MASKOP(w, name, mt, view, lanes, op) \
static inline emu_m##w##i emu_mm##w##_##name (emu_m##w##i src, mt k, emu_m##w##i a, emu_m##w##i b) \
{ \
    emu_m##w##i r; \
    for ( int j = 0 ; j < EMU_CH##w ; j++ ) \
        r.v[j] = emu_blend (src.v[j], EMU_C64 (view (a.v[j]) op view (b.v[j])), EMU_C64 (lanes (k, j))); \
    return r; \
}
EMU_MASKOP (512, mask_sub_epi32, emu_mmask16, EMU_C32, emu_lanes32, -)
EMU_MASKOP (512, mask_add_epi16, emu_mmask32, EMU_C16, emu_lanes16, +)
EMU_MASKOP (512, mask_sub_epi16, emu_mmask32, EMU_C16, emu_lanes16, -)
EMU_MASKOP (256, mask_sub_epi16, emu_mmask16, EMU_C16, emu_lanes16, -)
#undef EMU_MASKOP

// lane i is b[i] where k has bit i, else a[i]; mask_mov, maskz_mov and the set1 forms are blends too
static inline emu_m512i emu_mm512_mask_blend_epi32 (emu_mmask16 k, emu_m512i a, emu_m512i b)
{
    emu_m512i r;
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = emu_blend (a.v[j], b.v[j], EMU_C64 (emu_lanes32 (k, j)));
    return r;
}

static inline emu_m512i emu_mm512_mask_blend_epi16 (emu_mmask32 k, emu_m512i a, emu_m512i b)
{
    emu_m512i r;
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = emu_blend (a.v[j], b.v[j], EMU_C64 (emu_lanes16 (k, j)));
    return r;
}

static inline emu_m256i emu_mm256_mask_mov_epi16 (emu_m256i src, emu_mmask16 k, emu_m256i a)
{
    emu_m256i r;
    for ( int j = 0 ; j < EMU_CH256 ; j++ ) r.v[j] = emu_blend (src.v[j], a.v[j], EMU_C64 (emu_lanes16 (k, j)));
    return r;
}

static inline emu_m256i emu_mm256_maskz_mov_epi16 (emu_mmask16 k, emu_m256i a)
    { return emu_mm256_mask_mov_epi16 (emu_mm256_setzero_si256 (), k, a); }

static inline emu_m512i emu_mm512_mask_set1_epi16 (emu_m512i src, emu_mmask32 k, short a)
    { return emu_mm512_mask_blend_epi16 (k, src, emu_mm512_set1_epi16 (a)); }

static inline emu_m512i emu_mm512_maskz_set1_epi16 (emu_mmask32 k, short a)
    { return emu_mm512_mask_blend_epi16 (k, emu_mm512_setzero_si512 (), emu_mm512_set1_epi16 (a)); }

// a compare, lane by lane, collected into a mask.  a > b (unsigned) and a != b are the complements
// of b >= a and a == b, which SSE2/AVX2 compute without a final inversion.
#define EMU_CMP(w, name, mt, view, bits, op, x, y, inv) \
static inline mt emu_mm##w##_##name (emu_m##w##i a, emu_m##w##i b) \
{ \
    emu_m##w##i c; \
    for ( int j = 0 ; j < EMU_CH##w ; j++ ) c.v[j] = EMU_C64 (view (x.v[j]) op view (y.v[j])); \
    return (mt)(inv bits (c)); \
}
EMU_CMP (512, cmpge_epu32_mask, emu_mmask16, EMU_C32, emu_bits32, >=, a, b, )
EMU_CMP (512, cmpge_epu16_mask, emu_mmask32, EMU_C16, emu_bits16, >=, a, b, )
EMU_CMP (512, cmpgt_epu16_mask, emu_mmask32, EMU_C16, emu_bits16, >=, b, a, ~)
EMU_CMP (512, cmpeq_epi16_mask, emu_mmask32, EMU_C16, emu_bits16, ==, a, b, )
EMU_CMP (512, cmpneq_epi16_mask, emu_mmask32, EMU_C16, emu_bits16, ==, a, b, ~)
EMU_CMP (512, cmpgt_epi16_mask, emu_mmask32, EMU_S16, emu_bits16, >, a, b, )
EMU_CMP (256, cmpge_epu16_mask, emu_mmask16, EMU_C16, emu_bits16_256, >=, a, b, )
#undef EMU_CMP

// bit i is set iff k has bit i and lane i of a & b is nonzero
static inline emu_mmask16 emu_mm512_mask_test_epi32_mask (emu_mmask16 k, emu_m512i a, emu_m512i b)
{
    emu_m512i c; emu_c32 z = emu_dup32 (0);
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) c.v[j] = EMU_C64 ((EMU_C32 (a.v[j]) & EMU_C32 (b.v[j])) == z);
    return (emu_mmask16)(~emu_bits32 (c) & k);
}

static inline emu_mmask16 emu_mm512_test_epi32_mask (emu_m512i a, emu_m512i b)
    { return emu_mm512_mask_test_epi32_mask (0xffff, a, b); }

static inline int emu_mm512_reduce_add_epi32 (emu_m512i a)
{
    emu_c32 s = EMU_C32 (a.v[0]); uint32_t t = 0;
    for ( int j = 1 ; j < EMU_CH512 ; j++ ) s += EMU_C32 (a.v[j]);
    for ( int i = 0 ; i < EMU_L32 ; i++ ) t += s[i];
    return (int)t;
}

// ---- operations that move data between lanes

// With AVX2, lane i of a 16-bit permute takes bytes 2(idx & 7) and 2(idx & 7) + 1 of the 16-byte
// block (idx >> 3) & 3: vpshufb picks them out of each block blk[s] (copied to both 128-bit halves),
// and blends on bits 3 and 4 of idx, moved to the top bit of each byte, choose the block.
#if EMU_VB == 32
static inline __m256i emu_pshufw (__m256i const *blk, int nblk, __m256i ix)
{
    __m256i w = _mm256_slli_epi16 (_mm256_and_si256 (ix, _mm256_set1_epi16 (7)), 1);
    __m256i sel = _mm256_add_epi16 (_mm256_or_si256 (w, _mm256_slli_epi16 (w, 8)), _mm256_set1_epi16 (0x0100));
    __m256i b3 = _mm256_or_si256 (_mm256_slli_epi16 (ix, 4), _mm256_slli_epi16 (ix, 12));
    __m256i lo = _mm256_blendv_epi8 (_mm256_shuffle_epi8 (blk[0], sel), _mm256_shuffle_epi8 (blk[1], sel), b3);
    if ( nblk == 2 ) return lo;
    __m256i b4 = _mm256_or_si256 (_mm256_slli_epi16 (ix, 3), _mm256_slli_epi16 (ix, 11));
    __m256i hi = _mm256_blendv_epi8 (_mm256_shuffle_epi8 (blk[2], sel), _mm256_shuffle_epi8 (blk[3], sel), b3);
    return _mm256_blendv_epi8 (lo, hi, b4);
}
#endif

// lane i is a[idx[i] mod 32]
static inline emu_m512i emu_mm512_permutexvar_epi16 (emu_m512i idx, emu_m512i a)
{
    emu_m512i r;
#if EMU_VB == 32
    __m256i blk[4];
    for ( int s = 0 ; s < 4 ; s++ ) blk[s] = _mm256_permute2x128_si256 (EMU_X (a.v[s >> 1]), EMU_X (a.v[s >> 1]), (s & 1) ? 0x11 : 0x00);
    for ( int j = 0 ; j < 2 ; j++ ) r.v[j] = EMU_C64 (emu_pshufw (blk, 4, _mm256_and_si256 (EMU_X (idx.v[j]), _mm256_set1_epi16 (31))));
#else
    uint16_t ix[32], x[32], y[32]; memcpy (ix, &idx, 64); memcpy (x, &a, 64);
    for ( int i = 0 ; i < 32 ; i++ ) y[i] = x[ix[i] & 31];
    memcpy (&r, y, 64);
#endif
    return r;
}

// lane i is a[idx[i] mod 16]
static inline emu_m256i emu_mm256_permutexvar_epi16 (emu_m256i idx, emu_m256i a)
{
    emu_m256i r;
#if EMU_VB == 32
    __m256i blk[2] = { _mm256_permute2x128_si256 (EMU_X (a.v[0]), EMU_X (a.v[0]), 0x00),
                       _mm256_permute2x128_si256 (EMU_X (a.v[0]), EMU_X (a.v[0]), 0x11) };
    r.v[0] = EMU_C64 (emu_pshufw (blk, 2, _mm256_and_si256 (EMU_X (idx.v[0]), _mm256_set1_epi16 (15))));
#else
    uint16_t ix[16], x[16], y[16]; memcpy (ix, &idx, 32); memcpy (x, &a, 32);
    for ( int i = 0 ; i < 16 ; i++ ) y[i] = x[ix[i] & 15];
    memcpy (&r, y, 32);
#endif
    return r;
}

static inline emu_m256i emu_mm512_castsi512_si256 (emu_m512i a)
    { emu_m256i r; for ( int j = 0 ; j < EMU_CH256 ; j++ ) r.v[j] = a.v[j]; return r; }

static inline emu_m256i emu_mm512_extracti64x4_epi64 (emu_m512i a, int imm)
    { emu_m256i r; for ( int j = 0 ; j < EMU_CH256 ; j++ ) r.v[j] = a.v[j + (imm & 1)*EMU_CH256]; return r; }

// the widening conversions: AVX2 has them from 128 to 256 bits; SSE2 interleaves with zeros (or, to
// extend the sign, interleaves a lane with itself and shifts back)
#if EMU_VB == 32
#define EMU_WIDEN(name, from, cvt) \
static inline emu_m512i emu_mm512_##name (from a) \
{ \
    emu_m512i r; \
    r.v[0] = EMU_C64 (cvt (_mm256_castsi256_si128 (EMU_X (a.v[0])))); \
    r.v[1] = EMU_C64 (cvt (_mm256_extracti128_si256 (EMU_X (a.v[0]), 1))); \
    return r; \
}
EMU_WIDEN (cvtepi16_epi32, emu_m256i, _mm256_cvtepi16_epi32)
EMU_WIDEN (cvtepu16_epi32, emu_m256i, _mm256_cvtepu16_epi32)
EMU_WIDEN (cvtepu8_epi16, emu_m256i, _mm256_cvtepu8_epi16)
EMU_WIDEN (cvtepu32_epi64, emu_m256i, _mm256_cvtepu32_epi64)
#undef EMU_WIDEN
#else
#define EMU_WIDEN(name, lo, hi) \
static inline emu_m512i emu_mm512_##name (emu_m256i a) \
{ \
    emu_m512i r; __m128i z = _mm_setzero_si128 (); \
    for ( int j = 0 ; j < 2 ; j++ ) { __m128i x = EMU_X (a.v[j]); r.v[2*j] = EMU_C64 (lo); r.v[2*j+1] = EMU_C64 (hi); } \
    return r; \
}
EMU_WIDEN (cvtepi16_epi32, _mm_srai_epi32 (_mm_unpacklo_epi16 (x, x), 16), _mm_srai_epi32 (_mm_unpackhi_epi16 (x, x), 16))
EMU_WIDEN (cvtepu16_epi32, _mm_unpacklo_epi16 (x, z), _mm_unpackhi_epi16 (x, z))
EMU_WIDEN (cvtepu8_epi16, _mm_unpacklo_epi8 (x, z), _mm_unpackhi_epi8 (x, z))
EMU_WIDEN (cvtepu32_epi64, _mm_unpacklo_epi32 (x, z), _mm_unpackhi_epi32 (x, z))
#undef EMU_WIDEN
#endif

static inline emu_m512i emu_mm512_cvtepu8_epi32 (__m128i a)
{
    emu_m512i r;
#if EMU_VB == 32
    r.v[0] = EMU_C64 (_mm256_cvtepu8_epi32 (a));
    r.v[1] = EMU_C64 (_mm256_cvtepu8_epi32 (_mm_srli_si128 (a, 8)));
#else
    __m128i z = _mm_setzero_si128 (), lo = _mm_unpacklo_epi8 (a, z), hi = _mm_unpackhi_epi8 (a, z);
    r.v[0] = EMU_C64 (_mm_unpacklo_epi16 (lo, z)); r.v[1] = EMU_C64 (_mm_unpackhi_epi16 (lo, z));
    r.v[2] = EMU_C64 (_mm_unpacklo_epi16 (hi, z)); r.v[3] = EMU_C64 (_mm_unpackhi_epi16 (hi, z));
#endif
    return r;
}

// ---- the further intrinsics of g3match_spq

static inline emu_m512i emu_mm512_set1_epi64 (long long a)
    { emu_m512i r; emu_c64 z = {0}; for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = z + (uint64_t)a; return r; }

static inline emu_m512i emu_mm512_set1_epi8 (char a)
    { emu_m512i r; emu_c8 z = {0}; for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (z + (uint8_t)a); return r; }

// (the arguments of _mm512_set_epi32 run from lane 15 down to lane 0)
static inline emu_m512i emu_mm512_set_epi32 (int e15, int e14, int e13, int e12, int e11, int e10, int e9, int e8,
                                             int e7, int e6, int e5, int e4, int e3, int e2, int e1, int e0)
    { return emu_mm512_setr_epi32 (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15); }

static inline void emu_mm256_store_si256 (void *p, emu_m256i a) { memcpy (p, &a, 32); }

static inline void emu_mm_mask_storeu_epi16 (void *p, emu_mmask8 k, __m128i a)
    { uint16_t x[8]; memcpy (x, &a, 16); emu_mask_store16 (p, k, x, 1); }

// POPCNT is not part of every x86-64 CPU
static inline int emu_mm_popcnt_u32 (unsigned int a) { return __builtin_popcount (a); }

#define EMU_OP2(w, name, view, op) \
static inline emu_m##w##i emu_mm##w##_##name (emu_m##w##i a, emu_m##w##i b) \
    { emu_m##w##i r; for ( int j = 0 ; j < EMU_CH##w ; j++ ) r.v[j] = EMU_C64 (view (a.v[j]) op view (b.v[j])); return r; }
EMU_OP2 (512, add_epi64, EMU_C64, +)
EMU_OP2 (512, sub_epi64, EMU_C64, -)
EMU_OP2 (512, mullo_epi64, EMU_C64, *)
EMU_OP2 (512, add_epi8, EMU_C8, +)
EMU_OP2 (512, sub_epi8, EMU_C8, -)
#undef EMU_OP2

// min_epu8, madd_epi16 and the unpacks are SSE2 and AVX2 instructions; the unpacks work within each
// 128-bit lane in AVX2 as in AVX-512
#define EMU_OPI(w, name) \
static inline emu_m##w##i emu_mm##w##_##name (emu_m##w##i a, emu_m##w##i b) \
    { emu_m##w##i r; for ( int j = 0 ; j < EMU_CH##w ; j++ ) r.v[j] = EMU_C64 (EMU_I (name) (EMU_X (a.v[j]), EMU_X (b.v[j]))); return r; }
EMU_OPI (512, min_epu8)
EMU_OPI (512, madd_epi16)
EMU_OPI (512, unpacklo_epi32)
EMU_OPI (512, unpackhi_epi32)
EMU_OPI (512, unpacklo_epi64)
EMU_OPI (512, unpackhi_epi64)
#undef EMU_OPI

static inline emu_m256i emu_mm256_min_epu16 (emu_m256i a, emu_m256i b)
{
    emu_m256i r;
    for ( int j = 0 ; j < EMU_CH256 ; j++ )
#if EMU_VB == 32
        r.v[j] = EMU_C64 (_mm256_min_epu16 (EMU_X (a.v[j]), EMU_X (b.v[j])));
#else
        r.v[j] = EMU_C64 (_mm_sub_epi16 (EMU_X (a.v[j]), _mm_subs_epu16 (EMU_X (a.v[j]), EMU_X (b.v[j]))));
#endif
    return r;
}

static inline emu_m512i emu_mm512_min_epu64 (emu_m512i a, emu_m512i b)
    { emu_m512i r; for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = emu_blend (b.v[j], a.v[j], (emu_c64)(a.v[j] < b.v[j])); return r; }

// each 16-bit lane: the sum of the products of its two unsigned bytes of a with the signed bytes
// of b, with signed saturation; without AVX2, the bytes are separated and extended in 16-bit lanes
static inline emu_m512i emu_mm512_maddubs_epi16 (emu_m512i a, emu_m512i b)
{
    emu_m512i r;
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) {
#if EMU_VB == 32
        r.v[j] = EMU_C64 (_mm256_maddubs_epi16 (EMU_X (a.v[j]), EMU_X (b.v[j])));
#else
        __m128i x = EMU_X (a.v[j]), y = EMU_X (b.v[j]), lo8 = _mm_set1_epi16 (0xff);
        __m128i xe = _mm_and_si128 (x, lo8), xo = _mm_srli_epi16 (x, 8);
        __m128i ye = _mm_srai_epi16 (_mm_slli_epi16 (y, 8), 8), yo = _mm_srai_epi16 (y, 8);
        r.v[j] = EMU_C64 (_mm_adds_epi16 (_mm_mullo_epi16 (xe, ye), _mm_mullo_epi16 (xo, yo)));
#endif
    }
    return r;
}

static inline emu_m512i emu_mm512_slli_epi32 (emu_m512i a, unsigned int imm)
{
    emu_m512i r; __m128i n = _mm_cvtsi32_si128 ((int)imm);
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (EMU_I (sll_epi32) (EMU_X (a.v[j]), n));
    return r;
}

// shift counts above 31 give 0
static inline emu_m512i emu_mm512_srlv_epi32 (emu_m512i a, emu_m512i count)
{
    emu_m512i r;
#if EMU_VB == 32
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) r.v[j] = EMU_C64 (_mm256_srlv_epi32 (EMU_X (a.v[j]), EMU_X (count.v[j])));
#else
    emu_c32 m31 = emu_dup32 (31);
    for ( int j = 0 ; j < EMU_CH512 ; j++ ) {
        emu_c32 c = EMU_C32 (count.v[j]);
        r.v[j] = EMU_C64 ((EMU_C32 (a.v[j]) >> (c & m31)) & (emu_c32)(c <= m31));
    }
#endif
    return r;
}

#define EMU_MASKOP(w, name, mt, view, lanes, op) \
static inline emu_m##w##i emu_mm##w##_##name (emu_m##w##i src, mt k, emu_m##w##i a, emu_m##w##i b) \
{ \
    emu_m##w##i r; \
    for ( int j = 0 ; j < EMU_CH##w ; j++ ) \
        r.v[j] = emu_blend (src.v[j], EMU_C64 (view (a.v[j]) op view (b.v[j])), EMU_C64 (lanes (k, j))); \
    return r; \
}
EMU_MASKOP (512, mask_add_epi32, emu_mmask16, EMU_C32, emu_lanes32, +)
EMU_MASKOP (512, mask_sub_epi64, emu_mmask8, EMU_C64, emu_lanes64, -)
#undef EMU_MASKOP

static inline emu_m512i emu_mm512_mask_mov_epi16 (emu_m512i src, emu_mmask32 k, emu_m512i a)
    { return emu_mm512_mask_blend_epi16 (k, src, a); }

static inline emu_m512i emu_mm512_maskz_mov_epi32 (emu_mmask16 k, emu_m512i a)
    { return emu_mm512_mask_blend_epi32 (k, emu_mm512_setzero_si512 (), a); }

#define EMU_CMP(w, name, mt, view, bits, op, x, y, inv) \
static inline mt emu_mm##w##_##name (emu_m##w##i a, emu_m##w##i b) \
{ \
    emu_m##w##i c; \
    for ( int j = 0 ; j < EMU_CH##w ; j++ ) c.v[j] = EMU_C64 (view (x.v[j]) op view (y.v[j])); \
    return (mt)(inv bits (c)); \
}
EMU_CMP (512, cmpeq_epi32_mask, emu_mmask16, EMU_C32, emu_bits32, ==, a, b, )
EMU_CMP (512, cmpgt_epi32_mask, emu_mmask16, EMU_S32, emu_bits32, >, a, b, )
EMU_CMP (512, cmplt_epi32_mask, emu_mmask16, EMU_S32, emu_bits32, >, b, a, )
EMU_CMP (512, cmplt_epu32_mask, emu_mmask16, EMU_C32, emu_bits32, >=, a, b, ~)
EMU_CMP (512, cmpeq_epu16_mask, emu_mmask32, EMU_C16, emu_bits16, ==, a, b, )
EMU_CMP (512, cmpneq_epu16_mask, emu_mmask32, EMU_C16, emu_bits16, ==, a, b, ~)
EMU_CMP (512, cmplt_epu16_mask, emu_mmask32, EMU_C16, emu_bits16, >=, a, b, ~)
EMU_CMP (512, cmpeq_epu64_mask, emu_mmask8, EMU_C64, emu_bits64, ==, a, b, )
EMU_CMP (512, cmpneq_epu64_mask, emu_mmask8, EMU_C64, emu_bits64, ==, a, b, ~)
EMU_CMP (512, cmpge_epu64_mask, emu_mmask8, EMU_C64, emu_bits64, >=, a, b, )
#undef EMU_CMP

static inline emu_mmask16 emu_mm512_kand (emu_mmask16 a, emu_mmask16 b) { return a & b; }
static inline emu_mmask16 emu_mm512_kandn (emu_mmask16 a, emu_mmask16 b) { return (emu_mmask16)(~a & b); }
static inline emu_mmask16 emu_mm512_kor (emu_mmask16 a, emu_mmask16 b) { return a | b; }
static inline emu_mmask16 emu_kor_mask16 (emu_mmask16 a, emu_mmask16 b) { return a | b; }

// moves of 128-bit blocks; the casts to wider types leave the new lanes zero (AVX-512 leaves them
// undefined)
static inline __m128i emu_mm512_castsi512_si128 (emu_m512i a) { __m128i r; memcpy (&r, &a, 16); return r; }
static inline __m128i emu_mm256_castsi256_si128 (emu_m256i a) { __m128i r; memcpy (&r, &a, 16); return r; }
static inline __m128i emu_mm256_extracti128_si256 (emu_m256i a, int imm)
    { __m128i r; memcpy (&r, (char *)&a + 16*(imm & 1), 16); return r; }
static inline emu_m256i emu_mm256_set_m128i (__m128i hi, __m128i lo)
    { emu_m256i r; memcpy (&r, &lo, 16); memcpy ((char *)&r + 16, &hi, 16); return r; }
static inline emu_m512i emu_mm512_castsi128_si512 (__m128i a)
    { emu_m512i r = emu_mm512_setzero_si512 (); memcpy (&r, &a, 16); return r; }
static inline emu_m512i emu_mm512_castsi256_si512 (emu_m256i a)
    { emu_m512i r = emu_mm512_setzero_si512 (); memcpy (&r, &a, 32); return r; }
static inline emu_m512i emu_mm512_broadcast_i32x4 (__m128i a)
    { emu_m512i r; for ( int k = 0 ; k < 4 ; k++ ) memcpy ((char *)&r + 16*k, &a, 16); return r; }
static inline emu_m512i emu_mm512_inserti32x4 (emu_m512i a, __m128i b, int imm)
    { memcpy ((char *)&a + 16*(imm & 3), &b, 16); return a; }

// blocks 0, 1 of the result are blocks imm[1:0], imm[3:2] of a, and blocks 2, 3 are blocks
// imm[5:4], imm[7:6] of b
static inline emu_m512i emu_mm512_shuffle_i32x4 (emu_m512i a, emu_m512i b, int imm)
{
    emu_m512i r;
    for ( int k = 0 ; k < 4 ; k++ ) memcpy ((char *)&r + 16*k, (char *)(k < 2 ? &a : &b) + 16*((imm >> (2*k)) & 3), 16);
    return r;
}

// the narrowing conversions truncate each lane; the unused high bits of the result are zero
static inline emu_m256i emu_mm512_cvtepi32_epi16 (emu_m512i a)
{
    uint32_t x[16]; uint16_t y[16]; memcpy (x, &a, 64);
    for ( int i = 0 ; i < 16 ; i++ ) y[i] = (uint16_t)x[i];
    emu_m256i r; memcpy (&r, y, 32); return r;
}

static inline __m128i emu_mm512_cvtepi32_epi8 (emu_m512i a)
{
    uint32_t x[16]; uint8_t y[16]; memcpy (x, &a, 64);
    for ( int i = 0 ; i < 16 ; i++ ) y[i] = (uint8_t)x[i];
    __m128i r; memcpy (&r, y, 16); return r;
}

static inline __m128i emu_mm512_cvtepi64_epi16 (emu_m512i a)
{
    uint64_t x[8]; uint16_t y[8]; memcpy (x, &a, 64);
    for ( int i = 0 ; i < 8 ; i++ ) y[i] = (uint16_t)x[i];
    __m128i r = _mm_setzero_si128 (); memcpy (&r, y, 16); return r;
}

// lane i is a[idx[i] mod 32] if bit 5 of idx[i] is clear, else b[idx[i] mod 32]
static inline emu_m512i emu_mm512_permutex2var_epi16 (emu_m512i a, emu_m512i idx, emu_m512i b)
{
    uint16_t ix[32], x[64], y[32]; memcpy (ix, &idx, 64); memcpy (x, &a, 64); memcpy (x + 32, &b, 64);
    for ( int i = 0 ; i < 32 ; i++ ) y[i] = x[ix[i] & 63];
    emu_m512i r; memcpy (&r, y, 64); return r;
}

// lane i is a[idx[i] mod 64] if bit 6 of idx[i] is clear, else b[idx[i] mod 64]
static inline emu_m512i emu_mm512_permutex2var_epi8 (emu_m512i a, emu_m512i idx, emu_m512i b)
{
    uint8_t ix[64], x[128], y[64]; memcpy (ix, &idx, 64); memcpy (x, &a, 64); memcpy (x + 64, &b, 64);
    for ( int i = 0 ; i < 64 ; i++ ) y[i] = x[ix[i] & 127];
    emu_m512i r; memcpy (&r, y, 64); return r;
}

#endif
