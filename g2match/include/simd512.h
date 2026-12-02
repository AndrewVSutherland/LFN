// simd512.h -- the AVX-512 intrinsics used by g2match, g3match_hyp and g3match_spq, with a fallback
// for x86-64 CPUs without them.
//
// If the compiler targets AVX-512 F, BW, VL and DQ (for instance -march=native on a CPU that has them),
// this is <immintrin.h> and the intrinsics compile to AVX-512 instructions.  Otherwise (or with
// -DSIMD512_EMULATE) the AVX-512 intrinsic names and types, and the 256-bit ones, are mapped onto
// the versions in simd512_emu.h, built from AVX2 or SSE2, which give the same results more slowly.
#ifndef SIMD512_H
#define SIMD512_H

// the AVX-512 F, BW, VL and DQ intrinsics, and VBMI's _mm512_permutex2var_epi8, are always available,
// natively or not
#define SIMD512_AVX512 1

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && !defined(SIMD512_EMULATE)

#include <immintrin.h>
#define SIMD512_NATIVE 1
#if !defined(__AVX512VBMI__)   // AVX-512 without VBMI (e.g. Skylake-SP): its byte permute from F and BW
#include "simd512_bw.h"
#undef _mm512_permutex2var_epi8
#define _mm512_permutex2var_epi8 bw_mm512_permutex2var_epi8
#endif

#else

#include "simd512_emu.h"
#define SIMD512_NATIVE 0

// <x86intrin.h>, included by simd512_emu.h, declares these types and intrinsics (some as macros), so
// the names are redirected by macros, after it.  __m128i and the _mm_ intrinsics are SSE2's own.
#define __m512i emu_m512i
#define __m256i emu_m256i
#define __mmask8 emu_mmask8
#define __mmask16 emu_mmask16
#define __mmask32 emu_mmask32

#undef _mm512_setzero_si512
#define _mm512_setzero_si512 emu_mm512_setzero_si512
#undef _mm512_set1_epi32
#define _mm512_set1_epi32 emu_mm512_set1_epi32
#undef _mm512_set1_epi16
#define _mm512_set1_epi16 emu_mm512_set1_epi16
#undef _mm512_setr_epi32
#define _mm512_setr_epi32 emu_mm512_setr_epi32
#undef _mm512_loadu_si512
#define _mm512_loadu_si512 emu_mm512_loadu_si512
#undef _mm512_load_si512
#define _mm512_load_si512 emu_mm512_load_si512
#undef _mm512_storeu_si512
#define _mm512_storeu_si512 emu_mm512_storeu_si512
#undef _mm512_store_si512
#define _mm512_store_si512 emu_mm512_store_si512
#undef _mm512_mask_storeu_epi16
#define _mm512_mask_storeu_epi16 emu_mm512_mask_storeu_epi16
#undef _mm256_mask_storeu_epi16
#define _mm256_mask_storeu_epi16 emu_mm256_mask_storeu_epi16
#undef _mm512_mask_i32gather_epi32
#define _mm512_mask_i32gather_epi32 emu_mm512_mask_i32gather_epi32
#undef _mm512_add_epi32
#define _mm512_add_epi32 emu_mm512_add_epi32
#undef _mm512_sub_epi32
#define _mm512_sub_epi32 emu_mm512_sub_epi32
#undef _mm512_mullo_epi32
#define _mm512_mullo_epi32 emu_mm512_mullo_epi32
#undef _mm512_mask_sub_epi32
#define _mm512_mask_sub_epi32 emu_mm512_mask_sub_epi32
#undef _mm512_srli_epi32
#define _mm512_srli_epi32 emu_mm512_srli_epi32
#undef _mm512_sllv_epi32
#define _mm512_sllv_epi32 emu_mm512_sllv_epi32
#undef _mm512_cmpge_epu32_mask
#define _mm512_cmpge_epu32_mask emu_mm512_cmpge_epu32_mask
#undef _mm512_mask_test_epi32_mask
#define _mm512_mask_test_epi32_mask emu_mm512_mask_test_epi32_mask
#undef _mm512_mask_blend_epi32
#define _mm512_mask_blend_epi32 emu_mm512_mask_blend_epi32
#undef _mm512_reduce_add_epi32
#define _mm512_reduce_add_epi32 emu_mm512_reduce_add_epi32
#undef _mm512_add_epi16
#define _mm512_add_epi16 emu_mm512_add_epi16
#undef _mm512_sub_epi16
#define _mm512_sub_epi16 emu_mm512_sub_epi16
#undef _mm512_mullo_epi16
#define _mm512_mullo_epi16 emu_mm512_mullo_epi16
#undef _mm512_mulhi_epu16
#define _mm512_mulhi_epu16 emu_mm512_mulhi_epu16
#undef _mm512_mask_add_epi16
#define _mm512_mask_add_epi16 emu_mm512_mask_add_epi16
#undef _mm512_mask_sub_epi16
#define _mm512_mask_sub_epi16 emu_mm512_mask_sub_epi16
#undef _mm512_mask_set1_epi16
#define _mm512_mask_set1_epi16 emu_mm512_mask_set1_epi16
#undef _mm512_slli_epi16
#define _mm512_slli_epi16 emu_mm512_slli_epi16
#undef _mm512_cmpge_epu16_mask
#define _mm512_cmpge_epu16_mask emu_mm512_cmpge_epu16_mask
#undef _mm512_cmpgt_epu16_mask
#define _mm512_cmpgt_epu16_mask emu_mm512_cmpgt_epu16_mask
#undef _mm512_cmpneq_epi16_mask
#define _mm512_cmpneq_epi16_mask emu_mm512_cmpneq_epi16_mask
#undef _mm512_permutexvar_epi16
#define _mm512_permutexvar_epi16 emu_mm512_permutexvar_epi16
#undef _mm512_and_si512
#define _mm512_and_si512 emu_mm512_and_si512
#undef _mm512_or_si512
#define _mm512_or_si512 emu_mm512_or_si512
#undef _mm512_srli_epi64
#define _mm512_srli_epi64 emu_mm512_srli_epi64
#undef _mm512_slli_epi64
#define _mm512_slli_epi64 emu_mm512_slli_epi64
#undef _mm512_mul_epu32
#define _mm512_mul_epu32 emu_mm512_mul_epu32
#undef _mm512_castsi512_si256
#define _mm512_castsi512_si256 emu_mm512_castsi512_si256
#undef _mm512_extracti64x4_epi64
#define _mm512_extracti64x4_epi64 emu_mm512_extracti64x4_epi64
#undef _mm512_cvtepi16_epi32
#define _mm512_cvtepi16_epi32 emu_mm512_cvtepi16_epi32
#undef _mm512_cvtepu8_epi32
#define _mm512_cvtepu8_epi32 emu_mm512_cvtepu8_epi32
#undef _mm512_cvtepu32_epi64
#define _mm512_cvtepu32_epi64 emu_mm512_cvtepu32_epi64

// for g3match_hyp
#undef _mm256_add_epi16
#define _mm256_add_epi16 emu_mm256_add_epi16
#undef _mm256_cmpge_epu16_mask
#define _mm256_cmpge_epu16_mask emu_mm256_cmpge_epu16_mask
#undef _mm256_extract_epi16
#define _mm256_extract_epi16 emu_mm256_extract_epi16
#undef _mm256_load_si256
#define _mm256_load_si256 emu_mm256_load_si256
#undef _mm256_loadu_si256
#define _mm256_loadu_si256 emu_mm256_loadu_si256
#undef _mm256_mask_mov_epi16
#define _mm256_mask_mov_epi16 emu_mm256_mask_mov_epi16
#undef _mm256_mask_sub_epi16
#define _mm256_mask_sub_epi16 emu_mm256_mask_sub_epi16
#undef _mm256_maskz_mov_epi16
#define _mm256_maskz_mov_epi16 emu_mm256_maskz_mov_epi16
#undef _mm256_mulhi_epu16
#define _mm256_mulhi_epu16 emu_mm256_mulhi_epu16
#undef _mm256_mullo_epi16
#define _mm256_mullo_epi16 emu_mm256_mullo_epi16
#undef _mm256_permutexvar_epi16
#define _mm256_permutexvar_epi16 emu_mm256_permutexvar_epi16
#undef _mm256_set1_epi16
#define _mm256_set1_epi16 emu_mm256_set1_epi16
#undef _mm256_setr_epi16
#define _mm256_setr_epi16 emu_mm256_setr_epi16
#undef _mm256_setzero_si256
#define _mm256_setzero_si256 emu_mm256_setzero_si256
#undef _mm256_sub_epi16
#define _mm256_sub_epi16 emu_mm256_sub_epi16
#undef _mm512_cmpeq_epi16_mask
#define _mm512_cmpeq_epi16_mask emu_mm512_cmpeq_epi16_mask
#undef _mm512_cmpgt_epi16_mask
#define _mm512_cmpgt_epi16_mask emu_mm512_cmpgt_epi16_mask
#undef _mm512_cvtepu16_epi32
#define _mm512_cvtepu16_epi32 emu_mm512_cvtepu16_epi32
#undef _mm512_cvtepu8_epi16
#define _mm512_cvtepu8_epi16 emu_mm512_cvtepu8_epi16
#undef _mm512_i32gather_epi32
#define _mm512_i32gather_epi32 emu_mm512_i32gather_epi32
#undef _mm512_mask_blend_epi16
#define _mm512_mask_blend_epi16 emu_mm512_mask_blend_epi16
#undef _mm512_maskz_set1_epi16
#define _mm512_maskz_set1_epi16 emu_mm512_maskz_set1_epi16
#undef _mm512_min_epu16
#define _mm512_min_epu16 emu_mm512_min_epu16
#undef _mm512_test_epi32_mask
#define _mm512_test_epi32_mask emu_mm512_test_epi32_mask

// for g3match_spq
#undef _mm512_set1_epi64
#define _mm512_set1_epi64 emu_mm512_set1_epi64
#undef _mm512_set1_epi8
#define _mm512_set1_epi8 emu_mm512_set1_epi8
#undef _mm512_set_epi32
#define _mm512_set_epi32 emu_mm512_set_epi32
#undef _mm256_store_si256
#define _mm256_store_si256 emu_mm256_store_si256
#undef _mm_mask_storeu_epi16
#define _mm_mask_storeu_epi16 emu_mm_mask_storeu_epi16
#undef _mm_popcnt_u32
#define _mm_popcnt_u32 emu_mm_popcnt_u32
#undef _mm256_min_epu16
#define _mm256_min_epu16 emu_mm256_min_epu16
#undef _mm512_min_epu64
#define _mm512_min_epu64 emu_mm512_min_epu64
#undef _mm512_maddubs_epi16
#define _mm512_maddubs_epi16 emu_mm512_maddubs_epi16
#undef _mm512_slli_epi32
#define _mm512_slli_epi32 emu_mm512_slli_epi32
#undef _mm512_srlv_epi32
#define _mm512_srlv_epi32 emu_mm512_srlv_epi32
#undef _mm512_mask_mov_epi16
#define _mm512_mask_mov_epi16 emu_mm512_mask_mov_epi16
#undef _mm512_maskz_mov_epi32
#define _mm512_maskz_mov_epi32 emu_mm512_maskz_mov_epi32
#undef _mm512_kand
#define _mm512_kand emu_mm512_kand
#undef _mm512_kandn
#define _mm512_kandn emu_mm512_kandn
#undef _mm512_kor
#define _mm512_kor emu_mm512_kor
#undef _kor_mask16
#define _kor_mask16 emu_kor_mask16
#undef _mm512_castsi512_si128
#define _mm512_castsi512_si128 emu_mm512_castsi512_si128
#undef _mm256_castsi256_si128
#define _mm256_castsi256_si128 emu_mm256_castsi256_si128
#undef _mm256_extracti128_si256
#define _mm256_extracti128_si256 emu_mm256_extracti128_si256
#undef _mm256_set_m128i
#define _mm256_set_m128i emu_mm256_set_m128i
#undef _mm512_castsi128_si512
#define _mm512_castsi128_si512 emu_mm512_castsi128_si512
#undef _mm512_castsi256_si512
#define _mm512_castsi256_si512 emu_mm512_castsi256_si512
#undef _mm512_broadcast_i32x4
#define _mm512_broadcast_i32x4 emu_mm512_broadcast_i32x4
#undef _mm512_inserti32x4
#define _mm512_inserti32x4 emu_mm512_inserti32x4
#undef _mm512_shuffle_i32x4
#define _mm512_shuffle_i32x4 emu_mm512_shuffle_i32x4
#undef _mm512_cvtepi32_epi16
#define _mm512_cvtepi32_epi16 emu_mm512_cvtepi32_epi16
#undef _mm512_cvtepi32_epi8
#define _mm512_cvtepi32_epi8 emu_mm512_cvtepi32_epi8
#undef _mm512_cvtepi64_epi16
#define _mm512_cvtepi64_epi16 emu_mm512_cvtepi64_epi16
#undef _mm512_permutex2var_epi16
#define _mm512_permutex2var_epi16 emu_mm512_permutex2var_epi16
#undef _mm512_permutex2var_epi8
#define _mm512_permutex2var_epi8 emu_mm512_permutex2var_epi8
#undef _mm512_add_epi64
#define _mm512_add_epi64 emu_mm512_add_epi64
#undef _mm512_sub_epi64
#define _mm512_sub_epi64 emu_mm512_sub_epi64
#undef _mm512_mullo_epi64
#define _mm512_mullo_epi64 emu_mm512_mullo_epi64
#undef _mm512_add_epi8
#define _mm512_add_epi8 emu_mm512_add_epi8
#undef _mm512_sub_epi8
#define _mm512_sub_epi8 emu_mm512_sub_epi8
#undef _mm512_min_epu8
#define _mm512_min_epu8 emu_mm512_min_epu8
#undef _mm512_madd_epi16
#define _mm512_madd_epi16 emu_mm512_madd_epi16
#undef _mm512_unpacklo_epi32
#define _mm512_unpacklo_epi32 emu_mm512_unpacklo_epi32
#undef _mm512_unpackhi_epi32
#define _mm512_unpackhi_epi32 emu_mm512_unpackhi_epi32
#undef _mm512_unpacklo_epi64
#define _mm512_unpacklo_epi64 emu_mm512_unpacklo_epi64
#undef _mm512_unpackhi_epi64
#define _mm512_unpackhi_epi64 emu_mm512_unpackhi_epi64
#undef _mm512_mask_add_epi32
#define _mm512_mask_add_epi32 emu_mm512_mask_add_epi32
#undef _mm512_mask_sub_epi64
#define _mm512_mask_sub_epi64 emu_mm512_mask_sub_epi64
#undef _mm512_cmpeq_epi32_mask
#define _mm512_cmpeq_epi32_mask emu_mm512_cmpeq_epi32_mask
#undef _mm512_cmpgt_epi32_mask
#define _mm512_cmpgt_epi32_mask emu_mm512_cmpgt_epi32_mask
#undef _mm512_cmplt_epi32_mask
#define _mm512_cmplt_epi32_mask emu_mm512_cmplt_epi32_mask
#undef _mm512_cmplt_epu32_mask
#define _mm512_cmplt_epu32_mask emu_mm512_cmplt_epu32_mask
#undef _mm512_cmpeq_epu16_mask
#define _mm512_cmpeq_epu16_mask emu_mm512_cmpeq_epu16_mask
#undef _mm512_cmpneq_epu16_mask
#define _mm512_cmpneq_epu16_mask emu_mm512_cmpneq_epu16_mask
#undef _mm512_cmplt_epu16_mask
#define _mm512_cmplt_epu16_mask emu_mm512_cmplt_epu16_mask
#undef _mm512_cmpeq_epu64_mask
#define _mm512_cmpeq_epu64_mask emu_mm512_cmpeq_epu64_mask
#undef _mm512_cmpneq_epu64_mask
#define _mm512_cmpneq_epu64_mask emu_mm512_cmpneq_epu64_mask
#undef _mm512_cmpge_epu64_mask
#define _mm512_cmpge_epu64_mask emu_mm512_cmpge_epu64_mask

#endif

#endif
