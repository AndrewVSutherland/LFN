/* spqfilt.h - the (c1,c2,c3)-mod-p admissible-set test behind the spqhw
 * Hasse-Witt pre-filter, shared by the g3engine battery HW stage and the
 * isoclass -T census.
 *
 * The admissible set at a full-triple prime p is the reduction mod p of the
 * expanded cover triples (A1,A2,A3) = (a1+b, a2+a1*b+p, 2*p*a1+b*a2) over the
 * elliptic trace window |b| <= 2 sqrt p (build_target / tgt_init convention;
 * twist images included by the caller feeding both signs).  A smooth curve
 * whose Lp mod p = (1 + c1 T + c2 T^2 + c3 T^3 + ...) fails spqf_pass is
 * provably incompatible (L_A * L_E divisibility fails already mod p); a
 * singular curve fails "good reduction at p" instead -- either way a REJECT
 * on spqf_pass()==0 only ever drops a proven non-output.
 *
 * SOUNDNESS: the set must be COMPLETE -- overflow aborts loudly rather than
 * truncate (a truncated set would false-reject true candidates).
 */
#pragma once
#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SPQF_MINP 5
#define SPQF_MAXP 77          /* spqhw_batch bound (u16 accumulation, spqhw.h) */
#define SPQF_MAXK 2048        /* >= TG_MAXTR (1024) expanded triples */

/* the HW stages require the SIMD batch: the non-AVX flush would route every
 * lane through the GLOBAL scalar context, which is not safe under the
 * multi-prime parallel use the integrations make */
#if SIMD512_AVX512
#define SPQF_SIMD_OK 1
#else
#define SPQF_SIMD_OK 0
#endif

typedef struct {
    uint32_t p;
    int n;                    /* # distinct admissible (c1,c2,c3) mod p */
    uint32_t key[SPQF_MAXK];  /* sorted (c1<<14)|(c2<<7)|c3, c_i in [0,p), p < 128 */
} spqfilt_t;

/* batch-eligible prime? (the scalar path reaches 127 but is not worth it) */
static inline int spqf_eligible(uint32_t p){ return p >= SPQF_MINP && p <= SPQF_MAXP; }

static inline uint32_t spqf_redi(int64_t x, uint32_t p){
    int64_t r = x % (int64_t)p; if (r < 0) r += p; return (uint32_t)r; }

static inline void spqf_init(spqfilt_t*W, uint32_t p){ W->p = p; W->n = 0; }

/* add one expanded cover triple (A1,A2,A3) -- integer, any sign */
static inline void spqf_add(spqfilt_t*W, int64_t A1, int64_t A2, int64_t A3){
    if (W->n >= SPQF_MAXK){   /* never truncate: that would false-reject */
        fprintf(stderr, "spqfilt: admissible set overflow at p=%u (>%d)\n", W->p, SPQF_MAXK);
        abort();
    }
    W->key[W->n++] = (spqf_redi(A1,W->p)<<14) | (spqf_redi(A2,W->p)<<7) | spqf_redi(A3,W->p);
}

static int spqf_cmp_u32(const void*a, const void*b){
    uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
    return x < y ? -1 : (x > y ? 1 : 0); }

/* sort + dedupe; call once after the last spqf_add */
static inline void spqf_seal(spqfilt_t*W){
    qsort(W->key, W->n, sizeof(uint32_t), spqf_cmp_u32);
    int m = 0;
    for (int i = 0; i < W->n; i++) if (!m || W->key[i] != W->key[m-1]) W->key[m++] = W->key[i];
    W->n = m;
}

static inline int spqf_pass(const spqfilt_t*W, uint32_t c1, uint32_t c2, uint32_t c3){
    uint32_t k = (c1<<14) | (c2<<7) | c3;
    int lo = 0, hi = W->n - 1;
    while (lo <= hi){ int m = (lo+hi) >> 1;
        if (W->key[m] == k) return 1;
        if (W->key[m] < k) lo = m+1; else hi = m-1; }
    return 0;
}
