/* spqhw_batch.c -- 32-curve SoA batch of the sparse (5.16u-style) smooth-
 * plane-quartic Hasse-Witt computation of spqhw_u.c, for the g3match_spq
 * "many curves, one small prime" workloads (isoclass rep builds, battery
 * filters).  g3hw_simd.h-style: one zmm register = one value across 32
 * curves in 16-bit lanes, so every step of every phase is straight-line
 * lane arithmetic -- no gathers, no horizontal reductions anywhere.
 *
 * Phases (all SoA, all masked where lanes diverge):
 *  - normalize: lane-wise nondegeneracy check (vertices + 3 closed-form edge
 *    quartic discriminants); bad lanes get permutation + three elementary
 *    shears with per-lane random parameters, blended in under the bad-lane
 *    mask (up to 24 attempts, then the lane falls back to the scalar path).
 *  - tau build (x2): table-routed A/M fill, masked-pivot 8x16 Gauss-Jordan
 *    across lanes (per-lane row swaps via blend cascades, per-lane inverse
 *    via a vpermi2w lookup into the ctx inverse table), fused BJ = adjA*MJ.
 *  - Q-power block: the h^2-Hensel route of spqhw_u.c, lane-wise (deg-4
 *    powmod with a shared exponent schedule + a masked-pivot 4x5 solve for
 *    s = -r'/(H') mod H).
 *  - sweeps: t = 0..p-2; dense rows accumulate 11-term u16 chunks (11 p^2 <
 *    2^16 caps the batch at p <= 77 -- covers the target range [5,73]);
 *    the tau step matrix is maintained additively (R += T1d) fused into the
 *    second use pass.
 *  - extraction + L-poly, lane-wise.
 * Lanes that any phase cannot handle (singular 8x8 system, normalize cap)
 * are recomputed with the scalar hw_spq_matrix_u; ok=0 only if that fails.
 *
 * Validated against per-curve hw_spq_matrix_u (c1,c2,c3 equality -- the
 * models may differ, Lp mod p is invariant) on random smooth curves at all
 * p in [5,73], including partial batches and a forced-fallback run.
 */

#include <stdint.h>
#include <string.h>
#include "b32.h"
#include "spqbase.h"
#include "spqhw.h"
#include "spqhw_internal.h"

#ifdef SPQ_PROFILE
#include <x86intrin.h>
uint64_t spqb_prof[8];
const char *spqb_prof_names[8] = {
    "normalize", "tau", "qpow", "sweeps", "extract", "fallback", "avec", "misc"
};
#define BPROF_T() __rdtsc()
#define BPROF_ADD(i, t0) (spqb_prof[i] += __rdtsc() - (t0))
#else
#define BPROF_T() 0
#define BPROF_ADD(i, t0) ((void)(t0))
#endif

#include "simd512.h"
#if SIMD512_AVX512 && !defined(SPQ_U_FORCE_SCALAR)
#define SPQB_AVX512 1
#else
#define SPQB_AVX512 0
#endif

/* ---------------- public: init / add ---------------- */

void spqhw_batch_init(spqhw_batch *B, uint32_t p) {
    memset(B, 0, sizeof *B);
    B->p = p;
    B->pinv = b32_minv(p);
    B->m32 = (uint32_t)(0xFFFFFFFFFFFFFFFFULL / p >> 32);
    B->mag16 = 0x10000u / p;
    B->inv[1] = 1;
    for (uint32_t i = 2; i < p && i < 128; ++i)
        B->inv[i] = (uint16_t)(p - (uint32_t)(p / i) * B->inv[p % i] % p);
    spqhw_build_tables();
    spqhw_gen_subst_mats(B->Tmat, p);
    /* sparse-direct tau-build safety: each T0/T1 cell accumulates at most
     * 2 unreduced u16 terms (< p^2 each) per (a,ti) pair mapping to its
     * column, so the per-column pair count must keep 2*count*(p-1)^2 < 2^16.
     * The gcM tables are fixed, so this is a structural invariant -- verify
     * it once, loudly. */
    {
        int cnt[22] = {0};
        for (int a = 0; a < 4; ++a)
            for (int ti = 0; ti < 10; ++ti)
                cnt[spqhw_UT.gcM[a][ti]]++;
        for (int j = 0; j < 22; ++j)
            if ((uint64_t)2 * cnt[j] * (p - 1) * (p - 1) >= 65536) {
                fprintf(stderr, "spqhw_batch_init: tau accumulation overflow "
                        "(col %d, %d pairs, p=%u)\n", j, cnt[j], p);
                abort();
            }
    }
}

void spqhw_batch_add(spqhw_batch *B, long f[15]) {
    int i = B->n++;
    memcpy(B->fraw[i], f, 15 * sizeof(long));
    for (int k = 0; k < 15; ++k)
        B->F[k][i] = (uint16_t)b32_red_si(f[k], B->p, B->pinv);
}

/* scalar fallback for one lane (also the whole flush in non-AVX builds) */
static void b_scalar_lane(spqhw_batch *B, int i) {
    long w[9];
    if (hw_spq_matrix_u(w, B->fraw[i], (long)B->p) == 3) {
        uint32_t Ap[3][3], L[3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Ap[r][c] = (uint32_t)w[3 * r + c];
        spq_cm_lpoly_u32(L, Ap, B->p);
        B->c123[i][0] = (uint16_t)L[0];
        B->c123[i][1] = (uint16_t)L[1];
        B->c123[i][2] = (uint16_t)L[2];
        B->ok[i] = 1;
    } else {
        B->ok[i] = 0;
    }
}

#if !SPQB_AVX512

void spqhw_batch_flush(spqhw_batch *B) {
    for (int i = 0; i < B->n; ++i) b_scalar_lane(B, i);
    B->n = 0;
}

#else /* the SoA implementation */

#define ZLOAD(a)     _mm512_load_si512((const void*)(a))
#define ZSTORE(a, v) _mm512_store_si512((void*)(a), (v))

typedef struct {            /* hot per-flush constants */
    __m512i pv, mag, zero, one;
    __m512i tab[4];         /* inverse table for vpermi2w lookups */
    uint32_t p;
    int wide;               /* p >= 64: need the second table pair */
} b_env;

static inline __m512i b_red16(b_env *E, __m512i x) {
    __m512i q = _mm512_mulhi_epu16(x, E->mag);
    __m512i r = _mm512_sub_epi16(x, _mm512_mullo_epi16(q, E->pv));
    return _mm512_min_epu16(r, _mm512_sub_epi16(r, E->pv));
}
static inline __m512i b_mulmod(b_env *E, __m512i a, __m512i b) {
    return b_red16(E, _mm512_mullo_epi16(a, b));
}
static inline __m512i b_submod(b_env *E, __m512i a, __m512i b) {
    __m512i d = _mm512_sub_epi16(a, b);
    return _mm512_min_epu16(d, _mm512_add_epi16(d, E->pv));
}
static inline __m512i b_addmod(b_env *E, __m512i a, __m512i b) {
    __m512i s = _mm512_add_epi16(a, b);
    return _mm512_min_epu16(s, _mm512_sub_epi16(s, E->pv));
}
static inline __m512i b_negmod(b_env *E, __m512i a) {
    return b_submod(E, E->zero, a);
}
/* inverse-table lookup, idx lanes in [1, p) */
static inline __m512i b_invv(b_env *E, __m512i idx) {
    __m512i lo = _mm512_permutex2var_epi16(E->tab[0], idx, E->tab[1]);
    if (!E->wide) return lo;
    __m512i hi = _mm512_permutex2var_epi16(E->tab[2], idx, E->tab[3]);
    __mmask32 m = _mm512_cmpge_epu16_mask(idx, _mm512_set1_epi16(64));
    return _mm512_mask_mov_epi16(lo, m, hi);
}

static void b_env_init(b_env *E, spqhw_batch *B) {
    E->p = B->p;
    E->pv = _mm512_set1_epi16((short)B->p);
    E->mag = _mm512_set1_epi16((short)B->mag16);
    E->zero = _mm512_setzero_si512();
    E->one = _mm512_set1_epi16(1);
    for (int t = 0; t < 4; ++t) E->tab[t] = ZLOAD(&B->inv[32 * t]);
    E->wide = B->p >= 64;
}

/* ---------------- nondegeneracy (lane-wise) ---------------- */

/* closed-form disc of e4 t^4 + ... + e0, lane-wise (cf. u_quartic_disc) */
static __m512i b_disc4(b_env *E, __m512i e0, __m512i e1, __m512i e2,
                       __m512i e3, __m512i e4) {
    __m512i a = e4, b = e3, c = e2, d = e1, e = e0;
    __m512i a2 = b_mulmod(E, a, a), a3 = b_mulmod(E, a2, a);
    __m512i b2 = b_mulmod(E, b, b), b3 = b_mulmod(E, b2, b), b4 = b_mulmod(E, b2, b2);
    __m512i c2 = b_mulmod(E, c, c), c3 = b_mulmod(E, c2, c), c4 = b_mulmod(E, c2, c2);
    __m512i d2 = b_mulmod(E, d, d), d3 = b_mulmod(E, d2, d), d4 = b_mulmod(E, d2, d2);
    __m512i e2_ = b_mulmod(E, e, e), e3_ = b_mulmod(E, e2_, e);
    __m512i T, res = E->zero;
    uint32_t p = E->p;
#define BADD(cf) do { \
    int64_t cs = (cf); \
    uint32_t cu = (uint32_t)((cs % (int64_t)p + p) % p); \
    __m512i tv = b_mulmod(E, _mm512_set1_epi16((short)cu), T); \
    res = b_addmod(E, res, tv); \
} while (0)
    T = b_mulmod(E, a3, e3_);                                     BADD(256);
    T = b_mulmod(E, a2, b_mulmod(E, b, b_mulmod(E, d, e2_)));     BADD(-192);
    T = b_mulmod(E, a2, b_mulmod(E, c2, e2_));                    BADD(-128);
    T = b_mulmod(E, a2, b_mulmod(E, c, b_mulmod(E, d2, e)));      BADD(144);
    T = b_mulmod(E, a2, d4);                                      BADD(-27);
    T = b_mulmod(E, a, b_mulmod(E, b2, b_mulmod(E, c, e2_)));     BADD(144);
    T = b_mulmod(E, a, b_mulmod(E, b2, b_mulmod(E, d2, e)));      BADD(-6);
    T = b_mulmod(E, a, b_mulmod(E, b, b_mulmod(E, c2, b_mulmod(E, d, e)))); BADD(-80);
    T = b_mulmod(E, a, b_mulmod(E, b, b_mulmod(E, c, d3)));       BADD(18);
    T = b_mulmod(E, a, b_mulmod(E, c4, e));                       BADD(16);
    T = b_mulmod(E, a, b_mulmod(E, c3, d2));                      BADD(-4);
    T = b_mulmod(E, b4, e2_);                                     BADD(-27);
    T = b_mulmod(E, b3, b_mulmod(E, c, b_mulmod(E, d, e)));       BADD(18);
    T = b_mulmod(E, b3, d3);                                      BADD(-4);
    T = b_mulmod(E, b2, b_mulmod(E, c3, e));                      BADD(-4);
    T = b_mulmod(E, b2, b_mulmod(E, c2, d2));                     BADD(1);
#undef BADD
    return res;
}

/* GOOD mask: vertices nonzero + 3 edge quartics squarefree */
static __mmask32 b_nondegen(b_env *E, uint16_t F[15][SPQHW_B]) {
    __mmask32 good;
    good  = _mm512_cmpneq_epu16_mask(ZLOAD(F[0]), E->zero);
    good &= _mm512_cmpneq_epu16_mask(ZLOAD(F[10]), E->zero);
    good &= _mm512_cmpneq_epu16_mask(ZLOAD(F[14]), E->zero);
    if (!good) return 0;
    __m512i d;
    d = b_disc4(E, ZLOAD(F[10]), ZLOAD(F[6]), ZLOAD(F[3]), ZLOAD(F[1]), ZLOAD(F[0]));
    good &= _mm512_cmpneq_epu16_mask(d, E->zero);
    if (!good) return 0;
    d = b_disc4(E, ZLOAD(F[14]), ZLOAD(F[13]), ZLOAD(F[12]), ZLOAD(F[11]), ZLOAD(F[10]));
    good &= _mm512_cmpneq_epu16_mask(d, E->zero);
    if (!good) return 0;
    d = b_disc4(E, ZLOAD(F[0]), ZLOAD(F[2]), ZLOAD(F[5]), ZLOAD(F[9]), ZLOAD(F[14]));
    good &= _mm512_cmpneq_epu16_mask(d, E->zero);
    return good;
}

static const uint8_t b_binom[5][5] = {
    {1,0,0,0,0},{1,1,0,0,0},{1,2,1,0,0},{1,3,3,1,0},{1,4,6,4,1}
};

/* shear var_dst += alpha*var_src on the SoA coefficients, in place */
static void b_shear(b_env *E, uint16_t G[15][SPQHW_B], int dst, int src,
                    __m512i ap[5]) {
    uint16_t W[15][SPQHW_B] __attribute__((aligned(64)));
    memset(W, 0, sizeof W);
    for (int i = 0; i < 15; ++i) {
        __m512i fi = ZLOAD(G[i]);
        int e[3] = {spqhw_mono_d4[i][0], spqhw_mono_d4[i][1], spqhw_mono_d4[i][2]};
        int ed = e[dst];
        for (int j = 0; j <= ed; ++j) {
            uint32_t bn = b_binom[ed][j] % E->p;
            __m512i cf = b_mulmod(E, _mm512_set1_epi16((short)bn), ap[ed - j]);
            __m512i v = b_mulmod(E, cf, fi);
            int ne[3] = {e[0], e[1], e[2]};
            ne[dst] = j;
            ne[src] += ed - j;
            int A = ne[0], Bc = ne[1];
            int q = 0;
            for (int k = 4; k > A; --k) q += 5 - k;
            q += 4 - A - Bc;
            ZSTORE(W[q], b_addmod(E, ZLOAD(W[q]), v));
        }
    }
    memcpy(G, W, sizeof W);
}

static uint64_t b_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *st = x;
}

/* produce nondegenerate models in F (in place); returns the mask of lanes
 * that still need the scalar fallback */
static __mmask32 b_normalize(b_env *E, uint16_t F[15][SPQHW_B],
                             uint16_t Tmat[SPQHW_NORM_K][15][15]) {
    __mmask32 bad = ~b_nondegen(E, F);
    if (!bad) return 0;
    uint16_t F0[15][SPQHW_B] __attribute__((aligned(64)));
    uint16_t G[15][SPQHW_B] __attribute__((aligned(64)));
    memcpy(F0, F, sizeof F0);
    /* Primary: the precomputed substitution family -- straight 15x15
     * broadcast-constant matvecs, no per-attempt randomness or copies.
     * 11+4 chunking keeps the u16 accumulations exact for p <= 77. */
    for (int k = 0; k < SPQHW_NORM_K && bad; ++k) {
        for (int q = 0; q < 15; ++q) {
            __m512i a0 = E->zero, a1 = E->zero;
            for (int j = 0; j < 15; ++j) {
                __m512i t = _mm512_mullo_epi16(
                    _mm512_set1_epi16((short)Tmat[k][q][j]), ZLOAD(F0[j]));
                if (j < 11) a0 = _mm512_add_epi16(a0, t);
                else        a1 = _mm512_add_epi16(a1, t);
            }
            ZSTORE(G[q], b_addmod(E, b_red16(E, a0), b_red16(E, a1)));
        }
        __mmask32 newgood = b_nondegen(E, G) & bad;
        if (newgood) {
            for (int q = 0; q < 15; ++q)
                ZSTORE(F[q], _mm512_mask_mov_epi16(ZLOAD(F[q]), newgood, ZLOAD(G[q])));
            bad &= ~newgood;
        }
    }
    if (!bad) return 0;
    uint64_t st = 0xC0FFEEC0DEDABA77ULL;
    uint16_t prm[5][SPQHW_B];
    /* Tail (rarely reached): shear attempts with fresh randomness, cf. the
     * scalar u_normalize.  Attempts >= 12 prepend the two UPPER shears (the
     * Bruhat big cell), rescuing the ~1/p^3 of smooth curves with all three
     * vertex coefficients zero that a lower-only family can never fix.  The
     * masked loop only runs while some lane is still bad. */
    for (int attempt = 0; attempt < 48 && bad; ++attempt) {
        int s = attempt % 6;
        int k0 = (attempt >= 12) ? 0 : 2;
        for (int q = 0; q < 15; ++q)
            memcpy(G[q], F0[spqhw_UT.perm15[s][q]], SPQHW_B * sizeof(uint16_t));
        for (int k = k0; k < 5; ++k)
            for (int l = 0; l < SPQHW_B; ++l)
                prm[k][l] = (uint16_t)(b_rng_next(&st) % E->p);
        for (int k = k0; k < 5; ++k) {
            static const int dstsrc[5][2] = { {0,2}, {1,2}, {1,0}, {2,0}, {2,1} };
            __m512i ap[5];
            ap[0] = E->one;
            ap[1] = ZLOAD(prm[k]);
            for (int e = 2; e <= 4; ++e) ap[e] = b_mulmod(E, ap[e-1], ap[1]);
            b_shear(E, G, dstsrc[k][0], dstsrc[k][1], ap);
        }
        __mmask32 newgood = b_nondegen(E, G) & bad;
        if (newgood) {
            for (int q = 0; q < 15; ++q)
                ZSTORE(F[q], _mm512_mask_mov_epi16(ZLOAD(F[q]), newgood, ZLOAD(G[q])));
            bad &= ~newgood;
        }
    }
    return bad;
}

/* ---------------- masked-pivot linear algebra ---------------- */

/* invert the 8x8 SoA system A in place-ish: AI = A^{-1}, det = det(A).
 * Returns the mask of SINGULAR lanes (their AI/det are garbage). */
static __mmask32 b_inv8(b_env *E, uint16_t AI[8][8][SPQHW_B],
                        __m512i *det_out, uint16_t A[8][8][SPQHW_B]) {
    uint16_t Bm[8][16][SPQHW_B] __attribute__((aligned(64)));
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j)
            memcpy(Bm[i][j], A[i][j], SPQHW_B * sizeof(uint16_t));
        for (int j = 0; j < 8; ++j) {
            memset(Bm[i][8 + j], 0, SPQHW_B * sizeof(uint16_t));
            if (i == j)
                for (int l = 0; l < SPQHW_B; ++l) Bm[i][8 + j][l] = 1;
        }
    }
    __m512i det = E->one;
    __mmask32 fail = 0;
    for (int c = 0; c < 8; ++c) {
        __m512i pivot = ZLOAD(Bm[c][c]);
        __mmask32 zerom = _mm512_cmpeq_epu16_mask(pivot, E->zero);
        for (int r = c + 1; r < 8 && zerom; ++r) {
            __m512i cand = ZLOAD(Bm[r][c]);
            __mmask32 swap = zerom & _mm512_cmpneq_epu16_mask(cand, E->zero);
            if (!swap) continue;
            for (int j = c; j < 16; ++j) {
                __m512i x = ZLOAD(Bm[c][j]), y = ZLOAD(Bm[r][j]);
                ZSTORE(Bm[c][j], _mm512_mask_mov_epi16(x, swap, y));
                ZSTORE(Bm[r][j], _mm512_mask_mov_epi16(y, swap, x));
            }
            det = _mm512_mask_sub_epi16(det, swap, E->pv, det);
            pivot = ZLOAD(Bm[c][c]);
            zerom = _mm512_cmpeq_epu16_mask(pivot, E->zero);
        }
        fail |= zerom;
        pivot = _mm512_mask_mov_epi16(pivot, zerom, E->one);
        det = b_mulmod(E, det, pivot);
        __m512i iv = b_invv(E, pivot);
        for (int j = c; j < 16; ++j)
            ZSTORE(Bm[c][j], b_mulmod(E, ZLOAD(Bm[c][j]), iv));
        for (int r = 0; r < 8; ++r) {
            if (r == c) continue;
            __m512i fm = ZLOAD(Bm[r][c]);
            if (!_mm512_cmpneq_epu16_mask(fm, E->zero)) continue;
            for (int j = c; j < 16; ++j) {
                __m512i t = b_mulmod(E, fm, ZLOAD(Bm[c][j]));
                ZSTORE(Bm[r][j], b_submod(E, ZLOAD(Bm[r][j]), t));
            }
        }
    }
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            memcpy(AI[i][j], Bm[i][8 + j], SPQHW_B * sizeof(uint16_t));
    *det_out = det;
    return fail;
}

/* ---------------- tau build (SoA) ---------------- */

typedef struct {
    __m512i detA;
    uint16_t R0[7][22][SPQHW_B] __attribute__((aligned(64)));
    uint16_t R1[7][22][SPQHW_B] __attribute__((aligned(64)));
} b_tau_t;

/* tau build, sparse-direct (2026-07-07).  The old path formed the full
 * MJ = [Mc|Mi|Mk] 8x66 intermediate (34 KB memset + assembly add-chains) and
 * multiplied adjA(7x8) x MJ densely (7x66 8-term dots) even though MJ's
 * sparsity pattern is STATIC: row pair (2a, 2a+1) only ever receives the 10
 * t0>0 monomials at column gcM[a][ti].  Substituting MJ's definition into the
 * product turns the matmul into per-(a,ti) rank-1 accumulations,
 *   T0[i][gc] += c1*F[ti]*adj[i][2a] + c35*F[ti]*adj[i][2a+1]
 *   T1[i][gc] += (p-1)*F[ti]*adj[i][2a] + c4*F[ti]*adj[i][2a+1]
 * where c35 = -((a+1)*t0 + t2) FUSES the old Mc(2a+1) = -(a*t0+t2) and
 * Mk(2a+1) = +t0 contributions, because T0 = Bc - Bk lands them on the same
 * output cell (the separate Bk block and its subtraction pass disappear).
 * Accumulation is lazy u16 (each term < p^2; spqhw_batch_init asserts the
 * per-cell term count keeps sums < 2^16 for p <= SPQF_MAXP), with one Barrett
 * pass at the end -- the sweep requires R0/R1 fully reduced.
 * Old dense path preserved under -DSPQ_TAU_DENSE for A/B validation. */
#ifdef SPQ_TAU_DENSE
static __mmask32 b_build_tau(b_env *E, b_tau_t *T, uint16_t F[15][SPQHW_B]) {
    uint16_t A[8][8][SPQHW_B] __attribute__((aligned(64)));
    uint16_t MJ[8][66][SPQHW_B] __attribute__((aligned(64)));
    memset(A, 0, sizeof A);
    memset(MJ, 0, sizeof MJ);
    uint32_t p = E->p;

    for (int a = 0; a < 4; ++a) {
        for (int ti = 0; ti < 15; ++ti) {
            int t0 = spqhw_mono_d4[ti][0], t2 = spqhw_mono_d4[ti][2];
            __m512i ft = ZLOAD(F[ti]);
            if (t0 == 0) {
                int gc = spqhw_UT.gcA[a][ti];
                ZSTORE(A[2*a][gc], b_addmod(E, ZLOAD(A[2*a][gc]), ft));
                if (t2) {
                    __m512i v = b_mulmod(E, _mm512_set1_epi16((short)(t2 % p)), ft);
                    ZSTORE(A[2*a+1][gc], b_addmod(E, ZLOAD(A[2*a+1][gc]), v));
                }
            } else {
                int gc = spqhw_UT.gcM[a][ti];
                /* Mc[2a] += (-t0-1) ft ; Mi[2a] += -ft */
                uint32_t c1 = (uint32_t)((-(int)(t0 + 1)) % (int)p + (int)p) % p;
                __m512i v = b_mulmod(E, _mm512_set1_epi16((short)c1), ft);
                ZSTORE(MJ[2*a][gc], b_addmod(E, ZLOAD(MJ[2*a][gc]), v));
                ZSTORE(MJ[2*a][22+gc], b_submod(E, ZLOAD(MJ[2*a][22+gc]), ft));
                /* Mc[2a+1] += (-a t0 - t2) ft ; Mi[2a+1] += -t2 ft ; Mk[2a+1] += t0 ft */
                uint32_t c2 = (uint32_t)((-(int)(a * t0 + t2)) % (int)p + (int)p) % p;
                v = b_mulmod(E, _mm512_set1_epi16((short)c2), ft);
                ZSTORE(MJ[2*a+1][gc], b_addmod(E, ZLOAD(MJ[2*a+1][gc]), v));
                if (t2) {
                    uint32_t c3 = (uint32_t)((-(int)t2) % (int)p + (int)p) % p;
                    v = b_mulmod(E, _mm512_set1_epi16((short)c3), ft);
                    ZSTORE(MJ[2*a+1][22+gc], b_addmod(E, ZLOAD(MJ[2*a+1][22+gc]), v));
                }
                v = b_mulmod(E, _mm512_set1_epi16((short)(t0 % p)), ft);
                ZSTORE(MJ[2*a+1][44+gc], b_addmod(E, ZLOAD(MJ[2*a+1][44+gc]), v));
            }
        }
    }

    uint16_t AI[8][8][SPQHW_B] __attribute__((aligned(64)));
    __m512i det;
    __mmask32 fail = b_inv8(E, AI, &det, A);
    T->detA = det;

    /* adjA = det * Ainv; BJ = adjA * MJ (8-term u16 dots: 8 p^2 < 2^16 for
     * p <= 90 -- the batch caps at 77) */
    uint16_t adj[8][8][SPQHW_B] __attribute__((aligned(64)));
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            ZSTORE(adj[i][j], b_mulmod(E, det, ZLOAD(AI[i][j])));
    /* only rows 0..6 of BJ are used (B_row r -> dense dst 21+r) */
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 66; ++j) {
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < 8; ++k)
                acc = _mm512_add_epi16(acc,
                        _mm512_mullo_epi16(ZLOAD(adj[i][k]), ZLOAD(MJ[k][j])));
            __m512i r = b_red16(E, acc);
            if (j < 22) {
                /* placed below once the Bk column arrives; stash in R0 */
                ZSTORE(T->R0[i][j], r);
            } else if (j < 44) {
                ZSTORE(T->R1[i][j - 22], r);
            } else {
                /* T0 = Bc - Bk */
                int jj = j - 44;
                ZSTORE(T->R0[i][jj], b_submod(E, ZLOAD(T->R0[i][jj]), r));
            }
        }
    }
    return fail;
}
#else
/* Structured adjugate input (2026-07-07): A is never assembled.  With
 * gcA[a][ti] = a+t2, row 2a of A is the coefficient row of z^a*h and row 2a+1
 * is z^a*g, h = sum e_t z^t the x=0 edge quartic (e_t = F[10+t]) and
 * g = z*h' -- the interleaved transposed-Sylvester matrix of (h, g).  So:
 * de-interleave to (H0..H3, G0..G3) (an EVEN row permutation: det unchanged),
 * pre-scale the H rows by 1/e0 (all four H pivots equal e0, and e0 = 0 forces
 * det A = 0, so the single forced-pivot case coincides exactly with genuine
 * singularity -- a prototype verified fail-mask equality with the
 * generic GJ on 4000 samples/prime incl. forced e0=0/e4=0), staircase-
 * eliminate the G rows (only 6 static (a,b) pairs are ever nonzero: a > b),
 * run a masked 4x4 GJ on the reduced G block (cols 4..7), and back-substitute
 * into the H rows whose left multipliers are the CONSTANT scaled edge
 * coefficients eh[k].  det = e0^4 * det4.  Exact-match to b_inv8 (unique
 * inverse/determinant) validated per-lane in checkbatch. */
static __mmask32 b_adj8_edge(b_env *E, uint16_t AI[8][8][SPQHW_B],
                             __m512i *det_out, uint16_t F[15][SPQHW_B]) {
    uint32_t p = E->p;
    __m512i e0 = ZLOAD(F[10]);
    __mmask32 fail = _mm512_cmpeq_epu16_mask(e0, E->zero);
    __m512i e0f = _mm512_mask_mov_epi16(e0, fail, E->one);
    __m512i i0 = b_invv(E, e0f);
    __m512i eh[5];                                   /* H rows scaled by 1/e0 */
    eh[0] = E->one;
    for (int t = 1; t < 5; ++t) eh[t] = b_mulmod(E, i0, ZLOAD(F[10 + t]));

    /* G rows: [left 8 | right 8] in original column indexing */
    uint16_t G[4][16][SPQHW_B] __attribute__((aligned(64)));
    memset(G, 0, sizeof G);
    for (int b = 0; b < 4; ++b) {
        for (int t = 1; t < 5; ++t) {
            __m512i v = b_mulmod(E, _mm512_set1_epi16((short)(t % p)), ZLOAD(F[10 + t]));
            ZSTORE(G[b][b + t], v);
        }
        ZSTORE(G[b][8 + 2*b + 1], E->one);
    }
    /* stage 1: staircase-eliminate col a from G_b using z^a*h/e0 (pairs a>b only) */
    static const int8_t S1[6][2] = {{1,0},{2,0},{2,1},{3,0},{3,1},{3,2}};
    for (int s = 0; s < 6; ++s) {
        int a = S1[s][0], b = S1[s][1];
        __m512i f = ZLOAD(G[b][a]);
        ZSTORE(G[b][a], E->zero);                    /* f - f*eh[0] */
        for (int k = 1; k < 5; ++k)
            ZSTORE(G[b][a + k], b_submod(E, ZLOAD(G[b][a + k]), b_mulmod(E, f, eh[k])));
        ZSTORE(G[b][8 + 2*a], b_submod(E, ZLOAD(G[b][8 + 2*a]), b_mulmod(E, f, i0)));
    }
    /* stage 2: masked 4x4 GJ on the G block, pivot cols 4..7, right block 8..15 */
    __m512i det4 = E->one;
    for (int ci = 0; ci < 4; ++ci) {
        int c = 4 + ci;
        __m512i pivot = ZLOAD(G[ci][c]);
        __mmask32 zerom = _mm512_cmpeq_epu16_mask(pivot, E->zero);
        for (int r = ci + 1; r < 4 && zerom; ++r) {
            __m512i cand = ZLOAD(G[r][c]);
            __mmask32 swap = zerom & _mm512_cmpneq_epu16_mask(cand, E->zero);
            if (!swap) continue;
            for (int j = c; j < 16; ++j) {
                __m512i x = ZLOAD(G[ci][j]), y = ZLOAD(G[r][j]);
                ZSTORE(G[ci][j], _mm512_mask_mov_epi16(x, swap, y));
                ZSTORE(G[r][j], _mm512_mask_mov_epi16(y, swap, x));
            }
            det4 = _mm512_mask_sub_epi16(det4, swap, E->pv, det4);
            pivot = ZLOAD(G[ci][c]);
            zerom = _mm512_cmpeq_epu16_mask(pivot, E->zero);
        }
        fail |= zerom;
        pivot = _mm512_mask_mov_epi16(pivot, zerom, E->one);
        det4 = b_mulmod(E, det4, pivot);
        __m512i iv = b_invv(E, pivot);
        for (int j = c; j < 16; ++j)
            ZSTORE(G[ci][j], b_mulmod(E, ZLOAD(G[ci][j]), iv));
        for (int r = 0; r < 4; ++r) {
            if (r == ci) continue;
            __m512i fm = ZLOAD(G[r][c]);
            if (!_mm512_cmpneq_epu16_mask(fm, E->zero)) continue;
            for (int j = c; j < 16; ++j) {
                __m512i t = b_mulmod(E, fm, ZLOAD(G[ci][j]));
                ZSTORE(G[r][j], b_submod(E, ZLOAD(G[r][j]), t));
            }
        }
    }
    /* stage 3: back-substitute into the H rows (reverse order); the left
     * multipliers are the constant eh[k], the eliminating rows are unit rows
     * so only the right blocks mix.  HR[a] starts as the i0-scaled identity
     * column of original row 2a. */
    uint16_t HR[4][8][SPQHW_B] __attribute__((aligned(64)));
    memset(HR, 0, sizeof HR);
    for (int a = 3; a >= 0; --a) {
        ZSTORE(HR[a][2*a], i0);
        for (int a2 = a + 1; a2 < 4; ++a2) {
            __m512i f = eh[a2 - a];
            for (int j = 0; j < 8; ++j)
                ZSTORE(HR[a][j], b_submod(E, ZLOAD(HR[a][j]), b_mulmod(E, f, ZLOAD(HR[a2][j]))));
        }
        for (int ci = 0; ci <= a; ++ci) {
            __m512i f = eh[4 + ci - a];
            for (int j = 0; j < 8; ++j)
                ZSTORE(HR[a][j], b_submod(E, ZLOAD(HR[a][j]), b_mulmod(E, f, ZLOAD(G[ci][8 + j]))));
        }
    }
    /* det = e0^4 * det4 (even de-interleave permutation) */
    __m512i e2 = b_mulmod(E, e0f, e0f);
    *det_out = b_mulmod(E, b_mulmod(E, e2, e2), det4);
    /* AI rows: unknown a (unit at left col a) = HR[a]; unknown 4+ci = G right */
    for (int a = 0; a < 4; ++a)
        for (int j = 0; j < 8; ++j)
            memcpy(AI[a][j], HR[a][j], SPQHW_B * sizeof(uint16_t));
    for (int ci = 0; ci < 4; ++ci)
        for (int j = 0; j < 8; ++j)
            memcpy(AI[4 + ci][j], G[ci][8 + j], SPQHW_B * sizeof(uint16_t));
    return fail;
}

static __mmask32 b_build_tau(b_env *E, b_tau_t *T, uint16_t F[15][SPQHW_B]) {
    uint32_t p = E->p;
    uint16_t AI[8][8][SPQHW_B] __attribute__((aligned(64)));
    __m512i det;
    __mmask32 fail = b_adj8_edge(E, AI, &det, F);
    T->detA = det;

    uint16_t adj[8][8][SPQHW_B] __attribute__((aligned(64)));
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            ZSTORE(adj[i][j], b_mulmod(E, det, ZLOAD(AI[i][j])));

    /* sparse-direct accumulation of T0 (R0) and T1 (R1), lazy u16 */
    memset(T->R0, 0, sizeof T->R0);
    memset(T->R1, 0, sizeof T->R1);
    for (int a = 0; a < 4; ++a) {
        for (int ti = 0; ti < 10; ++ti) {          /* t0 > 0 monomials */
            int t0 = spqhw_mono_d4[ti][0], t2 = spqhw_mono_d4[ti][2];
            int gc = spqhw_UT.gcM[a][ti];
            __m512i ft = ZLOAD(F[ti]);
            /* T0 row-2a coeff: -(t0+1); row-2a+1 coeff: -((a+1)t0+t2)
             * (Mc(2a+1) and -Mk(2a+1) fused); T1 row-2a coeff: -1;
             * row-2a+1 coeff: -t2. */
            uint32_t v35 = ((uint32_t)(a + 1) * (uint32_t)t0 + (uint32_t)t2) % p;
            __m512i u1  = b_mulmod(E, _mm512_set1_epi16((short)(p - (uint32_t)(t0 + 1))), ft);
            __m512i u2  = b_negmod(E, ft);
            __m512i u35 = v35 ? b_mulmod(E, _mm512_set1_epi16((short)(p - v35)), ft)
                              : _mm512_setzero_si512();
            __m512i u4  = t2  ? b_mulmod(E, _mm512_set1_epi16((short)(p - (uint32_t)t2)), ft)
                              : _mm512_setzero_si512();
            for (int i = 0; i < 7; ++i) {
                __m512i r0 = ZLOAD(T->R0[i][gc]);
                r0 = _mm512_add_epi16(r0, _mm512_mullo_epi16(u1, ZLOAD(adj[i][2*a])));
                r0 = _mm512_add_epi16(r0, _mm512_mullo_epi16(u35, ZLOAD(adj[i][2*a+1])));
                ZSTORE(T->R0[i][gc], r0);
                __m512i r1 = ZLOAD(T->R1[i][gc]);
                r1 = _mm512_add_epi16(r1, _mm512_mullo_epi16(u2, ZLOAD(adj[i][2*a])));
                if (t2)
                    r1 = _mm512_add_epi16(r1, _mm512_mullo_epi16(u4, ZLOAD(adj[i][2*a+1])));
                ZSTORE(T->R1[i][gc], r1);
            }
        }
    }
    /* one Barrett pass: the sweep requires R0/R1 fully reduced (< p) */
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 22; ++j) {
            ZSTORE(T->R0[i][j], b_red16(E, ZLOAD(T->R0[i][j])));
            ZSTORE(T->R1[i][j], b_red16(E, ZLOAD(T->R1[i][j])));
        }
    return fail;
}
#endif

/* ---------------- Q-power block (SoA, h^2-Hensel) ---------------- */

/* r = a*b mod H (monic deg 4), SoA; a,b,r are [4][B] u16 */
static void b_mulmod4(b_env *E, uint16_t r[4][SPQHW_B],
                      uint16_t a[4][SPQHW_B], uint16_t b[4][SPQHW_B],
                      uint16_t H[4][SPQHW_B]) {
    __m512i t[7];
    for (int k = 0; k < 7; ++k) {
        __m512i acc = _mm512_setzero_si512();
        for (int i = (k > 3 ? k - 3 : 0); i <= (k < 4 ? k : 3); ++i)
            acc = _mm512_add_epi16(acc,
                    _mm512_mullo_epi16(ZLOAD(a[i]), ZLOAD(b[k - i])));
        t[k] = b_red16(E, acc);      /* <= 4 p^2 < 2^16 */
    }
    for (int k = 6; k >= 4; --k) {
        for (int i = 0; i < 4; ++i)
            t[k - 4 + i] = b_submod(E, t[k - 4 + i],
                                    b_mulmod(E, t[k], ZLOAD(H[i])));
    }
    for (int i = 0; i < 4; ++i) ZSTORE(r[i], t[i]);
}

/* r = z*r mod H (monic deg 4), SoA in place */
static void b_zshift4(b_env *E, uint16_t r[4][SPQHW_B], uint16_t H[4][SPQHW_B]) {
    __m512i c = ZLOAD(r[3]);
    ZSTORE(r[3], b_submod(E, ZLOAD(r[2]), b_mulmod(E, c, ZLOAD(H[3]))));
    ZSTORE(r[2], b_submod(E, ZLOAD(r[1]), b_mulmod(E, c, ZLOAD(H[2]))));
    ZSTORE(r[1], b_submod(E, ZLOAD(r[0]), b_mulmod(E, c, ZLOAD(H[1]))));
    ZSTORE(r[0], b_negmod(E, b_mulmod(E, c, ZLOAD(H[0]))));
}

/* r = z*r mod G (monic deg 8), SoA in place */
static void b_zshift8(b_env *E, uint16_t r[8][SPQHW_B], uint16_t G[8][SPQHW_B]) {
    __m512i c = ZLOAD(r[7]);
    for (int i = 7; i >= 1; --i)
        ZSTORE(r[i], b_submod(E, ZLOAD(r[i - 1]), b_mulmod(E, c, ZLOAD(G[i]))));
    ZSTORE(r[0], b_negmod(E, b_mulmod(E, c, ZLOAD(G[0]))));
}

/* masked-pivot 4x5 solve of (mult-by-Hp mod H) s = rhs; returns singular mask */
static __mmask32 b_solve4(b_env *E, uint16_t s[4][SPQHW_B],
                          uint16_t Hp[4][SPQHW_B], uint16_t rhs[4][SPQHW_B],
                          uint16_t H[4][SPQHW_B]) {
    uint16_t col[4][SPQHW_B] __attribute__((aligned(64)));
    uint16_t Bm[4][5][SPQHW_B] __attribute__((aligned(64)));
    memcpy(col, Hp, sizeof col);
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < 4; ++i)
            memcpy(Bm[i][k], col[i], SPQHW_B * sizeof(uint16_t));
        if (k < 3) b_zshift4(E, col, H);
    }
    for (int i = 0; i < 4; ++i)
        memcpy(Bm[i][4], rhs[i], SPQHW_B * sizeof(uint16_t));
    __mmask32 fail = 0;
    for (int c = 0; c < 4; ++c) {
        __m512i pivot = ZLOAD(Bm[c][c]);
        __mmask32 zerom = _mm512_cmpeq_epu16_mask(pivot, E->zero);
        for (int r = c + 1; r < 4 && zerom; ++r) {
            __m512i cand = ZLOAD(Bm[r][c]);
            __mmask32 swap = zerom & _mm512_cmpneq_epu16_mask(cand, E->zero);
            if (!swap) continue;
            for (int j = c; j < 5; ++j) {
                __m512i x = ZLOAD(Bm[c][j]), y = ZLOAD(Bm[r][j]);
                ZSTORE(Bm[c][j], _mm512_mask_mov_epi16(x, swap, y));
                ZSTORE(Bm[r][j], _mm512_mask_mov_epi16(y, swap, x));
            }
            pivot = ZLOAD(Bm[c][c]);
            zerom = _mm512_cmpeq_epu16_mask(pivot, E->zero);
        }
        fail |= zerom;
        pivot = _mm512_mask_mov_epi16(pivot, zerom, E->one);
        __m512i iv = b_invv(E, pivot);
        for (int j = c; j < 5; ++j)
            ZSTORE(Bm[c][j], b_mulmod(E, ZLOAD(Bm[c][j]), iv));
        for (int r = 0; r < 4; ++r) {
            if (r == c) continue;
            __m512i fm = ZLOAD(Bm[r][c]);
            if (!_mm512_cmpneq_epu16_mask(fm, E->zero)) continue;
            for (int j = c; j < 5; ++j) {
                __m512i t = b_mulmod(E, fm, ZLOAD(Bm[c][j]));
                ZSTORE(Bm[r][j], b_submod(E, ZLOAD(Bm[r][j]), t));
            }
        }
    }
    for (int i = 0; i < 4; ++i)
        memcpy(s[i], Bm[i][4], SPQHW_B * sizeof(uint16_t));
    return fail;
}

/* col[j][lane] = Q^n[j][0] from W = z^(n+7) mod gvee_monic (SoA) */
static void b_qcol_from_w(b_env *E, uint16_t colq[8][SPQHW_B],
                          uint16_t W[8][SPQHW_B], uint16_t g[9][SPQHW_B]) {
    uint16_t V[8][SPQHW_B] __attribute__((aligned(64)));
    for (int i = 0; i < 8; ++i)
        memcpy(V[i], W[7 - i], SPQHW_B * sizeof(uint16_t));
    __m512i g8i = b_invv(E, ZLOAD(g[8]));
    for (int j = 0; j < 8; ++j) {
        memcpy(colq[j], V[0], SPQHW_B * sizeof(uint16_t));
        if (j == 7) break;
        __m512i c8 = b_mulmod(E, ZLOAD(V[7]), g8i);
        __m512i prev = ZLOAD(V[0]);
        ZSTORE(V[0], b_negmod(E, b_mulmod(E, c8, ZLOAD(g[0]))));
        for (int i = 1; i < 8; ++i) {
            __m512i cur = ZLOAD(V[i]);
            ZSTORE(V[i], b_submod(E, prev, b_mulmod(E, c8, ZLOAD(g[i]))));
            prev = cur;
        }
    }
}

/* the full Q-power block for one edge h[5] (SoA rows of F); fills col_pm1
 * and (if non-NULL) col_2pm1.  Returns fail mask (defensive; cannot fire
 * after nondegeneracy). */
static __mmask32 b_qpow_cols(b_env *E, uint16_t col_pm1[8][SPQHW_B],
                             uint16_t col_2pm1[8][SPQHW_B],
                             uint16_t *hrows[5]) {
    /* g = h^2 (5-term u16 accumulations) */
    uint16_t g[9][SPQHW_B] __attribute__((aligned(64)));
    for (int k = 0; k <= 8; ++k) {
        __m512i acc = _mm512_setzero_si512();
        for (int i = (k > 4 ? k - 4 : 0); i <= (k < 5 ? k : 4); ++i)
            acc = _mm512_add_epi16(acc,
                    _mm512_mullo_epi16(ZLOAD(hrows[i]), ZLOAD(hrows[k - i])));
        ZSTORE(g[k], b_red16(E, acc));
    }
    __mmask32 fail = _mm512_cmpeq_epu16_mask(ZLOAD(g[0]), E->zero)
                   | _mm512_cmpeq_epu16_mask(ZLOAD(g[8]), E->zero);
    /* G = gvee/g0 (monic H^2); H = rev(h)/h0 */
    uint16_t G[8][SPQHW_B] __attribute__((aligned(64)));
    uint16_t H[4][SPQHW_B] __attribute__((aligned(64)));
    {
        __m512i g0 = ZLOAD(g[0]);
        g0 = _mm512_mask_mov_epi16(g0, fail, E->one);   /* keep lookups sane */
        __m512i g0i = b_invv(E, g0);
        for (int i = 0; i < 8; ++i)
            ZSTORE(G[i], b_mulmod(E, ZLOAD(g[8 - i]), g0i));
        __m512i h0 = ZLOAD(hrows[0]);
        h0 = _mm512_mask_mov_epi16(h0, fail, E->one);
        __m512i h0i = b_invv(E, h0);
        for (int i = 0; i < 4; ++i)
            ZSTORE(H[i], b_mulmod(E, ZLOAD(hrows[4 - i]), h0i));
    }
    /* r = z^p mod H (shared MSB-first schedule) */
    uint16_t r4[4][SPQHW_B] __attribute__((aligned(64)));
    memset(r4, 0, sizeof r4);
    for (int l = 0; l < SPQHW_B; ++l) r4[1][l] = 1;     /* z */
    uint32_t pexp = E->p;
    int msb = 31 - __builtin_clz(pexp);
    for (int bpos = msb - 1; bpos >= 0; --bpos) {
        b_mulmod4(E, r4, r4, r4, H);
        if ((pexp >> bpos) & 1) b_zshift4(E, r4, H);
    }
    /* Hensel lift: solve (mult-by-H') s = -r' mod H; X = r + H s */
    uint16_t Hp[4][SPQHW_B] __attribute__((aligned(64)));
    uint16_t rhs[4][SPQHW_B] __attribute__((aligned(64)));
    uint16_t sv[4][SPQHW_B] __attribute__((aligned(64)));
    {
        uint32_t p = E->p;
        __m512i two = _mm512_set1_epi16((short)(2 % p));
        __m512i three = _mm512_set1_epi16((short)(3 % p));
        __m512i four = _mm512_set1_epi16((short)(4 % p));
        ZSTORE(Hp[0], ZLOAD(H[1]));
        ZSTORE(Hp[1], b_mulmod(E, two, ZLOAD(H[2])));
        ZSTORE(Hp[2], b_mulmod(E, three, ZLOAD(H[3])));
        for (int l = 0; l < SPQHW_B; ++l) Hp[3][l] = (uint16_t)(4 % p);
        (void)four;
        ZSTORE(rhs[0], b_negmod(E, ZLOAD(r4[1])));
        ZSTORE(rhs[1], b_negmod(E, b_mulmod(E, two, ZLOAD(r4[2]))));
        ZSTORE(rhs[2], b_negmod(E, b_mulmod(E, three, ZLOAD(r4[3]))));
        memset(rhs[3], 0, SPQHW_B * sizeof(uint16_t));
    }
    fail |= b_solve4(E, sv, Hp, rhs, H);
    uint16_t X[8][SPQHW_B] __attribute__((aligned(64)));
    for (int i = 0; i < 8; ++i) {
        __m512i acc = (i < 4) ? ZLOAD(r4[i]) : E->zero;
        if (i >= 4) acc = b_addmod(E, acc, ZLOAD(sv[i - 4]));
        for (int j = 0; j <= 3; ++j) {
            int k = i - j;
            if (k < 0 || k > 3) continue;
            acc = b_addmod(E, acc, b_mulmod(E, ZLOAD(H[j]), ZLOAD(sv[k])));
        }
        ZSTORE(X[i], acc);
    }
    if (col_2pm1) {
        uint16_t W[8][SPQHW_B] __attribute__((aligned(64)));
        for (int k = 0; k < 3; ++k) b_zshift8(E, X, G);      /* z^(p+3) */
        memcpy(W, X, sizeof W);
        for (int k = 0; k < 3; ++k) b_zshift8(E, W, G);      /* z^(p+6) */
        b_qcol_from_w(E, col_pm1, W, g);
        /* W = X^2 = z^(2p+6): schoolbook deg-8 with 8-term chunks */
        {
            __m512i t[15];
            for (int k = 0; k < 15; ++k) {
                __m512i acc = _mm512_setzero_si512();
                for (int i = (k > 7 ? k - 7 : 0); i <= (k < 8 ? k : 7); ++i)
                    acc = _mm512_add_epi16(acc,
                            _mm512_mullo_epi16(ZLOAD(X[i]), ZLOAD(X[k - i])));
                t[k] = b_red16(E, acc);      /* <= 8 p^2 < 2^16 for p <= 90 */
            }
            for (int k = 14; k >= 8; --k)
                for (int i = 0; i < 8; ++i)
                    t[k - 8 + i] = b_submod(E, t[k - 8 + i],
                                            b_mulmod(E, t[k], ZLOAD(G[i])));
            for (int i = 0; i < 8; ++i) ZSTORE(W[i], t[i]);
        }
        b_qcol_from_w(E, col_2pm1, W, g);
    } else {
        for (int k = 0; k < 6; ++k) b_zshift8(E, X, G);      /* z^(p+6) */
        b_qcol_from_w(E, col_pm1, X, g);
    }
    return fail;
}

/* ---------------- sweeps (SoA) ---------------- */

/* double sweep: v1 and v3 through the same tau chain; R maintained
 * additively, fused into the second use pass */
static void b_sweep2(b_env *E, uint16_t v1[28][SPQHW_B],
                     uint16_t v3[28][SPQHW_B], b_tau_t *T) {
    uint16_t R[7][22][SPQHW_B] __attribute__((aligned(64)));
    uint16_t w1[28][SPQHW_B] __attribute__((aligned(64)));
    uint16_t w3[28][SPQHW_B] __attribute__((aligned(64)));
    memcpy(R, T->R0, sizeof R);
    __m512i s = T->detA;
    uint16_t (*a1)[SPQHW_B] = v1, (*b1)[SPQHW_B] = w1;
    uint16_t (*a3)[SPQHW_B] = v3, (*b3)[SPQHW_B] = w3;
    uint32_t p = E->p;
    const uint8_t *dc = spqhw_UT.dense_col;
    const uint8_t *ss = spqhw_UT.sing_src;
    for (uint32_t t = 0; t < p - 1; ++t) {
        /* pass 1: v1 dense rows (use-only) */
        __m512i acc[7][2];
        for (int r = 0; r < 7; ++r) acc[r][0] = acc[r][1] = E->zero;
        for (int j = 0; j < 22; ++j) {
            __m512i vj = ZLOAD(a1[dc[j]]);
            int ch = j >= 11;
            for (int r = 0; r < 7; ++r)
                acc[r][ch] = _mm512_add_epi16(acc[r][ch],
                                _mm512_mullo_epi16(ZLOAD(R[r][j]), vj));
        }
        for (int r = 0; r < 7; ++r)
            ZSTORE(b1[21 + r], b_addmod(E, b_red16(E, acc[r][0]),
                                           b_red16(E, acc[r][1])));
        /* pass 2: v3 dense rows + R update (fused) */
        for (int r = 0; r < 7; ++r) acc[r][0] = acc[r][1] = E->zero;
        for (int j = 0; j < 22; ++j) {
            __m512i vj = ZLOAD(a3[dc[j]]);
            int ch = j >= 11;
            for (int r = 0; r < 7; ++r) {
                __m512i Rrj = ZLOAD(R[r][j]);
                acc[r][ch] = _mm512_add_epi16(acc[r][ch],
                                _mm512_mullo_epi16(Rrj, vj));
                __m512i x = _mm512_add_epi16(Rrj, ZLOAD(T->R1[r][j]));
                ZSTORE(R[r][j], _mm512_min_epu16(x, _mm512_sub_epi16(x, E->pv)));
            }
        }
        for (int r = 0; r < 7; ++r)
            ZSTORE(b3[21 + r], b_addmod(E, b_red16(E, acc[r][0]),
                                           b_red16(E, acc[r][1])));
        /* singleton rows */
        for (int q = 0; q < 21; ++q) {
            ZSTORE(b1[q], b_mulmod(E, s, ZLOAD(a1[ss[q]])));
            ZSTORE(b3[q], b_mulmod(E, s, ZLOAD(a3[ss[q]])));
        }
        s = b_addmod(E, s, T->detA);
        uint16_t (*tmp)[SPQHW_B];
        tmp = a1; a1 = b1; b1 = tmp;
        tmp = a3; a3 = b3; b3 = tmp;
    }
    if (a1 != v1) {   /* odd number of swaps: results sit in w */
        memcpy(v1, w1, sizeof w1);
        memcpy(v3, w3, sizeof w3);
    }
}

static void b_sweep1(b_env *E, uint16_t v[28][SPQHW_B], b_tau_t *T) {
    uint16_t R[7][22][SPQHW_B] __attribute__((aligned(64)));
    uint16_t w[28][SPQHW_B] __attribute__((aligned(64)));
    memcpy(R, T->R0, sizeof R);
    __m512i s = T->detA;
    uint16_t (*a)[SPQHW_B] = v, (*b)[SPQHW_B] = w;
    uint32_t p = E->p;
    const uint8_t *dc = spqhw_UT.dense_col;
    const uint8_t *ss = spqhw_UT.sing_src;
    for (uint32_t t = 0; t < p - 1; ++t) {
        __m512i acc[7][2];
        for (int r = 0; r < 7; ++r) acc[r][0] = acc[r][1] = E->zero;
        for (int j = 0; j < 22; ++j) {
            __m512i vj = ZLOAD(a[dc[j]]);
            int ch = j >= 11;
            for (int r = 0; r < 7; ++r) {
                __m512i Rrj = ZLOAD(R[r][j]);
                acc[r][ch] = _mm512_add_epi16(acc[r][ch],
                                _mm512_mullo_epi16(Rrj, vj));
                __m512i x = _mm512_add_epi16(Rrj, ZLOAD(T->R1[r][j]));
                ZSTORE(R[r][j], _mm512_min_epu16(x, _mm512_sub_epi16(x, E->pv)));
            }
        }
        for (int r = 0; r < 7; ++r)
            ZSTORE(b[21 + r], b_addmod(E, b_red16(E, acc[r][0]),
                                          b_red16(E, acc[r][1])));
        for (int q = 0; q < 21; ++q)
            ZSTORE(b[q], b_mulmod(E, s, ZLOAD(a[ss[q]])));
        s = b_addmod(E, s, T->detA);
        uint16_t (*tmp)[SPQHW_B] = a; a = b; b = tmp;
    }
    if (a != v) memcpy(v, w, sizeof w);
}

/* ---------------- extraction + L-poly (SoA) ---------------- */

/* X[r] = sum_t F_t v[pi_col[r][t]] with 11+4 chunking */
static void b_extract(b_env *E, __m512i X[3], uint16_t F[15][SPQHW_B],
                      uint16_t v[28][SPQHW_B]) {
    for (int r = 0; r < 3; ++r) {
        __m512i a0 = E->zero, a1 = E->zero;
        for (int ti = 0; ti < 15; ++ti) {
            __m512i t = _mm512_mullo_epi16(ZLOAD(F[ti]),
                                           ZLOAD(v[spqhw_UT.pi_col[r][ti]]));
            if (ti < 11) a0 = _mm512_add_epi16(a0, t);
            else         a1 = _mm512_add_epi16(a1, t);
        }
        X[r] = b_addmod(E, b_red16(E, a0), b_red16(E, a1));
    }
}

/* ---------------- flush ---------------- */

void spqhw_batch_flush(spqhw_batch *B) {
    int n = B->n;
    B->n = 0;
    if (!n) return;
    /* pad unused lanes with lane 0 so every vector op sees valid data */
    for (int k = 0; k < 15; ++k)
        for (int i = n; i < SPQHW_B; ++i) B->F[k][i] = B->F[k][0];

    b_env Ev, *E = &Ev;
    b_env_init(E, B);

    __mmask32 fb = B->force_fallback ? 0xFFFFFFFFu : 0;
    uint64_t pt;

    if (fb != 0xFFFFFFFFu) {
        /* 1. normalize */
        pt = BPROF_T();
        fb |= b_normalize(E, B->F, B->Tmat);
        BPROF_ADD(0, pt);

        /* 2. Q-power block (both edges) */
        pt = BPROF_T();
        uint16_t qa_pm1[8][SPQHW_B] __attribute__((aligned(64)));
        uint16_t qa_2pm1[8][SPQHW_B] __attribute__((aligned(64)));
        uint16_t qb_pm1[8][SPQHW_B] __attribute__((aligned(64)));
        {
            uint16_t *ha[5] = {B->F[10], B->F[11], B->F[12], B->F[13], B->F[14]};
            uint16_t *hb[5] = {B->F[0],  B->F[2],  B->F[5],  B->F[9],  B->F[14]};
            fb |= b_qpow_cols(E, qa_pm1, qa_2pm1, ha);
            fb |= b_qpow_cols(E, qb_pm1, NULL, hb);
        }
        BPROF_ADD(2, pt);

        /* 3. initial vectors */
        pt = BPROF_T();
        uint16_t a1[28][SPQHW_B] __attribute__((aligned(64)));
        uint16_t a3[28][SPQHW_B] __attribute__((aligned(64)));
        uint16_t ag[28][SPQHW_B] __attribute__((aligned(64)));
        memset(a1, 0, sizeof a1);
        memset(a3, 0, sizeof a3);
        memset(ag, 0, sizeof ag);
        {
            __m512i c040 = ZLOAD(B->F[10]), c400 = ZLOAD(B->F[0]);
            __m512i c031 = ZLOAD(B->F[11]);
            c040 = _mm512_mask_mov_epi16(c040, fb, E->one);
            c400 = _mm512_mask_mov_epi16(c400, fb, E->one);
            __m512i i040 = b_invv(E, c040);
            __m512i i040_2 = b_mulmod(E, i040, i040);
            __m512i i400 = b_invv(E, c400);
            for (int j = 0; j < 7; ++j) {
                __m512i t1 = b_mulmod(E, b_mulmod(E, ZLOAD(qa_pm1[j]), c031), i040_2);
                __m512i t2 = b_mulmod(E, ZLOAD(qa_2pm1[j]), i040);
                ZSTORE(a1[21 + j], b_addmod(E, t1, t2));
                ZSTORE(a3[21 + j], b_mulmod(E, ZLOAD(qa_pm1[j]), i040));
                ZSTORE(ag[21 + j], b_mulmod(E, ZLOAD(qb_pm1[j]), i400));
            }
        }
        BPROF_ADD(6, pt);

        /* 4. tau_f + f sweeps */
        pt = BPROF_T();
        b_tau_t Tf;
        fb |= b_build_tau(E, &Tf, B->F);
        BPROF_ADD(1, pt);
        pt = BPROF_T();
        b_sweep2(E, a1, a3, &Tf);
        BPROF_ADD(3, pt);

        /* 5. swapped curve, tau_g + g sweep */
        uint16_t Fg[15][SPQHW_B] __attribute__((aligned(64)));
        {
            static const int off_d4[5] = {10, 6, 3, 1, 0};
            for (int i = 0; i < 15; ++i) {
                int a = spqhw_mono_d4[i][0], b = spqhw_mono_d4[i][1];
                memcpy(Fg[i], B->F[off_d4[b] + (4 - a - b)],
                       SPQHW_B * sizeof(uint16_t));
            }
        }
        pt = BPROF_T();
        b_tau_t Tg;
        fb |= b_build_tau(E, &Tg, Fg);
        BPROF_ADD(1, pt);
        pt = BPROF_T();
        b_sweep1(E, ag, &Tg);
        BPROF_ADD(3, pt);

        /* 6. extraction + L-poly */
        pt = BPROF_T();
        __m512i X1[3], X3[3], Xg[3];
        b_extract(E, X1, B->F, a1);
        b_extract(E, X3, B->F, a3);
        b_extract(E, Xg, Fg, ag);
        /* Ap (lane-wise); rows of X* are {xy, y^2, yz} */
        __m512i A00 = b_negmod(E, X1[2]), A10 = b_negmod(E, X1[0]), A20 = b_negmod(E, X1[1]);
        __m512i A01 = b_negmod(E, Xg[2]), A11 = b_negmod(E, Xg[1]), A21 = b_negmod(E, Xg[0]);
        __m512i A02 = b_negmod(E, X3[2]), A12 = b_negmod(E, X3[0]), A22 = b_negmod(E, X3[1]);
        /* c1 = -tr; c2 = sum of principal 2x2 minors; c3 = -det */
        __m512i tr = b_addmod(E, b_addmod(E, A00, A11), A22);
        __m512i c1 = b_negmod(E, tr);
        __m512i m01 = b_submod(E, b_mulmod(E, A00, A11), b_mulmod(E, A01, A10));
        __m512i m02 = b_submod(E, b_mulmod(E, A00, A22), b_mulmod(E, A02, A20));
        __m512i m12 = b_submod(E, b_mulmod(E, A11, A22), b_mulmod(E, A12, A21));
        __m512i c2 = b_addmod(E, b_addmod(E, m01, m02), m12);
        __m512i mm = b_submod(E, b_mulmod(E, A10, A22), b_mulmod(E, A12, A20));
        __m512i mm2 = b_submod(E, b_mulmod(E, A10, A21), b_mulmod(E, A11, A20));
        __m512i det = b_submod(E, b_mulmod(E, A00, m12), b_mulmod(E, A01, mm));
        det = b_addmod(E, det, b_mulmod(E, A02, mm2));
        __m512i c3 = b_negmod(E, det);
        uint16_t c1a[SPQHW_B] __attribute__((aligned(64)));
        uint16_t c2a[SPQHW_B] __attribute__((aligned(64)));
        uint16_t c3a[SPQHW_B] __attribute__((aligned(64)));
        ZSTORE(c1a, c1); ZSTORE(c2a, c2); ZSTORE(c3a, c3);
        for (int i = 0; i < n; ++i) {
            B->c123[i][0] = c1a[i];
            B->c123[i][1] = c2a[i];
            B->c123[i][2] = c3a[i];
            B->ok[i] = 1;
        }
        BPROF_ADD(4, pt);
    }

    /* 7. scalar fallback for flagged lanes (noscalar callers get ok=0 instead) */
    pt = BPROF_T();
    for (int i = 0; i < n; ++i)
        if ((fb >> i) & 1) {
            if (B->noscalar) B->ok[i] = 0; else b_scalar_lane(B, i);
            ++B->nfb;
        }
    BPROF_ADD(5, pt);
}

#endif /* SPQB_AVX512 */

/* ====================================================================
 *  REMARK-5.26 COVER BATCH: spqhw_cover_batch_flush(B, axis)
 *
 *  Same buffering as spqhw_batch_flush; computes the corner-block
 *  invariants of the cover quotient along `axis` for every lane:
 *  ok[i]=1 lanes get c123[i][0] = tr, c123[i][1] = det (mod p) of the
 *  corner 2x2 (for the bielliptic family with axis = its cover variable:
 *  (-a1 mod p, a2 mod p) of the Prym).  Lanes failing the identity
 *  preconditions are renormalized per-lane (scalar GL2, reinjected) and
 *  stay in-batch; only no-cover-form / singular-style lanes take the
 *  scalar hw_spq_cover_u fallback (ok=0 under noscalar).
 * ==================================================================== */

/* x-cover arrangement maps: FA[i] = F[covax_map[axis][i]] (involutions) */
static const uint8_t covax_map[3][15] = {
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14},   /* x: identity   */
    {10, 6,11, 3, 7,12, 1, 4, 8,13, 0, 2, 5, 9,14},   /* y: swap x<->y */
    {14,13, 9,12, 8, 5,11, 7, 4, 2,10, 6, 3, 1, 0}    /* z: swap x<->z */
};

static void cov_scalar_lane(spqhw_batch *B, int i, int axis) {
    uint32_t out[2];
    if (hw_spq_cover_u(out, B->fraw[i], (long)B->p, axis)) {
        B->c123[i][0] = (uint16_t)out[0];
        B->c123[i][1] = (uint16_t)out[1];
        B->c123[i][2] = 0;
        B->ok[i] = 1;
    } else B->ok[i] = 0;
}

#if !SPQB_AVX512

void spqhw_cover_batch_flush(spqhw_batch *B, int axis) {
    for (int i = 0; i < B->n; ++i) cov_scalar_lane(B, i, axis);
    B->n = 0;
}

#else

/* the parity-restricted double-step sweep, SoA over both f-vectors;
 * routing lists in spqhw_UT (see u_sweep2c in spqhw_u.c for the scalar
 * reference: odd substep = 12 odd-a singletons, even substep = 7 dense
 * rows over the 10 odd-a source columns + 9 even-a singletons, R
 * advancing by 2*R1 once per double step). */
static void b_sweep2c(b_env *E, uint16_t v1[28][SPQHW_B],
                      uint16_t v3[28][SPQHW_B], b_tau_t *T) {
    uint16_t R[7][22][SPQHW_B] __attribute__((aligned(64)));
    uint16_t R2[7][22][SPQHW_B] __attribute__((aligned(64)));
    for (int r = 0; r < 7; ++r)
        for (int j = 0; j < 22; ++j) {
            __m512i r1 = ZLOAD(T->R1[r][j]);
            ZSTORE(R[r][j], b_addmod(E, ZLOAD(T->R0[r][j]), r1));
            ZSTORE(R2[r][j], b_addmod(E, r1, r1));
        }
    __m512i s = T->detA;
    uint16_t w1[28][SPQHW_B] __attribute__((aligned(64)));
    uint16_t w3[28][SPQHW_B] __attribute__((aligned(64)));
    memset(w1, 0, sizeof w1);
    memset(w3, 0, sizeof w3);
    uint16_t (*a1)[SPQHW_B] = v1, (*b1)[SPQHW_B] = w1;
    uint16_t (*a3)[SPQHW_B] = v3, (*b3)[SPQHW_B] = w3;
    uint32_t p = E->p;
    const uint8_t *ss = spqhw_UT.sing_src;
    const uint8_t *dc = spqhw_UT.dense_col;
    const uint8_t *osq = spqhw_UT.cov_odd_sing;
    const uint8_t *esq = spqhw_UT.cov_even_sing;
    const uint8_t *dl = spqhw_UT.cov_dense_live;
    int ndl = spqhw_UT.cov_n_dl;
    for (uint32_t k = 0; k < (p - 1) / 2; ++k) {
        /* odd substep (t = 2k): 12 odd-a singleton targets */
        for (int i = 0; i < 12; ++i) {
            int q = osq[i];
            ZSTORE(b1[q], b_mulmod(E, s, ZLOAD(a1[ss[q]])));
            ZSTORE(b3[q], b_mulmod(E, s, ZLOAD(a3[ss[q]])));
        }
        for (int i = 0; i < 9; ++i) {
            int q = esq[i];
            ZSTORE(b1[q], E->zero);
            ZSTORE(b3[q], E->zero);
        }
        for (int r = 0; r < 7; ++r) {
            ZSTORE(b1[21 + r], E->zero);
            ZSTORE(b3[21 + r], E->zero);
        }
        s = b_addmod(E, s, T->detA);
        { uint16_t (*t)[SPQHW_B];
          t = a1; a1 = b1; b1 = t;
          t = a3; a3 = b3; b3 = t; }
        /* even substep (t = 2k+1): dense rows (10 live cols, single u16
         * chunk: 10 p^2 < 2^16 for p <= 77) + 9 even singletons; R += 2R1 */
        __m512i acc1[7], acc3[7];
        for (int r = 0; r < 7; ++r) acc1[r] = acc3[r] = E->zero;
        for (int i = 0; i < ndl; ++i) {
            int j = dl[i];
            __m512i vj1 = ZLOAD(a1[dc[j]]), vj3 = ZLOAD(a3[dc[j]]);
            for (int r = 0; r < 7; ++r) {
                __m512i Rrj = ZLOAD(R[r][j]);
                acc1[r] = _mm512_add_epi16(acc1[r], _mm512_mullo_epi16(Rrj, vj1));
                acc3[r] = _mm512_add_epi16(acc3[r], _mm512_mullo_epi16(Rrj, vj3));
            }
        }
        for (int r = 0; r < 7; ++r) {
            ZSTORE(b1[21 + r], b_red16(E, acc1[r]));
            ZSTORE(b3[21 + r], b_red16(E, acc3[r]));
        }
        for (int i = 0; i < 9; ++i) {
            int q = esq[i];
            ZSTORE(b1[q], b_mulmod(E, s, ZLOAD(a1[ss[q]])));
            ZSTORE(b3[q], b_mulmod(E, s, ZLOAD(a3[ss[q]])));
        }
        for (int i = 0; i < 12; ++i) {
            int q = osq[i];
            ZSTORE(b1[q], E->zero);
            ZSTORE(b3[q], E->zero);
        }
        s = b_addmod(E, s, T->detA);
        for (int r = 0; r < 7; ++r)
            for (int j = 0; j < 22; ++j) {
                __m512i x = _mm512_add_epi16(ZLOAD(R[r][j]), ZLOAD(R2[r][j]));
                ZSTORE(R[r][j], _mm512_min_epu16(x, _mm512_sub_epi16(x, E->pv)));
            }
        { uint16_t (*t)[SPQHW_B];
          t = a1; a1 = b1; b1 = t;
          t = a3; a3 = b3; b3 = t; }
    }
    /* p-1 substeps = even number of swaps: results already in v1/v3 */
    (void)p;
}

void spqhw_cover_batch_flush(spqhw_batch *B, int axis) {
    int n = B->n;
    B->n = 0;
    if (!n) return;
    if (axis < 0 || axis > 2) { for (int i = 0; i < n; ++i) B->ok[i] = 0; return; }
    spqhw_build_tables();
    for (int k = 0; k < 15; ++k)
        for (int i = n; i < SPQHW_B; ++i) B->F[k][i] = B->F[k][0];

    b_env Ev, *E = &Ev;
    b_env_init(E, B);

    /* x-cover arrangement along the axis */
    uint16_t FA[15][SPQHW_B] __attribute__((aligned(64)));
    for (int i = 0; i < 15; ++i)
        memcpy(FA[i], B->F[covax_map[axis][i]], SPQHW_B * sizeof(uint16_t));

    __mmask32 fb = B->force_fallback ? 0xFFFFFFFFu : 0;
    uint64_t pt;

    if (fb != 0xFFFFFFFFu) {
        /* not-in-cover-form lanes (odd-x slots nonzero) -> fallback */
        pt = BPROF_T();
        {
            __m512i o = ZLOAD(FA[1]);
            o = _mm512_or_si512(o, ZLOAD(FA[2]));
            o = _mm512_or_si512(o, ZLOAD(FA[6]));
            o = _mm512_or_si512(o, ZLOAD(FA[7]));
            o = _mm512_or_si512(o, ZLOAD(FA[8]));
            o = _mm512_or_si512(o, ZLOAD(FA[9]));
            fb |= _mm512_cmpneq_epu16_mask(o, E->zero);
        }
        /* identity preconditions; failing lanes renormalize (GL2) + reinject */
        {
            __m512i g0 = ZLOAD(FA[0]), g10 = ZLOAD(FA[10]), g14 = ZLOAD(FA[14]);
            __m512i four = _mm512_set1_epi16((short)(4 % E->p));
            __m512i edy = b_submod(E, b_mulmod(E, ZLOAD(FA[3]), ZLOAD(FA[3])),
                                      b_mulmod(E, four, b_mulmod(E, g0, g10)));
            __m512i edz = b_submod(E, b_mulmod(E, ZLOAD(FA[5]), ZLOAD(FA[5])),
                                      b_mulmod(E, four, b_mulmod(E, g0, g14)));
            __mmask32 needs = _mm512_cmpeq_epu16_mask(g0,  E->zero)
                            | _mm512_cmpeq_epu16_mask(g10, E->zero)
                            | _mm512_cmpeq_epu16_mask(g14, E->zero)
                            | _mm512_cmpeq_epu16_mask(edy, E->zero)
                            | _mm512_cmpeq_epu16_mask(edz, E->zero);
            needs &= ~fb;
            if (needs) {
                for (int i = 0; i < n; ++i)
                    if ((needs >> i) & 1) {
                        uint32_t g[15];
                        if (spq_cover_normalize_axis_u32(g, B->fraw[i], axis,
                                                         B->p, B->pinv))
                            for (int k = 0; k < 15; ++k)
                                FA[k][i] = (uint16_t)g[k];
                        else fb |= 1u << i;
                    }
            }
        }
        BPROF_ADD(0, pt);

        /* tau (theta = 0 lanes fail here) */
        pt = BPROF_T();
        b_tau_t Tf;
        fb |= b_build_tau(E, &Tf, FA);
        BPROF_ADD(1, pt);

        /* Q-power block on the (y,z)-edge */
        pt = BPROF_T();
        uint16_t qa_pm1[8][SPQHW_B] __attribute__((aligned(64)));
        uint16_t qa_2pm1[8][SPQHW_B] __attribute__((aligned(64)));
        {
            uint16_t *ha[5] = {FA[10], FA[11], FA[12], FA[13], FA[14]};
            fb |= b_qpow_cols(E, qa_pm1, qa_2pm1, ha);
        }
        BPROF_ADD(2, pt);

        /* initial vectors */
        pt = BPROF_T();
        uint16_t a1[28][SPQHW_B] __attribute__((aligned(64)));
        uint16_t a3[28][SPQHW_B] __attribute__((aligned(64)));
        memset(a1, 0, sizeof a1);
        memset(a3, 0, sizeof a3);
        {
            __m512i c040 = ZLOAD(FA[10]), c031 = ZLOAD(FA[11]);
            c040 = _mm512_mask_mov_epi16(c040, fb, E->one);
            __m512i i040 = b_invv(E, c040);
            __m512i i040_2 = b_mulmod(E, i040, i040);
            for (int j = 0; j < 7; ++j) {
                __m512i t1 = b_mulmod(E, b_mulmod(E, ZLOAD(qa_pm1[j]), c031), i040_2);
                __m512i t2 = b_mulmod(E, ZLOAD(qa_2pm1[j]), i040);
                ZSTORE(a1[21 + j], b_addmod(E, t1, t2));
                ZSTORE(a3[21 + j], b_mulmod(E, ZLOAD(qa_pm1[j]), i040));
            }
        }
        BPROF_ADD(6, pt);

        /* the restricted double-step sweep */
        pt = BPROF_T();
        b_sweep2c(E, a1, a3, &Tf);
        BPROF_ADD(3, pt);

        /* extract corners: A00 = -X1[2], A20 = -X1[1], A02 = -X3[2], A22 = -X3[1] */
        pt = BPROF_T();
        __m512i X1[3], X3[3];
        b_extract(E, X1, FA, a1);
        b_extract(E, X3, FA, a3);
        __m512i A00 = b_negmod(E, X1[2]), A20 = b_negmod(E, X1[1]);
        __m512i A02 = b_negmod(E, X3[2]), A22 = b_negmod(E, X3[1]);
        __m512i tr = b_addmod(E, A00, A22);
        __m512i dt = b_submod(E, b_mulmod(E, A00, A22), b_mulmod(E, A02, A20));
        uint16_t trs[SPQHW_B] __attribute__((aligned(64)));
        uint16_t dts[SPQHW_B] __attribute__((aligned(64)));
        ZSTORE(trs, tr);
        ZSTORE(dts, dt);
        for (int i = 0; i < n; ++i)
            if (!((fb >> i) & 1)) {
                B->c123[i][0] = trs[i];
                B->c123[i][1] = dts[i];
                B->c123[i][2] = 0;
                B->ok[i] = 1;
            }
        BPROF_ADD(4, pt);
    }

    /* scalar fallback for flagged lanes */
    pt = BPROF_T();
    for (int i = 0; i < n; ++i)
        if ((fb >> i) & 1) {
            if (B->noscalar) B->ok[i] = 0; else cov_scalar_lane(B, i, axis);
            ++B->nfb;
        }
    BPROF_ADD(5, pt);
}

#endif /* SPQB_AVX512 (cover batch) */
