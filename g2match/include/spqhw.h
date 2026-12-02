/* spqhw.h -- fast Hasse-Witt / Cartier-Manin for smooth plane quartics over
 * F_p at small primes (the g3match_spq CRT/battery range), single-curve and
 * 32-lane batched.
 *
 * All entry points assume p is an odd prime and the input quartic f (15
 * coefficients in the lex order of spqbase.h) is SMOOTH mod p (disc != 0).
 * A singular curve either normalizes anyway (the c123 result is then
 * meaningless -- the CM formula presumes smoothness) or spins the normalizer
 * to its attempt cap and comes back ok=0; with `noscalar` set that costs only
 * the in-batch attempts, so filter-style callers whose downstream chain
 * covers both outcomes (battery/census) may feed unscreened reductions.
 */

#pragma once

#include <stdint.h>

/* single-curve implementations (spqhw_u.c; baseline in spqmodplinear.c).
 * w[9] = the 3x3 Cartier-Manin matrix, row-major, entries in [0,p).
 * Return 3 on success, 0 on failure.  5 <= p < 128. */
int hw_spq_matrix_linear(long w[9], long f[15], long p);   /* baseline 5.16c */
int hw_spq_matrix_u(long w[9], long f[15], long p);        /* sparse 5.16u   */
int hw_spq_matrix_c2(long w[9], long f[15], long p);       /* optimized 5.16c */

/* Remark-5.26 cover kernel (spqhw_u.c + spqcover.o): for a quartic in cover
 * form (some variable v with v -> -v an automorphism, e.g. the bielliptic
 * family y^4 + h(x,z) y^2 + f(x,z)), computes the corner 2x2 block of the
 * CM matrix via the parity-restricted double-step walk -- one orientation,
 * family-preserving GL2 normalize (spq_cover_normalize_u32), roughly 3x the
 * sparse general path per curve.  out[0] = trace, out[1] = det of the corner
 * block mod p; for the bielliptic family with axis = its cover variable,
 * these are (-a1 mod p, a2 mod p) of the Prym.  `axis` (0/1/2 = x/y/z, or
 * -1 = first covering axis) selects WHICH quotient on (Z/2)^2 multi-cover
 * curves (all-even exponents; the three quotients have different Pryms) --
 * consumers matching a specific quotient must pin it.  The invariants are
 * GL2(non-cover-pair)-invariant.  Returns 1 ok, 0 on no-cover-form /
 * singular-style degeneracies (caller's bad-reduction logic, as with the
 * batch).  Same thread-safety contract as hw_spq_matrix_u
 * (spqhw_scalar_init(p) before parallel regions).  5 <= p < 128. */
int hw_spq_cover_u(uint32_t out[2], long f[15], long p, int axis);

/* THREAD-SAFETY CONTRACT (multi-threaded integrations -- g3engine battery,
 * isoclass census): hw_spq_matrix_u caches a per-prime context in a process
 * GLOBAL, lazily rebuilt on a prime change.  Before any parallel region that
 * may call it at prime p (directly, or through a batch flush's fallback
 * lanes), call spqhw_scalar_init(p) once, single-threaded.  Concurrent calls
 * are then read-only and safe -- for ONE p at a time; interleaving different
 * primes across live threads is not supported. */
void spqhw_scalar_init(uint32_t p);

/* ---- 32-curve SoA batch (spqhw_batch.c) ----
 *
 * Usage (per prime p; NOT thread-safe to share one batch across threads,
 * use one spqhw_batch per thread):
 *
 *   spqhw_batch B;                       // ~4 KB
 *   spqhw_batch_init(&B, p);             // once per prime
 *   for each curve f:
 *       spqhw_batch_add(&B, f);
 *       if (spqhw_batch_full(&B)) { spqhw_batch_flush(&B); ...read results...; }
 *   if (B.n) { spqhw_batch_flush(&B); ...; }
 *
 * After flush, for each buffered curve i (in add order):
 *   B.ok[i]   : 1 if (c1,c2,c3) = Lp mod p was computed, 0 on failure
 *   B.c123[i] : the coefficients of Lp(T) mod p (1 + c1 T + c2 T^2 + c3 T^3)
 * and B.n is reset to 0.  Lanes the SIMD path cannot handle fall back to the
 * scalar hw_spq_matrix_u internally (ok=0 only if that fails too).
 *
 * Constraints: 5 <= p <= 77 (the 11-term u16 accumulation bound p^2*11 < 2^16;
 * the single-curve entry points go to 127).  Uses the AVX-512BW intrinsics of
 * simd512.h (native or not); -DSPQ_U_FORCE_SCALAR selects a scalar loop.
 */

#define SPQHW_B 32
#define SPQHW_NORM_K 16   /* precomputed substitution matrices per prime */

typedef struct {
    /* per-prime context */
    uint32_t p;
    uint64_t pinv;              /* b32_minv(p) */
    uint32_t m32;               /* floor(2^32/p) */
    uint32_t mag16;             /* floor(2^16/p) */
    uint16_t inv[128] __attribute__((aligned(64)));  /* inverse table (4 zmm rows) */
    /* precomputed random-substitution family (15x15 coefficient actions of
     * fixed GL3 elements; normalization attempts are plain matvecs) */
    uint16_t Tmat[SPQHW_NORM_K][15][15];
    /* buffered curves */
    int n;
    int force_fallback;         /* debug: route every lane through the scalar path */
    int noscalar;               /* 1: a lane the SIMD path cannot handle comes back
                                 * ok=0 instead of taking the scalar fallback -- for
                                 * callers whose exact downstream chain covers ok=0
                                 * lanes anyway (avoids the global scalar context in
                                 * multi-prime parallel use, and avoids burning ~50k
                                 * ticks on unnormalizable singular reductions).
                                 * SIMD builds only; the non-AVX flush is scalar by
                                 * nature and ignores it. */
    uint16_t F[15][SPQHW_B] __attribute__((aligned(64)));  /* reduced coefficients, SoA */
    long fraw[SPQHW_B][15];     /* raw inputs (scalar-fallback path) */
    /* results */
    uint16_t c123[SPQHW_B][3];
    uint8_t ok[SPQHW_B];
    uint64_t nfb;               /* cumulative lanes that took the scalar fallback */
} spqhw_batch;

void spqhw_batch_init(spqhw_batch *B, uint32_t p);
void spqhw_batch_add(spqhw_batch *B, long f[15]);
static inline int spqhw_batch_full(spqhw_batch *B) { return B->n == SPQHW_B; }
void spqhw_batch_flush(spqhw_batch *B);

/* Remark-5.26 cover-batch flush (spqhw_batch.c): same buffering/init/add,
 * but computes the corner-block invariants of the cover quotient along
 * `axis` (0/1/2 = x/y/z): on return, ok[i]=1 lanes have c123[i][0] = tr and
 * c123[i][1] = det of the corner 2x2 mod p (c123[i][2] = 0) -- for the
 * bielliptic family with axis = its cover variable, (-a1 mod p, a2 mod p)
 * of the Prym.  Lanes failing the identity preconditions renormalize
 * per-lane (GL2, spq_cover_normalize_axis_u32) and stay in-batch; only
 * no-cover-form / singular-style lanes take the scalar fallback (ok=0
 * under noscalar).  5 <= p <= 77. */
void spqhw_cover_batch_flush(spqhw_batch *B, int axis);

#ifdef SPQ_PROFILE
/* per-flush phase accumulators: 0 normalize, 1 tau, 2 qpow, 3 sweeps,
 * 4 extract/lpoly, 5 fallback, 6 avec, 7 misc */
extern uint64_t spqb_prof[8];
extern const char *spqb_prof_names[8];
#endif
