/* spqhw_u.c -- UNCOMPRESSED (Algorithm 5.16u-style) Cartier-Manin matrix for
 * smooth plane quartics over F_p, optimized for SMALL primes (p in [5,127],
 * targeting the g3match_spq CRT/battery range [7,73]).
 *
 * Same mathematical framework as spqbase.c/spqmodplinear.c (arXiv:2208.09890),
 * but iterates the raw 28-dimensional coefficient window directly with the
 * sparse shift operator tau instead of the compressed 16x16 M(t):
 *
 *   G <- (T0 + t*T1) G,   t = 0, 1, ..., p-2   (ascending walk, v0 = -p+t),
 *
 * where tau = T0 + t*T1 has exactly 21 "singleton" rows (row = detA*(1+t) at
 * one source column: the old window coefficients scaled and re-indexed) and 7
 * "dense" rows of <= 22 nonzeros (the new coefficients solved from the 8x8
 * edge system A y = M z via adj(A)):  165 nonzeros in T0 total.
 *
 * This removes ALL of the expensive per-curve setup of the compressed path
 * (18x28 pivot RREF, 28x28 Gauss-Jordan inversion, PSI build, and the
 * 16x28x28 / 16x28x16 matmul chain -- measured ~93% of hw_spq_matrix_linear
 * for p <= 73): setup here is one 8x8 inversion + one fused 8x8 x 8x66
 * product per orientation.
 *
 * Optimizations relative to the first (validated) scalar version:
 *  - per-prime context: inverse table (kills all Fermat exponentiations),
 *    16/32-bit Barrett magics.
 *  - table-driven A/M fill (precomputed (a, t_idx) -> column routing).
 *  - fused Bc|Bi|Bk = adjA * [Mc|Mi|Mk] as one 8x8 x 8x66 product, in
 *    16-bit AVX-512 lanes (8-term dot products stay < 2^16).
 *  - Q-power block via polynomial powmod instead of 8x8 matrix powering:
 *      Q^n[j][0] = coeff_0( y^j * V mod ghat ),  V = rev_7( z^(n+7) mod gvee )
 *    where ghat(y) = sum g_i y^i (g = h^2 the squared edge quartic) and
 *    gvee = its reversal (validated against the matrix powers).
 *  - AVX-512BW sweeps: the window and the dense rows live in 16-bit lanes
 *    (values < p <= 127, products < p^2 < 2^14, vpmaddwd pair-sums < 2^15);
 *    per step: two vpermw gathers (dense-column pack + singleton-source
 *    pack), 7 vpmaddwd row dots + reduce_add, one 21-lane scaled move, and
 *    a vpaddw/min incremental update of the dense rows (T0 + t*T1 maintained
 *    additively, g3hw_simd-style).
 *
 * Aggregate per-step scalars ((v_i+1)*theta etc.) telescope to 1 mod p over
 * the p-1 steps (Wilson/Fermat), matching the compressed chain exactly --
 * validated by exact equality of the final Ap against hw_spq_matrix_linear.
 *
 * Column 1 of Ap comes from the swapped curve g(x,y,z) = f(y,x,z) exactly as
 * in spqmodplinear.c.
 *
 * API mirrors hw_spq_matrix_linear:
 *   hw_spq_matrix_u(w, f, p): w[9] = Ap row-major, returns 3 on success.
 * NOTE: the per-prime context cache makes this NOT thread-safe across
 * different p values; the production integration should hoist u_ctx_init
 * into the per-prime setup.
 */

#include <stdint.h>
#include <string.h>
#include "b32.h"
#include "spqbase.h"
#include "spqhw_internal.h"

#include "simd512.h"
#if SIMD512_AVX512 && !defined(SPQ_U_FORCE_SCALAR)
#define SPQ_U_AVX512 1
#else
#define SPQ_U_AVX512 0
#endif

#ifdef SPQ_PROFILE
#include <x86intrin.h>
uint64_t spqu_prof[8];
const char *spqu_prof_names[8] = {
    "normalize", "tau_f", "qpow", "tau_g", "sweep_f2", "sweep_g", "avec", "final"
};
#define UPROF_T() __rdtsc()
#define UPROF_ADD(i, t0) (spqu_prof[i] += __rdtsc() - (t0))
#else
#define UPROF_T() 0
#define UPROF_ADD(i, t0) ((void)(t0))
#endif

/* ---------------- monomial tables and fixed routing ---------------- */

#define u_mono_d4 spqhw_mono_d4

#define u_idx_d6 spqhw_idx_d6

spqhw_tables_t spqhw_UT;
#define UT spqhw_UT

static int u_cmp_lex3(const int8_t *v, const int8_t *w) {
    if (v[0] != w[0]) return (v[0] > w[0]) ? -1 : 1;
    if (v[1] != w[1]) return (v[1] > w[1]) ? -1 : 1;
    return 0;
}

void spqhw_build_tables(void) {
    if (UT.built) return;
    int tc = 0;
    for (int a = 6; a >= 0; --a)
        for (int b = 6 - a; b >= 0; --b)
            if (a >= 1) UT.sing_src[tc++] = (uint8_t)u_idx_d6(a - 1, b + 1, 6 - a - b);
    /* Tidx: sorted {u + t : u = (0,3-a,a), a=0..3; t in D4 with t0 >= 1} */
    int8_t T[64][3];
    int nT = 0;
    for (int a = 0; a < 4; ++a) {
        for (int ti = 0; ti < 15; ++ti) {
            if (u_mono_d4[ti][0] == 0) continue;
            int8_t v[3] = { u_mono_d4[ti][0],
                            (int8_t)(3 - a + u_mono_d4[ti][1]),
                            (int8_t)(a + u_mono_d4[ti][2]) };
            int dup = 0;
            for (int q = 0; q < nT; ++q)
                if (T[q][0]==v[0] && T[q][1]==v[1] && T[q][2]==v[2]) { dup = 1; break; }
            if (!dup) { T[nT][0]=v[0]; T[nT][1]=v[1]; T[nT][2]=v[2]; ++nT; }
        }
    }
    for (int i = 1; i < nT; ++i) {           /* insertion sort, lex order */
        int8_t key[3] = {T[i][0], T[i][1], T[i][2]};
        int j = i - 1;
        while (j >= 0 && u_cmp_lex3(T[j], key) > 0) {
            T[j+1][0]=T[j][0]; T[j+1][1]=T[j][1]; T[j+1][2]=T[j][2];
            --j;
        }
        T[j+1][0]=key[0]; T[j+1][1]=key[1]; T[j+1][2]=key[2];
    }
    for (int q = 0; q < 22; ++q)
        UT.dense_col[q] = (uint8_t)u_idx_d6(T[q][0] - 1, T[q][1], T[q][2]);
    /* routing tables for the A/M fill */
    for (int a = 0; a < 4; ++a) {
        for (int ti = 0; ti < 15; ++ti) {
            int t0 = u_mono_d4[ti][0], t1 = u_mono_d4[ti][1], t2 = u_mono_d4[ti][2];
            UT.gcA[a][ti] = -1;
            UT.gcM[a][ti] = -1;
            if (t0 == 0) {
                UT.gcA[a][ti] = (int8_t)(a + t2);
            } else {
                int va = t0, vb = 3 - a + t1, vc = a + t2;
                for (int q = 0; q < 22; ++q)
                    if (T[q][0]==va && T[q][1]==vb && T[q][2]==vc) { UT.gcM[a][ti] = (int8_t)q; break; }
            }
        }
    }
    static const int8_t urows[3][3] = { {1,1,0}, {0,2,0}, {0,1,1} };
    for (int r = 0; r < 3; ++r)
        for (int ti = 0; ti < 15; ++ti)
            UT.pi_col[r][ti] = (uint8_t)u_idx_d6(urows[r][0] + u_mono_d4[ti][0],
                                                 urows[r][1] + u_mono_d4[ti][1],
                                                 urows[r][2] + u_mono_d4[ti][2]);
    /* the 6 permutations of (x,y,z) as index maps on the 15 coefficients:
     * (perm f)[i] = f[perm15[s][i]], where mono_i(sigma(x,y,z)) = mono_{...} */
    static const int8_t sig[6][3] = {
        {0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}
    };
    for (int s = 0; s < 6; ++s) {
        for (int i = 0; i < 15; ++i) {
            /* x^a y^b z^c with (x,y,z) -> (x_{sig0}, x_{sig1}, x_{sig2}):
             * exponent of x_{sig[s][k]} becomes e_k, i.e. new exponent vector
             * ne[sig[s][k]] = e[k]. */
            int e[3] = {u_mono_d4[i][0], u_mono_d4[i][1], u_mono_d4[i][2]};
            int ne[3];
            ne[sig[s][0]] = e[0]; ne[sig[s][1]] = e[1]; ne[sig[s][2]] = e[2];
            /* find target index */
            for (int q = 0; q < 15; ++q)
                if (u_mono_d4[q][0]==ne[0] && u_mono_d4[q][1]==ne[1] && u_mono_d4[q][2]==ne[2]) {
                    UT.perm15[s][q] = (uint8_t)i;
                    break;
                }
        }
    }
    /* cover routing: label x-exponents of the 28 window coords in lex order */
    {
        int8_t la[28];
        int i = 0;
        for (int a = 6; a >= 0; --a)
            for (int b = 6 - a; b >= 0; --b) la[i++] = (int8_t)a;
        UT.cov_n_odd = UT.cov_n_even = UT.cov_n_dl = 0;
        for (int q = 0; q < 21; ++q) {
            if (la[q] & 1) UT.cov_odd_sing[UT.cov_n_odd++] = (uint8_t)q;
            else           UT.cov_even_sing[UT.cov_n_even++] = (uint8_t)q;
        }
        for (int j = 0; j < 22; ++j)
            if (la[UT.dense_col[j]] & 1)
                UT.cov_dense_live[UT.cov_n_dl++] = (uint8_t)j;
    }
    UT.built = 1;
}

/* ---------------- precomputed substitution family ----------------
 *
 * K fixed random GL3(F_p) substitutions as 15x15 coefficient-action
 * matrices: column j of T_k = the quartic coefficients of mono_j(U_k x).
 * Normalization attempts become straight matrix-vector products with NO
 * per-attempt randomness, permutation logic, or shear cascades.  (The
 * matrices are generic, so unlike a triangular family nothing is pinned;
 * a fresh random image is nondegenerate with probability 1 - O(1/p).)
 */

/* lex-string index at degree d <= 4 (matches spqhw_mono_d4 for d = 4) */
static inline int u_idx_d(int d, int a, int b) {
    int idx = 0;
    for (int k = d; k > a; --k) idx += d + 1 - k;
    return idx + (d - a - b);
}

void spqhw_gen_subst_mats(uint16_t T[SPQHW_NORM_K][15][15], uint32_t p) {
    uint64_t pinv = b32_minv(p);
    uint64_t st = 0x5EEDF00DCAFEBABEULL;
    for (int k = 0; k < SPQHW_NORM_K; ++k) {
        uint32_t U[3][3];
        for (;;) {   /* random U with det != 0 mod p */
            for (int i = 0; i < 9; ++i) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                U[i / 3][i % 3] = (uint32_t)(st % p);
            }
            uint32_t d0 = b32_sub(b32_mul(U[1][1], U[2][2], p, pinv),
                                  b32_mul(U[1][2], U[2][1], p, pinv), p);
            uint32_t d1 = b32_sub(b32_mul(U[1][0], U[2][2], p, pinv),
                                  b32_mul(U[1][2], U[2][0], p, pinv), p);
            uint32_t d2 = b32_sub(b32_mul(U[1][0], U[2][1], p, pinv),
                                  b32_mul(U[1][1], U[2][0], p, pinv), p);
            uint32_t det = b32_add(b32_sub(b32_mul(U[0][0], d0, p, pinv),
                                           b32_mul(U[0][1], d1, p, pinv), p),
                                   b32_mul(U[0][2], d2, p, pinv), p);
            if (det) break;
        }
        /* column j: expand L0^a L1^b L2^c where Li = row i of U dotted with
         * (x,y,z) and (a,b,c) = mono_j.  P holds a degree-d polynomial in
         * lex order; multiply by one linear form at a time. */
        for (int j = 0; j < 15; ++j) {
            int ea = spqhw_mono_d4[j][0], eb = spqhw_mono_d4[j][1],
                ec = spqhw_mono_d4[j][2];
            uint32_t P[15], Q[15];
            P[0] = 1;
            int d = 0;
            for (int v = 0; v < 3; ++v) {
                int reps = (v == 0) ? ea : (v == 1) ? eb : ec;
                for (int r = 0; r < reps; ++r) {
                    int nd = d + 1;
                    int ncnt = (nd + 1) * (nd + 2) / 2;
                    for (int q = 0; q < ncnt; ++q) Q[q] = 0;
                    for (int a = d; a >= 0; --a)
                        for (int b = d - a; b >= 0; --b) {
                            uint32_t c = P[u_idx_d(d, a, b)];
                            if (!c) continue;
                            for (int w = 0; w < 3; ++w) {
                                if (!U[v][w]) continue;
                                uint32_t t = b32_mul(c, U[v][w], p, pinv);
                                int na = a + (w == 0), nb = b + (w == 1);
                                int qi = u_idx_d(nd, na, nb);
                                Q[qi] = b32_add(Q[qi], t, p);
                            }
                        }
                    memcpy(P, Q, ncnt * sizeof(uint32_t));
                    d = nd;
                }
            }
            /* d == 4 now; column j of T_k */
            for (int q = 0; q < 15; ++q) T[k][q][j] = (uint16_t)P[q];
        }
    }
}

/* ---------------- per-prime context ---------------- */

typedef struct {
    uint32_t p;
    uint64_t pinv;            /* b32_minv(p) */
    uint32_t m32;             /* floor(2^32 / p) */
    uint16_t inv[128];        /* modular inverses, p < 128 */
    /* substitution family: plain layout + row-pair layout for the packed
     * single-curve matvec (block pb: row 2pb in lanes 0..14, row 2pb+1 in
     * lanes 16..30) */
    uint16_t Tmat[SPQHW_NORM_K][15][15];
    uint16_t Tpair[SPQHW_NORM_K][8][32] __attribute__((aligned(64)));
} u_ctx_t;

static u_ctx_t UC;

static void u_ctx_init(uint32_t p) {
    if (UC.p == p) return;
    UC.pinv = b32_minv(p);
    UC.m32 = (uint32_t)(0xFFFFFFFFFFFFFFFFULL / p >> 32);
    UC.inv[1] = 1;
    for (uint32_t i = 2; i < p; ++i)
        UC.inv[i] = (uint16_t)(p - (uint32_t)(p / i) * UC.inv[p % i] % p);
    spqhw_build_tables();
    spqhw_gen_subst_mats(UC.Tmat, p);
    memset(UC.Tpair, 0, sizeof UC.Tpair);
    for (int k = 0; k < SPQHW_NORM_K; ++k)
        for (int pb = 0; pb < 8; ++pb)
            for (int j = 0; j < 15; ++j) {
                UC.Tpair[k][pb][j] = UC.Tmat[k][2 * pb][j];
                if (2 * pb + 1 < 15)
                    UC.Tpair[k][pb][16 + j] = UC.Tmat[k][2 * pb + 1][j];
            }
    UC.p = p;   /* set LAST so a same-p reader can never see half-built tables */
}

/* single-threaded per-prime setup hoist (the integration contract, spqhw.h):
 * builds the scalar-path context AND the shared fixed tables, so subsequent
 * CONCURRENT same-p hw_spq_matrix_u calls (incl. batch-flush fallback lanes)
 * only ever read. */
void spqhw_scalar_init(uint32_t p) { u_ctx_init(p); }

/* reduce x < ~2^24 mod p via the 32-bit Barrett magic */
static inline uint32_t u_red32(uint32_t x) {
    uint32_t q = (uint32_t)(((uint64_t)x * UC.m32) >> 32);
    uint32_t r = x - q * UC.p;
    if (r >= UC.p) r -= UC.p;
    return r;
}

/* ---------------- lean normalization ----------------
 *
 * The algorithm needs a NONDEGENERATE model (3 vertex coefficients nonzero,
 * 3 edge quartics squarefree).  spq_normalize_u32 handles this with random
 * GL3 substitutions through a calloc-heavy general substitution routine
 * (~5k cycles/attempt); at p = 7 some 70% of random smooth curves need it,
 * making normalization half the total cost.  Here we use cheap elementary
 * moves instead: a coordinate permutation (free index shuffle) followed by
 * three elementary shears  y += a x, z += b x, z += c y  (each a ~50-mult
 * Pascal update).  Any such image is GL3-equivalent, and Lp mod p is model-
 * invariant, so this changes WHICH model is used (vs spq_normalize_u32) but
 * not the resulting char poly.  Falls back to spq_normalize_u32 if 24
 * attempts fail (not observed in testing; the failure probability per
 * attempt is O(1/p)).
 */

/* disc of quartic e4 t^4 + ... + e0 mod p (closed form, 16 terms) */
static uint32_t u_quartic_disc(uint32_t e0, uint32_t e1, uint32_t e2,
                               uint32_t e3, uint32_t e4,
                               uint32_t p, uint64_t pinv) {
    uint32_t a = e4, b = e3, c = e2, d = e1, e = e0;
    uint32_t a2 = b32_sqr(a, p, pinv), a3 = b32_mul(a2, a, p, pinv);
    uint32_t b2 = b32_sqr(b, p, pinv), b3 = b32_mul(b2, b, p, pinv), b4 = b32_sqr(b2, p, pinv);
    uint32_t c2 = b32_sqr(c, p, pinv), c3 = b32_mul(c2, c, p, pinv), c4 = b32_sqr(c2, p, pinv);
    uint32_t d2 = b32_sqr(d, p, pinv), d3 = b32_mul(d2, d, p, pinv), d4 = b32_sqr(d2, p, pinv);
    uint32_t e2_ = b32_sqr(e, p, pinv), e3_ = b32_mul(e2_, e, p, pinv);
    uint32_t T, res = 0;
#define UADD(cf) do { \
    int64_t cs = (cf); \
    uint32_t cu = u_red32((uint32_t)(cs < 0 ? -cs : cs)); \
    uint32_t tv = b32_mul(cu, T, p, pinv); \
    res = (cs >= 0) ? b32_add(res, tv, p) : b32_sub(res, tv, p); \
} while (0)
    T = b32_mul(a3, e3_, p, pinv);                                        UADD(256);
    T = b32_mul(a2, b32_mul(b, b32_mul(d, e2_, p, pinv), p, pinv), p, pinv); UADD(-192);
    T = b32_mul(a2, b32_mul(c2, e2_, p, pinv), p, pinv);                  UADD(-128);
    T = b32_mul(a2, b32_mul(c, b32_mul(d2, e, p, pinv), p, pinv), p, pinv);  UADD(144);
    T = b32_mul(a2, d4, p, pinv);                                         UADD(-27);
    T = b32_mul(a, b32_mul(b2, b32_mul(c, e2_, p, pinv), p, pinv), p, pinv); UADD(144);
    T = b32_mul(a, b32_mul(b2, b32_mul(d2, e, p, pinv), p, pinv), p, pinv);  UADD(-6);
    T = b32_mul(a, b32_mul(b, b32_mul(c2, b32_mul(d, e, p, pinv), p, pinv), p, pinv), p, pinv); UADD(-80);
    T = b32_mul(a, b32_mul(b, b32_mul(c, d3, p, pinv), p, pinv), p, pinv);   UADD(18);
    T = b32_mul(a, b32_mul(c4, e, p, pinv), p, pinv);                     UADD(16);
    T = b32_mul(a, b32_mul(c3, d2, p, pinv), p, pinv);                    UADD(-4);
    T = b32_mul(b4, e2_, p, pinv);                                        UADD(-27);
    T = b32_mul(b3, b32_mul(c, b32_mul(d, e, p, pinv), p, pinv), p, pinv);   UADD(18);
    T = b32_mul(b3, d3, p, pinv);                                         UADD(-4);
    T = b32_mul(b2, b32_mul(c3, e, p, pinv), p, pinv);                    UADD(-4);
    T = b32_mul(b2, b32_mul(c2, d2, p, pinv), p, pinv);                   UADD(1);
#undef UADD
    return res;
}

/* nondegenerate: vertex coefs nonzero + 3 edge quartics squarefree
 * (same criterion as spqbase's verify_nondegenerate_u32) */
static int u_nondegen(uint32_t F[15], uint32_t p, uint64_t pinv) {
    if (F[0] == 0 || F[10] == 0 || F[14] == 0) return 0;
    if (!u_quartic_disc(F[10], F[6], F[3], F[1], F[0], p, pinv)) return 0;
    if (!u_quartic_disc(F[14], F[13], F[12], F[11], F[10], p, pinv)) return 0;
    if (!u_quartic_disc(F[0], F[2], F[5], F[9], F[14], p, pinv)) return 0;
    return 1;
}

static const uint8_t u_binom[5][5] = {
    {1,0,0,0,0},{1,1,0,0,0},{1,2,1,0,0},{1,3,3,1,0},{1,4,6,4,1}
};

/* shear var_dst += alpha * var_src (dst != src), in place on the 15 coefs.
 * Monomial with exponent e: x_dst^{e_d} -> (x_dst + a x_src)^{e_d}:
 * spreads to  e_d choose j  targets moving (e_d - j) from dst to src. */
static void u_shear(uint32_t F[15], int dst, int src, uint32_t alpha,
                    uint32_t p, uint64_t pinv) {
    uint32_t ap[5];
    ap[0] = 1;
    for (int k = 1; k <= 4; ++k) ap[k] = b32_mul(ap[k-1], alpha, p, pinv);
    uint32_t G[15] = {0};
    for (int i = 0; i < 15; ++i) {
        uint32_t fi = F[i];
        if (!fi) continue;
        int e[3] = {u_mono_d4[i][0], u_mono_d4[i][1], u_mono_d4[i][2]};
        int ed = e[dst];
        for (int j = 0; j <= ed; ++j) {
            /* coefficient binom(ed, j) * alpha^{ed-j} < 6p, then * fi */
            uint32_t cf = u_red32((uint32_t)u_binom[ed][j] * ap[ed-j]);
            uint32_t v = b32_mul(cf, fi, p, pinv);
            int ne[3] = {e[0], e[1], e[2]};
            ne[dst] = j;
            ne[src] += ed - j;
            int q;
            /* degree-4 lex index */
            {
                int A = ne[0], B = ne[1];
                q = 0;
                for (int k = 4; k > A; --k) q += 5 - k;
                q += 4 - A - B;
            }
            G[q] = b32_add(G[q], v, p);
        }
    }
    memcpy(F, G, sizeof G);
}

/* deterministic per-call xorshift (mirrors spqbase's reset-per-call style) */
static inline uint64_t u_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *st = x;
}

/* G = T_k * F0: the 15x15 coefficient-action matvec.  AVX path packs two
 * rows per zmm (row-pair layout UC.Tpair): one vpmaddwd gives both rows'
 * pair-sums, two 8-lane horizontal adds and two Barretts finish them.
 * Sums < 16 p^2 < 2^24. */
#if SPQ_U_AVX512
static inline uint32_t u_hadd8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return (uint32_t)_mm_cvtsi128_si32(s);
}
static void u_apply_mat(uint32_t G[15], uint16_t Tpair[8][32], uint32_t F0[15]) {
    uint16_t fd[32] __attribute__((aligned(64)));
    memset(fd, 0, sizeof fd);
    for (int i = 0; i < 15; ++i) {
        fd[i] = (uint16_t)F0[i];
        fd[16 + i] = (uint16_t)F0[i];
    }
    __m512i fv = _mm512_load_si512((const void*)fd);
    for (int pb = 0; pb < 8; ++pb) {
        __m512i pr = _mm512_madd_epi16(_mm512_load_si512((const void*)Tpair[pb]), fv);
        G[2 * pb] = u_red32(u_hadd8(_mm512_castsi512_si256(pr)));
        if (2 * pb + 1 < 15)
            G[2 * pb + 1] = u_red32(u_hadd8(_mm512_extracti64x4_epi64(pr, 1)));
    }
}
#else
static void u_apply_mat_plain(uint32_t G[15], uint16_t Tm[15][15], uint32_t F0[15]) {
    for (int q = 0; q < 15; ++q) {
        uint32_t acc = 0;
        for (int j = 0; j < 15; ++j) acc += (uint32_t)Tm[q][j] * F0[j];
        G[q] = u_red32(acc);   /* < 15 p^2 < 2^24 */
    }
}
#endif

/* reduce f mod p and produce a nondegenerate GL3-image in fr.
 * Returns 1 always (falls back to spq_normalize_u32 in the rare case the
 * cheap moves fail). */
static void u_normalize(uint32_t fr[15], long f[15], uint32_t p, uint64_t pinv) {
    uint32_t F0[15];
    for (int i = 0; i < 15; ++i) F0[i] = b32_red_si(f[i], p, pinv);
    if (u_nondegen(F0, p, pinv)) {
        memcpy(fr, F0, 15 * sizeof(uint32_t));
        return;
    }
    /* Primary: the precomputed random-substitution family -- one packed
     * 15x15 matvec + check per attempt, no per-attempt randomness at all.
     * Generic matrices pin nothing, so each attempt succeeds with
     * probability 1 - O(1/p) independent of the curve. */
    for (int k = 0; k < SPQHW_NORM_K; ++k) {
        uint32_t G[15];
#if SPQ_U_AVX512
        u_apply_mat(G, UC.Tpair[k], F0);
#else
        u_apply_mat_plain(G, UC.Tmat[k], F0);
#endif
        if (u_nondegen(G, p, pinv)) {
            memcpy(fr, G, sizeof G);
            return;
        }
    }
    uint64_t st = 0xC0FFEEC0DEDABA77ULL;
    /* Tail (rarely reached): shear attempts with fresh randomness.  The
     * cheap lower-triangular triple covers almost anything; a lower family
     * alone however PINS the substituted z^4 coefficient to an original
     * vertex value, so a smooth curve whose three vertex coefficients all
     * vanish (e.g. the Klein quartic) would never normalize that way.
     * Attempts >= 12 therefore prepend two UPPER shears (x += de z,
     * y += ep z): N^+ N^- x permutations covers every Bruhat cell. */
    for (int attempt = 0; attempt < 48; ++attempt) {
        uint32_t G[15];
        int s = attempt % 6;
        for (int q = 0; q < 15; ++q) G[q] = F0[UT.perm15[s][q]];
        if (attempt >= 12) {
            uint32_t de = (uint32_t)(u_rng_next(&st) % p);
            uint32_t ep = (uint32_t)(u_rng_next(&st) % p);
            u_shear(G, 0, 2, de, p, pinv);   /* x += de z */
            u_shear(G, 1, 2, ep, p, pinv);   /* y += ep z */
        }
        uint32_t al = (uint32_t)(u_rng_next(&st) % p);
        uint32_t be = (uint32_t)(u_rng_next(&st) % p);
        uint32_t ga = (uint32_t)(u_rng_next(&st) % p);
        u_shear(G, 1, 0, al, p, pinv);   /* y += al x */
        u_shear(G, 2, 0, be, p, pinv);   /* z += be x */
        u_shear(G, 2, 1, ga, p, pinv);   /* z += ga y */
        if (u_nondegen(G, p, pinv)) {
            memcpy(fr, G, sizeof G);
            return;
        }
    }
    spq_normalize_u32(fr, f, p, pinv);
}

/* ---------------- small mod-p linear algebra ---------------- */

/* 8x8 inverse + determinant via Gauss-Jordan on [A | I].  Returns 0 if
 * singular.  det_out gets det(A).  Uses the ctx inverse table.  Rows of the
 * augmented 8x16 system live in 16-lane u16 vectors (values < p < 128,
 * pivot-scaled products < p^2 < 2^16, one 16-bit Barrett per row op). */
static int u_inv8(uint32_t AI[64], uint32_t *det_out, uint32_t A[64],
                  uint32_t p, uint64_t pinv) {
#if SPQ_U_AVX512
    uint16_t B[8][16] __attribute__((aligned(32)));
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) B[i][j] = (uint16_t)A[i * 8 + j];
        for (int j = 0; j < 8; ++j) B[i][8 + j] = (i == j);
    }
    __m256i pv  = _mm256_set1_epi16((short)p);
    __m256i mag = _mm256_set1_epi16((short)(0x10000u / p));
    uint32_t det = 1;
    for (int c = 0; c < 8; ++c) {
        int piv = -1;
        for (int r = c; r < 8; ++r) if (B[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) {
            __m256i t = _mm256_load_si256((const __m256i*)B[c]);
            _mm256_store_si256((__m256i*)B[c], _mm256_load_si256((const __m256i*)B[piv]));
            _mm256_store_si256((__m256i*)B[piv], t);
            det = b32_neg(det, p);
        }
        det = b32_mul(det, B[c][c], p, pinv);
        uint32_t iv = UC.inv[B[c][c]];
        __m256i rowc = _mm256_load_si256((const __m256i*)B[c]);
        __m256i m = _mm256_mullo_epi16(_mm256_set1_epi16((short)iv), rowc);
        __m256i q = _mm256_mulhi_epu16(m, mag);
        m = _mm256_sub_epi16(m, _mm256_mullo_epi16(q, pv));
        m = _mm256_min_epu16(m, _mm256_sub_epi16(m, pv));
        _mm256_store_si256((__m256i*)B[c], m);
        rowc = m;
        for (int r = 0; r < 8; ++r) {
            if (r == c) continue;
            uint32_t fmul = B[r][c];
            if (!fmul) continue;
            __m256i rr = _mm256_load_si256((const __m256i*)B[r]);
            __m256i pr = _mm256_mullo_epi16(_mm256_set1_epi16((short)fmul), rowc);
            __m256i qq = _mm256_mulhi_epu16(pr, mag);
            pr = _mm256_sub_epi16(pr, _mm256_mullo_epi16(qq, pv));
            pr = _mm256_min_epu16(pr, _mm256_sub_epi16(pr, pv));
            __m256i d = _mm256_sub_epi16(rr, pr);
            d = _mm256_min_epu16(d, _mm256_add_epi16(d, pv));
            _mm256_store_si256((__m256i*)B[r], d);
        }
    }
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) AI[i * 8 + j] = B[i][8 + j];
    *det_out = det;
    return 1;
#else
    uint32_t B[8][16];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) B[i][j] = A[i * 8 + j];
        for (int j = 0; j < 8; ++j) B[i][8 + j] = (i == j);
    }
    uint32_t det = 1;
    for (int c = 0; c < 8; ++c) {
        int piv = -1;
        for (int r = c; r < 8; ++r) if (B[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) {
            for (int j = 0; j < 16; ++j) {
                uint32_t tmp = B[c][j]; B[c][j] = B[piv][j]; B[piv][j] = tmp;
            }
            det = b32_neg(det, p);
        }
        det = b32_mul(det, B[c][c], p, pinv);
        uint32_t iv = UC.inv[B[c][c]];
        for (int j = 0; j < 16; ++j) B[c][j] = b32_mul(B[c][j], iv, p, pinv);
        for (int r = 0; r < 8; ++r) {
            if (r == c) continue;
            uint32_t fmul = B[r][c];
            if (!fmul) continue;
            for (int j = c; j < 16; ++j) {
                uint32_t prod = b32_mul(fmul, B[c][j], p, pinv);
                B[r][j] = b32_sub(B[r][j], prod, p);
            }
        }
    }
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) AI[i * 8 + j] = B[i][8 + j];
    *det_out = det;
    return 1;
#endif
}

/* ---------------- Q-power block via polynomial powmod ----------------
 *
 * We need column 0 of Q^(p-1) and Q^(2p-1) where Q is the 8x8 "first row
 * -g[1..8]/g0, subdiagonal 1" matrix of g = h^2.  Q^T is multiplication by
 * y^{-1} on F_p[y]/(ghat), ghat = sum_i g_i y^i, giving
 *     Q^n[j][0] = coeff_0( y^j * V mod ghat ),
 *     V = rev_7( z^(n+7) mod gvee ),   gvee(z) = z^8 ghat(1/z),
 * validated against the matrix powers (scratchpad qpow_test).
 */

/* r = a*b mod G, G monic deg 8 (lower coeffs G[0..7]); a,b deg <= 7 */
static void u_mulmod8(uint32_t r[8], uint32_t a[8], uint32_t b[8],
                      uint32_t G[8], uint32_t p, uint64_t pinv) {
    uint32_t tr[15];
#if SPQ_U_AVX512
    /* schoolbook via shifted u16 loads: lane k of (b << i lanes) = b[k-i];
     * accumulate in two 4-term halves (4 p^2 < 2^16 for p <= 127) */
    uint16_t buf[40] __attribute__((aligned(64)));
    memset(buf, 0, sizeof buf);
    for (int i = 0; i < 8; ++i) buf[8 + i] = (uint16_t)b[i];
    __m512i pv  = _mm512_set1_epi16((short)p);
    __m512i mag = _mm512_set1_epi16((short)(0x10000u / p));
    __m512i tot = _mm512_setzero_si512();
    for (int half = 0; half < 2; ++half) {
        __m512i acc = _mm512_setzero_si512();
        for (int i = 4 * half; i < 4 * half + 4; ++i) {
            __m512i bv = _mm512_loadu_si512((const void*)&buf[8 - i]);
            acc = _mm512_add_epi16(acc,
                      _mm512_mullo_epi16(_mm512_set1_epi16((short)a[i]), bv));
        }
        __m512i q = _mm512_mulhi_epu16(acc, mag);
        acc = _mm512_sub_epi16(acc, _mm512_mullo_epi16(q, pv));
        acc = _mm512_min_epu16(acc, _mm512_sub_epi16(acc, pv));
        tot = _mm512_add_epi16(tot, acc);
    }
    tot = _mm512_min_epu16(tot, _mm512_sub_epi16(tot, pv));
    uint16_t tv[32] __attribute__((aligned(64)));
    _mm512_store_si512((void*)tv, tot);
    for (int k = 0; k < 15; ++k) tr[k] = tv[k];
#else
    uint64_t t[15];
    memset(t, 0, sizeof t);
    for (int i = 0; i < 8; ++i) {
        if (!a[i]) continue;
        uint64_t ai = a[i];
        for (int j = 0; j < 8; ++j) t[i + j] += ai * b[j];
    }
    /* t entries < 8 p^2 < 2^18; reduce top down */
    for (int k = 0; k < 15; ++k) tr[k] = b32_red(t[k], p, pinv);
#endif
    for (int k = 14; k >= 8; --k) {
        uint32_t c = tr[k];
        if (!c) continue;
        tr[k] = 0;
        for (int i = 0; i < 8; ++i) {
            uint32_t v = b32_mul(c, G[i], p, pinv);
            tr[k - 8 + i] = b32_sub(tr[k - 8 + i], v, p);
        }
    }
    memcpy(r, tr, 8 * sizeof(uint32_t));
}

/* ---- deg-4 arithmetic for the h^2-Hensel route ----
 *
 * G = gvee_monic factors as H^2 with H = rev(h)/h[0] monic squarefree, so
 * z^p mod G comes from the 4x cheaper  r = z^p mod H  plus a derivative lift:
 * (z^p)' = 0 in F_p, so writing z^p = r + H s (mod H^2) and differentiating,
 *   s = -r' * (H')^{-1} (mod H),
 * where H' is invertible mod H (H squarefree).  We get s by solving the 4x4
 * linear system (mult-by-H' mod H) s = -r'.
 */

/* r = a*b mod H (monic deg 4, lower coeffs H[0..3]); a,b deg <= 3 */
static void u_mulmod4(uint32_t r[4], uint32_t a[4], uint32_t b[4],
                      uint32_t H[4], uint32_t p, uint64_t pinv) {
    uint32_t t[7];
    for (int k = 0; k < 7; ++k) {
        uint32_t acc = 0;
        for (int i = (k > 3 ? k - 3 : 0); i <= (k < 4 ? k : 3); ++i)
            acc += a[i] * b[k - i];        /* <= 4 p^2 < 2^16 */
        t[k] = u_red32(acc);
    }
    for (int k = 6; k >= 4; --k) {
        uint32_t c = t[k];
        if (!c) continue;
        for (int i = 0; i < 4; ++i)
            t[k - 4 + i] = b32_sub(t[k - 4 + i], b32_mul(c, H[i], p, pinv), p);
    }
    memcpy(r, t, 4 * sizeof(uint32_t));
}

/* r = z*r mod H (monic deg 4), in place */
static inline void u_zshift4(uint32_t r[4], uint32_t H[4],
                             uint32_t p, uint64_t pinv) {
    uint32_t c = r[3];
    r[3] = b32_sub(r[2], b32_mul(c, H[3], p, pinv), p);
    r[2] = b32_sub(r[1], b32_mul(c, H[2], p, pinv), p);
    r[1] = b32_sub(r[0], b32_mul(c, H[1], p, pinv), p);
    r[0] = b32_neg(b32_mul(c, H[0], p, pinv), p);
}

/* r = z*r mod G (monic deg 8), in place */
static inline void u_zshift8(uint32_t r[8], uint32_t G[8],
                             uint32_t p, uint64_t pinv) {
    uint32_t c = r[7];
    for (int i = 7; i >= 1; --i)
        r[i] = b32_sub(r[i - 1], b32_mul(c, G[i], p, pinv), p);
    r[0] = b32_neg(b32_mul(c, G[0], p, pinv), p);
}

/* r = z^p mod H (monic deg 4), MSB-first square-and-multiply */
static void u_zpow4_p(uint32_t r[4], uint32_t pexp, uint32_t H[4],
                      uint32_t p, uint64_t pinv) {
    int msb = 31 - __builtin_clz(pexp);
    r[0] = 0; r[1] = 1; r[2] = 0; r[3] = 0;      /* z */
    for (int b = msb - 1; b >= 0; --b) {
        u_mulmod4(r, r, r, H, p, pinv);
        if ((pexp >> b) & 1) u_zshift4(r, H, p, pinv);
    }
}

/* solve (mult-by-Hp mod H) s = rhs over F_p; 4x4 Gauss-Jordan with the
 * ctx inverse table.  Cannot be singular for squarefree H (Hp = H'). */
static int u_solve4(uint32_t s[4], uint32_t Hp[4], uint32_t rhs[4],
                    uint32_t H[4], uint32_t p, uint64_t pinv) {
    /* columns of the operator: z^k * Hp mod H */
    uint32_t B[4][5], col[4];
    memcpy(col, Hp, sizeof col);
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < 4; ++i) B[i][k] = col[i];
        if (k < 3) u_zshift4(col, H, p, pinv);
    }
    for (int i = 0; i < 4; ++i) B[i][4] = rhs[i];
    for (int c = 0; c < 4; ++c) {
        int piv = -1;
        for (int r = c; r < 4; ++r) if (B[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c)
            for (int j = c; j < 5; ++j) {
                uint32_t tmp = B[c][j]; B[c][j] = B[piv][j]; B[piv][j] = tmp;
            }
        uint32_t iv = UC.inv[B[c][c]];
        for (int j = c; j < 5; ++j) B[c][j] = b32_mul(B[c][j], iv, p, pinv);
        for (int r = 0; r < 4; ++r) {
            if (r == c || !B[r][c]) continue;
            uint32_t fm = B[r][c];
            for (int j = c; j < 5; ++j)
                B[r][j] = b32_sub(B[r][j], b32_mul(fm, B[c][j], p, pinv), p);
        }
    }
    for (int i = 0; i < 4; ++i) s[i] = B[i][4];
    return 1;
}

/* X = z^p mod H^2 (monic deg-8 coeffs of H^2 NOT needed -- output via r + H*s) */
static int u_zpow_hensel(uint32_t X[8], uint32_t H[4], uint32_t pexp,
                         uint32_t p, uint64_t pinv) {
    uint32_t r[4];
    u_zpow4_p(r, pexp, H, p, pinv);
    /* rhs = -r' */
    uint32_t rhs[4];
    rhs[0] = b32_neg(r[1], p);
    rhs[1] = b32_neg(u_red32(2 * r[2]), p);
    rhs[2] = b32_neg(u_red32(3 * r[3]), p);
    rhs[3] = 0;
    /* Hp = H' = [H1, 2 H2, 3 H3, 4] */
    uint32_t Hp[4];
    Hp[0] = H[1];
    Hp[1] = u_red32(2 * H[2]);
    Hp[2] = u_red32(3 * H[3]);
    Hp[3] = u_red32(4);
    uint32_t s[4];
    if (!u_solve4(s, Hp, rhs, H, p, pinv)) return 0;
    /* X = r + H*s with H monic deg 4: X[i] = r[i] + sum_{j<=3} H[j] s[i-j] + s[i-4] */
    for (int i = 0; i < 8; ++i) {
        uint32_t acc = (i < 4) ? r[i] : 0;
        if (i >= 4) acc = b32_add(acc, s[i - 4], p);   /* the monic z^4 term */
        for (int j = 0; j <= 3; ++j) {
            int k = i - j;
            if (k < 0 || k > 3) continue;
            acc = b32_add(acc, b32_mul(H[j], s[k], p, pinv), p);
        }
        X[i] = acc;
    }
    return 1;
}

/* col[j] = Q^n[j][0] for j = 0..7, from W = z^(n+7) mod gvee_monic:
 * V = rev(W); col[j] = V[0], V <- y*V mod ghat (pivot on lead g8). */
static void u_qcol_from_w(uint32_t col[8], uint32_t W[8], uint32_t g[9],
                          uint32_t p, uint64_t pinv) {
    uint32_t V[8];
    for (int i = 0; i < 8; ++i) V[i] = W[7 - i];
    uint32_t g8i = UC.inv[g[8]];
    for (int j = 0; j < 8; ++j) {
        col[j] = V[0];
        if (j == 7) break;
        uint32_t c8 = b32_mul(V[7], g8i, p, pinv);
        uint32_t Vn[8];
        Vn[0] = b32_neg(b32_mul(c8, g[0], p, pinv), p);
        for (int i = 1; i < 8; ++i)
            Vn[i] = b32_sub(V[i - 1], b32_mul(c8, g[i], p, pinv), p);
        memcpy(V, Vn, sizeof V);
    }
}

/* g = h^2 (deg 8) from the edge quartic h[0..4]; returns 0 if g[0] == 0 */
static int u_gsq(uint32_t g[9], const uint32_t h[5], uint32_t p, uint64_t pinv) {
    uint64_t t[9] = {0};
    for (int i = 0; i <= 4; ++i)
        for (int j = 0; j <= 4; ++j) t[i + j] += (uint64_t)h[i] * h[j];
    for (int k = 0; k <= 8; ++k) g[k] = b32_red(t[k], p, pinv);
    return g[0] != 0;
}

/* Compute cols_pm1[j] = Q^(p-1)[j][0] (and if col_2pm1 non-NULL, also
 * Q^(2p-1)[j][0]) for the Q of g = h^2.  Needs g[0], g[8] nonzero.
 * Uses the h^2-Hensel route: G = gvee_monic = H^2 with H = rev(h)/h[0], so
 * z^p mod G comes from a deg-4 powmod + derivative lift; the remaining
 * exponent offsets are z-shifts and one deg-8 squaring. */
static int u_qpow_cols(uint32_t col_pm1[8], uint32_t col_2pm1[8],
                       const uint32_t h[5], uint32_t p, uint64_t pinv) {
    uint32_t g[9];
    if (!u_gsq(g, h, p, pinv)) return 0;
    if (!g[8]) return 0;
    /* gvee monic: gvee(z) = sum g[8-i] z^i, lead g[0]; divide by g[0] */
    uint32_t G[8], g0i = UC.inv[g[0]];
    for (int i = 0; i < 8; ++i) G[i] = b32_mul(g[8 - i], g0i, p, pinv);
    /* H = rev(h)/h[0] (monic deg 4, squarefree; G = H^2) */
    uint32_t h0i = UC.inv[h[0]];
    uint32_t H[4];
    for (int i = 0; i < 4; ++i) H[i] = b32_mul(h[4 - i], h0i, p, pinv);
    uint32_t X[8];
    if (!u_zpow_hensel(X, H, p, p, pinv)) return 0;      /* X = z^p mod G */
    if (col_2pm1) {
        /* T = z^(p+3); W1 = T*z^3 = z^(p+6); W2 = T^2 = z^(2p+6) */
        uint32_t W[8];
        for (int k = 0; k < 3; ++k) u_zshift8(X, G, p, pinv);   /* X = z^(p+3) */
        memcpy(W, X, sizeof W);
        for (int k = 0; k < 3; ++k) u_zshift8(W, G, p, pinv);   /* W = z^(p+6) */
        u_qcol_from_w(col_pm1, W, g, p, pinv);
        u_mulmod8(W, X, X, G, p, pinv);                         /* z^(2p+6) */
        u_qcol_from_w(col_2pm1, W, g, p, pinv);
    } else {
        for (int k = 0; k < 6; ++k) u_zshift8(X, G, p, pinv);   /* z^(p+6) */
        u_qcol_from_w(col_pm1, X, g, p, pinv);
    }
    return 1;
}

/* ---------------- tau ingredients for one orientation ---------------- */

typedef struct {
    uint32_t detA;
    uint16_t R0[7][32] __attribute__((aligned(64)));   /* dense T0 rows, lanes 0..21 */
    uint16_t R1[7][32] __attribute__((aligned(64)));   /* dense T1 rows */
} u_tau_t;

/* Build the dense tau rows + detA for curve F (i=0, j=1 orientation). */
static int u_build_tau(u_tau_t *T, uint32_t F[15], uint32_t p, uint64_t pinv) {
    uint32_t A[64];
    /* MJ = [Mc | Mi | Mk] fused, 8 x 66 in u16 (zero padded to 96) */
    uint16_t MJ[8][96] __attribute__((aligned(64)));
    memset(A, 0, sizeof A);
    memset(MJ, 0, sizeof MJ);

    for (int a = 0; a < 4; ++a) {
        for (int ti = 0; ti < 15; ++ti) {
            uint32_t ft = F[ti];
            if (!ft) continue;
            int t0 = u_mono_d4[ti][0], t2 = u_mono_d4[ti][2];
            if (t0 == 0) {
                int gc = UT.gcA[a][ti];
                A[(2*a) * 8 + gc] = b32_add(A[(2*a)*8 + gc], ft, p);
                if (t2) {
                    uint32_t v = u_red32((uint32_t)t2 * ft);
                    A[(2*a+1)*8 + gc] = b32_add(A[(2*a+1)*8 + gc], v, p);
                }
            } else {
                int gc = UT.gcM[a][ti];
                /* Mc[2a] += (-t0 - 1) ft ; Mi[2a] += -ft */
                uint32_t v = b32_neg(u_red32((uint32_t)(t0 + 1) * ft), p);
                MJ[2*a][gc]      = b32_add(MJ[2*a][gc], v, p);
                MJ[2*a][22 + gc] = b32_sub(MJ[2*a][22 + gc], ft, p);
                /* Mc[2a+1] += (-a*t0 - t2) ft ; Mi[2a+1] += -t2 ft ;
                 * Mk[2a+1] += t0 ft */
                v = b32_neg(u_red32((uint32_t)(a * t0 + t2) * ft), p);
                MJ[2*a+1][gc]      = b32_add(MJ[2*a+1][gc], v, p);
                if (t2) {
                    v = b32_neg(u_red32((uint32_t)t2 * ft), p);
                    MJ[2*a+1][22 + gc] = b32_add(MJ[2*a+1][22 + gc], v, p);
                }
                v = u_red32((uint32_t)t0 * ft);
                MJ[2*a+1][44 + gc] = b32_add(MJ[2*a+1][44 + gc], v, p);
            }
        }
    }

    uint32_t Ainv[64], detA;
    if (!u_inv8(Ainv, &detA, A, p, pinv)) return 0;
    T->detA = detA;

    /* BJ = (detA * Ainv) * MJ : 8x8 x 8x66; 8-term u16 dots < 8 p^2 < 2^16 */
    uint16_t adj16[64];
    for (int q = 0; q < 64; ++q)
        adj16[q] = (uint16_t)b32_mul(detA, Ainv[q], p, pinv);
    uint16_t BJ[8][96] __attribute__((aligned(64)));
#if SPQ_U_AVX512
    {
        __m512i pv  = _mm512_set1_epi16((short)p);
        __m512i mag = _mm512_set1_epi16((short)(0x10000u / p));
        /* accumulate in two 4-term halves: 4 p^2 < 2^16 for p <= 127;
         * 3 blocks of 32 lanes cover all 66 used columns */
        for (int i = 0; i < 8; ++i) {
            for (int blk = 0; blk < 3; ++blk) {
                __m512i r = _mm512_setzero_si512();
                for (int half = 0; half < 2; ++half) {
                    __m512i acc = _mm512_setzero_si512();
                    for (int k = 4 * half; k < 4 * half + 4; ++k) {
                        __m512i b = _mm512_set1_epi16((short)adj16[i * 8 + k]);
                        acc = _mm512_add_epi16(acc, _mm512_mullo_epi16(b,
                                  _mm512_load_si512((const void*)&MJ[k][32 * blk])));
                    }
                    /* Barrett 16: x < 2^16 -> x mod p, then fold into r */
                    __m512i q = _mm512_mulhi_epu16(acc, mag);
                    acc = _mm512_sub_epi16(acc, _mm512_mullo_epi16(q, pv));
                    acc = _mm512_min_epu16(acc, _mm512_sub_epi16(acc, pv));
                    r = _mm512_add_epi16(r, acc);
                }
                r = _mm512_min_epu16(r, _mm512_sub_epi16(r, pv));
                _mm512_store_si512((void*)&BJ[i][32 * blk], r);
            }
        }
    }
#else
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 66; ++j) {
            uint32_t acc = 0;
            for (int k = 0; k < 8; ++k)
                acc += (uint32_t)adj16[i * 8 + k] * MJ[k][j];
            BJ[i][j] = (uint16_t)u_red32(acc);
        }
    }
#endif

    /* dense rows: dst t_coord = 21 + r reads B_row = r; walk fixes v_k = -1:
     * T0 = Bc - Bk, T1 = Bi. */
    memset(T->R0, 0, sizeof T->R0);
    memset(T->R1, 0, sizeof T->R1);
    for (int r = 0; r < 7; ++r) {
        for (int j = 0; j < 22; ++j) {
            T->R0[r][j] = (uint16_t)b32_sub(BJ[r][j], BJ[r][44 + j], p);
            T->R1[r][j] = BJ[r][22 + j];
        }
    }
    return 1;
}

/* ---------------- the sparse sweeps ---------------- */

#if SPQ_U_AVX512

/* Sum the 16 u32 lanes of each of P[0..6] (P[7] = zero), Barrett-reduce all
 * seven, and store them as u16 at dst[0..6] (the contiguous dense-row block
 * v[21..27]).  Unpack/shuffle transpose-add network: ~2x cheaper than seven
 * reduce_add_epi32 + scalar-Barrett chains. */
static inline void u_hsum7_store(__m512i P[8], uint16_t *dst,
                                 uint32_t p, uint32_t m32) {
    __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(P[0], P[1]),
                                   _mm512_unpackhi_epi32(P[0], P[1]));
    __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(P[2], P[3]),
                                   _mm512_unpackhi_epi32(P[2], P[3]));
    __m512i s45 = _mm512_add_epi32(_mm512_unpacklo_epi32(P[4], P[5]),
                                   _mm512_unpackhi_epi32(P[4], P[5]));
    __m512i s67 = _mm512_add_epi32(_mm512_unpacklo_epi32(P[6], P[7]),
                                   _mm512_unpackhi_epi32(P[6], P[7]));
    __m512i s0123 = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23),
                                     _mm512_unpackhi_epi64(s01, s23));
    __m512i s4567 = _mm512_add_epi32(_mm512_unpacklo_epi64(s45, s67),
                                     _mm512_unpackhi_epi64(s45, s67));
    /* fold the four 128-bit chunks of each */
    s0123 = _mm512_add_epi32(s0123,
                _mm512_shuffle_i32x4(s0123, s0123, _MM_SHUFFLE(1, 0, 3, 2)));
    s0123 = _mm512_add_epi32(s0123,
                _mm512_shuffle_i32x4(s0123, s0123, _MM_SHUFFLE(2, 3, 0, 1)));
    s4567 = _mm512_add_epi32(s4567,
                _mm512_shuffle_i32x4(s4567, s4567, _MM_SHUFFLE(1, 0, 3, 2)));
    s4567 = _mm512_add_epi32(s4567,
                _mm512_shuffle_i32x4(s4567, s4567, _MM_SHUFFLE(2, 3, 0, 1)));
    /* [S0..S7] as 8 u64 lanes, Barrett, pack to u16, store 7 */
    __m256i sums8 = _mm256_set_m128i(_mm512_castsi512_si128(s4567),
                                     _mm512_castsi512_si128(s0123));
    __m512i x = _mm512_cvtepu32_epi64(sums8);
    __m512i m32v = _mm512_set1_epi64((long long)m32);
    __m512i pv64 = _mm512_set1_epi64((long long)p);
    __m512i q = _mm512_srli_epi64(_mm512_mul_epu32(x, m32v), 32);
    __m512i r = _mm512_sub_epi64(x, _mm512_mul_epu32(q, pv64));
    r = _mm512_min_epu64(r, _mm512_sub_epi64(r, pv64));
    __m128i w16 = _mm512_cvtepi64_epi16(r);
    _mm_mask_storeu_epi16((void*)dst, 0x7F, w16);
}

/* lane-index vectors for the two vpermw gathers */
static __m512i u_dc_perm(void) {
    uint16_t idx[32];
    for (int l = 0; l < 32; ++l) idx[l] = (l < 22) ? UT.dense_col[l] : 31;
    return _mm512_loadu_si512((const void*)idx);
}
static __m512i u_ss_perm(void) {
    uint16_t idx[32];
    for (int l = 0; l < 32; ++l) idx[l] = (l < 21) ? UT.sing_src[l] : 31;
    return _mm512_loadu_si512((const void*)idx);
}

/* Double sweep: iterate v1 and v3 through the same tau chain, sharing the
 * incremental R/s maintenance.  v arrays are u16[32] (lanes 28..31 zero). */
static void u_sweep2(uint16_t v1[32], uint16_t v3[32], u_tau_t *T,
                     uint32_t p, uint64_t pinv) {
    __m512i R[7], RI[7];
    for (int r = 0; r < 7; ++r) {
        R[r]  = _mm512_load_si512((const void*)T->R0[r]);
        RI[r] = _mm512_load_si512((const void*)T->R1[r]);
    }
    __m512i pv  = _mm512_set1_epi16((short)p);
    __m512i mag = _mm512_set1_epi16((short)(0x10000u / p));
    __m512i DC = u_dc_perm(), SS = u_ss_perm();
    uint32_t s = T->detA;
    for (uint32_t t = 0; t < p - 1; ++t) {
        __m512i z1 = _mm512_load_si512((const void*)v1);
        __m512i z3 = _mm512_load_si512((const void*)v3);
        __m512i vp1 = _mm512_permutexvar_epi16(DC, z1);
        __m512i vp3 = _mm512_permutexvar_epi16(DC, z3);
        __m512i sg1 = _mm512_permutexvar_epi16(SS, z1);
        __m512i sg3 = _mm512_permutexvar_epi16(SS, z3);
        /* singleton rows: w[0..20] = s * v[src] mod p */
        __m512i sb = _mm512_set1_epi16((short)s);
        __m512i m1 = _mm512_mullo_epi16(sb, sg1);
        __m512i q1 = _mm512_mulhi_epu16(m1, mag);
        m1 = _mm512_sub_epi16(m1, _mm512_mullo_epi16(q1, pv));
        m1 = _mm512_min_epu16(m1, _mm512_sub_epi16(m1, pv));
        __m512i m3 = _mm512_mullo_epi16(sb, sg3);
        __m512i q3 = _mm512_mulhi_epu16(m3, mag);
        m3 = _mm512_sub_epi16(m3, _mm512_mullo_epi16(q3, pv));
        m3 = _mm512_min_epu16(m3, _mm512_sub_epi16(m3, pv));
        _mm512_mask_storeu_epi16((void*)v1, 0x001FFFFF, m1);
        _mm512_mask_storeu_epi16((void*)v3, 0x001FFFFF, m3);
        /* dense rows: w[21+r] = <R[r], vp>, transpose-add hsum network */
        __m512i P1[8], P3[8];
        for (int r = 0; r < 7; ++r) {
            P1[r] = _mm512_madd_epi16(R[r], vp1);
            P3[r] = _mm512_madd_epi16(R[r], vp3);
        }
        P1[7] = _mm512_setzero_si512();
        P3[7] = _mm512_setzero_si512();
        u_hsum7_store(P1, v1 + 21, p, UC.m32);
        u_hsum7_store(P3, v3 + 21, p, UC.m32);
        /* R += RI, s += detA (mod p) */
        for (int r = 0; r < 7; ++r) {
            __m512i x = _mm512_add_epi16(R[r], RI[r]);
            R[r] = _mm512_min_epu16(x, _mm512_sub_epi16(x, pv));
        }
        s += T->detA;
        if (s >= p) s -= p;
    }
}

static void u_sweep1(uint16_t v[32], u_tau_t *T, uint32_t p, uint64_t pinv) {
    __m512i R[7], RI[7];
    for (int r = 0; r < 7; ++r) {
        R[r]  = _mm512_load_si512((const void*)T->R0[r]);
        RI[r] = _mm512_load_si512((const void*)T->R1[r]);
    }
    __m512i pv  = _mm512_set1_epi16((short)p);
    __m512i mag = _mm512_set1_epi16((short)(0x10000u / p));
    __m512i DC = u_dc_perm(), SS = u_ss_perm();
    uint32_t s = T->detA;
    for (uint32_t t = 0; t < p - 1; ++t) {
        __m512i z = _mm512_load_si512((const void*)v);
        __m512i vp = _mm512_permutexvar_epi16(DC, z);
        __m512i sg = _mm512_permutexvar_epi16(SS, z);
        __m512i sb = _mm512_set1_epi16((short)s);
        __m512i m = _mm512_mullo_epi16(sb, sg);
        __m512i q = _mm512_mulhi_epu16(m, mag);
        m = _mm512_sub_epi16(m, _mm512_mullo_epi16(q, pv));
        m = _mm512_min_epu16(m, _mm512_sub_epi16(m, pv));
        _mm512_mask_storeu_epi16((void*)v, 0x001FFFFF, m);
        __m512i P[8];
        for (int r = 0; r < 7; ++r) P[r] = _mm512_madd_epi16(R[r], vp);
        P[7] = _mm512_setzero_si512();
        u_hsum7_store(P, v + 21, p, UC.m32);
        for (int r = 0; r < 7; ++r) {
            __m512i x = _mm512_add_epi16(R[r], RI[r]);
            R[r] = _mm512_min_epu16(x, _mm512_sub_epi16(x, pv));
        }
        s += T->detA;
        if (s >= p) s -= p;
    }
}

#else /* scalar fallbacks */

static void u_sweep2(uint16_t v1[32], uint16_t v3[32], u_tau_t *T,
                     uint32_t p, uint64_t pinv) {
    uint16_t R[7][22];
    for (int r = 0; r < 7; ++r)
        for (int j = 0; j < 22; ++j) R[r][j] = T->R0[r][j];
    uint32_t s = T->detA;
    uint16_t w1[28], w3[28];
    for (uint32_t t = 0; t < p - 1; ++t) {
        for (int r = 0; r < 7; ++r) {
            uint32_t a1 = 0, a3 = 0;
            for (int j = 0; j < 22; ++j) {
                uint32_t c = R[r][j];
                int col = UT.dense_col[j];
                a1 += c * v1[col];
                a3 += c * v3[col];
            }
            w1[21 + r] = (uint16_t)u_red32(a1);
            w3[21 + r] = (uint16_t)u_red32(a3);
        }
        for (int q = 0; q < 21; ++q) {
            w1[q] = (uint16_t)u_red32(s * v1[UT.sing_src[q]]);
            w3[q] = (uint16_t)u_red32(s * v3[UT.sing_src[q]]);
        }
        memcpy(v1, w1, sizeof w1);
        memcpy(v3, w3, sizeof w3);
        for (int r = 0; r < 7; ++r)
            for (int j = 0; j < 22; ++j) {
                uint32_t x = (uint32_t)R[r][j] + T->R1[r][j];
                R[r][j] = (uint16_t)(x >= p ? x - p : x);
            }
        s += T->detA;
        if (s >= p) s -= p;
    }
    (void)pinv;
}

static void u_sweep1(uint16_t v[32], u_tau_t *T, uint32_t p, uint64_t pinv) {
    uint16_t R[7][22];
    for (int r = 0; r < 7; ++r)
        for (int j = 0; j < 22; ++j) R[r][j] = T->R0[r][j];
    uint32_t s = T->detA;
    uint16_t w[28];
    for (uint32_t t = 0; t < p - 1; ++t) {
        for (int r = 0; r < 7; ++r) {
            uint32_t acc = 0;
            for (int j = 0; j < 22; ++j)
                acc += (uint32_t)R[r][j] * v[UT.dense_col[j]];
            w[21 + r] = (uint16_t)u_red32(acc);
        }
        for (int q = 0; q < 21; ++q)
            w[q] = (uint16_t)u_red32(s * v[UT.sing_src[q]]);
        memcpy(v, w, sizeof w);
        for (int r = 0; r < 7; ++r)
            for (int j = 0; j < 22; ++j) {
                uint32_t x = (uint32_t)R[r][j] + T->R1[r][j];
                R[r][j] = (uint16_t)(x >= p ? x - p : x);
            }
        s += T->detA;
        if (s >= p) s -= p;
    }
    (void)pinv;
}

#endif

/* extraction: X[r] = sum_t F_t * v[pi_col[r][t]], r = 0(xy),1(y^2),2(yz) */
static void u_extract(uint32_t X[3], uint32_t F[15], uint16_t v[32],
                      uint32_t p, uint64_t pinv) {
    for (int r = 0; r < 3; ++r) {
        uint64_t acc = 0;
        for (int ti = 0; ti < 15; ++ti)
            acc += (uint64_t)F[ti] * v[UT.pi_col[r][ti]];
        X[r] = b32_red(acc, p, pinv);
    }
}

/* ====================================================================
 *  OPTIMIZED COMPRESSED PATH (impl 2: "5.16c with small-prime setup")
 *
 *  Same 16x16 M(t) sweep as spqmodplinear.c, but the per-curve setup is
 *  rebuilt for small p:
 *   - the 28x28 Gauss-Jordan inversion of S = [T; J] is replaced by ONE
 *     fused 18x46 RREF of [T | I_18]: in the pivot/nonpivot column split
 *     S = [[P, Q], [0, I]], so S^{-1} = [[P^{-1}, -P^{-1}Q], [0, I]], and
 *     the RREF delivers the pivots, P^{-1} (the augmented block) and
 *     P^{-1}Q (the nonpivot columns) simultaneously.
 *   - tau comes from the same lean u_build_tau (8x8 solve) as impl 3.
 *   - the Q-power block and normalization are shared with impl 3.
 *  The PI*tau*PSI matmul chain (the structural cost of compression) and
 *  the AVX-512 forward sweeps are as in the baseline.
 * ==================================================================== */

#define u_mono_d2 spqhw_mono_d2

/* C(rA x cB) = A(rA x cA) * B(cA x cB) mod p, u64 accumulation (all values
 * < p < 128 so even 28-term dots stay far below 2^64) */
static void c2_matmul(uint32_t *C, uint32_t *A, uint32_t *B,
                      int rA, int cA, int cB, uint32_t p, uint64_t pinv) {
    for (int i = 0; i < rA; ++i) {
        for (int j = 0; j < cB; ++j) {
            uint64_t acc = 0;
            for (int k = 0; k < cA; ++k)
                acc += (uint64_t)A[i * cA + k] * B[k * cB + j];
            C[i * cB + j] = b32_red(acc, p, pinv);
        }
    }
}

/* the optimized recurrence: M[16][16][3] (packed with the -(t+2)
 * substitution) and W = PI (16x28), from nondegenerate F. */
static int c2_recurrence(uint32_t M[16][16][3], uint32_t W[16][28],
                         uint32_t F[15], uint32_t p, uint64_t pinv) {
    /* ---- T (18 x 28) ---- */
    uint32_t T18[18 * 28];
    memset(T18, 0, sizeof T18);
    for (int i = 0; i < 3; ++i) {
        for (int u = 0; u < 6; ++u) {
            for (int ti = 0; ti < 15; ++ti) {
                int tei = u_mono_d4[ti][i];
                if (!tei || !F[ti]) continue;
                int jcol = u_idx_d6(u_mono_d2[u][0] + u_mono_d4[ti][0],
                                    u_mono_d2[u][1] + u_mono_d4[ti][1],
                                    u_mono_d2[u][2] + u_mono_d4[ti][2]);
                T18[(6 * i + u) * 28 + jcol] = u_red32((uint32_t)tei * F[ti]);
            }
        }
    }

    /* ---- fused RREF of [T | I18]: pivots + P^{-1} + P^{-1}Q ---- */
    uint32_t A46[18][46];
    for (int r = 0; r < 18; ++r) {
        for (int c = 0; c < 28; ++c) A46[r][c] = T18[r * 28 + c];
        for (int c = 0; c < 18; ++c) A46[r][28 + c] = (c == r);
    }
    int pivots[18], npiv = 0;
    for (int c = 0; c < 28 && npiv < 18; ++c) {
        int piv = -1;
        for (int r = npiv; r < 18; ++r) if (A46[r][c]) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != npiv)
            for (int j = 0; j < 46; ++j) {
                uint32_t tmp = A46[npiv][j]; A46[npiv][j] = A46[piv][j]; A46[piv][j] = tmp;
            }
        uint32_t iv = UC.inv[A46[npiv][c]];
        for (int j = c; j < 46; ++j)
            A46[npiv][j] = b32_mul(A46[npiv][j], iv, p, pinv);
        for (int r = 0; r < 18; ++r) {
            if (r == npiv) continue;
            uint32_t fm = A46[r][c];
            if (!fm) continue;
            for (int j = c; j < 46; ++j) {
                uint32_t prod = b32_mul(fm, A46[npiv][j], p, pinv);
                A46[r][j] = b32_sub(A46[r][j], prod, p);
            }
        }
        pivots[npiv++] = c;
    }
    if (npiv != 18) return 0;
    int piv_set[28] = {0};
    for (int i = 0; i < 18; ++i) piv_set[pivots[i]] = 1;
    int B6[10], nB6 = 0;
    for (int c = 0; c < 28; ++c) if (!piv_set[c]) B6[nB6++] = c;

    /* ---- Sadj = S^{-1} (28x28): rows = original window coords ---- */
    uint32_t Sadj[28 * 28];
    memset(Sadj, 0, sizeof Sadj);
    for (int i = 0; i < 18; ++i) {           /* pivot-coordinate rows */
        int u = pivots[i];
        for (int v = 0; v < 18; ++v) Sadj[u * 28 + v] = A46[i][28 + v];
        for (int b = 0; b < 10; ++b)
            Sadj[u * 28 + 18 + b] = b32_neg(A46[i][B6[b]], p);
    }
    for (int b = 0; b < 10; ++b)             /* B6-coordinate rows */
        Sadj[B6[b] * 28 + 18 + b] = 1;

    /* ---- PI (16 x 28) into W ---- */
    memset(W, 0, 16 * 28 * sizeof(uint32_t));
    for (int u = 0; u < 6; ++u)
        for (int ti = 0; ti < 15; ++ti) {
            if (!F[ti]) continue;
            int jcol = u_idx_d6(u_mono_d2[u][0] + u_mono_d4[ti][0],
                                u_mono_d2[u][1] + u_mono_d4[ti][1],
                                u_mono_d2[u][2] + u_mono_d4[ti][2]);
            W[u][jcol] = F[ti];
        }
    for (int b = 0; b < 10; ++b) W[6 + b][B6[b]] = 1;

    /* ---- PSI -> P0, P1 (28 x 16) ---- */
    uint32_t P0[28 * 16], P1[28 * 16];
    for (int u = 0; u < 28; ++u) {
        uint32_t cst[16] = {0}, v0[16] = {0}, v1[16] = {0}, v2[16] = {0};
        for (int t = 0; t < 6; ++t) {
            for (int ii = 0; ii < 3; ++ii) {
                uint32_t Sij = Sadj[u * 28 + 6 * ii + t];
                int te = u_mono_d2[t][ii];
                if (te && Sij) {
                    uint32_t v = u_red32((uint32_t)te * Sij);
                    cst[t] = b32_sub(cst[t], v, p);
                }
                if (ii == 0) v0[t] = Sij;
                else if (ii == 1) v1[t] = Sij;
                else v2[t] = Sij;
            }
        }
        for (int b = 0; b < 10; ++b)
            cst[6 + b] = b32_neg(Sadj[u * 28 + 18 + b], p);
        for (int q = 0; q < 16; ++q) {
            uint32_t x = b32_sub(cst[q], v1[q], p);
            P0[u * 16 + q] = b32_sub(x, v2[q], p);
            P1[u * 16 + q] = b32_sub(v0[q], v1[q], p);
        }
    }

    /* ---- tau (28x28 T0/T1) from the lean 8x8 build ---- */
    u_tau_t TB;
    if (!u_build_tau(&TB, F, p, pinv)) return 0;
    uint32_t T0[28 * 28], T1[28 * 28];
    memset(T0, 0, sizeof T0);
    memset(T1, 0, sizeof T1);
    for (int q = 0; q < 21; ++q) {
        T0[q * 28 + UT.sing_src[q]] = TB.detA;
        T1[q * 28 + UT.sing_src[q]] = TB.detA;
    }
    for (int r = 0; r < 7; ++r)
        for (int j = 0; j < 22; ++j) {
            T0[(21 + r) * 28 + UT.dense_col[j]] = TB.R0[r][j];
            T1[(21 + r) * 28 + UT.dense_col[j]] = TB.R1[r][j];
        }

    /* ---- M(t) = PI * tau(t) * PSI(t): matmul chain ---- */
    uint32_t PT0[16 * 28], PT1[16 * 28];
    c2_matmul(PT0, (uint32_t*)W, T0, 16, 28, 28, p, pinv);
    c2_matmul(PT1, (uint32_t*)W, T1, 16, 28, 28, p, pinv);
    uint32_t M0[16 * 16], M1[16 * 16], M2[16 * 16], tmp[16 * 16];
    c2_matmul(M0, PT0, P0, 16, 28, 16, p, pinv);
    c2_matmul(M2, PT1, P1, 16, 28, 16, p, pinv);
    c2_matmul(M1, PT0, P1, 16, 28, 16, p, pinv);
    c2_matmul(tmp, PT1, P0, 16, 28, 16, p, pinv);
    for (int q = 0; q < 16 * 16; ++q) M1[q] = b32_add(M1[q], tmp[q], p);

    /* ---- pack with M(t) := M_old(-(t+2)) ---- */
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            uint32_t m0 = M0[i * 16 + j], m1 = M1[i * 16 + j], m2 = M2[i * 16 + j];
            uint32_t two_m1 = b32_add(m1, m1, p);
            uint32_t four_m2 = b32_add(m2, m2, p);
            four_m2 = b32_add(four_m2, four_m2, p);
            uint32_t neg_m1 = m1 ? (p - m1) : 0;
            uint32_t n0 = b32_add(b32_sub(m0, two_m1, p), four_m2, p);
            uint32_t n1 = b32_add(neg_m1, four_m2, p);
            M[i][j][0] = n0;
            M[i][j][1] = n1;
            M[i][j][2] = m2;
        }
    }
    return 1;
}

/* forward sweeps, copied from spqmodplinear.c's AVX-512 kernels */
#if SPQ_U_AVX512
static void c2_fwd2(uint32_t X1[16], uint32_t X3[16], uint32_t M[16][16][3],
                    uint32_t p, uint64_t pinv) {
    __attribute__((aligned(64))) uint32_t M0_T[16][16];
    __attribute__((aligned(64))) uint32_t M1_T[16][16];
    __attribute__((aligned(64))) uint32_t M2_T[16][16];
    for (int s = 0; s < 16; ++s)
        for (int i = 0; i < 16; ++i) {
            uint32_t n0 = M[i][s][0], n1 = M[i][s][1], n2 = M[i][s][2];
            uint32_t two_n2 = b32_add(n2, n2, p);
            uint32_t three_n2 = b32_add(two_n2, n2, p);
            M0_T[s][i] = b32_add(b32_sub(n0, n1, p), n2, p);
            M1_T[s][i] = b32_sub(n1, three_n2, p);
            M2_T[s][i] = two_n2;
        }
    const __m512i p_vec = _mm512_set1_epi32((int32_t)p);
    const __m512i zero = _mm512_setzero_si512();
    for (uint32_t k = 0; k < p - 1; ++k) {
        __m512i a1e = zero, a1o = zero, a3e = zero, a3o = zero;
        for (int s = 0; s < 16; ++s) {
            __m512i m0 = _mm512_load_si512((const __m512i*)M0_T[s]);
            __m512i m1 = _mm512_load_si512((const __m512i*)M1_T[s]);
            __m512i m2 = _mm512_load_si512((const __m512i*)M2_T[s]);
            __m512i d0 = _mm512_sub_epi32(m0, m1);
            __mmask16 k0 = _mm512_cmplt_epi32_mask(d0, zero);
            d0 = _mm512_mask_add_epi32(d0, k0, d0, p_vec);
            __m512i d1 = _mm512_sub_epi32(m1, m2);
            __mmask16 k1 = _mm512_cmplt_epi32_mask(d1, zero);
            d1 = _mm512_mask_add_epi32(d1, k1, d1, p_vec);
            _mm512_store_si512((__m512i*)M0_T[s], d0);
            _mm512_store_si512((__m512i*)M1_T[s], d1);
            __m512i d0h = _mm512_srli_epi64(d0, 32);
            __m512i x1b = _mm512_set1_epi32((int32_t)X1[s]);
            a1e = _mm512_add_epi64(a1e, _mm512_mul_epu32(d0, x1b));
            a1o = _mm512_add_epi64(a1o, _mm512_mul_epu32(d0h, x1b));
            __m512i x3b = _mm512_set1_epi32((int32_t)X3[s]);
            a3e = _mm512_add_epi64(a3e, _mm512_mul_epu32(d0, x3b));
            a3o = _mm512_add_epi64(a3o, _mm512_mul_epu32(d0h, x3b));
        }
        __attribute__((aligned(64))) uint64_t e1[8], o1[8], e3[8], o3[8];
        _mm512_store_si512((__m512i*)e1, a1e);
        _mm512_store_si512((__m512i*)o1, a1o);
        _mm512_store_si512((__m512i*)e3, a3e);
        _mm512_store_si512((__m512i*)o3, a3o);
        for (int j = 0; j < 8; ++j) {
            X1[2*j]   = b32_red(e1[j], p, pinv);
            X1[2*j+1] = b32_red(o1[j], p, pinv);
            X3[2*j]   = b32_red(e3[j], p, pinv);
            X3[2*j+1] = b32_red(o3[j], p, pinv);
        }
    }
}
#else
static void c2_fwd2(uint32_t X1[16], uint32_t X3[16], uint32_t M[16][16][3],
                    uint32_t p, uint64_t pinv) {
    uint32_t M0[16][16], M1[16][16], M2[16][16];
    for (int i = 0; i < 16; ++i) for (int s = 0; s < 16; ++s) {
        uint32_t n0 = M[i][s][0], n1 = M[i][s][1], n2 = M[i][s][2];
        uint32_t two_n2 = b32_add(n2, n2, p);
        uint32_t three_n2 = b32_add(two_n2, n2, p);
        M0[i][s] = b32_add(b32_sub(n0, n1, p), n2, p);
        M1[i][s] = b32_sub(n1, three_n2, p);
        M2[i][s] = two_n2;
    }
    for (uint32_t k = 0; k < p - 1; ++k) {
        uint64_t Y1[16], Y3[16];
        for (int i = 0; i < 16; ++i) {
            uint64_t s1 = 0, s3 = 0;
            for (int s = 0; s < 16; ++s) {
                int32_t x0 = (int32_t)M0[i][s] - (int32_t)M1[i][s];
                if (x0 < 0) x0 += (int32_t)p;
                int32_t x1 = (int32_t)M1[i][s] - (int32_t)M2[i][s];
                if (x1 < 0) x1 += (int32_t)p;
                M0[i][s] = (uint32_t)x0;
                M1[i][s] = (uint32_t)x1;
                s1 += (uint64_t)(uint32_t)x0 * X1[s];
                s3 += (uint64_t)(uint32_t)x0 * X3[s];
            }
            Y1[i] = s1; Y3[i] = s3;
        }
        for (int i = 0; i < 16; ++i) {
            X1[i] = b32_red(Y1[i], p, pinv);
            X3[i] = b32_red(Y3[i], p, pinv);
        }
    }
}
#endif

#if SPQ_U_AVX512
static void c2_fwd1(uint32_t X[16], uint32_t M[16][16][3],
                    uint32_t p, uint64_t pinv) {
    __attribute__((aligned(64))) uint32_t M0_T[16][16];
    __attribute__((aligned(64))) uint32_t M1_T[16][16];
    __attribute__((aligned(64))) uint32_t M2_T[16][16];
    for (int s = 0; s < 16; ++s)
        for (int i = 0; i < 16; ++i) {
            uint32_t n0 = M[i][s][0], n1 = M[i][s][1], n2 = M[i][s][2];
            uint32_t two_n2 = b32_add(n2, n2, p);
            uint32_t three_n2 = b32_add(two_n2, n2, p);
            M0_T[s][i] = b32_add(b32_sub(n0, n1, p), n2, p);
            M1_T[s][i] = b32_sub(n1, three_n2, p);
            M2_T[s][i] = two_n2;
        }
    const __m512i p_vec = _mm512_set1_epi32((int32_t)p);
    const __m512i zero = _mm512_setzero_si512();
    for (uint32_t k = 0; k < p - 1; ++k) {
        __m512i ae = zero, ao = zero;
        for (int s = 0; s < 16; ++s) {
            __m512i m0 = _mm512_load_si512((const __m512i*)M0_T[s]);
            __m512i m1 = _mm512_load_si512((const __m512i*)M1_T[s]);
            __m512i m2 = _mm512_load_si512((const __m512i*)M2_T[s]);
            __m512i d0 = _mm512_sub_epi32(m0, m1);
            __mmask16 k0 = _mm512_cmplt_epi32_mask(d0, zero);
            d0 = _mm512_mask_add_epi32(d0, k0, d0, p_vec);
            __m512i d1 = _mm512_sub_epi32(m1, m2);
            __mmask16 k1 = _mm512_cmplt_epi32_mask(d1, zero);
            d1 = _mm512_mask_add_epi32(d1, k1, d1, p_vec);
            _mm512_store_si512((__m512i*)M0_T[s], d0);
            _mm512_store_si512((__m512i*)M1_T[s], d1);
            __m512i d0h = _mm512_srli_epi64(d0, 32);
            __m512i xb = _mm512_set1_epi32((int32_t)X[s]);
            ae = _mm512_add_epi64(ae, _mm512_mul_epu32(d0, xb));
            ao = _mm512_add_epi64(ao, _mm512_mul_epu32(d0h, xb));
        }
        __attribute__((aligned(64))) uint64_t ev[8], ov[8];
        _mm512_store_si512((__m512i*)ev, ae);
        _mm512_store_si512((__m512i*)ov, ao);
        for (int j = 0; j < 8; ++j) {
            X[2*j]   = b32_red(ev[j], p, pinv);
            X[2*j+1] = b32_red(ov[j], p, pinv);
        }
    }
}
#else
static void c2_fwd1(uint32_t X[16], uint32_t M[16][16][3],
                    uint32_t p, uint64_t pinv) {
    uint32_t dummy[16] = {0};
    c2_fwd2(X, dummy, M, p, pinv);
}
#endif

int hw_spq_matrix_c2(long w[9], long f[15], long p_in) {
    if (p_in <= 3 || p_in >= 128) return 0;
    uint32_t p = (uint32_t)p_in;
    u_ctx_init(p);
    uint64_t pinv = UC.pinv;
    spqhw_build_tables();

    uint32_t fr[15];
    uint64_t pt = UPROF_T();
    u_normalize(fr, f, p, pinv);
    UPROF_ADD(0, pt);

    uint32_t M[16][16][3], W16[16][28];
    pt = UPROF_T();
    int ok = c2_recurrence(M, W16, fr, p, pinv);
    UPROF_ADD(1, pt);
    if (!ok) return 0;

    uint32_t c400 = fr[0], c040 = fr[10], c031 = fr[11];
    if (c400 == 0 || c040 == 0) return 0;

    pt = UPROF_T();
    uint32_t h_a[5] = {fr[10], fr[11], fr[12], fr[13], fr[14]};
    uint32_t h_b[5] = {fr[ 0], fr[ 2], fr[ 5], fr[ 9], fr[14]};
    uint32_t qa_pm1[8], qa_2pm1[8], qb_pm1[8];
    if (!u_qpow_cols(qa_pm1, qa_2pm1, h_a, p, pinv)) return 0;
    if (!u_qpow_cols(qb_pm1, NULL, h_b, p, pinv)) return 0;
    UPROF_ADD(2, pt);

    uint32_t a1[28] = {0}, a3[28] = {0};
    uint32_t inv_c040 = UC.inv[c040];
    uint32_t inv_c040_2 = b32_mul(inv_c040, inv_c040, p, pinv);
    uint32_t inv_c400 = UC.inv[c400];
    for (int j = 0; j < 7; ++j) {
        uint32_t t1 = b32_mul(b32_mul(qa_pm1[j], c031, p, pinv), inv_c040_2, p, pinv);
        uint32_t t2 = b32_mul(qa_2pm1[j], inv_c040, p, pinv);
        a1[21 + j] = b32_add(t1, t2, p);
        a3[21 + j] = b32_mul(qa_pm1[j], inv_c040, p, pinv);
    }
    uint32_t Wa1[16], Wa3[16];
    for (int i = 0; i < 16; ++i) {
        uint64_t s1 = 0, s3 = 0;
        for (int c = 0; c < 28; ++c) {
            s1 += (uint64_t)W16[i][c] * a1[c];
            s3 += (uint64_t)W16[i][c] * a3[c];
        }
        Wa1[i] = b32_red(s1, p, pinv);
        Wa3[i] = b32_red(s3, p, pinv);
    }
    pt = UPROF_T();
    c2_fwd2(Wa1, Wa3, M, p, pinv);
    UPROF_ADD(4, pt);

    /* swapped curve for column 1 */
    static const int off_d4[5] = {10, 6, 3, 1, 0};
    uint32_t gsw[15];
    for (int i = 0; i < 15; ++i) {
        int a = u_mono_d4[i][0], b = u_mono_d4[i][1];
        gsw[i] = fr[off_d4[b] + (4 - a - b)];
    }
    uint32_t Mg[16][16][3], Wg16[16][28];
    pt = UPROF_T();
    ok = c2_recurrence(Mg, Wg16, gsw, p, pinv);
    UPROF_ADD(3, pt);
    if (!ok) return 0;
    uint32_t a3g[28] = {0};
    for (int j = 0; j < 7; ++j)
        a3g[21 + j] = b32_mul(qb_pm1[j], inv_c400, p, pinv);
    uint32_t Wag[16];
    for (int i = 0; i < 16; ++i) {
        uint64_t s = 0;
        for (int c = 0; c < 28; ++c) s += (uint64_t)Wg16[i][c] * a3g[c];
        Wag[i] = b32_red(s, p, pinv);
    }
    pt = UPROF_T();
    c2_fwd1(Wag, Mg, p, pinv);
    UPROF_ADD(5, pt);

    long Ap[3][3];
    Ap[0][0] = Wa1[4] ? (long)(p - Wa1[4]) : 0L;
    Ap[1][0] = Wa1[1] ? (long)(p - Wa1[1]) : 0L;
    Ap[2][0] = Wa1[3] ? (long)(p - Wa1[3]) : 0L;
    Ap[0][1] = Wag[4] ? (long)(p - Wag[4]) : 0L;
    Ap[1][1] = Wag[3] ? (long)(p - Wag[3]) : 0L;
    Ap[2][1] = Wag[1] ? (long)(p - Wag[1]) : 0L;
    Ap[0][2] = Wa3[4] ? (long)(p - Wa3[4]) : 0L;
    Ap[1][2] = Wa3[1] ? (long)(p - Wa3[1]) : 0L;
    Ap[2][2] = Wa3[3] ? (long)(p - Wa3[3]) : 0L;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) w[3 * i + j] = Ap[i][j];
    return 3;
}

/* ---------------- top level ---------------- */

int hw_spq_matrix_u(long w[9], long f[15], long p_in) {
    if (p_in <= 3 || p_in >= 128) return 0;
    uint32_t p = (uint32_t)p_in;
    u_ctx_init(p);
    uint64_t pinv = UC.pinv;
    spqhw_build_tables();

    uint32_t fr[15];
    uint64_t pt = UPROF_T();
    u_normalize(fr, f, p, pinv);
    UPROF_ADD(0, pt);

    u_tau_t Tf;
    pt = UPROF_T();
    int ok = u_build_tau(&Tf, fr, p, pinv);
    UPROF_ADD(1, pt);
    if (!ok) return 0;

    uint32_t c400 = fr[0], c040 = fr[10], c031 = fr[11];
    if (c400 == 0 || c040 == 0) return 0;

    /* Q-power block (initial-vector data) via polynomial powmod */
    pt = UPROF_T();
    uint32_t h_a[5] = {fr[10], fr[11], fr[12], fr[13], fr[14]};
    uint32_t h_b[5] = {fr[ 0], fr[ 2], fr[ 5], fr[ 9], fr[14]};
    uint32_t qa_pm1[8], qa_2pm1[8], qb_pm1[8];
    if (!u_qpow_cols(qa_pm1, qa_2pm1, h_a, p, pinv)) return 0;
    if (!u_qpow_cols(qb_pm1, NULL, h_b, p, pinv)) return 0;
    UPROF_ADD(2, pt);

    /* initial 28-vectors (u16[32], supported on the a=0 block 21+j) */
    pt = UPROF_T();
    uint16_t a1[32] __attribute__((aligned(64)));
    uint16_t a3[32] __attribute__((aligned(64)));
    uint16_t a3g[32] __attribute__((aligned(64)));
    memset(a1, 0, sizeof a1);
    memset(a3, 0, sizeof a3);
    memset(a3g, 0, sizeof a3g);
    uint32_t inv_c040   = UC.inv[c040];
    uint32_t inv_c040_2 = b32_mul(inv_c040, inv_c040, p, pinv);
    uint32_t inv_c400   = UC.inv[c400];
    for (int j = 0; j < 7; ++j) {
        uint32_t t1 = b32_mul(b32_mul(qa_pm1[j], c031, p, pinv), inv_c040_2, p, pinv);
        uint32_t t2 = b32_mul(qa_2pm1[j], inv_c040, p, pinv);
        a1[21 + j] = (uint16_t)b32_add(t1, t2, p);
        a3[21 + j] = (uint16_t)b32_mul(qa_pm1[j], inv_c040, p, pinv);
        a3g[21 + j] = (uint16_t)b32_mul(qb_pm1[j], inv_c400, p, pinv);
    }
    UPROF_ADD(6, pt);

    /* f sweeps (columns 0 and 2) */
    pt = UPROF_T();
    u_sweep2(a1, a3, &Tf, p, pinv);
    UPROF_ADD(4, pt);

    /* swapped curve for column 1 */
    static const int off_d4[5] = {10, 6, 3, 1, 0};
    uint32_t gsw[15];
    for (int i = 0; i < 15; ++i) {
        int a = u_mono_d4[i][0], b = u_mono_d4[i][1];
        gsw[i] = fr[off_d4[b] + (4 - a - b)];
    }
    u_tau_t Tg;
    pt = UPROF_T();
    ok = u_build_tau(&Tg, gsw, p, pinv);
    UPROF_ADD(3, pt);
    if (!ok) return 0;
    pt = UPROF_T();
    u_sweep1(a3g, &Tg, p, pinv);
    UPROF_ADD(5, pt);

    /* extraction */
    pt = UPROF_T();
    uint32_t X1[3], X3[3], Xg[3];
    u_extract(X1, fr, a1, p, pinv);
    u_extract(X3, fr, a3, p, pinv);
    u_extract(Xg, gsw, a3g, p, pinv);
    long Ap[3][3];
    Ap[0][0] = X1[2] ? (long)(p - X1[2]) : 0L;   /* yz  */
    Ap[1][0] = X1[0] ? (long)(p - X1[0]) : 0L;   /* xy  */
    Ap[2][0] = X1[1] ? (long)(p - X1[1]) : 0L;   /* y^2 */
    Ap[0][1] = Xg[2] ? (long)(p - Xg[2]) : 0L;
    Ap[1][1] = Xg[1] ? (long)(p - Xg[1]) : 0L;
    Ap[2][1] = Xg[0] ? (long)(p - Xg[0]) : 0L;
    Ap[0][2] = X3[2] ? (long)(p - X3[2]) : 0L;
    Ap[1][2] = X3[0] ? (long)(p - X3[0]) : 0L;
    Ap[2][2] = X3[1] ? (long)(p - X3[1]) : 0L;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) w[3 * i + j] = Ap[i][j];
    UPROF_ADD(7, pt);
    return 3;
}

/* ====================================================================
 *  REMARK-5.26 COVER KERNEL (scalar path)
 *
 *  For a quartic in cover form (some variable v with v -> -v an
 *  automorphism), the window of the tau walk is supported on alternating
 *  x-degree-parity classes of its 28 labels (16 even + 12 odd; validated
 *  bit-exact in a standalone benchmark), so the walk restricts: the odd
 *  substep computes only the 12 odd-a singleton targets, the even substep
 *  only the 7 dense rows (their sources restricted to the odd-a columns)
 *  + the 9 even-a singletons, and the dense R(t) matrix advances by 2 R1
 *  once per double step.  All four corner entries of the CM matrix come
 *  from the two f-walk vectors (one u_sweep2-shaped pass); no swapped
 *  orientation, no random GL3 normalize (spq_cover_normalize_u32 applies
 *  a family-preserving GL2 on the non-cover pair instead).  The corner
 *  invariants (tr, det) are GL2- and axis-swap-invariant over F_p.
 * ==================================================================== */

/* the restricted double-step walk, both f-vectors in one pass; cover
 * routing lists live in UT (built by spqhw_build_tables) */
static void u_sweep2c(uint16_t v1[32], uint16_t v3[32], u_tau_t *T,
                      uint32_t p, uint64_t pinv) {
    uint16_t R[7][22], R2[7][22];
    for (int r = 0; r < 7; ++r)
        for (int j = 0; j < 22; ++j) {
            uint32_t r1 = T->R1[r][j];
            uint32_t rv = (uint32_t)T->R0[r][j] + r1;   /* R(1) = R0 + R1 */
            if (rv >= p) rv -= p;
            R[r][j] = (uint16_t)rv;
            uint32_t r2 = r1 + r1;
            if (r2 >= p) r2 -= p;
            R2[r][j] = (uint16_t)r2;
        }
    uint32_t s = T->detA;                 /* s(t) = detA*(t+1), t = 0 first */
    uint16_t w1[28], w3[28];
    for (uint32_t k = 0; k < (p - 1) / 2; ++k) {
        /* odd substep (t = 2k): 12 odd-a singleton targets */
        memset(w1, 0, sizeof w1);
        memset(w3, 0, sizeof w3);
        for (int i = 0; i < UT.cov_n_odd; ++i) {
            int q = UT.cov_odd_sing[i], src = UT.sing_src[q];
            w1[q] = (uint16_t)u_red32(s * v1[src]);
            w3[q] = (uint16_t)u_red32(s * v3[src]);
        }
        memcpy(v1, w1, sizeof w1);
        memcpy(v3, w3, sizeof w3);
        s += T->detA; if (s >= p) s -= p;
        /* even substep (t = 2k+1): dense rows (odd-a sources) + 9 singletons */
        memset(w1, 0, sizeof w1);
        memset(w3, 0, sizeof w3);
        for (int r = 0; r < 7; ++r) {
            uint32_t a1 = 0, a3 = 0;
            for (int i = 0; i < UT.cov_n_dl; ++i) {
                int j = UT.cov_dense_live[i];
                uint32_t c = R[r][j];
                int col = UT.dense_col[j];
                a1 += c * v1[col];
                a3 += c * v3[col];
            }
            w1[21 + r] = (uint16_t)u_red32(a1);
            w3[21 + r] = (uint16_t)u_red32(a3);
        }
        for (int i = 0; i < UT.cov_n_even; ++i) {
            int q = UT.cov_even_sing[i], src = UT.sing_src[q];
            w1[q] = (uint16_t)u_red32(s * v1[src]);
            w3[q] = (uint16_t)u_red32(s * v3[src]);
        }
        memcpy(v1, w1, sizeof w1);
        memcpy(v3, w3, sizeof w3);
        s += T->detA; if (s >= p) s -= p;
        for (int r = 0; r < 7; ++r)
            for (int j = 0; j < 22; ++j) {
                uint32_t x = (uint32_t)R[r][j] + R2[r][j];
                R[r][j] = (uint16_t)(x >= p ? x - p : x);
            }
    }
}

int hw_spq_cover_u(uint32_t out[2], long f[15], long p_in, int axis) {
    if (p_in <= 3 || p_in >= 128) return 0;
    uint32_t p = (uint32_t)p_in;
    u_ctx_init(p);
    uint64_t pinv = UC.pinv;
    spqhw_build_tables();


    uint32_t fr[15];
    uint64_t pt = UPROF_T();
    int nok = (axis < 0) ? spq_cover_normalize_u32(fr, f, p, pinv)
                         : spq_cover_normalize_axis_u32(fr, f, axis, p, pinv);
    if (!nok) return 0;
    UPROF_ADD(0, pt);

    u_tau_t Tf;
    pt = UPROF_T();
    if (!u_build_tau(&Tf, fr, p, pinv)) return 0;
    UPROF_ADD(1, pt);

    pt = UPROF_T();
    uint32_t h_a[5] = {fr[10], fr[11], fr[12], fr[13], fr[14]};
    uint32_t qa_pm1[8], qa_2pm1[8];
    if (!u_qpow_cols(qa_pm1, qa_2pm1, h_a, p, pinv)) return 0;
    UPROF_ADD(2, pt);

    uint16_t a1[32] __attribute__((aligned(64)));
    uint16_t a3[32] __attribute__((aligned(64)));
    memset(a1, 0, sizeof a1);
    memset(a3, 0, sizeof a3);
    uint32_t inv040 = UC.inv[fr[10]];
    uint32_t inv040_2 = b32_mul(inv040, inv040, p, pinv);
    for (int j = 0; j < 7; ++j) {
        uint32_t t1 = b32_mul(b32_mul(qa_pm1[j], fr[11], p, pinv), inv040_2, p, pinv);
        uint32_t t2 = b32_mul(qa_2pm1[j], inv040, p, pinv);
        a1[21 + j] = (uint16_t)b32_add(t1, t2, p);
        a3[21 + j] = (uint16_t)b32_mul(qa_pm1[j], inv040, p, pinv);
    }

    pt = UPROF_T();
    u_sweep2c(a1, a3, &Tf, p, pinv);
    UPROF_ADD(4, pt);

    pt = UPROF_T();
    uint32_t X1[3], X3[3];
    u_extract(X1, fr, a1, p, pinv);
    u_extract(X3, fr, a3, p, pinv);
    uint32_t A00 = X1[2] ? p - X1[2] : 0, A20 = X1[1] ? p - X1[1] : 0;
    uint32_t A02 = X3[2] ? p - X3[2] : 0, A22 = X3[1] ? p - X3[1] : 0;
    out[0] = b32_add(A00, A22, p);
    out[1] = b32_sub(b32_mul(A00, A22, p, pinv), b32_mul(A02, A20, p, pinv), p);
    UPROF_ADD(7, pt);
    return 1;
}
