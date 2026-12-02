/*
 * spqbase.c - C implementation of the SPQ point-counting algorithm written by Claude Opus 4.7, May 2026.
 * See spqbase.h for documentation.
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gmp.h>

#include "b32.h"
#include "m64.h"
#include "mpzpolyutil.h"
#include "spqbase.h"

/* Forward declarations of internal helpers defined later in this file. */
static int8_t mono_d6_tab[28][3];
static int idx_d6_tab[7][7];
static int8_t mono_d7_tab[36][3];
static int idx_d7_tab[8][8];
static void init_mono_tables(void);
static void sort_lex(int8_t arr[][3], int n);
static int find_triple(int8_t arr[][3], int n, int a, int b, int c);

/* ---------------------------------------------------------------------------
 * Monomial indexing.
 *
 * Lex string order:  (a, b, c) precedes (a', b', c') iff a > a', or a == a'
 * and b > b'.  This matches the Python `monos(d)` ordering (decreasing-a
 * then decreasing-b within fixed a+b+c = d).
 * --------------------------------------------------------------------------- */

#define MONO_D1   3        /* number of monomials of degree 1 in 3 vars */
#define MONO_D2   6
#define MONO_D3  10
#define MONO_D4  15
#define MONO_D6  28

/* mono_d4[i] = (a, b, c) such that x^a y^b z^c is the i-th monomial in lex
 * string order at degree 4. */
static int8_t mono_d4[MONO_D4][3] = {
    {4,0,0},{3,1,0},{3,0,1},{2,2,0},{2,1,1},{2,0,2},
    {1,3,0},{1,2,1},{1,1,2},{1,0,3},
    {0,4,0},{0,3,1},{0,2,2},{0,1,3},{0,0,4}
};
static int8_t mono_d2[MONO_D2][3] = {
    {2,0,0},{1,1,0},{1,0,1},{0,2,0},{0,1,1},{0,0,2}
};


/* Inverse lookup at degree 4: given (a, b, c) with a+b+c = 4 returns its
 * index, or -1 if invalid. */
static inline int mono_idx_d4(int a, int b, int c) {
    if (a < 0 || b < 0 || c < 0 || a + b + c != 4) return -1;
    /* Closed form for lex string ordering at degree 4:
     *   index = (sum_{a' > a} (5 - a')) + (4 - a - b)
     *         = sum_{k = a+1..4} (5-k) + (4-a-b)
     * where the second term picks out the b-position within slot a. */
    int idx = 0;
    for (int k = 4; k > a; --k) idx += (5 - k);  /* number of monos with x-deg > a */
    idx += (4 - a - b);                          /* offset within slot of fixed a */
    return idx;
}

/* General-degree mono index for d <= 4 (we only need degrees 1..4 in disc).
 * Returns idx in [0, C(d+2,2)). */
static inline int mono_idx(int d, int a, int b, int c) {
    if (a < 0 || b < 0 || c < 0 || a + b + c != d) return -1;
    int idx = 0;
    for (int k = d; k > a; --k) idx += (d + 1 - k);
    idx += (d - a - b);
    return idx;
}

/* Number of monomials of degree d in 3 vars = C(d+2, 2). */
static inline int mono_count(int d) {
    return (d + 1) * (d + 2) / 2;
}

/* ---------------------------------------------------------------------------
 * Homogeneous polynomial in 3 variables, mpz coefficients.
 *
 * Represented as a fixed-size buffer of 15 mpz_t values (enough for degree
 * up to 4) plus an explicit degree.  Entries beyond mono_count(deg) are
 * ignored (and assumed initialised to zero by the caller).
 * --------------------------------------------------------------------------- */

/* idx_to_abc: inverse of mono_idx for degree d (handles d = 0 too). */
static inline void idx_to_abc(int d, int i, int *a, int *b, int *c) {
    int cum = 0;
    for (int aa = d; aa >= 0; --aa) {
        int slot = d - aa + 1;
        if (i < cum + slot) {
            *a = aa;
            *b = d - aa - (i - cum);
            *c = d - *a - *b;
            return;
        }
        cum += slot;
    }
    /* unreachable for valid (d, i) */
    *a = *b = *c = -1;
}


/* ===========================================================================
 *  Substitution and nondegeneracy helpers (used by spq_normalize_*).
 * =========================================================================== */

/* Generate a random 3x3 unimodular integer matrix with entries in
 * [-max_norm, max_norm] (and L-infty norm exactly max_norm).  Uses
 * provided RNG state.  Returns 1 on success, 0 on (extremely unlikely)
 * failure. */
static uint64_t spq_rng_state = 0xC0FFEEC0DEDABA77ULL;

static uint64_t spq_xorshift64(void) {
    uint64_t x = spq_rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    spq_rng_state = x;
    return x;
}

/* ---------------------------------------------------------------------------
 * Bareiss-style fraction-free determinant of an n x n mpz matrix.
 * Destroys the input.  Uses standard fraction-free Gaussian elimination.
 * --------------------------------------------------------------------------- */

static void mpz_det_destructive(mpz_t det, mpz_t *A, int n) {
    /* A is an n*n flat array, A[i*n + j] = entry (i, j). */
    int sign = 1;
    mpz_t prev, tmp;
    mpz_init_set_ui(prev, 1);
    mpz_init(tmp);

    for (int k = 0; k < n; ++k) {
        if (mpz_sgn(A[k * n + k]) == 0) {
            int piv = -1;
            for (int i = k + 1; i < n; ++i) {
                if (mpz_sgn(A[i * n + k]) != 0) { piv = i; break; }
            }
            if (piv < 0) {
                mpz_set_ui(det, 0);
                mpz_clear(prev); mpz_clear(tmp);
                return;
            }
            for (int j = 0; j < n; ++j) mpz_swap(A[k*n + j], A[piv*n + j]);
            sign = -sign;
        }
        for (int i = k + 1; i < n; ++i) {
            for (int j = k + 1; j < n; ++j) {
                /* A[i,j] <- (A[k,k] * A[i,j] - A[i,k] * A[k,j]) / prev */
                mpz_mul(tmp, A[k*n + k], A[i*n + j]);
                mpz_submul(tmp, A[i*n + k], A[k*n + j]);
                mpz_divexact(A[i*n + j], tmp, prev);
            }
            mpz_set_ui(A[i * n + k], 0);
        }
        mpz_set(prev, A[k * n + k]);
    }
    mpz_set(det, A[(n - 1) * n + (n - 1)]);
    if (sign < 0) mpz_neg(det, det);
    mpz_clear(prev); mpz_clear(tmp);
}

/* ---------------------------------------------------------------------------
 * spq_parse_mpz: parse a homogeneous quartic in x,y,z into 15 coefficients.
 *
 * Grammar (informal):
 *    expr   := sign? term ( sign term )*
 *    sign   := '+' | '-'
 *    term   := scalar? ('*'? var_pow)*
 *    scalar := digit+ (no signs inside; signs are at the expr level)
 *    var_pow := var ('^' digit+)?
 *    var    := 'x' | 'y' | 'z'
 *
 * Whitespace allowed everywhere.  Returns 1 on success, 0 on parse error
 * or non-quartic input.
 *
 * Examples that parse:
 *    "x^4 + y^4 + z^4"
 *    "x^3*y + y^3*z + z^3*x"
 *    "-3 x^4 + 5xy^3 - 2*z^4"
 *    "0"
 * --------------------------------------------------------------------------- */

/* Monomial layout (lex string order matching the rest of spq.c):
 *   f[0]=x^4, f[1]=x^3*y, f[2]=x^3*z, f[3]=x^2*y^2, f[4]=x^2*y*z, f[5]=x^2*z^2,
 *   f[6]=x*y^3, f[7]=x*y^2*z, f[8]=x*y*z^2, f[9]=x*z^3,
 *   f[10]=y^4, f[11]=y^3*z, f[12]=y^2*z^2, f[13]=y*z^3, f[14]=z^4.
 */
static int spq_monomial_index(int ex, int ey, int ez) {
    if (ex < 0 || ey < 0 || ez < 0) return -1;
    if (ex + ey + ez != 4) return -1;
    /* Indexed by table[ex][ey]; (ez derived). */
    static int8_t table[5][5] = {
        /* ex=0 */ {14, 13, 12, 11, 10},
        /* ex=1 */ { 9,  8,  7,  6, -1},
        /* ex=2 */ { 5,  4,  3, -1, -1},
        /* ex=3 */ { 2,  1, -1, -1, -1},
        /* ex=4 */ { 0, -1, -1, -1, -1},
    };
    if (ex > 4) return -1;
    if (ey > 4 - ex) return -1;
    return table[ex][ey];
}

static void spq_skip_ws(char **p) {
    while (**p && (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r')) ++*p;
}

/* Parse a non-negative integer (digits only).  Returns 1 on success and
 * writes mpz_t result.  Returns 0 if no digit found. */
static int spq_parse_uint(char **p, mpz_t out) {
    spq_skip_ws(p);
    if (!**p || !(**p >= '0' && **p <= '9')) return 0;
    /* Find span of digits. */
    char *start = *p;
    while (**p >= '0' && **p <= '9') ++*p;
    /* Copy into a small null-terminated buffer for mpz_set_str. */
    size_t len = (size_t)(*p - start);
    char *buf = (char*)malloc(len + 1);
    memcpy(buf, start, len);
    buf[len] = 0;
    int rc = mpz_set_str(out, buf, 10);
    free(buf);
    return rc == 0 ? 1 : 0;
}

/* ===========================================================================
 *  spq_normalize_mpz (public)
 *
 *  Find U in GL_3(Z) with small L-infty entry such that g = f(U.(x,y,z)^T)
 *  is nondegenerate over Z (vertex coefs nonzero and edge polys squarefree),
 *  minimizing max|g[i]| over candidates.  The search uses the precomputed
 *  norm-1 table (~6960 unimodular matrices with all entries in {-1, 0, 1}).
 *
 *  If f itself is nondegenerate, just copies f to g.  If no norm-1 U yields
 *  a nondegenerate g, aborts with an assertion (this would mean the curve
 *  is extremely special; in practice never happens for smooth quartics).
 * =========================================================================== */

/* Check nondegeneracy of integer-coefficient f over Z: vertex coefs nonzero
 * and each of the three edge polynomials (binary quartic forms obtained by
 * restricting to z=0, x=0, y=0 respectively) is squarefree (nonzero disc). */
static int is_nondegen_mpz(mpz_t f[15]) {
    if (mpz_sgn(f[0]) == 0 || mpz_sgn(f[10]) == 0 || mpz_sgn(f[14]) == 0)
        return 0;

    /* Each edge gives a binary quartic a*x^4 + b*x^3 + c*x^2 + d*x + e with
     * coefs taken from f in lex order.  Layout (e4 = leading, e0 = constant):
     *   z=0: f|_{z=0}  -> coefs (f[0], f[1], f[3], f[6], f[10]) of (x^4..y^4)
     *   x=0: f|_{x=0}  -> coefs (f[10], f[11], f[12], f[13], f[14]) of (y^4..z^4)
     *   y=0: f|_{y=0}  -> coefs (f[0], f[2], f[5], f[9], f[14]) of (x^4..z^4)
     */
    int edges[3][5] = {
        {10, 6,  3,  1,  0 },   /* (e0, e1, e2, e3, e4) for z=0 */
        {14, 13, 12, 11, 10},   /* x=0 */
        {0,  2,  5,  9,  14},   /* y=0 */
    };

    mpz_t a, b, c, d, e, t, sum;
    mpz_inits(a, b, c, d, e, t, sum, NULL);
    int ok = 1;
    for (int eidx = 0; eidx < 3 && ok; ++eidx) {
        mpz_set(a, f[edges[eidx][4]]);
        mpz_set(b, f[edges[eidx][3]]);
        mpz_set(c, f[edges[eidx][2]]);
        mpz_set(d, f[edges[eidx][1]]);
        mpz_set(e, f[edges[eidx][0]]);
        mpz_set_ui(sum, 0);
        /* disc(a x^4 + b x^3 + c x^2 + d x + e). */
        #define T_TERM(coef, ...) do { \
            mpz_set_si(t, coef); \
            __VA_ARGS__; \
            mpz_add(sum, sum, t); \
        } while (0)
        T_TERM(256,  mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,a);
                      mpz_mul(t,t,e); mpz_mul(t,t,e); mpz_mul(t,t,e));
        T_TERM(-192, mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,b);
                      mpz_mul(t,t,d); mpz_mul(t,t,e); mpz_mul(t,t,e));
        T_TERM(-128, mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,c); mpz_mul(t,t,c);
                      mpz_mul(t,t,e); mpz_mul(t,t,e));
        T_TERM(144,  mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,c);
                      mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,e));
        T_TERM(-27,  mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,d);
                      mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,d));
        T_TERM(144,  mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,b);
                      mpz_mul(t,t,c); mpz_mul(t,t,e); mpz_mul(t,t,e));
        T_TERM(-6,   mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,b);
                      mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,e));
        T_TERM(-80,  mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,c); mpz_mul(t,t,c);
                      mpz_mul(t,t,d); mpz_mul(t,t,e));
        T_TERM(18,   mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,c);
                      mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,d));
        T_TERM(16,   mpz_mul(t,t,a); mpz_mul(t,t,c); mpz_mul(t,t,c); mpz_mul(t,t,c);
                      mpz_mul(t,t,c); mpz_mul(t,t,e));
        T_TERM(-4,   mpz_mul(t,t,a); mpz_mul(t,t,c); mpz_mul(t,t,c); mpz_mul(t,t,c);
                      mpz_mul(t,t,d); mpz_mul(t,t,d));
        T_TERM(-27,  mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b);
                      mpz_mul(t,t,e); mpz_mul(t,t,e));
        T_TERM(18,   mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,c);
                      mpz_mul(t,t,d); mpz_mul(t,t,e));
        T_TERM(-4,   mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,d);
                      mpz_mul(t,t,d); mpz_mul(t,t,d));
        T_TERM(-4,   mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,c); mpz_mul(t,t,c);
                      mpz_mul(t,t,c); mpz_mul(t,t,e));
        T_TERM(1,    mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,c); mpz_mul(t,t,c);
                      mpz_mul(t,t,d); mpz_mul(t,t,d));
        #undef T_TERM
        if (mpz_sgn(sum) == 0) ok = 0;
    }
    mpz_clears(a, b, c, d, e, t, sum, NULL);
    return ok;
}

/* Integer det of a 3x3 matrix U (row-major). */
static int64_t det3_int32(int32_t U[9]) {
    return (int64_t)U[0] * (U[4]*U[8] - U[5]*U[7])
         - (int64_t)U[1] * (U[3]*U[8] - U[5]*U[6])
         + (int64_t)U[2] * (U[3]*U[7] - U[4]*U[6]);
}

/* Forward decl (defined later in this file alongside spq_normalize_Fp). */
static uint64_t spq_xorshift64(void);

/* Sample a random integer 3x3 matrix with entries in [-max_norm, max_norm]
 * and nonzero integer determinant; returns 1 on success, 0 after 50 tries. */
static int gen_random_unimodular(int32_t U[9], int max_norm) {
    int range = 2 * max_norm + 1;
    for (int attempt = 0; attempt < 50; ++attempt) {
        for (int i = 0; i < 9; ++i) {
            U[i] = (int32_t)(spq_xorshift64() % (uint64_t)range) - max_norm;
        }
        if (det3_int32(U) != 0) return 1;
    }
    return 0;
}

/* g_out[15] := coefs of f(U.(x,y,z)^T), with U a general integer 3x3 matrix.
 * Uses multinomial expansion; output coefs are mpz.  g_out and f must be
 * distinct arrays. */
static void apply_subst_general_mpz(mpz_t g_out[15], mpz_t f[15], int32_t U[9]) {
    static const int64_t fact[5] = {1, 1, 2, 6, 24};
    for (int i = 0; i < 15; ++i) mpz_set_ui(g_out[i], 0);
    mpz_t tmp;
    mpz_init(tmp);
    for (int k = 0; k < 15; ++k) {
        if (mpz_sgn(f[k]) == 0) continue;
        int a = mono_d4[k][0], b = mono_d4[k][1], c = mono_d4[k][2];
        for (int i0 = 0; i0 <= a; ++i0)
        for (int j0 = 0; j0 <= a - i0; ++j0) {
            int k0 = a - i0 - j0;
            int64_t mc0 = fact[a] / (fact[i0] * fact[j0] * fact[k0]);
            int64_t s0 = mc0;
            for (int q = 0; q < i0; ++q) s0 *= U[0];
            for (int q = 0; q < j0; ++q) s0 *= U[1];
            for (int q = 0; q < k0; ++q) s0 *= U[2];
            if (s0 == 0) continue;
            for (int i1 = 0; i1 <= b; ++i1)
            for (int j1 = 0; j1 <= b - i1; ++j1) {
                int k1 = b - i1 - j1;
                int64_t mc1 = fact[b] / (fact[i1] * fact[j1] * fact[k1]);
                int64_t s1 = mc1;
                for (int q = 0; q < i1; ++q) s1 *= U[3];
                for (int q = 0; q < j1; ++q) s1 *= U[4];
                for (int q = 0; q < k1; ++q) s1 *= U[5];
                if (s1 == 0) continue;
                for (int i2 = 0; i2 <= c; ++i2)
                for (int j2 = 0; j2 <= c - i2; ++j2) {
                    int k2 = c - i2 - j2;
                    int64_t mc2 = fact[c] / (fact[i2] * fact[j2] * fact[k2]);
                    int64_t s2 = mc2;
                    for (int q = 0; q < i2; ++q) s2 *= U[6];
                    for (int q = 0; q < j2; ++q) s2 *= U[7];
                    for (int q = 0; q < k2; ++q) s2 *= U[8];
                    if (s2 == 0) continue;
                    int A = i0 + i1 + i2;
                    int B = j0 + j1 + j2;
                    int C = k0 + k1 + k2;
                    if (A + B + C != 4) continue;
                    int new_idx = spq_monomial_index(A, B, C);
                    if (new_idx < 0) continue;
                    int64_t scalar = s0 * s1 * s2;
                    mpz_mul_si(tmp, f[k], scalar);
                    mpz_add(g_out[new_idx], g_out[new_idx], tmp);
                }
            }
        }
    }
    mpz_clear(tmp);
}

/* spq_normalize_mpz: if f is already nondegenerate over Z, copy to g.
 * Otherwise generate random unimodular substitutions U with entries in
 * {-1, 0, 1} (det != 0) and return f(U.v) for the first one that yields a
 * nondegenerate substituted form; up to 10 norm-1 tries.  If all 10 fail
 * (rare; occurs for curves like x^4 + x^3 y + x^2 yz + xy^3 + xz^3 + y^4 +
 * y^3 z whose Z-orbit has no nondegen norm-1 representative), fall back to
 * random norm-2 substitutions (entries in {-2, -1, 0, 1, 2}) until success.
 * Aborts only if norm-2 also fails for many thousand tries. */
void spq_normalize_mpz(mpz_t g[15], mpz_t f[15]) {
    init_mono_tables();

    if (is_nondegen_mpz(f)) {
        for (int i = 0; i < 15; ++i) mpz_set(g[i], f[i]);
        return;
    }

    spq_rng_state = 0xC0FFEEC0DEDABA77ULL;   // reset to ensure deterministic output
    int32_t U[9];
    /* Norm 1, up to 10 attempts. */
    for (int t = 0; t < 10; ++t) {
        if (!gen_random_unimodular(U, 1)) continue;
        apply_subst_general_mpz(g, f, U);
        if (is_nondegen_mpz(g)) return;
    }

    /* Norm 2 fallback.  Empirically norm-2 succeeds with probability ~25%
     * even for the worst observed Z-orbit, so a few thousand tries is
     * far more than enough. */
    for (int t = 0; t < 100000; ++t) {
        if (!gen_random_unimodular(U, 2)) continue;
        apply_subst_general_mpz(g, f, U);
        if (is_nondegen_mpz(g)) return;
    }

    fprintf(stderr, "spq_normalize_mpz: no norm-1 or norm-2 substitution "
            "yields a nondegenerate form after 10 + 100000 tries; input "
            "may be singular or extremely special\n");
    abort();
}


int spq_parse_mpz(mpz_t f[15], char *curve) {
    for (int i = 0; i < 15; ++i) mpz_set_ui(f[i], 0);
    if (!curve) return 0;
    char *p = curve;
    mpz_t coef, scalar;
    mpz_inits(coef, scalar, NULL);

    int sign = +1;
    int have_term = 0;        /* set true once we've seen a term in the current sub-expr */
    int expect_term = 1;      /* true at start and after a '+' or '-' separator */

    spq_skip_ws(&p);
    if (*p == '+') { sign = +1; ++p; expect_term = 1; }
    else if (*p == '-') { sign = -1; ++p; expect_term = 1; }

    while (*p) {
        spq_skip_ws(&p);
        if (!*p) break;
        if (*p == '+' || *p == '-') {
            if (!have_term) goto parse_err;  /* leading sign already handled */
            sign = (*p == '+') ? +1 : -1;
            ++p;
            expect_term = 1;
            continue;
        }
        /* Parse a term: optional scalar, then any number of var^exp factors. */
        mpz_set_ui(scalar, 1);
        int has_scalar = 0;
        spq_skip_ws(&p);
        if (*p >= '0' && *p <= '9') {
            if (!spq_parse_uint(&p, scalar)) goto parse_err;
            has_scalar = 1;
        }
        int ex = 0, ey = 0, ez = 0;
        int has_var = 0;
        while (1) {
            spq_skip_ws(&p);
            if (*p == '*') { ++p; spq_skip_ws(&p); }
            if (!*p) break;
            if (*p == '+' || *p == '-') break;
            if (*p == 'x' || *p == 'y' || *p == 'z') {
                char v = *p; ++p;
                int e = 1;
                spq_skip_ws(&p);
                if (*p == '^') {
                    ++p; spq_skip_ws(&p);
                    mpz_t e_mpz; mpz_init(e_mpz);
                    if (!spq_parse_uint(&p, e_mpz)) { mpz_clear(e_mpz); goto parse_err; }
                    if (!mpz_fits_sint_p(e_mpz)) { mpz_clear(e_mpz); goto parse_err; }
                    e = (int)mpz_get_si(e_mpz);
                    mpz_clear(e_mpz);
                }
                if (v == 'x') ex += e;
                else if (v == 'y') ey += e;
                else ez += e;
                has_var = 1;
                continue;
            }
            break;  /* unrecognised character ends the term */
        }
        if (!has_scalar && !has_var) goto parse_err;
        if (ex + ey + ez != 4) {
            fprintf(stderr, "spq_parse_mpz: term degree %d != 4 (x^%d y^%d z^%d)\n",
                    ex + ey + ez, ex, ey, ez);
            mpz_clears(coef, scalar, NULL);
            return 0;
        }
        int idx = spq_monomial_index(ex, ey, ez);
        if (idx < 0) goto parse_err;
        if (sign < 0) mpz_neg(scalar, scalar);
        mpz_add(f[idx], f[idx], scalar);
        have_term = 1;
        expect_term = 0;
        sign = +1;
    }

    (void)expect_term;
    mpz_clears(coef, scalar, NULL);
    return 1;

parse_err:
    fprintf(stderr, "spq_parse_mpz: parse error at offset %ld in input\n",
            (long)(p - curve));
    mpz_clears(coef, scalar, NULL);
    for (int i = 0; i < 15; ++i) mpz_set_ui(f[i], 0);
    return 0;
}

/* ---------------------------------------------------------------------------
 * STUB implementations for other functions (so the library links).
 * These will be filled in next.
 * --------------------------------------------------------------------------- */

/* ===========================================================================
 *
 *  Integer linear algebra over GMP for spq_recurrence_mpz.
 *
 * =========================================================================== */

/* Adjugate-and-determinant over Z via fraction-free Gauss-Jordan on [M | I].
 * On success returns 1 and writes adj(M) to ADJ (n x n mpz_t) and det(M) to
 * DET.  Returns 0 if M is singular (with ADJ and DET undefined).
 *
 * All mpz_t buffers (A_buf size 2*n*n, ADJ size n*n, DET) must be
 * pre-init'd by the caller. */
static int adjugate_and_det_mpz(mpz_t *ADJ, mpz_t DET,
                                mpz_t *M, int n,
                                mpz_t *A_buf) {
    /* A_buf laid out as A[i * (2n) + j], augmenting M with I. */
    int W = 2 * n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) mpz_set(A_buf[i * W + j], M[i * n + j]);
        for (int j = 0; j < n; ++j)
            mpz_set_ui(A_buf[i * W + n + j], (i == j) ? 1 : 0);
    }
    int sign = 1;
    mpz_t prev, tmp;
    mpz_init_set_ui(prev, 1);
    mpz_init(tmp);

    for (int k = 0; k < n; ++k) {
        if (mpz_sgn(A_buf[k * W + k]) == 0) {
            int piv = -1;
            for (int r = k + 1; r < n; ++r) {
                if (mpz_sgn(A_buf[r * W + k]) != 0) { piv = r; break; }
            }
            if (piv < 0) {
                mpz_clear(prev); mpz_clear(tmp);
                return 0;
            }
            for (int j = 0; j < W; ++j) mpz_swap(A_buf[k*W + j], A_buf[piv*W + j]);
            sign = -sign;
        }
        mpz_t akk;
        mpz_init_set(akk, A_buf[k * W + k]);
        for (int i = 0; i < n; ++i) {
            if (i == k) continue;
            mpz_t aik;
            mpz_init_set(aik, A_buf[i * W + k]);
            for (int j = 0; j < W; ++j) {
                if (j == k) {
                    mpz_set_ui(A_buf[i * W + j], 0);
                } else {
                    /* tmp = A[i][j] * akk - aik * A[k][j], then divide by prev */
                    mpz_mul(tmp, A_buf[i * W + j], akk);
                    mpz_submul(tmp, aik, A_buf[k * W + j]);
                    mpz_divexact(A_buf[i * W + j], tmp, prev);
                }
            }
            mpz_clear(aik);
        }
        mpz_set(prev, akk);
        mpz_clear(akk);
    }
    /* DET = sign * prev */
    if (sign == 1) mpz_set(DET, prev);
    else           mpz_neg(DET, prev);

    /* ADJ[i][j] = sign * A_buf[i][n + j]   (already at top-right of B) */
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (sign == 1) mpz_set(ADJ[i * n + j], A_buf[i * W + n + j]);
            else           mpz_neg(ADJ[i * n + j], A_buf[i * W + n + j]);
        }
    }

    mpz_clear(prev); mpz_clear(tmp);
    return 1;
}

/* Greatest common divisor of all entries of an n*m mpz_t array.  Returns
 * the gcd in OUT. */
static void gcd_array_mpz(mpz_t out, mpz_t *arr, int n) {
    mpz_set_ui(out, 0);
    for (int i = 0; i < n; ++i) {
        mpz_gcd(out, out, arr[i]);
    }
}

/* Find pivot columns over Q (using mpq_t).  Greedy left-to-right.
 *
 * Inputs: M is rows x cols mpz_t (read-only); pivots[] gets pivot column
 * indices, *npiv set to the rank. */
static void find_pivot_cols_Q(int *pivots, int *npiv,
                              mpz_t *M, int rows, int cols) {
    mpq_t *A = (mpq_t*)malloc(rows * cols * sizeof(mpq_t));
    for (int i = 0; i < rows * cols; ++i) {
        mpq_init(A[i]);
        mpq_set_z(A[i], M[i]);
    }
    *npiv = 0;
    int r = 0;
    mpq_t factor, prod;
    mpq_init(factor); mpq_init(prod);
    for (int c = 0; c < cols; ++c) {
        if (r >= rows) break;
        int piv = -1;
        for (int i = r; i < rows; ++i) {
            if (mpq_sgn(A[i * cols + c]) != 0) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != r) {
            for (int j = c; j < cols; ++j) mpq_swap(A[r*cols + j], A[piv*cols + j]);
        }
        for (int i = 0; i < rows; ++i) {
            if (i == r) continue;
            if (mpq_sgn(A[i * cols + c]) == 0) continue;
            /* factor = A[i][c] / A[r][c] */
            mpq_div(factor, A[i * cols + c], A[r * cols + c]);
            for (int j = c; j < cols; ++j) {
                mpq_mul(prod, factor, A[r * cols + j]);
                mpq_sub(A[i * cols + j], A[i * cols + j], prod);
            }
        }
        pivots[(*npiv)++] = c;
        ++r;
    }
    mpq_clear(factor); mpq_clear(prod);
    for (int i = 0; i < rows * cols; ++i) mpq_clear(A[i]);
    free(A);
}

/* ---------------------------------------------------------------------------
 *  build_phi_components_mpz: same as build_phi_components but with mpz_t
 *  outputs (no modular reduction).
 * --------------------------------------------------------------------------- */

typedef struct {
    mpz_t A[8 * 8];           /* 8 x 8 over Z */
    mpz_t Mc[8 * 22];
    mpz_t Mi[8 * 22];
    mpz_t Mk[8 * 22];
    int8_t U[4][3];
    int8_t Sidx[8][3];
    int8_t Tidx[22][3];
    int i, j, k;
} phi_comp_mpz_t;

static void phi_comp_mpz_init(phi_comp_mpz_t *p) {
    for (int i = 0; i < 64; ++i) mpz_init(p->A[i]);
    for (int i = 0; i < 8 * 22; ++i) {
        mpz_init(p->Mc[i]); mpz_init(p->Mi[i]); mpz_init(p->Mk[i]);
    }
}
static void phi_comp_mpz_clear(phi_comp_mpz_t *p) {
    for (int i = 0; i < 64; ++i) mpz_clear(p->A[i]);
    for (int i = 0; i < 8 * 22; ++i) {
        mpz_clear(p->Mc[i]); mpz_clear(p->Mi[i]); mpz_clear(p->Mk[i]);
    }
}

static void build_phi_components_mpz(phi_comp_mpz_t *out,
                                     mpz_t F[15],
                                     int i_var, int j_var) {
    int k_var = ((-i_var - j_var) % 3 + 3) % 3;
    int m = -2;
    out->i = i_var; out->j = j_var; out->k = k_var;


    int8_t U_unsorted[4][3];
    for (int a = 0; a < 4; ++a) {
        int v[3] = {0,0,0};
        v[k_var] += a;
        v[j_var] += -(a + 1 - 4);
        U_unsorted[a][0]=v[0]; U_unsorted[a][1]=v[1]; U_unsorted[a][2]=v[2];
    }
    sort_lex(U_unsorted, 4);
    for (int a = 0; a < 4; ++a) {
        out->U[a][0]=U_unsorted[a][0]; out->U[a][1]=U_unsorted[a][1];
        out->U[a][2]=U_unsorted[a][2];
    }

    int8_t S_unsorted[8][3];
    for (int c = 0; c < 8; ++c) {
        int v[3] = {0,0,0};
        v[k_var] += c;
        v[j_var] += -(c + 1 - 8);
        S_unsorted[c][0]=v[0]; S_unsorted[c][1]=v[1]; S_unsorted[c][2]=v[2];
    }
    sort_lex(S_unsorted, 8);
    for (int c = 0; c < 8; ++c) {
        out->Sidx[c][0]=S_unsorted[c][0]; out->Sidx[c][1]=S_unsorted[c][1];
        out->Sidx[c][2]=S_unsorted[c][2];
    }

    int8_t T_unsorted[64][3];
    int n_T = 0;
    for (int a = 0; a < 4; ++a) {
        for (int t = 0; t < 15; ++t) {
            int t_e[3] = {mono_d4[t][0], mono_d4[t][1], mono_d4[t][2]};
            if (t_e[i_var] == 0) continue;
            int v[3] = {out->U[a][0]+t_e[0], out->U[a][1]+t_e[1], out->U[a][2]+t_e[2]};
            int dup = 0;
            for (int q = 0; q < n_T; ++q) {
                if (T_unsorted[q][0]==v[0] && T_unsorted[q][1]==v[1] && T_unsorted[q][2]==v[2]) {
                    dup = 1; break;
                }
            }
            if (!dup) {
                T_unsorted[n_T][0]=v[0]; T_unsorted[n_T][1]=v[1];
                T_unsorted[n_T][2]=v[2]; ++n_T;
            }
        }
    }
    assert(n_T == 22);
    sort_lex(T_unsorted, 22);
    for (int q = 0; q < 22; ++q) {
        out->Tidx[q][0]=T_unsorted[q][0]; out->Tidx[q][1]=T_unsorted[q][1];
        out->Tidx[q][2]=T_unsorted[q][2];
    }

    for (int q = 0; q < 64; ++q) mpz_set_ui(out->A[q], 0);
    for (int q = 0; q < 8 * 22; ++q) {
        mpz_set_ui(out->Mc[q], 0); mpz_set_ui(out->Mi[q], 0); mpz_set_ui(out->Mk[q], 0);
    }

    /* Reusable scratch for the integer-coef multiplications. */
    mpz_t term;
    mpz_init(term);

    for (int a = 0; a < 4; ++a) {
        int u[3] = {out->U[a][0], out->U[a][1], out->U[a][2]};
        for (int tt = 0; tt < 15; ++tt) {
            if (mpz_sgn(F[tt]) == 0) continue;
            int t_e[3] = {mono_d4[tt][0], mono_d4[tt][1], mono_d4[tt][2]};
            int upt[3] = {u[0]+t_e[0], u[1]+t_e[1], u[2]+t_e[2]};
            if (t_e[i_var] == 0) {
                int gc = find_triple(out->Sidx, 8, upt[0], upt[1], upt[2]);
                assert(gc >= 0);
                /* A[2a][gc] += F[tt] */
                mpz_add(out->A[(2*a)*8 + gc], out->A[(2*a)*8 + gc], F[tt]);
                /* A[2a+1][gc] += t[k_var] * F[tt] */
                if (t_e[k_var] != 0) {
                    mpz_mul_si(term, F[tt], (long)t_e[k_var]);
                    mpz_add(out->A[(2*a+1)*8 + gc], out->A[(2*a+1)*8 + gc], term);
                }
            } else {
                int gc = find_triple(out->Tidx, 22, upt[0], upt[1], upt[2]);
                assert(gc >= 0);
                /* Mc[2a][gc] += ((m+1)*t[i_var] - 1) * F[tt] */
                long c1 = (long)((m + 1) * t_e[i_var] - 1);
                if (c1 != 0) {
                    mpz_mul_si(term, F[tt], c1);
                    mpz_add(out->Mc[(2*a)*22 + gc], out->Mc[(2*a)*22 + gc], term);
                }
                /* Mi[2a][gc] += -F[tt] */
                mpz_sub(out->Mi[(2*a)*22 + gc], out->Mi[(2*a)*22 + gc], F[tt]);
                /* Mc[2a+1][gc] += (-u[k_var]*t[i_var] - t[k_var]) * F[tt] */
                long c2 = (long)(-u[k_var]) * t_e[i_var] - t_e[k_var];
                if (c2 != 0) {
                    mpz_mul_si(term, F[tt], c2);
                    mpz_add(out->Mc[(2*a+1)*22 + gc], out->Mc[(2*a+1)*22 + gc], term);
                }
                /* Mi[2a+1][gc] += -t[k_var] * F[tt] */
                if (t_e[k_var] != 0) {
                    mpz_mul_si(term, F[tt], (long)(-t_e[k_var]));
                    mpz_add(out->Mi[(2*a+1)*22 + gc], out->Mi[(2*a+1)*22 + gc], term);
                }
                /* Mk[2a+1][gc] += t[i_var] * F[tt] */
                mpz_mul_si(term, F[tt], (long)t_e[i_var]);
                mpz_add(out->Mk[(2*a+1)*22 + gc], out->Mk[(2*a+1)*22 + gc], term);
            }
        }
    }
    mpz_clear(term);
}

/* mpz matmul: C = A * B, A is rA x cA, B is cA x cB.  Caller-init'd. */
static void mpz_matmul(mpz_t *C, mpz_t *A, mpz_t *B,
                       int rA, int cA, int cB) {
    for (int i = 0; i < rA; ++i) {
        for (int j = 0; j < cB; ++j) {
            mpz_set_ui(C[i * cB + j], 0);
            for (int k = 0; k < cA; ++k) {
                mpz_addmul(C[i * cB + j], A[i * cA + k], B[k * cB + j]);
            }
        }
    }
}

/* Compute theta_i (= det of 8x8 matrix A in phi_components) over Z.
 * For now this only delegates to a Bareiss det of a copy of A; we don't
 * need the adjugate explicitly — that's recomputed via adjugate_and_det. */
static void mpz_det8x8(mpz_t det, mpz_t *A, mpz_t *scratch) {
    /* scratch is 64 mpz_t. */
    for (int i = 0; i < 64; ++i) mpz_set(scratch[i], A[i]);
    mpz_det_destructive(det, scratch, 8);
}

/* ===========================================================================
 *  spq_recurrence_mpz (public)
 * =========================================================================== */

int spq_recurrence_mpz(mpz_t M[16][16][3], mpz_t W[16][28], mpz_t D,
                       mpz_t lambda6_out, mpz_t f[15]) {
    init_mono_tables();

    /* ---- Nondegeneracy check over Z (vertex coefs nonzero, edge polys
     * squarefree).  We use the integer-valued quartic discriminant. */
    if (mpz_sgn(f[0]) == 0 || mpz_sgn(f[10]) == 0 || mpz_sgn(f[14]) == 0)
        return 0;
    /* Use mpz arithmetic for the 3 edge-poly squarefree checks (the
     * closed-form quartic discriminant has terms up to degree 6 in the
     * coefficients, which can overflow int64 when f-coefs are large). */
    {
        mpz_t a, b, c, d, e, t, sum, tmp;
        mpz_inits(a, b, c, d, e, t, sum, tmp, NULL);
        /* Each row gives (e0, e1, e2, e3, e4): edge poly is
         *   e0 + e1 t + e2 t^2 + e3 t^3 + e4 t^4
         * with a=e4, b=e3, c=e2, d=e1, e=e0 in the disc formula below. */
        int edges[3][5] = {
            { 10,  6,  3,  1,  0 },   /* edge 0:  e0=f[10], ..., e4=f[0]  */
            { 14, 13, 12, 11, 10 },   /* edge 1 */
            {  0,  2,  5,  9, 14 },   /* edge 2 */
        };
        for (int eidx = 0; eidx < 3; ++eidx) {
            mpz_set(a, f[edges[eidx][4]]);   /* a = e4 */
            mpz_set(b, f[edges[eidx][3]]);   /* b = e3 */
            mpz_set(c, f[edges[eidx][2]]);   /* c = e2 */
            mpz_set(d, f[edges[eidx][1]]);   /* d = e1 */
            mpz_set(e, f[edges[eidx][0]]);   /* e = e0 */
            mpz_set_ui(sum, 0);
            #define T_TERM(coef, ...) do { \
                mpz_set_si(t, coef); \
                __VA_ARGS__; \
                mpz_add(sum, sum, t); \
            } while (0)
            T_TERM(256,  mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,a);
                          mpz_mul(t,t,e); mpz_mul(t,t,e); mpz_mul(t,t,e));
            T_TERM(-192, mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,b);
                          mpz_mul(t,t,d); mpz_mul(t,t,e); mpz_mul(t,t,e));
            T_TERM(-128, mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,c); mpz_mul(t,t,c);
                          mpz_mul(t,t,e); mpz_mul(t,t,e));
            T_TERM(144,  mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,c);
                          mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,e));
            T_TERM(-27,  mpz_mul(t,t,a); mpz_mul(t,t,a); mpz_mul(t,t,d);
                          mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,d));
            T_TERM(144,  mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,b);
                          mpz_mul(t,t,c); mpz_mul(t,t,e); mpz_mul(t,t,e));
            T_TERM(-6,   mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,b);
                          mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,e));
            T_TERM(-80,  mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,c); mpz_mul(t,t,c);
                          mpz_mul(t,t,d); mpz_mul(t,t,e));
            T_TERM(18,   mpz_mul(t,t,a); mpz_mul(t,t,b); mpz_mul(t,t,c);
                          mpz_mul(t,t,d); mpz_mul(t,t,d); mpz_mul(t,t,d));
            T_TERM(16,   mpz_mul(t,t,a); mpz_mul(t,t,c); mpz_mul(t,t,c); mpz_mul(t,t,c);
                          mpz_mul(t,t,c); mpz_mul(t,t,e));
            T_TERM(-4,   mpz_mul(t,t,a); mpz_mul(t,t,c); mpz_mul(t,t,c); mpz_mul(t,t,c);
                          mpz_mul(t,t,d); mpz_mul(t,t,d));
            T_TERM(-27,  mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b);
                          mpz_mul(t,t,e); mpz_mul(t,t,e));
            T_TERM(18,   mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,c);
                          mpz_mul(t,t,d); mpz_mul(t,t,e));
            T_TERM(-4,   mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,d);
                          mpz_mul(t,t,d); mpz_mul(t,t,d));
            T_TERM(-4,   mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,c); mpz_mul(t,t,c);
                          mpz_mul(t,t,c); mpz_mul(t,t,e));
            T_TERM(1,    mpz_mul(t,t,b); mpz_mul(t,t,b); mpz_mul(t,t,c); mpz_mul(t,t,c);
                          mpz_mul(t,t,d); mpz_mul(t,t,d));
            #undef T_TERM
            if (mpz_sgn(sum) == 0) {
                mpz_clears(a,b,c,d,e,t,sum,tmp,NULL);
                return 0;
            }
        }
        mpz_clears(a,b,c,d,e,t,sum,tmp,NULL);
    }

    /* ---- Build T (18 x 28) over Z. */
    mpz_t *T_mat = (mpz_t*)malloc(18 * 28 * sizeof(mpz_t));
    for (int i = 0; i < 18 * 28; ++i) mpz_init(T_mat[i]);
    {
        mpz_t term;
        mpz_init(term);
        for (int i = 0; i < 3; ++i) {
            for (int u_idx = 0; u_idx < 6; ++u_idx) {
                int u[3] = {mono_d2[u_idx][0], mono_d2[u_idx][1], mono_d2[u_idx][2]};
                for (int t_idx = 0; t_idx < 15; ++t_idx) {
                    int t_e[3] = {mono_d4[t_idx][0], mono_d4[t_idx][1], mono_d4[t_idx][2]};
                    if (t_e[i] == 0) continue;
                    if (mpz_sgn(f[t_idx]) == 0) continue;
                    int sum_a = u[0] + t_e[0];
                    int sum_b = u[1] + t_e[1];
                    int jcol = idx_d6_tab[sum_a][sum_b];
                    /* T_mat[(6*i+u_idx) * 28 + jcol] += t_e[i] * f[t_idx] */
                    mpz_mul_si(term, f[t_idx], (long)t_e[i]);
                    mpz_add(T_mat[(6*i + u_idx) * 28 + jcol],
                            T_mat[(6*i + u_idx) * 28 + jcol], term);
                }
            }
        }
        mpz_clear(term);
    }

    /* ---- Find pivots over Q (deterministic left-to-right). */
    int pivots[28];
    int npiv;
    find_pivot_cols_Q(pivots, &npiv, T_mat, 18, 28);
    if (npiv != 18) {
        for (int i = 0; i < 18 * 28; ++i) mpz_clear(T_mat[i]);
        free(T_mat);
        return 0;
    }
    int piv_set[28] = {0};
    for (int i = 0; i < 18; ++i) piv_set[pivots[i]] = 1;
    int B6[10];
    int n_B6 = 0;
    for (int c = 0; c < 28; ++c) if (!piv_set[c]) B6[n_B6++] = c;
    assert(n_B6 == 10);

    /* ---- Build S = stack(T, J). */
    mpz_t *S = (mpz_t*)malloc(28 * 28 * sizeof(mpz_t));
    for (int i = 0; i < 28 * 28; ++i) mpz_init(S[i]);
    for (int i = 0; i < 18; ++i) {
        for (int j = 0; j < 28; ++j) {
            mpz_set(S[i * 28 + j], T_mat[i * 28 + j]);
        }
    }
    for (int b = 0; b < 10; ++b) mpz_set_ui(S[(18 + b) * 28 + B6[b]], 1);

    /* ---- Compute Sadj_raw, detS via adjugate_and_det_mpz. */
    mpz_t *Sadj_raw = (mpz_t*)malloc(28 * 28 * sizeof(mpz_t));
    for (int i = 0; i < 28 * 28; ++i) mpz_init(Sadj_raw[i]);
    mpz_t detS;
    mpz_init(detS);
    mpz_t *A_buf = (mpz_t*)malloc(28 * 56 * sizeof(mpz_t));
    for (int i = 0; i < 28 * 56; ++i) mpz_init(A_buf[i]);
    int ok = adjugate_and_det_mpz(Sadj_raw, detS, S, 28, A_buf);
    for (int i = 0; i < 28 * 56; ++i) mpz_clear(A_buf[i]);
    free(A_buf);
    if (!ok) {
        for (int i = 0; i < 28 * 28; ++i) { mpz_clear(S[i]); mpz_clear(Sadj_raw[i]); }
        free(S); free(Sadj_raw);
        for (int i = 0; i < 18 * 28; ++i) mpz_clear(T_mat[i]);
        free(T_mat);
        mpz_clear(detS);
        return 0;
    }
    for (int i = 0; i < 28 * 28; ++i) mpz_clear(S[i]);
    free(S);

    /* ---- Reduce by gcd to get primitive Sadj; lambda6 = detS / g. */
    mpz_t g;
    mpz_init(g);
    gcd_array_mpz(g, Sadj_raw, 28 * 28);
    if (mpz_sgn(g) == 0) {
        for (int i = 0; i < 28 * 28; ++i) mpz_clear(Sadj_raw[i]);
        free(Sadj_raw);
        for (int i = 0; i < 18 * 28; ++i) mpz_clear(T_mat[i]);
        free(T_mat);
        mpz_clear(detS); mpz_clear(g);
        return 0;
    }
    mpz_t *Sadj = Sadj_raw;  /* divide in place */
    for (int i = 0; i < 28 * 28; ++i) mpz_divexact(Sadj[i], Sadj[i], g);
    mpz_t lambda6;
    mpz_init(lambda6);
    mpz_divexact(lambda6, detS, g);
    mpz_clear(g); mpz_clear(detS);

    /* ---- Build PI directly into W (16 x 28). */
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 28; ++j) mpz_set_ui(W[i][j], 0);
    for (int u_idx = 0; u_idx < 6; ++u_idx) {
        int u[3] = {mono_d2[u_idx][0], mono_d2[u_idx][1], mono_d2[u_idx][2]};
        for (int t_idx = 0; t_idx < 15; ++t_idx) {
            if (mpz_sgn(f[t_idx]) == 0) continue;
            int sum_a = u[0] + mono_d4[t_idx][0];
            int sum_b = u[1] + mono_d4[t_idx][1];
            int jcol = idx_d6_tab[sum_a][sum_b];
            mpz_set(W[u_idx][jcol], f[t_idx]);
        }
    }
    for (int b = 0; b < 10; ++b) mpz_set_ui(W[6 + b][B6[b]], 1);

    /* ---- Build PSI_const, PSI_V[0..2] (28 x 16). */
    mpz_t *PSI_const = (mpz_t*)malloc(28 * 16 * sizeof(mpz_t));
    mpz_t *PSI_V[3];
    for (int i = 0; i < 28 * 16; ++i) mpz_init(PSI_const[i]);
    for (int ii = 0; ii < 3; ++ii) {
        PSI_V[ii] = (mpz_t*)malloc(28 * 16 * sizeof(mpz_t));
        for (int i = 0; i < 28 * 16; ++i) mpz_init(PSI_V[ii][i]);
    }
    for (int u_idx = 0; u_idx < 28; ++u_idx) {
        for (int t_idx = 0; t_idx < 6; ++t_idx) {
            int t_e[3] = {mono_d2[t_idx][0], mono_d2[t_idx][1], mono_d2[t_idx][2]};
            for (int ii = 0; ii < 3; ++ii) {
                /* Sij = Sadj[u_idx * 28 + 6*ii + t_idx] */
                if (t_e[ii] != 0) {
                    /* PSI_const[u_idx][t_idx] -= t[ii] * Sij */
                    mpz_t tmp;
                    mpz_init(tmp);
                    mpz_mul_ui(tmp, Sadj[u_idx * 28 + 6 * ii + t_idx], (unsigned long)t_e[ii]);
                    mpz_sub(PSI_const[u_idx * 16 + t_idx],
                            PSI_const[u_idx * 16 + t_idx], tmp);
                    mpz_clear(tmp);
                }
                mpz_set(PSI_V[ii][u_idx * 16 + t_idx], Sadj[u_idx * 28 + 6 * ii + t_idx]);
            }
        }
        for (int b_idx = 0; b_idx < 10; ++b_idx) {
            /* PSI_const[u_idx][6 + b_idx] = -Sadj[u_idx][18 + b_idx] */
            mpz_neg(PSI_const[u_idx * 16 + 6 + b_idx], Sadj[u_idx * 28 + 18 + b_idx]);
        }
    }
    for (int i = 0; i < 28 * 28; ++i) mpz_clear(Sadj[i]);
    free(Sadj);

    /* P0 = PSI_const - PSI_V[1] - PSI_V[2]
     * P1 = PSI_V[0] - PSI_V[1] */
    mpz_t *P0 = (mpz_t*)malloc(28 * 16 * sizeof(mpz_t));
    mpz_t *P1 = (mpz_t*)malloc(28 * 16 * sizeof(mpz_t));
    for (int i = 0; i < 28 * 16; ++i) {
        mpz_init(P0[i]); mpz_init(P1[i]);
        mpz_sub(P0[i], PSI_const[i], PSI_V[1][i]);
        mpz_sub(P0[i], P0[i], PSI_V[2][i]);
        mpz_sub(P1[i], PSI_V[0][i], PSI_V[1][i]);
    }
    for (int i = 0; i < 28 * 16; ++i) mpz_clear(PSI_const[i]);
    free(PSI_const);
    for (int ii = 0; ii < 3; ++ii) {
        for (int i = 0; i < 28 * 16; ++i) mpz_clear(PSI_V[ii][i]);
        free(PSI_V[ii]);
    }

    /* ---- Build tau_const, tau_i, tau_k via build_phi_components_mpz. */
    phi_comp_mpz_t pc;
    phi_comp_mpz_init(&pc);
    build_phi_components_mpz(&pc, f, 0, 1);

    mpz_t detA;
    mpz_init(detA);
    {
        mpz_t scratch[64];
        for (int i = 0; i < 64; ++i) mpz_init(scratch[i]);
        mpz_det8x8(detA, pc.A, scratch);
        for (int i = 0; i < 64; ++i) mpz_clear(scratch[i]);
    }
    if (mpz_sgn(detA) == 0) {
        phi_comp_mpz_clear(&pc);
        for (int i = 0; i < 28 * 16; ++i) { mpz_clear(P0[i]); mpz_clear(P1[i]); }
        free(P0); free(P1);
        for (int i = 0; i < 18 * 28; ++i) mpz_clear(T_mat[i]);
        free(T_mat);
        mpz_clear(detA); mpz_clear(lambda6);
        return 0;
    }

    /* adjA = adjugate(A) over Z (8x8). */
    mpz_t *adjA = (mpz_t*)malloc(64 * sizeof(mpz_t));
    for (int i = 0; i < 64; ++i) mpz_init(adjA[i]);
    {
        mpz_t det_ignored;
        mpz_init(det_ignored);
        mpz_t *A_buf = (mpz_t*)malloc(8 * 16 * sizeof(mpz_t));
        for (int i = 0; i < 8 * 16; ++i) mpz_init(A_buf[i]);
        adjugate_and_det_mpz(adjA, det_ignored, pc.A, 8, A_buf);
        for (int i = 0; i < 8 * 16; ++i) mpz_clear(A_buf[i]);
        free(A_buf);
        mpz_clear(det_ignored);
    }
    /* thetai = detA. */
    mpz_t thetai;
    mpz_init_set(thetai, detA);

    /* Bc, Bi, Bk = adjA (8x8) * M* (8x22). */
    mpz_t *Bc = (mpz_t*)malloc(8 * 22 * sizeof(mpz_t));
    mpz_t *Bi = (mpz_t*)malloc(8 * 22 * sizeof(mpz_t));
    mpz_t *Bk = (mpz_t*)malloc(8 * 22 * sizeof(mpz_t));
    for (int i = 0; i < 8 * 22; ++i) { mpz_init(Bc[i]); mpz_init(Bi[i]); mpz_init(Bk[i]); }
    mpz_matmul(Bc, adjA, pc.Mc, 8, 8, 22);
    mpz_matmul(Bi, adjA, pc.Mi, 8, 8, 22);
    mpz_matmul(Bk, adjA, pc.Mk, 8, 8, 22);
    for (int i = 0; i < 64; ++i) mpz_clear(adjA[i]);
    free(adjA);

    /* PHIc, PHIi, PHIk: 36 x 28 over Z. */
    mpz_t *PHIc = (mpz_t*)malloc(36 * 28 * sizeof(mpz_t));
    mpz_t *PHIi = (mpz_t*)malloc(36 * 28 * sizeof(mpz_t));
    mpz_t *PHIk = (mpz_t*)malloc(36 * 28 * sizeof(mpz_t));
    for (int i = 0; i < 36 * 28; ++i) { mpz_init(PHIc[i]); mpz_init(PHIi[i]); mpz_init(PHIk[i]); }

    int i_var = 0, j_var = 1;
    for (int s_coord = 0; s_coord < 36; ++s_coord) {
        int s[3] = {mono_d7_tab[s_coord][0], mono_d7_tab[s_coord][1], mono_d7_tab[s_coord][2]};
        if (s[i_var] > 0) {
            int si[3] = {s[0], s[1], s[2]};
            si[i_var] -= 1;
            int si_idx = idx_d6_tab[si[0]][si[1]];
            assert(si_idx >= 0);
            mpz_set(PHIc[s_coord * 28 + si_idx], thetai);
            mpz_set(PHIi[s_coord * 28 + si_idx], thetai);
        } else {
            int B_row = find_triple(pc.Sidx, 8, s[0], s[1], s[2]);
            assert(B_row >= 0);
            for (int jt = 0; jt < 22; ++jt) {
                int t[3] = {pc.Tidx[jt][0], pc.Tidx[jt][1], pc.Tidx[jt][2]};
                int ti[3] = {t[0], t[1], t[2]};
                ti[i_var] -= 1;
                assert(ti[i_var] >= 0);
                int ti_idx = idx_d6_tab[ti[0]][ti[1]];
                assert(ti_idx >= 0);
                mpz_set(PHIc[s_coord * 28 + ti_idx], Bc[B_row * 22 + jt]);
                mpz_set(PHIi[s_coord * 28 + ti_idx], Bi[B_row * 22 + jt]);
                mpz_set(PHIk[s_coord * 28 + ti_idx], Bk[B_row * 22 + jt]);
            }
        }
    }
    for (int i = 0; i < 8 * 22; ++i) { mpz_clear(Bc[i]); mpz_clear(Bi[i]); mpz_clear(Bk[i]); }
    free(Bc); free(Bi); free(Bk);

    /* Project to tau_? (28 x 28). */
    mpz_t *tau_c     = (mpz_t*)malloc(28 * 28 * sizeof(mpz_t));
    mpz_t *tau_i_mat = (mpz_t*)malloc(28 * 28 * sizeof(mpz_t));
    mpz_t *tau_k_mat = (mpz_t*)malloc(28 * 28 * sizeof(mpz_t));
    for (int i = 0; i < 28 * 28; ++i) { mpz_init(tau_c[i]); mpz_init(tau_i_mat[i]); mpz_init(tau_k_mat[i]); }
    for (int t_coord = 0; t_coord < 28; ++t_coord) {
        int t[3] = {mono_d6_tab[t_coord][0], mono_d6_tab[t_coord][1], mono_d6_tab[t_coord][2]};
        int w[3] = {t[0], t[1], t[2]};
        w[j_var] += 1;
        int w_coord = idx_d7_tab[w[0]][w[1]];
        for (int c = 0; c < 28; ++c) {
            mpz_set(tau_c[t_coord * 28 + c],     PHIc[w_coord * 28 + c]);
            mpz_set(tau_i_mat[t_coord * 28 + c], PHIi[w_coord * 28 + c]);
            mpz_set(tau_k_mat[t_coord * 28 + c], PHIk[w_coord * 28 + c]);
        }
    }
    for (int i = 0; i < 36 * 28; ++i) { mpz_clear(PHIc[i]); mpz_clear(PHIi[i]); mpz_clear(PHIk[i]); }
    free(PHIc); free(PHIi); free(PHIk);
    phi_comp_mpz_clear(&pc);

    /* T0 = tau_c - tau_k_mat;  T1 = tau_i_mat. */
    mpz_t *T0 = (mpz_t*)malloc(28 * 28 * sizeof(mpz_t));
    for (int i = 0; i < 28 * 28; ++i) {
        mpz_init(T0[i]);
        mpz_sub(T0[i], tau_c[i], tau_k_mat[i]);
    }
    for (int i = 0; i < 28 * 28; ++i) { mpz_clear(tau_c[i]); mpz_clear(tau_k_mat[i]); }
    free(tau_c); free(tau_k_mat);

    /* PI_T0 = W * T0  (16 x 28). */
    mpz_t *PI_T0 = (mpz_t*)malloc(16 * 28 * sizeof(mpz_t));
    mpz_t *PI_T1 = (mpz_t*)malloc(16 * 28 * sizeof(mpz_t));
    for (int i = 0; i < 16 * 28; ++i) { mpz_init(PI_T0[i]); mpz_init(PI_T1[i]); }
    /* Need W in flat form. */
    {
        mpz_t W_flat[16 * 28];
        for (int i = 0; i < 16 * 28; ++i) mpz_init(W_flat[i]);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 28; ++j) mpz_set(W_flat[i * 28 + j], W[i][j]);
        mpz_matmul(PI_T0, W_flat, T0, 16, 28, 28);
        mpz_matmul(PI_T1, W_flat, tau_i_mat, 16, 28, 28);
        for (int i = 0; i < 16 * 28; ++i) mpz_clear(W_flat[i]);
    }
    for (int i = 0; i < 28 * 28; ++i) { mpz_clear(T0[i]); mpz_clear(tau_i_mat[i]); }
    free(T0); free(tau_i_mat);

    /* M0 = PI_T0 * P0,  M2 = PI_T1 * P1,  M1 = PI_T0 * P1 + PI_T1 * P0. */
    mpz_t *M0_flat = (mpz_t*)malloc(16 * 16 * sizeof(mpz_t));
    mpz_t *M1_flat = (mpz_t*)malloc(16 * 16 * sizeof(mpz_t));
    mpz_t *M2_flat = (mpz_t*)malloc(16 * 16 * sizeof(mpz_t));
    mpz_t *tmp_flat = (mpz_t*)malloc(16 * 16 * sizeof(mpz_t));
    for (int i = 0; i < 16 * 16; ++i) { mpz_init(M0_flat[i]); mpz_init(M1_flat[i]);
                                         mpz_init(M2_flat[i]); mpz_init(tmp_flat[i]); }
    mpz_matmul(M0_flat, PI_T0, P0, 16, 28, 16);
    mpz_matmul(M2_flat, PI_T1, P1, 16, 28, 16);
    mpz_matmul(M1_flat, PI_T0, P1, 16, 28, 16);
    mpz_matmul(tmp_flat, PI_T1, P0, 16, 28, 16);
    for (int i = 0; i < 16 * 16; ++i) mpz_add(M1_flat[i], M1_flat[i], tmp_flat[i]);
    for (int i = 0; i < 16 * 16; ++i) mpz_clear(tmp_flat[i]);
    free(tmp_flat);
    for (int i = 0; i < 16 * 28; ++i) { mpz_clear(PI_T0[i]); mpz_clear(PI_T1[i]); }
    free(PI_T0); free(PI_T1);
    for (int i = 0; i < 28 * 16; ++i) { mpz_clear(P0[i]); mpz_clear(P1[i]); }
    free(P0); free(P1);

    /* Pack into M[16][16][3], applying substitution M(t) := M_old(-(t+2))
     * so that Cp = M(0)*M(1)*...*M(p-2).  With M_old(t) = m0 + m1*t + m2*t^2,
     * the substituted M(t) = (m0 - 2*m1 + 4*m2) + (-m1 + 4*m2)*t + m2*t^2. */
    {
        mpz_t two_m1, four_m2, neg_m1, new0, new1;
        mpz_inits(two_m1, four_m2, neg_m1, new0, new1, NULL);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                mpz_t *m0 = (mpz_t*)&M0_flat[i * 16 + j];
                mpz_t *m1 = (mpz_t*)&M1_flat[i * 16 + j];
                mpz_t *m2 = (mpz_t*)&M2_flat[i * 16 + j];
                mpz_mul_ui(two_m1, *m1, 2);
                mpz_mul_ui(four_m2, *m2, 4);
                mpz_neg(neg_m1, *m1);
                /* new0 = m0 - 2*m1 + 4*m2 */
                mpz_sub(new0, *m0, two_m1);
                mpz_add(new0, new0, four_m2);
                /* new1 = -m1 + 4*m2 */
                mpz_add(new1, neg_m1, four_m2);
                mpz_set(M[i][j][0], new0);
                mpz_set(M[i][j][1], new1);
                mpz_set(M[i][j][2], *m2);
            }
        }
        mpz_clears(two_m1, four_m2, neg_m1, new0, new1, NULL);
    }
    for (int i = 0; i < 16 * 16; ++i) { mpz_clear(M0_flat[i]); mpz_clear(M1_flat[i]); mpz_clear(M2_flat[i]); }
    free(M0_flat); free(M1_flat); free(M2_flat);

    /* ---- Compute D = 2 * lambda6 * theta_0 * theta_1.  theta_0 = thetai
     * (from (i,j) = (0,1)).  theta_1 = det of phi(1, 0). */
    mpz_t theta1;
    mpz_init(theta1);
    {
        phi_comp_mpz_t pc1;
        phi_comp_mpz_init(&pc1);
        build_phi_components_mpz(&pc1, f, 1, 0);
        mpz_t scratch[64];
        for (int i = 0; i < 64; ++i) mpz_init(scratch[i]);
        mpz_det8x8(theta1, pc1.A, scratch);
        for (int i = 0; i < 64; ++i) mpz_clear(scratch[i]);
        phi_comp_mpz_clear(&pc1);
    }
    mpz_set_ui(D, 2);
    mpz_mul(D, D, lambda6);
    mpz_mul(D, D, thetai);   /* theta_0 */
    mpz_mul(D, D, theta1);
    /* Hand lambda_6 to the caller for use with Remark 5.24 (remove a factor
     * of lambda_6 from each integer matrix product in the RemainderForest,
     * then divide once more by lambda_6 mod p to recover Cp). */
    mpz_set(lambda6_out, lambda6);
    mpz_clear(theta1); mpz_clear(thetai); mpz_clear(detA); mpz_clear(lambda6);

    for (int i = 0; i < 18 * 28; ++i) mpz_clear(T_mat[i]);
    free(T_mat);
    return 1;
}

/* ===========================================================================
 *
 *  Modular arithmetic helpers over F_p.
 *
 *  All functions assume p odd prime, p < 2^30, pinv = b32_minv(p), and that
 *  inputs are already reduced mod p (i.e. in [0, p-1]).
 *
 * =========================================================================== */

/* Modular inverse via Fermat's little theorem.  p prime, a != 0 mod p. */
static inline uint32_t mp_inv(uint32_t a, uint32_t p, uint64_t pinv) {
    return b32_exp_ui(a, p - 2, p, pinv);
}

/* ---------------------------------------------------------------------------
 *  Modular dense linear algebra.
 *
 *  All matrices are stored as flat row-major uint32_t arrays with a known
 *  number of rows and columns (passed explicitly).
 * --------------------------------------------------------------------------- */

/* C[i][j] = sum_k A[i][k] * B[k][j]  (mod p).  A is rA x cA, B is cA x cB. */
static void mp_matmul(uint32_t *C, uint32_t *A, uint32_t *B,
                      int rA, int cA, int cB,
                      uint32_t p, uint64_t pinv) {
    for (int i = 0; i < rA; ++i) {
        for (int j = 0; j < cB; ++j) {
            uint64_t acc = 0;
            for (int k = 0; k < cA; ++k) {
                acc += (uint64_t)A[i * cA + k] * B[k * cB + j];
                /* Each term < p^2 < 2^60; sum bounded by cA * p^2.  For
                 * cA <= 28 and p < 2^30 we have cA * p^2 < 2^65 — too big
                 * for uint64.  Reduce when needed. */
                if (acc >> 60) acc = b32_red(acc, p, pinv);
            }
            C[i * cB + j] = b32_red(acc, p, pinv);
        }
    }
}

/* Specialized 16x16 matmul: C = A * B, both 16x16, mod p < 2^30.
 *
 * With p < 2^30 each product term is < 2^60, and 16 such terms sum to
 * < 16 * 2^60 = 2^64.  This exactly fits a uint64_t with no intermediate
 * reductions, which makes the inner loop very tight. */
static void mp_matmul_16x16(uint32_t C[16 * 16],
                            uint32_t A[16 * 16],
                            uint32_t B[16 * 16],
                            uint32_t p, uint64_t pinv) {
    for (int i = 0; i < 16; ++i) {
        uint32_t *Ai = A + i * 16;
        for (int j = 0; j < 16; ++j) {
            uint64_t acc = 0;
            acc += (uint64_t)Ai[ 0] * B[ 0 * 16 + j];
            acc += (uint64_t)Ai[ 1] * B[ 1 * 16 + j];
            acc += (uint64_t)Ai[ 2] * B[ 2 * 16 + j];
            acc += (uint64_t)Ai[ 3] * B[ 3 * 16 + j];
            acc += (uint64_t)Ai[ 4] * B[ 4 * 16 + j];
            acc += (uint64_t)Ai[ 5] * B[ 5 * 16 + j];
            acc += (uint64_t)Ai[ 6] * B[ 6 * 16 + j];
            acc += (uint64_t)Ai[ 7] * B[ 7 * 16 + j];
            acc += (uint64_t)Ai[ 8] * B[ 8 * 16 + j];
            acc += (uint64_t)Ai[ 9] * B[ 9 * 16 + j];
            acc += (uint64_t)Ai[10] * B[10 * 16 + j];
            acc += (uint64_t)Ai[11] * B[11 * 16 + j];
            acc += (uint64_t)Ai[12] * B[12 * 16 + j];
            acc += (uint64_t)Ai[13] * B[13 * 16 + j];
            acc += (uint64_t)Ai[14] * B[14 * 16 + j];
            acc += (uint64_t)Ai[15] * B[15 * 16 + j];
            C[i * 16 + j] = b32_red(acc, p, pinv);
        }
    }
}

/* Invert n x n matrix A in place mod p via Gauss-Jordan.  A is destroyed.
 * On exit, AINV holds A^{-1}.  Returns 0 on success, -1 if singular.
 * scratch must have space for 2 * n * n uint32_t. */
static int mp_inverse(uint32_t *AINV, uint32_t *A, int n,
                      uint32_t p, uint64_t pinv, uint32_t *scratch) {
    /* Augment: B = [A | I], n rows, 2n cols. */
    uint32_t *B = scratch;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) B[i * 2 * n + j] = A[i * n + j];
        for (int j = 0; j < n; ++j) B[i * 2 * n + n + j] = (i == j) ? 1u : 0u;
    }
    for (int c = 0; c < n; ++c) {
        int piv = -1;
        for (int r = c; r < n; ++r) {
            if (B[r * 2 * n + c] != 0) { piv = r; break; }
        }
        if (piv < 0) return -1;
        if (piv != c) {
            for (int j = 0; j < 2 * n; ++j) {
                uint32_t tmp = B[c * 2 * n + j];
                B[c * 2 * n + j] = B[piv * 2 * n + j];
                B[piv * 2 * n + j] = tmp;
            }
        }
        uint32_t inv = mp_inv(B[c * 2 * n + c], p, pinv);
        for (int j = 0; j < 2 * n; ++j) {
            B[c * 2 * n + j] = b32_mul(B[c * 2 * n + j], inv, p, pinv);
        }
        for (int r = 0; r < n; ++r) {
            if (r == c) continue;
            uint32_t f = B[r * 2 * n + c];
            if (f == 0) continue;
            for (int j = 0; j < 2 * n; ++j) {
                /* B[r,j] = B[r,j] - f * B[c,j]  (mod p) */
                uint32_t prod = b32_mul(f, B[c * 2 * n + j], p, pinv);
                B[r * 2 * n + j] = b32_sub(B[r * 2 * n + j], prod, p);
            }
        }
    }
    /* Extract right half. */
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            AINV[i * n + j] = B[i * 2 * n + n + j];
    return 0;
}

/* find_pivot_cols (modp): greedy left-to-right pivot scan.  Output: array
 * pivots[] gets pivot column indices (in increasing order); *npiv set to
 * the rank.  Caller provides scratch >= rows * cols + cols uint32_t. */
static void mp_find_pivot_cols(int *pivots, int *npiv,
                               uint32_t *M, int rows, int cols,
                               uint32_t p, uint64_t pinv,
                               uint32_t *scratch) {
    uint32_t *A = scratch;
    for (int i = 0; i < rows * cols; ++i) A[i] = M[i];
    int r = 0;
    *npiv = 0;
    for (int c = 0; c < cols; ++c) {
        if (r >= rows) break;
        int piv = -1;
        for (int i = r; i < rows; ++i) {
            if (A[i * cols + c] != 0) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != r) {
            for (int j = c; j < cols; ++j) {
                uint32_t tmp = A[r * cols + j];
                A[r * cols + j] = A[piv * cols + j];
                A[piv * cols + j] = tmp;
            }
        }
        uint32_t inv = mp_inv(A[r * cols + c], p, pinv);
        for (int j = c; j < cols; ++j) {
            A[r * cols + j] = b32_mul(A[r * cols + j], inv, p, pinv);
        }
        for (int i = 0; i < rows; ++i) {
            if (i == r) continue;
            uint32_t f = A[i * cols + c];
            if (f == 0) continue;
            for (int j = c; j < cols; ++j) {
                uint32_t prod = b32_mul(f, A[r * cols + j], p, pinv);
                A[i * cols + j] = b32_sub(A[i * cols + j], prod, p);
            }
        }
        pivots[(*npiv)++] = c;
        r++;
    }
}

/* ---------------------------------------------------------------------------
 *  Nondegeneracy check (mod p).
 *
 *  Three vertex coefs nonzero, three edge polynomials squarefree.  Edge
 *  polynomials are exactly degree 4 (leading coef = vertex coef nonzero),
 *  so we can use the closed-form quartic discriminant.
 * --------------------------------------------------------------------------- */

/* Closed-form discriminant of a quartic e4 t^4 + e3 t^3 + ... + e0 (mod p).
 * Inputs are already in [0, p-1]. */
static uint32_t mp_quartic_disc(uint32_t e0, uint32_t e1, uint32_t e2,
                                uint32_t e3, uint32_t e4,
                                uint32_t p, uint64_t pinv) {
    /* Variables matching the formula (a, b, c, d, e) = (e4, e3, e2, e1, e0). */
    uint32_t a = e4, b = e3, c = e2, d = e1, e = e0;

    /* Compute each term reducing as we go; only at the end add them up. */
    uint32_t a2 = b32_sqr(a, p, pinv);
    uint32_t a3 = b32_mul(a2, a, p, pinv);
    uint32_t b2 = b32_sqr(b, p, pinv);
    uint32_t b3 = b32_mul(b2, b, p, pinv);
    uint32_t b4 = b32_sqr(b2, p, pinv);
    uint32_t c2 = b32_sqr(c, p, pinv);
    uint32_t c3 = b32_mul(c2, c, p, pinv);
    uint32_t c4 = b32_sqr(c2, p, pinv);
    uint32_t d2 = b32_sqr(d, p, pinv);
    uint32_t d3 = b32_mul(d2, d, p, pinv);
    uint32_t d4 = b32_sqr(d2, p, pinv);
    uint32_t e2_ = b32_sqr(e, p, pinv);
    uint32_t e3_ = b32_mul(e2_, e, p, pinv);

    /* Helper: t_term <- coef * a * b * c * ... mod p. */
    /* We just spell each term out. */
    uint32_t T;
    uint32_t result = 0;

#define ADD(coef_si)  do { \
    int64_t cs = (coef_si); \
    if (cs >= 0) { uint32_t cu = b32_red_si(cs, p, pinv); \
                   result = b32_add(result, b32_mul(cu, T, p, pinv), p); } \
    else        { uint32_t cu = b32_red_si(-cs, p, pinv); \
                   result = b32_sub(result, b32_mul(cu, T, p, pinv), p); } \
} while (0)

    /* +256 a^3 e^3 */
    T = b32_mul(a3, e3_, p, pinv);                                ADD(256);
    /* -192 a^2 b d e^2 */
    T = b32_mul(a2, b32_mul(b, b32_mul(d, e2_, p, pinv), p, pinv), p, pinv); ADD(-192);
    /* -128 a^2 c^2 e^2 */
    T = b32_mul(a2, b32_mul(c2, e2_, p, pinv), p, pinv);          ADD(-128);
    /* +144 a^2 c d^2 e */
    T = b32_mul(a2, b32_mul(c, b32_mul(d2, e, p, pinv), p, pinv), p, pinv);  ADD(144);
    /* -27 a^2 d^4 */
    T = b32_mul(a2, d4, p, pinv);                                 ADD(-27);
    /* +144 a b^2 c e^2 */
    T = b32_mul(a, b32_mul(b2, b32_mul(c, e2_, p, pinv), p, pinv), p, pinv); ADD(144);
    /* -6 a b^2 d^2 e */
    T = b32_mul(a, b32_mul(b2, b32_mul(d2, e, p, pinv), p, pinv), p, pinv);  ADD(-6);
    /* -80 a b c^2 d e */
    T = b32_mul(a, b32_mul(b, b32_mul(c2, b32_mul(d, e, p, pinv), p, pinv), p, pinv), p, pinv);
    ADD(-80);
    /* +18 a b c d^3 */
    T = b32_mul(a, b32_mul(b, b32_mul(c, d3, p, pinv), p, pinv), p, pinv);   ADD(18);
    /* +16 a c^4 e */
    T = b32_mul(a, b32_mul(c4, e, p, pinv), p, pinv);             ADD(16);
    /* -4 a c^3 d^2 */
    T = b32_mul(a, b32_mul(c3, d2, p, pinv), p, pinv);            ADD(-4);
    /* -27 b^4 e^2 */
    T = b32_mul(b4, e2_, p, pinv);                                ADD(-27);
    /* +18 b^3 c d e */
    T = b32_mul(b3, b32_mul(c, b32_mul(d, e, p, pinv), p, pinv), p, pinv);   ADD(18);
    /* -4 b^3 d^3 */
    T = b32_mul(b3, d3, p, pinv);                                 ADD(-4);
    /* -4 b^2 c^3 e */
    T = b32_mul(b2, b32_mul(c3, e, p, pinv), p, pinv);            ADD(-4);
    /* +b^2 c^2 d^2 */
    T = b32_mul(b2, b32_mul(c2, d2, p, pinv), p, pinv);           ADD(1);
#undef ADD

    return result;
}

/* Verify the form F (15 reduced coefs in [0,p-1]) is nondegenerate mod p:
 * three vertex coefs nonzero AND three edge quartics squarefree. */
static int verify_nondegenerate_u32(uint32_t F[15],
                                    uint32_t p, uint64_t pinv) {
    /* Vertex coefs: x^4 = idx 0, y^4 = idx 10, z^4 = idx 14. */
    if (F[0] == 0 || F[10] == 0 || F[14] == 0) return 0;
    /* Edge f(t,1,0): coefs of x^a y^b z^0 with a + b = 4, increasing in b.
     * b = 0..4 -> idx (4,0,0),(3,1,0),(2,2,0),(1,3,0),(0,4,0)
     *           = idx 0,1,3,6,10.  Polynomial in t = x:  f[10]+f[6]t+f[3]t^2+f[1]t^3+f[0]t^4.
     * (treating t as the x variable, with y=1, z=0; constant term has b=4). */
    uint32_t d;
    /* f(t,1,0) as polynomial in t: e0=F[10], e1=F[6], e2=F[3], e3=F[1], e4=F[0] */
    d = mp_quartic_disc(F[10], F[6], F[3], F[1], F[0], p, pinv);
    if (d == 0) return 0;
    /* f(0,t,1) as polynomial in t (y -> t, x=0, z=1):
     *   f[14] + f[13]t + f[12]t^2 + f[11]t^3 + f[10]t^4 */
    d = mp_quartic_disc(F[14], F[13], F[12], F[11], F[10], p, pinv);
    if (d == 0) return 0;
    /* f(1,0,t) as polynomial in t (z -> t, x=1, y=0):
     *   f[0] + f[2]t + f[5]t^2 + f[9]t^3 + f[14]t^4 */
    d = mp_quartic_disc(F[0], F[2], F[5], F[9], F[14], p, pinv);
    if (d == 0) return 0;
    return 1;
}

/* ---------------------------------------------------------------------------
 *  Degree-2 / degree-6 / degree-7 monomial tables.
 * --------------------------------------------------------------------------- */

/* mono_d6[i] -> (a,b,c) at degree 6, lex string order, i in [0, 28).
 * (Definitions are at file scope; see forward declarations near the top.) */
static int mono_tabs_initialized = 0;

static void init_mono_tables(void) {
    if (mono_tabs_initialized) return;
    int idx = 0;
    for (int a = 6; a >= 0; --a) {
        for (int b = 6 - a; b >= 0; --b) {
            int c = 6 - a - b;
            mono_d6_tab[idx][0] = a;
            mono_d6_tab[idx][1] = b;
            mono_d6_tab[idx][2] = c;
            ++idx;
        }
    }
    assert(idx == 28);
    for (int a = 0; a < 7; ++a)
        for (int b = 0; b < 7; ++b)
            idx_d6_tab[a][b] = -1;
    for (int i = 0; i < 28; ++i) {
        idx_d6_tab[mono_d6_tab[i][0]][mono_d6_tab[i][1]] = i;
    }
    idx = 0;
    for (int a = 7; a >= 0; --a) {
        for (int b = 7 - a; b >= 0; --b) {
            mono_d7_tab[idx][0] = a;
            mono_d7_tab[idx][1] = b;
            mono_d7_tab[idx][2] = 7 - a - b;
            ++idx;
        }
    }
    assert(idx == 36);
    for (int a = 0; a < 8; ++a)
        for (int b = 0; b < 8; ++b)
            idx_d7_tab[a][b] = -1;
    for (int i = 0; i < 36; ++i) {
        idx_d7_tab[mono_d7_tab[i][0]][mono_d7_tab[i][1]] = i;
    }
    mono_tabs_initialized = 1;
}

/* ---------------------------------------------------------------------------
 *  _phi_components for d = 4, mod p.
 *
 *  Builds A (8x8), Mc, Mi, Mk (each 8x22) along with Sidx (8 triples) and
 *  Tidx (22 triples).  See Python `_phi_components` for the spec.
 * --------------------------------------------------------------------------- */

typedef struct {
    uint32_t A[8 * 8];        /* 8 x 8 over F_p */
    uint32_t Mc[8 * 22];      /* 8 x 22 */
    uint32_t Mi[8 * 22];
    uint32_t Mk[8 * 22];
    int8_t   U[4][3];
    int8_t   Sidx[8][3];
    int8_t   Tidx[22][3];
    int      i, j, k;
} phi_comp_t;

/* Helper: lex string compare on 3-tuples (decreasing-a, decreasing-b). */
static int cmp_lex(int v[3], int w[3]) {
    if (v[0] != w[0]) return (v[0] > w[0]) ? -1 : 1;
    if (v[1] != w[1]) return (v[1] > w[1]) ? -1 : 1;
    return 0;
}

/* Sort an array of 3-tuples in lex string order in place (small N, simple
 * insertion sort). */
static void sort_lex(int8_t arr[][3], int n) {
    for (int i = 1; i < n; ++i) {
        int8_t key[3] = {arr[i][0], arr[i][1], arr[i][2]};
        int kk[3] = {key[0], key[1], key[2]};
        int j = i - 1;
        while (j >= 0) {
            int aa[3] = {arr[j][0], arr[j][1], arr[j][2]};
            if (cmp_lex(aa, kk) > 0) {
                arr[j+1][0] = arr[j][0];
                arr[j+1][1] = arr[j][1];
                arr[j+1][2] = arr[j][2];
                --j;
            } else break;
        }
        arr[j+1][0] = key[0]; arr[j+1][1] = key[1]; arr[j+1][2] = key[2];
    }
}

/* Linear search in a sorted array of triples; returns -1 if not found. */
static int find_triple(int8_t arr[][3], int n, int a, int b, int c) {
    for (int i = 0; i < n; ++i)
        if (arr[i][0] == a && arr[i][1] == b && arr[i][2] == c) return i;
    return -1;
}

static void build_phi_components(phi_comp_t *out, uint32_t F[15],
                                 int i, int j, uint32_t p, uint64_t pinv) {
    int k = ((-i - j) % 3 + 3) % 3;
    int m = -2;  /* canonical interior representative; (m+1) = -1 */
    out->i = i; out->j = j; out->k = k;


    /* U = sorted([a*e_k - (a+1-d)*e_j for a in 0..d-1]) */
    int8_t U_unsorted[4][3];
    for (int a = 0; a < 4; ++a) {
        int v[3] = {0,0,0};
        v[k] += a;
        v[j] += -(a + 1 - 4);
        U_unsorted[a][0] = v[0]; U_unsorted[a][1] = v[1]; U_unsorted[a][2] = v[2];
    }
    /* Copy to a contiguous 2D array and sort. */
    sort_lex(U_unsorted, 4);
    for (int a = 0; a < 4; ++a) {
        out->U[a][0] = U_unsorted[a][0];
        out->U[a][1] = U_unsorted[a][1];
        out->U[a][2] = U_unsorted[a][2];
    }

    /* Sidx = sorted([c*e_k - (c+1-2d)*e_j for c in 0..2d-1]) */
    int8_t S_unsorted[8][3];
    for (int c = 0; c < 8; ++c) {
        int v[3] = {0,0,0};
        v[k] += c;
        v[j] += -(c + 1 - 8);
        S_unsorted[c][0] = v[0]; S_unsorted[c][1] = v[1]; S_unsorted[c][2] = v[2];
    }
    sort_lex(S_unsorted, 8);
    for (int c = 0; c < 8; ++c) {
        out->Sidx[c][0] = S_unsorted[c][0];
        out->Sidx[c][1] = S_unsorted[c][1];
        out->Sidx[c][2] = S_unsorted[c][2];
    }

    /* Tidx = sorted({u + t : u in U, t in mono_d4 with t[i] != 0}) */
    /* Generate, dedupe, sort.  At most 4 * 12 = 48 candidates; final size 22. */
    int8_t T_unsorted[64][3];
    int n_T = 0;
    for (int a = 0; a < 4; ++a) {
        for (int t = 0; t < 15; ++t) {
            int t_e[3] = {mono_d4[t][0], mono_d4[t][1], mono_d4[t][2]};
            if (t_e[i] == 0) continue;
            int v[3] = {out->U[a][0] + t_e[0],
                        out->U[a][1] + t_e[1],
                        out->U[a][2] + t_e[2]};
            /* check duplicate */
            int dup = 0;
            for (int q = 0; q < n_T; ++q) {
                if (T_unsorted[q][0] == v[0] && T_unsorted[q][1] == v[1] && T_unsorted[q][2] == v[2]) {
                    dup = 1; break;
                }
            }
            if (!dup) {
                T_unsorted[n_T][0] = v[0];
                T_unsorted[n_T][1] = v[1];
                T_unsorted[n_T][2] = v[2];
                ++n_T;
            }
        }
    }
    assert(n_T == 22);
    sort_lex(T_unsorted, 22);
    for (int q = 0; q < 22; ++q) {
        out->Tidx[q][0] = T_unsorted[q][0];
        out->Tidx[q][1] = T_unsorted[q][1];
        out->Tidx[q][2] = T_unsorted[q][2];
    }

    /* Zero matrices. */
    for (int q = 0; q < 64; ++q) out->A[q] = 0;
    for (int q = 0; q < 8 * 22; ++q) {
        out->Mc[q] = 0; out->Mi[q] = 0; out->Mk[q] = 0;
    }

    /* For each (a in 0..d-1) and each nonzero coef ft of f at exp t,
     * compute u_plus_t = U[a] + t and update A or M*. */
    for (int a = 0; a < 4; ++a) {
        int u[3] = {out->U[a][0], out->U[a][1], out->U[a][2]};
        for (int tt = 0; tt < 15; ++tt) {
            uint32_t ft = F[tt];
            if (ft == 0) continue;
            int t_e[3] = {mono_d4[tt][0], mono_d4[tt][1], mono_d4[tt][2]};
            int upt[3] = {u[0] + t_e[0], u[1] + t_e[1], u[2] + t_e[2]};
            if (t_e[i] == 0) {
                /* into A. */
                int gc = find_triple(out->Sidx, 8, upt[0], upt[1], upt[2]);
                assert(gc >= 0);
                /* A[2a][gc] += ft */
                out->A[(2*a) * 8 + gc] = b32_add(out->A[(2*a)*8 + gc], ft, p);
                /* A[2a+1][gc] += t[k] * ft */
                uint32_t v = b32_mul((uint32_t)t_e[k], ft, p, pinv);
                out->A[(2*a+1)*8 + gc] = b32_add(out->A[(2*a+1)*8 + gc], v, p);
            } else {
                int gc = find_triple(out->Tidx, 22, upt[0], upt[1], upt[2]);
                assert(gc >= 0);
                /* Mc[2a][gc] += ((m+1) * t[i] - 1) * ft  with m+1 = -1 */
                int64_t coef = (int64_t)((m + 1) * t_e[i] - 1) * (int64_t)ft;
                uint32_t v = b32_red_si(coef, p, pinv);
                out->Mc[(2*a)*22 + gc] = b32_add(out->Mc[(2*a)*22 + gc], v, p);
                /* Mi[2a][gc] += -ft */
                v = b32_sub(0, ft, p);
                out->Mi[(2*a)*22 + gc] = b32_add(out->Mi[(2*a)*22 + gc], v, p);
                /* Mc[2a+1][gc] += (-u[k] * t[i] - t[k]) * ft */
                coef = ((int64_t)-u[k] * t_e[i] - t_e[k]) * (int64_t)ft;
                v = b32_red_si(coef, p, pinv);
                out->Mc[(2*a+1)*22 + gc] = b32_add(out->Mc[(2*a+1)*22 + gc], v, p);
                /* Mi[2a+1][gc] += -t[k] * ft */
                coef = (int64_t)(-t_e[k]) * (int64_t)ft;
                v = b32_red_si(coef, p, pinv);
                out->Mi[(2*a+1)*22 + gc] = b32_add(out->Mi[(2*a+1)*22 + gc], v, p);
                /* Mk[2a+1][gc] += t[i] * ft */
                v = b32_mul((uint32_t)t_e[i], ft, p, pinv);
                out->Mk[(2*a+1)*22 + gc] = b32_add(out->Mk[(2*a+1)*22 + gc], v, p);
            }
        }
    }
}

/* ---------------------------------------------------------------------------
 *  build_tau (mod p).  Produces three 28x28 mod-p matrices: tau_const,
 *  tau_i, tau_k (matching the Python `_build_tau`).
 *
 *  Implementation:
 *    - call build_phi_components for (i, j) with i = 0, j = 1.
 *    - compute adjA = adjugate(A) mod p.  Since A is 8x8, adjA = det(A) *
 *      A^{-1} mod p.  We compute det(A) via mp_inverse's intermediate det
 *      (we'll factor it: A * adjA = det(A) * I, so adjA = det(A) * Ainv).
 *    - thetai = det(A); must be nonzero (else degenerate).
 *    - Bc, Bi, Bk = adjA * M*.
 *    - Build PHIc, PHIi, PHIk (36 x 28) by routing rows.
 *    - Project to tau_? (28 x 28) by t -> w = t + e_j.
 * --------------------------------------------------------------------------- */

/* Compute determinant of n x n matrix mod p, destroying it.  Returns det
 * in [0, p-1]; returns 0 if singular. */
static uint32_t mp_det_destructive(uint32_t *A, int n,
                                   uint32_t p, uint64_t pinv) {
    uint32_t det = 1;
    int sign = 1;
    for (int c = 0; c < n; ++c) {
        if (A[c * n + c] == 0) {
            int piv = -1;
            for (int r = c + 1; r < n; ++r) {
                if (A[r * n + c] != 0) { piv = r; break; }
            }
            if (piv < 0) return 0;
            for (int j = 0; j < n; ++j) {
                uint32_t tmp = A[c * n + j];
                A[c * n + j] = A[piv * n + j];
                A[piv * n + j] = tmp;
            }
            sign = -sign;
        }
        det = b32_mul(det, A[c * n + c], p, pinv);
        uint32_t inv = mp_inv(A[c * n + c], p, pinv);
        for (int j = c; j < n; ++j) {
            A[c * n + j] = b32_mul(A[c * n + j], inv, p, pinv);
        }
        for (int r = c + 1; r < n; ++r) {
            uint32_t f = A[r * n + c];
            if (f == 0) continue;
            for (int j = c; j < n; ++j) {
                uint32_t prod = b32_mul(f, A[c * n + j], p, pinv);
                A[r * n + j] = b32_sub(A[r * n + j], prod, p);
            }
        }
    }
    return sign < 0 ? b32_neg(det, p) : det;
}

static int build_tau(uint32_t tau_c[28*28], uint32_t tau_i_mat[28*28],
                     uint32_t tau_k_mat[28*28],
                     uint32_t *theta_out,
                     uint32_t F[15], int i_var, int j_var,
                     uint32_t p, uint64_t pinv) {
    init_mono_tables();
    phi_comp_t pc;
    build_phi_components(&pc, F, i_var, j_var, p, pinv);
    int kvar = pc.k;

    /* Compute det(A) via a destructive copy. */
    uint32_t Acopy[64];
    for (int q = 0; q < 64; ++q) Acopy[q] = pc.A[q];
    uint32_t detA = mp_det_destructive(Acopy, 8, p, pinv);
    if (detA == 0) return -1;
    *theta_out = detA;

    /* adjA = det(A) * A^{-1}.  Compute A^{-1}. */
    uint32_t Ainv[64];
    uint32_t scratch[2 * 8 * 8];
    if (mp_inverse(Ainv, pc.A, 8, p, pinv, scratch) != 0) return -1;
    uint32_t adjA[64];
    for (int q = 0; q < 64; ++q) adjA[q] = b32_mul(detA, Ainv[q], p, pinv);

    /* Bc, Bi, Bk = adjA (8x8) * M* (8x22). */
    uint32_t Bc[8*22], Bi[8*22], Bk[8*22];
    mp_matmul(Bc, adjA, pc.Mc, 8, 8, 22, p, pinv);
    mp_matmul(Bi, adjA, pc.Mi, 8, 8, 22, p, pinv);
    mp_matmul(Bk, adjA, pc.Mk, 8, 8, 22, p, pinv);

    /* PHIc, PHIi, PHIk: 36 x 28 mod p, indexed by (s_coord in D7, c in D6). */
    uint32_t *PHIc = (uint32_t*)calloc(36 * 28, sizeof(uint32_t));
    uint32_t *PHIi = (uint32_t*)calloc(36 * 28, sizeof(uint32_t));
    uint32_t *PHIk = (uint32_t*)calloc(36 * 28, sizeof(uint32_t));

    for (int s_coord = 0; s_coord < 36; ++s_coord) {
        int s[3] = {mono_d7_tab[s_coord][0], mono_d7_tab[s_coord][1], mono_d7_tab[s_coord][2]};
        if (s[i_var] > 0) {
            int si[3] = {s[0], s[1], s[2]};
            si[i_var] -= 1;
            int si_idx = idx_d6_tab[si[0]][si[1]];
            assert(si_idx >= 0);
            PHIc[s_coord * 28 + si_idx] = detA;
            PHIi[s_coord * 28 + si_idx] = detA;
            /* PHIk row remains zero. */
        } else {
            int B_row = find_triple(pc.Sidx, 8, s[0], s[1], s[2]);
            assert(B_row >= 0);
            for (int jt = 0; jt < 22; ++jt) {
                int t[3] = {pc.Tidx[jt][0], pc.Tidx[jt][1], pc.Tidx[jt][2]};
                int ti[3] = {t[0], t[1], t[2]};
                ti[i_var] -= 1;
                assert(ti[i_var] >= 0);
                int ti_idx = idx_d6_tab[ti[0]][ti[1]];
                assert(ti_idx >= 0);
                PHIc[s_coord * 28 + ti_idx] = Bc[B_row * 22 + jt];
                PHIi[s_coord * 28 + ti_idx] = Bi[B_row * 22 + jt];
                PHIk[s_coord * 28 + ti_idx] = Bk[B_row * 22 + jt];
            }
        }
    }

    /* tau_? has (t_coord, c) entry = PHI?[w_coord, c] where w = t + e_j.
     * t in D6 (28 entries), w in D7 (36 entries). */
    for (int t_coord = 0; t_coord < 28; ++t_coord) {
        int t[3] = {mono_d6_tab[t_coord][0], mono_d6_tab[t_coord][1], mono_d6_tab[t_coord][2]};
        int w[3] = {t[0], t[1], t[2]};
        w[j_var] += 1;
        int w_coord = idx_d7_tab[w[0]][w[1]];
        assert(w_coord >= 0);
        for (int c = 0; c < 28; ++c) {
            tau_c[t_coord * 28 + c]   = PHIc[w_coord * 28 + c];
            tau_i_mat[t_coord*28 + c] = PHIi[w_coord * 28 + c];
            tau_k_mat[t_coord*28 + c] = PHIk[w_coord * 28 + c];
        }
    }
    free(PHIc); free(PHIi); free(PHIk);
    (void)kvar;
    return 0;
}

/* ===========================================================================
 *  spq_recurrence_u32 (public)
 * =========================================================================== */

int spq_recurrence_u32(uint32_t M[16][16][3], uint32_t W[16][28],
                       uint32_t f[15],
                       uint32_t p, uint64_t pinv) {
    init_mono_tables();

    /* Caller has pre-reduced f mod p; use directly. */
    uint32_t *F = f;

    /* Cheap sanity check: vertex coefficients nonzero.  Caller is expected
     * to have normalized; deeper failures (D=0 in tau-system) are caught
     * later by the natural failure path. */
    if (F[0] == 0 || F[10] == 0 || F[14] == 0) return 0;

    /* ---- Build T (18 x 28) ---- */
    uint32_t *T_mat = (uint32_t*)calloc(18 * 28, sizeof(uint32_t));
    /* For each i in {0,1,2}, each u in mono_d2 (6 entries), each t in
     * mono_d4 (15 entries) with t[i] != 0 and F[t] != 0:
     *   T_mat[6*i + u_idx][D6_idx(u + t)] = (t[i] * F[t]) mod p. */
    for (int i = 0; i < 3; ++i) {
        for (int u_idx = 0; u_idx < 6; ++u_idx) {
            int u[3] = {mono_d2[u_idx][0], mono_d2[u_idx][1], mono_d2[u_idx][2]};
            for (int t_idx = 0; t_idx < 15; ++t_idx) {
                int t_e[3] = {mono_d4[t_idx][0], mono_d4[t_idx][1], mono_d4[t_idx][2]};
                if (t_e[i] == 0) continue;
                uint32_t ft = F[t_idx];
                if (ft == 0) continue;
                int sum_a = u[0] + t_e[0];
                int sum_b = u[1] + t_e[1];
                int jcol = idx_d6_tab[sum_a][sum_b];
                assert(jcol >= 0);
                uint32_t val = b32_mul((uint32_t)t_e[i], ft, p, pinv);
                T_mat[(6*i + u_idx) * 28 + jcol] = val;
            }
        }
    }

    /* ---- Find pivots and B6 ---- */
    int pivots[28];
    int npiv;
    {
        uint32_t *scratch_pi = (uint32_t*)malloc(18 * 28 * sizeof(uint32_t));
        mp_find_pivot_cols(pivots, &npiv, T_mat, 18, 28, p, pinv, scratch_pi);
        free(scratch_pi);
    }
    if (npiv != 18) {
        free(T_mat);
        return 0;
    }
    int piv_set[28] = {0};
    for (int i = 0; i < 18; ++i) piv_set[pivots[i]] = 1;
    int B6[10];
    int n_B6 = 0;
    for (int c = 0; c < 28; ++c)
        if (!piv_set[c]) B6[n_B6++] = c;
    assert(n_B6 == 10);

    /* ---- Build S = stack(T, J) and invert mod p ---- */
    uint32_t *S = (uint32_t*)calloc(28 * 28, sizeof(uint32_t));
    for (int i = 0; i < 18 * 28; ++i) S[i] = T_mat[i];
    for (int b = 0; b < 10; ++b) S[(18 + b) * 28 + B6[b]] = 1;

    uint32_t *Sadj = (uint32_t*)calloc(28 * 28, sizeof(uint32_t));
    {
        uint32_t *scratch_inv = (uint32_t*)malloc(2 * 28 * 28 * sizeof(uint32_t));
        if (mp_inverse(Sadj, S, 28, p, pinv, scratch_inv) != 0) {
            free(scratch_inv); free(Sadj); free(S); free(T_mat);
            return 0;
        }
        free(scratch_inv);
    }
    free(S);
    /* "lambda6 = 1" effectively: Sadj here = S^{-1}, not the primitive
     * adjugate; but Cp is invariant under unit scaling (Fermat). */

    /* ---- Build PI (16 x 28) directly into W ---- */
    for (int i = 0; i < 16 * 28; ++i) ((uint32_t*)W)[i] = 0;
    /* First 6 rows: f * x^u for u in mono_d2. */
    for (int u_idx = 0; u_idx < 6; ++u_idx) {
        int u[3] = {mono_d2[u_idx][0], mono_d2[u_idx][1], mono_d2[u_idx][2]};
        for (int t_idx = 0; t_idx < 15; ++t_idx) {
            uint32_t ft = F[t_idx];
            if (ft == 0) continue;
            int sum_a = u[0] + mono_d4[t_idx][0];
            int sum_b = u[1] + mono_d4[t_idx][1];
            int jcol = idx_d6_tab[sum_a][sum_b];
            assert(jcol >= 0);
            W[u_idx][jcol] = ft;
        }
    }
    /* Rows 6 .. 15: identity-like, 1 in column B6[b]. */
    for (int b = 0; b < 10; ++b) {
        W[6 + b][B6[b]] = 1;
    }

    /* ---- Build PSI symbolically: PSI_const + V0 P0 + V1 P1 + V2 P2 ----
     * PSI_const, PSI_V[0..2] are 28 x 16 mod p.
     * For each u_idx in 0..27 and t_idx in 0..5 (i.e. t in mono_d2):
     *   for ii in 0..2:
     *     Sij = Sadj[u_idx][6*ii + t_idx]
     *     PSI_const[u_idx][t_idx] -= t[ii] * Sij
     *     PSI_V[ii][u_idx][t_idx] = Sij
     * For each b_idx in 0..9 and b in B6:
     *     PSI_const[u_idx][6 + b_idx] = -Sadj[u_idx][18 + b_idx]
     *
     * Then substitute V0 = t, V1 = -1 - t, V2 = -1:
     *   P0(t) = PSI_const - PSI_V[1] - PSI_V[2]
     *   P1(t) = PSI_V[0] - PSI_V[1]    (coefficient of t)
     */
    uint32_t *PSI_const = (uint32_t*)calloc(28 * 16, sizeof(uint32_t));
    uint32_t *PSI_V[3];
    for (int ii = 0; ii < 3; ++ii) PSI_V[ii] = (uint32_t*)calloc(28 * 16, sizeof(uint32_t));

    for (int u_idx = 0; u_idx < 28; ++u_idx) {
        for (int t_idx = 0; t_idx < 6; ++t_idx) {
            int t_e[3] = {mono_d2[t_idx][0], mono_d2[t_idx][1], mono_d2[t_idx][2]};
            for (int ii = 0; ii < 3; ++ii) {
                uint32_t Sij = Sadj[u_idx * 28 + 6 * ii + t_idx];
                /* PSI_const -= t[ii] * Sij */
                if (t_e[ii] != 0 && Sij != 0) {
                    uint32_t v = b32_mul((uint32_t)t_e[ii], Sij, p, pinv);
                    PSI_const[u_idx * 16 + t_idx] =
                        b32_sub(PSI_const[u_idx * 16 + t_idx], v, p);
                }
                PSI_V[ii][u_idx * 16 + t_idx] = Sij;
            }
        }
        for (int b_idx = 0; b_idx < 10; ++b_idx) {
            uint32_t Sij = Sadj[u_idx * 28 + 18 + b_idx];
            /* PSI_const[u_idx][6 + b_idx] = -Sij */
            PSI_const[u_idx * 16 + 6 + b_idx] = b32_sub(0, Sij, p);
        }
    }

    /* P0 = PSI_const - PSI_V[1] - PSI_V[2]
     * P1 = PSI_V[0] - PSI_V[1]                                          */
    uint32_t *P0 = (uint32_t*)malloc(28 * 16 * sizeof(uint32_t));
    uint32_t *P1 = (uint32_t*)malloc(28 * 16 * sizeof(uint32_t));
    for (int q = 0; q < 28 * 16; ++q) {
        uint32_t v = b32_sub(PSI_const[q], PSI_V[1][q], p);
        v = b32_sub(v, PSI_V[2][q], p);
        P0[q] = v;
        P1[q] = b32_sub(PSI_V[0][q], PSI_V[1][q], p);
    }
    free(PSI_const);
    for (int ii = 0; ii < 3; ++ii) free(PSI_V[ii]);
    free(Sadj);

    /* ---- Build tau_const, tau_i, tau_k via build_tau (i=0, j=1).
     * Substitute V0 = t, V2 = -1: T0 = tau_const - tau_k, T1 = tau_i. */
    uint32_t *tau_c     = (uint32_t*)malloc(28 * 28 * sizeof(uint32_t));
    uint32_t *tau_i_mat = (uint32_t*)malloc(28 * 28 * sizeof(uint32_t));
    uint32_t *tau_k_mat = (uint32_t*)malloc(28 * 28 * sizeof(uint32_t));
    uint32_t theta;
    if (build_tau(tau_c, tau_i_mat, tau_k_mat, &theta, F, 0, 1, p, pinv) != 0) {
        free(tau_c); free(tau_i_mat); free(tau_k_mat);
        free(P0); free(P1); free(T_mat);
        return 0;
    }

    uint32_t *T0 = (uint32_t*)malloc(28 * 28 * sizeof(uint32_t));
    uint32_t *T1 = tau_i_mat;  /* alias; we'll free it as T1 */
    for (int q = 0; q < 28 * 28; ++q) T0[q] = b32_sub(tau_c[q], tau_k_mat[q], p);
    free(tau_c); free(tau_k_mat);

    /* ---- Compute M(t) = PI * tau(t) * PSI(t) ----
     * PI is W (16 x 28), reuse it (read-only from here on).
     * PI_T0 = PI * T0   (16 x 28)
     * PI_T1 = PI * T1
     * M0 = PI_T0 * P0   (16 x 16) -- coefficient of t^0
     * M1 = PI_T0 * P1 + PI_T1 * P0
     * M2 = PI_T1 * P1
     */
    uint32_t *PI_T0 = (uint32_t*)malloc(16 * 28 * sizeof(uint32_t));
    uint32_t *PI_T1 = (uint32_t*)malloc(16 * 28 * sizeof(uint32_t));
    mp_matmul(PI_T0, (uint32_t*)W, T0, 16, 28, 28, p, pinv);
    mp_matmul(PI_T1, (uint32_t*)W, T1, 16, 28, 28, p, pinv);
    free(T0); free(T1);  /* T1 = tau_i_mat */

    uint32_t *M0 = (uint32_t*)malloc(16 * 16 * sizeof(uint32_t));
    uint32_t *M1 = (uint32_t*)malloc(16 * 16 * sizeof(uint32_t));
    uint32_t *M2 = (uint32_t*)malloc(16 * 16 * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t*)malloc(16 * 16 * sizeof(uint32_t));

    mp_matmul(M0, PI_T0, P0, 16, 28, 16, p, pinv);
    mp_matmul(M2, PI_T1, P1, 16, 28, 16, p, pinv);
    mp_matmul(M1, PI_T0, P1, 16, 28, 16, p, pinv);
    mp_matmul(tmp, PI_T1, P0, 16, 28, 16, p, pinv);
    for (int q = 0; q < 16 * 16; ++q)
        M1[q] = b32_add(M1[q], tmp[q], p);

    free(tmp); free(P0); free(P1); free(PI_T0); free(PI_T1);

    /* Pack into M[16][16][3], applying substitution M(t) := M_old(-(t+2))
     * so that Cp = M(0)*M(1)*...*M(p-2).  With M_old(t) = m0 + m1*t + m2*t^2,
     * the substituted M(t) = (m0 - 2*m1 + 4*m2) + (-m1 + 4*m2)*t + m2*t^2. */
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            uint32_t m0 = M0[i * 16 + j];
            uint32_t m1 = M1[i * 16 + j];
            uint32_t m2 = M2[i * 16 + j];
            /* 2*m1, 4*m2 mod p (each < p so 2x/4x stay < 4p, reduce naively) */
            uint32_t two_m1 = b32_add(m1, m1, p);
            uint32_t four_m2 = b32_add(m2, m2, p);
            four_m2 = b32_add(four_m2, four_m2, p);
            uint32_t neg_m1 = m1 ? (p - m1) : 0;
            /* new m0 = m0 - 2*m1 + 4*m2 */
            uint32_t new0 = b32_sub(m0, two_m1, p);
            new0 = b32_add(new0, four_m2, p);
            /* new m1 = -m1 + 4*m2 */
            uint32_t new1 = b32_add(neg_m1, four_m2, p);
            /* new m2 = m2 */
            M[i][j][0] = new0;
            M[i][j][1] = new1;
            M[i][j][2] = m2;
        }
    }
    free(M0); free(M1); free(M2);
    free(T_mat);
    return 1;
}

/* ===========================================================================
 *  spq_compute_Cp_u32 (public)
 *
 *  Cp = prod_{j = 0 .. p-2} M(j)  (mod p)
 *
 *  where M(j) = M[i][s][0] + j * M[i][s][1] + j^2 * M[i][s][2].
 *
 *  The dominant cost is (p - 1) multiplications of 16x16 mod-p matrices.
 *  Each 16x16 matmul is ~16^3 = 4096 multiply-adds; totaling 4096 * (p - 1)
 *  for the whole computation.
 *
 *  Optimizations:
 *    - Maintain j and j^2 incrementally instead of computing j*j every step.
 *    - Build M(j) into a flat 16*16 buffer and call mp_matmul directly.
 *    - Use a double-buffer for Cp to avoid copying.
 * =========================================================================== */

void spq_compute_Cp_u32(uint32_t Cp[16][16],
                    uint32_t M[16][16][3],
                    uint32_t p, uint64_t pinv) {
    /* Cp <- I */
    uint32_t Cp_buf[2][16 * 16];
    int cur = 0;
    for (int i = 0; i < 16 * 16; ++i) Cp_buf[cur][i] = 0;
    for (int i = 0; i < 16; ++i) Cp_buf[cur][i * 16 + i] = 1;

    uint32_t Mj[16 * 16];

    /* j ranges from 0 up to p-2.  We multiply on the right by M(j) at each
     * step.  Maintain j and j^2 mod p incrementally. */
    uint32_t j  = 0;
    uint32_t j2 = 0;
    /* Pre-flatten M[i][s][k] into three planes for cache-friendly Mj build. */
    uint32_t M0[16 * 16], M1[16 * 16], M2[16 * 16];
    for (int i = 0; i < 16; ++i) {
        for (int s = 0; s < 16; ++s) {
            M0[i * 16 + s] = M[i][s][0];
            M1[i * 16 + s] = M[i][s][1];
            M2[i * 16 + s] = M[i][s][2];
        }
    }

    for (uint32_t step = 0; step < p - 1; ++step) {
        /* Mj[i*16+s] = M0 + j*M1 + j2*M2 mod p.
         * Each summand < p^2; total < 3*p^2 < 2^62. */
        for (int i = 0; i < 16; ++i) {
            for (int s = 0; s < 16; ++s) {
                int q = i * 16 + s;
                uint64_t v = M0[q]
                           + (uint64_t)j  * M1[q]
                           + (uint64_t)j2 * M2[q];
                Mj[q] = b32_red(v, p, pinv);
            }
        }
        /* Cp_new = Cp_old * Mj */
        int nxt = 1 - cur;
        mp_matmul_16x16(Cp_buf[nxt], Cp_buf[cur], Mj, p, pinv);
        cur = nxt;

        /* Update (j, j^2) for next step (j' = j + 1):
         *   j2_new = (j+1)^2 = j^2 + 2j + 1 = j2 + 2j + 1 (mod p). */
        uint32_t two_j = b32_add(j, j, p);
        j2 = b32_add(j2, two_j, p);
        j2 = b32_add(j2, 1, p);
        j  = (j + 1 == p) ? 0 : (j + 1);
    }

    /* Cp <- Cp_buf[cur] (no negation in new convention). */
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            Cp[i][j] = Cp_buf[cur][i * 16 + j];
        }
    }
}

/* ===========================================================================
 *  spq_final_u32 (public)
 *
 *  Final stage of Algorithm 5.10:  Ap = Cartier-Manin(f) given Cp and W.
 *
 *  Three columns of Ap are read off from three vectors:
 *    column 0:  Cp * (W * a1)
 *    column 1:  solve_mod(Cp, W * a2)
 *    column 2:  Cp * (W * a3)
 *
 *  where the a's are length-28 vectors built from Q^(p-1)[*, 0] and
 *  Q^(2p-1)[*, 0] for two 8x8 companion matrices Q_a, Q_b derived from the
 *  squared edge polynomials f(0,1,t)^2 and f(1,0,t)^2.
 *
 *  Each column of Ap has 3 entries chosen at specific D2 indices.
 * =========================================================================== */

/* mat_pow_modp: B = A^n mod p, A is sz x sz.  scratch must have space for
 * 2*sz*sz uint32_t. */
static void mat_pow_modp(uint32_t *B, uint32_t *A, int sz, uint64_t n,
                         uint32_t p, uint64_t pinv, uint32_t *scratch) {
    uint32_t *base = scratch;
    uint32_t *tmp  = scratch + sz * sz;

    /* B <- I */
    for (int i = 0; i < sz * sz; ++i) B[i] = 0;
    for (int i = 0; i < sz; ++i) B[i * sz + i] = 1;
    /* base <- A (already reduced) */
    for (int i = 0; i < sz * sz; ++i) base[i] = A[i];

    while (n) {
        if (n & 1) {
            mp_matmul(tmp, B, base, sz, sz, sz, p, pinv);
            for (int i = 0; i < sz * sz; ++i) B[i] = tmp[i];
        }
        n >>= 1;
        if (n) {
            mp_matmul(tmp, base, base, sz, sz, sz, p, pinv);
            for (int i = 0; i < sz * sz; ++i) base[i] = tmp[i];
        }
    }
}

/* Build the 8x8 companion matrix Q for g = h^2 where h has degree-4
 * coefficients h[0..4] (lowest-to-highest in t).  Layout of g:
 *   g[k] = sum_{i+j=k} h[i] * h[j], for k in [0, 8].
 * Q acts via x -> Q*x where the first row of Q is -g[1..8] / g[0] mod p,
 * and the subdiagonal is identity. */
static int make_Q_matrix(uint32_t Q[64], uint32_t h[5],
                         uint32_t p, uint64_t pinv) {
    uint32_t g[9] = {0};
    for (int i = 0; i <= 4; ++i) {
        for (int j = 0; j <= 4; ++j) {
            uint64_t v = (uint64_t)h[i] * h[j];
            g[i + j] = b32_add(g[i + j], b32_red(v, p, pinv), p);
        }
    }
    if (g[0] == 0) return -1;  /* leading coef of h squared is zero -> degenerate */
    uint32_t g0_inv = mp_inv(g[0], p, pinv);
    for (int i = 0; i < 64; ++i) Q[i] = 0;
    for (int j = 0; j < 8; ++j) {
        uint32_t v = b32_mul(g[j + 1], g0_inv, p, pinv);
        Q[0 * 8 + j] = b32_sub(0, v, p);  /* -g[j+1]/g[0] */
    }
    for (int j = 0; j < 7; ++j) Q[(j + 1) * 8 + j] = 1;
    return 0;
}

/* solve_mod: solve A * x = b over F_p in place; A is rows x cols.  Returns
 * 0 on success, -1 if inconsistent.  Output x has length cols.  Caller
 * provides aug (rows * (cols+1)) scratch. */
static int mp_solve(uint32_t *x, uint32_t *A, uint32_t *b,
                    int rows, int cols, uint32_t p, uint64_t pinv,
                    uint32_t *aug) {
    /* aug[i * (cols+1) + j] = A[i][j] for j < cols, else b[i]. */
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) aug[i * (cols + 1) + j] = A[i * cols + j];
        aug[i * (cols + 1) + cols] = b[i];
    }
    int pivots[64];   /* enough for cols up to 64 */
    assert(cols <= 64);
    int npiv = 0;
    int r = 0;
    for (int c = 0; c < cols; ++c) {
        if (r >= rows) break;
        int piv = -1;
        for (int i = r; i < rows; ++i) {
            if (aug[i * (cols + 1) + c] != 0) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != r) {
            for (int j = 0; j <= cols; ++j) {
                uint32_t tmp = aug[r * (cols + 1) + j];
                aug[r * (cols + 1) + j] = aug[piv * (cols + 1) + j];
                aug[piv * (cols + 1) + j] = tmp;
            }
        }
        uint32_t inv = mp_inv(aug[r * (cols + 1) + c], p, pinv);
        for (int j = 0; j <= cols; ++j)
            aug[r * (cols + 1) + j] = b32_mul(aug[r * (cols + 1) + j], inv, p, pinv);
        for (int i = 0; i < rows; ++i) {
            if (i == r) continue;
            uint32_t f = aug[i * (cols + 1) + c];
            if (f == 0) continue;
            for (int j = 0; j <= cols; ++j) {
                uint32_t prod = b32_mul(f, aug[r * (cols + 1) + j], p, pinv);
                aug[i * (cols + 1) + j] = b32_sub(aug[i * (cols + 1) + j], prod, p);
            }
        }
        pivots[npiv++] = c;
        ++r;
    }
    for (int i = r; i < rows; ++i)
        if (aug[i * (cols + 1) + cols] != 0) return -1;
    for (int j = 0; j < cols; ++j) x[j] = 0;
    for (int k = 0; k < npiv; ++k) x[pivots[k]] = aug[k * (cols + 1) + cols];
    return 0;
}

/* mat-vec mod p, no overflow check needed since we use the same accumulator
 * pattern as mp_matmul. */
static void mp_matvec(uint32_t *y, uint32_t *A, uint32_t *x,
                      int rows, int cols, uint32_t p, uint64_t pinv) {
    for (int i = 0; i < rows; ++i) {
        uint64_t acc = 0;
        for (int k = 0; k < cols; ++k) {
            acc += (uint64_t)A[i * cols + k] * x[k];
            if (acc >> 60) acc = b32_red(acc, p, pinv);
        }
        y[i] = b32_red(acc, p, pinv);
    }
}

void spq_final_u32(uint32_t Ap[3][3],
               uint32_t f[15],
               uint32_t Cp[16][16],
               uint32_t W[16][28],
               uint32_t p, uint64_t pinv) {
    init_mono_tables();

    /* Caller has pre-reduced f mod p. */
    uint32_t *F = f;

    uint32_t c400 = F[0];   /* (4,0,0) */
    uint32_t c040 = F[10];  /* (0,4,0) */
    uint32_t c031 = F[11];  /* (0,3,1) */

    uint32_t inv_c040 = mp_inv(c040, p, pinv);
    uint32_t inv_c040_2 = b32_sqr(inv_c040, p, pinv);
    uint32_t inv_c400 = mp_inv(c400, p, pinv);

    /* ---- Build Q_a from h_a = f(0, 1, t) coefficients in increasing-t order.
     * Edge polys f(0, 1, t):  e0 = F[(0,4,0)] = F[10]
     *                         e1 = F[(0,3,1)] = F[11]
     *                         e2 = F[(0,2,2)] = F[12]
     *                         e3 = F[(0,1,3)] = F[13]
     *                         e4 = F[(0,0,4)] = F[14]
     */
    uint32_t h_a[5] = {F[10], F[11], F[12], F[13], F[14]};
    uint32_t h_b[5] = {F[ 0], F[ 2], F[ 5], F[ 9], F[14]};

    uint32_t Q_a[64], Q_b[64];
    if (make_Q_matrix(Q_a, h_a, p, pinv) != 0 ||
        make_Q_matrix(Q_b, h_b, p, pinv) != 0) {
        /* Should not happen if f is nondegenerate. */
        for (int i = 0; i < 9; ++i) ((uint32_t*)Ap)[i] = 0;
        return;
    }

    uint32_t scratch[2 * 64];
    uint32_t Q_a_pm1[64], Q_a_p2[64], Q_a_2pm1[64], Q_b_pm1[64];
    mat_pow_modp(Q_a_pm1, Q_a, 8, (uint64_t)p - 1, p, pinv, scratch);
    /* Q_a^(2p-2) = (Q_a_pm1)^2 */
    mp_matmul(Q_a_p2, Q_a_pm1, Q_a_pm1, 8, 8, 8, p, pinv);
    /* Q_a^(2p-1) = Q_a_p2 * Q_a */
    mp_matmul(Q_a_2pm1, Q_a_p2, Q_a, 8, 8, 8, p, pinv);
    mat_pow_modp(Q_b_pm1, Q_b, 8, (uint64_t)p - 1, p, pinv, scratch);

    /* ---- Indices we need from D2 (lex string order):
     *  (1,1,0) is index 1
     *  (2,0,0) is index 0
     *  (0,2,0) is index 3
     *  (0,1,1) is index 4
     *  (1,0,1) is index 2
     */
    enum { I_2_0_0 = 0, I_1_1_0 = 1, I_1_0_1 = 2, I_0_2_0 = 3, I_0_1_1 = 4, I_0_0_2 = 5 };

    /* ---- Step 1a/1c: build a1 and a3, both indexed at u = (0, 6-j, j)
     * for j = 0..6.  D6 index for (0, 6-j, j) = idx_d6_tab[0][6-j]. */
    uint32_t a1[28] = {0};
    uint32_t a3[28] = {0};
    for (int j = 0; j < 7; ++j) {
        int idx = idx_d6_tab[0][6 - j];
        /* a1[idx] = Q_a_pm1[j][0] * c031 * inv_c040^2  +  Q_a_2pm1[j][0] * inv_c040 */
        uint32_t qpm1 = Q_a_pm1[j * 8 + 0];
        uint32_t q2pm1 = Q_a_2pm1[j * 8 + 0];
        uint32_t t1 = b32_mul(qpm1, c031, p, pinv);
        t1 = b32_mul(t1, inv_c040_2, p, pinv);
        uint32_t t2 = b32_mul(q2pm1, inv_c040, p, pinv);
        a1[idx] = b32_add(t1, t2, p);
        /* a3[idx] = Q_a_pm1[j][0] * inv_c040 */
        a3[idx] = b32_mul(qpm1, inv_c040, p, pinv);
    }

    /* ---- Step 1b: a2 indexed at (6-j, 0, j) for j = 0..6.
     * D6 index for (6-j, 0, j) = idx_d6_tab[6-j][0]. */
    uint32_t a2[28] = {0};
    for (int j = 0; j < 7; ++j) {
        int idx = idx_d6_tab[6 - j][0];
        uint32_t qpm1 = Q_b_pm1[j * 8 + 0];
        a2[idx] = b32_mul(qpm1, inv_c400, p, pinv);
    }

    /* ---- Step 2a: temp1 = Cp * (W * a1)  (length 16) */
    uint32_t Wa1[16], temp1[16];
    mp_matvec(Wa1, (uint32_t*)W, a1, 16, 28, p, pinv);
    mp_matvec(temp1, (uint32_t*)Cp, Wa1, 16, 16, p, pinv);

    /* ---- Step 2c: temp3 = Cp * (W * a3) */
    uint32_t Wa3[16], temp3[16];
    mp_matvec(Wa3, (uint32_t*)W, a3, 16, 28, p, pinv);
    mp_matvec(temp3, (uint32_t*)Cp, Wa3, 16, 16, p, pinv);

    /* ---- Step 2b: solve Cp * x = W * a2 */
    uint32_t Wa2[16], temp2[16];
    mp_matvec(Wa2, (uint32_t*)W, a2, 16, 28, p, pinv);
    uint32_t aug[16 * 17];
    if (mp_solve(temp2, (uint32_t*)Cp, Wa2, 16, 16, p, pinv, aug) != 0) {
        /* Should not happen for nondegenerate (Cp is invertible).  Fall back
         * to zeros. */
        for (int q = 0; q < 16; ++q) temp2[q] = 0;
    }

    /* ---- Read off A_p ----
     *   A[0][0] = temp1[(0,1,1)]   A[0][1] = temp2[(1,0,1)]   A[0][2] = temp3[(0,1,1)]
     *   A[1][0] = temp1[(1,1,0)]   A[1][1] = temp2[(2,0,0)]   A[1][2] = temp3[(1,1,0)]
     *   A[2][0] = temp1[(0,2,0)]   A[2][1] = temp2[(1,1,0)]   A[2][2] = temp3[(0,2,0)]
     */
    /* With the new convention Cp = M(0)*M(1)*...*M(p-2) (no negation),
     * Ap entries derived linearly from Cp need a sign flip relative to the
     * legacy convention where Cp was the negated product. */
    Ap[0][0] = temp1[I_0_1_1] ? (p - temp1[I_0_1_1]) : 0;
    Ap[1][0] = temp1[I_1_1_0] ? (p - temp1[I_1_1_0]) : 0;
    Ap[2][0] = temp1[I_0_2_0] ? (p - temp1[I_0_2_0]) : 0;

    Ap[0][1] = temp2[I_1_0_1] ? (p - temp2[I_1_0_1]) : 0;
    Ap[1][1] = temp2[I_2_0_0] ? (p - temp2[I_2_0_0]) : 0;
    Ap[2][1] = temp2[I_1_1_0] ? (p - temp2[I_1_1_0]) : 0;

    Ap[0][2] = temp3[I_0_1_1] ? (p - temp3[I_0_1_1]) : 0;
    Ap[1][2] = temp3[I_1_1_0] ? (p - temp3[I_1_1_0]) : 0;
    Ap[2][2] = temp3[I_0_2_0] ? (p - temp3[I_0_2_0]) : 0;
}


/* ===========================================================================
 *  mpz reduction helpers (public).
 *
 *  Reduce a single mpz or an array of 15 mpz coefficients into uint32_t /
 *  uint64_t mod p.  The u64 versions output in Montgomery form (scaled by
 *  2^64 mod p).
 * =========================================================================== */

uint32_t spq_reduce_mpz_u32(mpz_t f, uint32_t p) {
    return (uint32_t)mpz_fdiv_ui(f, p);
}

uint64_t spq_reduce_mpz_u64(mpz_t f, uint64_t p) {
    /* mpz_fdiv_ui takes unsigned long which on x86_64 is 64-bit. */
    uint64_t r = (uint64_t)mpz_fdiv_ui(f, p);
    return m64_from_ui(r, p);
}

void spq_reduce_f_mpz_u32(uint32_t out[15], mpz_t f[15], uint32_t p) {
    for (int i = 0; i < 15; ++i) out[i] = (uint32_t)mpz_fdiv_ui(f[i], p);
}

void spq_reduce_f_mpz_u64(uint64_t out[15], mpz_t f[15], uint64_t p) {
    for (int i = 0; i < 15; ++i) {
        uint64_t r = (uint64_t)mpz_fdiv_ui(f[i], p);
        out[i] = m64_from_ui(r, p);
    }
}

/* ===========================================================================
 *  spq_cm_matrices_mpz (public)
 *
 *  Cartier-Manin matrices for every prime p in [5, B) at which the curve
 *  X: f = 0 has good reduction.  Accepts mpz_t input so f can have
 *  arbitrarily large coefficients.
 *
 *  *matrices and *primes are malloc'd; caller must free both.  On return:
 *    *matrices : 9 * (*n_primes) uint32_t (row-major 3x3 per prime).
 *    *primes   : (*n_primes) uint32_t, increasing.
 *
 *  Returns 1 on success, 0 if the curve is singular over Q.  Primes where f
 *  is singular mod p are silently skipped.
 *
 *  Implementation:
 *    1. g = spq_normalize_mpz(f)        (Z-normalize once)
 *    2. (M0, W0, D0) = spq_recurrence_mpz(g)
 *    3. For each prime p in [5, B):
 *         - reduce f mod p and check disc != 0 (skip bad primes)
 *         - if p does not divide D0: reduce M0, W0, g mod p and run
 *           spq_compute_Cp_u32 + spq_final_u32 (fast path).
 *         - else: fall back to spq_cm_matrix_u32 on f reduced mod p
 *           (which does its own Fp-normalize + per-prime recurrence).
 * =========================================================================== */

int spq_cm_matrices_mpz(uint32_t **matrices, uint32_t **primes, int *n_primes,
                        mpz_t f[15], uint32_t B) {
    *matrices = NULL; *primes = NULL; *n_primes = 0;
    if (B < 5) return 1;

    init_mono_tables();

    /* Step 1: Z-normalize f → g. */
    mpz_t g[15];
    for (int i = 0; i < 15; ++i) mpz_init(g[i]);
    spq_normalize_mpz(g, f);

    /* Step 2: Recurrence over Z on the normalized g. */
    mpz_t M0[16][16][3];
    mpz_t W0[16][28];
    mpz_t D0, lambda6;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            for (int k = 0; k < 3; ++k) mpz_init(M0[i][j][k]);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 28; ++j) mpz_init(W0[i][j]);
    mpz_init(D0);
    mpz_init(lambda6);

    int rv_rec = spq_recurrence_mpz(M0, W0, D0, lambda6, g);
    if (!rv_rec) {
        /* Curve is singular over Q (shouldn't happen after normalize on a
         * smooth curve, but guard anyway). */
        for (int i = 0; i < 15; ++i) mpz_clear(g[i]);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j)
                for (int k = 0; k < 3; ++k) mpz_clear(M0[i][j][k]);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 28; ++j) mpz_clear(W0[i][j]);
        mpz_clear(D0); mpz_clear(lambda6);
        return 0;
    }

    /* Allocate output (worst case: every value up to B is prime). */
    uint32_t *out_matrices = (uint32_t*)malloc(9 * (size_t)B * sizeof(uint32_t));
    uint32_t *out_primes = (uint32_t*)malloc((size_t)B * sizeof(uint32_t));
    if (!out_matrices || !out_primes) {
        free(out_matrices); free(out_primes);
        for (int i = 0; i < 15; ++i) mpz_clear(g[i]);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j)
                for (int k = 0; k < 3; ++k) mpz_clear(M0[i][j][k]);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 28; ++j) mpz_clear(W0[i][j]);
        mpz_clear(D0); mpz_clear(lambda6);
        return 0;
    }
    int n_keep = 0;

    /* Step 3: per-prime loop. */
    for (uint32_t p = 5; p < B; ++p) {
        /* Trial-division primality. */
        int is_prime = 1;
        for (uint32_t d = 2; d * d <= p; ++d)
            if (p % d == 0) { is_prime = 0; break; }
        if (!is_prime) continue;

        uint64_t pinv = ((__uint128_t)1 << 64) / p;

        /* Reduce f mod p (int32 buffer, fits since p < 2^30). */
        long f_red[15];
        for (int i = 0; i < 15; ++i) f_red[i] = mpz_fdiv_ui(f[i], p);

        /* Skip primes of bad reduction (p | disc(f)). */
        if (!spq_disc_u32(f_red, p, pinv)) continue;

        uint32_t Ap[3][3];

        if (!mpz_divisible_ui_p(D0, p)) {
            /* Fast path: reduce the once-computed (M0, W0) and g mod p, and
             * finish with spq_compute_Cp_u32 + spq_final_u32. */
            uint32_t M_p[16][16][3], W_p[16][28], g_p[15];
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j)
                    for (int k = 0; k < 3; ++k)
                        M_p[i][j][k] = (uint32_t)mpz_fdiv_ui(M0[i][j][k], p);
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 28; ++j)
                    W_p[i][j] = (uint32_t)mpz_fdiv_ui(W0[i][j], p);
            for (int i = 0; i < 15; ++i)
                g_p[i] = (uint32_t)mpz_fdiv_ui(g[i], p);

            uint32_t Cp[16][16];
            spq_compute_Cp_u32(Cp, M_p, p, pinv);
            spq_final_u32(Ap, g_p, Cp, W_p, p, pinv);
        } else {
            /* p divides D0: the Z-recurrence isn't valid mod p.  Fall back to
             * the per-prime full pipeline which does its own Fp normalize. */
            if (!spq_cm_matrix_u32(Ap, f_red, p)) continue;
        }

        out_primes[n_keep] = p;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                out_matrices[9 * n_keep + 3*i + j] = Ap[i][j];
        n_keep++;
    }

    *matrices = out_matrices;
    *primes = out_primes;
    *n_primes = n_keep;

    /* Cleanup. */
    for (int i = 0; i < 15; ++i) mpz_clear(g[i]);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            for (int k = 0; k < 3; ++k) mpz_clear(M0[i][j][k]);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 28; ++j) mpz_clear(W0[i][j]);
    mpz_clear(D0); mpz_clear(lambda6);
    return 1;
}


/* ===========================================================================
 *  spq_normalize_Fp (public)
 *
 *  Random search over GL_3(F_p) for U such that f(U.v) is nondegenerate
 *  mod p.  In practice this succeeds in a handful of attempts.
 * =========================================================================== */

/* Apply U mod p to f mod p.  All inputs/outputs are reduced mod p (in
 * [0, p-1]).  Mirrors apply_subst_general but mod p with int32 arithmetic
 * via b32_red. */
static void apply_subst_modp(uint32_t g_out[15], uint32_t F[15],
                             uint32_t U[9],
                             uint32_t p, uint64_t pinv) {
    /* powX[d], powY[d], powZ[d]: degree-d homogeneous polys in 3 vars. */
    int sizes[5];
    for (int d = 0; d <= 4; ++d) sizes[d] = mono_count(d);
    uint32_t *powX[5], *powY[5], *powZ[5];
    for (int d = 0; d <= 4; ++d) {
        powX[d] = (uint32_t*)calloc(sizes[d], sizeof(uint32_t));
        powY[d] = (uint32_t*)calloc(sizes[d], sizeof(uint32_t));
        powZ[d] = (uint32_t*)calloc(sizes[d], sizeof(uint32_t));
    }
    powX[0][0] = 1; powY[0][0] = 1; powZ[0][0] = 1;
    for (int j = 0; j < 3; ++j) {
        powX[1][j] = U[0 * 3 + j];
        powY[1][j] = U[1 * 3 + j];
        powZ[1][j] = U[2 * 3 + j];
    }
    for (int d = 2; d <= 4; ++d) {
        for (int q = 0; q < sizes[d - 1]; ++q) {
            int aa, bb, cc;
            idx_to_abc(d - 1, q, &aa, &bb, &cc);
            for (int j = 0; j < 3; ++j) {
                int na = aa, nb = bb, nc = cc;
                if (j == 0) na += 1; else if (j == 1) nb += 1; else nc += 1;
                int idx = mono_idx(d, na, nb, nc);
                if (powX[d-1][q] && powX[1][j]) {
                    uint32_t v = b32_mul(powX[d-1][q], powX[1][j], p, pinv);
                    powX[d][idx] = b32_add(powX[d][idx], v, p);
                }
                if (powY[d-1][q] && powY[1][j]) {
                    uint32_t v = b32_mul(powY[d-1][q], powY[1][j], p, pinv);
                    powY[d][idx] = b32_add(powY[d][idx], v, p);
                }
                if (powZ[d-1][q] && powZ[1][j]) {
                    uint32_t v = b32_mul(powZ[d-1][q], powZ[1][j], p, pinv);
                    powZ[d][idx] = b32_add(powZ[d][idx], v, p);
                }
            }
        }
    }

    for (int q = 0; q < 15; ++q) g_out[q] = 0;
    uint32_t tmp1[15];
    uint32_t tmp2[15];

    for (int k = 0; k < 15; ++k) {
        if (F[k] == 0) continue;
        int a = mono_d4[k][0], b = mono_d4[k][1], c = mono_d4[k][2];
        int sab = mono_count(a + b);
        for (int q = 0; q < sab; ++q) tmp1[q] = 0;
        for (int qa = 0; qa < sizes[a]; ++qa) {
            if (powX[a][qa] == 0) continue;
            int xi, xj, xk;
            idx_to_abc(a, qa, &xi, &xj, &xk);
            for (int qb = 0; qb < sizes[b]; ++qb) {
                if (powY[b][qb] == 0) continue;
                int yi, yj, yk;
                idx_to_abc(b, qb, &yi, &yj, &yk);
                int idx = mono_idx(a + b, xi + yi, xj + yj, xk + yk);
                uint32_t v = b32_mul(powX[a][qa], powY[b][qb], p, pinv);
                tmp1[idx] = b32_add(tmp1[idx], v, p);
            }
        }
        for (int q = 0; q < 15; ++q) tmp2[q] = 0;
        for (int q1 = 0; q1 < sab; ++q1) {
            if (tmp1[q1] == 0) continue;
            int t1i, t1j, t1k;
            idx_to_abc(a + b, q1, &t1i, &t1j, &t1k);
            for (int qc = 0; qc < sizes[c]; ++qc) {
                if (powZ[c][qc] == 0) continue;
                int zi, zj, zk;
                idx_to_abc(c, qc, &zi, &zj, &zk);
                int idx = mono_idx_d4(t1i + zi, t1j + zj, t1k + zk);
                uint32_t v = b32_mul(tmp1[q1], powZ[c][qc], p, pinv);
                tmp2[idx] = b32_add(tmp2[idx], v, p);
            }
        }
        for (int q = 0; q < 15; ++q) {
            if (tmp2[q] == 0) continue;
            uint32_t v = b32_mul(F[k], tmp2[q], p, pinv);
            g_out[q] = b32_add(g_out[q], v, p);
        }
    }
    for (int d = 0; d <= 4; ++d) { free(powX[d]); free(powY[d]); free(powZ[d]); }
}

void spq_normalize_u32(uint32_t g[15], long f[15], uint32_t p, uint64_t pinv) {
    init_mono_tables();
    /* Reduce f mod p. */
    uint32_t F[15];
    for (int i = 0; i < 15; ++i) F[i] = b32_red_si(f[i], p, pinv);

    if (verify_nondegenerate_u32(F, p, pinv)) {
        for (int i = 0; i < 15; ++i) g[i] = (int32_t)F[i];
        return;
    }

    spq_rng_state = 0xC0FFEEC0DEDABA77ULL;   // reset to ensure deterministic output

    int max_attempts = 1 << 20;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        /* Generate a random invertible 3x3 matrix mod p. */
        uint32_t U[9];
        int got = 0;
        for (int sub = 0; sub < 50 && !got; ++sub) {
            for (int i = 0; i < 9; ++i) {
                U[i] = (uint32_t)(spq_xorshift64() % (uint64_t)p);
            }
            /* det mod p: compute as 32-bit mod-p arithmetic. */
            int64_t aa = (int64_t)U[0], bb = (int64_t)U[1], cc = (int64_t)U[2];
            int64_t dd = (int64_t)U[3], ee = (int64_t)U[4], ff = (int64_t)U[5];
            int64_t gg = (int64_t)U[6], hh = (int64_t)U[7], ii = (int64_t)U[8];
            /* 3x3 determinant mod p via b32_red of the unsigned int64 expression. */
            uint64_t det_u = 0;
            uint32_t v;
            v = b32_mul(U[4], U[8], p, pinv);
            v = b32_sub(v, b32_mul(U[5], U[7], p, pinv), p);
            v = b32_mul(U[0], v, p, pinv);
            det_u = b32_add(det_u, v, p);
            v = b32_mul(U[3], U[8], p, pinv);
            v = b32_sub(v, b32_mul(U[5], U[6], p, pinv), p);
            v = b32_mul(U[1], v, p, pinv);
            det_u = b32_sub(det_u, v, p);
            v = b32_mul(U[3], U[7], p, pinv);
            v = b32_sub(v, b32_mul(U[4], U[6], p, pinv), p);
            v = b32_mul(U[2], v, p, pinv);
            det_u = b32_add(det_u, v, p);
            (void)aa;(void)bb;(void)cc;(void)dd;(void)ee;(void)ff;(void)gg;(void)hh;(void)ii;
            if (det_u != 0) { got = 1; }
        }
        if (!got) continue;

        uint32_t cand[15];
        apply_subst_modp(cand, F, U, p, pinv);
        if (verify_nondegenerate_u32(cand, p, pinv)) {
            for (int i = 0; i < 15; ++i) g[i] = cand[i];
            return;
        }
    }

    /* Should never happen for nondegenerate input. */
    assert(0 && "spq_normalize_u32: exceeded max_attempts");
}


/* ===========================================================================
 *  64-bit Montgomery variants
 *
 *  All m64_* helpers below are static.  They mirror the u32/Barrett helpers
 *  earlier in this file, but operate on Montgomery-represented values via
 *  m64.h.  pinv here is -1/p mod 2^64 (the Montgomery pinv).
 *
 *  Conventions:
 *    - All "field elements" passed to / returned from these helpers are in
 *      Montgomery form, i.e. value * R mod p where R = 2^64 mod p.
 *    - Zero is 0 (since 0*R mod p = 0).  Direct comparison `x == 0` is fine
 *      for values guaranteed to be in [0, p).
 *    - One in Montgomery form is m64_one(p) = R.
 * =========================================================================== */

/* Modular inverse: 1/a in Montgomery form, given a in Montgomery form.
 * Uses Fermat (a is in Montgomery, a^{p-2} mod p done via m64_exp_ui yields
 * a^{p-2} in Montgomery form, which equals 1/a in Montgomery form).
 * Requires a != 0. */
static inline uint64_t m64_inv_fermat(uint64_t a, uint64_t p, uint64_t pinv) {
    return m64_exp_ui(a, p - 2, p, pinv);
}

/* ---- m64 dense linear algebra. ---- */

/* C[i][j] = sum_k A[i][k] * B[k][j].  All in Montgomery.  A is rA x cA,
 * B is cA x cB.  m64_mul reduces every product, so no overflow concerns. */
static void m64_matmul(uint64_t *C, uint64_t *A, uint64_t *B,
                       int rA, int cA, int cB,
                       uint64_t p, uint64_t pinv) {
    for (int i = 0; i < rA; ++i) {
        for (int j = 0; j < cB; ++j) {
            uint64_t acc = 0;
            for (int k = 0; k < cA; ++k) {
                acc = m64_add(acc, m64_mul(A[i * cA + k], B[k * cB + j], p, pinv), p);
            }
            C[i * cB + j] = acc;
        }
    }
}

/* y = A * x.  rows x cols * cols-vec. */
static void m64_matvec(uint64_t *y, uint64_t *A, uint64_t *x,
                       int rows, int cols,
                       uint64_t p, uint64_t pinv) {
    for (int i = 0; i < rows; ++i) {
        uint64_t acc = 0;
        for (int k = 0; k < cols; ++k) {
            acc = m64_add(acc, m64_mul(A[i * cols + k], x[k], p, pinv), p);
        }
        y[i] = acc;
    }
}

/* Invert n x n matrix A (Montgomery) via Gauss-Jordan; AINV gets A^{-1}.
 * scratch must have space for 2 * n * n uint64_t.  Returns 0 on success,
 * -1 if singular. */
static int m64_inverse(uint64_t *AINV, uint64_t *A, int n,
                       uint64_t p, uint64_t pinv, uint64_t *scratch) {
    uint64_t one = m64_one(p);
    uint64_t *B = scratch;
    /* Augment B = [A | I]. */
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) B[i * 2 * n + j] = A[i * n + j];
        for (int j = 0; j < n; ++j) B[i * 2 * n + n + j] = (i == j) ? one : 0;
    }
    for (int c = 0; c < n; ++c) {
        int piv = -1;
        for (int r = c; r < n; ++r) {
            if (B[r * 2 * n + c] != 0) { piv = r; break; }
        }
        if (piv < 0) return -1;
        if (piv != c) {
            for (int j = 0; j < 2 * n; ++j) {
                uint64_t tmp = B[c * 2 * n + j];
                B[c * 2 * n + j] = B[piv * 2 * n + j];
                B[piv * 2 * n + j] = tmp;
            }
        }
        uint64_t inv = m64_inv_fermat(B[c * 2 * n + c], p, pinv);
        for (int j = 0; j < 2 * n; ++j) {
            B[c * 2 * n + j] = m64_mul(B[c * 2 * n + j], inv, p, pinv);
        }
        for (int r = 0; r < n; ++r) {
            if (r == c) continue;
            uint64_t fac = B[r * 2 * n + c];
            if (fac == 0) continue;
            for (int j = 0; j < 2 * n; ++j) {
                uint64_t prod = m64_mul(fac, B[c * 2 * n + j], p, pinv);
                B[r * 2 * n + j] = m64_sub(B[r * 2 * n + j], prod, p);
            }
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            AINV[i * n + j] = B[i * 2 * n + n + j];
    return 0;
}

/* Determinant of n x n in place; A destroyed.  Returns 0 if singular. */
static uint64_t m64_det_destructive(uint64_t *A, int n,
                                    uint64_t p, uint64_t pinv) {
    uint64_t det = m64_one(p);
    int sign = 1;
    for (int c = 0; c < n; ++c) {
        if (A[c * n + c] == 0) {
            int piv = -1;
            for (int r = c + 1; r < n; ++r) {
                if (A[r * n + c] != 0) { piv = r; break; }
            }
            if (piv < 0) return 0;
            for (int j = 0; j < n; ++j) {
                uint64_t tmp = A[c * n + j];
                A[c * n + j] = A[piv * n + j];
                A[piv * n + j] = tmp;
            }
            sign = -sign;
        }
        det = m64_mul(det, A[c * n + c], p, pinv);
        uint64_t inv = m64_inv_fermat(A[c * n + c], p, pinv);
        for (int j = c; j < n; ++j) {
            A[c * n + j] = m64_mul(A[c * n + j], inv, p, pinv);
        }
        for (int r = c + 1; r < n; ++r) {
            uint64_t fac = A[r * n + c];
            if (fac == 0) continue;
            for (int j = c; j < n; ++j) {
                uint64_t prod = m64_mul(fac, A[c * n + j], p, pinv);
                A[r * n + j] = m64_sub(A[r * n + j], prod, p);
            }
        }
    }
    return sign < 0 ? m64_neg(det, p) : det;
}

/* Greedy left-to-right pivot scan; same shape as mp_find_pivot_cols. */
static void m64_find_pivot_cols(int *pivots, int *npiv,
                                uint64_t *M, int rows, int cols,
                                uint64_t p, uint64_t pinv,
                                uint64_t *scratch) {
    uint64_t *A = scratch;
    for (int i = 0; i < rows * cols; ++i) A[i] = M[i];
    int r = 0;
    *npiv = 0;
    for (int c = 0; c < cols; ++c) {
        if (r >= rows) break;
        int piv = -1;
        for (int i = r; i < rows; ++i) {
            if (A[i * cols + c] != 0) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != r) {
            for (int j = c; j < cols; ++j) {
                uint64_t tmp = A[r * cols + j];
                A[r * cols + j] = A[piv * cols + j];
                A[piv * cols + j] = tmp;
            }
        }
        uint64_t inv = m64_inv_fermat(A[r * cols + c], p, pinv);
        for (int j = c; j < cols; ++j) {
            A[r * cols + j] = m64_mul(A[r * cols + j], inv, p, pinv);
        }
        for (int i = 0; i < rows; ++i) {
            if (i == r) continue;
            uint64_t fac = A[i * cols + c];
            if (fac == 0) continue;
            for (int j = c; j < cols; ++j) {
                uint64_t prod = m64_mul(fac, A[r * cols + j], p, pinv);
                A[i * cols + j] = m64_sub(A[i * cols + j], prod, p);
            }
        }
        pivots[(*npiv)++] = c;
        r++;
    }
}

/* Solve A x = b in place; A is rows x cols.  All Montgomery.  aug must have
 * rows*(cols+1) words.  Returns 0 on success, -1 if inconsistent. */
static int m64_solve(uint64_t *x, uint64_t *A, uint64_t *b,
                     int rows, int cols,
                     uint64_t p, uint64_t pinv,
                     uint64_t *aug) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) aug[i * (cols + 1) + j] = A[i * cols + j];
        aug[i * (cols + 1) + cols] = b[i];
    }
    int pivots[64];
    assert(cols <= 64);
    int npiv = 0;
    int r = 0;
    for (int c = 0; c < cols; ++c) {
        if (r >= rows) break;
        int piv = -1;
        for (int i = r; i < rows; ++i) {
            if (aug[i * (cols + 1) + c] != 0) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != r) {
            for (int j = 0; j <= cols; ++j) {
                uint64_t tmp = aug[r * (cols + 1) + j];
                aug[r * (cols + 1) + j] = aug[piv * (cols + 1) + j];
                aug[piv * (cols + 1) + j] = tmp;
            }
        }
        uint64_t inv = m64_inv_fermat(aug[r * (cols + 1) + c], p, pinv);
        for (int j = 0; j <= cols; ++j)
            aug[r * (cols + 1) + j] = m64_mul(aug[r * (cols + 1) + j], inv, p, pinv);
        for (int i = 0; i < rows; ++i) {
            if (i == r) continue;
            uint64_t fac = aug[i * (cols + 1) + c];
            if (fac == 0) continue;
            for (int j = 0; j <= cols; ++j) {
                uint64_t prod = m64_mul(fac, aug[r * (cols + 1) + j], p, pinv);
                aug[i * (cols + 1) + j] = m64_sub(aug[i * (cols + 1) + j], prod, p);
            }
        }
        pivots[npiv++] = c;
        ++r;
    }
    for (int i = r; i < rows; ++i)
        if (aug[i * (cols + 1) + cols] != 0) return -1;
    for (int j = 0; j < cols; ++j) x[j] = 0;
    for (int k = 0; k < npiv; ++k) x[pivots[k]] = aug[k * (cols + 1) + cols];
    return 0;
}

/* B = A^n.  A and B are sz x sz Montgomery matrices.  scratch has 2*sz*sz. */
static void m64_mat_pow(uint64_t *B, uint64_t *A, int sz, uint64_t n,
                        uint64_t p, uint64_t pinv, uint64_t *scratch) {
    uint64_t one = m64_one(p);
    uint64_t *base = scratch;
    uint64_t *tmp  = scratch + sz * sz;
    /* B := I */
    for (int i = 0; i < sz * sz; ++i) B[i] = 0;
    for (int i = 0; i < sz; ++i) B[i * sz + i] = one;
    for (int i = 0; i < sz * sz; ++i) base[i] = A[i];
    while (n) {
        if (n & 1) {
            m64_matmul(tmp, B, base, sz, sz, sz, p, pinv);
            for (int i = 0; i < sz * sz; ++i) B[i] = tmp[i];
        }
        n >>= 1;
        if (n) {
            m64_matmul(tmp, base, base, sz, sz, sz, p, pinv);
            for (int i = 0; i < sz * sz; ++i) base[i] = tmp[i];
        }
    }
}

/* ---- Quartic discriminant in Montgomery form. ---- */

static uint64_t m64_quartic_disc(uint64_t e0, uint64_t e1, uint64_t e2,
                                 uint64_t e3, uint64_t e4,
                                 uint64_t p, uint64_t pinv) {
    /* a = e4, b = e3, c = e2, d = e1, e = e0 (all in Montgomery). */
    uint64_t a = e4, b = e3, c = e2, d = e1, e = e0;
    uint64_t a2 = m64_sqr(a, p, pinv);
    uint64_t a3 = m64_mul(a2, a, p, pinv);
    uint64_t b2 = m64_sqr(b, p, pinv);
    uint64_t b3 = m64_mul(b2, b, p, pinv);
    uint64_t b4 = m64_sqr(b2, p, pinv);
    uint64_t c2 = m64_sqr(c, p, pinv);
    uint64_t c3 = m64_mul(c2, c, p, pinv);
    uint64_t c4 = m64_sqr(c2, p, pinv);
    uint64_t d2 = m64_sqr(d, p, pinv);
    uint64_t d3 = m64_mul(d2, d, p, pinv);
    uint64_t d4 = m64_sqr(d2, p, pinv);
    uint64_t e2_ = m64_sqr(e, p, pinv);
    uint64_t e3_ = m64_mul(e2_, e, p, pinv);

    uint64_t T;
    uint64_t result = 0;
#define ADD(coef_si)  do { \
    int64_t cs = (coef_si); \
    if (cs >= 0) { uint64_t cu = m64_from_si(cs, p); \
                   result = m64_add(result, m64_mul(cu, T, p, pinv), p); } \
    else        { uint64_t cu = m64_from_si(-cs, p); \
                   result = m64_sub(result, m64_mul(cu, T, p, pinv), p); } \
} while (0)

    /* Same disc formula as mp_quartic_disc but in Montgomery. */
    T = m64_mul(a3, e3_, p, pinv);                                ADD(256);
    T = m64_mul(a2, m64_mul(b, m64_mul(d, e2_, p, pinv), p, pinv), p, pinv); ADD(-192);
    T = m64_mul(a2, m64_mul(c2, e2_, p, pinv), p, pinv);          ADD(-128);
    T = m64_mul(a2, m64_mul(c, m64_mul(d2, e, p, pinv), p, pinv), p, pinv);  ADD(144);
    T = m64_mul(a2, d4, p, pinv);                                 ADD(-27);
    T = m64_mul(a, m64_mul(b2, m64_mul(c, e2_, p, pinv), p, pinv), p, pinv); ADD(144);
    T = m64_mul(a, m64_mul(b2, m64_mul(d2, e, p, pinv), p, pinv), p, pinv);  ADD(-6);
    T = m64_mul(a, m64_mul(b, m64_mul(c2, m64_mul(d, e, p, pinv), p, pinv), p, pinv), p, pinv);
    ADD(-80);
    T = m64_mul(a, m64_mul(b, m64_mul(c, d3, p, pinv), p, pinv), p, pinv);   ADD(18);
    T = m64_mul(a, m64_mul(c4, e, p, pinv), p, pinv);             ADD(16);
    T = m64_mul(a, m64_mul(c3, d2, p, pinv), p, pinv);            ADD(-4);
    T = m64_mul(b4, e2_, p, pinv);                                ADD(-27);
    T = m64_mul(b3, m64_mul(c, m64_mul(d, e, p, pinv), p, pinv), p, pinv);   ADD(18);
    T = m64_mul(b3, d3, p, pinv);                                 ADD(-4);
    T = m64_mul(b2, m64_mul(c3, e, p, pinv), p, pinv);            ADD(-4);
    T = m64_mul(b2, m64_mul(c2, d2, p, pinv), p, pinv);           ADD(1);
#undef ADD
    return result;
}

/* Verify nondegeneracy in Montgomery: vertex coefs nonzero, edge polys
 * squarefree.  F is in Montgomery.  Returns 1 if nondegenerate. */
static int m64_verify_nondegenerate(uint64_t F[15],
                                    uint64_t p, uint64_t pinv) {
    if (F[0] == 0 || F[10] == 0 || F[14] == 0) return 0;
    uint64_t d;
    d = m64_quartic_disc(F[10], F[6], F[3], F[1], F[0], p, pinv);
    if (d == 0) return 0;
    d = m64_quartic_disc(F[14], F[13], F[12], F[11], F[10], p, pinv);
    if (d == 0) return 0;
    d = m64_quartic_disc(F[0], F[2], F[5], F[9], F[14], p, pinv);
    if (d == 0) return 0;
    return 1;
}

/* ---- m64 phi components and build_tau (port of build_phi_components and
 * build_tau, now using Montgomery arithmetic on F). ---- */

typedef struct {
    uint64_t A[8 * 8];
    uint64_t Mc[8 * 22];
    uint64_t Mi[8 * 22];
    uint64_t Mk[8 * 22];
    int8_t   U[4][3];
    int8_t   Sidx[8][3];
    int8_t   Tidx[22][3];
    int      i, j, k;
} m64_phi_comp_t;

static void m64_build_phi_components(m64_phi_comp_t *out, uint64_t F[15],
                                     int i, int j, uint64_t p, uint64_t pinv) {
    int k = ((-i - j) % 3 + 3) % 3;
    int m = -2;
    out->i = i; out->j = j; out->k = k;

    int8_t U_unsorted[4][3];
    for (int a = 0; a < 4; ++a) {
        int v[3] = {0,0,0};
        v[k] += a;
        v[j] += -(a + 1 - 4);
        U_unsorted[a][0] = v[0]; U_unsorted[a][1] = v[1]; U_unsorted[a][2] = v[2];
    }
    sort_lex(U_unsorted, 4);
    for (int a = 0; a < 4; ++a) {
        out->U[a][0] = U_unsorted[a][0];
        out->U[a][1] = U_unsorted[a][1];
        out->U[a][2] = U_unsorted[a][2];
    }

    int8_t S_unsorted[8][3];
    for (int c = 0; c < 8; ++c) {
        int v[3] = {0,0,0};
        v[k] += c;
        v[j] += -(c + 1 - 8);
        S_unsorted[c][0] = v[0]; S_unsorted[c][1] = v[1]; S_unsorted[c][2] = v[2];
    }
    sort_lex(S_unsorted, 8);
    for (int c = 0; c < 8; ++c) {
        out->Sidx[c][0] = S_unsorted[c][0];
        out->Sidx[c][1] = S_unsorted[c][1];
        out->Sidx[c][2] = S_unsorted[c][2];
    }

    int8_t T_unsorted[64][3];
    int n_T = 0;
    for (int a = 0; a < 4; ++a) {
        for (int t = 0; t < 15; ++t) {
            int t_e[3] = {mono_d4[t][0], mono_d4[t][1], mono_d4[t][2]};
            if (t_e[i] == 0) continue;
            int v[3] = {out->U[a][0] + t_e[0],
                        out->U[a][1] + t_e[1],
                        out->U[a][2] + t_e[2]};
            int dup = 0;
            for (int q = 0; q < n_T; ++q) {
                if (T_unsorted[q][0]==v[0] && T_unsorted[q][1]==v[1] && T_unsorted[q][2]==v[2]) {
                    dup = 1; break;
                }
            }
            if (!dup) {
                T_unsorted[n_T][0]=v[0]; T_unsorted[n_T][1]=v[1];
                T_unsorted[n_T][2]=v[2]; ++n_T;
            }
        }
    }
    assert(n_T == 22);
    sort_lex(T_unsorted, 22);
    for (int q = 0; q < 22; ++q) {
        out->Tidx[q][0]=T_unsorted[q][0];
        out->Tidx[q][1]=T_unsorted[q][1];
        out->Tidx[q][2]=T_unsorted[q][2];
    }

    for (int q = 0; q < 64; ++q) out->A[q] = 0;
    for (int q = 0; q < 8 * 22; ++q) {
        out->Mc[q] = 0; out->Mi[q] = 0; out->Mk[q] = 0;
    }

    for (int a = 0; a < 4; ++a) {
        int u[3] = {out->U[a][0], out->U[a][1], out->U[a][2]};
        for (int tt = 0; tt < 15; ++tt) {
            uint64_t ft = F[tt];
            if (ft == 0) continue;
            int t_e[3] = {mono_d4[tt][0], mono_d4[tt][1], mono_d4[tt][2]};
            int upt[3] = {u[0] + t_e[0], u[1] + t_e[1], u[2] + t_e[2]};
            if (t_e[i] == 0) {
                int gc = find_triple(out->Sidx, 8, upt[0], upt[1], upt[2]);
                assert(gc >= 0);
                /* A[2a][gc] += ft */
                out->A[(2*a)*8 + gc] = m64_add(out->A[(2*a)*8 + gc], ft, p);
                /* A[2a+1][gc] += t[k] * ft */
                if (t_e[k] != 0) {
                    uint64_t coef = m64_from_si((int64_t)t_e[k], p);
                    uint64_t v = m64_mul(coef, ft, p, pinv);
                    out->A[(2*a+1)*8 + gc] = m64_add(out->A[(2*a+1)*8 + gc], v, p);
                }
            } else {
                int gc = find_triple(out->Tidx, 22, upt[0], upt[1], upt[2]);
                assert(gc >= 0);
                /* Mc[2a][gc] += ((m+1) * t[i] - 1) * ft */
                int64_t c1 = (int64_t)((m + 1) * t_e[i] - 1);
                if (c1 != 0) {
                    uint64_t coef = m64_from_si(c1, p);
                    uint64_t v = m64_mul(coef, ft, p, pinv);
                    out->Mc[(2*a)*22 + gc] = m64_add(out->Mc[(2*a)*22 + gc], v, p);
                }
                /* Mi[2a][gc] += -ft */
                out->Mi[(2*a)*22 + gc] = m64_sub(out->Mi[(2*a)*22 + gc], ft, p);
                /* Mc[2a+1][gc] += (-u[k] * t[i] - t[k]) * ft */
                int64_t c2 = (int64_t)(-u[k]) * t_e[i] - t_e[k];
                if (c2 != 0) {
                    uint64_t coef = m64_from_si(c2, p);
                    uint64_t v = m64_mul(coef, ft, p, pinv);
                    out->Mc[(2*a+1)*22 + gc] = m64_add(out->Mc[(2*a+1)*22 + gc], v, p);
                }
                /* Mi[2a+1][gc] += -t[k] * ft */
                if (t_e[k] != 0) {
                    uint64_t coef = m64_from_si((int64_t)(-t_e[k]), p);
                    uint64_t v = m64_mul(coef, ft, p, pinv);
                    out->Mi[(2*a+1)*22 + gc] = m64_add(out->Mi[(2*a+1)*22 + gc], v, p);
                }
                /* Mk[2a+1][gc] += t[i] * ft */
                {
                    uint64_t coef = m64_from_si((int64_t)t_e[i], p);
                    uint64_t v = m64_mul(coef, ft, p, pinv);
                    out->Mk[(2*a+1)*22 + gc] = m64_add(out->Mk[(2*a+1)*22 + gc], v, p);
                }
            }
        }
    }
}

/* m64 build_tau: port of build_tau using Montgomery arithmetic.  Returns 0
 * on success, -1 on degenerate.  *theta_out gets det(A) (Montgomery form). */
static int m64_build_tau(uint64_t tau_c[28*28], uint64_t tau_i_mat[28*28],
                         uint64_t tau_k_mat[28*28],
                         uint64_t *theta_out,
                         uint64_t F[15], int i_var, int j_var,
                         uint64_t p, uint64_t pinv) {
    init_mono_tables();
    m64_phi_comp_t pc;
    m64_build_phi_components(&pc, F, i_var, j_var, p, pinv);

    uint64_t Acopy[64];
    for (int q = 0; q < 64; ++q) Acopy[q] = pc.A[q];
    uint64_t detA = m64_det_destructive(Acopy, 8, p, pinv);
    if (detA == 0) return -1;
    *theta_out = detA;

    uint64_t Ainv[64];
    uint64_t scratch[2 * 8 * 8];
    if (m64_inverse(Ainv, pc.A, 8, p, pinv, scratch) != 0) return -1;
    uint64_t adjA[64];
    for (int q = 0; q < 64; ++q) adjA[q] = m64_mul(detA, Ainv[q], p, pinv);

    uint64_t Bc[8*22], Bi[8*22], Bk[8*22];
    m64_matmul(Bc, adjA, pc.Mc, 8, 8, 22, p, pinv);
    m64_matmul(Bi, adjA, pc.Mi, 8, 8, 22, p, pinv);
    m64_matmul(Bk, adjA, pc.Mk, 8, 8, 22, p, pinv);

    uint64_t *PHIc = (uint64_t*)calloc(36 * 28, sizeof(uint64_t));
    uint64_t *PHIi = (uint64_t*)calloc(36 * 28, sizeof(uint64_t));
    uint64_t *PHIk = (uint64_t*)calloc(36 * 28, sizeof(uint64_t));

    for (int s_coord = 0; s_coord < 36; ++s_coord) {
        int s[3] = {mono_d7_tab[s_coord][0], mono_d7_tab[s_coord][1], mono_d7_tab[s_coord][2]};
        if (s[i_var] > 0) {
            int si[3] = {s[0], s[1], s[2]};
            si[i_var] -= 1;
            int si_idx = idx_d6_tab[si[0]][si[1]];
            assert(si_idx >= 0);
            PHIc[s_coord * 28 + si_idx] = detA;
            PHIi[s_coord * 28 + si_idx] = detA;
        } else {
            int B_row = find_triple(pc.Sidx, 8, s[0], s[1], s[2]);
            assert(B_row >= 0);
            for (int jt = 0; jt < 22; ++jt) {
                int t[3] = {pc.Tidx[jt][0], pc.Tidx[jt][1], pc.Tidx[jt][2]};
                int ti[3] = {t[0], t[1], t[2]};
                ti[i_var] -= 1;
                assert(ti[i_var] >= 0);
                int ti_idx = idx_d6_tab[ti[0]][ti[1]];
                assert(ti_idx >= 0);
                PHIc[s_coord * 28 + ti_idx] = Bc[B_row * 22 + jt];
                PHIi[s_coord * 28 + ti_idx] = Bi[B_row * 22 + jt];
                PHIk[s_coord * 28 + ti_idx] = Bk[B_row * 22 + jt];
            }
        }
    }

    for (int t_coord = 0; t_coord < 28; ++t_coord) {
        int t[3] = {mono_d6_tab[t_coord][0], mono_d6_tab[t_coord][1], mono_d6_tab[t_coord][2]};
        int w[3] = {t[0], t[1], t[2]};
        w[j_var] += 1;
        int w_coord = idx_d7_tab[w[0]][w[1]];
        assert(w_coord >= 0);
        for (int c = 0; c < 28; ++c) {
            tau_c[t_coord * 28 + c]   = PHIc[w_coord * 28 + c];
            tau_i_mat[t_coord*28 + c] = PHIi[w_coord * 28 + c];
            tau_k_mat[t_coord*28 + c] = PHIk[w_coord * 28 + c];
        }
    }
    free(PHIc); free(PHIi); free(PHIk);
    return 0;
}

/* m64 8x8 companion matrix for g = h^2.  h has 5 Montgomery coefs. */
static int m64_make_Q_matrix(uint64_t Q[64], uint64_t h[5],
                             uint64_t p, uint64_t pinv) {
    uint64_t g[9] = {0};
    for (int i = 0; i <= 4; ++i) {
        for (int j = 0; j <= 4; ++j) {
            uint64_t v = m64_mul(h[i], h[j], p, pinv);
            g[i + j] = m64_add(g[i + j], v, p);
        }
    }
    if (g[0] == 0) return -1;
    uint64_t g0_inv = m64_inv_fermat(g[0], p, pinv);
    for (int i = 0; i < 64; ++i) Q[i] = 0;
    for (int j = 0; j < 8; ++j) {
        uint64_t v = m64_mul(g[j + 1], g0_inv, p, pinv);
        Q[0 * 8 + j] = m64_neg(v, p);
    }
    uint64_t one = m64_one(p);
    for (int j = 0; j < 7; ++j) Q[(j + 1) * 8 + j] = one;
    return 0;
}

/* ===========================================================================
 *  spq_recurrence_u64 (public)
 * =========================================================================== */

int spq_recurrence_u64(uint64_t M[16][16][3], uint64_t W[16][28],
                       uint64_t f[15],
                       uint64_t p, uint64_t pinv) {
    init_mono_tables();

    /* Caller has pre-reduced f mod p into Montgomery form; use directly. */
    uint64_t *F = f;

    /* Cheap sanity check: vertex coefficients nonzero (zero in Montgomery
     * is 0).  Caller is expected to have normalized; deeper failures
     * (D=0 in tau-system) are caught later by the natural failure path. */
    if (F[0] == 0 || F[10] == 0 || F[14] == 0) return 0;

    /* ---- Build T (18 x 28) in Montgomery. ---- */
    uint64_t *T_mat = (uint64_t*)calloc(18 * 28, sizeof(uint64_t));
    for (int i = 0; i < 3; ++i) {
        for (int u_idx = 0; u_idx < 6; ++u_idx) {
            int u[3] = {mono_d2[u_idx][0], mono_d2[u_idx][1], mono_d2[u_idx][2]};
            for (int t_idx = 0; t_idx < 15; ++t_idx) {
                int t_e[3] = {mono_d4[t_idx][0], mono_d4[t_idx][1], mono_d4[t_idx][2]};
                if (t_e[i] == 0) continue;
                uint64_t ft = F[t_idx];
                if (ft == 0) continue;
                int sum_a = u[0] + t_e[0];
                int sum_b = u[1] + t_e[1];
                int jcol = idx_d6_tab[sum_a][sum_b];
                assert(jcol >= 0);
                uint64_t coef = m64_from_si((int64_t)t_e[i], p);
                uint64_t val = m64_mul(coef, ft, p, pinv);
                T_mat[(6*i + u_idx) * 28 + jcol] = val;
            }
        }
    }

    /* Pivots. */
    int pivots[28];
    int npiv;
    {
        uint64_t *scratch_pi = (uint64_t*)malloc(18 * 28 * sizeof(uint64_t));
        m64_find_pivot_cols(pivots, &npiv, T_mat, 18, 28, p, pinv, scratch_pi);
        free(scratch_pi);
    }
    if (npiv != 18) {
        free(T_mat);
        return 0;
    }
    int piv_set[28] = {0};
    for (int i = 0; i < 18; ++i) piv_set[pivots[i]] = 1;
    int B6[10];
    int n_B6 = 0;
    for (int c = 0; c < 28; ++c)
        if (!piv_set[c]) B6[n_B6++] = c;
    assert(n_B6 == 10);

    /* S = stack(T, J). */
    uint64_t *S = (uint64_t*)calloc(28 * 28, sizeof(uint64_t));
    for (int i = 0; i < 18 * 28; ++i) S[i] = T_mat[i];
    uint64_t one = m64_one(p);
    for (int b = 0; b < 10; ++b) S[(18 + b) * 28 + B6[b]] = one;

    uint64_t *Sadj = (uint64_t*)calloc(28 * 28, sizeof(uint64_t));
    {
        uint64_t *scratch_inv = (uint64_t*)malloc(2 * 28 * 28 * sizeof(uint64_t));
        if (m64_inverse(Sadj, S, 28, p, pinv, scratch_inv) != 0) {
            free(scratch_inv); free(Sadj); free(S); free(T_mat);
            return 0;
        }
        free(scratch_inv);
    }
    free(S);

    /* PI directly into W. */
    for (int i = 0; i < 16 * 28; ++i) ((uint64_t*)W)[i] = 0;
    for (int u_idx = 0; u_idx < 6; ++u_idx) {
        int u[3] = {mono_d2[u_idx][0], mono_d2[u_idx][1], mono_d2[u_idx][2]};
        for (int t_idx = 0; t_idx < 15; ++t_idx) {
            uint64_t ft = F[t_idx];
            if (ft == 0) continue;
            int sum_a = u[0] + mono_d4[t_idx][0];
            int sum_b = u[1] + mono_d4[t_idx][1];
            int jcol = idx_d6_tab[sum_a][sum_b];
            assert(jcol >= 0);
            W[u_idx][jcol] = ft;
        }
    }
    for (int b = 0; b < 10; ++b) W[6 + b][B6[b]] = one;

    /* PSI symbolic build. */
    uint64_t *PSI_const = (uint64_t*)calloc(28 * 16, sizeof(uint64_t));
    uint64_t *PSI_V[3];
    for (int ii = 0; ii < 3; ++ii) PSI_V[ii] = (uint64_t*)calloc(28 * 16, sizeof(uint64_t));

    for (int u_idx = 0; u_idx < 28; ++u_idx) {
        for (int t_idx = 0; t_idx < 6; ++t_idx) {
            int t_e[3] = {mono_d2[t_idx][0], mono_d2[t_idx][1], mono_d2[t_idx][2]};
            for (int ii = 0; ii < 3; ++ii) {
                uint64_t Sij = Sadj[u_idx * 28 + 6 * ii + t_idx];
                if (t_e[ii] != 0 && Sij != 0) {
                    uint64_t coef = m64_from_si((int64_t)t_e[ii], p);
                    uint64_t v = m64_mul(coef, Sij, p, pinv);
                    PSI_const[u_idx * 16 + t_idx] =
                        m64_sub(PSI_const[u_idx * 16 + t_idx], v, p);
                }
                PSI_V[ii][u_idx * 16 + t_idx] = Sij;
            }
        }
        for (int b_idx = 0; b_idx < 10; ++b_idx) {
            uint64_t Sij = Sadj[u_idx * 28 + 18 + b_idx];
            PSI_const[u_idx * 16 + 6 + b_idx] = m64_neg(Sij, p);
        }
    }

    /* P0 = PSI_const - PSI_V[1] - PSI_V[2]; P1 = PSI_V[0] - PSI_V[1]. */
    uint64_t *P0 = (uint64_t*)malloc(28 * 16 * sizeof(uint64_t));
    uint64_t *P1 = (uint64_t*)malloc(28 * 16 * sizeof(uint64_t));
    for (int q = 0; q < 28 * 16; ++q) {
        uint64_t v = m64_sub(PSI_const[q], PSI_V[1][q], p);
        v = m64_sub(v, PSI_V[2][q], p);
        P0[q] = v;
        P1[q] = m64_sub(PSI_V[0][q], PSI_V[1][q], p);
    }
    free(PSI_const);
    for (int ii = 0; ii < 3; ++ii) free(PSI_V[ii]);
    free(Sadj);

    /* tau via build_tau (i=0, j=1).  T0 = tau_c - tau_k, T1 = tau_i. */
    uint64_t *tau_c     = (uint64_t*)malloc(28 * 28 * sizeof(uint64_t));
    uint64_t *tau_i_mat = (uint64_t*)malloc(28 * 28 * sizeof(uint64_t));
    uint64_t *tau_k_mat = (uint64_t*)malloc(28 * 28 * sizeof(uint64_t));
    uint64_t theta;
    if (m64_build_tau(tau_c, tau_i_mat, tau_k_mat, &theta, F, 0, 1, p, pinv) != 0) {
        free(tau_c); free(tau_i_mat); free(tau_k_mat);
        free(P0); free(P1); free(T_mat);
        return 0;
    }

    uint64_t *T0 = (uint64_t*)malloc(28 * 28 * sizeof(uint64_t));
    uint64_t *T1 = tau_i_mat;  /* alias */
    for (int q = 0; q < 28 * 28; ++q) T0[q] = m64_sub(tau_c[q], tau_k_mat[q], p);
    free(tau_c); free(tau_k_mat);

    /* M(t) = PI * tau(t) * PSI(t). */
    uint64_t *PI_T0 = (uint64_t*)malloc(16 * 28 * sizeof(uint64_t));
    uint64_t *PI_T1 = (uint64_t*)malloc(16 * 28 * sizeof(uint64_t));
    m64_matmul(PI_T0, (uint64_t*)W, T0, 16, 28, 28, p, pinv);
    m64_matmul(PI_T1, (uint64_t*)W, T1, 16, 28, 28, p, pinv);
    free(T0); free(T1);

    uint64_t *M0 = (uint64_t*)malloc(16 * 16 * sizeof(uint64_t));
    uint64_t *M1 = (uint64_t*)malloc(16 * 16 * sizeof(uint64_t));
    uint64_t *M2 = (uint64_t*)malloc(16 * 16 * sizeof(uint64_t));
    uint64_t *tmp = (uint64_t*)malloc(16 * 16 * sizeof(uint64_t));

    m64_matmul(M0, PI_T0, P0, 16, 28, 16, p, pinv);
    m64_matmul(M2, PI_T1, P1, 16, 28, 16, p, pinv);
    m64_matmul(M1, PI_T0, P1, 16, 28, 16, p, pinv);
    m64_matmul(tmp, PI_T1, P0, 16, 28, 16, p, pinv);
    for (int q = 0; q < 16 * 16; ++q)
        M1[q] = m64_add(M1[q], tmp[q], p);

    free(tmp); free(P0); free(P1); free(PI_T0); free(PI_T1);

    /* Pack into M[16][16][3], applying substitution M(t) := M_old(-(t+2))
     * so that Cp = M(0)*M(1)*...*M(p-2).  With M_old(t) = m0 + m1*t + m2*t^2,
     * the substituted M(t) = (m0 - 2*m1 + 4*m2) + (-m1 + 4*m2)*t + m2*t^2.
     * All values are in Montgomery form; doubling is m64_add.  Note that
     * "2" and "4" as scalar multipliers don't need Montgomery conversion
     * because m64_add of Montgomery values stays in Montgomery form. */
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            uint64_t m0 = M0[i * 16 + j];
            uint64_t m1 = M1[i * 16 + j];
            uint64_t m2 = M2[i * 16 + j];
            uint64_t two_m1 = m64_add(m1, m1, p);
            uint64_t four_m2 = m64_add(m2, m2, p);
            four_m2 = m64_add(four_m2, four_m2, p);
            uint64_t neg_m1 = m64_neg(m1, p);
            /* new0 = m0 - 2*m1 + 4*m2 */
            uint64_t new0 = m64_sub(m0, two_m1, p);
            new0 = m64_add(new0, four_m2, p);
            /* new1 = -m1 + 4*m2 */
            uint64_t new1 = m64_add(neg_m1, four_m2, p);
            M[i][j][0] = new0;
            M[i][j][1] = new1;
            M[i][j][2] = m2;
        }
    }
    free(M0); free(M1); free(M2);
    free(T_mat);
    return 1;
}

/* ===========================================================================
 *  spq_final_u64 (public)
 *
 *  Mirrors spq_final_u32 but in Montgomery.  Output Ap is in STANDARD form
 *  (entries in [0, p)).
 * =========================================================================== */

void spq_final_u64(uint64_t Ap[3][3],
                   uint64_t f[15],
                   uint64_t Cp[16][16],
                   uint64_t W[16][28],
                   uint64_t p, uint64_t pinv) {
    init_mono_tables();

    /* Caller has pre-reduced f mod p into Montgomery form. */
    uint64_t *F = f;

    uint64_t c400 = F[0];
    uint64_t c040 = F[10];
    uint64_t c031 = F[11];

    uint64_t inv_c040 = m64_inv_fermat(c040, p, pinv);
    uint64_t inv_c040_2 = m64_sqr(inv_c040, p, pinv);
    uint64_t inv_c400 = m64_inv_fermat(c400, p, pinv);

    uint64_t h_a[5] = {F[10], F[11], F[12], F[13], F[14]};
    uint64_t h_b[5] = {F[ 0], F[ 2], F[ 5], F[ 9], F[14]};

    uint64_t Q_a[64], Q_b[64];
    if (m64_make_Q_matrix(Q_a, h_a, p, pinv) != 0 ||
        m64_make_Q_matrix(Q_b, h_b, p, pinv) != 0) {
        for (int i = 0; i < 9; ++i) ((uint64_t*)Ap)[i] = 0;
        return;
    }

    uint64_t scratch[2 * 64];
    uint64_t Q_a_pm1[64], Q_a_p2[64], Q_a_2pm1[64], Q_b_pm1[64];
    m64_mat_pow(Q_a_pm1, Q_a, 8, p - 1, p, pinv, scratch);
    m64_matmul(Q_a_p2, Q_a_pm1, Q_a_pm1, 8, 8, 8, p, pinv);
    m64_matmul(Q_a_2pm1, Q_a_p2, Q_a, 8, 8, 8, p, pinv);
    m64_mat_pow(Q_b_pm1, Q_b, 8, p - 1, p, pinv, scratch);

    enum { I_2_0_0 = 0, I_1_1_0 = 1, I_1_0_1 = 2, I_0_2_0 = 3, I_0_1_1 = 4, I_0_0_2 = 5 };

    uint64_t a1[28] = {0};
    uint64_t a3[28] = {0};
    for (int j = 0; j < 7; ++j) {
        int idx = idx_d6_tab[0][6 - j];
        uint64_t qpm1 = Q_a_pm1[j * 8 + 0];
        uint64_t q2pm1 = Q_a_2pm1[j * 8 + 0];
        uint64_t t1 = m64_mul(qpm1, c031, p, pinv);
        t1 = m64_mul(t1, inv_c040_2, p, pinv);
        uint64_t t2 = m64_mul(q2pm1, inv_c040, p, pinv);
        a1[idx] = m64_add(t1, t2, p);
        a3[idx] = m64_mul(qpm1, inv_c040, p, pinv);
    }

    uint64_t a2[28] = {0};
    for (int j = 0; j < 7; ++j) {
        int idx = idx_d6_tab[6 - j][0];
        uint64_t qpm1 = Q_b_pm1[j * 8 + 0];
        a2[idx] = m64_mul(qpm1, inv_c400, p, pinv);
    }

    /* temp1 = Cp * (W * a1) */
    uint64_t Wa1[16], temp1[16];
    m64_matvec(Wa1, (uint64_t*)W, a1, 16, 28, p, pinv);
    m64_matvec(temp1, (uint64_t*)Cp, Wa1, 16, 16, p, pinv);

    /* temp3 = Cp * (W * a3) */
    uint64_t Wa3[16], temp3[16];
    m64_matvec(Wa3, (uint64_t*)W, a3, 16, 28, p, pinv);
    m64_matvec(temp3, (uint64_t*)Cp, Wa3, 16, 16, p, pinv);

    /* solve Cp * x = W * a2 */
    uint64_t Wa2[16], temp2[16];
    m64_matvec(Wa2, (uint64_t*)W, a2, 16, 28, p, pinv);
    uint64_t aug[16 * 17];
    if (m64_solve(temp2, (uint64_t*)Cp, Wa2, 16, 16, p, pinv, aug) != 0) {
        for (int q = 0; q < 16; ++q) temp2[q] = 0;
    }

    /* Convert from Montgomery to standard, then negate (compensate for new
     * Cp sign convention; see comment in spq_final_u32). */
    uint64_t v;
    v = m64_to_ui(temp1[I_0_1_1], p, pinv); Ap[0][0] = v ? (p - v) : 0;
    v = m64_to_ui(temp1[I_1_1_0], p, pinv); Ap[1][0] = v ? (p - v) : 0;
    v = m64_to_ui(temp1[I_0_2_0], p, pinv); Ap[2][0] = v ? (p - v) : 0;

    v = m64_to_ui(temp2[I_1_0_1], p, pinv); Ap[0][1] = v ? (p - v) : 0;
    v = m64_to_ui(temp2[I_2_0_0], p, pinv); Ap[1][1] = v ? (p - v) : 0;
    v = m64_to_ui(temp2[I_1_1_0], p, pinv); Ap[2][1] = v ? (p - v) : 0;

    v = m64_to_ui(temp3[I_0_1_1], p, pinv); Ap[0][2] = v ? (p - v) : 0;
    v = m64_to_ui(temp3[I_1_1_0], p, pinv); Ap[1][2] = v ? (p - v) : 0;
    v = m64_to_ui(temp3[I_0_2_0], p, pinv); Ap[2][2] = v ? (p - v) : 0;
}

/* ===========================================================================
 *  spq_compute_Cp_u64 (public)
 *
 *  Cp = prod_{j = 0 .. p-2} M(j)  (mod p), Montgomery form.
 *  Mirrors spq_compute_Cp_u32 but in Montgomery via m64.h.
 * =========================================================================== */

void spq_compute_Cp_u64(uint64_t Cp[16][16],
                        uint64_t M[16][16][3],
                        uint64_t p, uint64_t pinv) {
    uint64_t one = m64_one(p);

    /* Two flat buffers for double-buffered Cp.  Start cur = I (Mont). */
    uint64_t Cp_buf[2][16 * 16];
    int cur = 0;
    for (int i = 0; i < 16 * 16; ++i) Cp_buf[cur][i] = 0;
    for (int i = 0; i < 16; ++i) Cp_buf[cur][i * 16 + i] = one;

    /* Pre-flatten M planes. */
    uint64_t M0[16 * 16], M1[16 * 16], M2[16 * 16];
    for (int i = 0; i < 16; ++i) {
        for (int s = 0; s < 16; ++s) {
            M0[i * 16 + s] = M[i][s][0];
            M1[i * 16 + s] = M[i][s][1];
            M2[i * 16 + s] = M[i][s][2];
        }
    }

    /* j and j^2 in Montgomery form, maintained incrementally.
     *   j (Mont) starts at 0;  j2 (Mont) starts at 0.
     * After step k, j (Mont) = k * R (mod p) and j2 (Mont) = k^2 * R. */
    uint64_t j_mont  = 0;
    uint64_t j2_mont = 0;

    uint64_t Mj[16 * 16];
    for (uint64_t step = 0; step < p - 1; ++step) {
        /* Mj = M0 + j*M1 + j2*M2  (Montgomery). */
        for (int i = 0; i < 16; ++i) {
            for (int s = 0; s < 16; ++s) {
                int q = i * 16 + s;
                uint64_t v = m64_mul(j_mont,  M1[q], p, pinv);
                v = m64_add(v, m64_mul(j2_mont, M2[q], p, pinv), p);
                Mj[q] = m64_add(v, M0[q], p);
            }
        }
        /* Cp_new = Cp_old * Mj  (16x16 mul in Montgomery). */
        int nxt = 1 - cur;
        for (int i = 0; i < 16; ++i) {
            for (int s = 0; s < 16; ++s) {
                uint64_t acc = 0;
                for (int k = 0; k < 16; ++k) {
                    acc = m64_add(acc,
                                  m64_mul(Cp_buf[cur][i * 16 + k],
                                          Mj[k * 16 + s], p, pinv),
                                  p);
                }
                Cp_buf[nxt][i * 16 + s] = acc;
            }
        }
        cur = nxt;

        /* j_new = j + 1, j2_new = j2 + 2*j + 1, all in Montgomery. */
        uint64_t two_j = m64_add(j_mont, j_mont, p);
        j2_mont = m64_add(j2_mont, two_j, p);
        j2_mont = m64_add(j2_mont, one, p);
        j_mont = m64_add(j_mont, one, p);
    }

    for (int i = 0; i < 16; ++i)
        for (int s = 0; s < 16; ++s)
            Cp[i][s] = Cp_buf[cur][i * 16 + s];
}

/* ===========================================================================
 *  spq_cm_matrix_u32, spq_cm_matrix_u64 (public)
 *
 *  Top-level Cartier-Manin matrix: normalize -> recurrence -> compute_Cp -> final.
 *  Output Ap entries in standard form [0, p).  Returns 1 on success, 0 on failure.
 * =========================================================================== */

int spq_cm_matrix_u32 (uint32_t Ap[3][3], long f[15], uint32_t p) {
    uint64_t pinv = ((__uint128_t)1 << 64) / p;
    if (!spq_disc_u32(f,p,pinv)) return 0;
    /* Step 1: normalize (legacy spq_normalize_Fp produces int32 output). */
    uint32_t g[15];
    spq_normalize_u32(g, f, p, pinv);
    /* Step 2: recurrence. */
    uint32_t M[16][16][3];
    uint32_t W[16][28];
    if (!spq_recurrence_u32(M, W, g, p, pinv)) return 0;
    /* Step 3: compute Cp. */
    uint32_t Cp[16][16];
    spq_compute_Cp_u32(Cp, M, p, pinv);
    /* Step 4: final. */
    spq_final_u32(Ap, g, Cp, W, p, pinv);
    return 1;
}

int spq_cm_matrix_u64 (uint64_t Ap[3][3], int64_t f[15], uint64_t p) {
    uint64_t pinv = m64_pinv(p);
    /* Step 1: normalize (m64-form output in Montgomery). */
    uint64_t g[15];
    spq_normalize_u64(g, f, p, pinv);
    /* Step 2: recurrence (input/output in Montgomery). */
    uint64_t M[16][16][3];
    uint64_t W[16][28];
    if (!spq_recurrence_u64(M, W, g, p, pinv)) return 0;
    /* Step 3: compute Cp (Montgomery). */
    uint64_t Cp[16][16];
    spq_compute_Cp_u64(Cp, M, p, pinv);
    /* Step 4: final (returns Ap in standard form [0, p)). */
    spq_final_u64(Ap, g, Cp, W, p, pinv);
    return 1;
}

/* Apply 3x3 unsigned mod-p substitution to a Montgomery-form quartic.
 * U[9] = row-major 3x3 over Fp in Montgomery form.  Output g in Montgomery. */
static void m64_apply_subst_modp(uint64_t g[15], uint64_t f[15],
                                 uint64_t U[9],
                                 uint64_t p, uint64_t pinv) {
    /* Compute powers of L_i(x,y,z) = U[3i]*x + U[3i+1]*y + U[3i+2]*z
     * up to degree 4. powL[i][d] is a degree-d polynomial in (x,y,z)
     * stored as a flat array of binomial(d+2,2) Montgomery coefs in lex order. */
    int sizes_d[5];
    int idx_dnm[5][5][5];   /* idx_dnm[d][a][b] -> position in size_d[d] */
    for (int d = 0; d <= 4; ++d) {
        sizes_d[d] = (d + 1) * (d + 2) / 2;
        int idx = 0;
        for (int a = d; a >= 0; --a) {
            for (int b = d - a; b >= 0; --b) {
                idx_dnm[d][a][b] = idx++;
            }
        }
    }
    uint64_t one = m64_one(p);
    uint64_t *powL[3][5];
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d <= 4; ++d) {
            powL[i][d] = (uint64_t*)calloc(sizes_d[d], sizeof(uint64_t));
        }
        /* d=0: constant 1 */
        powL[i][0][0] = one;
        /* d=1: U[3i]*x + U[3i+1]*y + U[3i+2]*z */
        powL[i][1][idx_dnm[1][1][0]] = U[3*i + 0];
        powL[i][1][idx_dnm[1][0][1]] = U[3*i + 1];
        powL[i][1][idx_dnm[1][0][0]] = U[3*i + 2];
        /* d -> d+1 by multiplying by L_i */
        for (int d = 1; d < 4; ++d) {
            for (int a = d + 1; a >= 0; --a) {
                for (int b = d + 1 - a; b >= 0; --b) {
                    int c = d + 1 - a - b;
                    uint64_t acc = 0;
                    /* contribution from L_i's x-term: take prev[a-1][b] times U[3i+0] */
                    if (a >= 1) {
                        acc = m64_add(acc,
                                      m64_mul(powL[i][d][idx_dnm[d][a-1][b]],
                                              U[3*i + 0], p, pinv), p);
                    }
                    /* y-term: prev[a][b-1] times U[3i+1] */
                    if (b >= 1) {
                        acc = m64_add(acc,
                                      m64_mul(powL[i][d][idx_dnm[d][a][b-1]],
                                              U[3*i + 1], p, pinv), p);
                    }
                    /* z-term: prev[a][b] times U[3i+2] */
                    if (c >= 1) {
                        acc = m64_add(acc,
                                      m64_mul(powL[i][d][idx_dnm[d][a][b]],
                                              U[3*i + 2], p, pinv), p);
                    }
                    powL[i][d+1][idx_dnm[d+1][a][b]] = acc;
                }
            }
        }
    }

    /* For each monomial m=(ea,eb,ec) of f, multiply powL[0][ea] * powL[1][eb] * powL[2][ec],
     * scale by f[m], add into g. */
    static int8_t deg4[15][3] = {
        {4,0,0},{3,1,0},{3,0,1},{2,2,0},{2,1,1},{2,0,2},
        {1,3,0},{1,2,1},{1,1,2},{1,0,3},
        {0,4,0},{0,3,1},{0,2,2},{0,1,3},{0,0,4}
    };

    for (int i = 0; i < 15; ++i) g[i] = 0;

    /* Working buffer at degree 4. */
    int sz4 = sizes_d[4];   /* 15 */
    uint64_t *tmp01 = (uint64_t*)calloc(sz4, sizeof(uint64_t));
    uint64_t *tmp012 = (uint64_t*)calloc(sz4, sizeof(uint64_t));

    for (int m = 0; m < 15; ++m) {
        uint64_t fm = f[m];
        if (fm == 0) continue;
        int ea = deg4[m][0], eb = deg4[m][1], ec = deg4[m][2];
        /* tmp01 = powL[0][ea] * powL[1][eb] : degree ea+eb. */
        int dab = ea + eb;
        int sab = sizes_d[dab];
        for (int i = 0; i < sab; ++i) tmp01[i] = 0;
        for (int a0 = ea; a0 >= 0; --a0)
            for (int b0 = ea - a0; b0 >= 0; --b0) {
                int c0 = ea - a0 - b0;
                uint64_t v0 = powL[0][ea][idx_dnm[ea][a0][b0]];
                if (v0 == 0) continue;
                for (int a1 = eb; a1 >= 0; --a1)
                    for (int b1 = eb - a1; b1 >= 0; --b1) {
                        int c1 = eb - a1 - b1;
                        uint64_t v1 = powL[1][eb][idx_dnm[eb][a1][b1]];
                        if (v1 == 0) continue;
                        int A = a0 + a1, B = b0 + b1;
                        (void)c0; (void)c1;
                        tmp01[idx_dnm[dab][A][B]] =
                            m64_add(tmp01[idx_dnm[dab][A][B]],
                                    m64_mul(v0, v1, p, pinv), p);
                    }
            }
        /* tmp012 = tmp01 * powL[2][ec] : degree dab + ec = 4. */
        int s4 = sizes_d[4];
        for (int i = 0; i < s4; ++i) tmp012[i] = 0;
        for (int a01 = dab; a01 >= 0; --a01)
            for (int b01 = dab - a01; b01 >= 0; --b01) {
                int c01 = dab - a01 - b01;
                uint64_t v01 = tmp01[idx_dnm[dab][a01][b01]];
                if (v01 == 0) continue;
                for (int a2 = ec; a2 >= 0; --a2)
                    for (int b2 = ec - a2; b2 >= 0; --b2) {
                        int c2 = ec - a2 - b2;
                        uint64_t v2 = powL[2][ec][idx_dnm[ec][a2][b2]];
                        if (v2 == 0) continue;
                        int A = a01 + a2, B = b01 + b2;
                        (void)c01; (void)c2;
                        tmp012[idx_dnm[4][A][B]] =
                            m64_add(tmp012[idx_dnm[4][A][B]],
                                    m64_mul(v01, v2, p, pinv), p);
                    }
            }
        /* g += f[m] * tmp012, indexed in the canonical 15-monomial layout. */
        for (int k = 0; k < 15; ++k) {
            int A = deg4[k][0], B = deg4[k][1];
            uint64_t v = tmp012[idx_dnm[4][A][B]];
            if (v == 0) continue;
            g[k] = m64_add(g[k], m64_mul(fm, v, p, pinv), p);
        }
    }
    free(tmp01); free(tmp012);
    for (int i = 0; i < 3; ++i)
        for (int d = 0; d <= 4; ++d) free(powL[i][d]);
}

/* Public: spq_normalize_u64.  Random Fp matrices until nondegenerate.
 * f signed unreduced; g Montgomery in [0, p). */
void spq_normalize_u64(uint64_t g[15], int64_t f[15],
                       uint64_t p, uint64_t pinv) {
    /* Convert f to Montgomery. */
    uint64_t F[15];
    for (int i = 0; i < 15; ++i) F[i] = m64_from_si(f[i], p);

    if (m64_verify_nondegenerate(F, p, pinv)) {
        for (int i = 0; i < 15; ++i) g[i] = F[i];
        return;
    }

    uint64_t state = 0x9E3779B97F4A7C15ULL ^ p;
    int max_attempts = 1 << 20;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        /* Random U in Fp. */
        uint64_t U[9];
        int got = 0;
        for (int sub = 0; sub < 50 && !got; ++sub) {
            for (int i = 0; i < 9; ++i) {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                U[i] = m64_from_ui(state % p, p);
            }
            /* det(U) over Fp; in Montgomery. */
            uint64_t a44 = m64_mul(U[4], U[8], p, pinv);
            uint64_t a57 = m64_mul(U[5], U[7], p, pinv);
            uint64_t cof0 = m64_sub(a44, a57, p);
            uint64_t det_m = m64_mul(U[0], cof0, p, pinv);

            uint64_t a38 = m64_mul(U[3], U[8], p, pinv);
            uint64_t a56 = m64_mul(U[5], U[6], p, pinv);
            uint64_t cof1 = m64_sub(a38, a56, p);
            det_m = m64_sub(det_m, m64_mul(U[1], cof1, p, pinv), p);

            uint64_t a37 = m64_mul(U[3], U[7], p, pinv);
            uint64_t a46 = m64_mul(U[4], U[6], p, pinv);
            uint64_t cof2 = m64_sub(a37, a46, p);
            det_m = m64_add(det_m, m64_mul(U[2], cof2, p, pinv), p);

            if (det_m != 0) got = 1;
        }
        if (!got) continue;

        uint64_t cand[15];
        m64_apply_subst_modp(cand, F, U, p, pinv);
        if (m64_verify_nondegenerate(cand, p, pinv)) {
            for (int i = 0; i < 15; ++i) g[i] = cand[i];
            return;
        }
    }
    assert(0 && "spq_normalize_u64: exceeded max_attempts");
}

/* ===========================================================================
 *  spq_cm_lpoly_u32, spq_cm_lpoly_u64 (public)
 *
 *  L-polynomial det(I - Ap*T) mod p = 1 + Lp[0]*T + Lp[1]*T^2 + Lp[2]*T^3.
 *
 *  Coefficients:
 *    Lp[0] = -tr(Ap) mod p
 *    Lp[1] = sum of 2x2 principal minors mod p
 *    Lp[2] = -det(Ap) mod p
 * =========================================================================== */

void spq_cm_lpoly_u32 (uint32_t Lp[3], uint32_t Ap[3][3], uint32_t p) {
    /* tr = a00 + a11 + a22 */
    uint64_t tr = (uint64_t)Ap[0][0] + Ap[1][1] + Ap[2][2];
    tr %= p;
    Lp[0] = tr ? (uint32_t)(p - tr) : 0;

    /* 2x2 principal minors:
     *   M01 = a00*a11 - a01*a10
     *   M02 = a00*a22 - a02*a20
     *   M12 = a11*a22 - a12*a21
     */
    uint64_t pp = (uint64_t)p;
    uint64_t m01 = ((uint64_t)Ap[0][0] * Ap[1][1]) % pp;
    uint64_t t   = ((uint64_t)Ap[0][1] * Ap[1][0]) % pp;
    m01 = (m01 + pp - t) % pp;
    uint64_t m02 = ((uint64_t)Ap[0][0] * Ap[2][2]) % pp;
    t            = ((uint64_t)Ap[0][2] * Ap[2][0]) % pp;
    m02 = (m02 + pp - t) % pp;
    uint64_t m12 = ((uint64_t)Ap[1][1] * Ap[2][2]) % pp;
    t            = ((uint64_t)Ap[1][2] * Ap[2][1]) % pp;
    m12 = (m12 + pp - t) % pp;
    Lp[1] = (uint32_t)((m01 + m02 + m12) % pp);

    /* det(Ap) = a00*(a11*a22 - a12*a21) - a01*(a10*a22 - a12*a20)
     *         + a02*(a10*a21 - a11*a20) */
    uint64_t d0 = ((uint64_t)Ap[0][0] * m12) % pp;
    uint64_t s1 = ((uint64_t)Ap[1][0] * Ap[2][2]) % pp;
    uint64_t s2 = ((uint64_t)Ap[1][2] * Ap[2][0]) % pp;
    uint64_t mm = (s1 + pp - s2) % pp;
    uint64_t d1 = ((uint64_t)Ap[0][1] * mm) % pp;
    uint64_t s3 = ((uint64_t)Ap[1][0] * Ap[2][1]) % pp;
    uint64_t s4 = ((uint64_t)Ap[1][1] * Ap[2][0]) % pp;
    uint64_t mm2 = (s3 + pp - s4) % pp;
    uint64_t d2 = ((uint64_t)Ap[0][2] * mm2) % pp;
    uint64_t det = (d0 + pp - d1) % pp;
    det = (det + d2) % pp;
    Lp[2] = det ? (uint32_t)(p - det) : 0;
}

void spq_cm_lpoly_u64 (uint64_t Lp[3], uint64_t Ap[3][3], uint64_t p) {
    /* Same formula but with __uint128_t intermediates for p < 2^60.
     * Inputs and outputs in standard form (not Montgomery). */
    uint64_t tr = Ap[0][0] + Ap[1][1] + Ap[2][2];
    /* tr can be up to 3*(p-1) < 2^62; reduce. */
    tr %= p;
    Lp[0] = tr ? (p - tr) : 0;

    #define MULMOD(a, b) ((uint64_t)(((__uint128_t)(a) * (b)) % p))
    uint64_t m01 = MULMOD(Ap[0][0], Ap[1][1]);
    uint64_t t   = MULMOD(Ap[0][1], Ap[1][0]);
    m01 = (m01 + p - t) % p;
    uint64_t m02 = MULMOD(Ap[0][0], Ap[2][2]);
    t            = MULMOD(Ap[0][2], Ap[2][0]);
    m02 = (m02 + p - t) % p;
    uint64_t m12 = MULMOD(Ap[1][1], Ap[2][2]);
    t            = MULMOD(Ap[1][2], Ap[2][1]);
    m12 = (m12 + p - t) % p;
    Lp[1] = (m01 + m02 + m12) % p;

    uint64_t d0 = MULMOD(Ap[0][0], m12);
    uint64_t s1 = MULMOD(Ap[1][0], Ap[2][2]);
    uint64_t s2 = MULMOD(Ap[1][2], Ap[2][0]);
    uint64_t mm = (s1 + p - s2) % p;
    uint64_t d1 = MULMOD(Ap[0][1], mm);
    uint64_t s3 = MULMOD(Ap[1][0], Ap[2][1]);
    uint64_t s4 = MULMOD(Ap[1][1], Ap[2][0]);
    uint64_t mm2 = (s3 + p - s4) % p;
    uint64_t d2 = MULMOD(Ap[0][2], mm2);
    uint64_t det = (d0 + p - d1) % p;
    det = (det + d2) % p;
    Lp[2] = det ? (p - det) : 0;
    #undef MULMOD
}
