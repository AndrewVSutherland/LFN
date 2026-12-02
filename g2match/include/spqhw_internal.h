/* spqhw_internal.h -- tables shared between the single-curve spq Hasse-Witt
 * implementations (spqhw_u.c) and the 32-lane SoA batch (spqhw_batch.c).
 * Not a public API; see spqhw.h for that. */

#pragma once

#include <stdint.h>

/* degree-4 / degree-2 monomials in lex string order (see spqbase.h) */
static const int8_t spqhw_mono_d4[15][3] = {
    {4,0,0},{3,1,0},{3,0,1},{2,2,0},{2,1,1},{2,0,2},
    {1,3,0},{1,2,1},{1,1,2},{1,0,3},
    {0,4,0},{0,3,1},{0,2,2},{0,1,3},{0,0,4}
};
static const int8_t spqhw_mono_d2[6][3] = {
    {2,0,0},{1,1,0},{1,0,1},{0,2,0},{0,1,1},{0,0,2}
};

/* fixed (curve-independent) routing for the sparse tau iteration */
typedef struct {
    uint8_t sing_src[21];     /* singleton rows: dst q (=t_coord 0..20) reads src column */
    uint8_t dense_col[22];    /* dense rows: T-column jt reads window column dense_col[jt] */
    int8_t  gcA[4][15];       /* (a, t_idx) -> A column (t0 == 0), else -1 */
    int8_t  gcM[4][15];       /* (a, t_idx) -> M column (t0 > 0), else -1 */
    uint8_t pi_col[3][15];    /* extraction rows u in {xy, y^2, yz} */
    uint8_t perm15[6][15];    /* the 6 coordinate permutations acting on coefs */
    /* Remark-5.26 cover routing: window-label x-parity classes.  The odd
     * substep writes the 12 odd-a singleton targets; the even substep the
     * 7 dense rows (whose live sources are the cov_dense_live columns,
     * n=10) + the 9 even-a singletons. */
    uint8_t cov_odd_sing[12];
    uint8_t cov_even_sing[9];
    uint8_t cov_dense_live[22];
    int     cov_n_odd, cov_n_even, cov_n_dl;
    int     built;
} spqhw_tables_t;

extern spqhw_tables_t spqhw_UT;
void spqhw_build_tables(void);

/* lex-string index of degree-6 monomial (a,b,c) */
static inline int spqhw_idx_d6(int a, int b, int c) {
    (void)c;
    int idx = 0;
    for (int k = 6; k > a; --k) idx += 7 - k;
    return idx + (6 - a - b);
}

/* Precomputed random-substitution family for normalization: K fixed
 * GL3(F_p) elements as their induced 15x15 actions on quartic coefficient
 * vectors (column j = coefficients of mono_j(U x)), entries in [0,p).
 * Deterministically seeded; regenerated per prime.  SPQHW_NORM_K comes
 * from the public header. */
#include "spqhw.h"
void spqhw_gen_subst_mats(uint16_t T[SPQHW_NORM_K][15][15], uint32_t p);
