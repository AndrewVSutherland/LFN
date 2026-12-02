// g3hw.h -- the HASSE-WITT mod-p filter for the streamed dim-6 S_p build in
// g3eulermatch.c (the successor to the Jacobian-order filter of g3jac.h; validated against a
// Magma reference implementation).
//
// Single-prime algorithm of arXiv:1410.5222 (Harvey--Sutherland), genus 3:
// for X: y^2 = g(x) over F_p (deg g in {7,8}, squarefree, p >= 11):
//  * for three translates a with g(a) != 0 (distinct mod p; always exist since
//    g has <= 8 roots), compute the FIRST ROW of the Hasse-Witt matrix of
//    y^2 = h(x) := g(x+a) via the coefficient recurrence for h^n, n = (p-1)/2:
//    the row vector v_k = [h^n_{k-r+1..k}] (r = deg g) satisfies
//    v_k = (2k h_0)^{-1} v_{k-1} M_k with M_k sparse (subdiagonal 2k h_0, last
//    column (r-j-2k) h_{r-j}).  Over k = 1..p-1 the aggregate scalar is
//    prod (2k h_0)^{-1} = (2^{p-1} h_0^{p-1} (p-1)!)^{-1} === -1 by Wilson/Euler
//    ... combined with Lemma 4's normalization the net sign is -legendre(h_0,p):
//    the chain runs DIVISION-FREE and one Legendre lookup fixes the sign.
//    W^1(a) = -(h_0|p) * [v(r), v(r-1), v(r-2)]  (= [w_11, w_12, w_13]).
//  * reconstruct the full 3x3 W from the three first rows by the translated-curve
//    theorem W(a) = T(a) W T(-a) (paper section 6): column-by-column Vandermonde
//    solve in the a_i with correction terms from the earlier columns.
//  * L_p(T) === det(I - T W) mod p  ==>  (c1,c2,c3) === (-tr W, e2(W), -det W).
// Validated: the Magma prototype matches LPolynomial mod p on 480/480 random
// curves at p in {23..61} (incl. deg 7 and x | g); the C port is A/B'd against
// Magma via the `hwvec` mode of g3jac_test + the byte-identical build A/B.
//
// FILTER: in the sweep tail N1 is exact, so b1 = N1-(p+1+s*a1) is pinned per
// twist family s; a member has (c2,c3) === the admissible pair mod p, so the
// test is 1-2 comparisons with false-positive rate ~2/p^2 (measured at the
// predicted rate by the prototype).  Deterministic, branch-free (perfect for a
// later SIMD batch across forms), zero false negatives by construction.
// Survivors keep the exact standalone N2 + N3 stages: S_p stays byte-identical.
//
// Cost per form (scalar): 3(p-1) steps x ~(3r-1) mults ~= 70p mults -- ~13x less
// than the scalar Jacobian filter chain, with no atypical fallback at all.

#ifndef G3HW_H
#define G3HW_H

#include <stdint.h>
#include <string.h>
#include "g3jac.h"      // g3jac_fp: the F_p table layer (Barrett mul, inv/qr tables)

// (c1,c2,c3) mod p of y^2 = g(x), deg g = dg in {7,8} (g[dg] != 0 mod p assumed,
// squarefree assumed -- the sweep gates both).  Returns 0 and fills c[3].
static inline int g3hw_c123 (g3jac_fp *F, uint32_t g[9], int dg, uint32_t c[3])
{
    uint32_t p = F->p;
    uint32_t rows[3][3];    // rows[i] = [w_11(a_i), w_12(a_i), w_13(a_i)]
    uint32_t as[3]; int na = 0;
    for ( uint32_t a = 0 ; a < p && na < 3 ; a++ ) {
        uint32_t v = 0;
        for ( int i = dg ; i >= 0 ; i-- ) v = g3jac_red (F, v*a + g[i]);
        if ( v ) as[na++] = a;
    }
    if ( na < 3 ) return -1;                       // impossible for squarefree g, p >= 11
    int r = dg;
    for ( int t = 0 ; t < 3 ; t++ ) {
        uint32_t a = as[t], h[9];
        memcpy (h, g, sizeof(h));
        if ( a )                                    // h = g(x+a): synthetic Taylor shift
            for ( int i = 0 ; i < dg ; i++ )
                for ( int j = dg-1 ; j >= i ; j-- ) h[j] = g3jac_red (F, h[j] + g3jac_mul (F, a, h[j+1]));
        uint32_t h0 = h[0];
        uint32_t v[9]; memset (v, 0, sizeof(v)); v[r-1] = 1;    // V_0 = e_r (0-based)
        // t_i tracks (r - i - 2k) mod p for i = 0..r-1, decremented by 2 per step
        uint32_t ti[9];
        for ( int i = 0 ; i < r ; i++ ) ti[i] = g3jac_red (F, (uint32_t)(r - i) + 2*p - 2);  // k = 1
        uint32_t w[9];
        for ( uint32_t k = 1 ; k < p ; k++ ) {
            uint32_t s = g3jac_mul (F, g3jac_red (F, 2*k), h0);
            uint32_t acc = 0;
            for ( int i = 0 ; i < r ; i++ ) acc = g3jac_red (F, acc + g3jac_mul (F, v[i], g3jac_mul (F, ti[i], h[r-i])) );
            for ( int m = 0 ; m < r-1 ; m++ ) w[m] = g3jac_mul (F, s, v[m+1]);
            w[r-1] = acc;
            memcpy (v, w, sizeof(v));
            for ( int i = 0 ; i < r ; i++ ) ti[i] = ti[i] >= 2 ? ti[i] - 2 : ti[i] + p - 2;
        }
        // W^1(a) = -(h0|p) * [v[r-1], v[r-2], v[r-3]] = [w_11, w_12, w_13]
        if ( F->qr[h0] ) { rows[t][0] = g3jac_neg1 (F, v[r-1]); rows[t][1] = g3jac_neg1 (F, v[r-2]); rows[t][2] = g3jac_neg1 (F, v[r-3]); }
        else             { rows[t][0] = v[r-1]; rows[t][1] = v[r-2]; rows[t][2] = v[r-3]; }
    }
    // reconstruct W column by column: Vandermonde V[i][k] = a_i^k, corrections from
    // the earlier columns: w_1j(a_i) = sum_k a_i^{k-1} w_kj + w_j(a_i),
    // w_j(a) = sum_{k} sum_{l<j} binom(j-1,l-1) (-1)^{j-l} a^{k-1+j-l} w_kl
    uint32_t W[3][3];
    uint32_t V[3][3], Vi[3][3];
    for ( int i = 0 ; i < 3 ; i++ ) { V[i][0] = 1; V[i][1] = g3jac_red (F, as[i]); V[i][2] = g3jac_mul (F, as[i], as[i]); }
    {   // 3x3 inverse mod p (adjugate / det)
        uint32_t d0 = g3jac_sub2 (F, g3jac_mul (F, V[1][1], V[2][2]), g3jac_mul (F, V[1][2], V[2][1]));
        uint32_t d1 = g3jac_sub2 (F, g3jac_mul (F, V[1][0], V[2][2]), g3jac_mul (F, V[1][2], V[2][0]));
        uint32_t d2 = g3jac_sub2 (F, g3jac_mul (F, V[1][0], V[2][1]), g3jac_mul (F, V[1][1], V[2][0]));
        uint32_t det = g3jac_add2 (F, g3jac_sub2 (F, g3jac_mul (F, V[0][0], d0), g3jac_mul (F, V[0][1], d1)), g3jac_mul (F, V[0][2], d2));
        uint32_t di = g3jac_finv (F, det);
        for ( int i = 0 ; i < 3 ; i++ ) for ( int j = 0 ; j < 3 ; j++ ) {
            int i1 = (i+1)%3, i2 = (i+2)%3, j1 = (j+1)%3, j2 = (j+2)%3;
            uint32_t m = g3jac_sub2 (F, g3jac_mul (F, V[j1][i1], V[j2][i2]), g3jac_mul (F, V[j1][i2], V[j2][i1]));
            Vi[i][j] = g3jac_mul (F, m, di);        // (V^{-1})[i][j] = cof_ji / det
        }
    }
    static int8_t binm[3][3] = { {1,0,0}, {1,1,0}, {1,2,1} };   // binom(j-1,l-1), 1-based j,l
    for ( int j = 0 ; j < 3 ; j++ ) {               // column j (0-based; paper j-1)
        uint32_t rhs[3];
        for ( int i = 0 ; i < 3 ; i++ ) {
            uint32_t corr = 0;
            for ( int k = 0 ; k < 3 ; k++ ) for ( int l = 0 ; l < j ; l++ ) {
                uint32_t ap = 1;                     // a_i^{k + j - l}  (0-based exponent k-1+j-l -> k+j-l... 1-based k-1 + j+1-(l+1) = k+j-l-1; 0-based k + j - l - ... )
                for ( int e = 0 ; e < k + j - l ; e++ ) ap = g3jac_mul (F, ap, g3jac_red (F, as[i]));
                uint32_t term = g3jac_mul (F, g3jac_mul (F, (uint32_t)binm[j][l], ap), W[k][l]);
                if ( (j - l) & 1 ) corr = g3jac_sub2 (F, corr, term); else corr = g3jac_add2 (F, corr, term);
            }
            rhs[i] = g3jac_sub2 (F, rows[i][j], corr);
        }
        for ( int k = 0 ; k < 3 ; k++ ) {
            uint32_t s = 0;
            for ( int i = 0 ; i < 3 ; i++ ) s = g3jac_add2 (F, s, g3jac_mul (F, Vi[k][i], rhs[i]));
            W[k][j] = s;
        }
    }
    // (c1,c2,c3) === (-tr W, e2(W), -det W) mod p
    uint32_t tr = g3jac_add2 (F, g3jac_add2 (F, W[0][0], W[1][1]), W[2][2]);
    uint32_t e2 = g3jac_sub2 (F,
        g3jac_add2 (F, g3jac_add2 (F, g3jac_mul (F, W[0][0], W[1][1]), g3jac_mul (F, W[0][0], W[2][2])), g3jac_mul (F, W[1][1], W[2][2])),
        g3jac_add2 (F, g3jac_add2 (F, g3jac_mul (F, W[0][1], W[1][0]), g3jac_mul (F, W[0][2], W[2][0])), g3jac_mul (F, W[1][2], W[2][1])));
    uint32_t m00 = g3jac_sub2 (F, g3jac_mul (F, W[1][1], W[2][2]), g3jac_mul (F, W[1][2], W[2][1]));
    uint32_t m01 = g3jac_sub2 (F, g3jac_mul (F, W[1][0], W[2][2]), g3jac_mul (F, W[1][2], W[2][0]));
    uint32_t m02 = g3jac_sub2 (F, g3jac_mul (F, W[1][0], W[2][1]), g3jac_mul (F, W[1][1], W[2][0]));
    uint32_t dt = g3jac_add2 (F, g3jac_sub2 (F, g3jac_mul (F, W[0][0], m00), g3jac_mul (F, W[0][1], m01)), g3jac_mul (F, W[0][2], m02));
    c[0] = g3jac_neg1 (F, tr); c[1] = e2; c[2] = g3jac_neg1 (F, dt);
    return 0;
}

// --E fixed elliptic base: b1fix = -a_p(E) restricts each twist family s to the single
// b1 = s*b1fix (a global quadratic twist of X flips a1 and b1 jointly); the sentinel
// G3HW_B1FREE keeps the free |b1| <= Bwin window (byte-identical to the pre---E filter).
#define G3HW_B1FREE INT32_MIN

// The sweep filter: given exact N1 (pts), target (a1,a2), twist flag and window
// Bwin = floor(2 sqrt p): PASS (1) iff some twist family s has |b1| <= Bwin and
// (c2,c3) === the admissible pair mod p; also returns 1 when g3hw_c123 is
// unusable (never happens for the sweep's squarefree deg>=7 forms).
static inline int g3hw_filter (g3jac_fp *F, uint32_t g[9], int dg, int pts,
                               int a1, int a2, int twist, int Bwin, int b1fix)
{
    uint32_t p = F->p, c[3];
    int have = 0; uint32_t want2[2], want3[2]; int nfam = 0;
    for ( int s = 1 ; s >= (twist ? -1 : 1) ; s -= 2 ) {
        int b1 = pts - (int)(p+1) - s*a1;
        if ( b1fix != G3HW_B1FREE ? b1 != s*b1fix : (b1 < -Bwin || b1 > Bwin) ) continue;
        // L_A,s * (1 + b1 T + p T^2): c2 = a2 + s a1 b1 + p, c3 = p s a1 + a2 b1 + p s a1
        int64_t c2 = (int64_t)a2 + (int64_t)s*a1*b1 + p;
        int64_t c3 = 2LL*p*s*a1 + (int64_t)a2*b1;
        int64_t r2 = c2 % (int64_t)p; if ( r2 < 0 ) r2 += p;
        int64_t r3 = c3 % (int64_t)p; if ( r3 < 0 ) r3 += p;
        want2[nfam] = (uint32_t)r2; want3[nfam] = (uint32_t)r3; nfam++;
    }
    if ( ! nfam ) return 0;                        // no family within the N1 window
    if ( ! have ) { if ( g3hw_c123 (F, g, dg, c) ) return 1; have = 1; }
    for ( int i = 0 ; i < nfam ; i++ ) if ( c[1] == want2[i] && c[2] == want3[i] ) return 1;
    return 0;
}

#endif // G3HW_H
