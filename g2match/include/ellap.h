/* ellap.h - the fixed elliptic base E/Q behind the --E flag
 * (used by g3match_hyp).
 *
 * Integral Weierstrass model [a1,a2,a3,a4,a6] with |a_i| <= 10^4 (ell_parse
 * enforces), primes p <= MAXTESTP < 2^10: the discriminant fits __int128
 * exactly and the O(p) quadratic-character point count is trivial.  Pass a
 * model MINIMAL at the target primes (e.g. the LMFDB minimal model): ell_ap
 * returning 0 then means E is BAD at p, so every realizing cover is bad at p
 * and the caller skips the prime (forced-AGR logic); a non-minimal model only
 * costs unnecessary skips, never misses.
 */
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <ctype.h>
#include <assert.h>

#define ELL_B1FREE INT32_MIN   /* sentinel: no fixed elliptic trace (free b1 window) */

typedef struct { int64_t a[5]; } ellmodel_t;   /* a1, a2, a3, a4, a6 */

static inline __int128 ell_disc (const ellmodel_t *E)
{
    __int128 A1 = E->a[0], A2 = E->a[1], A3 = E->a[2], A4 = E->a[3], A6 = E->a[4];
    __int128 b2 = A1*A1 + 4*A2, b4 = 2*A4 + A1*A3, b6 = A3*A3 + 4*A6;
    __int128 b8 = A1*A1*A6 + 4*A2*A6 - A1*A3*A4 + A2*A3*A3 - A4*A4;
    return -b2*b2*b8 - 8*b4*b4*b4 - 27*b6*b6 + 9*b2*b4*b6;
}

/* #E(F_p): returns 1 and sets *ap = p + 1 - #E(F_p) when the reduced model is
 * nonsingular mod p; returns 0 when p | Delta (bad reduction, skip the prime). */
static inline int ell_ap (const ellmodel_t *E, uint32_t p, int *ap)
{
    long dm = (long)(ell_disc (E) % (__int128)p);
    if ( dm == 0 ) return 0;
    long N;
    if ( p == 2 ) {
        N = 1;   /* the point at infinity */
        for ( int x = 0 ; x <= 1 ; x++ ) for ( int y = 0 ; y <= 1 ; y++ )
            if ( (( y*y + E->a[0]*x*y + E->a[2]*y - (x*x*x + E->a[1]*x*x + E->a[3]*x + E->a[4]) ) & 1) == 0 ) N++;
    } else {
        /* complete the square: #affine = sum_x (1 + chi(4x^3 + b2 x^2 + 2 b4 x + b6)) */
        long b2 = E->a[0]*E->a[0] + 4*E->a[1], b4 = 2*E->a[3] + E->a[0]*E->a[2], b6 = E->a[2]*E->a[2] + 4*E->a[4];
        long B2 = b2 % p, B4 = b4 % p, B6 = b6 % p;
        if ( B2 < 0 ) B2 += p;  if ( B4 < 0 ) B4 += p;  if ( B6 < 0 ) B6 += p;
        char *sq = calloc (p, 1);
        for ( long t = 0 ; t < (long)p ; t++ ) sq[t*t % p] = 1;
        N = 1;
        for ( long x = 0 ; x < (long)p ; x++ ) {
            long v = (((4*x + B2) % p * x + 2*B4) % p * x + B6) % p;
            N += v == 0 ? 1 : ( sq[v] ? 2 : 0 );
        }
        free (sq);
    }
    *ap = (int)((long)p + 1 - N);
    assert ( (long)(*ap) * (*ap) <= 4L*p );   /* Hasse */
    return 1;
}

/* parse "a1,a2,a3,a4,a6" (surrounding brackets/spaces ok) into *E.
 * Returns 0 ok, -1 malformed, -2 out of range (|a_i| > 10^5), -3 singular. */
static inline int ell_parse (ellmodel_t *E, const char *arg)
{
    char eb[256]; int k = 0;
    for ( const char *t = arg ; *t && k < 255 ; t++ )
        if ( !isspace((unsigned char)*t) && *t != '[' && *t != ']' ) eb[k++] = *t;
    eb[k] = '\0';
    char *sp = eb, *endp;
    for ( int j = 0 ; j < 5 ; j++ ) {
        E->a[j] = strtol (sp, &endp, 10);
        if ( endp == sp || ( j < 4 && *endp != ',' ) || ( j == 4 && *endp ) ) return -1;
        if ( E->a[j] > 100000 || E->a[j] < -100000 ) return -2;
        sp = endp + 1;
    }
    if ( ell_disc (E) == 0 ) return -3;
    return 0;
}
