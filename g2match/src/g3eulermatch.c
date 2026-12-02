// g3match_hyp -- genus-3 hyperelliptic Euler-match search, the genus-3 variant of g2match.
//
//   g3match_hyp <lpoly-file> <height> [--pskip P[,P..]] [--primes P[,P..]] [--norm-sieve P[,P..]]
//               [--twist] [--E a1,a2,a3,a4,a6] [--threads T] [--jobs J] [--jobid I] [--estimate]
//               [--no-dedup] [--allow-k K] [--maxcnt X] [--plan-probe K] [--cache-dir D]
//               [--check '[[f..],[h..]]'] [-o out]
//
// Searches for genus-3 hyperelliptic curves X: y^2 + h(x) y = f(x) over Q (deg f <= 8, h in {0,1}[x]
// of degree <= 4) whose Jacobian has the target abelian surface A as an isogeny factor, Jac(X) ~ A x E
// for an elliptic curve E/Q: at each prime p of the input, L_p(X) = L_A(T) (1 + b1 T + p T^2) for some
// |b1| <= isqrt(4p) (b1 = -a_p(E), unknown and independent at each prime; that one E accounts for all
// of them is left to the verification), or for b1 = -a_p(E) with --E.
//
// With L_A = 1 + a1 T + a2 T^2 + p a1 T^3 + p^2 T^4 the genus-3 L-polynomial is
//   1 + c1 T + c2 T^2 + c3 T^3 + p c2 T^4 + p^2 c1 T^5 + p^3 T^6,
//   c1 = a1 + b1,  c2 = a2 + a1*b1 + p,  c3 = 2*p*a1 + a2*b1,
// and in terms of point counts
//   N1 = #X(F_p)   = p   + 1 + c1
//   N2 = #X(F_p^2) = p^2 + 1 - (c1^2 - 2*c2)
//   N3 = #X(F_p^3) = p^3 + 1 + c1^3 - 3*c1*c2 + 3*c3
// The admissible set at p is the 2*isqrt(4p)+1 triples (N1,N2,N3) over b1; N1 determines b1.
//
// The search is g2match's (CRT enumeration + SIMD bitmap sieve + point-count tail) with nine
// coefficients:
//   - each prime's set S_p of smooth models over F_p with an admissible triple is built on demand:
//     by a target-specific funnel over all p^9 forms for p <= 7, from a 6-dimensional family of forms
//     that meets every isomorphism class for larger p, and, for a large CRT generator, as orbit
//     representatives only, whose members are generated during the scan (the streamed top CRT digit);
//   - the 20 h (the 32 in {0,1}[x] of degree <= 4 up to reversal) are the model loop; a "2,a1,a2" line
//     instead folds p = 2 into the enumeration over the smooth (f mod 2, h) admissible at 2, which
//     doubles the modulus (and so the height reached), and finds only covers smooth at 2;
//   - bitmap primes are p <= 11 (a base-p index of 9 digits fits 32 bits); point-count primes
//     11 <= p <= 23 can also sieve with a bitmap of normalized forms (--norm-sieve, or chosen
//     automatically), and a Hasse-Witt (c1,c2,c3 mod p) prefilter runs ahead of the exact tail;
//   - the scalar tail tests, per point-count prime: (i) the N1 window (b1 := N1-(p+1)-a1 must have
//     |b1| <= isqrt(4p)), (ii) N2 via fastcount_d2, (iii) N3 via fastcount_d3 (trace-only primes test
//     (i) only); under --allow-k the three tests at one prime count as ONE failure (a per-record
//     flag, as in g2).  An emitted model is also smooth at every point-count prime (p does not divide
//     its discriminant) and has |f_i| <= height.
//
// Input: lines "p,a1,a2" (full local factor of A, p <= 127, ordered by p) then "p,a1" (trace only,
// p <= 1000), for p = 2 or an odd prime, each prime once.  Each match prints to stdout (or -o) as
// "<|disc|>:[[f0,..,f8],[h0,..,h4]]" (trailing zeros omitted, one canonical model per symmetry class
// unless --no-dedup); all diagnostics go to stderr, whose last line is
// "models=.. wall=..s cyc/model=.. thread-ns/model=..".  --jobs: job jobid owns the contiguous
// candidate range [jobid*ceil(cnt/jobs), ...), independent of the thread count.
//
// The candidates are a function of the input file and the flags alone.  The environment variables
// change how the search is done, not its result: G3_SP_CACHE (= --cache-dir), G3_SP_BUILD_THREADS,
// G3_ESTIMATE_SECS, G3_STREAM_MEM_CAP, G3_THREADPROBE, G3_PROBE, G3_HWTAIL, and the S_p build choices
// G3_STREAM, G3_FUNNEL_BUILD, G3_SLICE_DIM7, G3_HWFILTER, G3_JACFILTER, G3_TRANSPORTER; or they are
// diagnostics: G2_VERBOSE_ORBITS, G3_BUILD_PROFILE, G3_TAILPROF, G3_DUMP_SP (print S_p),
// G3_TEST_COUNTS (test the point counts) and the profiling switches G3_GEN_ONLY and G3_NORM_ONLY,
// which skip parts of the scan.

#include <assert.h>
#include <stdio.h>
#include <unistd.h>
#include <getopt.h>
#include <sys/stat.h>
#include <omp.h>
#include "polyparse.h"
#include "mpzpolyutil.h"
#include "b32.h"
#include "m64.h"
#include "bitmap.h"
#include "g3jac.h"
#include "g3hw.h"
#include "g3hw_simd.h"
#include "cstd.h"
#include "ellap.h"

uint32_t small_primes[] = {0,2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,211,223,227,229,233,239,241,251};

#define MAXFACTORS  256         // room for many trace-only tail-filter primes (was 30; usp4 g3 inputs use ~165)
#define MAXTESTP    1000        // largest odd point-count (trace) filter prime; the tail is 64-bit (fastcount over
                                // F_p via ys[9p^2], N1 range-check). Full (3-field) primes stay <=127 (need ys3~p^3).
#define MAXG3FP     13          // primes p <= MAXG3FP are always built (CRT-generator candidates); larger ones on demand
#define MAXMATERP   19          // largest pinned generator materialized by the full funnel;
                                // larger pinned primes build reps-only (streamed top CRT digit)
#define MAXBRUTEP   89          // largest prime eligible for the brute / slice S_p build (full p^9 funnel
                                // only for p<=19; p>19 uses the orbit-rep SLICE {g8 in {1,nu}, g7=0}).
                                // Raised 43 -> 61 (#117) -> 89 (2026-07-06, = G3JAC_MAXP, the exact
                                // 16-bit HW-chain bound 8*(p-1)^2 < 2^16): single-streamed-prime configs
                                // now cover heights up to (89-1)/2 = 44 without the fold (73 -> h36,
                                // the 1274_1 ladder).  Cost honesty: the reps build is p^{7+o(1)} --
                                // measured 11 s / 47 s / 69 s at p = 23/29/31 (30t), extrapolating to
                                // ~4 h at 67 and ~8 h at 73; the pre-build banner warns, G3_SP_CACHE
                                // amortizes across a campaign, and the optimizer's build penalty
                                // (calibrated at p <= 31) charges it.  The per-thread streamed-scan
                                // orbit buffer is 5*gl2*16 bytes (1.1 GB at 61, 2.2 GB at 73, 5.0 GB
                                // at 89): the G3_STREAM_MEM_CAP guard below errors with guidance
                                // instead of OOMing the box.
#define MAXBITMAPP  11          // largest bitmap prime: 11^9 < 2^32 fits the int32 SIMD Horner; 13^9 does not
#define MAXN        (1L<<27)
#define NMODELS     20          // h in {0,1}^5 modulo reversal rev(h)(x) = x^4 h(1/x): 8 palindromes + 12 pairs
#define NADM_MAX    127         // 2*isqrt(4*MAXTESTP)+1 admissible b1-triples at the largest test prime (p<=1000)

uint32_t primitive_roots[MAXTESTP+1];   // smallest primitive root mod each prime p <= MAXTESTP (1 for p = 2); see init_primitive_roots

// Fill primitive_roots[p] with the smallest primitive root mod p for every prime p <= MAXTESTP, and 0
// for every other p (the parser's primality test).  For p < 128 this reproduces the former literal
// table.  F_p^2 is F_p(sqrt(s)) for s = primitive_roots[p], which is a non-residue.
static void init_primitive_roots (void)
{
    for ( uint32_t p = 2 ; p <= MAXTESTP ; p++ ) {
        int prime = 1; for ( uint32_t d = 2 ; d*d <= p ; d++ ) if ( p % d == 0 ) { prime = 0; break; }
        if ( !prime ) { primitive_roots[p] = 0; continue; }
        if ( p == 2 ) { primitive_roots[p] = 1; continue; }
        uint32_t q[16], nq = 0, m = p-1;
        for ( uint32_t d = 2 ; d*d <= m ; d++ ) if ( m % d == 0 ) { q[nq++] = d; while ( m % d == 0 ) m /= d; }
        if ( m > 1 ) q[nq++] = m;
        for ( uint32_t g = 2 ; g < p ; g++ ) {
            int ok = 1;
            for ( uint32_t k = 0 ; k < nq && ok ; k++ ) {
                uint64_t e = (p-1)/q[k], b = g, r = 1;
                while ( e ) { if ( e & 1 ) r = r*b % p; b = b*b % p; e >>= 1; }
                if ( r == 1 ) ok = 0;
            }
            if ( ok ) { primitive_roots[p] = g; break; }
        }
    }
}

// The 20 h-model representatives, built by init_hmodels(): for v = 0..31 encoding
// (h0,h1,h2,h3,h4) with h0 the MSB (prototype hset() product order), keep v <= bitrev5(v).
// hs[0] is h=0. h2s = h^2 (9 coefficients, max value 5). dhs = deg h (-1 for h=0).
// h_even: h(-x)=h(x) (h1=h3=0, x->-x fixes h); h_odd: h(-x)=-h(x) (h0=h2=h4=0, (x,y)->(-x,-y));
// h_ksym: h palindromic (x->1/x fixes h). Unlike genus 2 (where only h=0 had both), FIVE genus-3
// h-models are fixed by both a sign symmetry and reversal (0, x^2, x+x^3, 1+x^4, 1+x^2+x^4) --
// the canonicalization below applies the full Klein-4 rule to all of them.
int64_t hs[NMODELS][5];
int     dhs[NMODELS];
int64_t h2s[NMODELS][9];
int     h_even[NMODELS], h_odd[NMODELS], h_ksym[NMODELS];
int     vtok[32];               // 5-bit h-vector value -> model index, or -1 for non-representatives

static void init_hmodels (void)
{
    int k = 0;
    for ( int v = 0 ; v < 32 ; v++ ) vtok[v] = -1;
    for ( int v = 0 ; v < 32 ; v++ ) {
        int rev = 0;
        for ( int i = 0 ; i < 5 ; i++ ) if ( v & (1<<i) ) rev |= 1<<(4-i);
        if ( v > rev ) continue;                       // non-representative member of its reversal pair
        for ( int i = 0 ; i < 5 ; i++ ) hs[k][i] = (v >> (4-i)) & 1;
        dhs[k] = -1;
        for ( int i = 4 ; i >= 0 ; i-- ) if ( hs[k][i] ) { dhs[k] = i; break; }
        for ( int j = 0 ; j < 9 ; j++ ) h2s[k][j] = 0;
        for ( int i = 0 ; i < 5 ; i++ ) for ( int j = 0 ; j < 5 ; j++ ) h2s[k][i+j] += hs[k][i]*hs[k][j];
        h_even[k] = ( hs[k][1] == 0 && hs[k][3] == 0 );
        h_odd[k]  = ( hs[k][0] == 0 && hs[k][2] == 0 && hs[k][4] == 0 );
        h_ksym[k] = ( v == rev );
        vtok[v] = k;
        k++;
    }
    assert ( k == NMODELS );
    assert ( vtok[0] == 0 );                            // hs[0] = h=0 (Klein-4 class like g2's k=0)
}

// 16-byte model records (9 coefficients + 7 zero pad). Any fixed total order works (it only
// canonicalizes indexing); we use the unsigned __int128 little-endian load order, which is
// deterministic. The may_alias typedef lets g3_iso_class juggle records as 128-bit values
// over the char buffers exactly the way g2_iso_class did with int64_t.
typedef uint128_t __attribute__((may_alias)) u128a;
static inline uint128_t ld128 (const void *x) { uint128_t v; memcpy (&v, x, 16); return v; }

int ccmp (const void *a, const void *b)
{
    uint128_t x = ld128(a), y = ld128(b);
    return x < y ? -1 : ( x > y ? 1 : 0 );
}

void c_poly_fprint (FILE *fp, char f[16])
{
    int d;
    for ( d = 8 ; d >= 0 && f[d] == 0 ; d-- );
    fprintf (fp, "[");
    for ( int i = 0 ; i <= d ; i++ ) fprintf (fp, "%s%d", i?",":"", f[i]);
    fprintf (fp, "]\n");
}

// binary search over 16-byte records sorted in ccmp (uint128) order
long bsrch16 (const char *a, long n, const char *key)
{
    uint128_t k = ld128(key);
    long l = 0, u = n;
    while ( l < u ) {
        long m = l + ((u-l) >> 1);
        uint128_t v = ld128(a + 16*m);
        if ( k < v ) { u = m; continue; }
        if ( k > v ) { l = m+1; continue; }
        return m;
    }
    return -1;
}

// The three orbit generators (genus-3 analogues of g2's act1/act2/act3; validated by the
// prototype: their BFS closure partitions the squarefree deg-7/8 models exactly, with
// |orbit| = p(p-1)^2(p+1)/aut).
// act1: o(x) = x^8 * f((x+1)/x):  o[m] = sum_i f_i * C(i, m-8+i)  (binomials up to C(8,*))
static inline void act1 (char o[16], char f[16], uint32_t p, uint64_t pinv)
{
    o[8] = b32_red(f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8],p,pinv);
    o[7] = b32_red(f[1]+2*f[2]+3*f[3]+4*f[4]+5*f[5]+6*f[6]+7*f[7]+8*f[8],p,pinv);
    o[6] = b32_red(f[2]+3*f[3]+6*f[4]+10*f[5]+15*f[6]+21*f[7]+28*f[8],p,pinv);
    o[5] = b32_red(f[3]+4*f[4]+10*f[5]+20*f[6]+35*f[7]+56*f[8],p,pinv);
    o[4] = b32_red(f[4]+5*f[5]+15*f[6]+35*f[7]+70*f[8],p,pinv);
    o[3] = b32_red(f[5]+6*f[6]+21*f[7]+56*f[8],p,pinv);
    o[2] = b32_red(f[6]+7*f[7]+28*f[8],p,pinv);
    o[1] = b32_red(f[7]+8*f[8],p,pinv);
    o[0] = f[8];
    for ( int i = 9 ; i < 16 ; i++ ) o[i] = 0;
}

// act2: o(x) = f(r*x), r a primitive root
static inline void act2 (char o[16], char f[16], uint32_t r, uint32_t p, uint64_t pinv)
{
    uint32_t q = r;
    o[0] = f[0];
    for ( int i = 1 ; i < 9 ; i++ ) { o[i] = b32_mul(f[i],q,p,pinv); q = b32_mul(q,r,p,pinv); }
    for ( int i = 9 ; i < 16 ; i++ ) o[i] = 0;
}

// act3: o = r^2 * f (square scalings)
static inline void act3 (char o[16], char f[16], uint32_t r2, uint32_t p, uint64_t pinv)
{
    for ( int i = 0 ; i < 9 ; i++ ) o[i] = b32_mul(r2,f[i],p,pinv);
    for ( int i = 9 ; i < 16 ; i++ ) o[i] = 0;
}

// computes the orbit of f under PGL2 and (square) scaling -- the direct port of g2_iso_class
// to 16-byte records. o should have room for 5*p(p-1)^2(p+1) 16-byte entries: the BFS frontier
// is a subset of the orbit (<= gl2), so the new-image block u never exceeds w + gl2 + 3*gl2 =
// w + 4*gl2 = v, and the merge scratch at v holds at most gl2 entries (provable bound -- g2
// used 3*gl2 with v at 2*gl2, valid empirically; we take the provable sizing, memory is cheap).
static inline long g3_iso_class (char o[], char f[], uint32_t p, uint64_t pinv)
{
    uint32_t r, r2;
    u128a *e, *w, *s, *t, *u, *v, *x, *y, *z;

    assert ( f[9] == 0 && f[15] == 0 );
    r = primitive_roots[p];
    r2 = b32_sqr(r,p,pinv);
    w = s = t = (u128a *)o;
    v = (u128a *)o + (int64_t)4*p*(p-1)*(p-1)*(p+1);
    *t++ = ld128(f);
    while ( s < t ) {
        u = t;
        for ( x = s ; x < t ; x++ ) {
            act1 ((char*)(u++), (char*)x, p, pinv);
            act2 ((char*)(u++), (char*)x, r, p, pinv);
            act3 ((char*)(u++), (char*)x, r2, p, pinv);
        }
        assert (u <= v);

        // merge old (s to t) and older (w to s)
        memcpy (v, w, (s-w)*sizeof(*w)); e = v + (s-w);
        for ( x = v, y = s, z = w ; x < e && y < t ; ) if ( *x < *y ) *z++ = *x++; else *z++ = *y++;
        while ( x < e ) *z++ = *x++;
        while ( y < t ) *z++ = *y++;

        // sort new entries and remove duplicates within new
        qsort (t, u-t, sizeof(*t), ccmp);
        for ( x = t, y = t+1; y < u ; y++ ) if ( *y != *x ) *(++x) = *y;
        u = ++x;

        // remove new entries already in old
        for ( x = y = t, z = w ; y < u ; y++ ) { while ( z < t && *z < *y ) z++; if ( z >= t || *z > *y ) *x++ = *y; }
        u = x;
        s = t; t = u;
    }
    return s-w;
}

// ---------------- transporter orbit dedup (the step-(2) redesign) ----------------
// For a dim-6/dim-7 slice member f (f7 = 0, f8 != 0), compute the FULL-orbit
// uint128 lex-min representative and the EXACT orbit size |G|/|Stab_G(f)|,
// G = PGL2 x squares (|G| = (p^3-p)(p-1)/2), WITHOUT enumerating the orbit.
// PGL2 = disjoint union sigma_r B over the p+1 right cosets (sigma_r: x -> r + 1/x,
// plus the identity coset); every group element factors UNIQUELY as sigma_r followed
// by x -> alpha x + t and a square scaling mu.  Per anchor: one octic substitution
// (~81 mults), the translation pinned by killing the subleading coefficient, then an
// O(p) scan of (alpha, mu) tracking (a) the lex-min image (early-exit byte compares;
// the reachable leading byte is 1 or nu by square-class, subleading always 0) and
// (b) exact self-maps (target leading = f8) for the stabilizer count.  Validated
// against the g3_iso_class BFS closure (a Magma reference) and by byte-identical streamed
// builds (G3_TRANSPORTER=0 selects the BFS).
// tabs: inv[v] (mod-p inverses), qr[v] (1 iff nonzero square), pw[i*p+a] = a^i mod p.
static void transporter_orbit (const char *f16, uint32_t p, uint64_t pinv, uint32_t nu,
                               const uint8_t *inv, const uint8_t *qr, const uint8_t *pw,
                               char keyout[16], long *sizeout)
{
    uint32_t f[9];
    for ( int i = 0 ; i < 9 ; i++ ) f[i] = (uint8_t)f16[i];
    uint8_t best[9]; int have = 0;
    long stab = 0;
    for ( int rr = -1 ; rr < (int)p ; rr++ ) {          // rr = -1: the identity coset
        uint32_t h[9];
        if ( rr < 0 ) memcpy (h, f, sizeof(h));
        else {
            // h(x) = x^8 f(r + 1/x) = sum_i f_i (r x + 1)^i x^(8-i)
            uint32_t r = (uint32_t)rr, b[9];
            memset (h, 0, sizeof(h));
            memset (b, 0, sizeof(b)); b[0] = 1;
            for ( int i = 0 ; i <= 8 ; i++ ) {
                if ( f[i] ) for ( int j = 0 ; j <= i ; j++ ) h[j+8-i] = b32_red (h[j+8-i] + f[i]*b[j], p, pinv);
                if ( i < 8 ) for ( int j = i+1 ; j >= 1 ; j-- ) b[j] = b32_red (b[j-1]*r + b[j], p, pinv);   // b *= (r x + 1), for the next i
            }
        }
        if ( h[8] ) {
            uint32_t t = b32_mul (p - h[7], inv[b32_red (8*h[8], p, pinv)], p, pinv);
            uint32_t g[9]; memcpy (g, h, sizeof(g));
            if ( t ) for ( int i = 0 ; i < 8 ; i++ ) for ( int j = 7 ; j >= i ; j-- ) g[j] = b32_red (g[j] + t*g[j+1], p, pinv);
            uint32_t m8 = qr[g[8]] ? 1 : nu;
            int try_min = !have || m8 < best[8] || (m8 == best[8]);
            if ( have && m8 > best[8] ) try_min = 0;
            uint32_t ig8 = inv[g[8]];
            for ( uint32_t a = 1 ; a < p ; a++ ) {
                uint32_t d = inv[b32_mul (pw[8*p+a], g[8], p, pinv)];
                if ( try_min ) {
                    uint32_t mu = b32_mul (m8, d, p, pinv);
                    if ( qr[mu] ) {
                        // candidate v: v8 = m8, v7 = 0, vi = mu a^i g_i; early-exit lex compare
                        if ( !have || m8 < best[8] ) {
                            have = 1; best[8] = (uint8_t)m8; best[7] = 0;
                            for ( int i = 6 ; i >= 0 ; i-- ) best[i] = (uint8_t)b32_mul (b32_mul (mu, pw[i*p+a], p, pinv), g[i], p, pinv);
                        } else {
                            uint8_t v[9]; int cmp = 0;   // -1 smaller, 1 larger
                            for ( int i = 6 ; i >= 0 ; i-- ) {
                                v[i] = (uint8_t)b32_mul (b32_mul (mu, pw[i*p+a], p, pinv), g[i], p, pinv);
                                if ( v[i] != best[i] ) { cmp = v[i] < best[i] ? -1 : 1; break; }
                            }
                            if ( cmp < 0 ) {
                                best[8] = (uint8_t)m8; best[7] = 0;
                                for ( int i = 6 ; i >= 0 ; i-- ) v[i] = (uint8_t)b32_mul (b32_mul (mu, pw[i*p+a], p, pinv), g[i], p, pinv);
                                memcpy (best, v, 7);
                            }
                        }
                    }
                }
                {   // self-maps: target leading f[8] (f7 = 0 matches g7 = 0 automatically)
                    uint32_t mu = b32_mul (f[8], d, p, pinv);
                    if ( qr[mu] ) {
                        int ok = 1;
                        for ( int i = 6 ; ok && i >= 0 ; i-- )
                            if ( b32_mul (b32_mul (mu, pw[i*p+a], p, pinv), g[i], p, pinv) != f[i] ) ok = 0;
                        if ( ok ) stab++;
                    }
                }
            }
            (void)ig8;
        } else {
            // deg-7 image (anchor at a rational root); h7 != 0 by squarefreeness.
            uint32_t t = b32_mul (p - h[6], inv[b32_red (7*h[7], p, pinv)], p, pinv);
            uint32_t g[9]; memcpy (g, h, sizeof(g));
            if ( t ) for ( int i = 0 ; i < 7 ; i++ ) for ( int j = 6 ; j >= i ; j-- ) g[j] = b32_red (g[j] + t*g[j+1], p, pinv);
            // leading -> 1 (v8 = 0 beats every deg-8 candidate; v7 = 1, v6 = 0)
            if ( have && best[8] == 0 ) ;                    // compare below
            for ( uint32_t a = 1 ; a < p ; a++ ) {
                uint32_t mu = inv[b32_mul (pw[7*p+a], g[7], p, pinv)];
                if ( ! qr[mu] ) continue;
                if ( !have || best[8] > 0 ) {
                    have = 1; best[8] = 0; best[7] = 1; best[6] = 0;
                    for ( int i = 5 ; i >= 0 ; i-- ) best[i] = (uint8_t)b32_mul (b32_mul (mu, pw[i*p+a], p, pinv), g[i], p, pinv);
                } else {
                    uint8_t v[9]; int cmp = 0;
                    for ( int i = 5 ; i >= 0 ; i-- ) {
                        v[i] = (uint8_t)b32_mul (b32_mul (mu, pw[i*p+a], p, pinv), g[i], p, pinv);
                        if ( v[i] != best[i] ) { cmp = v[i] < best[i] ? -1 : 1; break; }
                    }
                    if ( cmp < 0 )
                        for ( int i = 5 ; i >= 0 ; i-- ) best[i] = (uint8_t)b32_mul (b32_mul (mu, pw[i*p+a], p, pinv), g[i], p, pinv);
                }
                // no self-maps: a deg-7 image cannot equal the deg-8 f
            }
        }
    }
    long G = ((long)p*p*p - p) * (long)(p-1) / 2;
    if ( ! have || stab <= 0 || G % stab ) { *sizeout = -1; return; }   // caller falls back to BFS
    memset (keyout, 0, 16);
    for ( int i = 0 ; i < 9 ; i++ ) keyout[i] = (char)best[i];
    *sizeout = G / stab;
}

// --twist: the admissible set at each prime is the union of the a1 and -a1 families.
static int g_twist = 0;

// --E a1,a2,a3,a4,a6: fixed elliptic base.  The isogeny
// class of E is pinned, so at every constraint prime the elliptic factor's trace is
// a_p(E) and the admissible set collapses from the ~4 sqrt(p) b1-window to the single
// b1 = -a_p(E) per family; under --twist the -a1 family uses b1 = +a_p(E) (a global
// quadratic twist of X flips a1 and b1 JOINTLY).  Primes where E is singular are
// auto-skipped (every realizing cover is bad there -- the forced-AGR logic); pass an
// integral model MINIMAL at the target primes (e.g. the LMFDB minimal model; a
// non-minimal model only costs unnecessary skips, never misses).
static int g_fixE = 0;
static ellmodel_t gE;                   // the fixed base model (include/ellap.h)
#define B1FREE ELL_B1FREE               // sentinel: no fixed b1 (the free window)

// admissible-set membership of a file line's counts triple: N1 determines b1 (the arrays are
// indexed by b1+Bwin), then N2/N3 must match. a1/Bwin/adm_* describe the target's admissible set.
// Under --twist also test the -a1 family stored at [nadm + b1+Bwin] (nadm = 2*Bwin+1).
static inline int adm_match (int N1, int N2, int N3, int p, int a1, int Bwin,
                             const int *adm_N2, const int *adm_N3, int b1f)
{
    int idx = N1 - (p+1) - a1 + Bwin;     // = b1 + Bwin (a1 family)
    if ( idx >= 0 && idx <= 2*Bwin && ( b1f == B1FREE || idx == b1f + Bwin )
         && adm_N2[idx] == N2 && adm_N3[idx] == N3 ) return idx;
    if ( g_twist ) {
        int nadm = 2*Bwin + 1, idm = N1 - (p+1) + a1 + Bwin;   // -a1 family (--E: b1 = -b1f there)
        if ( idm >= 0 && idm <= 2*Bwin && ( b1f == B1FREE || idm == -b1f + Bwin )
             && adm_N2[nadm+idm] == N2 && adm_N3[nadm+idm] == N3 ) return nadm + idm;
    }
    return -1;
}

// ---------------- point counting over F_p, F_p^2, F_p^3 (deg <= 8) ----------------

uint32_t *compute_pows (uint32_t p, uint64_t pinv)   // pows[16*x+i] = x^i mod p, i in [0,8]
{
    uint32_t *pows = calloc (16*p,sizeof(*pows));
    for ( int x = 0 ; x < p ; x++ ) {
        pows[16*x] = 1;
        for ( int i = 1, y = 1 ; i < 9 ; i++ ) pows[16*x+i] = y = b32_red (y*x, p, pinv);
    }
    return pows;
}

char *compute_ys (uint32_t p, uint64_t pinv)         // ys[n] = 1+kron(n,p) for 0 <= n < 9*p*p
{
    char *ys = calloc (9*p*p,1);
    for ( uint32_t x = 0 ; x < p ; x ++ ) ys[b32_red(x*x,p,pinv)]++;
    for ( int i = 1 ; i < 9*p ; i++ ) memcpy (ys+i*p,ys,p);
    return ys;
}

// #X(F_p) of y^2 = f (deg <= 8, coefficients reduced in [0,p)). Infinity: f8 != 0 -> 1+kron(f8)
// (two points or none), deg 7 -> 1; deg < 7 mod p treated as 1 (rare false survivors die at the
// next test or in verification).
static inline int fastcount (uint32_t f[16], uint32_t p, uint32_t *pows, char *ys)
{
    int n = f[8] ? ys[f[8]] : 1;
    for ( int i = 0 ; i < p ; i++ )
        n += ys[pows[16*i]*f[0]+pows[16*i+1]*f[1]+pows[16*i+2]*f[2]+pows[16*i+3]*f[3]+pows[16*i+4]*f[4]
               +pows[16*i+5]*f[5]+pows[16*i+6]*f[6]+pows[16*i+7]*f[7]+pows[16*i+8]*f[8]];
    return n;
}

char *compute_ys2 (uint32_t p, uint64_t pinv)        // ys2[a*p+b] = 1+chi(a*z+b) over F_p^2 = F_p[z]/(z^2-s)
{
    char *ys = calloc(p*p,1);
    uint32_t s = primitive_roots[p];
    for ( uint32_t x1 = 0 ; x1 < p ; x1++ ) for ( uint32_t x0 = 0 ; x0 < p ; x0++ ) ys[b32_red(x0*x1+x1*x0,p,pinv)*p + b32_red(x0*x0+s*x1*x1,p,pinv)]++;
    return ys;
}

// #X(F_p^2) of y^2 = f (deg <= 8). Infinity: deg 8 -> 2 (every nonzero F_p element is a square
// in F_p^2), deg <= 7 -> 1 (a deg-7 model has one point at infinity; deg < 7 treated the same).
static inline int fastcount_d2 (uint32_t f[16], uint32_t p, uint64_t pinv, char *ys)
{
    uint32_t s = primitive_roots[p];
    int n = f[8] ? 2 : 1;

    for ( uint32_t x1 = 0 ; x1 < p ; x1++ ) {
        for ( uint32_t x0 = 0 ; x0 < p ; x0++ ) {
            // f(x1*z+x0), z = sqrt(s), F_p^2 = F_p[z]/(z^2-s); Horner from f[8]
            uint32_t y1 = 0, y0 = f[8];
            for ( int j = 7 ; j >= 0 ; j-- ) {
                uint32_t t0 = b32_red(x0*y0+s*x1*y1+f[j],p,pinv), t1 = b32_red(x0*y1+x1*y0,p,pinv);
                y0 = t0;  y1 = t1;
            }
            n += ys[p*y1+y0];
        }
    }
    return n;
}

// F_p^3 = F_p[z]/(z^3 - u3 z - v3): find a monic irreducible cubic x^3 + a x + b by testing
// rootlessness (a cubic with no F_p-root is irreducible); store u3 = -a, v3 = -b mod p.
static void find_irred_cubic (uint32_t p, uint32_t *u3, uint32_t *v3)
{
    for ( uint32_t a = 0 ; a < p ; a++ ) for ( uint32_t b = 1 ; b < p ; b++ ) {
        int has_root = 0;
        for ( uint32_t x = 0 ; x < p && !has_root ; x++ )
            if ( (((uint64_t)x*x % p)*x + (uint64_t)a*x + b) % p == 0 ) has_root = 1;
        if ( ! has_root ) { *u3 = (p - a) % p; *v3 = p - b; return; }
    }
    fprintf (stderr, "Error: no irreducible cubic over F_%u (impossible)\n", p); exit(1);
}

// squares histogram over F_p^3: ys3[(w2*p+w1)*p+w0] = 1+chi(w2 z^2 + w1 z + w0) (the d2 pattern
// lifted to the cubic extension; z^3 = u3 z + v3, z^4 = u3 z^2 + v3 z)
char *compute_ys3 (uint32_t p, uint64_t pinv, uint32_t u3, uint32_t v3)
{
    char *ys = calloc((size_t)p*p*p,1);
    for ( uint32_t w2 = 0 ; w2 < p ; w2++ ) for ( uint32_t w1 = 0 ; w1 < p ; w1++ ) for ( uint32_t w0 = 0 ; w0 < p ; w0++ ) {
        uint64_t t4 = (uint64_t)w2*w2, t3 = 2*(uint64_t)w2*w1, t2 = 2*(uint64_t)w2*w0 + (uint64_t)w1*w1;
        uint64_t t1 = 2*(uint64_t)w1*w0, t0 = (uint64_t)w0*w0;
        uint32_t r2 = b32_red (t2 + u3*t4, p, pinv);
        uint32_t r1 = b32_red (t1 + u3*t3 + v3*t4, p, pinv);
        uint32_t r0 = b32_red (t0 + v3*t3, p, pinv);
        ys[((size_t)r2*p + r1)*p + r0]++;
    }
    return ys;
}

// #X(F_p^3) of y^2 = f (deg <= 8). Infinity: deg 8 -> 1+kron(f8,p) (an F_p element is a square
// in F_p^3 iff it is a square in F_p, since [F_p^3:F_p] is odd), deg <= 7 -> 1. Only runs on
// rare survivors (and in matches' verification), so the p^3 evaluation loop is fine.
static inline int fastcount_d3 (uint32_t f[16], uint32_t p, uint64_t pinv, uint32_t u3, uint32_t v3, char *ys3, char *ys)
{
    int n = f[8] ? ys[f[8]] : 1;
    for ( uint32_t x2 = 0 ; x2 < p ; x2++ ) for ( uint32_t x1 = 0 ; x1 < p ; x1++ ) for ( uint32_t x0 = 0 ; x0 < p ; x0++ ) {
        uint32_t y2 = 0, y1 = 0, y0 = f[8];
        for ( int j = 7 ; j >= 0 ; j-- ) {
            // (y2 z^2 + y1 z + y0)*(x2 z^2 + x1 z + x0) + f[j], reduced via z^3 = u3 z + v3
            uint64_t t4 = (uint64_t)y2*x2;
            uint64_t t3 = (uint64_t)y2*x1 + (uint64_t)y1*x2;
            uint64_t t2 = (uint64_t)y2*x0 + (uint64_t)y1*x1 + (uint64_t)y0*x2;
            uint64_t t1 = (uint64_t)y1*x0 + (uint64_t)y0*x1;
            uint64_t t0 = (uint64_t)y0*x0;
            y2 = b32_red (t2 + u3*t4, p, pinv);
            y1 = b32_red (t1 + u3*t3 + v3*t4, p, pinv);
            y0 = b32_red (t0 + v3*t3 + f[j], p, pinv);
        }
        n += ys3[((size_t)y2*p + y1)*p + y0];
    }
    return n;
}

static int isqrt4p (int p) { int b = 0; while ( (b+1)*(b+1) <= 4*p ) b++; return b; }

// --E support lives in include/ellap.h (ell_disc / ell_ap / ell_parse).

struct prime_context {
    uint32_t p;
    int32_t i4;
    uint64_t pinv;
    int a[2];       // coefficients a1 and a2 of the abelian-surface factor L_A(T) = 1 + a1 T + a2 T^2 + p a1 T^3 + p^2 T^4
    int Bwin;       // isqrt(4p): the elliptic-factor trace window |b1| <= Bwin
    int b1f;        // --E: the fixed b1 = -a_p(E) (B1FREE when no --E); -a1 family uses -b1f
    int nadm;       // 2*Bwin+1 admissible (N1,N2,N3) triples per family, one per b1 (N1 determines b1)
    // indexed by b1+Bwin for the a1 family; under --twist the -a1 family is stored at [nadm + b1+Bwin]
    int adm_pts[2*NADM_MAX], adm_N2[2*NADM_MAX], adm_N3[2*NADM_MAX];
    char *c;        // list of curve equations, 16 bytes each (9 coefficient bytes + 7 padding bytes)
    long n;         // number of curves over Fp whose (N1,N2,N3) lies in the admissible set
    double r;       // n/p^(13/2) (the heuristic density scale: ~p^(9/2) models per counts-triple x ~4 sqrt(p) admissible b1)
    uint64_t *b;    // bitmap representing the subset of curves over Fp in the admissible set
    char *ys;       // ys[n] = 1+kron(n,p) for 0 <= n < 9*p*p
    char *ys2;      // ys2[a*p+b] = 1+chi(a*z+b) over F_p^2
    char *ys3;      // ys3[(a*p+b)*p+c] = 1+chi(a*z^2+b*z+c) over F_p^3
    uint32_t u3, v3;   // F_p^3 = F_p[z]/(z^3 - u3 z - v3)
    uint32_t *pows; // precomputed x^0..x^8 for x in Fp (stride 16)
    uint64_t m;     // product of previous primes
    uint64_t minv;  // 1/m mod p
    uint32_t recip16;   // floor(2^16/p): Barrett constant (32-bit mullo for the CRT setup; 16-bit mulhi for the bitmap sieve)
    int16_t bias16;     // for bitmap primes: p*((2m)/p+1), the bias added before the 16-bit Barrett
    char *cv;       // precomputed (i4 * c) mod p in [0,p) per residue, same 16-byte layout as c[]
    char hh[NMODELS][16]; // -h^2/4 mod p
    char fp[16];    // g = 4f+h^2 of the target curve mod p (if specified)
    long x;         // index of fp in c (if any)
    int a1only;
    int brute;      // S_p built by the brute funnel
    char *bc;       // brute-built model list (16-byte records, ccmp-sorted), or NULL
    int streamed;   // generator built reps-only: members streamed (no cv table); top CRT digit
    char *reps;     // canonical orbit-min reps (16-byte, ccmp-sorted) of a streamed generator
    long nreps;     // number of orbit reps
    long *orbofs;   // orbofs[i] = cumulative member count before orbit i (orbofs[nreps] = n)
    int est;        // auto-optimizer: n is an ESTIMATE (r_bar * p^6.5), not yet built; build if chosen
    struct g3norm *norm;   // non-NULL if this prime is a NORMALIZED-bitmap sieve prime (13<=p<=23)
    uint64_t *normb;       // its normalized bitmap (~3 p^6 bits), built from S_p; tested in scalar_tail_emit
} recs[MAXFACTORS];

int rcmpn (const void *a, const void *b)
    { return ((struct prime_context *)a)->n < ((struct prime_context *)b)->n ? -1 : ( ((struct prime_context *)a)->n  > ((struct prime_context *)b)->n ? 1 : 0 ); }

int rcmpp (const void *a, const void *b)
    { return ((struct prime_context *)a)->p < ((struct prime_context *)b)->p ? -1 : ( ((struct prime_context *)a)->p  > ((struct prime_context *)b)->p ? 1 : 0 ); }

// ---------------- brute-force, target-specific S_p construction (p <= MAXBRUTEP) ----------------
// S_p is built directly: enumerate all p^9 coefficient vectors g = (g0,...,g8) over F_p with deg g in
// {7,8} and keep the squarefree ones whose (N1,N2,N3) lies in the target's admissible set. The
// funnel (selective and cheap stages first):
//   (i)   N1 window: b1 = N1-(p+1)-a1 must satisfy |b1| <= Bwin. N1 is evaluated incrementally:
//         partial-Horner level arrays over x in F_p are maintained down the (g6,...,g1) loop nest,
//         so the innermost g0 sweep costs p ys-table lookups per candidate (ys[v] = 1+kron(v,p)).
//   (ii)  N2 must equal the admissible N2 at that b1. #X(F_p^2) splits as
//             inf2 + sum_{x in F_p} (1 + chi2(g(x))) + 2 * sum_{w in C} (1 + chi2(g(w)))
//         where C holds one representative w = x1 z + x0, x1 in [1,(p-1)/2], per Frobenius-
//         conjugate pair {w, w^p = -x1 z + x0} of F_p^2 \ F_p -- chi2 is constant on conjugates
//         (chi2(u^p) = chi2(u)^p = chi2(u)) -- and chi2(v) = [v != 0] for v in F_p (every nonzero
//         F_p element is a square in F_p^2). g(w) rides the same incremental level arrays over
//         the (p^2-p)/2 representatives, and the g0 shift only moves the F_p-component of the
//         value, so a [0,2p)-extended ys2 row table makes the test a lookup sum.
//   (iii) squarefree: gcd(g, g') constant (scalar Euclid, cheap).
//   (iv)  N3 must equal the admissible N3 at that b1. #X(F_p^3) = N1 + 3 * sum_{w in R} ys3[g(w)]
//         where R holds one representative per size-3 Frobenius orbit of F_p^3 \ F_p: the F_p
//         part of the F_p^3 sum IS N1's affine part (chi3 restricted to F_p is kron(.,p) since
//         [F_p^3:F_p] is odd) and the points at infinity agree (fastcount/fastcount_d3 use the
//         same convention). Evaluated per survivor from a precomputed powers table w^0..w^8
//         (coefficients < p, so the 9-term dot products defer reduction to one b32_red per
//         component).
// The survivors are EXACTLY the orbit expansion of the matching iso-classes (as the former data files):
// the PGL2 x square-scaling closure partitions the squarefree deg-7/8 models (prototype-
// validated), so the ccmp-sorted lists agree byte-for-byte (validated vs the file path at
// p = 11, 13). Parallelized over the (g8,g7,g6) prefix; G3_SP_BUILD_THREADS overrides the scan
// thread count for the build. The build is target-specific (it depends on the admissible set),
// so the disk cache (G3_SP_CACHE=<dir>) stores the sorted list as <dir>/g3s<p>_<key>.bin with
// <key> = FNV-1a hash of (p, a1, Bwin, admissible (N1,N2,N3) list in b1 = sorted-N1 order).

// returns nonzero if the comma-separated prime list in env value s names p ("1" = every prime,
// when one_means_all is set)
static int env_primelist_has (const char *s, uint32_t p, int one_means_all)
{
    if ( ! s ) return 0;
    if ( one_means_all && ! strcmp (s, "1") ) return 1;
    for ( const char *t = s ; *t ; ) {
        if ( atoi(t) == (int)p ) return 1;
        while ( *t && *t != ',' ) t++;
        if ( *t == ',' ) t++;
    }
    return 0;
}

// squarefree test over F_p for deg-7/8 g (coefficients reduced in [0,p)): gcd(g,g') is constant
static int poly_sqfree_modp (const uint32_t g[16], int d, uint32_t p, uint64_t pinv)
{
    uint32_t bufa[16], bufb[16], *A = bufa, *B = bufb;
    int da = d, db;
    for ( int i = 0 ; i <= d ; i++ ) A[i] = g[i];
    for ( int i = 1 ; i <= d ; i++ ) B[i-1] = b32_red ((uint64_t)i*g[i], p, pinv);
    for ( db = d-1 ; db >= 0 && !B[db] ; db-- );
    if ( db < 0 ) return 0;                      // g' = 0: g is a p-th power (p <= 7 only), not squarefree
    while ( 1 ) {
        uint32_t lcinv = b32_exp_ui (B[db], p-2, p, pinv);
        while ( da >= db ) {                     // A <- A mod B
            if ( A[da] ) {
                uint32_t q = b32_mul (A[da], lcinv, p, pinv);
                for ( int i = 0 ; i < db ; i++ ) A[da-db+i] = b32_sub (A[da-db+i], b32_mul (q, B[i], p, pinv), p);
            }
            for ( da-- ; da >= 0 && !A[da] ; da-- );
        }
        if ( da < 0 ) return db == 0;            // B | A: gcd = B
        if ( da == 0 ) return 1;                 // gcd divides a nonzero constant
        { uint32_t *T = A; A = B; B = T; int t = da; da = db; db = t; }
    }
}

// F_p^3 = F_p[z]/(z^3 - u3 z - v3) product (the fastcount_d3 reduction); r may alias a or b
static inline void f3mul (uint32_t r[3], const uint32_t a[3], const uint32_t b[3], uint32_t p, uint64_t pinv, uint32_t u3, uint32_t v3)
{
    uint64_t t4 = (uint64_t)a[2]*b[2];
    uint64_t t3 = (uint64_t)a[2]*b[1] + (uint64_t)a[1]*b[2];
    uint64_t t2 = (uint64_t)a[2]*b[0] + (uint64_t)a[1]*b[1] + (uint64_t)a[0]*b[2];
    uint64_t t1 = (uint64_t)a[1]*b[0] + (uint64_t)a[0]*b[1];
    uint64_t t0 = (uint64_t)a[0]*b[0];
    r[2] = b32_red (t2 + u3*t4, p, pinv);
    r[1] = b32_red (t1 + u3*t3 + v3*t4, p, pinv);
    r[0] = b32_red (t0 + v3*t3, p, pinv);
}

// one incremental Horner step in F_p^2 = F_p[z]/(z^2-s): (r1,r0) = (y1 z + y0)*(x1 z + x0) + gj
static inline void f2step (uint32_t *r1, uint32_t *r0, uint32_t y1, uint32_t y0,
                           uint32_t x1, uint32_t x0, uint32_t s, uint32_t gj, uint32_t p, uint64_t pinv)
{
    uint32_t t1 = b32_red ((uint64_t)y1*x0 + (uint64_t)y0*x1, p, pinv);
    uint32_t t0 = b32_red ((uint64_t)y0*x0 + (uint64_t)s*y1*x1 + gj, p, pinv);
    *r1 = t1; *r0 = t0;
}

// 16-lane 32-bit Barrett reduce: s (each lane < 2^32) mod p, with mu = floor(2^32/p) broadcast.
// q = (s*mu)>>32 underestimates floor(s/p) by at most 1, so s - q*p lands in [0,2p); one
// conditional subtract finishes.  Used by the SIMD F_p^2 idx2 funnel.
static inline __m512i mod_p_epi32 (__m512i s, __m512i mu, __m512i pv)
{
    __m512i qe = _mm512_srli_epi64 (_mm512_mul_epu32 (s, mu), 32);                           // q for even 32-bit lanes
    __m512i qo = _mm512_srli_epi64 (_mm512_mul_epu32 (_mm512_srli_epi64 (s, 32), mu), 32);   // q for odd lanes
    __m512i q  = _mm512_mask_blend_epi32 (0xAAAA, qe, _mm512_slli_epi64 (qo, 32));           // recombine to 16x u32
    __m512i v  = _mm512_sub_epi32 (s, _mm512_mullo_epi32 (q, pv));
    return _mm512_mask_sub_epi32 (v, _mm512_cmpge_epu32_mask (v, pv), v, pv);
}

struct brute_buf { char *c; long n, cap; };

// sort key for streamed-generator orbit reps (16-byte record loaded as uint128, the ccmp order)
struct repkv { uint128_t key; long sz; };
static int repkv_cmp (const void *a, const void *b)
{ uint128_t x = ((const struct repkv *)a)->key, y = ((const struct repkv *)b)->key; return x < y ? -1 : (x > y ? 1 : 0); }

// builds the sorted brute S_p list for ctx's admissible set; returns the count, *out = records.
// slice != 0: sweep only the orbit-rep slice {g8 in {1,nu}, g7=0, g0..g6} (2 p^7 instead of p^9),
//   then BFS-expand (g3_iso_class) the matching orbits + dedup to the full S_p. Every orbit with a
//   deg-8 member (all of them for p >= 11, p+1>8) has a member with leading coeff in its square-class
//   rep {1,nu} (act3) and g7=0 (a translation in PGL2 depresses it), so the slice hits every orbit;
//   the expansion recovers the deg-7 members too. Validated byte-identical to the full sweep (slice=0).
// repsout != NULL (implies slice): REPS-ONLY mode for a streamed generator -- record one canonical
//   orbit-min rep + the orbit size per orbit (sorted ccmp; orbofsout = cumulative member offsets),
//   without materializing the full S_p. Returns n_top (= sum of orbit sizes). *out is set to NULL.
// Process the PASS survivors of a flushed 32-form Hasse-Witt batch (g3hw_simd.h):
// exact standalone N2 (the F_p part was buffered at add time), admissible-triple
// match, exact N3, and member record.  Deliberately context-free w.r.t. the sweep
// loop nest -- everything needed is in the batch buffers or build-wide state -- so
// the batch may span g0..g4 iterations and drain once per parallel iteration.
static void g3hw_flush_verify (g3hw_batch *hb, uint32_t mask, struct prime_context *ctx,
        struct brute_buf *b, uint16_t *wx1, uint16_t *wx0, uint16_t *pwT, long nr, int nw,
        uint32_t sq, int a1v, int Bwin, int nadm, uint64_t *cjf, uint64_t *cn2, uint64_t *csf, int pure)
{
    uint32_t p = ctx->p; uint64_t pinv = ctx->pinv;
    while ( mask ) {
        int f = __builtin_ctz (mask); mask &= mask - 1;
        (*cjf)++;
        uint32_t gv[16];
        for ( int i = 0 ; i < 9 ; i++ ) gv[i] = hb->g[i][f];
        for ( int i = 9 ; i < 16 ; i++ ) gv[i] = 0;
        int pts, n2fp;
        if ( pure ) {
            // pure mode deferred everything: squarefree gate + exact N1 and the
            // N2 F_p part from scratch (one Horner sweep over F_p)
            int dg = gv[8] ? 8 : 7;
            if ( ! poly_sqfree_modp (gv, dg, p, pinv) ) continue;
            (*csf)++;
            pts = gv[8] ? ctx->ys[gv[8]] : 1; n2fp = 0;
            for ( uint32_t x = 0 ; x < p ; x++ ) {
                uint32_t v = 0;
                for ( int i = 8 ; i >= 0 ; i-- ) v = b32_red ((uint64_t)v*x + gv[i], p, pinv);
                pts += ctx->ys[v];
                n2fp += v ? 2 : 1;
            }
        } else { pts = hb->pts[f]; n2fp = (int)hb->extra[f]; }
        int inf2 = gv[8] ? 2 : 1;
        int b1p = pts - (int)(p+1) - a1v, b1m = pts - (int)(p+1) + a1v;
        int okp = ( ctx->b1f != B1FREE ? b1p == ctx->b1f : (b1p >= -Bwin && b1p <= Bwin) );
        int okm = g_twist && ( ctx->b1f != B1FREE ? b1m == -ctx->b1f : (b1m >= -Bwin && b1m <= Bwin) );
        long n2f2 = 0;
        for ( int w = 0 ; w < nw ; w++ ) {
            uint32_t y1 = 0, y0 = 0;
            for ( int i = 8 ; i >= 0 ; i-- ) f2step (&y1, &y0, y1, y0, wx1[w], wx0[w], sq, gv[i], p, pinv);
            n2f2 += ctx->ys2[(size_t)y1*p + y0];
        }
        int N2 = inf2 + n2fp + 2*(int)n2f2;
        int idxp = ( okp && N2 == ctx->adm_N2[b1p+Bwin] ) ? b1p+Bwin : -1;
        int idxm = ( okm && N2 == ctx->adm_N2[nadm + b1m+Bwin] ) ? nadm + b1m+Bwin : -1;
        if ( idxp < 0 && idxm < 0 ) continue;
        (*cn2)++;
        { long n3 = 0;
          __m512i gvv[9];
          for ( int i = 0 ; i < 9 ; i++ ) gvv[i] = _mm512_set1_epi32 ((int)gv[i]);
          uint32_t s0a[16], s1a[16], s2a[16];
          for ( long r0 = 0 ; r0 < nr ; r0 += 16 ) {
              __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512(), s2 = _mm512_setzero_si512();
              for ( int i = 0 ; i < 9 ; i++ ) {
                  s0 = _mm512_add_epi32 (s0, _mm512_mullo_epi32 (gvv[i], _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(pwT + (3*i+0)*nr + r0)))));
                  s1 = _mm512_add_epi32 (s1, _mm512_mullo_epi32 (gvv[i], _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(pwT + (3*i+1)*nr + r0)))));
                  s2 = _mm512_add_epi32 (s2, _mm512_mullo_epi32 (gvv[i], _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(pwT + (3*i+2)*nr + r0)))));
              }
              _mm512_storeu_si512 ((void*)s0a, s0); _mm512_storeu_si512 ((void*)s1a, s1); _mm512_storeu_si512 ((void*)s2a, s2);
              int cnt = (nr - r0 >= 16) ? 16 : (int)(nr - r0);
              for ( int j = 0 ; j < cnt ; j++ ) {
                  uint32_t v0 = b32_red (s0a[j], p, pinv), v1 = b32_red (s1a[j], p, pinv), v2 = b32_red (s2a[j], p, pinv);
                  n3 += ctx->ys3[((size_t)v2*p + v1)*p + v0];
              }
          }
          long N3v = pts + 3*n3;
          if ( ! ( ( idxp >= 0 && N3v == (long)ctx->adm_N3[idxp] ) || ( idxm >= 0 && N3v == (long)ctx->adm_N3[idxm] ) ) ) continue; }
        if ( b->n == b->cap ) { b->cap *= 2; b->c = realloc (b->c, 16L*b->cap); }
        { char *rc = b->c + 16*b->n;
          for ( int i = 0 ; i < 9 ; i++ ) rc[i] = (char)gv[i];
          for ( int i = 9 ; i < 16 ; i++ ) rc[i] = 0;
          b->n++; }
    }
}

static long brute_build_sp (char **out, struct prime_context *ctx, int nthreads, int slice,
                            char **repsout, long **orbofsout, long *nrepsout)
{
    uint32_t p = ctx->p;
    uint64_t pinv = ctx->pinv;
    uint32_t sq = primitive_roots[p];            // F_p^2 = F_p[z]/(z^2 - sq), the compute_ys2 convention
    int a1 = ctx->a[0], Bwin = ctx->Bwin, nadm = ctx->nadm;   // nadm = 2*Bwin+1; -a1 family at [nadm + .]
    long P3 = (long)p*p*p;
    uint32_t nu = 0;                             // a fixed non-square mod p (slice leading-coeff rep)
    if ( slice ) { for ( uint32_t v = 2 ; v < p ; v++ ) if ( ! ctx->ys[v] ) { nu = v; break; } }
    // slice==1: dim-6 covering family {g8 in {1,nu}, g7=0, g6 in {0,1,nu}} x g5..g0 (6 p^6) -- the
    //   residual scaling x->a*x sends g_i -> a^(i-8) g_i, fixing g8/g7 and taking g6 -> a^-2 g6, so
    //   g6 normalizes to its square-class rep {1,nu} (or stays 0); every orbit with a deg-8 member
    //   (always, for p>=11) has such a representative.  slice==2: the older dim-7 family (g6 free,
    //   2 p^7), kept for the byte-identical validation A/B.  Both are deg-8 only (p>=11: deg-7 is
    //   redundant -- p+1>8 forces a rational non-root), so slice mode is valid only for p>=11.
    uint32_t g6tab[3] = { 0, 1, nu };
    int dim7 = (slice == 2);
    long npre = ! slice ? P3 : ( dim7 ? 2L*p : 6L );   // prefix range: dim6 {g8,g6} | dim7 {g8,g6 free} | full {g8,g7,g6}
    // Parallel granularity: the dim-6 prefix is only 6 values, far fewer than the thread count, so
    // for slice mode the parallel loop runs over (prefix, g5) = npre*p iterations (>= p*6 = plenty);
    // the per-prefix tables A6/V1c[6] are recomputed per g5 (a few p^2 ops -- negligible vs the sweep).
    long npar = slice ? npre * (long)p : npre;

    assert ( p <= MAXBRUTEP && ! ctx->a1only );
    // ys2w[a*2p + b] = 1 + chi2(a z + (b mod p)) for b in [0,2p) (g0-shift-friendly ys2 rows);
    // z2[b] = the a = 0 row (the F_p part): 1 + chi2(b) = 2 unless b = 0 mod p
    // +64 trailing pad on ys2w/z2: the SIMD N1/N2 funnel below reads 32-wide blocks ys2w[idx2[w]+g0]
    // and z2[B[x]+g0] for g0 in a 32-block, so it can over-read up to 63 bytes past the live range;
    // the over-read lanes (g0 >= p) are discarded.  Pad zeroed so the read is defined.
    char *ys2w = malloc ((size_t)2*p*p + 64);
    for ( uint32_t a = 0 ; a < p ; a++ ) for ( uint32_t b = 0 ; b < 2*p ; b++ ) ys2w[a*2*p + b] = ctx->ys2[a*p + (b < p ? b : b - p)];
    memset (ys2w + (size_t)2*p*p, 0, 64);
    char z2[2*MAXBRUTEP+64];
    for ( uint32_t b = 0 ; b < 2*p ; b++ ) z2[b] = ( b == 0 || b == p ) ? 1 : 2;
    memset (z2 + 2*p, 0, 2*MAXBRUTEP+64 - 2*p);

    // Frobenius-conjugate-pair representatives of F_p^2 \ F_p: w = x1 z + x0, x1 in [1,(p-1)/2]
    int nw = (int)((p-1)/2*p);
    uint16_t *wx1 = malloc (2L*nw*sizeof(uint16_t)), *wx0 = wx1 + nw;
    { int k = 0;
      for ( uint32_t x1 = 1 ; x1 <= (p-1)/2 ; x1++ ) for ( uint32_t x0 = 0 ; x0 < p ; x0++ ) { wx1[k] = x1; wx0[k] = x0; k++; }
      assert ( k == nw ); }

    // size-3 Frobenius-orbit representatives of F_p^3 \ F_p with powers w^0..w^8.
    // Component-major (transposed) layout pwT[(3*i+c)*nr + r] so the N3 dot vectorizes across
    // reps r (16 consecutive reps of one (power i, component c) are contiguous); +16 pad for the
    // 16-wide over-read on the last row's tail.
    long nr = (P3 - p)/3;
    uint16_t *pwT = malloc ((27L*nr + 16)*sizeof(uint16_t));
    {
        uint32_t zp[3] = {0,1,0}, zp2[3], zz[3] = {0,1,0};
        for ( uint32_t i = 1 ; i < p ; i++ ) f3mul (zp, zp, zz, p, pinv, ctx->u3, ctx->v3);   // z^p
        f3mul (zp2, zp, zp, p, pinv, ctx->u3, ctx->v3);                                       // z^2p
        char *vis = calloc (P3, 1);
        long k = 0;
        for ( long t = 0 ; t < P3 ; t++ ) {
            uint32_t w2 = t/(p*p), w1 = (t/p)%p, w0 = t%p;
            if ( !w2 && !w1 ) continue;          // F_p element (orbit size 1)
            if ( vis[t] ) continue;
            uint32_t w[3] = {w0,w1,w2}, u[3] = {w0,w1,w2};
            for ( int it = 0 ; it < 3 ; it++ ) { // mark the orbit {w, w^p, w^(p^2)}
                vis[((size_t)u[2]*p + u[1])*p + u[0]] = 1;
                uint32_t f0 = b32_red ((uint64_t)u[2]*zp2[0] + (uint64_t)u[1]*zp[0] + u[0], p, pinv);
                uint32_t f1 = b32_red ((uint64_t)u[2]*zp2[1] + (uint64_t)u[1]*zp[1], p, pinv);
                uint32_t f2 = b32_red ((uint64_t)u[2]*zp2[2] + (uint64_t)u[1]*zp[2], p, pinv);
                u[0] = f0; u[1] = f1; u[2] = f2;
            }
            uint32_t a[3] = {1,0,0};
            for ( int i = 0 ; i < 9 ; i++ ) {
                pwT[(3*i+0)*nr + k] = a[0]; pwT[(3*i+1)*nr + k] = a[1]; pwT[(3*i+2)*nr + k] = a[2];
                f3mul (a, a, w, p, pinv, ctx->u3, ctx->v3);
            }
            k++;
        }
        assert ( k == nr );
        free (vis);
        memset (pwT + 27L*nr, 0, 16*sizeof(uint16_t));   // pad for the SIMD over-read (discarded lanes)
    }

    // Jacobian-order filter (include/g3jac.h, arXiv:1607.08602 balanced-divisor
    // arithmetic): replaces the O(p^2)-per-form F_p^2 N2 machinery -- the p^8 term
    // that makes the slice build scale as ~p^8.5 -- with a ~O(sqrt p)-group-op order
    // test on N1-window survivors ([L_A(1)]D killed by some k <= p+1+floor(2 sqrt p);
    // measured FP ~4.5/p^1.5).  Survivors still get EXACT standalone N2 and the N3
    // stage, so S_p is BYTE-IDENTICAL: the (N1,N2,N3) triple determines the full
    // L-polynomial (genus-3 functional equation), and for a member ord([L_A(1)]D)
    // divides N_E <= W for EVERY D -- the filter never rejects a member.
    // STATUS (2026-07-03): correctness landed and validated BYTE-IDENTICAL at p=23
    // (4900 reps, n_23 = 637462848, rep-cache files bit-equal; measured filter pass
    // 4.11% = the prototype's 4.15%), but this v1 SCALAR chain loses on wall clock
    // (3296s vs 73s sweep at p=23, 24t): the linear window sweep is O(p) group ops
    // per form and the atypical general-path fallback fires every ~p/3 ops at small
    // p.  The win needs the 16-lane SIMD batch (the NAF chains are form-independent
    // -> uniform lane control flow) + a BSGS window (~2 sqrt(W) ops); until that
    // lands the filter is OPT-IN: G3_JACFILTER=1 enables (p <= 61), default off.
    int use_jf; { char *e = getenv ("G3_JACFILTER"); use_jf = e ? atoi (e) != 0 : 0; if ( p > G3JAC_MAXP ) use_jf = 0; }
    if ( g_fixE ) use_jf = 0;   // --E: the jacfilter's L_A(1)*[p+1-Bwin, p+1+Bwin] window assumes the free b1 union
    // HASSE-WITT mod-p filter (include/g3hw.h, arXiv:1410.5222): deterministic,
    // division- and branch-free (c1,c2,c3) mod p in 3(p-1) sparse vector steps;
    // with exact N1 pinning b1 the (c2,c3) test has FP ~2/p^2 (measured at the
    // prediction).  Survivors keep exact standalone N2 + N3: S_p byte-identical
    // (validated at p=23 AND p=31: bit-equal rep caches).  HONEST BENCH (idle box,
    // 30t): the dense machinery's per-form cost is ~2.6k cyc and nearly FLAT in our
    // p-range (its p^2 terms carry 1/32-SIMD constants that bite only at p ~ 150),
    // and the N1 window under --twist passes 90-100% at small p (window/std is
    // Theta(1) in p), so the scalar 9-19k cyc/form filter LOSES in-range (p=23:
    // 103s vs 18s sweep; p=31: 832s vs 109s).  The 16-lane SIMD batch across forms
    // (branch-free chains, ~700-1000 cyc/form projected) is a ~2.5-3.5x in-range
    // sweep win and the asymptotic winner; until it lands the filter is OPT-IN:
    // G3_HWFILTER=1 enables (p <= 61), default off.  Takes precedence over the
    // (also opt-in, slower) G3_JACFILTER.  The filter's stronger in-range venue is
    // the scan TAIL (vs per-candidate p^2/p^3 point counts), not the sweep.
    // G3_HWFILTER: 0 = off, 1 = the 32-form SIMD batch (DEFAULT for 23 <= p <= 61:
    // ~0.7-1.2k cyc/form, a 2-4x sweep win over the dense machinery in-range),
    // 2 = the scalar chains (validation reference).
    // G3_HWFILTER: 0 off, 1 = batched with the N1-window gate (exact-N1 b1 pinning),
    // 2 = scalar chains (reference), 3 = PURE batched -- no point counting in the
    // sweep at all: no A-chain g-evaluations, no N1/N2-F_p sums, no squarefree
    // pre-check; every form enters the tailmode batch (b1 from the c1 residue) and
    // survivors get sqfree + exact N1/N2/N3 from scratch (~2/p^2 of the stream).
    // Default: PURE mode for 23 <= p <= 61 (byte-identical; measured 13.5s vs 18.2s
    // (gated batch) vs 20.8s (dense machinery) at p=23, 84s vs 114s vs 124.5s at
    // p=31, idle box, 30t).
    int use_hw; { char *e = getenv ("G3_HWFILTER"); use_hw = e ? atoi (e) : ( p >= 23 ? 3 : 0 ); if ( p > G3JAC_MAXP ) use_hw = 0; }
    int hw_pure = use_hw == 3;
    if ( use_hw ) use_jf = 0;
    int use_filter = use_hw || use_jf;
    g3jac_fp jfF;
    uint64_t jfm[2]; int jfnm = 0; uint32_t jfW = p + 1 + (uint32_t)Bwin;
    if ( use_hw ) g3jac_fp_init (&jfF, p);
    if ( use_jf ) {
        g3jac_fp_init (&jfF, p);
        jfm[jfnm++] = (uint64_t)((int64_t)p*p + (int64_t)a1*(p+1) + ctx->a[1] + 1);          // L_A(1)
        if ( g_twist ) jfm[jfnm++] = (uint64_t)((int64_t)p*p - (int64_t)a1*(p+1) + ctx->a[1] + 1);
    }
    struct brute_buf *tb = calloc (nthreads, sizeof(*tb));
    uint64_t cn1 = 0, cn2 = 0, csf = 0, cjf = 0;  // funnel counters: N1-window, +N2, +squarefree, +jacfilter
    int tprof = getenv("G3_BUILD_PROFILE") != 0; double tsweep0 = get_time();   // stage timing (G3_BUILD_PROFILE)
    #pragma omp parallel num_threads(nthreads) reduction(+:cn1,cn2,csf,cjf)
    {
        struct brute_buf *b = tb + omp_get_thread_num();
        g3hw_batch hb;
        if ( use_hw == 1 || hw_pure ) { g3hw_batch_init (&hb, &jfF, a1, ctx->a[1], g_twist, Bwin, ctx->b1f == B1FREE ? G3HW_B1FREE : ctx->b1f); hb.tailmode = hw_pure; }
        b->cap = 1L<<15; b->n = 0; b->c = malloc (16L*b->cap);
        uint32_t A6[MAXBRUTEP+1], A5[MAXBRUTEP+1], A4[MAXBRUTEP+1], A3[MAXBRUTEP+1], A2[MAXBRUTEP+1], B[MAXBRUTEP+1];
        uint32_t V1c[7][MAXBRUTEP*(MAXBRUTEP-1)/2], V0c[7][MAXBRUTEP*(MAXBRUTEP-1)/2];   // F_p^2 levels 6..2
        uint32_t idx2[MAXBRUTEP*(MAXBRUTEP-1)/2], gv[16];
        uint16_t ptsv[(MAXBRUTEP+31)/32*32], n2fpv[(MAXBRUTEP+31)/32*32], n2f2v[(MAXBRUTEP+31)/32*32] __attribute__((aligned(64)));   // per-g0 N1/N2 sums (SIMD funnel, 32-lane blocks)
        memset (gv, 0, sizeof(gv));
        #pragma omp for schedule(dynamic)
        for ( long par = 0 ; par < npar ; par++ ) {
            long pre; uint32_t g5lo, g5hi;
            if ( slice ) { pre = par / p; g5lo = (uint32_t)(par % p); g5hi = g5lo + 1; }   // one g5 per parallel iter
            else         { pre = par;     g5lo = 0;                   g5hi = p;          }   // funnel: full g5 sweep
            uint32_t g8, g7, g6;
            if ( slice ) {
                if ( dim7 ) { g8 = (pre < (long)p) ? 1 : nu; g7 = 0; g6 = pre % p; }       // dim-7 slice
                else        { g8 = (pre < 3) ? 1 : nu;       g7 = 0; g6 = g6tab[pre % 3]; } // dim-6 slice
            }
            else { g8 = pre/(p*p); g7 = (pre/p)%p; g6 = pre%p; if ( !g8 && !g7 ) continue; }   // deg < 7
            int inf1 = g8 ? ctx->ys[g8] : 1, inf2 = g8 ? 2 : 1;
            if ( ! hw_pure ) for ( uint32_t x = 0 ; x < p ; x++ ) A6[x] = b32_red ((uint64_t)b32_red((uint64_t)g8*x + g7, p, pinv)*x + g6, p, pinv);
            if ( ! use_filter ) for ( int w = 0 ; w < nw ; w++ ) {   // V6 = (g8 w + g7) w + g6 over the F_p^2 reps
                uint32_t y1, y0;
                f2step (&y1, &y0, 0, g8, wx1[w], wx0[w], sq, g7, p, pinv);
                f2step (&V1c[6][w], &V0c[6][w], y1, y0, wx1[w], wx0[w], sq, g6, p, pinv);
            }
            for ( uint32_t g5 = g5lo ; g5 < g5hi ; g5++ ) {
              if ( ! hw_pure ) for ( uint32_t x = 0 ; x < p ; x++ ) A5[x] = b32_red ((uint64_t)A6[x]*x + g5, p, pinv);
              if ( ! use_filter ) for ( int w = 0 ; w < nw ; w++ ) f2step (&V1c[5][w], &V0c[5][w], V1c[6][w], V0c[6][w], wx1[w], wx0[w], sq, g5, p, pinv);
              for ( uint32_t g4 = 0 ; g4 < p ; g4++ ) {
                if ( ! hw_pure ) for ( uint32_t x = 0 ; x < p ; x++ ) A4[x] = b32_red ((uint64_t)A5[x]*x + g4, p, pinv);
                if ( ! use_filter ) for ( int w = 0 ; w < nw ; w++ ) f2step (&V1c[4][w], &V0c[4][w], V1c[5][w], V0c[5][w], wx1[w], wx0[w], sq, g4, p, pinv);
                for ( uint32_t g3 = 0 ; g3 < p ; g3++ ) {
                  if ( ! hw_pure ) for ( uint32_t x = 0 ; x < p ; x++ ) A3[x] = b32_red ((uint64_t)A4[x]*x + g3, p, pinv);
                  if ( ! use_filter ) for ( int w = 0 ; w < nw ; w++ ) f2step (&V1c[3][w], &V0c[3][w], V1c[4][w], V0c[4][w], wx1[w], wx0[w], sq, g3, p, pinv);
                  for ( uint32_t g2 = 0 ; g2 < p ; g2++ ) {
                    if ( ! hw_pure ) for ( uint32_t x = 0 ; x < p ; x++ ) A2[x] = b32_red ((uint64_t)A3[x]*x + g2, p, pinv);
                    if ( ! use_filter ) for ( int w = 0 ; w < nw ; w++ ) f2step (&V1c[2][w], &V0c[2][w], V1c[3][w], V0c[3][w], wx1[w], wx0[w], sq, g2, p, pinv);
                    for ( uint32_t g1 = 0 ; g1 < p ; g1++ ) {
                      // B[x] = (A2[x] x + g1) x = g(x) - g0; idx2[w] = the F_p^2 analogue, packed v1*2p + v0
                      if ( ! hw_pure ) for ( uint32_t x = 0 ; x < p ; x++ ) B[x] = b32_mul (b32_red ((uint64_t)A2[x]*x + g1, p, pinv), x, p, pinv);
                      // idx2[w] = (g(w)-g0 evaluated in F_p^2), packed n1*2p + n0, for the nw Frobenius
                      // reps -- two F_p^2 Horner steps.  SIMD across 16 reps (32-bit lanes; products
                      // <= (p-1)^3 < 2^32) with the 16-lane Barrett; scalar tail for the < 16 remainder.
                      // Byte-identical to the two f2step()s.
                      if ( ! use_filter )
                      { __m512i muv = _mm512_set1_epi32 ((int)(0x100000000ULL / p)), pv = _mm512_set1_epi32 ((int)p);
                        __m512i sqv = _mm512_set1_epi32 ((int)sq), g1v = _mm512_set1_epi32 ((int)g1), p2v = _mm512_set1_epi32 ((int)(2*p));
                        int wfull = (nw/16)*16, w;
                        for ( w = 0 ; w < wfull ; w += 16 ) {
                            __m512i x1 = _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(wx1+w)));
                            __m512i x0 = _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(wx0+w)));
                            __m512i V1 = _mm512_loadu_si512 ((const void*)(V1c[2]+w)), V0 = _mm512_loadu_si512 ((const void*)(V0c[2]+w));
                            __m512i y1 = mod_p_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32(V1,x0), _mm512_mullo_epi32(V0,x1)), muv, pv);
                            __m512i y0 = mod_p_epi32 (_mm512_add_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32(V0,x0), _mm512_mullo_epi32(_mm512_mullo_epi32(sqv,V1),x1)), g1v), muv, pv);
                            __m512i n1 = mod_p_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32(y1,x0), _mm512_mullo_epi32(y0,x1)), muv, pv);
                            __m512i n0 = mod_p_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32(y0,x0), _mm512_mullo_epi32(_mm512_mullo_epi32(sqv,y1),x1)), muv, pv);
                            _mm512_storeu_si512 ((void*)(idx2+w), _mm512_add_epi32 (_mm512_mullo_epi32(n1,p2v), n0));
                        }
                        for ( ; w < nw ; w++ ) {
                            uint32_t y1, y0;
                            f2step (&y1, &y0, V1c[2][w], V0c[2][w], wx1[w], wx0[w], sq, g1, p, pinv);
                            f2step (&y1, &y0, y1, y0, wx1[w], wx0[w], sq, 0, p, pinv);
                            idx2[w] = y1*2*p + y0;
                        }
                      }
                      // SIMD across g0 (32 uint16 lanes/block; p<=43 -> <=2 blocks): for ALL g0 at once,
                      //   pts[g0]   = Sum_x ys[B[x]+g0]          (N1; <= 2p <= 86)
                      //   n2fp[g0]  = Sum_x z2[B[x]+g0]          (N2 F_p part; <= 2p)
                      //   n2f2[g0]  = Sum_w ys2w[idx2[w]+g0]     (N2 F_p^2 part; <= 2*nw <= (p-1)p < 2^16)
                      // For a 32-block of consecutive g0 the table slice ys[B[x]+g0..], z2[..], ys2w[..]
                      // is contiguous, so each x/w is one widening load + add.  ~p/2x fewer ops than the
                      // per-g0 scalar sums; byte-identical arithmetic.  The N1 window early-abort moves to
                      // the scalar tail (the N2 sums are cheap to compute for all g0, ~95% pass anyway).
                      if ( ! hw_pure )
                      for ( uint32_t bstart = 0 ; bstart < p ; bstart += 32 ) {
                          __m512i vp = _mm512_setzero_si512(), vf = _mm512_setzero_si512(), v2 = _mm512_setzero_si512();
                          for ( uint32_t x = 0 ; x < p ; x++ ) {
                              vp = _mm512_add_epi16 (vp, _mm512_cvtepu8_epi16 (_mm256_loadu_si256 ((const __m256i*)(ctx->ys + B[x] + bstart))));
                              vf = _mm512_add_epi16 (vf, _mm512_cvtepu8_epi16 (_mm256_loadu_si256 ((const __m256i*)(z2 + B[x] + bstart))));
                          }
                          if ( ! use_filter ) {
                              for ( int w = 0 ; w < nw ; w++ )
                                  v2 = _mm512_add_epi16 (v2, _mm512_cvtepu8_epi16 (_mm256_loadu_si256 ((const __m256i*)(ys2w + idx2[w] + bstart))));
                              _mm512_storeu_si512 ((void*)(n2f2v + bstart), v2);
                          }
                          _mm512_storeu_si512 ((void*)(ptsv + bstart), vp);
                          _mm512_storeu_si512 ((void*)(n2fpv + bstart), vf);
                      }
                      if ( hw_pure ) {   // pure mode: batch every form, no gates, no counts
                          for ( uint32_t g0 = 0 ; g0 < p ; g0++ ) {
                              cn1++;
                              gv[0]=g0; gv[1]=g1; gv[2]=g2; gv[3]=g3; gv[4]=g4; gv[5]=g5; gv[6]=g6; gv[7]=g7; gv[8]=g8;
                              g3hw_batch_add (&hb, gv, 0, 0);
                              if ( g3hw_batch_full (&hb) )
                                  g3hw_flush_verify (&hb, g3hw_batch_flush (&hb), ctx, b, wx1, wx0, pwT, nr, nw, sq, a1, Bwin, nadm, &cjf, &cn2, &csf, 1);
                          }
                          continue;
                      }
                      for ( uint32_t g0 = 0 ; g0 < p ; g0++ ) {
                          int pts = inf1 + ptsv[g0];
                          // N1 window for the a1 family (and, under --twist, the -a1 family).
                          int b1p = pts - (int)(p+1) - a1, b1m = pts - (int)(p+1) + a1;
                          int okp = ( ctx->b1f != B1FREE ? b1p == ctx->b1f : (b1p >= -Bwin && b1p <= Bwin) );
                          int okm = g_twist && ( ctx->b1f != B1FREE ? b1m == -ctx->b1f : (b1m >= -Bwin && b1m <= Bwin) );
                          if ( ! okp && ! okm ) continue;
                          cn1++;
                          int N2;
                          gv[0]=g0; gv[1]=g1; gv[2]=g2; gv[3]=g3; gv[4]=g4; gv[5]=g5; gv[6]=g6; gv[7]=g7; gv[8]=g8;
                          if ( use_filter ) {
                              // squarefree first (membership requires it; also makes the Jacobian genuine),
                              // then the group-order filter, then EXACT standalone N2 for the survivors
                              // (the F_p part n2fpv is already summed; the F_p^2 part is recomputed from
                              // scratch over the nw Frobenius reps -- survivors are ~4.5/p^1.5 of cn1).
                              if ( ! poly_sqfree_modp (gv, g8 ? 8 : 7, p, pinv) ) continue;
                              csf++;
                              if ( use_hw == 1 ) {   // 32-form SIMD batch: buffer and defer
                                  g3hw_batch_add (&hb, gv, pts, (uint32_t)n2fpv[g0]);
                                  if ( g3hw_batch_full (&hb) )
                                      g3hw_flush_verify (&hb, g3hw_batch_flush (&hb), ctx, b, wx1, wx0, pwT, nr, nw, sq, a1, Bwin, nadm, &cjf, &cn2, &csf, 0);
                                  continue;
                              }
                              if ( use_hw ) {
                                  if ( ! g3hw_filter (&jfF, gv, g8 ? 8 : 7, pts, a1, ctx->a[1], g_twist, Bwin, ctx->b1f == B1FREE ? G3HW_B1FREE : ctx->b1f) ) continue;
                              } else {
                                  uint64_t seed = 0; for ( int i = 8 ; i >= 0 ; i-- ) seed = seed*p + gv[i];
                                  if ( ! g3jac_filter (&jfF, gv, jfm, jfnm, jfW, seed ^ 0x9e3779b97f4a7c15ULL) ) continue;
                              }
                              cjf++;
                              long n2f2 = 0;
                              for ( int w = 0 ; w < nw ; w++ ) {
                                  uint32_t y1 = 0, y0 = 0;
                                  for ( int i = 8 ; i >= 0 ; i-- ) f2step (&y1, &y0, y1, y0, wx1[w], wx0[w], sq, gv[i], p, pinv);
                                  n2f2 += ctx->ys2[(size_t)y1*p + y0];
                              }
                              N2 = inf2 + n2fpv[g0] + 2*(int)n2f2;
                          } else
                              N2 = inf2 + n2fpv[g0] + 2*(int)n2f2v[g0];
                          int idxp = ( okp && N2 == ctx->adm_N2[b1p+Bwin] ) ? b1p+Bwin : -1;
                          int idxm = ( okm && N2 == ctx->adm_N2[nadm + b1m+Bwin] ) ? nadm + b1m+Bwin : -1;
                          if ( idxp < 0 && idxm < 0 ) continue;
                          cn2++;
                          if ( ! use_filter ) {
                              if ( ! poly_sqfree_modp (gv, g8 ? 8 : 7, p, pinv) ) continue;
                              csf++;
                          }
                          { long n3 = 0;
                            // SIMD the F_p^3 dot gv . w_r^(0..8) across 16 reps at a time (32-bit lanes;
                            // each component sum <= 9*(p-1)^2 < 2^16); mod-p + ys3 lookup stay scalar.
                            __m512i gvv[9];
                            for ( int i = 0 ; i < 9 ; i++ ) gvv[i] = _mm512_set1_epi32 ((int)gv[i]);
                            uint32_t s0a[16], s1a[16], s2a[16];
                            for ( long r0 = 0 ; r0 < nr ; r0 += 16 ) {
                                __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512(), s2 = _mm512_setzero_si512();
                                for ( int i = 0 ; i < 9 ; i++ ) {
                                    s0 = _mm512_add_epi32 (s0, _mm512_mullo_epi32 (gvv[i], _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(pwT + (3*i+0)*nr + r0)))));
                                    s1 = _mm512_add_epi32 (s1, _mm512_mullo_epi32 (gvv[i], _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(pwT + (3*i+1)*nr + r0)))));
                                    s2 = _mm512_add_epi32 (s2, _mm512_mullo_epi32 (gvv[i], _mm512_cvtepu16_epi32 (_mm256_loadu_si256 ((const __m256i*)(pwT + (3*i+2)*nr + r0)))));
                                }
                                _mm512_storeu_si512 ((void*)s0a, s0); _mm512_storeu_si512 ((void*)s1a, s1); _mm512_storeu_si512 ((void*)s2a, s2);
                                int cnt = (nr - r0 >= 16) ? 16 : (int)(nr - r0);
                                for ( int j = 0 ; j < cnt ; j++ ) {
                                    uint32_t v0 = b32_red (s0a[j], p, pinv), v1 = b32_red (s1a[j], p, pinv), v2 = b32_red (s2a[j], p, pinv);
                                    n3 += ctx->ys3[((size_t)v2*p + v1)*p + v0];
                                }
                            }
                            long N3v = pts + 3*n3;   // admissible iff N3 matches whichever family also matched N2
                            if ( ! ( ( idxp >= 0 && N3v == (long)ctx->adm_N3[idxp] ) || ( idxm >= 0 && N3v == (long)ctx->adm_N3[idxm] ) ) ) continue; }
                          if ( b->n == b->cap ) { b->cap *= 2; b->c = realloc (b->c, 16L*b->cap); }
                          { char *rc = b->c + 16*b->n;
                            for ( int i = 0 ; i < 9 ; i++ ) rc[i] = (char)gv[i];
                            for ( int i = 9 ; i < 16 ; i++ ) rc[i] = 0;
                            b->n++; }
                      }
                    }
                  }
                }
              }
            }
            if ( (use_hw == 1 || hw_pure) && hb.n )   // drain the per-thread batch remainder
                g3hw_flush_verify (&hb, g3hw_batch_flush (&hb), ctx, b, wx1, wx0, pwT, nr, nw, sq, a1, Bwin, nadm, &cjf, &cn2, &csf, hw_pure);
        }
    }
    if ( tprof ) fprintf (stderr, "    [profile] p=%u sweep %.2fs\n", p, get_time()-tsweep0);
    long n = 0;
    for ( int t = 0 ; t < nthreads ; t++ ) n += tb[t].n;
    char *c = malloc (n ? 16L*n : 16);
    { long off = 0;
      for ( int t = 0 ; t < nthreads ; t++ ) { if ( tb[t].n ) memcpy (c + 16*off, tb[t].c, 16L*tb[t].n); off += tb[t].n; free (tb[t].c); } }
    free (tb); free (ys2w); free (wx1); free (pwT);
    double tsort0 = get_time();
    qsort (c, n, 16, ccmp);                      // canonical ccmp order (and prerequisite for bsrch16 below)
    if ( tprof ) fprintf (stderr, "    [profile] p=%u sort %ld members %.2fs\n", p, n, get_time()-tsort0);
    double texp0 = get_time();
    long nslice = n;
    if ( slice ) {
        // BFS-expand each matching orbit once (g3_iso_class), dedup by marking the orbit's slice
        // members used (the sweep enumerated each slice member once; an orbit has ~p^2 of them).
        int reps_only = (repsout != 0);
        long gl2 = (long)p*(p-1)*(p-1)*(p+1);
        // TRANSPORTER dedup (default; G3_TRANSPORTER=0 restores the BFS expand):
        // per slice member, the full-orbit lex-min key and |orbit| = |G|/|stab| come
        // from the p+1 Bruhat-coset scans of transporter_orbit() -- soft-O(p) per
        // member vs the BFS's ~p^4, no `used` bitmap, no races.  Members of one
        // orbit all derive the identical (key,size); the sort/unique below keeps one.
        int use_tp; { char *e = getenv ("G3_TRANSPORTER"); use_tp = e ? atoi (e) != 0 : 1; }
        if ( reps_only && use_tp ) {
            uint8_t *tinv = calloc (p, 1), *tqr = calloc (p, 1), *tpw = malloc (9L*p);
            for ( uint32_t a2t = 1 ; a2t < p ; a2t++ ) for ( uint32_t b2 = 1 ; b2 < p ; b2++ ) if ( (a2t*b2) % p == 1 ) { tinv[a2t] = (uint8_t)b2; break; }
            for ( uint32_t v = 1 ; v < p ; v++ ) tqr[v] = ctx->ys[v] == 2;
            for ( uint32_t a2t = 0 ; a2t < p ; a2t++ ) { uint32_t w = 1; for ( int i = 0 ; i < 9 ; i++ ) { tpw[(long)i*p+a2t] = (uint8_t)w; w = (w*a2t) % p; } }
            struct repkv *kv = calloc (n?n:1, sizeof(*kv));
            long nfb = 0;
            #pragma omp parallel num_threads(nthreads) reduction(+:nfb)
            {
                char *orb = 0;   // BFS fallback scratch, allocated only if ever needed
                #pragma omp for schedule(dynamic,256)
                for ( long j = 0 ; j < n ; j++ ) {
                    char key[16]; long sz;
                    transporter_orbit (c + 16*j, p, pinv, nu, tinv, tqr, tpw, key, &sz);
                    if ( sz < 0 ) {   // belt-and-braces: exact BFS for this member
                        if ( ! orb ) orb = malloc (16L * 5 * gl2);
                        long no = g3_iso_class (orb, c + 16*j, p, pinv);
                        char *mn = orb;
                        for ( long tt = 1 ; tt < no ; tt++ ) if ( ld128(orb+16*tt) < ld128(mn) ) mn = orb+16*tt;
                        memcpy (key, mn, 16); sz = no; nfb++;
                    }
                    kv[j].key = ld128(key); kv[j].sz = sz;
                }
                if ( orb ) free (orb);
            }
            free (tinv); free (tqr); free (tpw); free (c);
            if ( nfb ) fprintf (stderr, "    transporter p=%u: %ld BFS fallbacks\n", p, nfb);
            qsort (kv, n, sizeof(*kv), repkv_cmp);
            char *rsorted = calloc (n?n:1, 16);
            long *ofs = calloc (n+1, sizeof(long)); long acc = 0, urn = 0;
            for ( long i = 0 ; i < n ; i++ ) {
                if ( i > 0 && kv[i].key == kv[i-1].key ) {
                    if ( kv[i].sz != kv[i-1].sz ) { fprintf (stderr, "internal error: transporter size mismatch within an orbit (p=%u)\n", p); exit (1); }
                    continue;
                }
                memcpy (rsorted + 16*urn, &kv[i].key, 16); ofs[urn] = acc; acc += kv[i].sz; urn++;
            }
            ofs[urn] = acc;
            free (kv);
            *repsout = rsorted; *orbofsout = ofs; *nrepsout = urn;
            n = acc;
            if ( tprof ) fprintf (stderr, "    [profile] p=%u expand %ld orbits %.2fs (transporter)\n", p, urn, get_time()-texp0);
            fprintf (stderr, "    slice p=%u: %lu N1-window, %lu +sqfree, %lu +jacfilter, %lu +N2, %ld slice members -> %ld orbit reps, n_%u = %ld (streamed)\n", p, cn1, csf, use_filter ? cjf : csf, cn2, nslice, urn, p, n);
            return n;
        }
        char *used = calloc (n ? n : 1, 1);
        if ( reps_only ) {
            // PARALLEL orbit expansion (the build's hot tail -- a single thread spent ~2 min on it
            // for p=23).  Each thread expands the orbits of a chunk of unvisited slice members and
            // records (canonical min, size); the shared `used` marks are idempotent 1-stores, so a
            // stale read at worst re-expands an orbit -> a duplicate (min,size), removed by the
            // unique-by-canonical-min dedup below.  Every orbit with a slice member is still
            // expanded (every j is visited), so this is complete.
            long rcap = 8192, rn = 0; char *rc = malloc(16L*rcap); long *rsz = malloc(rcap*sizeof(long));
            #pragma omp parallel num_threads(nthreads)
            {
                char *orb = malloc (16L * 5 * gl2);   // per-thread g3_iso_class scratch
                long lcap = 1024, ln = 0; char *lrc = malloc(16L*lcap); long *lrsz = malloc(lcap*sizeof(long));
                #pragma omp for schedule(dynamic,16)
                for ( long j = 0 ; j < n ; j++ ) {
                    if ( used[j] ) continue;          // racy read: a miss just re-expands (deduped)
                    long no = g3_iso_class (orb, c + 16*j, p, pinv);
                    char *mn = orb;
                    for ( long tt = 1 ; tt < no ; tt++ ) if ( ld128(orb+16*tt) < ld128(mn) ) mn = orb+16*tt;
                    for ( long tt = 0 ; tt < no ; tt++ ) {
                        unsigned char *mm = (unsigned char *)(orb + 16*tt);
                        int is_slice = mm[7] == 0 && (mm[8] == 1 || mm[8] == nu)
                                       && ( dim7 || mm[6] == 0 || mm[6] == 1 || mm[6] == nu );
                        if ( is_slice ) { long idx = bsrch16 (c, n, (char *)mm); if ( idx >= 0 ) used[idx] = 1; }
                    }
                    if ( ln == lcap ) { lcap *= 2; lrc = realloc(lrc,16L*lcap); lrsz = realloc(lrsz,lcap*sizeof(long)); }
                    memcpy (lrc + 16*ln, mn, 16); lrsz[ln] = no; ln++;
                }
                #pragma omp critical(reps_append)
                {
                    if ( rn + ln > rcap ) { rcap = (rn + ln) + 4096; rc = realloc(rc,16L*rcap); rsz = realloc(rsz,rcap*sizeof(long)); }
                    memcpy (rc + 16*rn, lrc, 16L*ln); for ( long i = 0 ; i < ln ; i++ ) rsz[rn+i] = lrsz[i]; rn += ln;
                }
                free (orb); free (lrc); free (lrsz);
            }
            free (used); free (c);
            if ( rn < 0 ) { fprintf (stderr, "internal error: negative rep count\n"); exit (1); }   // bound the range for the allocator
            // sort by canonical min and DROP race-duplicate orbits (identical key -> identical size)
            struct repkv *kv = calloc (rn?rn:1, sizeof(*kv));
            for ( long i = 0 ; i < rn ; i++ ) { kv[i].key = ld128(rc+16*i); kv[i].sz = rsz[i]; }
            qsort (kv, rn, sizeof(*kv), repkv_cmp);
            char *rsorted = calloc (rn?rn:1, 16);
            long *ofs = calloc (rn+1, sizeof(long)); long acc = 0, urn = 0;
            for ( long i = 0 ; i < rn ; i++ ) {
                if ( i > 0 && kv[i].key == kv[i-1].key ) continue;   // duplicate orbit from a race
                memcpy (rsorted + 16*urn, &kv[i].key, 16); ofs[urn] = acc; acc += kv[i].sz; urn++;
            }
            ofs[urn] = acc;
            free (kv); free (rc); free (rsz);
            *repsout = rsorted; *orbofsout = ofs; *nrepsout = urn;
            n = acc;        // n_top (total members across all orbits)
            if ( tprof ) fprintf (stderr, "    [profile] p=%u expand %ld orbits %.2fs\n", p, urn, get_time()-texp0);
            fprintf (stderr, "    slice p=%u: %lu N1-window, %lu +sqfree, %lu +jacfilter, %lu +N2, %ld slice members -> %ld orbit reps, n_%u = %ld (streamed)\n", p, cn1, csf, use_filter ? cjf : csf, cn2, nslice, urn, p, n);
            return n;
        }
        // store mode (materialized full S_p, p<=19 validation path): serial expansion is fine.
        char *orb = malloc (16L * 5 * gl2);      // g3_iso_class scratch: room for 5*gl2 records
        long ocap = n ? 8L*n : 16, on = 0;
        char *oc = malloc (16L*ocap);
        for ( long j = 0 ; j < n ; j++ ) {
            if ( used[j] ) continue;
            long no = g3_iso_class (orb, c + 16*j, p, pinv);
            if ( on + no > ocap ) { while ( on + no > ocap ) ocap *= 2; oc = realloc (oc, 16L*ocap); }
            memcpy (oc + 16*on, orb, 16L*no); on += no;
            for ( long tt = 0 ; tt < no ; tt++ ) {
                unsigned char *mm = (unsigned char *)(orb + 16*tt);
                int is_slice = mm[7] == 0 && (mm[8] == 1 || mm[8] == nu)
                               && ( dim7 || mm[6] == 0 || mm[6] == 1 || mm[6] == nu );
                if ( is_slice ) { long idx = bsrch16 (c, n, (char *)mm); if ( idx >= 0 ) used[idx] = 1; }
            }
        }
        free (orb); free (used); free (c);
        c = oc; n = on;
        qsort (c, n, 16, ccmp);
    }
    *out = c;
    if ( slice ) fprintf (stderr, "    slice p=%u: %lu N1-window, %lu +sqfree, %lu +jacfilter, %lu +N2, %ld admissible slice members -> %ld expanded (= n_%u)\n", p, cn1, csf, use_filter ? cjf : csf, cn2, nslice, n, p);
    else fprintf (stderr, "    funnel p=%u: %lu passed the N1 window, %lu +sqfree, %lu +jacfilter, %lu +N2, %ld +N3 (= n_%u)\n", p, cn1, csf, use_filter ? cjf : csf, cn2, n, p);
    return n;
}

// post-build/post-load sanity: sampled records must be squarefree deg-7/8 and reproduce an
// admissible (N1,N2,N3) via the production fastcount/fastcount_d2/fastcount_d3 (file semantics)
static void brute_spot_check (struct prime_context *ctx, char *c, long n, long nsamples, int nthreads)
{
    long step = n > nsamples ? n/nsamples : 1;
    long bad = 0;
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic,16) reduction(+:bad)
    for ( long j = 0 ; j < n ; j += step ) {
        uint32_t g[16] = {0};
        for ( int i = 0 ; i < 9 ; i++ ) g[i] = (unsigned char)c[16*j+i];
        if ( (!g[8] && !g[7]) || ! poly_sqfree_modp (g, g[8] ? 8 : 7, ctx->p, ctx->pinv) ) { bad++; continue; }
        int N1 = fastcount (g, ctx->p, ctx->pows, ctx->ys);
        int N2 = fastcount_d2 (g, ctx->p, ctx->pinv, ctx->ys2);
        int N3 = fastcount_d3 (g, ctx->p, ctx->pinv, ctx->u3, ctx->v3, ctx->ys3, ctx->ys);
        if ( adm_match (N1, N2, N3, ctx->p, ctx->a[0], ctx->Bwin, ctx->adm_N2, ctx->adm_N3, ctx->b1f) < 0 ) bad++;
    }
    if ( bad ) { fprintf (stderr, "Error: brute S_%u spot-check failed on %ld sampled models -- aborting.\n", ctx->p, bad); exit (1); }
}

// ---------------- brute S_p disk cache (G3_SP_CACHE=<dir>) ----------------
#define SPCACHE_MAGIC 0x3150533353334721ull
struct spcache_hdr { uint64_t magic, key; uint32_t p, version; int64_t count; };

// the cache key: FNV-1a over (p, a1, Bwin, nadm, the admissible (N1,N2,N3) triples in b1 order --
// which is sorted-by-N1 order, N1 = p+1+a1+b1 being increasing in b1)
static uint64_t sp_cache_key (struct prime_context *ctx)
{
    int32_t v[7+6*NADM_MAX]; int k = 0;   // +2: the --E marker words
    int nfam = g_twist ? 2*ctx->nadm : ctx->nadm;   // under --twist the admissible set spans both families
    v[k++] = (int32_t)ctx->p; v[k++] = ctx->a[0]; v[k++] = ctx->Bwin; v[k++] = ctx->nadm; v[k++] = g_twist;
    if ( ctx->b1f != B1FREE ) { v[k++] = (int32_t)0x45464958; v[k++] = ctx->b1f; }   // --E: distinct cache keys
    for ( int i = 0 ; i < nfam ; i++ ) { v[k++] = ctx->adm_pts[i]; v[k++] = ctx->adm_N2[i]; v[k++] = ctx->adm_N3[i]; }
    uint64_t h = 0xcbf29ce484222325ull;
    unsigned char *b = (unsigned char *)v;
    for ( size_t i = 0 ; i < k*sizeof(int32_t) ; i++ ) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

static long sp_cache_load (char **out, const char *dir, struct prime_context *ctx, uint64_t key)
{
    char path[1024];
    struct spcache_hdr h;
    snprintf (path, sizeof(path), "%s/g3s%u_%016llx.bin", dir, ctx->p, (unsigned long long)key);
    FILE *fp = fopen (path, "rb");
    if ( ! fp ) return -1;
    if ( fread (&h, sizeof(h), 1, fp) != 1 || h.magic != SPCACHE_MAGIC || h.version != 1 || h.p != ctx->p || h.key != key || h.count < 0 ) {
        fprintf (stderr, "Warning: ignoring S_p cache %s (bad header)\n", path); fclose (fp); return -1;
    }
    *out = malloc (h.count ? 16L*h.count : 16);
    if ( h.count && fread (*out, 16, h.count, fp) != (size_t)h.count ) {
        fprintf (stderr, "Warning: ignoring S_p cache %s (truncated)\n", path); free (*out); *out = 0; fclose (fp); return -1;
    }
    fclose (fp);
    fprintf (stderr, "Loaded %ld brute S_%u models from cache %s\n", (long)h.count, ctx->p, path);
    return h.count;
}

static void sp_cache_save (const char *dir, struct prime_context *ctx, uint64_t key, char *c, long n)
{
    char path[1024], tmp[1100];
    snprintf (path, sizeof(path), "%s/g3s%u_%016llx.bin", dir, ctx->p, (unsigned long long)key);
    snprintf (tmp, sizeof(tmp), "%s.tmp%d", path, (int)getpid());
    FILE *fp = fopen (tmp, "wb");
    if ( ! fp ) { fprintf (stderr, "Warning: cannot write S_p cache %s (is G3_SP_CACHE a writable directory?)\n", tmp); return; }
    struct spcache_hdr h = { SPCACHE_MAGIC, key, ctx->p, 1, n };
    if ( fwrite (&h, sizeof(h), 1, fp) != 1 || (n && fwrite (c, 16, n, fp) != (size_t)n) ) {
        fprintf (stderr, "Warning: short write on S_p cache %s\n", tmp); fclose (fp); remove (tmp); return;
    }
    fclose (fp);
    if ( rename (tmp, path) ) { fprintf (stderr, "Warning: cannot rename S_p cache %s -> %s\n", tmp, path); remove (tmp); return; }
    fprintf (stderr, "Saved %ld brute S_%u models to cache %s\n", n, ctx->p, path);
}

// Streamed-generator reps cache (G3_SP_CACHE): the orbit-min reps + cumulative orbit-size offsets,
// tiny (~nreps*16 + (nreps+1)*8 bytes -- a few KB) but the BUILD is the costly part (a 6 p^6 sweep,
// minutes at large p), so caching it makes --estimate / repeated job runs instant.  Distinct file
// prefix (g3r vs the materialized g3s) and magic so the two never collide; same admissible-set key.
#define SPREPS_MAGIC 0x3150523353334721ull
struct spreps_hdr { uint64_t magic, key; uint32_t p, version; int64_t nreps, ntop; };

static long sp_reps_load (char **reps, long **orbofs, long *nreps_out, const char *dir, struct prime_context *ctx, uint64_t key)
{
    char path[1024]; struct spreps_hdr h;
    snprintf (path, sizeof(path), "%s/g3r%u_%016llx.bin", dir, ctx->p, (unsigned long long)key);
    FILE *fp = fopen (path, "rb");
    if ( ! fp ) return -1;
    if ( fread(&h,sizeof(h),1,fp)!=1 || h.magic!=SPREPS_MAGIC || h.version!=1 || h.p!=ctx->p || h.key!=key || h.nreps<0 ) {
        fprintf (stderr, "Warning: ignoring streamed reps cache %s (bad header)\n", path); fclose(fp); return -1;
    }
    long nr = h.nreps;
    *reps = malloc (nr ? 16L*nr : 16);
    *orbofs = malloc ((nr+1)*sizeof(long));
    if ( (nr && fread(*reps,16,nr,fp)!=(size_t)nr) || fread(*orbofs,sizeof(long),nr+1,fp)!=(size_t)(nr+1) ) {
        fprintf (stderr, "Warning: ignoring streamed reps cache %s (truncated)\n", path);
        free(*reps); free(*orbofs); *reps=0; *orbofs=0; fclose(fp); return -1;
    }
    fclose (fp);
    *nreps_out = nr;
    fprintf (stderr, "Loaded %ld orbit reps (n_%u=%ld) from streamed cache %s\n", nr, ctx->p, (long)h.ntop, path);
    return h.ntop;
}

static void sp_reps_save (const char *dir, struct prime_context *ctx, uint64_t key, char *reps, long *orbofs, long nreps, long ntop)
{
    char path[1024], tmp[1100];
    snprintf (path, sizeof(path), "%s/g3r%u_%016llx.bin", dir, ctx->p, (unsigned long long)key);
    snprintf (tmp, sizeof(tmp), "%s.tmp%d", path, (int)getpid());
    FILE *fp = fopen (tmp, "wb");
    if ( ! fp ) { fprintf (stderr, "Warning: cannot write streamed reps cache %s\n", tmp); return; }
    struct spreps_hdr h = { SPREPS_MAGIC, key, ctx->p, 1, nreps, ntop };
    if ( fwrite(&h,sizeof(h),1,fp)!=1 || (nreps && fwrite(reps,16,nreps,fp)!=(size_t)nreps) || fwrite(orbofs,sizeof(long),nreps+1,fp)!=(size_t)(nreps+1) ) {
        fprintf (stderr, "Warning: short write on streamed reps cache %s\n", tmp); fclose(fp); remove(tmp); return;
    }
    fclose (fp);
    if ( rename(tmp,path) ) { fprintf (stderr, "Warning: cannot rename streamed reps cache %s -> %s\n", tmp, path); remove(tmp); return; }
    fprintf (stderr, "Saved %ld orbit reps to streamed cache %s\n", nreps, path);
}

#ifndef SIEVE_B
#define SIEVE_B 256   // candidate batch (multiple of 32). Override with -DSIEVE_B=N.
#endif
#if NMODELS > SIEVE_B
#error "NMODELS must be <= SIEVE_B"
#endif
#ifndef SUFG_B
#define SUFG_B   64   // survivor-buffer capacity per thread (multiple of 32, must be >= 64 so HWM+32 <= SUFG_B). Override with -DSUFG_B=N.
#endif
#ifndef SUFG_HWM
#define SUFG_HWM (SUFG_B - 32)   // high-water mark: only enter the burst-drain loop once sufn crosses this.
#endif
#if SUFG_HWM + 32 > SUFG_B
#error "SUFG_HWM + 32 must be <= SUFG_B (a chunk can add up to 32 survivors after the check)"
#endif

// Incremental (prefix-cached) odometer CRT setup, ported from g2 at 9 lanes (the icrt machinery
// is lane-count agnostic; only the cv tables and the load width change). Partial P[j] = CRT of
// odometer digits j..s-1; a step that only bumps digit 0 redoes a single fold level.
//
// icrt_loadcv: load the precomputed 16-byte residue record (i4*c mod p) for digit j at index xj
// and widen 16 chars -> 16 int32 lanes (lanes 0-8 = coefficients, lanes 9-15 stay zero -- the
// pad bytes are zero and zero lanes stay zero through icrt_fold).
static inline __m512i icrt_loadcv (int j, long xj)
    { return _mm512_cvtepu8_epi32 (_mm_loadu_si128 ((const __m128i*)(recs[j].cv + (xj<<4)))); }

// Streamed top-digit cv (for a generator built reps-only): map the global member index xj to its
// orbit via orbofs (binary search), expand that orbit once (cached per thread), and return the
// member's i4-scaled residue vector as the 9-lane CRT contribution -- the on-the-fly equivalent of
// icrt_loadcv for a generator whose n_p members are never materialized.
struct scache { char *buf; long base, no, orbit; };
static inline __m512i load_stream (long xj, struct scache *sc, struct prime_context *tc)
{
    if ( xj < sc->base || xj >= sc->base + sc->no ) {        // not in the cached orbit -> locate & expand
        long lo = 0, hi = tc->nreps;
        while ( hi - lo > 1 ) { long mid = (lo+hi)>>1; if ( tc->orbofs[mid] <= xj ) lo = mid; else hi = mid; }
        sc->orbit = lo; sc->base = tc->orbofs[lo];
        sc->no = g3_iso_class (sc->buf, tc->reps + 16*lo, tc->p, tc->pinv);
    }
    char cvt[16];
    signed char *m = (signed char *)(sc->buf + 16*(xj - sc->base));
    for ( int d = 0 ; d < 9 ; d++ ) cvt[d] = (char) b32_red_si ((int64_t)tc->i4 * (int64_t)m[d], tc->p, tc->pinv);
    for ( int d = 9 ; d < 16 ; d++ ) cvt[d] = 0;
    return _mm512_cvtepu8_epi32 (_mm_loadu_si128 ((const __m128i *)cvt));
}

// icrt_fold: one Garner level, 9-lane-wide (16 lanes computed, pads stay zero). Fold the digit-j
// residue cvj (mod p_j) into the partial Pv (mod mS = prod_{l>j} p_l), returning the unique lift
// mod p_j*mS; minvS = mS^{-1} mod p_j. Same 32-bit mullo Barrett bounds as g2: Pv < mS <= m <=
// 16378 < 2^16 and t*minvS < 2*13^2 < 2^16, so both reductions are exact.
static inline __m512i icrt_fold (__m512i Pv, __m512i cvj, int j, uint32_t mS, uint32_t minvS)
{
    __m512i vp = _mm512_set1_epi32 ((int)recs[j].p);
    __m512i vr = _mm512_set1_epi32 ((int)recs[j].recip16);
    __m512i vm = _mm512_set1_epi32 ((int)mS);
    __m512i vminv = _mm512_set1_epi32 ((int)minvS);
    __m512i q   = _mm512_srli_epi32 (_mm512_mullo_epi32 (Pv, vr), 16);          // zab = Pv mod p_j
    __m512i zab = _mm512_sub_epi32 (Pv, _mm512_mullo_epi32 (q, vp));
    zab = _mm512_mask_sub_epi32 (zab, _mm512_cmpge_epu32_mask (zab, vp), zab, vp);
    __m512i t  = _mm512_sub_epi32 (_mm512_add_epi32 (cvj, vp), zab);            // cvj + p - zab, in (0,2p)
    __m512i tm = _mm512_mullo_epi32 (t, vminv);                                 // (cvj+p-zab)*minvS < 2p^2
    q = _mm512_srli_epi32 (_mm512_mullo_epi32 (tm, vr), 16);                    // mult = tm mod p_j (crt multiplier)
    __m512i mult = _mm512_sub_epi32 (tm, _mm512_mullo_epi32 (q, vp));
    mult = _mm512_mask_sub_epi32 (mult, _mm512_cmpge_epu32_mask (mult, vp), mult, vp);
    return _mm512_add_epi32 (Pv, _mm512_mullo_epi32 (mult, vm));                // Pv += mult*mS, stays < p_j*mS
}

// Symmetry canonicalization of the emitted curves. y^2+h(x)y=f(x) is isomorphic over Q to its
// image under the substitutions that fix h:
//   x -> -x        (h even: h1=h3=0)       -- negates f1,f3,f5,f7
//   (x,y)->(-x,-y) (h odd: h0=h2=h4=0)     -- negates f1,f3,f5,f7
//   x -> 1/x       (h palindromic, KSYM)   -- reverses f (f_i <-> f_{8-i})
// The g3_iso_class orbit is closed under both, so all members of each h-fixing class are
// enumerated; we keep only one canonical representative. h-models fixed by BOTH a sign symmetry
// and reversal (h = 0, x^2, x+x^3, 1+x^4, 1+x^2+x^4 -- five of them in genus 3, vs only h=0 in
// genus 2) get the full Klein-4 rule (lex-least of the 4 images). Sign-only: (f7,f5,f3,f1)
// lex-positive (the documented fixed order). Reversal-only: (f3,f2,f1,f0) <=_lex (f5,f6,f7,f8).
// Default-on for every input; disabled by --no-dedup.
static inline int flex_lt (const int64_t a[16], const int64_t b[16])        // a <_lex b over f[0..8]
    { for ( int j = 0 ; j < 9 ; j++ ) if ( a[j] != b[j] ) return a[j] < b[j]; return 0; }
static inline void f_image (int64_t o[16], const int64_t f[16], int w)      // w bit1=reverse, bit0=negate-odd
{
    for ( int j = 0 ; j < 9 ; j++ ) o[j] = (w&2) ? f[8-j] : f[j];
    if ( w & 1 ) { o[1]=-o[1]; o[3]=-o[3]; o[5]=-o[5]; o[7]=-o[7]; }
    for ( int j = 9 ; j < 16 ; j++ ) o[j] = 0;
}
static inline int f_is_canonical (const int64_t f[16], int k)
{
    int sgn = h_even[k] || h_odd[k], rev = h_ksym[k];
    if ( sgn && rev ) {                                                     // Klein 4-group: keep the lex-least image
        int64_t im[16];
        for ( int w = 1 ; w < 4 ; w++ ) { f_image(im,f,w); if ( flex_lt(im,f) ) return 0; }
        return 1;
    }
    if ( sgn ) {                                                            // sign symmetry: (f7,f5,f3,f1) lex-positive
        if ( f[7] ) return f[7] > 0;
        if ( f[5] ) return f[5] > 0;
        if ( f[3] ) return f[3] > 0;
        return f[1] >= 0;
    }
    if ( rev ) {                                                            // reversal: (f3,f2,f1,f0) <=_lex (f5,f6,f7,f8)
        if ( f[3] != f[5] ) return f[3] < f[5];
        if ( f[2] != f[6] ) return f[2] < f[6];
        if ( f[1] != f[7] ) return f[1] < f[7];
        return f[0] <= f[8];
    }
    return 1;                                                               // no h-fixing symmetry
}
// Map f to the canonical representative of its class for h-model k (used on the target so the
// self-check still matches once the scan emits only canonical reps).
static inline void f_canonicalize (int64_t f[16], int k)
{
    if ( f_is_canonical (f, k) ) return;
    int sgn = h_even[k] || h_odd[k], rev = h_ksym[k];
    if ( sgn && rev ) {                                                     // Klein-4: replace with the lex-least image
        int64_t best[16], im[16]; for ( int j = 0 ; j < 16 ; j++ ) best[j] = f[j];
        for ( int w = 1 ; w < 4 ; w++ ) { f_image(im,f,w); if ( flex_lt(im,best) ) for ( int j = 0 ; j < 16 ; j++ ) best[j] = im[j]; }
        for ( int j = 0 ; j < 9 ; j++ ) f[j] = best[j];
    } else if ( sgn ) { f[1]=-f[1]; f[3]=-f[3]; f[5]=-f[5]; f[7]=-f[7]; }
    else { int64_t t; t=f[0];f[0]=f[8];f[8]=t; t=f[1];f[1]=f[7];f[7]=t; t=f[2];f[2]=f[6];f[6]=t; t=f[3];f[3]=f[5];f[5]=t; }
}

// Scalar tail for a single survivor candidate g[9] with h-model index k. Tests bitmap primes
// [i_start..e), then the three-stage point-count filter per Section 1 of the spec:
//   (i)   [e..nn): N1 window -- b1 := pts-(p+1)-a1 must satisfy |b1| <= Bwin (fulls AND traces);
//   (ii)  [e..n):  N2 must equal the admissible N2 at that b1 (full triples only);
//   (iii) [e..n):  N3 must equal the admissible N3 at that b1 (full triples only);
// and, if the model is smooth at every point-count prime, emits the match. Under --allow-k K a
// candidate may FAIL up to K test PRIMES after the required set (CRT generators + the first bitmap
// prime recs[s], which stay hard filters); a per-record flag makes (i)+(ii)+(iii) and the
// smoothness test at one prime count as ONE failure, as in g2.
static int g_allowk = 0;
static int g_estimate = 0;    // --estimate: timing probe only -- emit no candidates, project the running time, exit
static FILE *g_outf = 0;      // candidate stream: stdout, or the -o <file> (line-buffered)
static int g_scanprobe = 0;   // thread-count auto-probe phase: run the real scan loop briefly, emit nothing
static int g_norm_only = 0;   // G3_NORM_ONLY: profiling -- run the norm-sieve batch but skip the scalar tail

// ---------------- normalized-octic bitmap sieve (dim-6 normal form) ----------------
// Enables sieve primes 13 <= p <= 23 where the raw p^9 bitmap is infeasible (1.2 GB .. 210 GB).
// Normalize an octic into the family { g8 in {1,nu}, g7=0, g6 in {0,1,nu}, g5 in [0,(p-1)/2], g4..g0
// free } (~3 p^6 keys, 0.7 .. 55 MB, L2/L3-resident) via precomputed tables (y-scale to fix g8's
// square class, a 9x9 translation matvec to depress g7, an x-scale to fix g6's class, x->-x to fix
// the g5 sign).  The bitmap is a COVER -- it stores { phi(s) : s in S_p } and the test phi(g) in
// bitmap is exact because phi(g) lies in g's orbit, so phi(g)==phi(s) => same orbit (no false
// positives).  Validated by a standalone benchmark (p=11..23: semantics correct, density preserved
// raw/norm ~1.0, ~84 TSC-cyc throughput).
#define G3N_MAXP 24
struct g3norm {
    uint32_t P, NU, HALF, INV8[2];
    uint8_t  SQ[G3N_MAXP];
    uint32_t CFIX[G3N_MAXP];
    uint16_t MCOL[G3N_MAXP][9][16] __attribute__((aligned(64)));   // MCOL[a][j][i] = C(j,i) a^{j-i}
    uint16_t APOW[G3N_MAXP][16] __attribute__((aligned(64)));      // APOW[v][i] = alpha^{i-8} for g6=v
    uint64_t RADIX[9], nbits;
    __m256i MU, PV, PERMJ[9];
    __m512i CFIXV, APOWT[9], MU512, PV512;   // 32-lane SoA tables: CFIXV[v]=CFIX[v]; APOWT[i][v]=APOW[v][i]
};
static uint32_t g3n_modpow (uint32_t b, uint32_t e, uint32_t p) { uint64_t r=1,x=b%p; while(e){if(e&1)r=r*x%p; x=x*x%p; e>>=1;} return (uint32_t)r; }
static void g3norm_setup (struct g3norm *N, uint32_t p)
{
    uint32_t inv[G3N_MAXP]; N->P=p; N->HALF=(p-1)/2;
    for ( uint32_t v=1; v<p; v++ ) inv[v]=g3n_modpow(v,p-2,p);
    for ( uint32_t v=1; v<p; v++ ) N->SQ[v]=(g3n_modpow(v,(p-1)/2,p)==1);
    N->SQ[0]=0; for ( uint32_t v=2; v<p; v++ ) if(!N->SQ[v]){N->NU=v;break;}
    N->CFIX[0]=0;   // g8==0: only reachable by the SoA vector chain (zeroes the lane -> key 0, bit UNSET: key 0 = x^8,
                    // never squarefree); the scalar path relocates g8==0 forms to a deg-8 orbit-mate first (see g3norm_index)
    for ( uint32_t v=1; v<p; v++ ) N->CFIX[v]=N->SQ[v]?inv[v]:(uint32_t)((uint64_t)N->NU*inv[v]%p);
    N->INV8[0]=inv[8%p]; N->INV8[1]=inv[(uint32_t)((uint64_t)8*N->NU%p)];
    uint32_t binom[9][9]={0};   // MUST zero-init: binom[j][j]=binom[j-1][j-1]+binom[j-1][j] reads the super-diagonal binom[j-1][j] (=0)
    for(int j=0;j<9;j++){binom[j][0]=1;for(int i=1;i<=j;i++)binom[j][i]=(binom[j-1][i-1]+binom[j-1][i])%p;}
    for ( uint32_t a=0; a<p; a++ ){ uint32_t ap[9]; ap[0]=1; for(int k=1;k<9;k++)ap[k]=(uint32_t)((uint64_t)ap[k-1]*a%p);
        memset(N->MCOL[a],0,sizeof(N->MCOL[a]));
        for(int j=0;j<9;j++)for(int i=0;i<=j;i++)N->MCOL[a][j][i]=(uint16_t)((uint64_t)binom[j][i]*ap[j-i]%p); }
    for(int i=0;i<16;i++)N->APOW[0][i]=1;
    for ( uint32_t v=1; v<p; v++ ){ uint32_t rep=N->SQ[v]?1:N->NU, t=(uint32_t)((uint64_t)v*inv[rep]%p), al=0;
        for(uint32_t s=1;s<p;s++) if((uint64_t)s*s%p==t){al=s;break;}
        uint32_t cur=g3n_modpow(inv[al],8,p); for(int i=0;i<9;i++){N->APOW[v][i]=(uint16_t)cur;cur=(uint32_t)((uint64_t)cur*al%p);}
        for(int i=9;i<16;i++)N->APOW[v][i]=0; }
    uint64_t r=1; for(int i=0;i<5;i++){N->RADIX[i]=r;r*=p;} N->RADIX[5]=r;r*=(N->HALF+1); N->RADIX[6]=r;r*=3; N->RADIX[8]=r;r*=2; N->RADIX[7]=0;
    N->nbits=r;
    N->MU=_mm256_set1_epi16((short)(65536u/p)); N->PV=_mm256_set1_epi16((short)p);
    for(int j=0;j<9;j++)N->PERMJ[j]=_mm256_set1_epi16((short)j);
    // 32-lane SoA vpermw tables (lanes 0..p-1; rest 0, never indexed since g8,g6 < p)
    N->MU512=_mm512_set1_epi16((short)(65536u/p)); N->PV512=_mm512_set1_epi16((short)p);
    { int16_t tmp[32];
      for(int v=0;v<32;v++) tmp[v]=v<(int)p?(int16_t)N->CFIX[v]:0; N->CFIXV=_mm512_loadu_si512(tmp);
      for(int i=0;i<9;i++){ for(int v=0;v<32;v++) tmp[v]=v<(int)p?(int16_t)N->APOW[v][i]:0; N->APOWT[i]=_mm512_loadu_si512(tmp); } }
}
static inline __m256i g3norm_barrett (__m256i x, __m256i mu, __m256i pv)
{
    __m256i q=_mm256_mulhi_epu16(x,mu), r=_mm256_sub_epi16(x,_mm256_mullo_epi16(q,pv));
    r=_mm256_mask_sub_epi16(r,_mm256_cmpge_epu16_mask(r,pv),r,pv);
    return _mm256_mask_sub_epi16(r,_mm256_cmpge_epu16_mask(r,pv),r,pv);
}
// 16-bit Barrett on 32 lanes (each input < 2^16; two conditional subtracts) -- the SoA normalizer's reducer.
static inline __m512i g3n_bar512 (__m512i x, __m512i mu, __m512i pv)
{
    __m512i q=_mm512_mulhi_epu16(x,mu), r=_mm512_sub_epi16(x,_mm512_mullo_epi16(q,pv));
    r=_mm512_mask_sub_epi16(r,_mm512_cmpge_epu16_mask(r,pv),r,pv);
    return _mm512_mask_sub_epi16(r,_mm512_cmpge_epu16_mask(r,pv),r,pv);
}
static inline uint64_t g3norm_index (const struct g3norm *N, const uint32_t gmod[9])
{
    uint16_t gin[16] __attribute__((aligned(32)))={0}; for(int i=0;i<9;i++)gin[i]=(uint16_t)gmod[i];
    uint32_t P=N->P, HALF=N->HALF;
    __m256i gv=_mm256_load_si256((const void*)gin);
    uint32_t g8=gin[8];
    if ( !g8 ) {
        // deg <= 7 mod p (the g8==0 stratum, ~1/p of candidates but ALL of the deg-7 S_p members):
        // relocate to the deg-8 orbit-mate h(x) = x^8 g(a + 1/x), a = smallest non-root (a <= 8 exists
        // for nonzero g since deg <= 7; identically-zero g returns key 0 = x^8, never in S_p, bit unset).
        // h = reverse(Taylor-shift by a); the MCOL matvec IS the shift.  Without this the whole stratum
        // hashed to the always-set key 0 and PASSED the sieve (the documented degenerate-bucket leak).
        uint32_t a, ga=0;
        for ( a=0 ; a<9 ; a++ ){ uint64_t v=0; for(int i=8;i>=0;i--)v=(v*a+gmod[i])%P; if((ga=(uint32_t)v))break; }
        if ( !ga ) return 0;
        __m256i acc=_mm256_setzero_si256();
        for(int j=0;j<9;j++) acc=_mm256_add_epi16(acc,_mm256_mullo_epi16(_mm256_permutexvar_epi16(N->PERMJ[j],gv),_mm256_load_si256((const void*)N->MCOL[a][j])));
        gv=g3norm_barrett(acc,N->MU,N->PV);
        gv=_mm256_permutexvar_epi16(_mm256_setr_epi16(8,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9),gv);   // coefficient reversal
        gv=_mm256_maskz_mov_epi16((__mmask16)0x01FF,gv);                                            // lanes 9..15 = 0
        g8=ga;                                                                                      // h[8] = g(a) != 0
    }
    gv=g3norm_barrett(_mm256_mullo_epi16(gv,_mm256_set1_epi16((short)N->CFIX[g8])),N->MU,N->PV);   // step1
    int g8c=!N->SQ[g8];
    uint32_t g7=_mm256_extract_epi16(gv,7);
    uint32_t a=(P-(uint32_t)((uint64_t)g7*N->INV8[g8c]%P))%P;                                       // step2
    __m256i acc=_mm256_setzero_si256();
    for(int j=0;j<9;j++) acc=_mm256_add_epi16(acc,_mm256_mullo_epi16(_mm256_permutexvar_epi16(N->PERMJ[j],gv),_mm256_load_si256((const void*)N->MCOL[a][j])));
    gv=g3norm_barrett(acc,N->MU,N->PV);
    uint32_t g6=_mm256_extract_epi16(gv,6);
    if(g6){ gv=g3norm_barrett(_mm256_mullo_epi16(gv,_mm256_load_si256((const void*)N->APOW[g6])),N->MU,N->PV); g6=_mm256_extract_epi16(gv,6); }   // step3
    uint32_t g5=_mm256_extract_epi16(gv,5),g3=_mm256_extract_epi16(gv,3),g1=_mm256_extract_epi16(gv,1);
    int flip=g5?(g5>HALF):(g3?(g3>HALF):(g1?(g1>HALF):0));                                          // step4
    if(flip){ gv=g3norm_barrett(_mm256_mask_mov_epi16(gv,(__mmask16)0x00AA,_mm256_sub_epi16(N->PV,gv)),N->MU,N->PV);
              g5=_mm256_extract_epi16(gv,5);g3=_mm256_extract_epi16(gv,3);g1=_mm256_extract_epi16(gv,1); }
    uint32_t g0=_mm256_extract_epi16(gv,0),g2=_mm256_extract_epi16(gv,2),g4=_mm256_extract_epi16(gv,4);
    uint32_t g6v=g6==0?0:(g6==1?1:2);
    return (uint64_t)g0*N->RADIX[0]+(uint64_t)g1*N->RADIX[1]+(uint64_t)g2*N->RADIX[2]+(uint64_t)g3*N->RADIX[3]
          +(uint64_t)g4*N->RADIX[4]+(uint64_t)g5*N->RADIX[5]+(uint64_t)g6v*N->RADIX[6]+(uint64_t)g8c*N->RADIX[8];
}

// True 32-lane SoA normalizer + bitmap test: lane L = candidate bufg[*][base+L].  Returns a 32-bit mask
// (bit L set <=> candidate L's normalized form is in ctx->normb).  Each step is lane-parallel; the per-lane
// translation amount differs, so step2 is a Horner Taylor-shift (G(x)->G(x+a)) instead of the AoS MCOL table.
// Validated bit-for-bit against g3norm_index in a standalone benchmark.  ~11.4 TSC-cyc/candidate (vs AoS ~84).
static inline uint32_t g3norm_soa32 (struct prime_context *ctx, int16_t bufg[9][SIEVE_B], int base)
{
    const struct g3norm *N = ctx->norm;
    __m512i mu=N->MU512, pv=N->PV512, vbias=_mm512_set1_epi16(ctx->bias16);
    __m512i G[9];
    for ( int j=0;j<9;j++ ) G[j]=g3n_bar512(_mm512_add_epi16(_mm512_loadu_si512((const void*)&bufg[j][base]),vbias),mu,pv);  // reduce mod p
    // g8==0 lanes (deg <= 7 mod p): the vector chain zeroes them to key 0 (bit unset -> FAIL); snapshot
    // the reduced coefficients now and decide those lanes below via the scalar g3norm_index, which
    // relocates them to a deg-8 orbit-mate (the degenerate-bucket fix -- scalar+SoA in lockstep).
    __mmask32 dg8=_mm512_cmpeq_epi16_mask(G[8],_mm512_setzero_si512());
    int16_t dsnap[9][32] __attribute__((aligned(64)));
    if ( dg8 ) for ( int j=0;j<9;j++ ) _mm512_store_si512((void*)dsnap[j],G[j]);
    __m512i cfix=_mm512_permutexvar_epi16(G[8],N->CFIXV);                                  // step1: g8 -> {1,nu}
    for ( int j=0;j<9;j++ ) G[j]=g3n_bar512(_mm512_mullo_epi16(G[j],cfix),mu,pv);
    __mmask32 g8c=_mm512_cmpneq_epi16_mask(G[8],_mm512_set1_epi16(1));                     // g8c = (g8 != 1) post-step1
    __m512i inv8=_mm512_mask_blend_epi16(g8c,_mm512_set1_epi16((short)N->INV8[0]),_mm512_set1_epi16((short)N->INV8[1]));
    __m512i t=g3n_bar512(_mm512_mullo_epi16(G[7],inv8),mu,pv);
    __m512i a=g3n_bar512(_mm512_sub_epi16(pv,t),mu,pv);                                    // step2: a = -g7/(8 g8)
    for ( int k=0;k<8;k++ ) for ( int i=7;i>=k;i-- )                                       // Horner Taylor-shift -> g7=0
        G[i]=g3n_bar512(_mm512_add_epi16(G[i],_mm512_mullo_epi16(a,G[i+1])),mu,pv);
    __m512i g6idx=G[6];                                                                    // snapshot g6 before scaling g[6]
    for ( int i=0;i<9;i++ ){ __m512i sc=_mm512_permutexvar_epi16(g6idx,N->APOWT[i]); G[i]=g3n_bar512(_mm512_mullo_epi16(G[i],sc),mu,pv); }  // step3: g6 -> {0,1,nu}
    __m512i half=_mm512_set1_epi16((short)N->HALF), zero=_mm512_setzero_si512();           // step4: x->-x
    __mmask32 gt5=_mm512_cmpgt_epu16_mask(G[5],half), z5=_mm512_cmpeq_epi16_mask(G[5],zero);
    __mmask32 gt3=_mm512_cmpgt_epu16_mask(G[3],half), z3=_mm512_cmpeq_epi16_mask(G[3],zero);
    __mmask32 gt1=_mm512_cmpgt_epu16_mask(G[1],half);
    __mmask32 flip=gt5 | (z5 & gt3) | (z5 & z3 & gt1);
    G[1]=g3n_bar512(_mm512_mask_sub_epi16(G[1],flip,pv,G[1]),mu,pv);
    G[3]=g3n_bar512(_mm512_mask_sub_epi16(G[3],flip,pv,G[3]),mu,pv);
    G[5]=g3n_bar512(_mm512_mask_sub_epi16(G[5],flip,pv,G[5]),mu,pv);
    __mmask32 g6nz=_mm512_cmpneq_epi16_mask(G[6],zero), g6nu=_mm512_cmpeq_epi16_mask(G[6],_mm512_set1_epi16((short)N->NU));
    __m512i g6val=_mm512_maskz_set1_epi16(g6nz,1); g6val=_mm512_mask_add_epi16(g6val,g6nu,g6val,_mm512_set1_epi16(1));
    __m512i g8cv=_mm512_maskz_set1_epi16(g8c,1);
    __m512i RAD[9]; for ( int i=0;i<9;i++ ) RAD[i]=_mm512_set1_epi32((int)N->RADIX[i]);
    const uint32_t *bm32=(const uint32_t*)ctx->normb;                                      // step5+6: pack 32-bit index, gather/test
    uint32_t pass=0;
    for ( int half2=0; half2<2; half2++ ) {
        __m512i idx=_mm512_setzero_si512();
        for ( int i=0;i<6;i++ ){
            __m512i gi=half2?_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(G[i],1)):_mm512_cvtepu16_epi32(_mm512_castsi512_si256(G[i]));
            idx=_mm512_add_epi32(idx,_mm512_mullo_epi32(gi,RAD[i]));
        }
        __m512i g6h=half2?_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(g6val,1)):_mm512_cvtepu16_epi32(_mm512_castsi512_si256(g6val));
        idx=_mm512_add_epi32(idx,_mm512_mullo_epi32(g6h,RAD[6]));
        __m512i g8h=half2?_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(g8cv,1)):_mm512_cvtepu16_epi32(_mm512_castsi512_si256(g8cv));
        idx=_mm512_add_epi32(idx,_mm512_mullo_epi32(g8h,RAD[8]));
        __m512i widx=_mm512_srli_epi32(idx,5);
        __m512i word=_mm512_i32gather_epi32(widx,(const int*)bm32,4);
        __m512i one=_mm512_set1_epi32(1), v31=_mm512_set1_epi32(31);
        __mmask16 hh=_mm512_test_epi32_mask(word,_mm512_sllv_epi32(one,_mm512_and_si512(idx,v31)));
        pass |= (uint32_t)hh << (half2*16);
    }
    if ( dg8 ) {   // degenerate lanes: scalar relocation + bitmap test (vector verdict for them is FAIL)
        uint32_t m=dg8; pass &= ~m;
        while ( m ) { int L=__builtin_ctz(m); m&=m-1;
            uint32_t gm[9]; for ( int j=0;j<9;j++ ) gm[j]=(uint32_t)(uint16_t)dsnap[j][L];
            uint64_t z=g3norm_index(N,gm);
            if ( ctx->normb[z>>6] & bitmap_mask_tab[z&0x3f] ) pass |= 1u<<L;
        }
    }
    return pass;
}

// Plan-time raw-vs-normalized p=11 bitmap probe.  The two representations pass the IDENTICAL
// candidate set (the normalized bitmap is an exact cover of S_11), so the choice is purely a
// throughput question whose answer depends on the memory system at the configured thread count:
// the 281 MB raw bitmap is a DRAM-latency gather per candidate (cheap when the OOO window hides
// it, expensive under high-thread contention), while the ~660 KB normalized bitmap is L2-resident
// but pays the SoA normalize arithmetic.  Probe both with the production instruction mix (the
// simd_sieve_flush first-prime block and the real g3norm_soa32) on synthetic candidates over
// garbage-filled bitmaps of the real sizes (timing depends on size, not contents), all threads
// hammering concurrently as in the scan.  Returns nonzero if normalized is faster.
static int probe_raw_vs_norm11 (int threads, uint64_t mtot)
{
    uint32_t p = 11;
    double t0 = get_time ();
    uint64_t rawbits = 1; for ( int j = 0 ; j < 9 ; j++ ) rawbits *= p;
    uint64_t *rawb = bm_alloc (rawbits);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for ( long w = 0 ; w < (long)(rawbits/64) ; w++ ) { uint64_t x = 0x9E3779B97F4A7C15ull*(w+1); x ^= x >> 29; rawb[w] = x; }
    static struct prime_context pctx;    // only norm/normb/bias16 are read by g3norm_soa32
    pctx.p = p;
    pctx.norm = aligned_alloc (64, sizeof (struct g3norm)); g3norm_setup (pctx.norm, p);
    pctx.normb = bm_alloc (pctx.norm->nbits);
    for ( long w = 0 ; w < (long)(pctx.norm->nbits/64) ; w++ ) { uint64_t x = 0xD1B54A32D192ED03ull*(w+1); x ^= x >> 31; pctx.normb[w] = x; }
    pctx.bias16 = (int16_t)(p * ((2*mtot)/p + 1));
    uint32_t recip16 = 65536u / p;
    double tns[2]; uint64_t sink = 0;
    for ( int side = 0 ; side < 2 ; side++ ) {
        uint64_t cands = 0; double w0 = get_time ();
        #pragma omp parallel num_threads(threads) reduction(+:cands,sink)
        {
            int16_t (*bufg)[SIEVE_B] = aligned_alloc (64, 9*sizeof(*bufg));
            uint64_t rng = 0xA0761D6478BD642Full * (omp_get_thread_num()*2+3);
            for ( int j = 0 ; j < 9 ; j++ ) for ( int i = 0 ; i < SIEVE_B ; i++ ) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                bufg[j][i] = (int16_t)((int64_t)(rng % (4*mtot+1)) - (int64_t)2*mtot);
            }
            int rrow = 0;
            while ( get_time () - w0 < 0.05 ) {
                for ( int base = 0 ; base + 32 <= SIEVE_B ; base += 32 ) {
                    // FRESHNESS (the ada lesson): refresh one rotating coefficient row for this
                    // chunk's 32 lanes so every pass produces genuinely new bitmap indices.  The
                    // original loop re-tested near-identical candidates each pass, so the raw
                    // side's "random" gathers degenerated into cache hits (8.4 thread-ns at 512t
                    // = an impossible 61 G gathers/s against a 281 MB bitmap) and the probe chose
                    // RAW on a box where the normalized plan measures 17% faster end-to-end.
                    // One row (~1 rng op per candidate, identical on both sides) fully
                    // re-randomizes the base-p index while keeping the production instruction mix.
                    { int j = rrow; if ( ++rrow == 9 ) rrow = 0;
                      for ( int l = 0 ; l < 32 ; l++ ) {
                          rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                          bufg[j][base+l] = (int16_t)((int64_t)(rng % (4*mtot+1)) - (int64_t)2*mtot);
                      } }
                    if ( side == 0 ) {   // the production first-prime raw test (simd_sieve_flush block)
                        __m512i vp16 = _mm512_set1_epi16 ((short)p);
                        __m512i vminv16 = _mm512_set1_epi16 ((short)recip16);
                        __m512i vbias16 = _mm512_set1_epi16 (pctx.bias16);
                        __m512i vp32 = _mm512_set1_epi32 ((int)p);
                        __m512i zlo = _mm512_setzero_si512 (), zhi = _mm512_setzero_si512 ();
                        for ( int j = 8 ; j >= 0 ; j-- ) {
                            __m512i a = _mm512_add_epi16 (_mm512_loadu_si512 ((const void*)&bufg[j][base]), vbias16);
                            __m512i q = _mm512_mulhi_epu16 (a, vminv16);
                            __m512i rr = _mm512_sub_epi16 (a, _mm512_mullo_epi16 (q, vp16));
                            rr = _mm512_mask_sub_epi16 (rr, _mm512_cmpge_epu16_mask (rr, vp16), rr, vp16);
                            __m512i rlo = _mm512_cvtepi16_epi32 (_mm512_castsi512_si256 (rr));
                            __m512i rhi = _mm512_cvtepi16_epi32 (_mm512_extracti64x4_epi64 (rr, 1));
                            zlo = _mm512_add_epi32 (_mm512_mullo_epi32 (zlo, vp32), rlo);
                            zhi = _mm512_add_epi32 (_mm512_mullo_epi32 (zhi, vp32), rhi);
                        }
                        __m512i widx_lo = _mm512_srli_epi32 (zlo, 5), widx_hi = _mm512_srli_epi32 (zhi, 5);
                        __m512i word_lo = _mm512_mask_i32gather_epi32 (_mm512_setzero_si512 (), 0xFFFF, widx_lo, (const int*)rawb, 4);
                        __m512i word_hi = _mm512_mask_i32gather_epi32 (_mm512_setzero_si512 (), 0xFFFF, widx_hi, (const int*)rawb, 4);
                        __m512i one = _mm512_set1_epi32 (1), v31 = _mm512_set1_epi32 (31);
                        __mmask16 hlo = _mm512_test_epi32_mask (word_lo, _mm512_sllv_epi32 (one, _mm512_and_si512 (zlo, v31)));
                        __mmask16 hhi = _mm512_test_epi32_mask (word_hi, _mm512_sllv_epi32 (one, _mm512_and_si512 (zhi, v31)));
                        sink += (uint32_t)hlo | ((uint32_t)hhi << 16);
                    } else {
                        sink += g3norm_soa32 (&pctx, bufg, base);
                    }
                    cands += 32;
                }
            }
            free (bufg);
        }
        tns[side] = (get_time () - w0) * 1e9 * threads / (double)cands;
    }
    free (rawb); free (pctx.norm); free (pctx.normb); pctx.norm = 0; pctx.normb = 0;
    int use_norm = tns[1] < tns[0];
    fprintf (stderr, "Probe (p=11 bitmap, %d threads, %.2fs): raw %.1f thread-ns/cand, normalized %.1f -> %s\n",
             threads, get_time () - t0, tns[0], tns[1], use_norm ? "NORMALIZED" : "RAW");
    (void)sink;
    return use_norm;
}

// Tail-profile counters: PER-THREAD, merged once per thread at scan end.  These were
// global __atomic_fetch_adds on two shared cache lines, firing per tail entrant -- a
// 512-thread serialization point measured as a >4x slowdown on a 1.66e9-entrant ada run
// (--norm-sieve 11: manual mode drops the auto norm-17, multiplying tail entrants 2750x).
struct tailprof { uint64_t entr, norm, exact_n, st_i, st_ii, st_iii, hw, fl, fln, pr, ch, pb, pv; };
static struct tailprof g_tp;                 // merged totals (read by the report)
static __thread struct tailprof t_tp;        // hot-path counters, uncontended
static uint64_t g_tp_dumped;                 // once-only sample dump gate (rare: stays atomic)
static void tailprof_merge (void)            // call under a critical section, once per thread
{
    g_tp.entr += t_tp.entr; g_tp.norm += t_tp.norm; g_tp.exact_n += t_tp.exact_n;
    g_tp.st_i += t_tp.st_i; g_tp.st_ii += t_tp.st_ii; g_tp.st_iii += t_tp.st_iii;
    g_tp.hw += t_tp.hw; g_tp.fl += t_tp.fl; g_tp.fln += t_tp.fln;
    g_tp.pr += t_tp.pr; g_tp.ch += t_tp.ch; g_tp.pb += t_tp.pb; g_tp.pv += t_tp.pv;
    memset (&t_tp, 0, sizeof(t_tp));
}
// Stages (i)-(iii) + emit of the scalar tail: the EXACT point-count battery over
// all test primes (full triples and trace pairs) and the match emission.  Factored
// out of scalar_tail_emit so the Hasse-Witt tail prefilter (below) can defer it.
// fails is the number of primes scalar_tail_emit already counted bad, and with --allow-k
// badp[i] marks those records (badp is only read when g_allowk is nonzero).
static inline void scalar_tail_exact (int64_t g[16], int k,
                                      int e, int nn, int n,
                                      int have_target, int target_k, int target_d, const int64_t *target,
                                      mpz_t *F, mpz_t *H, mpz_t D, int *matches, int *foundit, int show_counts,
                                      int fails, uint8_t *badp)
{
    int i;
    t_tp.exact_n++;
    uint64_t tpe = __builtin_ia32_rdtsc ();
    int64_t f[16]; for ( int j = 0 ; j < 9 ; j++ ) f[j] = (g[j] - h2s[k][j])/4;
    for ( int j = 9 ; j < 16 ; j++ ) f[j] = 0;
    // (i) N1 window. Track the candidate admissible index per prime for the a1 family (admidx) and,
    // under --twist, the -a1 family (admidm; index nadm + b1+Bwin) -- a prime is bad only when BOTH
    // are out of window / mismatch.  badp prevents counting a bad prime twice across stages (and in
    // the smoothness test below): a curve bad at one prime must use one of the k allowances, not two.
    int admidx[MAXFACTORS], admidm[MAXFACTORS];
    if ( getenv("G3_TAILPROF") && ! __atomic_fetch_add (&g_tp_dumped, 1, __ATOMIC_RELAXED) ) {
        fprintf (stderr, "TailprofSample: k=%d g=[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld]\n", k,
                 g[0],g[1],g[2],g[3],g[4],g[5],g[6],g[7],g[8]);
    }
    for ( i = e ; i < nn ; i++ ) {
        struct prime_context *ctx = recs+i;
        if ( ctx->normb ) continue;             // handled by the normalized-bitmap test above
        t_tp.pv++;
        uint32_t gmod[16]; for ( int j = 0 ; j < 9 ; j++ ) gmod[j] = b32_red_si (g[j], ctx->p, ctx->pinv);
        int pts = fastcount (gmod, ctx->p, ctx->pows, ctx->ys);
        int b1p = pts - (int)(ctx->p+1) - ctx->a[0], b1m = pts - (int)(ctx->p+1) + ctx->a[0];
        admidx[i-e] = ( ctx->b1f != B1FREE ? b1p == ctx->b1f : (b1p >= -ctx->Bwin && b1p <= ctx->Bwin) ) ? b1p + ctx->Bwin : -1;
        admidm[i-e] = ( g_twist && ( ctx->b1f != B1FREE ? b1m == -ctx->b1f : (b1m >= -ctx->Bwin && b1m <= ctx->Bwin) ) ) ? ctx->nadm + b1m + ctx->Bwin : -1;
        if ( admidx[i-e] < 0 && admidm[i-e] < 0 ) {
            if ( ++fails > g_allowk ) return;
            badp[i] = 1;
        }
    }
    t_tp.st_i += __builtin_ia32_rdtsc () - tpe; tpe = __builtin_ia32_rdtsc ();
    // (ii) N2 at the full-triple point-count primes -- kill any family whose N2 mismatches.
    for ( i = e ; i < n ; i++ ) {
        struct prime_context *ctx = recs+i;
        if ( ctx->a1only || ctx->normb ) continue;
        if ( g_allowk && badp[i] ) continue;   // prime already counted bad
        uint32_t gmod[16]; for ( int j = 0 ; j < 9 ; j++ ) gmod[j] = b32_red_si (g[j], ctx->p, ctx->pinv);
        int N2 = fastcount_d2 (gmod, ctx->p, ctx->pinv, ctx->ys2);
        if ( admidx[i-e] >= 0 && N2 != ctx->adm_N2[admidx[i-e]] ) admidx[i-e] = -1;
        if ( admidm[i-e] >= 0 && N2 != ctx->adm_N2[admidm[i-e]] ) admidm[i-e] = -1;
        if ( admidx[i-e] < 0 && admidm[i-e] < 0 ) {
            if ( ++fails > g_allowk ) return;
            badp[i] = 1;
        }
    }
    t_tp.st_ii += __builtin_ia32_rdtsc () - tpe; tpe = __builtin_ia32_rdtsc ();
    // (iii) N3 at the full-triple point-count primes -- pass iff some surviving family matches N3.
    for ( i = e ; i < n ; i++ ) {
        struct prime_context *ctx = recs+i;
        if ( ctx->a1only || ctx->normb ) continue;
        if ( g_allowk && badp[i] ) continue;
        uint32_t gmod[16]; for ( int j = 0 ; j < 9 ; j++ ) gmod[j] = b32_red_si (g[j], ctx->p, ctx->pinv);
        int N3 = fastcount_d3 (gmod, ctx->p, ctx->pinv, ctx->u3, ctx->v3, ctx->ys3, ctx->ys);
        int ok = ( admidx[i-e] >= 0 && N3 == ctx->adm_N3[admidx[i-e]] ) || ( admidm[i-e] >= 0 && N3 == ctx->adm_N3[admidm[i-e]] );
        if ( ! ok ) { if ( ++fails > g_allowk ) return; badp[i] = 1; }
    }
    t_tp.st_iii += __builtin_ia32_rdtsc () - tpe;
    int df; for ( df = 8 ; df >= 0 && !f[df] ; df-- );
    #pragma omp critical(match)
    {
        // Equal point counts do not make the reduction smooth, so check smoothness at the point-count
        // primes (the CRT, bitmap and normalized-bitmap primes only admit smooth models): for odd p the
        // model is smooth at p iff p does not divide its discriminant.  F, H and D are shared, hence
        // inside the critical section, which only the few candidates that passed every count test reach.
        for ( int j = 0 ; j <= df ; j++ ) mpz_set_si(F[j],f[j]);
        for ( int j = 0 ; j <= dhs[k] ; j++ ) mpz_set_si(H[j],hs[k][j]);
        mpz_hyperelliptic_curve_discriminant (D, F, df, H, dhs[k], 0); mpz_abs(D,D);
        int ok = 1;
        for ( i = e ; i < nn && ok ; i++ )
            if ( ! recs[i].normb && !(g_allowk && badp[i]) && mpz_divisible_ui_p (D, recs[i].p) && ++fails > g_allowk ) ok = 0;
        if ( ok ) {
            if ( have_target && k == target_k && df == target_d && memcmp(f,target,(df+1)*sizeof(f[0])) == 0 ) (*foundit)++;
            if ( ! g_estimate && ! g_scanprobe ) {   // timing probes count the match but emit nothing
                // Output "<|disc|>:[[f],[h]]": |disc|, then the coeffs.
                gmp_fprintf(g_outf,"%Zd:",D);
                { char cbuf[4096]; i_hyperelliptic_curve_sprint_coeffs(cbuf,f,df,hs[k],dhs[k]); fputs(cbuf,g_outf); fputc('\n',g_outf); }   // "[[f0,..],[h0,..]]\n" -- trailing zeros already omitted
                fflush(g_outf);
            }
            (*matches)++;
            if ( show_counts ) fprintf (stderr,"\r%d%s", *matches, *foundit?"*":"");
        }
    }
}

// ---- Hasse-Witt scan-tail prefilter (G3_HWTAIL, default on when --allow-k is 0) ----
// Post-sieve candidates are buffered 32 deep per thread and tested, per eligible
// full-triple battery prime (11 <= p <= G3JAC_MAXP, not a norm-sieve prime), by the
// batched Hasse-Witt (c1,c2,c3) mod-p filter of g3hw_simd.h -- NO point counting:
// b1 is pinned mod p by the c1 residue (see g3hw_pass_c1).  The test is
// necessary for L_A | L_X at p for a model smooth at p, so with allow-k = 0 a failing
// candidate would also fail the exact battery or the smoothness test: survivors (~8 p^{-2.5} per prime for random candidates)
// are handed to scalar_tail_exact unchanged -- the emitted stream is identical.
// (allow-k > 0 configs bypass the prefilter: its per-prime verdicts cannot be
// budgeted against the fail count without running the exact stages anyway.)
// Pre-build guard for a streamed generator: the SCAN needs a per-thread orbit buffer of
// 16*5*p(p-1)^2(p+1) bytes (1.1 GB at p=61, 2.2 GB at 73, 5.0 GB at 89).  Check BEFORE
// spending hours on the reps build, and again at scan start (belt and braces).
// G3_STREAM_MEM_CAP (GB, default 96) overrides.  Returns 0 and prints guidance on overflow.
static int stream_mem_ok (uint32_t p, int threads)
{
    double memgb = 16.0*5*(double)p*(p-1)*(p-1)*(p+1) * threads / (1024.0*1024.0*1024.0);
    double cap = 0.8 * (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE) / (1024.0*1024.0*1024.0);
    if ( cap < 8 ) cap = 8;   // sysconf-failure fallback; G3_STREAM_MEM_CAP overrides either way
    { char *mc = getenv ("G3_STREAM_MEM_CAP"); if ( mc && atof (mc) > 0 ) cap = atof (mc); }
    if ( memgb <= cap ) return 1;
    fprintf (stderr, "Error: streamed p=%u needs %.1f GB of per-thread scan orbit buffers (%d threads);\n"
                     "exceeds G3_STREAM_MEM_CAP=%.0f GB. Use fewer --threads or raise the cap.\n", p, memgb, threads, cap);
    return 0;
}

static int g_hwtail = 0;
static int g_hwtail_idx[MAXFACTORS];
static int g_hwtail_n = 0;
static g3jac_fp g_hwtail_fp[MAXFACTORS];

struct hwtail_state {
    int n, inited;
    int64_t g[G3HW_B][16]; int8_t k[G3HW_B];
    int e, nn, nf, have_target, target_k, target_d, show_counts;
    const int64_t *target; mpz_t *F, *H; mpz_ptr D; int *matches, *foundit;
};
static __thread struct hwtail_state g_hwt;

static void hwtail_flush (void)
{
    uint64_t tpf = __builtin_ia32_rdtsc ();
    t_tp.fl++;
    t_tp.fln += g_hwt.n;
    uint32_t alive = (g_hwt.n == 32) ? 0xffffffffu : ((1u << g_hwt.n) - 1);
    for ( int t = 0 ; t < g_hwtail_n && alive ; t++ ) {
        struct prime_context *ctx = recs + g_hwtail_idx[t];
        g3hw_batch B;
        g3hw_batch_init (&B, &g_hwtail_fp[t], ctx->a[0], ctx->a[1], g_twist, ctx->Bwin, ctx->b1f == B1FREE ? G3HW_B1FREE : ctx->b1f);
        B.tailmode = 1;
        uint32_t m = alive;
        while ( m ) {
            int f = __builtin_ctz (m); m &= m - 1;
            uint32_t gmod[9];
            for ( int j = 0 ; j < 9 ; j++ ) gmod[j] = b32_red_si (g_hwt.g[f][j], ctx->p, ctx->pinv);
            g3hw_batch_add (&B, gmod, 0, (uint32_t)f);
        }
        int na = B.n;
        t_tp.pr++;
        uint64_t tch = __builtin_ia32_rdtsc ();
        uint32_t pass = g3hw_batch_flush (&B);
        t_tp.ch += __builtin_ia32_rdtsc () - tch;
        t_tp.pb += (uint64_t)__builtin_popcount (pass & ((na==32)?0xffffffffu:((1u<<na)-1)));
        for ( int s2 = 0 ; s2 < na ; s2++ )
            if ( ! (pass >> s2 & 1) ) alive &= ~(1u << B.extra[s2]);
    }
    while ( alive ) {
        int f = __builtin_ctz (alive); alive &= alive - 1;
        scalar_tail_exact (g_hwt.g[f], g_hwt.k[f], g_hwt.e, g_hwt.nn, g_hwt.nf,
                           g_hwt.have_target, g_hwt.target_k, g_hwt.target_d, g_hwt.target,
                           g_hwt.F, g_hwt.H, g_hwt.D, g_hwt.matches, g_hwt.foundit, g_hwt.show_counts,
                           0, 0);   // the prefilter runs only with --allow-k 0, so no prime was counted bad
    }
    g_hwt.n = 0;
    t_tp.hw += __builtin_ia32_rdtsc () - tpf;
}

static void hwtail_drain (void) { if ( g_hwt.n ) hwtail_flush (); }

static long g_height = LONG_MAX;   // the height bound: emitted models have |f_i| <= g_height

static inline void scalar_tail_emit (int64_t g[16], int k, int dedup, int i_start,
                                     int e, int nn, int n,
                                     int have_target, int target_k, int target_d, const int64_t *target,
                                     mpz_t *F, mpz_t *H, mpz_t D, int *matches, int *foundit, int show_counts)
{
    int i, fails = 0;
    uint8_t badp[MAXFACTORS];   // with --allow-k, the records already counted bad (see scalar_tail_exact)
    if ( g_allowk ) memset (badp, 0, sizeof(badp));
    t_tp.entr++;
    uint64_t tp0 = __builtin_ia32_rdtsc ();
    // Normalized-bitmap sieve primes (13<=p<=23) FIRST: one lookup tests the full (N1,N2,N3) signature
    // (the enabling cheap filter where the raw p^9 bitmap is infeasible).  Done before the f-reconstruct
    // and canonical-dedup so the ~all-rejected candidates skip that per-candidate overhead.  A miss =
    // this prime is bad (regular allow-k filter; the required first bitmap recs[s] is enforced upstream
    // by the SIMD sieve, so order among the allow-k filters is immaterial to the bad-prime count).
    for ( i = e ; i < n ; i++ ) {
        if ( ! recs[i].normb ) continue;
        struct prime_context *ctx = recs+i;
        uint32_t gmod[9]; for ( int j = 0 ; j < 9 ; j++ ) gmod[j] = b32_red_si (g[j], ctx->p, ctx->pinv);
        if ( ! bm_test (ctx->normb, g3norm_index (ctx->norm, gmod)) ) { if ( ++fails > g_allowk ) return; badp[i] = 1; }
    }
    t_tp.norm += __builtin_ia32_rdtsc () - tp0;
    int64_t f[16]; for ( int j = 0 ; j < 9 ; j++ ) f[j] = (g[j] - h2s[k][j])/4;
    for ( int j = 9 ; j < 16 ; j++ ) f[j] = 0;
    for ( int j = 0 ; j < 9 ; j++ ) if ( f[j] > g_height || f[j] < -g_height ) return;   // the CRT interval may exceed the height
    if ( dedup && ! f_is_canonical (f, k) ) return;   // canonical dedup: drop the non-canonical symmetry image (its partner is emitted)
    for ( i = i_start ; i < e ; i++ ) {
        uint64_t z = b32_red_si (g[8], recs[i].p, recs[i].pinv);
        for ( int j = 7 ; j >= 0 ; j-- ) z = recs[i].p*z + b32_red_si(g[j], recs[i].p, recs[i].pinv);
        if ( ! bm_test (recs[i].b, z) ) { if ( ++fails > g_allowk ) return; }
    }
    if ( g_hwtail ) {   // defer to the batched Hasse-Witt mod-p prefilter (allow-k 0 only)
        if ( ! g_hwt.inited ) {
            g_hwt.inited = 1; g_hwt.e = e; g_hwt.nn = nn; g_hwt.nf = n;
            g_hwt.have_target = have_target; g_hwt.target_k = target_k; g_hwt.target_d = target_d;
            g_hwt.target = target; g_hwt.F = F; g_hwt.H = H; g_hwt.D = D;
            g_hwt.matches = matches; g_hwt.foundit = foundit; g_hwt.show_counts = show_counts;
        }
        memcpy (g_hwt.g[g_hwt.n], g, 16*sizeof(int64_t));
        g_hwt.k[g_hwt.n] = (int8_t)k;
        if ( ++g_hwt.n == G3HW_B ) hwtail_flush ();
        return;
    }
    scalar_tail_exact (g, k, e, nn, n, have_target, target_k, target_d, target, F, H, D, matches, foundit, show_counts,
                       fails, badp);
}



// Batched bitmap-sieve flush with two-stage SIMD funnel -- the g2 structure at 9 coefficients.
// The base-p index reaches 11^9 < 2^32 so it stays 32-bit: widen the 32 residues into two
// 16-lane int32 Horners (one more iteration than g2's 7). Requires AVX-512BW.
static void simd_sieve_flush (int bufn, int16_t bufg[9][SIEVE_B], const int16_t bufk[SIEVE_B],
                              int16_t sufg[9][SUFG_B], int16_t sufk[SUFG_B], int *sufn_ptr,
                              int dedup,
                              int s, int e, int nn, int n, uint64_t m,
                              int have_target, int target_k, int target_d, const int64_t *target,
                              mpz_t *F, mpz_t *H, mpz_t D, int *matches, int *foundit, int show_counts,
                              uint64_t *n_pass1, uint64_t *n_pass2)
{
    (void)m;
    int simd_first  = ( e > s );        // first bitmap prime present?
    int simd_second = ( e > s + 1 ) && !g_allowk;   // ... and a second one to SIMD-test on the survivor batch?
                                                    // (allow-k mode: skip it so the 2nd prime can be an allowed failure -> scalar tail from s+1)
    int tail_no_batch_start = simd_first ? s+1 : s;   // scalar-tail start when not batching
    int tail_after_batch    = (s+2 < e) ? s+2 : e;     // scalar-tail start after batched 2nd-prime test
    int sufn = *sufn_ptr;
    // Normalized-sieve primes batch-filter the survivor mask below (hard mode only; allow-k is handled
    // per-candidate in the scalar tail).  Doing it here -- 32 normalizes feeding one mask update --
    // lets the ~all rejected candidates skip the scalar-tail entry (the g[] setup + f-reconstruct).
    int nsv_idx[MAXFACTORS], nnsv = 0;
    if ( ! g_allowk ) for ( int i = e ; i < n ; i++ ) if ( recs[i].normb ) nsv_idx[nnsv++] = i;

    for ( int base = 0 ; base < bufn ; base += 32 ) {
        int chunk = bufn-base < 32 ? bufn-base : 32;
        int clo = chunk < 16 ? chunk : 16, chi = chunk > 16 ? chunk-16 : 0;
        __mmask16 act_lo = clo >= 16 ? 0xFFFF : (__mmask16)((1u<<clo)-1);
        __mmask16 act_hi = chi >= 16 ? 0xFFFF : (__mmask16)((1u<<chi)-1);
        uint32_t hit;

        // === SIMD test against first bitmap prime ===
        if ( simd_first ) {
            uint32_t p = recs[s].p;
            __m512i vp16 = _mm512_set1_epi16((short)p);
            __m512i vminv16 = _mm512_set1_epi16((short)recs[s].recip16);
            __m512i vbias16 = _mm512_set1_epi16(recs[s].bias16);
            __m512i vp32 = _mm512_set1_epi32((int)p);
            __m512i zlo = _mm512_setzero_si512(), zhi = _mm512_setzero_si512();
            for ( int j = 8 ; j >= 0 ; j-- ) {
                __m512i a = _mm512_add_epi16(_mm512_loadu_si512((const void*)&bufg[j][base]), vbias16);
                __m512i q = _mm512_mulhi_epu16(a, vminv16);
                __m512i rr = _mm512_sub_epi16(a, _mm512_mullo_epi16(q, vp16));
                rr = _mm512_mask_sub_epi16(rr, _mm512_cmpge_epu16_mask(rr, vp16), rr, vp16);
                __m512i rlo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(rr));
                __m512i rhi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(rr,1));
                zlo = _mm512_add_epi32(_mm512_mullo_epi32(zlo, vp32), rlo);
                zhi = _mm512_add_epi32(_mm512_mullo_epi32(zhi, vp32), rhi);
            }
            __m512i widx_lo = _mm512_srli_epi32(zlo, 5), widx_hi = _mm512_srli_epi32(zhi, 5);
            __m512i word_lo = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), act_lo, widx_lo, (const int*)recs[s].b, 4);
            __m512i word_hi = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), act_hi, widx_hi, (const int*)recs[s].b, 4);
            __m512i one = _mm512_set1_epi32(1), v31 = _mm512_set1_epi32(31);
            __mmask16 hlo = _mm512_mask_test_epi32_mask(act_lo, word_lo, _mm512_sllv_epi32(one, _mm512_and_si512(zlo, v31)));
            __mmask16 hhi = _mm512_mask_test_epi32_mask(act_hi, word_hi, _mm512_sllv_epi32(one, _mm512_and_si512(zhi, v31)));
            hit = (uint32_t)hlo | ((uint32_t)hhi << 16);
            *n_pass1 += __builtin_popcount(hit);
        } else {
            hit = (uint32_t)act_lo | ((uint32_t)act_hi << 16);   // no bitmap primes: all reach the point counts
        }

        // === batch normalized-bitmap sieve: 32-lane SoA normalize+test, AND into the mask ===
        // Every norm prime is tested 32-wide here (scalar_tail_emit re-tests them per survivor).
        // The norm-sieve is memory-gather-bound, not normalize-bound (the SoA arithmetic overlaps
        // in the gather's shadow).
        if ( nnsv && hit ) {   // dead-chunk guard: skip the SoA normalize when the raw 1st prime already killed all 32 lanes
            uint32_t keep = hit;
            for ( int t = 0 ; t < nnsv && keep ; t++ )   // stop once the mask empties (each norm prime only removes bits)
                keep &= g3norm_soa32 (recs + nsv_idx[t], bufg, base);
            if ( ! simd_first ) *n_pass1 += __builtin_popcount(keep);   // report: norm-sieve survivors (no raw 1st prime)
            hit = keep;
        }

        if ( g_norm_only ) continue;   // profiling: skip the scalar tail to isolate the norm-batch cost
        if ( ! simd_second ) {
            // No second bitmap prime to batch -- scalar tail per first-prime survivor.
            while ( hit ) {
                int L = base + __builtin_ctz(hit); hit &= hit-1;
                int64_t g[16] = {0}; int k = bufk[L];   // per-lane h-model index (decoupled from position alignment)
                for ( int j = 0 ; j < 9 ; j++ ) g[j] = bufg[j][L];
                scalar_tail_emit (g, k, dedup, tail_no_batch_start,
                                  e, nn, n, have_target, target_k, target_d, target,
                                  F, H, D, matches, foundit, show_counts);
            }
        } else {
            // Append first-prime survivors to the survivor buffer.
            while ( hit ) {
                int L = base + __builtin_ctz(hit); hit &= hit-1;
                for ( int j = 0 ; j < 9 ; j++ ) sufg[j][sufn] = bufg[j][L];
                sufk[sufn] = bufk[L];
                sufn++;
            }

            // Burst-drain once sufn crosses the high-water mark, 32 at a time.
            if ( sufn < SUFG_HWM ) continue;
            while ( sufn >= 32 ) {
                uint32_t hit2;
                uint32_t p2 = recs[s+1].p;
                __m512i vp16 = _mm512_set1_epi16((short)p2);
                __m512i vminv16 = _mm512_set1_epi16((short)recs[s+1].recip16);
                __m512i vbias16 = _mm512_set1_epi16(recs[s+1].bias16);
                __m512i vp32 = _mm512_set1_epi32((int)p2);
                __m512i zlo = _mm512_setzero_si512(), zhi = _mm512_setzero_si512();
                for ( int j = 8 ; j >= 0 ; j-- ) {
                    __m512i a = _mm512_add_epi16(_mm512_loadu_si512((const void*)&sufg[j][0]), vbias16);
                    __m512i q = _mm512_mulhi_epu16(a, vminv16);
                    __m512i rr = _mm512_sub_epi16(a, _mm512_mullo_epi16(q, vp16));
                    rr = _mm512_mask_sub_epi16(rr, _mm512_cmpge_epu16_mask(rr, vp16), rr, vp16);
                    __m512i rlo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(rr));
                    __m512i rhi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(rr,1));
                    zlo = _mm512_add_epi32(_mm512_mullo_epi32(zlo, vp32), rlo);
                    zhi = _mm512_add_epi32(_mm512_mullo_epi32(zhi, vp32), rhi);
                }
                __m512i widx_lo = _mm512_srli_epi32(zlo, 5), widx_hi = _mm512_srli_epi32(zhi, 5);
                __m512i word_lo = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), 0xFFFF, widx_lo, (const int*)recs[s+1].b, 4);
                __m512i word_hi = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), 0xFFFF, widx_hi, (const int*)recs[s+1].b, 4);
                __m512i one = _mm512_set1_epi32(1), v31 = _mm512_set1_epi32(31);
                __mmask16 hlo = _mm512_mask_test_epi32_mask(0xFFFF, word_lo, _mm512_sllv_epi32(one, _mm512_and_si512(zlo, v31)));
                __mmask16 hhi = _mm512_mask_test_epi32_mask(0xFFFF, word_hi, _mm512_sllv_epi32(one, _mm512_and_si512(zhi, v31)));
                hit2 = (uint32_t)hlo | ((uint32_t)hhi << 16);
                *n_pass2 += __builtin_popcount(hit2);

                // Scalar tail for survivors of the SIMD second-prime test (starts at s+2).
                while ( hit2 ) {
                    int L = __builtin_ctz(hit2); hit2 &= hit2-1;
                    int64_t g[16] = {0}; int k = sufk[L];
                    for ( int j = 0 ; j < 9 ; j++ ) g[j] = sufg[j][L];
                    scalar_tail_emit (g, k, dedup, tail_after_batch,
                                      e, nn, n, have_target, target_k, target_d, target,
                                      F, H, D, matches, foundit, show_counts);
                }

                // Compact the carry-over (sufg[*][32..sufn-1] -> sufg[*][0..sufn-33]).
                sufn -= 32;
                if ( sufn ) {
                    for ( int j = 0 ; j < 9 ; j++ ) memmove(&sufg[j][0], &sufg[j][32], sufn * sizeof(int16_t));
                    memmove(&sufk[0], &sufk[32], sufn * sizeof(int16_t));
                }
            }
        }
    }
    *sufn_ptr = sufn;
}

// Drain any leftover survivors at end-of-scan (scalar second-prime test, then tail from s+2).
// Only called when sufn > 0, which only happens in the simd_second path (e > s+1).
static void drain_survivors (int16_t sufg[9][SUFG_B], int16_t sufk[SUFG_B], int sufn, int dedup,
                             int s, int e, int nn, int n,
                             int have_target, int target_k, int target_d, const int64_t *target,
                             mpz_t *F, mpz_t *H, mpz_t D, int *matches, int *foundit, int show_counts,
                             uint64_t *n_pass2)
{
    int tail_after_drain = (s+2 < e) ? s+2 : e;
    uint32_t p2 = recs[s+1].p;
    uint64_t p2inv = recs[s+1].pinv;
    for ( int L = 0 ; L < sufn ; L++ ) {
        int64_t g[16] = {0}; int k = sufk[L];
        for ( int j = 0 ; j < 9 ; j++ ) g[j] = sufg[j][L];
        uint64_t z = b32_red_si (g[8], p2, p2inv);
        for ( int j = 7 ; j >= 0 ; j-- ) z = p2*z + b32_red_si(g[j], p2, p2inv);
        if ( ! bm_test (recs[s+1].b, z) ) continue;
        (*n_pass2)++;
        scalar_tail_emit (g, k, dedup, tail_after_drain,
                          e, nn, n, have_target, target_k, target_d, target,
                          F, H, D, matches, foundit, show_counts);
    }
}

// ============================ characteristic-2 fold (genus 3) ============================
// The p=2 analogue of g2's fold (g2eulermatch.c), at 9 coefficients.  At p=2 one
// cannot complete the square, so X: y^2+h(x)y=f(x) genuinely depends on (f mod 2, h).  We enumerate
// the SMOOTH (phi=f mod 2, h) models over the 20 h-reps whose char-2 triple (N1,N2,N3) is admissible
// for the target (some b1 in [-Bwin,Bwin], i.e. the A-factor L_A times an elliptic (1+b1 T+2T^2)).
// GF(2^k) for k in {1,2,3}: element = k-bit poly in F_2[w], w primitive; k=2 mod w^2+w+1, k=3 mod
// w^3+w+1.  (The same point-count logic g3_verify.py char2_counts uses; validated there.)
static inline int gf2k_mul (int a, int b, int k)
{
    int p = 0;
    for ( int i = 0 ; i < k ; i++ ) if ( (b>>i)&1 ) p ^= a<<i;   // carryless multiply
    int mod = (k==2) ? 0x7 : 0xB;                                // x^2+x+1 (k=2); x^3+x+1 (k=3); k=1 needs none
    for ( int i = 2*k-2 ; i >= k ; i-- ) if ( (p>>i)&1 ) p ^= mod<<(i-k);
    return p & ((1<<k)-1);
}
static inline int gf2k_inv (int x, int k) { for ( int y = 1 ; y < (1<<k) ; y++ ) if ( gf2k_mul(x,y,k)==1 ) return y; return 0; }
static inline int gf2k_tr  (int x, int k) { int t=x, s=x; for ( int i=1 ; i<k ; i++ ) { t=gf2k_mul(t,t,k); s^=t; } return s&1; }  // Tr_{F_{2^k}/F_2}
static inline int gf2k_evalpoly (const int *c, int deg, int x, int k)
    { int r=0; for ( int i=deg ; i>=0 ; i-- ) r = gf2k_mul(r,x,k) ^ (c[i]&1); return r; }
// #X(F_{2^k}) for y^2+h(x)y=f(x): per x, h(x)=0 -> 1 point (y->y^2 bijective in char 2); else 2 iff
// Tr(f/h^2)=0.  Plus the point(s) at infinity from the leading coeffs (h4,f8), same rule.
static int char3_pointcount (const int f[9], const int h[5], int k)
{
    int q = 1<<k, N = 0;
    for ( int x = 0 ; x < q ; x++ ) {
        int hx = gf2k_evalpoly(h,4,x,k), fx = gf2k_evalpoly(f,8,x,k);
        if ( !hx ) N += 1;
        else { int iv = gf2k_inv(hx,k); if ( gf2k_tr(gf2k_mul(fx,gf2k_mul(iv,iv,k),k),k)==0 ) N += 2; }
    }
    int h4 = h[4]&1, f8 = f[8]&1;
    if ( !h4 ) N += 1;
    else { int iv = gf2k_inv(h4,k); if ( gf2k_tr(gf2k_mul(f8,gf2k_mul(iv,iv,k),k),k)==0 ) N += 2; }
    return N;
}
// Smooth genus-3 reduction at 2 <=> integer discriminant of the {0,1}-lift is odd (a universal poly;
// reduction mod 2 commutes).  degg = deg(4f+h^2); genus 3 needs degg in {7,8}.
static int char3_smooth (const int f[9], const int h[5])
{
    int df=-1, dh=-1;
    for ( int i=8 ; i>=0 ; i-- ) if ( f[i]&1 ) { df=i; break; }
    for ( int i=4 ; i>=0 ; i-- ) if ( h[i]&1 ) { dh=i; break; }
    if ( df < 0 ) return 0;                                      // f==0: y(y+h)=0 reducible
    int degg = df > 2*dh ? df : 2*dh;
    if ( degg < 7 || degg > 8 ) return 0;
    long F[9], H[5];
    for ( int i=0 ; i<9 ; i++ ) F[i] = f[i]&1;
    for ( int i=0 ; i<5 ; i++ ) H[i] = h[i]&1;
    mpz_t D; mpz_init(D);
    i_hyperelliptic_curve_discriminant (D, F, df, H, dh, 0);
    int odd = mpz_odd_p(D) ? 1 : 0;
    mpz_clear(D);
    return odd;
}
// One p=2 fold model: parity vector phi = f mod 2 (9 coeffs) and the h-rep index k.
struct p3model { char phi[9]; int k; };
// Enumerate all smooth (phi,k) models over the 20 hs[] reps whose char-2 (N1,N2,N3) is admissible at
// p=2 (adm_match reuses the odd-prime machinery: adm_N2/adm_N3 indexed by b1, built at p=2, Bwin=2).
// Returns n2.  Order: by k then phi (deterministic).  Caller sizes models[] to <= 20*512.
static int char3_models (struct p3model *models, const int *adm_N2, const int *adm_N3, int Bwin, int a1_2, int b1fix)
{
    int n2 = 0;
    for ( int k = 0 ; k < NMODELS ; k++ ) {
        int h[5]; for ( int j=0 ; j<5 ; j++ ) h[j] = (int)hs[k][j];
        for ( int fb = 0 ; fb < 512 ; fb++ ) {
            int phi[9]; for ( int j=0 ; j<9 ; j++ ) phi[j] = (fb>>j)&1;
            if ( ! char3_smooth(phi,h) ) continue;
            int N1 = char3_pointcount(phi,h,1), N2 = char3_pointcount(phi,h,2), N3 = char3_pointcount(phi,h,3);
            if ( adm_match(N1,N2,N3,2,a1_2,Bwin,adm_N2,adm_N3,b1fix) >= 0 ) {
                if ( models ) { for ( int j=0 ; j<9 ; j++ ) models[n2].phi[j] = (char)phi[j]; models[n2].k = k; }
                n2++;
            }
        }
    }
    return n2;
}
// Build the p=2 admissible (N2,N3) tables for target (a1,a2) into adm_N2/adm_N3 (indexed b1+Bwin,
// Bwin=isqrt4p(2)=2), mirroring the odd-prime construction; returns Bwin.  --twist -a1 family at [nadm+.].
static int char3_build_adm (int a1, int a2, int *adm_N2, int *adm_N3, int twist, int b1fix)
{
    int p = 2, Bwin = isqrt4p(2), nadm = 2*Bwin+1;
    if ( b1fix != B1FREE )   // --E: poison-fill so only the fixed entries can ever match
        for ( int j = 0 ; j < 2*nadm ; j++ ) adm_N2[j] = adm_N3[j] = INT32_MIN;
    for ( int sgn = 0 ; sgn <= (twist?1:0) ; sgn++ ) {
        int A1 = sgn ? -a1 : a1, off = sgn ? nadm : 0;
        for ( int b1 = -Bwin ; b1 <= Bwin ; b1++ ) {
            if ( b1fix != B1FREE && b1 != (sgn ? -b1fix : b1fix) ) continue;
            int c1 = A1 + b1, c2 = a2 + A1*b1 + p, c3 = 2*p*A1 + a2*b1;
            adm_N2[off+b1+Bwin] = p*p + 1 - (c1*c1 - 2*c2);
            adm_N3[off+b1+Bwin] = p*p*p + 1 + c1*c1*c1 - 3*c1*c2 + 3*c3;
        }
    }
    return Bwin;
}

static void usage (FILE *fp, const char *prog)
{
    fprintf (fp,
"Usage: %s <lpoly-file> <height> [options]\n"
"\n"
"  Search for genus-3 hyperelliptic X with Jac(X) ~ A x E (A given by <lpoly-file>),\n"
"  enumerating every model with |f_i| <= <height>.  The program picks the CRT generator\n"
"  and bitmap filter primes itself, and builds each prime's set of models over F_p.\n"
"\n"
"  <lpoly-file>  'p,a1,a2' full triples (p <= 127, ordered by p), then 'p,a1' trace-only pairs\n"
"                (p <= 1000), each prime once.\n"
"                A good-reduction '2,a1,a2' line folds p=2 into the enumeration (odd conductors):\n"
"                mtot = 2*m_odd doubles the reachable height for a n2/20 model-count factor.  The\n"
"                fold finds only covers with GOOD reduction at 2 -- also run with --pskip 2 for\n"
"                the bad-at-2 covers.  n2=0 (no smooth model) auto-skips the fold.\n"
"  <height>      positive integer coefficient bound.\n"
"\n"
"Options:\n"
"  --pskip P[,P..]  ignore these primes' lines (admit covers bad at them)\n"
"  --primes P[,P..] use exactly these primes as the CRT generator set (overrides auto)\n"
"  --norm-sieve P[,P..]  sieve these primes (11<=p<=23) via a normalized bitmap; 11 here\n"
"                        replaces the raw p=11 bitmap (295 MB -> 660 KB, for many-core boxes)\n"
"  --twist          require only |a1| to match (independent per-prime sign on a1;\n"
"                   with --E the family signs flip (a1, a_p(E)) JOINTLY -- one global twist)\n"
"  --E a1,a2,a3,a4,a6  fix the elliptic base's isogeny class: at every constraint prime\n"
"                   the elliptic factor's trace is pinned to a_p(E) (the ~4 sqrt(p)-fold\n"
"                   b1-union collapses to one value; ~4 sqrt(p)x stronger per prime).\n"
"                   Pass an integral (preferably minimal) Weierstrass model, e.g.\n"
"                   --E '[0,1,1,-9,-15]' for 19a1; any curve of the class works (a_p is\n"
"                   isogeny-invariant).  Primes where E is singular are auto-skipped\n"
"                   (every realizing cover is bad there).\n"
"  --threads T      thread count (default: all)\n"
"  --jobs J         split into J jobs (default 1)\n"
"  --jobid I        run job I of J, taken mod J (default 0; job J = job 0)\n"
"  --estimate       plan + brief timing probe to stderr; emit no candidates; exit\n"
"  --no-dedup       emit every symmetry representative (default: one canonical rep)\n"
"  --allow-k K      admit candidates failing at most K non-required test primes (K-bad-prime\n"
"                   search; the first bitmap prime and the CRT generators always apply)\n"
"  --maxcnt X       PER-JOB candidate runaway budget (nmodels*cnt/jobs <= X when set;\n"
"                   the builtin per-position cap also scales by --jobs)\n"
"  --plan-probe K   measure the top-K modeled CRT subsets with real ~4s scan probes and\n"
"                   run the winner (report-only with --estimate; incompatible with --jobs)\n"
"  --cache-dir D    cache the S_p builds (brute lists + streamed reps) in directory D and\n"
"                   reuse them across runs (result-neutral: cached and rebuilt runs are\n"
"                   byte-identical; wins over the G3_SP_CACHE env var)\n"
"  --check '[[f..],[h..]]'  self-check: report whether the given curve is found\n"
"  -o <file>        write candidates to <file> (line-buffered) instead of stdout\n"
"\n"
"  Candidates -> stdout (or -o <file>) as <|disc|>:[[f0,..,f8],[h0,..,h4]], one per line; each is\n"
"  smooth at every prime of the input it was tested at and has |f_i| <= <height>.\n"
"  Diagnostics -> stderr; the last stderr line is 'models=.. wall=..s cyc/model=.. thread-ns/model=..'.\n",
        prog);
}

int main (int argc, char *argv[])
{
    // default to bound threads (NUMA bitmap replicas assume it).  libgomp
    // reads its env in an ELF constructor before main: setenv+re-exec once.
    // Explicit OMP_PROC_BIND wins -- use =false for multi-job runs sharing a box.
    if ( ! getenv("OMP_PROC_BIND") ) {
        setenv("OMP_PROC_BIND", "spread", 1);
        execv("/proc/self/exe", argv);   // on failure: continue unbound
    }
    init_primitive_roots ();
    int64_t target[16];
    int target_k=-1, target_d=-1, have_target=0;
    long target_cnt=-1, ht=-1;
    uint64_t m, cnt;       // m is the CRT modulus, cnt the number of odometer positions
    int n, e, nn, s;
    int verbose = 1;
    int verbose_orbits = getenv("G2_VERBOSE_ORBITS") != 0;
    uint64_t mtot;         // total modulus: 2*m when the p=2 fold is active, else m; the coefficient bound is (mtot-1)/2
    int nmodels = NMODELS; // models generated per odometer position: the 20 h-models, or the n2 fold models
    int have2 = 0, fold_a1 = 0, fold_a2 = 0;   // captured good-reduction 2,a1,a2 line (the p=2 fold input)
    int fold2 = 0, n2 = 0;                     // fold active flag + smooth (f mod 2, h) model count
    struct p3model *p2m = 0;                   // the n2 fold models (phi = f mod 2, h-rep index k)

    init_hmodels ();

    // G3_TEST_COUNTS=n (validation gate 3): print n random deg-7/8 point-count tests per prime
    // in {3,5,7,11,13} as "p:[g0,...,g8]:N1:N2:N3" and exit; cross-check against the prototype's
    // countk() in a /tmp script.
    { char *tc = getenv("G3_TEST_COUNTS");
      if ( tc ) {
          int per = atoi(tc); if ( per <= 0 ) per = 200;
          srand (12345);
          uint32_t ps[5] = {3,5,7,11,13};
          for ( int pi = 0 ; pi < 5 ; pi++ ) {
              uint32_t p = ps[pi]; uint64_t pinv = b32_minv(p);
              char *ys = compute_ys(p,pinv); uint32_t *pows = compute_pows(p,pinv);
              char *ys2 = compute_ys2(p,pinv);
              uint32_t u3,v3; find_irred_cubic(p,&u3,&v3); char *ys3 = compute_ys3(p,pinv,u3,v3);
              for ( int t = 0 ; t < per ; t++ ) {
                  uint32_t g[16] = {0};
                  do { for ( int j = 0 ; j < 9 ; j++ ) g[j] = rand() % p; } while ( !g[8] && !g[7] );
                  int N1 = fastcount(g,p,pows,ys), N2 = fastcount_d2(g,p,pinv,ys2), N3 = fastcount_d3(g,p,pinv,u3,v3,ys3,ys);
                  printf ("%u:[%u,%u,%u,%u,%u,%u,%u,%u,%u]:%d:%d:%d\n", p, g[0],g[1],g[2],g[3],g[4],g[5],g[6],g[7],g[8], N1,N2,N3);
              }
              free(ys); free(pows); free(ys2); free(ys3);
          }
          return 0;
      } }

    // ---- command-line parsing (clean --flag interface) ----
    const char *pskip = NULL, *primes = NULL, *normsieve = NULL, *check = NULL, *ofile = NULL, *cachedir = NULL;
    int twist = 0, estimate = 0, nodedup = 0;
    long t_threads = 0, t_jobs = 1, t_jobid = 0, t_allowk = 0, t_maxcnt = 0, t_pprobe = 0;
    char *endp;
    static struct option opts[] = {
        { "pskip",      required_argument, 0, 'p' },
        { "primes",     required_argument, 0, 'P' },
        { "norm-sieve", required_argument, 0, 'N' },
        { "twist",      no_argument,       0, 't' },
        { "threads",    required_argument, 0, 'T' },
        { "jobs",       required_argument, 0, 'j' },
        { "jobid",      required_argument, 0, 'i' },
        { "estimate",   no_argument,       0, 'e' },
        { "no-dedup",   no_argument,       0, 'n' },
        { "check",      required_argument, 0, 'c' },
        { "E",          required_argument, 0, 'E' },
        { "allow-k",    required_argument, 0, 'k' },
        { "maxcnt",     required_argument, 0, 'M' },
        { "plan-probe", required_argument, 0, 'Q' },
        { "cache-dir",  required_argument, 0, 'C' },
        { "out",        required_argument, 0, 'o' },
        { "help",       no_argument,       0, 'H' },
        { 0, 0, 0, 0 }
    };
    int optc;
    while ( (optc = getopt_long (argc, argv, "o:", opts, NULL)) != -1 ) {
        switch ( optc ) {
            case 'p': pskip = optarg; break;
            case 'P': primes = optarg; break;
            case 'N': normsieve = optarg; break;
            case 't': twist = 1; break;
            case 'o': ofile = optarg; break;
            case 'M': { double v = strtod (optarg, &endp);
                        if ( *endp || v < 1 || v > 9e18 ) { fprintf (stderr, "Error: --maxcnt expects a number in [1, 9e18] (e.g. 1e17).\n"); return 2; }
                        t_maxcnt = (long)v; } break;
            case 'Q': t_pprobe = strtol (optarg, &endp, 10); if ( *endp || t_pprobe < 2 || t_pprobe > 8 ) { fprintf (stderr, "Error: --plan-probe expects a candidate count in [2, 8].\n"); return 2; } break;
            case 'T': t_threads = strtol (optarg, &endp, 10); if ( *endp || t_threads < 0 ) { fprintf (stderr, "Error: --threads expects a non-negative integer.\n"); return 2; } break;
            case 'j': t_jobs = strtol (optarg, &endp, 10); if ( *endp ) { fprintf (stderr, "Error: --jobs expects an integer.\n"); return 2; } break;
            case 'i': t_jobid = strtol (optarg, &endp, 10); if ( *endp ) { fprintf (stderr, "Error: --jobid expects an integer.\n"); return 2; } break;
            case 'e': estimate = 1; break;
            case 'n': nodedup = 1; break;
            case 'c': check = optarg; break;
            case 'C': cachedir = optarg; break;
            case 'E': {
                int rc = ell_parse (&gE, optarg);
                if ( rc == -1 ) { fprintf (stderr, "Error: --E expects the five Weierstrass coefficients 'a1,a2,a3,a4,a6' (e.g. --E '[0,1,1,-9,-15]' for 19a1).\n"); return 2; }
                if ( rc == -2 ) { fprintf (stderr, "Error: --E coefficients must satisfy |a_i| <= 10^5 (pass a minimal model).\n"); return 2; }
                if ( rc == -3 ) { fprintf (stderr, "Error: --E model has discriminant 0 (a singular cubic, not an elliptic curve).\n"); return 2; }
                g_fixE = 1; } break;
            case 'k': t_allowk = strtol (optarg, &endp, 10); if ( *endp || t_allowk < 0 ) { fprintf (stderr, "Error: --allow-k expects a non-negative integer.\n"); return 2; } break;
            case 'H': usage (stdout, argv[0]); return 0;
            default:  usage (stderr, argv[0]); return 2;
        }
    }
    // Positional args: <lpoly-file> <height> (--check is supplementary -- it sets the self-check
    // target curve but the lpoly file is still required to drive the search).
    if ( argc - optind != 2 ) { usage (stderr, argv[0]); return 2; }
    const char *input = argv[optind];
    long height = strtol (argv[optind+1], &endp, 10);
    if ( *endp || height < 1 ) { fprintf (stderr, "Error: <height> must be a positive integer.\n"); return 2; }
    if ( t_jobs < 1 ) { fprintf (stderr, "Error: need --jobs >= 1.\n"); return 2; }
    if ( t_jobid < 0 || t_jobid >= t_jobs ) {
        long oldid = t_jobid; t_jobid %= t_jobs; if ( t_jobid < 0 ) t_jobid += t_jobs;
        fprintf (stderr, "--jobid %ld out of [0,%ld): taken mod --jobs -> job %ld (the N=1..J loop convention; job J wraps to 0)\n", oldid, t_jobs, t_jobid);
    }
    if ( t_pprobe && t_jobs > 1 ) { fprintf (stderr, "Error: --plan-probe is timing-based; a job split's plan must be a pure function of the CLI. Pin --primes for --jobs runs.\n"); return 2; }
    if ( t_pprobe && primes )    { fprintf (stderr, "Error: --plan-probe and --primes are mutually exclusive.\n"); return 2; }
    if ( g_fixE && check ) { fprintf (stderr, "Error: --E and --check cannot be combined (v1).\n"); return 2; }
    if ( g_fixE ) fprintf (stderr, "Fixed elliptic base --E [%ld,%ld,%ld,%ld,%ld]: each constraint prime pins the "
                           "elliptic trace to a_p(E); primes where E is singular are auto-skipped.\n",
                           (long)gE.a[0], (long)gE.a[1], (long)gE.a[2], (long)gE.a[3], (long)gE.a[4]);

    // -o <file>: candidates go to the file (line-buffered) instead of stdout; diagnostics stay on stderr.
    g_outf = stdout;
    if ( ofile ) {
        g_outf = fopen (ofile, "w");
        if ( ! g_outf ) { fprintf (stderr, "Error: cannot open output file %s\n", ofile); return 1; }
        setvbuf (g_outf, NULL, _IOLBF, 0);
    }

    // Height-mode is the only sizing.  Runaway guard (g2 parity): the TOTAL candidate
    // count nmodels*cnt is capped at 1e16 -- a config that can only reach the height
    // by a multi-day over-covering pair (e.g. 1274_1 h25 --pskip 3,5 pre-MAXBRUTEP-61:
    // {17,19} at 10^17 models, ~3.4 days on 512 threads) now fails fast with an
    // actionable error instead of silently starting.
    int heightmode = 1;
    long hbound = height;
    uint128_t maxcnt = 10000000000000000L;   // per-position cnt cap; scaled by --jobs below (per-job budget)
    // --pskip: comma-separated list of primes to exclude ENTIRELY, as in g2.
    char skipset[MAXTESTP+1] = {0};   // indexed by prime value (trace primes reach MAXTESTP)
    if ( pskip ) {
        const char *sp = pskip;
        while ( *sp ) {
            int v = atoi(sp);
            if ( v >= 0 && v <= MAXTESTP ) skipset[v] = 1;
            while ( *sp && *sp != ',' ) sp++;
            if ( *sp == ',' ) sp++;
        }
    }
    g_allowk = (int)t_allowk;   // --allow-k K: K-bad-prime search (<= K failures among the non-required test primes)
    g_norm_only = ( getenv("G3_NORM_ONLY") != 0 );   // profiling-only knob (see simd_sieve_flush)
    g_estimate = estimate;   // --estimate: timing probe + projection, no candidates
    g_twist    = twist;      // --twist: admissible set = a1 family UNION -a1 family
    double probe_secs = 4.0;
    { char *ps = getenv("G3_ESTIMATE_SECS"); if ( ps && atof(ps) > 0 ) probe_secs = atof(ps); }
    int threads = (int)t_threads;
    if ( threads <= 0 ) threads = omp_get_max_threads();
    int jobs = (int)t_jobs;
    int jobid = (int)t_jobid;

    n = MAXFACTORS;

    double start = get_time();

    mpz_t F[9], H[5], D;
    for ( int i = 0 ; i <= 8 ; i++ ) mpz_init(F[i]);
    for ( int i = 0 ; i <= 4 ; i++ ) mpz_init(H[i]);
    mpz_init(D);

    // Self-check target: --check '[[f0,...,f8],[h0,...,h4]]' (supplementary to the lpoly file). h
    // must be a {0,1} vector; if it is the non-representative member of its reversal pair, reverse
    // both f and h (an isomorphism).
    long tf[16] = {0}, th[8] = {0};
    { const char *ts = check;
      if ( ts ) {
          char buf[8192], *sp = buf;
          for ( const char *t = ts ; *t ; t++ ) if ( !isspace(*t) ) *sp++ = *t;
          *sp = '\0';
          int dF, dH;
          if ( i_poly_parse_hyperelliptic_curve (tf, &dF, th, &dH, 8, buf) != 3 ) {
              fprintf (stderr, "Error parsing --check curve (expected genus-3 [[f0,...,f8],[h0,...,h4]]): %s\n", ts); return 2;
          }
          for ( int i = 0 ; i <= dH ; i++ ) if ( th[i] != 0 && th[i] != 1 ) {
              fprintf (stderr, "Error: --check h(x) must have coefficients in {0,1}: %s\n", ts); return 2;
          }
          int v = 0;
          for ( int i = 0 ; i < 5 ; i++ ) if ( i <= dH && th[i] ) v |= 1<<(4-i);
          if ( vtok[v] < 0 ) {     // non-representative h: reverse f (deg 8) and h (deg 4)
              int rv = 0; for ( int i = 0 ; i < 5 ; i++ ) if ( v & (1<<i) ) rv |= 1<<(4-i);
              long t;
              t=tf[0];tf[0]=tf[8];tf[8]=t; t=tf[1];tf[1]=tf[7];tf[7]=t; t=tf[2];tf[2]=tf[6];tf[6]=t; t=tf[3];tf[3]=tf[5];tf[5]=t;
              t=th[0];th[0]=th[4];th[4]=t; t=th[1];th[1]=th[3];th[3]=t;
              v = rv;
              if ( verbose ) fprintf (stderr, "Reversed non-standard h(x); using the standard representative of its x->1/x pair.\n");
          }
          target_k = vtok[v];
          ht = 0;  memset (target, 0, sizeof(target));
          for ( int i = 0 ; i < 9 ; i++ ) {
              target[i] = tf[i];
              if ( target[i] >  ht ) ht = target[i]; else if ( -target[i] > ht ) ht = -target[i];
          }
          for ( target_d = 8 ; target_d >= 0 && !target[target_d] ; target_d-- );
      } }

    {
        nn = -1;   // index of the first trace record; -1 until a trace line is kept (0 is a valid index)
        FILE *fp = fopen (input,"r");
        if ( ! fp ) { fprintf (stderr, "Error opening input file %s\n", input); return 1; }
        int seen_trace = 0;   // the n/nn bookkeeping assumes full-factor lines precede all trace lines
        char seenp[MAXTESTP+1] = {0};   // primes already read (a repeated prime would be used twice)
        int line = 0;
        for ( int i = 0 ; i < n ; i++ ) {
            char buf[1024];
            if ( !fgets(buf,sizeof(buf),fp) ) { n = i; break; }
            line++;
            struct prime_context *ctx = recs+i;
            // A 4-field line "p,a1,a2,a3" would be a degree-3 bad-prime (p|N) local factor; there
            // are no bad-prime generators, so input files list good-prime triples "p,a1,a2" only.
            { unsigned pp; int b1, b2, b3;
              if ( sscanf(buf, "%u,%d,%d,%d", &pp, &b1, &b2, &b3) == 4 ) {
                  buf[strcspn(buf,"\n")] = 0;
                  fprintf (stderr, "Error: 4-field local-factor line %d (\"%s\"): input files must list good-prime triples \"p,a1,a2\" and traces \"p,a1\" only.\n", line, buf);
                  fclose(fp); return 1;
              }
            }
            if ( sscanf(buf, "%u,%d,%d\n", &ctx->p,ctx->a,ctx->a+1) != 3 ) {
                if ( sscanf(buf, "%u,%d\n", &ctx->p,ctx->a) != 2 ) { fprintf (stderr, "Ignoring line %d of file %s: %s", line, input, buf); i--; continue; }
                ctx->a1only = 1;
                seen_trace = 1;
                if ( nn < 0 ) nn = i;
            } else if ( seen_trace ) {
                fprintf (stderr, "Error: 3-field local-factor line %d comes after a 2-field trace line; "
                         "input lines must be sorted with all full factors before the traces: %s", line, buf);
                fclose(fp); return 1;
            }
            // p must be 2 or an odd prime <= MAXTESTP (primitive_roots[p] is 0 exactly for non-primes),
            // given once; checked before skipset[p], which has MAXTESTP+1 entries.
            if ( ctx->p > MAXTESTP || primitive_roots[ctx->p] == 0 ) {
                fprintf (stderr, "Error: line %d of file %s: p=%u is not a prime <= %d: %s", line, input, ctx->p, MAXTESTP, buf);
                fclose(fp); return 1;
            }
            if ( seenp[ctx->p] ) {
                fprintf (stderr, "Error: line %d of file %s: a second line for p=%u: %s", line, input, ctx->p, buf);
                fclose(fp); return 1;
            }
            seenp[ctx->p] = 1;
            if ( ! ctx->a1only && ctx->p > 127 ) {   // the point-count tables of a full factor are built for p <= 127
                fprintf (stderr, "Error: line %d of file %s: a full local factor is only used for p <= 127; give p=%u as a trace \"p,a1\": %s", line, input, ctx->p, buf);
                fclose(fp); return 1;
            }
            if ( skipset[ctx->p] ) { i--; continue; }   // a 2 in --pskip suppresses the p=2 fold (as in g2)
            if ( ctx->p == 2 ) {   // good-reduction 2,a1,a2 line: captured for the p=2 fold (not a CRT/test prime)
                if ( ctx->a1only ) {   // p = 2 is only applied by the fold, which needs the full factor
                    fprintf (stderr, "Error: line %d of file %s: a line for p=2 must give a1 and a2 (p=2 is folded into the enumeration, which needs the full local factor): %s", line, input, buf);
                    fclose(fp); return 1;
                }
                have2 = 1; fold_a1 = ctx->a[0]; fold_a2 = ctx->a[1];
                i--; continue;
            }
            ctx->b1f = B1FREE;
            if ( g_fixE ) {   // --E: pin b1 = -a_p(E); a prime where E is singular is auto-skipped
                int eap;      // (every realizing cover is bad there -- the forced-AGR logic)
                if ( ! ell_ap (&gE, ctx->p, &eap) ) {
                    fprintf (stderr, "--E: the base is singular mod %u -- every realizing cover is bad at %u; "
                             "skipping the prime (as --pskip %u)\n", ctx->p, ctx->p, ctx->p);
                    i--; continue;
                }
                ctx->b1f = -eap;
            }
            ctx->pinv = b32_minv(ctx->p); ctx->i4 = b32_red(((ctx->p-1)*(ctx->p-1))>>2, ctx->p, ctx->pinv);
            ctx->Bwin = isqrt4p ((int)ctx->p);
            ctx->nadm = 2*ctx->Bwin + 1;
            assert (ctx->nadm <= NADM_MAX);
            if ( ! ctx->a1only ) {
                // the admissible (N1,N2,N3) triples over b1 (the spec's Section 1 conventions).
                // Under --twist also build the -a1 family at [nadm + b1+Bwin] (quadratic twist of A:
                // a1 -> -a1, a2 fixed); a1=0 makes the two families identical so twist adds nothing there.
                int p = (int)ctx->p, a2 = ctx->a[1], nadm = ctx->nadm;
                if ( ctx->b1f != B1FREE )   // --E: poison-fill so only the fixed entries can match
                    for ( int j = 0 ; j < 2*nadm ; j++ ) { ctx->adm_pts[j] = INT32_MIN; ctx->adm_N2[j] = INT32_MIN; ctx->adm_N3[j] = INT32_MIN; }
                for ( int sgn = 0 ; sgn <= (g_twist ? 1 : 0) ; sgn++ ) {
                    int a1 = sgn ? -ctx->a[0] : ctx->a[0], off = sgn ? nadm : 0;
                    for ( int b1 = -ctx->Bwin ; b1 <= ctx->Bwin ; b1++ ) {
                        if ( ctx->b1f != B1FREE && b1 != (sgn ? -ctx->b1f : ctx->b1f) ) continue;
                        int c1 = a1 + b1, c2 = a2 + a1*b1 + p, c3 = 2*p*a1 + a2*b1;
                        ctx->adm_pts[off+b1+ctx->Bwin] = p + 1 + c1;
                        ctx->adm_N2 [off+b1+ctx->Bwin] = p*p + 1 - (c1*c1 - 2*c2);
                        ctx->adm_N3 [off+b1+ctx->Bwin] = p*p*p + 1 + c1*c1*c1 - 3*c1*c2 + 3*c3;
                    }
                }
            }
            ctx->ys = compute_ys (ctx->p, ctx->pinv);
            ctx->pows = compute_pows (ctx->p, ctx->pinv);
            if ( ! ctx->a1only ) {
                ctx->ys2 = compute_ys2 (ctx->p, ctx->pinv);
                find_irred_cubic (ctx->p, &ctx->u3, &ctx->v3);
                ctx->ys3 = compute_ys3 (ctx->p, ctx->pinv, ctx->u3, ctx->v3);
            }
            for ( int k = 0 ; k < NMODELS ; k++ ) {
                for ( int d = 0 ; d < 9 ; d++ ) ctx->hh[k][d] = b32_red_si(-(int64_t)ctx->i4*h2s[k][d],ctx->p,ctx->pinv);
                for ( int d = 9 ; d < 16 ; d++ ) ctx->hh[k][d] = 0;
            }
            if ( target_k >= 0 ) {   // target residue g = 4f+h^2 mod p (used by bsrch over the S_p records)
                memset (ctx->fp, 0, sizeof(ctx->fp));
                for ( int d = 0 ; d < 9 ; d++ ) ctx->fp[d] = (char)b32_red_si (4*tf[d] + h2s[target_k][d], ctx->p, ctx->pinv);
            }
        }
        if ( n == MAXFACTORS ) {   // every record is used: any further line would be silently ignored
            char rest[1024];
            while ( fgets(rest,sizeof(rest),fp) ) if ( rest[strspn(rest," \t\r\n")] ) {
                fprintf (stderr, "Error: %s lists more than %d usable primes\n", input, MAXFACTORS);
                fclose(fp); return 1;
            }
        }
        if ( nn < 0 ) nn = n; else { e = n; n = nn; nn = e; }
        fclose (fp);

        if ( verbose ) fprintf (stderr, "Loaded %d local factors and %d traces from %s\n", n, nn-n, input);
    }
    if ( check && target_k >= 0 && ht > hbound ) {
        if ( verbose ) fprintf (stderr, "--check: raising height bound %ld -> %ld to cover the supplied curve.\n", hbound, ht);
        hbound = ht;
    }
    g_height = hbound;

    // ---- p=2 fold model set (the g2 construction at genus 3) ----
    // A captured 2,a1,a2 line folds p=2 into the enumeration: the odometer/CRT stays over the odd
    // primes (product m), the 20-h model loop becomes the n2 smooth (f mod 2, h) models admissible
    // at 2, and mtot = 2*m doubles the reachable height.  n2 = 0 (no smooth model realizes the
    // target's L_2 times any elliptic factor) means every realizing cover is bad at 2: auto-skip
    // the fold, exactly like the odd-prime n_p = 0 drop.  A 2 in --pskip disables (no env knob:
    // the fold decision is a pure function of the lpolys file, --pskip, and --twist).
    int fold_b1f = B1FREE;   // --E: the fixed b1 at p=2 (E good at 2), else fold off
    if ( have2 && g_fixE ) {
        int eap2;
        if ( ! ell_ap (&gE, 2, &eap2) ) {
            fprintf (stderr, "Notice: --E base is singular mod 2 -- every realizing cover is bad at 2; "
                     "the p=2 fold is off (the scan admits any reduction at 2).\n");
            have2 = 0;
        } else fold_b1f = -eap2;
    }
    if ( have2 ) {
        int fold_adm_N2[2*NADM_MAX], fold_adm_N3[2*NADM_MAX];
        int fold_Bwin = char3_build_adm (fold_a1, fold_a2, fold_adm_N2, fold_adm_N3, g_twist, fold_b1f);
        p2m = malloc (sizeof(struct p3model) * NMODELS * 512);
        n2 = char3_models (p2m, fold_adm_N2, fold_adm_N3, fold_Bwin, fold_a1, fold_b1f);
        if ( n2 == 0 ) {
            fprintf (stderr, "Notice: no smooth (f mod 2, h) model matches (a1,a2)=(%d,%d) at p=2 -- every realizing "
                     "cover is bad at 2; the p=2 fold is auto-skipped (the scan admits any reduction at 2).\n", fold_a1, fold_a2);
            free (p2m); p2m = 0;
        } else {
            fold2 = 1;
            fprintf (stderr, "Folding p=2 into the enumeration: %d smooth (f mod 2, h) models for (a1,a2)=(%d,%d)%s "
                     "replace the %d-h loop; mtot = 2*m_odd (the reachable height doubles). --pskip 2 disables.\n",
                     n2, fold_a1, fold_a2, g_twist ? " (twist: both signs of a1)" : "", NMODELS);
        }
    }

    // Countable primes = the CRT-generator candidates, stable-partitioned to the front of the
    // full-factor block [0,n): p <= MAXG3FP (exact funnel build), auto estimate-candidates
    // MAXG3FP < p <= MAXBRUTEP (built iff the optimizer selects them), plus any prime named
    // in --primes (p <= MAXBRUTEP). Everything else goes straight to the point-count filter
    // region, which needs no model list.
    char *cache_dir = cachedir ? (char *)cachedir : getenv("G3_SP_CACHE");
    int build_threads = threads;
    { char *bt = getenv("G3_SP_BUILD_THREADS"); if ( bt && atoi(bt) > 0 ) build_threads = atoi(bt); }
    // Automatic large-prime selection (g3cover_hyp default; G3_AUTO_PRIMES + height mode): also
    // admit full-triple primes 19 < p <= min(2H+1, MAXBRUTEP) as STREAMED generator candidates with
    // an ESTIMATED n_p ~ r_bar * p^6.5 (r_bar = geomean of the built file primes' density ratios),
    // so the subset optimizer can pick a single large streamed prime over a small-prime product
    // (e.g. 37 alone vs 5*7).  Only the chosen candidate is actually built (after selection).
    int g_auto = ( primes == NULL ) && heightmode;   // auto large-prime selection unless --primes pins the set
    // Consider every streamable prime up to MAXBRUTEP as a candidate; the optimizer minimizes cnt and
    // the estimate n_p ~ r_bar*p^6.5 grows monotonically in p, so it never picks a prime larger than
    // needed (and a single prime p reaches the height iff p >= 2H+1, e.g. 23 for h10 -- which a tight
    // 2H+1 cap would have wrongly excluded).
    long auto_pmax = g_auto ? MAXBRUTEP : 0;
    e = 0;
    for ( int i = 0 ; i < n ; i++ ) {
        uint32_t p = recs[i].p;
        int auto_cand = g_auto && p > MAXG3FP && p <= (uint32_t)auto_pmax;
        if ( ! ( p <= MAXG3FP || auto_cand
                 || ( p <= MAXBRUTEP && env_primelist_has (primes, p, 0) ) ) ) continue;
        if ( i > e ) { struct prime_context t = recs[i]; memmove (recs+e+1, recs+e, (i-e)*sizeof(recs[0])); recs[e] = t; }
        e++;
    }
    double rlogsum = 0; int rcnt = 0;   // running geomean of built-prime density ratios (for the auto estimate)

    for ( int i = 0 ; i < e ; i++ ) {
        struct prime_context *ctx = recs+i;
        uint32_t p = ctx->p;
        ctx->brute = 0; ctx->bc = 0; ctx->streamed = 0; ctx->reps = 0; ctx->orbofs = 0; ctx->nreps = 0; ctx->est = 0;
        // Auto large-prime candidate (not pinned/brute-forced): estimate n_p from the file primes'
        // geomean density and defer the build until/unless the optimizer picks it.
        if ( g_auto && p > MAXG3FP && ! env_primelist_has (primes, p, 0) ) {
            double rbar = rcnt ? exp (rlogsum / rcnt) : 0.4;
            ctx->n = (long)(rbar * pow ((double)p, g_fixE ? 6.0 : 6.5) + 0.5);
            ctx->est = 1; ctx->streamed = 1; ctx->brute = 1; ctx->bc = 0; ctx->c = 0; ctx->r = rbar;
            fprintf (stderr, "Auto-candidate p=%u: estimated n_%u ~ %ld (r_bar=%.3f); built only if the optimizer selects it\n", p, p, ctx->n, rbar);
            continue;
        }
        // S_p is ALWAYS built on demand: the target-specific
        // funnel/slice for p <= MAXMATERP, reps-only streamed for pinned p > MAXMATERP.
        ctx->brute = 1;
        if ( ctx->brute ) {
            // Streamed generator: a pinned CRT prime p > MAXMATERP, or forced via G3_STREAM.
            // Build reps-only (orbit mins + sizes) and stream the members at scan time -- bypasses
            // both the 48 GB S_p materialization and the MAXN cap on n_p.
            int stream = env_primelist_has (primes, p, 0)
                         && ( p > MAXMATERP || env_primelist_has (getenv("G3_STREAM"), p, 0) );
            int slice_mode = getenv("G3_SLICE_DIM7") ? 2 : 1;   // 1 = dim-6 family (6 p^6); 2 = legacy dim-7 (2 p^7), validation A/B
            if ( stream ) {
                if ( ! stream_mem_ok (p, threads) ) exit (1);
                uint64_t key = sp_cache_key (ctx);
                long bn = cache_dir ? sp_reps_load (&ctx->reps, &ctx->orbofs, &ctx->nreps, cache_dir, ctx, key) : -1;
                if ( bn < 0 ) {
                    double t = get_time();
                    fprintf (stderr, "Building streamed S_%u reps (dim-6 slice sweep, %s = %.3g forms, %d threads; "
                             "HW-filter sweep, ~seconds at p<=31 / ~minutes at 41..61 / ~HOURS at p>=67 per 32 cores; G3_SP_CACHE amortizes)...\n", p, slice_mode==2?"2*p^7":"6*p^6",
                             slice_mode==2?2.0*pow((double)p,7.0):6.0*pow((double)p,6.0), build_threads);
                    bn = brute_build_sp (0, ctx, build_threads, slice_mode, &ctx->reps, &ctx->orbofs, &ctx->nreps);
                    if ( cache_dir ) sp_reps_save (cache_dir, ctx, key, ctx->reps, ctx->orbofs, ctx->nreps, bn);
                    fprintf (stderr, "Built %ld orbit reps for STREAMED generator p=%u (n_%u = %ld, not materialized) in %.1fs using %d threads\n", ctx->nreps, p, p, bn, get_time()-t, build_threads);
                }
                ctx->streamed = 1; ctx->bc = 0; ctx->c = 0; ctx->n = bn;
            } else {
            uint64_t key = sp_cache_key (ctx);
            long bn = cache_dir ? sp_cache_load (&ctx->bc, cache_dir, ctx, key) : -1;
            if ( bn < 0 ) {
                double t = get_time();
                int use_slice = ( p >= 11 && ! getenv("G3_FUNNEL_BUILD") ) ? slice_mode : 0;
                // dim-6 slice for p >= 11 (byte-identical to the p^9 funnel there -- every orbit has a
                // depressed deg-8 member ONLY for p >= 11: at p <= 7 a form can vanish on all of P^1 and
                // the slice under-covers, measured 1480 vs 1500 S_5 models -- so p <= 7 keeps the funnel,
                // which is trivial at those sizes).  Essential now that p <= 13 builds on every fresh run;
                // G3_FUNNEL_BUILD=1 forces the funnel everywhere for A/B validation.
                bn = brute_build_sp (&ctx->bc, ctx, build_threads, use_slice, 0, 0, 0);
                if ( use_slice )
                    fprintf (stderr, "Slice-built %ld S_%u models (orbit-rep slice %s = %.3g + BFS expand) in %.1fs using %d threads\n", bn, p, use_slice==2?"2*p^7":"6*p^6", use_slice==2?2.0*pow((double)p,7.0):6.0*pow((double)p,6.0), get_time()-t, build_threads);
                else
                    fprintf (stderr, "Brute-built %ld S_%u models (funnel over %u^9 = %.3g coefficient vectors) in %.1fs using %d threads\n", bn, p, p, pow((double)p,9.0), get_time()-t, build_threads);
                if ( bn && cache_dir ) sp_cache_save (cache_dir, ctx, key, ctx->bc, bn);
            }
            ctx->n = bn;
            if ( ctx->n > 0 ) brute_spot_check (ctx, ctx->bc, ctx->n, 500, build_threads);
            if ( ctx->n > MAXN ) {   // MAXN guard: too many models to enumerate -- still a fine point-count filter
                fprintf (stderr, "Notice: brute n_%u = %ld exceeds MAXN = %ld; p=%u is ineligible for CRT generation (kept as a point-count filter).\n", p, ctx->n, (long)MAXN, p);
                free (ctx->bc); ctx->bc = 0;
            }
            }
        }
        if ( ctx->n <= 0 ) {
            fprintf (stderr, "Skipping prime p=%d: no genus-3 model over F_%d matches any admissible (N1,N2,N3) for a1=%d, a2=%d\n", p,p,ctx->a[0],ctx->a[1]);
            if ( ctx->bc ) { free (ctx->bc); ctx->bc = 0; }
            // Shift the whole tail up to nn (full factors [i+1,n) AND a1-only traces [n,nn))
            memmove(recs+i,recs+i+1,(nn-i-1)*sizeof(recs[0]));
            n--; nn--; e--; i--;
            continue;
        }
        ctx->r = ctx->n; if ( ! g_fixE ) ctx->r /= sqrt(p); for ( int j = 0; j < 6 ; j++ ) ctx->r /= p;
        if ( ctx->r > 0 ) { rlogsum += log(ctx->r); rcnt++; }   // feed the auto-estimate geomean (built primes only)
        if ( verbose ) fprintf (stderr, "%ld %s (r=%.3f) of genus 3 curves over F_%d in the admissible set for a1=%d, a2=%d (%d b1-triples)\n", ctx->n, ctx->brute ? "models (brute)" : "models (file)", ctx->r, ctx->p, ctx->a[0], ctx->a[1], ctx->nadm);
    }

    // Candidates are generated only from full local factors at the generator-eligible primes [0,e):
    // with none left (none listed, or all skipped by --pskip, --E or an empty S_p) there is nothing to search.
    if ( e == 0 ) {
        fprintf (stderr, "Error: no usable full local factor p,a1,a2 at a prime eligible as a CRT generator (after --pskip and skipped primes); candidates are generated from these\n");
        return 1;
    }

    // Subset selection: identical semantics to g2 (effort mode maximizes m subject to
    // cnt <= maxcnt; height mode minimizes cnt subject to (mtot-1)/2 >= H; the 16-bit cap
    // mtot <= 16378 is enforced during selection). --primes pins the generation set.
    // The budget is a TOTAL-candidate budget (nmodels*cnt <= budget) -- for the builtin
    // 1e16 default exactly as for an explicit --maxcnt (g2 parity; the default used to stay
    // per-position, silently allowing nmodels x the advertised budget).  Convert to the
    // per-position cap the selection compares tcnt against, now that the fold (hence
    // nmodels) is finalized.
    {
        long heightcap = t_maxcnt > 0 ? t_maxcnt : 10000000000000000L;
        long nmod = fold2 ? (n2 > 0 ? n2 : 1) : NMODELS;
        maxcnt = (uint128_t)heightcap / nmod;
        if ( maxcnt < 1 ) maxcnt = 1;
    }
    // The budget is PER JOB (2026-07-14, g2 parity): a --jobs J split commits this invocation
    // to 1/J of the scan, so the cap scales by J.  Identical flags -> identical cap in every
    // job -> the plan and shard partition stay coherent; jobs=1 keeps today's guard.
    maxcnt *= (uint64_t)jobs;
    uint32_t subset = 0;
    cnt = 1; m = 1;
    double besteff = HUGE_VAL;
    // Per-model scan-cost model (height mode).  The SIMD bitmap sieve needs a NON-generator prime
    // p <= MAXBITMAPP: it rejects ~all candidates with one gather, so a candidate's average cost is
    // tiny.  With NO bitmap prime free, every candidate falls through to the full scalar point-count
    // tail -- measured ~200x costlier (36 vs 6500 cyc/model on 1274 at h80).  So weight the candidate
    // count by the modeled per-model cost and minimize cnt*per_model (actual compute), not cnt alone;
    // else the optimizer picks the min-cnt subset that consumes every bitmap-eligible prime (e.g.
    // {3,5,11} for 1274) and runs ~10x slower than {3,5,19} which keeps 11 for the sieve.
    // per_model (cycles) = PM_GEN + (per-bitmap lookups) + surv_after_bitmaps * PM_TAIL, normalized
    // to PM_BASE (= the with-a-good-bitmap cost) so the build penalty stays in the same units.
    // PM_STREAM: a streamed generator costs extra per candidate (the load_stream bsearch into the
    // orbit-offset table) vs a materialized residue -- ~65 cyc gap measured ({5,37-streamed}=101 vs
    // file {3,5,17}=36 cyc/model), so prefer file primes when a streamed prime is only marginally cheaper.
    double PM_GEN = 10, PM_BM = 20, PM_TAIL = 6000, PM_BASE = 30, PM_STREAM = 50;
    double p9[64]; for ( int k = 0 ; k < e ; k++ ) p9[k] = pow ((double)recs[k].p, 9.0);
    // Build-cost awareness (height mode): a streamed generator p needs a ~6 p^6-form dim-6 build that
    // a one-shot run pays up front; in scan-model-equivalents the build ~= G3_BUILD_PENALTY * 6 p^6
    // (the build-form vs scan-model time ratio, ~40 on this box).  The optimizer minimizes
    // cnt + sum(build penalty), so a streamed prime is chosen only when its lower model count more
    // than repays the build -- e.g. at h20 it prefers the file product {3,17} over building S_41.  At
    // large heights the deep cnt dwarfs the penalty, so deep scans are unaffected.  Set 0 to disable.
    double build_penalty = 140.0;
    const char *pin = primes;   // --primes pins the CRT generation set (overrides auto selection)
    if ( pin ) {
        char pset[MAXTESTP+1] = {0}; const char *sp = pin;
        while ( *sp ) {
            int v = atoi(sp);
            if ( v < 2 || v > MAXTESTP ) { fprintf (stderr, "Error: --primes includes %d, not an available CRT prime.\n", v); return 2; }
            pset[v] = 1; while ( *sp && *sp != ',' ) sp++; if ( *sp == ',' ) sp++;
        }
        for ( int v = 2 ; v <= MAXTESTP ; v++ ) if ( pset[v] ) {
            int ok = 0; for ( int k = 0 ; k < e ; k++ ) if ( recs[k].p == (uint32_t)v ) ok = 1;
            if ( ! ok ) { fprintf (stderr, "Error: --primes includes p=%d, not an available CRT prime.\n", v); return 2; }
        }
        for ( int k = 0 ; k < e ; k++ ) if ( pset[recs[k].p] && recs[k].n > MAXN && ! recs[k].streamed ) {
            fprintf (stderr, "Error: --primes includes p=%d with n=%ld > MAXN=%ld (too many models to enumerate; a streamed generator would bypass this).\n", recs[k].p, recs[k].n, (long)MAXN); return 2;
        }
        uint128_t tcnt = 1; long tm = 1;
        for ( int k = 0 ; k < e ; k++ ) if ( pset[recs[k].p] ) { subset |= (1u<<k); tm *= recs[k].p; tcnt *= recs[k].n; }
        m = tm; cnt = (uint64_t)tcnt;
        fprintf (stderr, "Pinned CRT generation set %s: m=%ld, coefficient bound %ld\n", pin, tm, ((fold2 ? 2*tm : tm)-1)/2);
        if ( ((fold2 ? 2*tm : tm) - 1) / 2 < hbound ) {
            fprintf (stderr, "Error: --primes %s gives coefficient bound %ld < height %ld, so the search would be incomplete; pin more or larger primes.\n", pin, ((fold2 ? 2*tm : tm) - 1) / 2, hbound);
            return 2;
        }
    } else {
    // ---- auto selection with cascade-aware scoring + build-and-reselect (2026-07-12) ----
    // (a) The subset score simulates the auto norm-sieve cascade (the runtime designation at
    // "Auto norm-sieve" below) instead of charging every post-bitmap survivor the full scalar
    // tail: for each candidate subset the free 13 <= p < G3N_MAXP full-triple primes are
    // greedily designated (smallest n_p first, same net/build guards as the runtime rule) and
    // entrants pay PM_NORMC per stage, with only the post-cascade fraction hitting PM_TAIL.
    // Without this the planner punished subsets whose raw-bitmap survivor rate is high even
    // though the cascade rescues them -- measured 6x on 1274_1 pskip-3 twist h~104: the old
    // auto pick {5,41} runs at 41.7 tns where pinned {11,19} runs at 6.6.
    // (b) Selection loops: if the winner rests on ESTIMATED n_p (auto-candidates, r_bar*p^6.5),
    // those primes are exact-built (reps-only, cached) and selection re-runs on the truth; and
    // once the winner is fully exact, any estimated subset scoring within RESELECT_KAPPA of it
    // is exact-built too, so a genuinely-cheaper estimated subset gets to prove it (the g2
    // h=800 pattern: the all-exact pick beat a truly-1.6x-cheaper estimated pair on estimator
    // noise alone).  Every pass converts >= 1 estimate to exact, so the loop terminates.
    double PM_NORMC = 84.0;             // per-entrant normalize+lookup (the runtime cascade constant)
    double RESELECT_KAPPA = 4.0;        // exact-build an estimated subset within this factor of an exact winner
    long nmod_sel = fold2 ? (n2 > 0 ? n2 : 1) : NMODELS;
    double ns_rbar_sel = rcnt ? exp (rlogsum / rcnt) : 0.4;
    double pp_w[8]; uint32_t pp_j[8]; int pp_n = 0;      // --plan-probe: top-K modeled subsets (final pass)
    for ( int changed = 1 ; changed ; ) {
        changed = 0;
        besteff = HUGE_VAL; subset = 0; cnt = 1; m = 1;
        double best_est_eff = HUGE_VAL; uint32_t best_est_subset = 0;
        pp_n = 0;
        for ( uint32_t j = 0 ; j < (1u<<e) ; j++ ) {
            long tm = 1; uint128_t tcnt = 1; int nstream = 0; double tpen = 0;
            for ( int k = 0 ; k < e ; k++ ) if ( j&(1u<<k) ) {
                tm *= recs[k].p; tcnt *= recs[k].n;
                // One-time build cost, recalibrated on an IDLE box (2026-07-04): clean 30-thread
                // build totals S_23 = 29.8s, S_31 = 217.5s; the model 140 * 6 p^6 * (p/23)^0.75
                // (PM_BASE-normalized model-equivalents) reproduces both to a few percent.
                if ( recs[k].streamed ) { nstream++; tpen += build_penalty * 6.0 * pow ((double)recs[k].p, 6.0) * pow ((double)recs[k].p/23.0, 0.75); }
                if ( tcnt > (uint128_t)maxcnt || ( recs[k].n > MAXN && ! recs[k].streamed ) || (fold2 ? 2*tm : tm) > 16378 || nstream > 1 ) { tcnt = 0; break; }
            }
            if ( ! tcnt || tcnt > (uint128_t)maxcnt ) continue;
            if ( heightmode ) {
                if ( ((fold2 ? 2*tm : tm)-1)/2 < hbound ) continue;   // bound too small (fold doubles the modulus)
                // per-candidate cost: survivor fraction through every free bitmap-eligible
                // (p <= MAXBITMAPP) prime, then the simulated norm-sieve cascade, then the tail.
                double surv = 1.0; int nbm = 0;
                for ( int k = 0 ; k < e ; k++ ) {
                    if ( (j&(1u<<k)) || recs[k].p > MAXBITMAPP ) continue;   // generator or not bitmap-eligible
                    nbm++; surv *= (double)recs[k].n / p9[k];
                }
                double normcost = 0;
                { char used[64] = {0};
                  while ( surv > 1e-4 ) {          // mirror the runtime cascade's thresholds exactly
                      int best = -1; double bestn = 0;
                      for ( int k = 0 ; k < n ; k++ ) {
                          if ( ( k < e && (j&(1u<<k)) ) || used[k] ) continue;      // generator / already designated
                          if ( recs[k].p < 13 || recs[k].p >= G3N_MAXP ) continue;
                          double npn = recs[k].n > 0 ? (double)recs[k].n : ns_rbar_sel * pow ((double)recs[k].p, g_fixE ? 6.0 : 6.5);
                          if ( best < 0 || npn < bestn ) { best = k; bestn = npn; }
                      }
                      if ( best < 0 ) break;
                      double frac = bestn / pow ((double)recs[best].p, 9.0);
                      double net = surv * ( (1.0-frac)*PM_TAIL - PM_NORMC );
                      if ( net <= 0 ) break;
                      if ( net * (double)tcnt * nmod_sel < bestn * PM_NORMC ) break;   // scan saving < build cost
                      used[best] = 1; normcost += surv * PM_NORMC; surv *= frac;
                  }
                }
                double pmcost = (PM_GEN + nstream*PM_STREAM + nbm*PM_BM + normcost + surv*PM_TAIL) / PM_BASE;
                double teff = (double)tcnt * pmcost + tpen;         // actual compute = cnt*per_model + build
                if ( teff < besteff || (teff == besteff && (long)m < tm) ) { besteff = teff; cnt = tcnt; subset = j; m = tm; }
                int has_est = 0; for ( int k = 0 ; k < e ; k++ ) if ( (j&(1u<<k)) && recs[k].est ) has_est = 1;
                if ( has_est && teff < best_est_eff ) { best_est_eff = teff; best_est_subset = j; }
                if ( t_pprobe > 1 && ( pp_n < (int)t_pprobe || teff < pp_w[pp_n-1] ) ) {
                    int i2 = pp_n < (int)t_pprobe ? pp_n++ : pp_n - 1;
                    while ( i2 > 0 && teff < pp_w[i2-1] ) { pp_w[i2] = pp_w[i2-1]; pp_j[i2] = pp_j[i2-1]; i2--; }
                    pp_w[i2] = teff; pp_j[i2] = j;
                }
            } else {
                if ( tm < (long)m ) continue;
                if ( tm > (long)m  || tcnt < cnt ) { cnt = tcnt; subset = j; m = tm; }
            }
        }
        // Exact-build pass: the winner's estimated primes, or (winner all-exact) a near-winner's.
        uint32_t bset = 0;
        { int win_est = 0; for ( int k = 0 ; k < e ; k++ ) if ( (subset&(1u<<k)) && recs[k].est ) win_est = 1;
          if ( win_est ) bset = subset;
          else if ( best_est_eff < RESELECT_KAPPA * besteff ) bset = best_est_subset; }
        for ( int k = 0 ; bset && k < e ; k++ ) {
            struct prime_context *ctx = recs + k;
            if ( ! (bset&(1u<<k)) || ! ctx->est ) continue;
            uint64_t key = sp_cache_key (ctx);
            long bn = cache_dir ? sp_reps_load (&ctx->reps, &ctx->orbofs, &ctx->nreps, cache_dir, ctx, key) : -1;
            if ( bn < 0 ) {
                double t = get_time();
                int slice_mode = getenv("G3_SLICE_DIM7") ? 2 : 1;
                if ( ! stream_mem_ok (ctx->p, threads) ) exit (1);
                fprintf (stderr, "Building streamed S_%u reps for %s (dim-6 slice sweep, %s = %.3g forms, "
                         "%d threads; HW-filter sweep, ~seconds at p<=31 / ~minutes at 41..61 / ~HOURS at p>=67 per 32 cores; G3_SP_CACHE amortizes)...\n",
                         ctx->p, bset == subset ? "the selected generator" : "a near-winner candidate (reselect)",
                         slice_mode==2?"2*p^7":"6*p^6",
                         slice_mode==2?2.0*pow((double)ctx->p,7.0):6.0*pow((double)ctx->p,6.0), build_threads);
                bn = brute_build_sp (0, ctx, build_threads, slice_mode, &ctx->reps, &ctx->orbofs, &ctx->nreps);
                if ( cache_dir ) sp_reps_save (cache_dir, ctx, key, ctx->reps, ctx->orbofs, ctx->nreps, bn);
                fprintf (stderr, "Built %ld orbit reps for streamed p=%u (exact n_%u = %ld; estimate was %ld) in %.1fs using %d threads\n", ctx->nreps, ctx->p, ctx->p, bn, ctx->n, get_time()-t, build_threads);
            } else if ( verbose )
                fprintf (stderr, "Loaded cached streamed S_%u reps (exact n_%u = %ld; estimate was %ld)\n", ctx->p, ctx->p, bn, ctx->n);
            ctx->est = 0; ctx->n = bn;
            changed = 1;
        }
    }
    // --plan-probe: measured bake-off of the top-K modeled subsets (see g2eulermatch.c).
    if ( t_pprobe > 1 ) {
        char pstr[8][64];
        fprintf (stderr, "Plan-probe: %d candidates by modeled cost:\n", pp_n);
        for ( int i = 0 ; i < pp_n ; i++ ) {
            char *sp = pstr[i]; *sp = 0;
            for ( int k = 0 ; k < e ; k++ ) if ( pp_j[i] & (1u<<k) ) sp += sprintf (sp, "%s%d", sp == pstr[i] ? "" : ",", recs[k].p);
            fprintf (stderr, "  #%d --primes %s (modeled %.3g)\n", i+1, pstr[i], pp_w[i]);
        }
        int bi = -1; double bvs = 1e308;
        for ( int i = 0 ; i < pp_n ; i++ ) {
            double mm, tt;
            fprintf (stderr, "Plan-probe: measuring --primes %s ...\n", pstr[i]);
            if ( planprobe_child (argc, argv, pstr[i], &mm, &tt) ) { fprintf (stderr, "  (probe failed; skipped)\n"); continue; }
            double vs = mm * tt / 1e9;
            fprintf (stderr, "Plan-probe: --primes %s -> models=%.3e tns=%.2f total ~%.4g vCPU-s (%.3g vCPU-y)\n", pstr[i], mm, tt, vs, vs/3.156e7);
            if ( vs < bvs ) { bvs = vs; bi = i; }
        }
        if ( bi < 0 ) { fprintf (stderr, "Error: every plan-probe candidate failed.\n"); return 1; }
        fprintf (stderr, "Plan-probe WINNER: --primes %s (~%.3g vCPU-y)%s\n", pstr[bi], bvs/3.156e7,
                 g_estimate ? "" : " -- continuing with it");
        if ( g_estimate ) return 0;
        planprobe_exec (argc, argv, pstr[bi]);
    }
    }
    s = ui32_wt(subset);
    for ( int i = 0, j = -1 ; i < s ; i++ ) {
        for ( j++ ; !(subset&(1u<<j)) ; j++ );
        SWAP(recs[i],recs[j]);
    }
    // Pinned mode (--primes) bypasses the auto reselect loop, so a pinned ESTIMATED streamed
    // generator still needs its exact reps build here (auto-mode winners arrive fully exact).
    for ( int i = 0 ; i < s ; i++ ) {
        struct prime_context *ctx = recs + i;
        if ( ! ctx->est ) continue;
        uint64_t key = sp_cache_key (ctx);
        long bn = cache_dir ? sp_reps_load (&ctx->reps, &ctx->orbofs, &ctx->nreps, cache_dir, ctx, key) : -1;
        if ( bn < 0 ) {
            double t = get_time();
            int slice_mode = getenv("G3_SLICE_DIM7") ? 2 : 1;
            if ( ! stream_mem_ok (ctx->p, threads) ) exit (1);
            fprintf (stderr, "Building streamed S_%u reps for the pinned generator (dim-6 slice sweep, %s = %.3g forms, "
                     "%d threads; HW-filter sweep, ~seconds at p<=31 / ~minutes at 41..61 / ~HOURS at p>=67 per 32 cores; G3_SP_CACHE amortizes)...\n", ctx->p, slice_mode==2?"2*p^7":"6*p^6",
                     slice_mode==2?2.0*pow((double)ctx->p,7.0):6.0*pow((double)ctx->p,6.0), build_threads);
            bn = brute_build_sp (0, ctx, build_threads, slice_mode, &ctx->reps, &ctx->orbofs, &ctx->nreps);
            if ( cache_dir ) sp_reps_save (cache_dir, ctx, key, ctx->reps, ctx->orbofs, ctx->nreps, bn);
            fprintf (stderr, "Built %ld orbit reps for pinned streamed generator p=%u (exact n_%u = %ld; estimate was %ld) in %.1fs using %d threads\n", ctx->nreps, ctx->p, ctx->p, bn, ctx->n, get_time()-t, build_threads);
        }
        ctx->est = 0; ctx->n = bn;
    }
    { uint128_t tc = 1; for ( int i = 0 ; i < s ; i++ ) tc *= recs[i].n; cnt = (uint64_t)tc; }   // exact cnt (estimates all resolved)
    int dedup = !nodedup;   // canonical symmetry dedup; --no-dedup keeps all reps
    mtot = fold2 ? 2*m : m;             // the fold's parity lift doubles the modulus (f in (-m, m])
    if ( fold2 ) nmodels = n2;          // the n2 (f mod 2, h) models replace the 20-h loop
    // The scan emits only the canonical representative of each symmetry class, so map the target
    // to its canonical form too (the residues ctx->fp keep tracking the original model).
    if ( dedup && target_k >= 0 ) {
        f_canonicalize (target, target_k);
        for ( target_d = 8 ; target_d >= 0 && !target[target_d] ; target_d-- );
    }
    // Fold-mode target: the self-check curve is reachable only if its (f mod 2, h) is among the n2
    // fold models (the model set is closed under the h-fixing symmetries, so testing the canonical
    // form is equivalent).  A --check curve that is bad at 2 (or whose L_2 mismatches the file's
    // 2-line) cannot be found with the fold on -- say so instead of reporting a spurious failure.
    if ( fold2 && target_k >= 0 ) {
        int hit = 0;
        for ( int j = 0 ; j < n2 && !hit ; j++ ) {
            if ( p2m[j].k != target_k ) continue;
            int ok = 1;
            for ( int d = 0 ; d < 9 ; d++ ) if ( (int)(target[d]&1) != p2m[j].phi[d] ) { ok = 0; break; }
            hit = ok;
        }
        if ( ! hit ) {
            fprintf (stderr, "Note: the --check curve's (f mod 2, h) is not among the p=2 fold models (bad reduction "
                     "at 2, or its L-poly at 2 mismatches the input's 2-line); it cannot be found while folding. "
                     "Self-check disabled -- rerun with --pskip 2 to search for it.\n");
            target_k = -1;
        }
    }
    fprintf (stderr,"m = %ld, cnt = %ld = 10^%.1f <= 10^%.1f\n", mtot, (long)nmodels*cnt, log((double)nmodels*cnt)/log(10), log((double)nmodels*(double)maxcnt)/log(10));
    if ( s == 0 ) {
        if ( heightmode )
            fprintf (stderr, "Error: no CRT subset reaches coefficient bound %ld within the pipeline cap mtot <= 16378\n"
                             "and the cnt budget (10^%.1f). Lower the height, raise --maxcnt, or supply more generator primes\n"
                             "(full (p,a1,a2) triples; S_p is built for p <= %d).\n", hbound, log((double)maxcnt)/log(10), MAXBRUTEP);
        else
            fprintf (stderr, "Error: no usable CRT primes -- every p <= %d prime's admissible set was empty, so m=1\n"
                             "and there is nothing to scan. Check the input triples.\n", MAXG3FP);
        return 1;
    }
    // 16-bit pipeline binding constraint (same as g2): m <= 16378.
    if ( mtot > 16378 ) {
        fprintf (stderr, "Error: this scanner requires m <= 16378 (16-bit pipeline); got m=%ld.\n", mtot);
        return 2;
    }
    // Representability: mtot odd (non-fold, |f_i| <= (mtot-1)/2) or even (fold, f in (-mtot/2, mtot/2]).
    have_target = ( target_k >= 0 && ((mtot&1) ? mtot >= (uint64_t)(2*ht+1) : mtot > (uint64_t)(2*ht+1)) );
    { int any_stream = 0; for ( int i = 0 ; i < s ; i++ ) if ( recs[i].streamed ) any_stream = 1;
      if ( have_target && any_stream ) { fprintf (stderr, "Note: the --check target index is disabled (a streamed generator is in use); the target curve still appears as a match line if found.\n"); have_target = 0; } }
    if ( have_target ) fprintf (stderr, "We have a target with height %ld\n", ht);

    qsort (recs, s, sizeof(recs[0]), rcmpn);
    qsort (recs+s, e-s, sizeof(recs[0]), rcmpp);    // sort the remaining countable primes by p
    if ( verbose ) { fprintf (stderr,"CRT primes:\n"); for ( int i = 0 ; i < s ; i++ ) fprintf (stderr, "%2d: %12ld %.3f\n", recs[i].p, recs[i].n, recs[i].r); }
    if ( verbose ) { fprintf (stderr,"non-CRT primes:\n"); for ( int i = s ; i < e ; i++ ) fprintf (stderr, "%2d: %12ld %.3f\n", recs[i].p, recs[i].n, recs[i].r); }

    // enumerate all of the curves in our CRT base
    uint64_t pm = 1, pn = 1;
    if ( have_target ) target_cnt = 0;
    for ( int i = 0 ; i < s ; i++ ) {
        double t = get_time();
        struct prime_context *ctx = recs+i;
        uint32_t p = ctx->p;
        uint64_t pinv = ctx->pinv;
        long nc = 0;
        if ( ctx->streamed ) {           // members never materialized: only m/minv/recip16 needed (cv via load_stream)
            ctx->r = ctx->n; if ( ! g_fixE ) ctx->r /= sqrt(p); for ( int j = 0; j < 6 ; j++ ) ctx->r /= p;
            ctx->m = pm;
            ctx->minv = b32_exp_ui (b32_red(pm,p,pinv), p-2, p, pinv); pm *= p;
            ctx->recip16 = 65536u / p; ctx->x = -1; ctx->cv = 0;
            fprintf (stderr, "Streamed generator p=%d: %ld orbit reps, n_%d = %ld (ratio=%.3f), members not materialized\n", p, ctx->nreps, p, ctx->n, ctx->r);
            continue;
        }
        // brute-built (or cache-loaded) list: already complete and ccmp-sorted
        assert (ctx->bc);
        ctx->c = ctx->bc; ctx->bc = 0; nc = ctx->n;
                assert (nc == ctx->n);
        // G3_DUMP_SP=p (validation gate 2): dump the sorted S_p model list and exit.
        { char *ds = getenv("G3_DUMP_SP");
          if ( ds && (uint32_t)atoi(ds) == p ) {
              for ( long j = 0 ; j < ctx->n ; j++ ) {
                  char *fj = ctx->c + 16*j;
                  for ( int d = 0 ; d < 9 ; d++ ) printf ("%s%d", d?",":"", fj[d]);
                  printf ("\n");
              }
              fflush (stdout);
              fprintf (stderr, "G3_DUMP_SP: dumped %ld sorted S_%d models; exiting.\n", ctx->n, p);
              exit (0);
          } }
        ctx->x = -1;
        if ( have_target ) {
            ctx->x = bsrch16 (ctx->c, ctx->n, ctx->fp);
            assert (ctx->x >= 0);
            target_cnt += pn*ctx->x; pn *= nc;
        }
        ctx->r = ctx->n; if ( ! g_fixE ) ctx->r /= sqrt(p); for ( int j = 0; j < 6 ; j++ ) ctx->r /= p;
        ctx->m = pm;
        ctx->minv = b32_exp_ui (b32_red(pm,p,pinv), p-2, p, pinv); pm *= p;
        // Per-prime hot-loop constants: floor(2^16/p) for the SIMD CRT Barrett, and the
        // precomputed cv[j] = (i4 * c_raw[j]) mod p in [0,p) per residue (16-byte stride).
        ctx->recip16 = 65536u / p;
        ctx->cv = malloc (16L*ctx->n);
        for ( long j = 0 ; j < ctx->n ; j++ ) {
            for ( int d = 0 ; d < 9 ; d++ ) {
                int64_t a = (int64_t)ctx->i4 * (int64_t)((signed char *)ctx->c)[16*j + d];
                ctx->cv[16*j + d] = (char)b32_red_si(a, p, pinv);
            }
            for ( int d = 9 ; d < 16 ; d++ ) ctx->cv[16*j + d] = 0;  // padding (lanes 9-15 unused)
        }
        fprintf (stderr, "Enumerated %ld (ratio=%.3f) genus 3 curves over F_%d in the admissible set for a1=%d, a2=%d in %.3f secs\n", ctx->n, ctx->r, ctx->p, ctx->a[0], ctx->a[1], get_time()-t);
    }
    assert (pm == m);

    // Bitmap region = filter primes <= MAXBITMAPP=11 in [s,...). Demote the LARGEST such prime
    // to the point-count region when there are at least two (the g2 rule: skip the big bitmap
    // build -- p=11 alone is 295 MB; survivors reaching the 3rd+ prime are rare). Never demote
    // recs[s] (the SIMD sieve filter and the allow-k protocol's required first bitmap).
    // A bitmap-eligible prime pinned in --norm-sieve is excluded from the raw region and set up
    // as a NORMALIZED bitmap below instead: the raw p=11 bitmap is 295 MB (a random DRAM-latency
    // gather per model at high thread counts) while the dim-6 normalized p=11 bitmap is ~660 KB
    // (L2-resident) with the IDENTICAL pass set (the normalized bitmap is an exact cover, and the
    // A/B streams are identical).  On a 30-thread box raw-11 remains faster (109 vs 135 cyc/model
    // on 1274_1 h10 {23} --twist), so raw stays the default; --norm-sieve 11 is the opt-in for
    // many-core boxes where the raw gather is the binding cost.
    // Raw-vs-normalized p=11: when 11 is the sole (undemoted) raw-bitmap prime, probe both
    // representations at the configured thread count and let measured throughput decide (identical
    // candidate sets either way).  An explicit --norm-sieve list = manual mode (no probe; pinning 11
    // there forces normalized); G3_PROBE=0 pins raw (reproducible-plan escape for A/Bs).  The probe
    // (~0.3 s) only runs when the predicted scan volume amortizes it.
    int norm11_auto = 0;
    { char *pe = getenv ("G3_PROBE"); int probe_on = pe ? atoi (pe) != 0 : 1;
      int ew; for ( ew = s ; ew < n && recs[ew].p <= MAXBITMAPP ; ew++ );
      if ( ew > s+1 ) ew--;
      if ( probe_on && ! normsieve && ew == s+1 && s < n && recs[s].p == 11
           && (double)cnt * nmodels > 2e9 )
          norm11_auto = probe_raw_vs_norm11 (threads, mtot);
    }
    for ( e = s ; e < n && recs[e].p <= MAXBITMAPP
          && ! ( normsieve && env_primelist_has (normsieve, recs[e].p, 0) )
          && ! ( norm11_auto && recs[e].p == 11 ) ; e++ );
    if ( e > s+1 ) e--;
    for ( int i = s ; i < e ; i++ ) {
        double t = get_time();
        struct prime_context *ctx = recs+i;
        uint32_t p = ctx->p, pinv = ctx->pinv;
        uint64_t bits = 1;
        for ( int j = 0 ; j < 9 ; j++ ) bits *= p;
        ctx->b = bm_alloc(bits);
        ctx->recip16 = 65536u / p;
        ctx->bias16  = (int16_t)(p * ((2*mtot)/p + 1));   // lift g into [0, 4*mtot+p+...) before the 16-bit Barrett
        // Parallel over the iso-class reps; lock-free atomic OR into the shared bitmap.
        // (Brute primes: the list is already expanded -- set the bits directly.)
        long nb = 0;
        assert (ctx->bc);
        {
            #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:nb)
            for ( long j = 0 ; j < ctx->n ; j++ ) {
                char *f = ctx->bc+16*j;
                uint64_t z = (unsigned char)f[8];
                for ( int d = 7 ; d >= 0 ; d-- ) z = p*z + (unsigned char)f[d];   // coefficients already reduced in [0,p)
                __atomic_fetch_or (&ctx->b[z>>6], bitmap_mask_tab[z&0x3f], __ATOMIC_RELAXED);
                nb++;
            }
            free (ctx->bc); ctx->bc = 0;
        }
                fprintf (stderr, "Created %ld-bitmap (%.1f MB) with %ld bits set for p=%d in %.3fs\n", bits, (double)bits/(1<<23), ctx->n, ctx->p, get_time()-t);
    }
    // Auto-select normalized-sieve primes (unless pinned by --norm-sieve): if the raw-bitmap
    // survivor fraction is still high (typically because no prime <= MAXBITMAPP was free for a
    // raw bitmap), greedily designate the cheapest buildable 11 <= p <= 23 filter prime as a
    // normalized sieve -- it crushes survivors before the point-count tail.  The build-cost
    // guard (scan saving must repay normalizing n_p members) keeps it from firing when a raw
    // bitmap already made survivors rare.
    char auto_ns[256] = {0};
    if ( ! normsieve ) {
        double surv = 1.0;
        for ( int i = s ; i < e ; i++ ) surv *= (double)recs[i].n / pow ((double)recs[i].p, 9.0);   // after raw bitmaps
        // The probe-designated normalized p=11 is a first-stage sieve too: seed the survivor
        // fraction with it, else the cascade starts from 1.0 and over-designates (observed on
        // ada: a useless norm-19 stacked on 11+17, whose joint fraction was already 1.5e-6).
        if ( norm11_auto ) for ( int i = e ; i < n ; i++ )
            if ( recs[i].p == 11 && ! recs[i].a1only ) surv *= (double)recs[i].n / pow (11.0, 9.0);
        double ns_rbar = rcnt ? exp (rlogsum / rcnt) : 0.4;   // geomean density of the built primes, for estimating uncounted filter primes
        while ( surv > 1e-4 ) {
            int best = -1; long bestn = 0;
            for ( int i = e ; i < n ; i++ ) {
                struct prime_context *ctx = recs+i;
                if ( ctx->a1only || ctx->p < 13 || ctx->p >= G3N_MAXP || auto_ns[ctx->p] ) continue;
                if ( ! ctx->bc && ctx->p > MAXBRUTEP ) continue;  // need S_p buildable: brute list or brute funnel (p<=MAXBRUTEP)
                // n is 0 for a filter-only prime that was never counted (not a generator candidate):
                // estimate n_p ~ r_bar*p^6.5 like the auto-candidate generators, else it falsely looks like the
                // cheapest (n=0) sieve and the build-cost guard (bestn*84) is bypassed.
                long npn = ctx->n > 0 ? ctx->n : (long)(ns_rbar * pow ((double)ctx->p, g_fixE ? 6.0 : 6.5) + 0.5);
                if ( best < 0 || npn < bestn ) { best = i; bestn = npn; }
            }
            if ( best < 0 ) break;
            double frac = (double)bestn / pow ((double)recs[best].p, 9.0);
            double net_per_model = surv * ( (1.0-frac)*6000.0 /*PM_TAIL saved*/ - 84.0 /*PM_NORM added*/ );
            if ( net_per_model <= 0 ) break;
            if ( net_per_model * (double)cnt * nmodels < (double)bestn * 84.0 ) break;   // scan saving < build cost
            auto_ns[recs[best].p] = 1; surv *= frac;
            if ( verbose ) fprintf (stderr, "Auto norm-sieve: p=%u (n=%ld); survivor fraction now %.2e\n", recs[best].p, bestn, surv);
        }
    }
    // Normalized-bitmap sieve primes: for each designated point-count filter prime (11 <= p <= 23)
    // build a dim-6 normalized bitmap from S_p, so it can sieve where the raw p^9 bitmap is infeasible
    // (>1 GB).  Tested full-signature (one lookup) at the top of scalar_tail_emit.
    { const char *nsv = normsieve;
      for ( const char *sp = nsv ; sp && *sp ; ) {
          int v = atoi (sp), ok = 0;
          for ( int i = e ; i < n ; i++ ) if ( recs[i].p == (uint32_t)v && ! recs[i].a1only ) ok = 1;
          if ( v < 11 || v >= G3N_MAXP || ! ok ) {
              fprintf (stderr, "Error: --norm-sieve %d: the normalized sieve needs a full-factor prime 11 <= p <= %d of the input that is not a CRT generator.\n", v, G3N_MAXP-1);
              return 2;
          }
          while ( *sp && *sp != ',' ) sp++; if ( *sp == ',' ) sp++;
      }
      for ( int i = e ; i < n ; i++ ) {
        struct prime_context *ctx = recs+i;
        if ( ctx->a1only ) continue;
        if ( ! ( (nsv && env_primelist_has (nsv, ctx->p, 0)) || auto_ns[ctx->p] || (norm11_auto && ctx->p == 11) ) ) continue;
        if ( ctx->p >= G3N_MAXP ) { fprintf (stderr, "--norm-sieve: p=%u exceeds the normalizer cap %d; skipped.\n", ctx->p, G3N_MAXP-1); continue; }
        double t = get_time(); uint32_t p = ctx->p, pinv = ctx->pinv;
        ctx->norm = aligned_alloc (64, sizeof(struct g3norm)); g3norm_setup (ctx->norm, p);   // 64-aligned: MCOL/APOW need 32B for _mm256 loads
        ctx->bias16 = (int16_t)(p * ((2*mtot)/p + 1));   // lift g into [0, 4*mtot+p+...) before the 16-bit Barrett (SoA reducer)
        ctx->normb = bm_alloc (ctx->norm->nbits);
        long nb = 0;
        if ( ctx->bc ) {           // brute list already expanded -> normalize each member
            #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:nb)
            for ( long j = 0 ; j < ctx->n ; j++ ) {
                uint32_t gm[9]; for ( int d = 0 ; d < 9 ; d++ ) gm[d] = (unsigned char)ctx->bc[16*j+d];
                uint64_t z = g3norm_index (ctx->norm, gm);
                __atomic_fetch_or (&ctx->normb[z>>6], bitmap_mask_tab[z&0x3f], __ATOMIC_RELAXED); nb++;
            }
        } else {                   // reps -> BFS-expand each orbit -> normalize each member
            char *fs = 0; long nfs = 0, *orbofs_tmp = 0;   // reps from the brute funnel
            // The brute funnel (dim-6 slice) builds S_p on demand for any p <= MAXBRUTEP,
            // exactly as the generator path does.
            brute_build_sp (0, ctx, threads, 1, &fs, &orbofs_tmp, &nfs);
            #pragma omp parallel num_threads(threads) reduction(+:nb)
            {
                char *c = malloc (16L*5*p*(p-1)*(p-1)*(p+1));
                #pragma omp for schedule(dynamic,16)
                for ( long j = 0 ; j < nfs ; j++ ) {
                    long kk = g3_iso_class (c, fs+16*j, p, pinv); nb += kk;
                    for ( long l = 0 ; l < kk ; l++ ) {
                        uint32_t gm[9]; for ( int d = 0 ; d < 9 ; d++ ) gm[d] = b32_red_si (c[16*l+d], p, pinv);
                        uint64_t z = g3norm_index (ctx->norm, gm);
                        __atomic_fetch_or (&ctx->normb[z>>6], bitmap_mask_tab[z&0x3f], __ATOMIC_RELAXED);
                    }
                }
                free (c);
            }
            free (fs); free (orbofs_tmp);
        }
        fprintf (stderr, "Created normalized %lu-bit bitmap (%.2f MB) for p=%u from %ld S_p members in %.2fs\n",
                 (unsigned long)ctx->norm->nbits, ctx->norm->nbits/8.0/1048576, p, nb, get_time()-t);
      }
    }
    // Free brute model lists that landed outside the generator/bitmap regions (point-count
    // filters need no model list).
    for ( int i = 0 ; i < nn ; i++ ) if ( recs[i].bc ) { free (recs[i].bc); recs[i].bc = 0; }
    double setup_secs = get_time() - start;
    fprintf (stderr, "Setup took %.3fs\n", setup_secs);
    if ( have_target ) fprintf (stderr,  "target_k=%d, target_cnt=%ld\n", target_k, target_cnt);

    // Precompute the CRT lift of the h-dependent part of f, once for the whole scan:
    // f[j] mod m = (Cf[j] + Hsum[k][j]) mod m, with Cf the curve part (folded per odometer
    // position) and Hsum this constant. Folded forward (order-independent unique lift mod m).
    uint64_t Hsum[NMODELS][9];
    for ( int k = 0 ; k < NMODELS ; k++ )
        for ( int j = 0 ; j < 9 ; j++ ) {
            uint64_t v = (unsigned char)recs[0].hh[k][j];
            for ( int i = 1 ; i < s ; i++ )
                v = b32_crt64 (v, recs[i].m, (unsigned char)recs[i].hh[k][j], recs[i].p, recs[i].minv, recs[i].pinv);
            Hsum[k][j] = v;
        }

    // Suffix constants for the incremental odometer CRT (see icrt_fold): icrt_mS[j] =
    // prod_{l=j}^{s-1} p_l, icrt_minvS[j] = icrt_mS[j+1]^{-1} mod p_j.
    uint32_t icrt_mS[MAXFACTORS+1], icrt_minvS[MAXFACTORS];
    icrt_mS[s] = 1;
    for ( int j = s-1 ; j >= 0 ; j-- ) {
        icrt_mS[j] = recs[j].p * icrt_mS[j+1];
        icrt_minvS[j] = b32_exp_ui (b32_red (icrt_mS[j+1], recs[j].p, recs[j].pinv), recs[j].p-2, recs[j].p, recs[j].pinv);
    }
    assert (icrt_mS[0] == m);

    // Generation lane tables: lane k (0..19) holds h-model k's Hsum and h^2 values for each
    // coefficient j; one coefficient per 32-lane int16 register (the g2 fold-path layout minus
    // the parity lift), lanes 20-31 zero-padded, store mask 0xFFFFF.
    int16_t HsumF[9][32], h2F[9][32];
    memset (HsumF, 0, sizeof(HsumF)); memset (h2F, 0, sizeof(h2F));
    for ( int k = 0 ; k < NMODELS ; k++ )
        for ( int j = 0 ; j < 9 ; j++ ) {
            HsumF[j][k] = (int16_t)Hsum[k][j];
            h2F[j][k]   = (int16_t)h2s[k][j];
        }

    // Fold-mode generation lane tables: the n2 models packed into ngrp = ceil(n2/32) 32-lane groups.
    // Per group t and coefficient j: HsumG (the model's h-part CRT lift mod m), phiG (the model's
    // parity f mod 2, in {0,1}), h2G (h^2), and kG (the model's h-rep index, stored to bufk).  The
    // last group's tail lanes are zero-padded and masked off by grp_mask.  Shared read-only tables.
    int ngrp = 0;
    int16_t (*HsumG)[9][32] = 0, (*phiG)[9][32] = 0, (*h2G)[9][32] = 0, (*kG)[32] = 0;
    uint32_t grp_mask[ (NMODELS*512+31)/32 ];
    if ( fold2 ) {
        ngrp = (n2 + 31) / 32;
        HsumG = calloc (ngrp, sizeof(*HsumG)); phiG = calloc (ngrp, sizeof(*phiG));
        h2G   = calloc (ngrp, sizeof(*h2G));   kG   = calloc (ngrp, sizeof(*kG));
        for ( int t = 0 ; t < ngrp ; t++ ) {
            int sz = ( 32*(t+1) <= n2 ) ? 32 : n2 - 32*t;
            grp_mask[t] = sz == 32 ? 0xFFFFFFFFu : ((1u<<sz)-1);
            for ( int l = 0 ; l < sz ; l++ ) {
                int k = p2m[32*t+l].k;
                kG[t][l] = (int16_t)k;
                for ( int j = 0 ; j < 9 ; j++ ) {
                    HsumG[t][j][l] = (int16_t)Hsum[k][j];
                    phiG [t][j][l] = (int16_t)p2m[32*t+l].phi[j];
                    h2G  [t][j][l] = (int16_t)h2s[k][j];
                }
            }
        }
    }

    if ( jobs  > 1 ) {
        fprintf (stderr, "Beginning job %d of %d scanning %ld (10^%.1f) of %ld (10^%.1f) candidate curve equations using %d threads (coefficient bound %ld)\n", jobid, jobs, (long)nmodels*cnt/jobs, log10((double)nmodels*cnt/jobs), (long)nmodels*cnt, log10((double)nmodels*cnt), threads, (mtot-1)/2);
    } else  {
        fprintf (stderr, "Beginning scan of %ld (10^%.1f) candidate curve equations using %d threads (coefficient bound %ld)\n", (long)nmodels*cnt, log10((double)nmodels*cnt), threads, (mtot-1)/2);
    }
    fflush(stdout);
    start = get_time();
    int show_counts = ! isatty(fileno(stdout));
    int matches = 0;
    int foundit = 0;
    uint64_t cycles = 0;
    uint64_t total_pass1 = 0, total_pass2 = 0;   // sieve survivor counters (cumulative across threads in this job)
    uint64_t probe_steps = 0;                    // --estimate: odometer steps actually processed across this job's threads
    // Two-level partition: job jobid owns the contiguous candidate range
    // [jobid*ceil(cnt/jobs), min((jobid+1)*ceil(cnt/jobs), cnt)) -- a pure function of
    // (cnt, jobs, jobid), so jobs of one split may run with DIFFERENT --threads values
    // (the per-thread sub-split below never crosses the job boundary).  Contiguity keeps
    // the streamed top digit's orbit expansions to ~1 per thread.
    uint64_t jcnt = ui_ceil_ratio(cnt,jobs);
    uint64_t job_lo = (uint64_t)jobid*jcnt;  if ( job_lo > cnt ) job_lo = cnt;
    uint64_t job_hi = job_lo + jcnt;         if ( job_hi > cnt ) job_hi = cnt;
    if ( jobs > 1 ) {
        // The canonical dedup decision is per-candidate (emit iff the candidate IS its class's
        // canonical rep), so the union over ALL jobs equals the full run; only partial subsets
        // can drop a match (its canonical partner may lie in an unrun job).
        fprintf (stderr, "Job split %d/%d: job coverage is thread-count independent", jobid, jobs);
        if ( dedup ) fprintf (stderr, "; partial job subsets should pass --no-dedup (canonical dedup may drop a match whose partner is in an unrun job)");
        fprintf (stderr, ".\n");
    }
    int streamed = recs[s-1].streamed;          // top CRT digit (largest n) may be a streamed generator
    if ( streamed && ! stream_mem_ok (recs[s-1].p, threads) ) exit (1);   // belt-and-braces (also checked pre-build)
    // ---- thread-count auto-probe ----
    // Post-setup, time the REAL scan loop (emission suppressed) for ~2.5 s at descending thread
    // counts and run the scan at the aggregate-throughput winner: SMT and memory contention make
    // the optimum box- and plan-dependent (measured on the 512-vCPU Zen4 box: SMT-2 gains 1.30x
    // on the normalized plan; other plan/box mixes lose), and cyc/model across thread counts is
    // misleading (per-thread work), so the planner measures models/s directly.  Default on for
    // threads >= 64 on big single-job scans (a job split must keep the user's --threads for
    // coverage); G3_THREADPROBE=1/0 forces/disables.  Stops descending once clearly past the peak.
    int tpT[6]; int tpn = 0; double tpbest = 0; int tpbestT = threads;
    { char *tp = getenv ("G3_THREADPROBE");
      int want = tp ? atoi (tp) != 0 : (threads >= 64 && (double)nmodels*cnt > 5e10);
      if ( g_estimate || jobs > 1 ) want = 0;
      if ( want ) for ( int T = threads ; T >= 8 && tpn < 5 ; T /= 2 ) tpT[tpn++] = T;
    }
    for ( int tpph = 0 ; tpph <= tpn ; tpph++ ) {
    int phase_probe = ( tpph < tpn );
    int runT = phase_probe ? tpT[tpph] : tpbestT;
    uint64_t tp_steps0 = probe_steps;
    g_scanprobe = phase_probe;
    matches = 0; foundit = 0; cycles = 0; total_pass1 = 0; total_pass2 = 0;
    memset (&g_tp, 0, sizeof(g_tp));
    start = get_time();
    struct prime_context *tc = recs + (s-1);
    // Hasse-Witt tail prefilter setup: eligible battery primes (see hwtail_flush)
    { char *ehw = getenv ("G3_HWTAIL");
      int want = ehw ? atoi (ehw) != 0 : 1;
      g_hwtail_n = 0;
      if ( want && ! g_allowk )
          for ( int i = e ; i < n ; i++ )
              if ( ! recs[i].a1only && ! recs[i].normb && recs[i].p >= 11 && recs[i].p <= G3JAC_MAXP ) {
                  g_hwtail_idx[g_hwtail_n] = i;
                  g3jac_fp_init (&g_hwtail_fp[g_hwtail_n], recs[i].p);
                  g_hwtail_n++;
              }
      g_hwtail = g_hwtail_n > 0;
      if ( verbose && g_hwtail ) fprintf (stderr, "Hasse-Witt tail prefilter on %d battery primes (G3_HWTAIL=0 disables)\n", g_hwtail_n);
    }
    #pragma omp parallel num_threads(runT)
    {
        uint64_t tcycles = get_cycles();
        long x[MAXFACTORS+1];
        int tid = omp_get_thread_num();
        int i;
        int16_t bufg[9][SIEVE_B]; int bufn = 0;
        int16_t bufk[SIEVE_B];                                 // per-lane h-model index (parallel to bufg)
        __m512i klanes;                                        // int16 lanes 0..31 (identity h-model pattern)
        { int16_t kl[32]; for ( int l = 0 ; l < 32 ; l++ ) kl[l] = (int16_t)l; klanes = _mm512_loadu_si512 (kl); }
        int16_t sufg[9][SUFG_B], sufk[SUFG_B]; int sufn = 0;   // survivor buffer for the batched 2nd-prime SIMD test
        uint64_t n_pass1 = 0, n_pass2 = 0;
        struct scache sc = { 0, -1, 0, -1 };    // per-thread streamed-orbit cache (top digit)
        if ( streamed ) sc.buf = malloc (16L*5*(long)tc->p*(tc->p-1)*(tc->p-1)*(tc->p+1));
        memset (x,0,sizeof(x));
        uint64_t pcnt = ui_ceil_ratio(job_hi-job_lo,omp_get_num_threads());   // the actual team, which may be smaller than runT
        uint64_t scnt = job_lo + (uint64_t)tid*pcnt;  if ( scnt > job_hi ) scnt = job_hi;
        uint64_t ecnt = scnt + pcnt;  if ( ecnt > job_hi ) ecnt = job_hi;
        uint64_t tmp = scnt;
        x[0] = (tmp % recs->n) - 1; // -1 because we increment at the top of the loop
        for ( int i = 1 ; i < s ; i++ ) { tmp /= recs[i-1].n; x[i] = tmp % recs[i].n; }
        // Incremental CRT state (see g2): Pc[j] caches the partial fold of digits j..s-1.
        int32_t Pc[MAXFACTORS+1][16] __attribute__((aligned(64)));
        if ( s > 1 ) {
            __m512i Pv = streamed ? load_stream (x[s-1], &sc, tc) : icrt_loadcv (s-1, x[s-1]);
            _mm512_store_si512 ((__m512i*)Pc[s-1], Pv);
            for ( int j = s-2 ; j >= 1 ; j-- ) {
                Pv = icrt_fold (Pv, icrt_loadcv (j, x[j]), j, icrt_mS[j+1], icrt_minvS[j]);
                _mm512_store_si512 ((__m512i*)Pc[j], Pv);
            }
        }
        uint64_t tsteps = 0;
        int prof_genonly = getenv("G3_GEN_ONLY") != 0;   // profiling: skip the sieve flush to isolate odometer+iCRT+generation cost
        double prog_next = 10.0;   // progress lines: at most one per 10 s (thread 0 extrapolates)
        double prog_prev_cyc = 0, prog_prev_ts = 0;   // last-print snapshot for the instantaneous rate
        for ( long tcnt = scnt ; tcnt < (long)ecnt ; tcnt++ ) {
            if ( (tsteps & 0x3FFF) == 0 ) {
                if ( (g_estimate | g_scanprobe) && get_time() - start > (g_scanprobe ? 2.5 : probe_secs) ) break;
                if ( ! tid && ! g_estimate && ! g_scanprobe ) {
                    double el = get_time() - start;
                    if ( el >= prog_next ) {
                        prog_next = el + 10.0;
                        double frac = (double)(tcnt - scnt) / (double)(ecnt > (uint64_t)scnt ? (long)ecnt - scnt : 1);
                        double cyc = (double)(get_cycles()-tcycles);
                        double avg = tsteps ? cyc/((double)tsteps*nmodels) : 0.0;
                        double inst = tsteps > prog_prev_ts ? (cyc-prog_prev_cyc)/(((double)tsteps-prog_prev_ts)*nmodels) : avg;
                        prog_prev_cyc = cyc; prog_prev_ts = tsteps;
                        fprintf (stderr, "  progress: %5.1f%%, %.2f G models, ~%.1f/%.1f cyc/model (now/avg), %.0fs elapsed, ETA %.0fs\n",
                            100.0*frac, (double)tsteps*nmodels*runT/1e9,
                            inst, avg,
                            el, frac > 0 ? el*(1.0-frac)/frac : 0.0);
                    }
                }
            }
            tsteps++;
            for ( x[i=0]++ ; x[i] == recs[i].n ; x[i] = 0, i++, x[i]++ );
            // Incremental vectorized CRT setup: refold only levels i..0 (i = highest changed
            // digit). The 9 coefficients ride in int32 lanes 0-8.
            int32_t Cf[16];
            {
                __m512i Pv; int j;
                if ( i >= s-1 ) {       // top digit changed: restart from its residue
                    Pv = streamed ? load_stream (x[s-1], &sc, tc) : icrt_loadcv (s-1, x[s-1]);
                    if ( s > 1 ) _mm512_store_si512 ((__m512i*)Pc[s-1], Pv);
                    j = s-2;
                } else {                // digits above i unchanged: resume from Pc[i+1]
                    Pv = _mm512_load_si512 ((const __m512i*)Pc[i+1]);
                    j = i;
                }
                for ( ; j >= 0 ; j-- ) {
                    Pv = icrt_fold (Pv, icrt_loadcv (j, x[j]), j, icrt_mS[j+1], icrt_minvS[j]);
                    if ( j ) _mm512_store_si512 ((__m512i*)Pc[j], Pv);
                }
                _mm512_storeu_si512 (Cf, Pv);   // lanes 0-8 = Cf[0..8]
            }
            if ( fold2 ) {
                // p=2 fold generation (the g2 sec.9 construction): per 32-model group t, per
                // coefficient j: a = (Cf[j] + HsumG) mod m in [0, m); parity-lift to the unique
                // CRT lift mod 2m with f == phi (mod 2): f = a + (a&1 != phi ? m : 0); center to
                // (-m, m]; g = 4f + h^2 (|g| <= 4m+5 = 2*mtot+5, still int16 under mtot <= 16378).
                // Groups append to bufg/bufk; positions may span flush boundaries (bufk carries k).
                __m512i vm16 = _mm512_set1_epi16((short)m), v2m16 = _mm512_set1_epi16((short)(2*m));
                __m512i vone16 = _mm512_set1_epi16(1);
                for ( int t = 0 ; t < ngrp ; t++ ) {
                    __mmask32 msk = (__mmask32)grp_mask[t];
                    for ( int j = 0 ; j < 9 ; j++ ) {
                        __m512i fv = _mm512_add_epi16 (_mm512_set1_epi16((short)Cf[j]), _mm512_loadu_si512(&HsumG[t][j][0]));
                        fv = _mm512_mask_sub_epi16 (fv, _mm512_cmpge_epu16_mask(fv, vm16), fv, vm16);   // reduce -> [0, m)
                        __mmask32 lift = _mm512_cmpneq_epi16_mask (_mm512_and_si512(fv, vone16), _mm512_loadu_si512(&phiG[t][j][0]));
                        fv = _mm512_mask_add_epi16 (fv, lift, fv, vm16);                                 // parity lift -> f == phi (mod 2), [0, 2m)
                        fv = _mm512_mask_sub_epi16 (fv, _mm512_cmpgt_epi16_mask(fv, vm16), fv, v2m16);   // center -> (-m, m]
                        __m512i gv = _mm512_add_epi16 (_mm512_slli_epi16(fv,2), _mm512_loadu_si512(&h2G[t][j][0]));
                        _mm512_mask_storeu_epi16 (&bufg[j][bufn], msk, gv);
                    }
                    _mm512_mask_storeu_epi16 (&bufk[bufn], msk, _mm512_loadu_si512(&kG[t][0]));
                    bufn += ( 32*(t+1) <= n2 ) ? 32 : n2 - 32*t;
                    if ( prof_genonly ) { bufn = 0; continue; }
                    if ( bufn > SIEVE_B - 32 ) { simd_sieve_flush(bufn,bufg,bufk,sufg,sufk,&sufn,dedup,s,e,nn,n,m,have_target,target_k,target_d,target,F,H,D,&matches,&foundit,show_counts,&n_pass1,&n_pass2); bufn = 0; }
                }
                continue;   // next odometer position (the 20-h path below is the non-fold mode)
            }
            // Fold-style 16-bit generation: per coefficient j, lanes 0..19 = the 20 h-models.
            // f = Cf[j] + Hsum[k][j] reduced mod m and centered to (-m/2, m/2] (m odd), then
            // g = 4f + h^2; masked 20-lane store. (The g2 fold path minus the parity lift.)
            {
                __m512i vm16 = _mm512_set1_epi16((short)m), vmh16 = _mm512_set1_epi16((short)(m/2));
                for ( int j = 0 ; j < 9 ; j++ ) {
                    __m512i fv = _mm512_add_epi16 (_mm512_set1_epi16((short)Cf[j]), _mm512_loadu_si512(&HsumF[j][0]));
                    fv = _mm512_mask_sub_epi16 (fv, _mm512_cmpge_epu16_mask(fv, vm16), fv, vm16);   // reduce -> [0, m)
                    fv = _mm512_mask_sub_epi16 (fv, _mm512_cmpgt_epu16_mask(fv, vmh16), fv, vm16);  // center -> (-m/2, m/2]
                    __m512i gv = _mm512_add_epi16 (_mm512_slli_epi16(fv,2), _mm512_loadu_si512(&h2F[j][0]));
                    _mm512_mask_storeu_epi16 (&bufg[j][bufn], (__mmask32)0xFFFFF, gv);
                }
                _mm512_mask_storeu_epi16 (&bufk[bufn], (__mmask32)0xFFFFF, klanes);   // lane k = h-model k (identity)
            }
            bufn += nmodels;
            if ( prof_genonly ) { bufn = 0; continue; }   // G3_GEN_ONLY: discard the batch unsieved (timing isolation only)
            if ( bufn > SIEVE_B - nmodels ) { simd_sieve_flush(bufn,bufg,bufk,sufg,sufk,&sufn,dedup,s,e,nn,n,m,have_target,target_k,target_d,target,F,H,D,&matches,&foundit,show_counts,&n_pass1,&n_pass2); bufn = 0; }
        }
        if ( bufn ) { simd_sieve_flush(bufn,bufg,bufk,sufg,sufk,&sufn,dedup,s,e,nn,n,m,have_target,target_k,target_d,target,F,H,D,&matches,&foundit,show_counts,&n_pass1,&n_pass2); bufn = 0; }
        if ( sufn ) { drain_survivors(sufg,sufk,sufn,dedup,s,e,nn,n,have_target,target_k,target_d,target,F,H,D,&matches,&foundit,show_counts,&n_pass2); sufn = 0; }
        if ( g_hwtail ) hwtail_drain ();
        #pragma omp critical(done)
        { cycles += get_cycles()-tcycles; total_pass1 += n_pass1; total_pass2 += n_pass2; probe_steps += tsteps; tailprof_merge (); }
        if ( sc.buf ) free (sc.buf);
    }
    if ( phase_probe ) {
        double v = (double)(probe_steps - tp_steps0) * nmodels / (get_time () - start);
        fprintf (stderr, "Thread-probe: %d threads -> %.3g models/s\n", runT, v);
        if ( v > tpbest ) { tpbest = v; tpbestT = runT; }
        else if ( v < 0.9 * tpbest ) tpph = tpn - 1;    // clearly past the peak: skip the lower counts
        continue;
    }
    if ( tpn ) fprintf (stderr, "Thread-probe: scanning with %d threads (probed %d..%d)\n", tpbestT, tpT[tpn-1], tpT[0]);
    g_scanprobe = 0;
    break;
    }   // thread-probe phase loop
    if ( show_counts ) fprintf (stderr, "\n");
    double t = get_time();
    if ( g_estimate ) {
        // Timing probe: extrapolate from probe_steps actually processed to the full job/scan.
        double pmodels = (double)probe_steps * nmodels;          // models the probe enumerated
        double pwall   = t - start;
        double cyc_per_model = pmodels > 0 ? (double)cycles / pmodels : 0;
        double tns_per_model = pmodels > 0 ? pwall*1e9*threads / pmodels : 0;
        double job_models  = (double)((uint64_t)nmodels*(job_hi-job_lo));   // exact share of this job
        double full_models = (double)((uint64_t)nmodels*cnt);
        double proj_job  = pmodels > 0 ? pwall * job_models  / pmodels : 0;   // wall for THIS job
        double proj_full = pmodels > 0 ? pwall * full_models / pmodels : 0;   // wall for one job covering everything
        fprintf (stderr, "Estimate probe: enumerated %.0f models in %.3fs on %d threads (%.0f%% of this job)\n",
                 pmodels, pwall, threads, 100.0*pmodels/(job_models>0?job_models:1));
        fprintf (stderr, "Setup (S_p build, one-time per process): %.1f s\n", setup_secs);
        fprintf (stderr, "Projected: job %d/%d scan ~%.1f s + setup %.1f s = %.1f s (%.2f h); whole scan ~%.1f s (%.2f h) + setup\n",
                 jobid, jobs, proj_job, setup_secs, proj_job+setup_secs, (proj_job+setup_secs)/3600.0,
                 proj_full, proj_full/3600.0);
        // Canonical final line (same shape as a real run): the per-job model count is what would
        // be enumerated, with the probe-measured cyc/model and thread-ns/model.
        fprintf (stderr, "models=%.0f wall=%.3fs cyc/model=%.1f thread-ns/model=%.2f\n",
                 job_models, proj_job, cyc_per_model, tns_per_model);
        return 0;
    }
    fprintf (stderr, "Found %d matches out of %ld curve equations with coefficients bounded by %ld\n", matches, (long)nmodels*cnt, (mtot-1)/2);
    uint64_t jobmodels_u = (uint64_t)nmodels*(job_hi-job_lo);   // models this job actually scanned
    fprintf (stderr, "%.3fs using %d threads (%lu cycles per curve equation)\n", t-start, threads, jobmodels_u ? cycles / jobmodels_u : 0);
    {
        uint64_t scanned = jobmodels_u;
        if ( getenv ("G3_TAILPROF") )
            fprintf (stderr, "Tailprof: entrants=%lu normretest=%.2e hwflush=%.2e flushes=%lu sumn=%lu primerounds=%lu chaincyc=%.2e passbits=%lu primesvisited=%lu exact_n=%lu stage_i=%.2e stage_ii=%.2e stage_iii=%.2e (cyc)\n",
                     g_tp.entr, (double)g_tp.norm, (double)g_tp.hw, g_tp.fl, g_tp.fln, g_tp.pr, (double)g_tp.ch, g_tp.pb, g_tp.pv, g_tp.exact_n, (double)g_tp.st_i, (double)g_tp.st_ii, (double)g_tp.st_iii);
        if ( scanned ) fprintf (stderr, "Sieve: %lu (%.4f%%) past 1st prime, %lu (%.4f%%) past 2nd prime\n",
                                total_pass1, 100.0*total_pass1/scanned, total_pass2, 100.0*total_pass2/scanned);
    }
    if ( have_target ) {  if ( foundit ) fprintf (stderr, "Found target.\n"); else fprintf (stderr, "Failed to find target!\n"); }
    // Canonical end-of-scan summary -- guaranteed the LAST stderr line on a successful run (the
    // g3cover_hyp contract): models enumerated by this job, wall time, avg clock cycles per model,
    // avg thread-nanoseconds per model.
    {
        double models_job = (double)jobmodels_u;
        double wall = t - start;
        double cyc_per_model = models_job > 0 ? (double)cycles / models_job : 0;
        double tns_per_model = models_job > 0 ? wall*1e9*threads / models_job : 0;
        fprintf (stderr, "models=%.0f wall=%.3fs cyc/model=%.1f thread-ns/model=%.2f\n",
                 models_job, wall, cyc_per_model, tns_per_model);
    }
}
