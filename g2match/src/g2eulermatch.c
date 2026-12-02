// g2match -- genus-2 Euler-match search.
//
//   g2match <lpoly-file> <height> [--pskip P[,P..]] [--primes P[,P..]] [--twist]
//           [--threads T] [--jobs J] [--jobid I] [--estimate] [--no-dedup]
//           [--maxcnt X] [--check '[[f..],[h..]]']
//
// Searches for genus-2 hyperelliptic curves X: y^2 + h(x)y = f(x) (deg f <= 6, h in {0,1}^4)
// whose degree-4 L-function matches the one given by <lpoly-file>: at each good prime the local
// L-polynomial L_p(T) = p^2 T^4 + a1 p T^3 + a2 T^2 + a1 T + 1 must equal the target's.  No
// precomputed g2f<p>.txt data files are needed -- each prime's iso-class set S_p is built on
// demand (a small parameter family of sextic forms that hits every F_p-isomorphism class;
// validated byte-identical to the g2f tables).
//
// Arguments:
//   <lpoly-file>  one prime per line: full triples "p,a1,a2" (ordered by p), then trace-only
//                 pairs "p,a1" at the end.  A "2,a1,a2" line folds p=2 (good reduction at 2).
//   <height>      positive integer: enumerate every integer model with |f_i| <= height.  The
//                 program chooses the CRT generator primes and bitmap filter primes itself.
//
// Options:
//   --pskip P[,P..]  ignore prime P's line entirely (drop it from the CRT/test set).
//   --primes P[,P..] use exactly these primes as the CRT generator set (overrides auto selection).
//   --twist          require only |a1| to match at each prime (check both +a1 and -a1).
//   --threads T      number of threads (default: all).
//   --jobs J         split the scan into J jobs (default 1).  Job jobid owns the contiguous
//                 candidate range [jobid*ceil(cnt/jobs), min((jobid+1)*ceil(cnt/jobs), cnt)) --
//                 thread-count independent, so jobs of one split may use different --threads.
//   --jobid I        run job I of J, 0-based (default 0).
//   --estimate       plan + brief timing probe to stderr; emit no candidates; exit.
//   --no-dedup       emit every symmetry representative (default: one canonical rep per class).
//   --maxcnt X       PER-JOB candidate runaway budget (default 1e16; the guard tests
//                 nmodels*cnt/jobs <= X, so a 1-of-J job of a deep scan runs without overrides).
//   --check '[[f..],[h..]]'  self-check: derive the curve's L-poly, scan for it, print "Found
//                 target" if recovered.  The curve replaces <lpoly-file>; only <height> is positional.
//
// Output: each match prints to stdout as "<|disc|>:[[f0,..,f6],[h0,..,h3]]", one per line
// (trailing zeros omitted, canonically deduplicated unless --no-dedup).  All diagnostics go to
// stderr; the last stderr line is "models=.. wall=..s cyc/model=.. thread-ns/model=..".

#include <assert.h>
#include <stdio.h>
#include <unistd.h>
#include <getopt.h>
#include <omp.h>
#include "polyparse.h"
#include "mpzpolyutil.h"
#include "b32.h"
#include "m64.h"
#include "bitmap.h"
#include "cstd.h"
#include "simd512.h"

uint32_t primitive_roots[1001];   // smallest primitive root mod each prime p <= MAXTESTP = 1000 (1 for p = 2); see init_primitive_roots

uint32_t small_primes[] = {0,2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,211,223,227,229,233,239,241,251};

// h(x) = 0,1,x^2,x^2+1,x+1,x^2+x,x^2+x+1,x^3+1,x^3+x+1,x^3+x^2+x+1
int64_t hs[10][4] = {
{0,0,0,0},
{1,0,0,0},
{0,0,1,0},
{1,0,1,0},
{1,1,0,0},
{0,1,1,0},
{1,1,1,0},
{1,0,0,1},
{1,1,0,1},
{1,1,1,1}
};
int dhs[10] = {-1,0,2,2,1,2,2,3,3,3};

int64_t h2s[10][8] = {
{0,0,0,0,0,0,0,0},
{1,0,0,0,0,0,0,0},
{0,0,0,0,1,0,0,0},
{1,0,2,0,1,0,0,0},
{1,2,1,0,0,0,0,0},
{0,0,1,2,1,0,0,0},
{1,2,3,2,1,0,0,0},
{1,0,0,2,0,0,1,0},
{1,2,1,2,2,0,1,0},
{1,2,3,4,3,2,1,0}
};

#define MAXFACTORS  168         // one record per odd prime <= MAXTESTP (there are 167); more lines is an error
#define MAXG2FP     79
#define MAXN        (1L<<27)
// MAXSTREAMP: largest prime eligible to be the STREAMED top CRT digit (Piece 1 of
// STREAMED_GENERATOR_SPEC.md). A streamed generator's n_p members are never materialized into
// ctx->c/cv (12 GB each at p=53); the odometer's outer digit produces them on the fly via
// load_stream (bsearch into orbofs + a per-thread orbit-expansion cache), so it is EXEMPT from the
// MAXN cap. The cap bounds the per-thread scan orbit buffer (8*maxorb bytes, ~186 MB/thread at
// p=53, ~326 MB at p=61) and the reps-only build time (the 6 p^4 covering-family sweep). 61 covers
// every height-50 pick (single fold prime >= 53, or {small,<=61} for non-fold even conductors);
// raise it (one line) if a deeper target needs a larger streamed prime -- the scan buffer scales
// as p^4 and a runtime guard (G2_STREAM_MEM_CAP) catches an over-large allocation.
#define MAXSTREAMP  61
// Estimate-uncertainty factor for the on-demand subset optimizer. An un-built large prime's n_p is
// only the r_bar*p^4.5 GEOMEAN estimate; a dense fiber can run ~8x it (observed F_41 7.7x, F_43 6.1x
// for 1274_1). The optimizer scores such unverified counts x this factor so it prefers a CERTAIN
// (all-built) subset over a marginal speculative generator -- avoiding a pointless exact-build of a
// generator that turns out worse (or MAXN-busting). Once a prime is exact-built its count is exact.
#define ESTIMATE_SAFETY 8
#define MAXTESTP    1000        // largest odd point-count (trace) filter prime; tail is 64-bit (fastcount
                                // index 7p^2 < 2^31 for p<=1000, ys table 7p^2 ~ 7 MB/prime). Large trace
                                // primes are tail filters only (never CRT generators / bitmap primes), so
                                // they suppress --twist false positives without touching the 16-bit pipeline.

// Fill primitive_roots[p] with the smallest primitive root mod p for every prime p <= MAXTESTP (the
// table had literal entries only for p < 128, but full-factor lines are accepted up to MAXTESTP; for
// p < 128 this reproduces those entries).  F_p^2 is F_p(sqrt(s)) for s = primitive_roots[p], which is a
// non-residue; the orbit builders also use that r^2 generates the squares.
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
#define A2NAN       0x3FFFFFF


int ccmp (const void *a, const void *b)
    { return *((int64_t *)a) < *((int64_t *)b) ? -1 : ( *((int64_t *)a) > *((int64_t *)b) ? 1 : 0 ); }

// (orbit-rep value, orbit size) pair, sorted by rep -- used by the parallel orbit dedup in
// g2_build_reps to merge per-thread discoveries into the canonical ascending-rep order.
struct repsz { int64_t rep; long sz; };
static int repsz_cmp (const void *a, const void *b)
    { int64_t x = ((const struct repsz *)a)->rep, y = ((const struct repsz *)b)->rep;
      return x < y ? -1 : ( x > y ? 1 : 0 ); }

// (orbit-constant key, match value) pair, sorted by (key,value) so that all matches of one orbit are
// contiguous -- the g2_build_reps orbit dedup then owns whole key-groups per thread (no claim race).
struct mkey { uint64_t key; int64_t mv; };
static int mkey_cmp (const void *a, const void *b)
    { const struct mkey *x = a, *y = b;
      if ( x->key != y->key ) return x->key < y->key ? -1 : 1;
      return x->mv < y->mv ? -1 : ( x->mv > y->mv ? 1 : 0 ); }

void c_poly_fprint (FILE *fp, char f[8])
{
    int d;
    for ( d = 6 ; d >= 0 && f[d] == 0 ; d-- );
    fprintf (fp, "[");
    for ( int i = 0 ; i <= d ; i++ ) fprintf (fp, "%s%d", i?",":"", f[i]);
    fprintf (fp, "]\n");
}

    
void ui32_poly_fprint (FILE * fp, uint32_t f[8])
{
    int d;
    for ( d = 6 ; d >= 0 && f[d] == 0 ; d-- );
    fprintf (fp, "[");
    for ( int i = 0 ; i <= d ; i++ ) fprintf (fp, "%s%d", i?",":"", f[i]);
    fprintf (fp, "]\n");
}
    

int bsrch (int64_t *a, int n, int64_t k)
{
    register int l,m,u;
    
    l = 0; u = n;
    while ( l < u ) {
        m = l + ((u-l) >> 1);
        if ( k < a[m] ) { u = m; continue; }
        if ( k > a[m] ) { l = m+1; continue; }
        return m;
    }
    return -1;
}

// applies the GL2-action of [[1,1],[1,0]] to f, i.e. o(x) = x^6*f((x+1)/x)
static inline void act1 (char o[8], char f[7], uint32_t p, uint32_t pinv)
{
    o[7] = 0;
    o[6] = b32_red(f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6],p,pinv);
    o[5] = b32_red(f[1]+2*f[2]+3*f[3]+4*f[4]+5*f[5]+6*f[6],p,pinv);
    o[4] = b32_red(f[2]+3*f[3]+6*f[4]+10*f[5]+15*f[6],p,pinv);
    o[3] = b32_red(f[3]+4*f[4]+10*f[5]+20*f[6],p,pinv);
    o[2] = b32_red(f[4]+5*f[5]+15*f[6],p,pinv);
    o[1] = b32_red(f[5]+6*f[6],p,pinv);
    o[0] = f[6];
//    if ( ! o[0] && ! o[1] ) { printf ("Error in act1 for poly "); c_poly_print(f); printf("result "); c_poly_print(o); exit(-1); }
//    if ( ! o[5] && ! o[6] ) { printf ("Error in act1 for poly "); c_poly_print(f); printf("result "); c_poly_print(o); exit(-1); }
}

// applies the GL2-action of [[r,0],[0,1]] (r should be a primitive root), i.e. o(x) = f(r*x)
static inline void act2 (char o[8], char f[7], uint32_t r, uint32_t p, uint32_t pinv)
{
    uint32_t q = r;
    
    o[0] = f[0];
    o[1] = b32_mul(f[1],q,p,pinv); q = b32_mul(q,r,p,pinv);
    o[2] = b32_mul(f[2],q,p,pinv); q = b32_mul(q,r,p,pinv);
    o[3] = b32_mul(f[3],q,p,pinv); q = b32_mul(q,r,p,pinv);
    o[4] = b32_mul(f[4],q,p,pinv); q = b32_mul(q,r,p,pinv);
    o[5] = b32_mul(f[5],q,p,pinv); q = b32_mul(q,r,p,pinv);
    o[6] = b32_mul(f[6],q,p,pinv);
    o[7] = 0;
}

// multiply f by r2=r^2 (r should be a primitive root)
static inline void act3 (char o[8], char f[7], uint32_t r2, uint32_t p, uint32_t pinv)
{
    o[0] = b32_mul(r2,f[0],p,pinv);
    o[1] = b32_mul(r2,f[1],p,pinv);
    o[2] = b32_mul(r2,f[2],p,pinv);
    o[3] = b32_mul(r2,f[3],p,pinv);
    o[4] = b32_mul(r2,f[4],p,pinv);
    o[5] = b32_mul(r2,f[5],p,pinv);
    o[6] = b32_mul(r2,f[6],p,pinv);
    o[7] = 0;
}

// Fast in-place ascending sort of nonneg int64s (the packed sextics use bytes 0..6, byte 7 == 0, so
// they are nonneg and unsigned byte order == signed order == ccmp order -- byte-identical to the old
// qsort(...,ccmp)). Insertion sort for short runs, an LSD 7-byte radix sort (thread-local scratch)
// for the rest -- replacing the per-BFS-level qsort, whose function-pointer comparator dominated the
// orbit closure (~3000 cyc/elem on the dense primes). isort_buf grows to the largest n seen.
static __thread int64_t *isort_buf = 0;
static __thread long     isort_cap = 0;
static inline void isort64 (int64_t *a, long n)
{
    if ( n < 2 ) return;
    if ( n < 40 ) {
        for ( long i = 1 ; i < n ; i++ ) { int64_t vv = a[i]; long j = i-1; while ( j >= 0 && a[j] > vv ) { a[j+1] = a[j]; j--; } a[j+1] = vv; }
        return;
    }
    if ( isort_cap < n ) { free (isort_buf); isort_buf = malloc (n*sizeof(int64_t)); isort_cap = n; }
    int64_t *src = a, *dst = isort_buf;
    for ( int b = 0 ; b < 7 ; b++ ) {
        long cnt[256] = {0}; int sh = b*8;
        for ( long i = 0 ; i < n ; i++ ) cnt[(src[i]>>sh)&0xff]++;
        long acc = 0; for ( int c = 0 ; c < 256 ; c++ ) { long t = cnt[c]; cnt[c] = acc; acc += t; }
        for ( long i = 0 ; i < n ; i++ ) dst[cnt[(src[i]>>sh)&0xff]++] = src[i];
        int64_t *tmp = src; src = dst; dst = tmp;
    }
    if ( src != a ) memcpy (a, src, n*sizeof(int64_t));   // 7 (odd) passes land the data in the scratch
}

// Parallel ascending sort of nonneg packed residues (same order as isort64/ccmp): one MSD radix pass
// on the top byte (bits 48-55 = f6, the most significant) partitions into <=256 independent buckets,
// each isort64'd in parallel.  Replaces the serial isort64 for the big (165M-residue) generator sort,
// which was the dominant serial cost of materializing a large generator.
static void psort64 (int64_t *a, long n, int nthreads)
{
    if ( n < 200000 || nthreads < 2 ) { isort64 (a, n); return; }
    int64_t *tmp = malloc (n*sizeof(int64_t));
    long (*ph)[256] = calloc (nthreads, sizeof(*ph));     // per-thread histograms of byte 6
    // The nthreads parts are walked with the stride of the actual team, which OpenMP may make smaller.
    #pragma omp parallel num_threads(nthreads)
    for ( int t = omp_get_thread_num() ; t < nthreads ; t += omp_get_num_threads() ) {
        long lo = (long)t*n/nthreads, hi = (long)(t+1)*n/nthreads;
        for ( long i = lo ; i < hi ; i++ ) ph[t][(a[i]>>48)&0xff]++;
    }
    long bstart[257]; long (*off)[256] = malloc (nthreads*sizeof(*off));   // off[t][b] = write base
    long acc = 0;
    for ( int b = 0 ; b < 256 ; b++ ) { bstart[b] = acc; for ( int t = 0 ; t < nthreads ; t++ ) { off[t][b] = acc; acc += ph[t][b]; } }
    bstart[256] = acc;
    #pragma omp parallel num_threads(nthreads)
    for ( int t = omp_get_thread_num() ; t < nthreads ; t += omp_get_num_threads() ) {
        long lo = (long)t*n/nthreads, hi = (long)(t+1)*n/nthreads;
        long w[256]; for ( int b = 0 ; b < 256 ; b++ ) w[b] = off[t][b];
        for ( long i = lo ; i < hi ; i++ ) { int b = (a[i]>>48)&0xff; tmp[w[b]++] = a[i]; }
    }
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic,1)
    for ( int b = 0 ; b < 256 ; b++ ) { long s = bstart[b], e = bstart[b+1]; if ( e > s ) isort64 (tmp+s, e-s); }
    memcpy (a, tmp, n*sizeof(int64_t));
    free (tmp); free (ph); free (off);
}

// computes the orbit of f under PGL2 and scaling (which is bigger than the GL2-orbit)
// the maximum orbit size is #PGL(2,p)*#GF(p)* = #GL2 = p(p-1)^2(p+1)
// o should have room for 3*p(p-1)^2(p+1) 8-byte entries
static inline int g2_iso_class (char o[], char f[], uint32_t p, uint64_t pinv)
{
    uint32_t r, r2;
    int64_t *e, *w, *s, *t, *u, *v, *x, *y, *z;

    assert ( f[7] == 0 );
    r = primitive_roots[p];
    r2 = b32_sqr(r,p,pinv);
    w = s = t = (int64_t *)o;
    v = (int64_t *)o+(int64_t)2*p*(p-1)*(p-1)*(p+1);
    *t++ = *((int64_t *)f);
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
        isort64 (t, u-t);
        for ( x = t, y = t+1; y < u ; y++ ) if ( *y != *x ) *(++x) = *y;
        u = ++x;

        // remove new entries already in old
        for ( x = y = t, z = w ; y < u ; y++ ) { while ( z < t && *z < *y ) z++; if ( z >= t || *z > *y ) *x++ = *y; }
        u = x;
        s = t; t = u;
    }
    return s-w;
}

// Substitution g = f o M for M = [[A,B],[C,D]] in GL2: (f o M)(x) = sum_i f_i (Ax+B)^i (Cx+D)^(6-i),
// the degree-<=6 binary-sextic action used by the dedup-free orbit enumeration. g[0..6] mod p.
static inline void g2_subst (uint32_t g[7], const char f[8], uint32_t A, uint32_t B, uint32_t C, uint32_t D, uint32_t p, uint64_t pinv)
{
    uint32_t out[7] = {0,0,0,0,0,0,0};
    for ( int i = 0 ; i <= 6 ; i++ ) {
        uint32_t fi = (unsigned char)f[i];
        if ( ! fi ) continue;
        uint32_t poly[7] = {1,0,0,0,0,0,0}; int deg = 0;
        for ( int t = 0 ; t < i ; t++ ) {                 // multiply running poly by (A x + B)
            for ( int kk = deg+1 ; kk >= 1 ; kk-- ) poly[kk] = b32_red ((uint64_t)poly[kk-1]*A + (uint64_t)poly[kk]*B, p, pinv);
            poly[0] = b32_mul (poly[0], B, p, pinv); deg++;
        }
        for ( int t = 0 ; t < 6-i ; t++ ) {               // multiply running poly by (C x + D)
            for ( int kk = deg+1 ; kk >= 1 ; kk-- ) poly[kk] = b32_red ((uint64_t)poly[kk-1]*C + (uint64_t)poly[kk]*D, p, pinv);
            poly[0] = b32_mul (poly[0], D, p, pinv); deg++;
        }
        for ( int kk = 0 ; kk <= 6 ; kk++ ) out[kk] = b32_red ((uint64_t)out[kk] + (uint64_t)fi*poly[kk], p, pinv);
    }
    for ( int kk = 0 ; kk <= 6 ; kk++ ) g[kk] = out[kk];
}

// 16-lane 32-bit Barrett reduce: s (each lane < 2^32) mod p, mu = floor(2^32/p) broadcast.  q =
// (s*mu)>>32 underestimates floor(s/p) by <= 1; one conditional subtract finishes.  (All build primes
// are p < 128, so every product here is < p^2 < 2^14 -- well inside range.)
static inline __m512i mod_p_epi32 (__m512i s, __m512i mu, __m512i pv)
{
    __m512i qe = _mm512_srli_epi64 (_mm512_mul_epu32 (s, mu), 32);
    __m512i qo = _mm512_srli_epi64 (_mm512_mul_epu32 (_mm512_srli_epi64 (s, 32), mu), 32);
    __m512i q  = _mm512_mask_blend_epi32 (0xAAAA, qe, _mm512_slli_epi64 (qo, 32));
    __m512i v  = _mm512_sub_epi32 (s, _mm512_mullo_epi32 (q, pv));
    return _mm512_mask_sub_epi32 (v, _mm512_cmpge_epu32_mask (v, pv), v, pv);
}

// Structure-of-arrays substitution: g[k] = (f o M)_k for 16 M's at once (one M per 32-bit lane).
// Same algorithm as the scalar g2_subst, vectorized: the running polynomial degree is uniform across
// lanes (a lane whose actual degree is lower just carries zero high coefficients).
static inline void g2_subst_soa (__m512i g[7], __m512i A, __m512i B, __m512i C, __m512i D,
                                 const char f[8], __m512i mu, __m512i pv)
{
    __m512i out[7]; for ( int k = 0 ; k < 7 ; k++ ) out[k] = _mm512_setzero_si512 ();
    for ( int i = 0 ; i <= 6 ; i++ ) {
        uint32_t fi = (unsigned char)f[i];
        if ( ! fi ) continue;
        __m512i poly[7]; poly[0] = _mm512_set1_epi32 (1); for ( int k = 1 ; k < 7 ; k++ ) poly[k] = _mm512_setzero_si512 ();
        int deg = 0;
        for ( int t = 0 ; t < i ; t++ ) {                 // *(Ax+B)
            for ( int k = deg+1 ; k >= 1 ; k-- )
                poly[k] = mod_p_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32 (A, poly[k-1]), _mm512_mullo_epi32 (B, poly[k])), mu, pv);
            poly[0] = mod_p_epi32 (_mm512_mullo_epi32 (B, poly[0]), mu, pv); deg++;
        }
        for ( int t = 0 ; t < 6-i ; t++ ) {               // *(Cx+D)
            for ( int k = deg+1 ; k >= 1 ; k-- )
                poly[k] = mod_p_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32 (C, poly[k-1]), _mm512_mullo_epi32 (D, poly[k])), mu, pv);
            poly[0] = mod_p_epi32 (_mm512_mullo_epi32 (D, poly[0]), mu, pv); deg++;
        }
        __m512i vfi = _mm512_set1_epi32 (fi);
        for ( int k = 0 ; k < 7 ; k++ )
            out[k] = mod_p_epi32 (_mm512_add_epi32 (out[k], _mm512_mullo_epi32 (vfi, poly[k])), mu, pv);
    }
    for ( int k = 0 ; k < 7 ; k++ ) g[k] = out[k];
}

// SoA square-scaling + pack: for the 16 substituted curves g[k][16] and each square SQ[j], emit the
// 16 packed residues pack(SQ[j]*g[.][m]) (m = 0..15).  16*nsq residues, byte c = (SQ[j]*g[c]) mod p
// OR'd into byte c of the 16 int64 lanes (two 8-lane halves).  Plenty of ILP across M's/coeffs/squares.
static inline long g2_scale_pack_soa (int64_t *o, __m512i g[7], const uint32_t *SQ, long nsq,
                                      __m512i mu, __m512i pv)
{
    long k = 0;
    for ( long j = 0 ; j < nsq ; j++ ) {
        __m512i s = _mm512_set1_epi32 (SQ[j]);
        __m512i lo = _mm512_setzero_si512 (), hi = _mm512_setzero_si512 ();
        for ( int c = 0 ; c < 7 ; c++ ) {
            __m512i v = mod_p_epi32 (_mm512_mullo_epi32 (s, g[c]), mu, pv);     // 16 reduced bytes < p < 128
            lo = _mm512_or_si512 (lo, _mm512_slli_epi64 (_mm512_cvtepu32_epi64 (_mm512_castsi512_si256 (v)),        8*c));
            hi = _mm512_or_si512 (hi, _mm512_slli_epi64 (_mm512_cvtepu32_epi64 (_mm512_extracti64x4_epi64 (v, 1)), 8*c));
        }
        _mm512_storeu_si512 ((__m512i*)(o+k), lo); k += 8;
        _mm512_storeu_si512 ((__m512i*)(o+k), hi); k += 8;
    }
    return k;
}

// Dedup-free GL2(F_p)-orbit (PGL2 x square-scaling) of the sextic f, returned SORTED ascending in
// o[0..n) -- byte-identical SET to g2_iso_class.  Instead of the BFS's ~log(orbit) per-level qsorts,
// it enumerates the orbit directly as { s*(f o M) : M in a PGL2 transversal, s in (F_p*)^2 } -- which
// is exactly the orbit (validated set-equal to the BFS closure in prototype/g2_orbit_dedupfree.py for
// p=5..23, all seeds incl. aut>2).  For the generic aut=2 curve the stabilizer is trivial so every
// (M,s) gives a distinct poly (no dups); for the rare aut=2k>2 each appears k times -- a SINGLE final
// sort+unique collapses both, so there is no per-level resorting.  PGL2 transversal (|PGL2|=p(p^2-1)):
//   c=0 affine     [[u,v],[0,1]]   u in F_p*, v in F_p          (p(p-1) maps)
//   c=1 non-affine [[a,b],[1,d]]   a,d in F_p, b != a*d         (p^2(p-1) maps)
// Generation only (no sort/dedup): writes the raw PGL2xsquare transversal of f to o[0..k) WITH
// multiplicity (k = gl2/2 = |PGL2|*(p-1)/2 entries), returns k.  g2_orbit_df sorts+dedups this; the
// streamed-build count phase instead does a single mult-count + group-membership pass over it (no
// memory-bound sort), since osz = k / (#transversal entries == seed).
static long g2_orbit_raw (char o[], const char f[8], uint32_t p, uint64_t pinv)
{
    uint32_t r = primitive_roots[p], r2 = b32_sqr (r, p, pinv);
    long nsq = (p-1)/2;                                    // |(F_p*)^2|
    uint32_t SQ[64]; { uint32_t s = 1; for ( long j = 0 ; j < nsq ; j++ ) { SQ[j] = s; s = b32_mul (s, r2, p, pinv); } }
    int64_t *Q = (int64_t *)o; long k = 0;
    uint32_t g[7];
    // The transversal is swept in batches of 16 M's through the structure-of-arrays SIMD path
    // (g2_subst_soa + g2_scale_pack_soa: 16 lanes = 16 M's, full ILP across M's/coeffs/squares); the
    // < 16 leftover M's go through the scalar emit.  (A per-M AVX-512 attempt was slower -- one M is a
    // single ~(p-1)/2-square batch with no ILP; the SoA-across-M sweep is what makes it pay.)
    __m512i mu = _mm512_set1_epi32 ((uint32_t)((1ULL<<32)/p)), pv = _mm512_set1_epi32 (p);
    uint32_t bA[16], bB[16], bC[16], bD[16]; int nb = 0;
    #define EMIT_SCALAR(A,B,C,D) do { \
        g2_subst (g, f, (A), (B), (C), (D), p, pinv); \
        uint32_t s_ = 1; \
        for ( long j_ = 0 ; j_ < nsq ; j_++ ) { \
            int64_t val_ = 0; \
            for ( int c_ = 6 ; c_ >= 0 ; c_-- ) val_ = (val_<<8) | b32_mul (s_, g[c_], p, pinv); \
            Q[k++] = val_; s_ = b32_mul (s_, r2, p, pinv); \
        } \
    } while (0)
    #define ADDM(A,B,C,D) do { \
        bA[nb]=(A); bB[nb]=(B); bC[nb]=(C); bD[nb]=(D); nb++; \
        if ( nb == 16 ) { \
            __m512i gv[7]; \
            g2_subst_soa (gv, _mm512_loadu_si512(bA), _mm512_loadu_si512(bB), _mm512_loadu_si512(bC), _mm512_loadu_si512(bD), f, mu, pv); \
            k += g2_scale_pack_soa (Q+k, gv, SQ, nsq, mu, pv); nb = 0; \
        } \
    } while (0)
    for ( uint32_t u = 1 ; u < p ; u++ ) for ( uint32_t v = 0 ; v < p ; v++ ) ADDM (u, v, 0, 1);
    for ( uint32_t a = 0 ; a < p ; a++ ) for ( uint32_t d = 0 ; d < p ; d++ ) {
        uint32_t ad = b32_mul (a, d, p, pinv);
        for ( uint32_t b = 0 ; b < p ; b++ ) if ( b != ad ) ADDM (a, b, 1, d);
    }
    for ( int m = 0 ; m < nb ; m++ ) EMIT_SCALAR (bA[m], bB[m], bC[m], bD[m]);
    #undef ADDM
    #undef EMIT_SCALAR
    return k;
}

// Dedup-free GL2-orbit, SORTED ascending in o[0..n): the raw transversal then one radix sort + unique.
// (The scan's load_stream and the materialization need this sorted/deduped form.)
static long g2_orbit_df (char o[], const char f[8], uint32_t p, uint64_t pinv)
{
    int64_t *Q = (int64_t *)o;
    long k = g2_orbit_raw (o, f, p, pinv);
    isort64 (Q, k);
    long w = 0;
    for ( long i = 0 ; i < k ; i++ ) if ( !i || Q[i] != Q[i-1] ) Q[w++] = Q[i];
    return w;
}

uint32_t *compute_pows (uint32_t p, uint64_t pinv)
{
    uint32_t *pows = malloc (8*p*sizeof(*pows));
    for ( int x = 0 ; x < p ; x++ ) {
        pows[8*x] = 1;
        for ( int i = 1, y = 1 ; i < 7 ; i++ ) pows[8*x+i] = y = b32_red (y*x, p, pinv);
    }
    return pows;
}

char *compute_ys (uint32_t p, uint64_t pinv)
{
    char *ys = calloc (7*p*p,1);
    for ( uint32_t x = 0 ; x < p ; x ++ ) ys[b32_red(x*x,p,pinv)]++;
    for ( int i = 1 ; i < 7*p ; i++ ) memcpy (ys+i*p,ys,p);
    return ys;
}

// pows[8*i+j] = i^j mod p for i in [0,p), j in [0,6], pts[i] = 1+kron(i,p) for i in [0,7*p^2]
// returns number of points on genus 2 curve y^2=f(x) over Fp (f(x) is assumed to be a squarefree quintic or sextic)
static inline int fastcount (uint32_t f[7], uint32_t p, uint32_t *pows, char *ys)
{
    int n = f[6] ? ys[f[6]] : 1;
    for ( int i = 0 ; i < p ; i++ ) n += ys[pows[8*i]*f[0]+pows[8*i+1]*f[1]+pows[8*i+2]*f[2]+pows[8*i+3]*f[3]+pows[8*i+4]*f[4]+pows[8*i+5]*f[5]+pows[8*i+6]*f[6]];
    return n;
}
static inline int fastcountws (uint32_t f[2], uint32_t p, uint32_t *pows, char *ys)
{
    int n = 1;
    for ( int i = 0 ; i < p ; i++ ) n += ys[pows[8*i]*f[0]+pows[8*i+1]*f[1]+pows[8*i+3]];
    return n;
}


char *compute_ys2 (uint32_t p, uint64_t pinv)
{
    char *ys = calloc(p*p+4,1);   // +4 pad: fastcount_d2_simd dword-gathers ys2[idx] at idx up to p*p-1
    uint32_t s = primitive_roots[p];
    for ( uint32_t x1 = 0 ; x1 < p ; x1++ ) for ( uint32_t x0 = 0 ; x0 < p ; x0++ ) ys[b32_red(x0*x1+x1*x0,p,pinv)*p + b32_red(x0*x0+s*x1*x1,p,pinv)]++;
    return ys;
}

// this could be made faster but that won't make much of a difference
static inline int fastcount_d2 (uint32_t f[7], uint32_t p, uint64_t pinv, char *ys)
{
    uint32_t s = primitive_roots[p];
    int n = f[6] ? 2 : 1;
    
    for ( uint32_t x1 = 0 ; x1 < p ; x1++ ) {
        for ( uint32_t x0 = 0 ; x0 < p ; x0++ ) {
            // compute f(x) = f(x1*z+x0) where z = sqrt(s) is our extension element, F_p^2 = F[z]/(z^2-s)
            uint32_t y1 = 0, y0 = f[6];
            uint32_t t0 = b32_red(x0*y0+s*x1*y1+f[5],p,pinv), t1 = b32_red(x0*y1+x1*y0,p,pinv);  y0 = t0;  y1 = t1;
            t0 = b32_red(x0*y0+s*x1*y1+f[4],p,pinv), t1 = b32_red(x0*y1+x1*y0,p,pinv);  y0 = t0;  y1 = t1;
            t0 = b32_red(x0*y0+s*x1*y1+f[3],p,pinv), t1 = b32_red(x0*y1+x1*y0,p,pinv);  y0 = t0;  y1 = t1;
            t0 = b32_red(x0*y0+s*x1*y1+f[2],p,pinv), t1 = b32_red(x0*y1+x1*y0,p,pinv);  y0 = t0;  y1 = t1;
            t0 = b32_red(x0*y0+s*x1*y1+f[1],p,pinv), t1 = b32_red(x0*y1+x1*y0,p,pinv);  y0 = t0;  y1 = t1;
            t0 = b32_red(x0*y0+s*x1*y1+f[0],p,pinv), t1 = b32_red(x0*y1+x1*y0,p,pinv);  y0 = t0;  y1 = t1;
            n += ys[p*y1+y0];
        }
    }
    return n;
}

// SIMD #X(F_p^2) for y^2=f(x): byte-identical to fastcount_d2, vectorized 16-wide across x0 (x1
// scalar).  The F_p^2 Horner step is (y0,y1) <- (x0*y0 + (s*x1)*y1 + f[k], x0*y1 + x1*y0): y0,y1 stay
// reduced (< p), so x0*y0, sx1*y1, x0*y1, x1*y0 are each < p^2 and the summed-before-reduce operands
// are < 2p^2+p < 2^32 -- exact under the 32-bit Barrett mod_p_epi32.  ys2 is dword-gathered at
// idx = p*y1+y0 (< p^2; +4 pad in compute_ys2 covers the 3-byte dword overread) and masked to the
// low byte.  N2 (fastcount_d2) is ~91% of the streamed-generator build sweep; this is the lever.
static int fastcount_d2_simd (uint32_t f[7], uint32_t p, uint64_t pinv, char *ys2)
{
    uint32_t s = primitive_roots[p];
    int n = f[6] ? 2 : 1;
    __m512i mu = _mm512_set1_epi32 ((uint32_t)((1ULL<<32)/p)), pv = _mm512_set1_epi32 (p);
    __m512i iota = _mm512_setr_epi32 (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m512i ff = _mm512_setzero_si512 ();
    __m512i f6v = _mm512_set1_epi32 (f[6]), fkv[6];
    for ( int k = 0 ; k < 6 ; k++ ) fkv[k] = _mm512_set1_epi32 (f[k]);
    __m512i bytemask = _mm512_set1_epi32 (0xFF);
    __m512i acc = _mm512_setzero_si512 ();
    for ( uint32_t x1 = 0 ; x1 < p ; x1++ ) {
        uint32_t sx1 = b32_red ((uint64_t)s*x1, p, pinv);
        __m512i sx1v = _mm512_set1_epi32 (sx1), x1v = _mm512_set1_epi32 (x1);
        for ( uint32_t x0b = 0 ; x0b < p ; x0b += 16 ) {
            __mmask16 m = (x0b+16 <= p) ? (__mmask16)0xFFFF : (__mmask16)((1u<<(p-x0b))-1);
            __m512i x0v = _mm512_add_epi32 (_mm512_set1_epi32 (x0b), iota);
            __m512i y0 = f6v, y1 = ff;
            for ( int k = 5 ; k >= 0 ; k-- ) {
                __m512i ny0 = mod_p_epi32 (_mm512_add_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32 (x0v,y0), _mm512_mullo_epi32 (sx1v,y1)), fkv[k]), mu, pv);
                __m512i ny1 = mod_p_epi32 (_mm512_add_epi32 (_mm512_mullo_epi32 (x0v,y1), _mm512_mullo_epi32 (x1v,y0)), mu, pv);
                y0 = ny0; y1 = ny1;
            }
            __m512i idx = _mm512_add_epi32 (_mm512_mullo_epi32 (pv, y1), y0);
            __m512i g = _mm512_mask_i32gather_epi32 (ff, m, idx, (const int*)ys2, 1);
            acc = _mm512_add_epi32 (acc, _mm512_and_si512 (g, bytemask));
        }
    }
    return n + _mm512_reduce_add_epi32 (acc);
}

// f should be reduced mod p, we do not check that y^2=f(x) is a non-singular genus 2 curve, we just count points
static inline void g2_lpoly (int a[2], uint32_t f[7], uint32_t p, uint64_t pinv, char *ys, char *ys2, uint32_t *pows)
{
    a[0] = fastcount (f, p, pows, ys) - (int)(p+1);
    a[1] = (a[0]*a[0] - ((int)(p*p+1) - fastcount_d2 (f, p, pinv, ys2))) / 2;
}

// f1 and f2 should define squarefree cubicx x^3 + a*b + b mod p, we do not check f1(x) and f2(x) are square free and only look at linear and consant coeffs
static inline void g2_lpoly_product (int a[2], uint32_t f1[2], uint32_t f2[2], uint32_t p, uint64_t pinv, char *ys, char *ys2, uint32_t *pows)
{
    int a1 = fastcountws (f1, p, pows, ys) - (int)(p+1), a2 = fastcountws (f2, p, pows, ys) - (int)(p+1);
    a[0] = a1+a2;
    a[1] = 2*p + a1*a2;
}

// ============================ characteristic-2 point counting ============================
// Used to fold p=2 into the CRT enumeration for odd-conductor targets with good reduction
// at 2. At p=2 one cannot complete the square, so the curve y^2+h(x)y=f(x) genuinely depends
// on (f mod 2, h); we enumerate the smooth (f mod 2, h) models with the target L-poly at 2.
// F_q arithmetic, q in {2,4}: F4 element = a|(b<<1) for a+b*w, w^2=w+1 (validated in
// bench/charcount2_test.c against all of g2f2.txt and an independent Jacobian smoothness check).
static inline int gf2_mul (int x, int y, int q)
{
    if ( q == 2 ) return (x&y)&1;
    int a=x&1, b=(x>>1)&1, c=y&1, d=(y>>1)&1;
    return ((a&c)^(b&d)) | (((a&d)^(b&c)^(b&d))<<1);            // (ac+bd) + (ad+bc+bd)w, w^2=w+1
}
static inline int gf2_inv (int x, int q) { if ( q==2 ) return 1; static const int t[4]={0,1,3,2}; return t[x]; }
static inline int gf2_tr  (int x, int q) { return q==2 ? (x&1) : ((x>>1)&1); }   // Tr_{F_q/F_2}
static inline int gf2_evalpoly (const int *c, int deg, int x, int q)
    { int r=0; for ( int i=deg ; i>=0 ; i-- ) r = gf2_mul(r,x,q) ^ (c[i]&1); return r; }

// #C(F_q) for y^2+h(x)y=f(x): per x, h(x)=0 -> 1 root, else z^2+z=f/h^2 has 2 roots iff Tr=0;
// plus the point(s) at infinity (leading coeffs h3,f6).
static int char2_pointcount (const int f[7], const int h[4], int q)
{
    int N = 0;
    for ( int x = 0 ; x < q ; x++ ) {
        int hx = gf2_evalpoly(h,3,x,q), fx = gf2_evalpoly(f,6,x,q);
        if ( !hx ) N += 1;
        else { int iv = gf2_inv(hx,q); if ( gf2_tr(gf2_mul(fx,gf2_mul(iv,iv,q),q),q)==0 ) N += 2; }
    }
    int h3=h[3]&1, f6=f[6]&1;
    if ( !h3 ) N += 1;
    else { int iv = gf2_inv(h3,q); if ( gf2_tr(gf2_mul(f6,gf2_mul(iv,iv,q),q),q)==0 ) N += 2; }
    return N;
}
// L-poly at 2: a1=#C(F2)-3, a2=(#C(F4)-5+a1^2)/2. Returns 0 ok, -1 if a2 non-integral.
static int char2_lpoly (const int f[7], const int h[4], int *a1, int *a2)
{
    int C2 = char2_pointcount(f,h,2), C4 = char2_pointcount(f,h,4);
    *a1 = C2 - 3;
    int num = C4 - 5 + (*a1)*(*a1);
    if ( num & 1 ) return -1;
    *a2 = num/2;
    return 0;
}
// smooth genus-2 reduction at 2 <=> integer discriminant of the {0,1}-lift is odd (the disc is
// a universal poly in the coeffs, reduction mod 2 commutes). Reuses the project's discriminant.
static int char2_smooth (const int f[7], const int h[4])
{
    long F[7], H[4];
    int df=-1, dh=-1;
    for ( int i=6 ; i>=0 ; i-- ) if ( f[i]&1 ) { df=i; break; }
    for ( int i=3 ; i>=0 ; i-- ) if ( h[i]&1 ) { dh=i; break; }
    if ( df < 0 ) return 0;                                      // f==0: y(y+h)=0 is reducible
    int degg = df > 2*dh ? df : 2*dh;                            // deg(4f+h^2): genus 2 needs {5,6}
    if ( degg < 5 || degg > 6 ) return 0;                        // (dh=3 supplies degree 6 even if deg f<5)
    for ( int i=0 ; i<7 ; i++ ) F[i] = f[i]&1;
    for ( int i=0 ; i<4 ; i++ ) H[i] = h[i]&1;
    mpz_t D; mpz_init(D);
    i_hyperelliptic_curve_discriminant (D, F, df, H, dh, 0);
    int odd = mpz_odd_p(D) ? 1 : 0;
    mpz_clear(D);
    return odd;
}
#ifndef SIEVE_B
#define SIEVE_B 256   // candidate batch (multiple of 32). Override with -DSIEVE_B=N.
#endif
// Max p=2 fold models per odometer position (lane count). Smooth fold: n2<=32 (one 32-lane pass).
// Multiple of 32; must be <= SIEVE_B so a full position fits the candidate batch.
#define NMODELS_MAX 192
#if NMODELS_MAX > SIEVE_B
#error "NMODELS_MAX must be <= SIEVE_B"
#endif
// One p=2 model: parity vector phi = f mod 2, and the hs[]-index k of its h-model.
struct p2model { char phi[7]; int k; };
// Enumerate all smooth (phi, k) models over the 10 hs[] reps with L-poly (a1,a2) at 2.  Under
// twists, the p=2 trace matches up to sign exactly as at every other prime, so BOTH (a1,a2) and
// (-a1,a2) models are folded in -- without this a quadratic twist whose a1 is sign-flipped at 2
// is rejected by the fold (only --pskip 2 admitted it; the bug).
// Returns n2 (<= 32, fits one 32-lane int16 register). Order: by k then by phi (deterministic).
static int char2_models (struct p2model *models, int a1, int a2, int twists)
{
    int n2 = 0;
    for ( int k = 0 ; k < 10 ; k++ ) {
        int hk[4] = { (int)hs[k][0], (int)hs[k][1], (int)hs[k][2], (int)hs[k][3] };
        for ( int fb = 0 ; fb < 128 ; fb++ ) {
            int phi[7]; for ( int j=0 ; j<7 ; j++ ) phi[j] = (fb>>j)&1;
            int g1, g2;
            if ( char2_lpoly(phi,hk,&g1,&g2)==0 && (g1==a1 || (twists && g1==-a1)) && g2==a2 && char2_smooth(phi,hk) ) {
                if ( n2 >= NMODELS_MAX ) { fprintf (stderr, "Error: more than NMODELS_MAX=%d p=2 fold models.\n", NMODELS_MAX); exit(1); }
                for ( int j=0 ; j<7 ; j++ ) models[n2].phi[j] = (char)phi[j];
                models[n2].k = k;
                n2++;
            }
        }
    }
    return n2;
}

struct prime_context {
    uint32_t p;
    int32_t i4;
    uint64_t pinv;
    int a[2];       // coefficients a1 and a2 of L-poly Lp(T) = p^2*T^4 + a1*p*T^3 + a2*T^2 + a1*T + 1
    int pts,tpts;   // p+1-a[0], p+1+a[0]
    char *c;        // list of curve equations, each  is stored in 8 byes (1 byte per coefficient plus a padding  byte)
    long n;         // n is number of curves over Fp with L-poly Lp(T)  
    double r;       // n/p^(9/2)
    uint64_t *b;    // bitmmap representing subset of curves over Fp with L-poly Lp(T)
    char *ys;       // ys[n] = 1+kron(n,p) for 0 <= n < 7*p*p
    char *ys2;      // ys[a*p+b] = 1+kron(a*r+b,Fp^2) for 0 <= a,b < p
    uint32_t *pows; // precomputed a^0,...a6 for a in Fp (with one padding entry so each set of pows seperated by 8)
    uint64_t m;     // product of previous primes
    uint64_t minv;  // 1/m mod p
    uint32_t recip16;   // floor(2^16/p): precomputed Barrett constant (32-bit mullo for the CRT setup; 16-bit mulhi for the bitmap sieve)
    int16_t bias16;     // for bitmap primes: p*((2m)/p+1), the bias added before the 16-bit Barrett (low 16 bits matter; wraps cleanly for the few values that overflow int16)
    char *cv;       // precomputed (i4 * c) mod p in [0,p) per residue, same 8-byte layout as c[]; replaces the per-tcnt blockA reduction with a load
    char hh[10][8]; // -h^2/4 mod p
    char fp[8];     // equation of given curve (if specified)
    long x;         // x is the index into the list of curve equations for the Lpoly Lp(T) that matches the  given curve (if any)
    int a1only;
    char *reps;     // on-demand mode (g2_build_reps): orbit reps (8 bytes each) cached from the counting pass
    long nreps;     // number of cached on-demand reps (the CRT build re-expands them like file reps)
    int streamed;   // generator built reps-only and never materialized: its n_p members are streamed at
                    // scan time as the top CRT (outer odometer) digit via load_stream; exempt from MAXN
    long *orbofs;   // streamed only: orbofs[i] = cumulative member count before orbit i; orbofs[nreps] = n
} recs[MAXFACTORS], vrecs[MAXFACTORS];

// Engine behaviors set from the command line in main:
static int g_estimate  = 0;   // --estimate: timing probe + projection, emit no candidates, exit
static FILE *g_outf = 0;      // candidate stream: stdout, or the -o <file> (line-buffered)

int rcmpn (const void *a, const void *b)
    { return ((struct prime_context *)a)->n < ((struct prime_context *)b)->n ? -1 : ( ((struct prime_context *)a)->n  > ((struct prime_context *)b)->n ? 1 : 0 ); }

int rcmpp (const void *a, const void *b)
    { return ((struct prime_context *)a)->p < ((struct prime_context *)b)->p ? -1 : ( ((struct prime_context *)a)->p  > ((struct prime_context *)b)->p ? 1 : 0 ); }

// ---------------- on-demand, target-specific S_p construction (no g2f<p>.txt) ----------------
// This is the only build path (the g2f file-reading path is gone): S_p is built directly --
// enumerate the iso-class representatives of genus-2 curves
// y^2 = f (f squarefree, deg 5 or 6) whose L-poly coeffs (a1,a2) match the target, WITHOUT the
// precomputed file.  Method (validated byte-identical to g2f<p>.txt by prototype/g2_orbit_reps.py at
// p = 3,5,7,11,13):
//   * Sweep a small parameter family of sextic forms that hits every GL2(F_p)-x-square-scaling orbit:
//     the dim-4 covering family {f6 in {1,nu}, f5=0, f4 in {0,1,nu}} x (f3,f2,f1,f0 free) (size 6 p^4)
//     for p >= 7 (every orbit has a depressed-monic deg-6 member: p+1>6 gives a rational non-root, and
//     p|6 excluded lets a translation depress f5; the residual scaling x->a x normalizes f4's square
//     class).  For p <= 5 (p|6, and deg-5-only orbits exist) brute every squarefree deg-5/6 form (p^7,
//     tiny).  M_2 has dim 2g-1 = 3, so this OVER-covers by one dim (the unused inversion x->1/x); the
//     orbit dedup below removes the redundancy.
//   * The target is a SINGLE (a1,a2) [twist: also (-a1,a2)], so matching forms are sparse: filter on
//     N1 = p+1+a1 first (one fastcount; two values under twist), compute N2 only for N1-survivors.
//   * Dedup the (few thousand) matching forms into orbits: for each not-yet-consumed form, expand its
//     full GL2 x scaling orbit (g2_iso_class), binary-search each orbit member back into the sorted
//     match list and mark it consumed -- so each matching orbit is expanded exactly once.  One seed
//     per orbit is kept as the rep (any member works; the build loop re-expands it like a file rep).
// Returns the number of orbit reps; *reps_out = reps (8 bytes each, the g2f rep layout); *ntop_out =
// the orbit-expanded total (= ctx->n, already folding the -a1 family under twist).

// modular squarefree test for a deg-d (d in {5,6}) form g reduced in [0,p): gcd(g,g') is constant
static int g2_sqfree_modp (const uint32_t g[7], int d, uint32_t p, uint64_t pinv)
{
    uint32_t bufa[7], bufb[7], *A = bufa, *B = bufb;
    int da = d, db;
    for ( int i = 0 ; i <= d ; i++ ) A[i] = g[i];
    for ( int i = 1 ; i <= d ; i++ ) B[i-1] = b32_red ((uint64_t)i*g[i], p, pinv);
    for ( db = d-1 ; db >= 0 && !B[db] ; db-- );
    if ( db < 0 ) return 0;                      // g' = 0: g is a p-th power (p <= 5 only), not squarefree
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

struct g2match { char *buf; long n, cap; };
static inline void g2match_push (struct g2match *m, int64_t v)
{
    if ( m->n == m->cap ) { m->cap = m->cap ? 2*m->cap : 1024; m->buf = realloc (m->buf, 8*m->cap); }
    *(int64_t *)(m->buf + 8*m->n) = v; m->n++;
}

// test one sextic form (bytes f[0..6], f[7]=0) against the target; push its packed int64 to *mt if it matches
static inline void g2_try_form (struct g2match *mt, const char fb[8], uint32_t p, uint64_t pinv,
                                char *ys, char *ys2, uint32_t *pows, int ta1, int ta2, int twist)
{
    uint32_t fu[7]; for ( int i = 0 ; i < 7 ; i++ ) fu[i] = (unsigned char)fb[i];
    int n1 = fastcount (fu, p, pows, ys);
    int a1c = n1 - (int)(p+1);
    if ( a1c != ta1 && (!twist || a1c != -ta1) ) return;
    int n2 = fastcount_d2_simd (fu, p, pinv, ys2);   // ~4-5x the scalar fastcount_d2; N2 dominates the build sweep
    int a2c = (a1c*a1c - ((int)(p*p+1) - n2)) / 2;
    if ( a2c != ta2 ) return;
    g2match_push (mt, *(const int64_t *)fb);
}

// Discriminant of the deg-6 sextic c[0..6] (c6 != 0) mod p, up to a uniform nonzero constant:
// Res(f, f')/c6 via the 11x11 Sylvester determinant (Gaussian elimination, sign-tracked).  Used only
// inside the orbit key J2^5/disc, where any uniform constant cancels across an orbit.
static uint32_t g2_disc (const int64_t c[7], uint32_t p, uint64_t pinv)
{
    uint32_t S[11][11] = {{0}};
    uint32_t fp[6]; for ( int k = 0 ; k < 6 ; k++ ) fp[k] = b32_red_si ((int64_t)(k+1)*c[k+1], p, pinv);   // f' (deg 5)
    for ( int i = 0 ; i < 5 ; i++ ) for ( int j = 0 ; j <= 6 ; j++ ) S[i][i+j]   = b32_red_si (c[6-j], p, pinv);
    for ( int i = 0 ; i < 6 ; i++ ) for ( int j = 0 ; j <= 5 ; j++ ) S[5+i][i+j] = fp[5-j];
    uint32_t det = 1;
    for ( int col = 0 ; col < 11 ; col++ ) {
        int piv = -1; for ( int r = col ; r < 11 ; r++ ) if ( S[r][col] ) { piv = r; break; }
        if ( piv < 0 ) return 0;
        if ( piv != col ) { for ( int cc = 0 ; cc < 11 ; cc++ ) { uint32_t t = S[col][cc]; S[col][cc] = S[piv][cc]; S[piv][cc] = t; } det = det ? p-det : 0; }
        det = b32_mul (det, S[col][col], p, pinv);
        uint32_t inv = b32_exp_ui (S[col][col], p-2, p, pinv);
        for ( int r = col+1 ; r < 11 ; r++ ) if ( S[r][col] ) {
            uint32_t f = b32_mul (S[r][col], inv, p, pinv);
            for ( int cc = col ; cc < 11 ; cc++ ) S[r][cc] = b32_red ((uint64_t)S[r][cc] + (uint64_t)(p-f)*S[col][cc], p, pinv);
        }
    }
    return b32_mul (det, b32_exp_ui ((uint32_t)(c[6]%p), p-2, p, pinv), p, pinv);   // /c6
}

// Igusa-Clebsch invariants I2,I4,I6 of the deg-6 sextic c[0..6] over F_p -- a direct port of
// Sutherland's igusa.c (mpz_poly_igusa_clebsch_inv) to b32.h modular arithmetic (much faster than the
// GMP version: no bignums).  Linear-in-product subexpressions are accumulated in int64 (each product
// is < p < 2^14, the integer coefficients fit, the sums fit int64) and reduced once with b32_red_si.
static void g2_ic_inv (const int64_t c[7], uint32_t p, uint64_t pinv, uint32_t *pI2, uint32_t *pI4, uint32_t *pI6)
{
    uint32_t f0=c[0],f1=c[1],f2=c[2],f3=c[3],f4=c[4],f5=c[5],f6=c[6];
    #define MM(a,b) b32_mul((a),(b),p,pinv)
    #define MR(x)   b32_red_si((int64_t)(x),p,pinv)
    uint32_t f12=MM(f1,f1),f22=MM(f2,f2),f32=MM(f3,f3),f42=MM(f4,f4),f52=MM(f5,f5);
    uint32_t f06=MM(f0,f6),f13=MM(f1,f3),f14=MM(f1,f4),f15=MM(f1,f5),f16=MM(f1,f6);
    uint32_t f23=MM(f2,f3),f24=MM(f2,f4),f25=MM(f2,f5),f26=MM(f2,f6);
    uint32_t f34=MM(f3,f4),f35=MM(f3,f5),f36=MM(f3,f6),f45=MM(f4,f5),f46=MM(f4,f6);
    *pI2 = MR(-240LL*f06 + 40*f15 - 16*f24 + 6*f32);
    uint32_t w1,w2,w3,w4;
    // I4
    w1 = MM(MR(1620LL*f06 - 540*f15 - 504*f24 + 324*f32), f6);
    w1 = MR((int64_t)w1 + (int64_t)MM(MR(300LL*f25 - 180*f34), f5));
    w1 = MR((int64_t)w1 + 48LL*MM(f4,f42));
    w1 = MM(w1, f0);
    w2 = MM(MR(300LL*f14 - 180*f23), f6); w2 = MR((int64_t)w2 - 12LL*MM(f3,f42)); w1 = MR((int64_t)w1 + (int64_t)MM(w2,f1));
    w1 = MR((int64_t)w1 + (int64_t)MM(MR(4LL*f24 - 80*f15 + 36*f32), f15));
    w1 = MR((int64_t)w1 + (int64_t)MM(MR(48LL*f26 - 12*f35 + 4*f42), f22));
    *pI4 = w1;
    // I6
    w1 = MM(MR(59940LL*f15 - 119880*f06 + 20664*f24 - 10044*f32), f06);
    w2 = MM(MR(3060LL*f34 - 18600*f25), f5); w2 = MR((int64_t)w2 - 96LL*MM(f4,f42)); w2 = MM(w2,f0); w1 = MR((int64_t)w1 + (int64_t)w2);
    w1 = MR((int64_t)w1 - 18600LL*MM(f14,f16) - 2240LL*MM(f15,f15) + 3060LL*MM(f13,f26) + 3472LL*MM(f14,f25));
    w1 = MM(w1, f06);
    w2 = MM(MR(2250LL*MM(f35,f52) - 900LL*MM(f42,f52)), f0);
    w3 = MR(1600LL*MM(f25,f52) + 1818LL*MM(f35,f36) - 876LL*MM(f34,f46) - 1860LL*MM(f34,f52) + 616LL*MM(f42,f45)); w2 = MR((int64_t)w2 + (int64_t)MM(w3,f1));
    w3 = MM(MR(424LL*f42 - 96*f26 - 876*f35), f26);
    w3 = MR((int64_t)w3 - 640LL*MM(f24,f52) - 468LL*MM(f32,f46) + 330LL*MM(f32,f52));
    w3 = MR((int64_t)w3 + (int64_t)MM(MR(492LL*f35 - 160*f42), f42)); w3 = MM(w3,f2); w2 = MR((int64_t)w2 + (int64_t)w3);
    w3 = MM(MR(162LL*f36 - 198*f45), f32); w3 = MR((int64_t)w3 + 60LL*MM(f34,f42)); w3 = MM(w3,f3); w2 = MR((int64_t)w2 + (int64_t)w3);
    w1 = MR((int64_t)w1 + (int64_t)MM(w2,f0));
    w2 = MM(MR(2250LL*f36 + 1600*f45), f6); w2 = MR((int64_t)w2 - 320LL*MM(f5,f52)); w2 = MM(w2,f1);
    w2 = MR((int64_t)w2 - 900LL*MM(f26,f26) - 1860LL*MM(f25,f36) - 640LL*MM(f26,f42) + 64LL*MM(f24,f52) + 330LL*MM(f32,f46) + 176LL*MM(f35,f35) + 26LL*MM(f35,f42) - 36LL*MM(f42,f42));
    w1 = MR((int64_t)w1 + (int64_t)MM(w2,f12));
    w2 = MM(MR(616LL*f25 + 492*f34), f6); w3 = MM(MR(26LL*f35 + 28*f42), f5); w2 = MR((int64_t)w2 + (int64_t)w3); w2 = MM(w2,f22);
    w3 = MM(MR(76LL*f42 - 238*f35), f4); w3 = MR((int64_t)w3 - 198LL*MM(f32,f6)); w3 = MM(w3,f23); w2 = MR((int64_t)w2 + (int64_t)w3);
    w4 = MM(MR(72LL*f35 - 24*f42), f32); w4 = MM(w4,f3); w2 = MR((int64_t)w2 + (int64_t)w4); w1 = MR((int64_t)w1 + (int64_t)MM(w2,f1));
    w2 = MM(MR(60LL*f36 + 76*f45), f3); w2 = MR((int64_t)w2 - 24LL*MM(f4,f42)); w2 = MM(w2,f2);
    w3 = MM(MR(160LL*f46 + 36*f52), f22); w2 = MR((int64_t)w2 - (int64_t)w3);
    w3 = MM(MR(8LL*f42 - 24*f35), f32); w2 = MR((int64_t)w2 + (int64_t)w3); w1 = MR((int64_t)w1 + (int64_t)MM(w2,f22));
    *pI6 = w1;
    #undef MM
    #undef MR
}

// GL2(F_p)-orbit key for a deg-6 match: the three absolute Igusa-Clebsch invariants
// (I2^5, I2^3*I4, I2^2*I6)/I10 packed into 64 bits.  Each is weight-0 (GL2 + scaling invariant), so
// the triple is constant on the whole isomorphism class and separates orbits essentially completely
// (3 invariants for the 3-dim moduli) -- one group per orbit.  Collisions (extra automorphisms / a1=0)
// are still possible and handled by the within-group loop in g2_build_reps.  (I10 uses g2_disc, the
// discriminant up to a uniform constant, which cancels.)
static inline uint64_t g2_orbit_key (int64_t mv, uint32_t p, uint64_t pinv)
{
    int64_t c[7]; for ( int i = 0 ; i < 7 ; i++ ) c[i] = (mv >> (8*i)) & 0xff;
    uint32_t d = g2_disc (c, p, pinv);
    if ( ! d ) return (uint64_t)mv;   // disc==0 (deg-5 image / non-squarefree): unique key, never groups
    uint32_t I2, I4, I6; g2_ic_inv (c, p, pinv, &I2, &I4, &I6);
    uint32_t invd = b32_exp_ui (d, p-2, p, pinv);
    uint32_t I2_2 = b32_mul (I2, I2, p, pinv), I2_3 = b32_mul (I2_2, I2, p, pinv);
    uint64_t G0 = b32_mul (b32_mul (I2_2, I2_3, p, pinv), invd, p, pinv);   // I2^5/disc
    uint64_t G1 = b32_mul (b32_mul (I2_3, I4,   p, pinv), invd, p, pinv);   // I2^3 I4/disc
    uint64_t G2 = b32_mul (b32_mul (I2_2, I6,   p, pinv), invd, p, pinv);   // I2^2 I6/disc
    return G0 | (G1 << 16) | (G2 << 32);   // p < 16378 < 2^14, so the three pack disjointly
}

// Build the orbit-min representatives of S_p (the F_p iso classes with the target L-poly), reps-only:
// memory is bounded by the #matching covering-family forms and #orbits, NOT by n_p (= sum of orbit
// sizes), so this is the SAME call whether the prime is materialized or streamed.  *reps_out gets the
// canonical ascending orbit-min reps (8 bytes each), *ntop_out gets n_p.  If orbofs_out != NULL it
// additionally gets orbofs[0..nreps] with orbofs[i] = cumulative member count before orbit i and
// orbofs[nreps] = n_p -- the prefix-sum table a streamed top CRT digit needs to map a global member
// index to its orbit (load_stream).  Returns the number of orbit reps (nreps).
static long g2_build_reps (struct prime_context *ctx, int twist, int nthreads, char **reps_out, long *ntop_out, long **orbofs_out)
{
    uint32_t p = ctx->p; uint64_t pinv = ctx->pinv;
    int ta1 = ctx->a[0], ta2 = ctx->a[1];
    char *ys = ctx->ys, *ys2 = ctx->ys2; uint32_t *pows = ctx->pows;
    if ( nthreads < 1 ) nthreads = 1;
    twist = twist && ta1;                         // a1==0: the -a1 family coincides with a1 (no twist split)

    double t_dbg = (getenv("G2_BUILD_PROFILE") ? get_time() : 0);
    struct g2match *mts = calloc (nthreads, sizeof(*mts));
    if ( p <= 5 ) {
        // brute: every squarefree deg-5/6 form (p^7, tiny).  Parallelize over the (f6,f5) prefix.
        #pragma omp parallel num_threads(nthreads)
        {
            int tid = omp_get_thread_num();
            struct g2match *mt = mts + tid;
            for ( uint32_t pre = 0 ; pre < p*p ; pre++ ) {
                if ( (int)(pre % omp_get_num_threads()) != tid ) continue;   // the actual team, which may be smaller than nthreads
                uint32_t f6 = pre / p, f5 = pre % p;
                int d = f6 ? 6 : (f5 ? 5 : 4);
                if ( d < 5 ) continue;            // deg < 5: not a genus-2 model
                char fb[8] = {0}; fb[6] = (char)f6; fb[5] = (char)f5;
                for ( uint32_t f4 = 0 ; f4 < p ; f4++ ) for ( uint32_t f3 = 0 ; f3 < p ; f3++ )
                for ( uint32_t f2 = 0 ; f2 < p ; f2++ ) for ( uint32_t f1 = 0 ; f1 < p ; f1++ )
                for ( uint32_t f0 = 0 ; f0 < p ; f0++ ) {
                    uint32_t g[7] = { f0, f1, f2, f3, f4, f5, f6 };
                    if ( ! g2_sqfree_modp (g, d, p, pinv) ) continue;
                    fb[4]=(char)f4; fb[3]=(char)f3; fb[2]=(char)f2; fb[1]=(char)f1; fb[0]=(char)f0;
                    g2_try_form (mt, fb, p, pinv, ys, ys2, pows, ta1, ta2, twist);
                }
            }
        }
    } else {
        // dim-4 covering family: f6 in {1,nu}, f5=0, f4 in {0,1,nu}, f3..f0 free.  Parallelize over
        // the (f6,f4,f3) prefix (6p chunks); the inner f2,f1,f0 sweep is the bulk.
        uint32_t nu = 0; for ( uint32_t v = 2 ; v < p ; v++ ) if ( ! ys[v] ) { nu = v; break; }
        uint32_t f6tab[2] = { 1, nu }, f4tab[3] = { 0, 1, nu };
        long npre = 6L*p;
        #pragma omp parallel num_threads(nthreads)
        {
            int tid = omp_get_thread_num();
            struct g2match *mt = mts + tid;
            for ( long pre = 0 ; pre < npre ; pre++ ) {
                if ( (int)(pre % omp_get_num_threads()) != tid ) continue;   // the actual team, which may be smaller than nthreads
                uint32_t f6 = f6tab[pre/(3*p)], f4 = f4tab[(pre/p)%3], f3 = pre % p;
                char fb[8] = {0}; fb[6]=(char)f6; fb[5]=0; fb[4]=(char)f4; fb[3]=(char)f3;
                for ( uint32_t f2 = 0 ; f2 < p ; f2++ ) for ( uint32_t f1 = 0 ; f1 < p ; f1++ )
                for ( uint32_t f0 = 0 ; f0 < p ; f0++ ) {
                    uint32_t g[7] = { f0, f1, f2, f3, f4, 0, f6 };
                    if ( ! g2_sqfree_modp (g, 6, p, pinv) ) continue;
                    fb[2]=(char)f2; fb[1]=(char)f1; fb[0]=(char)f0;
                    g2_try_form (mt, fb, p, pinv, ys, ys2, pows, ta1, ta2, twist);
                }
            }
        }
    }
    // merge per-thread match lists, sort, dedup (the two twist families / deg-5/6 brute can repeat a form)
    if ( getenv("G2_BUILD_PROFILE") ) { fprintf(stderr, "[build p=%u] sweep %.3fs\n", p, get_time()-t_dbg); t_dbg = get_time(); }
    long nm = 0; for ( int t = 0 ; t < nthreads ; t++ ) nm += mts[t].n;
    int64_t *M = malloc (8*(nm>0?nm:1)); long k = 0;
    for ( int t = 0 ; t < nthreads ; t++ ) { if ( mts[t].n ) memcpy (M+k, mts[t].buf, 8*mts[t].n); k += mts[t].n; free (mts[t].buf); }
    free (mts);
    qsort (M, nm, 8, ccmp);
    { long w = 0; for ( long i = 0 ; i < nm ; i++ ) if ( !i || M[i] != M[i-1] ) M[w++] = M[i]; nm = w; }

    // Orbit dedup via a GL2-orbit-CONSTANT key (J2^5/disc): sort the matches by key so every orbit's
    // matches are contiguous, then a thread OWNS a whole key-group and expands each of its orbits
    // exactly ONCE.  No cross-thread claim race -> the optimistic scheme's redundancy (nraw growing
    // with thread count, ~2x at 32t) is gone (nraw -> nreps).  Because the key is an isomorphism
    // invariant it NEVER splits an orbit across groups; the only failure mode is a same-key-different-
    // orbit collision (extra automorphisms, or a1=0 -- rare), which just puts >1 orbit in a group and
    // is handled by the serial within-group loop.  rep = least matching member (orbit-min over M);
    // within-group marking is exact for a correct key, so (reps, ntop) stay byte-identical.
    long gl2 = (long)p*(p-1)*(p-1)*(p+1);
    int prof = getenv("G2_BUILD_PROFILE") != 0;
    struct mkey *MK = malloc ((nm>0?nm:1) * sizeof(*MK));
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    // For p <= 5 the brute sweep also matches deg-5 forms, which g2_orbit_key cannot group (their g2_disc
    // is 0, so each gets its own key): an orbit with several matching deg-5 forms was expanded once per
    // such form, repeating its members in S_p and every candidate built from them.  These sets are tiny
    // (<= 5^7 forms), so put them in one group, where the serial marking below is exact.
    for ( long i = 0 ; i < nm ; i++ ) { MK[i].key = p <= 5 ? 0 : g2_orbit_key (M[i], p, pinv); MK[i].mv = M[i]; }
    qsort (MK, nm, sizeof(*MK), mkey_cmp);
    long *gstart = malloc (((nm>0?nm:1)+1) * sizeof(long)); long ng = 0;
    for ( long i = 0 ; i < nm ; i++ ) if ( !i || MK[i].key != MK[i-1].key ) gstart[ng++] = i;
    gstart[ng] = nm;
    char *seen = calloc (nm>0?nm:1, 1);
    struct repsz *raw = malloc ((nm>0?nm:1) * sizeof(*raw)); long nraw = 0;
    uint64_t g_exp_cyc = 0, g_elem = 0; double g_tmax = 0;
    #pragma omp parallel num_threads(nthreads) reduction(+:g_exp_cyc,g_elem) reduction(max:g_tmax)
    {
        int64_t *orb = malloc (8L*3*gl2);
        double tt0 = prof ? get_time() : 0;
        #pragma omp for schedule(dynamic,1)
        for ( long g = 0 ; g < ng ; g++ ) {                  // one thread owns the whole key-group
            long lo = gstart[g], hi = gstart[g+1];
            for ( long i = lo ; i < hi ; i++ ) {
                if ( seen[i] ) continue;                     // group-private: no atomics needed
                char sd[8]; *(int64_t *)sd = MK[i].mv;
                uint64_t c0 = prof ? get_cycles() : 0;
                // Raw (unsorted) transversal -- no memory-bound per-orbit radix sort.  One pass:
                // osz = kraw / mult (mult = #transversal entries == seed, = |stabilizer|); and mark the
                // group-members in THIS orbit by binary-searching each transversal entry into the
                // group's MK slice (already sorted by mv via mkey_cmp's tie-break).  Byte-identical
                // (reps, ntop) to the sort+bsrch path; ~6x cheaper (the sort dominated the expand).
                long kraw = g2_orbit_raw ((char *)orb, sd, p, pinv);
                long mult = 0; int64_t rep = INT64_MAX; int64_t seed = MK[i].mv;
                for ( long r = 0 ; r < kraw ; r++ ) {
                    int64_t v = orb[r];
                    if ( v == seed ) mult++;
                    long a = lo, b = hi;                      // bsrch v in the sorted MK[lo,hi).mv
                    while ( a < b ) { long mid = (a+b)>>1; if ( MK[mid].mv < v ) a = mid+1; else b = mid; }
                    if ( a < hi && MK[a].mv == v && !seen[a] ) { seen[a] = 1; if ( v < rep ) rep = v; }
                }
                long osz = kraw / mult;
                if ( prof ) { g_exp_cyc += get_cycles()-c0; g_elem += osz; }
                long slot = __atomic_fetch_add (&nraw, 1, __ATOMIC_RELAXED);
                raw[slot].rep = rep; raw[slot].sz = osz;
            }
        }
        if ( prof ) { double tt = get_time()-tt0; if ( tt > g_tmax ) g_tmax = tt; }
        free (orb);
    }
    if ( prof ) fprintf (stderr, "[build p=%u]   expand=%.2fGc elem=%ld (%.0f cyc/elem) groups=%ld busiest-thread=%.2fs\n",
                         p, g_exp_cyc/1e9, g_elem, (double)g_exp_cyc/(g_elem>0?g_elem:1), ng, g_tmax);
    free (gstart); free (MK);
    // Merge thread discoveries: sort by rep, drop the rare raced duplicates (identical rep), and
    // emit reps in canonical ascending order with ntop = sum of distinct orbit sizes.
    qsort (raw, nraw, sizeof(*raw), repsz_cmp);
    char *reps = malloc (8*(nm>0?nm:1)); long nreps = 0, ntop = 0;
    long *orbofs = orbofs_out ? malloc ((nraw>0?nraw+1:2) * sizeof(long)) : NULL;   // orbofs[i] = members before orbit i
    for ( long i = 0 ; i < nraw ; i++ ) {
        if ( i && raw[i].rep == raw[i-1].rep ) continue;   // duplicate from a double-expanded orbit
        if ( orbofs ) orbofs[nreps] = ntop;                // cumulative offset before this orbit
        *(int64_t *)(reps + 8*nreps) = raw[i].rep; nreps++; ntop += raw[i].sz;
    }
    if ( orbofs ) orbofs[nreps] = ntop;                    // total (= n_p) sentinel
    if ( getenv("G2_BUILD_PROFILE") ) { fprintf(stderr, "[build p=%u] merge+sort+dedup %.3fs (nm=%ld nreps=%ld ntop=%ld nraw=%ld)\n", p, get_time()-t_dbg, nm, nreps, ntop, nraw); }
    free (raw); free (seen); free (M);
    *reps_out = reps; *ntop_out = ntop;
    if ( orbofs_out ) *orbofs_out = orbofs;
    return nreps;
}

#ifndef SUFG_B
#define SUFG_B   64   // survivor-buffer capacity per thread (multiple of 32, must be >= 64 so HWM+32 <= SUFG_B). Override with -DSUFG_B=N.
#endif
#ifndef SUFG_HWM
#define SUFG_HWM (SUFG_B - 32)   // high-water mark: only enter the burst-drain loop once sufn crosses this. SUFG_B=64,HWM=32 reproduces the per-chunk drain.
#endif
#if SUFG_HWM + 32 > SUFG_B
#error "SUFG_HWM + 32 must be <= SUFG_B (a chunk can add up to 32 survivors after the check)"
#endif

// Incremental (prefix-cached) odometer CRT setup. The per-position Garner fold is
// reordered to start at the SLOWEST odometer digit (x[s-1]) and fold down to the
// fastest (x[0]); each partial P[j] = CRT of digits j..s-1 (the unique lift in
// [0, prod_{l>=j} p_l)) is cached per thread, so a step that only bumps digit 0 --
// (n0-1)/n0 of all steps -- redoes a single fold level instead of s-1. CRT is
// order-independent (the final value is the unique lift mod m), so Cf and hence all
// output is byte-for-byte identical to the forward fold.
//
// icrt_loadcv: load the precomputed residue (i4*c mod p) for digit j at index xj
// and widen 8 chars -> 8 int32 lanes (lanes 0-6 = coefficients, lane 7 padding).
static inline __m512i icrt_loadcv (int j, long xj)
    { return _mm512_cvtepu8_epi32 (_mm_loadl_epi64 ((const __m128i*)((uint64_t*)recs[j].cv + xj))); }

// Streamed top-digit cv (for a generator built reps-only): map the global member index xj to its
// orbit via orbofs (binary search), expand that orbit once (cached per thread in sc->buf), and
// return the member's i4-scaled residue vector as the 7-lane CRT contribution -- the on-the-fly
// equivalent of icrt_loadcv for a generator whose n_p members are never materialized.  The orbit
// (and hence the index->member map) is byte-identical to the materialized path: g2_orbit_df is
// re-run on the SAME orbit-min rep (reps[lo]) the materialization would expand, so the per-orbit
// member order matches and the streamed multiset equals ctx->c exactly.
struct scache { char *buf; long base, no, orbit; };
static inline __m512i load_stream (long xj, struct scache *sc, struct prime_context *tc)
{
    if ( xj < sc->base || xj >= sc->base + sc->no ) {        // not in the cached orbit -> locate & expand
        long lo = 0, hi = tc->nreps;
        while ( hi - lo > 1 ) { long mid = (lo+hi)>>1; if ( tc->orbofs[mid] <= xj ) lo = mid; else hi = mid; }
        sc->orbit = lo; sc->base = tc->orbofs[lo];
        sc->no = g2_orbit_df (sc->buf, tc->reps + 8*lo, tc->p, tc->pinv);
    }
    char cvt[8];
    signed char *m = (signed char *)(sc->buf + 8*(xj - sc->base));
    for ( int d = 0 ; d < 7 ; d++ ) cvt[d] = (char) b32_red_si ((int64_t)tc->i4 * (int64_t)m[d], tc->p, tc->pinv);
    cvt[7] = 0;
    return _mm512_cvtepu8_epi32 (_mm_loadl_epi64 ((const __m128i *)cvt));
}

// icrt_fold: one Garner level, 7-lane-wide. Fold the digit-j residue cvj (mod p_j)
// into the partial Pv (mod mS = prod_{l>j} p_l), returning the unique lift mod
// p_j*mS; minvS = mS^{-1} mod p_j. The same 32-bit mullo Barrett as the forward
// VCRT fold (q=(x*floor(2^16/p))>>16 + one correction, exact for x < 2^16):
// Pv < mS <= m <= 16378 < 2^16 and t*minvS < 2*127^2 < 2^16, so both reductions
// are exact, and Pv + mult*mS < p_j*mS <= m fits int32 -- identical bounds to the
// forward (prefix-product) fold this replaces.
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
// image under the substitutions that fix h: x->-x for even h (h(-x)=h(x)) -- or (x,y)->(-x,-y)
// for odd h (h(-x)=-h(x)) -- which negates f[1],f[3],f[5]; and x->1/x for reversal-fixed h
// (h(x)=x^3 h(1/x), i.e. KSYM), which reverses f (f[0]<->f[6], f[1]<->f[5], f[2]<->f[4]). The
// g2_iso_class orbit is closed under both, so all members of each h-fixing class are enumerated;
// we keep only the lexicographically least one, for deduplicated output. h=0 is fixed by BOTH (a
// Klein 4-group), handled explicitly. This applies to every curve input (fold and non-fold);
// default-on, disabled by --no-dedup. (The symmetries are isomorphisms over Q -- not p=2-specific.)
static inline int flex_lt (const int64_t a[8], const int64_t b[8])         // a <_lex b over f[0..6]
    { for ( int j = 0 ; j < 7 ; j++ ) if ( a[j] != b[j] ) return a[j] < b[j]; return 0; }
static inline void f_image (int64_t o[8], const int64_t f[8], int w)       // w bit1=reverse, bit0=negate-odd
{
    for ( int j = 0 ; j < 7 ; j++ ) o[j] = (w&2) ? f[6-j] : f[j];
    if ( w & 1 ) { o[1]=-o[1]; o[3]=-o[3]; o[5]=-o[5]; }
    o[7] = 0;
}
static inline int f_is_canonical (const int64_t f[8], int k)
{
    if ( k == 0 ) {                                                        // h=0: Klein 4-group, keep the lex-least image
        int64_t im[8];
        for ( int w = 1 ; w < 4 ; w++ ) { f_image(im,f,w); if ( flex_lt(im,f) ) return 0; }
        return 1;
    }
    if ( (hs[k][1]==0 && hs[k][3]==0) || (hs[k][0]==0 && hs[k][2]==0) ) {   // even or odd: (f3,f1,f5) lex-positive
        if ( f[3] ) return f[3] > 0;
        if ( f[1] ) return f[1] > 0;
        return f[5] >= 0;
    }
    if ( hs[k][0]==hs[k][3] && hs[k][1]==hs[k][2] ) {                       // reversal-fixed: (f2,f1,f0) <=_lex (f4,f5,f6)
        if ( f[2] != f[4] ) return f[2] < f[4];
        if ( f[1] != f[5] ) return f[1] < f[5];
        return f[0] <= f[6];
    }
    return 1;                                                              // no h-fixing symmetry
}
// Map f to the canonical representative of its class for h-model k (used on the target so the
// self-check still matches once the scan emits only canonical reps).
static inline void f_canonicalize (int64_t f[8], int k)
{
    if ( f_is_canonical (f, k) ) return;
    if ( k == 0 ) {                                                        // h=0: replace with the lex-least image
        int64_t best[8], im[8]; for ( int j = 0 ; j < 8 ; j++ ) best[j] = f[j];
        for ( int w = 1 ; w < 4 ; w++ ) { f_image(im,f,w); if ( flex_lt(im,best) ) for ( int j = 0 ; j < 8 ; j++ ) best[j] = im[j]; }
        for ( int j = 0 ; j < 7 ; j++ ) f[j] = best[j];
    } else if ( (hs[k][1]==0 && hs[k][3]==0) || (hs[k][0]==0 && hs[k][2]==0) ) { f[1]=-f[1]; f[3]=-f[3]; f[5]=-f[5]; }
    else { int64_t t; t=f[0];f[0]=f[6];f[6]=t; t=f[1];f[1]=f[5];f[5]=t; t=f[2];f[2]=f[4];f[4]=t; }
}

// Scalar tail for a single survivor candidate g[7] with h-model index k. Tests
// bitmap primes [i_start..e), then point counts [e..nn) and a2 [e..n), and emits
// the match. i_start lets the caller skip bitmap primes that have already been
// tested upstream (SIMD-wide). Inline so the compiler can specialize on i_start.
// When fold2, drops the non-canonical member of each symmetry pair (its canonical
// partner is enumerated separately) -> canonical, deduplicated output.
// --allow-k K: K-bad-prime search. A candidate may FAIL up to g_allowk
// of the test primes AFTER the required set (the CRT generators + the first bitmap prime recs[s],
// which stay hard filters). A surviving curve is bad at <=m primes not in the required set; with m+1
// pairwise-disjoint required sets (m+1 runs) this finds every realization with <=m bad primes up to
// the height bound (m=1: 2 disjoint sets; m=2: 3 disjoint sets; ...).
static int g_allowk = 0;
static long g_height = LONG_MAX;   // the height bound: emitted models have |f_i| <= g_height
static inline void scalar_tail_emit (int64_t g[8], int k, int fold2, int i_start,
                                     int e, int nn, int n, int twists,
                                     int have_target, int target_k, int target_d, const int64_t *target,
                                     mpz_t *F, mpz_t *H, mpz_t D, int *matches, int *foundit, int show_counts)
{
    int64_t f[8]; for ( int j = 0 ; j < 7 ; j++ ) f[j] = (g[j] - h2s[k][j])/4;
    for ( int j = 0 ; j < 7 ; j++ ) if ( f[j] > g_height || f[j] < -g_height ) return;   // the CRT interval may exceed the height
    if ( fold2 && ! f_is_canonical (f, k) ) return;   // canonical dedup: drop the non-canonical symmetry image (its partner is emitted)
    int i, fails = 0;
    for ( i = i_start ; i < e ; i++ ) {
        uint64_t z = b32_red_si (g[6], recs[i].p, recs[i].pinv);
        z = recs[i].p*z + b32_red_si(g[5], recs[i].p, recs[i].pinv);
        z = recs[i].p*z + b32_red_si(g[4], recs[i].p, recs[i].pinv);
        z = recs[i].p*z + b32_red_si(g[3], recs[i].p, recs[i].pinv);
        z = recs[i].p*z + b32_red_si(g[2], recs[i].p, recs[i].pinv);
        z = recs[i].p*z + b32_red_si(g[1], recs[i].p, recs[i].pinv);
        z = recs[i].p*z + b32_red_si(g[0], recs[i].p, recs[i].pinv);
        if ( ! bm_test (recs[i].b, z) ) { if ( ++fails > g_allowk ) return; }
    }
    // Allow-k counts bad PRIMES, not failed tests: a full-triple point-count prime is tested
    // twice (a1 via fastcount below, a2 via fastcount_d2 in the next loop), and then for
    // smoothness. Record failures in badp so the later tests skip primes already counted bad --
    // otherwise a curve bad at one such prime burns several of the k allowances and the
    // m+1-disjoint-set completeness argument breaks (a <=1-bad search would miss curves bad at
    // exactly one of these primes).  Without --allow-k any failure returns at once.
    uint8_t badp[MAXFACTORS];
    if ( g_allowk ) memset (badp, 0, sizeof(badp));
    for ( i = e ; i < nn ; i++ ) {
        struct prime_context *ctx = recs+i;
        uint32_t gmod[8]; for ( int j = 0 ; j < 8 ; j++ ) gmod[j] = b32_red_si (g[j], ctx->p, ctx->pinv);
        int pts = fastcount (gmod, ctx->p, ctx->pows, ctx->ys);
        if ( pts != ctx->pts && (!twists || pts != ctx->tpts) ) {
            if ( ++fails > g_allowk ) return;
            badp[i] = 1;
        }
    }
    for ( i = e ; i < n ; i++ ) {
        struct prime_context *ctx = recs+i;
        if ( ctx->a1only ) continue;
        if ( g_allowk && badp[i] ) continue;   // prime already counted bad (a1 failed)
        uint32_t gmod[8]; for ( int j = 0 ; j < 8 ; j++ ) gmod[j] = b32_red_si (g[j], ctx->p, ctx->pinv);
        int a2 = (ctx->a[0]*ctx->a[0] - ((int)(ctx->p*ctx->p+1) - fastcount_d2 (gmod, ctx->p, ctx->pinv, ctx->ys2))) / 2;
        if ( a2 != ctx->a[1] ) { if ( ++fails > g_allowk ) return; badp[i] = 1; }
    }
    int df; for ( df = 6 ; df >= 0 && !f[df] ; df-- );
    #pragma omp critical(match)
    {
        // Equal point counts do not make the reduction smooth, so check smoothness at the point-count
        // primes (the CRT and bitmap primes only admit smooth models): for odd p the model is smooth at
        // p iff p does not divide its discriminant.  F, H and D are shared, hence inside the critical
        // section, which only the few candidates that passed every count test reach.
        for ( int j = 0 ; j <= df ; j++ ) mpz_set_si(F[j],f[j]);
        for ( int j = 0 ; j <= dhs[k] ; j++ ) mpz_set_si(H[j],hs[k][j]);
        mpz_hyperelliptic_curve_discriminant (D, F, df, H, dhs[k], 0); mpz_abs(D,D);
        int ok = 1;
        for ( i = e ; i < nn && ok ; i++ )
            if ( !(g_allowk && badp[i]) && mpz_divisible_ui_p (D, recs[i].p) && ++fails > g_allowk ) ok = 0;
        if ( ok ) {
            if ( have_target && k == target_k && df == target_d && memcmp(f,target,(df+1)*sizeof(f[0])) == 0 ) (*foundit)++;
            if ( ! g_estimate ) {   // --estimate is a timing probe: count the match but emit nothing
                // Output "<|disc|>:[[f],[h]]": |disc|, then the coeffs.
                gmp_fprintf(g_outf,"%Zd:",D);
                { char cbuf[4096]; i_hyperelliptic_curve_sprint_coeffs(cbuf,f,df,hs[k],dhs[k]); fputs(cbuf,g_outf); fputc('\n',g_outf); }   // == i_hyperelliptic_curve_print_coeffs, to g_outf
                fflush(g_outf);
            }
            (*matches)++;
            if ( show_counts ) fprintf (stderr,"\r%d%s", *matches, *foundit?"*":"");
        }
    }
}

// Batched bitmap-sieve flush with two-stage SIMD funnel.
//
// Per chunk of 32 candidates: SIMD-test against the first bitmap prime recs[s]
// 32-wide; surviving lanes are appended to a per-thread survivor buffer sufg.
// When sufg holds 32 survivors, run a second 32-wide SIMD test against recs[s+1]
// on the survivor batch (full lane utilization, since every entry passed the
// first prime). Survivors of THAT batch fall through to the scalar tail, which
// handles the third+ bitmap primes (rarely reached) plus point counts, a2 tests,
// and match emission.
//
// When there is no second bitmap prime (e <= s+1) the batching path is bypassed
// and the chunk loop calls the scalar tail directly per first-prime survivor.
//
// 16-bit pipeline: g fits int16 (we require m <= 16378), so reduce g mod p
// 32-wide via the vpmulhuw Barrett (q = mulhi(a, floor(2^16/p)), exact for
// a < 2^16, one correction). The base-p index reaches p^7 (~3.4e9 for p=23) so
// it stays 32-bit: widen the 32 residues into two 16-lane int32 Horners.
// recs[i].recip16 and recs[i].bias16 are precomputed per bitmap prime.
// Requires AVX-512BW (Cascade Lake / SPR / EMR / Zen4+).
static void simd_sieve_flush (int bufn, int16_t bufg[7][SIEVE_B],
                              int16_t sufg[7][SUFG_B], int16_t sufk[SUFG_B], int *sufn_ptr,
                              int nmodels, const int *modelk, int fold2,
                              int s, int e, int nn, int n, uint64_t m, int twists,
                              int have_target, int target_k, int target_d, const int64_t *target,
                              mpz_t *F, mpz_t *H, mpz_t D, int *matches, int *foundit, int show_counts,
                              uint64_t *n_pass1, uint64_t *n_pass2)
{
    (void)m;
    int simd_first  = ( e > s );        // first bitmap prime present?
    int simd_second = ( e > s + 1 ) && !g_allowk;   // ... and a second one to SIMD-test on the survivor batch?
                                                    // (allow-k mode: skip it so the 2nd prime can be the allowed failure -> scalar tail from s+1.
                                                    // A batched variant carrying per-lane fail counts was measured match-identical but 0.98x --
                                                    // the first prime kills ~99%, so the survivor stream is never hot; not worth the complexity.)
    int tail_no_batch_start = simd_first ? s+1 : s;   // scalar-tail start when not batching
    int tail_after_batch    = (s+2 < e) ? s+2 : e;     // scalar-tail start after batched 2nd-prime test
    int sufn = *sufn_ptr;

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
            for ( int j = 6 ; j >= 0 ; j-- ) {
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

        if ( ! simd_second ) {
            // No second bitmap prime to batch -- scalar tail per first-prime survivor.
            while ( hit ) {
                int L = base + __builtin_ctz(hit); hit &= hit-1;
                int64_t g[8] = {0}; int k = modelk[L % nmodels];
                for ( int j = 0 ; j < 7 ; j++ ) g[j] = bufg[j][L];
                scalar_tail_emit (g, k, fold2, tail_no_batch_start,
                                  e, nn, n, twists, have_target, target_k, target_d, target,
                                  F, H, D, matches, foundit, show_counts);
            }
        } else {
            // Append first-prime survivors to the survivor buffer (scalar compress;
            // hit-popcount averages ~0.4 lanes per chunk so this is cheap).
            while ( hit ) {
                int L = base + __builtin_ctz(hit); hit &= hit-1;
                for ( int j = 0 ; j < 7 ; j++ ) sufg[j][sufn] = bufg[j][L];
                sufk[sufn] = (int16_t)modelk[L % nmodels];
                sufn++;
            }

            // Burst-drain: enter only once sufn crosses the high-water mark, then drain
            // 32 at a time until sufn<32. Clusters consecutive SIMD second-prime tests so
            // the 2nd-prime bitmap stays warm in L2/L1 across multiple gathers per cluster.
            if ( sufn < SUFG_HWM ) continue;
            while ( sufn >= 32 ) {
                uint32_t hit2;
                uint32_t p2 = recs[s+1].p;
                __m512i vp16 = _mm512_set1_epi16((short)p2);
                __m512i vminv16 = _mm512_set1_epi16((short)recs[s+1].recip16);
                __m512i vbias16 = _mm512_set1_epi16(recs[s+1].bias16);
                __m512i vp32 = _mm512_set1_epi32((int)p2);
                __m512i zlo = _mm512_setzero_si512(), zhi = _mm512_setzero_si512();
                for ( int j = 6 ; j >= 0 ; j-- ) {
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

                // Scalar tail for survivors of the SIMD second-prime test
                // (starts at s+2 -- they've passed both first and second prime).
                while ( hit2 ) {
                    int L = __builtin_ctz(hit2); hit2 &= hit2-1;
                    int64_t g[8] = {0}; int k = sufk[L];
                    for ( int j = 0 ; j < 7 ; j++ ) g[j] = sufg[j][L];
                    scalar_tail_emit (g, k, fold2, tail_after_batch,
                                      e, nn, n, twists, have_target, target_k, target_d, target,
                                      F, H, D, matches, foundit, show_counts);
                }

                // Compact the carry-over (sufg[*][32..sufn-1] -> sufg[*][0..sufn-33]).
                sufn -= 32;
                if ( sufn ) {
                    for ( int j = 0 ; j < 7 ; j++ ) memmove(&sufg[j][0], &sufg[j][32], sufn * sizeof(int16_t));
                    memmove(&sufk[0], &sufk[32], sufn * sizeof(int16_t));
                }
            }
        }
    }
    *sufn_ptr = sufn;
}

// Drain any leftover survivors at end-of-scan. They have passed only the first
// bitmap prime; do a scalar second-prime test inline (counting survivors), then
// delegate to scalar_tail_emit starting at s+2 to avoid retesting the 2nd prime.
// Only called when sufn > 0, which only happens in the simd_second path
// (e > s+1), so recs[s+1] is always valid here.
static void drain_survivors (int16_t sufg[7][SUFG_B], int16_t sufk[SUFG_B], int sufn, int fold2,
                             int s, int e, int nn, int n, int twists,
                             int have_target, int target_k, int target_d, const int64_t *target,
                             mpz_t *F, mpz_t *H, mpz_t D, int *matches, int *foundit, int show_counts,
                             uint64_t *n_pass2)
{
    int tail_after_drain = (s+2 < e) ? s+2 : e;
    uint32_t p2 = recs[s+1].p;
    uint64_t p2inv = recs[s+1].pinv;
    for ( int L = 0 ; L < sufn ; L++ ) {
        int64_t g[8] = {0}; int k = sufk[L];
        for ( int j = 0 ; j < 7 ; j++ ) g[j] = sufg[j][L];
        // Scalar second-prime test (mirrors the per-coeff Horner in scalar_tail_emit).
        uint64_t z = b32_red_si (g[6], p2, p2inv);
        z = p2*z + b32_red_si(g[5], p2, p2inv);
        z = p2*z + b32_red_si(g[4], p2, p2inv);
        z = p2*z + b32_red_si(g[3], p2, p2inv);
        z = p2*z + b32_red_si(g[2], p2, p2inv);
        z = p2*z + b32_red_si(g[1], p2, p2inv);
        z = p2*z + b32_red_si(g[0], p2, p2inv);
        if ( ! bm_test (recs[s+1].b, z) ) continue;
        (*n_pass2)++;
        scalar_tail_emit (g, k, fold2, tail_after_drain,
                          e, nn, n, twists, have_target, target_k, target_d, target,
                          F, H, D, matches, foundit, show_counts);
    }
}

// G2_ORBIT_DF_TEST: validate the dedup-free g2_orbit_df produces a byte-identical sorted orbit to the
// BFS g2_iso_class, over random squarefree depressed sextics at several primes; also time both.
static void g2_orbit_df_test (void)
{
    srand (12345);
    int ps[] = {3,5,7,11,13,17,19,23,29,31,37,41,0};
    int allok = 1;
    for ( int pi = 0 ; ps[pi] ; pi++ ) {
        uint32_t p = ps[pi]; uint64_t pinv = b32_minv(p);
        long gl2 = (long)p*(p-1)*(p-1)*(p+1);
        char *o1 = malloc (8L*3*gl2), *o2 = malloc (8L*3*gl2);
        int nseed = 0, nok = 0; double t1 = 0, t2 = 0; long elems = 0;
        for ( int trial = 0 ; trial < 8000 && nseed < 30 ; trial++ ) {
            char f[8] = {0};
            int deg5 = (trial & 3) == 0;             // mix in deg-5 forms (f6=0) and non-depressed (f5!=0)
            for ( int c = 0 ; c <= 4 ; c++ ) f[c] = rand()%p;
            f[5] = (trial & 1) ? rand()%p : 0;
            f[6] = deg5 ? 0 : 1 + rand()%(p-1);
            if ( deg5 ) f[5] = 1 + rand()%(p-1);     // deg-5 needs f5 != 0
            int dd = f[6] ? 6 : 5;
            uint32_t gg[7]; for ( int c = 0 ; c < 7 ; c++ ) gg[c] = (unsigned char)f[c];
            if ( ! g2_sqfree_modp (gg, dd, p, pinv) ) continue;
            nseed++;
            double a = get_time(); int n1 = g2_iso_class (o1, f, p, pinv); t1 += get_time()-a;
            a = get_time(); long n2 = g2_orbit_df (o2, f, p, pinv); t2 += get_time()-a; elems += n2;
            int ok = (n1 == n2);
            if ( ok ) for ( long i = 0 ; i < n1 ; i++ ) if ( ((int64_t*)o1)[i] != ((int64_t*)o2)[i] ) { ok = 0; break; }
            if ( ok ) nok++;
            else { fprintf (stderr, "  p=%u MISMATCH: iso_class n=%d, df n=%ld\n", p, n1, n2); allok = 0; }
        }
        fprintf (stderr, "p=%2u: %2d/%2d byte-identical;  iso_class %.3fs  df %.3fs (%.0f Melem/s, %.0f cyc/elem est @3.5GHz)\n",
                 p, nok, nseed, t1, t2, elems/t2/1e6, t2*3.5e9/(elems>0?elems:1));
        free (o1); free (o2);
    }
    fprintf (stderr, "%s\n", allok ? "ALL BYTE-IDENTICAL" : "SOME MISMATCH");
}

// G2_D2SIMD_TEST: validate fastcount_d2_simd == fastcount_d2 (the F_p^2 point count).  Exhaustive over
// the dim-4 covering family for small p, random forms (incl. deg-5 f6=0) for the larger build/stream
// primes; also times both to confirm the speedup.
static void fastcount_d2_simd_test (void)
{
    srand (777);
    int ps[] = {3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,0};
    int allok = 1;
    for ( int pi = 0 ; ps[pi] ; pi++ ) {
        uint32_t p = ps[pi]; uint64_t pinv = b32_minv(p);
        char *ys2 = compute_ys2 (p, pinv);
        long bad = 0, ntest = 0; double ts = 0, tv = 0;
        int exhaustive = (p <= 13);
        long ntrial = exhaustive ? 0 : 200000;
        if ( exhaustive ) {
            for ( uint32_t f6 = 1 ; f6 <= 1 ; f6++ )                       // f6=1 (depressed-monic family)
            for ( uint32_t f4 = 0 ; f4 < p ; f4++ ) for ( uint32_t f3 = 0 ; f3 < p ; f3++ )
            for ( uint32_t f2 = 0 ; f2 < p ; f2++ ) for ( uint32_t f1 = 0 ; f1 < p ; f1++ )
            for ( uint32_t f0 = 0 ; f0 < p ; f0++ ) {
                uint32_t f[7] = { f0,f1,f2,f3,f4,0,f6 };
                double a = get_time(); int s_ = fastcount_d2 (f, p, pinv, ys2); ts += get_time()-a;
                a = get_time(); int v_ = fastcount_d2_simd (f, p, pinv, ys2); tv += get_time()-a;
                ntest++; if ( s_ != v_ ) { if ( bad < 3 ) fprintf (stderr, "  p=%u MISMATCH f=[%u,%u,%u,%u,%u,0,%u] scalar=%d simd=%d\n", p,f0,f1,f2,f3,f4,f6,s_,v_); bad++; }
            }
        } else {
            for ( long t = 0 ; t < ntrial ; t++ ) {
                uint32_t f[7]; for ( int c = 0 ; c < 7 ; c++ ) f[c] = rand()%p;
                if ( (t & 7) == 0 ) f[6] = 0;                             // exercise the deg-5 (f6=0 -> n starts at 1) path
                double a = get_time(); int s_ = fastcount_d2 (f, p, pinv, ys2); ts += get_time()-a;
                a = get_time(); int v_ = fastcount_d2_simd (f, p, pinv, ys2); tv += get_time()-a;
                ntest++; if ( s_ != v_ ) { if ( bad < 3 ) fprintf (stderr, "  p=%u MISMATCH simd=%d scalar=%d\n", p, v_, s_); bad++; }
            }
        }
        fprintf (stderr, "p=%2u: %ld forms %s  scalar %.3fs  simd %.3fs  (%.1fx)\n",
                 p, ntest, bad ? "MISMATCH!" : "OK", ts, tv, tv>0?ts/tv:0);
        if ( bad ) allok = 0;
        free (ys2);
    }
    fprintf (stderr, "%s\n", allok ? "fastcount_d2_simd: ALL OK" : "fastcount_d2_simd: MISMATCH");
}

static void usage (FILE *fp, const char *prog)
{
    fprintf (fp,
"Usage: %s <lpoly-file> <height> [options]\n"
"       %s --check '[[f..],[h..]]' <height> [options]\n"
"\n"
"  Search for genus-2 hyperelliptic X whose degree-4 L-function matches <lpoly-file>,\n"
"  enumerating every model with |f_i| <= <height>.  No g2f<p>.txt data files needed -- the\n"
"  program builds each prime's iso-class set on demand and picks the CRT/filter primes itself.\n"
"\n"
"  <lpoly-file>  'p,a1,a2' full triples (ordered by p), then 'p,a1' trace-only pairs.\n"
"  <height>      positive integer coefficient bound.\n"
"\n"
"Options:\n"
"  --pskip P[,P..]  ignore prime P's line entirely (drop it from the CRT/test set)\n"
"  --primes P[,P..] use exactly these primes as the CRT generator set (overrides auto)\n"
"  --twist          require only |a1| to match (independent per-prime sign on a1)\n"
"  --threads T      thread count (default: all)\n"
"  --jobs J         split into J jobs (default 1)\n"
"  --jobid I        run job I of J, taken mod J (default 0; job J = job 0)\n"
"  --estimate       plan + brief timing probe to stderr; emit no candidates; exit\n"
"  --no-dedup       emit every symmetry representative (default: one canonical rep)\n"
"  --allow-k K      admit candidates failing at most K non-required test primes (K-bad-prime\n"
"                   search; the first bitmap prime and the CRT generators always apply)\n"
"  --maxcnt X       PER-JOB candidate runaway budget (default 1e16, scaled by --jobs:\n"
"                   the guard tests nmodels*cnt/jobs <= X; scientific notation ok)\n"
"  --plan-probe K   measure the top-K modeled CRT subsets with real ~4s scan probes and\n"
"                   run the winner (report-only with --estimate; incompatible with --jobs)\n"
"  --check '[[f..],[h..]]'  self-check: scan for the given curve's L-poly and report it\n"
"  -o <file>        write candidates to <file> (line-buffered) instead of stdout\n"
"\n"
"  Candidates -> stdout (or -o <file>) as <|disc|>:[[f0,..,f6],[h0,..,h3]], one per line.\n"
"  Diagnostics -> stderr; the last stderr line is 'models=.. wall=..s cyc/model=.. thread-ns/model=..'.\n",
        prog, prog);
}

int main (int argc, char *argv[])
{
    init_primitive_roots ();
    // default to bound threads (uniform with the other tools; explicit
    // OMP_PROC_BIND wins -- use =false for multi-job runs sharing a box).
    // libgomp reads its env in an ELF constructor before main: setenv+re-exec.
    if ( ! getenv("OMP_PROC_BIND") ) {
        setenv("OMP_PROC_BIND", "spread", 1);
        execv("/proc/self/exe", argv);   // on failure: continue unbound
    }
    if ( getenv("G2_ORBIT_DF_TEST") ) { g2_orbit_df_test(); return 0; }
    if ( getenv("G2_D2SIMD_TEST") ) { fastcount_d2_simd_test(); return 0; }
    if ( getenv("G2_IC_DEBUG") ) {   // cross-check g2_ic_inv vs GMP igusa.c, and the twist mechanism
        uint32_t p = 41; uint64_t pinv = b32_minv(p);
        int64_t cs[2][7] = {{3,5,2,7,1,4,1},{10,20,30,5,8,2,3}};
        for ( int t = 0 ; t < 2 ; t++ ) { uint32_t I2,I4,I6; g2_ic_inv(cs[t],p,pinv,&I2,&I4,&I6);
            fprintf(stderr,"C g2_ic_inv c=[%ld,..] -> I2,I4,I6 = %u,%u,%u\n", (long)cs[t][0], I2, I4, I6); }
        // Twist mechanism: the absolute-IC key is invariant under f -> nu*f (a quadratic twist), and
        // the twist negates a1.  So at an a1=0 prime BOTH f and nu*f are matches with the same key ->
        // every orbit pairs with its twist -> ~50% groups (p=17 here).  Verify key(f)==key(nu*f) and
        // a1(nu*f)==-a1(f).
        srand (7);
        for ( uint32_t pp = 17 ; pp ; pp = (pp==17?41:0) ) {
            uint64_t pv = b32_minv(pp);
            uint32_t nu = 2; while ( b32_exp_ui(nu,(pp-1)/2,pp,pv) != pp-1 ) nu++;   // least non-residue
            int keyok=1, tried=0;
            for ( int t = 0 ; t < 4000 && tried < 300 ; t++ ) {
                uint32_t c[7]; for ( int i=0;i<5;i++ ) c[i]=rand()%pp; c[5]=0; c[6]=1+rand()%(pp-1);
                if ( ! g2_sqfree_modp(c,6,pp,pv) ) continue;
                tried++;
                int64_t fv=0, gv=0; for ( int i=6;i>=0;i-- ){ fv=(fv<<8)|c[i]; gv=(gv<<8)|b32_mul(nu,c[i],pp,pv); }
                if ( g2_orbit_key(fv,pp,pv) != g2_orbit_key(gv,pp,pv) ) keyok=0;
            }
            fprintf (stderr, "p=%2u (nu=%u): key(f)==key(nu*f) for all %d squarefree f: %s\n",
                     pp, nu, tried, keyok?"YES (twist-invariant)":"NO");
        }
        return 0;
    }
    int64_t target[8];
    int target_k=-1, target_d=-1, have_target=0;
    long target_cnt=-1, ht=-1;
    uint64_t m, cnt;       // m is modulus (= m_odd, the odd CRT product), cnt is number of odometer positions
    int n, e, nn, s;
    int verbose = 1;
    // The per-residue "GL(2,p)-orbit of size..." S_p-build lines are voluminous startup spam;
    // suppressed by default. Set G2_VERBOSE_ORBITS=1 to restore them (still requires verbose).
    int verbose_orbits = getenv("G2_VERBOSE_ORBITS") != 0;
    // On-demand S_p construction (no g2f<p>.txt files) is the only build path.  g_estimate is set
    // from --estimate after the command line is parsed below.
    // p=2 fold state: when a usable p=2 triple is available (odd conductor, good reduction at 2),
    // 2 is folded into the enumeration -- m doubles to mtot=2*m and the 10-h loop is replaced by
    // the n2 smooth (phi=f mod 2, h) models of the p=2 L-poly (a1_2,a2_2). See char2_models().
    int fold2 = 0, a1_2 = 0, a2_2 = 0, n2 = 0;
    int nmodels = 10;          // models generated per odometer position (10 h-models, or n2 when folding p=2)
    uint64_t mtot;             // total modulus = m (no fold) or 2*m (folding p=2); the coefficient bound is (mtot-1)/2
    struct p2model models2[NMODELS_MAX];
    int modelk[NMODELS_MAX];   // lane -> hs[] index map for the sieve/emit (identity 0..9 normally; models2[i].k when folding)
    for ( int i = 0 ; i < 10 ; i++ ) modelk[i] = i;

    // ---- command-line parsing (clean --flag interface) ----
    const char *pskip = NULL, *primes = NULL, *check = NULL, *ofile = NULL;
    int twist = 0, estimate = 0, nodedup = 0;
    long t_threads = 0, t_jobs = 1, t_jobid = 0, t_allowk = 0, t_maxcnt = 0, t_pprobe = 0;
    char *endp;
    static struct option opts[] = {
        { "pskip",    required_argument, 0, 'p' },
        { "primes",   required_argument, 0, 'P' },
        { "twist",    no_argument,       0, 't' },
        { "threads",  required_argument, 0, 'T' },
        { "jobs",     required_argument, 0, 'j' },
        { "jobid",    required_argument, 0, 'i' },
        { "estimate", no_argument,       0, 'e' },
        { "no-dedup", no_argument,       0, 'n' },
        { "check",    required_argument, 0, 'c' },
        { "allow-k",  required_argument, 0, 'k' },
        { "maxcnt",   required_argument, 0, 'M' },
        { "plan-probe", required_argument, 0, 'Q' },
        { "out",      required_argument, 0, 'o' },
        { "help",     no_argument,       0, 'H' },
        { 0, 0, 0, 0 }
    };
    int optc;
    while ( (optc = getopt_long (argc, argv, "o:", opts, NULL)) != -1 ) {
        switch ( optc ) {
            case 'p': pskip = optarg; break;
            case 'P': primes = optarg; break;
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
            case 'k': t_allowk = strtol (optarg, &endp, 10); if ( *endp || t_allowk < 0 ) { fprintf (stderr, "Error: --allow-k expects a non-negative integer.\n"); return 2; } break;
            case 'H': usage (stdout, argv[0]); return 0;
            default:  usage (stderr, argv[0]); return 2;
        }
    }
    // Positional args.  Normal: <lpoly-file> <height>.  With --check the curve comes from the
    // flag and only <height> is positional (no <lpoly-file> needed -- on-demand build runs it).
    const char *input;
    long height;
    if ( check ) {
        if ( argc - optind != 1 ) { usage (stderr, argv[0]); return 2; }
        input = check;
        height = strtol (argv[optind], &endp, 10);
    } else {
        if ( argc - optind != 2 ) { usage (stderr, argv[0]); return 2; }
        input = argv[optind];
        height = strtol (argv[optind+1], &endp, 10);
    }
    if ( *endp || height < 1 ) { fprintf (stderr, "Error: <height> must be a positive integer.\n"); return 2; }
    if ( t_jobs < 1 ) { fprintf (stderr, "Error: need --jobs >= 1.\n"); return 2; }
    if ( t_jobid < 0 || t_jobid >= t_jobs ) {
        long oldid = t_jobid; t_jobid %= t_jobs; if ( t_jobid < 0 ) t_jobid += t_jobs;
        fprintf (stderr, "--jobid %ld out of [0,%ld): taken mod --jobs -> job %ld (the N=1..J loop convention; job J wraps to 0)\n", oldid, t_jobs, t_jobid);
    }
    if ( t_pprobe && t_jobs > 1 ) { fprintf (stderr, "Error: --plan-probe is timing-based; a job split's plan must be a pure function of the CLI. Pin --primes for --jobs runs.\n"); return 2; }
    if ( t_pprobe && primes )    { fprintf (stderr, "Error: --plan-probe and --primes are mutually exclusive.\n"); return 2; }

    g_estimate = estimate;
    // -o <file>: candidates go to the file (line-buffered) instead of stdout; diagnostics stay on stderr.
    g_outf = stdout;
    if ( ofile ) {
        g_outf = fopen (ofile, "w");
        if ( ! g_outf ) { fprintf (stderr, "Error: cannot open output file %s\n", ofile); return 1; }
        setvbuf (g_outf, NULL, _IOLBF, 0);
    }

    // Height-mode is the only sizing: enumerate every model with |f_i| <= height.  Selecting the
    // CRT subset minimizes cost subject to the coefficient bound (mtot-1)/2 >= height.
    int heightmode = 1;
    long hbound = height;
    // Runaway guard: the TOTAL candidate count (nmodels * prod n_p) is capped at 1e16 by default --
    // comfortably above the usual sweep but well below pathological configs (a --pskip that strips
    // the cheap small primes).  --maxcnt raises (or lowers) the budget for deliberately deep
    // campaign runs.  maxcnt below is the per-position cap, derived as heightcap/nmodels
    // once the p=2 fold is finalized (see "Finalize the p=2 fold").
    long heightcap = t_maxcnt > 0 ? t_maxcnt : 10000000000000000L;
    uint128_t maxcnt = heightcap;
    // --pskip: comma-separated primes to exclude ENTIRELY (neither CRT generation nor filter),
    // e.g. "5" or "5,7,2". A 2 in the list suppresses the p=2 fold. Used for almost-good searches
    // (drop one prime) and two-disjoint-set runs (drop a half).
    char skipset[MAXTESTP+1] = {0};   // indexed by prime value (trace primes reach MAXTESTP, not 255)
    if ( pskip ) {
        const char *s = pskip;
        while ( *s ) {
            int v = atoi(s);
            if ( v >= 0 && v <= MAXTESTP ) skipset[v] = 1;
            while ( *s && *s != ',' ) s++;
            if ( *s == ',' ) s++;
        }
    }
    int twists = twist;
    g_allowk = (int)t_allowk;   // --allow-k K: K-bad-prime search (<= K failures among the non-required test primes)
    int threads = (int)t_threads;
    if ( threads <= 0 ) threads = omp_get_max_threads();
    int jobs = (int)t_jobs;
    int jobid = (int)t_jobid;

    n = MAXFACTORS;

    double start = get_time();

    mpz_t F[7], H[4], I[4], D;
    for ( int i = 0 ; i <= 6 ; i++ ) mpz_init(F[i]);
    for ( int i = 0 ; i <= 3 ; i++ ) { mpz_init(H[i]); mpz_init(I[i]); }
    mpz_init(D);

    if ( strchr(input,'^') || strchr(input,'[') ) {
        int dF, dH;

        char buf[8192], *s = buf;
        for ( const char *t = input ; *t ; t++ ) if ( !isspace(*t) ) *s++ = *t;
        *s++ = '\0';
        if ( strstr(buf,"]*[") ) {
            if ( ! mpz_ws_from_str(F,buf) ) { printf ("Error parsing product of elliptic curves (expected [a1,a2,a3,a4,a6]*[b1,b2,b3,b4,b6]): %s\n", input); return 2; }
            mpz_short_ws(H[1],H[0],F[0],F[1],F[2],F[3],F[4]);
            s = strstr(buf,"]*[")+2;
            if ( ! mpz_ws_from_str(F+2,s) ) { printf ("Error parsing product of elliptic curves (expected [a1,a2,a3,a4,a6]*[b1,b2,b3,b4,b6]): %s\n", input); return 2; }
            mpz_short_ws(F[1],F[0],F[2],F[3],F[4],F[5],F[6]);
            dF = 3; dH = 3; mpz_set_ui(F[3],1); mpz_set_ui(H[3],1);
            mpz_fast_poly_discriminant(D,F,3); mpz_fast_poly_discriminant(F[4],H,3);
            mpz_mul(D,D,F[4]);
        } else {
            if ( mpz_hyperelliptic_curve_parse (F, &dF, H, &dH, 6, buf) != 2 ) { printf ("Error parsing genus 2 hyperelliptic curve: %s\n", input); return 2; }
            // h(x) must have coefficients in {0,1}
            int hc[4] = {0,0,0,0};
            for ( int i = 0 ; i <= dH ; i++ ) {
                if ( mpz_cmp_ui(H[i],0) && mpz_cmp_ui(H[i],1) ) { printf ("Error: h(x) must have coefficients in {0,1}: %s\n", input); return 2; }
                hc[i] = (int) mpz_get_ui(H[i]);
            }
            // canonicalize h(x) to one of the 10 standard representatives. The 16 polynomials with
            // 0/1 coefficients and degree <= 3 pair up under the x -> 1/x reversal; if h is the
            // non-standard member of its pair, reverse the coefficients of both h (degree 3) and
            // f (degree 6), which gives an isomorphic curve with the standard h.
            int standard = 0;
            for ( int k = 0 ; k < 10 && !standard ; k++ ) if ( hc[0]==hs[k][0] && hc[1]==hs[k][1] && hc[2]==hs[k][2] && hc[3]==hs[k][3] ) standard = 1;
            if ( ! standard ) {
                for ( int i = dH+1 ; i <= 3 ; i++ ) mpz_set_ui(H[i],0);
                for ( int i = dF+1 ; i <= 6 ; i++ ) mpz_set_ui(F[i],0);
                mpz_swap(H[0],H[3]); mpz_swap(H[1],H[2]);                       // reverse h as a degree-3 poly
                mpz_swap(F[0],F[6]); mpz_swap(F[1],F[5]); mpz_swap(F[2],F[4]);  // reverse f as a degree-6 poly
                for ( dH = 3 ; dH >= 0 && !mpz_sgn(H[dH]) ; dH-- );
                for ( dF = 6 ; dF >= 0 && !mpz_sgn(F[dF]) ; dF-- );
                if ( verbose ) fprintf (stderr, "Reversed non-standard h(x); using the standard representative of its x->1/x pair.\n");
            }
            target_k = -1;
            for ( int k = 0 ; k < 10 ; k++ ) if ( dH == dhs[k] ) { int i; for ( i = 0 ; i <= dH ; i++ ) if ( mpz_cmp_ui(H[i],hs[k][i]) ) { break; }; if ( i > dH ) target_k = k; }
            if ( target_k >= 0 ) {
                target_d = dF;
                ht = 0;  memset (target, 0, sizeof(target));
                for ( int i = 0 ; i <= dF ; i++ ) {
                    assert (mpz_sizeinbase(F[i],2) < 63);
                    target[i] = mpz_get_si (F[i]);
                    if ( target[i] >  ht ) ht = target[i]; else if ( -target[i] > ht ) ht = -target[i];
                }
                // p=2 fold (curve input): if the curve has good reduction at 2 (smooth mod 2),
                // fold p=2 into the CRT using its characteristic-2 L-poly (a1_2,a2_2).
                // a 2 in the skip-list suppresses the fold (treat 2 as excluded), matching the file branch.
                { int phi[7], hk[4];
                  for ( int j = 0 ; j < 7 ; j++ ) phi[j] = (int)(target[j] & 1);
                  for ( int j = 0 ; j < 4 ; j++ ) hk[j] = (int)hs[target_k][j];
                  if ( !skipset[2] && char2_smooth(phi,hk) && char2_lpoly(phi,hk,&a1_2,&a2_2)==0 ) {
                      fold2 = 1;
                      if ( verbose ) fprintf (stderr, "Good reduction at 2; folding p=2 with L-poly (a1,a2)=(%d,%d)\n", a1_2, a2_2);
                  }
                }
            }
            dF = mpz_hyperelliptic_curve_normalize (F, F, dF, H, dH);
            mpz_fast_poly_discriminant (D, F, dF); if ( dF == 5) mpz_mul(D,D,F[dF]);
            if ( ! mpz_sgn(D) ) { printf ("The curve specified by %s is singular\n", input); return 2; }
        }

        for ( int i = 0, j = 2 ; i < n ; i++, j++ ) {
            struct prime_context *ctx = recs+i;
            ctx->p = small_primes[j];
            if ( ctx->p > 127 ) { n = i ; break; }
            if ( skipset[ctx->p] || mpz_divisible_ui_p (D, ctx->p) ) { i--; continue; }
            ctx->pinv = b32_minv(ctx->p); ctx->i4 = b32_red(((ctx->p-1)*(ctx->p-1))>>2, ctx->p, ctx->pinv);
            ctx->ys = compute_ys (ctx->p, ctx->pinv);
            ctx->ys2 = compute_ys2 (ctx->p, ctx->pinv);
            ctx->pows = compute_pows (ctx->p, ctx->pinv);
            if ( dF > 3 ) {
                uint32_t f[8]; for ( int i = 0 ; i <= 6 ; i++ ) f[i] = b32_red_si (mpz_get_si (F[i]), ctx->p, ctx->pinv);
                g2_lpoly (ctx->a, f, ctx->p, ctx->pinv, ctx->ys, ctx->ys2, ctx->pows);
                memset(ctx->fp,0,sizeof(ctx->fp)); for ( int j = 0 ; j <= 6 ; j++ ) ctx->fp[j] = (char)f[j];
            } else {
                uint32_t f1[2],f2[2]; for ( int i = 0 ; i < 2 ; i++ ) { f1[i] = b32_red_si (mpz_get_si (H[i]), ctx->p, ctx->pinv);  f2[i] = b32_red_si (mpz_get_si (F[i]), ctx->p, ctx->pinv); }
                g2_lpoly_product (ctx->a, f1, f2, ctx->p, ctx->pinv, ctx->ys, ctx->ys2, ctx->pows);
            }
            ctx->pts = ctx->p+1+ctx->a[0];
            ctx->tpts = ctx->p+1-ctx->a[0];
            for ( int k = 0 ; k < 10 ; k++ ) for ( int d = 0 ; d < 8 ; d++ ) ctx->hh[k][d] = b32_red_si(-(int)ctx->i4*h2s[k][d],ctx->p,ctx->pinv);
        }
        if ( n == 0 ) { fprintf (stderr, "Error processing curve %s, should be a squrefree quintic or sextic in Z[x]\n", input); return 2; }
        nn = n;
    } else {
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
            // A 4-field line "p,a1,a2,a3" would be a degree-3 (semistable) bad-prime (p|N) local
            // factor. Bad-prime generators are no longer supported: input files must list only
            // good-prime triples "p,a1,a2" (a "2,a1,a2" line still folds good reduction at 2).
            { unsigned pp; int b1, b2, b3;
              if ( sscanf(buf, "%u,%d,%d,%d", &pp, &b1, &b2, &b3) == 4 ) {
                  buf[strcspn(buf,"\n")] = 0;
                  fprintf (stderr, "Error: 4-field local-factor line %d (\"%s\"): bad-prime (p|N) generators are no longer supported; input files must list good-prime triples \"p,a1,a2\" only.\n", line, buf);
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
            // p must be 2 or an odd prime <= MAXTESTP (primitive_roots[p] is 0 exactly for non-primes);
            // checked before skipset[p], which has MAXTESTP+1 entries.
            if ( ctx->p > MAXTESTP || primitive_roots[ctx->p] == 0 ) {
                fprintf (stderr, "Error: line %d of file %s: p=%u is not a prime <= %d: %s", line, input, ctx->p, MAXTESTP, buf);
                fclose(fp); return 1;
            }
            if ( seenp[ctx->p] ) {
                fprintf (stderr, "Error: line %d of file %s: a second line for p=%u: %s", line, input, ctx->p, buf);
                fclose(fp); return 1;
            }
            seenp[ctx->p] = 1;
            // honor the skip-list (argv[3]): drop these primes entirely. A 2 in the list
            // suppresses the fold (treat 2 as excluded), matching curve-input semantics.
            if ( skipset[ctx->p] ) { i--; continue; }
            if ( ctx->p == 2 ) {     // capture the p=2 triple to fold into the CRT; not an odd CRT/test prime
                if ( ctx->a1only ) {   // p = 2 is only applied by the fold, which needs the full factor
                    fprintf (stderr, "Error: line %d of file %s: a line for p=2 must give a1 and a2 (p=2 is folded into the enumeration, which needs the full local factor): %s", line, input, buf);
                    fclose(fp); return 1;
                }
                fold2 = 1; a1_2 = ctx->a[0]; a2_2 = ctx->a[1];
                i--; continue;
            }
            ctx->pinv = b32_minv(ctx->p); ctx->i4 = b32_red(((ctx->p-1)*(ctx->p-1))>>2, ctx->p, ctx->pinv);
            ctx->ys = compute_ys (ctx->p, ctx->pinv);
            if ( ! ctx->a1only ) ctx->ys2 = compute_ys2 (ctx->p, ctx->pinv);
            ctx->pows = compute_pows (ctx->p, ctx->pinv);
            ctx->pts = ctx->p+1+ctx->a[0];
            ctx->tpts = ctx->p+1-ctx->a[0];
            for ( int k = 0 ; k < 10 ; k++ ) for ( int d = 0 ; d < 8 ; d++ ) ctx->hh[k][d] = b32_red_si(-(int)ctx->i4*h2s[k][d],ctx->p,ctx->pinv);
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
    // --check self-check: the search must reach far enough to contain the supplied curve, so raise
    // the effective height bound to at least the curve's height (the positional <height> is a floor).
    if ( check && target_k >= 0 && ht > hbound ) {
        if ( verbose ) fprintf (stderr, "--check: raising height bound %ld -> %ld to cover the supplied curve.\n", hbound, ht);
        hbound = ht;
    }
    g_height = hbound;
    // Countable primes = the prefix with g2f<p>.txt data (p <= MAXG2FP). (The old version
    // overshot via `e <= n` + an unconditional e-- that silently dropped the largest <=79
    // prime whenever a larger prime followed it, and its .n > MAXN trim ran before .n was
    // ever populated; the subset optimizer enforces n <= MAXN itself.)
    for ( e = 0 ; e < n && recs[e].p <= MAXG2FP ; e++ );

    // On-demand mode: exact-build S_p (and cache reps) for p <= ondemand_pbuild; for larger primes
    // estimate n_p ~ r_bar * p^4.5 (r_bar = geomean of the exact-built primes' ratios r=n/p^4.5)
    // and DON'T build -- a large prime is almost never the cheapest CRT generator, and as a point-
    // count filter it needs only n_p (no S_p set).  If the optimizer does pick an estimate-only prime
    // as a generator or bitmap filter, the build phase exact-builds it then (replacing the estimate).
    int ondemand_pbuild = 23;   // covers every bitmap prime (p<=23) + the usual small generators
    // Materialization cap: a generator with n_p > maxn is STREAMED (if stream-eligible) rather than
    // materialized into ctx->c/cv.  G2_MAXN overrides it -- lowering it forces a small prime to stream,
    // which is how the streamed path is validated byte-identical against the materialized one.
    long maxn = MAXN; { char *mn = getenv("G2_MAXN"); if ( mn ) maxn = (long)strtod(mn, 0); }
    double rbar_logsum = 0; long rbar_cnt = 0;
    for ( int i = 0 ; i < e ; i++ ) {
        struct prime_context *ctx = recs+i;
        uint32_t p = ctx->p;
        {   // on-demand S_p build -- the only path (the g2f file loaders are gone)
            if ( (int)p <= ondemand_pbuild ) {
                // build S_p on demand (no g2f file); reps cached on ctx for the CRT build, ntop folds twist
                long ntop = 0;
                ctx->nreps = g2_build_reps (ctx, twists, threads, &ctx->reps, &ntop, NULL);
                ctx->n = ntop;   // already includes the -a1 family when twists && a1; do NOT double below
            } else {
                // estimate only -- no reps; built later iff selected
                double rbar = rbar_cnt ? exp(rbar_logsum/rbar_cnt) : 1.0;
                ctx->n = (long)(rbar * pow((double)p, 4.5) + 0.5);
                // Stream-eligible large primes (ondemand_pbuild < p <= MAXSTREAMP) can be the STREAMED
                // top CRT digit (exempt from MAXN).  Keep their estimate MONOTONIC in p (skip the twist
                // *2, which only fires for a1!=0 and would make a denser a1=0 prime look cheaper than a
                // smaller a1!=0 one) so the optimizer prefers the SMALLEST adequate streamed prime and
                // builds exactly one.  Non-streamable large primes (p > MAXSTREAMP, point-count filters
                // only) keep the twist-doubled estimate.
                if ( twists && ctx->a[0] && (int)p > MAXSTREAMP ) ctx->n *= 2;
                ctx->reps = NULL; ctx->nreps = 0; ctx->orbofs = NULL; ctx->streamed = 0;
                if ( verbose ) fprintf (stderr, "Estimated n_%d ~ %ld (r_bar=%.3f); built only if the optimizer selects it%s\n", p, ctx->n, rbar, (int)p <= MAXSTREAMP ? " (stream-eligible)" : "");
            }
        }
        if ( ctx->n <= 0 ) {
            fprintf (stderr, "Skipping prime p=%d with non-jacobian lpoly a1=%d, a2=%d\n", p,ctx->a[0],ctx->a[1]);
            if ( ctx->reps ) { free (ctx->reps); ctx->reps = NULL; ctx->nreps = 0; }
            // Shift the whole tail up to nn (full factors [i+1,n) AND a1-only traces [n,nn)) down
            // by one; using n-i-1 would leave the trace block [n,nn) unshifted while nn-- still
            // assumes it moved, leaking a stale full-factor copy into the trace region and dropping
            // the last trace. For curve input / no-trace files nn==n, so this is unchanged there.
            memmove(recs+i,recs+i+1,(nn-i-1)*sizeof(recs[0]));
            n--; nn--; e--; i--;
            continue;
        }
        ctx->r = ctx->n; ctx->r /= sqrt(p); for ( int j = 0; j < 4 ; j++ ) ctx->r /= p;
        if ( ctx->reps && ctx->r > 0 ) { rbar_logsum += log(ctx->r); rbar_cnt++; }   // r_bar over exact-built primes
        if ( verbose ) fprintf (stderr, "%ld isomorphism classes (r=%.3f) of genus 2 curves over F_%d with L-poly coeffs a1=%d, a2=%d\n", ctx->n, ctx->r, ctx->p, ctx->a[0], ctx->a[1]);
    }

    // Candidates are generated only from full local factors at odd primes p <= MAXG2FP: with none left
    // (none listed, or all skipped by --pskip or as forced bad primes) there is nothing to search.
    if ( e == 0 ) {
        fprintf (stderr, "Error: no usable full local factor p,a1,a2 at an odd prime p <= %d (after --pskip and forced bad primes); candidates are generated from these\n", MAXG2FP);
        return 1;
    }

    // Finalize the p=2 fold BEFORE subset selection: the optimizer's coefficient bound is
    // (mtot-1)/2 with mtot = fold2 ? 2*m : m, so whether we fold must be decided now.  A "forced
    // bad prime at 2" -- a p=2 L-poly (a1,a2) realized by NO smooth genus-2 curve over F_2 (its F_2
    // isogeny class contains no smooth-g2 Jacobian, so every global realization is singular at 2) --
    // is auto-skipped here (as if --pskip 2), the p=2 analogue of the n_p<=0
    // "non-jacobian" drop in the build loop above; the scan then admits curves bad at 2.
    // (--pskip 2 is the one way to disable the fold: the decision is a pure function of the
    // lpolys file / --check curve and the --pskip/--twist flags.)
    if ( fold2 ) {
        n2 = char2_models (models2, a1_2, a2_2, twists);
        if ( ! n2 ) {
            fprintf (stderr, "Forced bad prime p=2: no smooth genus-2 curve over F_2 has L-poly (a1,a2)=(%d,%d); auto-skipping p=2 (as if --pskip 2).\n", a1_2, a2_2);
            fold2 = 0;
        }
    }

    // Now that the fold (hence nmodels per odometer position) is finalized, turn the height-mode TOTAL
    // budget heightcap into the per-position cap maxcnt the optimizer compares tcnt against: a subset
    // with per-position count tcnt enumerates nmodels*tcnt candidates, so tcnt <= heightcap/nmodels
    // keeps the TOTAL within budget.  (Effort mode keeps its argv-derived per-position maxcnt.)
    // The budget is PER JOB (2026-07-14): a --jobs J split commits this invocation to 1/J of
    // the scan, so the guard tests nmodels*cnt/J <= heightcap -- i.e. the per-position cap
    // scales by J.  Every job of a split computes the identical cap from the identical flags,
    // so the plan (and hence the shard partition) stays coherent across the fleet; a lone
    // over-deep jobs=1 command is still refused.  NOTE the budget (hence possibly the chosen
    // subset) is a function of --jobs -- one more reason campaign splits pin --primes.
    if ( heightmode ) {
        long nmod = fold2 ? n2 : 10;
        maxcnt = (uint128_t)heightcap * (uint64_t)jobs / (nmod > 0 ? nmod : 1);
        if ( maxcnt < 1 ) maxcnt = 1;
    }

    // Subset selection (height mode): minimize cost subject to the coefficient bound
    // (mtot-1)/2 >= height, where mtot = fold2 ? 2*m : m. Infeasible height leaves
    // subset=0 -> the s==0 error below.
    uint32_t subset = 0;
    cnt = 1; m = 1;
    uint128_t bestcnt = (uint128_t)maxcnt + 1;
    // (2026-07-12) The old built_stream_minp rule -- once one streamed set is built, reject any
    // LARGER unbuilt stream candidate -- is GONE: its premise ("a larger prime is never the
    // cheaper streamed digit") is false ACROSS subsets, where the partner primes differ.
    // Measured: at 1274_1 h=609 pskip-3,5 twist, pass 1 built S_43 and the rule then rejected
    // every subset containing unbuilt 53, silently losing the 1.65x-cheaper {23,53}
    // (7.3e16 models) to {31,43} (1.2e17).  Extra speculative builds are now bounded by the
    // near-winner RESELECT_KAPPA gate instead, and a reps-only build is ~3 s at high threads.
    // Cache/build-aware cost model (height mode): instead of minimizing per-position cnt alone -- which
    // is blind to (a) the first bitmap prime's cache-residency (a memory-bound p>=17 bitmap is ~2x the
    // cyc/model of a cache-resident p<=13 one) and (b) the streamed-generator build cost -- score each
    // feasible subset by estimated TOTAL thread-cycles = nmodels*cnt*cyc_per_model + build_cost, and
    // minimize that.  cyc_per_model = PM_GEN + (first-bitmap cache-resident ? PM_CACHE : PM_MEM);
    // build_cost (streamed subset only) ~ PM_BUILD * p^4 (the 6p^4 sweep + ~p^4.5 expand, in cycles).
    // Calibrated on the AMD Ryzen box (cache-resident ~12, memory-bound ~24 cyc/model; p=53 build ~3e11
    // thread-cycles).  Correctness-safe: it only changes WHICH feasible (bound >= height, within
    // budget) subset is chosen, never the height/coverage.
    double PM_GEN = 6, PM_CACHE = 6, PM_MEM = 18, PM_BUILD = 4e4; int PM_CACHE_P = 13;
    double bestwall = 1e308;
    const char *pin = primes;              // --primes pins the CRT generation set (overrides auto selection);
    if ( pin ) {                           // the rest become filters, the smallest non-gen the required first bitmap.
        char pset[MAXTESTP+1] = {0}; const char *sp = pin;   // indexed by prime value (up to MAXTESTP)
        while ( *sp ) {
            int v = atoi(sp);
            if ( v < 2 || v > MAXTESTP ) { fprintf (stderr, "Error: --primes includes %d, not an available CRT prime.\n", v); return 2; }
            pset[v] = 1; while ( *sp && *sp != ',' ) sp++; if ( *sp == ',' ) sp++;
        }
        for ( int v = 2 ; v <= MAXTESTP ; v++ ) if ( pset[v] ) {
            int ok = 0; for ( int k = 0 ; k < e ; k++ ) if ( recs[k].p == (uint32_t)v ) ok = 1;
            if ( ! ok ) { fprintf (stderr, "Error: --primes includes p=%d, not an available CRT prime.\n", v); return 2; }
        }
        subset = 0;
        // On demand: exact-build any pinned estimate-only generator NOW (the optimizer's estimate is
        // unreliable for dense primes), so cnt below uses the TRUE count -- without this the scan loop
        // bound cnt (from the estimate) and the odometer digit range recs[0].n (the true count) would
        // disagree and the scan would cover only the estimate-fraction of the generator's members.
        // A pinned over-MAXN prime is STREAMED iff stream-eligible (ondemand_pbuild < p <= MAXSTREAMP);
        // otherwise it cannot be enumerated and is an error.
        for ( int k = 0 ; k < e ; k++ ) if ( pset[recs[k].p]
                                             && !recs[k].reps && (int)recs[k].p > ondemand_pbuild ) {
            int streamcand = (int)recs[k].p <= MAXSTREAMP; long ntop = 0;
            recs[k].nreps = g2_build_reps (recs+k, twists, threads, &recs[k].reps, &ntop, streamcand ? &recs[k].orbofs : NULL);
            recs[k].n = ntop;
            recs[k].r = (double)ntop / sqrt((double)recs[k].p); for ( int jj = 0 ; jj < 4 ; jj++ ) recs[k].r /= recs[k].p;
            if ( ntop > maxn ) {
                if ( ! streamcand ) { fprintf (stderr, "Error: --primes includes p=%d with n=%ld > MAXN=%ld and p > MAXSTREAMP=%d (too many models to materialize, not stream-eligible).\n", recs[k].p, ntop, maxn, MAXSTREAMP); return 2; }
                recs[k].streamed = 1;
                if ( verbose ) fprintf (stderr, "Pinned p=%d: n=%ld > MAXN, STREAMING it as the top CRT digit.\n", recs[k].p, ntop);
            }
        }
        int nstream = 0;
        uint128_t tcnt = 1; long tm = 1;
        for ( int k = 0 ; k < e ; k++ ) if ( pset[recs[k].p] ) {
            subset |= (1u<<k); tm *= recs[k].p; tcnt *= recs[k].n;
            if ( recs[k].streamed ) nstream++;
        }
        if ( nstream > 1 ) { fprintf (stderr, "Error: --primes pins %d streamed generators (n > MAXN); only one can be the (outer) streamed digit.\n", nstream); return 2; }
        m = tm; cnt = (uint64_t)tcnt;
        fprintf (stderr, "Pinned CRT generation set %s: m=%ld, coefficient bound %ld\n", pin, tm, ((fold2 ? 2*tm : tm) - 1) / 2);
        if ( ((fold2 ? 2*tm : tm) - 1) / 2 < hbound ) {
            fprintf (stderr, "Error: --primes %s gives coefficient bound %ld < height %ld, so the search would be incomplete; pin more or larger primes.\n", pin, ((fold2 ? 2*tm : tm) - 1) / 2, hbound);
            return 2;
        }
    } else {
    // Verify-and-reselect loop (on-demand only): the subset optimizer scores each prime by recs[].n,
    // which for an un-built large prime (p > ondemand_pbuild) is only the r_bar*p^4.5 ESTIMATE. A
    // dense fiber can run ~10x that (e.g. F_41 for 1274_1: est 21M, true 165M) -- and an estimate
    // under MAXN whose true count is over MAXN gets selected as a generator the optimizer would
    // otherwise reject, then materialized into a ~1.3 GB ctx->c with a serial qsort. So after each
    // selection, exact-build any selected estimate-only generator to learn its true n_p; if that
    // changes (in particular busts MAXN, excluding it next pass), reselect. The build is now parallel
    // (a few seconds) and its reps are tiny and cached for the materialization pass, so this is cheap
    // and converges in 1-2 passes (a prime's n only ever transitions estimate -> true once).
    // RESELECT_KAPPA (2026-07-12): once the winner is fully verified, any subset resting on
    // ESTIMATED n_p that scores within this factor of it is exact-built too and selection
    // re-runs on the truth -- a genuinely-cheaper estimated subset gets to prove it.  Measured
    // motivation: 1274_1 pskip-3 twist h=800, where the all-exact {5,17,19} (80.7 vCPU-y) beat
    // the truly-1.6x-cheaper estimated {31,53} (50.6) on estimator noise alone.
    double RESELECT_KAPPA = 4.0;
    double pp_w[8]; uint32_t pp_j[8]; int pp_n = 0;      // --plan-probe: top-K modeled subsets (final pass)
    for ( int reselect = 1 ; reselect ; ) {
        reselect = 0;
        subset = 0; cnt = 1; m = 1; bestcnt = (uint128_t)maxcnt + 1; bestwall = 1e308;
        double best_est_wall = 1e308; uint32_t best_est_subset = 0;
        pp_n = 0;
        for ( uint32_t j = 0 ; j < (1u<<e) ; j++ ) {
            long tm = 1; uint128_t tcnt = 1, tcnt_raw = 1; int nstream = 0, any_unver = 0;
            for ( int k = 0 ; k < e ; k++ ) if ( j&(1<<k) ) {
                tm *= recs[k].p;
                // Score an UNVERIFIED large-prime generator (on-demand, p>pbuild, no reps yet) by its
                // estimate x ESTIMATE_SAFETY, so the cnt-min objective won't pick a marginal speculative
                // generator over a certain all-built subset. The MAXN feasibility check stays on the
                // RAW estimate so a generator that is the only route to the height remains eligible
                // (verify-and-reselect below then exact-builds it and learns the true count).  The cost
                // model uses tcnt_raw (no safety; the build_cost term is its speculative-streaming guard).
                int unver = !recs[k].reps && (int)recs[k].p > ondemand_pbuild;
                any_unver |= unver;
                tcnt *= ( unver ? (uint128_t)recs[k].n * ESTIMATE_SAFETY : (uint128_t)recs[k].n );
                tcnt_raw *= (uint128_t)recs[k].n;
                // STREAMING (Piece 1): an on-demand large prime (ondemand_pbuild < p <= MAXSTREAMP) may
                // be the STREAMED top CRT digit -- its n_p members are produced on the fly at scan time
                // (load_stream), never materialized -- so it is EXEMPT from the MAXN materialization cap.
                // At most one streamed digit per subset (only the outer odometer digit streams).  A prime
                // over MAXN that is NOT stream-eligible (p > MAXSTREAMP, point-count filter only) keeps
                // the hard MAXN reject.
                int streamcand = (int)recs[k].p > ondemand_pbuild && (int)recs[k].p <= MAXSTREAMP;
                if ( recs[k].n > maxn ) {
                    if ( ! streamcand || ++nstream > 1 ) { tcnt = 0; break; }
                }
                // Reject over-cap subsets HERE (mtot <= 16378 is the 16-bit pipeline bound) so the
                // optimizer picks the best subset within the cap instead of aborting post-selection.
                // The early break also keeps tm small (<= 16378*127), avoiding signed overflow on the
                // full ~1e25 prime product (previously latent UB).
                // The maxcnt CAP tests the RAW estimate (2026-07-12): with the x8-per-prime
                // ESTIMATE_SAFETY inflating tcnt, a genuinely-cheaper two-large-prime subset was
                // rejected as "over budget" while a 6x-costlier all-exact subset passed (measured:
                // 1274_1 h=800 pskip-3 twist, est {31,53} = 9.1e15 raw but 5.8e17 with safety^2 >
                // maxcnt 5e17 -> the 5.5e17-model {5,17,19} won).  The verify-and-reselect loop
                // re-tests the cap on the EXACT count after building, so capping on the raw
                // estimate never lets a truly-over-budget config through to the scan.
                if ( tcnt_raw > maxcnt || (fold2 ? 2*tm : tm) > 16378 ) { tcnt = 0; break; }
            }
            if ( ! tcnt || tcnt_raw > maxcnt ) continue;
            if ( heightmode ) {
                long eff = fold2 ? 2*tm : tm;                       // eventual mtot
                if ( (eff-1)/2 < hbound ) continue;                // bound too small
                // Cache/build-aware wall-cost: scan thread-cycles + streamed build cost (see above).
                int fbp = 9999, streamp = 0;                       // first bitmap prime; streamed prime in j
                for ( int k = 0 ; k < e ; k++ ) {
                    if ( j & (1u<<k) ) { if ( recs[k].n > maxn ) streamp = recs[k].p; }   // the streamed (over-maxn) digit
                    else if ( (int)recs[k].p <= 23 && (int)recs[k].p < fbp ) fbp = recs[k].p;  // cache-resident first bitmap
                }
                double cyc_pm = PM_GEN + (fbp <= PM_CACHE_P ? PM_CACHE : PM_MEM);
                double models = (double)(fold2 ? n2 : 10) * (double)(uint64_t)tcnt_raw;
                double wall = models * cyc_pm + (streamp ? PM_BUILD * (double)streamp*streamp*streamp*streamp : 0);
                if ( wall < bestwall || (wall == bestwall && (long)m < tm) ) { bestwall = wall; bestcnt = tcnt; cnt = tcnt; subset = j; m = tm; }
                if ( any_unver && wall < best_est_wall ) { best_est_wall = wall; best_est_subset = j; }
                if ( t_pprobe > 1 && ( pp_n < (int)t_pprobe || wall < pp_w[pp_n-1] ) ) {
                    int i = pp_n < (int)t_pprobe ? pp_n++ : pp_n - 1;
                    while ( i > 0 && wall < pp_w[i-1] ) { pp_w[i] = pp_w[i-1]; pp_j[i] = pp_j[i-1]; i--; }
                    pp_w[i] = wall; pp_j[i] = j;
                }
            } else {
                if ( tm < m ) continue;
                if ( tm > m  || tcnt < cnt ) { cnt = tcnt; subset = j; m = tm; }
            }
        }
        int built_any = 0;
        uint32_t bset = subset;
        for ( int pass = 0 ; pass < 2 ; pass++ ) {
        for ( int k = 0 ; k < e ; k++ ) {
            if ( !(bset & (1u<<k)) || recs[k].reps || (int)recs[k].p <= ondemand_pbuild ) continue;
            long oldn = recs[k].n, ntop = 0;
            int streamcand = (int)recs[k].p <= MAXSTREAMP;   // build with orbofs (it may exceed MAXN and stream)
            recs[k].nreps = g2_build_reps (recs+k, twists, threads, &recs[k].reps, &ntop, streamcand ? &recs[k].orbofs : NULL);
            recs[k].n = ntop;
            recs[k].r = (double)ntop / sqrt((double)recs[k].p); for ( int jj = 0 ; jj < 4 ; jj++ ) recs[k].r /= recs[k].p;
            int willstream = streamcand && ntop > maxn;       // over MAXN => stream it (no materialization)
            if ( verbose ) fprintf (stderr, "Built %s estimate-prime p=%d to verify its count: n=%ld (estimate was %ld)%s\n",
                                    pass ? "near-winner" : "selected", recs[k].p, ntop, oldn,
                                    willstream ? " -- exceeds maxn, will STREAM it as the top CRT digit"
                                               : (ntop > maxn ? " -- exceeds maxn, reselecting without it" : ""));
            built_any = 1;
            if ( ntop != oldn ) reselect = 1;
        }
        // The winner was already fully verified: give the best ESTIMATED subset within
        // RESELECT_KAPPA of it one exact-build pass so it can prove (or lose) its ranking.
        if ( pass == 0 ) {
            if ( built_any || best_est_wall >= RESELECT_KAPPA * bestwall || ! best_est_subset ) break;
            bset = best_est_subset; reselect = 1;   // rescore with the verified counts either way
        }
        }
    }
    // --plan-probe: measured bake-off of the top-K modeled subsets.  Each candidate is
    // probed by re-running this binary with --primes pinned + --estimate (the real scan
    // loop, ~4 s), and measured total thread-time (models x thread-ns) decides.  Under
    // --estimate this reports the table and exits; otherwise the winning full run
    // proceeds via exec with --primes pinned (clean setup, caches warm from the probes).
    if ( t_pprobe > 1 ) {
        char pstr[8][64];
        fprintf (stderr, "Plan-probe: %d candidates by modeled wall:\n", pp_n);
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
    }   // end auto-select (the --primes pin path bypasses the reselect loop)
    // Free the cached reps of any large prime built only to verify its count but not finally selected
    // as a generator (e.g. F_41 above, dropped for busting MAXN). p <= ondemand_pbuild reps stay --
    // a non-generator among them is a bitmap filter and the bitmap build re-uses its reps.
    for ( int k = 0 ; k < e ; k++ )
        if ( !(subset & (1u<<k)) && (int)recs[k].p > ondemand_pbuild && recs[k].reps )
            { free (recs[k].reps); recs[k].reps = NULL; recs[k].nreps = 0; free (recs[k].orbofs); recs[k].orbofs = NULL; }
    // Mark the selected over-MAXN stream candidate (the unique generator with n > MAXN) as streamed:
    // it keeps reps+orbofs and is NEVER materialized into ctx->c/cv (the scan's outer odometer digit
    // produces its members on the fly via load_stream).
    for ( int k = 0 ; k < e ; k++ )
        if ( (subset & (1u<<k)) && recs[k].reps && recs[k].orbofs && recs[k].n > maxn ) recs[k].streamed = 1;
    s = ui32_wt(subset);
    for ( int i = 0, j = -1 ; i < s ; i++ ) {
        for ( j++ ; !(subset&(1<<j)) ; j++ );
        SWAP(recs[i],recs[j]);
    }
    // p=2 fold setup (the fold2 decision + n2/models2 were finalized before subset selection above:
    // the --pskip 2 suppression and the forced-bad-prime-at-2 auto-skip).  Apply the chosen fold: set
    // the total modulus mtot=2*m, the per-position model count nmodels=n2, and the lane->h map modelk.
    int dedup = !nodedup;   // canonical symmetry dedup (every curve input, fold or not); --no-dedup keeps all reps
    mtot = m;
    if ( fold2 ) {
        nmodels = n2; mtot = 2*m;
        for ( int i = 0 ; i < n2 ; i++ ) modelk[i] = models2[i].k;
        fprintf (stderr, "Folding p=2: L-poly (%d,%d), %d models over the 10 h-models; total modulus mtot=%lu = 2*%lu\n", a1_2, a2_2, n2, mtot, m);
        if ( verbose ) {
            int kh[10] = {0}; for ( int i = 0 ; i < n2 ; i++ ) kh[models2[i].k]++;
            fprintf (stderr, "  models per h-index:");
            for ( int k = 0 ; k < 10 ; k++ ) if ( kh[k] ) fprintf (stderr, " hs[%d]x%d", k, kh[k]);
            fprintf (stderr, "\n");
        }
    }
    // The scan emits only the canonical representative of each symmetry class, so map the target to
    // its canonical form too (else the self-check would miss a non-canonical target). Applies to
    // every curve input, fold or not.
    if ( dedup && target_k >= 0 ) f_canonicalize (target, target_k);
    fprintf (stderr,"m = %ld, cnt = %ld = 10^%.1f <= 10^%.1f\n", mtot, (long)nmodels*cnt, log((double)nmodels*cnt)/log(10), log((double)nmodels*(double)maxcnt)/log(10));
    if ( s == 0 ) {
        if ( heightmode )
            fprintf (stderr, "Error: no CRT subset reaches coefficient bound %ld within the pipeline cap mtot <= 16378\n"
                             "and the per-job candidate budget (10^%.1f x %d jobs). Lower the height, raise\n"
                             "--maxcnt or --jobs, or supply more generator primes (full (p,a1,a2) triples).\n", hbound, log((double)heightcap)/log(10), jobs);
        else
            fprintf (stderr, "Error: no usable CRT primes -- every prime's L-poly was non-Jacobian, or its\n"
                             "g2f<p>.txt data file was missing, so m=1 and there is nothing to scan. Check the\n"
                             "input triples and that the /usr/local/data/g2f<p>.txt data files are installed.\n");
        return 1;
    }
    // 16-bit pipeline binding constraint:
    //   gen:   4f must fit int16 with |f| < m/2  =>  m <= 16384.
    //   sieve: a = g + bias < 4m + p0 must fit uint16 (vpmulhuw Barrett)
    //          => m <= (65535 - p0)/4 = 16378 for the worst-case p0 = 23.
    // The user's target range has m <= ~4096, far inside this bound.
    if ( mtot > 16378 ) {
        fprintf (stderr, "Error: this scanner requires m <= 16378 (16-bit pipeline); got m=%ld.\n", mtot);
        return 2;
    }
    // Representability: odd mtot covers |f_i| <= (mtot-1)/2, so mtot == 2*ht+1 suffices;
    // even mtot (fold) covers (-mtot/2, mtot/2], so -ht needs mtot >= 2*ht+2 (strict >).
    have_target = ( target_k >= 0 && ((mtot&1) ? mtot >= 2*ht+1 : mtot > 2*ht+1) );
    // A streamed generator's members are produced in orbit-grouped order (not the globally-sorted
    // ctx->c order), and it has no ctx->c to bsrch, so its odometer INDEX can't be computed -- the
    // printed target_cnt then omits the streamed (top) digit and the per-job target prediction is
    // approximate.  But the "Found target" self-check itself does NOT use target_cnt: scalar_tail_emit
    // compares every emitted candidate to target[] directly (sets foundit), so we KEEP have_target on
    // (the self-check still validates the streamed CRT math) and only the streamed digit's bsrch is
    // skipped (it `continue`s before the index block below).
    { int any_stream = 0; for ( int i = 0 ; i < s ; i++ ) if ( recs[i].streamed ) any_stream = 1;
      if ( have_target && any_stream ) fprintf (stderr, "Note: a streamed generator is in use -- the printed target_cnt omits its (top) digit and per-job target prediction is approximate; the \"Found target\" self-check is exact (direct f-compare).\n"); }
    if ( have_target ) fprintf (stderr, "We have a target with height %ld\n", ht);

    qsort (recs, s, sizeof(recs[0]), rcmpn);
    qsort (recs+s, e-s, sizeof(recs[0]), rcmpp);    // sort by p (determines bitmap size, could argue for weighting r over p when p's are close)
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
        if ( ctx->streamed ) {   // members never materialized: only m/minv/recip16 needed (cv via load_stream)
            assert (i == s-1);   // the streamed prime is the largest n -> sorts to the outer (top) odometer digit
            ctx->r = ctx->n; ctx->r /= sqrt(p); for ( int j = 0; j < 4 ; j++ ) ctx->r /= p;
            ctx->m = pm; ctx->minv = b32_exp_ui (b32_red(pm,p,pinv), p-2, p, pinv); pm *= p;
            ctx->recip16 = 65536u / p; ctx->x = -1; ctx->cv = NULL;
            fprintf (stderr, "Streamed generator p=%d: %ld orbit reps, n_%d = %ld (ratio=%.3f), members not materialized\n", p, ctx->nreps, p, ctx->n, ctx->r);
            continue;
        }
        if ( !ctx->reps ) {   // estimate-only prime now selected as a generator: build it exactly
            long ntop = 0; ctx->nreps = g2_build_reps (ctx, twists, threads, &ctx->reps, &ntop, NULL); ctx->n = ntop;
            if ( verbose ) fprintf (stderr, "Exact-built selected estimate-prime p=%d: n=%ld\n", p, ctx->n);
        }
        ctx->c = malloc (8*ctx->n);
        long n = 0;
        {
            // re-expand the orbit reps cached in the counting pass (both +-a1 families folded in)
            char *fs = ctx->reps; long nfs = ctx->nreps;
            #pragma omp parallel num_threads(threads)
            {
                int tid = omp_get_thread_num();
                if ( tid < nfs ) {
                    char *c = malloc(8L*3*p*(p-1)*(p-1)*(p+1));
                    for ( long j = 0 ; j < nfs ; j++ ) {
                        if ( (j%omp_get_num_threads()) != tid ) continue;   // the actual team, which may be smaller than threads
                        int k = g2_orbit_df(c, fs+8*j, p, pinv);
                        #pragma omp critical(copy)
                        { memcpy (ctx->c+8*n,c,8*k); n += k; if ( verbose && verbose_orbits ) { fprintf (stderr, "GL(2,%d)-orbit of size %d for ", p, k); c_poly_fprint(stderr, fs+8*j); } }
                    }
                    free (c);
                }
            }
            // free reps AND orbofs: a stream-eligible prime (p in (pbuild,MAXSTREAMP]) that materialized
            // (n<=maxn, not streamed) was built with an orbofs table in the reselect; free it here too.
            free (ctx->reps); ctx->reps = NULL; ctx->nreps = 0; free (ctx->orbofs); ctx->orbofs = NULL;
        }
                assert (n == ctx->n);
        // Canonically sort the orbit-expanded residues. The critical(copy) above appends them in
        // nondeterministic thread-completion order, so the index of any curve -- hence target_cnt
        // and which job a candidate falls in -- varied with thread count and run-to-run scheduling.
        // The match set is order-independent (the scan is the Cartesian product of all residues),
        // so sorting only makes target_cnt / job assignment deterministic. cv is built from ctx->c
        // below, so it stays in lockstep. (Each entry is an 8-byte int64 with a zero pad byte.)
        // Hence sort ONLY when something depends on the residue order: the target self-check (the
        // bsrch index just below) or a job split (deterministic per-job assignment). A plain single
        // job / --estimate run needs no order, so we skip the sort entirely -- on a large generator
        // that was a multi-second parallel radix pass over the 165M-residue ctx->c for nothing.
        // (Parallel radix when it does run -> same order as ccmp; a serial qsort here was ~15s.)
        if ( have_target || jobs > 1 ) psort64 ((int64_t *)ctx->c, ctx->n, threads);
        ctx->x = -1;
        if ( have_target ) {
            ctx->x = bsrch ((int64_t*)ctx->c, ctx->n, *(int64_t*)ctx->fp);   // sorted now -> binary search
            assert (ctx->x >= 0);
            target_cnt += pn*ctx->x; pn *= n;
        }
        ctx->r = ctx->n; ctx->r /= sqrt(p); for ( int j = 0; j < 4 ; j++ ) ctx->r /= p;
        ctx->m = pm;
        ctx->minv = b32_exp_ui (b32_red(pm,p,pinv), p-2, p, pinv); pm *= p;
        // Precompute the per-prime hot-loop constants: floor(2^16/p) for the SIMD
        // CRT-setup Barrett, and cv[j] = (i4 * c_raw[j]) mod p in [0,p) for every
        // residue position. cv replaces the per-tcnt blockA reduction with a load
        // (no more abs/mullo/Barrett/conditional negate in the hot path).
        ctx->recip16 = 65536u / p;
        ctx->cv = malloc (8*ctx->n);
        // Parallel: independent per residue. A serial loop here was ~2-5s on a 165M-residue generator.
        #pragma omp parallel for num_threads(threads) schedule(static)
        for ( long j = 0 ; j < ctx->n ; j++ ) {
            for ( int d = 0 ; d < 7 ; d++ ) {
                int64_t a = (int64_t)ctx->i4 * (int64_t)((signed char *)ctx->c)[8*j + d];
                ctx->cv[8*j + d] = (char)b32_red_si(a, p, pinv);
            }
            ctx->cv[8*j + 7] = 0;  // padding byte (lane 7 unused by the gen)
        }
        fprintf (stderr, "Enumerated %ld (ratio=%.3f) genus 2 curves over F_%d with L-poly coeffs a1=%d, a2=%d in %.3f secs\n", ctx->n, ctx->r, ctx->p, ctx->a[0], ctx->a[1], get_time()-t);
    }
    assert (pm == m);

    // Bitmap region = filter primes <= 23 in [s,e). Demote the LARGEST <=23 prime to the
    // point-count region (skip its big bitmap build -- p=23 alone is 425 MB; survivors reaching
    // the 3rd+ prime are ~1e-4 rare so the scan cost is negligible). Never demote recs[s]: the
    // first bitmap prime is the SIMD sieve filter AND the hard "required" filter the allow-k
    // disjoint-set protocol pins via G2_FIRST_BITMAP (and with no <=23 prime at all the old
    // unconditional e-- underflowed into the CRT-generator slots).
    for ( e = s ; e < n && recs[e].p <= 23 ; e++ );
    if ( e > s+1 ) e--;
    for ( int i = s ; i < e ; i++ ) {
        double t = get_time();
        struct prime_context *ctx = recs+i;
        uint32_t p = ctx->p, pinv = ctx->pinv;
        if ( !ctx->reps ) {   // estimate-only prime now selected as a bitmap filter: build it exactly
            long ntop = 0; ctx->nreps = g2_build_reps (ctx, twists, threads, &ctx->reps, &ntop, NULL); ctx->n = ntop;
        }
        uint64_t bits = (uint64_t)p*p*p*p*p*p*p;
        ctx->b = bm_alloc(bits);
        // Per-bitmap-prime SIMD constants: recip16 = floor(2^16/p) for the
        // vpmulhuw Barrett, bias16 = p*((2m)/p+1) lifting g into [0, 4m+p) before
        // reduction. (int16 cast wraps cleanly for the few (m,p) that overflow
        // int16; add_epi16 + vpmulhuw work mod 2^16.)
        ctx->recip16 = 65536u / p;
        ctx->bias16  = (int16_t)(p * ((2*mtot)/p + 1));   // lift g in (-2*mtot, 2*mtot] into [0, 4*mtot+p)
        // Parallel over the iso-class reps (the serial bitmap builds dominated startup, ~1.5s of
        // 2.1s on a typical target -- and the drivers launch hundreds of runs); per-thread orbit
        // buffer, lock-free atomic OR into the shared bitmap (the bitmap is a set: write order is
        // irrelevant and the atomic OR never loses bits, unlike a plain RMW |=).
        long n = 0;
        // residue source: the on-demand reps cached in the counting pass (bitmap primes are
        // p<=23 <= pbuild, so always exact-built; both +-a1 families already folded in)
        {
            char *fs = ctx->reps; long nfs = ctx->nreps;
            #pragma omp parallel num_threads(threads) reduction(+:n)
            {
                char *c = malloc (8L*3*p*(p-1)*(p-1)*(p+1));
                #pragma omp for schedule(dynamic,16)
                for ( long j = 0 ; j < nfs ; j++ ) {
                    int k = g2_orbit_df(c, fs+8*j, p, pinv);
                    n += k;
                    for ( int l = 0 ; l < k ; l++ ) {
                        char *f = c+8*l;
                        uint64_t z = f[6];
                        z = p*z + b32_red_si(f[5], p, pinv);
                        z = p*z + b32_red_si(f[4], p, pinv);
                        z = p*z + b32_red_si(f[3], p, pinv);
                        z = p*z + b32_red_si(f[2], p, pinv);
                        z = p*z + b32_red_si(f[1], p, pinv);
                        z = p*z + b32_red_si(f[0], p, pinv);
                        __atomic_fetch_or (&ctx->b[z>>6], bitmap_mask_tab[z&0x3f], __ATOMIC_RELAXED);
                    }
                }
                free (c);
            }
        }
        free (ctx->reps); ctx->reps = NULL; ctx->nreps = 0;
        assert (n == ctx->n);
        fprintf (stderr, "Created %ld-bitmap (%.1f MB) with %ld bits set for p=%d in %.3fs\n", bits, (double)bits/(1<<23), ctx->n, ctx->p, get_time()-t);
    }
    fprintf (stderr, "Setup took %.3fs\n", get_time()-start);
    if ( have_target ) fprintf (stderr,  "target_k=%d, target_cnt=%ld\n", target_k, target_cnt);

    // Precompute the CRT lift of the h-dependent part of f, once for the whole
    // scan. Since CRT is a ring isomorphism, f[j] mod m = CRT_i(c[i][j] +
    // hh[k][i][j]) = (Cf[j] + Hsum[k][j]) mod m, where Cf is the curve part
    // (folded once per odometer position in the scan) and Hsum is this constant.
    // The per-(odometer,k) CRT fold then collapses to one add + conditional
    // reduce. Folded forward (same order/precomputed m,minv as the scan).
    uint64_t Hsum[10][7];
    for ( int k = 0 ; k < 10 ; k++ )
        for ( int j = 0 ; j < 7 ; j++ ) {
            uint64_t v = (unsigned char)recs[0].hh[k][j];
            for ( int i = 1 ; i < s ; i++ )
                v = b32_crt64 (v, recs[i].m, (unsigned char)recs[i].hh[k][j], recs[i].p, recs[i].minv, recs[i].pinv);
            Hsum[k][j] = v;
        }

    // Suffix constants for the incremental (prefix-cached) odometer CRT (see
    // icrt_fold): icrt_mS[j] = prod_{l=j}^{s-1} p_l (the modulus of partial P[j]),
    // icrt_minvS[j] = icrt_mS[j+1]^{-1} mod p_j (the Garner multiplier inverse for
    // folding digit j into P[j+1]). The reverse-digit fold computes the same unique
    // CRT lift mod m as the forward fold (recs[i].m/minv), byte-identically.
    uint32_t icrt_mS[MAXFACTORS+1], icrt_minvS[MAXFACTORS];
    icrt_mS[s] = 1;
    for ( int j = s-1 ; j >= 0 ; j-- ) {
        icrt_mS[j] = recs[j].p * icrt_mS[j+1];
        icrt_minvS[j] = b32_exp_ui (b32_red (icrt_mS[j+1], recs[j].p, recs[j].pinv), recs[j].p-2, recs[j].p, recs[j].pinv);
    }
    assert (icrt_mS[0] == m);

    // The 16-bit generation packs THREE coefficients per 512-bit register
    // (lanes 0-9, 10-19, 20-29 are the 10 h-models for coeffs 3g, 3g+1, 3g+2;
    // lanes 30-31 are padding). 7 coefficients -> 3 groups {0,1,2},{3,4,5},{6}.
    // Lanes 0-9 store straight to bufg; lanes 10-19 and 20-29 need a cross-lane
    // permute (`vpermw`) before the masked 256-bit store. Centering happens
    // once per group on the 30 packed lanes (saves 1 centering pass vs the
    // old 2-coeff/4-group layout).
    int16_t HsumT3[3][32], h2sT3[3][32];
    memset (HsumT3, 0, sizeof(HsumT3)); memset (h2sT3, 0, sizeof(h2sT3));
    for ( int k = 0 ; k < 10 ; k++ ) {
        // Group 0: coeffs 0, 1, 2
        HsumT3[0][   k] = (int16_t)Hsum[k][0]; h2sT3[0][   k] = (int16_t)h2s[k][0];
        HsumT3[0][10+k] = (int16_t)Hsum[k][1]; h2sT3[0][10+k] = (int16_t)h2s[k][1];
        HsumT3[0][20+k] = (int16_t)Hsum[k][2]; h2sT3[0][20+k] = (int16_t)h2s[k][2];
        // Group 1: coeffs 3, 4, 5
        HsumT3[1][   k] = (int16_t)Hsum[k][3]; h2sT3[1][   k] = (int16_t)h2s[k][3];
        HsumT3[1][10+k] = (int16_t)Hsum[k][4]; h2sT3[1][10+k] = (int16_t)h2s[k][4];
        HsumT3[1][20+k] = (int16_t)Hsum[k][5]; h2sT3[1][20+k] = (int16_t)h2s[k][5];
        // Group 2: coeff 6 only (degenerate, just lanes 0-9)
        HsumT3[2][   k] = (int16_t)Hsum[k][6]; h2sT3[2][   k] = (int16_t)h2s[k][6];
    }
    // Permutation index tables for extracting lanes 10-19 and 20-29 down to
    // lanes 0-9 of a __m256i, ready for the masked 256-bit store.
    static const int16_t perm10_19_idx[32] __attribute__((aligned(64))) =
        { 10,11,12,13,14,15,16,17,18,19, 0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 };
    static const int16_t perm20_29_idx[32] __attribute__((aligned(64))) =
        { 20,21,22,23,24,25,26,27,28,29, 0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 };
    __m512i perm10_19 = _mm512_load_si512((const void*)perm10_19_idx);
    __m512i perm20_29 = _mm512_load_si512((const void*)perm20_29_idx);

    // p=2 generation lane tables: lane i (0..n2-1) holds model i's values for each coefficient j.
    // HsumP = Hsum[h] (h-part CRT over the odd primes), h2P = h^2, phiP = parity vector phi=f mod 2.
    // One coefficient per 32-lane int16 register; the generation loops over ceil(n2/32) lane-chunks
    // (a single chunk == the original smooth-fold pass; the bad fold's up-to-160 models need more).
    int16_t HsumP[7][NMODELS_MAX], h2P[7][NMODELS_MAX], phiP[7][NMODELS_MAX];
    if ( fold2 ) {
        memset (HsumP, 0, sizeof(HsumP)); memset (h2P, 0, sizeof(h2P)); memset (phiP, 0, sizeof(phiP));
        for ( int i = 0 ; i < n2 ; i++ ) {
            int k = models2[i].k;
            for ( int j = 0 ; j < 7 ; j++ ) {
                HsumP[j][i] = (int16_t)Hsum[k][j];
                h2P[j][i]   = (int16_t)h2s[k][j];
                phiP[j][i]  = (int16_t)models2[i].phi[j];
            }
        }
    }
    if ( jobs  > 1 ) {
        fprintf (stderr, "Beginning job %d of %d scanning %ld (10^%.1f) of %ld (10^%.1f) candidate curve equations%s using %d threads (coefficient bound %ld)\n", jobid, jobs, (long)nmodels*cnt/jobs, log10((double)nmodels*cnt/jobs), (long)nmodels*cnt, log10((double)nmodels*cnt), twists ? " (including twists)"  : "", threads, (mtot-1)/2);
    } else  {
        fprintf (stderr, "Beginning scan of %ld (10^%.1f) candidate curve equations%s using %d threads (coefficient bound %ld)\n", (long)nmodels*cnt, log10((double)nmodels*cnt), twists ? " (including twists)"  : "", threads, (mtot-1)/2);
    }
    fflush(stdout);
    start = get_time();
    int show_counts = ! isatty(fileno(stdout));
    int matches = 0;
    int foundit = 0;
    uint64_t cycles = 0;
    uint64_t total_pass1 = 0, total_pass2 = 0;   // sieve survivor counters (cumulative across threads in this job)
    uint64_t probe_steps = 0;                    // --estimate: odometer steps actually processed across this job's threads
    double probe_secs = 4.0;                     // --estimate probe length (G2_ESTIMATE_SECS)
    { char *ps = getenv("G2_ESTIMATE_SECS"); if ( ps && atof(ps) > 0 ) probe_secs = atof(ps); }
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
    // Streamed top CRT digit: recs[s-1] (the largest n_p, hence the outer/slowest odometer digit) may
    // be a streamed generator whose members are produced on the fly via load_stream (Piece 1).  Each
    // thread needs a private orbit-expansion buffer sized to the largest orbit (from orbofs, exact).
    int streamed = (s > 0) && recs[s-1].streamed;
    struct prime_context *tc = recs + (s-1);
    // Per-thread orbit buffer for load_stream's g2_orbit_df, sized EXACTLY as every other g2_orbit_df
    // caller (the build at ~L1107, the materialization at ~L2196): g2_orbit_df writes the full
    // pre-dedup PGL2xsquare transversal = |PGL2|*(p-1)/2 = p*(p-1)^2*(p+1)/2 = gl2/2 int64 entries
    // BEFORE the in-place sort+unique, so the buffer must hold gl2/2 regardless of the deduped orbit
    // size.  (Sizing to the max deduped orbit overflowed unless the largest orbit had trivial reduced
    // automorphism -- a coincidence; 8L*3*gl2 keeps the proven 6x margin the other callers use.)
    long stream_bufn = streamed ? 3L*(long)tc->p*(tc->p-1)*(tc->p-1)*(tc->p+1) : 0;   // entries (8 bytes each)
    if ( streamed ) {
        double memgb = 8.0 * stream_bufn * threads / (1024.0*1024.0*1024.0);
        double cap = 96.0; { char *mc = getenv("G2_STREAM_MEM_CAP"); if ( mc && atof(mc) > 0 ) cap = atof(mc); }
        if ( memgb > cap ) {
            fprintf (stderr, "Error: streamed p=%d needs %.1f GB of per-thread orbit buffers (%ld entries x %d threads);\n"
                             "exceeds G2_STREAM_MEM_CAP=%.0f GB. Use fewer --threads or raise the cap.\n", tc->p, memgb, stream_bufn, threads, cap);
            return 1;
        }
        long orbmax = 0; for ( long o = 0 ; o < tc->nreps ; o++ ) { long sz = tc->orbofs[o+1]-tc->orbofs[o]; if ( sz > orbmax ) orbmax = sz; }
        fprintf (stderr, "Streamed digit p=%d: per-thread orbit buffer %ld entries (%.0f MB; largest orbit %ld), %.1f GB total over %d threads\n",
                 tc->p, stream_bufn, 8.0*stream_bufn/(1024*1024), orbmax, memgb, threads);
    }
    #pragma omp parallel num_threads(threads)
    {
        long x[MAXFACTORS+1];
        int tid = omp_get_thread_num();
        int i;
        int16_t bufg[7][SIEVE_B]; int bufn = 0;
        int16_t sufg[7][SUFG_B], sufk[SUFG_B]; int sufn = 0;   // survivor buffer for the batched 2nd-prime SIMD test
        uint64_t n_pass1 = 0, n_pass2 = 0;                     // local survivor counters; reduced into total_pass1/2 below
        uint64_t tsteps = 0;                                   // odometer steps this thread processed (for --estimate)
        struct scache sc = { 0, -1, 0, -1 };                   // per-thread streamed-orbit cache (top digit)
        if ( streamed ) sc.buf = malloc (8L * stream_bufn);
        memset (x,0,sizeof(x));
        uint64_t pcnt = ui_ceil_ratio(job_hi-job_lo,omp_get_num_threads());   // the actual team, which may be smaller than threads
        uint64_t scnt = job_lo + (uint64_t)tid*pcnt;  if ( scnt > job_hi ) scnt = job_hi;
        uint64_t ecnt = scnt + pcnt;  if ( ecnt > job_hi ) ecnt = job_hi;
        uint64_t tmp = scnt;
        x[0] = (tmp % recs->n) - 1; // -1 because we increment at the top of the loop
        for ( int i = 1 ; i < s ; i++ ) { tmp /= recs[i-1].n; x[i] = tmp % recs[i].n; }
        // Incremental CRT state: Pc[j] (1 <= j <= s-1) caches the partial fold of
        // odometer digits j..s-1 (the unique lift in [0, icrt_mS[j])); level 0 is the
        // final Cf and is never re-read, so it is not cached. Seed the cache from the
        // thread's starting digits x[1..s-1]: the first bump only touches x[0] (it
        // starts at (scnt mod n0)-1 <= n0-2, so it cannot carry), so the seed is valid.
        int32_t Pc[MAXFACTORS+1][16] __attribute__((aligned(64)));
        if ( s > 1 ) {
            __m512i Pv = streamed ? load_stream (x[s-1], &sc, tc) : icrt_loadcv (s-1, x[s-1]);
            _mm512_store_si512 ((__m512i*)Pc[s-1], Pv);
            for ( int j = s-2 ; j >= 1 ; j-- ) {
                Pv = icrt_fold (Pv, icrt_loadcv (j, x[j]), j, icrt_mS[j+1], icrt_minvS[j]);
                _mm512_store_si512 ((__m512i*)Pc[j], Pv);
            }
        }
        // Count ONLY the enumeration loop: the per-thread setup above (odometer seed, and for a
        // streamed top digit the orbit malloc + first load_stream expand) is excluded, so cyc/model
        // reflects time actually spent enumerating and is comparable across configs / candidate counts.
        uint64_t tcycles = get_cycles();
        double prog_next = 10.0;   // progress lines: at most one per 10 s (thread 0 extrapolates)
        double prog_prev_cyc = 0, prog_prev_ts = 0;   // last-print snapshot for the instantaneous rate
        for ( long tcnt = scnt ; tcnt < ecnt ; tcnt++ ) {
            if ( (tsteps & 0x3FFF) == 0 ) {
                if ( g_estimate && get_time() - start > probe_secs ) break;   // --estimate: stop after the probe window
                if ( ! tid && ! g_estimate ) {
                    double el = get_time() - start;
                    if ( el >= prog_next ) {
                        prog_next = el + 10.0;
                        double frac = (double)(tcnt - scnt) / (double)(ecnt > scnt ? ecnt - scnt : 1);
                        double cyc = (double)(get_cycles()-tcycles);
                        double avg = tsteps ? cyc/((double)tsteps*nmodels) : 0.0;
                        double inst = tsteps > prog_prev_ts ? (cyc-prog_prev_cyc)/(((double)tsteps-prog_prev_ts)*nmodels) : avg;
                        prog_prev_cyc = cyc; prog_prev_ts = tsteps;
                        fprintf (stderr, "  progress: %5.1f%%, %.2f G models, ~%.1f/%.1f cyc/model (now/avg), %.0fs elapsed, ETA %.0fs\n",
                            100.0*frac, (double)tsteps*nmodels*threads/1e9,
                            inst, avg,
                            el, frac > 0 ? el*(1.0-frac)/frac : 0.0);
                    }
                }
            }
            tsteps++;
            for ( x[i=0]++ ; x[i] == recs[i].n ; x[i] = 0, i++, x[i]++ );
            // Incremental vectorized CRT setup (see icrt_fold). The bump above leaves
            // i = the highest changed odometer digit, so the cached partials Pc[j] for
            // j > i are still valid: refold only levels i..0 (i = 0, a single fold, in
            // (n0-1)/n0 of all steps; the old code refolded all s levels every step).
            // The 7 coefficients ride in int32 lanes 0-6 exactly as before; the result
            // Cf is the same unique lift mod m, byte-for-byte.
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
                _mm512_storeu_si512 (Cf, Pv);   // lanes 0-6 = Cf[0..6]
            }
            // 16-bit candidate-axis generation: THREE coefficients per 512-bit
            // register (lanes 0-9, 10-19, 20-29 are the 10 h-models for coeffs
            // 3g, 3g+1, 3g+2). 7 coefficients -> 3 groups: full (3 coeffs) ×2 +
            // degenerate (1 coeff). Centering and g = 4f + h^2 in int16 (valid
            // for m <= 16384). Stores: lane-0-9 chunk is a direct masked 256-bit
            // store; lanes-10-19 and lanes-20-29 need a vpermw to bring them to
            // lanes 0-9 first. Requires AVX-512BW.
          if ( fold2 ) {
            // ---- p=2 generation: n2 models in lanes 0..n2-1, ONE coefficient per 32-lane
            // int16 register, with the parity lift mod m_odd -> 2*m_odd. Here m is the odd
            // CRT product m_odd and mtot = 2*m_odd is the total modulus. Cf (the curve-part
            // CRT, mod m_odd) is shared across all n2 models, exactly as the 10-h hoist.
            __m512i vmodd = _mm512_set1_epi16((short)m), v2modd = _mm512_set1_epi16((short)mtot), vone = _mm512_set1_epi16(1);
            // ceil(n2/32) lane-chunks: chunk at `base` holds models [base, min(n2,base+32)). For the
            // smooth fold (n2<=32) this is one pass with cmask == the old p2smask -> byte-identical;
            // the bad fold's up-to-160 models span up to 5 chunks (HsumP/h2P/phiP zero-padded past n2).
            for ( int base = 0 ; base < n2 ; base += 32 ) {
                int cn = n2 - base; if ( cn > 32 ) cn = 32;
                __mmask32 cmask = (cn >= 32) ? (__mmask32)0xFFFFFFFFu : (__mmask32)((1u<<cn)-1);
                for ( int j = 0 ; j < 7 ; j++ ) {
                    __m512i f = _mm512_add_epi16 (_mm512_set1_epi16((short)Cf[j]), _mm512_loadu_si512(&HsumP[j][base]));
                    f = _mm512_mask_sub_epi16 (f, _mm512_cmpge_epu16_mask(f, vmodd), f, vmodd);       // reduce -> [0, m_odd)
                    __mmask32 bad = _mm512_cmpneq_epi16_mask (_mm512_and_si512(f, vone), _mm512_loadu_si512(&phiP[j][base]));
                    f = _mm512_mask_add_epi16 (f, bad, f, vmodd);                                     // parity lift -> [0, 2*m_odd), == phi (mod 2)
                    f = _mm512_mask_sub_epi16 (f, _mm512_cmpgt_epu16_mask(f, vmodd), f, v2modd);      // center -> (-m_odd, m_odd]
                    __m512i g = _mm512_add_epi16 (_mm512_slli_epi16(f,2), _mm512_loadu_si512(&h2P[j][base]));
                    _mm512_mask_storeu_epi16 (&bufg[j][bufn+base], cmask, g);
                }
            }
          } else {
            __m512i vm16 = _mm512_set1_epi16((short)m), vmh16 = _mm512_set1_epi16((short)(m/2));
            // ----- Group 0: coeffs 0, 1, 2 -----
            {
                __m512i cfv = _mm512_setzero_si512();
                cfv = _mm512_mask_set1_epi16 (cfv, 0x000003FF, (short)Cf[0]);
                cfv = _mm512_mask_set1_epi16 (cfv, 0x000FFC00, (short)Cf[1]);
                cfv = _mm512_mask_set1_epi16 (cfv, 0x3FF00000, (short)Cf[2]);
                __m512i f = _mm512_add_epi16 (cfv, _mm512_loadu_si512(HsumT3[0]));
                f = _mm512_mask_sub_epi16 (f, _mm512_cmpge_epu16_mask(f, vm16), f, vm16);
                f = _mm512_mask_sub_epi16 (f, _mm512_cmpgt_epu16_mask(f, vmh16), f, vm16);
                __m512i g = _mm512_add_epi16 (_mm512_slli_epi16(f,2), _mm512_loadu_si512(h2sT3[0]));
                _mm256_mask_storeu_epi16 (&bufg[0][bufn], 0x03FF, _mm512_castsi512_si256(g));
                _mm256_mask_storeu_epi16 (&bufg[1][bufn], 0x03FF, _mm512_castsi512_si256(_mm512_permutexvar_epi16(perm10_19, g)));
                _mm256_mask_storeu_epi16 (&bufg[2][bufn], 0x03FF, _mm512_castsi512_si256(_mm512_permutexvar_epi16(perm20_29, g)));
            }
            // ----- Group 1: coeffs 3, 4, 5 -----
            {
                __m512i cfv = _mm512_setzero_si512();
                cfv = _mm512_mask_set1_epi16 (cfv, 0x000003FF, (short)Cf[3]);
                cfv = _mm512_mask_set1_epi16 (cfv, 0x000FFC00, (short)Cf[4]);
                cfv = _mm512_mask_set1_epi16 (cfv, 0x3FF00000, (short)Cf[5]);
                __m512i f = _mm512_add_epi16 (cfv, _mm512_loadu_si512(HsumT3[1]));
                f = _mm512_mask_sub_epi16 (f, _mm512_cmpge_epu16_mask(f, vm16), f, vm16);
                f = _mm512_mask_sub_epi16 (f, _mm512_cmpgt_epu16_mask(f, vmh16), f, vm16);
                __m512i g = _mm512_add_epi16 (_mm512_slli_epi16(f,2), _mm512_loadu_si512(h2sT3[1]));
                _mm256_mask_storeu_epi16 (&bufg[3][bufn], 0x03FF, _mm512_castsi512_si256(g));
                _mm256_mask_storeu_epi16 (&bufg[4][bufn], 0x03FF, _mm512_castsi512_si256(_mm512_permutexvar_epi16(perm10_19, g)));
                _mm256_mask_storeu_epi16 (&bufg[5][bufn], 0x03FF, _mm512_castsi512_si256(_mm512_permutexvar_epi16(perm20_29, g)));
            }
            // ----- Group 2: coeff 6 only (degenerate, lanes 0-9 only) -----
            {
                __m512i cfv = _mm512_mask_set1_epi16 (_mm512_setzero_si512(), 0x000003FF, (short)Cf[6]);
                __m512i f = _mm512_add_epi16 (cfv, _mm512_loadu_si512(HsumT3[2]));
                f = _mm512_mask_sub_epi16 (f, _mm512_cmpge_epu16_mask(f, vm16), f, vm16);
                f = _mm512_mask_sub_epi16 (f, _mm512_cmpgt_epu16_mask(f, vmh16), f, vm16);
                __m512i g = _mm512_add_epi16 (_mm512_slli_epi16(f,2), _mm512_loadu_si512(h2sT3[2]));
                _mm256_mask_storeu_epi16 (&bufg[6][bufn], 0x03FF, _mm512_castsi512_si256(g));
            }
          }
            bufn += nmodels;
            if ( bufn > SIEVE_B - nmodels ) { simd_sieve_flush(bufn,bufg,sufg,sufk,&sufn,nmodels,modelk,dedup,s,e,nn,n,m,twists,have_target,target_k,target_d,target,F,H,D,&matches,&foundit,show_counts,&n_pass1,&n_pass2); bufn = 0; }
        }
        if ( bufn ) { simd_sieve_flush(bufn,bufg,sufg,sufk,&sufn,nmodels,modelk,dedup,s,e,nn,n,m,twists,have_target,target_k,target_d,target,F,H,D,&matches,&foundit,show_counts,&n_pass1,&n_pass2); bufn = 0; }
        if ( sufn ) { drain_survivors(sufg,sufk,sufn,dedup,s,e,nn,n,twists,have_target,target_k,target_d,target,F,H,D,&matches,&foundit,show_counts,&n_pass2); sufn = 0; }
        free (sc.buf);
        #pragma omp critical(done)
        { cycles += get_cycles()-tcycles; total_pass1 += n_pass1; total_pass2 += n_pass2; probe_steps += tsteps; }
    }
    if ( show_counts ) fprintf (stderr, "\n");
    double t = get_time();
    if ( g_estimate ) {
        // Timing probe: extrapolate from the steps actually processed to the full job and the full scan.
        double pmodels = (double)probe_steps * nmodels;             // models the probe enumerated (this job)
        double jobmodels = (double)(job_hi-job_lo) * nmodels;       // models in this job (exact)
        double allmodels = (double)nmodels * cnt;                   // models across the whole scan (all jobs)
        double frac = jobmodels > 0 ? pmodels / jobmodels : 1.0;
        double cyc_per = pmodels > 0 ? cycles / pmodels : 0;
        double thread_ns_per = pmodels > 0 ? 1e9 * threads * (t-start) / pmodels : 0;   // wall*threads per model
        fprintf (stderr, "Estimate probe: enumerated %.0f models in %.3fs on %d threads (%.1f%% of this job)\n",
                 pmodels, t-start, threads, 100.0*frac);
        fprintf (stderr, "models=%.0f wall=%.3fs cyc/model=%.1f thread-ns/model=%.2f\n",
                 allmodels, allmodels * thread_ns_per / (1e9 * threads), cyc_per, thread_ns_per);
        if ( have_target ) fprintf (stderr, "%s\n", foundit ? "Found target." : "(probe did not reach the target)");
        return 0;
    }
    fprintf (stderr, "Found %d matches out of %ld curve equations with coefficients bounded by %ld\n", matches, (long)nmodels*cnt, (mtot-1)/2);
    uint64_t jobmodels_u = (uint64_t)nmodels*(job_hi-job_lo);   // models this job actually scanned
    fprintf (stderr, "%.3fs using %d threads (%lu cycles per curve equation)\n", t-start, threads, jobmodels_u ? cycles / jobmodels_u : 0);
    {
        // Sieve survivor breakdown: candidates that passed the 1st / 2nd bitmap test
        // (counters accumulated in simd_sieve_flush + drain_survivors). Denominator is
        // the per-job candidate count, which is what this run actually scanned.
        uint64_t scanned = (uint64_t)nmodels*(job_hi-job_lo);
        if ( scanned ) fprintf (stderr, "Sieve: %lu (%.4f%%) past 1st prime, %lu (%.4f%%) past 2nd prime\n",
                                total_pass1, 100.0*total_pass1/scanned, total_pass2, 100.0*total_pass2/scanned);
    }
    if ( have_target ) {  if ( foundit ) fprintf (stderr, "Found target.\n"); else fprintf (stderr, "Failed to find target!\n"); }
    {   // last stderr line is the parseable models=/wall= summary (rates from THIS job's exact share)
        double allmodels = (double)nmodels * cnt;
        double cyc_per = jobmodels_u > 0 ? (double)cycles / jobmodels_u : 0;
        double thread_ns_per = jobmodels_u > 0 ? 1e9 * threads * (t-start) / jobmodels_u : 0;
        fprintf (stderr, "models=%.0f wall=%.3fs cyc/model=%.1f thread-ns/model=%.2f\n", allmodels, t-start, cyc_per, thread_ns_per);
    }
}
