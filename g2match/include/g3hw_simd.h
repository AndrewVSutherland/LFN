// g3hw_simd.h -- 32-form AVX-512BW batch of the Hasse-Witt mod-p filter of
// g3hw.h (arXiv:1410.5222 single-prime chains), for the streamed dim-6 S_p
// build sweep.  Layout: structure-of-arrays across 32 forms in 16-bit lanes,
// one __m512i per polynomial/vector coefficient.  The sparse M_k step
//   v'[m] = (2k h0) v[m+1]  (m = 0..r-2),   v'[r-1] = sum_i (r-i-2k) h_{r-i} v[i]
// becomes: 7 lane-mults by the incrementally-maintained s = 2k h0 mod p (the
// "shift" is register renaming, zero ops), plus 8 lane-mults against the
// incrementally-maintained w_i = (r-i-2k) h_{r-i} mod p (w_i -= 2 h_{r-i} per
// step, 3 ops each).  Products <= (p-1)^2 <= 3600 and the 8-term accumulator
// <= 8*3721 < 2^16 both fit 16-bit lanes, so each step performs ONE Barrett
// reduction per output register (mulhi/mullo/sub/min, exact for x < 2^16).
// No divisions, no inversions, no branches inside the chains.
//
// Translates are FIXED at a in {0,1,2,3} for lane uniformity: every form runs
// all four chains (deg-8, e = 2: p-1 steps each); per form the reconstruction
// picks the first three translates with h0 = g(a) != 0 (one of 4 precomputed
// Vandermonde inverses).  Forms with fewer than 3 usable translates (two roots
// in {0..3}, probability O(1/p^2)) fall back to the scalar g3hw_filter, as do
// deg-7 forms (g8 == 0, ~1/p of the funnel stream; the slice is always deg 8).
// The whole-matrix reconstruction + charpoly + admissible-(c2,c3) compare are
// scalar per form (~5% of the batch cost; a lane-wise version is a follow-up).
//
// Validated: `g3jac_test hwsimd <p> <n>` checks batch == scalar g3hw_filter
// verdicts (and c123 agreement through the reconstruction) on random forms.

#ifndef G3HW_SIMD_H
#define G3HW_SIMD_H

#include <stdint.h>
#include <string.h>
#include "simd512.h"
#include "g3hw.h"

#define G3HW_B 32   // batch width (16-bit lanes in one zmm)

typedef struct {
    g3jac_fp *F;
    int a1, a2, twist, Bwin;
    int b1fix;                          // --E fixed base: b1 = s*b1fix per family (G3HW_B1FREE = free window)
    uint32_t magic16;                   // floor(2^16/p) for the 16-bit Barrett
    uint32_t vi[4][3][3];               // Vandermonde inverses for the 4 translate triples
    uint8_t  tsel[4][3];                // the a-values of triple t (t = index of the EXCLUDED a)
    int tailmode;                       // 0: sweep (b1 from exact N1); 1: scan tail (b1 from the c1 residue)
    // batch state
    int n;                              // forms buffered (0..32)
    uint16_t g[9][G3HW_B]  __attribute__((aligned(64)));   // form coefficients, SoA
    uint16_t pts[G3HW_B];               // exact N1 per form
    uint32_t extra[G3HW_B];             // caller cookie (e.g. g0 index)
} g3hw_batch;

static inline void g3hw_vinv3 (g3jac_fp *F, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t vi[3][3])
{   // inverse of the 3x3 Vandermonde [[1,a,a^2]] rows for a in {a0,a1,a2} (mod p)
    uint32_t V[3][3], as[3] = { a0, a1, a2 };
    for ( int i = 0 ; i < 3 ; i++ ) { V[i][0] = 1; V[i][1] = g3jac_red (F, as[i]); V[i][2] = g3jac_mul (F, as[i], as[i]); }
    uint32_t d0 = g3jac_sub2 (F, g3jac_mul (F, V[1][1], V[2][2]), g3jac_mul (F, V[1][2], V[2][1]));
    uint32_t d1 = g3jac_sub2 (F, g3jac_mul (F, V[1][0], V[2][2]), g3jac_mul (F, V[1][2], V[2][0]));
    uint32_t d2 = g3jac_sub2 (F, g3jac_mul (F, V[1][0], V[2][1]), g3jac_mul (F, V[1][1], V[2][0]));
    uint32_t det = g3jac_add2 (F, g3jac_sub2 (F, g3jac_mul (F, V[0][0], d0), g3jac_mul (F, V[0][1], d1)), g3jac_mul (F, V[0][2], d2));
    uint32_t di = g3jac_finv (F, det);
    for ( int i = 0 ; i < 3 ; i++ ) for ( int j = 0 ; j < 3 ; j++ ) {
        int i1 = (i+1)%3, i2 = (i+2)%3, j1 = (j+1)%3, j2 = (j+2)%3;
        uint32_t m = g3jac_sub2 (F, g3jac_mul (F, V[j1][i1], V[j2][i2]), g3jac_mul (F, V[j1][i2], V[j2][i1]));
        vi[i][j] = g3jac_mul (F, m, di);
    }
}

static inline void g3hw_batch_init (g3hw_batch *B, g3jac_fp *F, int a1, int a2, int twist, int Bwin, int b1fix)
{
    memset (B, 0, sizeof(*B));
    B->F = F; B->a1 = a1; B->a2 = a2; B->twist = twist; B->Bwin = Bwin; B->b1fix = b1fix;
    B->magic16 = 0x10000u / F->p;
    static uint8_t tris[4][3] = { {1,2,3}, {0,2,3}, {0,1,3}, {0,1,2} };   // triple t excludes a = t... index 3 = the common (0,1,2)
    for ( int t = 0 ; t < 4 ; t++ ) {
        memcpy (B->tsel[t], tris[t], 3);
        g3hw_vinv3 (F, tris[t][0], tris[t][1], tris[t][2], B->vi[t]);
    }
}

// one 16-bit Barrett reduction: x < 2^16 -> x mod p (lanes)
static inline __m512i g3hw_red16 (__m512i x, __m512i mag, __m512i pv)
{
    __m512i q = _mm512_mulhi_epu16 (x, mag);
    __m512i r = _mm512_sub_epi16 (x, _mm512_mullo_epi16 (q, pv));
    return _mm512_min_epu16 (r, _mm512_sub_epi16 (r, pv));   // r in [0,2p): min with r-p (wraps)
}

// scalar reconstruction from the 12 extracted row entries of one form:
// fills c[3] = (c1,c2,c3) mod p.  rows4[a][j] = w_1(j+1) of translate a; tri =
// which precomputed Vandermonde triple to use.
static inline void g3hw_recon_c123 (g3hw_batch *B, uint32_t rows4[4][3], int tri, uint32_t c[3])
{
    g3jac_fp *F = B->F; uint32_t p = F->p;
    uint32_t W[3][3];
    uint8_t *as = B->tsel[tri];
    uint32_t (*Vi)[3] = B->vi[tri];
    for ( int j = 0 ; j < 3 ; j++ ) {
        uint32_t rhs[3];
        for ( int i = 0 ; i < 3 ; i++ ) {
            uint32_t a = as[i], corr = 0;
            static int8_t binm[3][3] = { {1,0,0}, {1,1,0}, {1,2,1} };
            for ( int k = 0 ; k < 3 ; k++ ) for ( int l = 0 ; l < j ; l++ ) {
                uint32_t ap = 1;
                for ( int e = 0 ; e < k + j - l ; e++ ) ap = g3jac_mul (F, ap, a);
                uint32_t term = g3jac_mul (F, g3jac_mul (F, (uint32_t)binm[j][l], ap), W[k][l]);
                if ( (j - l) & 1 ) corr = g3jac_sub2 (F, corr, term); else corr = g3jac_add2 (F, corr, term);
            }
            rhs[i] = g3jac_sub2 (F, rows4[as[i]][j], corr);
        }
        for ( int k = 0 ; k < 3 ; k++ ) {
            uint32_t s = 0;
            for ( int i = 0 ; i < 3 ; i++ ) s = g3jac_add2 (F, s, g3jac_mul (F, Vi[k][i], rhs[i]));
            W[k][j] = s;
        }
    }
    uint32_t tr = g3jac_add2 (F, g3jac_add2 (F, W[0][0], W[1][1]), W[2][2]);
    uint32_t e2 = g3jac_sub2 (F,
        g3jac_add2 (F, g3jac_add2 (F, g3jac_mul (F, W[0][0], W[1][1]), g3jac_mul (F, W[0][0], W[2][2])), g3jac_mul (F, W[1][1], W[2][2])),
        g3jac_add2 (F, g3jac_add2 (F, g3jac_mul (F, W[0][1], W[1][0]), g3jac_mul (F, W[0][2], W[2][0])), g3jac_mul (F, W[1][2], W[2][1])));
    uint32_t m00 = g3jac_sub2 (F, g3jac_mul (F, W[1][1], W[2][2]), g3jac_mul (F, W[1][2], W[2][1]));
    uint32_t m01 = g3jac_sub2 (F, g3jac_mul (F, W[1][0], W[2][2]), g3jac_mul (F, W[1][2], W[2][0]));
    uint32_t m02 = g3jac_sub2 (F, g3jac_mul (F, W[1][0], W[2][1]), g3jac_mul (F, W[1][1], W[2][0]));
    uint32_t dt = g3jac_add2 (F, g3jac_sub2 (F, g3jac_mul (F, W[0][0], m00), g3jac_mul (F, W[0][1], m01)), g3jac_mul (F, W[0][2], m02));
    c[0] = g3jac_neg1 (F, tr); c[1] = e2; c[2] = g3jac_neg1 (F, dt);
}

// the admissible-(c2,c3) test with b1 pinned by EXACT N1 (the sweep filter)
static inline int g3hw_pass_pts (g3hw_batch *B, uint32_t c[3], int pts)
{
    uint32_t p = B->F->p;
    for ( int s = 1 ; s >= (B->twist ? -1 : 1) ; s -= 2 ) {
        int b1 = pts - (int)(p+1) - s*B->a1;
        if ( B->b1fix != G3HW_B1FREE ? b1 != s*B->b1fix : (b1 < -B->Bwin || b1 > B->Bwin) ) continue;
        int64_t w2 = (int64_t)B->a2 + (int64_t)s*B->a1*b1 + p;
        int64_t w3 = 2LL*p*s*B->a1 + (int64_t)B->a2*b1;
        int64_t r2 = w2 % (int64_t)p; if ( r2 < 0 ) r2 += p;
        int64_t r3 = w3 % (int64_t)p; if ( r3 < 0 ) r3 += p;
        if ( c[1] == (uint32_t)r2 && c[2] == (uint32_t)r3 ) return 1;
    }
    return 0;
}

// the admissible-(c1,c2,c3) test with b1 pinned by the C1 RESIDUE (the scan tail:
// no point counts anywhere).  c1 mod p determines b1 mod p per twist family, and the
// residues of c2 and c3 depend only on b1 mod p, so the centered lift of b1 serves for
// the free window (at p = 11, 13, where Bwin >= p/2, the two ends of the window share a
// residue).  A fixed b1 (--E) can lie outside the centered range there, so only its
// residue is compared.
static inline int g3hw_pass_c1 (g3hw_batch *B, uint32_t c[3])
{
    uint32_t p = B->F->p;
    for ( int s = 1 ; s >= (B->twist ? -1 : 1) ; s -= 2 ) {
        int64_t sa1 = (int64_t)s*B->a1;
        int64_t d = ((int64_t)c[0] - sa1) % (int64_t)p; if ( d < 0 ) d += p;
        int b1;
        if ( B->b1fix != G3HW_B1FREE ) {
            b1 = s*B->b1fix;
            int64_t r = b1 % (int64_t)p; if ( r < 0 ) r += p;
            if ( r != d ) continue;
        } else {
            b1 = (int)d <= (int)(p/2) ? (int)d : (int)d - (int)p;   // centered lift
            if ( b1 < -B->Bwin || b1 > B->Bwin ) continue;
        }
        int64_t w2 = (int64_t)B->a2 + sa1*b1 + p;
        int64_t w3 = 2LL*p*sa1 + (int64_t)B->a2*b1;
        int64_t r2 = w2 % (int64_t)p; if ( r2 < 0 ) r2 += p;
        int64_t r3 = w3 % (int64_t)p; if ( r3 < 0 ) r3 += p;
        if ( c[1] == (uint32_t)r2 && c[2] == (uint32_t)r3 ) return 1;
    }
    return 0;
}

// flush the batch: returns a 32-bit PASS mask for the buffered forms (bit i =
// form i passes / needs exact verification).  B->n is reset to 0.
static inline uint32_t g3hw_batch_flush (g3hw_batch *B)
{
    g3jac_fp *F = B->F; uint32_t p = F->p;
    int n = B->n; B->n = 0;
    if ( !n ) return 0;
    __m512i pv  = _mm512_set1_epi16 ((short)p);
    __m512i mag = _mm512_set1_epi16 ((short)B->magic16);
    uint32_t pass = 0, scalar_mask = 0;
    // per-form h0 usability at the four translates + deg-8 check
    uint16_t h0a[4][G3HW_B] __attribute__((aligned(64)));
    uint16_t rows[4][3][G3HW_B] __attribute__((aligned(64)));
    for ( int t = 0 ; t < 4 ; t++ ) {
        // h = g(x + t) coefficient SoA (lane-wise Taylor shift by the constant t)
        __m512i h[9];
        for ( int i = 0 ; i < 9 ; i++ ) h[i] = _mm512_load_si512 ((const void*)B->g[i]);
        if ( t ) {
            __m512i tv = _mm512_set1_epi16 ((short)t);
            for ( int i = 0 ; i < 8 ; i++ )
                for ( int j = 7 ; j >= i ; j-- )
                    h[j] = g3hw_red16 (_mm512_add_epi16 (h[j], _mm512_mullo_epi16 (tv, h[j+1])), mag, pv);
        }
        _mm512_store_si512 ((void*)h0a[t], h[0]);
        // chain state: v = e_r (r = 8); incremental s = 2k h0, w_i = (r-i-2k) h_{r-i}
        __m512i v[8];
        for ( int m = 0 ; m < 7 ; m++ ) v[m] = _mm512_setzero_si512 ();
        v[7] = _mm512_set1_epi16 (1);
        __m512i two_h0 = g3hw_red16 (_mm512_add_epi16 (h[0], h[0]), mag, pv);
        __m512i s = two_h0;                                   // k = 1: 2 h0
        __m512i w[8], two_h[8];
        for ( int i = 0 ; i < 8 ; i++ ) {
            // w_i(k=1) = (8-i-2) h_{8-i} = (6-i) h_{8-i} mod p  (6-i in [-1..6])
            uint32_t c = (uint32_t)((6 - i) % (int)p + (int)p) % p;
            w[i] = g3hw_red16 (_mm512_mullo_epi16 (_mm512_set1_epi16 ((short)c), h[8-i]), mag, pv);
            two_h[i] = g3hw_red16 (_mm512_add_epi16 (h[8-i], h[8-i]), mag, pv);
        }
        for ( uint32_t k = 1 ; ; k++ ) {
            // v'[7] (the dense row) FIRST, from the current v
            __m512i acc = _mm512_mullo_epi16 (v[0], w[0]);
            for ( int i = 1 ; i < 8 ; i++ ) acc = _mm512_add_epi16 (acc, _mm512_mullo_epi16 (v[i], w[i]));
            acc = g3hw_red16 (acc, mag, pv);
            // v'[m] = s * v[m+1]
            __m512i nv[8];
            for ( int m = 0 ; m < 7 ; m++ ) nv[m] = g3hw_red16 (_mm512_mullo_epi16 (s, v[m+1]), mag, pv);
            nv[7] = acc;
            for ( int m = 0 ; m < 8 ; m++ ) v[m] = nv[m];
            if ( k == p-1 ) break;
            // increments: s += 2 h0; w_i -= 2 h_{8-i}  (mod p)
            __m512i s2 = _mm512_add_epi16 (s, two_h0);
            s = _mm512_min_epu16 (s2, _mm512_sub_epi16 (s2, pv));
            for ( int i = 0 ; i < 8 ; i++ ) {
                __m512i d = _mm512_sub_epi16 (w[i], two_h[i]);
                w[i] = _mm512_min_epu16 (d, _mm512_add_epi16 (d, pv));
            }
        }
        // W^1(a=t) = -(h0|p) * [v[7], v[6], v[5]]  (w_11, w_12, w_13); apply the
        // Legendre sign scalar-side during extraction (needs the qr table anyway)
        _mm512_store_si512 ((void*)rows[t][0], v[7]);
        _mm512_store_si512 ((void*)rows[t][1], v[6]);
        _mm512_store_si512 ((void*)rows[t][2], v[5]);
    }
    for ( int f = 0 ; f < n ; f++ ) {
        if ( ! B->g[8][f] ) { scalar_mask |= 1u << f; continue; }   // deg < 8: scalar path
        uint32_t rows4[4][3]; int good[4], ng = 0;
        for ( int t = 0 ; t < 4 ; t++ ) {
            uint32_t h0 = h0a[t][f];
            if ( ! h0 ) { good[t] = 0; continue; }
            good[t] = 1; ng++;
            int neg = F->qr[h0];                        // sign = -legendre(h0,p)
            for ( int j = 0 ; j < 3 ; j++ ) {
                uint32_t x = rows[t][j][f];
                rows4[t][j] = neg ? g3jac_neg1 (F, x) : x;
            }
        }
        if ( ng < 3 ) { scalar_mask |= 1u << f; continue; }
        int tri;                                        // excluded translate index
        if ( !good[0] ) tri = 0; else if ( !good[1] ) tri = 1; else if ( !good[2] ) tri = 2; else tri = 3;
        uint32_t c[3]; g3hw_recon_c123 (B, rows4, tri, c);
#ifdef G3HW_DEBUG
        fprintf (stderr, "g3hwdbg f=%d tri=%d ng=%d c=%u,%u,%u tail=%d c1res=%d ptsres=%d\n",
                 f, tri, ng, c[0], c[1], c[2], B->tailmode, g3hw_pass_c1 (B, c), g3hw_pass_pts (B, c, B->pts[f]));
#endif
        if ( B->tailmode ? g3hw_pass_c1 (B, c) : g3hw_pass_pts (B, c, B->pts[f]) ) pass |= 1u << f;
    }
    // scalar fallback (rare): lanes the 4-translate batch could not handle (deg-7
    // mod p, or fewer than 3 usable translates in {0..3} -- e.g. integer octics
    // with rational roots at 0 and 1, which occur at EVERY prime and previously
    // sailed through as unconditional tailmode passes, defeating the filter for
    // exactly the degenerate stratum the norm-sieve g8=0 hole leaks; found via
    // G3_TAILPROF on the norm-first configs).  The scalar g3hw_c123 chooses its
    // three translates among ALL of F_p and handles deg 7, so it decides these
    // exactly; only deg <= 6 reductions (HW-undefined) pass through, and only at
    // the O(1) primes dividing the leading coefficients.
    while ( scalar_mask ) {
        int f = __builtin_ctz (scalar_mask); scalar_mask &= scalar_mask - 1;
        uint32_t g32[9]; for ( int i = 0 ; i < 9 ; i++ ) g32[i] = B->g[i][f];
        int dg = g32[8] ? 8 : ( g32[7] ? 7 : 0 );
        if ( ! dg ) { pass |= 1u << f; continue; }         // deg <= 6 mod p: HW-undefined
        uint32_t c[3];
        if ( g3hw_c123 (F, g32, dg, c) ) { pass |= 1u << f; continue; }
        if ( B->tailmode ? g3hw_pass_c1 (B, c) : g3hw_pass_pts (B, c, B->pts[f]) ) pass |= 1u << f;
    }
    return pass;
}

// buffer one form; returns -1 if buffered, else the flush PASS mask (and the
// caller must note the batch was flushed WITH this form included last)
static inline void g3hw_batch_add (g3hw_batch *B, uint32_t gv[9], int pts, uint32_t extra)
{
    int f = B->n++;
    for ( int i = 0 ; i < 9 ; i++ ) B->g[i][f] = (uint16_t)gv[i];
    B->pts[f] = (uint16_t)pts;
    B->extra[f] = extra;
}
static inline int g3hw_batch_full (g3hw_batch *B) { return B->n == G3HW_B; }

#endif // G3HW_SIMD_H
