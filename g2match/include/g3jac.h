// g3jac.h -- balanced-divisor Jacobian arithmetic for genus-3 hyperelliptic curves
// y^2 = f(x) (f monic, deg 8, f7 = 0) over F_p for small odd p (p <= 61), and the
// Jacobian-order orbit-rep FILTER built on it (the replacement for the ~p^8.5 N2/N3
// point-count stages of the streamed dim-6 S_p build in g3eulermatch.c).
//
// The arithmetic is a faithful port of Sutherland, "Fast Jacobian arithmetic for
// hyperelliptic curves of genus 3" (arXiv:1607.08602): the explicit straight-line
// formulas TypicalAddition (I+79M), TypicalDoubling (I+82M), TypicalNegation (I+14M)
// are the hot path, transcribed from the paper's VERIFIED Magma source
// (math.mit.edu/~drew/BalancedDivisor.m); every formula abort falls back to the
// paper's general Compose/Reduce/Adjust path (also ported below).  At cryptographic
// p the general path is negligible; at our p <= 61 an atypical event has probability
// ~3/p PER GROUP OP, so a ~50-100-op filter chain hits several -- the general
// fallback is mandatory, not optional (bailing whole forms to point counts would
// send nearly every form there).
//
// Divisor classes are represented uniquely as div[u,v,n]: u monic of degree du <= 3
// dividing f - v^2, deg v < du, 0 <= n <= 3 - du; the identity is div[1,0,2].
// (Representation and algorithms: paper section 3; g = 3, ceil(g/2) = 2.)
//
// FILTER (per octic form g, target (a1,a2) at p, W = p+1+floor(2 sqrt p)):
//   normalize g to (monic deg-8, f7=0) -- x -> x0+1/x if lc is a non-square (moving a
//   rational non-Weierstrass point to infinity), scale by 1/lc (a square), depress f7;
//   D := deterministic pseudo-random degree-3 divisor; E := [m] D for the target
//   scalar m = L_A(1) = p^2 + a1 (p+1) + a2 + 1 (and the -a1 scalar under twist);
//   PASS iff [k] E = 0 for some 1 <= k <= W.  If L_A | L_X with quadratic cofactor
//   in the Weil window then #J = L_A(1) N_E with N_E <= W, and d | m N_E implies
//   d/gcd(d,m) | N_E valuation-wise, so ord([m]D) | N_E <= W for EVERY D: the filter
//   has ZERO false negatives.  Anything unusable (deg < 8, not squarefree, no split
//   model, divisor generation failure) returns PASS so the caller's exact (N1,N2,N3)
//   verification -- which still gates S_p membership -- keeps the build sound.
//   Measured false-positive rate ~4.5/p^1.5 (against a Magma reference implementation).
//
// STATUS: this scalar v1 is the validated correctness foundation (byte-identical
// S_23 A/B in brute_build_sp; 450/450 Magma-oracle vectors; anchors 60/60) and is
// OPT-IN in the build (G3_JACFILTER=1): per-form cost is dominated by the O(p)-op
// linear window sweep and the general-path fallback rate ~3/p per op, so it does
// not yet beat the dense-table N2 machinery on wall clock.  The planned follow-up
// -- 16-lane AVX-512 batching across forms (the NAF chains are form-independent,
// so control flow is uniform; lanes hitting an atypical op bail to the scalar
// path) and a BSGS window (~2 sqrt(W) ops vs W) -- is what flips the default.

#ifndef G3JAC_H
#define G3JAC_H

#include <stdint.h>
#include <string.h>

#define G3JAC_MAXP 89   // 8*(p-1)^2 < 2^16 caps the 16-bit batch at p <= 89 (the scan tail batches full-triple primes up to here; the sweep stays <= MAXBRUTEP)

// ---------------------------------------------------------------- field F_p ----
// values in [0,p); p odd, 3 <= p <= 61.  mul via 2^32 Barrett (exact for x < 2^16).

typedef struct {
    uint32_t p;
    uint64_t magic;                    // floor(2^32/p)+1
    uint8_t inv[G3JAC_MAXP+3];         // inverse table, inv[0] unused
    uint8_t half[2*G3JAC_MAXP+3];      // half[x] = x/2 mod p for x in [0,2p)
    uint8_t qr[G3JAC_MAXP+3];          // 1 if nonzero square
    uint8_t sqt[G3JAC_MAXP+3];         // a square root when qr, else 0
} g3jac_fp;

static inline uint32_t g3jac_red (g3jac_fp *F, uint32_t x)   // x < 2^16 -> x mod p
    { uint32_t q = (uint32_t)((x * F->magic) >> 32); uint32_t r = x - q*F->p; return r >= F->p ? r - F->p : r; }
static inline uint32_t g3jac_mul (g3jac_fp *F, uint32_t a, uint32_t b) { return g3jac_red (F, a*b); }
static inline uint32_t g3jac_add2 (g3jac_fp *F, uint32_t a, uint32_t b) { uint32_t s = a+b; return s >= F->p ? s - F->p : s; }
static inline uint32_t g3jac_sub2 (g3jac_fp *F, uint32_t a, uint32_t b) { return a >= b ? a-b : a + F->p - b; }
static inline uint32_t g3jac_neg1 (g3jac_fp *F, uint32_t a) { return a ? F->p - a : 0; }
static inline uint32_t g3jac_hlf (g3jac_fp *F, uint32_t a) { return F->half[a]; }
static inline uint32_t g3jac_finv (g3jac_fp *F, uint32_t a) { return F->inv[a]; }

static inline void g3jac_fp_init (g3jac_fp *F, uint32_t p)
{
    memset (F, 0, sizeof(*F));
    F->p = p;
    F->magic = (uint64_t)(0x100000000ULL / p) + 1;
    for ( uint32_t a = 1 ; a < p ; a++ ) for ( uint32_t b = 1 ; b < p ; b++ ) if ( (a*b) % p == 1 ) { F->inv[a] = (uint8_t)b; break; }
    for ( uint32_t x = 0 ; x < 2*p ; x++ ) { uint32_t y = (x&1) ? (x+p) : x; F->half[x] = (uint8_t)((y>>1) % p); }
    for ( uint32_t a = 1 ; a < p ; a++ ) { uint32_t s = (a*a) % p; F->qr[s] = 1; F->sqt[s] = (uint8_t)a; }
}

// ------------------------------------------------------------- polynomials ----
// small fixed-size polys over F_p for the general (atypical) path; d = -1 is zero.

#define G3JAC_PD 18
typedef struct { int d; uint32_t c[G3JAC_PD]; } g3jac_poly;

static inline void g3p_zero (g3jac_poly *a) { a->d = -1; memset (a->c, 0, sizeof(a->c)); }
static inline void g3p_norm (g3jac_poly *a) { while ( a->d >= 0 && !a->c[a->d] ) a->d--; }
static inline void g3p_copy (g3jac_poly *r, g3jac_poly *a) { *r = *a; }
static inline int  g3p_isz (g3jac_poly *a) { return a->d < 0; }

static inline void g3p_add (g3jac_fp *F, g3jac_poly *r, g3jac_poly *a, g3jac_poly *b)
{
    int d = a->d > b->d ? a->d : b->d;
    for ( int i = 0 ; i <= d ; i++ ) r->c[i] = g3jac_add2 (F, i <= a->d ? a->c[i] : 0, i <= b->d ? b->c[i] : 0);
    for ( int i = d+1 ; i < G3JAC_PD ; i++ ) r->c[i] = 0;
    r->d = d; g3p_norm (r);
}
static inline void g3p_sub (g3jac_fp *F, g3jac_poly *r, g3jac_poly *a, g3jac_poly *b)
{
    int d = a->d > b->d ? a->d : b->d;
    for ( int i = 0 ; i <= d ; i++ ) r->c[i] = g3jac_sub2 (F, i <= a->d ? a->c[i] : 0, i <= b->d ? b->c[i] : 0);
    for ( int i = d+1 ; i < G3JAC_PD ; i++ ) r->c[i] = 0;
    r->d = d; g3p_norm (r);
}
static inline void g3p_mul (g3jac_fp *F, g3jac_poly *r, g3jac_poly *a, g3jac_poly *b)
{
    g3jac_poly t; g3p_zero (&t);
    if ( a->d < 0 || b->d < 0 ) { *r = t; return; }
    t.d = a->d + b->d;
    for ( int i = 0 ; i <= a->d ; i++ ) if ( a->c[i] )
        for ( int j = 0 ; j <= b->d ; j++ ) t.c[i+j] = g3jac_red (F, t.c[i+j] + a->c[i]*b->c[j]);
    g3p_norm (&t); *r = t;
}
static inline void g3p_scale (g3jac_fp *F, g3jac_poly *r, g3jac_poly *a, uint32_t s)
{   // alias-safe (r may equal a)
    if ( !s || a->d < 0 ) { g3p_zero (r); return; }
    int d = a->d;
    for ( int i = 0 ; i <= d ; i++ ) r->c[i] = g3jac_mul (F, a->c[i], s);
    for ( int i = d+1 ; i < G3JAC_PD ; i++ ) r->c[i] = 0;
    r->d = d;
}
// r = a mod b, q = a div b (either output may be NULL); b != 0
static inline void g3p_divrem (g3jac_fp *F, g3jac_poly *q, g3jac_poly *r, g3jac_poly *a, g3jac_poly *b)
{
    g3jac_poly rr = *a, qq; g3p_zero (&qq);
    uint32_t li = g3jac_finv (F, b->c[b->d]);
    while ( rr.d >= b->d && rr.d >= 0 ) {
        uint32_t cq = g3jac_mul (F, rr.c[rr.d], li);
        int k = rr.d - b->d;
        qq.c[k] = cq; if ( k > qq.d ) qq.d = k;
        for ( int i = 0 ; i <= b->d ; i++ ) rr.c[k+i] = g3jac_sub2 (F, rr.c[k+i], g3jac_mul (F, cq, b->c[i]));
        g3p_norm (&rr);
    }
    g3p_norm (&qq);
    if ( q ) *q = qq;
    if ( r ) *r = rr;
}
static inline void g3p_monic (g3jac_fp *F, g3jac_poly *a)
    { if ( a->d >= 0 && a->c[a->d] != 1 ) { uint32_t li = g3jac_finv (F, a->c[a->d]); for ( int i = 0 ; i <= a->d ; i++ ) a->c[i] = g3jac_mul (F, a->c[i], li); } }
// monic g = gcd(a,b) with g = s*a + t*b
static inline void g3p_xgcd (g3jac_fp *F, g3jac_poly *g, g3jac_poly *s, g3jac_poly *t, g3jac_poly *a, g3jac_poly *b)
{
    g3jac_poly r0 = *a, r1 = *b, s0, s1, t0, t1, q, tmp, tmp2;
    g3p_zero (&s0); s0.d = 0; s0.c[0] = 1;
    g3p_zero (&s1);
    g3p_zero (&t0);
    g3p_zero (&t1); t1.d = 0; t1.c[0] = 1;
    while ( !g3p_isz (&r1) ) {
        g3p_divrem (F, &q, &tmp, &r0, &r1);
        r0 = r1; r1 = tmp;
        g3p_mul (F, &tmp2, &q, &s1); g3p_sub (F, &tmp, &s0, &tmp2); s0 = s1; s1 = tmp;
        g3p_mul (F, &tmp2, &q, &t1); g3p_sub (F, &tmp, &t0, &tmp2); t0 = t1; t1 = tmp;
    }
    if ( r0.d >= 0 && r0.c[r0.d] != 1 ) {
        uint32_t li = g3jac_finv (F, r0.c[r0.d]);
        g3p_scale (F, &r0, &r0, li); g3p_scale (F, &s0, &s0, li); g3p_scale (F, &t0, &t0, li);
    }
    *g = r0; if ( s ) *s = s0; if ( t ) *t = t0;
}

// ------------------------------------------------------------------ curve ----

typedef struct {
    g3jac_fp *F;
    uint32_t f[9];      // monic deg 8, f[7] = 0
    uint32_t V[5];      // Precompute: monic deg 4 with deg(f - V^2) <= 3; V[3] = 0
    g3jac_poly fp;      // f as a poly (general path)
    g3jac_poly Vp;      // V as a poly
} g3jac_curve;

// ---------------------------------------------------------------- divisors ----

typedef struct { int du; uint32_t u[4], v[3]; int n; } g3jac_div;   // u[du]=1 monic; v deg < du

static inline void g3jac_set_id (g3jac_div *D) { memset (D, 0, sizeof(*D)); D->du = 0; D->u[0] = 1; D->n = 2; }
static inline int g3jac_is_id (g3jac_div *D) { return D->du == 0 && D->n == 2; }
static inline int g3jac_eq (g3jac_div *A, g3jac_div *B)
{
    if ( A->du != B->du || A->n != B->n ) return 0;
    for ( int i = 0 ; i <= A->du ; i++ ) if ( A->u[i] != B->u[i] ) return 0;
    for ( int i = 0 ; i < A->du ; i++ ) if ( A->v[i] != B->v[i] ) return 0;
    return 1;
}
// A == -B iff same u,n' and v negated; valid comparison only for reduced reps with the
// SAME (du,n) (negation preserves (du,n) when g odd and n=0 only after Adjust -- so we
// simply compare against an explicitly computed negation in the filter loop).

static inline void g3jac_div_to_polys (g3jac_div *D, g3jac_poly *u, g3jac_poly *v)
{
    g3p_zero (u); u->d = D->du; for ( int i = 0 ; i <= D->du ; i++ ) u->c[i] = D->u[i];
    g3p_zero (v); v->d = D->du - 1; for ( int i = 0 ; i < D->du ; i++ ) v->c[i] = D->v[i];
    g3p_norm (u); g3p_norm (v);
}
static inline void g3jac_polys_to_div (g3jac_div *D, g3jac_poly *u, g3jac_poly *v, int n)
{
    memset (D, 0, sizeof(*D));
    D->du = u->d < 0 ? 0 : u->d;
    for ( int i = 0 ; i <= D->du ; i++ ) D->u[i] = u->c[i];
    for ( int i = 0 ; i < D->du && i < 3 ; i++ ) D->v[i] = i <= v->d ? v->c[i] : 0;
    D->n = n;
}

// --------------------------------------------------- general balanced path ----
// ports of Compose / Reduce / Adjust / Addition / Negation from BalancedDivisor.m
// (g = 3 fixed: ceil(g/2) = 2, ceil(3g/2) = 5, g+1 = 4, 2g = 6).

// Compose: (u3,v3,n3)* ~ D1 + D2, deg u3 <= 6
static inline void g3jac_compose (g3jac_curve *C, g3jac_poly *u3, g3jac_poly *v3, int *n3, g3jac_div *D1, g3jac_div *D2)
{
    g3jac_fp *F = C->F;
    g3jac_poly u1, v1, u2, v2, vs, w1p, a1, b1, w, s2, c3, c1, c2, t, t2, num;
    g3jac_div_to_polys (D1, &u1, &v1);
    g3jac_div_to_polys (D2, &u2, &v2);
    g3p_add (F, &vs, &v1, &v2);
    // w = gcd(u1,u2,v1+v2) = gcd(gcd(u1,u2), v1+v2) with Bezout coefficients
    g3p_xgcd (F, &w1p, &a1, &b1, &u1, &u2);            // w1p = a1 u1 + b1 u2
    g3p_xgcd (F, &w, &s2, &c3, &w1p, &vs);             // w = s2 w1p + c3 vs
    g3p_mul (F, &c1, &s2, &a1); g3p_mul (F, &c2, &s2, &b1);
    // u3 = u1 u2 / w^2
    g3p_mul (F, u3, &u1, &u2);
    if ( w.d > 0 ) { g3p_mul (F, &t, &w, &w); g3p_divrem (F, u3, &t2, u3, &t); }
    // v3 = (c1 u1 v2 + c2 u2 v1 + c3 (v1 v2 + f)) / w mod u3
    g3p_mul (F, &t, &c1, &u1); g3p_mul (F, &num, &t, &v2);
    g3p_mul (F, &t, &c2, &u2); g3p_mul (F, &t2, &t, &v1); g3p_add (F, &num, &num, &t2);
    g3p_mul (F, &t, &v1, &v2); g3p_add (F, &t, &t, &C->fp); g3p_mul (F, &t2, &c3, &t); g3p_add (F, &num, &num, &t2);
    if ( w.d > 0 ) g3p_divrem (F, &num, &t2, &num, &w);
    g3p_divrem (F, 0, v3, &num, u3);
    *n3 = D1->n + D2->n + (w.d < 0 ? 0 : w.d);
}

// Reduce: deg u1 > 4 -> deg u2 <= deg u1 - 2
static inline void g3jac_reduce (g3jac_curve *C, g3jac_poly *u, g3jac_poly *v, int *n)
{
    g3jac_fp *F = C->F;
    g3jac_poly u2, v2, t, t2;
    g3p_mul (F, &t, v, v); g3p_sub (F, &t, &C->fp, &t);
    g3p_divrem (F, &u2, &t2, &t, u);
    int du1 = u->d, dv1 = v->d; uint32_t lcv = dv1 >= 0 ? v->c[dv1] : 0;
    g3p_monic (F, &u2);
    g3p_zero (&t); g3p_sub (F, &t, &t, v);             // -v1
    g3p_divrem (F, 0, &v2, &t, &u2);
    int delta;
    if ( dv1 == 4 && lcv == 1 ) delta = du1 - 4;
    else if ( dv1 == 4 && lcv == F->p - 1 ) delta = 4 - u2.d;
    else delta = (du1 - u2.d) / 2;
    *u = u2; *v = v2; *n += delta;
}

// Adjust: deg u1 <= 4, iterate until 2 <= n <= 5 - deg u, then n -= 2
static inline void g3jac_adjust (g3jac_curve *C, g3jac_div *out, g3jac_poly *u, g3jac_poly *v, int n)
{
    g3jac_fp *F = C->F;
    g3jac_poly vh, u2, v2, t, t2;
    while ( 1 ) {
        int du = u->d < 0 ? 0 : u->d;
        if ( n >= 2 && n <= 5 - du ) { g3jac_polys_to_div (out, u, v, n - 2); return; }
        if ( n < 2 ) {  // vh = v - V + (V mod u)
            g3p_divrem (F, 0, &t, &C->Vp, u);
            g3p_sub (F, &vh, v, &C->Vp); g3p_add (F, &vh, &vh, &t);
            g3p_mul (F, &t, &vh, &vh); g3p_sub (F, &t, &C->fp, &t);
            g3p_divrem (F, &u2, &t2, &t, u);
            g3p_monic (F, &u2);
            g3p_zero (&t); g3p_sub (F, &t, &t, &vh);
            g3p_divrem (F, 0, &v2, &t, &u2);
            n = n + 4 - u2.d;
        } else {        // vh = v + V - (V mod u)
            g3p_divrem (F, 0, &t, &C->Vp, u);
            g3p_add (F, &vh, v, &C->Vp); g3p_sub (F, &vh, &vh, &t);
            g3p_mul (F, &t, &vh, &vh); g3p_sub (F, &t, &C->fp, &t);
            g3p_divrem (F, &u2, &t2, &t, u);
            g3p_monic (F, &u2);
            g3p_zero (&t); g3p_sub (F, &t, &t, &vh);
            g3p_divrem (F, 0, &v2, &t, &u2);
            n = n + du - 4;
        }
        *u = u2; *v = v2;
    }
}

// general Addition (any inputs)
static inline void g3jac_addition_general (g3jac_curve *C, g3jac_div *out, g3jac_div *A, g3jac_div *B)
{
    g3jac_poly u, v; int n;
    g3jac_compose (C, &u, &v, &n, A, B);
    while ( u.d > 4 ) g3jac_reduce (C, &u, &v, &n);
    g3jac_adjust (C, out, &u, &v, n);
}

// general Negation (g = 3 odd)
static inline void g3jac_negation_general (g3jac_curve *C, g3jac_div *out, g3jac_div *A)
{
    g3jac_fp *F = C->F;
    if ( A->n > 0 ) {
        *out = *A;
        for ( int i = 0 ; i < A->du ; i++ ) out->v[i] = g3jac_neg1 (F, A->v[i]);
        out->n = 3 - A->du - A->n + 1;
        return;
    }
    g3jac_poly u, v;
    g3jac_div_to_polys (A, &u, &v);
    for ( int i = 0 ; i <= v.d ; i++ ) v.c[i] = g3jac_neg1 (F, v.c[i]);
    g3jac_adjust (C, out, &u, &v, 5 - A->du + 1);   // div[u,-v, ceil(3g/2)-deg u+1]*
}

// ------------------------------------------------- typical-case fast paths ----
// straight-line ports of TypicalAdditionFormula / TypicalDoublingFormula /
// TypicalNegationFormula from BalancedDivisor.m; return 0 on success, 1 = atypical
// (caller must use the general path).  Inputs must be deg-3, n=0 divisors.

static inline int g3jac_add_typical (g3jac_curve *C, g3jac_div *out, g3jac_div *D1, g3jac_div *D2)
{
    g3jac_fp *F = C->F;
    uint32_t u10=D1->u[0], u11=D1->u[1], u12=D1->u[2], u20=D2->u[0], u21=D2->u[1], u22=D2->u[2];
    uint32_t v10=D1->v[0], v11=D1->v[1], v12=D1->v[2], v20=D2->v[0], v21=D2->v[1], v22=D2->v[2];
    uint32_t f4=C->f[4], f5=C->f[5], f6=C->f[6];
    uint32_t t1,t2,t3,t4,t5,t6,t7,t8,t9,t10,t11,w0,w1,w2,w3,w4;
    uint32_t i0,i1,i2,r,q0,q1,q2,s0,s1,vt43,vt40,vt41,vt42;
    uint32_t z0,z1,z2,z3,z4,u43,u42,u41,u40,u52,u51,u50,v50,v51,v52,t0;
#define M(a,b)  g3jac_mul(F,(a),(b))
#define A2_(a,b) g3jac_add2(F,(a),(b))
#define S_(a,b) g3jac_sub2(F,(a),(b))
#define H_(a)   g3jac_hlf(F,(a))
    // 1. r := Res(u1,u2), i := r u1^{-1} mod u2
    t1=S_(u10,u20); t2=S_(u11,u21); w0=S_(u12,u22); t3=S_(t2,M(u22,w0));
    t4=S_(t1,M(u21,w0)); t5=S_(M(u22,t3),t4); t6=A2_(M(u20,w0),M(u21,t3));
    i0=S_(M(t4,t5),M(t3,t6)); i1=S_(M(w0,t6),M(t2,t5)); i2=S_(M(w0,t4),M(t2,t3));
    r=S_(M(t1,i0),M(u20,A2_(M(t3,i2),M(w0,i1))));
    // 2. q := r (v2-v1) u1^{-1} mod u2
    t1=S_(v20,v10); t2=S_(v11,v21); t3=S_(v12,v22); t4=M(t2,i1); t5=M(t1,i0); t6=M(t3,i2); t7=M(u22,t6);
    t8=S_(A2_(A2_(t4,t6),t7),M(A2_(t2,t3),A2_(i1,i2))); t9=A2_(u20,u22);
    t10=M(A2_(t9,u21),S_(t8,t6)); t11=M(S_(t9,u21),A2_(t8,t6));
    q0=S_(t5,M(u20,t8));
    q1=A2_(S_(S_(A2_(S_(t4,t5),H_(S_(t11,t10))),t7),0),M(S_(t1,t2),A2_(i0,i1)));
    q2=S_(A2_(S_(S_(t6,q0),t4),M(S_(t1,t3),A2_(i0,i2))),H_(A2_(t10,t11)));
    // 3. invert 2 r^2 q2^2 vt43 via one table inversion chain
    t1=A2_(M(A2_(r,q1),A2_(r,q1)),M(q2,S_(A2_(M(r,w0),M(q2,u21)),A2_(M(q1,u22),q0))));
    t2=A2_(t1,t1); t3=M(r,q2);
    if ( !t2 || !t3 ) return 1;                        // abort -> general Addition
    t4=g3jac_finv (F, M(t2,t3)); t5=M(t2,t4); t6=M(r,t5);
    w1=M(t5,M(q2,q2)); w2=M(r,t6); w3=M(w2,w2); w4=M(M(t3,t3),t4);
    s0=M(t6,q0); s1=M(t6,q1);
    vt43=M(t1,t5);
    // 4. z := s u1
    t6=A2_(s0,s1); t1=A2_(u10,u12); t2=M(t6,A2_(t1,u11)); t3=M(S_(t1,u11),S_(s0,s1)); t4=M(u12,s1);
    z0=M(u10,s0); z1=S_(H_(S_(t2,t3)),t4); z2=A2_(S_(H_(A2_(t2,t3)),z0),u10); z3=A2_(A2_(u11,s0),t4); z4=A2_(u12,s1);
    // 5. u4 := (s(z+2cv1) - c^2 (f-v1^2)/u1)/u2
    u43=S_(A2_(z4,s1),u22);
    t0=M(s1,z4); t1=M(u22,u43);
    u42=S_(S_(S_(A2_(A2_(z3,t0),s0),w3),u21),t1);
    t2=M(u21,u42); t3=S_(S_(M(A2_(u21,u22),A2_(u42,u43)),t1),t2); t4=A2_(w2,w2);
    t5=M(t4,v12); t6=M(s0,z3); t7=S_(S_(M(A2_(s0,s1),A2_(z3,z4)),t0),t6);
    u41=S_(S_(A2_(A2_(A2_(z2,t7),t5),M(w3,u12)),u20),t3);
    u40=S_(S_(S_(S_(A2_(A2_(A2_(z1,M(s1,A2_(t5,z2))),t6),M(t4,v11)),M(w3,S_(A2_(f6,M(u12,u12)),u11))),M(u20,u43)),t2),M(u22,u41));
    // 6. vt4 := v1 + u4 + c^{-1} (z mod u4)
    t1=A2_(S_(u43,z4),w2);
    vt40=A2_(v10,M(w1,A2_(z0,M(u40,t1))));
    vt41=A2_(v11,M(w1,A2_(S_(z1,u40),M(u41,t1))));
    vt42=A2_(v12,M(w1,A2_(S_(z2,u41),M(u42,t1))));
    // 7. u5 := (2 vt43)^{-1} (vt4^2 - f)/u4
    u52=S_(A2_(H_(vt43),M(w4,S_(A2_(vt42,vt42),f6))),u43);
    u51=S_(S_(M(w4,S_(A2_(A2_(vt41,M(vt43,vt42)),A2_(vt41,M(vt43,vt42))),f5)),M(u52,u43)),u42);
    u50=S_(S_(S_(M(w4,S_(A2_(M(vt42,vt42),A2_(A2_(vt40,M(vt43,vt41)),A2_(vt40,M(vt43,vt41)))),f4)),M(u51,u43)),M(u52,u42)),u41);
    // 8. v5 := vt4 mod u5
    t1=S_(u52,vt43);
    v50=A2_(vt40,M(t1,u50));
    v51=A2_(S_(vt41,u50),M(t1,u51));
    v52=A2_(S_(vt42,u51),M(t1,u52));
    out->du=3; out->u[0]=u50; out->u[1]=u51; out->u[2]=u52; out->u[3]=1;
    out->v[0]=v50; out->v[1]=v51; out->v[2]=v52; out->n=0;
    return 0;
}

static inline int g3jac_dbl_typical (g3jac_curve *C, g3jac_div *out, g3jac_div *D1)
{
    g3jac_fp *F = C->F;
    uint32_t u10=D1->u[0], u11=D1->u[1], u12=D1->u[2];
    uint32_t v10=D1->v[0], v11=D1->v[1], v12=D1->v[2];
    uint32_t f3=C->f[3], f4=C->f[4], f5=C->f[5], f6=C->f[6];
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,t9,t10,t11,w0,w1,w2,w3,w4,w5,w6,w7;
    uint32_t i0,i1,i2,r,p0,p1,p2,q0,q1,q2,s0,s1,vt43,vt40,vt41,vt42;
    uint32_t z0,z1,z2,z3,z4,u43,u42,u41,u40,u52,u51,u50,v50,v51,v52;
    // 1. r := Res(u1,v1), i := r v1^{-1} mod u1
    w0=S_(v11,M(u12,v12)); t2=S_(v10,M(u11,v12)); t3=S_(t2,M(u12,w0)); t4=A2_(M(u10,v12),M(u11,w0));
    i0=A2_(M(t2,t3),M(w0,t4)); i1=g3jac_neg1 (F, A2_(M(v11,t3),M(v12,t4))); i2=S_(M(v11,w0),M(v12,t2));
    r=S_(M(v10,i0),M(u10,A2_(M(w0,i2),M(v12,i1))));
    // 2. p := (f - v1^2)/u1 mod u1
    w1=M(u12,u12); t2=A2_(u10,u10); t3=A2_(A2_(u11,u11),u11); w2=A2_(w1,f6); t5=S_(A2_(t2,t2),f5);
    t6=A2_(u12,u12); t7=S_(t3,w2);
    p2=S_(A2_(f5,M(t6,S_(t7,w1))),t2);
    p1=S_(S_(S_(A2_(M(u12,t5),f4),M(v12,v12)),M(u11,S_(A2_(f6,f6),t3))),M(w1,A2_(t7,t3)));
    p0=S_(S_(S_(S_(f3,M(u11,S_(M(w1,t6),t5))),M(t2,w2)),M(u12,p1)),A2_(M(v11,v12),M(v11,v12)));
    // 3. q := r ((f-v1^2)/u1) v1^{-1} mod u1
    t1=M(i1,p1); t2=M(i0,p0); t3=M(i2,p2); t4=M(u12,t3); t5=S_(S_(S_(M(A2_(i1,i2),A2_(p1,p2)),t1),t3),t4); t6=M(u10,t5);
    t7=A2_(u10,u12); w3=A2_(t7,u11); t9=S_(t7,u11); t10=M(w3,A2_(t3,t5)); t11=M(t9,S_(t5,t3));
    q0=S_(t2,t6);
    q1=S_(S_(A2_(A2_(t4,M(A2_(i0,i1),A2_(p0,p1))),H_(S_(t11,t10))),t1),t2);
    q2=S_(S_(S_(A2_(A2_(t1,t6),M(A2_(i0,i2),A2_(p0,p2))),t2),t3),H_(A2_(t10,t11)));
    // 4. invert 2 r q2 t3 (t3 = 2 r q2 vt43)
    t0=A2_(r,r); t1=M(t0,t0); t2=M(q2,q2);
    t3=A2_(S_(t1,M(q0,q2)),M(q1,S_(A2_(A2_(t0,t0),q1),M(q2,u12))));
    t3=A2_(t3,M(t2,u11));
    if ( !t0 || !q2 || !t3 ) return 1;                 // abort -> general
    t4=g3jac_finv (F, M(M(t0,q2),t3)); w4=M(M(t1,t2),t4); t5=M(t3,t4); t6=M(t0,t5);
    w5=M(t2,t5); w6=M(t1,t5); w7=M(w6,w6);
    s0=M(t6,q0); s1=M(t6,q1);
    vt43=M(t3,t5);
    // 6. z := s u1
    t1=M(w3,A2_(s0,s1)); t2=M(t9,S_(s0,s1)); t3=M(u12,s1);
    z0=M(s0,u10); z1=S_(H_(S_(t1,t2)),t3); z2=A2_(S_(H_(A2_(t1,t2)),z0),u10); z3=A2_(A2_(u11,s0),t3); z4=A2_(u12,s1);
    // 7. u4 := s^2 - (c^2 (f-v1^2)/u1 - 2 c s v1)/u1
    t1=M(v12,w6);
    u43=A2_(s1,s1);
    u42=S_(A2_(A2_(s0,s0),M(s1,s1)),w7);
    u41=A2_(A2_(M(s0,s1),M(u12,w7)),t1); u41=A2_(u41,u41);
    u40=S_(A2_(M(s0,s0),A2_(A2_(M(w0,w6),M(s1,t1)),A2_(M(w0,w6),M(s1,t1)))),M(w7,A2_(w2,A2_(S_(w1,u11),S_(w1,u11)))));
    // 8. vt4 := v1 + u4 + c^{-1} (z mod u4)   (w7 reused as the shift)
    w7=A2_(S_(u43,z4),w6);
    vt40=A2_(v10,M(w5,A2_(z0,M(u40,w7))));
    vt41=A2_(v11,M(w5,A2_(S_(z1,u40),M(u41,w7))));
    vt42=A2_(v12,M(w5,A2_(S_(z2,u41),M(u42,w7))));
    // 9. u5 := (2 vt43)^{-1} (vt4^2 - f)/u4    (w4 = 1/vt43)
    u52=S_(A2_(H_(vt43),M(w4,S_(vt42,H_(f6)))),u43);
    u51=S_(S_(A2_(vt42,M(w4,S_(vt41,H_(f5)))),M(u52,u43)),u42);
    u50=S_(S_(S_(A2_(vt41,M(w4,A2_(H_(S_(M(vt42,vt42),f4)),vt40))),M(u51,u43)),M(u52,u42)),u41);
    // 10. v5 := vt4 mod u5
    t1=S_(u52,vt43);
    v50=A2_(vt40,M(t1,u50));
    v51=A2_(S_(vt41,u50),M(t1,u51));
    v52=A2_(S_(vt42,u51),M(t1,u52));
    out->du=3; out->u[0]=u50; out->u[1]=u51; out->u[2]=u52; out->u[3]=1;
    out->v[0]=v50; out->v[1]=v51; out->v[2]=v52; out->n=0;
    return 0;
}

static inline int g3jac_neg_typical (g3jac_curve *C, g3jac_div *out, g3jac_div *D1)
{
    g3jac_fp *F = C->F;
    uint32_t u10=D1->u[0], u11=D1->u[1], u12=D1->u[2];
    uint32_t v10=D1->v[0], v11=D1->v[1], v12=D1->v[2];
    uint32_t f3=C->f[3], f4=C->f[4], f5=C->f[5], f6=C->f[6];
    uint32_t t1,t2,t3,vt10,vt11,vt12,u22,u21,u20,v22,v21,v20;
    vt12=A2_(S_(v12,u11),M(u12,u12));
    vt11=A2_(S_(v11,u10),M(u11,u12));
    vt10=A2_(v10,M(u10,u12));
    t1=A2_(vt12,vt12); t2=A2_(f6,t1);
    if ( !t2 ) return 1;                               // abort -> general Negation
    t3=g3jac_finv (F, t2);
    u22=S_(M(t3,A2_(f5,A2_(vt11,vt11))),u12);
    u21=S_(S_(M(t3,S_(A2_(f4,A2_(vt10,vt10)),M(vt12,vt12))),u11),M(u12,u22));
    u20=S_(S_(S_(M(t3,S_(f3,M(t1,vt11))),u10),M(u11,u22)),M(u12,u21));
    v22=A2_(S_(vt12,M(u22,u22)),u21);
    v21=A2_(S_(vt11,M(u21,u22)),u20);
    v20=S_(vt10,M(u20,u22));
    out->du=3; out->u[0]=u20; out->u[1]=u21; out->u[2]=u22; out->u[3]=1;
    out->v[0]=v20; out->v[1]=v21; out->v[2]=v22; out->n=0;
    return 0;
#undef M
#undef A2_
#undef S_
#undef H_
}

// ------------------------------------------------------------ dispatchers ----

static inline void g3jac_add (g3jac_curve *C, g3jac_div *out, g3jac_div *A, g3jac_div *B)
{
    if ( A->du == 3 && B->du == 3 && !A->n && !B->n && !g3jac_add_typical (C, out, A, B) ) return;
    g3jac_addition_general (C, out, A, B);
}
static inline void g3jac_dbl (g3jac_curve *C, g3jac_div *out, g3jac_div *A)
{
    if ( A->du == 3 && !A->n && !g3jac_dbl_typical (C, out, A) ) return;
    g3jac_addition_general (C, out, A, A);
}
static inline void g3jac_neg (g3jac_curve *C, g3jac_div *out, g3jac_div *A)
{
    if ( A->du == 3 && !A->n && !g3jac_neg_typical (C, out, A) ) return;
    g3jac_negation_general (C, out, A);
}

// [n] D by the binary ladder of BalancedDivisor.m (n >= 0)
static inline void g3jac_scalar_mul (g3jac_curve *C, g3jac_div *out, uint64_t n, g3jac_div *D)
{
    if ( !n ) { g3jac_set_id (out); return; }
    g3jac_div R = *D, T;
    int top = 63; while ( !(n >> top & 1) ) top--;
    for ( int i = top-1 ; i >= 0 ; i-- ) {
        g3jac_dbl (C, &T, &R); R = T;
        if ( n >> i & 1 ) { g3jac_add (C, &T, &R, D); R = T; }
    }
    *out = R;
}

// -------------------------------------------------------------- curve init ----
// input: octic g[0..8] over F_p (raw slice-form coefficients).  Returns 0 and fills
// C on success; -1 if the form is not usable by this arithmetic (deg != 8 after
// reduction, no split model, or not squarefree) -- caller must fall back to counts.

static inline int g3jac_curve_init (g3jac_curve *C, g3jac_fp *F, uint32_t g[9])
{
    uint32_t p = F->p, w[9];
    memcpy (w, g, sizeof(w));
    for ( int i = 0 ; i < 9 ; i++ ) w[i] %= p;
    if ( !w[8] ) return -1;                            // deg < 8: not handled (v1)
    C->F = F;
    if ( !F->qr[w[8]] ) {
        // lc non-square: move a rational non-Weierstrass point to infinity, x -> x0 + 1/x
        uint32_t x0 = p, val = 0;
        for ( uint32_t x = 0 ; x < p ; x++ ) {
            uint32_t v = 0;
            for ( int i = 8 ; i >= 0 ; i-- ) v = g3jac_red (F, v*x + w[i]);
            if ( v && F->qr[v] ) { x0 = x; val = v; break; }
        }
        if ( x0 == p ) return -1;                      // no usable point (rare, small p)
        // g'(x) = sum_j w[j] (x0 x + 1)^j x^{8-j}
        uint32_t acc[9]; memset (acc, 0, sizeof(acc));
        for ( int j = 0 ; j <= 8 ; j++ ) {
            uint32_t b[9]; memset (b, 0, sizeof(b)); b[0] = 1;   // (x0 x + 1)^j
            for ( int k = 0 ; k < j ; k++ )
                for ( int i = 8 ; i >= 0 ; i-- ) b[i] = g3jac_red (F, (i ? b[i-1]*x0 : 0) + b[i]);
            for ( int i = 0 ; i + (8-j) <= 8 ; i++ )
                acc[i+8-j] = g3jac_red (F, acc[i+8-j] + g3jac_mul (F, w[j], b[i]));
        }
        memcpy (w, acc, sizeof(w));
        (void)val;
    }
    // monicize (lc is a square, so y^2 = w and Y^2 = w/lc are F_p-isomorphic)
    if ( w[8] != 1 ) { uint32_t li = g3jac_finv (F, w[8]); for ( int i = 0 ; i <= 8 ; i++ ) w[i] = g3jac_mul (F, w[i], li); }
    // depress f7: x -> x - f7/8
    if ( w[7] ) {
        uint32_t t = g3jac_mul (F, g3jac_neg1 (F, w[7]), g3jac_finv (F, g3jac_red (F, 8)));
        for ( int i = 0 ; i <= 7 ; i++ )                // Taylor shift by t (synthetic Horner)
            for ( int j = 7 ; j >= i ; j-- ) w[j] = g3jac_red (F, w[j] + g3jac_mul (F, t, w[j+1]));
    }
    memcpy (C->f, w, sizeof(C->f));
    // Precompute V: monic deg 4, V3 = f7/2 = 0, deg(f - V^2) <= 3
    uint32_t V[5]; memset (V, 0, sizeof(V)); V[4] = 1;
    for ( int i = 3 ; i >= 0 ; i-- ) {
        uint32_t s = 0;                                // coeff of V^2 at 4+i (V_i unset = 0)
        for ( int a = 0 ; a <= 4 ; a++ ) { int b = 4+i-a; if ( b >= 0 && b <= 4 ) s = g3jac_red (F, s + g3jac_mul (F, V[a], V[b]) ); }
        V[i] = g3jac_hlf (F, g3jac_sub2 (F, C->f[4+i], s));
    }
    memcpy (C->V, V, sizeof(C->V));
    g3p_zero (&C->fp); C->fp.d = 8; for ( int i = 0 ; i <= 8 ; i++ ) C->fp.c[i] = C->f[i];
    g3p_zero (&C->Vp); C->Vp.d = 4; for ( int i = 0 ; i <= 4 ; i++ ) C->Vp.c[i] = C->V[i];
    // squarefree: gcd(f, f') must be constant
    { g3jac_poly df, gg; g3p_zero (&df); df.d = 7;
      for ( int i = 1 ; i <= 8 ; i++ ) df.c[i-1] = g3jac_red (F, C->f[i]*i );
      g3p_norm (&df);
      g3p_xgcd (F, &gg, 0, 0, &C->fp, &df);
      if ( gg.d != 0 ) return -1; }
    return 0;
}

// ----------------------------------------------------------- random divisor ----
// deterministic splitmix64 stream; D = P1+P2+P3 - D_inf from 3 distinct affine
// points with y != 0: u = prod (x - xi), v = deg-2 interpolation of (xi, yi).

static inline uint64_t g3jac_rng (uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int g3jac_random_divisor (g3jac_curve *C, uint64_t *rng, g3jac_div *D)
{
    g3jac_fp *F = C->F; uint32_t p = F->p;
    uint32_t xs[3], ys[3];
    int nfound = 0, tries = 0;
    while ( nfound < 3 && tries < 200 ) {
        tries++;
        uint32_t x = (uint32_t)(g3jac_rng (rng) % p);
        int dup = 0; for ( int i = 0 ; i < nfound ; i++ ) if ( xs[i] == x ) dup = 1;
        if ( dup ) continue;
        uint32_t v = 0; for ( int i = 8 ; i >= 0 ; i-- ) v = g3jac_red (F, v*x + C->f[i]);
        if ( !v || !F->qr[v] ) continue;
        uint32_t y = F->sqt[v];
        if ( g3jac_rng (rng) & 1 ) y = p - y;
        xs[nfound] = x; ys[nfound] = y; nfound++;
    }
    if ( nfound < 3 ) return -1;
    // u = (x-x0)(x-x1)(x-x2)
    uint32_t a = xs[0], b = xs[1], c = xs[2];
    D->du = 3; D->u[3] = 1;
    D->u[2] = g3jac_neg1 (F, g3jac_red (F, a+b+c));
    D->u[1] = g3jac_red (F, g3jac_red (F, a*b) + g3jac_red (F, a*c) + g3jac_red (F, b*c));
    D->u[0] = g3jac_neg1 (F, g3jac_mul (F, g3jac_mul (F, a, b), c));
    // Lagrange interpolation of (xi,yi)
    uint32_t v0 = 0, v1 = 0, v2 = 0;
    for ( int i = 0 ; i < 3 ; i++ ) {
        uint32_t xi = xs[i], xj = xs[(i+1)%3], xk = xs[(i+2)%3];
        uint32_t den = g3jac_mul (F, g3jac_sub2 (F, xi, xj), g3jac_sub2 (F, xi, xk));
        uint32_t s = g3jac_mul (F, ys[i], g3jac_finv (F, den));
        // s * (x-xj)(x-xk) = s*(x^2 - (xj+xk) x + xj xk)
        v2 = g3jac_add2 (F, v2, s);
        v1 = g3jac_sub2 (F, v1, g3jac_mul (F, s, g3jac_red (F, xj+xk)));
        v0 = g3jac_add2 (F, v0, g3jac_mul (F, s, g3jac_mul (F, xj, xk)));
    }
    D->v[0] = v0; D->v[1] = v1; D->v[2] = v2;
    D->n = 0;
    return 0;
}

// ----------------------------------------------------------------- filter ----
// returns 1 = PASS (possibly admissible, or unusable-here: caller exact-verifies),
//         0 = provably not admissible (no k <= W with [k][m]D = 0 for any scalar).

static inline int g3jac_filter (g3jac_fp *F, uint32_t gcoef[9], uint64_t m[], int nm, uint32_t W, uint64_t seed)
{
    g3jac_curve C;
    if ( g3jac_curve_init (&C, F, gcoef) ) return 1;   // unusable: PASS to exact verify
    uint64_t rng = seed ? seed : 1;
    g3jac_div D, E, negE, Fk, T;
    if ( g3jac_random_divisor (&C, &rng, &D) ) return 1;
    for ( int i = 0 ; i < nm ; i++ ) {
        g3jac_scalar_mul (&C, &E, m[i], &D);
        if ( g3jac_is_id (&E) ) return 1;              // ord(D) | m: PASS
        g3jac_neg (&C, &negE, &E);
        Fk = E;
        int pass = 0;
        for ( uint32_t k = 1 ; k < W ; k++ ) {
            if ( g3jac_eq (&Fk, &negE) ) { pass = 1; break; }   // [k+1]E = 0, k+1 <= W
            if ( g3jac_is_id (&Fk) ) { pass = 1; break; }       // ord(E) | k
            g3jac_add (&C, &T, &Fk, &E); Fk = T;
        }
        if ( !pass && g3jac_is_id (&Fk) ) pass = 1;             // [W]E = 0
        if ( pass ) return 1;
    }
    return 0;
}

#endif // G3JAC_H
