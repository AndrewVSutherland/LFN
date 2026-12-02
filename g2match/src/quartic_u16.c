/* quartic_u16.c — count #C(F_{p^2}) for plane quartic curves f=0 in P^2,
 *                  2 <= p <= 4096, with uint16_t coefficients.
 *
 * Phase 3.1 status: scalar implementation only.  The SIMD inner loop will
 * be added in Phase 3.2.
 *
 * Build: gcc -O2 -Wall -o quartic_u16 quartic_u16.c
 *
 * Differences from quartic_u8.c:
 *   - Coefficients and Fp values held in uint16_t (vs uint8_t).
 *   - fp_inv is heap-allocated (vs inline 256-byte array).
 *   - Cubic root-count table packed at 2 bits/entry (vs 1 byte) to keep
 *     per-prime memory tractable across many primes.  Inner loop pays a
 *     small extraction cost.
 *   - No precomputed Fp^2 inverse table; inverses computed on the fly via
 *     (a + bw)^-1 = (a - bw) / N(a + bw).
 *
 * Dispatch is identical to the u8 path:
 *   p = 2          : F4 brute force
 *   p in {3, 5}    : F_{p^2} brute force
 *   p >= 7         : cubic-table algorithm with Fp or Fp^2 transform
 */

#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>

/* ============================================================
 * Minimal 32-bit Barrett reduction.
 * For p odd prime: pinv = floor(2^64 / p) is exact via ~0ULL / p
 * since p divides 2^64 only when p is a power of 2.
 * b32_red(a, p, pinv) returns a mod p for a < 2^63 * p.
 * ============================================================ */

static inline uint64_t b32_inv(uint32_t m) {
    return ~(uint64_t)0 / m;
}

static inline uint32_t b32_red(uint64_t a, uint32_t m, uint64_t minv) {
    uint64_t q = (uint64_t)(((__uint128_t)a * minv) >> 64);
    a -= q * m;
    if (a >= m) a -= m;
    return (uint32_t)a;
}

static inline uint32_t b32_mul(uint32_t a, uint32_t b, uint32_t m, uint64_t minv) {
    return b32_red((uint64_t)a * b, m, minv);
}

/* ============================================================
 * Fp^2 (p odd) = Fp[w]/(w^2 - r), element a+bw stored as {a, b}.
 * ============================================================ */

typedef struct { uint16_t a, b; } fp2_t;

static inline int fp2_is_zero(fp2_t x) { return x.a == 0 && x.b == 0; }
static inline int fp2_is_one (fp2_t x) { return x.a == 1 && x.b == 0; }

static inline fp2_t fp2_add(fp2_t x, fp2_t y, uint32_t p) {
    uint32_t a = x.a + y.a, b = x.b + y.b;
    if (a >= p) a -= p;
    if (b >= p) b -= p;
    return (fp2_t){(uint16_t)a, (uint16_t)b};
}

static inline fp2_t fp2_sub(fp2_t x, fp2_t y, uint32_t p) {
    int32_t a = (int32_t)x.a - y.a, b = (int32_t)x.b - y.b;
    if (a < 0) a += p;
    if (b < 0) b += p;
    return (fp2_t){(uint16_t)a, (uint16_t)b};
}

static inline fp2_t fp2_neg(fp2_t x, uint32_t p) {
    return (fp2_t){(uint16_t)(x.a ? p - x.a : 0), (uint16_t)(x.b ? p - x.b : 0)};
}

static inline fp2_t fp2_mul(fp2_t x, fp2_t y, uint32_t p, uint32_t r, uint64_t pinv) {
    uint32_t ac = (uint32_t)x.a * y.a;
    uint32_t bd = (uint32_t)x.b * y.b;
    uint32_t ad = (uint32_t)x.a * y.b;
    uint32_t bc = (uint32_t)x.b * y.a;
    return (fp2_t){(uint16_t)b32_red(ac + (uint64_t)bd * r, p, pinv),
                   (uint16_t)b32_red(ad + bc, p, pinv)};
}

static inline fp2_t fp2_scalar(fp2_t x, uint32_t s, uint32_t p, uint64_t pinv) {
    return (fp2_t){(uint16_t)b32_red((uint64_t)x.a * s, p, pinv),
                   (uint16_t)b32_red((uint64_t)x.b * s, p, pinv)};
}

static inline fp2_t fp2_inv(fp2_t x, uint32_t p, uint32_t r, uint64_t pinv, uint16_t *fp_inv) {
    uint32_t a2 = (uint32_t)x.a * x.a;
    uint32_t b2 = (uint32_t)x.b * x.b;
    uint32_t b2r = b32_red((uint64_t)b2 * r, p, pinv);
    uint32_t a2m = b32_red(a2, p, pinv);
    uint32_t denom = a2m + p - b2r; if (denom >= p) denom -= p;
    uint32_t di = fp_inv[denom];
    uint32_t neg_b = x.b ? p - x.b : 0;
    return (fp2_t){(uint16_t)b32_red((uint64_t)x.a * di, p, pinv),
                   (uint16_t)b32_red((uint64_t)neg_b * di, p, pinv)};
}

static fp2_t fp2_pow(fp2_t x, uint64_t e, uint32_t p, uint32_t r, uint64_t pinv) {
    fp2_t result = {1, 0}, base = x;
    while (e) {
        if (e & 1) result = fp2_mul(result, base, p, r, pinv);
        base = fp2_mul(base, base, p, r, pinv);
        e >>= 1;
    }
    return result;
}

/* F4 = F2[a]/(a^2+a+1); element a+b*alpha encoded as a | (b<<1). */
static uint8_t F4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2},
};

/* ============================================================
 * Prime data
 * ============================================================ */

#include "quartic.h"

static inline int  is_sq_get(uint64_t *m, uint32_t i) { return (int)((m[i >> 6] >> (i & 63)) & 1); }
static inline void is_sq_set(uint64_t *m, uint32_t i)       { m[i >> 6] |= ((uint64_t)1) << (i & 63); }
/* cubic table: 1 byte per entry (values 0..3). Uses ~4x more memory but skips
 * the per-lookup shift/mask in the hot SIMD path. */
static inline int  cubic_get(uint8_t *t, uint32_t i)  { return (t[i >> 2] >> ((i & 3) << 1)) & 3; }
static inline void cubic_set(uint8_t *t, uint32_t i, int v) {
    /* Assumes t was calloc'd: each 2-bit slot is initially 0. */
    t[i >> 2] |= (uint8_t)((v & 3) << ((i & 3) << 1));
}

static uint32_t mod_pow(uint32_t base, uint32_t exp, uint32_t p) {
    uint64_t result = 1, b = base % p;
    while (exp) {
        if (exp & 1) result = result * b % p;
        b = b * b % p; exp >>= 1;
    }
    return (uint32_t)result;
}

static uint32_t find_qnr(uint32_t p) {
    for (uint32_t r = 2; r < p; r++)
        if (mod_pow(r, (p - 1) / 2, p) == p - 1) return r;
    return 0;
}

typedef struct { fp2_t c[3]; } poly3_t;

static poly3_t __attribute__((unused)) poly3_mul_mod_f(poly3_t u, poly3_t v, fp2_t A, fp2_t B, uint32_t p, uint32_t r, uint64_t pinv) {
    /* Karatsuba on the degree-2 x degree-2 cross product: 6 muls instead of 9.
     *   m0 = u0 v0
     *   m1 = u1 v1
     *   m2 = u2 v2
     *   m3 = (u0+u1)(v0+v1) - m0 - m1 = u0 v1 + u1 v0
     *   m4 = (u1+u2)(v1+v2) - m1 - m2 = u1 v2 + u2 v1
     *   m5 = (u0+u2)(v0+v2) - m0 - m2 = u0 v2 + u2 v0
     * Degree-4 product is then  c0=m0, c1=m3, c2=m5+m1, c3=m4, c4=m2.
     */
    fp2_t m0 = fp2_mul(u.c[0], v.c[0], p, r, pinv);
    fp2_t m1 = fp2_mul(u.c[1], v.c[1], p, r, pinv);
    fp2_t m2 = fp2_mul(u.c[2], v.c[2], p, r, pinv);
    fp2_t s01 = fp2_mul(fp2_add(u.c[0], u.c[1], p), fp2_add(v.c[0], v.c[1], p), p, r, pinv);
    fp2_t s12 = fp2_mul(fp2_add(u.c[1], u.c[2], p), fp2_add(v.c[1], v.c[2], p), p, r, pinv);
    fp2_t s02 = fp2_mul(fp2_add(u.c[0], u.c[2], p), fp2_add(v.c[0], v.c[2], p), p, r, pinv);
    fp2_t m3 = fp2_sub(fp2_sub(s01, m0, p), m1, p);
    fp2_t m4 = fp2_sub(fp2_sub(s12, m1, p), m2, p);
    fp2_t m5 = fp2_sub(fp2_sub(s02, m0, p), m2, p);

    /* Cross product: c0=m0, c1=m3, c2=m5+m1, c3=m4, c4=m2.
     * Reduce via x^3 = -Ax - B, x^4 = -Ax^2 - Bx:
     *   result.c0 = c0 - c3*B
     *   result.c1 = c1 - c3*A - c4*B
     *   result.c2 = c2 - c4*A
     */
    fp2_t c2  = fp2_add(m5, m1, p);
    fp2_t c3A = fp2_mul(m4, A, p, r, pinv);
    fp2_t c3B = fp2_mul(m4, B, p, r, pinv);
    fp2_t c4A = fp2_mul(m2, A, p, r, pinv);
    fp2_t c4B = fp2_mul(m2, B, p, r, pinv);
    poly3_t w;
    w.c[0] = fp2_sub(m0, c3B, p);
    w.c[1] = fp2_sub(fp2_sub(m3, c3A, p), c4B, p);
    w.c[2] = fp2_sub(c2, c4A, p);
    return w;
}

/* Specialization of poly3_mul_mod_f for A = 1 (cubic is x^3 + x + B).
 * Saves the two fp2_muls m4*A and m2*A.
 */
static poly3_t __attribute__((unused)) poly3_mul_mod_f_A1(poly3_t u, poly3_t v, fp2_t B, uint32_t p, uint32_t r, uint64_t pinv) {
    fp2_t m0 = fp2_mul(u.c[0], v.c[0], p, r, pinv);
    fp2_t m1 = fp2_mul(u.c[1], v.c[1], p, r, pinv);
    fp2_t m2 = fp2_mul(u.c[2], v.c[2], p, r, pinv);
    fp2_t s01 = fp2_mul(fp2_add(u.c[0], u.c[1], p), fp2_add(v.c[0], v.c[1], p), p, r, pinv);
    fp2_t s12 = fp2_mul(fp2_add(u.c[1], u.c[2], p), fp2_add(v.c[1], v.c[2], p), p, r, pinv);
    fp2_t s02 = fp2_mul(fp2_add(u.c[0], u.c[2], p), fp2_add(v.c[0], v.c[2], p), p, r, pinv);
    fp2_t m3 = fp2_sub(fp2_sub(s01, m0, p), m1, p);
    fp2_t m4 = fp2_sub(fp2_sub(s12, m1, p), m2, p);
    fp2_t m5 = fp2_sub(fp2_sub(s02, m0, p), m2, p);

    /* Reduce via x^3 = -x - B, x^4 = -x^2 - Bx (A = 1):
     *   result.c0 = m0 - m4*B
     *   result.c1 = m3 - m4 - m2*B
     *   result.c2 = (m5+m1) - m2
     */
    fp2_t c2  = fp2_add(m5, m1, p);
    fp2_t c3B = fp2_mul(m4, B, p, r, pinv);
    fp2_t c4B = fp2_mul(m2, B, p, r, pinv);
    poly3_t w;
    w.c[0] = fp2_sub(m0, c3B, p);
    w.c[1] = fp2_sub(fp2_sub(m3, m4, p), c4B, p);
    w.c[2] = fp2_sub(c2, m2, p);
    return w;
}

/* Multiplication of u by x mod (x^3 + Ax + B): cheap (2 fp2_muls). */
static inline poly3_t poly3_mul_by_x_mod_f(poly3_t u, fp2_t A, fp2_t B, uint32_t p, uint32_t r, uint64_t pinv) {
    fp2_t c2B = fp2_mul(u.c[2], B, p, r, pinv);
    fp2_t c2A = fp2_mul(u.c[2], A, p, r, pinv);
    poly3_t w;
    w.c[0] = fp2_neg(c2B, p);
    w.c[1] = fp2_sub(u.c[0], c2A, p);
    w.c[2] = u.c[1];
    return w;
}
static inline poly3_t poly3_mul_by_x_mod_f_A1(poly3_t u, fp2_t B, uint32_t p, uint32_t r, uint64_t pinv) {
    fp2_t c2B = fp2_mul(u.c[2], B, p, r, pinv);
    poly3_t w;
    w.c[0] = fp2_neg(c2B, p);
    w.c[1] = fp2_sub(u.c[0], u.c[2], p);
    w.c[2] = u.c[1];
    return w;
}

/* Direct squaring with lazy reduction.  See quartic_u8.c for derivation. */
static poly3_t poly3_sq_mod_f(poly3_t u, fp2_t A, fp2_t B,
                              uint64_t Kp_off, uint32_t p, uint32_t r, uint64_t pinv) {
    uint64_t u00 = u.c[0].a, u01 = u.c[0].b;
    uint64_t u10 = u.c[1].a, u11 = u.c[1].b;
    uint64_t u20 = u.c[2].a, u21 = u.c[2].b;
    uint64_t A0 = A.a, A1 = A.b;
    uint64_t B0 = B.a, B1 = B.b;
    uint64_t rr = r;

    uint64_t s00 = u00*u00, s01 = u01*u01;
    uint64_t s10 = u10*u10, s11 = u11*u11;
    uint64_t s20 = u20*u20, s21 = u21*u21;
    uint64_t s_0001 = u00*u01, s_1011 = u10*u11, s_2021 = u20*u21;
    uint64_t s_0010 = u00*u10, s_0011 = u00*u11, s_0110 = u01*u10, s_0111 = u01*u11;
    uint64_t s_0020 = u00*u20, s_0021 = u00*u21, s_0120 = u01*u20, s_0121 = u01*u21;
    uint64_t s_1020 = u10*u20, s_1021 = u10*u21, s_1120 = u11*u20, s_1121 = u11*u21;

    uint64_t c00_pos = s00 + rr*s01;
    uint64_t c00_neg = 2*(s_1020*B0 + rr*s_1121*B0 + rr*s_1021*B1 + rr*s_1120*B1);
    uint64_t c01_pos = 2*s_0001;
    uint64_t c01_neg = 2*(s_1020*B1 + rr*s_1121*B1 + s_1021*B0 + s_1120*B0);
    uint64_t c10_pos = 2*(s_0010 + rr*s_0111);
    uint64_t c10_neg = 2*(s_1020*A0 + rr*s_1121*A0 + rr*s_1021*A1 + rr*s_1120*A1)
                     + (s20 + rr*s21)*B0 + 2*rr*s_2021*B1;
    uint64_t c11_pos = 2*(s_0011 + s_0110);
    uint64_t c11_neg = 2*(s_1020*A1 + rr*s_1121*A1 + s_1021*A0 + s_1120*A0)
                     + (s20 + rr*s21)*B1 + 2*s_2021*B0;
    uint64_t c20_pos = 2*(s_0020 + rr*s_0121) + s10 + rr*s11;
    uint64_t c20_neg = (s20 + rr*s21)*A0 + 2*rr*s_2021*A1;
    uint64_t c21_pos = 2*(s_0021 + s_0120) + 2*s_1011;
    uint64_t c21_neg = (s20 + rr*s21)*A1 + 2*s_2021*A0;

    poly3_t w;
    w.c[0].a = (uint16_t)b32_red(c00_pos + Kp_off - c00_neg, p, pinv);
    w.c[0].b = (uint16_t)b32_red(c01_pos + Kp_off - c01_neg, p, pinv);
    w.c[1].a = (uint16_t)b32_red(c10_pos + Kp_off - c10_neg, p, pinv);
    w.c[1].b = (uint16_t)b32_red(c11_pos + Kp_off - c11_neg, p, pinv);
    w.c[2].a = (uint16_t)b32_red(c20_pos + Kp_off - c20_neg, p, pinv);
    w.c[2].b = (uint16_t)b32_red(c21_pos + Kp_off - c21_neg, p, pinv);
    return w;
}
static poly3_t poly3_sq_mod_f_A1(poly3_t u, fp2_t B,
                                 uint64_t Kp_off, uint32_t p, uint32_t r, uint64_t pinv) {
    uint64_t u00 = u.c[0].a, u01 = u.c[0].b;
    uint64_t u10 = u.c[1].a, u11 = u.c[1].b;
    uint64_t u20 = u.c[2].a, u21 = u.c[2].b;
    uint64_t B0 = B.a, B1 = B.b;
    uint64_t rr = r;

    uint64_t s00 = u00*u00, s01 = u01*u01;
    uint64_t s10 = u10*u10, s11 = u11*u11;
    uint64_t s20 = u20*u20, s21 = u21*u21;
    uint64_t s_0001 = u00*u01, s_1011 = u10*u11, s_2021 = u20*u21;
    uint64_t s_0010 = u00*u10, s_0011 = u00*u11, s_0110 = u01*u10, s_0111 = u01*u11;
    uint64_t s_0020 = u00*u20, s_0021 = u00*u21, s_0120 = u01*u20, s_0121 = u01*u21;
    uint64_t s_1020 = u10*u20, s_1021 = u10*u21, s_1120 = u11*u20, s_1121 = u11*u21;

    uint64_t c00_pos = s00 + rr*s01;
    uint64_t c00_neg = 2*(s_1020*B0 + rr*s_1121*B0 + rr*s_1021*B1 + rr*s_1120*B1);
    uint64_t c01_pos = 2*s_0001;
    uint64_t c01_neg = 2*(s_1020*B1 + rr*s_1121*B1 + s_1021*B0 + s_1120*B0);
    uint64_t c10_pos = 2*(s_0010 + rr*s_0111);
    uint64_t c10_neg = 2*(s_1020 + rr*s_1121) + (s20 + rr*s21)*B0 + 2*rr*s_2021*B1;
    uint64_t c11_pos = 2*(s_0011 + s_0110);
    uint64_t c11_neg = 2*(s_1021 + s_1120) + (s20 + rr*s21)*B1 + 2*s_2021*B0;
    uint64_t c20_pos = 2*(s_0020 + rr*s_0121) + s10 + rr*s11;
    uint64_t c20_neg = s20 + rr*s21;
    uint64_t c21_pos = 2*(s_0021 + s_0120) + 2*s_1011;
    uint64_t c21_neg = 2*s_2021;

    poly3_t w;
    w.c[0].a = (uint16_t)b32_red(c00_pos + Kp_off - c00_neg, p, pinv);
    w.c[0].b = (uint16_t)b32_red(c01_pos + Kp_off - c01_neg, p, pinv);
    w.c[1].a = (uint16_t)b32_red(c10_pos + Kp_off - c10_neg, p, pinv);
    w.c[1].b = (uint16_t)b32_red(c11_pos + Kp_off - c11_neg, p, pinv);
    w.c[2].a = (uint16_t)b32_red(c20_pos + Kp_off - c20_neg, p, pinv);
    w.c[2].b = (uint16_t)b32_red(c21_pos + Kp_off - c21_neg, p, pinv);
    return w;
}

static int frob_test(fp2_t A, fp2_t B, prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r;
    uint64_t pinv = pd->pinv, Kp_off = pd->Kp_off;
    poly3_t g = {{{0,0}, {1,0}, {0,0}}};
    int top_bit = 31 - __builtin_clz(p);
    for (int b = top_bit - 1; b >= 0; b--) {
        g = poly3_sq_mod_f(g, A, B, Kp_off, p, r, pinv);
        if ((p >> b) & 1) g = poly3_mul_by_x_mod_f(g, A, B, p, r, pinv);
    }
    fp2_t cg0 = {g.c[0].a, (uint16_t)(g.c[0].b ? p - g.c[0].b : 0)};
    fp2_t cg1 = {g.c[1].a, (uint16_t)(g.c[1].b ? p - g.c[1].b : 0)};
    fp2_t cg2 = {g.c[2].a, (uint16_t)(g.c[2].b ? p - g.c[2].b : 0)};
    poly3_t g_sq = poly3_sq_mod_f(g, A, B, Kp_off, p, r, pinv);

    fp2_t r0 = fp2_add(cg0,
                       fp2_add(fp2_mul(cg1, g.c[0],    p, r, pinv),
                               fp2_mul(cg2, g_sq.c[0], p, r, pinv), p), p);
    fp2_t r1 = fp2_add(fp2_mul(cg1, g.c[1],    p, r, pinv),
                       fp2_mul(cg2, g_sq.c[1], p, r, pinv), p);
    fp2_t r2 = fp2_add(fp2_mul(cg1, g.c[2],    p, r, pinv),
                       fp2_mul(cg2, g_sq.c[2], p, r, pinv), p);
    return fp2_is_zero(r0) && fp2_is_one(r1) && fp2_is_zero(r2);
}

static int __attribute__((unused)) count_cubic_AB(fp2_t A, fp2_t B, prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    fp2_t A3 = fp2_mul(fp2_mul(A, A, p, r, pinv), A, p, r, pinv);
    fp2_t B2 = fp2_mul(B, B, p, r, pinv);
    fp2_t disc = fp2_sub(fp2_neg(fp2_scalar(A3, 4, p, pinv), p), fp2_scalar(B2, 27, p, pinv), p);
    if (fp2_is_zero(disc)) return 2;
    uint32_t didx = (uint32_t)disc.a * p + disc.b;
    if (!is_sq_get(pd->is_sq, didx)) return 1;
    return frob_test(A, B, pd) ? 3 : 0;
}

static int frob_test_A1(fp2_t B, prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r;
    uint64_t pinv = pd->pinv, Kp_off = pd->Kp_off;
    poly3_t g = {{{0,0}, {1,0}, {0,0}}};
    int top_bit = 31 - __builtin_clz(p);
    for (int b = top_bit - 1; b >= 0; b--) {
        g = poly3_sq_mod_f_A1(g, B, Kp_off, p, r, pinv);
        if ((p >> b) & 1) g = poly3_mul_by_x_mod_f_A1(g, B, p, r, pinv);
    }
    fp2_t cg0 = {g.c[0].a, (uint16_t)(g.c[0].b ? p - g.c[0].b : 0)};
    fp2_t cg1 = {g.c[1].a, (uint16_t)(g.c[1].b ? p - g.c[1].b : 0)};
    fp2_t cg2 = {g.c[2].a, (uint16_t)(g.c[2].b ? p - g.c[2].b : 0)};
    poly3_t g_sq = poly3_sq_mod_f_A1(g, B, Kp_off, p, r, pinv);
    fp2_t r0 = fp2_add(cg0,
                       fp2_add(fp2_mul(cg1, g.c[0],    p, r, pinv),
                               fp2_mul(cg2, g_sq.c[0], p, r, pinv), p), p);
    fp2_t r1 = fp2_add(fp2_mul(cg1, g.c[1],    p, r, pinv),
                       fp2_mul(cg2, g_sq.c[1], p, r, pinv), p);
    fp2_t r2 = fp2_add(fp2_mul(cg1, g.c[2],    p, r, pinv),
                       fp2_mul(cg2, g_sq.c[2], p, r, pinv), p);
    return fp2_is_zero(r0) && fp2_is_one(r1) && fp2_is_zero(r2);
}

static int __attribute__((unused)) count_cubic_A1B(fp2_t B, prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    fp2_t B2 = fp2_mul(B, B, p, r, pinv);
    fp2_t four = {(uint16_t)(4u % p), 0};
    fp2_t disc = fp2_sub(fp2_neg(four, p), fp2_scalar(B2, 27, p, pinv), p);
    if (fp2_is_zero(disc)) return 2;
    uint32_t didx = (uint32_t)disc.a * p + disc.b;
    if (!is_sq_get(pd->is_sq, didx)) return 1;
    return frob_test_A1(B, pd) ? 3 : 0;
}

/* Forward declarations for SIMD-batched frob_test (defined in the AVX-512
 * block far below).  prime_data_u16_init below uses them in its cubic-table
 * build loop to dispatch 8 frob_tests in parallel. */
#if SIMD512_AVX512
static uint8_t frob_test_batch8_A1(fp2_t B_arr[8], prime_data_u16_t *pd);
static uint8_t frob_test_batch8_Afixed(fp2_t A_fixed, fp2_t B_arr[8], prime_data_u16_t *pd);
#endif

void prime_data_u16_init(prime_data_u16_t *pd, uint32_t p) {
    assert (p < QUARTIC_U16_PMAX);
    memset(pd, 0, sizeof(*pd));
    pd->p = p; pd->p2 = p * p;
    if (p == 2) return;  /* F4 path uses no tables */
    pd->r = find_qnr(p);
    pd->pinv = b32_inv(p);
    pd->pinv32 = (uint32_t)((((uint64_t)1) << 32) / p);
    pd->Kp_off = 16ULL * p * p * p * p;

    pd->fp_inv = calloc(p + 2, sizeof(uint16_t));   /* +2 entries pad so SIMD 32-bit gather at index p-1 stays in-bounds */
    assert(pd->fp_inv);
    pd->fp_inv[0] = 0;
    for (uint32_t a = 1; a < p; a++) pd->fp_inv[a] = (uint16_t)mod_pow(a, p - 2, p);
    if (p < 5) return;  /* p in {2,3} use brute force; build cubic/inverse tables for p >= 5 */

    pd->is_sq = calloc((pd->p2 + 63) / 64, sizeof(uint64_t));
    /* cubic is 2-bit packed: (p^2 + 3)/4 bytes plus a few bytes pad so that a
     * future 32-bit gather at the maximum index does not read past the end. */
    uint32_t cubic_bytes = (pd->p2 + 3) / 4 + 4;
    pd->cubic = calloc(cubic_bytes, sizeof(uint8_t));
    assert(pd->is_sq && pd->cubic);

    /* is_sq table.  alpha = a + b*omega in Fp^2 is a square iff
     * N(alpha) = a^2 - r*b^2 in Fp is a square in Fp.  Build an is_sq_Fp
     * bitmap (p bytes) by squaring every element of Fp, then iterate alpha
     * computing N and looking up. */
    uint8_t *is_sq_Fp = calloc(p, sizeof(uint8_t));
    assert(is_sq_Fp);
    is_sq_Fp[0] = 1;  /* zero treated as a square (matches Fp^2 convention) */
    for (uint32_t k = 1; k < p; k++) {
        uint32_t ksq = (uint32_t)b32_red((uint64_t)k * k, p, pd->pinv);
        is_sq_Fp[ksq] = 1;
    }
    for (uint32_t a = 0; a < p; a++) {
        uint32_t a2 = (uint32_t)b32_red((uint64_t)a * a, p, pd->pinv);
        for (uint32_t b = 0; b < p; b++) {
            uint32_t b2  = (uint32_t)b32_red((uint64_t)b * b, p, pd->pinv);
            uint32_t b2r = (uint32_t)b32_red((uint64_t)b2 * pd->r, p, pd->pinv);
            uint32_t norm = a2 + p - b2r;
            if (norm >= p) norm -= p;
            if (is_sq_Fp[norm]) is_sq_set(pd->is_sq, a * p + b);
        }
    }
    free(is_sq_Fp);

    fp2_t xi = {0, 0};
    for (uint32_t a = 0; a < p && fp2_is_zero(xi); a++)
        for (uint32_t b = 0; b < p && fp2_is_zero(xi); b++) {
            if (a == 0 && b == 0) continue;
            if (!is_sq_get(pd->is_sq, a * p + b)) xi = (fp2_t){(uint16_t)a, (uint16_t)b};
        }
    fp2_t xi3 = fp2_mul(fp2_mul(xi, xi, p, pd->r, pd->pinv), xi, p, pd->r, pd->pinv);
    fp2_t xi3_inv = fp2_inv(xi3, p, pd->r, pd->pinv, pd->fp_inv);

    /* Build cubic table.  Same B -> -B symmetry as u8 path; for each canonical
     * B, A=1 fills a square-gamma slot and A=xi fills a non-square-gamma slot.
     *
     * Phase 5c: where AVX-512DQ is available, frob_test calls are buffered and
     * dispatched 8 at a time via the SIMD-batched kernels.  Disc checks remain
     * scalar and are inlined here so that special cases (disc=0, non-square)
     * are resolved without entering the SIMD buffer.  Drain at end via scalar. */
    uint32_t half = (p - 1) / 2;
#if SIMD512_AVX512
    {
        fp2_t pend_A1_B[8], pend_xi_B[8];
        uint32_t pend_A1_idx[8], pend_xi_idx[8];
        int n_A1 = 0, n_xi = 0;
        for (uint32_t Ba = 0; Ba <= half; Ba++) {
            uint32_t Bb_lo = (Ba == 0 ? 1u : 0u);
            uint32_t Bb_hi = (Ba == 0 ? half : p - 1);
            for (uint32_t Bb = Bb_lo; Bb <= Bb_hi; Bb++) {
                fp2_t B  = {(uint16_t)Ba, (uint16_t)Bb};
                fp2_t B2 = fp2_mul(B, B, p, pd->r, pd->pinv);
                uint32_t idx_A1 = (uint32_t)B2.a * p + B2.b;
                fp2_t g2 = fp2_mul(B2, xi3_inv, p, pd->r, pd->pinv);
                uint32_t idx_xi = (uint32_t)g2.a * p + g2.b;

                /* A=1 cubic = x^3 + x + B,  disc = -4 - 27 B^2 */
                {
                    fp2_t four = {(uint16_t)(4u % p), 0};
                    fp2_t disc = fp2_sub(fp2_neg(four, p),
                                         fp2_scalar(B2, 27, p, pd->pinv), p);
                    if (fp2_is_zero(disc)) {
                        cubic_set(pd->cubic, idx_A1, 2);
                    } else {
                        uint32_t didx = (uint32_t)disc.a * p + disc.b;
                        if (!is_sq_get(pd->is_sq, didx)) {
                            cubic_set(pd->cubic, idx_A1, 1);
                        } else {
                            pend_A1_B[n_A1]   = B;
                            pend_A1_idx[n_A1] = idx_A1;
                            n_A1++;
                            if (n_A1 == 8) {
                                uint8_t m = frob_test_batch8_A1(pend_A1_B, pd);
                                for (int i = 0; i < 8; i++)
                                    cubic_set(pd->cubic, pend_A1_idx[i],
                                              ((m >> i) & 1) ? 3 : 0);
                                n_A1 = 0;
                            }
                        }
                    }
                }
                /* A=xi cubic = x^3 + xi*x + B,  disc = -4*xi^3 - 27 B^2 */
                {
                    fp2_t disc = fp2_sub(fp2_neg(fp2_scalar(xi3, 4, p, pd->pinv), p),
                                         fp2_scalar(B2, 27, p, pd->pinv), p);
                    if (fp2_is_zero(disc)) {
                        cubic_set(pd->cubic, idx_xi, 2);
                    } else {
                        uint32_t didx = (uint32_t)disc.a * p + disc.b;
                        if (!is_sq_get(pd->is_sq, didx)) {
                            cubic_set(pd->cubic, idx_xi, 1);
                        } else {
                            pend_xi_B[n_xi]   = B;
                            pend_xi_idx[n_xi] = idx_xi;
                            n_xi++;
                            if (n_xi == 8) {
                                uint8_t m = frob_test_batch8_Afixed(xi, pend_xi_B, pd);
                                for (int i = 0; i < 8; i++)
                                    cubic_set(pd->cubic, pend_xi_idx[i],
                                              ((m >> i) & 1) ? 3 : 0);
                                n_xi = 0;
                            }
                        }
                    }
                }
            }
        }
        /* Drain partials via scalar. */
        for (int i = 0; i < n_A1; i++)
            cubic_set(pd->cubic, pend_A1_idx[i], frob_test_A1(pend_A1_B[i], pd) ? 3 : 0);
        for (int i = 0; i < n_xi; i++)
            cubic_set(pd->cubic, pend_xi_idx[i], frob_test(xi, pend_xi_B[i], pd) ? 3 : 0);
    }
#else
    for (uint32_t Ba = 0; Ba <= half; Ba++) {
        uint32_t Bb_lo = (Ba == 0 ? 1u : 0u);
        uint32_t Bb_hi = (Ba == 0 ? half : p - 1);
        for (uint32_t Bb = Bb_lo; Bb <= Bb_hi; Bb++) {
            fp2_t B = {(uint16_t)Ba, (uint16_t)Bb};
            fp2_t B2 = fp2_mul(B, B, p, pd->r, pd->pinv);
            cubic_set(pd->cubic, (uint32_t)B2.a * p + B2.b, count_cubic_A1B(B, pd));
            fp2_t g2 = fp2_mul(B2, xi3_inv, p, pd->r, pd->pinv);
            cubic_set(pd->cubic, (uint32_t)g2.a * p + g2.b, count_cubic_AB(xi, B, pd));
        }
    }
#endif

    /* No Fp^2 inverse table for u16 path; inverses computed on the fly. */
}

void prime_data_u16_free(prime_data_u16_t *pd) {
    free(pd->fp_inv); free(pd->is_sq); free(pd->cubic);
    pd->fp_inv = NULL; pd->is_sq = NULL; pd->cubic = NULL;
}

/* ============================================================
 * Homogeneous-poly helpers
 * ============================================================ */

static int MON_COUNT[] = {1, 3, 6, 10, 15};

static inline int mon_idx(int i, int j, int d) {
    int di = d - i;
    return di * (di + 1) / 2 + (di - j);
}

static void mon_decode(int idx, int d, int *pi, int *pj, int *pk) {
    int di = 0;
    while ((di + 1) * (di + 2) / 2 <= idx) di++;
    *pi = d - di;
    int w = idx - di * (di + 1) / 2;
    *pj = di - w;
    *pk = d - *pi - *pj;
}

static void poly_mul(uint32_t *out, uint32_t *a, uint32_t *b,
                      int da, int db, uint32_t p) {
    int dc = da + db;
    for (int i = 0; i < MON_COUNT[dc]; i++) out[i] = 0;
    for (int ia = 0; ia < MON_COUNT[da]; ia++) {
        if (a[ia] == 0) continue;
        int i1, j1, k1; mon_decode(ia, da, &i1, &j1, &k1);
        for (int ib = 0; ib < MON_COUNT[db]; ib++) {
            if (b[ib] == 0) continue;
            int i2, j2, k2; mon_decode(ib, db, &i2, &j2, &k2);
            int ic = mon_idx(i1 + i2, j1 + j2, dc);
            out[ic] = (out[ic] + a[ia] * b[ib]) % p;
        }
    }
}

static void poly_mul_fp2(fp2_t *out, fp2_t *a, fp2_t *b,
                          int da, int db, uint32_t p, uint32_t r, uint64_t pinv) {
    int dc = da + db;
    for (int i = 0; i < MON_COUNT[dc]; i++) out[i] = (fp2_t){0, 0};
    for (int ia = 0; ia < MON_COUNT[da]; ia++) {
        if (fp2_is_zero(a[ia])) continue;
        int i1, j1, k1; mon_decode(ia, da, &i1, &j1, &k1);
        for (int ib = 0; ib < MON_COUNT[db]; ib++) {
            if (fp2_is_zero(b[ib])) continue;
            int i2, j2, k2; mon_decode(ib, db, &i2, &j2, &k2);
            int ic = mon_idx(i1 + i2, j1 + j2, dc);
            out[ic] = fp2_add(out[ic], fp2_mul(a[ia], b[ib], p, r, pinv), p);
        }
    }
}

static uint8_t MON15[15][3] = {
    {4,0,0}, {3,1,0}, {3,0,1}, {2,2,0}, {2,1,1}, {2,0,2},
    {1,3,0}, {1,2,1}, {1,1,2}, {1,0,3},
    {0,4,0}, {0,3,1}, {0,2,2}, {0,1,3}, {0,0,4},
};

static void transform_f(uint16_t fp[15], uint16_t f[15], uint32_t M[3][3], uint32_t p) {
    uint32_t Xp[5][15] = {{0}}, Yp[5][15] = {{0}}, Zp[5][15] = {{0}};
    Xp[0][0] = Yp[0][0] = Zp[0][0] = 1;
    Xp[1][0] = M[0][0] % p; Xp[1][1] = M[0][1] % p; Xp[1][2] = M[0][2] % p;
    Yp[1][0] = M[1][0] % p; Yp[1][1] = M[1][1] % p; Yp[1][2] = M[1][2] % p;
    Zp[1][0] = M[2][0] % p; Zp[1][1] = M[2][1] % p; Zp[1][2] = M[2][2] % p;
    for (int d = 2; d <= 4; d++) {
        poly_mul(Xp[d], Xp[d-1], Xp[1], d-1, 1, p);
        poly_mul(Yp[d], Yp[d-1], Yp[1], d-1, 1, p);
        poly_mul(Zp[d], Zp[d-1], Zp[1], d-1, 1, p);
    }
    uint32_t acc[15] = {0}, t1[15], t2[15];
    for (int idx = 0; idx < 15; idx++) {
        if (f[idx] == 0) continue;
        int i = MON15[idx][0], j = MON15[idx][1], k = MON15[idx][2];
        poly_mul(t1, Xp[i], Yp[j], i, j, p);
        poly_mul(t2, t1, Zp[k], i + j, k, p);
        uint32_t c = f[idx];
        for (int q = 0; q < 15; q++) acc[q] = (acc[q] + c * t2[q]) % p;
    }
    for (int q = 0; q < 15; q++) fp[q] = (uint16_t)acc[q];
}

static void transform_f_fp2(fp2_t fp[15], uint16_t f[15], fp2_t M[3][3],
                             uint32_t p, uint32_t r, uint64_t pinv) {
    fp2_t Xp[5][15] = {{{0}}}, Yp[5][15] = {{{0}}}, Zp[5][15] = {{{0}}};
    Xp[0][0] = Yp[0][0] = Zp[0][0] = (fp2_t){1, 0};
    Xp[1][0] = M[0][0]; Xp[1][1] = M[0][1]; Xp[1][2] = M[0][2];
    Yp[1][0] = M[1][0]; Yp[1][1] = M[1][1]; Yp[1][2] = M[1][2];
    Zp[1][0] = M[2][0]; Zp[1][1] = M[2][1]; Zp[1][2] = M[2][2];
    for (int d = 2; d <= 4; d++) {
        poly_mul_fp2(Xp[d], Xp[d-1], Xp[1], d-1, 1, p, r, pinv);
        poly_mul_fp2(Yp[d], Yp[d-1], Yp[1], d-1, 1, p, r, pinv);
        poly_mul_fp2(Zp[d], Zp[d-1], Zp[1], d-1, 1, p, r, pinv);
    }
    fp2_t acc[15] = {{0}}, t1[15], t2[15];
    for (int idx = 0; idx < 15; idx++) {
        if (f[idx] == 0) continue;
        int i = MON15[idx][0], j = MON15[idx][1], k = MON15[idx][2];
        poly_mul_fp2(t1, Xp[i], Yp[j], i, j, p, r, pinv);
        poly_mul_fp2(t2, t1, Zp[k], i + j, k, p, r, pinv);
        for (int q = 0; q < 15; q++) acc[q] = fp2_add(acc[q], fp2_scalar(t2[q], f[idx], p, pinv), p);
    }
    for (int q = 0; q < 15; q++) fp[q] = acc[q];
}

/* ============================================================
 * Evaluation, point finding, M construction
 * ============================================================ */

static uint32_t eval_f_fp_int(uint16_t f[15], uint32_t x, uint32_t y, uint32_t z, uint32_t p) {
    uint32_t xp[5] = {1}, yp[5] = {1}, zp[5] = {1};
    for (int i = 1; i < 5; i++) {
        xp[i] = (xp[i-1] * x) % p;
        yp[i] = (yp[i-1] * y) % p;
        zp[i] = (zp[i-1] * z) % p;
    }
    uint32_t s = 0;
    for (int i = 0; i < 15; i++) {
        if (f[i] == 0) continue;
        uint32_t t = (uint32_t)f[i] * xp[MON15[i][0]] % p;
        t = t * yp[MON15[i][1]] % p;
        t = t * zp[MON15[i][2]] % p;
        s = (s + t) % p;
    }
    return s;
}

static fp2_t eval_f_fp2(uint16_t f[15], fp2_t x, fp2_t y, fp2_t z, uint32_t p, uint32_t r, uint64_t pinv) {
    fp2_t xp[5], yp[5], zp[5];
    xp[0] = yp[0] = zp[0] = (fp2_t){1, 0};
    for (int i = 1; i < 5; i++) {
        xp[i] = fp2_mul(xp[i-1], x, p, r, pinv);
        yp[i] = fp2_mul(yp[i-1], y, p, r, pinv);
        zp[i] = fp2_mul(zp[i-1], z, p, r, pinv);
    }
    fp2_t s = {0, 0};
    for (int i = 0; i < 15; i++) {
        if (f[i] == 0) continue;
        fp2_t t = fp2_mul(xp[MON15[i][0]], yp[MON15[i][1]], p, r, pinv);
        t = fp2_mul(t, zp[MON15[i][2]], p, r, pinv);
        t = fp2_scalar(t, f[i], p, pinv);
        s = fp2_add(s, t, p);
    }
    return s;
}

static int find_fp_point(uint16_t f[15], uint32_t p, uint32_t pt[3]) {
    for (uint32_t x = 0; x < p; x++)
        for (uint32_t y = 0; y < p; y++)
            if (eval_f_fp_int(f, x, y, 1, p) == 0) { pt[0]=x; pt[1]=y; pt[2]=1; return 1; }
    for (uint32_t x = 0; x < p; x++)
        if (eval_f_fp_int(f, x, 1, 0, p) == 0) { pt[0]=x; pt[1]=1; pt[2]=0; return 1; }
    if (f[0] == 0) { pt[0]=1; pt[1]=0; pt[2]=0; return 1; }
    return 0;
}

static int find_fp2_point(uint16_t f[15], prime_data_u16_t *pd, fp2_t pt[3]) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    fp2_t one = {1, 0}, zero = {0, 0};
    for (uint32_t ax = 0; ax < p; ax++)
        for (uint32_t bx = 0; bx < p; bx++) {
            fp2_t x = {(uint16_t)ax, (uint16_t)bx};
            for (uint32_t ay = 0; ay < p; ay++)
                for (uint32_t by = 0; by < p; by++) {
                    fp2_t y = {(uint16_t)ay, (uint16_t)by};
                    if (fp2_is_zero(eval_f_fp2(f, x, y, one, p, r, pinv))) {
                        pt[0]=x; pt[1]=y; pt[2]=one; return 1;
                    }
                }
        }
    for (uint32_t ax = 0; ax < p; ax++)
        for (uint32_t bx = 0; bx < p; bx++) {
            fp2_t x = {(uint16_t)ax, (uint16_t)bx};
            if (fp2_is_zero(eval_f_fp2(f, x, one, zero, p, r, pinv))) {
                pt[0]=x; pt[1]=one; pt[2]=zero; return 1;
            }
        }
    if (f[0] == 0) { pt[0]=one; pt[1]=zero; pt[2]=zero; return 1; }
    return 0;
}

static void make_M_fp(uint32_t M[3][3], uint32_t pt[3], uint32_t p) {
    static uint8_t cands[7][3] = {
        {1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,0,1},{0,1,1},{1,1,1}
    };
    M[0][0] = pt[0]; M[1][0] = pt[1]; M[2][0] = pt[2];
    for (int i2 = 0; i2 < 7; i2++) {
        for (int i3 = 0; i3 < 7; i3++) {
            M[0][1] = cands[i2][0]; M[1][1] = cands[i2][1]; M[2][1] = cands[i2][2];
            M[0][2] = cands[i3][0]; M[1][2] = cands[i3][1]; M[2][2] = cands[i3][2];
            int64_t det = (int64_t)M[0][0] * ((int64_t)M[1][1]*M[2][2] - (int64_t)M[1][2]*M[2][1])
                        - (int64_t)M[0][1] * ((int64_t)M[1][0]*M[2][2] - (int64_t)M[1][2]*M[2][0])
                        + (int64_t)M[0][2] * ((int64_t)M[1][0]*M[2][1] - (int64_t)M[1][1]*M[2][0]);
            int64_t dm = det % (int64_t)p; if (dm < 0) dm += p;
            if (dm != 0) return;
        }
    }
    assert(0 && "could not build M (Fp)");
}

static void make_M_fp2(fp2_t M[3][3], fp2_t pt[3], uint32_t p, uint32_t r, uint64_t pinv) {
    static fp2_t cands[7][3] = {
        {{1,0},{0,0},{0,0}}, {{0,0},{1,0},{0,0}}, {{0,0},{0,0},{1,0}},
        {{1,0},{1,0},{0,0}}, {{1,0},{0,0},{1,0}}, {{0,0},{1,0},{1,0}}, {{1,0},{1,0},{1,0}}
    };
    M[0][0] = pt[0]; M[1][0] = pt[1]; M[2][0] = pt[2];
    for (int i2 = 0; i2 < 7; i2++) {
        for (int i3 = 0; i3 < 7; i3++) {
            M[0][1] = cands[i2][0]; M[1][1] = cands[i2][1]; M[2][1] = cands[i2][2];
            M[0][2] = cands[i3][0]; M[1][2] = cands[i3][1]; M[2][2] = cands[i3][2];
            fp2_t m1 = fp2_sub(fp2_mul(M[1][1], M[2][2], p, r, pinv), fp2_mul(M[1][2], M[2][1], p, r, pinv), p);
            fp2_t m2 = fp2_sub(fp2_mul(M[1][0], M[2][2], p, r, pinv), fp2_mul(M[1][2], M[2][0], p, r, pinv), p);
            fp2_t m3 = fp2_sub(fp2_mul(M[1][0], M[2][1], p, r, pinv), fp2_mul(M[1][1], M[2][0], p, r, pinv), p);
            fp2_t d = fp2_sub(fp2_add(fp2_mul(M[0][0], m1, p, r, pinv), fp2_mul(M[0][2], m3, p, r, pinv), p),
                              fp2_mul(M[0][1], m2, p, r, pinv), p);
            if (!fp2_is_zero(d)) return;
        }
    }
    assert(0 && "could not build M (Fp^2)");
}

/* ============================================================
 * Per-y0 cubic count
 * ============================================================ */

static uint32_t count_cubic_at(fp2_t c3, fp2_t c2, fp2_t c1, fp2_t c0, prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    if (fp2_is_zero(c3)) {
        if (fp2_is_zero(c2)) {
            if (fp2_is_zero(c1)) return fp2_is_zero(c0) ? pd->p2 : 0;
            return 1;
        }
        fp2_t c1sq  = fp2_mul(c1, c1, p, r, pinv);
        fp2_t c2c0  = fp2_mul(c2, c0, p, r, pinv);
        fp2_t fc2c0 = fp2_scalar(c2c0, 4, p, pinv);
        fp2_t disc  = fp2_sub(c1sq, fc2c0, p);
        if (fp2_is_zero(disc)) return 1;
        return is_sq_get(pd->is_sq, (uint32_t)disc.a * p + disc.b) ? 2 : 0;
    }
    fp2_t c1c3       = fp2_mul(c1, c3, p, r, pinv);
    fp2_t three_c1c3 = fp2_scalar(c1c3, 3, p, pinv);
    fp2_t c2sq       = fp2_mul(c2, c2, p, r, pinv);
    fp2_t A_t        = fp2_sub(three_c1c3, c2sq, p);

    fp2_t c2cu        = fp2_mul(c2sq, c2, p, r, pinv);
    fp2_t two_c2cu    = fp2_scalar(c2cu, 2, p, pinv);
    fp2_t c1c2        = fp2_mul(c1, c2, p, r, pinv);
    fp2_t c1c2c3      = fp2_mul(c1c2, c3, p, r, pinv);
    fp2_t nine_c1c2c3 = fp2_scalar(c1c2c3, 9, p, pinv);
    fp2_t c3sq        = fp2_mul(c3, c3, p, r, pinv);
    fp2_t c0c3sq      = fp2_mul(c0, c3sq, p, r, pinv);
    fp2_t s27_c0c3sq  = fp2_scalar(c0c3sq, 27, p, pinv);
    fp2_t B_t         = fp2_sub(fp2_add(two_c2cu, s27_c0c3sq, p), nine_c1c2c3, p);

    if (fp2_is_zero(A_t)) {
        if (fp2_is_zero(B_t)) return 1;
        fp2_t neg_Bt = fp2_neg(B_t, p);
        fp2_t test = fp2_pow(neg_Bt, ((uint64_t)pd->p2 - 1) / 3, p, r, pinv);
        return fp2_is_one(test) ? 3 : 0;
    }
    if (fp2_is_zero(B_t))
        return is_sq_get(pd->is_sq, (uint32_t)A_t.a * p + A_t.b) ? 3 : 1;

    fp2_t A_t_sq   = fp2_mul(A_t, A_t, p, r, pinv);
    fp2_t A_t_cu   = fp2_mul(A_t_sq, A_t, p, r, pinv);
    fp2_t s27_Atc  = fp2_scalar(A_t_cu, 27, p, pinv);
    fp2_t denom_inv = fp2_inv(s27_Atc, p, r, pinv, pd->fp_inv);
    fp2_t B_t_sq   = fp2_mul(B_t, B_t, p, r, pinv);
    fp2_t gamma    = fp2_mul(B_t_sq, denom_inv, p, r, pinv);
    return cubic_get(pd->cubic, (uint32_t)gamma.a * p + gamma.b);
}

static uint32_t count_at_y0_fp(uint16_t f[15], fp2_t y0, prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    fp2_t y1 = y0;
    fp2_t y2 = fp2_mul(y1, y1, p, r, pinv);
    fp2_t y3 = fp2_mul(y2, y1, p, r, pinv);
    fp2_t y4 = fp2_mul(y3, y1, p, r, pinv);
    fp2_t c3 = fp2_add(fp2_scalar(y1, f[1], p, pinv), (fp2_t){f[2], 0}, p);
    fp2_t c2 = fp2_add(fp2_add(fp2_scalar(y2, f[3], p, pinv), fp2_scalar(y1, f[4], p, pinv), p),
                       (fp2_t){f[5], 0}, p);
    fp2_t c1 = fp2_add(fp2_add(fp2_add(fp2_scalar(y3, f[6], p, pinv), fp2_scalar(y2, f[7], p, pinv), p),
                               fp2_scalar(y1, f[8], p, pinv), p),
                       (fp2_t){f[9], 0}, p);
    fp2_t c0 = fp2_add(fp2_add(fp2_add(fp2_add(fp2_scalar(y4, f[10], p, pinv), fp2_scalar(y3, f[11], p, pinv), p),
                                       fp2_scalar(y2, f[12], p, pinv), p),
                               fp2_scalar(y1, f[13], p, pinv), p),
                       (fp2_t){f[14], 0}, p);
    return count_cubic_at(c3, c2, c1, c0, pd);
}

static uint32_t count_at_y0_fp2(fp2_t f[15], fp2_t y0, prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    fp2_t y1 = y0;
    fp2_t y2 = fp2_mul(y1, y1, p, r, pinv);
    fp2_t y3 = fp2_mul(y2, y1, p, r, pinv);
    fp2_t y4 = fp2_mul(y3, y1, p, r, pinv);
    fp2_t c3 = fp2_add(fp2_mul(f[1], y1, p, r, pinv), f[2], p);
    fp2_t c2 = fp2_add(fp2_add(fp2_mul(f[3], y2, p, r, pinv), fp2_mul(f[4], y1, p, r, pinv), p), f[5], p);
    fp2_t c1 = fp2_add(fp2_add(fp2_add(fp2_mul(f[6], y3, p, r, pinv), fp2_mul(f[7], y2, p, r, pinv), p),
                               fp2_mul(f[8], y1, p, r, pinv), p), f[9], p);
    fp2_t c0 = fp2_add(fp2_add(fp2_add(fp2_add(fp2_mul(f[10], y4, p, r, pinv), fp2_mul(f[11], y3, p, r, pinv), p),
                                       fp2_mul(f[12], y2, p, r, pinv), p),
                               fp2_mul(f[13], y1, p, r, pinv), p), f[14], p);
    return count_cubic_at(c3, c2, c1, c0, pd);
}


/* ============================================================
 * AVX-512 SIMD inner loop (16 y0 values in parallel).
 * Differences from quartic_u8.c:
 *   - fp_inv gather uses stride 2 (uint16_t) and a 0xFFFF mask.
 *   - cubic gather extracts a 2-bit value at the right slot inside the
 *     fetched 32-bit word via vpsrlvd + AND 0x3.
 *   - No fp2_inv table; always compute on the fly.
 * ============================================================ */

#if SIMD512_AVX512
#include "quartic_simd.h"

typedef struct {
    simd_base_t base;        /* shared SIMD context (must be first) */
    __m512i mask_low16;
    __m512i mask_2bits;      /* 0x3, used both for index lookup and cubic-value extraction */
    uint16_t *fp_inv_table;
    uint8_t  *cubic_table;
} simd_ctx_u16_t;

static inline simd_ctx_u16_t make_simd_ctx_u16(prime_data_u16_t *pd) {
    simd_ctx_u16_t c;
    c.base.p_vec       = _mm512_set1_epi32((int32_t)pd->p);
    c.base.r_vec       = _mm512_set1_epi32((int32_t)pd->r);
    c.base.pinv32_vec  = _mm512_set1_epi32((int32_t)pd->pinv32);
    c.base.zero_vec    = _mm512_setzero_si512();
    c.base.mask_hi32x64= _mm512_set1_epi64((int64_t)0xFFFFFFFF00000000ULL);
    c.mask_low16       = _mm512_set1_epi32(0xFFFF);
    c.mask_2bits       = _mm512_set1_epi32(0x3);
    c.fp_inv_table     = pd->fp_inv;
    c.cubic_table      = pd->cubic;
    return c;
}

static uint32_t count_at_y0_simd16(uint16_t f[15],
                                    __m512i y_a_in, uint32_t y_b_const,
                                    __mmask16 pad_mask,
                                    simd_ctx_u16_t *c, prime_data_u16_t *pd) {
    vfp2_t y  = {y_a_in, _mm512_set1_epi32((int32_t)y_b_const)};
    vfp2_t y2 = vfp2_mul(y,  y, &c->base);
    vfp2_t y3 = vfp2_mul(y2, y, &c->base);
    vfp2_t y4 = vfp2_mul(y3, y, &c->base);

    /* c3 = f[1]*y + f[2] */
    vfp2_t c3 = vfp2_smul(y, _mm512_set1_epi32(f[1]), &c->base);
    c3.a = _mm512_add_epi32(c3.a, _mm512_set1_epi32(f[2]));
    {
        __mmask16 m = _mm512_cmpge_epu32_mask(c3.a, c->base.p_vec);
        c3.a = _mm512_mask_sub_epi32(c3.a, m, c3.a, c->base.p_vec);
    }

    /* c2 = f[3]*y^2 + f[4]*y + f[5] */
    vfp2_t c2  = vfp2_smul(y2, _mm512_set1_epi32(f[3]), &c->base);
    vfp2_t tmp = vfp2_smul(y,  _mm512_set1_epi32(f[4]), &c->base);
    c2 = vfp2_add(c2, tmp, &c->base);
    c2.a = _mm512_add_epi32(c2.a, _mm512_set1_epi32(f[5]));
    {
        __mmask16 m = _mm512_cmpge_epu32_mask(c2.a, c->base.p_vec);
        c2.a = _mm512_mask_sub_epi32(c2.a, m, c2.a, c->base.p_vec);
    }

    /* c1 = f[6]*y^3 + f[7]*y^2 + f[8]*y + f[9] */
    vfp2_t c1 = vfp2_smul(y3, _mm512_set1_epi32(f[6]), &c->base);
    tmp = vfp2_smul(y2, _mm512_set1_epi32(f[7]), &c->base); c1 = vfp2_add(c1, tmp, &c->base);
    tmp = vfp2_smul(y,  _mm512_set1_epi32(f[8]), &c->base); c1 = vfp2_add(c1, tmp, &c->base);
    c1.a = _mm512_add_epi32(c1.a, _mm512_set1_epi32(f[9]));
    {
        __mmask16 m = _mm512_cmpge_epu32_mask(c1.a, c->base.p_vec);
        c1.a = _mm512_mask_sub_epi32(c1.a, m, c1.a, c->base.p_vec);
    }

    /* c0 = f[10]*y^4 + f[11]*y^3 + f[12]*y^2 + f[13]*y + f[14] */
    vfp2_t c0 = vfp2_smul(y4, _mm512_set1_epi32(f[10]), &c->base);
    tmp = vfp2_smul(y3, _mm512_set1_epi32(f[11]), &c->base); c0 = vfp2_add(c0, tmp, &c->base);
    tmp = vfp2_smul(y2, _mm512_set1_epi32(f[12]), &c->base); c0 = vfp2_add(c0, tmp, &c->base);
    tmp = vfp2_smul(y,  _mm512_set1_epi32(f[13]), &c->base); c0 = vfp2_add(c0, tmp, &c->base);
    c0.a = _mm512_add_epi32(c0.a, _mm512_set1_epi32(f[14]));
    {
        __mmask16 m = _mm512_cmpge_epu32_mask(c0.a, c->base.p_vec);
        c0.a = _mm512_mask_sub_epi32(c0.a, m, c0.a, c->base.p_vec);
    }

    /* A_t = 3*c1*c3 - c2^2 */
    vfp2_t c1c3 = vfp2_mul(c1, c3, &c->base);
    vfp2_t three_c1c3 = vfp2_smul(c1c3, _mm512_set1_epi32(3), &c->base);
    vfp2_t c2sq = vfp2_mul(c2, c2, &c->base);
    vfp2_t A_t  = vfp2_sub(three_c1c3, c2sq, &c->base);

    /* B_t = -c2^3 - 3*c2*A_t + 27*c0*c3^2. */
    vfp2_t c2cu = vfp2_mul(c2sq, c2, &c->base);
    vfp2_t c2_At = vfp2_mul(c2, A_t, &c->base);
    vfp2_t three_c2_At = vfp2_smul(c2_At, _mm512_set1_epi32(3), &c->base);
    vfp2_t c3sq = vfp2_mul(c3, c3, &c->base);
    vfp2_t c0c3sq = vfp2_mul(c0, c3sq, &c->base);
    vfp2_t s27_c0c3sq = vfp2_smul(c0c3sq, _mm512_set1_epi32(27), &c->base);
    vfp2_t B_t = vfp2_sub(vfp2_sub(s27_c0c3sq, three_c2_At, &c->base), c2cu, &c->base);

    /* Special-case masks. Each lane is special if c3, A_t, or B_t is zero. */
    __mmask16 ze_c3 = _mm512_kand(_mm512_cmpeq_epi32_mask(c3.a, c->base.zero_vec),
                                  _mm512_cmpeq_epi32_mask(c3.b, c->base.zero_vec));
    __mmask16 ze_A  = _mm512_kand(_mm512_cmpeq_epi32_mask(A_t.a, c->base.zero_vec),
                                  _mm512_cmpeq_epi32_mask(A_t.b, c->base.zero_vec));
    __mmask16 ze_B  = _mm512_kand(_mm512_cmpeq_epi32_mask(B_t.a, c->base.zero_vec),
                                  _mm512_cmpeq_epi32_mask(B_t.b, c->base.zero_vec));
    __mmask16 special = _mm512_kor(_mm512_kor(ze_c3, ze_A), ze_B);
    __mmask16 fast_lanes = _mm512_kandn(special, pad_mask);

    /* gamma = B^2 / (27 A^3) */
    vfp2_t A_sq = vfp2_mul(A_t, A_t, &c->base);
    vfp2_t A_cu = vfp2_mul(A_sq, A_t, &c->base);
    vfp2_t s27Ac = vfp2_smul(A_cu, _mm512_set1_epi32(27), &c->base);

    /* On-the-fly Fp^2 inverse: N = a^2 - r*b^2 in Fp, di = fp_inv[N],
     * result = (a*di, -b*di).  fp_inv is uint16_t, so gather with stride 2. */
    __m512i ds_a    = _mm512_mullo_epi32(s27Ac.a, s27Ac.a);
    __m512i ds_b    = _mm512_mullo_epi32(s27Ac.b, s27Ac.b);
    __m512i ds_br   = _mm512_mullo_epi32(ds_b, c->base.r_vec);
    __m512i ds_a_r  = vmod_p(ds_a,  &c->base);
    __m512i ds_br_r = vmod_p(ds_br, &c->base);
    __m512i denom_pre = _mm512_sub_epi32(_mm512_add_epi32(ds_a_r, c->base.p_vec), ds_br_r);
    {
        __mmask16 mm = _mm512_cmpge_epu32_mask(denom_pre, c->base.p_vec);
        denom_pre = _mm512_mask_sub_epi32(denom_pre, mm, denom_pre, c->base.p_vec);
    }
    __m512i di = _mm512_i32gather_epi32(denom_pre, c->fp_inv_table, 2);
    di = _mm512_and_si512(di, c->mask_low16);
    __m512i neg_b = _mm512_sub_epi32(c->base.p_vec, s27Ac.b);
    {
        __mmask16 zb = _mm512_cmpeq_epi32_mask(s27Ac.b, c->base.zero_vec);
        neg_b = _mm512_mask_blend_epi32(zb, neg_b, c->base.zero_vec);
    }
    vfp2_t denom_inv = {
        vmod_p(_mm512_mullo_epi32(s27Ac.a, di), &c->base),
        vmod_p(_mm512_mullo_epi32(neg_b,   di), &c->base)
    };

    /* gamma = B_t^2 * denom_inv */
    vfp2_t B_sq   = vfp2_mul(B_t, B_t, &c->base);
    vfp2_t gamma  = vfp2_mul(B_sq, denom_inv, &c->base);

    /* Lookup cubic[gamma_idx]: 2-bit packed.
     *   byte_offset = gamma_idx >> 2
     *   bit_offset  = (gamma_idx & 3) << 1
     *   gather 32-bit word at byte_offset, shift right by bit_offset, mask 0x3.
     */
    __m512i gamma_idx = _mm512_add_epi32(_mm512_mullo_epi32(gamma.a, c->base.p_vec), gamma.b);
    __m512i byte_offs = _mm512_srli_epi32(gamma_idx, 2);
    __m512i bit_offs  = _mm512_slli_epi32(_mm512_and_si512(gamma_idx, c->mask_2bits), 1);
    __m512i raw       = _mm512_i32gather_epi32(byte_offs, c->cubic_table, 1);
    __m512i shifted   = _mm512_srlv_epi32(raw, bit_offs);
    __m512i counts    = _mm512_and_si512(shifted, c->mask_2bits);
    counts = _mm512_maskz_mov_epi32(fast_lanes, counts);
    uint32_t sum = (uint32_t)_mm512_reduce_add_epi32(counts);

    /* Scalar fallback for special lanes (c3, A_t, or B_t zero). */
    __mmask16 to_scalar = pad_mask & special;
    if (to_scalar) {
        uint32_t y_a_arr[16];
        _mm512_storeu_si512((__m512i *)y_a_arr, y_a_in);
        for (int lane = 0; lane < 16; lane++) {
            if ((to_scalar >> lane) & 1) {
                fp2_t y_scalar = {(uint16_t)y_a_arr[lane], (uint16_t)y_b_const};
                sum += count_at_y0_fp(f, y_scalar, pd);
            }
        }
    }
    return sum;
}

static uint32_t count_affine_simd(uint16_t f[15], prime_data_u16_t *pd) {
    uint32_t p = pd->p;
    simd_ctx_u16_t c = make_simd_ctx_u16(pd);
    uint32_t affine = 0;

    /* y0 = b for b in [0, p) : scalar (only p iterations) */
    for (uint32_t b = 0; b < p; b++)
        affine += count_at_y0_fp(f, (fp2_t){(uint16_t)b, 0}, pd);

    /* y0 = b + a*omega for a in [1, (p-1)/2], b in [0, p) : SIMD batched by 16 in b */
    __m512i offsets = _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    for (uint32_t a = 1; a <= (p - 1) / 2; a++) {
        for (uint32_t b_base = 0; b_base < p; b_base += 16) {
            uint32_t lanes = (b_base + 16 <= p) ? 16 : (p - b_base);
            __mmask16 pad_mask = (lanes == 16) ? (__mmask16)0xFFFF
                                               : (__mmask16)((1u << lanes) - 1);
            __m512i y_a = _mm512_add_epi32(_mm512_set1_epi32((int32_t)b_base), offsets);
            affine += 2 * count_at_y0_simd16(f, y_a, a, pad_mask, &c, pd);
        }
    }
    return affine;
}

/* ============================================================
 * SIMD-8 batched frob_test (Phase 5c)
 *
 * 8-lane 64-bit SIMD version of the scalar poly3_sq / poly3_mul_by_x /
 * frob_test routines.  Each of 8 lanes carries its own (A, B) pair through
 * the same Frobenius exponentiation (exponent p, identical for all lanes).
 * Squaring uses the same lazy-reduction formula as the scalar code; the
 * Barrett reduction is emulated via four 32x32->64 vpmuludq's (no IFMA
 * needed, so this works on Zen 3 / Skylake-X as well as Zen 4/5/Icelake).
 *
 * Provides: frob_test_batch8_A1 (A=1 path), frob_test_batch8_Afixed
 * (A broadcast, B varies).  Both are wired into the cubic-table build loop in
 * prime_data_*_init.
 * ============================================================ */

#if SIMD512_AVX512

/* SIMD Barrett: input a < 2^54 per lane, returns 8 lanes of (a mod p).
 * Splits 64x64 multiply into four 32x32 vpmuludq's.  Single correction. */
static inline __m512i b64_red_simd8(__m512i a, __m512i pinv, __m512i p_vec) {
    __m512i mask32 = _mm512_set1_epi64((int64_t)0xFFFFFFFFULL);
    __m512i alo = _mm512_and_si512(a, mask32);
    __m512i ahi = _mm512_srli_epi64(a, 32);
    __m512i plo = _mm512_and_si512(pinv, mask32);
    __m512i phi = _mm512_srli_epi64(pinv, 32);
    __m512i t0  = _mm512_mul_epu32(alo, plo);
    __m512i t1  = _mm512_mul_epu32(alo, phi);
    __m512i t2  = _mm512_mul_epu32(ahi, plo);
    __m512i t3  = _mm512_mul_epu32(ahi, phi);
    __m512i t0_hi = _mm512_srli_epi64(t0, 32);
    __m512i t1_lo = _mm512_and_si512(t1, mask32);
    __m512i t1_hi = _mm512_srli_epi64(t1, 32);
    __m512i t2_lo = _mm512_and_si512(t2, mask32);
    __m512i t2_hi = _mm512_srli_epi64(t2, 32);
    __m512i mid_lo   = _mm512_add_epi64(_mm512_add_epi64(t1_lo, t2_lo), t0_hi);
    __m512i mid_carry= _mm512_srli_epi64(mid_lo, 32);
    __m512i mid_hi   = _mm512_add_epi64(_mm512_add_epi64(t1_hi, t2_hi), mid_carry);
    __m512i q = _mm512_add_epi64(t3, mid_hi);
    __m512i qp = _mm512_mullo_epi64(q, p_vec);
    __m512i r  = _mm512_sub_epi64(a, qp);
    __mmask8 m = _mm512_cmpge_epu64_mask(r, p_vec);
    r = _mm512_mask_sub_epi64(r, m, r, p_vec);
    return r;
}

/* Helper: subtract two reduced (< p) values mod p.  Returns (a - b) mod p. */
static inline __m512i fp_sub_simd8(__m512i a, __m512i b, __m512i p_v) {
    __m512i diff = _mm512_add_epi64(_mm512_sub_epi64(a, b), p_v);
    __mmask8 ge  = _mm512_cmpge_epu64_mask(diff, p_v);
    return _mm512_mask_sub_epi64(diff, ge, diff, p_v);
}

/* Helper: negate a reduced (< p) value mod p.  Returns (-a) mod p. */
static inline __m512i fp_neg_simd8(__m512i a, __m512i p_v) {
    __m512i zero = _mm512_setzero_si512();
    __mmask8 nz  = _mm512_cmpneq_epu64_mask(a, zero);
    return _mm512_mask_sub_epi64(zero, nz, p_v, a);
}

/* Internal squaring kernel: computes u^2 mod (x^3 + Ax + B) coefficient-by-
 * coefficient.  A0/A1 are passed as separate __m512i so the same code can be
 * specialized: A=1 callers pass A0=ones, A1=zero. */
static inline void poly3_sq_mod_f_simd8_kernel(
    __m512i *g0a, __m512i *g0b, __m512i *g1a, __m512i *g1b, __m512i *g2a, __m512i *g2b,
    __m512i A0, __m512i A1, __m512i B0, __m512i B1,
    __m512i r_v, __m512i Kp_off, __m512i pinv, __m512i p_v)
{
    __m512i u00 = *g0a, u01 = *g0b;
    __m512i u10 = *g1a, u11 = *g1b;
    __m512i u20 = *g2a, u21 = *g2b;

    /* 21 unreduced two-way products. */
    __m512i s00 = _mm512_mullo_epi64(u00, u00);
    __m512i s01 = _mm512_mullo_epi64(u01, u01);
    __m512i s10 = _mm512_mullo_epi64(u10, u10);
    __m512i s11 = _mm512_mullo_epi64(u11, u11);
    __m512i s20 = _mm512_mullo_epi64(u20, u20);
    __m512i s21 = _mm512_mullo_epi64(u21, u21);
    __m512i s_0001 = _mm512_mullo_epi64(u00, u01);
    __m512i s_1011 = _mm512_mullo_epi64(u10, u11);
    __m512i s_2021 = _mm512_mullo_epi64(u20, u21);
    __m512i s_0010 = _mm512_mullo_epi64(u00, u10);
    __m512i s_0011 = _mm512_mullo_epi64(u00, u11);
    __m512i s_0110 = _mm512_mullo_epi64(u01, u10);
    __m512i s_0111 = _mm512_mullo_epi64(u01, u11);
    __m512i s_0020 = _mm512_mullo_epi64(u00, u20);
    __m512i s_0021 = _mm512_mullo_epi64(u00, u21);
    __m512i s_0120 = _mm512_mullo_epi64(u01, u20);
    __m512i s_0121 = _mm512_mullo_epi64(u01, u21);
    __m512i s_1020 = _mm512_mullo_epi64(u10, u20);
    __m512i s_1021 = _mm512_mullo_epi64(u10, u21);
    __m512i s_1120 = _mm512_mullo_epi64(u11, u20);
    __m512i s_1121 = _mm512_mullo_epi64(u11, u21);

    /* Shared r-prefactored quantities. */
    __m512i r_s01   = _mm512_mullo_epi64(r_v, s01);
    __m512i r_s11   = _mm512_mullo_epi64(r_v, s11);
    __m512i r_s21   = _mm512_mullo_epi64(r_v, s21);
    __m512i r_s0111 = _mm512_mullo_epi64(r_v, s_0111);
    __m512i r_s0121 = _mm512_mullo_epi64(r_v, s_0121);
    __m512i r_s1121 = _mm512_mullo_epi64(r_v, s_1121);
    __m512i r_s1021 = _mm512_mullo_epi64(r_v, s_1021);
    __m512i r_s1120 = _mm512_mullo_epi64(r_v, s_1120);
    __m512i r_s2021 = _mm512_mullo_epi64(r_v, s_2021);
    __m512i s20_r_s21 = _mm512_add_epi64(s20, r_s21);

    /* c00 = s00 + r*s01 - 2*(s_1020*B0 + r*s_1121*B0 + r*s_1021*B1 + r*s_1120*B1) */
    __m512i c00_pos = _mm512_add_epi64(s00, r_s01);
    __m512i c00_neg = _mm512_slli_epi64(
        _mm512_add_epi64(_mm512_add_epi64(_mm512_mullo_epi64(s_1020, B0),
                                          _mm512_mullo_epi64(r_s1121, B0)),
                         _mm512_add_epi64(_mm512_mullo_epi64(r_s1021, B1),
                                          _mm512_mullo_epi64(r_s1120, B1))), 1);
    __m512i c00 = _mm512_sub_epi64(_mm512_add_epi64(c00_pos, Kp_off), c00_neg);

    /* c01 = 2*s_0001 - 2*(s_1020*B1 + r*s_1121*B1 + s_1021*B0 + s_1120*B0) */
    __m512i c01_pos = _mm512_slli_epi64(s_0001, 1);
    __m512i c01_neg = _mm512_slli_epi64(
        _mm512_add_epi64(_mm512_add_epi64(_mm512_mullo_epi64(s_1020, B1),
                                          _mm512_mullo_epi64(r_s1121, B1)),
                         _mm512_add_epi64(_mm512_mullo_epi64(s_1021, B0),
                                          _mm512_mullo_epi64(s_1120, B0))), 1);
    __m512i c01 = _mm512_sub_epi64(_mm512_add_epi64(c01_pos, Kp_off), c01_neg);

    /* c10 = 2*(s_0010 + r*s_0111) - 2*(s_1020*A0 + r*s_1121*A0 + r*s_1021*A1 + r*s_1120*A1)
     *      - (s20+r*s21)*B0 - 2*r*s_2021*B1 */
    __m512i c10_pos = _mm512_slli_epi64(_mm512_add_epi64(s_0010, r_s0111), 1);
    __m512i c10_n_A = _mm512_slli_epi64(
        _mm512_add_epi64(_mm512_add_epi64(_mm512_mullo_epi64(s_1020, A0),
                                          _mm512_mullo_epi64(r_s1121, A0)),
                         _mm512_add_epi64(_mm512_mullo_epi64(r_s1021, A1),
                                          _mm512_mullo_epi64(r_s1120, A1))), 1);
    __m512i c10_n_B = _mm512_add_epi64(_mm512_mullo_epi64(s20_r_s21, B0),
                                       _mm512_slli_epi64(_mm512_mullo_epi64(r_s2021, B1), 1));
    __m512i c10_neg = _mm512_add_epi64(c10_n_A, c10_n_B);
    __m512i c10 = _mm512_sub_epi64(_mm512_add_epi64(c10_pos, Kp_off), c10_neg);

    /* c11 = 2*(s_0011 + s_0110) - 2*(s_1020*A1 + r*s_1121*A1 + s_1021*A0 + s_1120*A0)
     *      - (s20+r*s21)*B1 - 2*s_2021*B0 */
    __m512i c11_pos = _mm512_slli_epi64(_mm512_add_epi64(s_0011, s_0110), 1);
    __m512i c11_n_A = _mm512_slli_epi64(
        _mm512_add_epi64(_mm512_add_epi64(_mm512_mullo_epi64(s_1020, A1),
                                          _mm512_mullo_epi64(r_s1121, A1)),
                         _mm512_add_epi64(_mm512_mullo_epi64(s_1021, A0),
                                          _mm512_mullo_epi64(s_1120, A0))), 1);
    __m512i c11_n_B = _mm512_add_epi64(_mm512_mullo_epi64(s20_r_s21, B1),
                                       _mm512_slli_epi64(_mm512_mullo_epi64(s_2021, B0), 1));
    __m512i c11_neg = _mm512_add_epi64(c11_n_A, c11_n_B);
    __m512i c11 = _mm512_sub_epi64(_mm512_add_epi64(c11_pos, Kp_off), c11_neg);

    /* c20 = 2*(s_0020 + r*s_0121) + s10 + r*s11 - (s20+r*s21)*A0 - 2*r*s_2021*A1 */
    __m512i c20_pos = _mm512_add_epi64(_mm512_slli_epi64(_mm512_add_epi64(s_0020, r_s0121), 1),
                                        _mm512_add_epi64(s10, r_s11));
    __m512i c20_neg = _mm512_add_epi64(_mm512_mullo_epi64(s20_r_s21, A0),
                                        _mm512_slli_epi64(_mm512_mullo_epi64(r_s2021, A1), 1));
    __m512i c20 = _mm512_sub_epi64(_mm512_add_epi64(c20_pos, Kp_off), c20_neg);

    /* c21 = 2*(s_0021 + s_0120 + s_1011) - (s20+r*s21)*A1 - 2*s_2021*A0 */
    __m512i c21_pos = _mm512_slli_epi64(_mm512_add_epi64(_mm512_add_epi64(s_0021, s_0120), s_1011), 1);
    __m512i c21_neg = _mm512_add_epi64(_mm512_mullo_epi64(s20_r_s21, A1),
                                        _mm512_slli_epi64(_mm512_mullo_epi64(s_2021, A0), 1));
    __m512i c21 = _mm512_sub_epi64(_mm512_add_epi64(c21_pos, Kp_off), c21_neg);

    *g0a = b64_red_simd8(c00, pinv, p_v);
    *g0b = b64_red_simd8(c01, pinv, p_v);
    *g1a = b64_red_simd8(c10, pinv, p_v);
    *g1b = b64_red_simd8(c11, pinv, p_v);
    *g2a = b64_red_simd8(c20, pinv, p_v);
    *g2b = b64_red_simd8(c21, pinv, p_v);
}

/* SIMD mul-by-x: g = g*x mod (x^3 + Ax + B), all 8 lanes. */
static inline void poly3_mul_by_x_mod_f_simd8_kernel(
    __m512i *g0a, __m512i *g0b, __m512i *g1a, __m512i *g1b, __m512i *g2a, __m512i *g2b,
    __m512i A0, __m512i A1, __m512i B0, __m512i B1,
    __m512i r_v, __m512i pinv, __m512i p_v)
{
    __m512i u00 = *g0a, u01 = *g0b;
    __m512i u10 = *g1a, u11 = *g1b;
    __m512i u20 = *g2a, u21 = *g2b;

    /* c2B = u2 * B (Fp^2 mul) */
    __m512i c2B_a = b64_red_simd8(
        _mm512_add_epi64(_mm512_mullo_epi64(u20, B0),
                         _mm512_mullo_epi64(_mm512_mullo_epi64(r_v, u21), B1)),
        pinv, p_v);
    __m512i c2B_b = b64_red_simd8(
        _mm512_add_epi64(_mm512_mullo_epi64(u20, B1),
                         _mm512_mullo_epi64(u21, B0)),
        pinv, p_v);

    /* c2A = u2 * A */
    __m512i c2A_a = b64_red_simd8(
        _mm512_add_epi64(_mm512_mullo_epi64(u20, A0),
                         _mm512_mullo_epi64(_mm512_mullo_epi64(r_v, u21), A1)),
        pinv, p_v);
    __m512i c2A_b = b64_red_simd8(
        _mm512_add_epi64(_mm512_mullo_epi64(u20, A1),
                         _mm512_mullo_epi64(u21, A0)),
        pinv, p_v);

    *g0a = fp_neg_simd8(c2B_a, p_v);
    *g0b = fp_neg_simd8(c2B_b, p_v);
    *g1a = fp_sub_simd8(u00, c2A_a, p_v);
    *g1b = fp_sub_simd8(u01, c2A_b, p_v);
    *g2a = u10;
    *g2b = u11;
}

/* Internal: run the post-loop check for 8 lanes — compute conj_g(g), check == x.
 * Inputs: g (per-lane x^p), A0..B1, pinv/p_v/r_v/Kp_off.  Returns 8-bit pass mask. */
static inline uint8_t frob_test_finish_simd8(
    __m512i g0a, __m512i g0b, __m512i g1a, __m512i g1b, __m512i g2a, __m512i g2b,
    __m512i A0, __m512i A1, __m512i B0, __m512i B1,
    __m512i r_v, __m512i Kp_off, __m512i pinv, __m512i p_v)
{
    __m512i cg0a = g0a, cg1a = g1a, cg2a = g2a;
    __m512i cg0b = fp_neg_simd8(g0b, p_v);
    __m512i cg1b = fp_neg_simd8(g1b, p_v);
    __m512i cg2b = fp_neg_simd8(g2b, p_v);

    /* g_sq = g^2 mod f */
    __m512i sq0a = g0a, sq0b = g0b, sq1a = g1a, sq1b = g1b, sq2a = g2a, sq2b = g2b;
    poly3_sq_mod_f_simd8_kernel(&sq0a, &sq0b, &sq1a, &sq1b, &sq2a, &sq2b,
                                A0, A1, B0, B1, r_v, Kp_off, pinv, p_v);

    /* fp2_mul macro: result (RA, RB) = (CA + CB*w)(DA + DB*w) */
    #define FP2MUL_LOCAL(RA, RB, CA, CB, DA, DB) do { \
        __m512i _ac = _mm512_mullo_epi64((CA), (DA)); \
        __m512i _bd = _mm512_mullo_epi64((CB), (DB)); \
        __m512i _rbd= _mm512_mullo_epi64(r_v, _bd); \
        (RA) = b64_red_simd8(_mm512_add_epi64(_ac, _rbd), pinv, p_v); \
        __m512i _ad = _mm512_mullo_epi64((CA), (DB)); \
        __m512i _bc = _mm512_mullo_epi64((CB), (DA)); \
        (RB) = b64_red_simd8(_mm512_add_epi64(_ad, _bc), pinv, p_v); \
    } while (0)

    __m512i m1_a, m1_b, m2_a, m2_b;

    /* r0 = cg0 + cg1*g.c[0] + cg2*sq.c[0] */
    FP2MUL_LOCAL(m1_a, m1_b, cg1a, cg1b, g0a, g0b);
    FP2MUL_LOCAL(m2_a, m2_b, cg2a, cg2b, sq0a, sq0b);
    __m512i r0a = _mm512_add_epi64(cg0a, _mm512_add_epi64(m1_a, m2_a));
    __m512i r0b = _mm512_add_epi64(cg0b, _mm512_add_epi64(m1_b, m2_b));
    /* sum of 3 reduced values < 3p; up to 2 corrections. */
    { __mmask8 m;
      m = _mm512_cmpge_epu64_mask(r0a, p_v); r0a = _mm512_mask_sub_epi64(r0a, m, r0a, p_v);
      m = _mm512_cmpge_epu64_mask(r0a, p_v); r0a = _mm512_mask_sub_epi64(r0a, m, r0a, p_v);
      m = _mm512_cmpge_epu64_mask(r0b, p_v); r0b = _mm512_mask_sub_epi64(r0b, m, r0b, p_v);
      m = _mm512_cmpge_epu64_mask(r0b, p_v); r0b = _mm512_mask_sub_epi64(r0b, m, r0b, p_v); }

    /* r1 = cg1*g.c[1] + cg2*sq.c[1] */
    FP2MUL_LOCAL(m1_a, m1_b, cg1a, cg1b, g1a, g1b);
    FP2MUL_LOCAL(m2_a, m2_b, cg2a, cg2b, sq1a, sq1b);
    __m512i r1a = _mm512_add_epi64(m1_a, m2_a);
    __m512i r1b = _mm512_add_epi64(m1_b, m2_b);
    { __mmask8 m;
      m = _mm512_cmpge_epu64_mask(r1a, p_v); r1a = _mm512_mask_sub_epi64(r1a, m, r1a, p_v);
      m = _mm512_cmpge_epu64_mask(r1b, p_v); r1b = _mm512_mask_sub_epi64(r1b, m, r1b, p_v); }

    /* r2 = cg1*g.c[2] + cg2*sq.c[2] */
    FP2MUL_LOCAL(m1_a, m1_b, cg1a, cg1b, g2a, g2b);
    FP2MUL_LOCAL(m2_a, m2_b, cg2a, cg2b, sq2a, sq2b);
    __m512i r2a = _mm512_add_epi64(m1_a, m2_a);
    __m512i r2b = _mm512_add_epi64(m1_b, m2_b);
    { __mmask8 m;
      m = _mm512_cmpge_epu64_mask(r2a, p_v); r2a = _mm512_mask_sub_epi64(r2a, m, r2a, p_v);
      m = _mm512_cmpge_epu64_mask(r2b, p_v); r2b = _mm512_mask_sub_epi64(r2b, m, r2b, p_v); }

    /* Final compare: r0=(0,0), r1=(1,0), r2=(0,0). */
    __m512i zero = _mm512_setzero_si512();
    __m512i one  = _mm512_set1_epi64(1);
    __mmask8 ok = _mm512_cmpeq_epu64_mask(r0a, zero)
                & _mm512_cmpeq_epu64_mask(r0b, zero)
                & _mm512_cmpeq_epu64_mask(r1a, one)
                & _mm512_cmpeq_epu64_mask(r1b, zero)
                & _mm512_cmpeq_epu64_mask(r2a, zero)
                & _mm512_cmpeq_epu64_mask(r2b, zero);
    return (uint8_t)ok;
    #undef FP2MUL_LOCAL
}

/* Batched frob_test for A = 1 (8 different B values). */
static uint8_t frob_test_batch8_A1(fp2_t B_arr[8], prime_data_u16_t *pd) {
    uint32_t p = pd->p;
    int64_t Bs0[8], Bs1[8];
    for (int i = 0; i < 8; i++) { Bs0[i] = (int64_t)B_arr[i].a; Bs1[i] = (int64_t)B_arr[i].b; }
    __m512i B0 = _mm512_loadu_si512((__m512i*)Bs0);
    __m512i B1 = _mm512_loadu_si512((__m512i*)Bs1);
    __m512i p_v = _mm512_set1_epi64((int64_t)p);
    __m512i r_v = _mm512_set1_epi64((int64_t)pd->r);
    __m512i pinv= _mm512_set1_epi64((int64_t)pd->pinv);
    __m512i Kp_off=_mm512_set1_epi64((int64_t)pd->Kp_off);
    __m512i A0 = _mm512_set1_epi64(1);
    __m512i A1 = _mm512_setzero_si512();

    __m512i g0a = _mm512_setzero_si512(), g0b = _mm512_setzero_si512();
    __m512i g1a = _mm512_set1_epi64(1),   g1b = _mm512_setzero_si512();
    __m512i g2a = _mm512_setzero_si512(), g2b = _mm512_setzero_si512();

    int top_bit = 31 - __builtin_clz(p);
    for (int b = top_bit - 1; b >= 0; b--) {
        poly3_sq_mod_f_simd8_kernel(&g0a, &g0b, &g1a, &g1b, &g2a, &g2b,
                                    A0, A1, B0, B1, r_v, Kp_off, pinv, p_v);
        if ((p >> b) & 1) {
            poly3_mul_by_x_mod_f_simd8_kernel(&g0a, &g0b, &g1a, &g1b, &g2a, &g2b,
                                               A0, A1, B0, B1, r_v, pinv, p_v);
        }
    }
    return frob_test_finish_simd8(g0a, g0b, g1a, g1b, g2a, g2b,
                                  A0, A1, B0, B1, r_v, Kp_off, pinv, p_v);
}

/* Batched frob_test with A fixed (broadcast), B varying. */
static uint8_t frob_test_batch8_Afixed(fp2_t A_fixed, fp2_t B_arr[8], prime_data_u16_t *pd) {
    uint32_t p = pd->p;
    int64_t Bs0[8], Bs1[8];
    for (int i = 0; i < 8; i++) { Bs0[i] = (int64_t)B_arr[i].a; Bs1[i] = (int64_t)B_arr[i].b; }
    __m512i B0 = _mm512_loadu_si512((__m512i*)Bs0);
    __m512i B1 = _mm512_loadu_si512((__m512i*)Bs1);
    __m512i p_v = _mm512_set1_epi64((int64_t)p);
    __m512i r_v = _mm512_set1_epi64((int64_t)pd->r);
    __m512i pinv= _mm512_set1_epi64((int64_t)pd->pinv);
    __m512i Kp_off=_mm512_set1_epi64((int64_t)pd->Kp_off);
    __m512i A0 = _mm512_set1_epi64((int64_t)A_fixed.a);
    __m512i A1 = _mm512_set1_epi64((int64_t)A_fixed.b);

    __m512i g0a = _mm512_setzero_si512(), g0b = _mm512_setzero_si512();
    __m512i g1a = _mm512_set1_epi64(1),   g1b = _mm512_setzero_si512();
    __m512i g2a = _mm512_setzero_si512(), g2b = _mm512_setzero_si512();

    int top_bit = 31 - __builtin_clz(p);
    for (int b = top_bit - 1; b >= 0; b--) {
        poly3_sq_mod_f_simd8_kernel(&g0a, &g0b, &g1a, &g1b, &g2a, &g2b,
                                    A0, A1, B0, B1, r_v, Kp_off, pinv, p_v);
        if ((p >> b) & 1) {
            poly3_mul_by_x_mod_f_simd8_kernel(&g0a, &g0b, &g1a, &g1b, &g2a, &g2b,
                                               A0, A1, B0, B1, r_v, pinv, p_v);
        }
    }
    return frob_test_finish_simd8(g0a, g0b, g1a, g1b, g2a, g2b,
                                  A0, A1, B0, B1, r_v, Kp_off, pinv, p_v);
}

#endif  /* SIMD512_AVX512 */
#endif  /* SIMD512_AVX512 */

/* ============================================================
 * Main paths
 * ============================================================ */

static uint32_t count_with_fp_transform(uint16_t f0[15], prime_data_u16_t *pd, uint32_t pt[3]) {
    uint32_t p = pd->p;
    uint32_t M[3][3];
    make_M_fp(M, pt, p);
    uint16_t fp[15];
    transform_f(fp, f0, M, p);
    assert(fp[0] == 0);

#if SIMD512_AVX512
    uint32_t affine = count_affine_simd(fp, pd);
#else
    uint32_t affine = 0;
    for (uint32_t b = 0; b < p; b++)
        affine += count_at_y0_fp(fp, (fp2_t){(uint16_t)b, 0}, pd);
    for (uint32_t a = 1; a <= (p - 1) / 2; a++)
        for (uint32_t b = 0; b < p; b++)
            affine += 2 * count_at_y0_fp(fp, (fp2_t){(uint16_t)b, (uint16_t)a}, pd);
#endif

    uint32_t line = count_cubic_at((fp2_t){fp[1],0}, (fp2_t){fp[3],0},
                                    (fp2_t){fp[6],0}, (fp2_t){fp[10],0}, pd);
    return affine + line + 1;
}

static uint32_t count_with_fp2_transform(uint16_t f0[15], prime_data_u16_t *pd, fp2_t pt[3]) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    fp2_t M[3][3];
    make_M_fp2(M, pt, p, r, pinv);
    fp2_t fp[15];
    transform_f_fp2(fp, f0, M, p, r, pinv);
    assert(fp2_is_zero(fp[0]));

    uint32_t affine = 0;
    for (uint32_t a = 0; a < p; a++)
        for (uint32_t b = 0; b < p; b++)
            affine += count_at_y0_fp2(fp, (fp2_t){(uint16_t)a, (uint16_t)b}, pd);

    uint32_t line = count_cubic_at(fp[1], fp[3], fp[6], fp[10], pd);
    return affine + line + 1;
}

/* p in {3,5} brute force */
static uint32_t count_brute_small(uint16_t coeffs[15], prime_data_u16_t *pd) {
    uint32_t p = pd->p, r = pd->r; uint64_t pinv = pd->pinv;
    uint16_t f[15];
    for (int i = 0; i < 15; i++) f[i] = coeffs[i] % p;
    fp2_t one = {1,0}, zero = {0,0};
    uint32_t cnt = 0;
    for (uint32_t ax = 0; ax < p; ax++)
        for (uint32_t bx = 0; bx < p; bx++) {
            fp2_t x = {(uint16_t)ax, (uint16_t)bx};
            for (uint32_t ay = 0; ay < p; ay++)
                for (uint32_t by = 0; by < p; by++) {
                    fp2_t y = {(uint16_t)ay, (uint16_t)by};
                    if (fp2_is_zero(eval_f_fp2(f, x, y, one, p, r, pinv))) cnt++;
                }
        }
    for (uint32_t ax = 0; ax < p; ax++)
        for (uint32_t bx = 0; bx < p; bx++) {
            fp2_t x = {(uint16_t)ax, (uint16_t)bx};
            if (fp2_is_zero(eval_f_fp2(f, x, one, zero, p, r, pinv))) cnt++;
        }
    if (f[0] == 0) cnt++;
    return cnt;
}

/* p = 2 brute force using F4 */
static uint8_t eval_f_f4(uint16_t f[15], uint8_t x, uint8_t y, uint8_t z) {
    uint8_t xp[5] = {1, x, F4_MUL[x][x], 0, 0};
    xp[3] = F4_MUL[xp[2]][x]; xp[4] = F4_MUL[xp[3]][x];
    uint8_t yp[5] = {1, y, F4_MUL[y][y], 0, 0};
    yp[3] = F4_MUL[yp[2]][y]; yp[4] = F4_MUL[yp[3]][y];
    uint8_t zp[5] = {1, z, F4_MUL[z][z], 0, 0};
    zp[3] = F4_MUL[zp[2]][z]; zp[4] = F4_MUL[zp[3]][z];
    uint8_t s = 0;
    for (int i = 0; i < 15; i++) {
        if (f[i] == 0) continue;
        uint8_t t = F4_MUL[xp[MON15[i][0]]][yp[MON15[i][1]]];
        t = F4_MUL[t][zp[MON15[i][2]]];
        s ^= t;
    }
    return s;
}

static uint32_t count_p2(uint16_t coeffs[15]) {
    uint16_t f[15];
    for (int i = 0; i < 15; i++) f[i] = coeffs[i] & 1;
    uint32_t cnt = 0;
    for (int x = 0; x < 4; x++)
        for (int y = 0; y < 4; y++)
            if (eval_f_f4(f, (uint16_t)x, (uint16_t)y, 1) == 0) cnt++;
    for (int x = 0; x < 4; x++)
        if (eval_f_f4(f, (uint16_t)x, 1, 0) == 0) cnt++;
    if (f[0] == 0) cnt++;
    return cnt;
}

/* ============================================================
 * Top-level dispatch
 * ============================================================ */

uint32_t count_quartic_fp2_u16(uint16_t coeffs[15], prime_data_u16_t *pd) {
    uint32_t p = pd->p;
    if (p == 2) return count_p2(coeffs);
    if (p == 3) return count_brute_small(coeffs, pd);

    uint16_t f[15];
    for (int i = 0; i < 15; i++) f[i] = coeffs[i] % p;

    uint32_t pt[3];
    if (find_fp_point(f, p, pt))
        return count_with_fp_transform(f, pd, pt);

    fp2_t pt2[3];
    if (find_fp2_point(f, pd, pt2))
        return count_with_fp2_transform(f, pd, pt2);

    /* No point at all (very rare; possible only for p in {7..31}). */
    return count_brute_small(coeffs, pd);
}

/* Force the Fp^2 path even when an Fp point exists. */
uint32_t count_quartic_force_fp2_u16(uint16_t coeffs[15], prime_data_u16_t *pd) {
    uint16_t f[15];
    for (int i = 0; i < 15; i++) f[i] = coeffs[i] % pd->p;
    fp2_t pt2[3];
    if (!find_fp2_point(f, pd, pt2)) return UINT32_MAX;
    return count_with_fp2_transform(f, pd, pt2);
}

/* ============================================================
 * Test harness
 * ============================================================ */

#ifdef QUARTIC_MAIN
typedef struct { uint32_t p; uint16_t c[15]; uint32_t expected; } test_t;

static test_t TESTS[] = {
    {7, {1,0,0,0,0,0,0,0,0,0,1,0,0,0,1}, 92},
    {7, {0,1,0,0,0,0,0,0,0,1,0,1,0,0,0}, 50},
    {11, {1,0,0,0,0,0,0,0,0,0,1,0,0,0,1}, 188},
    {11, {0,1,0,0,0,0,0,0,0,1,0,1,0,0,0}, 122},
    {13, {1,0,0,0,0,0,0,0,0,0,1,0,0,0,1}, 140},
    {13, {0,1,0,0,0,0,0,0,0,1,0,1,0,0,0}, 248},
    {7, {3,5,0,6,6,6,2,6,2,1,2,4,3,1,2}, 71},
    {11, {5,0,8,6,0,0,10,2,9,2,4,1,10,6,1}, 101},
    {13, {2,6,5,0,0,0,11,7,1,6,12,2,12,0,12}, 177},
    {17, {7,6,5,5,9,4,2,16,0,4,0,15,5,3,8}, 337},
    {19, {18,9,4,17,16,1,8,13,1,11,16,17,18,3,2}, 364},
    {23, {6,9,10,12,2,19,9,11,1,13,6,5,2,4,9}, 546},
};
static int NUM_TESTS = sizeof(TESTS) / sizeof(TESTS[0]);

int main(void) {
    int max_p = 0;
    for (int i = 0; i < NUM_TESTS; i++) if ((int)TESTS[i].p > max_p) max_p = TESTS[i].p;
    prime_data_u16_t *pds = calloc(max_p + 1, sizeof(prime_data_u16_t));
    int primes_used[256] = {0};
    for (int i = 0; i < NUM_TESTS; i++) primes_used[TESTS[i].p] = 1;
    primes_used[2] = primes_used[3] = primes_used[5] = 1;  /* for the p in {2,3,5} tests below */

    for (int p = 2; p <= max_p; p++)
        if (primes_used[p]) prime_data_u16_init(&pds[p], p);

    printf("=== Fp-transform tests, also verified against forced-Fp^2 path ===\n");
    int pass = 0, fail = 0;
    for (int i = 0; i < NUM_TESTS; i++) {
        uint32_t cnt = count_quartic_fp2_u16(TESTS[i].c, &pds[TESTS[i].p]);
        uint32_t cnt2 = count_quartic_force_fp2_u16(TESTS[i].c, &pds[TESTS[i].p]);
        int ok = (cnt == TESTS[i].expected) && (cnt2 == TESTS[i].expected);
        printf("  [%s] p=%2u  got=%4u  forced_fp2=%4u  expected=%4u\n",
               ok ? "OK  " : "FAIL", TESTS[i].p, cnt, cnt2, TESTS[i].expected);
        if (ok) pass++; else fail++;
    }
    printf("  %d/%d passed\n\n", pass, NUM_TESTS);

    /* p=2 sanity: x^4+y^4+z^4 over F2 collapses to x+y+z over F4 (Frob), so 5 pts. */
    printf("=== p=2 path (F4 brute force) ===\n");
    struct { uint16_t c[15]; uint32_t expected; char *name; } p2_tests[] = {
        {{1,0,0,0,0,0,0,0,0,0,1,0,0,0,1}, 5, "Fermat (collapses to plane x+y+z=0)"},
        {{0,1,0,0,0,0,0,0,0,1,0,1,0,0,0}, 5, "Klein quartic"},
    };
    for (size_t i = 0; i < sizeof(p2_tests)/sizeof(p2_tests[0]); i++) {
        uint32_t cnt = count_quartic_fp2_u16(p2_tests[i].c, &pds[2]);
        printf("  p=2  %s: got=%u expected=%u\n",
               p2_tests[i].name, cnt, p2_tests[i].expected);
    }

    /* p=3,5 sanity */
    printf("\n=== p in {3,5} brute-force path (vs forced-Fp^2 cubic-table) ===\n");
    /* Compare brute force (used by the dispatch) against the cubic-table path
       for a few curves at p=7 and check they all agree (they do, see Fp-transform tests).
       For p=3,5, we just print the counts for inspection. */
    struct { uint32_t p; uint16_t c[15]; } small[] = {
        {3, {1,0,0,0,0,0,0,0,0,0,1,0,0,0,1}},   /* x^4+y^4+z^4 over F3 */
        {3, {0,1,0,0,0,0,0,0,0,1,0,1,0,0,0}},   /* Klein over F3 */
        {5, {1,0,0,0,0,0,0,0,0,0,1,0,0,0,1}},   /* Fermat over F5 */
        {5, {0,1,0,0,0,0,0,0,0,1,0,1,0,0,0}},   /* Klein over F5 */
    };
    for (size_t i = 0; i < sizeof(small)/sizeof(small[0]); i++) {
        uint32_t cnt = count_quartic_fp2_u16(small[i].c, &pds[small[i].p]);
        printf("  p=%u  got=%u\n", small[i].p, cnt);
    }

    /* ============================================================
     * SIMD-8 batched frob_test self-test: verify SIMD == scalar
     * for many random (A, B) pairs across several primes.
     * ============================================================ */
#if SIMD512_AVX512
    printf("\n=== SIMD-8 batched frob_test cross-check ===\n");
    {
        uint32_t test_primes[] = {251, 521, 1031};
        int NTP = sizeof(test_primes)/sizeof(test_primes[0]);
        int NTRIALS = 64;  /* per prime, must be multiple of 8 */
        int total_compared = 0, total_mismatch = 0;

        srand(0xC0FFEEu);
        for (int pi = 0; pi < NTP; pi++) {
            uint32_t p = test_primes[pi];
            int local_compared = 0, local_mismatch = 0;
            prime_data_u16_t lpd = {0};
            lpd.p = p; lpd.p2 = p*p;
            lpd.r = find_qnr(p);
            lpd.pinv = b32_inv(p);
            lpd.pinv32 = (uint32_t)((((uint64_t)1) << 32) / p);
            lpd.Kp_off = 16ULL * p * p * p * p;

            /* --- A=1 batch test --- */
            fp2_t B_arr[8];
            for (int t = 0; t < NTRIALS; t += 8) {
                int scalar_pass[8];
                for (int i = 0; i < 8; i++) {
                    B_arr[i].a = (uint16_t)(rand() % p);
                    B_arr[i].b = (uint16_t)(rand() % p);
                    scalar_pass[i] = frob_test_A1(B_arr[i], &lpd);
                }
                uint8_t simd_mask = frob_test_batch8_A1(B_arr, &lpd);
                for (int i = 0; i < 8; i++) {
                    int simd_pass = (simd_mask >> i) & 1;
                    total_compared++; local_compared++;
                    if (simd_pass != scalar_pass[i]) {
                        total_mismatch++; local_mismatch++;
                        if (total_mismatch <= 4)
                            printf("  MISMATCH p=%u A=1 B=(%u,%u): scalar=%d simd=%d\n",
                                   p, B_arr[i].a, B_arr[i].b, scalar_pass[i], simd_pass);
                    }
                }
            }
            /* --- A=fixed (random) batch test --- */
            fp2_t A_fixed = {(uint16_t)(rand() % p), (uint16_t)(rand() % p)};
            for (int t = 0; t < NTRIALS; t += 8) {
                int scalar_pass[8];
                for (int i = 0; i < 8; i++) {
                    B_arr[i].a = (uint16_t)(rand() % p);
                    B_arr[i].b = (uint16_t)(rand() % p);
                    scalar_pass[i] = frob_test(A_fixed, B_arr[i], &lpd);
                }
                uint8_t simd_mask = frob_test_batch8_Afixed(A_fixed, B_arr, &lpd);
                for (int i = 0; i < 8; i++) {
                    int simd_pass = (simd_mask >> i) & 1;
                    total_compared++; local_compared++;
                    if (simd_pass != scalar_pass[i]) {
                        total_mismatch++; local_mismatch++;
                        if (total_mismatch <= 4)
                            printf("  MISMATCH p=%u A=(%u,%u) B=(%u,%u): scalar=%d simd=%d\n",
                                   p, A_fixed.a, A_fixed.b, B_arr[i].a, B_arr[i].b,
                                   scalar_pass[i], simd_pass);
                    }
                }
            }
            printf("  p=%-4u  %d trials, %d mismatches\n", p, local_compared, local_mismatch);
        }
        printf("  Total: %d/%d match (%d mismatches)\n",
               total_compared - total_mismatch, total_compared, total_mismatch);
        if (total_mismatch != 0) fail = 1;
    }
#endif

    for (int p = 2; p <= max_p; p++)
        if (primes_used[p]) prime_data_u16_free(&pds[p]);
    free(pds);
    return fail ? 1 : 0;
}
#endif
