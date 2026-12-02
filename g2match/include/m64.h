#pragma once

#include <assert.h>
#include <stdint.h>
#include "b32.h"
#include "cstd.h"

/*
    Copyright (c) 2017-2026 Andrew V. Sutherland
    See LICENSE file for license details.
*/

/*
    Implementation of 64-bit Montgomery modular arithmetic for prime moduli p < 2^63
    in which the residue class of an integer n modulo p is represented by the unique
    integer in [0,p-1] congruent to 2^64*n mod p. 

    Many operations only require the modulus p to be odd, but inv/sqrt/cbrt assume p is prime.
*/

#define SWAP(a,b)           do { typeof(a) _SWAP_TMP_ = a; a = b; b = _SWAP_TMP_; } while (0)

#define M64_STACK    4096    // number of uint64_t's we are happy to allocate on the stack

#define M64_BITS 64

// all 64-bit inputs are assumed to be in [0,p-1], where p is an odd integer in [3,2^63-1] (p need not be prime except for m64_inv_prime and sqrt/cbrt)

// computes -1/p mod 2^64 using 10-11 cycles at 3.3GHz
static inline uint64_t m64_pinv (uint64_t p)
{
    softassert (p&1 && !(p>>63));
    uint64_t t = (3*p)^12;                          // correct mod 2^4
    t *= 2+t*p; t *= 2+t*p; t *= 2+t*p;             // correct mod 2^8, 2^16, 2^32
    return t*(2+t*p);                               // correct mod 2^64
}

// returns R := 2^MM_BITS modulo p (R represents 1 in Montgomery rep) uses 9-10 cycles
static inline uint64_t m64_R_old (uint64_t p)
    { register uint64_t x = ((uint64_t)1<<(M64_BITS-1)) % p; x += x;  return x > p ? x-p : x; }

// returns R := 2^M64_BITS modulo p (R represents 1 in Montgomery rep), uses 4-5 cycles at 3.3GHz
static inline uint64_t m64_R (uint64_t p)
#ifdef VALGRIND
    { return m64_R_old (p); }           // Force compatibility with Valgrind in DEBUG
#else
{
    softassert (p&1 && p > 2 && !(p>>63));
    uint64_t R = fastfloorboundl(18446744073709551616.0L/(int64_t)p); // for 2 < p < 2^63 this computes floor(2^64/p) exactly WILL NOT WORK WITH VALGRIND
    softassert ((R*(-p))>>1 <= p);
    for ( R *= -p ; R >= p ; R -= p );  // Valgrind may well go into an infinite loop here
    return R;
}
#endif

// computes x/R mod p.  Provided x < p*2^M64_BITS the loop will execute at most once and the total cost is 5-6 cycles
// we allow x > p*R, but if x is much larger this may be very slow
static inline uint64_t m64_redc (uint128_t x, uint64_t p, uint64_t pinv) // pinv = -1/p mod 2^64
    { uint64_t r = ((uint128_t)((uint64_t)x*pinv) * p + x) >> M64_BITS; while ( r >= p ) r -= p;  return r; }

// computes (x*y)/R mod p (if x and y are in Montgomery rep, the output is x*y in Montgomery rep), uses around 6 cycles
static inline uint64_t m64_mul (uint64_t x, uint64_t y, uint64_t p, uint64_t pinv)
    { return m64_redc((uint128_t)x*y,p,pinv); }

// this is one clock cycle faster than m64_mul, but requires x*y < p^2, whereas m64_mul will handle x*y < 2^64*p
static inline uint64_t m64_mul_fast (uint64_t x, uint64_t y, uint64_t n, uint64_t ninv) {
  uint64_t res,q;
asm(
  "mulx %[y],%[x],%[res]\n\t"  // res:x = x*y
  "mulx %[ninv],%[x],%[q]\n\t" // x = ninvxy mod 2^64
  "mulx %[n],%[x],%[q]\n\t"    // q:x = k*n
  "sub %[q],%[res]\n\t"        // res = (xy - kn)/2^64
  "jnc 0f\n\t"
  "add %[n],%[res]\n\t"
  "0:\n"
  : [x] "+&d"(x), [res] "=r"(res), [q] "=r"(q)
  : [y] "r"(y), [n] "r"(n), [ninv] "r"(ninv)
  : "cc"
);
  return res;
}

// assumes x in [0,p-1], if x > p this will effectively loop forever!
static inline uint64_t m64_neg (uint64_t x, uint64_t p)
    { x = p-x;  while ( x >= p ) x -= p; return x; }

// assumes x,y in [0,p-1] (if not this may loop for a *very* long time)
static inline uint64_t m64_add (uint64_t x, uint64_t y, uint64_t p)
    { x += y;  while ( x >= p ) x -= p; return x; }

// computes (2*x*y)/R mod p
static inline uint64_t m64_dbl_mul (uint64_t x, uint64_t y, uint64_t p, uint64_t pinv)
    { return m64_redc(2*(uint128_t)x*y,p,pinv); }

// computes (x*x)/R mod p
static inline uint64_t m64_sqr (uint64_t x, uint64_t p, uint64_t pinv)
    { return m64_redc((uint128_t)x*x,p,pinv); }

static inline uint64_t m64_cube (uint64_t x, uint64_t p, uint64_t pinv)
    { return m64_mul(m64_sqr(x,p,pinv),x,p,pinv); }

// computes x*y mod p, under the assumption that y*R < 2^M64_BITS (NOT VERIFIED!)
// (it will still work whenever x*y*R < 2^(2*M64_BITS), but may be very slow)
// If x is in Montgomery rep (and y is not) the returned value will be xy in Montgomery rep
static inline uint64_t m64_mul_ui (uint64_t x, uint64_t y, uint64_t R, uint64_t p, uint64_t pinv)
    { return m64_redc((uint128_t)x*y*R,p,pinv); }

static inline uint64_t m64_mul_si (uint64_t x, int64_t y, uint64_t R, uint64_t p, uint64_t pinv)
    { return y < 0 ? m64_neg(m64_mul_ui(x,-y,R,p,pinv),p) : m64_mul_ui(x,y,R,p,pinv); }

static inline uint64_t m64_mod_ui (uint64_t x, uint64_t R, uint64_t p, uint64_t pinv)
    { return m64_redc ((uint128_t)x*R,p,pinv); }

// returns 1 if x is zero mod p and 0 otherwise
static inline uint64_t m64_iszero (uint64_t x, uint64_t R, uint64_t p, uint64_t pinv)
    { return m64_redc ((uint128_t)x,p,pinv) == p ? 1 : 0; }

// returns 1 if x is zero mod p and 0 otherwise
static inline int m64_iszero128 (int128_t x, uint64_t R2, uint64_t p, uint64_t pinv)
{
    uint128_t y = R2*(x>>64);
    uint64_t z = (uint64_t)x + (uint64_t)(((uint128_t)((uint64_t)y*pinv)*p + y) >> 64);
    z = ((uint128_t)(z*pinv) * p + z) >> 64;
    return z==p?1:0;
}

// requires (R^2 mod p)*x < R^2 (NOT VERIFIED!)
static inline int m64_iszero128s (int128_t x, uint64_t R2, uint64_t p, uint64_t pinv)
{
    uint64_t y = R2*(x>>64);
    uint64_t z = (uint64_t)x + (uint64_t)(((uint128_t)(y*pinv)*p + y) >> 64);
    z = ((uint128_t)(z*pinv) * p + z) >> 64;
    return z==p?1:0;
}


// computes x*y*z/R mod p under the assumption that x*y*z < p*2^M64_BITS (NOT VERIFIED!)
// (it will still work whenever x*y*R < 2^(2*M64_BITS), but may be very slow)
// If x and y are in Montgomery rep (and z is not) the returned value will be xyz in Montgomery rep
static inline uint64_t m64_mul_mul_ui (uint64_t x, uint64_t y, uint64_t z, uint64_t p, uint64_t pinv)
    { return m64_redc((uint128_t)x*y*z,p,pinv); }

static inline uint64_t m64_dbl (uint64_t x, uint64_t p)
    { x += x;  while ( x >= p ) x -= p; return x; }

static inline uint64_t m64_x3 (uint64_t x, uint64_t p)
    { x += x+x; while ( x >= p ) x -= p; return x; } 

static inline uint64_t m64_x4 (uint64_t x, uint64_t p)
    { x <<= 2;  while ( x >= p ) x -= p; return x; } 

// m64_inc(x) will enumerate all Montgomery reps mod p (but not in the usual order)
static inline uint64_t m64_inc (uint64_t x, uint64_t p)
    { x++;  while ( x >= p ) x -= p; return x; }

// m64_dec(x) will enumerate all Montgomery reps mod p, reversing the order of m64_inc
static inline uint64_t m64_dec (uint64_t x, uint64_t p)
    { return x?x-1:p-1; }

static inline uint64_t m64_div2 (uint64_t x, uint64_t p)
    { return (x+p*(x&1))>>1; }

// computes x+y*z, faster than m64_add(x,m64_mul(y,z,p,pinv),p)
static inline uint64_t m64_addmul (uint64_t x, uint64_t y, uint64_t z, uint64_t R, uint64_t p, uint64_t pinv)
    { return m64_redc((uint128_t)x*R+(uint128_t)y*z, p,pinv); }

// assumes x,y in [0,p-1]
static inline uint64_t m64_sub (uint64_t x, uint64_t y, uint64_t p)
    { int64_t u = x-y; while ( u < 0 ) u += p; return u; }

static inline uint64_t m64_one (uint64_t p) { return m64_R(p); }
static inline uint64_t m64_two (uint64_t R, uint64_t p) { R += R; while ( R >= p ) R -= p; return R; }
static inline uint64_t m64_three (uint64_t R, uint64_t p) { R += m64_two(R,p); while ( R >= p ) R -= p; return R; }
static inline uint64_t m64_negthree (uint64_t R, uint64_t p) { R += m64_two(R,p); while ( R >= p ) R -= p; return p-R; }
static inline uint64_t m64_four (uint64_t R, uint64_t p) { R = m64_two(R,p); return m64_add(R,R,p); }
static inline uint64_t m64_five (uint64_t R, uint64_t p) { return m64_add(m64_four(R,p),R,p); }
static inline uint64_t m64_half (uint64_t R, uint64_t p) { return m64_div2(R,p); }
static inline uint64_t m64_third (uint64_t R, uint64_t p) { uint64_t x = (R+(3-(R%3))*(p%3)*p)/3; while ( x >= p ) x-=p; return x; }
static inline uint64_t m64_negthird (uint64_t R, uint64_t p) { return m64_neg(m64_third(R,p),p); }
    
// Computes 2^64*n mod p (Montgomery rep of 64-bit n) for p > 2^32 given a (reasonably sharp) lower bound on floor(2^95/p)
// This takes about 16 cyclces at 3.3Ghz
static inline uint64_t m64_from_ui_bigp (uint64_t n, uint64_t p, uint64_t x)
{
    uint64_t y = ((uint128_t)n*x) >> 63;                                                                                    // lower bound on (2^32*n*x) >> 95
    uint64_t a = ((uint128_t)n << 32) - (uint128_t)y*p; softassert (a>>3 < p); while ( a >= p ) a-=p;                       // a = 2^32*n mod p
    y =  ((uint128_t)a*x) >> 63;  a = ((uint128_t)a << 32) - (uint128_t)y*p; softassert (a>>3 < p); while ( a >= p ) a-=p;  // a = 2^64*n mod p
    return (uint64_t)a;
}

// Computes 2^64*n mod p (Montgomery rep of 64-bit n) for p < 2^32 given a (reasonably sharp) lower bound on floor(2^95/p)
// This takes 15-20 cyclces at 3.3Ghz (usually 15, worst case is when p is close to 2^32 and/or n > 2^32)
static inline uint64_t m64_from_ui_smallp (uint64_t n, uint64_t p, uint64_t x)
    { softassert(!(p>>32)); return b32_red((uint64_t)b32_red((n>>32?b32_red(n,p,x):n)<<32,p,x)<<32,p,x); }


// Computes 2^64*n mod p (Montgomery rep of 64-bit n) without any precomputation
// This takes about 90 cyclces at 3.3Ghz (no longer used)
static inline uint64_t m64_from_ui_old (uint64_t n, uint64_t p)
    { return ((uint128_t)n<<64)%p; }

// Computes 2^64*n mod p (Montgomery rep of 64-bit n) without any precomputation
// This takes 16-20 cyclces at 3.3Ghz
static inline uint64_t m64_from_ui (uint64_t n, uint64_t p)
#ifdef DEBUG
    { return m64_from_ui_old (n, p); }  // make sure it works with Valgrind when debugging
#else
    { return p>>32 ? m64_from_ui_bigp(n,p,fastfloorboundl(39614081257132168794624491520.0L/(int64_t)p)) : m64_from_ui_smallp(n,p,b32_minv(p)); }
#endif

// computes 2^64*x mod p (the Montgomery representation of the integer x)
static inline uint64_t m64_from_si (int64_t x, uint64_t p)
    { return x < 0 ? m64_neg(m64_from_ui(-x,p),p) : m64_from_ui(x,p); }

// Given R=2^M64_BITS mod p (1 in Montgomery rep), computes R2=2^(2*M64_BITS) mod p (2^M64_BITS in Montgomery rep)
static inline uint64_t m64_R2 (uint64_t R, uint64_t p)
    { return m64_from_ui (R,p); }

// Given R2 = 2^128 mod p, computes 2^64*x mod p (the Montgomery representation of the integer x), faster than m64_from_ui once R2 is precomputed, only 6-8 cycles
static inline uint64_t m64_from_ui_R2 (uint64_t x, uint64_t R2, uint64_t p, uint64_t pinv)
    { return m64_mul (x,R2,p,pinv); }

// Given R2 = 2^128 mod p, computes 2^64*x mod p (the Montgomery representation of the integer x), slightly faster than m64_from_si
static inline uint64_t m64_from_si_R2 (int64_t x, uint64_t R2, uint64_t p, uint64_t pinv)
    { return x < 0 ? m64_neg(m64_from_ui_R2(-x,R2,p,pinv),p) : m64_from_ui_R2(x,R2,p,pinv); }

static inline uint64_t m64_mod_ui128 (uint128_t x, uint64_t R2, uint64_t p, uint64_t pinv)
    { return m64_redc((uint128_t)R2*m64_redc ((uint128_t)x,p,pinv), p, pinv); }

// given R2=R^2 mod p, computes R3=R^3 mod p (R3 represents R2 in Montgomery rep)
static inline uint64_t m64_R3 (uint64_t R2, uint64_t p, uint64_t pinv)
    { return m64_sqr (R2,p,pinv); }
 
// computes x/R mod p (the integer represented by x in Montgomery rep)
static inline uint64_t m64_to_ui (uint64_t x, uint64_t p, uint64_t pinv)
    { return m64_redc (x,p,pinv); }

// computes x/R mod p (the integer represented by x in Montgomery rep)
static inline int64_t m64_to_si (uint64_t x, uint64_t p, uint64_t pinv)
    { return (int64_t)m64_redc(x, p, pinv); }

// computes (x1*y1+x2*y2)/R mod p assuming a*b+c*d fits in 128 bits
static inline uint64_t m64_dot2 (uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2, uint64_t p, uint64_t pinv)
    { return m64_redc ((uint128_t)x1*y1+(uint128_t)x2*y2,p,pinv); }

// computes (x[0]*y[0] + x[1]*y[1] + ... + x[n-1]*y[n-1])/R mod p assuming there is no 128-bit overflow
static inline uint64_t m64_fastdot (uint64_t x[], uint64_t y[], int n, uint64_t p, uint64_t pinv)
{
    uint128_t z = 0; for ( int i = 0 ; i < n ; i++ ) z += (uint128_t)x[i]*y[i];
    return m64_redc (z,p,pinv);
}

// computes (x[0]*y[0] + x[1]*y[1] + ... + x[n-1]*y[n-1])/R mod p
static inline uint64_t m64_slowdot (uint64_t x[], uint64_t y[], int n, uint64_t R, uint64_t p, uint64_t pinv)
{
    uint128_t z = 0; for ( int i = 0 ; i < n ; i++ ) z = m64_addmul (z,x[i],y[i],R,p,pinv);
    return z;
}

static inline uint64_t m64_dot (uint64_t x[], uint64_t y[], int n, uint64_t p, uint64_t pinv)
{
    return ( (p>>50) || (n>>13) ) ? m64_slowdot (x,y,n,m64_R(p),p,pinv) : m64_fastdot (x,y,n,p,pinv);
}

// simple right-left binary exp is faster than left-right with 1-bit or 2-bit window
static inline uint64_t m64_exp (uint64_t x, uint64_t e, uint64_t p, uint64_t pinv)
{
    if (!e) return m64_R(p);
    for (;!(e&1);e>>=1) x = m64_sqr(x,p,pinv);
    uint64_t y = x;
    while (e>>=1) { x = m64_sqr(x,p,pinv); if ( (e&1) ) y = m64_mul(x,y,p,pinv); }
    return y;
}
static inline uint64_t m64_exp_ui (uint64_t x, uint64_t e, uint64_t p, uint64_t pinv) { return m64_exp(x,e,p,pinv); }

// left-right binary exp using 1-bit window, not currently used because right-left is slightly faster
static inline uint64_t m64_exp_w1 (uint64_t x, uint64_t e, uint64_t p, uint64_t pinv)
{
    if (!e) return m64_R(p);
    uint64_t m = 1UL<<ui_highbit(e);
    uint64_t y=x;
    while (m>>=1) { y = m64_sqr(y,p,pinv); if (e&m) y = m64_mul(x,y,p,pinv); }
    return y;
}


static inline uint64_t m64_exp_2k (uint64_t x, int k, uint64_t p, uint64_t pinv)
    {  while ( k-- ) x = m64_sqr (x, p, pinv); return x; }

// sets y[i] = x^(2^i) for 0 <= i <= e
static inline uint64_t *m64_pow_2k (uint64_t y[], uint64_t x, int k, uint64_t R, uint64_t p, uint64_t pinv)
    { y[0] = R; if (!k) return y; y[1] = x; for ( int i = 2 ; i <= k ; i++ ) { y[i] = m64_sqr(y[i-1],p,pinv); } return y; }

// given x=aR mod p computes R/a mod p (Montgomery inverse)
static inline uint64_t m64_inv_small (uint64_t r, uint64_t R2, uint64_t R3, uint64_t p, uint64_t pinv)
{
    uint64_t s, t, v;
    int k;
    
    // using __builtin_ctzl is slower for p < 256, but give almost a 50% speedup when p ~ 2^60

    assert (r); k = 0;
    while ( !(r&1) ) { r >>= 1; k++; }
    t = (p-r)>>1;  v = 1; s = 2; k++;
    while ( !(t&1) ) { t >>= 1; s <<= 1; k++; }
    for (;;) {
        if ( t > r ) {
            t = (t-r)>>1; v += s; s <<= 1; k++;
            while ( !(t&1) ) { t >>= 1; s <<= 1; k++; }
        } else {
            r = (r-t)>>1; s += v; v <<= 1; k++;
            if ( ! r ) break;
            while ( !(r&1) ) { r >>= 1; v <<= 1; k++; }
        }
    }
    while ( v >= p ) v -= p;
    v = p - v; // note that v is not zero
    // we could use a lookup table for this, but the improvment is minimal (typically under 1 nanosecond)
    if ( k <= M64_BITS ) { v = m64_redc((uint128_t)v*R3,p,pinv); k += M64_BITS; } else { v = m64_redc((uint128_t)v*R2,p,pinv); }
    return m64_redc((uint128_t)v*(((uint64_t)1)<<(2*M64_BITS-k)),p,pinv);
}

// given x=aR mod p computes R/a mod p (Montgomery inverse), slower than using exponetiation when p is prime
static inline uint64_t m64_inv_slow (uint64_t r, uint64_t R2, uint64_t R3, uint64_t p, uint64_t pinv)
{
    uint64_t s, t, v;
    int b,k;
    
    if ( p < 1787 ) return m64_inv_small(r,R2,R3,p,pinv);    // crossover is CPU dependent, this was tested on Intel Xeon E5/E7 v2 and v3
    
    assert (r);
    b = __builtin_ctzl(r); r >>= b;
    t = (p-r)>>1;  v = 1; s = 2; k = b+1;
    b = __builtin_ctzl(t); t >>= b; s <<= b; k+=b;
    do {
        if ( t > r ) {
            t = (t-r)>>1; v += s; s <<= 1; k++;
            b = __builtin_ctzl(t); t >>= b; s <<= b; k+=b;   // updating s and k twice is slightly faster
        } else {
            r = (r-t)>>1; s += v; v <<= 1; k++;
            if ( ! r ) break;
            b = __builtin_ctzl(r); r >>= b; v <<= b; k+=b;
        }
    } while ( r);
    while ( v >= p ) v -= p;
    v = p - v; // note that v is not zero
    // we could use a lookup table for this, but the improvment is minimal (typically under 1 nanosecond)
    if ( k <= M64_BITS ) { v = m64_redc((uint128_t)v*R3,p,pinv); k += M64_BITS; } else { v = m64_redc((uint128_t)v*R2,p,pinv); }
    return m64_redc((uint128_t)v*(((uint64_t)1)<<(2*M64_BITS-k)),p,pinv);
}

// here we assume that p is prime!
static inline uint64_t m64_inv (uint64_t r, uint64_t p, uint64_t pinv)
    { return m64_exp (r, p-2, p, pinv); }

static inline uint64_t m64_invprime (uint64_t r, uint64_t p, uint64_t pinv)
    { return m64_exp (r, p-2, p, pinv); }

// computes y[i] = m64_inv(x[i]) for i from 0 to n-1, y and x may coincide
static inline void m64_inv_array (uint64_t y[], uint64_t x[], int n, uint64_t p, uint64_t pinv)
{
    uint64_t c[M64_STACK];
    uint64_t u, v;
    int i;

    if ( n > M64_STACK ) {
        for ( i = 0 ; i+M64_STACK < n ; i += M64_STACK ) m64_inv_array(y+i,x+i,M64_STACK,p,pinv);
        y += i;  x += i;  n-= i;
    }
    if ( n <= 0 ) return;
    
    c[0] = x[0];
    for ( i = 1 ; i < n ; i++ ) c[i] = m64_mul (c[i-1],x[i],p,pinv);
    u = m64_inv (c[n-1],p,pinv);
    for ( i = n-1 ; i > 0 ; i-- ) { v = m64_mul (c[i-1],u,p,pinv); u = m64_mul (u,x[i],p,pinv); y[i] = v; } // set y[i] after reading x[i] in case x=y
    y[0] = u;
}

// given x[i] = x^(2^i) for i in [1..floor(log_2(e))] and e in [0,..2^64-1], computes x^e
static inline uint64_t m64_exp_pow (uint64_t x[], uint64_t e, uint64_t p, uint64_t pinv)
{
    uint64_t y;
    uint64_t m;
    
    switch (e) {
    case 0: return m64_R(p);
    case 1: return x[0];
    case 2: return x[1];
    case 3: return m64_mul(x[0],x[1],p,pinv);
    case 4: return x[2];
    case 5: return m64_mul(x[0],x[2],p,pinv);
    case 6: return m64_mul(x[1],x[2],p,pinv);
    case 7: return m64_mul(m64_mul(x[0],x[1],p,pinv),x[2],p,pinv);
    case 8: return x[3];
    case 9: return m64_mul(x[0],x[3],p,pinv);
    case 10: return m64_mul(x[1],x[3],p,pinv);
    }
    for ( m = 1 ; !(e&m) ; m <<= 1, x++ );
    y = *x++;
    for ( m <<= 1 ; m <= e ; m <<= 1, x++ ) if ( (e&m) ) y = m64_mul(y,*x,p,pinv);
    return y;
}
// computes the Legendre symbol (x/p), this is faster than using a GCD
static inline int m64_legendre (uint64_t x, uint64_t p, uint64_t pinv)
    { return x ? (m64_exp(x,(p+1)>>1,p,pinv) == x ? 1 : -1) : 0; }

static inline int m64_is_square (uint64_t x, uint64_t p, uint64_t pinv)
    { return m64_exp(x,(p+1)>>1,p,pinv) == x; }

// returns a nonsquare element of Fp^* (p is assumed to be prime)
static inline uint64_t m64_nr (uint64_t p)
{
    uint64_t one = m64_R(p);
    if ((p&3)==3) return p-one;
    uint64_t two = one+one; while (two >= p) two -= p;
    if ((p&7)==5) return two;
    uint64_t x = one+two; while (x >= p) x -= p;
    if ((p%3)==2) return p-x;
    x += two; while (x >= p) x -= p;
    if ((p%5)&2) return x;
    x += two; while (x >= p) x -= p;
    if (__builtin_popcount(p%7)>1 ) return p-x;
    for ( unsigned long x = 11 ; ; x += 2 ) if ( ui_legendre(x,p) < 0 ) return m64_from_ui(x,p);
}

// returns a generator of the 2-Sylow subgroup (deterministic if ui_nonresidue is)
static inline uint64_t m64_g2 (uint64_t p, uint64_t pinv)
    { return m64_exp (m64_nr(p), (p-1)>>ui_v2(p-1), p, pinv); }

// computes a nonresidue z, sets zr to z^(m+1)/2, returns z^m, a generator of the 2-Sylow
static inline uint64_t m64_g2_ext (uint64_t *z, uint64_t *r, uint64_t p, uint64_t pinv)
{
    uint64_t R = m64_R(p); *z = mod3(p)==2 ? m64_negthird(R,p) : m64_nr(p);
    if ( (p&3)==3 ) { *r = m64_exp(*z,(p+1)>>2,p,pinv); return p-R; }
    uint64_t b = m64_exp(*z,(((p-1)>>ui64_v2(p-1))-1)>>1,p,pinv);
    *r = m64_mul(*z,b,p,pinv);
    return m64_mul(b,*r,p,pinv);
}

// 8388619,8388637,8388617,8388881,8388833,8388673,8390273,8391937,8392193,8399873,8427521,8441857

// assumes p is an odd prime and a is reduced mod p, g should be a generate for the 2-Sylow returned by m64_g2, returns a squareroot of a or 0 if a is not square
static inline int m64_sqrt (uint64_t a, uint64_t g, uint64_t R, uint64_t p, uint64_t pinv)
{
    if ( (p&3)==3 ) {                               // handle easy case first, we can then assume 2-Sylow has order at least 4
        uint64_t b = m64_exp(a,(p+1)>>2,p,pinv);
        return m64_sqr(b,p,pinv) == a ? b : 0;
    }
    if (!a) return a;
    int e = ui64_v2(p-1);                               // p = 2^r*m+1
    uint64_t b = m64_exp(a,(((p-1)>>e)-1)>>1,p,pinv);   // b = a^((m-1)/2)
    uint64_t r = m64_mul(a,b,p,pinv);                   // r = a^((m+1)/2)
    b = m64_mul(b,r,p,pinv);                            // b = a^m, projection of a to 2-Sylow
    uint64_t nR = p-R;
    while ( b != R && b != nR ) {                       // Loop invariants: r^2=a*b, 2^2 <= |b| <= |g|=2^e
        uint64_t x = b; int d = 1;
        for ( ; d < e-1 && x != nR ; d++ ) x = m64_sqr(x,p,pinv); // e = log_2|b| in [2,e]
        if ( x != nR ) return 0;
        for ( e-- ; e > d ; e-- ) g = m64_sqr(g,p,pinv);
        r = m64_mul(r,g,p,pinv); g = m64_sqr(g,p,pinv); b = m64_mul(b,g,p,pinv);
    }
    if ( b != R ) { for ( ; e > 2 ; e-- ) { g = m64_sqr(g,p,pinv); } r = m64_mul(r,g,p,pinv); }
    softassert ( m64_sqr(x,p,pinv) == a );
    return r;
}


// computes *s = sqrt(a) and returns 1 if a is a square, otherwise computes *s = sqrt(az) and returns 0, where z,zr,g are as computed by m64_g2_ext
static inline int m64_sqrt_ext (uint64_t *s, uint64_t a, uint64_t zr, uint64_t g, uint64_t R, uint64_t p, uint64_t pinv)
{
    if ( (p&3)==3 ) {                               // handle easy case first, we can then assume 2-Sylow has order at least 4
        uint64_t b = m64_exp(a,(p+1)>>2,p,pinv);
        if ( m64_sqr(b,p,pinv) == a ) { *s = b; return 1; } else { *s = m64_mul(b,zr,p,pinv); return 0; }
    }
    if (!a) { *s=a; return 1; }
    int e = ui64_v2(p-1);                               // p = 2^r*m+1
    uint64_t b = m64_exp(a,(((p-1)>>e)-1)>>1,p,pinv);   // b = a^((m-1)/2)
    uint64_t r = m64_mul(a,b,p,pinv);                   // r = a^((m+1)/2)
    b = m64_mul(b,r,p,pinv);                            // b = a^m, projection of a to 2-Sylow
    uint64_t nR = p-R; int sqr = 1;
    while ( b != R && b != nR ) {                       // Loop invariants: r^2=a*b, 2^2 <= |b| <= |g|=2^e
        uint64_t x = b; int d = 1;
        for ( ; d < e-1 && x != nR ; d++ ) x = m64_sqr(x,p,pinv); // e = log_2|b| in [2,e]
        if ( x != nR ) { sqr=0; b = m64_mul(b,g,p,pinv); r = m64_mul(r,zr,p,pinv); continue; } // this can only happen the first time through
        for ( e-- ; e > d ; e-- ) g = m64_sqr(g,p,pinv);
        r = m64_mul(r,g,p,pinv); g = m64_sqr(g,p,pinv); b = m64_mul(b,g,p,pinv);
    }
    if ( b != R ) { for ( ; e > 2 ; e-- ) { g = m64_sqr(g,p,pinv); } r = m64_mul(r,g,p,pinv); }
    *s = r;
    return sqr;
}


// assumes p is an odd prime and a is reduced mod p, g should be a generate for the 2-Sylow returned by m64_g2, returns a squareroot of 1/a or 0 if a is not square
static inline int m64_invsqrt (uint64_t a, uint64_t g, uint64_t R, uint64_t p, uint64_t pinv)
{
    softassert(a);
    if ( (p&3)==3 ) {                                   // handle easy case first, we can then assume 2-Sylow has order at least 4
        uint64_t x = m64_exp(a,(p-3)>>2,p,pinv);
        return m64_mul(m64_sqr(x,p,pinv),a,p,pinv) == R ? x : 0;
    }
    int e = ui64_v2(p-1);                               // p = 2^e*m+1
    uint64_t r = m64_exp (a,(((p-1)>>e)-1)>>1,p,pinv);  // r = a^((m-1)/2)
    uint64_t b = m64_mul(a,m64_sqr(r,p,pinv),p,pinv);   // b = a^m, projection of a to 2-Sylow
    uint64_t nR = p-R;
    while ( b != R && b != nR ) {                       // Loop invariants: r^2*a=b, 2^2 <= |b| <= |g|=2^e
        uint64_t x = b; int d = 1;
        for ( ; d < e-1 && x != nR ; d++ ) x = m64_sqr(x,p,pinv);
        if ( x != nR ) return 0;
        for ( e-- ; e > d ; e-- ) g = m64_sqr(g,p,pinv);
        r = m64_mul(r,g,p,pinv); g = m64_sqr(g,p,pinv); b = m64_mul(b,g,p,pinv);
    }
    if ( b != R ) { for ( ; e > 2 ; e-- ) { g = m64_sqr(g,p,pinv); } r = m64_mul(r,g,p,pinv); }
    softassert ( m64_mul(a,m64_sqr(r,p,pinv),p,pinv) == R );
    return r;
}

static inline int m64_invsqrt_2sylow (uint64_t a, uint64_t g, uint64_t R, uint64_t p, uint64_t pinv)
{
    softassert(a);
    int e = ui64_v2(p-1);                               // p = 2^e*m+1
    uint64_t nR = p-R, b = a, r = R;
    while ( b != R && b != nR ) {                       // Loop invariants: r^2*a=b, 2^2 <= |b| <= |g|=2^e
        uint64_t x = b; int d = 1;
        for ( ; d < e-1 && x != nR ; d++ ) x = m64_sqr(x,p,pinv);
        if ( x != nR ) return 0;
        for ( e-- ; e > d ; e-- ) g = m64_sqr(g,p,pinv);
        r = m64_mul(r,g,p,pinv); g = m64_sqr(g,p,pinv); b = m64_mul(b,g,p,pinv);
    }
    if ( b != R ) { for ( ; e > 2 ; e-- ) { g = m64_sqr(g,p,pinv); } r = m64_mul(r,g,p,pinv); }
    softassert ( m64_mul(a,m64_sqr(r,p,pinv),p,pinv) == R );
    return r;
}

// computes x[0]^2-s*x[1]^2, norm of x in Fp[t]/(t^2-s)
static inline uint64_t m64_norm_d2 (uint64_t x[2], uint64_t s, uint64_t p, uint64_t pinv)
    { return m64_dot2(x[0],x[0],m64_sqr(x[1],p,pinv),m64_neg(s,p),p,pinv); }

static inline uint64_t m64_mnorm_d2 (uint64_t x, uint64_t s, uint64_t R, uint64_t p, uint64_t pinv)
    { return m64_addmul(m64_neg(s,p),x,x,R,p,pinv); }

// computes 2*x[0] = trace(x[1]*t+x[0]) in Fp[t]/(t^2-s), which does not depend on s
static inline uint64_t m64_trace_d2 (uint64_t x[2], uint64_t p)
    { return m64_dbl(x[0],p); }

// computes y[1]*t+y[0] = Frob(x[1]*t+x[0]) = (x[1]*t+x[0])^p = -x[1]*t+x[0] in Fp[t]/(t^2-s), which doesn't depend on s
static inline uint64_t *m64_frob_d2 (uint64_t y[2], uint64_t x[2], uint64_t p)
    { y[1] = m64_neg(x[1],p); y[0] = x[0]; return y; }

// computes y[1]*t+y[0] = (x[1]*t+x[0])^2 mod (t^2-s)
static inline uint64_t *m64_sqr_d2 (uint64_t y[2], uint64_t x[2], uint64_t s, uint64_t p, uint64_t pinv)
    { uint64_t w = m64_sqr(x[1],p,pinv); y[1] = m64_dbl_mul(x[0],x[1],p,pinv); y[0] = m64_dot2(x[0],x[0],s,w,p,pinv); return y; }

// computes z[1]*t+z[0] = (x[1]*t+x[0])*(y[1]*t+y[0]) mod (t^2-s)
static inline uint64_t *m64_mul_d2 (uint64_t z[2], uint64_t x[2], uint64_t y[2], uint64_t s, uint64_t p, uint64_t pinv)
    { uint64_t w = m64_mul(x[1],y[1],p,pinv); z[1] = m64_dot2(x[0],y[1],x[1],y[0],p,pinv); z[0] = m64_dot2(x[0],y[0],s,w,p,pinv); return z;}

// computes z[1]*t+z[0] = x*(y[1]*t+y[0])
static inline uint64_t *m64_smul_d2 (uint64_t z[2], uint64_t x, uint64_t y[2], uint64_t p, uint64_t pinv)
    { z[0] = m64_mul(x,y[0],p,pinv); z[1] = m64_mul(x,y[1],p,pinv); return z;}

// computes z[1]*t+z[0] = (t+x)*(y[1]*t+y[0]) mod (t^2-s)
static inline uint64_t *m64_mmul_d2 (uint64_t z[2], uint64_t x, uint64_t y[2], uint64_t s, uint64_t R, uint64_t p, uint64_t pinv)
    { uint64_t w = m64_addmul(y[0],y[1],x,R,p,pinv); z[0] = m64_dot2(x,y[0],y[1],s,p,pinv); z[1] = w; return z; }

// computes y[1]*t_y[0] = 1/(x[1]*t+x[0]) in Fp[t]/(t^2-s) as frob(x)/norm(x)
static inline uint64_t *m64_inv_d2 (uint64_t y[2], uint64_t x[2], uint64_t s, uint64_t p, uint64_t pinv)
    { uint64_t w = m64_inv(m64_norm_d2(x,s,p,pinv),p,pinv); m64_frob_d2(y,x,p); return m64_smul_d2(y,w,y,p,pinv); }

// computes y[1]*t_y[0] = 1/(t+x) in Fp[t]/(t^2-s)
static inline uint64_t *m64_minv_d2 (uint64_t y[2], uint64_t x, uint64_t s, uint64_t R, uint64_t p, uint64_t pinv)
    { uint64_t w = m64_inv(m64_addmul(m64_neg(s,p),x,x,R,p,pinv),p,pinv); y[0] = m64_mul(x,w,p,pinv); y[1] = m64_neg(w,p); return y; }

// computes y[1]*t+y[0] = (x[1]*t+x[0])^3 mod (t^2-s)
static inline uint64_t *m64_cube_d2 (uint64_t y[2], uint64_t x[2], uint64_t s, uint64_t p, uint64_t pinv)
    { uint64_t z[2]; m64_sqr_d2(z,x,s,p,pinv); return m64_mul_d2(y,z,x,s,p,pinv); } // this is faster than trying to unravel it

// computes y[1]*z + y[0] = (x[1]*z+x[0])^n mod (z^2-s) using left-right binary exp
static inline uint64_t *m64_exp_d2 (uint64_t y[2], uint64_t x[2], uint64_t n, uint64_t s, uint64_t p, uint64_t pinv)
{
    uint64_t z[2];

    if (!n) { y[0]=m64_R(p); y[1] = 0; return y; }
    uint64_t m = 1UL<<ui_highbit(n);
    z[0]=x[0], z[1]=x[1];
    while (m>>=1) { m64_sqr_d2 (z,z,s,p,pinv); if (n&m) m64_mul_d2 (z,z,x,s,p,pinv); }
    y[0] = z[0]; y[1] = z[1];
    return y;
}

// computes y[1]*z + y[0] = (z+x)^n mod (z^2-s) using left-right binary exp
static inline uint64_t *m64_mexp_d2 (uint64_t y[2], uint64_t x, uint64_t n, uint64_t s, uint64_t R, uint64_t p, uint64_t pinv)
{
    if (!n) { y[0]=R; y[1] = 0; return y; }
    uint64_t m = 1UL<<ui_highbit(n);
    y[0]=x; y[1]=R;
    while (m>>=1) { m64_sqr_d2(y,y,s,p,pinv); if (n&m) m64_mmul_d2(y,x,y,s,R,p,pinv); }
    return y;
}

// computes a random generator of the 3-sylow subgroup of Fp2^* of order 3^e, where p = 3^e*m+/-1 with m prime to 3 and d = 3^(e-1) = (p+/-1)/3
// for p = 3 sets f = 1 (so (a^f)^3 = a for any a in Fp), and *g=*e=0, d=1, m=1, e=1
// for p = 1 mod 3 sets z to primitive cuberoot of unity and f = (3-(m%3)m-2)/3 where p = 3^e*m+1 (so (a^f)^3*a^2 = a^m or (a^m)^2 is in the 3-Sylow, for any a in Fp*)
// for p = 2 mod 3 sets z to z[0]=-1/2, z[1]=1/2 (so z=-1/2+sqrt(-3)/2, and g=g[0]+g[1]*sqrt(-3) if z and g are not null, and sets f to (2*p-1)/3 so (a^f)^3 = a for any a in Fp
//     does not set x3 to (-1/3)^((p-3)/4) if p = 3 mod 4 or to (-1/3)^(m2-1)/2 if p = 1 mod 4, where p=2^e2*m2+1 with m2 odd, used to convert g3,z3 to other reps of Fp^2
// we have f < m iff p = 1 mod 3, f > m iff p = 2 mod 3, f=m iff p = 3
static inline void m64_g3 (uint64_t g3[2], uint64_t z3[2], int *e3, uint64_t *m3, uint64_t *f3, uint64_t *t3, uint64_t p, uint64_t pinv)
{
    uint64_t R = m64_R(p);
    if (p==3) { *g3 = *z3 = 0; *e3 = 1; *m3 = *f3 = R; if(t3) *t3 = 0; return; }
    if (t3) *t3 = m64_negthird(R,p);
    *m3 = (p-1)/3;
    if ( 3*(*m3)+1 != p ) {
        *f3 = 2*(*m3)+1; (*m3)++;
        // if (x3) { int m = (p&3)==3 ? (p-3)>>2 : (((p-1)>>ui_v2(p-1))-1)/2; *x3 = m64_exp(m64_negthird(R,p),m,p,pinv); }
        for ( *e3 = 1 ; !mod3(*m3) ; (*e3)++, (*m3)/= 3 );
        if (!g3||!z3) return;
        z3[1] = m64_half(R,p); z3[0] = m64_neg(z3[1],p);
        if ( *e3 == 1 ) { g3[0] = z3[0]; g3[1] = z3[1]; return; }
        uint64_t s = m64_negthree(R,p);
        uint64_t b[2];                                      // find a non-cube a=x+sqrt(-3) by checking that a^(dm) is not in Fp
        for ( uint64_t x = R ;; x=m64_add(x,R,p) ) {
            m64_mexp_d2(b,x,*m3,s,R,p,pinv);
            g3[0] = b[0]; g3[1] = b[1]; for ( int d=1 ; d < *e3 ; d++ ) m64_cube_d2(g3,g3,s,p,pinv);
            if (g3[1]) break;
        }
        m64_inv_d2(g3,b,s,p,pinv);                          // g = 1/b =a^(-m)
        m64_mul_d2(g3,g3,m64_frob_d2(b,b,p),s,p,pinv);      // g = a^(-m)*b^p = a^(-m)*a^mp = a^((p-1)m) is in the 3-sylow and not a cube, so a generator
    } else {
        for ( *e3 = 1 ; !((*m3)%3) ; (*e3)++, (*m3)/= 3 );
        *f3 = ((3-((*m3)%3))*(*m3)-2)/3; // if (x3) *x3 = 0;
        if ( *e3 == 1 && (p&3)==3 ) { *g3 = *z3 = m64_div2(m64_sub(m64_exp(m64_negthree(R,p),(p+1)>>2,p,pinv),R,p),p); return; }
        for( int r = 2 ;; r++ ) {
            uint64_t z = m64_exp(r,*m3,p,pinv);
            if ( z == R ) continue;
            uint64_t y = m64_cube(z,p,pinv), x = z;
            int d = 1;
            for ( d = 1 ; y != R ; d++ ) { x = y; y = m64_cube(y,p,pinv); }
            if ( d == *e3 ) { *g3 = z; *z3 = x; return; }
        }
    }
}

// Given a and g,e,f computed by m64_g3, returns a cuberoot of a modulo an odd prime p=3^e*m+1, or 0 if a is not a cube
static inline uint64_t m64_cbrt (uint64_t a, uint64_t g, int e, uint64_t f, uint64_t R, uint64_t p, uint64_t pinv)
{
    if ( mod3(p)!=1) return m64_exp (a,f,p,pinv);
    uint64_t r = m64_exp(a,f,p,pinv);                                   // r^3 = a^m * a^(-2) or (a^m)^2 * a^(-2)
    uint64_t b = m64_mul(m64_sqr(a,p,pinv),m64_cube(r,p,pinv),p,pinv);  // b = a^2*r^3 = a^m or (a^m)^2 is in the 3-Sylow
    r = m64_mul(r,a,p,pinv);                                            // r^3 = a*b
    for (;;) {                                                          // Loop invariants: r^3=a*b, |b| <= |g|=3^e
        if ( b == R ) return r;
        uint64_t x = b; int d = 0;
        for ( ; d < e-1 && x != R ; d++ ) x = m64_cube(x,p,pinv);
        if ( x != R ) return 0;
        for ( ; e > d+1 ; e-- ) g = m64_cube(g,p,pinv);
        r = m64_mul(r,g,p,pinv);
        b = m64_mul(b,m64_cube(g,p,pinv),p,pinv); // we are likely to recompute this cube of g, but it's not worth trying to avoid it
    }
}

// expects to be run from a cold start, calls m64_g3 if p=1 mod 3
static inline int m64_cbrts (uint64_t r[3], uint64_t a, uint64_t p, uint64_t pinv)
{
    if (!a) { r[0]=0; return 1; }
    if (p==3) { r[0]=a; return 1; }
    if (mod3(p)==2) { r[0] = m64_exp(a,(2*p-1)/3,p,pinv); return 1; }
    uint64_t g3[2],z3[2],m3,f3,t3;
    int e3;
    m64_g3(g3,z3,&e3,&m3,&f3,&t3,p,pinv);
    r[0] = m64_cbrt(a,g3[0],e3,f3,m64_R(p),p,pinv); if (!r[0]) return 0;
    r[1] = m64_mul(r[0],z3[0],p,pinv); r[2] = m64_mul(r[1],z3[0],p,pinv); 
    return 3;
}

static inline int m64_is_cube (uint64_t a, int e, uint64_t f, uint64_t R, uint64_t p, uint64_t pinv)
{
    if ( !a || mod3(p)!=1 ) return 1;
    uint64_t r = m64_exp(a,f,p,pinv);                                   // r^3 = a^m * a^(-2) or (a^m)^2 * a^(-2)
    uint64_t b = m64_mul(m64_sqr(a,p,pinv),m64_cube(r,p,pinv),p,pinv);  // b = a^2*r^3 = a^m or (a^m)^2 is in the 3-Sylow
    while (--e ) b = m64_cube(b,p,pinv);
    return ( b == R );
}

// Given a and g,e,f computed by m64_g3, returns a cuberoot of 1/a modulo an odd prime p=3^e*m+1, or 0 if a is not a cube
static inline uint64_t m64_invcbrt (uint64_t a, uint64_t g, int e, uint64_t f, uint64_t R, uint64_t p, uint64_t pinv)
{
    softassert(a);
    if ( mod3(p)!=1 ) return p==3 ? a : m64_exp (a,(f-1)/2,p,pinv);
    uint64_t r = m64_exp (a,f,p,pinv);                                  // r^3 = a^m * a^(-2) or (a^m)^2 * a^(-2)
    uint64_t b = m64_mul(m64_sqr(a,p,pinv),m64_cube(r,p,pinv),p,pinv);  // b = a^2*r^3 = a^m or (a^m)^2 is in the 3-Sylow
    for (;;) {                                                          // Loop invariants: r^3*a^2=b, |b| <= |g|=3^e
        if ( b == R ) return m64_mul(m64_sqr(r,p,pinv),a,p,pinv);     // (r^2*a)^3 = r^6*a^3 = b/a = 1/a if b=1
        uint64_t x = b; int d = 0;
        for ( ; d < e-1 && x != R ; d++ ) x = m64_cube(x,p,pinv);
        if ( x != R ) return 0;
        for ( ; e > d+1 ; e-- ) g = m64_cube(g,p,pinv);
        r = m64_mul(r,g,p,pinv);
        b = m64_mul(b,m64_cube(g,p,pinv),p,pinv); // we are likely to recompute this cube of g, but it's not worth trying to avoid it
    }
}

// Given a in the 3-sylow and g,e computed by m64_g3, returns a cuberoot of 1/a, or 0 if a is not a cube in the 3-Sylow
static inline uint64_t m64_invcbrt_3sylow (uint64_t a, uint64_t g, int e, uint64_t R, uint64_t p, uint64_t pinv)
{
    softassert(a);
    uint64_t r = R, b = a;
    for (;;) {                                                          // Loop invariants: r^3*a=b, |b| <= |g|=3^e
        if ( b == R ) return r;
        uint64_t x = b; int d = 0;
        for ( ; d < e-1 && x != R ; d++ ) x = m64_cube(x,p,pinv);
        if ( x != R ) return 0;
        for ( ; e > d+1 ; e-- ) g = m64_cube(g,p,pinv);
        r = m64_mul(r,g,p,pinv);
        b = m64_mul(b,m64_cube(g,p,pinv),p,pinv); // we are likely to recompute this cube of g, but it's not worth trying to avoid it
    }
}

// Sets rr to cuberoots of a modulo the odd prime p < 2^63 and returns the number of cube roots
// Only intended for oneshot use, tries to avoid computing a generator of the 3-sylow when possible
static inline int m64_cbrt_oneshot (uint64_t rr[3], uint64_t a, uint64_t p, uint64_t pinv)
{
    if ( p <= 3 || !a ) { rr[0] = a; return 1; }
    uint64_t m = (p-1)/3;
    if ( 3*m+1 != p ) { rr[0] = m64_exp (a,2*m+1,p,pinv); return 1; }
    int e = 1; for ( e = 1 ; mod3(m) == 0 ; e++, m/= 3 );
    uint64_t r = m64_exp (a,((3-mod3(m))*m-2)/3,p,pinv);                // r = a^((3-(m%3))m-2)/3), r^3 = a^m * a^(-2) or a^(2m) * a^(-2)
    uint64_t b = m64_mul(m64_sqr(a,p,pinv),m64_cube(r,p,pinv),p,pinv);  // b = a^m or a^(2m)=(a^m)^2 is in the 3-Sylow
    r = m64_mul (r,a,p,pinv);                                           // r^3 = b * a, we just need to multiply r by b^(-1/3)
    uint64_t R = m64_R(p);
    // we have a 2/3 chance of b having maximal order (hence no cube root of b), so check this first
    uint64_t x; for ( int i = 1 ; i < e ; i++ ) x = m64_cube(x,p,pinv); if ( x != R ) return 0;
    uint64_t g,z,f;
    m64_g3(&g,&z,&e,&m,&f,0,p,pinv);
    m64_mul(r,m64_invcbrt_3sylow(b,g,e,R,p,pinv),p,pinv);
    rr[0] = r; rr[1] = m64_mul(r,z,p,pinv); rr[2] = m64_mul(r,z,p,pinv);
    return 3;
}

/*
// Recursive discrete log algorithm - not currently used as it is  slower than m64_sqrt for p < 2^64
// Given a and b in the 2 Sylow subgroup, returns a nonnegative integer k < 2^e s.t. _a^k = b, or -1 if no such k exists
static inline int64_t m64_dlog2 (uint64_t a, uint64_t b, int e, uint64_t p, uint64_t pinv)
{
    uint64_t R = m64_R(p);
    if ( b == R ) return 0;
    if ( p-b == R ) return (1<<(e-1));
    if ( e < 2 ) return -1;
    if ( e == 2 ) return a == b ? 1 : ( m64_mul (a,b,p,pinv) == R ? 3 : -1);
    // write 2^e = 2^e1*2^e0 with e0>=e1
    int e1 = e>>1, e0 = e-e1;
    // compute a1=a^(2^e1), b1=b^(2^e1)
    uint64_t a1 = a, b1 = b; 
    for ( int i = 0 ; i < e1 ; i++ ) { a1 = m64_sqr(a1,p,pinv);  b1 = m64_sqr(b1,p,pinv); }
    int64_t x0 = m64_dlog2 (a1, b1, e0, p, pinv);
    if ( x0 < 0 ) return -1;
    // compute a0=a^(2^e0), b0 = b/a^x0 = b*a^(2^e-x0)
    uint64_t a0 = ( e0 == e1 ? a1 : m64_sqr(a1,p,pinv));
    uint64_t b0 = m64_mul(b, m64_exp (a, ((int64_t)1<<e)-x0, p, pinv), p, pinv);
    int64_t x1 = m64_dlog2 (a0, b0 , e1, p, pinv);
    if ( x1 < 0 ) return -1;
    return (x1<<e0) + x0;
}
*/

static inline uint64_t *m64_invcbrt_3sylow_d2(uint64_t y[2], uint64_t a[2], uint64_t s, uint64_t g3[2], int e, uint64_t R, uint64_t p, uint64_t pinv)
{
    uint64_t b[2]={a[0],a[1]}, g[2]={g3[0],g3[1]}, r[2] = {R,0};
    for (;;) {                                                          // Loop invariants: r^3*a=b, |b| <= |g|=3^e
        if ( b[0]==R && !b[1] ) { y[0] = r[0], y[1] = r[1]; return y; }
        uint64_t x[2]={b[0],b[1]}; int d = 0;
        for ( ; d < e-1 && (x[1] || x[0] != R) ; d++ ) m64_cube_d2(x,x,s,p,pinv);
        if ( x[1] || x[0] != R ) return 0;
        for ( ; e > d+1 ; e-- ) m64_cube_d2(g,g,s,p,pinv);
        uint64_t c[2]; m64_mul_d2(c,m64_cube_d2(x,r,s,p,pinv),a,s,p,pinv); assert(c[0]==b[0] && c[1]==b[1]);
        m64_mul_d2(r,r,g,s,p,pinv);
        m64_mul_d2(b,b,m64_cube_d2(x,g,s,p,pinv),s,p,pinv);
        m64_mul_d2(c,m64_cube_d2(x,r,s,p,pinv),a,s,p,pinv); assert(c[0]==b[0] && c[1]==b[1]);
    }
}

// Computes the traces of the cube roots of t+x mod (t^2-s), given g,z,e,m computed by m64_g3 and t = -1/3.  Returns 0 if t+x is not a cube.
// Note that g3 and z3 li in Fp when p=1 mod 3 but in Fp^2 = Fp[x]/(x^2+3) when p=2 mod 3, which may require conversion when s!=-3
static inline int m64_mcbrt_traces_d2 (uint64_t r[3], uint64_t x, uint64_t s, uint64_t g[2], uint64_t z[2], int e, uint64_t m, uint64_t t, uint64_t g2, uint64_t R, uint64_t p, uint64_t pinv)
{
    uint64_t b[2],y[2];
    // in comments below we use a to denote t+x (as an element of Fp^2 = Fp[t]/(t^2-s)
    softassert(p!=3);
    uint64_t n = m/3; int q = (3*n+1==m?1:2);                                   // q = m % 3, n = (m-q)/3
    m64_mexp_d2(b,x,n,s,R,p,pinv);                                              // b = a^((m-q)/3)
    m64_mmul_d2(y,x,m64_cube_d2(y,b,s,p,pinv),s,R,p,pinv);                      // y = b^3*a = a^(m-q+1)
    if (q==2) m64_mmul_d2(y,x,y,s,R,p,pinv);                                    // y = a^m
    if ( mod3(p)==1 ) {
        uint64_t u = m64_norm_d2 (y,s,p,pinv);                                  // u = norm(y) = y^(p+1) = a^(m*(p+1)) is in the 3-Sylow of F_p
        uint64_t v = m64_invcbrt_3sylow(u,g[0],e,R,p,pinv); if (!v) return 0;   // v = u^(-1/3), v^3*a^(m(p+1)) = 1
        uint64_t w = m64_norm_d2 (b,s,p,pinv);                                  // w = norm(b) = a^((p+1)(m-q)/3)
        for (int d=1;d<e;d++) m64_cube_d2(y,y,s,p,pinv);                        // y = a^(3^(e-1)m) = a^((p-1)/3)
        if (q==2) m64_sqr_d2(y,y,s,p,pinv);                                     // y = a^(q*3^(e-1)m) = a^(q*(p-1)/3)
        m64_smul_d2(y,w,y,p,pinv);                                              // y = norm(b)y = a^((p+1)(m-q)/3 + q*(p-1)/3) = a^((m(p+1)-2q)/3)
        m64_mmul_d2(y,x,y,s,R,p,pinv);                                          // y = ay = a^((m(p+1)+3-2q)/3), (vy)^3 = a^(+/-1)
        m64_smul_d2(y,v,y,p,pinv);                                              // y = vy = a^(+/-1/3)
        if (q==2) m64_mmul_d2(y,x,m64_sqr_d2(y,y,s,p,pinv),s,R,p,pinv);         // y = ay^2 = a^(1/3)
        r[0] = m64_trace_d2(y,p); r[1] = m64_mul(r[0],z[0],p,pinv); r[2] = m64_mul(r[1],z[0],p,pinv);
        return 3;
    } else {
        // in this case we need to compute a sqrt(-s/3) or sqrt(-3s) in order to switch between representations of Fp^2 (g and z use Fp[x]/(x^2+3))
        // in theory we can speed this up by computing sqrt(-s/3) via m64_sqrt_ext, but in fact this does not help (at all!)
        if ( e==1 ) {
            if (y[1]) return 0;                                                 // if y=a^m=a^((p+1)/3) is not in Fp then a is not a cube
            m64_smul_d2(b,m64_norm_d2(b,s,p,pinv),b,p,pinv);                    // b = norm(b)b = a^((p+2)(m-q)/3)
            // in this case a^((p-1)(p+1)/3)=a^((p-1)m)=1, so in the exponent we have (p-1)m~0 and (p+2)m~3m=p+1, and q(p+2)=q(3m+1)
            // this implies b = a^((p+2)(m-q)/3 = a^(3m-q(3m+1))/3, thus b=a^(-1/3) when q=1 and b=a^(-m-2/3) when q=2
            if (q==1) m64_mmul_d2(y,x,m64_sqr_d2(b,b,s,p,pinv),s,R,p,pinv);     // y = b^2*a = a^(-2/3)*a = a^(1/3)
            else m64_mmul_d2(y,x,m64_mul_d2(y,b,y,s,p,pinv),s,R,p,pinv);        // y = b*y*a = a^(-m-2/3)*a^m*a = a^(1/3)
            s = m64_sqrt(m64_mul(s,m64_negthree(R,p),p,pinv),g2,R,p,pinv);      // s = sqrt(-3s)
        } else {
            uint64_t d=3; for (int i=2;i<e;i++) d*=3;                           // d = 3^(e-1)
            uint64_t w[2]; m64_exp_d2(w,y,d-1,s,p,pinv);                        // w = a^((3^(e-1)-1)m) = a^((p+1)-3m)/3)
            if ( m64_dot2(w[0],y[1],w[1],y[0],p,pinv) ) return 0;               // if w*y = a^((p+1)/3) is not in Fp then a is not a cube
            if (q==2) m64_mul_d2(w,m64_sqr_d2(w,w,s,p,pinv),y,s,p,pinv);        // w = a^((q*3^(e-1)-1)m) = a^(q(p+1)/3-m)
            m64_smul_d2(b,m64_norm_d2(b,s,p,pinv),b,p,pinv);                    // b = norm(b)b = a^((p+2)(m-q)/3)
            m64_mul_d2(b,b,w,s,p,pinv);                                         // b = a^((p+2)(m-q)/3+q(p+1)/3-m) = a^((p-1)m-q)/3
            m64_cube_d2(w,b,s,p,pinv); m64_mmul_d2(w,x,w,s,R,p,pinv);           // w = a^((p-1)m-q+1)
            if (q==2) m64_mmul_d2(w,x,w,s,R,p,pinv);                            // w = a^((p-1)m) is a cubic residue in the 3-Sylow
            uint64_t st = m64_mul(t,s,p,pinv);                                  // st = -s/3
            uint64_t u = m64_invsqrt(st,g2,R,p,pinv), v = m64_mul(u,st,p,pinv); // u = sqrt(-3/s), v = sqrt(-s/3)
            w[1] = m64_mul(w[1],v,p,pinv);                                      // switch w to Fp[t]/(t^2+3) rep
            m64_invcbrt_3sylow_d2(w,w,m64_negthree(R,p),g,e,R,p,pinv);          // w = a^(-(p-1)m/3)
            w[1] = m64_mul(w[1],u,p,pinv);                                      // switch w to Fp[t]/(t^2-s) rep
            m64_mul_d2(b,b,w,s,p,pinv);                                         // b = a^(-q/3)
            if (q==1) m64_sqr_d2(b,b,s,p,pinv);                                 // b = a^(-2/3)
            m64_mmul_d2(y,x,b,s,R,p,pinv);                                      // y = a*b = a^(1/3)
            s = m64_mul(v,m64_negthree(R,p),p,pinv);                            // s = sqrt(-3s)
        }
        r[0] = m64_dbl(y[0],p); r[1] = m64_addmul(m64_neg(y[0],p),y[1],s,R,p,pinv); r[2] = m64_neg(m64_add(r[0],r[1],p),p);
        return 3;
    }
}

static inline int m64_is_cube_d2 (uint64_t x, uint64_t s, int e, uint64_t m, uint64_t f, uint64_t R, uint64_t p, uint64_t pinv)
{
    if ( p==3) return 1;
    if ( f<m ) return m64_is_cube (m64_mnorm_d2(x,s,R,p,pinv),e,f,R,p,pinv);
    uint64_t y[2]; m64_mexp_d2(y,x,m,s,R,p,pinv); while(--e) m64_cube_d2(y,y,s,p,pinv); return y[1] ? 0 : 1;
}

// Uses Cardano's formula to compute the Fp-rational roots of x^3+ax+b, returns the number of roots
static inline int m64_cardano (uint64_t r[3], uint64_t a, uint64_t b, uint64_t g2, uint64_t g3[2], uint64_t z3[2], int e3, uint64_t m3, uint64_t f3, uint64_t t3, uint64_t R, uint64_t p, uint64_t pinv)
{
    if (!b) { r[0] = 0; if(!a) return 1; r[1] = m64_sqrt(m64_neg(a,p),g2,R,p,pinv); if (!r[1]) return 1; r[2] = m64_neg(r[1],p); return 3; }
    if (!a) { r[0] = m64_cbrt(m64_neg(b,p),g3[0],e3,f3,R,p,pinv); if (!r[0]) return 0; if (f3>=m3) return 1;
              r[1] = m64_mul(r[0],z3[0],p,pinv); r[2] = m64_mul(r[1],z3[0],p,pinv); return 3; }
    if (p==3) { if (a!=R) return 0; r[0] = b; return 1; }
    uint64_t u = m64_mul(a,t3,p,pinv), t = m64_neg(m64_div2(b,p),p), d = m64_sub(m64_sqr(t,p,pinv),m64_cube(u,p,pinv),p);
    if (!d) { r[0] = m64_neg(m64_x3(m64_mul(b,m64_inv(m64_dbl(a,p),p,pinv),p,pinv),p),p); r[1] = m64_neg(m64_dbl(r[0],p),p); return 2; }
    uint64_t dd = m64_sqrt(d,g2,R,p,pinv);
    if (dd) {
        uint64_t s = m64_add(t,dd,p);
        uint64_t zi = m64_invcbrt(s,g3[0],e3,f3,R,p,pinv); if (!zi) return 0;
        uint64_t z = m64_mul(s,m64_sqr(zi,p,pinv),p,pinv);
        zi = m64_mul(u,zi,p,pinv); r[0] = m64_add(z,zi,p); if (f3>m3) return 1;
        uint64_t z3i = m64_sqr(z3[0],p,pinv); r[1] = m64_dot2(z,z3[0],zi,z3i,p,pinv); r[2] = m64_neg(m64_add(r[0],r[1],p),p); return 3;
    }
    if ( ! m64_mcbrt_traces_d2(r,t,d,g3,z3,e3,m3,t3,g2,R,p,pinv) ) return 0;
    if (f3>m3) return 3;
    if ( ! m64_addmul(b,r[0],m64_addmul(a,r[0],r[0],R,p,pinv),R,p,pinv) ) return 1;
    r[0] = r[1];
    if ( ! m64_addmul(b,r[0],m64_addmul(a,r[0],r[0],R,p,pinv),R,p,pinv) ) return 1;
    r[0] = r[2];
    return 1;
}

// Uses Cardano's formula to count the Fp-rational roots of x^3+ax+b, returns the number of roots
static inline int m64_cardano_count (uint64_t a, uint64_t b, uint64_t g2, int e3, uint64_t m3, uint64_t f3, uint64_t t3, uint64_t R, uint64_t p, uint64_t pinv)
{
    if (!b) return a && m64_legendre(a,p,pinv)==1 ? 3 : 1;
    if (!a) return f3 >= m3 ? 1 : ( m64_is_cube(b,e3,f3,R,p,pinv) ? 3 : 0 );
    if (p==3) return a==R ? 1 : 0;
    uint64_t u = m64_mul(a,t3,p,pinv), t = m64_neg(m64_div2(b,p),p), d = m64_sub(m64_sqr(t,p,pinv),m64_cube(u,p,pinv),p);
    if (!d) return 2;
    uint64_t dd = m64_sqrt(d,g2,R,p,pinv);
    if (dd) return f3 > m3 ? 1 : ( m64_is_cube(m64_add(t,dd,p),e3,f3,R,p,pinv) ? 3 : 0 );
    return f3 < m3 ? 1 : ( m64_is_cube_d2(t,d,e3,m3,f3,R,p,pinv) ? 3 : 0 );
}

// computes f(x-f2/3) using 3M+5A, returns f2/3
static inline uint64_t m64_depress_cubic (uint64_t f[4], uint64_t third, uint64_t p, uint64_t pinv)
{
    uint64_t t1 = m64_mul(third,f[2],p,pinv), t2 = m64_sqr(t1,p,pinv), t3 = m64_dbl(t2,p), t4 = m64_sub(t3,f[1],p); // t3=2f2^2/9, t4 = 2f2^2/9-f1
    t2 = m64_add(t2,t3,p); f[1] = m64_sub(f[1],t2,p);                   // f1 -= f2^2/3
    t2 = m64_mul(t1,t4,p,pinv); f[0] = m64_add(f[0],t2,p); f[2] = 0;    // f0 += (2f2^2/9-f1)f2/3
    return t1;
}

// computes f(x-f2/3) using 3M+5A, returns f2/3
static inline uint64_t m64_depress_quartic (uint64_t f[5], uint64_t fourth, uint64_t p, uint64_t pinv)
{
    return 0;
}

// returns a primitive fourth root of unity aka sqrt(-1) for p = 1 mod 4, 0 otherwise
static inline uint64_t m64_z4 (uint64_t p, uint64_t pinv)
    { return ( (p&3)==1 ? m64_exp(m64_nr(p),(p-1)>>2,p,pinv) : 0 ); }

// returns a primitive cube root of unity aka (-1+sqrt(-3))/2 for p = 1 mod 3, 0 otherwise
static inline uint64_t m64_z3 (uint64_t p, uint64_t pinv)
{
    if ( mod3(p) != 1 ) return 0;
    uint64_t m = (p-1)/3;
    uint64_t R = m64_R(p);
    uint64_t two = m64_two(R,p);  // start with 2
    uint64_t z3 = m64_exp(two,m,p,pinv); if (z3!=R) return z3;
    for ( uint64_t x = m64_add(two,R,p) ; z3 == R ; x = m64_add(x,two,p) ) z3 = m64_exp(x,m,p,pinv);
    return z3;
}

static inline uint64_t m64_sqrt_neg3 (uint64_t R, uint64_t p, uint64_t pinv)
{
    // If we can compute sqrts quickly, do that
    if ( (p&7) != 1 ) return mod3(p) == 1 ? m64_sqrt(m64_negthree(R,p),0,R,p,pinv) : 0;
    uint64_t z3 = m64_z3(p,pinv);  if ( !z3 ) return 0;
    return m64_add(m64_add(z3,z3,p),R,p);
}

// given b satisfying b^2 = -d mod p, computes a solution to x^2 + dy^2 = p with x,y > 0 if one exists
static inline void m64_cornacchia (long *x, long *y, long b, long d, long p)
{
    if ( b < (p>>1) ) b = p-b;
    long a = p, b0 = sqrt(p);
    while ( b > b0 ) { long c = a%b;  a=b;  b=c; }
    *x = b; *y = (long)(sqrt((p-b*b)/d)+0.5);
    softassert (b*b+d*(*y)*(*y) == p);
}

// computes a solution to x^2 + dy^2 = p with x,y > 0 if one exists
static inline int m64_norm_equation (long *x, long *y, uint64_t d, uint64_t R, uint64_t p, uint64_t pinv)
{
    uint64_t b;    
    if ( d == 1 ) { b = m64_z4(p,pinv); }
    else if ( d == 3 ) { b = m64_sqrt_neg3(R,p,pinv); }
    else { b = m64_sqrt(m64_neg(d,p),0,R,p,pinv); }
    if ( !b ) return 0;
    m64_cornacchia (x,y,m64_to_ui(b,p,pinv),d,p);
    return 1;
}
