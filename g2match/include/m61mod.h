#ifndef _M61MOD_INCLUDE_
#define _M61MOD_INCLUDE_

#define M61LOW		0x3FFFFFFFUL
#define M61LOWBITS	30
#define M61HIGH		0x7FFFFFFFUL
#define M61HIGHBITS	31
#define M61UI		0x1FFFFFFFFFFFFFFFUL		// this should raise a compile-time error on 32-bit machines
#define M61SI		0x1FFFFFFFFFFFFFFFL

// note that all operations other than m61mod_ui and m61mod_si assume that the inputs are nonnegative and less than 2^61-1

static inline long m61mod_ui (unsigned long n)
	{ while ( n > M61UI ) n = (n&M61UI)+(n>>61); return n == M61UI ? 0 : n; }
static inline long m61mod_si (long n)
	{ if ( n >= 0 ) return m61mod_ui(n); n = m61mod_ui(-n);  return n ? (long)M61SI-n : 0; }
static inline long m61lift (long n)
	{ return n < (M61SI>>1) ? n : -(M61SI-n); }
	
// m61add, m61sub and m61mul take inputs and return output in [0,2^61-1]
static inline long m61add (long a, long b)
	{ long c = a + b;  if ( c >= M61SI ) c-= M61SI; return c; }
static inline long m61sub (long a, long b)
	{ long c = a - b;  if ( c < 0 ) c+= M61SI; return c; }
static inline long m61mul(long a, long b) {
    __int128_t ab = (__int128_t)a * b;
    long high = ab >> 61;
    long low = ab & M61SI;
    long c = high + low;
    return (c >= M61SI) ? (c - M61SI) : c;
}
static inline long m61sqr (long a) { return m61mul(a,a); }

static inline long m61exp (long a, long n)
{
    long x = 1;
    while (1) {
        if (n&1) x = m61mul(x,a);
        n >>= 1;
        if (!n) break;
        a = m61sqr(a);
    }
    return x;
}
static inline long m61inv (long a) { return m61exp(a,M61SI-2); }
static inline long m61div2exp (long a, int n) { return n < 61 ? m61mul(a,1L<<(61-n)) : m61mul(a,1L<<(61-(n%61))); }

#endif
