#include <assert.h>
#include <memory.h>
#include "m61mod.h"

/*
We invert mod p=2^61-1 by computing x^(p-2) = 2^(2^61-3) via the addition chain:

 2^2-1 = 1*2+1
 2^3-1 = (2^2-1)*2+1
 2^4-1 = (2^3-1)*2+1
 2^7-1 = (2^3-1)*2^4+2^4
2^14-1 = (2^7-1)*2^7+(2^7-1)
2^14-1 = (2^14-1)*2+(2^14-1)
2^29-1 = (2^14-1)*2^14+(2^14-1)
2^30-1 = (2^29-1)*2+1
2^59-1 = (2^30-1)*2^29+(2^29-1)
2^61-3 = (2^59-1)*2*2+1

using 71 multiplications (61 squares and 10 mults)
*/
static inline long m61sqr2(long x) { return m61sqr(m61sqr(x)); }
static inline long m61sqr4(long x) { return m61sqr2(m61sqr2(x)); }
static inline long m61sqr7(long x) { return m61sqr4(m61sqr2(m61sqr(x))); }
static inline long m61sqr14(long x) { return m61sqr7(m61sqr7(x)); }
static inline long m61sqr29(long x) { return m61sqr14(m61sqr14(m61sqr(x))); }

long m61inv (long x)
{
    // xn holds x^(2^n-1)
    long x2 = m61mul(m61sqr(x),x);
    long x3 = m61mul(m61sqr(x2),x);
    long x4 = m61mul(m61sqr(x3),x);
    long x7 = m61mul(m61sqr4(x3),x4);
    long x14 = m61mul(m61sqr7(x7),x7);
    long x15 = m61mul(m61sqr(x14),x);
    long x29 = m61mul(m61sqr14(x15),x14);
    long x30 = m61mul(m61sqr(x29),x);
    long x59 = m61mul(m61sqr29(x30),x29);
    long y = m61mul(m61sqr2(x59),x);
    assert(m61mul(x,y)==1);
    return y;
}

// swap vectors x and y of length n
static inline void vecswap(long *x, long *y, int n)
    { long z[n]; memcpy(z,x,n*sizeof(*x)); memcpy(x,y,n*sizeof(*y)); memcpy(y,z,n*sizeof(*z)); }
// multiply vector x of length n by z
static inline void vecmult(long *x, int n, long z)
    { for (int i=0;i<n;i++) x[i] = m61mul(x[i],z); }
// set x = x + z*y where x,y are n-vectors and z is a scalar
static inline void vecaddz(long *x, long *y, int n, long z)
    { for (int i=0;i<n;i++) x[i] = m61add(x[i],m61mul(y[i],z)); }
// set x = x - z*y where x,y are n-vectors and z is a scalar
static inline void vecsubz(long *x, long *y, int n, long z)
    { for (int i=0;i<n;i++) x[i] = m61sub(x[i],m61mul(y[i],z)); }

long m61matinv(long *B, long *A, int n) // returns determinant of B=A^-1, or zero if A is not invertible
{
    long w[n*n],a[n*n];
    memcpy (a,A,n*n*sizeof(*A));
    memcpy (w,A,n*n*sizeof(*A));
    memset (B,0,n*n*sizeof(*B)); for ( int i = 0 ; i < n ; i++ ) B[i*n+i] = 1;
    long det = 1;
    for (int i=0 ;i<n;i++) {
        int j = i; while (j < n && !w[j*n+i]) j++;
        if (j==n) return 0;
        if ( j!=i ) { vecswap(B+i*n,B+j*n,n); vecswap(w+i*n+i,w+j*n+i,n-i); det = M61SI-det; }
        long inv = m61inv(w[i*n+i]); vecmult(B+i*n,n,inv); vecmult(w+i*n+i,n-i,inv); det = m61mul(det,inv);
        for (int j=0;j<i;j++) { vecsubz(B+j*n,B+i*n,n,w[j*n+i]); vecsubz(w+j*n,w+i*n,n,w[j*n+i]); }
        for (int j=i+1;j<n;j++) { vecsubz(B+j*n,B+i*n,n,w[j*n+i]); vecsubz(w+j*n,w+i*n,n,w[j*n+i]); }
    }
    for (int i=0;i<n;i++) {
        for (int j=0;j<n;j++) {
            long t=0;
            for (int k=0;k<n;k++) t = m61add(t,m61mul(a[i*n+k],B[k*n+j]));
            assert(i==j?(t==1):(t==0));
        }
    }
    return det;
}
