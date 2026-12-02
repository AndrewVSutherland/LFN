#pragma once
#include <mpfi.h>
#include <stdint.h>
#include <sys/time.h>

#define maxgenus	2

typedef struct {
	int64_t l,r;
} intpair;

static inline int64_t min(int64_t x,int64_t y) {
	return (x < y) ? x : y;
}

static inline int64_t max(int64_t x,int64_t y) {
	return (x > y) ? x : y;
}

static inline int64_t diam(intpair x) { return x.r-x.l; }
static inline intpair intpair_mul(intpair x,intpair y) {
	if (x.l >= 0)
		return (intpair){.l=min(x.l*y.l,x.r*y.l),.r=max(x.r*y.r,x.l*y.r)};
	if (x.r <= 0)
		return (intpair){.l=min(x.l*y.r,x.r*y.r),.r=max(x.r*y.l,x.l*y.l)};
	return (intpair){.l=min(x.l*y.r,x.r*y.l),.r=max(x.r*y.r,x.l*y.l)};
}

static void mpfi_mul_intpair(mpfi_t res,mpfi_srcptr x,intpair y) {
	static __thread mpfi_t t; // __thread works in both C and C++
	static __thread int init;

	if (!init) {
		mpfi_init(t);
		init = 1;
	}
	if (y.l == y.r)
		mpfi_mul_si(res,x,y.l);
	else {
		mpfi_mul_si(t,x,y.l);
		mpfi_mul_si(res,x,y.r);
		mpfi_union(res,res,t);
	}
}

static inline uint64_t gcd(uint64_t x,uint64_t y) {
	int k,l;

	if (!x) return y;
	if (!y) return x;
	k = __builtin_ctzl(x); x >>= k;
	l = __builtin_ctzl(y); y >>= l;
	while (x != y)
		if (x > y)
			x -= y, x >>= __builtin_ctzl(x);
		else
			y -= x, y >>= __builtin_ctzl(y);
	return x<<(k<l?k:l);
}

static inline int ordp(long x,long p) {
	int k;
	for (k=0;!(x%p);k++) x /= p;
	return k;
}

// floor(log(x)/log(p))
static inline int logp(long x,long p) {
	int k;
	for (k=0;x>=p;k++) x /= p;
	return k;
}

typedef struct lfactor {
	int nexact,nnext;
	intpair *a;
	struct lfactor **next;
} lfactor;
typedef struct {
  int p,e,disc,f,s,eps,d,d0;
  int64_t *L;
	const char *str;
} qtwist_t;
typedef struct {
	int q,k,disc,qtmask;
	mpfi_t *f;
} rowdata_t;
lfactor *lfactor_tree(int64_t,int,int,int,const qtwist_t *,int,int);
lfactor *lfactor_from_poly(int64_t,const int64_t *,int,int);
void lfactor_clear(lfactor *);
void poly_inv(int64_t *,const int64_t *,int,int);
int lfactor_get_d0(const int64_t *,int);
void qtwist_print_all(int,int,int,qtwist_t *,int);

void K0K1(mpfi_t K0,mpfi_t K1,mpfi_srcptr y);

static inline double get_time(void)
    { struct timeval time;  gettimeofday(&time, NULL);  return time.tv_sec + time.tv_usec / 1000000.0; }
