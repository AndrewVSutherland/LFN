// badfactors: determine the conductor and the L-factors at a set of primes
// (typically bad primes) of an abelian surface A/Q from its Dirichlet
// coefficients a_n for n coprime to those primes, assuming the Hasse-Weil
// conjecture for A. We call these the unknown primes; for the Prym of a genus
// 3 curve they are all the primes dividing the discriminant of the curve, and
// for a Jacobian of even discriminant just 2, since the local algorithm gives
// the conductor exponents and L-factors at the odd primes.
//
// For every candidate conductor N, root number w and choice of L-factors at
// the unknown primes, we test the identity S(x) = w S(N/x) of [BSSVY, (5.2.2)],
// where
//   S(x) = (1/x) \sum_{n>=1} a_n K_0(4\pi\sqrt{n/x}),
// at x = 2^{1/4}\sqrt{2^k N} for 0 <= k < nsums, where nsums-1 is the
// larger of T (the option -t T) and the number of shifts k for which 2^k N
// and 2^{-k} N are both candidate conductors (whose sums are then shared).
// Larger x gives a longer approximate functional equation, which is needed
// to see a(q) for large prime powers q. Writing n = sm with s composed of
// unknown primes and (m,s) = 1, we have
//   S(x) = \sum_s (a_s/s) S^good(x/s),
// where S^good is the sum over n coprime to the unknown primes. As in lfn,
// we branch over the unknown a_q (q a power of an unknown prime) in
// increasing order and bound each one by solving the identity for it,
// pruning empty branches.
//
// The sums S^good needed by all candidate conductors are computed once, in
// arb ball arithmetic, before the search: we list the points x = 2^{1/4}\sqrt{u/v} (reduced
// to lowest terms), sort them, remove duplicates, and compute the distinct
// values in parallel, largest x first. The search itself runs in D. J.
// Platt's interval arithmetic on doubles (int_double14.2.h, an external
// dependency), using outward-rounded double enclosures of these values, with
// SSE rounding toward -infinity set only while that computation runs. Since
// double precision cannot resolve the smaller terms anyway, it uses only the
// smooth numbers s <= Cd*x (option -D, default 10, at most C): every omitted
// term has n = sm > Cd*x, so the truncation bound for n > Cd*x covers them,
// together with the terms n > C*x. Only at the leaves is the identity checked
// in MPFI, with the sums truncated at n <= C*x. Every test is a necessary
// condition for an L-function, so no genuine match is lost. Compiled with
// -DMPFI_ONLY, the whole search runs in MPFI instead (slower, but without
// the external dependency); -D is then ignored. Compiled with -DNO_K0TAB,
// K_0 in the sums S(x) is computed by K0K1 (K.c) instead of K0tab, at the
// same precision K0PREC (slower, but independent of the tables of K0gen).
//
// usage: badfactors [-C c] [-D c] [-t T] [-n M] [-v] U [Nmin] Nmax file
// The unknown primes are the prime divisors of U, with conductor exponents
// between those of Nmin (default 1) and Nmax (and at most the Brumer-Kramer
// bounds); the other prime factors of Nmax have known exponents and
// L-factors. The file contains either a
// prefix [a_1,a_2,...], of which only a_n with n coprime to U are used, or
// L-polynomials as output by smalljac's lpdata (see read_lpdata).

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <ctype.h>
#include <math.h>
#include <assert.h>
#include <gmp.h>
#include <omp.h>
extern "C" {
#include "lfn.h"
#include <arb.h>
#ifndef NO_K0TAB
mpfr_prec_t K0tab_init(void);
void K0tab(arb_t res,const arb_t y);
#endif
}
#ifndef MPFI_ONLY
#include "int_double14.2.h"

// read the SSE control register (volatile, so that it is not moved or merged)
static inline void read_mxcsr(unsigned int &control) {
	asm volatile ("stmxcsr %0" : "=m" (control) : : "memory");
}

// Rounding toward -infinity (which int_double requires) is set only while the
// filter runs, as in complex-cubic/src/euclid.cpp: the pointer operands make
// the filter's loads depend on setting MXCSR, the result operand makes the
// restoration depend on the result, and the memory clobbers order the
// interval operators' memory operands.
#define RND_DOWN(a,b) unsigned int cw_saved_,cw_down_;			\
	read_mxcsr(cw_saved_);						\
	cw_down_ = (cw_saved_ & 0x1FBF) | 0x2000;				\
	asm volatile ("ldmxcsr %2" : "+r" (a), "+r" (b) : "m" (cw_down_) : "memory")
#define RND_RESTORE(res) asm volatile ("ldmxcsr %1" : "+m" (res) : "m" (cw_saved_) : "memory")

// constants used by the int_double operators (normally set by _fpu_rndd)
static void platt_init(void) {
	d_zero_zero.left = 0.0;     d_zero_zero.right = 0.0;
	d_zero.left = 0.0;          d_zero.right = _nze;
	d_neg_zero.left = _nze;     d_neg_zero.right = _nze;
	d_neg_neg_zero.left = _nze; d_neg_neg_zero.right = 0.0;
}

// outward-rounded double enclosure of an MPFI interval
static inline int_double to_int_double(mpfi_srcptr x) {
	return int_double(mpfr_get_d(&x->left,MPFR_RNDD),mpfr_get_d(&x->right,MPFR_RNDU));
}

// an integer interval, which must be exactly representable
static inline int_double to_int_double(intpair a) {
	assert(a.l > -(1L<<53) && a.r < (1L<<53));
	return int_double((double)a.l,(double)a.r);
}
#endif

#define g 2
#define maxnp 11 // max number of unknown primes
#define maxnsums 32 // largest possible nsums value

static int C = 33; // truncate S(x) at n <= C*x
static int Cd = 10; // ... and at n <= Cd*x in double precision
static int T = 0; // evaluate at x = 2^{1/4}\sqrt{2^k N} for k <= T at least
static mpfr_prec_t prec; // K0PREC, set in main

static int np;
static int64_t N0 = 1; // known part of the conductor (coprime to U)
static int verbose;
static int64_t p[maxnp],nmax,*a; // a[n] = a_n for good n, 0 otherwise

typedef struct {
	int64_t n;
	uint8_t e[maxnp];
} fstruct;

// per-conductor state; the loop over conductors runs in parallel (OpenMP)
static thread_local int64_t conductor;
static thread_local int rootnumber,matchseq,nsums;
static thread_local fstruct *smoothlist;
static thread_local int64_t nsmooth,msmooth;
static thread_local mpfi_t *S[maxnsums],E[maxnsums];
#ifndef MPFI_ONLY
static thread_local int_double *Sd[maxnsums],Ed[maxnsums]; // double enclosures
static thread_local int64_t nsmoothd,mSd; // smooth numbers up to Cd*x (a prefix)
#endif
static thread_local int64_t nfiltered,npassed,nleaves; // statistics
static int64_t filtered,passed,leaves; // totals over all threads
static thread_local struct qlist_ {
	int i,e; // index into p and exponent
	int64_t q; // p[i]^e
} *qlist;
static thread_local int64_t nqlist,mqlist;

static struct {
	int eps,seq;
	int64_t N;
	lfactor *L;
} *matches;
static int nmatches,mmatches;

static int qcmp(const void *X,const void *Y) {
	const struct qlist_ *x=(const struct qlist_ *)X,*y=(const struct qlist_ *)Y;
	return (x->q > y->q) - (x->q < y->q);
}

// powers of the unknown primes up to B
static void fillqlist(int64_t B) {
	__int128_t q;
	int i,e;

	nqlist = 0;
	for (i=0;i<np;i++)
		for (q=p[i],e=1;q<=B;q*=p[i],e++) {
			if (nqlist >= mqlist) {
				mqlist = mqlist ? mqlist*2 : 256;
				qlist = (__typeof__(qlist))realloc(qlist,mqlist*sizeof(qlist[0]));
			}
			qlist[nqlist].i = i, qlist[nqlist].e = e;
			qlist[nqlist].q = q;
			nqlist++;
		}
	qsort(qlist,nqlist,sizeof(qlist[0]),qcmp);
}

static int64_t smooth_recurse(fstruct *res,int64_t B,int n) {
	int64_t i,k,q;
	int j;

	if (--n < 0) {
		if (!B) return 0;
		if (res) res->n = 1;
		return 1;
	}
	for (i=j=0,q=1;B;) {
		k = smooth_recurse(res,B,n);
		i += k;
		if (res)
			while (--k >= 0) {
				res->n *= q, res->e[n] = j;
				res++;
			}
		B /= p[n];
		if (B)
			q *= p[n], j++;
	}
	return i;
}

static int smooth_cmp(const void *X,const void *Y) {
	const fstruct *x=(const fstruct *)X,*y=(const fstruct *)Y;
	return (x->n > y->n) - (x->n < y->n);
}

// all positive integers <= B composed of unknown primes
static void fillsmoothlist(int64_t B) {
	int64_t i;
	int k;

	nsmooth = smooth_recurse((fstruct *)0,B,np);
	if (nsmooth > msmooth) {
		smoothlist = (__typeof__(smoothlist))realloc(smoothlist,nsmooth*sizeof(smoothlist[0]));
		for (k=0;k<maxnsums;k++) {
			S[k] = (__typeof__(S[k]))realloc(S[k],nsmooth*sizeof(S[k][0]));
			for (i=msmooth;i<nsmooth;i++) mpfi_init(S[k][i]);
		}
		msmooth = nsmooth;
	}
	smooth_recurse(smoothlist,B,np);
	qsort(smoothlist,nsmooth,sizeof(smoothlist[0]),smooth_cmp);
}

// add this list of L-factors to the matches
static void addmatch(lfactor *L[]) {
	lfactor *res = (lfactor *)malloc(np*sizeof(lfactor));
	for (int i=0;i<np;i++)
		memcpy(res+i,L[i],sizeof(lfactor));

	#pragma omp critical(addmatch)
	{
		if (nmatches >= mmatches) {
			mmatches = mmatches ? mmatches*2 : 16;
			matches = (__typeof__(matches))realloc(matches,mmatches*sizeof(matches[0]));
		}
		matches[nmatches].eps = rootnumber;
		matches[nmatches].seq = matchseq++;
		matches[nmatches].N = conductor;
		matches[nmatches].L = res;
		nmatches++;
	}
}

// sort matches into the order that a serial run would find them
static int match_cmp(const void *X,const void *Y) {
	const __typeof__(matches[0]) *x=(const __typeof__(matches[0]) *)X,*y=(const __typeof__(matches[0]) *)Y;
	if (x->N != y->N) return (x->N > y->N) ? 1 : -1;
	if (x->eps != y->eps) return (x->eps > y->eps) ? 1 : -1;
	return (x->seq > y->seq) - (x->seq < y->seq);
}

#ifndef MPFI_ONLY
// is (x_k,y_k) disjoint from E_k, i.e. hi < E.lo or lo > E.hi?
static inline int disjoint(const int_double &t,const int_double &E) {
	return t.left > -E.right || -t.right < E.left;
}

// The test at a node, in double precision: form x and y over the smooth
// numbers up to Cd*x, and return 1 if the node can be discarded. At an
// internal node, *A is the range of a(q), which is narrowed to
// [ceil(lo),floor(hi)], where [lo,hi] is the intersection of (E-y)/x over k.
static int decide(int qindex,int pindex,int e,lfactor *L[],intpair *A) {
	static thread_local int_double x[maxnsums],y[maxnsums];
	lfactor **Lp = L;
	const int_double *Sp = Sd[0];
	int i,j,k,prune = 0;
	double lo = -INFINITY,hi = INFINITY;
	intpair B;

	RND_DOWN(Lp,Sp);
	for (k=0;k<nsums;k++) x[k] = y[k] = int_double(0.0);
	for (i=0;i<nsmoothd;i++) {
		int inx = (qindex < nqlist && smoothlist[i].e[pindex] == e);
		B.l = B.r = 1;
		for (j=0;j<np;j++)
			if (!inx || j != pindex) B = intpair_mul(B,Lp[j]->a[smoothlist[i].e[j]]);
		if (B.l == B.r) {
			double b = (double)B.l;
			assert(fabs(b) < 9007199254740992.0);
			for (k=0;k<nsums;k++) {
				if (inx) x[k] += Sd[k][i]*b; else y[k] += Sd[k][i]*b;
			}
		} else {
			int_double b = to_int_double(B);
			for (k=0;k<nsums;k++) {
				if (inx) x[k] += Sd[k][i]*b; else y[k] += Sd[k][i]*b;
			}
		}
	}
	if (qindex == nqlist) {
		for (k=0;k<nsums;k++)
			if (disjoint(y[k],Ed[k])) { prune = 1; break; }
	} else {
		int_double a = to_int_double(*A);
		for (k=0;k<nsums;k++)
			if (disjoint(x[k]*a+y[k],Ed[k])) { prune = 1; break; }
		if (!prune)
			for (k=0;k<nsums;k++)
				if (!contains_zero(x[k])) {
					int_double t = (Ed[k]-y[k])/x[k];
					if (t.left > lo) lo = t.left;
					if (-t.right < hi) hi = -t.right;
				}
	}
	RND_RESTORE(prune);

	// round to integers in the default rounding mode
	if (!prune && qindex < nqlist) {
		if (lo > (double)A->r || hi < (double)A->l)
			prune = 1;
		else {
			if (lo > (double)A->l) A->l = (int64_t)ceil(lo);
			if (hi < (double)A->r) A->r = (int64_t)floor(hi);
			if (A->l > A->r) prune = 1;
		}
	}
	return prune;
}
#else
// The test at a node, in MPFI: form x and y with the sums truncated at C*x,
// and return 1 if the node can be discarded. At an internal node, *A is the
// range of a(q), which is narrowed to the solutions of a(q) x + y in E.
static int decide(int qindex,int pindex,int e,lfactor *L[],intpair *A) {
	static thread_local mpfi_t x[maxnsums],y[maxnsums],t;
	static thread_local int init;
	intpair B;
	int i,j,k;

	if (!init) {
		for (k=0;k<maxnsums;k++) {
			mpfi_init(x[k]); mpfi_init(y[k]);
		}
		mpfi_init(t);
		init = 1;
	}
	for (k=0;k<nsums;k++) {
		mpfi_set_ui(x[k],0); mpfi_set_ui(y[k],0);
	}
	for (i=0;i<nsmooth;i++) {
		int inx = (qindex < nqlist && smoothlist[i].e[pindex] == e);
		B.l = B.r = 1;
		for (j=0;j<np;j++)
			if (!inx || j != pindex) B = intpair_mul(B,L[j]->a[smoothlist[i].e[j]]);
		for (k=0;k<nsums;k++) {
			mpfi_mul_intpair(t,S[k][i],B);
			mpfi_add(inx ? x[k] : y[k],inx ? x[k] : y[k],t);
		}
	}
	if (qindex == nqlist) {
		for (k=0;k<nsums;k++) {
			mpfi_intersect(t,y[k],E[k]);
			if (mpfi_is_empty(t)) return 1;
		}
		return 0;
	}

	// a(q) x + y must lie in E for each k
	for (k=0;k<nsums;k++) {
		mpfi_mul_intpair(t,x[k],*A);
		mpfi_add(t,t,y[k]);
		mpfi_intersect(t,t,E[k]);
		if (mpfi_is_empty(t)) return 1;
	}
	for (k=0;k<nsums;k++)
		if (!mpfi_has_zero(x[k])) {
			mpfi_sub(t,E[k],y[k]);
			mpfi_div(t,t,x[k]);
			if (mpfr_cmp_si(&t->left,A->l) > 0)
				A->l = mpfr_get_si(&t->left,MPFR_RNDU);
			if (mpfr_cmp_si(&t->right,A->r) < 0)
				A->r = mpfr_get_si(&t->right,MPFR_RNDD);
		}
	return 0;
}

#endif

static void recurse(int qindex,lfactor *L[]) {
	int i,j,k,pindex=0,e=0;
	lfactor *Lp;
	intpair A;
	static thread_local mpfi_t x[maxnsums],y[maxnsums],t;
	static thread_local int init;

	if (!init) {
		for (k=0;k<maxnsums;k++) {
			mpfi_init(x[k]); mpfi_init(y[k]);
		}
		mpfi_init(t);
		init = 1;
	}

	// find the next prime power q with undetermined a(q)
	for (j=qindex;j<nqlist;j++)
		if (L[qlist[j].i]->nexact <= qlist[j].e) {
			pindex = qlist[j].i;
			e = qlist[j].e;
			break;
		}
	qindex = j;

	// decide the node, and choose the children
	if (qindex < nqlist) A = L[pindex]->a[e];
	if (decide(qindex,pindex,e,L,&A)) {
		nfiltered++;
		return;
	}
	npassed++;
	if (qindex < nqlist) {
		Lp = L[pindex];
		for (i=0;i<Lp->nnext;i++)
			if (Lp->next[i]->a[e].l <= A.r && Lp->next[i]->a[e].r >= A.l) {
				L[pindex] = Lp->next[i];
				recurse(qindex+1,L);
			}
		L[pindex] = Lp;
		return;
	}

	// a leaf: check it in MPFI, with the sums truncated at C*x (decide has
	// already done so if MPFI_ONLY)
	nleaves++;
#ifndef MPFI_ONLY
	for (k=0;k<nsums;k++) mpfi_set_ui(y[k],0);
	for (i=0;i<nsmooth;i++) {
		A.l = A.r = 1;
		for (j=0;j<np;j++) A = intpair_mul(A,L[j]->a[smoothlist[i].e[j]]);
		for (k=0;k<nsums;k++) {
			mpfi_mul_intpair(t,S[k][i],A);
			mpfi_add(y[k],y[k],t);
		}
	}
	for (k=0;k<nsums;k++) {
		mpfi_intersect(t,y[k],E[k]);
		if (mpfi_is_empty(t)) return;
	}
#endif
	addmatch(L);
}

// x = 2^{1/4}\sqrt{u/v}
static void xval(mpfi_t x,uint64_t u,uint64_t v) {
	mpfi_set_ui(x,2);
	mpfi_sqrt(x,x);
	mpfi_mul_ui(x,x,u);
	mpfi_div_ui(x,x,v);
	mpfi_sqrt(x,x);
}

// floor(c*x) for x = 2^{1/4}\sqrt{u/v}, i.e. the largest m with
// m^4 v^2 <= 2 c^4 u^2
static int64_t trunc_point(int c,uint64_t u,uint64_t v) {
	mpz_t l,r;
	int64_t m = (int64_t)floor(c*pow(2.0*u*u/((double)v*v),0.25));

	mpz_init(l); mpz_init(r);
	mpz_set_ui(r,u);
	mpz_mul_ui(r,r,c);
	mpz_mul_ui(r,r,c);
	mpz_mul(r,r,r);
	mpz_mul_2exp(r,r,1); // 2 C^4 u^2
	for (;;) {
		mpz_set_si(l,m+1);
		mpz_pow_ui(l,l,4);
		mpz_mul_ui(l,l,v);
		mpz_mul_ui(l,l,v);
		if (mpz_cmp(l,r) <= 0) { m++; continue; }
		mpz_set_si(l,m);
		mpz_pow_ui(l,l,4);
		mpz_mul_ui(l,l,v);
		mpz_mul_ui(l,l,v);
		if (m > 0 && mpz_cmp(l,r) > 0) { m--; continue; }
		break;
	}
	mpz_clear(l); mpz_clear(r);
	return m;
}

// Interval containing the truncation error S(x)-S_m(x), where
// S_m(x) = (1/x)\sum_{n<=m} a_n K_0(4\pi\sqrt{n/x}), x = 2^{1/4}\sqrt{u/v}
// and m = floor(C*x). Since |a_n| <= (1792/143) n and f(t) = t K_0(4\pi\sqrt{t})
// is decreasing for 4\pi\sqrt{t} >= 2, the error is at most
//   (1792/143) \int_{m/x}^\infty x f(t) dt
//   = (1792/143) x/(128\pi^4) (y^3 K_1(y) + 2 y^2 K_2(y)),
// where y = 4\pi\sqrt{m/x}, and K_2(y) = K_0(y) + 2K_1(y)/y.
static void trunc_error(mpfi_t res,int c,uint64_t u,uint64_t v) {
	mpfi_t x,y,K0,K1,t;
	int64_t m = trunc_point(c,u,v);

	mpfi_init(x); mpfi_init(y); mpfi_init(K0); mpfi_init(K1); mpfi_init(t);
	xval(x,u,v);
	mpfi_set_si(y,m);
	mpfi_div(y,y,x);
	mpfi_sqrt(y,y);
	mpfi_const_pi(t);
	mpfi_mul(y,y,t);
	mpfi_mul_2ui(y,y,2);
	assert(mpfr_cmp_ui(&y->left,2) >= 0);
	K0K1(K0,K1,y);

	// y^3 K_1 + 2 y^2 K_2 = y^2 (y K_1 + 2 K_0) + 4 y K_1
	mpfi_mul(res,y,K1);
	mpfi_mul_2ui(t,K0,1);
	mpfi_add(res,res,t);
	mpfi_sqr(t,y);
	mpfi_mul(res,res,t);
	mpfi_mul(t,y,K1);
	mpfi_mul_2ui(t,t,2);
	mpfi_add(res,res,t);

	// scale by (1792/143) x/(128\pi^4)
	mpfi_mul_ui(res,res,1792);
	mpfi_div_ui(res,res,143);
	mpfi_mul(res,res,x);
	mpfi_const_pi(t);
	mpfi_sqr(t,t);
	mpfi_sqr(t,t);
	mpfi_mul_2ui(t,t,7);
	mpfi_div(res,res,t);

	mpfi_neg(t,res);
	mpfi_put(res,t);
	mpfi_clear(x); mpfi_clear(y); mpfi_clear(K0); mpfi_clear(K1); mpfi_clear(t);
}

// S^good truncated at n <= ct*x, for x = 2^{1/4}\sqrt{u/v}
// (computed in arb ball arithmetic at precision prec = K0PREC)
static void SC(mpfi_t s,int ct,uint64_t u,uint64_t v) {
	static thread_local int init;
	static thread_local mpfi_t x;
	static thread_local arb_t xb,c,t,K0,sum;
#ifdef NO_K0TAB
	static thread_local mpfi_t y,K0i,K1i;
#endif
	int64_t n,m;

	if (!init) {
		mpfi_init(x);
		arb_init(xb); arb_init(c); arb_init(t); arb_init(K0); arb_init(sum);
#ifdef NO_K0TAB
		mpfi_init2(y,prec); mpfi_init2(K0i,prec); mpfi_init2(K1i,prec);
#endif
		init = 1;
	}
	mpfi_set_ui(s,0);
	m = trunc_point(ct,u,v);
	assert(m <= nmax);
	if (m >= 1) {
		// K_0(4\pi\sqrt{n/x}) = K_0(c\sqrt{n}) with c = 4\pi/\sqrt{x}
		xval(x,u,v);
		arb_set_interval_mpfr(xb,&x->left,&x->right,prec);
		arb_sqrt(c,xb,prec);
		arb_const_pi(t,prec);
		arb_mul_2exp_si(t,t,2);
		arb_div(c,t,c,prec);
		arb_zero(sum);
		for (n=1;n<=m;n++)
			if (a[n]) {
				arb_sqrt_ui(t,n,prec);
				arb_mul(t,t,c,prec);
#ifdef NO_K0TAB
				arb_get_interval_mpfr(&y->left,&y->right,t);
				K0K1(K0i,K1i,y);
				arb_set_interval_mpfr(K0,&K0i->left,&K0i->right,prec);
#else
				K0tab(K0,t);
#endif
				arb_mul_si(K0,K0,a[n],prec);
				arb_add(sum,sum,K0,prec);
			}
		arb_div(sum,sum,xb,prec);
		arb_get_interval_mpfr(&s->left,&s->right,sum);
	}
}

// Table of the values of SC at every point needed by any work item, sorted
// by the value of u/v (in lowest terms). It is computed before the search and
// is read-only during it, so it is shared by all threads without locking.
typedef struct {
	uint64_t u,v;
} point;
static point *pts;
static mpfi_t *ptval;
static int64_t npts;

static int point_cmp(const void *X,const void *Y) {
	const point *x=(const point *)X,*y=(const point *)Y;
	__uint128_t l=(__uint128_t)x->u*y->v,r=(__uint128_t)y->u*x->v;
	return (l > r) - (l < r);
}

// u/v in lowest terms
static point reduce(__uint128_t u,__uint128_t v) {
	__uint128_t a=u,b=v,t;
	while (b) t = a%b, a = b, b = t;
	u /= a, v /= a;
	assert(u <= UINT64_MAX && v <= UINT64_MAX);
	return (point){(uint64_t)u,(uint64_t)v};
}

static void add_point(int64_t *m,__uint128_t u,__uint128_t v) {
	if (npts == *m) {
		*m = *m ? 2**m : 1024;
		pts = (__typeof__(pts))realloc(pts,*m*sizeof(pts[0]));
	}
	pts[npts++] = reduce(u,v);
}

// the position of u/v, which must be in the table
static int64_t lookup(__uint128_t u,__uint128_t v) {
	point x = reduce(u,v);
	int64_t i=0,j=npts;
	while (j-i > 1) {
		int64_t t = (i+j)>>1;
		if (point_cmp(&pts[t],&x) > 0) j = t; else i = t;
	}
	assert(point_cmp(&pts[i],&x) == 0);
	return i;
}

static int64_t divisors_recurse(int64_t *d,const int64_t *p,int n,
const int *emin,const int *emax) {
	int64_t i,j,l,q;
	if (!n) {
		d[0] = 1;
		return 1;
	}
	l = divisors_recurse(d,p+1,n-1,emin+1,emax+1);
	for (q=1,j=0;j<emin[0];j++) q *= p[0];
	for (i=0;i<l;i++,d++) d[0] *= q;
	for (j++;j<=emax[0];j++)
		for (i=0;i<l;i++,d++)
			d[0] = d[-l]*p[0];
	return l*(emax[0]-emin[0]+1);
}

static int int64cmp(const void *X,const void *Y) {
	const int64_t *x=(const int64_t *)X,*y=(const int64_t *)Y;
	return (*x > *y) - (*x < *y);
}

// all products of p[i]^e with emin[i] <= e <= emax[i], in increasing order
static int64_t divisors(int64_t **res,const int *emin,const int *emax) {
	int64_t i,l,*d;

	for (i=0,l=1;i<np;i++)
		l *= emax[i]-emin[i]+1;
	d = (__typeof__(d))malloc(l*sizeof(d[0]));
	divisors_recurse(d,p,np,emin,emax);
	qsort(d,l,sizeof(d[0]),int64cmp);
	*res = d;
	return l;
}

// one match: conductor, root number, and for each bad prime the first
// d[i]+1 coefficients of the L-polynomial (the rest are LONG_MAX)
typedef struct {
	int64_t cond;
	int eps;
	int d[maxnp];
	int64_t polys[maxnp][2*g+1];
} match;

// Find all matches; returns their number and sets *res to an array of
// them, in order of increasing conductor.
// We evaluate at x = 2^{1/4}\sqrt{2^k N} and N/x for k < count_sums(N),
// where 2^k N and 2^{-k} N are candidate conductors, or k <= T.
static int count_sums(int64_t n,int emin2,int emax2) {
	int e2 = ordp(n,2),ns = min(e2-emin2,emax2-e2)+1;
	if (ns < T+1) ns = T+1;
	if (ns > maxnsums) ns = maxnsums;
	return ns;
}

static int badfactors(match **res,int emin[],int emax[]) {
	int64_t *N,i,j,k,l;
	int t,pprec[maxnp];
	lfactor ***LL,**L;

	for (i=0;i<np;i++)
		pprec[i] = logp(nmax,p[i])+1;
	l = divisors(&N,emin,emax);
	for (i=0;i<l;i++) N[i] *= N0;

	for (i=0,t=0;i<np;i++)
		t += emax[i]-emin[i]+1;
	LL = (__typeof__(LL))malloc(np*sizeof(LL[0])+t*sizeof(LL[0][0]));
	L = (lfactor **)(LL+np);
	for (i=0;i<np;i++) {
		LL[i] = L-emin[i];
		L += emax[i]-emin[i]+1;
	}
	for (i=0;i<np;i++)
		for (j=emin[i];j<=emax[i];j++)
			LL[i][j] = lfactor_tree(p[i],g,j,0,(qtwist_t *)0,0,pprec[i]);

	int emin2=0,emax2=0;
	for (j=0;j<np;j++)
		if (p[j] == 2) {
			emin2 = emin[j], emax2 = emax[j];
			break;
		}

	// Phase 1: list the points needed by every conductor (they do not
	// depend on the root number), sort them and remove duplicates.
	double t0 = omp_get_wtime();
	int64_t mpts = 0,requested;
	npts = 0;
	mpfr_set_default_prec(prec);
	for (i=0;i<l;i++) {
		int ns = count_sums(N[i],emin2,emax2);
		assert(N[i] < (INT64_MAX>>ns));
		int64_t qmax = (int64_t)(C*sqrtl(sqrtl(2)*(N[i]<<(ns-1))));
		fillsmoothlist(qmax);
		for (k=0;k<ns;k++)
			for (j=0;j<nsmooth;j++) {
				__uint128_t n = smoothlist[j].n;
				add_point(&mpts,(__uint128_t)N[i]<<k,n*n);
				add_point(&mpts,N[i],(2*n*n)<<k);
			}
	}
	requested = npts;
	qsort(pts,npts,sizeof(pts[0]),point_cmp);
	for (i=j=0;i<npts;i++)
		if (!j || point_cmp(&pts[j-1],&pts[i])) pts[j++] = pts[i];
	npts = j;
	double t1 = omp_get_wtime();

	// Phase 2: compute SC at the distinct points, largest x first
	ptval = (__typeof__(ptval))malloc(npts*sizeof(mpfi_t));
	int64_t ndone = 0,step = npts/20 > 0 ? npts/20 : 1;
	#pragma omp parallel
	{
		mpfr_set_default_prec(prec);
		#pragma omp for schedule(dynamic,16)
		for (int64_t it=0;it<npts;it++) {
			int64_t i = npts-1-it,d;
			mpfi_init(ptval[i]);
			SC(ptval[i],C,pts[i].u,pts[i].v);
			#pragma omp atomic capture
			d = ++ndone;
			if (verbose && d % step == 0)
				fprintf(stderr,"[%.1fs] sums: %ld/%ld points\n",omp_get_wtime()-t0,d,npts);
		}
	}
	double t2 = omp_get_wtime();
	if (verbose)
		fprintf(stderr,"%ld points requested, %ld distinct; listed in %.1fs, computed in %.1fs\n",
			requested,npts,t1-t0,t2-t1);

	int64_t itemsdone = 0;

	// Phase 3: each (conductor, root number) pair is an independent work
	// item. Items are handed out largest conductor first.
	#pragma omp parallel
	{
		lfactor *Lt[np];
		mpfi_t s1,s2;
		int64_t i,j,k;

		// MPFR's default precision is per thread
		mpfr_set_default_prec(prec);
		mpfi_init(s1); mpfi_init(s2);
		for (k=0;k<maxnsums;k++) mpfi_init(E[k]);
		#pragma omp for schedule(dynamic,1)
		for (int64_t item=0;item<2*l;item++) {
			int w = (item & 1) ? 1 : -1;
			i = l-1-(item>>1);
			for (j=0;j<np;j++)
				Lt[j] = LL[j][ordp(N[i],p[j])];

			nsums = count_sums(N[i],emin2,emax2);
			int64_t qmax = (int64_t)(C*sqrtl(sqrtl(2)*(N[i]<<(nsums-1))));
			fillqlist(qmax);
			fillsmoothlist(qmax);
			for (k=0;k<nsums;k++) {
				trunc_error(s1,C,N[i]<<k,1);
				trunc_error(s2,C,N[i],2<<k); // N/x = 2^{1/4}\sqrt{N/2^{k+1}}
				mpfi_add(E[k],s1,s2);
				for (j=0;j<nsmooth;j++) {
					__uint128_t n = smoothlist[j].n;
					mpfi_set(s1,ptval[lookup((__uint128_t)N[i]<<k,n*n)]);
					mpfi_set(s2,ptval[lookup(N[i],(2*n*n)<<k)]);
					mpfi_mul_si(s2,s2,w);
					mpfi_sub(s1,s1,s2);
					mpfi_div_ui(S[k][j],s1,(uint64_t)n);
				}
			}
#ifndef MPFI_ONLY
			if (nsmooth > mSd) {
				for (k=0;k<maxnsums;k++)
					Sd[k] = (int_double *)realloc((void *)Sd[k],nsmooth*sizeof(int_double));
				mSd = nsmooth;
			}
			// double enclosures of the same values for the smooth numbers
			// s <= Cd*x, with the truncation bound for n > Cd*x
			int64_t qmaxd = (int64_t)(Cd*sqrtl(sqrtl(2)*(N[i]<<(nsums-1))));
			for (nsmoothd=0;nsmoothd<nsmooth&&smoothlist[nsmoothd].n<=qmaxd;nsmoothd++);
			for (k=0;k<nsums;k++) {
				trunc_error(s1,Cd,N[i]<<k,1);
				trunc_error(s2,Cd,N[i],2<<k);
				mpfi_add(s1,s1,s2);
				Ed[k] = to_int_double(s1);
				for (j=0;j<nsmoothd;j++) Sd[k][j] = to_int_double(S[k][j]);
			}
#endif
			rootnumber = w, conductor = N[i], matchseq = 0;
			nfiltered = npassed = nleaves = 0;
			recurse(0,Lt);
			if (verbose) {
				int64_t d;
				#pragma omp atomic capture
				d = ++itemsdone;
				fprintf(stderr,"[%.1fs] search: %ld/%ld items done (N=%ld, eps=%+d, %ld nodes)\n",
					omp_get_wtime()-t0,d,2*l,N[i],w,nfiltered+npassed);
			}
			#pragma omp atomic
			filtered += nfiltered;
			#pragma omp atomic
			passed += npassed;
			#pragma omp atomic
			leaves += nleaves;
		}
		mpfi_clear(s1); mpfi_clear(s2);
	}
	if (verbose)
#ifndef MPFI_ONLY
		fprintf(stderr,"double precision: %ld nodes discarded, %ld kept; %ld leaves checked in MPFI\n",filtered,passed,leaves);
#else
		fprintf(stderr,"%ld nodes discarded, %ld kept; %ld leaves reached\n",filtered,passed,leaves);
#endif
	for (i=0;i<npts;i++) mpfi_clear(ptval[i]);
	free(ptval); free(pts);
	pts = NULL, npts = 0;
	qsort(matches,nmatches,sizeof(matches[0]),match_cmp);

	t = nmatches;
	*res = (match *)0;
	if (nmatches > 0) {
		match *m = (match *)malloc(nmatches*sizeof(m[0]));
		int64_t poly[2*g+1];
		for (k=0;k<nmatches;k++) {
			m[k].cond = matches[k].N;
			m[k].eps = matches[k].eps;
			for (i=0;i<np;i++) {
				m[k].d[i] = min(matches[k].L[i].nexact-1,2*g);
				for (j=0;j<=m[k].d[i];j++)
					poly[j] = matches[k].L[i].a[j].l;
				poly_inv(m[k].polys[i],poly,m[k].d[i],m[k].d[i]+1);
				for (j=m[k].d[i]+1;j<=2*g;j++)
					m[k].polys[i][j] = LONG_MAX;
			}
		}
		*res = m;
	}

	for (i=0;i<nmatches;i++)
		free(matches[i].L);
	nmatches = 0;
	for (i=0;i<np;i++)
		for (j=emin[i];j<=emax[i];j++)
			lfactor_clear(LL[i][j]);
	free(LL);
	free(N);
	return t;
}

// print the distinct conductors among n matches with counts by root number
static void print_conductors(FILE *fp,const match *m,int n) {
	int k,l,count[2];

	for (k=0;k<n;k=l) {
		count[0] = count[1] = 0;
		for (l=k;l<n&&m[l].cond==m[k].cond;l++)
			count[m[l].eps > 0]++;
		fprintf(fp,"  N=%ld: %d matches (%d with eps=-1, %d with eps=+1)\n",
			m[k].cond,l-k,count[0],count[1]);
	}
}

// try to determine the local root number at p
static int local_rootnumber(const int64_t *L,int d,int64_t N,int64_t p) {
	switch (ordp(N,p)) {
	case 0:
		return 1;
	case 1:
		if (d < 2) return 0;
		if (L[1]) return (L[2]+1-p)/L[1];
		if (d < 3) return 0;
		return L[3]/p;
	case 2:
		if (d >= 2 && labs(L[2]) == 1) return L[2];
	default:
		return 0;
	}
}

// fill in the coefficients of L that are determined by the conductor
// exponent and local root number w (0 if unknown); returns the degree, or
// -1 if it is not determined
static int complete_lpoly(int64_t *L,int d,int w,int64_t N,int64_t p) {
	for (int i=d+1;i<=4;i++) L[i] = LONG_MAX;
	switch (ordp(N,p)) {
	case 0:
		if (d >= 1) L[3] = p*L[1];
		L[4] = p*p;
		return 4;
	case 1:
		if (w) {
			L[3] = w*p;
			if (d >= 1) L[2] = w*L[1]+p-1;
		}
		L[4] = 0;
		return 3;
	case 2:
		if (d >= 1 && labs(L[1]) > 2)
			L[2] = p;
		L[3] = L[4] = 0;
		return 2;
	case 3:
		if (p > 5) L[2] = 0;
		L[3] = L[4] = 0;
		if (L[2] == LONG_MAX) return -1;
		return L[2] ? 2 : 1;
	default:
		if (p > 5) L[1] = L[2] = 0;
		L[3] = L[4] = 0;
		if (L[2] == LONG_MAX) return -1;
		if (L[2]) return 2;
		if (L[1] == LONG_MAX) return -1;
		if (L[1]) return 1;
		return 0;
	}
}

static int isprime(int64_t n) {
	if (n < 2) return 0;
	for (int64_t q=2;q*q<=n;q=(q+1)|1)
		if (!(n%q)) return 0;
	return 1;
}

// unitary divisor of n that is a power of its smallest prime factor
static int64_t unitary_divisor(int64_t n) {
	for (int64_t q=2;q*q<=n;q=(q+1)|1)
		if (!(n%q)) {
			int64_t r;
			for (r=q;!(n/r%q);r*=q);
			return r;
		}
	return n;
}

// read [a_1,a_2,...] from fp; returns the number of coefficients
static int64_t read_prefix(int64_t **res,FILE *fp) {
	int64_t n=0,m=0,*A=NULL;
	int c;

	while ((c=getc(fp)) != EOF && c != '[');
	if (c == EOF) return 0;
	for (;;) {
		long v;
		if (fscanf(fp," %ld",&v) != 1) break;
		if (n == m) {
			m = m ? 2*m : 1024;
			A = (__typeof__(A))realloc(A,m*sizeof(A[0]));
		}
		A[n++] = v;
		while ((c=getc(fp)) != EOF && isspace(c));
		if (c != ',') break;
	}
	*res = A;
	return n;
}

// Read L-polynomial data, one prime per line (optionally in brackets). A line
// p,a1[,a2] for a good prime means L_p(T) = 1+a1 T+a2 T^2+p a1 T^3+p^2 T^4,
// where a2 may be omitted if p^2 exceeds the bound; this is the output format
// of smalljac's lpdata, whose header line [curve] lo hi gives the bound hi
// (without a header we take the bound to be the largest p). A line
// p,c1,...,cd gives the complete L-polynomial 1+c1 T+...+cd T^d; this is
// the form for every p dividing N0, and for any p when d = 4. Sets *res to
// the corresponding a_n, *primes to a sorted list of the primes present
// (terminated by 0), and returns the number of coefficients.
static int int64cmp3(const void *X,const void *Y) {
	const int64_t *x=(const int64_t *)X,*y=(const int64_t *)Y;
	return (x[0] > y[0]) - (x[0] < y[0]);
}

static int64_t read_lpdata(int64_t **res,int64_t **primes,FILE *fp) {
	char *line = NULL;
	size_t len = 0;
	int64_t bound=0,n=0,m=0,(*L)[2*g+2]=NULL;

	while (getline(&line,&len,fp) >= 0) {
		char *s = line, *t;
		long v[2*g+2];
		int k;
		while (isspace(*s)) s++;
		if (!*s) continue;
		if (*s == '[' && (t=strchr(s,']')) && sscanf(t+1,"%ld %ld",&v[0],&v[1]) == 2) {
			bound = v[1]; // lpdata header
			continue;
		}
		if (*s == '[') s++;
		for (k=0;k<2*g+2;k++) {
			if (sscanf(s,"%ld",&v[k]) != 1) break;
			while (*s && *s != ',') s++;
			if (*s == ',') s++;
		}
		// lines at the unknown primes (e.g. their L-factors) are ignored
		int unknown = 0;
		for (int i=0;i<np;i++) unknown |= (k >= 1 && v[0] == p[i]);
		if (unknown) continue;
		int full = (k == 2*g+1 || (k >= 1 && !(N0 % v[0])));
		if (k < 1 || (!full && (k < 2 || k > 3))) {
			fprintf(stderr,"bad L-polynomial line: %s",line);
			exit(1);
		}
		if (n == m) {
			m = m ? 2*m : 1024;
			L = (__typeof__(L))realloc(L,m*sizeof(L[0]));
		}
		// L[n] = p, then the coefficients 1,c1,...,c4 of L_p (LONG_MAX if unknown)
		L[n][0] = v[0], L[n][1] = 1;
		for (int j=1;j<=2*g;j++) L[n][j+1] = LONG_MAX;
		if (full) {
			for (int j=1;j<=2*g;j++) L[n][j+1] = (j < k) ? v[j] : 0;
		} else {
			L[n][2] = v[1];
			if (k == 3) {
				L[n][3] = v[2], L[n][4] = v[0]*v[1], L[n][5] = v[0]*v[0];
			}
		}
		n++;
	}
	free(line);
	qsort(L,n,sizeof(L[0]),int64cmp3);
	if (!bound && n) bound = L[n-1][0];
	// if a2 is missing at some p with p^2 <= bound, the data only determine
	// a_n for n < p^2
	for (int64_t i=0;i<n;i++)
		if (L[i][3] == LONG_MAX && L[i][0]*L[i][0] <= bound)
			bound = L[i][0]*L[i][0]-1;

	int64_t *A = (int64_t *)calloc(bound,sizeof(A[0]));
	A[0] = 1;
	*primes = (__typeof__(*primes))malloc((n+1)*sizeof(int64_t));
	for (int64_t i=0;i<n;i++) {
		int64_t q = L[i][0],*f = L[i]+1,Linv[64];
		int k = logp(bound,q),d;
		(*primes)[i] = q;
		if (k < 1) continue;
		for (d=0;d<2*g&&f[d+1]!=LONG_MAX;d++);
		assert(d >= k || d == 2*g);
		poly_inv(Linv,f,d,k+1);
		for (int j=1,r=q;j<=k;j++,r*=q)
			A[r-1] = Linv[j];
	}
	(*primes)[n] = 0;
	for (int64_t r=2;r<=bound;r++) {
		int64_t q = unitary_divisor(r);
		if (q < r) A[r-1] = A[q-1]*A[r/q-1];
	}
	free(L);
	*res = A;
	return bound;
}

int main(int argc,char *argv[]) {
	int64_t U,Nmax,N,*A,ncoeffs;
	int emin[maxnp],emax[maxnp],eps,r,k;

	int64_t outlen = 0; // length of the output prefix (0 means all)
	while (argc > 1 && argv[1][0] == '-') {
		if (!strcmp(argv[1],"-D") && argc > 2) {
			Cd = atoi(argv[2]);
			assert(Cd > 0);
			argc--, argv++;
		} else if (!strcmp(argv[1],"-C") && argc > 2) {
			C = atoi(argv[2]);
			assert(C > 0);
			argc--, argv++;
		} else if (!strcmp(argv[1],"-n") && argc > 2) {
			outlen = atol(argv[2]);
			argc--, argv++;
		} else if (!strcmp(argv[1],"-t") && argc > 2) {
			T = atoi(argv[2]);
			assert(T >= 0 && T < maxnsums);
			argc--, argv++;
		} else if (!strcmp(argv[1],"-v"))
			verbose = 1;
		else
			break;
		argc--, argv++;
	}
	// the smooth numbers are listed only up to C*x, so the double-precision
	// sums must not go beyond that
	if (Cd > C) Cd = C;
	mpz_t D;
	mpz_init(D);
	int64_t Nmin = 1;
	if (argc == 5) {
		// U Nmin Nmax file: remove Nmin from the argument list
		if (sscanf(argv[2],"%ld",&Nmin) != 1 || Nmin < 1) argc = 0;
		argv[2] = argv[3], argv[3] = argv[4];
		argc--;
	}
	if (argc != 4 || mpz_set_str(D,argv[1],10) || mpz_sgn(D) <= 0
	|| sscanf(argv[2],"%ld",&Nmax) != 1 || Nmax < 1) {
		printf("usage: badfactors [-C c] [-D c] [-t T] [-n M] [-v] U [Nmin] Nmax file\n");
		printf("  The primes dividing U have unknown Euler factors, with conductor\n");
		printf("  exponents between those of Nmin (default 1) and Nmax; the other\n");
		printf("  prime factors of Nmax have known Euler factors and exponents.\n");
		printf("  The file contains either\n");
		printf("  a prefix [a_1,a_2,...], of which only a_n with (n,U)=1 are used,\n");
		printf("  or L-polynomials p,a1[,a2] at the good primes, as output by\n");
		printf("  smalljac's lpdata, and p,c1,...,cd at the known bad primes\n");
		printf("  (lines at the primes dividing U are ignored).\n");
		printf("  -t T adds evaluation points\n");
		printf("  x = 2^{1/4}sqrt(2^k N) for k <= T (default 0), -n M limits the output\n");
		printf("  prefix to a_1,...,a_M, and -v prints every match.\n");
		return 0;
	}

	// unknown primes, with Brumer-Kramer bounds on the conductor exponents
	mpz_abs(D,D);
	for (np=0,r=2;r<1000000 && mpz_cmp_ui(D,(unsigned long)r*r)>=0;r=(r+1)|1)
		if (mpz_divisible_ui_p(D,r)) {
			assert(np < maxnp);
			p[np++] = r;
			do mpz_divexact_ui(D,D,r); while (mpz_divisible_ui_p(D,r));
		}
	if (mpz_cmp_ui(D,1) > 0) {
		if (!mpz_fits_slong_p(D) || !mpz_probab_prime_p(D,40)) {
			printf("cannot factor U\n");
			return 0;
		}
		assert(np < maxnp);
		p[np++] = mpz_get_si(D);
	}
	// U is now only needed through its prime divisors
	for (U=1,r=0;r<np;r++) U *= p[r];
	mpz_clear(D);
	for (N0=Nmax,r=0;r<np;r++)
		while (!(N0 % p[r])) N0 /= p[r];
	for (int i=0;i<np;i++) {
		emin[i] = ordp(Nmin,p[i]);
		emax[i] = ordp(Nmax,p[i]);
		int bk = (p[i] == 2) ? 20 : (p[i] == 3) ? 10 : (p[i] == 5) ? 9 : 4;
		if (emax[i] > bk) emax[i] = bk;
		if (emin[i] > emax[i]) {
			printf("exponent of Nmin exceeds that of Nmax at p=%ld\n",p[i]);
			return 0;
		}
	}
	for (Nmax=N0,r=0;r<np;r++)
		for (int e=0;e<emax[r];e++) Nmax *= p[r];

	// a flat prefix starts with a_1 = 1, whereas L-polynomial data starts
	// with a header or a prime
	FILE *fp = fopen(argv[3],"r");
	if (!fp) { printf("failed to open file %s\n",argv[3]); return 0; }
	int64_t *primes = NULL,first = 0;
	int c;
	while ((c=getc(fp)) != EOF && (isspace(c) || c == '['));
	ungetc(c,fp);
	if (fscanf(fp,"%ld",&first) != 1) first = 0;
	rewind(fp);
	if (first == 1)
		ncoeffs = read_prefix(&A,fp);
	else
		ncoeffs = read_lpdata(&A,&primes,fp);
	fclose(fp);
	if (ncoeffs <= 0) { printf("failed to read %s\n",argv[3]); return 0; }

#ifndef MPFI_ONLY
	platt_init();
#endif
#ifdef NO_K0TAB
	prec = K0PREC;
#else
	prec = K0tab_init();
#endif
	// the largest point of evaluation is x = 2^{1/4}\sqrt{2^T Nmax}
	mpfr_set_default_prec(prec);
	assert(Nmax < (INT64_MAX>>T));
	nmax = trunc_point(C,Nmax<<T,1);
	if (nmax > ncoeffs) {
		printf("prefix too short: need a_n for n <= %ld\n",nmax);
		return 0;
	}
	a = (__typeof__(a))calloc(nmax+1,sizeof(a[0]));
	for (int64_t n=1;n<=nmax;n++)
		if (gcd(n,U) == 1) a[n] = A[n-1];
	if (primes) {
		// every good prime up to nmax must be present in the data
		int64_t i = 0;
		for (int64_t q=2;q<=nmax;q++)
			if (isprime(q) && U % q) {
				while (primes[i] && primes[i] < q) i++;
				if (primes[i] != q) {
					printf("no L-polynomial for p=%ld in %s\n",q,argv[3]);
					return 0;
				}
			}
	}

	match *m;
	r = badfactors(&m,emin,emax);
	if (verbose)
		for (int k=0;k<r;k++) {
			fprintf(stderr,"match %d: N=%ld, eps=%d:",k+1,m[k].cond,m[k].eps);
			for (int i=0;i<np;i++) {
				fprintf(stderr," L%ld=[",p[i]);
				for (int j=0;j<=m[k].d[i];j++)
					fprintf(stderr,"%ld%s",m[k].polys[i][j],j<m[k].d[i]?",":"");
				fprintf(stderr,"%s]",m[k].d[i]<2*g?",...":"");
			}
			fprintf(stderr,"\n");
		}
	// The conductor and root number are determined if they are the same for
	// all matches. In that case we complete each match's L-factors as far as
	// the conductor exponents and local root numbers allow, print what all
	// matches agree on (? for unknown coefficients), and print the prefix
	// a_1,...,a_outlen if and only if every value is known.
	for (k=1;k<r&&m[k].cond==m[0].cond&&m[k].eps==m[0].eps;k++);
	if (r == 0) {
		fprintf(stderr,"failed!\n");
		return 0;
	}
	if (k < r) {
		fprintf(stderr,"Too many matches (%d), could not determine conductor.\n",r);
		print_conductors(stderr,m,r);
		return 0;
	}
	N = m[0].cond, eps = m[0].eps;
	fprintf(stderr,"r=%d, N=%ld, eps=%d:\n",r,N,eps);
	if (r > 1) fprintf(stderr,"Determined conductor uniquely, but found multiple matches.\n");

	// product of the local root numbers at the primes dividing N0, computed
	// from their L-polynomials (0 if any of them is not determined)
	int w0 = 1;
	for (int64_t q=2,M=N0;M>1;q++)
		if (!(M % q)) {
			int kq = logp(ncoeffs,q);
			if (kq > 2*g) kq = 2*g;
			int64_t s[2*g+1],Lq[2*g+1],qj = 1;
			for (int j=0;j<=kq;j++,qj*=q) s[j] = A[qj-1];
			poly_inv(Lq,s,kq,kq+1);
			int wq = local_rootnumber(Lq,kq,N,q);
			w0 = wq ? w0*wq : 0;
			while (!(M % q)) M /= q;
		}

	for (k=0;k<r;k++) {
		// local root numbers, with at most one at a prime dividing U
		// deduced from eps and those at the primes dividing N0
		int w[np],j=0,count=0,prod=eps*w0;
		for (int i=0;i<np;i++)
			if (!(w[i]=local_rootnumber(m[k].polys[i],m[k].d[i],N,p[i])))
				j = i, count++;
			else
				prod *= w[i];
		if (count == 1 && w0) w[j] = prod;
		for (int i=0;i<np;i++)
			m[k].d[i] = complete_lpoly(m[k].polys[i],m[k].d[i],w[i],N,p[i]);
	}

	if (outlen > ncoeffs) {
		fprintf(stderr,"%s has only %ld coefficients, fewer than -n %ld\n",argv[3],ncoeffs,outlen);
		return 0;
	}
	if (outlen <= 0) outlen = ncoeffs;
	int found_all = 1;
	for (int i=0;i<np;i++) {
		// coefficients on which all matches agree, and the common degree
		int64_t L[2*g+1];
		int td = m[0].d[i],j,known;
		for (j=0;j<=2*g;j++) {
			L[j] = m[0].polys[i][j];
			for (k=1;k<r;k++)
				if (m[k].polys[i][j] != L[j]) L[j] = LONG_MAX;
		}
		for (k=1;k<r;k++)
			if (m[k].d[i] != td) td = -1;
		for (known=0;known<=2*g&&L[known]!=LONG_MAX;known++);

		int dd = (td >= 0) ? td : known-1;
		fprintf(stderr,"  L%ld=[",p[i]);
		for (j=0;j<=dd;j++) {
			if (L[j] == LONG_MAX) fprintf(stderr,"?");
			else fprintf(stderr,"%ld",L[j]);
			if (j < dd) fprintf(stderr,",");
		}
		if (td >= 0)
			fprintf(stderr,"], degree %d\n",td);
		else
			fprintf(stderr,"%s], degree unknown\n",dd >= 0 ? ",?" : "?");

		// a(p^j) is known for all j if L is, and otherwise for j < known
		int l = logp(outlen,p[i]);
		int64_t Linv[l+1],q;
		if (td >= 0 && known > td)
			poly_inv(Linv,L,td,l+1);
		else {
			poly_inv(Linv,L,known-1,l+1);
			if (known <= l) found_all = 0;
		}
		for (j=1,q=p[i];j<=l;j++,q*=p[i])
			A[q-1] = Linv[j];
	}
	if (found_all) {
		for (int64_t n=1;n<=outlen;n++) {
			int64_t q = unitary_divisor(n);
			if (q < n) A[n-1] = A[q-1]*A[n/q-1];
			printf("%s%ld",n==1 ? "[" : ",",A[n-1]);
		}
		printf("]\n");
	}
	free(m);
	return 0;
}
