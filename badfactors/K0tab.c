// Fast rigorous evaluation of K_0(y) for real y > 0 at a fixed precision
// (K0PREC bits), using local approximations precomputed by K0gen (see
// K0gen.c for details) in three regimes:
//
// (1) 0 < y <= 1: the power-log series about 0,
//       K_0(y) = \sum_{j>=0} (c+H_j-\log y) (y/2)^{2j}/j!^2,
//     where c = \log2-\gamma and H_j = 1+1/2+...+1/j. For j > N the terms
//     divided by y^{2N} are increasing on (0,2e^{1/2-\gamma}), so the tail is
//     between 0 and y^{2N} times its value T at y = 1, and the terms of T
//     decrease at least geometrically with ratio 1/(2(N+2)^2).
//
// (2) 1 <= y <= min(ymax,Y2): Taylor polynomials of degree L about the centers
//     y_i = 1+(2i+1)h, valid on [y_i-h,y_i+h], with coefficients
//       K_0^{(k)}(y)/k! = (-1/2)^k/k! \sum_{j=0}^k \binom{k}{j} K_{|k-2j|}(y),
//     where K_\nu is obtained from K_0 and K_1 (computed by K.c) by the upward
//     recurrence. Since (-1)^k K_0^{(k)}(y) = \int_0^\infty \cosh^k(t)
//     e^{-y\cosh t} dt is decreasing in y, the same sum at y_{i-1} = y_i-2h
//     bounds |K_0^{(L+1)}| on the whole interval, giving the Lagrange
//     remainder. The spacing h = 2^-hbits is a parameter of K0gen.
//
// (3) y >= Y2: the asymptotic expansion [DLMF 10.40.2]
//       K_0(y) = \sqrt{\pi/(2y)} e^{-y} (\sum_{k<l} a_k/y^k + R_l),
//     a_k = (-1)^k ((2k-1)!!)^2/(k! 8^k), where R_l is bounded by the first
//     neglected term and has the same sign [DLMF 10.40(ii)].
//
// The tables (intervals with exact binary endpoints) are converted to arb
// balls once by K0tab_init, and the evaluation is carried out in arb ball
// arithmetic at working precision K0PREC; the polynomials are evaluated as dot
// products with the powers of the argument. The results are rigorous
// enclosures, with relative width at most about 2^{7-K0PREC}. An argument outside
// the three regimes, or straddling a boundary between them or between two
// centers, is passed to K0K1 (K.c).

#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include "lfn.h"
#include <arb.h>
#include "K0data.c"

static const slong wp = K0PREC; // working precision
static mag_t tol; // target relative error

// regime (1)
static arb_ptr A,B; // A[0..K0N], B[0..K0N]; A_N includes the tail

// regime (2)
static double h,Ytab; // spacing of the centers is 2h; Taylor regime 1 <= y <= Ytab
static struct {
	int L;
	arb_ptr c; // Taylor coefficients c[0..L]
	arb_t err; // remainder
} centers[K0NCENTERS];

// regime (3)
static arb_t sqrt_pi_2;

static slong maxlen; // longest polynomial, for the buffer of powers

static void set_ball(arb_t x,const char *const *s) {
	mpfr_t l,r;
	mpfr_init2(l,K0PREC+32); mpfr_init2(r,K0PREC+32);
	assert(mpfr_set_str(l,s[0],16,MPFR_RNDD) == 0);
	assert(mpfr_set_str(r,s[1],16,MPFR_RNDU) == 0);
	arb_set_interval_mpfr(x,l,r,wp);
	mpfr_clear(l); mpfr_clear(r);
}

// Load the tables; returns the precision K0PREC.
mpfr_prec_t K0tab_init(void) {
	int i,j,k;

	mag_init(tol);
	mag_set_ui_2exp_si(tol,1,-K0PREC);
	A = _arb_vec_init(K0N+1);
	B = _arb_vec_init(K0N+1);
	for (j=0;j<=K0N;j++) {
		set_ball(A+j,K0A+2*j);
		set_ball(B+j,K0B+2*j);
	}
	maxlen = K0N+1;
	h = exp2(-K0HBITS);
	Ytab = 1+2*h*K0NCENTERS;
	for (i=k=0;i<K0NCENTERS;i++) {
		centers[i].L = K0L[i];
		arb_init(centers[i].err);
		set_ball(centers[i].err,K0err+2*i);
		centers[i].c = _arb_vec_init(K0L[i]+1);
		for (j=0;j<=K0L[i];j++,k++)
			set_ball(centers[i].c+j,K0c+2*k);
		if (K0L[i]+1 > maxlen) maxlen = K0L[i]+1;
	}
	arb_init(sqrt_pi_2);
	arb_const_pi(sqrt_pi_2,wp);
	arb_mul_2exp_si(sqrt_pi_2,sqrt_pi_2,-1);
	arb_sqrt(sqrt_pi_2,sqrt_pi_2,wp);
	return K0PREC;
}

// buffer for the powers of the argument, one per thread (never freed)
static _Thread_local arb_ptr pw;

// \sum_{k<len} c[k] t^k
static void poly_eval(arb_t res,arb_srcptr c,slong len,const arb_t t) {
	if (!pw) pw = _arb_vec_init(maxlen);
	_arb_vec_set_powers(pw,t,len,wp);
	arb_dot(res,NULL,0,c,1,pw,1,len,wp);
}

static void eval_small(arb_t res,const arb_t y) {
	arb_t u,l,r;
	arb_init(u); arb_init(l); arb_init(r);
	arb_sqr(u,y,wp);
	arb_log(l,y,wp);
	poly_eval(res,A,K0N+1,u);
	poly_eval(r,B,K0N+1,u);
	arb_mul(r,r,l,wp);
	arb_sub(res,res,r,wp);
	arb_clear(u); arb_clear(l); arb_clear(r);
}

// returns 0 on success, -1 if the series doesn't reach the target accuracy
static int eval_large(arb_t res,const arb_t y,double ylo) {
	arb_t term,sum,t,inv;
	mag_t m;
	int k,ok = 0;

	arb_init(term); arb_init(sum); arb_init(t); arb_init(inv);
	mag_init(m);
	arb_inv(inv,y,wp);
	arb_one(term);
	arb_zero(sum);
	for (k=1;;k++) {
		arb_add(sum,sum,term,wp);
		// a_k/y^k = a_{k-1}/y^{k-1} * (-(2k-1)^2)/(8ky)
		arb_mul(term,term,inv,wp);
		arb_mul_si(term,term,-(2*k-1)*(2*k-1),wp);
		arb_div_ui(term,term,8*k,wp);
		arb_get_mag(m,term);
		mag_mul_2exp_si(m,m,1);
		if (mag_cmp(m,tol) <= 0) break;
		if (ylo < k/2.0) { ok = -1; break; } // diverging
	}
	if (!ok) {
		// the remainder is between 0 and the first neglected term
		arb_zero(t);
		arb_union(term,term,t,wp);
		arb_add(sum,sum,term,wp);
		// times \sqrt{\pi/(2y)} e^{-y}
		arb_sqrt(t,y,wp);
		arb_div(t,sqrt_pi_2,t,wp);
		arb_mul(sum,sum,t,wp);
		arb_neg(t,y);
		arb_exp(t,t,wp);
		arb_mul(res,sum,t,wp);
	}
	arb_clear(term); arb_clear(sum); arb_clear(t); arb_clear(inv);
	mag_clear(m);
	return ok;
}

// K_0(y) for a ball y > 0, at working precision K0PREC
void K0tab(arb_t res,const arb_t y) {
	arf_t b;
	double ylo,yhi;

	// outward double bounds for y, used only to choose the regime
	arf_init(b);
	arb_get_lbound_arf(b,y,53);
	ylo = arf_get_d(b,ARF_RND_FLOOR);
	arb_get_ubound_arf(b,y,53);
	yhi = arf_get_d(b,ARF_RND_CEIL);
	arf_clear(b);
	assert(ylo > 0);

	if (yhi <= 1) {
		eval_small(res,y);
		return;
	}
	if (ylo >= 1 && yhi <= Ytab) {
		int i = (int)floor((ylo-1)/(2*h));
		if (i >= K0NCENTERS) i = K0NCENTERS-1;
		double lo = 1+2*i*h;
		if (ylo >= lo && yhi <= lo+2*h) {
			arb_t t;
			arb_init(t);
			arb_set_d(t,lo+h); // exact
			arb_sub(t,y,t,wp);
			poly_eval(res,centers[i].c,centers[i].L+1,t);
			arb_add(res,res,centers[i].err,wp);
			arb_clear(t);
			return;
		}
	}
	if (ylo >= K0Y2 && !eval_large(res,y,ylo))
		return;
	// fall back to K.c (e.g. if y straddles a boundary)
	mpfi_t yi,K0,K1;
	mpfi_init2(yi,wp); mpfi_init2(K0,wp); mpfi_init2(K1,wp);
	arb_get_interval_mpfr(&yi->left,&yi->right,y);
	K0K1(K0,K1,yi);
	arb_set_interval_mpfr(res,&K0->left,&K0->right,wp);
	mpfi_clear(yi); mpfi_clear(K0); mpfi_clear(K1);
}

// the same for MPFI intervals
void K0tab_mpfi(mpfi_ptr res,mpfi_srcptr y) {
	arb_t yb,r;
	arb_init(yb); arb_init(r);
	arb_set_interval_mpfr(yb,&y->left,&y->right,wp);
	K0tab(r,yb);
	arb_get_interval_mpfr(&res->left,&res->right,r);
	arb_clear(yb); arb_clear(r);
}
