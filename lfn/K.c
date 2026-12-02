// K0K1(K0,K1,y): rigorous enclosures of K_0(y) and K_1(y) for real y > 0, at
// the precision of y, by the trapezoidal rule of Lemma 3.2 (lem:quadrature in
// the paper), with the step delta, the number of nodes N and the error bounds
// given there.
//
// Two implementations of the same formulas:
//   default:            arb ball arithmetic internally; cosh(n delta) from the
//                       powers of q = e^delta, so each node needs a single
//                       exponential; and the n-th term is computed with only the
//                       precision it needs, about prec - (y cosh(n delta)-y)/log 2
//                       bits (the precisions are chosen in double arithmetic,
//                       which does not affect rigour). About 7-10 times faster.
//   -DK0K1_REFERENCE:   the original MPFI implementation.
#include <math.h>
#include <mpfi.h>

#if defined(K0K1_REFERENCE)
// reference implementation (MPFI)
void K0K1(mpfi_t K0,mpfi_t K1,mpfi_srcptr y) {
	mpfi_t delta,u,t0,t1,s0,s1,e0,e1;
	double yd,dd,cd;
	mpfr_prec_t prec;
	int n,M;

	prec = mpfi_get_prec(y)+20;
	mpfi_init2(delta,prec); mpfi_init2(u,prec);
	mpfi_init2(t0,prec); mpfi_init2(t1,prec);
	mpfi_init2(s0,prec); mpfi_init2(s1,prec);
	mpfi_init2(e0,prec); mpfi_init2(e1,prec);

	yd = mpfi_get_d(y);
	dd = M_PI*M_PI/(yd-1.5*log(yd)+M_LN2*prec);
	cd = 1 + prec*M_LN2/yd;
	cd += log(cd)/yd;
	M = (int)ceil(acosh(cd)/dd);
	mpfi_set_d(delta,dd);

	mpfi_neg(t0,y); mpfi_exp(s0,t0);
	mpfi_mul_2si(s0,s0,-1); mpfi_set(s1,s0);
	for (n=1;n<=M;n++) {
		mpfi_mul_ui(u,delta,n);
		mpfi_cosh(t1,u);
		mpfi_mul(t0,t1,y);
		mpfi_neg(t0,t0);
		mpfi_exp(t0,t0);
		mpfi_add(s0,s0,t0);
		mpfi_mul(t1,t1,t0);
		mpfi_add(s1,s1,t1);
	}
	mpfi_mul(s0,s0,delta);
	mpfi_mul(s1,s1,delta);

	mpfi_sinh(e0,u);
	mpfi_mul(e0,e0,y);
	mpfi_tanh(e1,u);
	mpfi_sub(e1,e0,e1);
	mpfi_mul(e0,e0,delta);
	mpfi_mul(e1,e1,delta);
	mpfi_expm1(e0,e0);
	mpfi_expm1(e1,e1);
	mpfi_div(e0,t0,e0);
	mpfi_div(e1,t1,e1);
	mpfi_mul(e0,e0,delta);
	mpfi_mul(e1,e1,delta);
	mpfi_put_ui(e0,0);
	mpfi_put_ui(e1,0);
	mpfi_add(s0,s0,e0);
	mpfi_add(s1,s1,e1);

	mpfi_const_pi(t0);
	mpfi_div(u,t0,delta);
	mpfi_sqr(e1,u);
	mpfi_mul_2ui(e1,e1,2); // (2*pi/delta)^2
	mpfi_mul(u,u,t0);
	mpfi_neg(u,u);
	mpfi_exp(u,u); // exp(-pi^2/delta)

	mpfi_add_ui(t1,u,1);
	mpfi_mul(e1,e1,t1);
	mpfi_ui_sub(t0,1,u);
	mpfi_sqr(e0,t0);
	mpfi_mul(t0,t0,e0);
	mpfi_mul_ui(e0,e0,17);
	mpfi_mul_2si(e0,e0,-3);
	mpfi_add(e0,e0,e1);
	mpfi_sqr(t1,y);
	mpfi_mul(t0,t0,t1);
	mpfi_div(e0,e0,t0);
	
	mpfi_const_pi(t0);
	mpfi_mul(e0,e0,t0);
	mpfi_set_ui(t0,2);
	mpfi_sqrt(t0,t0);
	mpfi_mul(e0,e0,t0);
	mpfi_mul(e0,e0,u);

	mpfi_neg(e1,e0);
	mpfi_put(e0,e1);
	mpfi_add(K0,s0,e0);
	mpfi_add(K1,s1,e0);

	mpfi_clear(delta); mpfi_clear(u);
	mpfi_clear(t0); mpfi_clear(t1);
	mpfi_clear(s0); mpfi_clear(s1);
	mpfi_clear(e0); mpfi_clear(e1);
}
#else
// fast implementation (arb ball arithmetic, same quadrature and bounds)
#include <arb.h>

void K0K1(mpfi_t K0,mpfi_t K1,mpfi_srcptr yi) {
	slong prec = mpfi_get_prec(yi)+20;
	arb_t y,delta,q,qi,qn,qin,c,arg,s0,s1,t0,t1,u,e0,e1;
	double yd,dd,cd;
	mag_t m;
	int n,M;

	// step delta and number of nodes M, exactly as in the reference version
	yd = mpfi_get_d(yi);
	dd = M_PI*M_PI/(yd-1.5*log(yd)+M_LN2*prec);
	cd = 1 + prec*M_LN2/yd;
	cd += log(cd)/yd;
	M = (int)ceil(acosh(cd)/dd);
	// slack (in bits) for the tapered terms: M terms, and the error in the
	// argument of the exponential is amplified by its size
	slong slack = (slong)ceil(log2((double)M))+8;

	arb_init(y); arb_init(delta); arb_init(q); arb_init(qi);
	arb_init(qn); arb_init(qin); arb_init(c); arb_init(arg);
	arb_init(s0); arb_init(s1); arb_init(t0); arb_init(t1);
	arb_init(u); arb_init(e0); arb_init(e1);
	mag_init(m);

	arb_set_interval_mpfr(y,&yi->left,&yi->right,prec);
	arb_set_d(delta,dd);
	arb_exp(q,delta,prec);
	arb_inv(qi,q,prec);
	arb_one(qn); arb_one(qin);

	arb_neg(t0,y); arb_exp(s0,t0,prec);
	arb_mul_2exp_si(s0,s0,-1); arb_set(s1,s0);
	for (n=1;n<=M;n++) {
		arb_mul(qn,qn,q,prec);
		arb_mul(qin,qin,qi,prec);
		arb_add(c,qn,qin,prec);
		arb_mul_2exp_si(c,c,-1); // cosh(n delta)
		arb_mul(arg,c,y,prec);

		// precision for exp(-y cosh(n delta)) and cosh(n delta) exp(-y cosh(n delta)):
		// their errors should be << 2^-prec e^-y / M
		double ad = arf_get_d(arb_midref(arg),ARF_RND_NEAR);
		double chd = arf_get_d(arb_midref(c),ARF_RND_NEAR);
		slong b = prec - (slong)floor((ad-yd)/M_LN2)
			+ (slong)ceil(log2(ad+1)+log2(chd)) + slack;
		if (b < 64) b = 64;
		if (b > prec) b = prec;

		arb_neg(t0,arg);
		arb_exp(t0,t0,b);
		arb_add(s0,s0,t0,prec);
		arb_mul(t1,c,t0,b);
		arb_add(s1,s1,t1,prec);
	}
	// now t0 = exp(-y cosh(M delta)), t1 = cosh(M delta) exp(-y cosh(M delta))
	arb_mul(s0,s0,delta,prec);
	arb_mul(s1,s1,delta,prec);

	// tails n > M, with sinh(M delta) = (q^M-q^-M)/2 and tanh = sinh/cosh
	arb_sub(e0,qn,qin,prec); arb_mul_2exp_si(e0,e0,-1);
	arb_div(e1,e0,c,prec);
	arb_mul(e0,e0,y,prec);
	arb_sub(e1,e0,e1,prec);
	arb_mul(e0,e0,delta,prec);
	arb_mul(e1,e1,delta,prec);
	arb_expm1(e0,e0,prec);
	arb_expm1(e1,e1,prec);
	arb_div(e0,t0,e0,prec);
	arb_div(e1,t1,e1,prec);
	arb_mul(e0,e0,delta,prec);
	arb_mul(e1,e1,delta,prec);
	arb_zero(u);
	arb_union(e0,e0,u,prec);
	arb_union(e1,e1,u,prec);
	arb_add(s0,s0,e0,prec);
	arb_add(s1,s1,e1,prec);

	// Poisson terms: bound for K_1 (which also bounds the one for K_0)
	arb_const_pi(t0,prec);
	arb_div(u,t0,delta,prec);
	arb_sqr(e1,u,prec);
	arb_mul_2exp_si(e1,e1,2); // (2*pi/delta)^2
	arb_mul(u,u,t0,prec);
	arb_neg(u,u);
	arb_exp(u,u,prec); // exp(-pi^2/delta)

	arb_add_ui(t1,u,1,prec);
	arb_mul(e1,e1,t1,prec);
	arb_sub_ui(t0,u,1,prec);
	arb_neg(t0,t0); // 1-u
	arb_sqr(e0,t0,prec);
	arb_mul(t0,t0,e0,prec);
	arb_mul_ui(e0,e0,17,prec);
	arb_mul_2exp_si(e0,e0,-3);
	arb_add(e0,e0,e1,prec);
	arb_sqr(t1,y,prec);
	arb_mul(t0,t0,t1,prec);
	arb_div(e0,e0,t0,prec);

	arb_const_pi(t0,prec);
	arb_mul(e0,e0,t0,prec);
	arb_sqrt_ui(t0,2,prec);
	arb_mul(e0,e0,t0,prec);
	arb_mul(e0,e0,u,prec);

	arb_get_mag(m,e0); // upper bound for |e0|
	arb_add_error_mag(s0,m);
	arb_add_error_mag(s1,m);
	arb_get_interval_mpfr(&K0->left,&K0->right,s0);
	arb_get_interval_mpfr(&K1->left,&K1->right,s1);

	mag_clear(m);
	arb_clear(y); arb_clear(delta); arb_clear(q); arb_clear(qi);
	arb_clear(qn); arb_clear(qin); arb_clear(c); arb_clear(arg);
	arb_clear(s0); arb_clear(s1); arb_clear(t0); arb_clear(t1);
	arb_clear(u); arb_clear(e0); arb_clear(e1);
}
#endif
