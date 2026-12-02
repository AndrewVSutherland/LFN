#ifndef EF_COMMON_C
#define EF_COMMON_C

// Terms of the explicit formula shared by ef and eflp, which include this file.
// They are accumulated in traces[0..2K], indexed by multiples of
// delta = log(M)/(2K+1), where M = Mprime^Mval is the first prime power beyond
// the known coefficients.

#include <stdint.h>
#include <arb_hypgeom.h>

#define arb_get_d(x) arf_get_d(arb_midref(x),ARF_RND_NEAR)

#define K 100
static const long prec = 64;
static arb_t delta,deltainv,*traces;
static uint32_t Mprime;
static int Mval;

static int is_prime_power(uint32_t *p,int *e,uint64_t x) {
	for (uint32_t q=2;(uint64_t)q*q<=x;q=(q+1)|1)
		if (!(x%q)) {
			int k = 0;
			do x /= q, k++; while (!(x%q));
			if (x == 1) {
				*p = q, *e = k;
				return 1;
			}
			return 0;
		}
	if (x > 1) {
		*p = x, *e = 1;
		return 1;
	}
	return 0;
}

static long arbfloor(arb_srcptr x,long pr) {
	static int init;
	static arb_t t1,t2;
	long n;

	if (!init) {
		arb_init(t1);
		arb_init(t2);
		init = 1;
	}
	n = (long)floor(arb_get_d(x));
	arb_sub_si(t1,x,n+1,pr);
	arb_sub_si(t2,x,n,pr);
	if (!arb_is_negative(t1) || !arb_is_nonnegative(t2)) {
		printf("call to arbfloor straddles an integer: ");
		arb_printd(x,20);
		printf("\n");
		exit(0);
	}
	return n;
}

static void F(arb_t res,arb_srcptr x,int grh) {
	static arb_t t1,t2;
	static int init;
	if (!init) {
		arb_init(t1);
		arb_init(t2);
		init = 1;
	}
	arb_neg(res,x);
	arb_exp(res,res,prec); // e^{-x}
	arb_hypgeom_dilog(t1,res,prec); // Li_2(e^{-x})
	if (grh) {
		arb_sqrt(res,res,prec); // e^{-x/2}
		arb_hypgeom_dilog(t2,res,prec); // Li_2(e^{-x/2})
		arb_submul_ui(res,t2,2,prec);
		arb_mul_2exp_si(res,res,2);
		arb_addmul_ui(res,t1,2,prec);
	} else
		arb_submul_ui(res,t1,2,prec);
}

static void rhs(uint32_t gg,arb_srcptr conductor,int grh) {
	arb_t c,Fi,Fip1,Fim1,temp;
	arb_init(c); arb_init(Fi);
	arb_init(Fip1); arb_init(Fim1);
	arb_init(temp);

	arb_const_euler(c,prec);
	arb_mul_si(c,c,-2,prec);
	if (grh) {
		arb_add_ui(c,c,2,prec);
		arb_const_log2(temp,prec);
		arb_submul_ui(c,temp,4,prec);
	} else
		arb_add_ui(c,c,1,prec);
	arb_const_log_sqrt2pi(temp,prec);
	arb_submul_ui(c,temp,4,prec);
	arb_submul_ui(traces[0],c,gg,prec);

	arb_log(temp,conductor,prec);
	arb_mul_2exp_si(temp,temp,-1);
	arb_sub(traces[0],traces[0],temp,prec);

	arb_mul_ui(c,deltainv,gg,prec);
	arb_zero(Fi);
	F(Fip1,Fi,grh);
	for (int i=0;i<=2*K;i++) {
		arb_set(Fim1,Fi);
		arb_set(Fi,Fip1);
		arb_mul_ui(temp,delta,i+1,prec);
		F(Fip1,temp,grh);
		arb_sub(temp,Fip1,Fi,prec);
		if (i) {
			arb_sub(temp,temp,Fi,prec);
			arb_add(temp,temp,Fim1,prec);
		}
		arb_submul(traces[i],temp,c,prec);
	}

	arb_clear(c); arb_clear(Fi);
	arb_clear(Fip1); arb_clear(Fim1);
	arb_clear(temp);
}

static void record(uint32_t p,int32_t k,double rs_d,int grh) {
	static arb_t c,x;
	static arf_t rs;
	static int init;
	if (!init) {
		arb_init(c);
		arb_init(x);
		arf_init(rs);
		init = 1;
	}

	arb_log_ui(x,p,prec); // Lambda(n)
	arb_mul_si(c,x,(grh ? -3 : -4)*k,prec);
	arb_mul_2exp_si(c,c,-1); // -s*log(n)
	arb_exp(c,c,prec); // n^-s
	arb_mul(c,c,x,prec); // Lambda(n)/n^s
	arf_set_d(rs,rs_d);
	arb_mul_arf(c,c,rs,prec); // Lambda(n)*rs[n]/n^s

	// compute i = floor((2*K+1)*k*log(p)/log(M))
	// handle M = p^e specially to avoid straddling an integer
	int64_t i;
	if (p == Mprime) {
		i = (int64_t)(2*K+1)*k;
		arb_set_si(x,i%Mval);
		arb_div_ui(x,x,Mval,prec);
		i /= Mval;
	} else {
		arb_mul_ui(x,x,k,prec); // log(n)
		arb_mul(x,x,deltainv,prec);
		i = arbfloor(x,prec);
		arb_sub_si(x,x,i,prec);
	}

	if (i < 2*K) arb_addmul(traces[i+1],x,c,prec);
	arb_sub_ui(x,x,1,prec);
	arb_submul(traces[i],x,c,prec);
}

#endif
