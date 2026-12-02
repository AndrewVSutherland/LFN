// K0gen: generate the data file K0data.c used by K0tab.c, which evaluates
// K_0(y) rigorously for real y > 0 at a fixed precision in three regimes:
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

// usage: K0gen prec hbits ymax > K0data.c
// prec is the target precision in bits, h = 2^-hbits, and the Taylor regime
// covers [1,min(ymax,Y2)]. All values are written as exact binary strings.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include "lfn.h"

static mpfr_prec_t wprec; // working precision
static mpfi_t tol; // target relative error

// regime (1)
static int N;
static mpfi_t *A,*B,tail; // A_N includes the tail

// regime (2)
static double h; // spacing of the centers is 2h
static int nK; // number of orders \nu of K_\nu(y) that we compute
static mpfi_t **Kpts; // K_\nu(1+(2j-1)h)
static int ncenters;
static struct {
	int L;
	mpfi_t *c,err; // Taylor coefficients c[0..L] and remainder
} *centers;

static void small_init(void) {
	mpfi_t c,H,f,t,x;
	int j;

	mpfi_init2(c,wprec); mpfi_init2(H,wprec); mpfi_init2(f,wprec);
	mpfi_init2(t,wprec); mpfi_init2(x,wprec);
	mpfi_const_log2(c);
	mpfi_const_euler(t);
	mpfi_sub(c,c,t);

	// Choose N such that T <= (2/5) tol/2, where K_0(1) > 2/5. Here
	// T = \sum_{j>N} (c+H_j)/(4^j j!^2), and since c+H_j >= 1 the ratio
	// of consecutive terms is at most 2/(4(j+1)^2) <= 1/(2(N+2)^2).
	mpfi_init2(tail,wprec);
	mpfi_set_ui(f,1); // 1/(4^j j!^2)
	mpfi_set_ui(H,0);
	for (j=1;;j++) {
		mpfi_div_ui(f,f,4*(uint64_t)j*j);
		mpfi_set_ui(t,j);
		mpfi_ui_div(t,1,t);
		mpfi_add(H,H,t);
		if (j < 2) continue;
		N = j-1;
		mpfi_add(x,c,H);
		mpfi_mul(tail,x,f);
		mpfi_set_ui(t,2*(uint64_t)(N+2)*(N+2));
		mpfi_ui_div(t,1,t);
		mpfi_ui_sub(t,1,t);
		mpfi_div(tail,tail,t);
		mpfi_mul_ui(t,tail,5);
		if (mpfr_cmp(&t->right,&tol->left) <= 0) break;
	}
	mpfi_put_si(tail,0); // [0,T]

	// K_0 = A(y^2)-B(y^2)\log y, with A_j = (c+H_j)/(4^j j!^2), B_j = 1/(4^j j!^2)
	A = malloc(2*(N+1)*sizeof(mpfi_t));
	B = A+N+1;
	mpfi_set_ui(f,1);
	mpfi_set_ui(H,0);
	for (j=0;j<=N;j++) {
		if (j) {
			mpfi_div_ui(f,f,4*(uint64_t)j*j);
			mpfi_set_ui(t,j);
			mpfi_ui_div(t,1,t);
			mpfi_add(H,H,t);
		}
		mpfi_init2(A[j],wprec); mpfi_init2(B[j],wprec);
		mpfi_add(x,c,H);
		mpfi_mul(A[j],x,f);
		mpfi_set(B[j],f);
	}
	// the tail is in [0,T] y^{2N}, so we absorb it into A_N
	mpfi_add(A[N],A[N],tail);
	mpfi_clear(c); mpfi_clear(H); mpfi_clear(f); mpfi_clear(t); mpfi_clear(x);
}

// K_\nu(y) for 0 <= \nu < n, by upward recurrence
static void Kvec(mpfi_t *K,int n,mpfi_srcptr y) {
	mpfi_t t;
	mpfi_init2(t,wprec);
	K0K1(K[0],K[1],y);
	for (int v=1;v+1<n;v++) {
		mpfi_mul_ui(t,K[v],2*v);
		mpfi_div(t,t,y);
		mpfi_add(K[v+1],K[v-1],t); // K_{v+1} = K_{v-1}+(2v/y)K_v
	}
	mpfi_clear(t);
}

// |K_0^{(k)}(y)| = (1/2^k) \sum_j \binom{k}{j} K_{|k-2j|}(y)
static void Kderiv(mpfi_t res,const mpfi_t *K,int k) {
	mpfi_t binom,t;
	mpfi_init2(binom,wprec); mpfi_init2(t,wprec);
	mpfi_set_ui(res,0);
	mpfi_set_ui(binom,1);
	for (int j=0;j<=k;j++) {
		mpfi_mul(t,binom,K[abs(k-2*j)]);
		mpfi_add(res,res,t);
		mpfi_mul_ui(binom,binom,k-j);
		mpfi_div_ui(binom,binom,j+1);
	}
	mpfi_mul_2si(res,res,-k);
	mpfi_clear(binom); mpfi_clear(t);
}

// Taylor polynomial about y_i = 1+(2i+1)h, from K_\nu at y_i (Kpts[i+1])
// and at y_{i-1} (Kpts[i])
static void build_center(int i) {
	int k,L;
	mpfi_t *K = Kpts[i+1],*Kl = Kpts[i],hk,bound,goal;

	mpfi_init2(hk,wprec); mpfi_init2(bound,wprec); mpfi_init2(goal,wprec);

	// choose L so that the remainder D_{L+1}(y_{i-1}) h^{L+1}/(L+1)! is
	// below tol K_0(y_i) e^{-h}/2 <= tol K_0(y)/2 (the factor e^{-h} only
	// affects the choice of L, not the rigour)
	mpfi_set_d(goal,exp(-h)/2);
	mpfi_mul(goal,goal,K[0]);
	mpfi_mul(goal,goal,tol);
	mpfi_set_d(hk,h); // h^{L+1}/(L+1)!
	for (L=0;;L++) {
		assert(L+2 < nK);
		Kderiv(bound,Kl,L+1);
		mpfi_mul(bound,bound,hk);
		if (mpfr_cmp(&bound->right,&goal->left) <= 0) break;
		mpfi_mul_d(hk,hk,h);
		mpfi_div_ui(hk,hk,L+2);
	}
	centers[i].L = L;
	mpfi_init2(centers[i].err,wprec);
	mpfi_neg(centers[i].err,bound);
	mpfi_put(centers[i].err,bound);

	// c_k = (-1)^k |K_0^{(k)}(y_i)|/k!
	centers[i].c = malloc((L+1)*sizeof(mpfi_t));
	mpfi_set_ui(hk,1); // 1/k!
	for (k=0;k<=L;k++) {
		if (k) mpfi_div_ui(hk,hk,k);
		mpfi_init2(centers[i].c[k],wprec);
		Kderiv(centers[i].c[k],K,k);
		mpfi_mul(centers[i].c[k],centers[i].c[k],hk);
		if (k & 1) mpfi_neg(centers[i].c[k],centers[i].c[k]);
	}
	mpfi_clear(hk); mpfi_clear(bound); mpfi_clear(goal);
}

static void print_interval(mpfi_srcptr x) {
	mpfr_printf("\"%Ra\",\"%Ra\",\n",&x->left,&x->right);
}

int main(int argc,char *argv[]) {
	long prec;
	int hbits;
	double ymax;

	if (argc != 4 || sscanf(argv[1],"%ld",&prec) != 1 || prec < 32
	|| sscanf(argv[2],"%d",&hbits) != 1 || hbits < 1
	|| sscanf(argv[3],"%lf",&ymax) != 1 || ymax <= 1) {
		fprintf(stderr,"usage: K0gen prec hbits ymax > K0data.c\n");
		return 1;
	}
	wprec = prec+32;
	mpfr_set_default_prec(wprec);
	mpfi_init2(tol,wprec);
	mpfi_set_ui(tol,1);
	mpfi_mul_2si(tol,tol,-prec);

	small_init();

	h = exp2(-hbits);
	nK = 2*(prec+8)/hbits+32; // near y = 1 the degree is about prec/hbits

	// Y2 is where the asymptotic series needs at most l terms, where
	// 8^-l/l! ~ 2^-prec
	int l;
	double s = 0;
	for (l=1;3*l+lgamma(l+1.0)/log(2) < prec+8;l++);
	for (int k=1;k<=l;k++)
		s += log2((2.0*k-1)*(2.0*k-1)/(8.0*k));
	double Y2 = exp2((s+prec+4)/l);
	ncenters = (int)ceil(((ymax < Y2 ? ymax : Y2)-1)/(2*h));
	if (ncenters < 1) ncenters = 1;
	centers = calloc(ncenters,sizeof(centers[0]));
	Kpts = malloc((ncenters+1)*sizeof(Kpts[0]));
	#pragma omp parallel
	{
		mpfr_set_default_prec(wprec);
		mpfi_t y;
		mpfi_init2(y,wprec);
		#pragma omp for schedule(dynamic,1)
		for (int j=0;j<=ncenters;j++) {
			Kpts[j] = malloc(nK*sizeof(mpfi_t));
			for (int k=0;k<nK;k++) mpfi_init2(Kpts[j][k],wprec);
			mpfi_set_d(y,1+(2*j-1)*h); // dyadic, hence exact
			Kvec(Kpts[j],nK,y);
		}
		#pragma omp for schedule(dynamic,1)
		for (int i=0;i<ncenters;i++)
			build_center(i);
		mpfi_clear(y);
	}

	printf("// generated by: K0gen %ld %d %g\n",prec,hbits,ymax);
	printf("#define K0PREC %ld\n",prec);
	printf("#define K0HBITS %d\n",hbits);
	printf("#define K0N %d\n",N);
	printf("#define K0NCENTERS %d\n",ncenters);
	printf("static const double K0Y2 = %a;\n",Y2);
	printf("static const char *const K0A[] = {\n");
	for (int j=0;j<=N;j++) print_interval(A[j]);
	printf("};\nstatic const char *const K0B[] = {\n");
	for (int j=0;j<=N;j++) print_interval(B[j]);
	printf("};\nstatic const unsigned short K0L[] = {");
	for (int i=0;i<ncenters;i++) printf("%s%d",i ? "," : "",centers[i].L);
	printf("};\nstatic const char *const K0err[] = {\n");
	for (int i=0;i<ncenters;i++) print_interval(centers[i].err);
	printf("};\nstatic const char *const K0c[] = {\n");
	for (int i=0;i<ncenters;i++)
		for (int k=0;k<=centers[i].L;k++) print_interval(centers[i].c[k]);
	printf("};\n");
	return 0;
}
