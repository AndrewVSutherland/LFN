#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>
#include <omp.h>
#include "cutoff_points.h" // point at which f_k(x) is considered negligibly small.
#include "lfn.h"
#include <acb_dirichlet.h>

extern mpfr_prec_t mpfiprec;
extern int use_twists;

extern int nmax;
extern int g,N,rootnumbers,rootnumber_mask,fprocs,verbose;
extern int pN[],omegaN;

extern qtwist_t *qts;
extern int nqts;

static int nrows;
static rowdata_t *r;

// compute (z/2)^j K_j(z) for j = 0,...,n-1
// assumes n >= 2
static void Kn_scaled_vec(mpfi_t *K,int n,const mpfi_t z) {
	mpfi_t t1,t2;
	K0K1(K[0],K[1],z);
	mpfi_init2(t1,mpfi_get_prec(z));
	mpfi_init2(t2,mpfi_get_prec(z));
	mpfi_mul_2si(t1,z,-1);
	mpfi_mul(K[1],K[1],t1);
	mpfi_sqr(t2,t1);
	for (int j=2;j<n;j++) {
		mpfi_mul_si(t1,K[j-1],j-1);
		mpfi_mul(K[j],K[j-2],t2);
		mpfi_add(K[j],K[j],t1);
	}
	mpfi_clear(t1); mpfi_clear(t2);
}

static void addrows(int rows) {
	int j=nrows,n;
	nrows += rows;
	r = (rowdata_t *)realloc(r,nrows*sizeof(r[0]));
	for (;j<nrows;j++) {
		r[j].f = (mpfi_t *)malloc((nmax+1)*sizeof(mpfi_t));
		for (n=0;n<=nmax;n++) mpfi_init2(r[j].f[n],mpfiprec);
	}
}

static inline void arb_get_mpfi(mpfi_t res,arb_srcptr x) {
	arb_get_interval_mpfr(&res->left,&res->right,x);
}

static int numk(long cond) {
	int k;
	double c = nmax/sqrt((double)cond);
	for (k=0;k<sizeof(cutoff_points[g-1])/sizeof(cutoff_points[g-1][0]);k++)
#if 0
		if ((k+1)*(k+1)*0.02533029591058444286 > c) break;
#else
		if (cutoff_points[g-1][k] > c) break;
#endif
	return k;
}

// replace a and b by x and y such that
// ax+by = gcd(a,b), and return the gcd
static long xgcd(long *a,long *b) {
	long r1,s1,t1,r2,s2,t2,q,z;

	r1 = *a, r2 = *b;
	s1 = 1, s2 = 0;
	t1 = 0, t2 = 1;
	while (r2) {
		q = r1 / r2;
		z = r1-q*r2, r1 = r2, r2 = z;
		z = s1-q*s2, s1 = s2, s2 = z;
		z = t1-q*t2, t1 = t2, t2 = z;
	}
	if (r1 < 0)
		r1 = -r1, s1 = -s1, t1 = -t1;
	*a = s1, *b = t1;
	return r1;
}

static inline long modinv(long a,long q) {
	long b=q;
	if (xgcd(&a,&b) != 1) return -1;
	a += q&(a>>63);
	return a;
}

static int kronecker(long P,long Q) {
	int res = 1;
	if (!(Q & 1)) {
		if (!(P & 1)) return 0;
		if (!Q) return (P == 1 || P == -1);
		int k = __builtin_ctzl(Q), Pmod8 = P & 7;
		Q >>= k;
		if ((k & 1) && (Pmod8 == 3 || Pmod8 == 5)) res = -res;
	}
	if (Q < 0) {
		Q = -Q;
		if (P < 0) res = -res;
	}
	P %= Q; if (P < 0) P += Q;
	while (Q > 1) {
		if (!(P & 1)) {
			if (!P) return 0;
			int k = __builtin_ctzl(P), Qmod8 = Q & 7 ;
			P >>= k;
			if ((k & 1) && (Qmod8 == 3 || Qmod8 == 5)) res = -res;
		}
		if (P & Q & 2) res = -res;
		long t = P;
		P = Q % P; Q = t;
	}
	return res;
}

static inline int disc_component(int disc,int p) {
	if (disc % p) return 1;
	if (p > 2) return (p & 2) ? -p : p;
	if (disc & 7) return -4;
	return ((disc>>3) & 2) ? -8 : 8;
}

static long atwist(int disc,int n) {
	long res = 1;
	for (int j=0;j<nqts;j++)
		if (disc_component(disc,qts[j].p) == qts[j].disc) {
			int m=n,e=0;
			while (!(m%qts[j].p)) m /= qts[j].p, e++;
			res *= qts[j].L[e] * kronecker(qts[j].disc,m);
		}
	return res;
}

static void set_row_data(rowdata_t *tr,int disc,int q,int k) {
	tr->disc = disc;
	tr->q = q;
	tr->k = k;
	tr->qtmask = 0;
	for (int j=0;j<nqts;j++)
		if (disc_component(disc,qts[j].p) == qts[j].disc)
			tr->qtmask |= 1<<j;
}

int ftable(rowdata_t **rr) {

	double start = get_time();
	*rr = 0; // will be set on return
	if (g != 2) { fprintf(stderr,"genus != 2 is not yet implemented\n"); exit(1); }

	int nkmax = numk(N);
	if (nkmax < 2) { printf("nkmax is too small\n"); exit(0); }

	// add throwaway precision to ensure accurate results for all k
	mpfr_prec_t prec = mpfiprec+32;
	prec += (int)ceil(2.543106606327224*nkmax); // 2*log(1+sqrt(2))/log(2)

	// Compute constants 4*pi, 4*pi^2, 1/(4*pi^2) that can be safely shared by threads
	mpfi_t fourpi,fourpi2,fourpi2_inv;
	mpfi_init2(fourpi,prec); mpfi_init2(fourpi2,prec); mpfi_init2(fourpi2_inv,prec);
	mpfi_const_pi(fourpi2);					// pi
	mpfi_mul_2ui(fourpi,fourpi2,2);			// 4*pi
	mpfi_sqr(fourpi2_inv,fourpi2);			// pi^2
	mpfi_mul_2ui(fourpi2,fourpi2_inv,2);	// 4*pi^2
	mpfi_ui_div(fourpi2_inv,1,fourpi2);		// 1/(4*pi^2)

	int ignored_primes = 1;
	for (int j=0;j<omegaN;j++)
		if ((rootnumber_mask>>j) & 1)
			ignored_primes *= pN[j];

	nrows = 0;
	int qmax = use_twists ? (int)pow(nmax/cutoff_points[g-1][0],1.0/g) : 1;

	struct { int disc,q; long N2,cond; } qs[qmax]; int nqs = 0;
	for ( int q = 1 ; q <= qmax ; q++ ) {
		if ((q & 3) == 2) continue;
		int disc = 1;
		long N2 = N;
		int j8 = -1; // set if we can use twists by both 8 and -8
		for (int j=0;j<nqts;j++)
			if (q % qts[j].disc == 0 && q/qts[j].disc % qts[j].p) {
				if (!((qts[j].disc | disc) & 7))
					j8 = j;
				else {
					disc *= qts[j].disc;
					while (N2 % qts[j].p == 0) N2 /= qts[j].p;
					for (int k=0;k<qts[j].f;k++) N2 *= qts[j].p;
				}
			}
		int q2 = q/abs(disc), N1 = gcd(N2,q2);
		N2 /= N1;
		if (gcd(N1,N2) != 1) continue;
		if (gcd(N1*abs(disc),ignored_primes) != 1
		&& gcd(N2,ignored_primes/gcd(ignored_primes,abs(disc))) != 1) continue;
		long cond = N2;
		for (int k=0;k<g;k++) cond *= q2*q2;
		if (numk(cond)) {
			qs[nqs].disc = disc;
			qs[nqs].q = q2;
			qs[nqs].N2 = N2;
			qs[nqs].cond = cond;
			nqs++;
		}
		if (j8 >= 0) {
			while (N2 % qts[j8].p == 0) N2 /= qts[j8].p;
			for (int k=0;k<qts[j8].f;k++) N2 *= qts[j8].p;
			cond = N2;
			for (int k=0;k<g;k++) cond *= q2*q2;
			if (numk(cond)) {
				qs[nqs].disc = -disc;
				qs[nqs].q = q2;
				qs[nqs].N2 = N2;
				qs[nqs].cond = cond;
				nqs++;
			}
		}
	}
	if (verbose > 1) { printf("ftable qmax=%d, fprocs=%d, nqs=%d\n",qmax,fprocs,nqs); fflush(stdout); }
	int nthreads = fprocs > nqs ? nqs : fprocs;

	#pragma omp parallel num_threads(nthreads)
	{
        int tid = omp_get_thread_num();

        // tf indexing is transpose to f (we dynamically allocate up to nkmax rows, each of size nmax)
		mpfi_t **tf = (mpfi_t **)calloc(nkmax,sizeof(*tf));
		int tfnk = 0;
		mpfi_t *te = (mpfi_t *)malloc(nkmax*sizeof(*te));
		for (int k=0;k<nkmax;k++) mpfi_init2(te[k],prec);
		mpfi_t *K = (mpfi_t *)malloc((nkmax+2)*sizeof(K[0]));
		for (int k=0;k<nkmax+2;k++) mpfi_init2(K[k],prec);

		mpfi_t x,y,coeff,sqrtcond,rsqrtcond;
		mpfi_init2(x,prec); mpfi_init2(y,prec); mpfi_init2(coeff,prec);
		mpfi_init2(sqrtcond,prec); mpfi_init2(rsqrtcond,prec);

		for (int qi=0;qi<nqs;qi++) {
			if (qi%fprocs != tid) continue;
			double t = get_time();
			int q = qs[qi].q;
			int disc = qs[qi].disc;
			long N2 = qs[qi].N2;
			long cond = qs[qi].cond;
			int nk = numk(cond); assert(nk > 0);
			if (nk > nkmax) nk = nkmax;
			while (tfnk < nk) {
				tf[tfnk] = (mpfi_t *)malloc((nmax+1)*sizeof(*tf[tfnk]));
				for (int n=1;n<=nmax;n++) mpfi_init2(tf[tfnk][n],prec);
				tfnk++;
			}
			if (verbose > 1) { printf("ftable thread %d working on disc=%d,q=%d\n",tid,disc,q); fflush(stdout); }
			
			dirichlet_group_t G;
			dirichlet_char_t chi;
			dirichlet_group_init(G,q);

			mpfi_set_ui(x,cond);
			mpfi_sqrt(sqrtcond,x);
			mpfi_ui_div(rsqrtcond,1,sqrtcond);

			for (int n=1;n<=nmax;n++) {
				mpfi_mul_ui(x,rsqrtcond,n);
				mpfi_sqrt(y,x);
				mpfi_mul(y,y,fourpi);
				Kn_scaled_vec(K,nk+2,y);
				for (int k=0;k<nk;k++) {
					mpfi_set_ui(tf[k][n],0);
					if (n == nmax) mpfi_set_ui(te[k],0);
					mpfi_set_ui(coeff,(long)4*(2*k+3)*(k+1)*(k+2));
					mpfi_sqrt(coeff,coeff);
					for (int nu=0;nu<=k;nu++) {
						mpfi_mul(y,coeff,K[nu]);
						mpfi_add(tf[k][n],tf[k][n],y);
						if (n == nmax) {
							mpfi_mul(y,coeff,K[nu+1]);
							mpfi_mul(y,y,x);
							mpfi_add(te[k],te[k],y);
							mpfi_mul(y,coeff,K[nu+2]);
							mpfi_mul(y,y,fourpi2_inv);
							mpfi_add(te[k],te[k],y);
						}
						mpfi_mul_si(coeff,coeff,-(long)(k-nu)*(k+nu+3));
						mpfi_div_ui(coeff,coeff,(long)(nu+1)*(nu+2)*(nu+2));
					}

					// now multiply by (-1)^k*4*Pi^2*x
					mpfi_mul(tf[k][n],tf[k][n],x);
					mpfi_mul(tf[k][n],tf[k][n],fourpi2);
					if (k & 1) mpfi_neg(tf[k][n],tf[k][n]);

					// integral gets multiplied by sqrt(cond) and replaced by an interval
					if (n == nmax) {
						mpfi_mul(te[k],te[k],sqrtcond);
						mpfi_neg(y,te[k]);
						mpfi_put(te[k],y);
					}
				}
			}

			// divide coefficients by n and rescale
			//   so largest coefficient is ~ 1 for each k
			for (int k=0;k<nk;k++) {
				mpfi_set_ui(x,0);
				for (int n=1;n<=nmax;n++) {
					mpfi_div_ui(tf[k][n],tf[k][n],n);
					mpfi_union(x,x,tf[k][n]);
				}
				mpfi_abs(x,x);
				mpfr_ui_div(&x->right,1,&x->right,MPFR_RNDN);
				for (int n=1;n<=nmax;n++)
					mpfi_mul_fr(tf[k][n],tf[k][n],&x->right);
				mpfi_mul_fr(te[k],te[k],&x->right);
			}

			// compute (-1)^g\prod_{p\mid N_2}\epsilon_p
			int eps_prod = (g & 1) ? -1 : 1;
			for (int j=0;j<omegaN;j++)
				if (!(N2 % pN[j])) {
					if (disc % pN[j]) {
						if ((rootnumbers>>j) & 1) eps_prod = -eps_prod;
						if (ordp(N2,pN[j]) & 1) eps_prod *= kronecker(disc,pN[j]);
					} else {
						int k,c=disc_component(disc,pN[j]);
						for (k=0;k<nqts&&qts[k].disc!=c;k++);
						assert(k < nqts);
						eps_prod *= qts[k].eps;
						if (ordp(N2,pN[j]) & 1) eps_prod *= kronecker(disc/c,pN[j]);
					}
				}

			acb_t eps,z;
			acb_init(eps); acb_init(z);

			// this critical section is bigger than it needs to be and could
			// be moved inside the loop on a, but this part takes little time
		    #pragma omp critical(addrows) 
			{
				dirichlet_char_init(chi,G);
				for (int a=0;a<q;a++) {
					if (a > modinv(a,q)) continue;
					dirichlet_char_log(chi,G,a);
					if (!dirichlet_char_is_primitive(G,chi)) continue;

					int realchar = dirichlet_char_is_real(G,chi);
					ulong chival = dirichlet_chi(G,chi,N2);
					int tnrows = nrows;

					acb_dirichlet_gauss_sum(eps,G,chi,prec);
					arb_rsqrt_ui(acb_realref(z),q,prec);
					acb_mul_arb(eps,eps,acb_realref(z),prec);
					acb_pow_ui(eps,eps,g,prec);
					acb_set_ui(z,chival);
					acb_div_ui(z,z,G->expo,prec);
					acb_exp_pi_i(z,z,prec);
					acb_mul(eps,eps,z,prec);
					if (eps_prod < 0) acb_mul_onei(eps,eps);
					acb_conj(eps,eps);

					if (realchar) {
						if (arb_contains_zero(acb_realref(eps))) {
							realchar = -1; // -1 if imaginary, 1 if real
							addrows((nk+1)>>1); // count even k from 0 to nk-1
						} else
							addrows(nk>>1); // count odd k from 0 to nk-1
					} else
						addrows(nk);

					mpfi_interv_si(x,-1,1);
					mpfi_set(y,x);
					if (realchar)
						for (int k=(realchar>0);k<nk;k+=2) {
							set_row_data(&r[tnrows+(k>>1)],disc,q,k);
							mpfi_mul(r[tnrows+(k>>1)].f[0],te[k],(k & 1) ? x : y);
						}
					else
						for (int k=0;k<nk;k++) {
							set_row_data(&r[tnrows+k],disc,q,k);
							mpfi_mul(r[tnrows+k].f[0],te[k],(k & 1) ? x : y);
						}
					for (int n=1;n<=nmax;n++) {
						acb_dirichlet_chi(z,G,chi,n,prec);
						acb_mul(z,z,eps,prec);
						int n2=n,g;
						while ((g=gcd(n2,abs(disc))) > 1) n2 /= g;
						acb_mul_si(z,z,atwist(disc,n/n2)*kronecker(disc,n2),prec);
						arb_get_mpfi(x,acb_realref(z));
						arb_get_mpfi(y,acb_imagref(z));
						if (realchar)
							for (int k=(realchar>0);k<nk;k+=2) {
								mpfi_set_ui(r[tnrows+(k>>1)].f[n],0);
								mpfi_mul(coeff,tf[k][n],(k & 1) ? x : y);
								mpfi_add(r[tnrows+(k>>1)].f[n2],r[tnrows+(k>>1)].f[n2],coeff);
							}
						else
							for (int k=0;k<nk;k++) {
								mpfi_set_ui(r[tnrows+k].f[n],0);
								mpfi_mul(coeff,tf[k][n],(k & 1) ? x : y);
								mpfi_add(r[tnrows+k].f[n2],r[tnrows+k].f[n2],coeff);
							}
					}
				}
			}

			dirichlet_char_clear(chi);
			dirichlet_group_clear(G);
			acb_clear(eps); acb_clear(z);

			if (verbose > 1) { printf("ftable thread %d, disc=%d, q=%d, time=%.3fs\n",tid,disc,q,get_time()-t); fflush(stdout); }
		}
		mpfi_clear(x); mpfi_clear(y); mpfi_clear(coeff);
		mpfi_clear(sqrtcond); mpfi_clear(rsqrtcond);
		for (int k=0;k<tfnk;k++) {
			for (int n=1;n<=nmax;n++) mpfi_clear(tf[k][n]);
			free (tf[k]);
		}
		free(tf);
		for (int k=0;k<nkmax;k++) mpfi_clear(te[k]);
		free(te);
		for (int k=0;k<nkmax+2;k++) mpfi_clear(K[k]);
		free(K);
		mpfr_free_cache2(MPFR_FREE_LOCAL_CACHE);
	}
	mpfi_clear(fourpi); mpfi_clear(fourpi2); mpfi_clear(fourpi2_inv);
	mpfr_free_cache();

	if (verbose > 1) printf ("ftable took %.3fs wall time\n",get_time()-start);
	*rr = r;
	return nrows;
}
