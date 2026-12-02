#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <assert.h>
#include <math.h>
#include <quadmath.h>
#include <sys/sysinfo.h>
#include "glpk.h"
#include <mpfr.h>
#include <arb_hypgeom.h>
#include "lfn.h"
#include "ef_common.c"

static inline void arb_get_mpfi(mpfi_t res,arb_srcptr x) {
  arb_get_interval_mpfr(&res->left,&res->right,x);
}

void pari_setup(void);
void pari_read_file(const char *);
void pari_read_string(const char *);
int pari_readvec(const char *,const char *);
char *pari(const char *);
void max_eigenvector(double *,double *,int);
int ftable(rowdata_t **);

// simplex method control parameters
const REAL convergence_thresh = 1e-6;
const REAL simplex_tolerance = ldexp(1,22-BITS);

// global variables shared with ftable
int g=2,N,rootnumbers,rootnumber_mask=0,fprocs=0,nmax,verbose=0,use_twists=1,pN[9],omegaN,nqts=0;
qtwist_t *qts=NULL;
mpfr_prec_t mpfiprec = 256;

static int line,n0=0,timelimit=120;
static rowdata_t *rowdata;
typedef struct {
	int64_t a,b,rs;
} coeff_t;
static coeff_t *coeffs;

static arb_t *initial_traces;
static double b[2*K+1];

static int getq(int n) {
	for (int p=2;p*p<=n;p=(p+1)|1)
		if (!(n % p)) {
			int k = 0;
			do k++, n /= p; while (!(n % p));
			if (k == 1 && p > n0 && N % p) return p;
			if (k == 2 && p*p > n0 && N % p) return p*p;
		}
	if (n > n0 && N % n) return n;
	return 0;
}

static int inline issquare(int *s,int x) {
	int t = (int)sqrt((double)x);
	if (x == t*t) {
		*s = t;
		return 1;
	}
	return 0;
}

static int isprime(uint32_t x) {
	uint32_t p;
	int e;
	return is_prime_power(&p,&e,x) && e == 1;
}

static void qtwist_record_string(char *s) {
	qts = (qtwist_t *)realloc(qts,(nqts+1)*sizeof(qts[0]));
	qts[nqts++].str = s;
}

static long coredisc(long d) {
	long p2;
	for (int p=2;(p2=(long)p*p)<=labs(d);p=(p+1)|1)
		while (d % p2 == 0) d /= p2;
	return (d & 3) == 1 ? d : 4*d;
}

// initialize qtwist structure from string of the form p,f,eps,[1,a1,...]
static int qtwist_init_str(int j) {
	qtwist_t *qt = qts + j;
	char *s = strdupa(qt->str);
	int p,disc,f,eps,d;
	int64_t poly[2*g+1];
	char *t = strtok(s,",");

	if (!t || sscanf(t,"%d",&disc) != 1) return -1;
	disc = coredisc(disc);
	if (!isprime(abs(disc)) && disc != -4 && abs(disc) != 8)
		return -1;
	p = (disc & 1) ? abs(disc) : 2;
	if (N % (disc*p)) return -1;

	t = strtok(NULL,",");
	if (!t) {
		qtwist_print_all(g,disc,ordp(N,p),qts,j);
		exit(0);
	}
	if (sscanf(t,"%d",&f) != 1 || f < 0) return -1;

	t = strtok(NULL,",");
	if (!t || sscanf(t,"%d",&eps) != 1 || eps != 1 && eps != -1) return -1;

	t = strtok(NULL,",]");
	if (!t || t[0] != '[' || t[1] != '1') return -1;
	poly[0] = 1; d = 0;

	while ((t=strtok(NULL,",]")) != NULL) {
		d++;
		if (d > 2*g || sscanf(t,"%ld",&poly[d]) != 1)
			return -1;
	}
	while (!poly[d]) d--;

	int prec = logp(nmax,p)+1;
	qt->p = p;
	qt->e = ordp(disc,p);
	qt->disc = disc;
	qt->f = f;
	qt->s = f+d-2*g;
	qt->eps = eps;
	qt->d = d;
	qt->d0 = lfactor_get_d0(poly,d);
	qt->L = (int64_t *)malloc(prec*sizeof(int64_t));
	poly_inv(qt->L,poly,d,prec);
	return 0;
}

static int qtwist_init(char *s) {
	s = strdupa(s);
	for (s=strtok(s,".");s;s=strtok(NULL,"."))
		qtwist_record_string(s);
	for (int j=0;j<nqts;j++) {
		if (qtwist_init_str(j) < 0)
			return -1;
		for (int k=0;k<j;k++)
			if (qts[j].disc == qts[k].disc) return -1;
	}
	return 0;
}

static void init_trace(void) {
	static int init;
	if (!init) {
		arb_init(delta);
		arb_init(deltainv);
		traces = (arb_t *)malloc(2*(2*K+1)*sizeof(arb_t));
		initial_traces = traces + (2*K+1);
		for (int i=0;i<2*(2*K+1);i++) arb_init(traces[i]);
		init = 1;
	}
	uint64_t M = nmax;
	do M++; while (!is_prime_power(&Mprime,&Mval,M));
	arb_log_ui(delta,M,prec);
	arb_div_ui(delta,delta,2*K+1,prec);
	arb_inv(deltainv,delta,prec);
	for (int i=0;i<=2*K;i++) arb_zero(traces[i]);

	// compute prime factors of N
	int m = N;
	omegaN = 0;
	for (int p=2;p*p<=m;p=(p+1)|1)
		if (!(m % p)) {
			do m /= p; while (!(m % p));
			pN[omegaN++] = p;
		}
	if (m > 1) pN[omegaN++] = m;
}

static void lhs(int grh) {
	uint32_t p;
	int k;
	for (uint64_t n=2;n<=nmax;n++)
		if (coeffs[n].rs && is_prime_power(&p,&k,n))
			record(p,k,(double)coeffs[n].rs,grh);
}

static void bestg(void) {
	static double A[(2*K+1)*(2*K+1)];

	int k,n;
	double r = arb_get_d(traces[0]);
	for (n=0;n<=2*K;n++)
		A[n*(2*K+1)+n] = r;
	for (k=1;k<=2*K;k++) {
		r = arb_get_d(traces[k])/2;
		for (n=0;n<=2*K-k;n++)
			A[n*(2*K+1)+n+k] = A[(n+k)*(2*K+1)+n] = r;
	}

	max_eigenvector(b,A,2*K+1);
}

// coeff*G(log(p^k))*log(p)/p^(2*k) if p > 0, full trace otherwise
static REAL eval_trace(arb_t s,int p,int k,int64_t coeff) {
	static arb_t *b_arb,c,x,y;
	static mpfr_t res;
	static int init;
	if (!init) {
		arb_init(c);
		arb_init(x);
		arb_init(y);
		mpfr_init(res);
		b_arb = (arb_t *)malloc((2*K+1)*sizeof(arb_t));
		for (int n=0;n<=2*K;n++) arb_init(b_arb[n]);
		init = 1;
	}

	int64_t i,j;
	for (j=0;j<=2*K;j++) arb_set_d(b_arb[j],b[j]);
	arb_zero(s);

	if (!p) {
		for (i=0;i<=2*K;i++) {
			arb_zero(c);
			for (j=0;j<=2*K-i;j++)
				arb_addmul(c,b_arb[j],b_arb[j+i],prec);
			arb_addmul(s,c,traces[i],prec);
		}
		arf_get_mpfr(res,arb_midref(s),MPFR_RNDN);
		return mpfr_get_real(res,MPFR_RNDN);
	}

	arb_log_ui(x,p,prec); // Lambda(n)
	arb_mul_si(c,x,-2*k,prec);
	arb_exp(c,c,prec); // n^-2
	arb_mul(c,c,x,prec); // Lambda(n)/n^2
	arb_mul_si(c,c,coeff,prec);

	// compute i = floor((2*K+1)*k*log(p)/log(M))
	// handle M = p^e specially to avoid straddling an integer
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
	arb_mul(x,x,c,prec); // cx
	arb_sub(y,c,x,prec); // c(1-x)

	for (j=0;j+i<=2*K;j++) {
		arb_mul(c,b_arb[j],b_arb[j+i],prec);
		arb_addmul(s,c,y,prec);
		if (j+i < 2*K) {
			arb_mul(c,b_arb[j],b_arb[j+i+1],prec);
			arb_addmul(s,c,x,prec);
		}
	}
	arf_get_mpfr(res,arb_midref(s),MPFR_RNDN);
	return mpfr_get_real(res,MPFR_RNDN);
}

// max_{k >= 0} |a(p^k)|/p^k for genus 2
// When p = 3, there are two L-polynomials that have a(9)/9 = 7/3,
//   and they occur iff |a(3)| = 6.
// In all other cases, the max ratio is attained at 1 or p.
static intpair g2_apk_max_ratio(int p,const rowdata_t *row) {
	if (!(row->q % p)) return (intpair){.l=1,.r=1};
	if (p > n0)
		switch (p) {
		case 2: return (intpair){.l=2,.r=1};
		case 3: return (intpair){.l=7,.r=3};
		case 5: return (intpair){.l=8,.r=5};
		case 7: return (intpair){.l=10,.r=7};
		case 11: return (intpair){.l=12,.r=11};
		case 13: return (intpair){.l=14,.r=13};
		default: return (intpair){.l=1,.r=1};
		}
	int64_t a = labs(coeffs[p].a);
	if (row->qtmask)
		for (int j=0;j<nqts;j++)
			if ((row->qtmask & (1<<j)) && qts[j].p == p) {
				a = labs(qts[j].L[1]); // abs(A[p]) of the twist
				break;
			}
	if (a <= p) return (intpair){.l=1,.r=1};
	if (p != 3 || a < 6) return (intpair){.l=a,.r=p};
	return (intpair){.l=7,.r=3};
}

// max |a_n|/n
static intpair an_max_ratio(const rowdata_t *row) {
	if (g == 1) return (intpair){.l=1,.r=1};
	intpair r2 = g2_apk_max_ratio(2,row);
	intpair r3 = g2_apk_max_ratio(3,row);
	intpair r5 = g2_apk_max_ratio(5,row);
	intpair r7 = g2_apk_max_ratio(7,row);
	intpair r11 = g2_apk_max_ratio(11,row);
	intpair r13 = g2_apk_max_ratio(13,row);
	return (intpair){.l=r2.l*r3.l*r5.l*r7.l*r11.l*r13.l,
		.r=r2.r*r3.r*r5.r*r7.r*r11.r*r13.r};
}

// assume nmax <= n0^{3/2}
// then only unknown terms are c_p and c_{p^2}
// a_p contributes c(B,p)*a_p*log(p)*G(log(p))/p^2
// a_{p^2} contributes c(B,p^2)*a_{p^2}*log(p^2)*G(log(p^2))/p^4
// get pari code to return a_n(A), a_n(B), c_n(A,B)

static void optimize(void) {
	int i,j,l,n,p,q,r;
	mpfi_t t,rhs;
	mpfr_t y;
	glp_prob *lp;
	glp_smcp smcp;
	REAL *val;
	int *rlist,*ia,*ja,nrows,nr;
	intpair *bounds;

	setbuf(stdout,NULL);
	mpfr_set_default_prec(mpfiprec);
	nrows = ftable(&rowdata);
	rlist = (int *)malloc(nmax*sizeof(rlist[0]));
	bounds = (intpair *)malloc((nmax+1)*sizeof(intpair));

	mpfi_init(t);
	mpfr_init(y);
	mpfi_init(rhs);

	// multiply rhs by sup{|a_n|/n}
	for (l=0;l<nrows;l++) {
		intpair an_ratio = an_max_ratio(&rowdata[l]);
		mpfi_mul_si(rowdata[l].f[0],rowdata[l].f[0],an_ratio.l);
		mpfi_div_si(rowdata[l].f[0],rowdata[l].f[0],an_ratio.r);
	}

	nr = 0;
	for (n=1;n<=nmax;n++) {
		q = getq(n);
		if (q == n) rlist[nr++] = q;
		for (l=0;l<nrows;l++) {
			mpfi_mul_si(t,rowdata[l].f[n],coeffs[n].a);
			mpfi_sub(rowdata[l].f[0],rowdata[l].f[0],t);
			if (q) {
				mpfi_mul_si(t,rowdata[l].f[n],coeffs[n/q].a);
				if (q == n) mpfi_set_ui(rowdata[l].f[q],0);
				mpfi_add(rowdata[l].f[q],rowdata[l].f[q],t);
			}
		}
	}

	// renormalize the coefficients
	int bmin = INT_MAX;
	for (l=0;l<nrows;l++) {
		mpfi_set(t,rowdata[l].f[rlist[0]]);
		for (j=1;j<nr;j++) mpfi_union(t,t,rowdata[l].f[rlist[j]]);
		mpfi_abs(t,t);
		mpfi_div_fr(rowdata[l].f[0],rowdata[l].f[0],&t->right);
		for (j=0;j<nr;j++) {
			mpfi_div_fr(rowdata[l].f[rlist[j]],rowdata[l].f[rlist[j]],&t->right);
			mpfi_diam_abs(&t->left,rowdata[l].f[rlist[j]]);
			if (mpfr_sgn(&t->left) > 0) {
				int b = -mpfr_get_exp(&t->left);
				if (b < bmin) bmin = b;
			}
		}
	}
	if (bmin < BITS)
		fprintf(stderr,"line=%d, N=%d, r=%d: precision loss (accuracy %d bits)\n",line,N,rootnumbers,bmin);

	if (verbose)
		printf("starting line=%d, N=%d, r=%d, n0=%d, nmax=%d, ncols=%d, nrows=%d\n",
			line,N,rootnumbers,n0,nmax,nr,nrows);

	lp = glp_create_prob();
	glp_init_smcp(&smcp);
	smcp.meth = GLP_DUAL;//GLP_PRIMAL;
	smcp.msg_lev = verbose ? GLP_MSG_ON : GLP_MSG_OFF;
	smcp.tm_lim = timelimit * 30000; // spend half the time on each stage
	smcp.tol_piv = simplex_tolerance;
	smcp.tol_bnd = smcp.tol_dj = simplex_tolerance * 100;
	smcp.r_test = GLP_RT_FLIP;
	glp_add_rows(lp,nrows);
	glp_add_cols(lp,nr);

	for (j=0;j<nr;j++) {
		if (issquare(&p,r=rlist[j])) {
			int64_t a2 = coeffs[p].a*coeffs[p].a;
			int64_t bmin = (a2 ? (int64_t)sqrt(4*p*a2)+1 : 0) - 2*p;
			int64_t bmax = 2*p+a2/4;
			bounds[r].l = a2-bmax-coeffs[r].a;
			bounds[r].r = a2-bmin-coeffs[r].a;
		} else {
			int64_t a = (int64_t)sqrt(r*16);
			bounds[r].l = -a-coeffs[r].a;
			bounds[r].r = a-coeffs[r].a;
		}
		glp_set_col_bnds(lp,j+1,GLP_DB,(double)bounds[r].l,(double)bounds[r].r);
	}

	ia = (int *)malloc(((size_t)nrows*nr+1)*sizeof(ia[0]));
	ja = (int *)malloc(((size_t)nrows*nr+1)*sizeof(ja[0]));
	val = (REAL *)malloc(((size_t)nrows*nr+1)*sizeof(val[0]));
	for (i=1,l=0;l<nrows;l++) {
		mpfi_set(rhs,rowdata[l].f[0]);
		for (j=0;j<nr;j++) {
			r = rlist[j];
			mpfi_get_fr(y,rowdata[l].f[r]);
			val[i] = mpfr_get_real(y,MPFR_RNDN);
			if (FABS(val[i]) < simplex_tolerance) {
				mpfi_mul_intpair(t,rowdata[l].f[r],bounds[r]);
				mpfi_sub(rhs,rhs,t);
			} else {
				ia[i] = l+1;
				ja[i] = j+1;
				i++;
			}
		}
		glp_set_row_bnds(lp,l+1,GLP_DB,
			mpfr_get_real(&rhs->left,MPFR_RNDD),
			mpfr_get_real(&rhs->right,MPFR_RNDU));
	}
	glp_load_matrix(lp,i-1,ia,ja,val);
	glp_set_obj_dir(lp,GLP_MIN);

	arb_t *s = (arb_t *)malloc((nr+1)*sizeof(arb_t));
	mpfi_t *v = (mpfi_t *)malloc((nr+1)*sizeof(mpfi_t));
	for (j=0;j<=nr;j++) {
		arb_init(s[j]);
		mpfi_init(v[j]);
	}
	for (int iter=0;;iter++) {
		bestg(); // choose best G for given a(n)

		for (i=0;i<=2*K;i++)
			arb_set(traces[i],initial_traces[i]);
		REAL t1 = eval_trace(s[0],0,0,0);
		if (verbose) printf("nominal trace %g\n",to_double(t1));
		glp_set_obj_coef(lp,0,t1);

		for (j=0;j<nr;j++) {
			if (issquare(&p,r=rlist[j])) {
				int64_t c = 2*coeffs[r].b-coeffs[p].b*coeffs[p].b; // c_{p^2}(B)
				glp_set_obj_coef(lp,j+1,eval_trace(s[j+1],p,2,2*c));
			} else
				glp_set_obj_coef(lp,j+1,eval_trace(s[j+1],r,1,coeffs[r].b));
		}
		if (glp_simplex(lp,&smcp) == GLP_EFAIL) {
			fprintf(stderr,"line=%d, N=%d, r=%d: simplex solver failed\n",
				line,N,rootnumbers);
			exit(0);
		}
		t1 = glp_get_obj_val(lp);
		if (verbose)
			printf("worst case trace %g, status=%d\n",to_double(t1),glp_get_status(lp));
		// take a combination of the rows weighted by the dual lp variables
		// we have to add up the coefficients separately before
		// multiplying by A[r], since interval arithmetic does not obey
		// the distributive law
		for (j=0;j<=nr;j++) mpfi_set_ui(v[j],0);
		for (l=0;l<nrows;l++) {
			mpfr_set_real(y,glp_get_row_dual(lp,l+1),GMP_RNDN);
			mpfi_mul_fr(t,rowdata[l].f[0],y);
			mpfi_add(v[0],v[0],t);
			for (j=0;j<nr;j++) {
				mpfi_mul_fr(t,rowdata[l].f[rlist[j]],y);
				mpfi_add(v[j+1],v[j+1],t);
			}
		}
		arb_get_mpfi(t,s[0]);
		mpfi_add(v[0],v[0],t);
		for (j=0;j<nr;j++) {
			arb_get_mpfi(t,s[j+1]);
			mpfi_sub(t,t,v[j+1]);
			mpfi_mul_intpair(t,t,bounds[rlist[j]]);
			mpfi_add(v[0],v[0],t);
		}
		if (iter) break;

		if (verbose) printf("res=%g\n",mpfr_get_d(&v[0]->left,MPFR_RNDD));
		for (j=0;j<nr;j++)
			if (issquare(&p,r=rlist[j])) {
				int64_t c = 2*coeffs[r].b-coeffs[p].b*coeffs[p].b; // c_{p^2}(B)
				record(p,2,to_double(2*c*glp_get_col_prim(lp,j+1)),0);
			} else
				record(r,1,to_double(coeffs[r].b*glp_get_col_prim(lp,j+1)),0);
	}
	printf("line=%d, N=%d, r=%d, res=%g\n",
			line,N,rootnumbers,mpfr_get_d(&v[0]->left,MPFR_RNDD));
}

static void quit(void) {
	printf("error while parsing line %d\n",line);
	exit(0);
}

static size_t veclen(const char *s) {
	size_t n;
	for (n=1;*s;s++) n += (*s == ',');
	return n;
}

static int parse(uint32_t *degree,arb_t conductor,const char *qtwist,const char *prefix) {
	static char *cmd;
	char *s,*c;
	size_t i,j;
	cmd = (char *)realloc(cmd,strlen(qtwist)+strlen(prefix)+32);
	sprintf(cmd,"golp([%d,%d,\"%s\",%s],%d)",N,rootnumbers,qtwist,prefix,nmax);
	if (!(s=pari(cmd))) quit();
	for (i=j=0;s[i];i++)
		if (s[i] != ' ') s[j++] = s[i];
	s[j] = 0;
	if (*s != '[') quit();
	if (s[1] == ']') { free(s); return 0; }
	if (!(c=strtok(s+1,",")) || sscanf(c,"%u",degree) != 1)
		quit();
	if (!(c=strtok(NULL,",")) || arb_set_str(conductor,c,prec) != 0) quit();
	c += strlen(c)+1;
	if (*c != '[') quit();
	int64_t *A = (int64_t *)&coeffs[1];
	for (i=0,c=strtok(c+1,",]");i<3*nmax&&c;i++,c=strtok(NULL,",]"))
		if (sscanf(c,"%ld",A+i) != 1) quit();
	if (i < 3*nmax) quit();
	free(s);
	return nmax;
}

int main(int argc,char *argv[]) {
	char *cmd = argv[0];
	FILE *fp;

	while (argc > 1 && *argv[1] == '-')
		if (!strcmp(argv[1],"-v")) {
			verbose = 2;
			argv++, argc--;
		} else if (argc > 2 && !strcmp(argv[1],"-t")) {
			sscanf(argv[2],"%u",&timelimit);
			argv += 2, argc -= 2;
		} else if (argc > 2 && !strcmp(argv[1],"-f")) {
			sscanf(argv[2],"%u",&fprocs);
			argv += 2, argc -= 2;
		}

	if (argc < 5 || !(fp=fopen(argv[1],"r"))
	|| sscanf(argv[3],"%d",&line) != 1
	|| sscanf(argv[4],"%d",&nmax) != 1) {
		printf("usage: %s [-v] [-t mins] [-f fprocs] allsols.txt surfaces.gp line nmax [n0]\n",cmd);
		printf("-t indicates the max total time to spend in the simplex solver (default 120)\n");
		printf("-f indicates the number of threads to use in ftable (default all)\n");
		return 0;
	}
	if (argc > 5) sscanf(argv[5],"%d",&n0);

	if (!fprocs) fprocs = get_nprocs();
	arb_t conductor,res;
	arb_init(conductor);
	arb_init(res);
	coeffs = (coeff_t *)malloc((nmax+1)*3*sizeof(int64_t));

	pari_setup();
#ifdef EMBED_GP_SOURCE
const char src[]={
#include "ef.gp.h"
};
	pari_read_string(src);
#else
	pari_read_file("ef.gp");
#endif
	if (!pari_readvec("all_surfaces_1500",argv[2])) {
		printf("cannot read %s\n",argv[2]);
		return 1;
	}

	char *buf=NULL;
	size_t n=0;
	int i = 0;
	while (getline(&buf,&n,fp) > 0) {
		if (++i != line) continue;
		uint32_t degree;
		char *s=buf,*t,*qtwist;
		if (!(t=strsep(&s,":")) || sscanf(t,"%d",&N) != 1) quit();
		if (!(t=strsep(&s,":")) || sscanf(t,"%d",&rootnumbers) != 1) quit();
		if (!strsep(&s,":")) quit(); // ignore mask
		if (!(qtwist=strsep(&s,":")) || qtwist_init(qtwist) < 0) quit();
		if (!(t=strsep(&s,":\n")) || *t != '[') quit();
		if (!n0) n0 = veclen(t);
		if (nmax <= n0 || (int64_t)nmax*nmax > (int64_t)n0*n0*n0) {
			printf("n0 = %d, nmax = %d\n",n0,nmax);
			printf("need n0 < nmax <= n0^1.5\n");
			continue;
		}
		if (!parse(&degree,conductor,qtwist,t)) {
			printf("line %d, N=%d, r=%d: NO MATCH\n",line,N,rootnumbers);
			continue;
		}
		init_trace();
		rhs(degree,conductor,0);
		lhs(0);
		for (int j=0;j<=2*K;j++)
			arb_set(initial_traces[j],traces[j]);
		optimize();
	}
	return 0;
}
