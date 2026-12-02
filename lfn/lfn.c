#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <time.h>
#include <assert.h>
#include <math.h>
#include <float.h>
#include <unistd.h>
#include <signal.h>
#include <semaphore.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <sys/prctl.h>
#include <quadmath.h>
#include <omp.h>
#include "glpk.h"
#include <acb_dirichlet.h>
#include "lfn.h"
#include "m61mod.h"
#include "fplll_wrapper.h"

int ftable(rowdata_t **);

// simplex method control parameters
static int use_simplex = 1;
const REAL simplex_tolerance = ldexp(1,22-BITS);
const int simplex_iter_per_block = 5000;
const int simplex_blocks = 100;
const int simplex_debug_output = 0;

// core floating point and LLL parameters
static int use_lll = 1;
#define num_obj_vars_default 10
static int num_obj_vars = num_obj_vars_default;
mpfr_prec_t mpfiprec = BITS * 2;
const int lll_scale_bits = BITS;
const int Mbits = 20;

static char **argv_in;
static int argc_in;
static double start_time;

#define maxnp 9
typedef struct {
	int omega,i[maxnp],e[maxnp],q[maxnp];
} fstruct;

int g,N,rootnumbers,rootnumber_mask=0,comparison_length,n0,np,nmax,verbose,refine_mode,fprocs,nprocs,use_twists=1;
int pN[maxnp],omegaN;

qtwist_t *qts;
int nqts = 0;

static int nrows;
static rowdata_t *rowdata;
static glp_prob *lp;
static glp_smcp smcp;
static intpair *A;
static fstruct *factor;
static mpfi_t **c,*v;
static REAL *val=NULL;
static int *rlist,*ia,*ja;
static mpz_t *B;
static int64_t *initial;
static int ninitial;
static struct sol {
	int64_t *A;
	uint32_t length,mult;
} *sol;
static size_t *nsol,nsolmax;

typedef struct {
	int k,q_in,q_out,empty_interval;
	int *vars; // (num_obj_vars+1)/2 * 2
	intpair *rhs; // num_obj_vars
	int64_t *Uinv; // num_obj_vars * num_obj_vars
	lfactor **L;
} qentry;
typedef struct {
	sem_t activity_sem,finished_sem;
	pthread_mutex_t mu_a,mu_index,mu_sol;
	int *a,*index_list,*npending;
	size_t nq,nqmax,nodes,heap_length,min_pending;
} jobqueue_t;
static jobqueue_t *jobqueue;
static qentry *qbase;
static size_t mq;

static void print_qts(void) {
	printf(", qtwists=");
	for (int j=0;j<nqts;j++) {
		if (j > 0) printf(".");
		printf("%s",qts[j].str);
	}
}

static void print_initial(void) {
	printf(", initial=[");
	for (int j=0;initial&&j<ninitial;j++) {
		if (j > 0) printf(",");
		printf("%ld",initial[j]);
	}
	printf("]");
}

static void print_config(void) {
	printf("[%.3f] %s: nprocs=%d, simplex=%d, lll=%d, vars=%d, prec=%ld, g=%d, N=%d, rootnums=%d, mask=%d, nsolmax=%lu, n0=%d, nmax=%d, nrows=%d",
	get_time()-start_time,argv_in[0],nprocs,use_simplex,use_lll,num_obj_vars,mpfiprec,g,N,rootnumbers,rootnumber_mask,nsolmax,n0,nmax,nrows);
	print_qts();
	print_initial();
}

static void print_command(const char *header) {
	printf("%s%s",header,argv_in[0]);
	for (int i=1;i<argc_in;i++)
		printf(" %s",argv_in[i]);
	printf("\n");
}

static void print_exit_message(const char *s) {
	printf("%s ",s);
	print_config();
	printf(", nsol=%lu, nodes=%lu, nqmax=%lu, nq=%lu, nextn=%lu\n",
		*nsol,jobqueue->nodes,jobqueue->nqmax,jobqueue->nq,jobqueue->min_pending);
}

static pid_t main_pid,*child_pids;
static int nchildren;

// The main process kills its workers and exits; this is also its handler for
// SIGTERM and SIGINT. (We avoid signalling the whole process group, which may
// include the caller.)
static void die_gracefully(int sig) {
	for (int j=0;j<nchildren;j++)
		kill(child_pids[j],SIGTERM);
	print_command("\nTODO: ");
	print_exit_message("KILLED");
	exit(0);
}

// abort all lfn processes; a worker asks the main process to do it
static void early_abort(const char *s) {
	printf("%s\n",s);
	fflush(stdout);
	if (getpid() == main_pid) die_gracefully(SIGTERM);
	if (getppid() != main_pid) _exit(1); // the main process is already gone
	kill(main_pid,SIGTERM);
	for (;;) pause(); // wait to be killed
}

static inline size_t matching_coeffs(struct sol *x,struct sol *y) {
	size_t i;
	for (i=0;i<x->length&&i<y->length&&x->A[i]==y->A[i];i++);
	return i;
}

static void print_prefix(const char *s,int l) {
	printf("%s [1",s);
	for (int n=2;n<=l;n++)
		printf(",%ld",A[n].l);
	printf("]\n");
	fflush(stdout);
}

static void addmatch(lfactor **L) {
	pthread_mutex_lock(&jobqueue->mu_sol);
	A[1].l = 1;
	for (int n=2;n<=n0;n++)
		A[n].l = A[n/factor[n].q[0]].l * L[factor[n].i[0]]->a[factor[n].e[0]].l;
	if (verbose > 1) print_prefix("MATCH",n0);

	for (int n=0;n<n0;n++) sol[*nsol].A[n] = A[n+1].l;
	sol[*nsol].length = n0;
	sol[*nsol].mult = 1;

	int i,imax;
	size_t lmax;
	for (i=0;i<*nsol;i++) {
		size_t l = matching_coeffs(&sol[i],&sol[*nsol]);
		if (l >= comparison_length) {
			sol[i].length = l;
			sol[i].mult++;
			break;
		}
		if (!i || l > lmax)
			imax = i, lmax = l;
	}
	if (i == *nsol) {
		if (i < nsolmax)
			*nsol = i+1;
		else {
			sol[imax].length = lmax;
			sol[imax].mult++;
		}
	}
	pthread_mutex_unlock(&jobqueue->mu_sol);
}

// sum of the absolute values of v; assumes n > 0
static void L1norm(mpz_t s,const mpz_t *v,int n) {
	mpz_abs(s,v[0]); // this is safe even if s = v[0]
	for (int i=1;i<n;i++)
		if (mpz_sgn(v[i]) < 0)
			mpz_sub(s,s,v[i]);
		else
			mpz_add(s,s,v[i]);
}

// comparison function for sorting row indices by key values in the B array
static int norm_cmp(const void *i,const void *j) {
	return mpz_cmp(B[*(const int *)i],B[*(const int *)j]);
}

static inline int nonzero(const mpz_t *x,int n) {
	for (int i=0;i<n;i++) if (mpz_sgn(x[i])) return 1;
	return 0;
}

static int lll(int64_t *Uinv,intpair *rhs,int64_t *count,int kmin,int kmax,int nr) {
	int i,j,k,l,n=nr-1,m=nrows;
	static mpfi_t x,fprhs;
	static mpfr_t y;
	static mpz_t z1,z2,tcount;
	static int64_t *U;
	static intpair *trhs;
	static int init;

	if (!init) {
		mpfi_init(x);
		mpfi_init(fprhs);
		mpfr_init(y);
		mpz_init(z1);
		mpz_init(z2);
		mpz_init(tcount);
		U = (int64_t *)malloc((num_obj_vars+nrows)*num_obj_vars*sizeof(*U));
		trhs = (intpair *)malloc(num_obj_vars*sizeof(*trhs));
		init = 1;
	}

	// in lll.gp: rows i, columns j
	// here the matrix is transposed, rows l, columns j
	//   so new_l = old_j, new_j = old_i
	// assume *count starts with a trivial bound
	int bestk = 0;
	for (k=kmax;k>=kmin;) {
		for (l=0;l<k+m;l++) for (j=0;j<n+m;j++) mpz_set_ui(B[l*(n+m)+j],0);
		for (l=0;l<m;l++) {
			mpfi_sub(fprhs,c[0][l],c[1][l]);
			mpfi_mul_2si(fprhs,fprhs,lll_scale_bits);
			for (j=1;j<=n;j++) {
				mpfi_mul_2si(x,c[rlist[j]][l],lll_scale_bits);
				mpfi_get_fr(y,x);
				mpfr_get_z(z1,y,MPFR_RNDN);
				mpfi_sub_z(x,x,z1);
				mpfi_mul_intpair(x,x,A[rlist[j]]);
				mpfi_sub(fprhs,fprhs,x);
				mpz_mul_si(B[(k+l)*(n+m)+j-1],z1,diam(A[rlist[j]]));
			}
			mpfr_get_z(z1,&fprhs->left,MPFR_RNDU);
			mpfr_get_z(z2,&fprhs->right,MPFR_RNDD);
			mpz_sub(B[(k+l)*(n+m)+n+l],z2,z1);
		}
		mpz_set_ui(z1,1);
		mpz_mul_2exp(z1,z1,lll_scale_bits+Mbits);
		for (j=1;j<=k;j++)
			mpz_mul_si(B[(j-1)*(n+m)+(j-1)],z1,diam(A[rlist[j]]));

		mpz_t *L=B,*T=L+(k+m)*(n+m);
		fplll_wrapper(L,T,B,k+m,n+m);

// B is (k+m) x (n+m)
// L is (k+m) x (n+m)
// T is (k+m) x (k+m)
// U: rows in rows array and first k columns
// S: rows in rows array and last m columns

/*
2024/01/21:
The problem seems to be that fplll is returning more than k rows that
pass the criterion below, and we're not picking out the right ones to
get an invertible matrix. The solution is to sort the useable rows by
L^1 norm of the corresponding row of L, and pick out a k x k submatrix
with full rank mod 2^61-1 using the greedy algorithm (i.e. compute the
row echelon form and throw out a row if it's a linear combination of
ones already chosen). We could even do this iteratively, computing the
reduced row echelon form and the inverse matrix as we go.

At that point, having computed the inverse mod 2^61-1, we might as well
take the additional step of intersecting with the Hasse bounds when the
volume of the right-hand side is not too large.

2024/01/23:
The usual row-echelon algorithm does row swaps to find a row with a
pivot in the next column, but we should try to keep the rows in order
to favor short vectors. There are two options (that should lead to
equivalent matrices):
1. rotate the pivot row into place
2. reorder the columns so we always choose a pivot from the next row
that increases the rank

2024/01/28:
I've implemented this using option 2. I currently recompute the inverse
matrix, which is a bit wasteful, but it probably doesn't matter too much.
I also haven't intersected with the Hasse bounds, but that also doesn't
seem to matter very much; once this starts working, it almost immediately
finds a unique integer point on the right-hand side.
*/
		int rows[k+m];
		for (l=0,i=0;l<k+m;l++)
			if (nonzero(T+(k+m)*l,k) && nonzero(T+(k+m)*l+k,m)) {
				L1norm(L[l],L+(n+m)*l,n+m); // this clobbers earlier entries in L
				rows[i++] = l;
			}
		if (i < k) { k = i; continue; }
		qsort(rows,i,sizeof(rows[0]),norm_cmp);

		for (l=0;l<i;l++)
		for (j=0;j<k;j++)
			U[rows[l]*k+j] = mpz_fdiv_ui(T[rows[l]*(k+m)+j],M61UI);

		// row reduce the matrix until we get full rank
		int r,pivot_col[k];
		for (r=0;r<k&&r<i;) {
			int64_t t;
			for (l=0;l<r;l++) {
				t = U[rows[r]*k+pivot_col[l]];
				for (j=pivot_col[l];j<k;j++)
					U[rows[r]*k+j] = m61sub(U[rows[r]*k+j],m61mul(t,U[rows[l]*k+j]));
			}
			for (j=0;j<k&&!U[rows[r]*k+j];j++);
			if (j == k) {
				i--;
				for (l=r;l<i;l++) rows[l] = rows[l+1];
			} else {
				pivot_col[r] = j;
				t = m61inv(U[rows[r]*k+j]);
				for (;j<k;j++) U[rows[r]*k+j] = m61mul(U[rows[r]*k+j],t);
				r++;
			}
		}
		if (r < k) { k = r; continue; }

		// take a combination of the rows weighted by the dual variables
		// we have to add up the coefficients separately before
		// multiplying by A[r], since interval arithmetic does not obey
		// the distributive law
		mpz_set_ui(tcount,1);
		for (i=0;i<k;i++) {
			mpfi_set_ui(v[0],0);
			for (j=0;j<nr;j++) mpfi_set_ui(v[rlist[j]],0);
			for (l=0;l<m;l++) {
				mpfi_mul_z(x,c[0][l],T[rows[i]*(k+m)+k+l]);
				mpfi_div_2ui(x,x,Mbits);
				mpfi_add(v[0],v[0],x);
				for (j=0;j<nr;j++) {
					mpfi_mul_z(x,c[rlist[j]][l],T[rows[i]*(k+m)+k+l]);
					mpfi_div_2ui(x,x,Mbits);
					mpfi_add(v[rlist[j]],v[rlist[j]],x);
				}
			}
			for (j=1;j<=k;j++) {
				U[i*k+j-1] = m61sub(0,mpz_fdiv_ui(T[rows[i]*(k+m)+j-1],M61UI));
				mpfi_add_z(v[rlist[j]],v[rlist[j]],T[rows[i]*(k+m)+j-1]);
			}
			for (j=0;j<nr;j++) {
				mpfi_mul_intpair(x,v[rlist[j]],A[rlist[j]]);
				mpfi_sub(v[0],v[0],x);
			}
			mpfr_get_z(z1,&v[0]->left,MPFR_RNDU);
			trhs[i].l = mpz_fdiv_ui(z1,M61UI);
			mpfr_get_z(z2,&v[0]->right,MPFR_RNDD);
			trhs[i].r = mpz_fdiv_ui(z2,M61UI);
			mpz_sub(z2,z2,z1);
			if (mpz_sgn(z2) < 0) {
				*count = 0;
				return k;
			}
			mpz_add_ui(z2,z2,1);
			mpz_mul(tcount,tcount,z2);
			if (mpz_cmp_si(tcount,*count) >= 0) break;
		}
		if (i == k && m61matinv(U,U,k)) {
			*count = mpz_get_si(tcount);
			memcpy(rhs,trhs,k*sizeof(*rhs));
			memcpy(Uinv,U,k*k*sizeof(*Uinv));
			bestk = k;
			if (*count <= 1) return k;
		}
		k = min(k-1,i);
	}
	return bestk;
}

static void shared_memory_init(void) {
	size_t mem, n1 = (n0+2) & ~1;
	void *shared_memory;
	for (;;) {
		mem = sizeof(*jobqueue)+n1*sizeof(jobqueue->npending[0])
		+sizeof(*nsol)+(nsolmax+1)*(sizeof(sol[0])+n0*sizeof(int64_t))
		+mq*(2*sizeof(int)+sizeof(qentry)+
			+(num_obj_vars+1)/2*2*sizeof(int)
			+num_obj_vars*(sizeof(intpair)+num_obj_vars*sizeof(int64_t))
			+np*sizeof(lfactor *));
		shared_memory = mmap(NULL,mem,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
		if (shared_memory != MAP_FAILED) break;
		mq >>= 1;
		if (!mq) {
			printf("failed to allocate %lu bytes of shared memory\n",mem);
			exit(0);
		}
		printf("Warning: decreasing queue length to %lu\n",mq);
		fflush(stdout);
	}
	
	jobqueue = (jobqueue_t *)shared_memory;
	qbase = (qentry *)(jobqueue + 1);
	lfactor **Lbase = (lfactor **)(qbase+mq);
	for (int i=0;i<mq;i++) {
		qbase[i].L = Lbase;
		qbase[i].vars = (int *)(qbase[i].L + np);
		qbase[i].rhs = (intpair *)(qbase[i].vars + (num_obj_vars+1)/2*2);
		qbase[i].Uinv = (int64_t *)(qbase[i].rhs + num_obj_vars);
		Lbase = (lfactor **)(qbase[i].Uinv + num_obj_vars*num_obj_vars);
	}

	memset(jobqueue,0,sizeof(*jobqueue));
	jobqueue->a = (int *)Lbase;
	jobqueue->index_list = jobqueue->a + mq;
	for (int i=0;i<mq;i++) jobqueue->index_list[i] = i;
	jobqueue->npending = jobqueue->index_list + mq;
	memset(jobqueue->npending,0,n1*sizeof(jobqueue->npending[0]));
	jobqueue->min_pending = n0+1;
	sem_init(&jobqueue->activity_sem,1,0);
	sem_init(&jobqueue->finished_sem,1,0);

	pthread_mutexattr_t att;
	pthread_mutexattr_init(&att);
	pthread_mutexattr_setpshared(&att,PTHREAD_PROCESS_SHARED);
	pthread_mutexattr_settype(&att,PTHREAD_MUTEX_ADAPTIVE_NP);
	pthread_mutex_init(&jobqueue->mu_index,&att);
	pthread_mutex_init(&jobqueue->mu_a,&att);
	pthread_mutex_init(&jobqueue->mu_sol,&att);

	nsol = (size_t *)(jobqueue->npending + n1); *nsol = 0;
	sol = (struct sol *)(nsol+1);
	int64_t *A = (int64_t *)(sol+nsolmax+1);
	for (int i=0;i<=nsolmax;i++) {
		sol[i].A = A;
		A += n0;
	}
}

static inline int heap_cmp(int x,int y) {
	return qbase[jobqueue->a[x]].q_in - qbase[jobqueue->a[y]].q_in;
}

static inline void heap_swap(int x,int y) {
	int t = jobqueue->a[x];
	jobqueue->a[x] = jobqueue->a[y];
	jobqueue->a[y] = t;
}

static inline void heap_insert(int i) {
	int j,k;
	pthread_mutex_lock(&jobqueue->mu_a);
	j = jobqueue->heap_length++;
	jobqueue->a[j] = i;
	while (j > 0 && heap_cmp(k=(j-1)>>1,j) > 0) {
		heap_swap(j,k);
		j = k;
	}
	pthread_mutex_unlock(&jobqueue->mu_a);
}

static inline int heap_remove(void) {
	int j,k,res;
	pthread_mutex_lock(&jobqueue->mu_a);
	res = jobqueue->a[0];
	jobqueue->a[j=0] = jobqueue->a[--jobqueue->heap_length];
	while ((k=2*j+1) < jobqueue->heap_length) {
		if (k+1 < jobqueue->heap_length && heap_cmp(k+1,k) < 0) k++;
		if (heap_cmp(j,k) <= 0) break;
		heap_swap(j,k);
		j = k;
	}
	pthread_mutex_unlock(&jobqueue->mu_a);
	return res;
}

static void enqueue(lfactor **L,int q) {
	pthread_mutex_lock(&jobqueue->mu_index);
	if (jobqueue->nq >= mq) early_abort("QUEUE_OVERFLOWED");
	int i = jobqueue->index_list[jobqueue->nq];
	if (++jobqueue->nq > jobqueue->nqmax) jobqueue->nqmax = jobqueue->nq;
	jobqueue->nodes++;
	if (verbose == 1) {
		jobqueue->npending[q]++;
		if (q < jobqueue->min_pending) jobqueue->min_pending = q;
	}
	pthread_mutex_unlock(&jobqueue->mu_index);

	memcpy(qbase[i].L,L,np*sizeof(L[0]));
	qbase[i].q_in = q, qbase[i].q_out = 0;
	heap_insert(i);
	sem_post(&jobqueue->activity_sem);
}

// max_{k >= 0} |a(p^k)|/p^k for genus 2
// When p = 3, there are two L-polynomials that have a(9)/9 = 7/3,
//   and they occur iff |a(3)| = 6.
// In all other cases, the max ratio is attained at 1 or p.
static intpair g2_apk_max_ratio(int p,const rowdata_t *row) {
	if (!(row->q % p)) return (intpair){.l=1,.r=1};
	if (p > nmax)
		switch (p) {
		case 2: return (intpair){.l=2,.r=1};
		case 3: return (intpair){.l=7,.r=3};
		case 5: return (intpair){.l=8,.r=5};
		case 7: return (intpair){.l=10,.r=7};
		case 11: return (intpair){.l=12,.r=11};
		case 13: return (intpair){.l=14,.r=13};
		default: return (intpair){.l=1,.r=1};
		}
	int64_t a = (A[p].l + A[p].r >= 0) ? A[p].r : -A[p].l; // max(abs(A[p]))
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

static int solve_for_aq(intpair *aq,const mpfi_t *x,int nr) {
	static mpfi_t t,rhs,num,den;
	static int init;
	if (!init) {
		mpfi_init(t);
		mpfi_init(rhs);
		mpfi_init(num);
		mpfi_init(den);
		init = 1;
	}

	// We use two methods to solve for a(q). The first is more
	// conservative and estimates the contribution from a(n)
	// for which q is a proper unitary divisor of n by using
	// the known bounding interval for a(n).
	//
	// The second uses the factorization a(n) = a(q)a(n/q)
	// and makes the a(n/q) interval part of the denominator.
	// This sometimes does better, but we have to deal
	// carefully with division by intervals containing 0,
	// and there are cases where it does worse.

	mpfi_set(rhs,x[0]);
	mpfi_set(num,x[0]);
	mpfi_set_ui(den,0);
	int n,q=rlist[1];
	for (int j=0;j<nr;j++) {
		if (j != 1) {
			mpfi_mul_intpair(t,x[rlist[j]],A[rlist[j]]);
			mpfi_sub(rhs,rhs,t);
		}
		if (rlist[j] % q || gcd(q,n=rlist[j]/q) != 1)
			mpfi_sub(num,num,t); // j != 1 in this case, so t is already set
		else {
			mpfi_mul_intpair(t,x[rlist[j]],A[n]);
			mpfi_add(den,den,t);
		}
	}
	if (mpfi_has_zero(den)) {
		mpfi_div_ext(num,den,num,den);
		mpfi_interv_si(t,aq->l,aq->r);
		mpfi_intersect(num,num,t);
		mpfi_intersect(den,den,t);
		mpfi_union(t,num,den);
	} else
		mpfi_div(t,num,den);
	mpfi_div(rhs,rhs,x[q]);
	mpfi_intersect(t,t,rhs);

	if (mpfr_cmp_si(&t->left,aq->l) > 0)
		aq->l = mpfr_get_si(&t->left,MPFR_RNDU);
	if (mpfr_cmp_si(&t->right,aq->r) < 0)
		aq->r = mpfr_get_si(&t->right,MPFR_RNDD);
	return (aq->r < aq->l);
}

static void set_matrix(int nr,REAL eps) {
	int i,j,l,r;
	static mpfi_t t,rhs;
	static mpfr_t y;
	static int init;
	static int nralloc;

	if (nr > nralloc) {
		if (!init) {
			mpfi_init(t);
			mpfi_init(rhs);
			mpfr_init(y);
			init = 1;
		}
		size_t n = (size_t)nrows*nr+1;
		val = (REAL *)realloc(val,n*(sizeof(REAL)+2*sizeof(int)));
		ia = (int *)(val + n);
		ja = ia + n;
		nralloc = nr;
	}
	for (i=1,l=0;l<nrows;l++) {
		mpfi_set(rhs,c[0][l]);
		for (j=0;j<nr;j++) {
			r = rlist[j];
			mpfi_get_fr(y,c[r][l]);
			val[i] = mpfr_get_real(y,MPFR_RNDN);
			if (!j || FABS(val[i]) < eps) {
				mpfi_mul_intpair(t,c[r][l],A[r]);
				mpfi_sub(rhs,rhs,t);
			} else {
				ia[i] = l+1;
				ja[i] = j;
				i++;
			}
		}
		glp_set_row_bnds(lp,l+1,GLP_DB,
			mpfr_get_real(&rhs->left,MPFR_RNDD),
			mpfr_get_real(&rhs->right,MPFR_RNDU));
	}
	glp_load_matrix(lp,i-1,ia,ja,val);
}

static int *col_stat[2],*row_stat[2],nr_save[2],warm_start;
static void save_lp_state(int dir,int nr) {
	if (!row_stat[dir]) row_stat[dir] = (int *)malloc(nrows*sizeof(int));
	for (int l=0;l<nrows;l++)
		row_stat[dir][l] = glp_get_row_stat(lp,l+1);

	if (!col_stat[dir]) col_stat[dir] = (int *)malloc(nmax*sizeof(int));
	for (int j=1;j<nr;j++)
		col_stat[dir][j-1] = glp_get_col_stat(lp,j);

	nr_save[dir] = nr;
}

static void load_lp_state(int dir,int nr) {
	if (nr != nr_save[dir] || !row_stat[dir] || !col_stat[dir]) return;
	for (int l=0;l<nrows;l++)
		glp_set_row_stat(lp,l+1,row_stat[dir][l]);
	for (int j=1;j<nr;j++)
		glp_set_col_stat(lp,j,col_stat[dir][j-1]);
	glp_warm_up(lp);
}

/*
INPUT: prefix a_1,...a_{q-1}, constraints (linear inequalities) involving variables a_r with q <= r <= nmax not already determined.
OUTPUT: interval (possibly empty) that contains all possible values of a_q

In principle we could run a straight-forward simplex algorithm, but we instead use the dual method because:
1) it permits early abort
2) better control of floating-point precision that we can then make rigorous using interval arithmetic
*/
static int simplex(intpair *aq,int nr) {
	int j,l,r;
	REAL eps = simplex_tolerance;
	static mpfi_t t1;
	static mpfr_t y;
	static int init;

	if (!init) {
		mpfi_init(t1);
		mpfr_init(y);
		init = 1;
	}

	glp_erase_prob(lp);
	glp_add_rows(lp,nrows);
	glp_add_cols(lp,nr);
	for (j=1;j<nr;j++) {
		r = rlist[j];
		// libqd can't coerce an int64_t, so cast to double first
		glp_set_col_bnds(lp,j,A[r].l==A[r].r ? GLP_FX : GLP_DB,(double)A[r].l,(double)A[r].r);
		glp_set_obj_coef(lp,j,(double)(j == 1));
	}

	set_matrix(nr,eps);
	int refine = refine_mode && jobqueue->nq == 1;
	for (int i=0;i<2;i++) {
		glp_set_obj_dir(lp,i ? GLP_MAX : GLP_MIN);
		if (warm_start) load_lp_state(i,nr);
		for (int b=0;b<simplex_blocks;b++) {
			smcp.obj_ll = aq->l + refine, smcp.obj_ul = aq->r - refine;
			if (glp_simplex(lp,&smcp) == GLP_EFAIL) {
				eps *= 10;
				set_matrix(nr,eps);
				continue;
			}
			if (glp_get_dual_stat(lp) != GLP_FEAS) continue;
			if (warm_start) save_lp_state(i,nr);

			// take a combination of the rows weighted by the dual lp variables
			// we have to add up the coefficients separately before
			// multiplying by A[r], since interval arithmetic does not obey
			// the distributive law
			mpfi_set_ui(v[0],0);
			for (j=0;j<nr;j++) mpfi_set_ui(v[rlist[j]],0);
			for (l=0;l<nrows;l++) {
				mpfr_set_real(y,glp_get_row_dual(lp,l+1),GMP_RNDN);
				mpfi_mul_fr(t1,c[0][l],y);
				mpfi_add(v[0],v[0],t1);
				for (j=0;j<nr;j++) {
					mpfi_mul_fr(t1,c[rlist[j]][l],y);
					mpfi_add(v[rlist[j]],v[rlist[j]],t1);
				}
			}
			intpair last = *aq;
			if (solve_for_aq(aq,v,nr)) return 0;
			if (refine && aq->l == aq->r) return 1;
			if (aq->l == last.l && aq->r == last.r) break;
		}
	}
	return max(diam(*aq)+1,0);
}

static inline void new_column(int r) {
	c[r] = (mpfi_t *)malloc(nrows*sizeof(mpfi_t));
	for (int l=0;l<nrows;l++) mpfi_init(c[r][l]);
	mpfi_init(v[r]);
}

static void optimize(qentry *ptr) {
	int b,e,i,j,k,l,n,q,r,s,nr;
	intpair *a;
	static mpfi_t t;
	static int init;

	if (!init) {
		mpfi_init(t);
		new_column(0);
		init = 1;
	}

	nr = 0;
	for (n=1;n<=nmax;n++) {
		for (j=0,r=s=1;j<factor[n].omega;j++) {
			q = factor[n].q[j];
			a = &ptr->L[factor[n].i[j]]->a[factor[n].e[j]];
			if (a->l == a->r) s *= q; else r *= q;
		}
		if (n == 1)
			A[n].l = A[n].r = 1;
		else
			A[n] = intpair_mul(A[n/q],*a);
		if (s == 1) {
			rlist[nr++] = r;
			if (!c[r]) new_column(r);
			for (l=0;l<nrows;l++) mpfi_set(c[r][l],rowdata[l].f[r]);
		} else
			for (l=0;l<nrows;l++) {
				mpfi_mul_si(t,rowdata[l].f[n],A[s].l);
				mpfi_add(c[r][l],c[r][l],t);
			}
	}

	if (nr == 1 || (q=rlist[1]) > n0) {
		ptr->q_out = n0+1;
		return;
	}

	assert(q > ninitial);

	if (verbose > 1 && jobqueue->nq == 1)
		print_prefix("EXTENDING",q-1);

	int run_lll = (use_lll && jobqueue->nq <= nsolmax || !use_simplex);

	// multiply rhs by sup{|a_n|/n}
	for (l=0;l<nrows;l++) {
		intpair an_ratio = an_max_ratio(&rowdata[l]);
		mpfi_mul_si(c[0][l],rowdata[l].f[0],an_ratio.l);
		mpfi_div_si(c[0][l],c[0][l],an_ratio.r);
	}

	// renormalize the coefficients
	int bmin = INT_MAX;
	for (l=0;l<nrows;l++) {
		mpfi_set(t,c[q][l]);
		for (j=2;j<nr;j++) mpfi_union(t,t,c[rlist[j]][l]);
		mpfi_abs(t,t);
		mpfi_div_fr(c[0][l],c[0][l],&t->right);
		for (j=0;j<nr;j++) {
			mpfi_div_fr(c[rlist[j]][l],c[rlist[j]][l],&t->right);
			mpfi_diam_abs(&t->left,c[rlist[j]][l]);
			if (mpfr_sgn(&t->left) > 0) {
				int b = -mpfr_get_exp(&t->left);
				if (b < bmin) bmin = b;
			}
		}
	}
	if (use_simplex && bmin < BITS || run_lll && bmin < lll_scale_bits) {
		printf("Warning: precision loss (accuracy %d bits)\n",bmin);
		fflush(stdout);
	}

	for (k=1;run_lll&&k<num_obj_vars&&k+1<nr&&rlist[k+1]<=n0;k++) {
		for (j=1;j<=k;j++)
			if (gcd(rlist[j],rlist[k+1]) != 1) break;
		if (j <= k) break;
	}

	ptr->k = 0;
	intpair aq0=A[q],aq=aq0;

	int64_t count = diam(aq)+2;
	if (!use_simplex || k > 1) {
		double t0 = get_time();
		k = lll(ptr->Uinv,ptr->rhs,&count,use_simplex ? 2 : 1,k,nr);
		if (verbose > 1) { printf("LLL took %.3f s\n",get_time()-t0); fflush(stdout); }
		if (k && (count <= 1 || !use_simplex)) {
			ptr->k = k;
			ptr->empty_interval = !count;
			for (j=1;j<=k;j++) ptr->vars[j-1] = rlist[j];
			ptr->q_out = rlist[k];
			if (verbose > 1) {
				printf("[%lu] a(%d..%d): %ld pts, k=%d\n",
					jobqueue->nq,q,rlist[ptr->k],count,ptr->k);
				fflush(stdout);
			}
		}
	}
	if (use_simplex && count > 1) count = simplex(&aq,nr);

	if (!ptr->k) {
		ptr->k = 1;
		ptr->empty_interval = (aq.l > aq.r);
		ptr->Uinv[0] = 1;
		ptr->rhs[0].l = m61mod_si(aq.l);
		ptr->rhs[0].r = m61mod_si(aq.r);
		ptr->vars[0] = ptr->q_out = q;
		if (verbose > 1) {
			printf("[%lu] a(%d): [%ld,%ld] -> [%ld,%ld]\n",
				jobqueue->nq,q,aq0.l,aq0.r,aq.l,aq.r);
			fflush(stdout);
		}
	}
}

static void factor_table(void) {
	int j,n,p,t;
	factor = (fstruct *)realloc(factor,(nmax+1)*sizeof(factor[0]));
	memset(factor+1,0,nmax*sizeof(factor[0]));
	for (np=0,p=2;p<=nmax;p++) {
		if (factor[p].omega) continue;
		for (t=1,n=p;n<=nmax;t++,n+=p) {
			j = factor[n].omega;
			factor[n].i[j] = np;
			factor[n].e[j] = 1, factor[n].q[j] = p;
			while (!(t % factor[n].q[j]))
				factor[n].e[j]++, factor[n].q[j] *= p;
			factor[n].omega++;
		}
		np++;
	}
}

static int isprime(int n) {
	if (n <= nmax)
		return factor[n].omega == 1 && factor[n].e[0] == 1;
	for (int p=2;p*p<=n;p=(p+1)|1)
		if (!(n % p)) return 0;
	return 1;
}

static void enum_points_recurse(qentry *ptr,lfactor **L,int64_t *a,int d) {
	int j,l;
	if (d < ptr->k) {
		int64_t b=ptr->rhs[d].l;
		for (l=0;l<ptr->k;l++)
			a[l] = m61add(a[l],m61mul(ptr->Uinv[l*ptr->k+d],b));
		for (;;) {
			// we know the interval is nonempty
			// so there is always at least one iteration
			enum_points_recurse(ptr,L,a,d+1);
			if (b == ptr->rhs[d].r) break;
			b = m61add(b,1);
			for (l=0;l<ptr->k;l++)
				a[l] = m61add(a[l],ptr->Uinv[l*ptr->k+d]);
		}
		for (l=0;l<ptr->k;l++)
			a[l] = m61sub(a[l],m61mul(ptr->Uinv[l*ptr->k+d],b));
	} else {
		for (l=0;l<ptr->k;l++) {
			int i=factor[ptr->vars[l]].i[0],e=factor[ptr->vars[l]].e[0];
			lfactor *Lp = ptr->L[i];
			for (j=0;j<Lp->nnext;j++) {
				assert(!diam(Lp->next[j]->a[e]));
				if (m61mod_si(Lp->next[j]->a[e].l) == a[l]) {
					L[i] = Lp->next[j];
					break;
				}
			}
			if (j >= Lp->nnext) return;
		}
		enqueue(L,ptr->q_out);
	}
}

static void enum_points(qentry *ptr) {
	static lfactor **L;
	static int init;
	int64_t a[num_obj_vars];
	if (!init) {
		L = (lfactor **)malloc(np*sizeof(L[0]));
		init = 1;
	}

	assert(ptr->q_out > 0);
	if (ptr->q_out > n0) {
		addmatch(ptr->L);
		return;
	}

	if (ptr->empty_interval) return;

	memcpy(L,ptr->L,np*sizeof(L[0]));
	memset(a,0,num_obj_vars*sizeof(int64_t));
	enum_points_recurse(ptr,L,a,0);
}

static void server(void) {
	for (;;) {
		sem_wait(&jobqueue->activity_sem);
		int i = heap_remove();
		if (i < 0) _exit(0);
		optimize(qbase+i);
		enum_points(qbase+i);

		pthread_mutex_lock(&jobqueue->mu_index);
		if (verbose == 1 && qbase[i].q_in <= n0
		&& --jobqueue->npending[qbase[i].q_in] == 0
		&& qbase[i].q_in == jobqueue->min_pending) {
			do
				jobqueue->min_pending++;
			while (jobqueue->min_pending <= n0 && !jobqueue->npending[jobqueue->min_pending]);
			printf("[%.3f] %lu nodes, nq=%lu, a(%lu)\n",
				get_time()-start_time,jobqueue->nodes,jobqueue->nq-1,jobqueue->min_pending);
			fflush(stdout);
		}
		assert(jobqueue->nq > 0);
		jobqueue->index_list[--jobqueue->nq] = i;
		if (!jobqueue->nq) sem_post(&jobqueue->finished_sem);
		pthread_mutex_unlock(&jobqueue->mu_index);
	}
}

static void lfn(void) {
	int j,l,n,rootnumber;
	lfactor **L;
	static int init;

	if (!init) {
		lp = glp_create_prob();
		glp_init_smcp(&smcp);
		smcp.meth = GLP_DUAL;
		smcp.msg_lev = simplex_debug_output ? GLP_MSG_ALL : GLP_MSG_OFF;
		smcp.it_lim = simplex_iter_per_block;
		smcp.tol_piv = simplex_tolerance;
		smcp.tol_bnd = smcp.tol_dj = simplex_tolerance * 100;
		smcp.r_test = GLP_RT_FLIP;
		mpfr_set_default_prec(mpfiprec);
		init = 1;
	}

	// compute prime factors of N and L-factor tree for all primes up to nmax
	L = (lfactor **)malloc(np*sizeof(lfactor *));
	if (ninitial < 1) ninitial = 1;
	for (n=1,omegaN=l=0;n<=nmax||n<=N;n++)
		if (isprime(n)) {
			rootnumber = 0;
			if (!(N % n)) {
				if (!((rootnumber_mask>>omegaN) & 1))
					rootnumber = ((rootnumbers>>omegaN) & 1) ? -1 : 1;
				pN[omegaN++] = n;
			}
			if (n <= nmax) {
				if (!(L[l]=lfactor_tree(n,g,ordp(N,n),rootnumber,qts,nqts,logp(nmax,n)+1))) {
					printf("lfactor_tree failed at prime %d\n",n);
					exit(0);
				}
				// Descend the L-factor tree along the initial prefix. The children
				// of a node first differ at index nexact, which can exceed the
				// depth of the node when intermediate coefficients are forced,
				// so we must match them there (and stop if the prefix doesn't
				// reach that far). We also check every coefficient that the
				// node determines against the prefix.
				for (;;) {
					lfactor *Lp = L[l];
					int k, b = Lp->nexact;
					int64_t ne;
					for (k=1,ne=n;k<b&&ne<=ninitial;k++,ne*=n)
						if (Lp->a[k].l != initial[ne-1]) break;
					if (k < b && ne <= ninitial) {
						printf("invalid prefix at prime %d\n",n);
						exit(0);
					}
					if (!Lp->nnext) break;
					for (k=1,ne=n;k<b;k++) ne *= n; // ne = n^b
					if (ne > ninitial) break;
					for (j=0;j<Lp->nnext;j++)
						if (Lp->next[j]->a[b].l == initial[ne-1]) break;
					if (j >= Lp->nnext) {
						printf("invalid prefix at prime %d\n",n);
						exit(0);
					}
					L[l] = Lp->next[j];
				}
				l++;
			}
		}

	nrows = ftable(&rowdata);
	print_config();
	putchar('\n');
	fflush(stdout);

	A = (intpair *)malloc((nmax+1)*sizeof(A[0]));
	rlist = (int *)malloc(nmax*sizeof(rlist[0]));
	c = (mpfi_t **)calloc(nmax+1,sizeof(c[0]));
	v = (mpfi_t *)malloc((nmax+1)*sizeof(v[0]));
	// allocate enough space for L and T matrices
	size_t Bsize = (num_obj_vars+nrows)*(num_obj_vars+nmax-1+2*nrows);
	B = (mpz_t *)malloc(Bsize*sizeof(mpz_t));
	for (int64_t i=0;i<Bsize;i++) mpz_init(B[i]);

	shared_memory_init();
	enqueue(L,ninitial);

	// ftable used OpenMP; release its thread pool before fork(), since libgomp's
	// pool does not survive fork().
	omp_pause_resource_all(omp_pause_hard);

	// Block SIGTERM and SIGINT while forking, so that die_gracefully sees
	// the pid of every worker. Workers revert to the default handlers, and
	// are killed if the main process dies.
	sigset_t sigs,oldsigs;
	sigemptyset(&sigs);
	sigaddset(&sigs,SIGTERM);
	sigaddset(&sigs,SIGINT);
	sigprocmask(SIG_BLOCK,&sigs,&oldsigs);
	signal(SIGTERM,die_gracefully);
	signal(SIGINT,die_gracefully);
	child_pids = (pid_t *)malloc(nprocs*sizeof(child_pids[0]));
	for (j=0;j<nprocs;j++) {
		pid_t pid = fork();
		if (pid < 0) {
			perror("fork");
			die_gracefully(SIGTERM);
		}
		if (!pid) {
			signal(SIGTERM,SIG_DFL);
			signal(SIGINT,SIG_DFL);
			prctl(PR_SET_PDEATHSIG,SIGTERM);
			if (getppid() != main_pid) _exit(1);
			sigprocmask(SIG_SETMASK,&oldsigs,NULL);
			server();
		}
		child_pids[nchildren++] = pid;
	}
	sigprocmask(SIG_SETMASK,&oldsigs,NULL);
	sem_wait(&jobqueue->finished_sem);
	pthread_mutex_lock(&jobqueue->mu_a);
	for (j=0;j<nprocs;j++) {
		jobqueue->a[j] = -1;
		sem_post(&jobqueue->activity_sem);
	}
	jobqueue->heap_length = nprocs;
	pthread_mutex_unlock(&jobqueue->mu_a);
	while (wait(&j) > 0)
		if (WIFSIGNALED(j) || WIFEXITED(j) && WEXITSTATUS(j))
			early_abort("CHILD_KILLED");

#if 0
	for (j=0;j<np;j++) lfactor_clear(L[j]);
	free(L);
	for (l=0;l<nrows;l++) {
		for (n=0;n<=nmax;n++) mpfi_clear(rowdata[l].f[n]);
		free(rowdata[l].f);
	}
	free(rowdata);
	rowdata = NULL;

	free(A); free(rlist);
	for (n=0;n<=nmax;n++)
		if (c[n]) {
			for (l=0;l<nrows;l++) mpfi_clear(c[n][l]);
			mpfi_clear(v[n]);
			free(c[n]);
		}
	free(c); free(v);
	for (int64_t i=0;i<Bsize;i++) mpz_clear(B[i]);
	free(B);
#endif
}

static void print_poly(intpair *a,int prec) {
	int i;
	for (i=0;i<prec;i++)
		printf("[%ld,%ld]%c",a[i].l,a[i].r,(i<prec-1)?' ':'\n');
}

static void display_tree(lfactor *L,int depth,int prec) {
	int i;
	printf("%d: ",depth);
	print_poly(L->a,prec);
	for (i=0;i<L->nnext;i++)
		display_tree(L->next[i],depth+1,prec);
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

static int qtwist_init(void) {
	for (int j=0;j<nqts;j++) {
		if (qtwist_init_str(j) < 0)
			return -1;
		for (int k=0;k<j;k++)
			if (qts[j].disc == qts[k].disc) return -1;
	}
	return 0;
}

int main(int argc,char *argv[]) {
	argv_in = argv;
	argc_in = argc;
	main_pid = getpid();

	while (argc > 1 && argv[1][0] == '-')
		if (!strcmp(argv[1],"-v")) {
			verbose = 1;
			argv++, argc--;
		} else if (!strcmp(argv[1],"-vv")) {
			verbose = 2;
			argv++, argc--;
		} else if (!strcmp(argv[1],"-mq") && argc > 2) {
			if (sscanf(argv[2],"%lu",&mq)!=1) { printf("invalid mq value -mq %s\n",argv[2]); return 0; }
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-r")) {
			refine_mode = 1;
			argv++, argc--;
		} else if (!strcmp(argv[1],"-f") && argc > 2) {
			if (sscanf(argv[2],"%u",&fprocs)!=1) { printf("invalid fprocs value -f %s\n",argv[2]); return 0; }
			assert(fprocs > 0 && fprocs <= 4096);
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-p") && argc > 2) {
			if (sscanf(argv[2],"%u",&nprocs)!=1) { printf("invalid nprocs value -p %s\n",argv[2]); return 0; }
			assert(nprocs > 0 && nprocs <= 4096);
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-m") && argc > 2) {
			if (sscanf(argv[2],"%u",&rootnumber_mask)!=1) { printf("invalid rootnumber_mask value -m %s\n",argv[2]); return 0; }
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-l")) {
			use_lll = 0;
			argv++, argc--;
		} else if (!strcmp(argv[1],"-s")) {
			use_simplex = 0;
			argv++, argc--;
		} else if (!strcmp(argv[1],"-t")) {
			use_twists = 0;
			argv++, argc--;
		} else if (!strcmp(argv[1],"-k") && argc > 2) {
			if (sscanf(argv[2],"%u",&num_obj_vars)!=1) { printf("invalid num_obj_vars -k %s\n",argv[2]); return 0; }
			assert(num_obj_vars > 0);
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-b") && argc > 2) {
			if (sscanf(argv[2],"%lu",&mpfiprec)!=1) { printf("invalid mpfiprec value -b %s\n",argv[2]); return 0; }
			assert(mpfiprec > 0);
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-q") && argc > 2) {
			qtwist_record_string(argv[2]);
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-c") && argc > 2) {
			if (sscanf(argv[2],"%u",&comparison_length)!=1) { printf("invalid comparison length -c %s\n",argv[2]); return 0; }
			argv += 2, argc -= 2;
		} else if (!strcmp(argv[1],"-w")) {
			warm_start = 1;
			argv++, argc--;
		} else {
			printf("unknown option %s\n",argv[1]);
			return 0;
		}

	if (argc < 7 || sscanf(argv[1],"%d",&g) != 1 || sscanf(argv[2],"%d",&N) != 1
	|| sscanf(argv[3],"%d",&rootnumbers) != 1
	|| sscanf(argv[4],"%lu",&nsolmax) != 1 || sscanf(argv[5],"%d",&n0) != 1
	|| sscanf(argv[6],"%d",&nmax) != 1) {
		printf("usage: %s [options] g N rootnumbers max_solutions n0 nmax [initial_coeffs]\n",argv_in[0]);
		printf("options are:\n");
		printf("[-v]        verbose output\n");
		printf("[-vv]       extra verbose output\n");
		printf("[-mq n]     limit queue size to n\n");
		printf("[-r]        refinement mode; use when a solution is known to exist\n");
		printf("[-w]        warm start the LP solver\n");
		printf("[-m mask]   root number mask; if bit i is set then root number i is ignored\n");
		printf("[-p nprocs] number of processes\n");
		printf("[-c n]      collate solutions that match up to n (default n0/2)\n");
		printf("[-l]        disable LLL\n");
		printf("[-s]        disable simplex method\n");
		printf("[-t]        disable character twists\n");
		printf("[-k x]      max objective variable step size\n");
		printf("[-b bits]   mpfi precision in bits\n");
		printf("[-q disc,f,eps,[1,...]]   quadratic twist\n");
		return 0;
	}

	if (!nprocs) nprocs = get_nprocs();
	if (!fprocs) fprocs = nprocs;
	if (!mq) mq = (size_t)nprocs<<18;
	if (!comparison_length) comparison_length = n0/2;
	if (!(use_lll|use_simplex)) {
		printf("LLL and simplex cannot both be disabled\n");
		return 0;
	}
	if (mpfiprec < BITS*2) {
		printf("mpfiprec is too small (min %d)\n",BITS*2);
		return 0;
	}
	if (argc > 7) {
		initial = (int64_t *)malloc(n0*sizeof(initial[0]));
		for (char *s=strtok(strdupa(argv[7]),"[,]");s;s=strtok(NULL,",]")) {
			ninitial += sscanf(s,"%ld",&initial[ninitial]);
			if (ninitial == n0) break;
		}
	}

	factor_table();
	if (qtwist_init() < 0) {
		printf("invalid quadratic twist\n");
		return 0;
	}

	start_time = get_time();
	lfn();
	printf("%lu solutions / %lu nodes\n",*nsol,jobqueue->nodes);
	for (int i=0;i<*nsol;i++) {
		printf("SOLUTION [%ld",sol[i].A[0]);
		for (int l=1;l<sol[i].length;l++)
			printf(",%ld",sol[i].A[l]);
		printf("], mult=%u, N=%d, rootnums=%d, mask=%d",sol[i].mult,N,rootnumbers,rootnumber_mask);
		print_qts();
		printf("\n");
	}
	print_exit_message("\nNORMAL_EXIT");
	return 0;
}
