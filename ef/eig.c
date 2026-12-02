#include <math.h>
#include <stdlib.h>
#include <string.h>

// number of eigenvalues < x of the symmetric tridiagonal matrix with
// diagonal d[0..n-1] and off-diagonal e[0..n-2] (Sturm sequence count)
static int sturm_count(const double *d,const double *e,int n,double x) {
	int count = 0;
	double q = d[0]-x;
	for (int i=0;;) {
		if (q == 0.0) q = -1e-300;
		if (q < 0.0) count++;
		if (++i == n) break;
		q = d[i]-x-e[i-1]*e[i-1]/q;
	}
	return count;
}

// Compute an eigenvector v (of unit length) for the largest eigenvalue of
// the real symmetric n x n matrix A, stored by rows; A is overwritten. We
// reduce A to tridiagonal form by Householder reflections, find the largest
// eigenvalue of the tridiagonal matrix by bisection, find its eigenvector
// by inverse iteration, and transform back. The result is only used to
// choose a test function, so it need not be exact.
void max_eigenvector(double *v,double *A,int n) {
	double *U = (double *)calloc((size_t)n*n,sizeof(double)); // reflection vectors
	double *d = (double *)malloc(6*n*sizeof(double));
	double *e = d+n, *p = d+2*n, *dl = d+3*n, *du = d+4*n, *du2 = d+5*n;
	int *piv = (int *)malloc(n*sizeof(int));
	int i,j,k;

	// scale A so that its largest entry has absolute value 1
	double amax = 0.0;
	for (i=0;i<n*n;i++)
		if (fabs(A[i]) > amax) amax = fabs(A[i]);
	if (amax > 0.0)
		for (i=0;i<n*n;i++) A[i] /= amax;

	// Householder reduction: column k below the diagonal is mapped to alpha*e_{k+1}
	for (k=0;k<n-2;k++) {
		double *u = U+k*n, norm = 0.0;
		for (i=k+1;i<n;i++) norm += A[i*n+k]*A[i*n+k];
		norm = sqrt(norm);
		double alpha = A[(k+1)*n+k] > 0.0 ? -norm : norm;
		for (i=k+1;i<n;i++) u[i] = A[i*n+k];
		u[k+1] -= alpha;
		double unorm = 0.0;
		for (i=k+1;i<n;i++) unorm += u[i]*u[i];
		d[k] = A[k*n+k];
		if (unorm == 0.0) {
			e[k] = A[(k+1)*n+k];
			continue;
		}
		unorm = 1.0/sqrt(unorm);
		for (i=k+1;i<n;i++) u[i] *= unorm;
		e[k] = alpha;

		// A <- H A H with H = I-2uu^T on the trailing block: with p = A u and
		// w = 2p-2(u^T p)u, this is A <- A-uw^T-wu^T
		double K = 0.0;
		for (i=k+1;i<n;i++) {
			double s = 0.0;
			for (j=k+1;j<n;j++) s += A[i*n+j]*u[j];
			p[i] = s;
			K += u[i]*s;
		}
		for (i=k+1;i<n;i++) p[i] = 2.0*(p[i]-K*u[i]);
		for (i=k+1;i<n;i++)
			for (j=k+1;j<n;j++)
				A[i*n+j] -= u[i]*p[j]+p[i]*u[j];
	}
	if (n > 1) {
		d[n-2] = A[(n-2)*n+n-2];
		e[n-2] = A[(n-1)*n+n-2];
	}
	d[n-1] = A[(n-1)*n+n-1];

	// largest eigenvalue by bisection, starting from Gershgorin bounds
	double lo = d[0], hi = d[0];
	for (i=0;i<n;i++) {
		double r = (i ? fabs(e[i-1]) : 0.0)+(i < n-1 ? fabs(e[i]) : 0.0);
		if (d[i]-r < lo) lo = d[i]-r;
		if (d[i]+r > hi) hi = d[i]+r;
	}
	double scale = fmax(fabs(lo),fabs(hi));
	if (scale == 0.0) scale = 1.0;
	for (int iter=0;iter<200&&hi-lo>2e-16*scale;iter++) {
		double mid = 0.5*(lo+hi);
		if (sturm_count(d,e,n,mid) == n) hi = mid; else lo = mid;
	}
	double lambda = 0.5*(lo+hi);

	// LU factorization of T-lambda*I with partial pivoting (as in LAPACK's dgttrf)
	double *dd = p;
	for (i=0;i<n;i++) dd[i] = d[i]-lambda;
	for (i=0;i<n-1;i++) dl[i] = du[i] = e[i];
	for (i=0;i<n-1;i++) {
		du2[i] = 0.0;
		if (fabs(dd[i]) >= fabs(dl[i])) {
			piv[i] = 0;
			if (dd[i] == 0.0) dd[i] = 1e-300;
			double fact = dl[i]/dd[i];
			dl[i] = fact;
			dd[i+1] -= fact*du[i];
		} else {
			piv[i] = 1;
			double fact = dd[i]/dl[i];
			dd[i] = dl[i];
			dl[i] = fact;
			double temp = du[i];
			du[i] = dd[i+1];
			dd[i+1] = temp-fact*dd[i+1];
			if (i < n-2) {
				du2[i] = du[i+1];
				du[i+1] = -fact*du[i+1];
			}
		}
	}
	for (i=0;i<n;i++)
		if (fabs(dd[i]) < 1e-16*scale) dd[i] = dd[i] < 0.0 ? -1e-16*scale : 1e-16*scale;

	// inverse iteration, starting from a vector with all entries 1
	for (i=0;i<n;i++) v[i] = 1.0;
	for (int iter=0;iter<3;iter++) {
		for (i=0;i<n-1;i++)
			if (piv[i]) {
				double temp = v[i];
				v[i] = v[i+1];
				v[i+1] = temp-dl[i]*v[i];
			} else
				v[i+1] -= dl[i]*v[i];
		v[n-1] /= dd[n-1];
		if (n > 1) v[n-2] = (v[n-2]-du[n-2]*v[n-1])/dd[n-2];
		for (i=n-3;i>=0;i--)
			v[i] = (v[i]-du[i]*v[i+1]-du2[i]*v[i+2])/dd[i];
		double norm = 0.0;
		for (i=0;i<n;i++) norm += v[i]*v[i];
		norm = 1.0/sqrt(norm);
		for (i=0;i<n;i++) v[i] *= norm;
	}

	// transform back: v <- H_0 H_1 ... H_{n-3} v
	for (k=n-3;k>=0;k--) {
		double *u = U+k*n, s = 0.0;
		for (i=k+1;i<n;i++) s += u[i]*v[i];
		for (i=k+1;i<n;i++) v[i] -= 2.0*s*u[i];
	}

	free(piv);
	free(d);
	free(U);
}
