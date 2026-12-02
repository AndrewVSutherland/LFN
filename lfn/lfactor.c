#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include "lfn.h"

static void poly_mul(int64_t *res,int64_t *f,int64_t *g,int prec) {
	int i,k;
	for (k=0;k<prec;k++)
		for (i=0,res[k]=0;i<=k;i++)
			res[k] += f[i]*g[k-i];
}

void poly_inv(int64_t *res,const int64_t *p,int d,int prec) {
	int i,j;
	int64_t c[64];

	c[0] = 1;
	for (j=1;j<prec;j++) c[j] = 0;
	for (i=0;i<prec;i++) {
		res[i] = c[0];
		for (j=1;j<prec-i;j++)
			c[j-1] = c[j]-((j <= d) ? p[j]*res[i] : 0);
	}
}

typedef struct {
	int64_t *base,length;
} polylist;

static inline void polylist_init(polylist *res) {
	res->base = (int64_t *)0, res->length = 0;
}

static inline void polylist_clear(polylist *res) {
	if (res->base) free(res->base);
}

static inline void polylist_newlength(polylist *res,int64_t length,int prec) {
	res->length = length;
	res->base = (int64_t *)realloc(res->base,length*prec*sizeof(int64_t));
}

static void g0lfactors(polylist *L,int64_t p,int prec) {
	polylist_init(L);
	polylist_newlength(L,1,prec);
	int64_t f[1]={1};
	poly_inv(L->base,f,0,prec);
}

static void g1lfactors(polylist *L,int64_t p,int prec) {
	int32_t a,amax;
	int64_t i,f[3];

	polylist_init(L);
	amax = (int32_t)sqrt((double)(4*p));
	polylist_newlength(L,2*amax+1,prec);
	for (i=0,a=-amax;a<=amax;a++,i++) {
		f[0] = 1, f[1] = -a, f[2] = p;
		poly_inv(L->base+i*prec,f,2,prec);
	}
}

static void g2lfactors(polylist *L,int64_t p,int prec) {
	int32_t a,amax;
	int64_t b,bmin,bmax,i,f[5];
	double sqrtp;

	polylist_init(L);
	sqrtp = sqrt((double)p);
	amax = (int32_t)(4*sqrtp);
	if (prec == 2) {
		polylist_newlength(L,2*amax+1,prec);
		for (i=0,a=-amax;a<=amax;a++) {
			// skip a unless some b gives a Weil polynomial (same test as below)
			bmin = (int64_t)ceil(2*(sqrtp*abs(a)-p));
			bmax = 2*p+(int64_t)a*a/4;
			if (bmin > bmax) continue;
			f[0] = 1, f[1] = -a;
			poly_inv(L->base+i*prec,f,1,prec);
			i++;
		}
		L->length = i;
		return;
	}

	for (i=0,a=-amax;a<=amax;a++) {
		bmin = (int64_t)ceil(2*(sqrtp*abs(a)-p));
		bmax = 2*p+(int64_t)a*a/4;
		if (bmin <= bmax) i += bmax-bmin+1;
	}
	polylist_newlength(L,i,prec);
	for (i=0,a=-amax;a<=amax;a++) {
		bmin = (int64_t)ceil(2*(sqrtp*abs(a)-p));
		bmax = 2*p+(int64_t)a*a/4;
		for (b=bmin;b<=bmax;b++,i++) {
			f[0] = 1, f[1] = -a, f[2] = b, f[3] = p*f[1], f[4] = p*p;
			poly_inv(L->base+i*prec,f,4,prec);
		}
	}
}

static void g3lfactors(polylist *L,int64_t p,int prec) {
	int32_t a,amax;
	int64_t a2,b,bmin,bmax,u,v,c,cmin,cmax,i,f[7];
	double sqrtp;

	polylist_init(L);
	sqrtp = sqrt((double)p);
	amax = (int32_t)(6*sqrtp);
	if (prec == 2) {
		polylist_newlength(L,2*amax+1,prec);
		for (i=0,a=-amax;a<=amax;a++,i++) {
			f[0] = 1, f[1] = -a;
			poly_inv(L->base+i*prec,f,1,prec);
		}
		return;
	}

	if (prec == 3) {
		for (i=0,a=-amax;a<=amax;a++) {
			a2 = (int64_t)a*a; bmax = a2/3;
			bmin = (int64_t)ceil(fabs(a*sqrtp*4))-12*p;
			if (bmin < -4*p) bmin = -4*p;
			if (bmin <= bmax) i += bmax-bmin+1;
		}
		polylist_newlength(L,i,prec);

		for (i=0,a=-amax;a<=amax;a++) {
			a2 = (int64_t)a*a; bmax = a2/3;
			bmin = (int64_t)ceil(fabs(a*sqrtp*4))-12*p;
			if (bmin < -4*p) bmin = -4*p;
			for (b=bmin;b<=bmax;b++,i++) {
				f[0] = 1, f[1] = -a, f[2] = b+3*p;
				poly_inv(L->base+i*prec,f,2,prec);
			}
		}
		return;
	}

	for (i=0,a=-amax;a<=amax;a++) {
		a2 = (int64_t)a*a; bmax = a2/3;
		bmin = (int64_t)ceil(fabs(a*sqrtp*4))-12*p;
		if (bmin < -4*p) bmin = -4*p;
		for (b=bmin;b<=bmax;b++) {
			u = a*(9*b-2*a2);
			v = a2-3*b; v = (int64_t)(2*v*sqrt((double)v));
			c = u-v; cmin = (c+((c<0)?0:26))/27;
			c = u+v; cmax = (c-((c<0)?26:0))/27;
			u = -4*a*p;
			v = (int64_t)(2*(b+4*p)*sqrtp);
			if ((c=u-v) > cmin) cmin = c;
			if ((c=u+v) < cmax) cmax = c;
			if (cmin <= cmax) i += cmax-cmin+1;
		}
	}

	polylist_newlength(L,i,prec);
	for (i=0,a=-amax;a<=amax;a++) {
		a2 = (int64_t)a*a; bmax = a2/3;
		bmin = (int64_t)ceil(fabs(a*sqrtp*4))-12*p;
		if (bmin < -4*p) bmin = -4*p;
		for (b=bmin;b<=bmax;b++) {
			u = a*(9*b-2*a2);
			v = a2-3*b; v = (int64_t)(2*v*sqrt((double)v));
			c = u-v; cmin = (c+((c<0)?0:26))/27;
			c = u+v; cmax = (c-((c<0)?26:0))/27;
			u = -4*a*p;
			v = (int64_t)(2*(b+4*p)*sqrtp);
			if ((c=u-v) > cmin) cmin = c;
			if ((c=u+v) < cmax) cmax = c;

			for (c=cmin;c<=cmax;c++,i++) {
				f[0] = 1, f[1] = -a, f[2] = b+3*p, f[3] = -(c+2*a*p);
				f[4] = p*f[2], f[5] = p*p*f[1], f[6] = p*p*p;
				poly_inv(L->base+i*prec,f,6,prec);
			}
		}
	}
}

static void wt1_lfactors(polylist *L,int64_t p,int g,int prec) {
	if (prec == 1) {
		g0lfactors(L,p,prec);
		return;
	}
	switch (g) {
	case 0: g0lfactors(L,p,prec); break;
	case 1: g1lfactors(L,p,prec); break;
	case 2: g2lfactors(L,p,prec); break;
	case 3: g3lfactors(L,p,prec);
	}
}

static void wt0_lfactors(polylist *L,int64_t p,int d,int rootnumber,int prec) {
	assert(d >= 0 && d < 4);
	static int64_t f[4][10][4]={
		{{1}}, // degree 0
		{{1,-1}, // degree 1, root number -1
		 {1,1}}, // degree 1, root number 1
		{{1,0,-1},                 // degree 2, root number -1
		 {1,0,1},{1,-1,1},{1,1,1}, // degree 2, root number 1
		 {1,-2,1},{1,2,1}},
		{{1,-1,-1,1},{1,1,-1,-1},{1,-3,3,-1},{1,3,3,1}, // degree 3
		 {1,-1,1,-1},{1,1,1,1},{1,-2,2,-1},{1,0,0,1},{1,0,0,-1},{1,2,2,1}}
	};
	static int length[4]={1,2,6,10};

	int i,j=length[d];
	if (rootnumber)
		for (i=0,j=0;i<length[d];i++)
			j += (f[d][i][d] == rootnumber);

	polylist_init(L);
	polylist_newlength(L,j,prec);
	for (i=j=0;i<length[d];i++)
		if (!rootnumber || f[d][i][d] == rootnumber) {
			poly_inv(L->base+j*prec,f[d][i],d,prec);
			j++;
		}
}

static void append_products(polylist *res,polylist *f,polylist *g,int prec) {
	int64_t i,j,k=res->length;

	polylist_newlength(res,res->length+f->length*g->length,prec);
	for (i=0;i<f->length;i++)
	for (j=0;j<g->length;j++) {
		poly_mul(res->base+k*prec,f->base+i*prec,g->base+j*prec,prec);
		k++;
	}
}

static int poly_cmp_prec;
static int poly_cmp(const void *P,const void *Q) {
	int i;
	const int64_t *p=(const int64_t *)P,*q=(const int64_t *)Q;

	for (i=0;i<poly_cmp_prec;i++) {
		if (p[i] < q[i]) return -1;
		if (p[i] > q[i]) return 1;
	}
	return 0;
}

static void polylist_sort(polylist *res,int prec) {
	int64_t i,j;
	if (!res->length) return;
	poly_cmp_prec = prec;
	qsort(res->base,res->length,prec*sizeof(int64_t),poly_cmp);
	for (i=0,j=1;j<res->length;j++)
		if (poly_cmp(res->base+i*prec,res->base+j*prec))
			memmove(res->base+(++i)*prec,res->base+j*prec,prec*sizeof(int64_t));
	polylist_newlength(res,i+1,prec);
}

static int64_t **polylist_get_array(polylist *list,int prec) {
	int64_t i,**res;
	if (!list->length) return (int64_t **)0;
	res = (int64_t **)malloc(list->length*sizeof(res[0]));
	for (i=0;i<list->length;i++)
		res[i] = list->base+i*prec;
	return res;
}

int64_t rawlfactors(int64_t ***res,int64_t p,int g,int f,int rootnumber,const qtwist_t *qts,int nqts,int prec) {
	polylist L0[maxgenus+1],L1[maxgenus+1],list;
	int dmin,dmax,d,d0,h;

	// f+d >= 2g, with equality if p > 2g-(d+d0)+1 or f <= d0+2
	// d+d0 <= 2g
	dmin = 2*g-f;
	if (f <= 2 || p > 2*g+1)
		dmax = dmin;
	else
		dmax = 2*g-2;
	if (dmin < 0) {
		dmin = 0;
		if (dmax < 0) {
			*res = (int64_t **)0;
			return 0;
		}
	}

	// if h = (d-d0)/2 then h + d0 <= g,
	// so h = d - (h+d0) >= d - g >= dmin - g
	if ((h=dmin-g) < 0) h = 0;
	for (;2*h<=dmax;h++)
		wt1_lfactors(&L1[h],p,h,prec);
	for (d0=0;d0<=g&&d0<=f;d0++)
		wt0_lfactors(&L0[d0],p,d0,d0 == f ? rootnumber : 0,prec);
	polylist_init(&list);
	for (d=dmin;d<=dmax;d++) {
		int s=f+d-2*g,t[nqts],j;
		for (j=0;j<nqts;j++) {
			if (qts[j].p != p) continue;
			t[j] = s-(qts[j].e-1)*(qts[j].d+qts[j].d0);
			if (qts[j].e == 1 && s != qts[j].s || t[j] < 0) break;
		}
		if (j < nqts) continue;
		if ((h=d-g) < 0) h = 0;
		for (;2*h<=d;h++) {
			d0 = d-2*h;
			for (j=0;j<nqts;j++) {
				if (qts[j].p != p) continue;
				int tp = qts[j].s - (qts[j].e-1)*(d+d0);
				int diff = 2*g-d-d0-qts[j].d-qts[j].d0;
				if (p > diff+1 && (t[j] | tp) || tp < 0) break;
				if (t[j] > (qts[j].e-1)*diff + max(0,tp-2*(qts[j].e-1))) break;
				if (tp > (qts[j].e-1)*diff + max(0,t[j]-2*(qts[j].e-1))) break;
			}
			if (j < nqts) continue;
			if (p > 2*g-(d+d0)+1 && s) continue;
			append_products(&list,&L1[h],&L0[d0],prec);
		}
	}
	polylist_sort(&list,prec);

	if ((h=dmin-g) < 0) h = 0;
	for (;2*h<=dmax;h++)
		polylist_clear(&L1[h]);
	for (d0=0;d0<=g&&d0<=f;d0++)
		polylist_clear(&L0[d0]);
	
	*res = polylist_get_array(&list,prec);
	return list.length;
}

void rawlfactor_clear(int64_t **raw) {
	if (raw) {
		if (raw[0]) free(raw[0]);
		free(raw);
	}
}

static lfactor *lfactor_tree_recurse(int level,
int64_t **raw,int64_t length,int prec) {
	intpair res[64];
	int nnext;
	lfactor *L,**next;
	int64_t i,j,a;

	// record one entry for all L-factors whose first level
	// coeffs agree with those of the first L-factor
	for (j=0;j<level;j++)
		res[j].l = res[j].r = raw[0][j];
	for (;j<prec;j++)
		res[j].r = (int64_t)1<<63, res[j].l = ~res[j].r;
	for (i=0;i<length;i++) {
		for (j=0;j<level;j++)
			if (raw[i][j] != raw[0][j]) break;
		if (j < level) break;
		for (;j<prec;j++) {
			if (raw[i][j] < res[j].l) res[j].l = raw[i][j];
			if (raw[i][j] > res[j].r) res[j].r = raw[i][j];
		}
	}
	length = i;

	// recurse to higher level if more than one L-factor
	for (j=level;j<prec;j++)
		if (res[j].l != res[j].r) break;
	nnext = 0;
	if (j < prec) {
		next = (lfactor **)alloca(length*sizeof(next[0]));
		for (i=0;i<length;i++)
			if (!i || raw[i][j] != a) {
				a = raw[i][j];
				next[nnext++] = lfactor_tree_recurse(j+1,raw+i,length-i,prec);
			}
	}

	L = (lfactor *)malloc(sizeof(lfactor)+prec*sizeof(res[0])+nnext*sizeof(next[0]));
	L->nexact = j, L->nnext = nnext;
	L->a = (intpair *)(L+1);
	memcpy(L->a,res,prec*sizeof(res[0]));
	if (nnext) {
		L->next = (lfactor **)(L->a+prec);
		memcpy(L->next,next,nnext*sizeof(next[0]));
	} else
		L->next = (lfactor **)0;
	return L;
}

lfactor *lfactor_tree(int64_t p,int g,int cond,int rootnumber,const qtwist_t *qts,int nqts,int prec) {
	int64_t **raw,length;
	lfactor *L;

	length = rawlfactors(&raw,p,g,cond,rootnumber,qts,nqts,prec);
	if (!length) return (lfactor *)0;
	L = lfactor_tree_recurse(1,raw,length,prec);
	rawlfactor_clear(raw);
	return L;
}

lfactor *lfactor_from_poly(int64_t p,const int64_t *poly,int d,int prec) {
	int64_t f[64],*ptr=f;
	poly_inv(f,poly,d,prec);
	return lfactor_tree_recurse(1,&ptr,1,prec);
}

void lfactor_clear(lfactor *L) {
	if (L) {
		for (int i=0;i<L->nnext;i++)
			lfactor_clear(L->next[i]);
		free(L);
	}
}

// If den divides num, replace num by num/den and return the new degree.
// Otherwise leave num unchanged and return -1.
static int poly_remove(int64_t *num,int dn,const int64_t *den,int dd) {
	if (dn < dd) return -1;
	int dq = dn-dd;
	int64_t quo[dq+1],rem[dn+1];
	memset(quo,0,(dq+1)*sizeof(quo[0]));
	memcpy(rem,num,(dn+1)*sizeof(rem[0]));
	do {
		if (rem[dn] % den[dd]) return -1;
		quo[dn-dd] = rem[dn] / den[dd];
		// rem -= q * den * x^(dn-dd)
		for (int i=0;i<=dd;i++) rem[i+dn-dd] -= quo[dn-dd] * den[i];
		while (dn >= 0 && !rem[dn]) dn--;
	} while (dn >= dd);
	if (dn >= 0) return -1;
	memcpy(num,quo,(dq+1)*sizeof(num[0]));
	return dq;
}

int lfactor_get_d0(const int64_t *poly,int d) {
	// these are the possible weight 0 factors up to genus 3
	int64_t num[d+1],den[5][3]={{1,1},{1,-1},{1,1,1},{1,-1,1},{1,0,1}};
	memcpy(num,poly,(d+1)*sizeof(poly[0]));
	int dn = d;
	for (int i=0;i<5;i++) {
		int dd = den[i][2] ? 2 : 1;
		while (poly_remove(num,dn,den[i],dd) >= 0)
			dn -= dd;
	}
	return d - dn;
}

void qtwist_print_all(int g,int disc,int f,qtwist_t *qts,int nqts) {
	int p = (disc & 1) ? abs(disc) : 2, e = ordp(disc,p);

	// if f' <= e then f = 2*g*e
	// f' <= 2*g*e+max(0,f-2*e) in all cases
	for (int fp=(f==2*g*e?0:e+1);fp<=2*g*e+max(0,f-2*e);fp++)
	for (int eps=-1;eps<=1;eps+=2) {
		int64_t **r;
		int nr = rawlfactors(&r,p,g,fp,eps,NULL,0,2*g+1);
		for (int i=0;i<nr;i++) {
			int64_t poly[2*g+1];
			poly_inv(poly,r[i],2*g,2*g+1);
			int dp,d0p;
			for (dp=2*g;dp>=0&&!poly[dp];dp--);
			d0p = lfactor_get_d0(poly,dp);
			int sp = fp + dp - 2*g;
			for (int d=max(2*g-f,0);d<=2*g-2;d++) {
				int s = f+d-2*g, t = s-(e-1)*(dp+d0p);
				if (e == 1 && s != sp || t < 0) continue;
				int diff;
				for (int d0=d&1;(diff=2*g-d-d0-dp-d0p)>=0;d0+=2) {
					int tp = sp - (e-1)*(d+d0);
					if (p > diff+1 && (t | tp) || tp < 0) continue;
					if (t > (e-1)*diff + max(0,tp-2*(e-1))) continue;
					if (tp > (e-1)*diff + max(0,t-2*(e-1))) continue;

					int j,nr2=1;
					for (j=0;j<nqts&&qts[j].p!=p;j++);
					if (j < nqts) {
						int64_t **r2;
						qts[nqts].p = p;
						qts[nqts].e = e;
						qts[nqts].disc = disc;
						qts[nqts].f = fp;
						qts[nqts].s = sp;
						qts[nqts].eps = eps;
						qts[nqts].d = dp;
						qts[nqts].d0 = d0p;
						nr2 = rawlfactors(&r2,p,g,f,0,qts,nqts+1,2*g+1);
						rawlfactor_clear(r2);
					}
					if (nr2) {
						printf("%d,%d,%d,[1",disc,fp,eps);
						for (j=1;j<=dp;j++) printf(",%ld",poly[j]);
						printf("]\n");
						d = 2*g-2; break;
					}
				}
			}
		}
		rawlfactor_clear(r);
	}
}
