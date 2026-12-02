#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <arb_hypgeom.h>
#include "ef_common.c"

void pari_setup(void);
void pari_read_file(const char *);
void pari_read_string(const char *);
int pari_readvec(const char *,const char *);
char *pari(const char *);
void max_eigenvector(double *,double *,int);

static void init_trace(size_t ncoeffs) {
	static int init;
	if (!init) {
		arb_init(delta);
		arb_init(deltainv);
		traces = (arb_t *)malloc((2*K+1)*sizeof(arb_t));
		for (int i=0;i<=2*K;i++) arb_init(traces[i]);
		init = 1;
	}
	uint64_t M = ncoeffs;
	do M++; while (!is_prime_power(&Mprime,&Mval,M));
	arb_log_ui(delta,M,prec);
	arb_div_ui(delta,delta,2*K+1,prec);
	arb_inv(deltainv,delta,prec);
	for (int i=0;i<=2*K;i++) arb_zero(traces[i]);
}

static void lhs(const int64_t *rs,size_t ncoeffs,int grh) {
	uint32_t p;
	int k;
	for (uint64_t n=2;n<=ncoeffs;n++)
		if (rs[n-1] && is_prime_power(&p,&k,n))
			record(p,k,(double)rs[n-1],grh);
}

static int max_trace(arb_t s) {
	static double *A,*v;
	static arb_t *b,t;
	static int init;
	if (!init) {
		A = (double *)malloc((2*K+1)*(2*K+1)*sizeof(double));
		v = (double *)malloc((2*K+1)*sizeof(double));
		arb_init(t);
		b = (arb_t *)malloc((2*K+1)*sizeof(arb_t));
		for (int i=0;i<=2*K;i++) arb_init(b[i]);
		init = 1;
	}

	int k,n;
	double r = arb_get_d(traces[0]);
	for (n=0;n<=2*K;n++)
		A[n*(2*K+1)+n] = r;
	for (k=1;k<=2*K;k++) {
		r = arb_get_d(traces[k])/2;
		for (n=0;n<=2*K-k;n++)
			A[n*(2*K+1)+n+k] = A[(n+k)*(2*K+1)+n] = r;
	}

	max_eigenvector(v,A,2*K+1);
	for (n=0;n<=2*K;n++)
		arb_set_d(b[n],v[n]);
	arb_zero(s);
	for (k=0;k<=2*K;k++) {
		arb_zero(t);
		for (n=0;n<=2*K-k;n++)
			arb_addmul(t,b[n],b[n+k],prec);
		arb_addmul(s,t,traces[k],prec);
	}
	return arb_is_positive(s);
}

static void quit(int line) {
	printf("error while parsing line %d\n",line);
	exit(0);
}

size_t parse(uint32_t *gg,arb_t conductor,int64_t *rs,size_t nmax,
int line,uint32_t N,uint32_t r,const char *qtwist,const char *A) {
	static char *cmd;
	char *s,*c;
	size_t i,j;
	cmd = (char *)realloc(cmd,strlen(A)+strlen(qtwist)+32);
	sprintf(cmd,"go([%u,%u,\"%s\",%s])",N,r,qtwist,A);
	if (!(s=pari(cmd))) quit(line);
	for (i=j=0;s[i];i++)
		if (s[i] != ' ') s[j++] = s[i];
	s[j] = 0;
	if (*s != '[') quit(line);
	if (s[1] == ']') { free(s); return 0; }
	if (!(c=strtok(s+1,",")) || sscanf(c,"%u",gg) != 1)
		quit(line);
	if (!(c=strtok(NULL,",")) || arb_set_str(conductor,c,prec) != 0) quit(line);
	c += strlen(c)+1;
	if (*c != '[') quit(line);
	for (i=0,c=strtok(c+1,",]");i<nmax&&c;i++,c=strtok(NULL,",]"))
		if (sscanf(c,"%ld",&rs[i]) != 1) quit(line);
	free(s);
	return i;
}

static int inline issquare(uint32_t N) {
	uint32_t s = (uint32_t)sqrt((double)N);
	return N == s*s;
}

int main(int argc,char *argv[]) {
	FILE *fp;
	if (argc != 3 || !(fp=fopen(argv[1],"r"))) {
		printf("usage: %s allsols.txt surfaces.gp\n",argv[0]);
		return 0;
	}

	const size_t nmax = 100000;
	arb_t conductor,res;
	arb_init(conductor);
	arb_init(res);
	int64_t *rs = (int64_t *)malloc(nmax*sizeof(int64_t));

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

	char *buf;
	size_t n;
	int line = 0;
	while (getline(&buf,&n,fp) > 0) {
		line++;
		uint32_t N,r,gg;
		char *s=buf,*t,*qtwist;
		if (!(t=strsep(&s,":")) || sscanf(t,"%u",&N) != 1) quit(line);
		if (!(t=strsep(&s,":")) || sscanf(t,"%u",&r) != 1) quit(line);
		if (!strsep(&s,":")) quit(line); // ignore mask
		if (!(qtwist=strsep(&s,":"))) quit(line);
		if (!(t=strsep(&s,":\n")) || *t != '[') quit(line);
		size_t ncoeffs = parse(&gg,conductor,rs,nmax,line,N,r,qtwist,t);
		if (!ncoeffs) {
			printf("line %d, N=%u, r=%u: NO MATCH\n",line,N,r);
			continue;
		}
		int success = 0;
		for (int grh=0;!success&&grh<=1;grh++) {
			init_trace(ncoeffs);
			rhs(gg,conductor,grh);
			lhs(rs,ncoeffs,grh);
			success = max_trace(res);
			if (!success && !grh)
				printf("line %d, N=%u, r=%u: grh=%d, %.10f\n",line,N,r,grh,arb_get_d(res));
		}
		if (!success)
			printf("line %d, N=%u, r=%u: FAILED\n",line,N,r);
	}
	return 0;
}
