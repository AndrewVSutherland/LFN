#undef ulong
#include <pari/pari.h>
#include <setjmp.h>
#include <string.h>

static void sigint_handler(void) { exit(0); }
static jmp_buf env;
static const char *inputstring;
static void error_handler(long numerr) {
	long n = strlen(inputstring);
	if (n>>10) fprintf(stderr,"pari error while processing %ld byte input string\n",n);
	else fprintf(stderr,"pari error while processing %s\n",inputstring);
	longjmp(env,numerr);
}

void pari_setup(void) {
	// PARI 2.19 needs more than 2 MB of stack for pari_init_opts itself
	pari_init_opts(8000000,0,INIT_JMPm | INIT_DFTm);
	paristack_setsize(100000000UL, 1000000000UL);
	cb_pari_err_recover = error_handler;
	cb_pari_sigint = sigint_handler;
}

char *pari(const char *s) {
	char *res;
	pari_sp av = avma;
	inputstring = s;
	if (setjmp(env))
		res = (char *)0;
	else
		res = GENtostr(gp_read_str(s));
	avma = av;
	return res;
}

void pari_set_realprecision(long prec) {
	setrealprecision(prec,&prec);
}

void pari_read_file(const char *fname) {
	size_t n = strlen(fname)+1;
	char *s = (char *)alloca(n);
	strcpy(s,fname);
	gp_read_file(s);
}

void pari_read_string(const char *s) {
	gp_read_str_multiline(s,NULL);
}

// set the GP variable name to the vector of expressions in the file fname
// (as in readvec); returns 0 on failure
int pari_readvec(const char *name,const char *fname) {
	if (strchr(fname,'"') || strchr(fname,'\\')) return 0;
	char *cmd = (char *)malloc(strlen(name)+strlen(fname)+32), *s;
	sprintf(cmd,"%s=readvec(\"%s\");0",name,fname);
	s = pari(cmd);
	free(cmd);
	if (!s) return 0;
	free(s);
	return 1;
}
