/* g3match_spq.c - user-facing driver for the genus-3 plane-quartic cover search.
 *
 *   g3match_spq <lpoly-file> <height> [--bad p1,..] [--pskip p1,..] [--twist]
 *               [--threads t] [--jobs J] [--jobid i] [--estimate] [-o file]
 *               [--norm-stages n] [--nowsym] [--force-crt p1,..]
 *               [--force-sieve p] [--cache-dir dir]
 *
 * <lpoly-file>  one line per good prime of the target abelian surface A:
 *                 p,a1,a2   (a "triple": both L_A coeffs known -> full N1/N2/N3 check)
 *                 p,a1      (a "pair":   only a1 known        -> N1-window check only)
 *               (comma- or whitespace-delimited; '#' comments; order-independent).
 * <height>      search all integer quartics with |coeff| <= height.
 *
 * The user gives only the lpoly-file and a height; THIS program chooses the CRT
 * prime(s) (product >= 2*height+1, packed u8 so <= 127), the bitmap sieve
 * prime(s) (from {2,3,5} not used for CRT), and the battery primes, picking the
 * combination that enumerates the fewest models.  "model" = a form actually
 * generated/CRT'd/checked (post signed-permutation reduction), i.e. the engine's
 * pairs counter -- NOT the 48x-larger naive count.
 *
 * Compatible orbit reps at each CRT/sieve prime are produced at startup with no
 * pre-existing data: p=2,3 in process (tg_p2_list/tg_p3_reps), p>=5 via
 * isoclass_run (isoclass.c linked in-process, -DISOCLASS_NO_MAIN -- no child
 * process, no census files), cached under --cache-dir ($TMPDIR by default).
 *
 * Candidates (matching every unskipped triple/pair, up to the sign of a1 when
 * --twist) go to stdout -- or to -o <file>, appended, line-buffered -- as
 *     <|disc|>:[c0,...,c14]
 * (|disc| = the model's integer plane-quartic discriminant; the family format,
 * cf. g2match / g3match_hyp).  All diagnostics go to stderr; the final stderr
 * line is: models, wall time, cycles/model, thread-ns/model.
 *
 * --jobs J splits the search into J jobs by the (representative, unit) pairs of the
 * outer CRT prime's stream.  The jobs must therefore share the CRT primes (--force-crt)
 * and the class representatives, which an enumeration chooses by thread timing: with
 * J > 1 they are read from the cache, built beforehand by a --jobs 1 --estimate run.
 *
 * Exit codes: 0 ok, 1 runtime error, 2 usage error, 3 SOUNDNESS abort (a reps
 * set failed to generate/load -- a 0-candidate report would be uncertifiable).
 *
 * Build: make g3match_spq   (links isoclass_lib.o q16.o mpzpolyutil.o cstd.o
 *        polyparse.o; needs gmp, and uses libnuma if present)
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <time.h>
#include <omp.h>
#ifndef PCOUNT_NO_MAIN
#define PCOUNT_NO_MAIN
#endif
#include "pcount.c"
#include "qfrob.h"
#include "orbit.h"
#include "crt.h"
#include "g3target.h"
#include "n1dot.h"
#include "n2simd.h"
#include "isoclass.h"   /* in-process rep enumerator (isoclass_lib.o) */
#include "ellap.h"      /* --E fixed elliptic base */
#ifdef HAVE_LIBNUMA
#include <numa.h>
#endif
#include <sched.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include "g3engine.h"   /* battery + run_search + build_inner (the shared engine) */
#include "normsieve_build.h"   /* normalized bitmap sieve stage (orbit-chart fill from reps) */

/* snow() comes from g3engine.h */

/* ----------------------------------------------------------------------------
 * lpoly-file: surface (p,a1,a2)/(p,a1) lines.  Expand each over the elliptic
 * trace window b, |b| <= 2*sqrt(p), into genus-3 (A1,A2,A3) target triples
 * (mk_target.awk / tgt_init convention):
 *     A1 = a1 + b,  A2 = a2 + a1*b + p,  A3 = 2*p*a1 + b*a2.
 * --twist also adds the (-A1, A2, -A3) image (per-prime independent sign on a1).
 * A "pair" (a2 unknown) inserts partial triples (full=0): only the N1 window
 * p+1+a1+[-B,B] is constrained.  We keep the surface (p,a1,a2,is_pair) too, for
 * the planner and for the large-p (>= TG small cap) N1-window battery.
 * -------------------------------------------------------------------------- */
typedef struct { uint32_t p; int64_t a1,a2; int is_pair; int skipped; int64_t b1f; } surf_t;
static int g_fixE=0; static ellmodel_t gE;   /* --E: fixed base (b1f = -a_p(E) per prime) */
#define MAXSURF 4096
static surf_t SURF[MAXSURF]; static int NSURF=0;

/* bad primes of A (--bad): X=glue(A,E) has bad reduction wherever A does, so every
 * integral model has disc==0 mod ell there.  Passed to battery_init as the COND
 * filter (the same role as search.c's -B).  Empty => filter off (sound: more emits). */
static uint32_t BADP[8]; static int NBAD=0;

static int is_pskip(uint32_t p,const uint32_t*sk,int nsk){
    for(int i=0;i<nsk;i++) if(sk[i]==p) return 1; return 0;
}

/* parse one line's integers (comma or whitespace separated, then an optional '#'
 * comment); returns the field count, or -1 if anything else follows */
static int parse_ints(const char*line,long long v[4]){
    int n=0; const char*s=line;
    for(;;){
        while(*s&&(*s==','||isspace((unsigned char)*s))) s++;
        if(!*s||*s=='#') break;
        char*end; long long x=strtoll(s,&end,10);
        if(end==s||n==4) return -1;
        v[n++]=x; s=end;
        if(*s&&*s!=','&&*s!='#'&&!isspace((unsigned char)*s)) return -1;
    }
    return n;
}

#define SPQ_MAXP 1000   /* largest prime of an lpoly-file line (and of --pskip/--force-crt) */
#define SPQ_MAXBADP 2147483647u   /* --bad: conductor primes of A, which are not lpoly-file primes;
                                     the discriminant test mod p is 32-bit Barrett arithmetic */
static int is_prime_u32(uint32_t p){
    if(p<2) return 0;
    for(uint32_t d=2;d*d<=p;d++) if(p%d==0) return 0;
    return 1;
}
/* a comma-separated list of distinct primes <= maxp, at most max of them; -1 on error */
static int parse_primes(const char*opt,char*arg,uint32_t*out,int max,uint32_t maxp){
    int n=0;
    for(char*tok=strtok(arg,",");tok;tok=strtok(NULL,",")){
        char*end; long v=strtol(tok,&end,10);
        if(end==tok||*end||v<2||v>(long)maxp||!is_prime_u32((uint32_t)v)){
            fprintf(stderr,"error: %s: '%s' is not a prime <= %u\n",opt,tok,maxp); return -1; }
        for(int i=0;i<n;i++) if(out[i]==(uint32_t)v){ fprintf(stderr,"error: %s lists %ld twice\n",opt,v); return -1; }
        if(n==max){ fprintf(stderr,"error: %s takes at most %d primes\n",opt,max); return -1; }
        out[n++]=(uint32_t)v;
    }
    if(!n){ fprintf(stderr,"error: %s needs at least one prime\n",opt); return -1; }
    return n;
}
/* a whole-string decimal integer in [lo,hi]; 0 on error */
static int parse_num(const char*opt,const char*arg,long long lo,long long hi,long long*out){
    char*end; errno=0; long long v=strtoll(arg,&end,10);
    if(end==arg||*end||errno||v<lo||v>hi){ fprintf(stderr,"error: %s: '%s' is not an integer in [%lld,%lld]\n",opt,arg,lo,hi); return 0; }
    *out=v; return 1;
}

/* Build the engine target_t from the surface list (skipping --pskip primes and
 * primes we mark skipped).  twist doubles each triple with the a1-sign image. */
static void build_target(target_t*T,int twist){
    memset(T,0,sizeof *T);
    for(int i=0;i<NSURF;i++){
        if(SURF[i].skipped) continue;
        uint32_t p=SURF[i].p; int64_t a1=SURF[i].a1,a2=SURF[i].a2;
        tg_prime_t*Q=tg_get(T,p,1);
        long long B=0; while((B+1)*(B+1)<=4*(long long)p) B++;
        for(long long b=-B;b<=B;b++) for(int s=0;s<(twist?2:1);s++){
            if(SURF[i].b1f!=ELL_B1FREE&&b!=SURF[i].b1f) continue;   /* --E: single b (s covers the joint flip) */
            if(Q->ntr>=TG_MAXTR) break;
            long long A1=a1+b, A2=a2+a1*b+p, A3=2*(long long)p*a1+b*a2;
            if(s){ A1=-A1; A3=-A3; }
            tg_triple_t*t=&Q->tr[Q->ntr++];
            t->a1=A1; t->a2=A2; t->a3=A3; t->full=!SURF[i].is_pair;
        }
        if(SURF[i].b1f!=ELL_B1FREE){
            /* --E bad-model courtesy: a candidate MODEL singular at p (curve/Jacobian
             * still good -- the AGR phenomenon; e.g. the 1397_0 census rep, singular
             * mod 2) counts like L_A times a degenerate factor: N1 = p+1+a1+a with
             * a in {-1,0,1}.  The free b-window covered these; the fixed triple does
             * not, so add them as N1-only pseudo-pairs (full=0: no N2/N3 keys -- the
             * battery's degenerate routing skips those anyway). */
            for(long long a=-1;a<=1;a++) for(int s=0;s<(twist?2:1);s++){
                if(Q->ntr>=TG_MAXTR) break;
                tg_triple_t*t=&Q->tr[Q->ntr++];
                t->a1=s?-(a1+a):(a1+a); t->a2=0; t->a3=0; t->full=0;
            }
        }
    }
    tg_derive(T);
    /* --E: pin the degenerate-window center to the free-base value (a1; 0 under
     * twist), which tg_derive's midpoint no longer equals once the b-window is
     * collapsed to the single fixed triple. */
    for(int i=0;i<NSURF;i++){
        if(SURF[i].skipped||SURF[i].b1f==ELL_B1FREE) continue;
        tg_prime_t*Q=tg_get(T,SURF[i].p,0);
        if(Q) Q->c1deg=twist?0:SURF[i].a1;
    }
}

/* ----------------------------------------------------------------------------
 * Planner.  Among primes available as CRT primes (full triples, p<=127, present
 * & not skipped), enumerate configurations whose product >= 2H+1 and <= 127:
 *   - every single prime >= 2H+1
 *   - every subset-product in [2H+1, 127] (small primes combine)
 * The largest CRT prime carries the W-symmetry reduction (outer); the rest are
 * inner CRT levels.  Leftover primes in {2,3,5} (present, not CRT) are bitmap
 * sieve candidates.  We rank by estimated model count and pick the minimum.
 * (Model-count estimation + reps precompute land in the next milestone; for now
 * the planner reports the feasible configs and the structural choice.)
 * -------------------------------------------------------------------------- */
typedef struct { uint32_t crt[6]; int ncrt; uint64_t modulus; } config_t;

static int crt_candidates(uint32_t*avail,int navail,uint32_t H,config_t*out,int maxout){
    uint64_t need=2ull*H+1;
    int no=0;
    /* single primes >= need, <=127 */
    for(int i=0;i<navail;i++) if(avail[i]>=need&&avail[i]<=127){
        if(no<maxout){ out[no].ncrt=1; out[no].crt[0]=avail[i]; out[no].modulus=avail[i]; no++; }
    }
    /* multi-prime: the largest prime is the (wsym) outer; every smaller prime is
     * an inner CRT level whose FULL orbit is materialized (orbit_gl3(p)*nreps
     * forms), so inners must be small -- only {3,5}.  So a config = {nonempty
     * subset of {3,5} available} as inners + a larger outer prime.  Enumerated
     * directly (NOT a 2^navail mask) so it works for any number of good primes. */
    uint32_t small[2]; int nsmall=0;
    for(int i=0;i<navail;i++) if(avail[i]==3||avail[i]==5) small[nsmall++]=avail[i]; /* ascending */
    for(int mask=1;mask<(1<<nsmall);mask++){
        uint32_t inn[2]; int ni=0; uint64_t prodI=1;
        for(int j=0;j<nsmall;j++) if(mask&(1<<j)){ inn[ni++]=small[j]; prodI*=small[j]; }
        if(ni+1>3) continue;                       /* run_t caps CRT primes at 3 */
        uint32_t maxin=inn[ni-1];
        for(int i=0;i<navail;i++){ uint32_t P=avail[i];
            if(P<=maxin) continue;                 /* outer must be the largest */
            uint64_t prod=prodI*P;
            if(prod<need||prod>127) continue;
            if(no<maxout){ out[no].ncrt=ni+1;
                for(int j=0;j<ni;j++)out[no].crt[j]=inn[j]; out[no].crt[ni]=P;
                out[no].modulus=prod; no++; }
        }
    }
    return no;
}

/* ----------------------------------------------------------------------------
 * compat_forms(p) = # smooth quartics over F_p whose (N1,N2,N3) match the target
 * (= sum of GL3-orbit sizes of the compatible iso-classes).  This is the per-prime
 * enumeration size; the full-config model count is
 *     model_count = [ prod_i compat_forms(p_i) ] / 48          (wsym on largest p_i)
 * Empirically compat_forms(p) ~ C * p^alpha (C~0.045, alpha~13.4), so each added
 * CRT prime multiplies the count by ~C: many small primes beat one large prime
 * once the modulus penalty is paid back.  We MEASURE compat_forms on the cheap
 * small primes (isoclass -T, cached in $TMPDIR; p=2 in process) and fit (C,alpha)
 * to extrapolate the expensive ones, enumerating reps in full only for the winner.
 * -------------------------------------------------------------------------- */
static double CF[260]; static int CF_HAVE[260]; static uint64_t CF_NC[260];
/* --jobs J > 1: the outer CRT prime, whose class representatives must come from the cache
 * (never enumerated here: the split of the search is by (rep, unit), so every job must use
 * the same list, and an enumeration chooses its representatives by thread timing) */
static uint32_t g_jobs_outer=0;
/* publish the complete file tmp as path.  The first file published at a path stays: a run
 * that built the same entry concurrently uses that one instead of replacing it, so all runs
 * loading the entry see one list.  link() fails with EEXIST when path exists; rename() is
 * the fallback on file systems without hard links. */
static int publish_file(const char*tmp,const char*path){
    if(link(tmp,path)==0||errno==EEXIST){ remove(tmp); return 0; }
    if(rename(tmp,path)==0) return 0;
    remove(tmp); return -1;
}
static double CF_secs[260];

static int64_t b1f_of(uint32_t p){
    for(int i=0;i<NSURF;i++) if(SURF[i].p==p) return SURF[i].b1f;
    return ELL_B1FREE;
}
static void surf_of(uint32_t p,int64_t*a1,int64_t*a2,int*is_pair){
    for(int i=0;i<NSURF;i++) if(SURF[i].p==p){ *a1=SURF[i].a1; *a2=SURF[i].a2; *is_pair=SURF[i].is_pair; return; }
    *a1=0;*a2=0;*is_pair=1;
}
/* isoclass families for the compatible reps at p.  Bergstrom's rational-point normal forms
 * (with C2R and STRATA: mask 28) miss the pointless curves wherever STRATA does not list them:
 * at p = 5 they miss all 12 pointless classes (sum of 1/|Aut| = 15615.33 against p^6+1 = 15626).
 * So p = 5 uses NF + C2 (mask 3: 5^9 + 5^8 forms, certified complete there), and a target
 * admitting N1 = 0 at a p whose families do not cover it is refused (cf_covers) before any
 * cache is read: reps and normalized-sieve bitmaps cached earlier came from the same
 * incomplete enumeration.  The cache names at p = 5 carry "_nfc2", so reps cached from the
 * mask-28 enumeration are not reused. */
static int cf_fam(uint32_t p){ return p==5?3:28; }
static void cf_suffix(char*esuf,size_t n,uint32_t p){
    int64_t bf=b1f_of(p);   /* --E: the fixed elliptic b at p (ELL_B1FREE = free) */
    const char*fs=cf_fam(p)==3?"_nfc2":"";
    if(bf!=ELL_B1FREE) snprintf(esuf,n,"_E%lld%s",(long long)bf,fs);
    else snprintf(esuf,n,"%s",fs);
}
/* the isoclass -T spec of the target at p: "a1,a2", ",1" appended under --twist, or
 * "a1,a2,twist,b" with --E */
static void cf_tspec(char*tspec,size_t n,uint32_t p,int twist){
    int64_t a1,a2; int isp; surf_of(p,&a1,&a2,&isp);
    int64_t bf=b1f_of(p);
    if(bf!=ELL_B1FREE) snprintf(tspec,n,"%lld,%lld,%d,%lld",
        (long long)a1,(long long)a2,twist?1:0,(long long)bf);
    else snprintf(tspec,n,"%lld,%lld%s",(long long)a1,(long long)a2,twist?",1":"");
}
static int cf_covers(uint32_t p,int twist){
    char tspec[64]; cf_tspec(tspec,sizeof tspec,p,twist);
    return isoclass_covers(p,cf_fam(p),tspec);
}
/* enumerate compat reps + compat_forms(p) IN-PROCESS (isoclass_run; p=2,3 are
 * handled by the callers); cache the reps + census numbers under cachedir.
 * Returns compat_forms (-1 on FAILURE); sets CF_NC[p] to the #iso-classes. */
static double cf_enumerate(uint32_t p,int twist,int nthreads,const char*cachedir,
                           const char*repcache_out){
    if(CF_HAVE[p]) return CF[p];
    if(!cf_covers(p,twist)){ fprintf(stderr,"  class enumeration at p=%u not possible: pointless curves "
        "(N1 = 0) are compatible there, and it covers them only at p = 5, 7 and 11 (for a CRT prime, "
        "--force-crt picks others and --pskip %u drops p)\n",p,p); return -1; }
    int64_t a1,a2; int isp; surf_of(p,&a1,&a2,&isp);
    char esuf[32]; cf_suffix(esuf,sizeof esuf,p);
    double t0=snow();
    double forms=0; uint64_t nclasses=0;
    char meta[700]; snprintf(meta,sizeof meta,"%s/g3match_p%u_a%lld_b%lld_t%d%s.meta",
        cachedir,p,(long long)a1,(long long)a2,twist,esuf);
    FILE*mf=fopen(meta,"r");
    if(mf){ if(fscanf(mf,"%lf %llu",&forms,(unsigned long long*)&nclasses)==2){ fclose(mf);
            CF[p]=forms; CF_NC[p]=nclasses; CF_HAVE[p]=1; CF_secs[p]=0; return forms; }
        fclose(mf); }
    char reps[700]; snprintf(reps,sizeof reps,"%s/g3match_p%u_a%lld_b%lld_t%d%s.reps",
        cachedir,p,(long long)a1,(long long)a2,twist,esuf);
    char err[700];  snprintf(err,sizeof err,"%s/g3match_p%u.iso.log",cachedir,p);
    if(p==g_jobs_outer){ fprintf(stderr,"%s is missing: with --jobs the representatives at p=%u must be in the cache\n",meta,p); return -1; }
    fprintf(stderr,"  enumerating compat reps at p=%u (a1,a2)=(%lld,%lld)%s ...",
        p,(long long)a1,(long long)a2,twist?" twist":"");
    fflush(stderr);
    /* isoclass_run is linked in (isoclass_lib.o): same OpenMP pool, no ./isoclass
     * child, no affinity juggling.  Its census summary goes to the per-prime
     * .iso.log; the numbers we need come back directly via the out-params. */
    char tspec[64]; cf_tspec(tspec,sizeof tspec,p,twist);
    FILE*lg=fopen(err,"w");
    unsigned long long ncls=0;
    /* isoclass_run prints census diagnostics ([instr] tables, per-family counts)
     * to stderr directly, beyond what it writes to lg.  Default-quiet: swap fd 2
     * onto the per-prime .iso.log around the call so ALL its chatter lands there
     * (cf_enumerate runs in the serial setup path, so the swap is race-free);
     * --verbose keeps it on stderr as before. */
    int saved2=-1;
    if(!g3_diag&&lg){ fflush(stderr); saved2=dup(2); dup2(fileno(lg),2); }
    /* isoclass writes a file of this process's own, published once complete (publish_file):
     * runs sharing the cache dir must never read a partly written file, nor see the list
     * replaced by another.  The meta file, which says the reps are there, follows them. */
    char tmp[720]; snprintf(tmp,sizeof tmp,"%s.tmp%d",reps,(int)getpid());
    int rc=isoclass_run(p,cf_fam(p),nthreads,2,NULL,tspec,tmp,NULL,0,lg?lg:stderr,&forms,&ncls);
    if(saved2>=0){ fflush(stderr); dup2(saved2,2); close(saved2); }
    if(lg)fclose(lg);
    if(rc!=0){ remove(tmp); fprintf(stderr," FAILED (isoclass_run rc=%d; see %s)\n",rc,err); return -1; }
    if(publish_file(tmp,reps)){ fprintf(stderr," FAILED (cannot publish %s)\n",reps); return -1; }
    nclasses=ncls;
    if(repcache_out) snprintf((char*)repcache_out,700,"%s",reps); /* caller may keep the path */
    snprintf(tmp,sizeof tmp,"%s.tmp%d",meta,(int)getpid());
    mf=fopen(tmp,"w");
    if(mf){ fprintf(mf,"%.0f %llu\n",forms,(unsigned long long)nclasses);
        int werr=ferror(mf);   /* before fclose, which frees the stream */
        if(fclose(mf)||werr||publish_file(tmp,meta)) remove(tmp); }
    CF[p]=forms; CF_NC[p]=nclasses; CF_HAVE[p]=1; CF_secs[p]=snow()-t0;
    fprintf(stderr," %llu classes, %.3e forms (%.1fs)\n",(unsigned long long)nclasses,forms,CF_secs[p]);
    return forms;
}

/* load isoclass -o reps (compatible class reps for Q) from an explicit path.  The file must
 * hold exactly `expect` classes (the count isoclass reported), each on a complete line
 * "c0,..,c14 : N1 N2 N3 : a1 a2 a3 : aut"; otherwise *ok=0 (a FAILURE: an incomplete or
 * damaged cache file must not silently drop classes).  *ok=1 with 0 = certified empty. */
static uint64_t load_reps_path(const char*path,const tg_prime_t*Q,uint64_t expect,
                               uint32_t (**out)[16],int*ok){
    *ok=0; *out=NULL;
    FILE*f=fopen(path,"r"); if(!f){ fprintf(stderr,"cannot open reps %s\n",path); return 0; }
    uint64_t cap=4096,n=0,nlines=0; uint32_t (*v)[16]=malloc(sizeof(uint32_t[16])*cap); char line[512];
    int bad=0;
    while(!bad&&fgets(line,sizeof line,f)){
        if(line[0]=='#')continue;
        size_t len=strlen(line);
        if(!len||line[len-1]!='\n'){ bad=1; break; }
        char*s=line,*e; uint32_t c[15]; long long t[6];
        for(int i=0;i<15&&!bad;i++){ long x=strtol(s,&e,10);
            if(e==s||x<0||(i<14&&*e!=','))bad=1; c[i]=(uint32_t)x; s=e+(i<14); }
        for(int i=0;i<6&&!bad;i++){   /* " : N1 N2 N3 : a1 a2 a3", then " : aut" */
            if(i==0||i==3){ while(*s==' ')s++; if(*s!=':'){ bad=1; break; } s++; }
            t[i]=strtoll(s,&e,10); if(e==s)bad=1; s=e; }
        while(!bad&&*s==' ')s++;
        if(!bad&&(*s!=':'||(strtol(s+1,&e,10),e==s+1)))bad=1;
        if(bad)break;
        nlines++;
        long long N1=t[0],N2=t[1],N3=t[2];
        if(!tg_in(Q->key123,Q->n123,((uint64_t)N1<<44)|((uint64_t)N2<<22)|(uint64_t)N3))continue;
        if(n==cap){ cap*=2; v=realloc(v,sizeof(uint32_t[16])*cap); }
        for(int i=0;i<15;i++)v[n][i]=c[i]; v[n][15]=0; n++;
    }
    fclose(f);
    if(bad||nlines!=expect){
        fprintf(stderr,"reps file %s: %s (%llu of %llu classes); delete it to rebuild\n",path,
            bad?"malformed or incomplete line":"wrong number of classes",
            (unsigned long long)nlines,(unsigned long long)expect);
        free(v); return 0; }
    *ok=1; *out=v; return n;
}
/* tg_p3_reps is a brute 3^15 sweep with EXACT p=3 point counts (~20 s at 30
 * threads) and, unlike the p>=5 isoclass path, had no cache -- the planner's
 * config-timing probes + the final build called it up to 4x per invocation
 * (measured 90 of 168 setup seconds on 1012_0).  Memoize it per process and
 * mirror the p>=5 disk-cache convention (key: (a1,a2,twist), one c0..c14 line
 * per rep) so the 4-config benchmark invocations pay it once per target. */
static uint64_t p3_reps_cached(const tg_prime_t*Q3,int twist,const char*cachedir,
                               uint32_t (**out)[16]){
    static field_t F3; static prime_data_u16_t qd3; static pcd_t pd3; static int init3=0;
    static uint32_t (*m)[16]=NULL; static uint64_t mn=0; static const tg_prime_t*mq=NULL;
    if(!init3){ field_init(&F3,3); prime_data_u16_init(&qd3,3); pcd_init(&pd3,3,1); init3=1; }
    if(mq!=Q3){
        free(m); m=NULL; mn=0;
        int64_t a1,a2; int isp; surf_of(3,&a1,&a2,&isp);
        char fn[700]; fn[0]=0;
        { int64_t bf=b1f_of(3); char esuf[32]; esuf[0]='\0';
          if(bf!=ELL_B1FREE) snprintf(esuf,sizeof esuf,"_E%lld",(long long)bf);
          if(cachedir) snprintf(fn,sizeof fn,"%s/g3match_p3_a%lld_b%lld_t%d%s.p3reps",
                              cachedir,(long long)a1,(long long)a2,twist,esuf); }
        int loaded=0;
        FILE*f=fn[0]?fopen(fn,"r"):NULL;
        if(f){
            unsigned long long hn;
            if(fscanf(f,"# n=%llu\n",&hn)==1){
                m=malloc(sizeof(uint32_t[16])*(hn?hn:1)); uint64_t r=0;
                for(;r<hn;r++){ int q; for(q=0;q<15;q++)
                        if(fscanf(f,q?",%u":"%u",&m[r][q])!=1)break;
                    if(q<15)break; m[r][15]=0; }
                if(r==hn){ mn=hn; loaded=1; } else { free(m); m=NULL; }
            }
            fclose(f);
        }
        if(!loaded&&g_jobs_outer==3){
            fprintf(stderr,"%s is missing or damaged: with --jobs the representatives at p=3 must be in the cache\n",fn);
            exit(3); }
        if(!loaded){
            mn=tg_p3_reps(Q3,&F3,&qd3,&pd3,b32_minv2(3),&m);
            if(fn[0]){
                char tmp[720]; snprintf(tmp,sizeof tmp,"%s.tmp%d",fn,(int)getpid());
                FILE*w=fopen(tmp,"w");   /* published as the p>=5 reps */
                if(w){ fprintf(w,"# n=%llu\n",(unsigned long long)mn);
                    for(uint64_t r=0;r<mn;r++){ for(int q=0;q<15;q++)
                            fprintf(w,q?",%u":"%u",m[r][q]); fprintf(w,"\n"); }
                    int werr=ferror(w);   /* before fclose, which frees the stream */
                    if(fclose(w)||werr||publish_file(tmp,fn)) remove(tmp); }
            }
        }
        mq=Q3;
    }
    *out=malloc(sizeof(uint32_t[16])*(mn?mn:1));
    if(mn) memcpy(*out,m,sizeof(uint32_t[16])*mn);
    return mn;
}

/* compatible orbit reps at a CRT prime p (enumerate+cache via isoclass for p>=5,
 * tg_p3_reps for p==3).  Returns count; sets *out.  SOUNDNESS: *ok distinguishes a
 * FAILURE (isoclass error / missing reps file: *ok=0, return 0) from a certified
 * EMPTY rep set (no compatible class at p: *ok=1, return 0).  The caller must abort
 * on !*ok (a 0-candidate result would be UNSOUND) but may proceed on a certified 0. */
static uint64_t get_crt_reps(uint32_t p,target_t*T,int twist,int nthreads,const char*cachedir,
                             uint32_t (**out)[16],int*ok){
    *ok=0; *out=NULL;   /* the callers free *out on failure too */
    tg_prime_t*Q=tg_get(T,p,0); if(!Q){ fprintf(stderr,"no target data at p=%u\n",p); return 0; }
    if(p==3){
        *ok=1; return p3_reps_cached(Q,twist,cachedir,out);
    }
    int64_t a1,a2; int isp; surf_of(p,&a1,&a2,&isp);
    if(cf_enumerate(p,twist,nthreads,cachedir,NULL)<0) return 0;   /* isoclass FAILED: *ok stays 0 */
    char esuf[32]; cf_suffix(esuf,sizeof esuf,p);
    char reps[700]; snprintf(reps,sizeof reps,"%s/g3match_p%u_a%lld_b%lld_t%d%s.reps",
        cachedir,p,(long long)a1,(long long)a2,twist,esuf);
    /* enumerate OK: the file holds CF_NC[p] classes; a loaded count of 0 with *ok=1 is
     * certified (no compatible class at p), a missing or incomplete file a FAILURE */
    return load_reps_path(reps,Q,CF_NC[p],out,ok);
}

/* does this config leave a good prime in {3,5,2} free for a bitmap sieve? */
static int has_sieve_for(const config_t*c,target_t*T,uint32_t fsieve){
    if(fsieve) return 1;
    uint32_t pref[3]={3,5,2};
    for(int k=0;k<3;k++){ uint32_t pr=pref[k]; int iscrt=0;
        for(int j=0;j<c->ncrt;j++)if(c->crt[j]==(int)pr)iscrt=1;
        tg_prime_t*Q=tg_get(T,pr,0);
        if(!iscrt&&Q&&Q->n123>0) return 1; }   /* a pair alone does not determine the set of models */
    return 0;
}
/* Build a run_t for `c`: outer reps (largest prime) + inner CRT levels + bitmap
 * sieve ({3,5,2}\CRT or fsieve) + battery.  Caller sets wsym.
 * norm_stages: -1 = auto (1 stage with a raw sieve, 2 without), 0..3 explicit.
 * Returns 0 on success (R->nout may be 0 = certified no compatible class -> the
 * caller runs and emits 0, a NONE), -1 on a generic build error, and -2 on a
 * REPS FAILURE (isoclass error / missing file): the caller must exit 3 (the
 * SOUNDNESS abort), never report a (possibly false) 0-candidate NONE. */
static int build_run(const config_t*c,target_t*T,int twist,int nthreads,const char*cachedir,
                     uint32_t fsieve,int norm_stages,run_t*R,field_t*FP,int*used,int*nusedp,int verbose){
    memset(R,0,sizeof *R);
    uint32_t outer=c->crt[c->ncrt-1];
    field_init(FP,outer);
    R->Pout=outer; R->nin=c->ncrt-1; R->onerep=-1; R->cachedir=cachedir;
    int ok=0;
    R->nout=get_crt_reps(outer,T,twist,nthreads,cachedir,&R->outreps,&ok);
    if(!ok){ if(verbose)fprintf(stderr,"FATAL: outer reps unavailable for p=%u (isoclass/load failed) -- "
        "aborting (a 0-candidate result would be UNSOUND)\n",outer); return -2; }
    if(R->nout==0 && verbose) fprintf(stderr,"outer p=%u: 0 compatible classes -> certified no cover "
        "at this prime (0 candidates)\n",outer);
    int nused=0; used[nused++]=(int)outer;
    if(verbose)fprintf(stderr,"search: outer p=%u (%llu reps); inners",outer,(unsigned long long)R->nout);
    for(int i=0;i<c->ncrt-1;i++){
        uint32_t pin=c->crt[i]; used[nused++]=(int)pin;
        field_t FI; field_init(&FI,pin);
        uint32_t (*reps)[16]; int oki=0; uint64_t nr=get_crt_reps(pin,T,twist,nthreads,cachedir,&reps,&oki);
        if(!oki){ if(verbose)fprintf(stderr,"\nFATAL: inner reps unavailable for p=%u -- aborting\n",pin); free(reps); return -2; }
        R->pin[i]=pin; R->inner[i]=build_inner(pin,&FI,reps,nr); free(reps);
        if(verbose)fprintf(stderr," %u:%llu",pin,(unsigned long long)R->inner[i].n);
    }
    if(verbose)fprintf(stderr,"\n");
    uint32_t sv=0;
    if(fsieve) sv=fsieve;
    else { uint32_t pref[3]={3,5,2};
        for(int k=0;k<3;k++){ uint32_t pr=pref[k]; int iscrt=0;
            for(int j=0;j<c->ncrt;j++)if(c->crt[j]==(int)pr)iscrt=1;
            tg_prime_t*Q=tg_get(T,pr,0);
            if(!iscrt&&Q&&Q->n123>0){ sv=pr; break; } } }
    if(sv){
        used[nused++]=(int)sv; R->psv=sv; R->use_bm=1; obm_init(&R->bm,sv);
        tg_prime_t*QS=tg_get(T,sv,0); field_t FS; field_init(&FS,sv);
        uint32_t (*rp)[16]; uint64_t nr=0;
        if(sv==2){ nr=tg_p2_list(QS,&rp); for(uint64_t r=0;r<nr;r++)obm_set(&R->bm,rp[r]); }
        else { if(sv==3){ nr=p3_reps_cached(QS,twist,cachedir,&rp); }
               else { int oks=0; nr=get_crt_reps(sv,T,twist,nthreads,cachedir,&rp,&oks);
                  if(!oks){ if(verbose)fprintf(stderr,"FATAL: sieve reps unavailable for p=%u -- aborting\n",sv); free(rp); return -2; } }
               obm_fill_parallel(&R->bm,rp,nr,&FS); }
        free(rp);
        int nrepl=obm_replicate(&R->bm,&R->repl)?R->repl.nnodes:0;
        if(verbose)fprintf(stderr,"search: sieve bitmap p=%u (%llu reps, %d NUMA replicas)\n",sv,(unsigned long long)nr,nrepl);
    } else if(verbose) fprintf(stderr,"search: no bitmap sieve (battery-direct)\n");
    /* NORMALIZED bitmap sieve stage(s): the strongest cheap good primes in {7,11,13}
     * not used for CRT or the raw sieve (full triples => --pskip'd primes auto-excluded).
     * Built on-demand via isoclass -T (get_crt_reps) + orbit-chart fill.  With a raw
     * {2,3,5} sieve present, ONE stage is the measured sweet spot (1.8x P=11, 2.7x P=13).
     * With NO raw sieve (e.g. 2,3,5 all bad), the normalized sieve is the ONLY pre-battery
     * filter, so stack TWO stages (7 then 13) to match the old raw-7 + normalized-13
     * combo's strength and keep the battery flow tiny -- without the 256GB raw-osv blowup
     * that made p>=7 raw sieves infeasible.  --norm-stages k overrides the stage
     * count (0 disables; default -1 = the auto rule above).
     * Stages run cheapest/strongest first (ascending p), ordered as in SNC.
     * Only on the FINAL build (verbose) -- skipped during the bench/ranking builds (it
     * helps all configs ~equally, so relative ranking is unchanged, and the per-config
     * isoclass_run -T build would dominate planning time). */
    if(verbose && norm_stages!=0){
        static const uint32_t SNC[3]={7,11,13};
        int nsn_max = sv ? 1 : 2;                       /* auto: two stages when there is no raw sieve */
        if(norm_stages>0) nsn_max=norm_stages>3?3:norm_stages;
        for(int k=0;k<3 && R->nns<nsn_max;k++){ uint32_t pc=SNC[k];
            if(pc==sv) continue;
            int iscrt=0; for(int j=0;j<c->ncrt;j++) if(c->crt[j]==(int)pc) iscrt=1;
            if(iscrt) continue;
            tg_prime_t*Q=tg_get(T,pc,0); if(!Q||Q->n123<=0) continue;
            if(!cf_covers(pc,twist)){   /* before the bitmap cache: it may hold an incomplete fill */
                if(verbose)fprintf(stderr,"search: normalized sieve p=%u skipped: pointless curves are "
                    "compatible there, and the class enumeration does not cover them\n",pc);
                continue; }
            /* normsieve is a (drop-on-miss) FILTER: a failed/empty build just drops THIS
             * stage (sound -- the exact battery still checks p=pc), never aborts.
             * The bitmap is a pure function of (pc, a1, a2, twist) -- the orbit-chart
             * intersection is class-set-invariant, immune to isoclass's rep-draw
             * nondeterminism -- so it disk-caches cleanly (normsieve_save/load were
             * built for this and are wired in here; the p=13 chart fill was measured
             * at 46 s per run on 1012_0, every run, reps cache notwithstanding). */
            int64_t na1,na2; int nsp; surf_of(pc,&na1,&na2,&nsp);
            char nsf[700]; nsf[0]=0;
            { int64_t bf=b1f_of(pc); char esuf[32]; esuf[0]='\0';
              if(bf!=ELL_B1FREE) snprintf(esuf,sizeof esuf,"_E%lld",(long long)bf);
              if(cachedir) snprintf(nsf,sizeof nsf,"%s/normsieve_p%u_a%lld_b%lld_t%d%s.spb",
                                  cachedir,pc,(long long)na1,(long long)na2,twist,esuf); }
            normsieve_init(&R->ns[R->nns],pc);
            int cached = nsf[0] && normsieve_load_sparse(&R->ns[R->nns],nsf,na1,na2,twist)==0;
            uint64_t nb=0,nr=0;
            if(cached){
                size_t w=(R->ns[R->nns].nbits+63)/64;
                for(size_t i=0;i<w;i++) nb+=__builtin_popcountll(R->ns[R->nns].bm[0][i])
                                          +__builtin_popcountll(R->ns[R->nns].bm[1][i]);
            } else {
                {   /* a partial failed load may have dirtied the bitmaps: re-zero */
                    size_t w=(R->ns[R->nns].nbits+63)/64;
                    memset(R->ns[R->nns].bm[0],0,w*8); memset(R->ns[R->nns].bm[1],0,w*8);
                }
                uint32_t (*reps)[16]; int okn=0;
                nr=get_crt_reps(pc,T,twist,nthreads,cachedir,&reps,&okn);
                if(!okn||!nr){ if(verbose&&!okn)fprintf(stderr,"search: normalized sieve p=%u reps unavailable -- skipping stage\n",pc);
                    free(reps); free(R->ns[R->nns].bm[0]); free(R->ns[R->nns].bm[1]); continue; }
                nb=normsieve_build_from_reps(&R->ns[R->nns],reps,nr,nthreads); free(reps);
                if(nsf[0]){ char tmp[720]; snprintf(tmp,sizeof tmp,"%s.tmp%d",nsf,(int)getpid());
                    if(normsieve_save_sparse(&R->ns[R->nns],tmp,na1,na2,twist)||rename(tmp,nsf)) remove(tmp); }
            }
            used[nused++]=(int)pc;
            if(verbose)fprintf(stderr,"search: normalized sieve stage %d p=%u (%s%llu bits set, %s)\n",
                R->nns+1,pc,cached?"cached bitmap: ":"",(unsigned long long)nb,
                sv?"secondary":(R->nns?"stacked (no raw sieve)":"PRIMARY (no raw sieve)"));
            R->nns++;
        }
    }
    battery_t*B=malloc(sizeof(battery_t)); battery_init(B,T,used,nused,BADP,NBAD); R->B=B;
    if(verbose){
        if(g3_diag){ fprintf(stderr,"search: battery"); for(int k=0;k<B->nb;k++)
            fprintf(stderr," %u%s",B->ctx[k].p,B->n23cap[k]?"":"(N1)"); fprintf(stderr,"\n"); }
        else { int nf=0; for(int k=0;k<B->nb;k++) if(B->n23cap[k]) nf++;
            fprintf(stderr,"search: battery %d primes (%d full triples + %d N1-only)\n",
                B->nb,nf,B->nb-nf); }
    }
    *nusedp=nused; return 0;
}
/* release everything build_run allocated (it starts from a zeroed run_t, so this is also
 * right after a failed build): the planner probes build and drop whole runs, and the p=5
 * raw sieve alone is 3.8 GB */
static void run_free(run_t*R){
    free(R->outreps);
    for(int i=0;i<R->nin;i++) free(R->inner[i].v);
    if(R->use_bm){ obm_repl_free(&R->repl); obm_free(&R->bm); }
    for(int k=0;k<R->nns;k++) normsieve_free(&R->ns[k]);
    if(R->B) battery_free((battery_t*)R->B);
    free(R->found);
    memset(R,0,sizeof *R);
}
/* single-thread cyc/model on a small slice (inner levels truncated to 256 -- the
 * per-model cost is independent of inner-level size).  Returns rdtsc cyc/model;
 * *tns_out gets thread-ns/model.  Restores inner levels. */
static double bench_cyc(run_t*R,field_t*FP,uint32_t outer,int nthreads,double*tns_out){
    omp_set_num_threads(1);
    uint64_t saved[2]={0,0};
    for(int i=0;i<R->nin;i++){ saved[i]=R->inner[i].n; if(R->inner[i].n>64)R->inner[i].n=64; }
    /* cap by MODEL COUNT (~2e5): enough to time, but bounded so a sieved config
     * doesn't run a full rep and grind millions of survivors through the battery */
    /* silence run_search's per-rep/battery chatter during the timing runs */
    fflush(stderr); int saved_fd=dup(2),dn=open("/dev/null",O_WRONLY); if(dn>=0)dup2(dn,2);
    uint64_t op=orbit_pairs(outer),hi=32; double wall=0; uint64_t models=0;
    for(int it=0;it<18;it++){
        R->onerep=0; R->pair_lo=0; R->pair_hi=hi>op?op:hi; R->jobs=1; R->jobid=0; R->outf=NULL; R->tag="bench";
        double t0=snow(); run_search(R,FP); wall=snow()-t0; models=R->pairs;
        if(models>=200000||R->pair_hi>=op) break;
        hi*=3;
    }
    fflush(stderr); if(saved_fd>=0)dup2(saved_fd,2); if(saved_fd>=0)close(saved_fd); if(dn>=0)close(dn);
    for(int i=0;i<R->nin;i++) R->inner[i].n=saved[i];
    omp_set_num_threads(nthreads);
    if(models<5000){ if(tns_out)*tns_out=0; return 0; }
    extern double g3_tsc_per_ns(void); double tpn=g3_tsc_per_ns();
    double tns=wall*1e9/(double)models; if(tns_out)*tns_out=tns;
    return tns*tpn;
}

/* ============================================================================
 * Built-in verification: planted end-to-end round trip (--selftest) and target
 * generation (--plant), ported verbatim from the retired search.c so the SINGLE
 * binary g3match_spq covers every test.  Exercises the shared engine (g3engine.h:
 * build_inner / battery / run_search / wsym) on a known-recoverable planted X0.
 * ========================================================================== */
static int plant_x0(int64_t X[15],int64_t H,const uint32_t*pl,int npl,tg_ctx_t*ctx /*npl ctxs*/){
    for(int tries=0;tries<10000;tries++){
        X[0]=1; for(int q=1;q<15;q++)X[q]=(int64_t)(srnd()%(2*(uint64_t)H+1))-H;
        int ok=1; long long N1,N2,N3;
        for(int i=0;i<npl&&ok;i++) ok=tg_counts(&ctx[i],X,0,&N1,&N2,&N3);
        if(ok)return 1;
    }
    return 0;
}
static void plant_target(FILE*g,const int64_t X[15],const uint32_t*pl,int npl,tg_ctx_t*ctx){
    for(int i=0;i<npl;i++){
        long long N1,N2,N3;
        if(!tg_counts(&ctx[i],X,1,&N1,&N2,&N3)) continue;     /* bad reduction: omit */
        uint32_t p=ctx[i].p;
        long long a1=N1-(long long)p-1;
        long long a2=(N2-((long long)p*p+1)+a1*a1)/2;
        long long a3=(N3-((long long)p*p*p+1)-a1*a1*a1+3*a1*a2)/3;
        fprintf(g,"%u %lld %lld %lld\n",p,a1,a2,a3);
    }
}
static int selftest(const char*cdir){
    fprintf(stderr,"=== selftest: planted end-to-end round trip ===\n");
    static const uint32_t PL[7]={3,5,7,11,13,19,23};
    tg_ctx_t ctx[7]; for(int i=0;i<7;i++)tg_ctx_init(&ctx[i],PL[i]);
    int64_t X0[15];
    srs^=(uint64_t)time(NULL);                        /* fresh plant each run */
    if(!plant_x0(X0,7,PL,7,ctx)){ fprintf(stderr,"plant failed\n"); return 1; }
    fprintf(stderr,"planted X0 = ");
    for(int q=0;q<15;q++)fprintf(stderr,"%lld%s",(long long)X0[q],q<14?",":"\n");
    char tpath[512]; const char*td=getenv("TMPDIR"); if(!td||!*td)td="/tmp";
    snprintf(tpath,sizeof tpath,"%s/g3match_selftest_target.%d.txt",td,(int)getpid());
    FILE*g=fopen(tpath,"w"); if(!g){ fprintf(stderr,"selftest: cannot write %s\n",tpath); return 1; }
    plant_target(g,X0,PL,7,ctx); fclose(g);
    target_t*T=malloc(sizeof(target_t)); tg_parse(T,tpath);
    tg_prime_t*T5=tg_get(T,5,0),*T3=tg_get(T,3,0),*T7=tg_get(T,7,0);
    if(!T5||!T3||!T7){ fprintf(stderr,"selftest: missing target primes\n"); return 1; }
    uint32_t (*reps5)[16]; uint64_t n5=tg_load_reps(cdir,T5,&reps5);
    uint32_t (*reps7)[16]; uint64_t n7=tg_load_reps(cdir,T7,&reps7);
    fprintf(stderr,"census reps: p=5 %llu, p=7 %llu (one isogeny class each)\n",
        (unsigned long long)n5,(unsigned long long)n7);
    if(!n5||!n7){ fprintf(stderr,"selftest: rep load failed\n"); return 1; }
    uint32_t x5[15],x7[15]; int i5=-1,i7=-1;
    for(int q=0;q<15;q++){ int64_t a=X0[q]%5; if(a<0)a+=5; x5[q]=(uint32_t)a;
                           a=X0[q]%7; if(a<0)a+=7; x7[q]=(uint32_t)a; }
    for(uint64_t r=0;r<n5&&i5<0;r++){ uint32_t g5[15]; for(int q=0;q<15;q++)g5[q]=reps5[r][q];
        if(q_isiso(x5,g5,&ctx[1].F)==1)i5=(int)r; }
    for(uint64_t r=0;r<n7&&i7<0;r++){ uint32_t g7[15]; for(int q=0;q<15;q++)g7[q]=reps7[r][q];
        if(q_isiso(x7,g7,&ctx[2].F)==1)i7=(int)r; }
    fprintf(stderr,"X0 class: rep #%d at p=5, rep #%d at p=7\n",i5,i7);
    if(i5<0||i7<0){ fprintf(stderr,"selftest: X0 not iso to any census rep (loader/formula bug)\n"); return 1; }
    uint32_t (*reps3)[16]; uint64_t n3=tg_p3_reps(T3,&ctx[0].F,&ctx[0].qd,&ctx[0].pd,ctx[0].pinv,&reps3);
    if(!n3){ fprintf(stderr,"selftest: p=3 rep generation failed\n"); return 1; }
    run_t R; memset(&R,0,sizeof R);
    R.Pout=5; R.psv=7; R.nin=1; R.pin[0]=3;
    R.outreps=reps5; R.nout=n5; R.onerep=i5;
    R.inner[0]=build_inner(3,&ctx[0].F,reps3,n3);
    R.use_bm=0; osv_init(&R.sv,7,orbit_gl3(7));
    orbit_run(reps7[i7],&ctx[2].F,0,orbit_pairs(7),osv_cb,&R.sv);
    fprintf(stderr,"sieve: %llu distinct forms at p=7\n",(unsigned long long)R.sv.n);
    battery_t*B=malloc(sizeof(battery_t)); int used[3]={5,3,7};
    battery_init(B,T,used,3,NULL,0);
    fprintf(stderr,"battery:"); for(int k=0;k<B->nb;k++)fprintf(stderr," p=%u(N1%s)",B->ctx[k].p,
        B->n23cap[k]?"+N2+N3":""); fprintf(stderr,"\n");
    R.B=B; R.outf=NULL; R.tag="selftest"; R.onerep=i5; R.selfcheck=65537;
    field_t F5; field_init(&F5,5);
    run_search(&R,&F5);
    int got=0;
    for(uint64_t i=0;i<R.nfound;i++){ int eq=1;
        for(int q=0;q<15;q++) if(R.found[i][q]!=X0[q]){eq=0;break;}
        if(eq)got=1; }
    fprintf(stderr,"=== selftest: X0 %sRECOVERED (candidates=%llu) ===\n",
        got?"":"NOT ",(unsigned long long)R.nfound);
    if(!got) return 1;
    /* multi-prime W-symmetry pass: same {outer=5,inner=3,sieve=7} with wsym on the
     * outer prime; X0 must be recovered UP TO W (the mechanism g3match_spq uses). */
    free(R.found); R.found=NULL; R.nfound=0;
    wsym_t WSs; wsym_init(&WSs,5,&F5); orbit_wsym=&WSs; orbit_lhalf=1;
    run_search(&R,&F5);
    orbit_wsym=NULL; orbit_lhalf=0;
    static const int PRM[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    int gotw=0;
    for(int pi=0;pi<6&&!gotw;pi++)for(int sm=0;sm<8&&!gotw;sm++){
        int s[3]={(sm&1)?-1:1,(sm&2)?-1:1,(sm&4)?-1:1};
        int64_t img[15]; memset(img,0,sizeof img);
        for(int q=0;q<15;q++){
            int a=QMON[q][0],b=QMON[q][1],c=QMON[q][2];
            int e[3]={0,0,0}; e[PRM[pi][0]]+=a; e[PRM[pi][1]]+=b; e[PRM[pi][2]]+=c;
            int tgt=-1; for(int j=0;j<15;j++) if(QMON[j][0]==e[0]&&QMON[j][1]==e[1]&&QMON[j][2]==e[2]){tgt=j;break;}
            int sg=1; for(int k=0;k<a;k++)sg*=s[0]; for(int k=0;k<b;k++)sg*=s[1]; for(int k=0;k<c;k++)sg*=s[2];
            img[tgt]=(int64_t)sg*X0[q];
        }
        for(uint64_t i=0;i<R.nfound;i++){ int eq=1,eqn=1;
            for(int q=0;q<15;q++){ if(R.found[i][q]!=img[q])eq=0; if(R.found[i][q]!=-img[q])eqn=0; }
            if(eq||eqn){gotw=1;break;} }
    }
    fprintf(stderr,"=== selftest(wsym): X0 %sRECOVERED up to W (candidates=%llu) ===\n",
        gotw?"":"NOT ",(unsigned long long)R.nfound);
    return gotw?0:1;
}

static void usage(void){
    fprintf(stderr,
"usage: g3match_spq <lpoly-file> <height> [options]\n"
"search for smooth plane quartics X/Z, |coeff| <= height, with Jac(X) ~ A x E\n"
"matching the abelian surface A's L-polynomial data at every listed prime.\n"
"<lpoly-file>: lines p,a1,a2 or p,a1 (each prime <= 1000 once; '#' comments).\n"
"<height>: at most 63 (the CRT modulus is at most 127).\n"
"candidates -> stdout (or -o), one per line, as <|disc|>:[c0,...,c14], with\n"
"|c_i| <= height; they still need verification (a candidate can be singular at\n"
"a prime it was tested at);\n"
"diagnostics -> stderr.\n"
"  --pskip p1,..    ignore lpoly-file lines for these primes (default none):\n"
"                   the bad-E recovery workflow -- post-filter the output!\n"
"  --bad p1,..      conductor primes of A: require disc==0 there (COND filter)\n"
"  -o <file>        write candidates to <file> (append, line-buffered, so a\n"
"                   killed/timed-out run keeps its partials); default stdout\n"
"  --twist          match |a1| (both +-a1) per prime (default off; with --E the\n"
"                   twist image flips the whole cover triple = one global twist)\n"
"  --E a1,a2,a3,a4,a6  fix the elliptic base's isogeny class: the ~4 sqrt(p)-fold\n"
"                   trace window collapses to b = -a_p(E) at every constraint\n"
"                   prime (~4 sqrt(p)x stronger per prime; ~21x fewer reps at\n"
"                   P=29).  Integral (preferably minimal) model; primes where E\n"
"                   is singular auto-skip.\n"
"  --threads t      OpenMP threads (default omp_get_max_threads())\n"
"  --jobs J         number of shards (default 1).  J > 1 needs --force-crt, and the\n"
"                   class representatives at the outer (largest) CRT prime in the\n"
"                   cache: build them first by the same command with --jobs 1\n"
"                   --estimate, and give every job that cache directory (or a copy).\n"
"                   Every job prints a fingerprint of them; the fingerprints must agree.\n"
"  --maxcnt X       PER-JOB candidate runaway budget (default 1e16; the guard tests\n"
"                   est_models/jobs <= X; --force-crt bypasses as an explicit commitment)\n"
"  --jobid i        this shard, mod J (default 0)\n"
"  --estimate       dry run: model count + cyc/model + ETA to stderr, no search\n"
"  --norm-stages n  normalized-sieve stages 0..3 (default: auto -- 1 with a raw\n"
"                   {2,3,5} sieve, 2 stacked when there is none)\n"
"  --nowsym         validation: disable the W-symmetry reduction and enumerate\n"
"                   the full stream (the closure tests diff this against wsym)\n"
"  --nohw           disable the Hasse-Witt (Lp mod p) battery stage and the\n"
"                   census HW pre-filter (A/B lever; exact chain only)\n"
"  --verbose, -v    full diagnostics (planner ranking, census chatter, per-prime\n"
"                   battery/NSIEVE/COND/HW stats); default output is terse,\n"
"                   g3match_hyp-style (census chatter goes to the per-prime\n"
"                   .iso.log in the cache dir either way)\n"
"  --force-crt p,.. pin the CRT prime(s) (e.g. 11 -> H<=5, 13 -> H<=6): primes with\n"
"                   full local factors, all but the largest from {3,5}, product in\n"
"                   [2 height + 1, 127]\n"
"  --force-sieve p  pin the raw bitmap sieve prime (2, 3 or 5, with a full local\n"
"                   factor, not a CRT prime)\n"
"  --cache-dir d    reps/census cache dir (default $TMPDIR, else /tmp)\n"
"verification modes:\n"
"  --selftest [dir] [--threads T]  planted end-to-end round trip (census dir with\n"
"                             isoclass_reps_p5/p7.txt; must print RECOVERED)\n"
"  --plant H seed X0.txt T.txt p1 p2 ..   write a planted quartic + target\n"
"exit codes: 0 ok, 1 runtime error, 2 usage error, 3 SOUNDNESS abort (reps\n"
"  generation failed; a 0-candidate report would be uncertifiable)\n");
}

int main(int argc,char**argv){
    /* default to bound threads (the NUMA bitmap replicas assume it).  libgomp
     * parses its environment in an ELF constructor, BEFORE main -- so setenv
     * here is too late; set it and re-exec once instead (the child sees it set
     * and proceeds).  An explicit OMP_PROC_BIND in the environment wins -- use
     * OMP_PROC_BIND=false for multi-job runs sharing a box (with spread every
     * job computes the SAME placement). */
    if(!getenv("OMP_PROC_BIND")){
        setenv("OMP_PROC_BIND","spread",1);
        execv("/proc/self/exe",argv);   /* on failure: continue unbound */
    }
    double t_main=snow();
    /* built-in verification modes (single binary covers every test) */
    if(argc>=2&&!strcmp(argv[1],"--selftest")){   /* --selftest [dir] [--threads T] */
        const char*dir=".";
        for(int i=2;i<argc;i++){
            if(!strcmp(argv[i],"--threads")&&i+1<argc){ long long v; if(!parse_num("--threads",argv[++i],1,65536,&v)) return 2; omp_set_num_threads((int)v); }
            else if(argv[i][0]!='-') dir=argv[i];
            else { fprintf(stderr,"unknown --selftest option %s\n",argv[i]); return 2; }
        }
        return selftest(dir);
    }
    if(argc>=2&&!strcmp(argv[1],"--plant")){
        if(argc<6){ fprintf(stderr,"usage: g3match_spq --plant H seed X0.txt T.txt p1 p2 ...\n"); return 1; }
        int64_t H=atoll(argv[2]); srs^=(uint64_t)atoll(argv[3]);
        int npl=argc-6; uint32_t pl[32]; tg_ctx_t ctx[32];
        if(npl<1||npl>32){ fprintf(stderr,"--plant takes 1 to 32 primes\n"); return 2; }
        for(int i=0;i<npl;i++){ long long v;
            if(!parse_num("--plant",argv[6+i],2,127,&v)||!is_prime_u32((uint32_t)v)){ fprintf(stderr,"--plant: the primes must be primes <= 127\n"); return 2; }
            pl[i]=(uint32_t)v; tg_ctx_init(&ctx[i],pl[i]); }
        int64_t X[15];
        if(!plant_x0(X,H,pl,npl,ctx)){ fprintf(stderr,"plant failed\n"); return 1; }
        FILE*fx=fopen(argv[4],"w");
        for(int q=0;q<15;q++)fprintf(fx,"%lld%s",(long long)X[q],q<14?",":"\n"); fclose(fx);
        FILE*ft=fopen(argv[5],"w"); plant_target(ft,X,pl,npl,ctx); fclose(ft);
        fprintf(stderr,"planted X0 -> %s, target -> %s\n",argv[4],argv[5]);
        return 0;
    }
    const char*lpfile=NULL; long long height=-1;
    uint32_t pskip[16]; int npskip=0;
    int twist=0, estimate=0, threads=0, nowsym=0, norm_stages=-1, want_verbose=0;
    uint64_t jobs=1, jobid=0;
    double maxcnt=1e16;   /* PER-JOB candidate budget (scaled by --jobs); --force-crt bypasses */
    uint32_t fcrt[6]; int nfcrt=0; uint32_t fsieve=0;
    const char*opath=NULL;
    const char*cachedir=getenv("TMPDIR"); if(!cachedir||!*cachedir) cachedir="/tmp";

    int npos=0;
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--pskip")&&i+1<argc){ if((npskip=parse_primes("--pskip",argv[++i],pskip,16,SPQ_MAXP))<0) return 2; }
        else if(!strcmp(argv[i],"--twist")) twist=1;
        else if(!strcmp(argv[i],"--E")&&i+1<argc){
            int rc=ell_parse(&gE,argv[++i]);
            if(rc==-1){ fprintf(stderr,"error: --E expects 'a1,a2,a3,a4,a6' (e.g. --E '[0,-1,1,-10,-20]' for 11a1)\n"); return 2; }
            if(rc==-2){ fprintf(stderr,"error: --E coefficients must satisfy |a_i| <= 10^5 (pass a minimal model)\n"); return 2; }
            if(rc==-3){ fprintf(stderr,"error: --E model has discriminant 0 (a singular cubic, not an elliptic curve)\n"); return 2; }
            g_fixE=1; }
        else if(!strcmp(argv[i],"--threads")&&i+1<argc){ long long v; if(!parse_num("--threads",argv[++i],1,65536,&v)) return 2; threads=(int)v; }
        else if(!strcmp(argv[i],"--jobs")&&i+1<argc){ long long v; if(!parse_num("--jobs",argv[++i],1,LLONG_MAX,&v)) return 2; jobs=(unsigned long long)v; }
        else if(!strcmp(argv[i],"--maxcnt")&&i+1<argc){ char*end; maxcnt=strtod(argv[++i],&end);
            if(end==argv[i]||*end||!(maxcnt>0)){ fprintf(stderr,"error: --maxcnt: '%s' is not a positive number\n",argv[i]); return 2; } }
        else if(!strcmp(argv[i],"--jobid")&&i+1<argc){ long long v; if(!parse_num("--jobid",argv[++i],0,LLONG_MAX,&v)) return 2; jobid=(unsigned long long)v; }
        else if(!strcmp(argv[i],"--estimate")) estimate=1;
        else if(!strcmp(argv[i],"--nowsym")) nowsym=1;   /* validation: full stream (closure tests) */
        else if(!strcmp(argv[i],"--nohw")){ search_nohw=1; isoclass_nohw=1; }  /* A/B: exact-only battery + census */
        else if(!strcmp(argv[i],"--verbose")||!strcmp(argv[i],"-v")) want_verbose=1;
        else if(!strcmp(argv[i],"--norm-stages")&&i+1<argc){ long long v; if(!parse_num("--norm-stages",argv[++i],0,3,&v)) return 2; norm_stages=(int)v; }
        else if(!strcmp(argv[i],"--cache-dir")&&i+1<argc) cachedir=argv[++i];
        else if(!strcmp(argv[i],"--force-crt")&&i+1<argc){ if((nfcrt=parse_primes("--force-crt",argv[++i],fcrt,3,SPQ_MAXP))<0) return 2; }
        else if(!strcmp(argv[i],"--force-sieve")&&i+1<argc){ long long v; if(!parse_num("--force-sieve",argv[++i],2,5,&v)||v==4){
            fprintf(stderr,"error: --force-sieve takes 2, 3 or 5\n"); return 2; } fsieve=(uint32_t)v; }
        else if(!strcmp(argv[i],"--bad")&&i+1<argc){       /* conductor primes of A: disc must vanish (COND filter, = search.c -B) */
            if((NBAD=parse_primes("--bad",argv[++i],BADP,8,SPQ_MAXBADP))<0) return 2; }
        else if((!strcmp(argv[i],"-o")||!strcmp(argv[i],"--out"))&&i+1<argc) opath=argv[++i]; /* candidates -> file (else stdout) */
        else if(argv[i][0]=='-'&&argv[i][1]=='-'){ fprintf(stderr,"unknown option %s\n",argv[i]); usage(); return 2; }
        else if(npos==0){ lpfile=argv[i]; npos++; }
        else if(npos==1){ if(!parse_num("<height>",argv[i],1,63,&height)) return 2; npos++; }
        else { fprintf(stderr,"unexpected argument %s\n",argv[i]); usage(); return 2; }
    }
    if(!lpfile||height<1){ usage(); return 2; }
    g3_diag=want_verbose;   /* default terse (g3match_hyp-like); --verbose restores
                               the planner ranking, census chatter, and per-prime
                               battery/NSIEVE/COND/HW stats */
    if(jobs==0) jobs=1;
    if(jobid>=jobs){ fprintf(stderr,"--jobid %llu out of [0,%llu): taken mod --jobs -> job %llu\n",
        (unsigned long long)jobid,(unsigned long long)jobs,(unsigned long long)(jobid%jobs)); }
    jobid%=jobs;
    if(threads>0) omp_set_num_threads(threads);
    int nthreads=omp_get_max_threads();

    /* ---- parse lpoly-file ---- */
    FILE*f=fopen(lpfile,"r");
    if(!f){ fprintf(stderr,"cannot open %s\n",lpfile); return 1; }
    char line[1024]; int lineno=0;
    while(fgets(line,sizeof line,f)){
        lineno++;
        size_t len=strlen(line);
        if(len==sizeof line-1&&line[len-1]!='\n'){ fprintf(stderr,"error: %s:%d: line too long\n",lpfile,lineno); return 1; }
        const char*s=line; while(*s&&isspace((unsigned char)*s))s++;
        if(*s=='#'||!*s) continue;
        long long v[4]; int n=parse_ints(line,v);
        if(n!=2&&n!=3){ fprintf(stderr,"error: %s:%d: expected 'p,a1,a2' or 'p,a1': %s",lpfile,lineno,line); return 1; }
        if(v[0]<2||v[0]>SPQ_MAXP||!is_prime_u32((uint32_t)v[0])){
            fprintf(stderr,"error: %s:%d: p=%lld is not a prime <= %d\n",lpfile,lineno,v[0],SPQ_MAXP); return 1; }
        for(int j=0;j<NSURF;j++) if(SURF[j].p==(uint32_t)v[0]){
            fprintf(stderr,"error: %s:%d: a second line for p=%lld\n",lpfile,lineno,v[0]); return 1; }
        if(NSURF>=MAXSURF){ fprintf(stderr,"too many primes (>%d)\n",MAXSURF); return 1; }
        surf_t*S=&SURF[NSURF++];
        S->p=(uint32_t)v[0]; S->a1=v[1];
        S->is_pair=(n<3); S->a2=(n>=3)?v[2]:0;
        S->skipped=is_pskip(S->p,pskip,npskip);
        S->b1f=ELL_B1FREE;
        if(g_fixE&&!S->skipped){
            int ap;
            if(!ell_ap(&gE,S->p,&ap)){
                fprintf(stderr,"--E: the base is singular mod %u -- every realizing cover is bad at %u; "
                        "skipping the prime (as --pskip %u)\n",S->p,S->p,S->p);
                S->skipped=1;
            } else S->b1f=-ap;
        }
    }
    fclose(f);
    if(!NSURF){ fprintf(stderr,"no usable lines in %s\n",lpfile); return 1; }

    int ntri=0,npair=0,nskip=0;
    for(int i=0;i<NSURF;i++){ if(SURF[i].skipped)nskip++; else if(SURF[i].is_pair)npair++; else ntri++; }
    fprintf(stderr,"lpoly-file %s: %d triples, %d pairs, %d skipped; height<=%lld; threads=%d; jobs=%llu/%llu; twist=%d\n",
        lpfile,ntri,npair,nskip,height,nthreads,(unsigned long long)jobid,(unsigned long long)jobs,twist);
    if(NBAD){ fprintf(stderr,"bad primes (disc must vanish, COND filter):");
        for(int i=0;i<NBAD;i++)fprintf(stderr," %u",BADP[i]); fprintf(stderr,"\n"); }

    /* ---- build engine target (heap: target_t is ~25 MB, too big for the stack) ---- */
    target_t*T=malloc(sizeof(target_t)); if(!T){ fprintf(stderr,"oom\n"); return 1; }
    build_target(T,twist);

    /* ---- available CRT primes: full triples, present & not skipped, <=127 ---- */
    uint32_t avail[64]; int navail=0;
    for(int i=0;i<NSURF;i++) if(!SURF[i].skipped&&!SURF[i].is_pair&&SURF[i].p<=127){
        int dup=0; for(int j=0;j<navail;j++) if(avail[j]==SURF[i].p)dup=1;
        if(!dup) avail[navail++]=SURF[i].p;
    }
    /* sort ascending */
    for(int i=0;i<navail;i++)for(int j=i+1;j<navail;j++) if(avail[j]<avail[i]){ uint32_t t=avail[i];avail[i]=avail[j];avail[j]=t; }

    config_t cfgs[256]; int ncfg=0;
    ncfg=crt_candidates(avail,navail,(uint32_t)height,cfgs,256);
    if(fsieve){   /* a forced sieve prime needs its full local factor, and is not a CRT prime */
        tg_prime_t*Qs=tg_get(T,fsieve,0);
        if(!Qs||Qs->n123<=0){ fprintf(stderr,"error: --force-sieve %u: %s has no full local factor at p=%u (or it is skipped)\n",fsieve,lpfile,fsieve); return 2; }
        int m=0;
        for(int i=0;i<ncfg;i++){ int has=0; for(int j=0;j<cfgs[i].ncrt;j++) if(cfgs[i].crt[j]==fsieve) has=1; if(!has) cfgs[m++]=cfgs[i]; }
        ncfg=m;
    }
    if(nfcrt){    /* a forced CRT set must be one of the feasible configurations (smallest first, outer last) */
        for(int i=0;i<nfcrt;i++)for(int j=i+1;j<nfcrt;j++) if(fcrt[j]<fcrt[i]){ uint32_t t=fcrt[i];fcrt[i]=fcrt[j];fcrt[j]=t; }
        int k=-1;
        for(int i=0;i<ncfg&&k<0;i++){ if(cfgs[i].ncrt!=nfcrt) continue;
            int eq=1; for(int j=0;j<nfcrt;j++) if(cfgs[i].crt[j]!=fcrt[j]) eq=0; if(eq) k=i; }
        if(k<0){
            fprintf(stderr,"error: --force-crt: not a feasible CRT set for height %lld: its primes need full local factors (not\n"
                "skipped), any primes but the largest must be from {3,5}%s, and the product must be in [%lld,127].\n",
                height,fsieve?" (and not the --force-sieve prime)":"",2*height+1);
            return 2;
        }
        cfgs[0]=cfgs[k]; ncfg=1;
    }
    /* --jobs J > 1: job i takes the (rep, unit) pairs of the outer prime's stream with index
     * = i mod J, so the jobs must share the CRT primes and the outer representatives.  The
     * planner chooses by timing, and an enumeration of the representatives by thread order,
     * so both must be fixed beforehand: --force-crt, and the representatives in the cache. */
    if(jobs>1){
        if(!nfcrt){ fprintf(stderr,"error: --jobs %llu needs --force-crt: the split depends on the CRT primes, which the planner\n"
            "chooses by timing, so every job must be given the same ones.\n",(unsigned long long)jobs); return 2; }
        uint32_t op=cfgs[0].crt[cfgs[0].ncrt-1];
        int64_t a1,a2; int isp; surf_of(op,&a1,&a2,&isp);
        char esuf[32]; cf_suffix(esuf,sizeof esuf,op);
        char f1[700],f2[700]; f2[0]=0;
        if(op==3) snprintf(f1,sizeof f1,"%s/g3match_p3_a%lld_b%lld_t%d%s.p3reps",cachedir,(long long)a1,(long long)a2,twist,esuf);
        else { snprintf(f1,sizeof f1,"%s/g3match_p%u_a%lld_b%lld_t%d%s.reps",cachedir,op,(long long)a1,(long long)a2,twist,esuf);
               snprintf(f2,sizeof f2,"%s/g3match_p%u_a%lld_b%lld_t%d%s.meta",cachedir,op,(long long)a1,(long long)a2,twist,esuf); }
        if(access(f1,R_OK)||(f2[0]&&access(f2,R_OK))){
            fprintf(stderr,"error: --jobs %llu: the class representatives at the outer CRT prime %u are not in %s.  The split\n"
                "depends on them, and an enumeration may choose others, so build them first by the same command with\n"
                "--jobs 1 --estimate, and give every job that cache directory (or a copy of it).\n",
                (unsigned long long)jobs,op,cachedir);
            return 2;
        }
        g_jobs_outer=op;
    }

    if(!ncfg){
        fprintf(stderr,"INFEASIBLE: no CRT prime(s) with product in [%lld,127] from available {",2*height+1);
        for(int i=0;i<navail;i++) fprintf(stderr,"%u%s",avail[i],i+1<navail?",":"");
        fprintf(stderr,"}.  Need a (non-skipped) triple prime p>=%lld, or a small-prime product reaching it.\n",2*height+1);
        return 1;
    }

    fprintf(stderr,"planner: %d feasible CRT config(s) for height<=%lld (need modulus>=%lld)%s\n",
        ncfg,height,2*height+1,g3_diag?":":"");
    if(g3_diag) for(int i=0;i<ncfg;i++){
        fprintf(stderr,"  [%d] CRT={",i);
        for(int j=0;j<cfgs[i].ncrt;j++) fprintf(stderr,"%u%s",cfgs[i].crt[j],j+1<cfgs[i].ncrt?",":"");
        uint32_t outer=cfgs[i].crt[cfgs[i].ncrt-1]; /* largest = wsym outer */
        fprintf(stderr,"} modulus=%llu  wsym-outer=%u\n",(unsigned long long)cfgs[i].modulus,outer);
    }
    /* ---- calibrate (C,alpha) from the cheapest few available primes ---- */
    /* calibrate on the SMALLEST available primes (cheapest to enumerate); the fit
     * extrapolates compat_forms to larger primes so we never enumerate a big prime
     * just to plan. */
    int calp[3]; int ncal=0;
    /* with --force-crt there is exactly one config, so no ranking is needed: calibrate
     * on the FORCED primes only (build_run enumerates them anyway) rather than the 3
     * smallest available -- avoids a wasted isoclass enumeration of an unused prime. */
    if(nfcrt){ for(int j=0;j<cfgs[0].ncrt&&ncal<3;j++) calp[ncal++]=cfgs[0].crt[j]; }
    else for(int i=0;i<navail&&ncal<3;i++) calp[ncal++]=avail[i];
    if(g3_diag){
        fprintf(stderr,"planner: calibrating compat_forms(p)=C*p^alpha from p in {");
        for(int i=0;i<ncal;i++) fprintf(stderr,"%u%s",calp[i],i+1<ncal?",":"");
        fprintf(stderr,"} ...\n");
    }
    double sx=0,sy=0,sxx=0,sxy=0; int nfit=0;
    for(int i=0;i<ncal;i++){
        double cf=cf_enumerate(calp[i],twist,nthreads,cachedir,NULL);
        if(cf>0){ double x=log((double)calp[i]),y=log(cf); sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;nfit++; }
    }
    double alpha=13.4,C=0.045;   /* defaults if calibration is degenerate */
    if(nfit>=2){ alpha=(nfit*sxy-sx*sy)/(nfit*sxx-sx*sx); C=exp((sy-alpha*sx)/nfit); }
    if(g3_diag) fprintf(stderr,"planner: compat_forms(p) ~ %.4g * p^%.3f\n",C,alpha);

    /* compat_forms: measured if known, else the fit */
    #define CFV(p) (CF_HAVE[p]?CF[p]:C*pow((double)(p),alpha))

    /* ---- model_count per config (= prod compat_forms / 48) ---- */
    typedef struct { int idx; double models; int exact; double cyc; int benched; double time; } rank_t;
    rank_t rk[256];
    for(int i=0;i<ncfg;i++){
        double prod=1; int exact=1;
        for(int j=0;j<cfgs[i].ncrt;j++){ uint32_t p=cfgs[i].crt[j]; prod*=CFV(p); if(!CF_HAVE[p])exact=0; }
        rk[i].idx=i; rk[i].models=prod/48.0; rk[i].exact=exact; rk[i].cyc=0; rk[i].benched=0; rk[i].time=0;
    }
    for(int i=0;i<ncfg;i++)for(int j=i+1;j<ncfg;j++) if(rk[j].models<rk[i].models){ rank_t t=rk[i];rk[i]=rk[j];rk[j]=t; }

    /* ---- cyc/model per config: MEASURE the cheap (cached-prime) configs, use a
     * sieve-status constant for the rest.  Rank by est wall = models * cyc. ---- */
    /* default cyc/model priors when a config is not probed.  Recalibrated
     * 2026-07-07 against measured full runs (the old C_bd=8000 predated the
     * batched HW battery stage, which made battery-direct tails ~7x cheaper):
     * 1274_1 h=6 battery-direct {3,5} measured ~1100-1640 cyc/model end-to-end,
     * sieve+HW configs 44-194.  The priors only affect config RANKING and the
     * printed est_time -- never completeness. */
    double C_sieve=100,C_bd=1500;
    int nbench=0;
    /* if the min-models config is EXACT (all its primes were enumerated) and its
     * models lead exceeds the widest cyc/model spread ever measured across
     * configs (44..1640 => 40x, kept as an explicit safety constant independent
     * of the ranking priors), no timing outcome can flip the ranking -- skip the
     * probes (each one pays a build_run + a 1-thread bench scan, ~19 s of the
     * 1012_0 warm setup; the choice is perf-only, completeness never depends
     * on it). */
    int skip_bench = ncfg>1 && rk[0].exact && rk[0].models*40.0 < rk[1].models;
    if(g3_diag){
        if(skip_bench)
            fprintf(stderr,"planner: leader's models lead > cyc spread (%.0fx) -- skipping timing probes\n",C_bd/C_sieve);
        else
            fprintf(stderr,"planner: timing cheap configs (1-thread cyc/model) ...\n");
    }
    /* when probing at all, 2 probes suffice: the ranking decision is leader vs
     * runner-up (5 was pre-skip-rule; each probe pays a full build_run + a
     * 1-thread bench scan -- the dominant single-threaded setup stretch). */
    for(int r=0;!skip_bench&&r<ncfg&&nbench<2;r++){
        config_t*c=&cfgs[rk[r].idx];
        int cheap=1; for(int j=0;j<c->ncrt;j++) if(!CF_HAVE[c->crt[j]]&&c->crt[j]>7) cheap=0;
        /* don't bench configs with a large inner level: build_inner(5) is ~1e8
         * forms (~8GB) and inner-5 configs rank terribly anyway -- estimate their
         * cyc via the sieve-status constant instead.  (inners = crt[0..ncrt-2]) */
        for(int j=0;j<c->ncrt-1;j++) if(c->crt[j]>3) cheap=0;
        if(!cheap) continue;
        run_t Rb; field_t Fb; int ub[16],nub;
        if(build_run(c,T,twist,nthreads,cachedir,fsieve,norm_stages,&Rb,&Fb,ub,&nub,0)!=0){ run_free(&Rb); continue; }
        wsym_t wb; wsym_init(&wb,c->crt[c->ncrt-1],&Fb); orbit_wsym=&wb; orbit_lhalf=1;
        double tns; double cyc=bench_cyc(&Rb,&Fb,c->crt[c->ncrt-1],nthreads,&tns);
        orbit_wsym=NULL; orbit_lhalf=0;
        wsym_free(&wb); run_free(&Rb);   /* before the next probe and the final build */
        if(cyc>0){ rk[r].cyc=cyc; rk[r].benched=1; nbench++;
            if(has_sieve_for(c,T,fsieve)) C_sieve=cyc; else C_bd=cyc; }
    }
    for(int r=0;r<ncfg;r++){
        config_t*c=&cfgs[rk[r].idx];
        if(!rk[r].benched) rk[r].cyc=has_sieve_for(c,T,fsieve)?C_sieve:C_bd;
        rk[r].time=rk[r].models*rk[r].cyc;
    }
    for(int i=0;i<ncfg;i++)for(int j=i+1;j<ncfg;j++) if(rk[j].time<rk[i].time){ rank_t t=rk[i];rk[i]=rk[j];rk[j]=t; }

    if(g3_diag) fprintf(stderr,"planner: ranked by est wall (time = models*cyc/model; cyc 'm'=measured 'e'=est):\n");
    int show=g3_diag?(ncfg<10?ncfg:10):0;
    for(int r=0;r<show;r++){
        config_t*c=&cfgs[rk[r].idx];
        fprintf(stderr,"  %s #%d CRT={",r==0?"->":"  ",r);
        for(int j=0;j<c->ncrt;j++) fprintf(stderr,"%u%s",c->crt[j],j+1<c->ncrt?",":"");
        fprintf(stderr,"} models%s%.2e cyc%s%.0f sieve=%d time~%.2e\n",
            rk[r].exact?"=":"~",rk[r].models,rk[r].benched?"=":"~",rk[r].cyc,
            has_sieve_for(c,T,fsieve),rk[r].time);
    }
    config_t*best=&cfgs[rk[0].idx];
    double best_models=rk[0].models;
    fprintf(stderr,"planner: CHOSEN CRT={");
    for(int j=0;j<best->ncrt;j++) fprintf(stderr,"%u%s",best->crt[j],j+1<best->ncrt?",":"");
    fprintf(stderr,"} modulus=%llu wsym-outer=%u est_models=%.3e est_cyc/model=%.0f est_time~%.2e\n",
        (unsigned long long)best->modulus,best->crt[best->ncrt-1],best_models,rk[0].cyc,rk[0].time);

    /* Per-job candidate budget (2026-07-14, g2 parity): refuse an AUTO-planned config whose
     * per-job share exceeds --maxcnt (default 1e16) -- scaled by --jobs, so a 1-of-J job of a
     * deliberately deep campaign runs without overrides while a lone accidental over-deep
     * command is refused.  --force-crt (the pinned generator set) bypasses, matching --primes
     * in the other three tools. */
    if(!nfcrt && best_models > maxcnt*(double)jobs){
        fprintf(stderr,"Error: est_models %.3e exceeds the per-job candidate budget (%.3g x %llu jobs).\n"
                       "Lower the height, raise --maxcnt or --jobs, or pin --force-crt (an explicit commitment).\n",
                best_models,maxcnt,(unsigned long long)jobs);
        return 1;
    }

    /* ===================== build + run the chosen config ===================== */
    run_t R; field_t FP; int used[16],nused;
    int br=build_run(best,T,twist,nthreads,cachedir,fsieve,norm_stages,&R,&FP,used,&nused,1);
    if(br==-2){ fprintf(stderr,"FATAL: outer/inner/sieve reps unavailable -- aborting with exit 3 "
        "(reporting 0 candidates here would be UNSOUND: completeness uncertifiable)\n"); return 3; }
    if(br!=0) return 1;
    uint32_t outer=best->crt[best->ncrt-1];
    R.jobs=jobs; R.jobid=jobid;
    if(jobs>1){   /* the jobs of a split must agree on this line */
        uint64_t fp=1469598103934665603ull;
        for(uint64_t r=0;r<R.nout;r++) for(int q=0;q<15;q++){ fp^=R.outreps[r][q]; fp*=1099511628211ull; }
        fprintf(stderr,"jobs: CRT={");
        for(int j=0;j<best->ncrt;j++) fprintf(stderr,"%u%s",best->crt[j],j+1<best->ncrt?",":"");
        fprintf(stderr,"}, %llu representatives at p=%u, fingerprint %016llx (the same for every job of the split)\n",
            (unsigned long long)R.nout,outer,(unsigned long long)fp);
    }
    if(!nfcrt) R.maxcnt_job=(uint64_t)maxcnt;   /* exact-stream budget re-check (per job) */

    wsym_t WS;
    if(!nowsym){ wsym_init(&WS,outer,&FP); orbit_wsym=&WS; orbit_lhalf=1; }
    else fprintf(stderr,"search: --nowsym (W-symmetry disabled)\n");

    /* --estimate: dry run -- single-thread cyc/model, extrapolate ETA, no search */
    if(estimate){
        /* EXACT walked-stream size, not the planner's ideal /48 count (which
         * runs ~1.5x low: unit-level W-reduction + orbit stabilizers) */
        uint64_t*est_um=NULL;
        uint64_t est_all=run_stream_exact(&R,&FP,&est_um);
        uint64_t est_job=run_stream_job(&R,&FP,est_all,est_um);
        free(est_um);
        /* same exact-stream budget check as run_search: an --estimate must not
         * project an ETA for a run the real scan will refuse */
        if(R.maxcnt_job&&est_job>R.maxcnt_job){
            fprintf(stderr,"Error: exact stream %llu forms this job exceeds the per-job candidate budget %llu\n"
                           "(the full scan will refuse identically -- --estimate reports the refusal, not an ETA).\n"
                           "Lower the height, raise --maxcnt or --jobs, or pin --force-crt (an explicit commitment).\n",
                    (unsigned long long)est_job,(unsigned long long)R.maxcnt_job);
            return 1;
        }
        double full=(double)est_all;
        double tns; double cpm=bench_cyc(&R,&FP,outer,nthreads,&tns);
        if(cpm<=0){ fprintf(stderr,"--estimate: too few models to time reliably\n"); return 0; }
        double jobshare = (double)est_job;
        double eta = jobshare*tns/nthreads/1e9;          /* wall s on nthreads (linear) */
        fprintf(stderr,"--estimate: config CRT={");
        for(int j=0;j<best->ncrt;j++)fprintf(stderr,"%u%s",best->crt[j],j+1<best->ncrt?",":"");
        fprintf(stderr,"} models(total)=%.3e (exact stream; planner est %.3e ideal)",full,best_models);
        if(jobs>1)fprintf(stderr," models(job %llu/%llu)=%.3e",(unsigned long long)jobid,(unsigned long long)jobs,jobshare);
        fprintf(stderr,"\n--estimate: %.0f cyc/model, %.1f thread-ns/model\n",cpm,tns);
        fprintf(stderr,"--estimate: est wall = %.1f s (%.2f h) on %d threads%s (linear-scaling)\n",
            eta,eta/3600.0,nthreads,jobs>1?", this job":"");
        return 0;
    }

    /* Emit candidates INCREMENTALLY through the engine's hit callback, one
     * "<|disc|>:[c0,...,c14]" line each (the family format of g2match and
     * g3match_hyp), to -o <file> (append) or stdout.  Incremental (not
     * buffer-and-write-at-end) so a TIMEOUT still leaves the partial candidates on
     * disk (a timed-out run can still be verified).  Emitted forms are
     * battery-verified (N1,N2,N3 at every constraint prime + COND disc==0 at --bad
     * primes); residual singular-at-a-prime impostors (e.g. normalized-sieve
     * degenerate pass-throughs) are removed by the verification downstream
     * (pryms/recover.gp), NOT here. */
    (void)used;
    FILE*outf = opath ? fopen(opath,"a") : stdout;
    if(!outf){ fprintf(stderr,"cannot open output %s\n",opath); return 1; }
    if(opath) setvbuf(outf,NULL,_IOLBF,0);   /* line-buffer so a SIGTERM (timeout) still leaves
                                                every emitted candidate on disk (TIMEOUT partials) */
    R.outf=outf; R.tag="g3match"; R.hmax=height;
    fprintf(stderr,"Setup took %.3fs\n",snow()-t_main);
    double tw0=snow();
    run_search(&R,&FP);
    double wall=snow()-tw0;
    if(outf!=stdout) fclose(outf);
    if(R.pairs!=R.stream_job){
        fprintf(stderr,"Error: the scan walked %llu forms, not the predicted %llu; its candidates may be incomplete.\n",
            (unsigned long long)R.pairs,(unsigned long long)R.stream_job);
        return 1;
    }
    uint64_t emit=R.st.emitted;

    /* final summary: models, wall, cyc/model (rdtsc), thread-ns/model */
    double tns=R.pairs?wall*1e9*nthreads/(double)R.pairs:0;
    extern double g3_tsc_per_ns(void); double tpn=g3_tsc_per_ns();
    double cpm=tns*tpn;
    fprintf(stderr,"models=%llu  wall=%.3fs  cyc/model=%.1f  thread-ns/model=%.2f  (candidates=%llu)\n",
        (unsigned long long)R.pairs,wall,cpm,tns,(unsigned long long)emit);
    return 0;
}
double g3_tsc_per_ns(void){
    uint64_t t0=__rdtsc(); double w0=snow();
    volatile uint64_t x=0; while(snow()-w0<0.03) x++;
    uint64_t t1=__rdtsc(); double w1=snow(); (void)x;
    return (double)(t1-t0)/((w1-w0)*1e9);
}
