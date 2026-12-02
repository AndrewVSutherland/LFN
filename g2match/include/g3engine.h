/* g3engine.h - the CRT search engine (battery, NUMA bitmap replication,
 * run_search, build_inner) used by g3match_spq (originally extracted from the
 * retired low-level search.c driver).
 *
 * This is a FRAGMENT header: the including translation unit must have already
 * included pcount.c, qfrob.h, orbit.h, crt.h, g3target.h, n1dot.h, n2simd.h,
 * <sched.h>, <omp.h> and, with HAVE_LIBNUMA, <numa.h> (g3match_spq.c does).
 */
#ifndef G3ENGINE_H
#define G3ENGINE_H
#include "normsieve.h"   /* optional post-sieve normalized-bitmap filter (-SN) */
#include "spqhw.h"       /* 32-lane Hasse-Witt batch: the battery HW stage */
#include "spqfilt.h"     /* (c1,c2,c3)-mod-p admissible-set test for it */
/* ---- NUMA replication of the sieve bitmap ----
 * The bitmap (3.8GB at p_sv=5) is probed at random by every thread: on a
 * multi-node box a single copy caps the probe rate at one node's DRAM
 * bandwidth (measured: interleave alone bought 2.6x over single-node).
 * One replica per node, each thread probes its local copy (bind threads,
 * e.g. OMP_PROC_BIND=spread, for full effect). */
typedef struct { obm_t bm[8]; int nnodes; } obm_repl_t;
#ifndef HAVE_LIBNUMA   /* built without libnuma: one copy, which gives the same results */
static int obm_replicate(const obm_t*src,obm_repl_t*R){ (void)src; R->nnodes=0; return 0; }
static void obm_repl_free(obm_repl_t*R){ R->nnodes=0; }
static inline int g3_numa_node(void){ return -1; }
#else
static inline int g3_numa_node(void){ return numa_node_of_cpu(sched_getcpu()); }
static int obm_replicate(const obm_t*src,obm_repl_t*R){
    R->nnodes=0;
    if(numa_available()<0) return 0;
    int nn=numa_num_configured_nodes(); if(nn<=1) return 0; if(nn>8)nn=8;
    size_t sz=((src->nbits+63)/64)*sizeof(uint64_t);
    void*mem[8]={0}; int fail=0;
    for(int n=0;n<nn;n++){ mem[n]=numa_alloc_onnode(sz,n);
        if(!mem[n])fail=1; else madvise(mem[n],sz,MADV_HUGEPAGE); }
    if(fail){ for(int n=0;n<nn;n++)if(mem[n])numa_free(mem[n],sz); return 0; }
    /* parallel copy across all nodes at once (the 4x3.8GB serial memcpy was a
     * multi-second startup stall on multi-NUMA boxes) */
    uint64_t w=sz/sizeof(uint64_t);
    #pragma omp parallel for collapse(2) schedule(static)
    for(int n=0;n<nn;n++) for(uint64_t i=0;i<w;i++) ((uint64_t*)mem[n])[i]=src->bits[i];
    for(int n=0;n<nn;n++){ R->bm[n]=*src; R->bm[n].bits=mem[n]; }
    R->nnodes=nn; return 1;
}
static void obm_repl_free(obm_repl_t*R){
    for(int n=0;n<R->nnodes;n++) numa_free(R->bm[n].bits,((R->bm[n].nbits+63)/64)*sizeof(uint64_t));
    R->nnodes=0;
}
#endif

static double snow(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9; }
static uint64_t srs=0x6a09e667f3bcc909ull;
static uint64_t srnd(void){ srs^=srs<<13; srs^=srs>>7; srs^=srs<<17; return srs; }

/* ---------------- battery ----------------
 * Staged exact verification over EVERY target prime outside the CRT+sieve set,
 * ordered by q = p^n (cheapest field first): pass 1 = N1 at all p ascending,
 * pass 2 = N2 at all p, pass 3 = N3 at all p; early-out on the first failure.
 * Each stage tests against the precomputed allowed sets (n1ok / key12 /
 * key123) derived from the single-sign target file -- candidates that emit
 * have their FULL (N1,N2,N3) verified at every battery prime: no post-filter.
 * Each stage rejects a constant fraction, so the expensive tails almost
 * never run. */
#define BAT_MAX 256
#define N1D_MAXP 6000   /* up to here use the fast n1d dot-product kernel (M table
                           15*p^2*4 bytes ~ 2.2GB at p=6000, but per-form cost is
                           tiny -- good for the user's p<=5000 pair range).  Above
                           this the table would be prohibitive, so fall back to the
                           table-free (but ~p^2/form) n1_direct count. */
/* table-free #X(F_p): evaluate the quartic at every point of P^2(F_p), Horner in
 * y.  No precomputed M table -- for large-p pair primes (N1-only tail filters)
 * where n1d's table would be ~GB and the flow reaching them is tiny.  Uses QMON. */
static uint32_t n1_direct(const uint32_t g[15], uint32_t p){
    uint32_t cnt=0;
    for(uint32_t x=0;x<p;x++){                 /* z=1 affine: p^2 points */
        uint64_t xp[5]; xp[0]=1%p; for(int a=1;a<5;a++) xp[a]=xp[a-1]*x%p;
        uint64_t cy[5]={0,0,0,0,0};            /* coeff of y^b in f(x,y,1) */
        for(int i=0;i<15;i++){ if(!g[i])continue;
            cy[QMON[i][1]]=(cy[QMON[i][1]]+(uint64_t)g[i]*xp[QMON[i][0]])%p; }
        for(uint32_t y=0;y<p;y++){
            uint64_t v=cy[4];
            v=(v*y+cy[3])%p; v=(v*y+cy[2])%p; v=(v*y+cy[1])%p; v=(v*y+cy[0])%p;
            if(v==0) cnt++; }
    }
    for(uint32_t x=0;x<p;x++){                 /* z=0,y=1: p points [x:1:0] */
        uint64_t xp=1%p,v=0;
        for(int a=0;a<5;a++){ for(int i=0;i<15;i++) if(QMON[i][2]==0&&QMON[i][0]==a&&g[i])
                v=(v+(uint64_t)g[i]*xp)%p; if(a<4)xp=xp*x%p; }
        if(v==0) cnt++; }
    if(g[0]%p==0) cnt++;                        /* [1:0:0] */
    return cnt;
}
/* global n1d-table cache: the M table is identical for a given prime regardless
 * of config, and large-p tables are GB-scale + seconds to build -- so the planner
 * benching several configs (each building a battery) must not rebuild them.  The
 * struct copy shares the M pointer; cached tables are never freed (process-lived).
 * Single-threaded use only (battery_init runs during setup). */
#define N1D_CACHE_MAX 256
static struct { uint32_t p; n1d_t d; } g_n1d_cache[N1D_CACHE_MAX]; static int g_n1d_ncache=0;
static n1d_t n1d_cached(uint32_t p){
    for(int i=0;i<g_n1d_ncache;i++) if(g_n1d_cache[i].p==p) return g_n1d_cache[i].d;
    n1d_t d; n1d_init(&d,p);
    if(g_n1d_ncache<N1D_CACHE_MAX){ g_n1d_cache[g_n1d_ncache].p=p; g_n1d_cache[g_n1d_ncache].d=d; g_n1d_ncache++; }
    return d;
}
typedef struct {
    int nb; tg_ctx_t ctx[BAT_MAX]; const tg_prime_t*T[BAT_MAX];
    n1d_t n1d[BAT_MAX];           /* dot-product N1 kernel (p<=N1D_MAXP) */
    n2d_t n2d[BAT_MAX];           /* 32-wide N2 kernel (5<=p<=31, n23cap) */
    int has_n2d[BAT_MAX];
    int n23cap[BAT_MAX];          /* prime can run N2/N3 (full triples, p>2) */
    int direct[BAT_MAX];          /* p>N1D_MAXP: count via n1_direct (no M table) */
    int win[BAT_MAX];             /* N1 allowed-set as window [n1lo,n1hi] (large p) */
    int nbad; uint32_t badp[8]; uint64_t badpinv[8];   /* primes of bad reduction of A:
        X = glue(A,E) is bad wherever A is, so every integral model has disc == 0
        mod ell -- the strongest cheap filter (pass ~ 1/ell), stage 0 */
    /* HW (Hasse-Witt) stage: at every battery
     * prime 5 <= p <= 77 with full triples, live (non-degenerate-window) N1
     * survivors are batch-tested 32-wide -- (c1,c2,c3) = Lp mod p against the
     * admissible set -- BEFORE the ~15x-costlier exact N2 count. */
    int hwidx[BAT_MAX]; int nhw;  /* k -> dense HW index, -1 = no HW stage at k */
    spqfilt_t*hwf;                /* admissible (c1,c2,c3) mod p set per HW prime */
    spqhw_batch*hwproto;          /* per-prime batch prototypes (threads memcpy) */
} battery_t;
typedef struct {
    uint64_t in,bad[BAT_MAX],rej1[BAT_MAX],rej2[BAT_MAX],rej3[BAT_MAX],emitted;
    uint64_t in1[BAT_MAX],in2[BAT_MAX],in3[BAT_MAX];   /* entering each stage */
    uint64_t cyc1[BAT_MAX],cyc2[BAT_MAX],cyc3[BAT_MAX];/* rdtsc cycles per stage */
    uint64_t inH[BAT_MAX],rejH[BAT_MAX],cycH[BAT_MAX]; /* the batched HW stage */
    uint64_t rej0[8];                          /* stage-0 bad-reduction rejections */
    uint64_t bm5rej;                           /* second-bitmap (-S2) rejections */
    uint64_t nsrej, nsdeg;                      /* normalized-sieve (-SN) rejections;
                                                  degenerate forms passed through */
} batstat_t;

static int search_nohw=0;    /* --nohw: disable the batched HW battery stage
                                (A/B lever; the exact chain is then the whole
                                battery, as before 2026-07-05) */
static int g3_diag=1;        /* detailed diagnostics (battery stage table, NSIEVE/
                                COND/HW rows, planner ranking, census chatter).
                                Default ON so the validation harnesses keep full
                                output; g3match_spq's search path sets 0 unless
                                --verbose, making the default output match
                                g3match_hyp's terseness. Summary lines every
                                consumer parses (Setup took / TOTAL / phase
                                cycles / models=) are never gated. */
static void battery_init(battery_t*B,const target_t*T,const int*used,int nused,
                         const uint32_t*badp,int nbad){
    B->nb=0;
    B->nbad=nbad<8?nbad:8;
    for(int k=0;k<B->nbad;k++){ B->badp[k]=badp[k]; B->badpinv[k]=b32_minv2(badp[k]); }
    /* battery stage order: p <= 3 first (ultra-cheap N1 rejects), then the
     * HW-eligible primes 11 <= p <= 77 ascending, then everything else
     * ascending (5, 7, pairs, p > 77).  Pre-HW the order was purely
     * ascending ("cheapest field first"); with the batched Lp-mod-p stage a
     * mid-size prime is BOTH stronger and cheaper per entrant than the exact
     * N2 chain at 5/7 -- p=5's 3-wide degenerate window leaks ~half its
     * N1-passers (measured 49% on 1274_1) and its admissible mod-p set is
     * all of ~p/p^3, while p in [11,31] leaks 13-20% and passes ~1/p^2 at
     * ~2k ticks.  The battery verdict is an AND over primes, so stage order
     * affects cost only, never the outcome (--nohw keeps pure ascending). */
    const tg_prime_t*orda[256]; int no=0;
    for(int i=0;i<T->np;i++) orda[no++]=&T->P[i];
    for(int i=0;i<no;i++)for(int j=i+1;j<no;j++) if(orda[j]->p<orda[i]->p){
        const tg_prime_t*t=orda[i];orda[i]=orda[j];orda[j]=t; }
    const tg_prime_t*ord[256]; int nord=0;
    for(int i=0;i<no;i++) if(orda[i]->p<5) ord[nord++]=orda[i];
    if(SPQF_SIMD_OK&&!search_nohw)
        for(int i=0;i<no;i++) if(orda[i]->p>=11&&orda[i]->p<=SPQF_MAXP&&orda[i]->nfull>0)
            ord[nord++]=orda[i];
    for(int i=0;i<no;i++){ int placed=0;
        for(int j=0;j<nord;j++) if(ord[j]==orda[i]) placed=1;
        if(!placed) ord[nord++]=orda[i]; }
    /* Slot assignment + light fields serially; the heavy per-prime table
     * builds (n1d M-matrix, pcd Fp^3 tables, u16 tables, n2d) run OpenMP-
     * parallel over slots -- they are pure per-struct fills (verified: no
     * globals, no internal omp), and the serial loop was a measured ~4.5 s
     * single-threaded stretch of every setup (~160 primes).  The n1d cache
     * is single-threaded-only, so hits are taken serially here and fresh
     * builds are installed into it in a serial post-pass. */
    int fresh_n1d[BAT_MAX];
    for(int i=0;i<no;i++){
        uint32_t p=ord[i]->p; int isused=0;
        for(int j=0;j<nused;j++) if(used[j]==(int)p) isused=1;
        if(isused) continue;
        if(B->nb>=BAT_MAX) break;
        int k=B->nb++;
        B->T[k]=ord[i];
        /* p=2 stays N1-only: a conic-square residue (hyperelliptic reduction)
         * has the CONIC's F_4/F_8 counts, so N2/N3 set-tests would falsely
         * reject true candidates (N1=3 always lands in the allowed window) */
        B->n23cap[k]=(ord[i]->nfull>0&&p>=3);
        B->direct[k]=(p>N1D_MAXP);          /* table-free count for very large p */
        B->win[k]=(ord[i]->n1hi>=512);      /* n1ok[512] can't hold N1 ~ p */
        memset(&B->ctx[k],0,sizeof B->ctx[k]);
        B->ctx[k].p=p; field_init(&B->ctx[k].F,p); B->ctx[k].pinv=b32_minv2(p);
        fresh_n1d[k]=0;
        if(!B->direct[k]){   /* N1 dot-product kernel (p<=N1D_MAXP): cache hit now, else build in parallel below */
            int hit=0;
            for(int c=0;c<g_n1d_ncache;c++) if(g_n1d_cache[c].p==p){ B->n1d[k]=g_n1d_cache[c].d; hit=1; break; }
            if(!hit) fresh_n1d[k]=1;
        }
        B->has_n2d[k]=(p>=5&&B->n23cap[k]&&p<=31);
    }
    #pragma omp parallel for schedule(dynamic,1)
    for(int k=0;k<B->nb;k++){
        uint32_t p=B->ctx[k].p;
        if(fresh_n1d[k]) n1d_init(&B->n1d[k],p);
        /* N2/N3-capable p>=5 additionally need the u16 tables + Fp^3 tables
         * (p=3 uses the exact g3_n2_p3/g3_n3_p3 instead); 5<=p<=31 also get
         * the 32-wide N2 kernel (fed the free point from n1d_count_pt) */
        if(p>=5&&B->n23cap[k]){ pcd_init(&B->ctx[k].pd,p,1);
                                prime_data_u16_init(&B->ctx[k].qd,p);
                                if(B->has_n2d[k]) n2d_init(&B->n2d[k],p); }
    }
    for(int k=0;k<B->nb;k++)   /* serial: install fresh n1d builds into the shared cache */
        if(fresh_n1d[k]&&g_n1d_ncache<N1D_CACHE_MAX){
            g_n1d_cache[g_n1d_ncache].p=B->ctx[k].p; g_n1d_cache[g_n1d_ncache].d=B->n1d[k]; g_n1d_ncache++; }
    /* HW stage setup: mark eligible primes, build the admissible mod-p sets
     * (reductions of the expanded cover triples) and the per-prime batch
     * prototypes.  Single-threaded (spqhw_build_tables runs inside the first
     * init); scan threads memcpy the prototypes.  noscalar: an unnormalizable
     * lane comes back ok=0 and falls through to the exact chain. */
    B->nhw=0;
    for(int k=0;k<B->nb;k++){ B->hwidx[k]=-1;
        if(SPQF_SIMD_OK&&!search_nohw&&B->n23cap[k]&&spqf_eligible(B->ctx[k].p)) B->hwidx[k]=B->nhw++; }
    B->hwf=NULL; B->hwproto=NULL;
    if(B->nhw){
        B->hwf=malloc(sizeof(spqfilt_t)*B->nhw);
        B->hwproto=aligned_alloc(64,sizeof(spqhw_batch)*B->nhw);
        for(int k=0;k<B->nb;k++){ int i=B->hwidx[k]; if(i<0)continue;
            spqf_init(&B->hwf[i],B->ctx[k].p);
            for(int j=0;j<B->T[k]->ntr;j++) if(B->T[k]->tr[j].full)
                spqf_add(&B->hwf[i],B->T[k]->tr[j].a1,B->T[k]->tr[j].a2,B->T[k]->tr[j].a3);
            spqf_seal(&B->hwf[i]);
            spqhw_batch_init(&B->hwproto[i],B->ctx[k].p);
            B->hwproto[i].noscalar=1;
        }
    }
}
/* release what battery_init allocated, except the n1d tables: those are shared through
 * g_n1d_cache (a fresh one is installed there) and live until exit */
static void battery_free(battery_t*B){
    for(int k=0;k<B->nb;k++) if(B->ctx[k].p>=5&&B->n23cap[k]){
        pcd_free(&B->ctx[k].pd); prime_data_u16_free(&B->ctx[k].qd);
        if(B->has_n2d[k]) n2d_free(&B->n2d[k]); }
    free(B->hwf); free(B->hwproto); free(B);
}
/* Staged check, split per stage so the HW stage can pause a candidate at a
 * prime (32-lane parking) and resume it after the batch verdict.
 * Stage order is MEASURED-optimal (greedy min cost/rejection), not naive-q:
 * the full (N1,HW,N2,N3) chain at each prime ascending.  Measured on 561/rep0:
 * single-sign N1 windows (~4 sqrt p wide vs trace SD ~sqrt p) pass 75-95%
 * and pcount_N1 cost GROWS with p, while (N1,N2)@13 passes 2.6% and
 * N3@13 rejects 97% of what remains -- the chain at the smallest prime
 * collapses the flow to ~1e-5 before anything expensive runs (naive-q
 * N1-all-first measured 4x slower end-to-end). */
/* stage 1 at prime k: reduce f, count N1 (pt = a rational point for the N2
 * kernel), test the allowed set/window.  Returns 0 on reject; else 1 with
 * *live_out = "run the exact pair tests" (N2/N3-capable AND outside the
 * degenerate-ambiguity window). */
static inline int battery_stage1(const battery_t*B,batstat_t*S,int k,const int64_t f[15],
                                 uint32_t g[15],uint32_t pt[3],long long*n1_out,int*live_out){
    uint32_t p=B->ctx[k].p;
    uint64_t t0=__rdtsc(); S->in1[k]++;
    for(int q=0;q<15;q++){ int64_t x=f[q]%(int64_t)p; if(x<0)x+=p; g[q]=(uint32_t)x; }
    long long n1=B->direct[k]?(long long)n1_direct(g,p)
                             :(long long)n1d_count_pt(g,&B->n1d[k],pt);
    int ok=B->win[k]?(n1>=B->T[k]->n1lo&&n1<=B->T[k]->n1hi)
                    :(n1>=0&&n1<512&&B->T[k]->n1ok[n1]);
    S->cyc1[k]+=__rdtsc()-t0;
    if(!ok){
        /* plain reject: NO discriminants in the hot path (A.V.S.).  Safe:
         * a true curve with bad E-reduction here has a1 in {c1-1,c1,c1+1},
         * always inside the allowed Weil window, so it cannot fail N1. */
        S->rej1[k]++; return 0;
    }
    /* degenerate-ambiguity window: if N1 is within 1 of p+1+c1, the curve
     * may have bad E-reduction here (nodal/cuspidal residue) with
     * degenerate (a1,a2) -- N2/N3 pair checks (and the HW stage, whose
     * Cartier-Manin matrix presumes a smooth model) do not apply */
    *live_out=B->n23cap[k]&&
             !(n1>=(long long)p+1+B->T[k]->c1deg-1 &&
               n1<=(long long)p+1+B->T[k]->c1deg+1);
    *n1_out=n1;
    return 1;
}
/* stages 2+3 at prime k on a stage-1 LIVE survivor: exact N2 then N3 set tests */
static inline int battery_stage23(const battery_t*B,batstat_t*S,int k,const uint32_t g[15],
                                  uint32_t pt[3],long long n1){
    const tg_ctx_t*C=&B->ctx[k]; uint32_t p=C->p;
    uint64_t t0=__rdtsc(); S->in2[k]++;
    long long n2=-1;
    if(p==3) n2=(long long)g3_n2_p3(g);
    else if(B->has_n2d[k]) n2=pcount_N2_simd16(g,&B->n2d[k],pt);
    if(n2<0){ uint16_t fc[15]; for(int q=0;q<15;q++)fc[q]=(uint16_t)g[q];
              n2=(long long)count_quartic_fp2_u16(fc,(prime_data_u16_t*)&C->qd); }
    int ok=tg_in(B->T[k]->key12,B->T[k]->n12,((uint64_t)n1<<24)|(uint64_t)n2);
    S->cyc2[k]+=__rdtsc()-t0;
    if(!ok){ S->rej2[k]++; return 0; }
    t0=__rdtsc(); S->in3[k]++;
    long long n3=(p==3)?(long long)g3_n3_p3(g,&C->F)
                       :(long long)pcount_N3_simd(g,(pcd_t*)&C->pd);
    ok=tg_in(B->T[k]->key123,B->T[k]->n123,
        ((uint64_t)n1<<44)|((uint64_t)n2<<22)|(uint64_t)n3);
    S->cyc3[k]+=__rdtsc()-t0;
    if(!ok){ S->rej3[k]++; return 0; }
    return 1;
}
/* final step (optional, --bad): the integer discriminant must be divisible by
 * the target conductor -- checked as disc == 0 mod ell via b32, only on the
 * tiny emit flow (A.V.S.: no disc computations before this point) */
static inline int battery_cond(const battery_t*B,batstat_t*S,const int64_t f[15]){
    for(int k=0;k<B->nbad;k++){
        uint32_t l=B->badp[k]; long lf2[15];
        for(int q=0;q<15;q++){ int64_t x=f[q]%(int64_t)l; if(x<0)x+=l; lf2[q]=(long)x; }
        if(b32_plane_quartic_discriminant_nonzero(lf2,l,B->badpinv[k])){ S->rej0[k]++; return 0; }
    }
    return 1;
}

/* ---------------- survivor callback ---------------- */
/* per-(thread x HW-prime) parking lot: LIVE stage-1 survivors wait here until
 * 32 have accumulated, then one spqhw_batch_flush decides them all */
typedef struct {
    int n;
    int64_t f[SPQHW_B][15];
    uint32_t g[SPQHW_B][15];
    uint32_t pt[SPQHW_B][3];
    long long n1[SPQHW_B];
} hwpark_t;
typedef struct {
    const battery_t*B; batstat_t st;
    const obm_t*bm5;             /* optional second bitmap (-S2): membership
                                    at another small prime, node-local replica */
    uint32_t p2nd;
    const normsieve_t*ns;        /* optional normalized-sieve (-SN): NF-bitmap
                                    membership at a prime distinct from the CRT
                                    primes; NULL = off */
    FILE*out; const char*tag;
    int64_t (*found)[15]; uint64_t nfound,cfound;     /* kept in memory for selftest */
    spqhw_batch*hb;              /* HW stage: nhw per-prime batches (64-aligned) */
    hwpark_t*pk;                 /*           nhw parking lots; NULL = HW off  */
    int64_t hmax;                /* emit only forms with every |c_i| <= hmax (0 = no bound) */
} hitctx_t;
static int search_nobat=0;   /* --nobat: count sieve survivors, skip the battery
                                (timing isolation: generate+sieve cost only) */
static void emit_candidate(hitctx_t*H,const int64_t f[15]){
    if(H->out){
        /* family output convention: <|disc|>:[c0,...,c14], one line per candidate
         * (cf. g2match / g3match_hyp's <|disc|>:[[f],[h]]).  |disc| = the model's
         * integer plane-quartic discriminant (0 = singular over Q, possible for a
         * battery-passing impostor -- the exact post-filter kills those).  The mpz
         * work is negligible: only battery-verified emissions reach this point. */
        #pragma omp critical(search_emit)
        {
            mpz_t D,fz[15]; mpz_init(D);
            for(int q=0;q<15;q++)mpz_init_set_si(fz[q],(long)f[q]);
            mpz_plane_quartic_discriminant(D,fz);
            mpz_abs(D,D);
            char*ds=mpz_get_str(NULL,10,D);
            fprintf(H->out,"%s:[",ds);
            for(int q=0;q<15;q++)fprintf(H->out,"%lld%s",(long long)f[q],q<14?",":"]\n");
            free(ds); mpz_clear(D);
            for(int q=0;q<15;q++)mpz_clear(fz[q]);
        }
    } else {
        #pragma omp critical(search_keep)
        {
            if(H->nfound==H->cfound){ H->cfound=H->cfound?2*H->cfound:64;
                H->found=realloc(H->found,sizeof(int64_t[15])*H->cfound); }
            memcpy(H->found[H->nfound++],f,sizeof(int64_t[15]));
        }
    }
}
static void hw_flushp(hitctx_t*H,int k);
/* run one candidate through battery primes k0.. (then COND + emit).  At an
 * HW prime a LIVE stage-1 survivor PARKS (resumed by hw_flushp after the
 * batch verdict); degenerate-window survivors continue immediately, exactly
 * as in the pre-HW chain. */
static void battery_advance(hitctx_t*H,const int64_t f[15],int k0){
    const battery_t*B=H->B; batstat_t*S=&H->st;
    for(int k=k0;k<B->nb;k++){
        uint32_t g[15],pt[3]; long long n1; int live;
        if(!battery_stage1(B,S,k,f,g,pt,&n1,&live)) return;
        if(!live) continue;
        int i=B->hwidx[k];
        if(i>=0&&H->pk){
            hwpark_t*P=&H->pk[i]; int s=P->n++;
            memcpy(P->f[s],f,sizeof(int64_t[15]));
            memcpy(P->g[s],g,sizeof(uint32_t[15]));
            memcpy(P->pt[s],pt,sizeof(uint32_t[3]));
            P->n1[s]=n1;
            if(P->n==SPQHW_B) hw_flushp(H,k);
            return;                       /* resumes at flush time */
        }
        if(!battery_stage23(B,S,k,g,pt,n1)) return;
    }
    if(!battery_cond(B,S,f)) return;
    S->emitted++;
    emit_candidate(H,f);
}
/* flush the parking lot at battery prime k: one 32-lane Lp-mod-p batch, then
 * verdicts -- an ok lane outside the admissible set is REJECTED (sound: a
 * smooth reduction is then provably incompatible mod p, a singular one has
 * bad reduction at p; neither is a required output), ok=0 lanes fall through.
 * Survivors run the exact N2/N3 tests and continue at prime k+1 -- which can
 * park them again (strictly later lots, so the recursion terminates and a
 * lot never refills while its flush is reading it). */
static void hw_flushp(hitctx_t*H,int k){
    const battery_t*B=H->B; batstat_t*S=&H->st;
    int i=B->hwidx[k]; hwpark_t*P=&H->pk[i]; spqhw_batch*hb=&H->hb[i];
    int n=P->n; P->n=0;
    if(!n) return;
    uint64_t t0=__rdtsc();
    for(int s=0;s<n;s++){ long gf[15]; for(int q=0;q<15;q++)gf[q]=(long)P->g[s][q];
        spqhw_batch_add(hb,gf); }
    spqhw_batch_flush(hb);
    uint8_t keep[SPQHW_B];
    for(int s=0;s<n;s++){
        keep[s]=!hb->ok[s]||spqf_pass(&B->hwf[i],hb->c123[s][0],hb->c123[s][1],hb->c123[s][2]);
        if(!keep[s])S->rejH[k]++;
    }
    S->inH[k]+=n; S->cycH[k]+=__rdtsc()-t0;
    for(int s=0;s<n;s++){
        if(!keep[s]) continue;
        if(!battery_stage23(B,S,k,P->g[s],P->pt[s],P->n1[s])) continue;
        battery_advance(H,P->f[s],k+1);
    }
}
/* drain every parking lot (ascending: a flush only ever repopulates LATER
 * lots).  Call at the end of each parallel region. */
static void hw_drain(hitctx_t*H){
    if(!H->pk) return;
    for(int k=0;k<H->B->nb;k++)
        if(H->B->hwidx[k]>=0&&H->pk[H->B->hwidx[k]].n) hw_flushp(H,k);
}
static void search_hit(crt_ctx_t*C,const int64_t f[15]){
    hitctx_t*H=C->uctx;
    /* the CRT interval may exceed the height; the signed permutations of W keep |c_i| */
    if(H->hmax) for(int q=0;q<15;q++) if(f[q]>H->hmax||f[q]<-H->hmax) return;
    if(H->bm5){                  /* second-bitmap stage: exact orbit membership */
        uint32_t p=H->p2nd; uint64_t x=0,pw=1;
        for(int q=0;q<15;q++){ int64_t v=f[q]%(int64_t)p; if(v<0)v+=p;
            x+=(uint64_t)v*pw; pw*=p; }
        if(!((H->bm5->bits[x>>6]>>(x&63))&1)){ H->st.bm5rej++; return; }
    }
    /* (the normalized bitmap sieve -SN now runs upstream in crt_ns_flush, SIMD-batched
     * on raw-sieve survivors -- a sieve stage, not a per-survivor scalar filter here) */
    H->st.in++;
    if(search_nobat) return;
    battery_advance(H,f,0);
}

/* single-prime dispatch: fused AVX-512 enumerator when available */
static int search_nofuse=0;
static int search_wsym=0;    /* enumerate modulo signed permutations + global
                                sign (~48x fewer forms, single-prime mode;
                                candidates recovered up to W-action).  DEFAULT
                                ON in single-prime mode; --nowsym disables. */
static uint64_t search1_dispatch(crt_ctx_t*C,const uint32_t g[15],const field_t*FP,uint64_t lo,uint64_t hi){
#ifdef CRT_AVX512
    if(!search_nofuse&&C->u8mode) return crt_search1_fused(C,g,FP,lo,hi);
#endif
    return crt_search1(C,g,FP,lo,hi);
}

/* ---------------- shared search runner ---------------- */
typedef struct {
    uint32_t Pout,psv; int nin; uint32_t pin[2];
    uint32_t (*outreps)[16]; uint64_t nout;
    olist_t inner[2];
    osv_t sv; obm_t bm; int use_bm; obm_repl_t repl;
    obm_t bm2; obm_repl_t repl2; uint32_t p2nd;   /* -S2 second bitmap */
    normsieve_t ns[3]; int nns;                   /* -SN: up to 3 stacked normalized bitmap
                                                     sieve stages (SIMD-batched on survivors) */
    int use_ns_hot;                               /* -SNH normalized-sieve in the hot loop (uses ns[0]) */
    const battery_t*B;
    FILE*outf; const char*tag;
    uint64_t pair_lo,pair_hi; int64_t onerep;
    uint64_t selfcheck,jobs,jobid;
    const char*cachedir;                          /* stream-count cache (NULL = no cache) */
    uint64_t maxcnt_job;                          /* per-job budget for the EXACT stream
                                                     (0 = no check; --force-crt bypasses) */
    int64_t hmax;                                 /* the height bound of emitted forms (0 = none) */
    uint64_t stream_job;                          /* (result) the predicted exact stream of the job */
    /* results */
    uint64_t pairs,hits; batstat_t st; int64_t (*found)[15]; uint64_t nfound;
} run_t;
/* ---- exact walked-stream accounting (2026-07-09) ----
 * The per-(r0,r1)-unit outer form count is rep-INDEPENDENT (the enumeration
 * structure -- wsym bitmaps, span(r0) r1-skip, det-line skips, lambda-half --
 * never looks at the form g), so one arithmetic-only counting pass of
 * orbit_run over [lo,hi) on a single rep yields the exact per-unit
 * multiplicities.  Each outer form is combined with prod(inner list sizes)
 * stored forms by crt_descend (1 in single-prime mode), giving the exact
 * total the scan will walk -- the number the progress %% / ETA and
 * --estimate must use.  (The planner's est_models = prod compat_forms /48 is
 * the IDEAL free-W-orbit count, systematically ~1.5x below the walked
 * stream: the W-reduction is implemented at (r0,r1)-cell resolution and
 * orbits have stabilizers.  Measured 2026-07-09 on 1274_1 h=6 {3,5}:
 * est 2.437e11 ideal vs 3.617e11 walked, reconciled EXACTLY as
 * 92 reps x 200 kept-valid pairs x 100 row2 x 2 half-lambda x 98280 inner.)
 * umult_out (len hi-lo) receives per-unit counts (caller frees); returns the
 * whole-scan total.  Cost: one rep's outer stream, no battery -- ms-scale. */
static void orbit_count_cb(const uint32_t (*forms)[16],int n,void*ctx){ *(uint64_t*)ctx+=(uint64_t)n; }
/* The per-unit base counts are rep- AND target-independent (they depend only
 * on Pout, the unit range and the W-symmetry mode -- see the comment above),
 * but computing them costs one rep's FULL outer stream: ~ms for multi-prime
 * plans, ~minutes for a large single-prime outer (P=29: 2.9e11 generated
 * forms just to be counted).  So they are disk-cached per (Pout, lo, hi,
 * wsym) under --cache-dir -- one machine pays once, every job of every
 * target at this plan shape reuses (the end-of-run accounting tripwire
 * still validates the loaded counts against the walked stream). */
#define STREAMCNT_MAGIC 0x314e434d41455254ull
struct streamcnt_hdr { uint64_t magic; uint32_t P,wsym; uint64_t lo,hi; };
static uint64_t run_stream_exact(run_t*R,const field_t*FP,uint64_t**umult_out){
    uint64_t lo=R->pair_lo,hi=R->pair_hi?R->pair_hi:orbit_pairs(R->Pout);
    uint64_t TOTu=hi-lo;
    uint64_t*um=malloc(sizeof(uint64_t)*TOTu);
    uint64_t inner_prod=1;
    for(int i=0;i<R->nin;i++) inner_prod*=R->inner[i].n;
    uint32_t*base=malloc(sizeof(uint32_t)*TOTu);
    int loaded=0; char path[1024]; path[0]=0;
    struct streamcnt_hdr H={STREAMCNT_MAGIC,R->Pout,orbit_wsym?1u:0u,lo,hi};
    /* nout==0 (certified-empty rep set) would compute -- and then cache --
     * all-zero base counts under the target-INDEPENDENT key, poisoning every
     * later target at this plan shape: skip the cache entirely in that case */
    if(R->cachedir&&R->nout){
        snprintf(path,sizeof path,"%s/g3streamcnt_p%u_%llu_%llu_w%u.v1.bin",
                 R->cachedir,R->Pout,(unsigned long long)lo,(unsigned long long)hi,H.wsym);
        FILE*f=fopen(path,"rb");
        if(f){
            struct streamcnt_hdr Hf;
            if(fread(&Hf,sizeof Hf,1,f)==1&&!memcmp(&Hf,&H,sizeof H)
               &&fread(base,sizeof(uint32_t),TOTu,f)==TOTu) loaded=1;
            else fprintf(stderr,"  stream-count cache %s: bad header/short read, recomputing\n",path);
            fclose(f);
        }
    }
    if(!loaded){
        #pragma omp parallel for schedule(dynamic,64)
        for(uint64_t u=0;u<TOTu;u++){
            uint64_t c=0;
            if(R->nout) orbit_run(R->outreps[0],FP,lo+u,lo+u+1,orbit_count_cb,&c);
            base[u]=(uint32_t)c;
        }
        if(path[0]){
            char tmp[1100]; snprintf(tmp,sizeof tmp,"%s.tmp%d",path,(int)getpid());
            FILE*f=fopen(tmp,"wb");
            if(f){
                if(fwrite(&H,sizeof H,1,f)==1&&fwrite(base,sizeof(uint32_t),TOTu,f)==TOTu){
                    fclose(f);
                    if(rename(tmp,path)) remove(tmp);
                } else { fclose(f); remove(tmp); }
            }
        }
    } else fprintf(stderr,"  stream-count cache: loaded %llu unit counts from %s\n",
                   (unsigned long long)TOTu,path);
    for(uint64_t u=0;u<TOTu;u++) um[u]=(uint64_t)base[u]*inner_prod;
    free(base);
    uint64_t per_rep=0; for(uint64_t u=0;u<TOTu;u++) per_rep+=um[u];
    if(umult_out)*umult_out=um; else free(um);
    return per_rep*(R->onerep>=0?1:R->nout);
}
/* this job's exact share under the flattened (rep,unit) stride split (the
 * ownership rule of the scan loop below: (g+lo)%%Jg==jid over g in [0,Ng)) */
static uint64_t run_stream_job(run_t*R,const field_t*FP,uint64_t stream_all,const uint64_t*um){
    uint64_t Jg=R->jobs?R->jobs:1;
    if(Jg<=1) return stream_all;
    uint64_t lo=R->pair_lo,hi=R->pair_hi?R->pair_hi:orbit_pairs(R->Pout);
    uint64_t TOT=hi-lo,Ng=(uint64_t)R->nout*TOT,jid=R->jobid%Jg;
    uint64_t off=(jid + Jg - (lo%Jg))%Jg;
    uint64_t NK=off<Ng ? (Ng-1-off)/Jg + 1 : 0, s=0;
    for(uint64_t k=0;k<NK;k++){
        uint64_t g=off+k*Jg,r=g/TOT,u=g-r*TOT;
        if(R->onerep>=0&&(int64_t)r!=R->onerep)continue;
        s+=um[u];
    }
    return s;
}
static void run_search(run_t*R,const field_t*FP){
    crt_ctx_t C0;
    if(R->nin==0){       /* single-prime mode: N = Pout, orbit stream = candidates */
        crt_init(&C0,1,R->psv,
            (!R->psv||R->use_bm||R->use_ns_hot)?NULL:&R->sv,(R->use_bm&&!R->use_ns_hot)?&R->bm:NULL);
        crt_add_level(&C0,R->Pout,NULL,0);
    } else {
        crt_init(&C0,R->Pout,R->psv,
            (!R->psv||R->use_bm||R->use_ns_hot)?NULL:&R->sv,(R->use_bm&&!R->use_ns_hot)?&R->bm:NULL);
        for(int i=0;i<R->nin;i++)
            crt_add_level(&C0,R->pin[i],(const uint32_t(*)[16])R->inner[i].v,R->inner[i].n);
    }
    crt_finalize(&C0);
    if(R->use_ns_hot) C0.ns=&R->ns[0];   /* normalized NF-bitmap sieve in the hot loop (-SNH) */
    for(int i=0;i<R->nns;i++) C0.nsfilt[i]=&R->ns[i];   /* -SN: stacked SIMD-batched normalized
                                          bitmap sieve stages on raw-sieve survivors */
    C0.nnsfilt=R->nns;
    fprintf(stderr,"  N=%llu (height bound %llu); outer %u: %llu reps; inner:",
        (unsigned long long)C0.N,(unsigned long long)(C0.N/2),R->Pout,(unsigned long long)R->nout);
    for(int i=0;i<R->nin;i++)fprintf(stderr," %u:%llu",R->pin[i],(unsigned long long)R->inner[i].n);
    if(R->use_ns_hot)fprintf(stderr,"; sieve %u (normalized NF-bitmap, hot-loop)\n",R->psv);
    else if(R->psv)fprintf(stderr,"; sieve %u (%s)\n",R->psv,R->use_bm?"bitmap":"bloom+hash");
    else fprintf(stderr,"; NO sieve (battery-direct)\n");
    int NT=omp_get_max_threads();
    crt_ctx_t*CT=calloc(NT,sizeof(crt_ctx_t));   /* zeroed: entries past the actual team are summed below */
    hitctx_t*HT=calloc(NT,sizeof(hitctx_t));
    uint64_t lo=R->pair_lo,hi=R->pair_hi?R->pair_hi:orbit_pairs(R->Pout);
    uint64_t Jg=R->jobs?R->jobs:1;
    /* exact walked-stream size (progress denominator + end-of-run tripwire) */
    uint64_t*umult=NULL;
    uint64_t stream_all=run_stream_exact(R,FP,&umult);
    uint64_t stream_job=run_stream_job(R,FP,stream_all,umult);
    free(umult);
    /* the planner guard tests its IDEAL model count, which runs ~1.5x below the
     * walked stream (unit-level W-reduction + stabilizers, see run_stream_exact);
     * re-check the budget against the exact per-job stream before scanning */
    if(R->maxcnt_job&&stream_job>R->maxcnt_job){
        fprintf(stderr,"Error: exact stream %llu forms this job exceeds the per-job candidate budget %llu\n"
                       "(the planner estimate passed; the walked stream runs ~1.5x above the ideal count).\n"
                       "Lower the height, raise --maxcnt or --jobs, or pin --force-crt (an explicit commitment).\n",
                (unsigned long long)stream_job,(unsigned long long)R->maxcnt_job);
        exit(1);
    }
    if(Jg>1)
        fprintf(stderr,"  exact stream: %llu forms total, %llu this job (planner est_models is the ideal full-W-orbit count)\n",
            (unsigned long long)stream_all,(unsigned long long)stream_job);
    else
        fprintf(stderr,"  exact stream: %llu forms (planner est_models is the ideal full-W-orbit count)\n",
            (unsigned long long)stream_all);
    double t0=snow();
    uint64_t pairs=0,hits=0;
    /* progress-line state (shared across the parallel regions below):
     * first line no sooner than PROG_SECS, then one per PROG_SECS at most. */
    #define PROG_SECS 10.0
    double prog_tscghz;
    { uint64_t c0=__rdtsc(); double w0=snow(),w;
      do w=snow(); while(w-w0<0.02);
      prog_tscghz=(__rdtsc()-c0)/((w-w0)*1e9); }
    uint64_t prog_next_ms=(uint64_t)(PROG_SECS*1000);
    /* previous-print snapshot for the instantaneous cyc/form (only the print
     * winner reads/writes these; metrics are racy-tolerant by design) */
    double prog_prev_fr=0, prog_prev_el=0;
    if(Jg>1||orbit_wsym){
        /* jobs mode (and wsym): ONE parallel region over the flattened
         * (rep, unit) space with dynamic scheduling.  A per-rep omp-for with
         * a static split starves threads when work is sparse or clustered:
         * jobs (TOT/J < threads) and wsym (canonical pairs live in ~7% of
         * the r0 blocks -- measured 8 of 192 threads busy). */
        uint64_t jid=R->jobid%Jg, TOT=hi-lo, done=0;
        /* JOB SHARDING BY DIRECT STRIDE (not stride-1 + modulo-skip).
         * Ownership is (g+lo)%Jg==jid, i.e. g ≡ (jid-lo) (mod Jg).  The first
         * owned g is `off`; owned units are off, off+Jg, off+2Jg, ...  We
         * iterate ONLY those (loop var k), so a job NEVER touches the ~1e12
         * units it doesn't own -- the old stride-1 form did 2 DIVs per skipped
         * unit across the whole g-space per job (a 1e6-job run was dominated
         * by skip overhead).  The only remaining division is g/TOT, done once
         * per OWNED unit -- and each owned unit emits up to p(p-1) forms
         * (~30k cyc real work), so the single DIV is <0.1%; Barrett would buy
         * nothing.  u is derived as g-r*TOT (no second DIV). */
        uint64_t Ng=(uint64_t)R->nout*TOT;
        uint64_t off=(jid + Jg - (lo%Jg))%Jg;
        uint64_t NK=off<Ng ? (Ng-1-off)/Jg + 1 : 0;
        #pragma omp parallel reduction(+:pairs,hits)
        {
            int tid=omp_get_thread_num();
            crt_clone(&CT[tid],&C0);
            int node=g3_numa_node();
            if(R->use_bm&&R->repl.nnodes&&node>=0&&node<R->repl.nnodes)
                CT[tid].bm=&R->repl.bm[node];
            if(R->nin==0)
                CT[tid].scratch8=aligned_alloc(64,(sizeof(uint8_t[16])*((uint64_t)R->Pout*(R->Pout-1)+64)+63)/64*64);
            HT[tid].B=R->B; HT[tid].out=R->outf; HT[tid].tag=R->tag; HT[tid].hmax=R->hmax;
            HT[tid].p2nd=R->p2nd;
            HT[tid].bm5=R->p2nd?((R->repl2.nnodes&&node>=0&&node<R->repl2.nnodes)?&R->repl2.bm[node]:&R->bm2):NULL;
            if(R->B->nhw&&!HT[tid].hb){    /* HW stage: thread-local batches + parking lots */
                HT[tid].hb=aligned_alloc(64,sizeof(spqhw_batch)*R->B->nhw);
                HT[tid].pk=malloc(sizeof(hwpark_t)*R->B->nhw);
                for(int i=0;i<R->B->nhw;i++){ memcpy(&HT[tid].hb[i],&R->B->hwproto[i],sizeof(spqhw_batch)); HT[tid].pk[i].n=0; }
            }
            CT[tid].hit=search_hit; CT[tid].uctx=&HT[tid];
            if(tid==0)CT[tid].selfcheck=R->selfcheck;
            /* chunked dynamic schedule: a 512-chunk is now 512 *owned* units
             * (real work, not mostly-skipped), so it both balances load and
             * cuts scheduler traffic 512x vs chunk-1. */
            #pragma omp for schedule(dynamic,512)
            for(uint64_t k=0;k<NK;k++){
                uint64_t g=off+k*Jg;
                uint64_t r=g/TOT,u=g-r*TOT;
                if(R->onerep>=0&&(int64_t)r!=R->onerep)continue;
                if(R->nin==0)search1_dispatch(&CT[tid],R->outreps[r],FP,lo+u,lo+u+1);
                else crt_search(&CT[tid],R->outreps[r],FP,lo+u,lo+u+1);
                uint64_t d=__atomic_add_fetch(&done,1,__ATOMIC_RELAXED);
                /* progress: at most one line per PROG_SECS, with % complete and
                 * the average cyc/form so far (time-based, not count-based --
                 * the old every-4M-units line spammed 45 lines in 8 s at 512t
                 * on small-unit configs and printed NOTHING on big-unit ones).
                 * The clock is only consulted every 256 completions; one thread
                 * claims the print slot via CAS on the shared deadline. */
                if((d&0xFF)==0){
                    double nw=snow();
                    uint64_t nowms=(uint64_t)((nw-t0)*1000.0),ddl=prog_next_ms;
                    if(nowms>=ddl&&__atomic_compare_exchange_n(&prog_next_ms,&ddl,
                            nowms+(uint64_t)(PROG_SECS*1000),0,__ATOMIC_RELAXED,__ATOMIC_RELAXED)){
                        double fr=0; for(int t=0;t<NT;t++) fr+=CT[t].pairs;
                        /* %% + ETA by FORMS against the exact stream (units are
                         * wildly non-uniform: wsym kills ~84%% of them instantly,
                         * so unit-%% read ~73%% at 4%% of the work) */
                        double el=nw-t0,pct=stream_job?100.0*fr/stream_job:0.0;
                        double avg=fr>0?el*NT*prog_tscghz*1e9/fr:0.0;
                        double dfr=fr-prog_prev_fr,del=el-prog_prev_el;
                        double inst=(dfr>0&&del>0)?del*NT*prog_tscghz*1e9/dfr:avg;
                        prog_prev_fr=fr; prog_prev_el=el;
                        fprintf(stderr,"  progress: %5.1f%%, %.2f/%.2f G forms (%llu/%llu units), ~%.0f/%.0f cyc/form (now/avg), %.0fs elapsed, ETA %.0fs\n",
                            pct,fr/1e9,stream_job/1e9,(unsigned long long)d,(unsigned long long)NK,
                            inst,avg,el,
                            fr>0?el*((double)stream_job-fr)/fr:0.0);
                    }
                }
            }
            hw_drain(&HT[tid]);
            pairs+=CT[tid].pairs; hits+=CT[tid].hits;
        }
        fprintf(stderr,"  job %llu/%llu done: %.3f G forms, %llu sieve-hits [%.1fs]\n",
            (unsigned long long)jid,(unsigned long long)Jg,pairs/1e9,
            (unsigned long long)hits,snow()-t0);
    }
    else for(uint64_t r=0;r<R->nout;r++){
        if(R->onerep>=0&&(int64_t)r!=R->onerep)continue;
        uint64_t TOT=hi-lo;
        #pragma omp parallel reduction(+:pairs,hits)
        {
            int tid=omp_get_thread_num();
            crt_clone(&CT[tid],&C0);
            int node=g3_numa_node();
            if(R->use_bm&&R->repl.nnodes&&node>=0&&node<R->repl.nnodes)
                CT[tid].bm=&R->repl.bm[node];     /* probe the node-local replica */
            if(R->nin==0)
                CT[tid].scratch8=aligned_alloc(64,(sizeof(uint8_t[16])*((uint64_t)R->Pout*(R->Pout-1)+64)+63)/64*64);
            HT[tid].B=R->B; HT[tid].out=R->outf; HT[tid].tag=R->tag; HT[tid].hmax=R->hmax;
            HT[tid].p2nd=R->p2nd;
            HT[tid].bm5=R->p2nd?((R->repl2.nnodes&&node>=0&&node<R->repl2.nnodes)?&R->repl2.bm[node]:&R->bm2):NULL;
            if(R->B->nhw&&!HT[tid].hb){    /* HW stage: thread-local batches + parking lots */
                HT[tid].hb=aligned_alloc(64,sizeof(spqhw_batch)*R->B->nhw);
                HT[tid].pk=malloc(sizeof(hwpark_t)*R->B->nhw);
                for(int i=0;i<R->B->nhw;i++){ memcpy(&HT[tid].hb[i],&R->B->hwproto[i],sizeof(spqhw_batch)); HT[tid].pk[i].n=0; }
            }
            CT[tid].hit=search_hit; CT[tid].uctx=&HT[tid];
            if(tid==0)CT[tid].selfcheck=R->selfcheck;
            {   /* split by the actual team, which may be smaller than NT */
                int nt=omp_get_num_threads();
                uint64_t l=lo+TOT*tid/nt, h=lo+TOT*(tid+1)/nt;
                if(R->nin==0)search1_dispatch(&CT[tid],R->outreps[r],FP,l,h);
                else crt_search(&CT[tid],R->outreps[r],FP,l,h);
            }
            hw_drain(&HT[tid]);
            pairs+=CT[tid].pairs; hits+=CT[tid].hits;
        }
        /* same policy as the flattened path: at most one progress line per
         * PROG_SECS (plus the final rep), with % complete and cyc/form so far */
        double nw=snow(); uint64_t nowms=(uint64_t)((nw-t0)*1000.0);
        if(r+1==R->nout||nowms>=prog_next_ms){
            prog_next_ms=nowms+(uint64_t)(PROG_SECS*1000);
            double el=nw-t0,pct=stream_job?100.0*pairs/stream_job:0.0;
            double avg=pairs?el*NT*prog_tscghz*1e9/pairs:0.0;
            double dfr=(double)pairs-prog_prev_fr,del=el-prog_prev_el;
            double inst=(dfr>0&&del>0)?del*NT*prog_tscghz*1e9/dfr:avg;
            prog_prev_fr=pairs; prog_prev_el=el;
            fprintf(stderr,"  progress: %5.1f%%, %.2f/%.2f G forms (rep %llu/%llu), ~%.0f/%.0f cyc/form (now/avg), %llu sieve-hits, %llu candidates, %.0fs elapsed, ETA %.0fs\n",
                pct,pairs/1e9,stream_job/1e9,(unsigned long long)(r+1),(unsigned long long)R->nout,
                inst,avg,
                (unsigned long long)hits,(unsigned long long)
                ({uint64_t e=0;for(int t=0;t<NT;t++)e+=HT[t].st.emitted;e;}),el,
                pairs?el*((double)stream_job-pairs)/pairs:0.0);
        }
    }
    R->pairs=pairs; R->hits=hits; R->stream_job=stream_job;
    /* accounting tripwire: the counting pass must predict the walked stream
     * EXACTLY; a mismatch means a bug in the accounting or in the scan (the caller
     * of a full run treats it as an error) */
    if(pairs!=stream_job)
        fprintf(stderr,"  WARNING: walked forms (%llu) != predicted exact stream (%llu)\n",
            (unsigned long long)pairs,(unsigned long long)stream_job);
    memset(&R->st,0,sizeof R->st); R->nfound=0; R->found=NULL;
    uint64_t tot_cyc=0,disp_cyc=0;   /* phase profiling: summed across threads (crt ctx) */
    for(int t=0;t<NT;t++){
        tot_cyc+=CT[t].tot_cyc; disp_cyc+=CT[t].st_cyc;
        R->st.in+=HT[t].st.in; R->st.emitted+=HT[t].st.emitted;
        for(int k=0;k<BAT_MAX;k++){ R->st.bad[k]+=HT[t].st.bad[k];
            R->st.rej1[k]+=HT[t].st.rej1[k]; R->st.rej2[k]+=HT[t].st.rej2[k]; R->st.rej3[k]+=HT[t].st.rej3[k];
            R->st.in1[k]+=HT[t].st.in1[k]; R->st.in2[k]+=HT[t].st.in2[k]; R->st.in3[k]+=HT[t].st.in3[k];
            R->st.cyc1[k]+=HT[t].st.cyc1[k]; R->st.cyc2[k]+=HT[t].st.cyc2[k]; R->st.cyc3[k]+=HT[t].st.cyc3[k];
            R->st.inH[k]+=HT[t].st.inH[k]; R->st.rejH[k]+=HT[t].st.rejH[k]; R->st.cycH[k]+=HT[t].st.cycH[k]; }
        for(int k=0;k<8;k++) R->st.rej0[k]+=HT[t].st.rej0[k];
        R->st.bm5rej+=HT[t].st.bm5rej;
        R->st.nsrej+=CT[t].nsrej;   /* normalized sieve stage rejections (in the crt ctx) */
        for(uint64_t i=0;i<HT[t].nfound;i++){
            R->found=realloc(R->found,sizeof(int64_t[15])*(R->nfound+1));
            memcpy(R->found[R->nfound++],HT[t].found[i],sizeof(int64_t[15])); }
        free(HT[t].found);
        free(HT[t].hb); free(HT[t].pk);
    }
    free(CT); free(HT);
    fprintf(stderr,"  TOTAL %.3f G forms in %.1fs; sieve-survivors=%llu; battery: in=%llu",
        pairs/1e9,snow()-t0,(unsigned long long)hits,(unsigned long long)R->st.in);
    fprintf(stderr," | CANDIDATES=%llu\n",(unsigned long long)R->st.emitted);
    /* phase cycle breakdown (rdtsc): gen = whole-kernel - dispatch; bitmap = dispatch - tail;
     * tail = battery (sum of per-stage cyc). cyc/form = total kernel cycles / forms generated. */
    { uint64_t tail_cyc=0; for(int k=0;k<R->B->nb;k++) tail_cyc+=R->st.cyc1[k]+R->st.cyc2[k]+R->st.cyc3[k]+R->st.cycH[k];
      uint64_t gen_cyc=tot_cyc>disp_cyc?tot_cyc-disp_cyc:0;
      uint64_t siv_cyc=disp_cyc>tail_cyc?disp_cyc-tail_cyc:0;
      double Ff=pairs?(double)pairs:1.0;
      fprintf(stderr,"  phase cycles: gen=%llu bitmap=%llu tail=%llu total=%llu | cyc/form total=%.2f gen=%.2f bitmap=%.2f tail=%.2f | gen=%.1f%% bitmap=%.1f%% tail=%.1f%%\n",
        (unsigned long long)gen_cyc,(unsigned long long)siv_cyc,(unsigned long long)tail_cyc,(unsigned long long)tot_cyc,
        tot_cyc/Ff,gen_cyc/Ff,siv_cyc/Ff,tail_cyc/Ff,
        tot_cyc?100.0*gen_cyc/tot_cyc:0.0,tot_cyc?100.0*siv_cyc/tot_cyc:0.0,tot_cyc?100.0*tail_cyc/tot_cyc:0.0); }
    if(!g3_diag) return;   /* --verbose restores the per-stage/per-prime stats below */
    if(R->st.bm5rej)
        fprintf(stderr,"   BM2@%-2u rej=%llu (second-bitmap orbit membership)\n",
            R->p2nd,(unsigned long long)R->st.bm5rej);
    if(R->nns){
        fprintf(stderr,"   NSIEVE stages (SIMD-batched normalized bitmap on survivors):");
        for(int i=0;i<R->nns;i++)fprintf(stderr," p%u",R->ns[i].p);
        fprintf(stderr,"  total-rej=%llu\n",(unsigned long long)R->st.nsrej);
    }
    fprintf(stderr,"  battery stage table (in / rej / pass-rate / cyc-per-test):\n");
    for(int k=0;k<R->B->nbad;k++)
        fprintf(stderr,"   COND@%-3u rej=%llu (final: disc must vanish, ell | cond A)\n",
            R->B->badp[k],(unsigned long long)R->st.rej0[k]);
    for(int k=0;k<R->B->nb;k++) if(R->st.inH[k]){ uint32_t p=R->B->ctx[k].p;
        fprintf(stderr,"   HW@%-3u in=%-12llu rej=%-12llu pass=%6.3f%% %6llu cyc  (batched Lp mod p, %d admissible)\n",p,
            (unsigned long long)R->st.inH[k],(unsigned long long)R->st.rejH[k],
            100.0*(R->st.inH[k]-R->st.rejH[k])/(double)R->st.inH[k],
            (unsigned long long)(R->st.cycH[k]/R->st.inH[k]),
            R->B->hwf[R->B->hwidx[k]].n);
    }
    for(int n=1;n<=3;n++)for(int k=0;k<R->B->nb;k++){ const batstat_t*S=&R->st; uint32_t p=R->B->ctx[k].p;
        uint64_t in=(n==1)?S->in1[k]:(n==2)?S->in2[k]:S->in3[k];
        uint64_t rej=(n==1)?S->rej1[k]:(n==2)?S->rej2[k]:S->rej3[k];
        uint64_t cyc=(n==1)?S->cyc1[k]:(n==2)?S->cyc2[k]:S->cyc3[k];
        if(in)
            fprintf(stderr,"   N%d@%-3u in=%-12llu rej=%-12llu pass=%6.3f%% %6llu cyc\n",n,p,
                (unsigned long long)in,(unsigned long long)rej,
                100.0*(in-rej)/(double)in,(unsigned long long)(cyc/in));
    }
}

/* build the union orbit list / sieve over a rep set */
static olist_t build_inner(uint32_t p,const field_t*F,uint32_t (*reps)[16],uint64_t nreps){
    olist_t L; L.cap=orbit_gl3(p)*nreps; L.n=0;
    L.v=aligned_alloc(64,sizeof(uint32_t[16])*L.cap);
    for(uint64_t r=0;r<nreps;r++) orbit_run(reps[r],F,0,orbit_pairs(p),olist_cb,&L);
    uint64_t ne=L.n; olist_dedup(&L,p);
    fprintf(stderr,"  inner p=%u: %llu emitted -> %llu distinct forms\n",
        p,(unsigned long long)ne,(unsigned long long)L.n);
    return L;
}
#endif /* G3ENGINE_H */
