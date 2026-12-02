/* crt.h - the CRT search kernel:
 *
 *   outer orbit stream (largest prime P, via orbit_run, nothing stored)
 *     x stored inner orbit lists (small primes m_1..m_k, traversed in order)
 *       -> symmetric-lift residue mod p_sv (lane-wise, see below)
 *         -> membership sieve (obm_t bitmap p_sv<=3 / osv_t Bloom+hash p_sv>=5)
 *           -> survivors only: full symmetric lift mod N = P*prod(m_i), callback
 *              (-> #X(Fr) battery over further primes, then #X(Fr^2), downstream).
 *
 * THE LIFT IS PART OF THE HOT LOOP (a pure mod-p_sv basis shortcut is WRONG:
 * the candidate integer is the canonical SYMMETRIC lift, and reducing mod N
 * shifts its residue mod p_sv by multiples of N).  It is still cheap:
 *   - per inner list precompute contrib[i] = (w_i * B_lvl) mod N as u16 lanes
 *     (32B/element streamed in the hot loop; the 64B forms only on survivors);
 *   - partials are kept in [0,N) at every level, so each level adds one u16
 *     lane-add + one conditional subtract (lift lane u = the canonical residue);
 *   - a per-search table RED[u] (N bytes, L1-resident) maps u directly to the
 *     sieve digit ((u>N/2 ? u-N : u) mod p_sv), folding symmetric shift +
 *     reduction into one byte load; the 15 digits pack into a 60-bit key.
 * Requires N = P*prod(m_i) <= 32767 (u16 lanes); all realistic prime subsets
 * of {3,5,7,11,13,17} qualify (checked in crt_finalize).
 *
 * Sieve probe: the osv path runs an 8-deep software prefetch pipeline on the
 * Bloom lines (the Bloom is the only RAM-latency touch); the bitmap path
 * (p_sv<=3, 1.75MB, cache-resident) probes via 4x64K key->index tables.
 *
 * Threading: clone the finalized ctx per thread (lists/sieve shared read-only)
 * and split the OUTER orbit pair space, as in orbit_test.c.
 */
#ifndef CRT_H
#define CRT_H
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "orbit.h"
#include "qiso.h"      /* q_rational_points for the survivor N1 helper */
#include "normsieve.h" /* optional normalized-bitmap sieve in the hot loop (-SNH) */
#ifdef __SSE4_1__
#include <immintrin.h>
#endif

#define CRT_MAXLEV 4
#define CRT_PIPE   8
#define CRT_BLK    32

typedef struct {
    uint32_t m;                       /* inner modulus */
    const uint32_t (*forms)[16];      /* orbit list (orbit_store layout), lanes < m */
    uint16_t (*contrib)[16];          /* (forms[i]*B_lvl) mod N, 32B stride (N > 127) */
    uint8_t  (*contrib8)[16];         /* same, u8 lanes, 16B stride (N <= 127 mode) */
    uint64_t n;
} crt_lev_t;

typedef struct crt_ctx_s crt_ctx_t;
typedef void (*crt_hit_cb)(crt_ctx_t*C,const int64_t flift[15]);
struct crt_ctx_s {
    uint32_t P, psv;
    int nlev;
    crt_lev_t lev[CRT_MAXLEV];
    const osv_t *sv;                  /* p_sv >= 5 */
    const obm_t *bm;                  /* p_sv <= 3 */
    const normsieve_t *ns;            /* normalized NF-bitmap sieve at p_sv (-SNH):
                                         replaces obm/osv probe with normalize+lookup
                                         (cache-resident at the cost of normalize) */
    const normsieve_t *nsfilt[3];     /* up to 3 STACKED normalized bitmap sieve stages
                                         (-SN), applied to raw-sieve survivors, SIMD-batched
                                         (nf16) -- enables sieve primes 7/11/13. */
    int nnsfilt;
    int64_t nsf[16][15]; int nsfn;    /* 16-survivor batch buffer for the SIMD probe */
    uint64_t nsrej;                   /* forms rejected by the normalized sieve stage(s) */
    uint64_t *bmidx[4];               /* key 16-bit chunk -> sum digit_r * psv^(4j+r) */
    uint64_t N;                       /* P * prod(m_i)  (p_sv NOT included), <= 32767 */
    uint64_t B[1+CRT_MAXLEV];         /* CRT basis mod N: f = sum x_i B_i mod N */
    uint8_t *red;                     /* RED[u], u in [0,N): symmetric-lift digit mod p_sv */
    int u8mode;                       /* N <= 127: u8 lanes, 4 pairs/zmm, vpermi2b RED */
    uint8_t red128[128];              /* RED padded to the vpermi2b two-register table */
    crt_hit_cb hit; void *uctx;
    uint8_t (*scratch8)[16];          /* single-prime mode: per-thread batch pack */
    uint64_t pairs, hits, selfchecked;
    uint64_t tot_cyc, st_cyc;         /* phase profiling (rdtsc): whole-kernel cyc, and
                                         the sieve+tail dispatch cyc -> gen=tot-st, bitmap=st-tail */
    uint64_t selfcheck;               /* 0=off, else verify every selfcheck-th pair */
    /* current outer element + inner indices (valid inside the hit callback) */
    const uint32_t *vcur;
    uint64_t idx[CRT_MAXLEV];
};

/* ---------------- setup ---------------- */
static uint64_t crt_inv_u64(uint64_t a,uint64_t m){     /* a^-1 mod m (gcd=1) */
    int64_t t=0,nt=1,r=(int64_t)m,nr=(int64_t)(a%m);
    while(nr){ int64_t q=r/nr,x=t-q*nt; t=nt;nt=x; x=r-q*nr; r=nr;nr=x; }
    return (uint64_t)(t<0?t+(int64_t)m:t);
}
static void crt_init(crt_ctx_t*C,uint32_t P,uint32_t psv,const osv_t*sv,const obm_t*bm){
    memset(C,0,sizeof *C); C->P=P; C->psv=psv; C->sv=sv; C->bm=bm;
}
static void crt_add_level(crt_ctx_t*C,uint32_t m,const uint32_t (*forms)[16],uint64_t n){
    crt_lev_t*L=&C->lev[C->nlev++]; L->m=m; L->forms=forms; L->n=n; L->contrib=NULL;
}
static void crt_finalize(crt_ctx_t*C){
    uint64_t n[1+CRT_MAXLEV]; n[0]=C->P;
    for(int l=0;l<C->nlev;l++) n[1+l]=C->lev[l].m;
    int k=1+C->nlev; C->N=1; for(int i=0;i<k;i++)C->N*=n[i];
    if(C->N>32767){ fprintf(stderr,"crt_finalize: N=%llu > 32767 (u16 lanes)\n",
        (unsigned long long)C->N); abort(); }
    for(int i=0;i<k;i++){ uint64_t Ni=C->N/n[i];
        C->B[i]=Ni%C->N*crt_inv_u64(Ni%n[i],n[i])%C->N; }
    C->u8mode=(C->N<=127);
    for(int l=0;l<C->nlev;l++){ crt_lev_t*L=&C->lev[l];
        L->contrib=NULL; L->contrib8=NULL;
        if(C->u8mode){
            L->contrib8=aligned_alloc(64,((sizeof(uint8_t[16])*L->n+63)/64)*64);
            for(uint64_t i=0;i<L->n;i++){
                for(int q=0;q<15;q++) L->contrib8[i][q]=(uint8_t)(((uint64_t)L->forms[i][q]*C->B[1+l])%C->N);
                L->contrib8[i][15]=0; }
        } else {
            L->contrib=aligned_alloc(64,((sizeof(uint16_t[16])*L->n+63)/64)*64);
            for(uint64_t i=0;i<L->n;i++){
                for(int q=0;q<15;q++) L->contrib[i][q]=(uint16_t)(((uint64_t)L->forms[i][q]*C->B[1+l])%C->N);
                L->contrib[i][15]=0; }
        }
    }
    if(!C->psv){ C->red=NULL; return; }   /* no sieve: battery-direct mode */
    C->red=malloc(C->N);              /* RED[u] = ((u>N/2 ? u-N : u) mod psv + psv) mod psv */
    for(uint64_t u=0;u<C->N;u++){
        int64_t x=(u>C->N/2)?(int64_t)u-(int64_t)C->N:(int64_t)u;
        int64_t r=x%(int64_t)C->psv; if(r<0)r+=C->psv; C->red[u]=(uint8_t)r; }
    memset(C->red128,0,128);
    if(C->u8mode) memcpy(C->red128,C->red,C->N);
    if(C->bm){ /* key-chunk -> bitmap-index tables: idx = sum digit_i * psv^i */
        uint64_t pw[16]; pw[0]=1; for(int i=1;i<16;i++)pw[i]=pw[i-1]*C->psv;
        for(int j=0;j<4;j++){ C->bmidx[j]=malloc(sizeof(uint64_t)*65536);
            for(uint32_t ch=0;ch<65536;ch++){ uint64_t s=0;
                for(int r=0;r<4;r++){ uint32_t d=(ch>>(4*r))&15; int pos=4*j+r;
                    if(pos<15&&d<C->psv) s+=d*pw[pos]; }
                C->bmidx[j][ch]=s; } }
    }
}
static void crt_free(crt_ctx_t*C){
    for(int l=0;l<C->nlev;l++){ free(C->lev[l].contrib); free(C->lev[l].contrib8); }
    if(C->bm) for(int j=0;j<4;j++) free(C->bmidx[j]);
    free(C->red);
}
/* per-thread clone of a FINALIZED ctx (lists, sieve, tables shared read-only) */
static void crt_clone(crt_ctx_t*dst,const crt_ctx_t*src){
    *dst=*src; dst->pairs=dst->hits=dst->selfchecked=0; dst->nsfn=0; dst->nsrej=0;
    dst->tot_cyc=dst->st_cyc=0;
}

/* ---------------- survivor path ---------------- */
static void crt_lift(const crt_ctx_t*C,int64_t f[15]){
    for(int q=0;q<15;q++){
        uint64_t acc=(uint64_t)C->vcur[q]*C->B[0];
        for(int l=0;l<C->nlev;l++){
            const crt_lev_t*L=&C->lev[l];
            uint64_t x=L->forms?L->forms[C->idx[l]][q]
                               :L->contrib8[C->idx[l]][q];   /* fused single-prime:
                                  u8 contribs ARE the forms (basis B = 1) */
            acc+=x*C->B[1+l];
        }
        acc%=C->N;
        f[q]=(acc>C->N/2)?(int64_t)acc-(int64_t)C->N:(int64_t)acc;
    }
}
/* flush the survivor batch through the stacked normalized bitmap sieve(s): one
 * SIMD nf16 normalize+probe per stage, cheapest/strongest ordered by the caller.
 * Survivors that pass ALL stages go to the battery (C->hit). */
/* DROP-ON-MISS semantics: each stage keeps a form iff its normalized image is in
 * the compatible bitmap (smooth & compatible at that triple prime).  A miss means
 * the form is either singular mod p (bad reduction => not good at this triple prime
 * => not a required output) or smooth-and-incompatible -- both correctly dropped.
 * Bad-E-at-p realizations are recovered by separate runs that --pskip p (where p
 * is then a battery prime / unconstrained), per the project's pskip workflow. */
static void crt_ns_flush(crt_ctx_t*C){
    int n=C->nsfn; if(!n) return; C->nsfn=0;
#if SIMD512_AVX512
    for(int s=0;s<C->nnsfilt;s++){
        const normsieve_t*N=C->nsfilt[s]; uint32_t p=N->p;
        uint32_t F[16][15];
        for(int l=0;l<n;l++) for(int q=0;q<15;q++){ int64_t v=C->nsf[l][q]%(int64_t)p; if(v<0)v+=p; F[l][q]=(uint32_t)v; }
        for(int l=n;l<16;l++) memset(F[l],0,sizeof F[l]);
        uint32_t keep=normsieve_keep16(N,(const uint32_t(*)[15])F);
        /* compact the survivors that passed this stage (keep16 keeps singular forms) */
        int m=0; for(int l=0;l<n;l++){ if((keep>>l)&1){ if(m!=l)memcpy(C->nsf[m],C->nsf[l],sizeof C->nsf[m]); m++; } else C->nsrej++; }
        n=m; if(!n) return;
    }
#else
    for(int s=0;s<C->nnsfilt;s++){ const normsieve_t*N=C->nsfilt[s]; uint32_t p=N->p; int m=0;
        for(int l=0;l<n;l++){ uint32_t g[15]; for(int q=0;q<15;q++){int64_t v=C->nsf[l][q]%(int64_t)p;if(v<0)v+=p;g[q]=(uint32_t)v;}
            if(normsieve_test(N,g,1)){ if(m!=l)memcpy(C->nsf[m],C->nsf[l],sizeof C->nsf[m]); m++; } else C->nsrej++; }
        n=m; if(!n) return; }
#endif
    for(int l=0;l<n;l++){ C->hits++; if(C->hit) C->hit(C,C->nsf[l]); }
}
static void crt_hit_process(crt_ctx_t*C){
    int64_t f[15]; crt_lift(C,f);
    if(C->nnsfilt){ memcpy(C->nsf[C->nsfn++],f,sizeof f); if(C->nsfn==16)crt_ns_flush(C); return; }
    C->hits++;
    if(C->hit) C->hit(C,f);
}
/* #X(F_r) of the symmetric lift reduced mod r -- for the survivor N1 battery
 * (check several r against their allowed-N1 sets BEFORE any #X(F_r^2) work). */
static int crt_n1_mod(const int64_t f[15],const field_t*Fr){
    uint32_t g[15],r=Fr->p;
    for(int q=0;q<15;q++){ int64_t x=f[q]%(int64_t)r; if(x<0)x+=r; g[q]=(uint32_t)x; }
    uint32_t P[256][3]; return q_rational_points(g,Fr,P);
}

/* ---------------- the per-pair core: lift lanes + RED digits -> 60-bit key ----------------
 * part, c in [0,N) lanewise; u = part+c (single csub) IS the canonical-lift lane;
 * RED[u] is the symmetric-residue digit mod p_sv.  The u16 add/csub vectorizes
 * (one ymm op pair); the 15 RED loads hit an N-byte L1-resident table. */
static inline uint64_t crt_key(const uint16_t part[16],const uint16_t c[16],uint32_t N,const uint8_t*RED){
    uint16_t u[16];
    for(int q=0;q<16;q++){ uint16_t x=(uint16_t)(part[q]+c[q]); u[q]=(x>=N)?(uint16_t)(x-N):x; }
    uint64_t key=0;
    for(int q=0;q<15;q++) key|=(uint64_t)RED[u[q]]<<(4*q);
    return key;
}

static inline uint64_t crt_key8(const uint8_t part[16],const uint8_t c[16],uint32_t N,const uint8_t*RED){
    uint64_t key=0;
    for(int q=0;q<15;q++){ uint8_t x=(uint8_t)(part[q]+c[q]); if(x>=N)x=(uint8_t)(x-N);
        key|=(uint64_t)RED[x]<<(4*q); }
    return key;
}
#if SIMD512_AVX512
#define CRT_AVX512 1
typedef struct { __m512i part4,Nv,redlo,redhi; } crt_v2_t;
/* table-less bitmap index: digits -> sum d_i * psv^i computed in registers
 * (maddubs by (1,p), madd by (1,p^2), then 3 scalar fmas by p^4,p^8,p^12).
 * Replaces the 2MB bmidx chunk tables, which thrash L2 next to an
 * L2-resident bitmap (p_sv=3: bitmap 1.79MB). */
typedef struct { __m512i wb,ww; uint64_t p4,p8,p12; } crt_b3_t;
static inline void crt_b3_setup(crt_b3_t*X,uint32_t p){
    X->wb=_mm512_set1_epi16((short)((p<<8)|1));                   /* bytes [1,p] */
    X->ww=_mm512_set1_epi32((int)(((p*p)<<16)|1));                /* words [1,p^2] */
    uint64_t p4=(uint64_t)p*p*p*p; X->p4=p4; X->p8=p4*p4; X->p12=X->p8*p4;
}
/* four forms -> four bitmap indices, no tables */
static inline void crt_idx4(const crt_v2_t*V,const crt_b3_t*X,const uint8_t*c4,uint64_t ix[4]){
    __m512i u=_mm512_add_epi8(V->part4,_mm512_load_si512(c4));
    u=_mm512_min_epu8(u,_mm512_sub_epi8(u,V->Nv));
    __m512i d=_mm512_permutex2var_epi8(V->redlo,u,V->redhi);
    __m512i t=_mm512_maddubs_epi16(d,X->wb);
    __m512i w=_mm512_madd_epi16(t,X->ww);
    uint32_t ch[16]; _mm512_storeu_si512(ch,w);
    ix[0]=ch[0] +ch[1]*X->p4 +ch[2]*X->p8 +ch[3]*X->p12;
    ix[1]=ch[4] +ch[5]*X->p4 +ch[6]*X->p8 +ch[7]*X->p12;
    ix[2]=ch[8] +ch[9]*X->p4 +ch[10]*X->p8+ch[11]*X->p12;
    ix[3]=ch[12]+ch[13]*X->p4+ch[14]*X->p8+ch[15]*X->p12;
}
static inline void crt_v2_setup(crt_v2_t*V,const crt_ctx_t*C,const uint16_t part[16]){
    uint8_t tmp[64];
    for(int b=0;b<4;b++)for(int q=0;q<16;q++)tmp[b*16+q]=(uint8_t)part[q];
    V->part4=_mm512_loadu_si512(tmp);
    V->Nv=_mm512_set1_epi8((char)C->N);
    V->redlo=_mm512_loadu_si512(C->red128);
    V->redhi=_mm512_loadu_si512(C->red128+64);
}
/* four 16B contrib blocks (one 64B-aligned zmm) -> four 60-bit keys.
 * u = part+c with one conditional subtract is the canonical lift lane; the
 * symmetric shift + mod p_sv is one vpermi2b through the 128B RED table. */
static inline void crt_keys4(const crt_v2_t*V,const uint8_t*c4,uint64_t k[4]){
    __m512i u=_mm512_add_epi8(V->part4,_mm512_load_si512(c4));
    u=_mm512_min_epu8(u,_mm512_sub_epi8(u,V->Nv));
    __m512i d=_mm512_permutex2var_epi8(V->redlo,u,V->redhi);
    __m512i t=_mm512_maddubs_epi16(d,_mm512_set1_epi16(0x1001));
    __m512i w=_mm512_madd_epi16(t,_mm512_set1_epi32(0x01000001));
    uint32_t ch[16]; _mm512_storeu_si512(ch,w);
    k[0]=(uint64_t)ch[0] |((uint64_t)ch[1]<<16) |((uint64_t)ch[2]<<32) |((uint64_t)ch[3]<<48);
    k[1]=(uint64_t)ch[4] |((uint64_t)ch[5]<<16) |((uint64_t)ch[6]<<32) |((uint64_t)ch[7]<<48);
    k[2]=(uint64_t)ch[8] |((uint64_t)ch[9]<<16) |((uint64_t)ch[10]<<32)|((uint64_t)ch[11]<<48);
    k[3]=(uint64_t)ch[12]|((uint64_t)ch[13]<<16)|((uint64_t)ch[14]<<32)|((uint64_t)ch[15]<<48);
}
#endif

/* lift-then-reduce cross-check of the basis-sum shortcut (test/diagnostic) */
static void crt_selfcheck_one(crt_ctx_t*C,uint64_t key){
    int64_t f[15]; crt_lift(C,f);
    uint64_t k2=0;
    for(int q=14;q>=0;q--){ int64_t x=f[q]%(int64_t)C->psv; if(x<0)x+=C->psv; k2=(k2<<4)|(uint64_t)x; }
    if(k2!=key){ fprintf(stderr,"crt SELFCHECK MISMATCH key=%llx lift=%llx\n",
        (unsigned long long)key,(unsigned long long)k2); abort(); }
    C->selfchecked++;
}

/* ---------------- hot loops over the innermost list ---------------- */
static inline uint64_t crt_obm_index(const crt_ctx_t*C,uint64_t key){
    const uint64_t*T0=C->bmidx[0],*T1=C->bmidx[1],*T2=C->bmidx[2],*T3=C->bmidx[3];
    return T0[key&0xFFFF]+T1[(key>>16)&0xFFFF]+T2[(key>>32)&0xFFFF]+T3[(key>>48)&0xFFFF];
}
static inline void crt_resolve_obm(crt_ctx_t*C,uint64_t key,uint64_t x,uint64_t i){
#ifdef CRT_SMALLBM           /* timing isolation: same arithmetic, L2-resident
                                dummy bitmap word -- removes the DRAM probe */
    if(__builtin_expect((C->bm->bits[(x>>6)&0xFFFF]>>(x&63))&1,0)){
#else
    if(__builtin_expect((C->bm->bits[x>>6]>>(x&63))&1,0)){
#endif
        C->idx[C->nlev-1]=i; crt_hit_process(C); }
    if(__builtin_expect(C->selfcheck&&((C->pairs+i)%C->selfcheck)==0,0)){
        C->idx[C->nlev-1]=i; crt_selfcheck_one(C,key); }
}
static inline void crt_probe_obm(crt_ctx_t*C,uint64_t key,uint64_t i){
    crt_resolve_obm(C,key,crt_obm_index(C,key),i);
}
#ifdef CRT_AVX512
/* table-less u8 bitmap hot loop (no 60-bit key, indices straight from
 * registers); used when no selfcheck is requested */
static void crt_hot_obm_b3(crt_ctx_t*C,const uint16_t part[16]){
    const crt_lev_t*L=&C->lev[C->nlev-1];
    const uint64_t n=L->n;
    const uint8_t (*cv8)[16]=(const uint8_t(*)[16])L->contrib8;
    crt_v2_t V; crt_v2_setup(&V,C,part);
    crt_b3_t X; crt_b3_setup(&X,C->psv);
    uint64_t xb[2][CRT_BLK],base[2]={0,0}; int cur=0,have=0;
    uint64_t i=0;
    for(;i+CRT_BLK<=n;i+=CRT_BLK){
        for(int b=0;b<CRT_BLK;b+=4) crt_idx4(&V,&X,cv8[i+b],xb[cur]+b);
        for(int b=0;b<CRT_BLK;b++) __builtin_prefetch(&C->bm->bits[xb[cur][b]>>6],0,1);
        base[cur]=i;
        if(have){ int prev=cur^1;
            for(int b=0;b<CRT_BLK;b++){ uint64_t x=xb[prev][b];
                if(__builtin_expect((C->bm->bits[x>>6]>>(x&63))&1,0)){
                    C->idx[C->nlev-1]=base[prev]+b; crt_hit_process(C); } } }
        cur^=1; have=1;
    }
    if(have){ int prev=cur^1;
        for(int b=0;b<CRT_BLK;b++){ uint64_t x=xb[prev][b];
            if(__builtin_expect((C->bm->bits[x>>6]>>(x&63))&1,0)){
                C->idx[C->nlev-1]=base[prev]+b; crt_hit_process(C); } } }
    const uint32_t N=(uint32_t)C->N; const uint8_t*RED=C->red;
    uint8_t part8[16]; for(int q=0;q<16;q++)part8[q]=(uint8_t)part[q];
    for(;i<n;i++) crt_probe_obm(C,crt_key8(part8,cv8[i],N,RED),i);
    C->pairs+=n;
}
#endif
static void crt_hot_obm(crt_ctx_t*C,const uint16_t part[16]){
    const crt_lev_t*L=&C->lev[C->nlev-1];
    const uint64_t n=L->n;
    const uint32_t N=(uint32_t)C->N; const uint8_t*RED=C->red;
    uint64_t i=0;
#ifdef CRT_AVX512
    if(C->u8mode&&!C->selfcheck){ crt_hot_obm_b3(C,part); return; }
#endif
    if(C->u8mode){
        const uint8_t (*cv8)[16]=(const uint8_t(*)[16])L->contrib8;
        uint8_t part8[16]; for(int q=0;q<16;q++)part8[q]=(uint8_t)part[q];
#ifdef CRT_AVX512
        /* double-buffered blocks: compute keys+indices and prefetch the bit
         * words one block ahead (the bitmap may be RAM-resident, e.g. 3.8GB
         * at p_sv=5) */
        crt_v2_t V; crt_v2_setup(&V,C,part);
        uint64_t kb[2][CRT_BLK],xb[2][CRT_BLK],base[2]={0,0}; int cur=0,have=0;
        for(;i+CRT_BLK<=n;i+=CRT_BLK){
            for(int b=0;b<CRT_BLK;b+=4) crt_keys4(&V,cv8[i+b],kb[cur]+b);
            for(int b=0;b<CRT_BLK;b++){ uint64_t x=crt_obm_index(C,kb[cur][b]); xb[cur][b]=x;
#ifdef CRT_SMALLBM
                __builtin_prefetch(&C->bm->bits[(x>>6)&0xFFFF],0,1);
#else
                __builtin_prefetch(&C->bm->bits[x>>6],0,1);
#endif
            }
            base[cur]=i;
            if(have){ int prev=cur^1;
                for(int b=0;b<CRT_BLK;b++) crt_resolve_obm(C,kb[prev][b],xb[prev][b],base[prev]+b); }
            cur^=1; have=1;
        }
        if(have){ int prev=cur^1;
            for(int b=0;b<CRT_BLK;b++) crt_resolve_obm(C,kb[prev][b],xb[prev][b],base[prev]+b); }
#endif
        for(;i<n;i++) crt_probe_obm(C,crt_key8(part8,cv8[i],N,RED),i);
    } else {
        const uint16_t (*cv)[16]=(const uint16_t(*)[16])L->contrib;
        for(;i<n;i++) crt_probe_obm(C,crt_key(part,cv[i],N,RED),i);
    }
    C->pairs+=n;
}
static inline void crt_resolve_osv(crt_ctx_t*C,uint64_t key,uint64_t h,uint64_t i){
    if(__builtin_expect(osv_bloomtest(C->sv,h),0)){
        if(osv_test(C->sv,key)){ C->idx[C->nlev-1]=i; crt_hit_process(C); } }
    if(__builtin_expect(C->selfcheck&&((C->pairs+i)%C->selfcheck)==0,0)){
        C->idx[C->nlev-1]=i; crt_selfcheck_one(C,key); }
}
static void crt_hot_osv(crt_ctx_t*C,const uint16_t part[16]){
    const crt_lev_t*L=&C->lev[C->nlev-1];
    const osv_t*sv=C->sv;
    const uint64_t n=L->n;
    const uint32_t N=(uint32_t)C->N; const uint8_t*RED=C->red;
    uint64_t i=0;
    if(C->u8mode){
        const uint8_t (*cv8)[16]=(const uint8_t(*)[16])L->contrib8;
        uint8_t part8[16]; for(int q=0;q<16;q++)part8[q]=(uint8_t)part[q];
        uint64_t kb[2][CRT_BLK],hb[2][CRT_BLK]; int cur=0,have=0; uint64_t base[2]={0,0};
        for(;i+CRT_BLK<=n;i+=CRT_BLK){
            /* phase A: compute this block's keys + start its Bloom prefetches */
#ifdef CRT_AVX512
            crt_v2_t V; crt_v2_setup(&V,C,part);
            for(int b=0;b<CRT_BLK;b+=4) crt_keys4(&V,cv8[i+b],kb[cur]+b);
#else
            for(int b=0;b<CRT_BLK;b++) kb[cur][b]=crt_key8(part8,cv8[i+b],N,RED);
#endif
            for(int b=0;b<CRT_BLK;b++){ uint64_t h=osv_mix(kb[cur][b]); hb[cur][b]=h;
                __builtin_prefetch(sv->bl+8*((h>>36)&(sv->bllines-1)),0,1); }
            base[cur]=i;
            /* phase B: resolve the PREVIOUS block (its lines have arrived) */
            if(have){ int prev=cur^1;
                for(int b=0;b<CRT_BLK;b++) crt_resolve_osv(C,kb[prev][b],hb[prev][b],base[prev]+b); }
            cur^=1; have=1;
        }
        if(have){ int prev=cur^1;
            for(int b=0;b<CRT_BLK;b++) crt_resolve_osv(C,kb[prev][b],hb[prev][b],base[prev]+b); }
        for(;i<n;i++){ uint64_t k=crt_key8(part8,cv8[i],N,RED);
            crt_resolve_osv(C,k,osv_mix(k),i); }
    } else {
        const uint16_t (*cv)[16]=(const uint16_t(*)[16])L->contrib;
        uint64_t keyring[CRT_PIPE],hring[CRT_PIPE];
        uint64_t head=n<CRT_PIPE?n:CRT_PIPE;
        for(;i<head;i++){ uint64_t k=crt_key(part,cv[i],N,RED),h=osv_mix(k);
            keyring[i]=k; hring[i]=h;
            __builtin_prefetch(sv->bl+8*((h>>36)&(sv->bllines-1)),0,1); }
        for(;i<n;i++){
            uint64_t k=crt_key(part,cv[i],N,RED),h=osv_mix(k);
            uint64_t j=i&(CRT_PIPE-1);
            uint64_t rk=keyring[j],rh=hring[j];
            keyring[j]=k; hring[j]=h;
            __builtin_prefetch(sv->bl+8*((h>>36)&(sv->bllines-1)),0,1);
            crt_resolve_osv(C,rk,rh,i-CRT_PIPE);
        }
        for(uint64_t r=0;r<head;r++){
            uint64_t idx0=n-head+r, j=idx0&(CRT_PIPE-1);
            crt_resolve_osv(C,keyring[j],hring[j],idx0); }
    }
    C->pairs+=n;
}

/* normalized-sieve hot loop: build each form's 15 coeffs mod p_sv (RED digits of
 * the symmetric lift), normalize 16-at-a-time (nf16), probe the NF bitmap.  The
 * bitmap is cache-resident (244KB at p=5 vs 3.8GB raw), trading the DRAM probe
 * for the ~42 cyc/form normalize.  Degenerate forms (no chart) are KEPT
 * (pass-through to the battery) -- never dropped (normsieve_keep16 policy). */
static void crt_hot_nsieve(crt_ctx_t*C,const uint16_t part[16]){
    const crt_lev_t*L=&C->lev[C->nlev-1];
    const uint64_t n=L->n; const uint32_t N=(uint32_t)C->N; const uint8_t*RED=C->red;
    const normsieve_t*NS=C->ns;
    uint64_t i=0;
    if(C->u8mode){
        const uint8_t (*cv8)[16]=(const uint8_t(*)[16])L->contrib8;
        uint8_t part8[16]; for(int q=0;q<16;q++)part8[q]=(uint8_t)part[q];
#if SIMD512_AVX512
        if(!C->selfcheck){
            for(;i+16<=n;i+=16){
                uint32_t F[16][15];
                for(int l=0;l<16;l++){ const uint8_t*c=cv8[i+l];
                    for(int q=0;q<15;q++){ uint8_t x=(uint8_t)(part8[q]+c[q]); if(x>=N)x=(uint8_t)(x-N);
                        F[l][q]=RED[x]; } }
                uint32_t keep=normsieve_keep16(NS,(const uint32_t(*)[15])F);
                while(keep){ int l=__builtin_ctz(keep); keep&=keep-1;
                    C->idx[C->nlev-1]=i+l; crt_hit_process(C); }
            }
        }
#endif
        for(;i<n;i++){ const uint8_t*c=cv8[i]; uint32_t f[15];
            for(int q=0;q<15;q++){ uint8_t x=(uint8_t)(part8[q]+c[q]); if(x>=N)x=(uint8_t)(x-N); f[q]=RED[x]; }
            if(normsieve_test(NS,f,1)){ C->idx[C->nlev-1]=i; crt_hit_process(C); }
            if(__builtin_expect(C->selfcheck&&((C->pairs+i)%C->selfcheck)==0,0)){
                C->idx[C->nlev-1]=i; crt_selfcheck_one(C,crt_key8(part8,cv8[i],N,RED)); }
        }
    } else {
        const uint16_t (*cv)[16]=(const uint16_t(*)[16])L->contrib;
        for(;i<n;i++){ const uint16_t*c=cv[i]; uint32_t f[15];
            for(int q=0;q<15;q++){ uint16_t x=(uint16_t)(part[q]+c[q]); if(x>=N)x=(uint16_t)(x-N); f[q]=RED[x]; }
            if(normsieve_test(NS,f,1)){ C->idx[C->nlev-1]=i; crt_hit_process(C); }
        }
    }
    C->pairs+=n;
}

/* no-sieve hot loop: symmetric-lift every pair and hand it to the hit
 * callback (the battery IS the filter; ~7k cyc/pair dwarfs the ~40-cyc lift) */
static void crt_hot_direct(crt_ctx_t*C,const uint16_t part[16]){
    const crt_lev_t*L=&C->lev[C->nlev-1];
    const uint64_t n=L->n; const uint32_t N=(uint32_t)C->N;
    const int64_t half=(int64_t)(N/2);
    for(uint64_t i=0;i<n;i++){
        int64_t f[15];
        if(C->u8mode){ const uint8_t*c=L->contrib8[i];
            for(int q=0;q<15;q++){ uint8_t x=(uint8_t)((uint8_t)part[q]+c[q]); if(x>=N)x=(uint8_t)(x-N);
                f[q]=((int64_t)x>half)?(int64_t)x-(int64_t)N:(int64_t)x; }
        } else { const uint16_t*c=L->contrib[i];
            for(int q=0;q<15;q++){ uint16_t x=(uint16_t)(part[q]+c[q]); if(x>=N)x=(uint16_t)(x-N);
                f[q]=((int64_t)x>half)?(int64_t)x-(int64_t)N:(int64_t)x; }
        }
        if(C->nnsfilt){ memcpy(C->nsf[C->nsfn++],f,sizeof f); if(C->nsfn==16)crt_ns_flush(C); continue; }
        C->idx[C->nlev-1]=i; C->hits++;
        if(C->hit) C->hit(C,f);
    }
    C->pairs+=n;
}

/* ---------------- level descent + outer integration ---------------- */
static void crt_descend(crt_ctx_t*C,int lvl,const uint16_t part[16]){
    if(lvl==C->nlev-1){          /* innermost sweep = dispatch (sieve probe / lift / battery):
                                    bracket st_cyc so the phase summary works on the
                                    crt_search path too (it was crt1-kernel-only, leaving
                                    gen/bitmap/total all 0 on multi-level runs) */
        uint64_t _d=__rdtsc();
        if(C->ns)crt_hot_nsieve(C,part); else if(!C->psv)crt_hot_direct(C,part); else if(C->bm)crt_hot_obm(C,part); else crt_hot_osv(C,part);
        C->st_cyc+=__rdtsc()-_d; return; }
    const crt_lev_t*L=&C->lev[lvl];
    const uint16_t N16=(uint16_t)C->N;
    for(uint64_t i=0;i<L->n;i++){
        uint16_t p2[16] __attribute__((aligned(32)));
        for(int q=0;q<16;q++){
            uint16_t cq=C->u8mode?(uint16_t)L->contrib8[i][q]:L->contrib[i][q];
            uint16_t x=(uint16_t)(part[q]+cq); p2[q]=(x>=N16)?(uint16_t)(x-N16):x; }
        C->idx[lvl]=i;
        crt_descend(C,lvl+1,p2);
    }
}
static void crt_outer_cb(const uint32_t (*forms)[16],int nf,void*ctx){
    crt_ctx_t*C=ctx;
    for(int i=0;i<nf;i++){
        C->vcur=forms[i];
        uint16_t S0[16] __attribute__((aligned(32)));
        for(int q=0;q<15;q++) S0[q]=(uint16_t)(((uint64_t)forms[i][q]*C->B[0])%C->N);
        S0[15]=0;
        crt_descend(C,0,S0);
    }
}
/* run the search over a slice [lo,hi) of the OUTER orbit pair space of rep g
 * (see orbit_pairs/orbit_run); thread-parallel by slicing + crt_clone. */
static uint64_t crt_search(crt_ctx_t*C,const uint32_t g[15],const field_t*FP,uint64_t lo,uint64_t hi){
    uint64_t _t0=__rdtsc();      /* whole-kernel bracket (crt1-kernel parity) */
    orbit_run(g,FP,lo,hi,crt_outer_cb,C);
    crt_ns_flush(C);
    C->tot_cyc+=__rdtsc()-_t0;
    return C->hits;
}

/* ---------------- single-prime mode ----------------
 * N = P with NO inner levels: the outer orbit stream at P IS the candidate
 * stream (height bound P/2); each emitted batch (<= p(p-1) forms) is packed
 * to u8 lanes and pushed through the normal hot loop with a zero partial
 * (level basis B = 1, so contrib == form).  Setup:
 *   crt_init(C, 1, psv, sv, bm); crt_add_level(C, P, NULL, 0); crt_finalize;
 *   per thread: C->scratch8 = aligned_alloc(64, 16*(P*(P-1)+64));
 *   then crt_search1(C, rep, F_P, lo, hi).
 * Requires u8 mode (P <= 127).  crt_free must not be used on these ctxs
 * (lev[0].contrib8 aliases the scratch). */
static void crt_single_cb(const uint32_t (*forms)[16],int nf,void*ctx){
    crt_ctx_t*C=ctx;
    static const uint32_t ZV[16]={0};
    static const uint16_t ZP[16]={0};
    uint8_t (*s8)[16]=C->scratch8;
    for(int i=0;i<nf;i++) for(int q=0;q<16;q++) s8[i][q]=(uint8_t)forms[i][q];
    crt_lev_t*L=&C->lev[0];
    L->forms=forms; L->contrib8=s8; L->n=(uint64_t)nf;
    C->vcur=ZV;
    { uint64_t _d=__rdtsc();     /* dispatch bracket (crt1-fused parity) */
      if(C->ns)crt_hot_nsieve(C,ZP); else if(!C->psv)crt_hot_direct(C,ZP); else if(C->bm)crt_hot_obm(C,ZP); else crt_hot_osv(C,ZP);
      C->st_cyc+=__rdtsc()-_d; }
}
static uint64_t crt_search1(crt_ctx_t*C,const uint32_t g[15],const field_t*FP,uint64_t lo,uint64_t hi){
    uint64_t _t0=__rdtsc();
    orbit_run(g,FP,lo,hi,crt_single_cb,C);
    crt_ns_flush(C);
    C->tot_cyc+=__rdtsc()-_t0;
    return C->hits;
}

#ifdef CRT_AVX512
/* fused single-prime enumerator: orbit_run's tensor machinery with the
 * innermost (t,l) emit replaced by direct u8 generation in zmm registers.
 * The forms of one (u,v) slice are l*h(t), l=1..p-1: generated four at a
 * time as [h,2h,3h,4h] += [4h x4] (one add + one csub per 4 forms) straight
 * into the per-thread scratch the hot loop consumes -- no u32 buffer, no
 * repack (measured ~46 cyc/form scalar emit -> ~7-10 cyc/form incl. probe).
 * Requires u8 mode; survivors are lifted from the u8 contribs (B = 1). */
static inline __m512i crt1_csub(__m512i v,__m512i pv){
    return _mm512_min_epu8(v,_mm512_sub_epi8(v,pv));
}
static uint64_t crt_search1_fused(crt_ctx_t*C,const uint32_t g[15],const field_t*F,uint64_t lo,uint64_t hi){
    const uint32_t p=F->p; const uint64_t p3=(uint64_t)p*p*p;
    uint64_t _crt_t0=__rdtsc();   /* phase profiling: whole-kernel cycles for this call */
    uint32_t T[5][5][5][16];   /* lane 15 stays 0: rows are zmm-loadable */
    uint32_t P0[5][15],P1[5][15],S[5][15];
    uint32_t r0[3],r1[3],M0[3][3],M1[3][3];
    uint32_t prevr0=UINT32_MAX; uint64_t prevr1=UINT64_MAX;
    const uint32_t one=1%p;
    static const uint32_t ZV[16]={0};
    static const uint16_t ZP[16]={0};
    uint8_t (*s8)[16]=C->scratch8;
    __m128i pv128=_mm_set1_epi8((char)p);
    __m512i pv512=_mm512_set1_epi8((char)p);
    __m512i Pd=_mm512_set1_epi32((int)p);
    simd_base_t SB; SB.p_vec=Pd; SB.r_vec=_mm512_setzero_si512();
    SB.pinv32_vec=_mm512_set1_epi32((int)(uint32_t)((((uint64_t)1)<<32)/p));
    SB.zero_vec=_mm512_setzero_si512();
    SB.mask_hi32x64=_mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    crt_lev_t*L=&C->lev[0];
    const uint32_t lmax=orbit_lhalf?(p-1)/2:(p-1);
    for(uint64_t pair=lo;pair<hi;pair++){
        uint32_t r0i=(uint32_t)(pair/p3); uint64_t r1raw=pair%p3;
        if(orbit_wsym){                       /* signed-permutation reduction */
            if(!orbit_wsym->r0ok[r0i])continue;
            const uint64_t*wrow=orbit_wsym->r1ok+(size_t)r0i*orbit_wsym->p3w;
            if(!((wrow[r1raw>>6]>>(r1raw&63))&1))continue;
        }
        orbit_r0(r0i,p,r0);
        r1[0]=(uint32_t)(r1raw/((uint64_t)p*p)); r1[1]=(uint32_t)((r1raw/p)%p); r1[2]=(uint32_t)(r1raw%p);
        { int k0 = r0[0]?0:(r0[1]?1:2); uint32_t c=r1[k0]; int dep=1;
          for(int i=0;i<3;i++) if(r1[i]!=fp_mul(c,r0[i],F)){dep=0;break;}
          if(dep) continue; }
        if(r0i!=prevr0||r1raw!=prevr1){
            prevr0=r0i; prevr1=r1raw;
            memset(P0[0],0,sizeof P0[0]); P0[0][0]=one;
            memset(P1[0],0,sizeof P1[0]); P1[0][0]=one;
            P0[1][0]=r0[0];P0[1][1]=r0[1];P0[1][2]=r0[2];
            P1[1][0]=r1[0];P1[1][1]=r1[1];P1[1][2]=r1[2];
            for(int a=2;a<=4;a++){ gl_formmul(P0[a],P0[a-1],P0[1],a-1,1,F);
                                   gl_formmul(P1[a],P1[a-1],P1[1],a-1,1,F); }
            for(int c=0;c<=4;c++) memset(S[c],0,sizeof(uint32_t)*GL_MC[4-c]);
            for(int j=0;j<15;j++){ if(!g[j])continue;
                int a=QMON[j][0],b=QMON[j][1],c=QMON[j][2];
                uint32_t tmp[15]; gl_formmul(tmp,P0[a],P1[b],a,b,F);
                for(int m=0;m<GL_MC[4-c];m++) S[c][m]=fp_add(S[c][m],fp_mul(g[j],tmp[m],F),p);
            }
            memset(T,0,sizeof T);
            for(int c=0;c<=4;c++){
                for(int i=0;i<=c;i++)for(int j2=0;j2+i<=c;j2++){ int k=c-i-j2;
                    static const int FACT[5]={1,1,2,6,24};
                    uint32_t mn=(uint32_t)(FACT[c]/(FACT[i]*FACT[j2]*FACT[k]))%p;
                    if(!mn)continue;
                    for(int m=0;m<GL_MC[4-c];m++){ if(!S[c][m])continue;
                        int al,be; gl_mdec(m,4-c,&al,&be); int ga=4-c-al-be;
                        int tgt=gl_midx(al+i,be+j2,4); (void)ga;
                        T[k][i][j2][tgt]=fp_add(T[k][i][j2][tgt],fp_mul(mn,S[c][m],F),p);
                    }
                }
            }
            for(int i=0;i<3;i++){ M0[0][i]=r0[i]; M0[1][i]=r1[i]; M1[0][i]=r0[i]; M1[1][i]=r1[i]; }
        }
        for(uint32_t u=0;u<p;u++)for(uint32_t v=0;v<p;v++){
            M0[2][0]=u;M0[2][1]=v;M0[2][2]=0; M1[2][0]=u;M1[2][1]=v;M1[2][2]=one;
            uint32_t d0=gl_mat3_det(M0,F), d1=gl_mat3_det(M1,F);
            uint32_t ds=orb_sub(d1,d0,p);
            uint32_t tbad=p;
            if(ds==0){ if(d0==0) continue; }
            else tbad=fp_mul(orb_sub(0,d0,p),fp_inv(ds,F),F);
            uint32_t up[5],vp[5]; up[0]=one;vp[0]=one;
            for(int i=1;i<5;i++){ up[i]=fp_mul(up[i-1],u,F); vp[i]=fp_mul(vp[i-1],v,F); }
            /* vectorized E build, LAZY reduction: products < p^2, the sum of
             * <=15 terms < 15 p^2 << 2^32: accumulate raw, one Barrett at end */
            __m512i Ev[5];
            for(int k=0;k<5;k++){
                __m512i acc=_mm512_setzero_si512();
                for(int i=0;i+k<5;i++)for(int j2=0;i+j2+k<5;j2++){
                    uint32_t s=fp_mul(up[i],vp[j2],F); if(!s)continue;
                    __m512i Tv=_mm512_loadu_si512(T[k][i][j2]);
                    acc=_mm512_add_epi32(acc,_mm512_mullo_epi32(Tv,_mm512_set1_epi32((int)s)));
                }
                Ev[k]=vmod_p(acc,&SB);
            }
            /* Horner h(t=m), m=0..4, lazy (max ~p^5 < 2^32), then forward
             * differences mod p -- all in registers */
            __m512i Dv[5];
            for(int m=0;m<5;m++){ __m512i mm=_mm512_set1_epi32((int)((uint32_t)m%p));
                __m512i s=Ev[4];
                s=_mm512_add_epi32(_mm512_mullo_epi32(s,mm),Ev[3]);
                s=_mm512_add_epi32(_mm512_mullo_epi32(s,mm),Ev[2]);
                s=_mm512_add_epi32(_mm512_mullo_epi32(s,mm),Ev[1]);
                s=_mm512_add_epi32(_mm512_mullo_epi32(s,mm),Ev[0]);
                Dv[m]=vmod_p(s,&SB);
            }
            for(int r=1;r<5;r++) for(int m=4;m>=r;m--){
                __mmask16 lt=_mm512_cmplt_epu32_mask(Dv[m],Dv[m-1]);
                __m512i d=_mm512_sub_epi32(Dv[m],Dv[m-1]);
                Dv[m]=_mm512_mask_add_epi32(d,lt,d,Pd);
            }
            /* fused emit: all forms of this (u,v) into the u8 scratch */
            int nb=0;
            for(uint32_t t=0;t<p;t++){
                if(t!=tbad){
                    __m128i h1=_mm512_cvtepi32_epi8(Dv[0]);     /* 16 u32 -> 16 u8 */
                    __m128i h2=_mm_min_epu8(_mm_add_epi8(h1,h1),_mm_sub_epi8(_mm_add_epi8(h1,h1),pv128));
                    __m128i h3=_mm_min_epu8(_mm_add_epi8(h2,h1),_mm_sub_epi8(_mm_add_epi8(h2,h1),pv128));
                    __m128i h4=_mm_min_epu8(_mm_add_epi8(h3,h1),_mm_sub_epi8(_mm_add_epi8(h3,h1),pv128));
                    __m512i B=_mm512_castsi128_si512(h1);
                    B=_mm512_inserti32x4(B,h2,1);
                    B=_mm512_inserti32x4(B,h3,2);
                    B=_mm512_inserti32x4(B,h4,3);
                    __m512i H4=_mm512_broadcast_i32x4(h4);
                    uint32_t left=lmax;
                    while(left>=4){
                        _mm512_storeu_si512(s8[nb],B); nb+=4; left-=4;
                        if(left) B=crt1_csub(_mm512_add_epi8(B,H4),pv512);
                    }
                    if(left){ _mm512_storeu_si512(s8[nb],B); nb+=(int)left; }
                }
                if(t+1<p){
                    for(int m=0;m<4;m++){
                        __m512i s=_mm512_add_epi32(Dv[m],Dv[m+1]);
                        __mmask16 ge=_mm512_cmpge_epu32_mask(s,Pd);
                        Dv[m]=_mm512_mask_sub_epi32(s,ge,s,Pd);
                    }
                }
            }
            if(nb){
                L->forms=NULL; L->contrib8=s8; L->n=(uint64_t)nb;
                C->vcur=ZV;
#ifdef CRT1_GENONLY      /* timing isolation: generation cost only */
                C->pairs+=(uint64_t)nb;
                __asm__ __volatile__(""::"r"(s8):"memory");
#else
                /* must mirror crt_descend/crt_single_cb: psv==0 => battery-direct
                 * (no sieve; both bm and sv are NULL -> crt_hot_osv would deref
                 * C->sv==NULL and segfault).  This is the -S 0 fix. */
                { uint64_t _d=__rdtsc();   /* sieve probe + survivor lift + battery(tail) */
                if(C->ns)crt_hot_nsieve(C,ZP); else if(!C->psv)crt_hot_direct(C,ZP); else if(C->bm)crt_hot_obm(C,ZP); else crt_hot_osv(C,ZP);
                C->st_cyc+=__rdtsc()-_d; }
#endif
            }
        }
    }
    { uint64_t _d=__rdtsc(); crt_ns_flush(C); C->st_cyc+=__rdtsc()-_d; }   /* normalized-sieve batch flush (sieve) */
    C->tot_cyc+=__rdtsc()-_crt_t0;
    return C->hits;
}
#endif /* CRT_AVX512 */
#endif /* CRT_H */
