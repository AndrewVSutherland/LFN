/* normsieve.h - normalized L-poly bitmap sieve at a prime distinct from the CRT
 * primes.  An arbitrary 15-coeff quartic mod p is normalized (PGL(3,F_p), so the
 * full L-poly is preserved exactly) into the NF k=9 chart (c0=c3=c7=1, c1=c2=c4=0,
 * matching enum_quartics_nf.c), shrinking the p^15 bitmap to p^9 (281 MB at p=11,
 * was 486 TB).  Because NF-chart forms are normalize fixed-points, the bitmap to
 * build is exactly { compatible forms in the NF chart } = the NF-family
 * enumeration -- no GL3-orbit walk needed.
 *
 * Two stored bitmaps per prime: the c3=1 and c3=RHO (fixed non-residue) QR charts.
 * The 6 variable-permutations are handled at probe time by permuting the form into
 * standard orientation before normalizing, so they need no extra storage.
 *
 * Normalizer validated lane-for-lane vs a scalar reference and L-poly-exact in
 * a standalone prototype; this header is the search-facing API.
 *
 * Status: module + self-test.  The search-loop wiring (build from the NF
 * enumeration, hot-loop probe) is the integration step; the correctness gate is
 * raw-vs-normalized bitmap equivalence at p=5 and ground-truth recall of every
 * low-height realization in the 206-target USp(4) sweep (up to the W-action).
 */
#ifndef NORMSIEVE_H
#define NORMSIEVE_H
#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static const int NS_MON[15][3]={{4,0,0},{3,1,0},{3,0,1},{2,2,0},{2,1,1},{2,0,2},
 {1,3,0},{1,2,1},{1,1,2},{1,0,3},{0,4,0},{0,3,1},{0,2,2},{0,1,3},{0,0,4}};
static const int NS_FREE[9]={5,6,8,9,10,11,12,13,14};   /* k=9 free coords */
static int NS_IDX[5][5][5], NS_BIN[5][5];
static const int NS_PERM[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
static int NS_PERMMAP[6][15];   /* NS_PERMMAP[s][m] = target index of monomial m under perm s
                                   (so permuted[NS_PERMMAP[s][m]] = orig[m]); for SIMD routing */

typedef struct {
    uint32_t p;
    uint32_t inv[64], sq[64]; int isqr[64], rho;     /* per-prime tables */
    uint64_t nbits;                                  /* p^9 */
    uint64_t *bm[2];                                 /* [0]=c3=1 chart, [1]=c3=rho chart;
                                                        bit set <=> smooth AND compatible.
                                                        DROP-ON-MISS: a form whose normalized image
                                                        misses bm is either singular mod p (bad
                                                        reduction => not good at this triple prime
                                                        => not a required output) or smooth-and-
                                                        incompatible -- both correctly dropped.
                                                        Bad-E-at-p realizations are recovered in
                                                        separate runs that --pskip p. */
    uint64_t pinv;                                   /* (reserved) b32 inv of p */
} normsieve_t;

static inline uint32_t ns_mul(uint32_t a,uint32_t b,uint32_t p){return(uint32_t)(((uint64_t)a*b)%p);}
static uint32_t ns_pw(uint32_t a,int e,uint32_t p){uint32_t r=1;while(e--)r=ns_mul(r,a,p);return r;}

static void ns_tables_once(void){
    static int done=0; if(done)return; done=1;
    for(int a=0;a<5;a++){NS_BIN[a][0]=1;for(int b=1;b<=a;b++)NS_BIN[a][b]=NS_BIN[a-1][b-1]+NS_BIN[a-1][b];}
    for(int i=0;i<5;i++)for(int j=0;j<5;j++)for(int k=0;k<5;k++)NS_IDX[i][j][k]=-1;
    for(int m=0;m<15;m++)NS_IDX[NS_MON[m][0]][NS_MON[m][1]][NS_MON[m][2]]=m;
    for(int s=0;s<6;s++)for(int m=0;m<15;m++){
        int e[3]={NS_MON[m][0],NS_MON[m][1],NS_MON[m][2]};
        NS_PERMMAP[s][m]=NS_IDX[e[NS_PERM[s][0]]][e[NS_PERM[s][1]]][e[NS_PERM[s][2]]];
    }
}

/* ---- scalar building blocks (generic substitution; the in-tree reference) ---- */
static void ns_shear(uint32_t c[15],int vf,int vi,uint32_t a,uint32_t p){
    uint32_t nc[15]={0};
    for(int m=0;m<15;m++){ if(!c[m])continue; int e[3]={NS_MON[m][0],NS_MON[m][1],NS_MON[m][2]};
        int ef=e[vf]; uint32_t at=1;
        for(int t=0;t<=ef;t++){ int ne[3]={e[0],e[1],e[2]}; ne[vf]=ef-t; ne[vi]=e[vi]+t;
            int tg=NS_IDX[ne[0]][ne[1]][ne[2]];
            nc[tg]=(nc[tg]+ns_mul(ns_mul(NS_BIN[ef][t]%p,at,p),c[m],p))%p; at=ns_mul(at,a,p); } }
    for(int m=0;m<15;m++)c[m]=nc[m];
}
static void ns_scalef(uint32_t c[15],uint32_t s,uint32_t p){for(int m=0;m<15;m++)c[m]=ns_mul(c[m],s,p);}
static void ns_scalev(uint32_t c[15],int v,uint32_t lam,uint32_t p){
    uint32_t lp[5]; lp[0]=1; for(int t=1;t<5;t++)lp[t]=ns_mul(lp[t-1],lam,p);
    for(int m=0;m<15;m++)c[m]=ns_mul(c[m],lp[NS_MON[m][v]],p);
}
/* normalize one form (already in standard orientation) to the NF chart.
 * returns: 0 ok (*qr set 0/1), 1 deg c0, 2 deg c3, 3 deg c7. */
static int ns_norm_std(uint32_t c[15],const normsieve_t*N,int*qr){
    uint32_t p=N->p, i4=N->inv[4%p], i2=N->inv[2%p];
    if(!c[0])return 1; ns_scalef(c,N->inv[c[0]],p);
    ns_shear(c,0,2,ns_mul((p-c[2])%p,i4,p),p);
    ns_shear(c,0,1,ns_mul((p-c[1])%p,i4,p),p);
    if(!c[3])return 2;
    ns_shear(c,1,2,ns_mul((p-c[4])%p,ns_mul(i2,N->inv[c[3]],p),p),p);
    int q=N->isqr[c[3]]; uint32_t tgt=q?1:(uint32_t)N->rho;
    uint32_t ratio=ns_mul(tgt,N->inv[c[3]],p); ns_scalev(c,1,N->sq[ratio],p);
    if(!c[7])return 3; ns_scalev(c,2,N->inv[c[7]],p);
    *qr=q; return 0;
}
static void ns_permute(const uint32_t in[15],uint32_t out[15],const int s[3]){
    for(int m=0;m<15;m++){ int e[3]={NS_MON[m][0],NS_MON[m][1],NS_MON[m][2]};
        int ne[3]={e[s[0]],e[s[1]],e[s[2]]}; out[NS_IDX[ne[0]][ne[1]][ne[2]]]=in[m]; }
}
/* normalize an ARBITRARY form: try the 6 permutations, take the first that reaches
 * the NF chart.  On success returns 0 and fills c[] (normalized) and *qr; else -1. */
static int ns_normalize(const uint32_t in[15],uint32_t out[15],const normsieve_t*N,int*qr){
    for(int s=0;s<6;s++){ uint32_t g[15]; ns_permute(in,g,NS_PERM[s]);
        int q,r=ns_norm_std(g,N,&q); if(!r){ memcpy(out,g,sizeof(uint32_t)*15); *qr=q; return 0; } }
    return -1;   /* degenerate in all charts (~0.17% at p=11): caller routes elsewhere */
}
static uint64_t ns_index9(const uint32_t c[15],uint32_t p){
    uint64_t x=0; for(int t=8;t>=0;t--) x=x*p+c[NS_FREE[t]]; return x;
}
/* #X(F_p) of a plane quartic (p small): P^2(F_p) brute, for the bad-E degenerate-window
 * gate.  c[] reduced mod p.  Monomial order = NS_MON. */
static int ns_n1(const uint32_t c[15],uint32_t p){
    int cnt=0;
    for(uint32_t x=0;x<p;x++){ uint32_t xp[5]; xp[0]=1%p; for(int a=1;a<5;a++)xp[a]=ns_mul(xp[a-1],x,p);
        uint32_t cy[5]={0,0,0,0,0};
        for(int m=0;m<15;m++){ if(!c[m])continue; cy[NS_MON[m][1]]=(cy[NS_MON[m][1]]+ns_mul(c[m],xp[NS_MON[m][0]],p))%p; }
        for(uint32_t y=0;y<p;y++){ uint32_t v=cy[4]; for(int a=3;a>=0;a--)v=(ns_mul(v,y,p)+cy[a])%p; if(!v)cnt++; } }
    for(uint32_t x=0;x<p;x++){ uint32_t xp=1%p,v=0;            /* z=0,y=1: [x:1:0] */
        for(int a=0;a<5;a++){ for(int m=0;m<15;m++) if(NS_MON[m][2]==0&&NS_MON[m][0]==(int)a&&c[m]) v=(v+ns_mul(c[m],xp,p))%p; if(a<4)xp=ns_mul(xp,x,p); }
        if(!v)cnt++; }
    if(!c[0])cnt++;                                            /* [1:0:0] */
    return cnt;
}

/* ---- bitmap ---- */
static void normsieve_init(normsieve_t*N,uint32_t p){
    ns_tables_once(); memset(N,0,sizeof *N); N->p=p;
    for(uint32_t a=1;a<p;a++)N->inv[a]=ns_pw(a,p-2,p);
    /* canonical sqrt (root in [1,(p-1)/2]) so sq[1]=1 -> NF-chart forms are
     * normalize fixed-points (build via normsieve_set_nf == probe normalization). */
    for(uint32_t a=1;a<p;a++){ if(2*a<=p) N->sq[ns_mul(a,a,p)]=a; N->isqr[ns_mul(a,a,p)]=1; }
    N->rho=-1; for(uint32_t x=2;x<p;x++)if(!N->isqr[x]){N->rho=x;break;}
    N->nbits=1; for(int t=0;t<9;t++)N->nbits*=p;
    size_t w=(N->nbits+63)/64; N->bm[0]=calloc(w,8); N->bm[1]=calloc(w,8);
}
static void normsieve_free(normsieve_t*N){ free(N->bm[0]); free(N->bm[1]); }
/* BUILD: set the bit for a compatible NF-chart form (c0=c3=c7=1,c1=c2=c4=0).
 * chart = qr class of c3 (1 -> bm[0], rho -> bm[1]). */
static void normsieve_set_nf(normsieve_t*N,const uint32_t c[15]){
    int chart = (c[3]==1u)?0:1; uint64_t x=ns_index9(c,N->p);
    N->bm[chart][x>>6]|=1ull<<(x&63);
}
/* PROBE: 1 if the form passes the normalized sieve (keep), 0 to drop.  DROP-ON-MISS:
 * keep iff the normalized image is in bm (smooth & compatible at this triple prime).
 * A miss is a singular-mod-p (bad reduction => not good here => not a required output)
 * or smooth-incompatible form -- both correctly dropped.  Degenerate forms (no chart)
 * return `degpass` (caller routes them to the battery). */
static inline int normsieve_test(const normsieve_t*N,const uint32_t in[15],int degpass){
    uint32_t c[15]; int qr; if(ns_normalize(in,c,N,&qr)) return degpass;
    uint64_t x=ns_index9(c,N->p); return (int)((N->bm[qr?0:1][x>>6]>>(x&63))&1);
}

/* ---- on-disk cache (the build is a one-time precompute; key the file name by
 * (p,a1,a2,twist) externally, like tg_load_reps does for census reps). The
 * header fields are re-checked on load so a stale/mismatched file is rejected. */
#define NS_MAGIC 0x4D42534Eu   /* "NSBM" */
typedef struct { uint32_t magic, p; int64_t a1, a2; int32_t twist, pad; uint64_t nbits; } ns_hdr_t;
static int normsieve_save(const normsieve_t*N,const char*path,long a1,long a2,int twist){
    FILE*f=fopen(path,"wb"); if(!f)return -1;
    ns_hdr_t h={NS_MAGIC,N->p,a1,a2,twist,0,N->nbits};
    size_t w=(N->nbits+63)/64;
    int ok = fwrite(&h,sizeof h,1,f)==1 && fwrite(N->bm[0],8,w,f)==w && fwrite(N->bm[1],8,w,f)==w;
    fclose(f); return ok?0:-1;
}
/* load into an already-normsieve_init'd N (same p). returns 0 on success. */
static int normsieve_load(normsieve_t*N,const char*path,long a1,long a2,int twist){
    FILE*f=fopen(path,"rb"); if(!f)return -1;
    ns_hdr_t h; int ok=fread(&h,sizeof h,1,f)==1;
    if(!ok||h.magic!=NS_MAGIC||h.p!=N->p||h.a1!=a1||h.a2!=a2||h.twist!=twist||h.nbits!=N->nbits){ fclose(f); return -1; }
    size_t w=(N->nbits+63)/64;
    ok = fread(N->bm[0],8,w,f)==w && fread(N->bm[1],8,w,f)==w;
    fclose(f); return ok?0:-1;
}
/* default cache path under $TMPDIR (or /tmp), keyed (p,a1,a2,twist). */
static void normsieve_cache_path(char*buf,size_t n,uint32_t p,long a1,long a2,int twist){
    const char*d=getenv("TMPDIR"); if(!d||!*d)d="/tmp";
    snprintf(buf,n,"%s/normsieve_p%u_a%ld_b%ld_t%d.bm",d,p,a1,a2,twist);
}

/* ---- SPARSE on-disk cache: delta-varint set-bit indices per chart.  The dense
 * bitmaps are p^9 bits per chart (2 x 1.3 GB at p=13) while the set count is
 * ~1e7, so sparse files are ~10-30 MB -- the only viable format for a
 * many-target cache dir.  Same header/key checks as the dense pair. */
#define NS_MAGIC_SP 0x5053534Eu   /* "NSSP" */
static int normsieve_save_sparse(const normsieve_t*N,const char*path,long a1,long a2,int twist){
    FILE*f=fopen(path,"wb"); if(!f)return -1;
    ns_hdr_t h={NS_MAGIC_SP,N->p,a1,a2,twist,0,N->nbits};
    int ok = fwrite(&h,sizeof h,1,f)==1;
    size_t w=(N->nbits+63)/64;
    for(int ch=0;ch<2&&ok;ch++){
        uint64_t ns=0; for(size_t i=0;i<w;i++) ns+=(uint64_t)__builtin_popcountll(N->bm[ch][i]);
        ok = fwrite(&ns,8,1,f)==1;
        uint64_t last=0;
        for(size_t i=0;i<w&&ok;i++){ uint64_t v=N->bm[ch][i];
            while(v){ int b=__builtin_ctzll(v); v&=v-1;
                uint64_t idx=((uint64_t)i<<6)|(uint64_t)b, d=idx-last; last=idx;
                uint8_t vb[10]; int nb=0;
                while(d>=0x80){ vb[nb++]=(uint8_t)(d|0x80); d>>=7; } vb[nb++]=(uint8_t)d;
                if(fwrite(vb,1,nb,f)!=(size_t)nb){ ok=0; break; } } } }
    fclose(f); return ok?0:-1;
}
/* load into an already-normsieve_init'd N (same p); assumes zeroed bitmaps
 * (normsieve_init callocs).  Returns 0 on success; on -1 the bitmaps may be
 * partially set, so the caller must re-zero before building instead. */
static int normsieve_load_sparse(normsieve_t*N,const char*path,long a1,long a2,int twist){
    FILE*f=fopen(path,"rb"); if(!f)return -1;
    fseek(f,0,SEEK_END); long fsz=ftell(f); fseek(f,0,SEEK_SET);
    if(fsz<(long)sizeof(ns_hdr_t)){ fclose(f); return -1; }
    uint8_t*buf=malloc((size_t)fsz);
    int ok = buf && fread(buf,1,(size_t)fsz,f)==(size_t)fsz;
    fclose(f);
    if(!ok){ free(buf); return -1; }
    ns_hdr_t h; memcpy(&h,buf,sizeof h);
    if(h.magic!=NS_MAGIC_SP||h.p!=N->p||h.a1!=a1||h.a2!=a2||h.twist!=twist||h.nbits!=N->nbits){
        free(buf); return -1; }
    size_t pos=sizeof h;
    for(int ch=0;ch<2;ch++){
        if(pos+8>(size_t)fsz){ free(buf); return -1; }
        uint64_t ns; memcpy(&ns,buf+pos,8); pos+=8;
        uint64_t last=0;
        for(uint64_t k=0;k<ns;k++){
            uint64_t d=0; int sh=0;
            for(;;){ if(pos>=(size_t)fsz){ free(buf); return -1; }
                uint8_t byte=buf[pos++]; d|=((uint64_t)(byte&0x7F))<<sh;
                if(!(byte&0x80))break; sh+=7; if(sh>63){ free(buf); return -1; } }
            uint64_t idx=last+d; last=idx;
            if(idx>=N->nbits){ free(buf); return -1; }
            N->bm[ch][idx>>6]|=1ull<<(idx&63);
        }
    }
    free(buf); return 0;
}
/* ===========================================================================
 * AVX-512 16-wide hot-path probe (nf16).
 * Normalizes 16 forms in the IDENTITY orientation to the NF chart, probes the
 * bitmap.  Lanes that go degenerate in the identity chart (c0/c3/c7 == 0) fall
 * back to the scalar 6-permutation ns_normalize -- so the verdict is identical
 * to the scalar normsieve_test for every form (validated in 08_module_selftest).
 *
 * The SIMD normalizer gathers from N->inv / N->sq (CANONICAL sqrt) / N->isqr, so
 * it produces the SAME NF rep as ns_norm_std (build==probe consistency).  No
 * __m512i is stored in normsieve_t (alignment rule); base/consts are built on the
 * stack per batch.
 * =========================================================================== */
#if SIMD512_AVX512
#include "quartic_simd.h"    /* simd_base_t, vmod_p (Barrett) */
#define NS_VM(x,y) _mm512_mullo_epi32((x),(y))
#define NS_VA(x,y) _mm512_add_epi32((x),(y))
static inline void ns_simd_base(simd_base_t*c,uint32_t p){
    c->p_vec=_mm512_set1_epi32((int)p); c->r_vec=_mm512_setzero_si512();
    c->pinv32_vec=_mm512_set1_epi32((int)(((uint64_t)1<<32)/p));
    c->zero_vec=_mm512_setzero_si512();
    c->mask_hi32x64=_mm512_set1_epi64((long long)0xFFFFFFFF00000000ull);
}
/* normalize 16 forms in place (C[k] = coeff k across 16 lanes); returns the mask
 * of lanes that are degenerate in the identity chart. */
static __mmask16 ns_nf16(__m512i C[15],const normsieve_t*N,simd_base_t*B,
                         __m512i i4,__m512i i2,__m512i rho){
    const int*INVT=(const int*)N->inv,*SQT=(const int*)N->sq,*ISQRT=(const int*)N->isqr;
    __m512i pv=B->p_vec,Z=_mm512_setzero_si512();
    __mmask16 deg=_mm512_cmpeq_epi32_mask(C[0],Z);
    __m512i s=_mm512_i32gather_epi32(C[0],INVT,4); for(int k=0;k<15;k++)C[k]=vmod_p(NS_VM(C[k],s),B);
    __m512i k2=_mm512_set1_epi32(2),k3=_mm512_set1_epi32(3),k4=_mm512_set1_epi32(4),k6=_mm512_set1_epi32(6);
    __m512i a1=vmod_p(NS_VM(_mm512_sub_epi32(pv,C[2]),i4),B),a2=vmod_p(NS_VM(a1,a1),B),a3=vmod_p(NS_VM(a2,a1),B),a4=vmod_p(NS_VM(a3,a1),B);
    C[14]=vmod_p(NS_VA(C[14],NS_VA(NS_VA(NS_VM(a1,C[9]),NS_VM(a2,C[5])),NS_VA(NS_VM(a3,C[2]),NS_VM(a4,C[0])))),B);
    C[9]=vmod_p(NS_VA(C[9],NS_VA(NS_VA(NS_VM(NS_VM(k2,a1),C[5]),NS_VM(NS_VM(k3,a2),C[2])),NS_VM(NS_VM(k4,a3),C[0]))),B);
    C[5]=vmod_p(NS_VA(C[5],NS_VA(NS_VM(NS_VM(k3,a1),C[2]),NS_VM(NS_VM(k6,a2),C[0]))),B); C[2]=vmod_p(NS_VA(C[2],NS_VM(NS_VM(k4,a1),C[0])),B);
    C[13]=vmod_p(NS_VA(C[13],NS_VA(NS_VA(NS_VM(a1,C[8]),NS_VM(a2,C[4])),NS_VM(a3,C[1]))),B);
    C[8]=vmod_p(NS_VA(C[8],NS_VA(NS_VM(NS_VM(k2,a1),C[4]),NS_VM(NS_VM(k3,a2),C[1]))),B); C[4]=vmod_p(NS_VA(C[4],NS_VM(NS_VM(k3,a1),C[1])),B);
    C[12]=vmod_p(NS_VA(C[12],NS_VA(NS_VM(a1,C[7]),NS_VM(a2,C[3]))),B); C[7]=vmod_p(NS_VA(C[7],NS_VM(NS_VM(k2,a1),C[3])),B);
    C[11]=vmod_p(NS_VA(C[11],NS_VM(a1,C[6])),B);
    __m512i b1=vmod_p(NS_VM(_mm512_sub_epi32(pv,C[1]),i4),B),b2=vmod_p(NS_VM(b1,b1),B),b3=vmod_p(NS_VM(b2,b1),B),b4=vmod_p(NS_VM(b3,b1),B);
    C[10]=vmod_p(NS_VA(C[10],NS_VA(NS_VA(NS_VM(b1,C[6]),NS_VM(b2,C[3])),NS_VA(NS_VM(b3,C[1]),NS_VM(b4,C[0])))),B);
    C[6]=vmod_p(NS_VA(C[6],NS_VA(NS_VA(NS_VM(NS_VM(k2,b1),C[3]),NS_VM(NS_VM(k3,b2),C[1])),NS_VM(NS_VM(k4,b3),C[0]))),B);
    C[3]=vmod_p(NS_VA(C[3],NS_VA(NS_VM(NS_VM(k3,b1),C[1]),NS_VM(NS_VM(k6,b2),C[0]))),B); C[1]=vmod_p(NS_VA(C[1],NS_VM(NS_VM(k4,b1),C[0])),B);
    C[11]=vmod_p(NS_VA(C[11],NS_VA(NS_VA(NS_VM(b1,C[7]),NS_VM(b2,C[4])),NS_VM(b3,C[2]))),B);
    C[7]=vmod_p(NS_VA(C[7],NS_VA(NS_VM(NS_VM(k2,b1),C[4]),NS_VM(NS_VM(k3,b2),C[2]))),B); C[4]=vmod_p(NS_VA(C[4],NS_VM(NS_VM(k3,b1),C[2])),B);
    C[12]=vmod_p(NS_VA(C[12],NS_VA(NS_VM(b1,C[8]),NS_VM(b2,C[5]))),B); C[8]=vmod_p(NS_VA(C[8],NS_VM(NS_VM(k2,b1),C[5])),B);
    C[13]=vmod_p(NS_VA(C[13],NS_VM(b1,C[9])),B);
    deg=_kor_mask16(deg,_mm512_cmpeq_epi32_mask(C[3],Z));
    __m512i ic3=_mm512_i32gather_epi32(C[3],INVT,4);
    __m512i g1=vmod_p(NS_VM(vmod_p(NS_VM(_mm512_sub_epi32(pv,C[4]),i2),B),ic3),B),g2=vmod_p(NS_VM(g1,g1),B),g3=vmod_p(NS_VM(g2,g1),B),g4=vmod_p(NS_VM(g3,g1),B);
    C[14]=vmod_p(NS_VA(C[14],NS_VA(NS_VA(NS_VM(g1,C[13]),NS_VM(g2,C[12])),NS_VA(NS_VM(g3,C[11]),NS_VM(g4,C[10])))),B);
    C[13]=vmod_p(NS_VA(C[13],NS_VA(NS_VA(NS_VM(NS_VM(k2,g1),C[12]),NS_VM(NS_VM(k3,g2),C[11])),NS_VM(NS_VM(k4,g3),C[10]))),B);
    C[12]=vmod_p(NS_VA(C[12],NS_VA(NS_VM(NS_VM(k3,g1),C[11]),NS_VM(NS_VM(k6,g2),C[10]))),B); C[11]=vmod_p(NS_VA(C[11],NS_VM(NS_VM(k4,g1),C[10])),B);
    C[9]=vmod_p(NS_VA(C[9],NS_VA(NS_VA(NS_VM(g1,C[8]),NS_VM(g2,C[7])),NS_VM(g3,C[6]))),B);
    C[8]=vmod_p(NS_VA(C[8],NS_VA(NS_VM(NS_VM(k2,g1),C[7]),NS_VM(NS_VM(k3,g2),C[6]))),B); C[7]=vmod_p(NS_VA(C[7],NS_VM(NS_VM(k3,g1),C[6])),B);
    C[5]=vmod_p(NS_VA(C[5],NS_VA(NS_VM(g1,C[4]),NS_VM(g2,C[3]))),B); C[4]=vmod_p(NS_VA(C[4],NS_VM(NS_VM(k2,g1),C[3])),B);
    C[2]=vmod_p(NS_VA(C[2],NS_VM(g1,C[1])),B);
    __m512i isq=_mm512_i32gather_epi32(C[3],ISQRT,4); __mmask16 qr=_mm512_cmpgt_epi32_mask(isq,Z);
    __m512i tgt=_mm512_mask_blend_epi32(qr,rho,_mm512_set1_epi32(1));
    __m512i ratio=vmod_p(NS_VM(tgt,ic3),B); __m512i mu=_mm512_i32gather_epi32(ratio,SQT,4);
    __m512i mu2=vmod_p(NS_VM(mu,mu),B),mu3=vmod_p(NS_VM(mu2,mu),B),mu4=vmod_p(NS_VM(mu3,mu),B);
    C[1]=vmod_p(NS_VM(C[1],mu),B); C[3]=vmod_p(NS_VM(C[3],mu2),B); C[4]=vmod_p(NS_VM(C[4],mu),B);
    C[6]=vmod_p(NS_VM(C[6],mu3),B); C[7]=vmod_p(NS_VM(C[7],mu2),B); C[8]=vmod_p(NS_VM(C[8],mu),B);
    C[10]=vmod_p(NS_VM(C[10],mu4),B); C[11]=vmod_p(NS_VM(C[11],mu3),B); C[12]=vmod_p(NS_VM(C[12],mu2),B); C[13]=vmod_p(NS_VM(C[13],mu),B);
    deg=_kor_mask16(deg,_mm512_cmpeq_epi32_mask(C[7],Z));
    __m512i nu=_mm512_i32gather_epi32(C[7],INVT,4),nu2=vmod_p(NS_VM(nu,nu),B),nu3=vmod_p(NS_VM(nu2,nu),B),nu4=vmod_p(NS_VM(nu3,nu),B);
    C[2]=vmod_p(NS_VM(C[2],nu),B); C[4]=vmod_p(NS_VM(C[4],nu),B); C[5]=vmod_p(NS_VM(C[5],nu2),B); C[7]=vmod_p(NS_VM(C[7],nu),B);
    C[8]=vmod_p(NS_VM(C[8],nu2),B); C[9]=vmod_p(NS_VM(C[9],nu3),B); C[11]=vmod_p(NS_VM(C[11],nu),B); C[12]=vmod_p(NS_VM(C[12],nu2),B);
    C[13]=vmod_p(NS_VM(C[13],nu3),B); C[14]=vmod_p(NS_VM(C[14],nu4),B);
    return deg;
}
/* probe 16 forms (AoS: forms[l][0..14] is form l).  Returns a 16-bit KEEP mask:
 * bit l set => form l passes the normalized sieve (compatible) OR is degenerate
 * in all 6 charts (pass-through: routed to the battery, NEVER dropped). */
static inline uint32_t normsieve_keep16(const normsieve_t*N,const uint32_t forms[16][15]){
    uint32_t p=N->p;
    simd_base_t B; ns_simd_base(&B,p);
    __m512i i4=_mm512_set1_epi32((int)N->inv[4%p]),i2=_mm512_set1_epi32((int)N->inv[2%p]),rho=_mm512_set1_epi32(N->rho);
    __m512i C0[15];
    for(int k=0;k<15;k++){ uint32_t col[16]; for(int l=0;l<16;l++)col[l]=forms[l][k]; C0[k]=_mm512_loadu_si512(col); }
    /* FULL SIMD 6-permutation routing: try each variable-permutation as a reindexed
     * nf16 pass; a lane resolves at the FIRST non-degenerate perm (matching scalar
     * ns_normalize's first-success order).  No scalar fallback. */
    uint32_t resolved=0, keep=0;
    for(int s=0;s<6 && resolved!=0xFFFFu;s++){
        __m512i Cs[15];
        for(int m=0;m<15;m++) Cs[NS_PERMMAP[s][m]]=C0[m];      /* permute the 15 coeff-vectors */
        __mmask16 deg=ns_nf16(Cs,N,&B,i4,i2,rho);
        uint32_t newok=((uint32_t)(~deg)) & ~resolved & 0xFFFFu;  /* succeed here, first time */
        if(!newok) continue;
        uint32_t out[15][16]; for(int k=0;k<15;k++)_mm512_storeu_si512(out[k],Cs[k]);
        uint32_t m=newok; while(m){ int l=__builtin_ctz(m); m&=m-1;
            int chart=(out[3][l]==1u)?0:1;
            uint64_t x=0; for(int t=8;t>=0;t--) x=x*p+out[NS_FREE[t]][l];
            if((N->bm[chart][x>>6]>>(x&63))&1) keep|=1u<<l;   /* DROP-ON-MISS: keep iff smooth&compatible */
        }
        resolved|=newok;
    }
    keep |= (~resolved)&0xFFFFu;   /* degenerate in all 6 charts: pass-through (route to fallback) */
    return keep;
}
#endif /* AVX512 */
#endif /* NORMSIEVE_H */
