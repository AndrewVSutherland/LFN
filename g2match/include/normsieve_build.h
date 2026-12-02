/* normsieve_build.h - build the two normalized bitmaps (c3=1, c3=rho) for a
 * target (p,a1,a2) by enumerating the p^9 NF k=9 slice (the same count-filtered
 * f0=1 NF slice as enum_quartics_nf.c) and setting a bit per smooth, (a1,a2)-
 * compatible NF-chart form.
 *
 * Because NF-chart forms are normalize fixed-points (see normsieve.h), the set
 * { normalize(f) : f compatible } is exactly { compatible forms in the NF chart }
 * = this enumeration -- no GL3-orbit walk needed.  enum_quartics_nf.c hardcodes
 * f3=1; here f3 is parameterized so the same kernel produces both the c3=1 chart
 * (bm[0]) and the c3=rho chart (bm[1]).
 *
 * This header pulls in the point-count engine (qsimd.h).  Consumers that only
 * PROBE the sieve should include normsieve.h alone (dependency-light).
 *
 * Build (links like the retired enum_quartics_nf.c did):
 *   gcc -O3 -march=native -fopenmp <driver>.c mpzpolyutil.o cstd.o polyparse.o -lgmp
 */
#ifndef NORMSIEVE_BUILD_H
#define NORMSIEVE_BUILD_H
#include <math.h>
#include <omp.h>
#include "qsimd.h"
#include "mpzpolyutil.h"
#include "b32.h"
#include "normsieve.h"

/* set the NF-chart bit thread-safely (the build loop is OpenMP-parallel; the
 * compatible set is sparse -- ~0.13% occupancy at p=11 -- so atomic-OR
 * contention is negligible). chart routed by c[3] exactly as normsieve_set_nf. */
static inline void ns_set_nf_atomic(normsieve_t*N,const uint32_t c[15]){
    int chart=(c[3]==1u)?0:1; uint64_t x=ns_index9(c,N->p);
    __atomic_fetch_or(&N->bm[chart][x>>6],1ull<<(x&63),__ATOMIC_RELAXED);
}

/* ---- FAST build: orbit∩chart fill from compatible class reps -----------------
 * The p^9 scan tabulates an F_p^3 N3 table (p^9 entries -> ~34 min at p=11) just
 * to fill a 0.1%-occupied bitmap.  Instead: take the compatible iso-class reps
 * (already known -- e.g. tg_load_reps from the census, the cheap ~p^7 step), and
 * for each, enumerate its orbit's intersection with the NF chart directly.
 *
 * Each orbit meets the chart in ~p^3 forms (orbit dim ~p^8.9, normalization gauge
 * = x-scale + x-shears + (y,z)-Borel ~ p^5.x, so the chart-coset is ~p^3).  The
 * coset reps are the LOWER-unipotent transforms (y+=a x, z+=b x, z+=c y); applying
 * each to a rep and normalizing sweeps the chart members.  normalize() handles the
 * 6 variable-permutations and the QR chart internally, so one pass fills BOTH
 * bm[0] (c3=1) and bm[1] (c3=rho).  NO point-counting, NO qtab: the reps are
 * already certified compatible, and point counts are PGL3-invariant.
 *
 * Cost: nreps * p^3 * normalize  (p=11: ~1048 * 1331 * ~100cyc ~ 1.4e8 cyc).
 * Correctness gate: bit-for-bit identical to the p^9 scan at p=5,7 (14_fill.c). */
static uint64_t normsieve_build_from_reps(normsieve_t*N,uint32_t (*reps)[16],uint64_t nr,int nthreads){
    uint32_t p=N->p;
    if(nthreads>0) omp_set_num_threads(nthreads);
    uint64_t nset=0;
    /* coset reps for G_norm \ GL3, where the normalization gauge G_norm =
     * upper-triangular with M[0][0]=1 (x-shears, y->y+cz, y-scale, z-scale, 5-dim).
     * The cosets are covered (a superset, which is fine -- the bitmap dedups) by
     *   Weyl(6 var-perms) x x-scale(lam in F_p*) x lower-unipotent(y+=a x, z+=b x, z+=c y).
     * Each is applied to a compatible rep, then normalized into its NF chart. */
    #pragma omp parallel for schedule(dynamic,1) reduction(+:nset) collapse(2)
    for(uint64_t i=0;i<nr;i++)
    for(int s=0;s<6;s++){
        uint32_t r[15]; ns_permute(reps[i],r,NS_PERM[s]);
        for(uint32_t lam=1;lam<p;lam++)
        for(uint32_t a=0;a<p;a++)for(uint32_t b=0;b<p;b++)for(uint32_t c=0;c<p;c++){
            uint32_t f[15]; for(int k=0;k<15;k++)f[k]=r[k];
            ns_scalev(f,0,lam,p);         /* x -> lam x   (x-scale: not in the gauge) */
            ns_shear(f,1,0,a,p);          /* y -> y + a x */
            ns_shear(f,2,0,b,p);          /* z -> z + b x */
            ns_shear(f,2,1,c,p);          /* z -> z + c y */
            uint32_t g[15]; int qr;
            if(!ns_normalize(f,g,N,&qr)){ /* lands in some chart -> set its bit */
                int chart=(g[3]==1u)?0:1; uint64_t x=ns_index9(g,p);
                uint64_t old=__atomic_fetch_or(&N->bm[chart][x>>6],1ull<<(x&63),__ATOMIC_RELAXED);
                if(!((old>>(x&63))&1)) nset++;
            }
        }
    }
    return nset;
}

/* Build ONE chart: enumerate the p^9 NF slice with f3 pinned to `fixedf3`
 * (1 -> bm[0], rho -> bm[1]) and set a bit per smooth (a1,a2)-compatible form.
 * Returns the number of bits set.  Mirrors enum_quartics_nf.c's kernel exactly
 * (same count filters, same SIMD point counts) so the bitmap is the same set the
 * full enumeration would dump. */
/* the per-prime point-count tables (qtab) are EXPENSIVE to build -- the p^9
 * F_p^3 N3 table dominates (e.g. ~7s at p=7, minutes at p=11) -- so build them
 * ONCE and share across both charts.  ns_build_qtab/ns_free_qtab wrap that. */
static void ns_build_qtab(qtab_t*T,uint32_t p){ qtab_init3(T,p,1,1); }
static void ns_free_qtab(qtab_t*T){ qtab_free(T); }

static uint64_t normsieve_build_nf_chart_T(normsieve_t*N,long a1,long a2,uint32_t fixedf3,int nthreads,const qtab_t*Tp){
    uint32_t p=N->p; long P=p, lim4p=4*P;
    if(nthreads>0) omp_set_num_threads(nthreads);
    const qtab_t T=*Tp;
    uint64_t pinvb=b32_minv(p);
    uint64_t nset=0;
    #pragma omp parallel reduction(+:nset)
    {
        simd_base_t base=qsimd_base(&T);
        /* free coords: f5,f6,f8,f9 (collapsed) then f10..f14 inner; fixed
         * f0=f7=1, f1=f2=f4=0, f3=fixedf3 */
        #pragma omp for collapse(4) schedule(dynamic,1)
        for(uint32_t j5=0;j5<p;j5++)
        for(uint32_t j6=0;j6<p;j6++)
        for(uint32_t j8=0;j8<p;j8++)
        for(uint32_t j9=0;j9<p;j9++){
            uint32_t f[15];
            f[0]=1%p; f[1]=0; f[2]=0; f[3]=fixedf3; f[4]=0; f[7]=1%p;
            f[5]=j5; f[6]=j6; f[8]=j8; f[9]=j9;
            for(uint32_t j10=0;j10<p;j10++){ f[10]=j10;
            for(uint32_t j11=0;j11<p;j11++){ f[11]=j11;
            for(uint32_t j12=0;j12<p;j12++){ f[12]=j12;
            for(uint32_t j13=0;j13<p;j13++){ f[13]=j13;
            for(uint32_t j14=0;j14<p;j14++){ f[14]=j14;
                long N1=fast_N1_simd(f,&T,&base);
                long t1=P+1-N1;
                long b1=-t1-a1;
                if(b1*b1>lim4p) continue;
                long N2=fast_N2_simd2(f,&T,&base);
                long t2=P*P+1-N2;
                if(t1*t1-t2 != 2*(a2 + a1*b1 + P)) continue;
                long N3 = (p<=7) ? fast_N3_simd(f,&T,&base) : fast_N3(f,&T);
                long t3=P*P*P+1-N3;
                if(t1*t1*t1-3*t1*t2+2*t3 != -6*(2*P*a1 + a2*b1)) continue;
                long lf[15]; for(int k=0;k<15;k++)lf[k]=f[k];
                if(!b32_plane_quartic_discriminant_nonzero(lf,p,pinvb)) continue;
                ns_set_nf_atomic(N,f); nset++;
            }}}}}
        }
    }
    return nset;
}
/* convenience wrapper: build+free the qtab internally (used by the gate harnesses). */
static uint64_t normsieve_build_nf_chart(normsieve_t*N,long a1,long a2,uint32_t fixedf3,int nthreads){
    qtab_t T; ns_build_qtab(&T,N->p);
    uint64_t r=normsieve_build_nf_chart_T(N,a1,a2,fixedf3,nthreads,&T);
    ns_free_qtab(&T); return r;
}

/* Build BOTH charts (c3=1 -> bm[0], c3=rho -> bm[1]).  N must be
 * normsieve_init'd.  Returns total bits set.  Builds the qtab ONCE. */
static uint64_t normsieve_build_from_nf(normsieve_t*N,long a1,long a2,int nthreads){
    if(nthreads>0) omp_set_num_threads(nthreads);
    double t0=omp_get_wtime();
    qtab_t T; ns_build_qtab(&T,N->p);
    double ttab=omp_get_wtime();
    uint64_t n0=normsieve_build_nf_chart_T(N,a1,a2,1u%N->p,nthreads,&T);
    uint64_t n1=normsieve_build_nf_chart_T(N,a1,a2,(uint32_t)N->rho,nthreads,&T);
    ns_free_qtab(&T);
    double t1=omp_get_wtime();
    fprintf(stderr,"[normsieve p=%u] tables %.1fs + enum %.1fs = %.1fs\n",N->p,ttab-t0,t1-ttab,t1-t0);
    return n0+n1;
}

/* ---- build from a parsed target (the search path) ----------------------------
 * Instead of a single surface (a1,a2), accept an NF form iff its (N1,N2,N3)
 * lands in the target's allowed sets (key12 / key123) -- the SAME criterion the
 * raw obm_t sieve uses (tg_load_reps -> tg_in(key123)).  This makes the
 * normalized bitmap exactly { normalize(f) : f smooth, compatible } = the raw
 * sieve's set (Gate 1 equivalence by construction) and needs no surface-invariant
 * reconstruction.  Requires g3target.h (tg_prime_t / tg_N* / tg_in). */
#ifdef G3TARGET_H
static uint64_t normsieve_build_target_chart_T(normsieve_t*N,const tg_prime_t*Q,uint32_t fixedf3,int nthreads,const qtab_t*Tp){
    uint32_t p=N->p;
    if(nthreads>0) omp_set_num_threads(nthreads);
    const qtab_t T=*Tp;
    uint64_t pinvb=b32_minv(p);
    uint64_t nset=0;
    #pragma omp parallel reduction(+:nset)
    {
        simd_base_t base=qsimd_base(&T);
        #pragma omp for collapse(4) schedule(dynamic,1)
        for(uint32_t j5=0;j5<p;j5++)
        for(uint32_t j6=0;j6<p;j6++)
        for(uint32_t j8=0;j8<p;j8++)
        for(uint32_t j9=0;j9<p;j9++){
            uint32_t f[15];
            f[0]=1%p; f[1]=0; f[2]=0; f[3]=fixedf3; f[4]=0; f[7]=1%p;
            f[5]=j5; f[6]=j6; f[8]=j8; f[9]=j9;
            for(uint32_t j10=0;j10<p;j10++){ f[10]=j10;
            for(uint32_t j11=0;j11<p;j11++){ f[11]=j11;
            for(uint32_t j12=0;j12<p;j12++){ f[12]=j12;
            for(uint32_t j13=0;j13<p;j13++){ f[13]=j13;
            for(uint32_t j14=0;j14<p;j14++){ f[14]=j14;
                /* staged (N1,N2,N3) acceptance vs the target -- mirrors
                 * battery_check / the raw-sieve census filter exactly */
                long long N1=fast_N1_simd(f,&T,&base);
                int ok=(N1>=0&&N1<512)?Q->n1ok[N1]:(N1>=Q->n1lo&&N1<=Q->n1hi);
                if(!ok) continue;
                long long N2=fast_N2_simd2(f,&T,&base);
                if(!tg_in(Q->key12,Q->n12,((uint64_t)N1<<24)|(uint64_t)N2)) continue;
                long long N3=(p<=7)?fast_N3_simd(f,&T,&base):fast_N3(f,&T);
                if(!tg_in(Q->key123,Q->n123,((uint64_t)N1<<44)|((uint64_t)N2<<22)|(uint64_t)N3)) continue;
                long lf[15]; for(int k=0;k<15;k++)lf[k]=f[k];
                if(!b32_plane_quartic_discriminant_nonzero(lf,p,pinvb)) continue;
                ns_set_nf_atomic(N,f); nset++;
            }}}}}
        }
    }
    return nset;
}
/* convenience wrapper: build+free the qtab internally (used by the gate harnesses). */
static uint64_t normsieve_build_target_chart(normsieve_t*N,const tg_prime_t*Q,uint32_t fixedf3,int nthreads){
    qtab_t T; ns_build_qtab(&T,N->p);
    uint64_t r=normsieve_build_target_chart_T(N,Q,fixedf3,nthreads,&T);
    ns_free_qtab(&T); return r;
}
#endif /* G3TARGET_H */

/* Build-or-load with $TMPDIR caching keyed (p,a1,a2,twist).  N must be
 * normsieve_init'd.  Returns 0 if loaded from cache, >0 = bits built, <0 error. */
static long normsieve_build_cached(normsieve_t*N,long a1,long a2,int twist,int nthreads){
    char path[1024]; normsieve_cache_path(path,sizeof path,N->p,a1,a2,twist);
    if(normsieve_load(N,path,a1,a2,twist)==0){
        fprintf(stderr,"[normsieve p=%u a1=%ld a2=%ld] loaded cache %s\n",N->p,a1,a2,path);
        return 0;
    }
    double t0=omp_get_wtime();
    uint64_t nset=normsieve_build_from_nf(N,a1,a2,nthreads);
    double t1=omp_get_wtime();
    fprintf(stderr,"[normsieve p=%u a1=%ld a2=%ld] built %llu bits in %.1fs\n",
            N->p,a1,a2,(unsigned long long)nset,t1-t0);
    if(normsieve_save(N,path,a1,a2,twist)==0)
        fprintf(stderr,"[normsieve p=%u] cached -> %s\n",N->p,path);
    else
        fprintf(stderr,"[normsieve p=%u] WARNING: cache write failed (%s)\n",N->p,path);
    return (long)(nset?nset:1);
}
#endif /* NORMSIEVE_BUILD_H */
