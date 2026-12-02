/* g3target.h - target handling for the CRT search driver:
 *   - parse a target file of compatible L-poly data per prime:
 *       lines "p a1 a2 a3"  (full triple: usable as constraint or N2/N3 battery)
 *       or    "p a1"        (a1-only: N1 battery / final verification)
 *     (one line per compatible triple; the cover/b1 arithmetic and twist-sign
 *      conventions live in whatever produced the file)
 *   - load census reps (isoclass_reps_pP.txt) matching a prime's triple set
 *   - generate p=3 reps DIRECTLY from the target (brute 3^15 scan + orbit
 *     dedup + exact local mass certificate), sidestepping the open p=3 census
 *     bug entirely
 *   - convert (a1,a2,a3) <-> (N1,N2,N3) and build the battery's allowed-sets
 *
 * Include order: pcount.c (PCOUNT_NO_MAIN), qfrob.h, orbit.h, crt.h, then this.
 */
#ifndef G3TARGET_H
#define G3TARGET_H

#define TG_MAXTR 1024   /* >= 2*(2*sqrt(p))+1 twist triples; p<=1009 needs <=254 */

typedef struct { int64_t a1,a2,a3; int full; } tg_triple_t;
typedef struct {
    uint32_t p; int ntr; int nfull;
    tg_triple_t tr[TG_MAXTR];
    uint8_t  n1ok[512];               /* allowed N1 values (N1 <= p+1+6 sqrt p < 512 for p<=73) */
    int64_t n1lo,n1hi;                /* allowed-N1 window [min,max] -- works at ANY p
                                         (the b-expansion makes the allowed set a
                                         contiguous range; large-p pairs use this
                                         instead of the n1ok[512] bitmap) */
    int64_t c1mid;                       /* midpoint of the a1 range = c1 of A */
    int64_t c1deg;                       /* degenerate-window center (bad-model courtesy);
                                            = c1mid by default -- --E overrides it to the
                                            surface a1 (build_target), since the fixed
                                            triple's A1 = a1+b is the wrong center */
    uint64_t key12[TG_MAXTR]; int n12;   /* sorted (N1<<24|N2), full triples only */
    uint64_t key123[TG_MAXTR]; int n123; /* sorted (N1<<44|N2<<22|N3), full triples only */
} tg_prime_t;
typedef struct { int np; tg_prime_t P[256]; } target_t;   /* up to 256 primes (pairs to ~1000) */

/* L-poly coefficients -> point counts (genus-3: s_k = p^k+1-N_k) */
static inline int64_t tg_N1(uint32_t p,int64_t a1){ return (int64_t)p+1+a1; }
static inline int64_t tg_N2(uint32_t p,int64_t a1,int64_t a2){ return (int64_t)p*p+1-(a1*a1-2*a2); }
static inline int64_t tg_N3(uint32_t p,int64_t a1,int64_t a2,int64_t a3){
    return (int64_t)p*p*p+1+3*a3+a1*a1*a1-3*a1*a2; }

static int tg_cmp_u64(const void*a,const void*b){
    uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b; return x<y?-1:(x>y?1:0); }
static int tg_in(const uint64_t*v,int n,uint64_t k){
    int lo=0,hi=n-1; while(lo<=hi){ int m=(lo+hi)/2; if(v[m]==k)return 1; if(v[m]<k)lo=m+1; else hi=m-1; } return 0; }

static tg_prime_t* tg_get(target_t*T,uint32_t p,int create){
    for(int i=0;i<T->np;i++) if(T->P[i].p==p) return &T->P[i];
    if(!create) return NULL;
    tg_prime_t*Q=&T->P[T->np++]; memset(Q,0,sizeof *Q); Q->p=p; return Q;
}
/* derive allowed-sets from the triple lists (call once after parsing) */
static void tg_derive(target_t*T){
    for(int i=0;i<T->np;i++){ tg_prime_t*Q=&T->P[i];
        int64_t a1mn=1<<30,a1mx=-(1<<30);
        for(int j=0;j<Q->ntr;j++){ if(Q->tr[j].a1<a1mn)a1mn=Q->tr[j].a1; if(Q->tr[j].a1>a1mx)a1mx=Q->tr[j].a1; }
        Q->c1mid=(a1mn+a1mx)/2;
        Q->c1deg=Q->c1mid;
        Q->n1lo=tg_N1(Q->p,a1mn); Q->n1hi=tg_N1(Q->p,a1mx);   /* contiguous N1 window */
        for(int j=0;j<Q->ntr;j++){ tg_triple_t*t=&Q->tr[j];
            int64_t N1=tg_N1(Q->p,t->a1);
            if(N1>=0&&N1<512) Q->n1ok[N1]=1;
            if(t->full){
                int64_t N2=tg_N2(Q->p,t->a1,t->a2),N3=tg_N3(Q->p,t->a1,t->a2,t->a3);
                Q->key12[Q->n12++]=((uint64_t)N1<<24)|(uint64_t)N2;
                Q->key123[Q->n123++]=((uint64_t)N1<<44)|((uint64_t)N2<<22)|(uint64_t)N3;
                Q->nfull++; } }
        qsort(Q->key12,Q->n12,sizeof(uint64_t),tg_cmp_u64);
        qsort(Q->key123,Q->n123,sizeof(uint64_t),tg_cmp_u64);
    }
}
static int tg_parse(target_t*T,const char*path){
    FILE*f=fopen(path,"r"); if(!f)return 0;
    char line[256]; memset(T,0,sizeof *T);
    while(fgets(line,sizeof line,f)){
        if(line[0]=='#'||line[0]=='\n')continue;
        long long p,a1,a2,a3; int n=sscanf(line,"%lld %lld %lld %lld",&p,&a1,&a2,&a3);
        if(n<2)continue;
        tg_prime_t*Q=tg_get(T,(uint32_t)p,1);
        tg_triple_t*t=&Q->tr[Q->ntr++];
        t->a1=a1; t->a2=(n>=4)?a2:0; t->a3=(n>=4)?a3:0; t->full=(n>=4);
    }
    fclose(f); tg_derive(T); return 1;
}

/* ---- rep loading: stream a reps file, keep triple matches ----
 * The file is either the prebuilt census isoclass_reps_pP.txt OR an on-demand
 * `isoclass -T -o` output (same format: "c0,..,c14 : N1 N2 N3 : a1 a2 a3 : aut").
 * SOUNDNESS: *ok distinguishes "file unavailable / unreadable" (load FAILURE ->
 * *ok=0; the caller MUST abort -- proceeding would silently generate 0 forms and
 * report a false "0 candidates") from "file read OK, 0 matching reps" (*ok=1,
 * n may be 0 = genuinely no compatible class at p -> a CERTIFIED 0). */
static uint64_t tg_load_repsfile(const char*path,const tg_prime_t*Q,uint32_t (**out)[16],int*ok){
    FILE*f=fopen(path,"r");
    if(!f){ if(ok)*ok=0; *out=NULL; fprintf(stderr,"tg_load_repsfile: cannot open %s\n",path); return 0; }
    uint64_t cap=4096,n=0; uint32_t (*v)[16]=malloc(sizeof(uint32_t[16])*cap);
    char line[512];
    while(fgets(line,sizeof line,f)){
        if(line[0]=='#')continue;
        char*s=line; uint32_t c[15];
        for(int i=0;i<15;i++){ c[i]=(uint32_t)strtol(s,&s,10); if(*s==',')s++; }
        /* " : N1 N2 N3 : a1 a2 a3 : aut" -> compare on the N-triple directly */
        long long N1,N2,N3;
        s=strchr(s,':'); if(!s)continue; N1=strtoll(s+1,&s,10); N2=strtoll(s,&s,10); N3=strtoll(s,&s,10);
        uint64_t k=((uint64_t)N1<<44)|((uint64_t)N2<<22)|(uint64_t)N3;
        if(!tg_in(Q->key123,Q->n123,k))continue;
        if(n==cap){ cap*=2; v=realloc(v,sizeof(uint32_t[16])*cap); }
        for(int i=0;i<15;i++)v[n][i]=c[i]; v[n][15]=0; n++;
    }
    fclose(f); if(ok)*ok=1; *out=v; return n;
}
static uint64_t tg_load_reps_ck(const char*census_dir,const tg_prime_t*Q,uint32_t (**out)[16],int*ok){
    char path[512]; snprintf(path,sizeof path,"%s/isoclass_reps_p%u.txt",census_dir,Q->p);
    return tg_load_repsfile(path,Q,out,ok);
}
/* back-compat 3-arg wrapper (selftest etc.): ignores the load-ok status */
static uint64_t tg_load_reps(const char*census_dir,const tg_prime_t*Q,uint32_t (**out)[16]){
    return tg_load_reps_ck(census_dir,Q,out,NULL);
}

/* ---- exact p=3 point counts ----
 * The cubic-root-table kernels (count_quartic_fp2_u16 / pcount_N3_simd) divide
 * by 27*At^3 in the generic case, and 27 == 0 mod 3: they are NOT valid at p=3
 * (a strong candidate for the root cause of the old p=3 census over-count --
 * orbit members get inconsistent N2/N3, splitting classes).  At p=3 we count
 * exactly: #X(F_9) by direct evaluation over F_9 = F_3[i], i^2 = -1 (-1 is a
 * nonresidue mod 3), and #X(F_27) via q3_rational_points (brute Horner). */
static inline void g3_f9_mul(int a,int b,int c,int d,int*e,int*f){   /* (a+bi)(c+di) */
    *e=((a*c-b*d)%3+3)%3; *f=((a*d+b*c)%3+3)%3; }
static int g3_f9_eval_zero(const uint32_t g[15],int xr,int xi,int yr,int yi,int zr,int zi){
    int pr[3][5][2];                                 /* powers of x,y,z in F_9 */
    int v[3][2]={{xr,xi},{yr,yi},{zr,zi}};
    for(int t=0;t<3;t++){ pr[t][0][0]=1; pr[t][0][1]=0;
        for(int k=1;k<5;k++) g3_f9_mul(pr[t][k-1][0],pr[t][k-1][1],v[t][0],v[t][1],&pr[t][k][0],&pr[t][k][1]); }
    int sr=0,si=0;
    for(int m=0;m<15;m++){ if(!g[m])continue;
        int a=QMON[m][0],b=QMON[m][1],c=QMON[m][2],tr,ti,ur,ui;
        g3_f9_mul(pr[0][a][0],pr[0][a][1],pr[1][b][0],pr[1][b][1],&tr,&ti);
        g3_f9_mul(tr,ti,pr[2][c][0],pr[2][c][1],&ur,&ui);
        sr=(sr+(int)g[m]*ur)%3; si=(si+(int)g[m]*ui)%3; }
    return sr==0&&si==0;
}
static int g3_n2_p3(const uint32_t g[15]){           /* #X(F_9), projective */
    int n=0;
    for(int yr=0;yr<3;yr++)for(int yi=0;yi<3;yi++)
    for(int zr=0;zr<3;zr++)for(int zi=0;zi<3;zi++)
        if(g3_f9_eval_zero(g,1,0,yr,yi,zr,zi))n++;
    for(int zr=0;zr<3;zr++)for(int zi=0;zi<3;zi++)
        if(g3_f9_eval_zero(g,0,0,1,0,zr,zi))n++;
    if(g3_f9_eval_zero(g,0,0,0,0,1,0))n++;
    return n;
}
static int g3_n3_p3(const uint32_t g[15],const field_t*F3){   /* #X(F_27) */
    fp3 pts[128][3]; return q3_rational_points(g,F3,pts,128);
}

/* ---- p=3 reps directly from the target: brute 3^15 + orbit dedup + certificate ----
 * (uses the EXACT p=3 counts above; the census kernels are not trusted at 3) */
typedef struct { uint32_t (*v)[16]; uint64_t n,cap; } tg_flist_t;
static uint64_t tg_p3_reps(const tg_prime_t*Q3,const field_t*F3,prime_data_u16_t*qd3,
                           pcd_t*pd3,uint64_t pinv3,uint32_t (**out)[16]){
    const uint32_t p=3; const uint64_t TOT=14348907ull; /* 3^15 */
    int NT=omp_get_max_threads();
    tg_flist_t*FL=calloc(NT,sizeof(tg_flist_t));
    uint64_t mm2=0,mm3=0,msamp=0;   /* diagnostic: fast kernels vs exact counts */
    #pragma omp parallel
    {
        int tid=omp_get_thread_num(); tg_flist_t*L=&FL[tid];
        #pragma omp for schedule(dynamic,4096) reduction(+:mm2,mm3,msamp)
        for(uint64_t idx=1;idx<TOT;idx++){
            uint32_t f[15]; uint64_t x=idx;
            for(int i=0;i<15;i++){ f[i]=(uint32_t)(x%3); x/=3; }
            long lf[15]; for(int i=0;i<15;i++)lf[i]=f[i];
            if(!b32_plane_quartic_discriminant_nonzero(lf,p,pinv3))continue;
            if(idx%997==0){   /* sampled kernel-vs-exact diagnostic */
                uint16_t fc[15]; for(int i=0;i<15;i++)fc[i]=(uint16_t)f[i];
                msamp++;
                if((long long)count_quartic_fp2_u16(fc,qd3)!=(long long)g3_n2_p3(f))mm2++;
                if((long long)pcount_N3_simd(f,pd3)!=(long long)g3_n3_p3(f,F3))mm3++;
            }
            uint32_t P[256][3]; int N1=q_rational_points(f,F3,P);
            if(N1>=512||!Q3->n1ok[N1])continue;
            long long N2=g3_n2_p3(f);
            long long N3=g3_n3_p3(f,F3);
            uint64_t k=((uint64_t)N1<<44)|((uint64_t)N2<<22)|(uint64_t)N3;
            if(!tg_in(Q3->key123,Q3->n123,k))continue;
            if(L->n==L->cap){ L->cap=L->cap?2*L->cap:4096; L->v=realloc(L->v,sizeof(uint32_t[16])*L->cap); }
            for(int i=0;i<15;i++)L->v[L->n][i]=f[i]; L->v[L->n][15]=0; L->n++;
        }
    }
    uint64_t nc=0; for(int t=0;t<NT;t++)nc+=FL[t].n;
    if(msamp)fprintf(stderr,"  p=3 kernel check (%llu smooth samples): N2 fast!=exact %llu, N3 fast!=exact %llu\n",
        (unsigned long long)msamp,(unsigned long long)mm2,(unsigned long long)mm3);
    /* orbit dedup: first unmarked compatible form = rep; mark its whole orbit */
    obm_t vis; obm_init(&vis,3);
    uint64_t cap=64,nrep=0; uint32_t (*reps)[16]=malloc(sizeof(uint32_t[16])*cap);
    for(int t=0;t<NT;t++)for(uint64_t i=0;i<FL[t].n;i++){
        if(obm_test(&vis,FL[t].v[i]))continue;
        orbit_run(FL[t].v[i],F3,0,orbit_pairs(3),obm_cb,&vis);
        if(nrep==cap){ cap*=2; reps=realloc(reps,sizeof(uint32_t[16])*cap); }
        memcpy(reps[nrep],FL[t].v[i],sizeof(uint32_t[16])); nrep++;
    }
    /* exact local certificates:
     * (a) popcount(bitmap) == #compatible forms found (scan == union of orbits,
     *     no aut needed);
     * (b) sum |GL3|/aut == popcount, with aut by BRUTE GL3 stabilizer counting
     *     (q_brute_Sf) -- q_count_aut is NOT trusted at p=3 (the known census
     *     over-count reproduces as an aut UNDERCOUNT through that path). */
    uint64_t pc=obm_popcount(&vis);
    if(pc!=nc){ fprintf(stderr,"tg_p3_reps: CERT(a) FAIL bitmap=%llu compat-forms=%llu\n",
        (unsigned long long)pc,(unsigned long long)nc); abort(); }
    uint64_t gl3=orbit_gl3(3),sum=0;
    for(uint64_t r=0;r<nrep;r++){ uint32_t g[15]; for(int i=0;i<15;i++)g[i]=reps[r][i];
        long a=(long)(q_brute_Sf(g,g,F3,NULL,1)/(long)(p-1));
        if(a<1){ fprintf(stderr,"tg_p3_reps: brute aut failed\n"); abort(); }
        long aq=q_count_aut(g,F3);
        if(aq!=a)fprintf(stderr,"  p=3 aut diag: rep %llu q_count_aut=%ld brute=%ld\n",
            (unsigned long long)r,aq,a);
        sum+=gl3/(uint64_t)a; }
    if(sum!=nc){ fprintf(stderr,"tg_p3_reps: CERT(b) FAIL sum-orbits=%llu compat-forms=%llu\n",
        (unsigned long long)sum,(unsigned long long)nc); abort(); }
    fprintf(stderr,"  p=3 reps: %llu compatible forms -> %llu classes (popcount + brute-orbit certificates PASS)\n",
        (unsigned long long)nc,(unsigned long long)nrep);
    for(int t=0;t<NT;t++)free(FL[t].v);
    free(FL); obm_free(&vis);
    *out=reps; return nrep;
}

/* ---- p=2 compatible list: brute count-filter over all 2^15 forms ----
 * For X with good reduction at 2 the quartic model's residue is either
 *  (a) a SMOOTH plane quartic with the glue counts (non-hyperelliptic
 *      reduction): smoothness via b32's dedicated 2^15-entry table (A.V.S.),
 *      counts by exact F_2/F_4/F_8 evaluation; or
 *  (b) the SQUARE OF A CONIC (hyperelliptic reduction; the canonical map is
 *      2:1 onto a conic, and in char 2, q^2 lives on the even-monomial
 *      positions {x^4,x^2y^2,x^2z^2,y^4,y^2z^2,z^4}): all 63 nonzero squares
 *      are admitted (their point counts are the conic's, not the curve's, so
 *      no count filter applies).
 * The union is GL3(F_2)-closed and covers both good-reduction cases. */
static inline int g2_f4mul(int a,int b){              /* F_4 = F_2[w]/(w^2+w+1) */
    static const int T[4][4]={{0,0,0,0},{0,1,2,3},{0,2,3,1},{0,3,1,2}}; return T[a][b]; }
static inline int g2_f8mul(int a,int b){              /* F_8 = F_2[t]/(t^3+t+1) */
    static const int T[8][8]={
        {0,0,0,0,0,0,0,0},{0,1,2,3,4,5,6,7},{0,2,4,6,3,1,7,5},{0,3,6,5,7,4,1,2},
        {0,4,3,7,6,2,5,1},{0,5,1,4,2,7,3,6},{0,6,7,1,5,3,2,4},{0,7,5,2,1,6,4,3}};
    return T[a][b]; }
static int g2_eval_zero(const uint32_t g[15],int x,int y,int z,int q,int(*mul)(int,int)){
    int pw[3][5],v[3]={x,y,z}; (void)q;
    for(int t=0;t<3;t++){ pw[t][0]=1; for(int k=1;k<5;k++)pw[t][k]=mul(pw[t][k-1],v[t]); }
    int s=0;
    for(int m=0;m<15;m++){ if(!g[m])continue;
        int a=QMON[m][0],b=QMON[m][1],c=QMON[m][2];
        s^=mul(mul(pw[0][a],pw[1][b]),pw[2][c]); }   /* char 2: add = xor */
    return s==0;
}
static inline int g2_f2mul(int a,int b){ return a&b; }
static void g2_counts(const uint32_t g[15],long long*N1,long long*N2,long long*N3){
    long long out[3];
    int (*muls[3])(int,int)={g2_f2mul,g2_f4mul,g2_f8mul};
    int qs[3]={2,4,8};
    for(int t=0;t<3;t++){ int q=qs[t]; int(*mul)(int,int)=muls[t]; long long n=0;
        for(int y=0;y<q;y++)for(int z=0;z<q;z++) if(g2_eval_zero(g,1,y,z,q,mul))n++;
        for(int z=0;z<q;z++) if(g2_eval_zero(g,0,1,z,q,mul))n++;
        if(g2_eval_zero(g,0,0,1,q,mul))n++;
        out[t]=n; }
    *N1=out[0]; *N2=out[1]; *N3=out[2];
}
static int tg_p2_lax=0;   /* 1: admit count-matching singular forms as well */
static uint64_t tg_p2_list(const tg_prime_t*Q2,uint32_t (**out)[16]){
    uint64_t n=0; uint32_t (*v)[16]=aligned_alloc(64,sizeof(uint32_t[16])*32768);
    uint64_t pinv2=b32_minv2(2);
    for(uint32_t idx=1;idx<32768;idx++){
        uint32_t f[15]; for(int i=0;i<15;i++)f[i]=(idx>>i)&1;
        long lf[15]; for(int i=0;i<15;i++)lf[i]=(long)f[i];
        int sm=b32_plane_quartic_discriminant_nonzero(lf,2,pinv2);
        if(!sm&&!tg_p2_lax)continue;          /* lax mode: keep count-matching singular forms too */
        long long N1,N2,N3; g2_counts(f,&N1,&N2,&N3);
        uint64_t k=((uint64_t)N1<<44)|((uint64_t)N2<<22)|(uint64_t)N3;
        if(!tg_in(Q2->key123,Q2->n123,k))continue;
        for(int i=0;i<15;i++)v[n][i]=f[i]; v[n][15]=0; n++;
    }
    uint64_t nsm=n;
    static const int SQPOS[6]={0,3,5,10,12,14};   /* x^2,xy,xz,y^2,yz,z^2 squared */
    for(uint32_t m=1;m<64;m++){
        for(int i=0;i<16;i++)v[n][i]=0;
        for(int b=0;b<6;b++) if((m>>b)&1) v[n][SQPOS[b]]=1;
        n++;
    }
    fprintf(stderr,"  p=2 list: %llu smooth count-matched + 63 conic-squares = %llu forms\n",
        (unsigned long long)nsm,(unsigned long long)n);
    *out=v; return n;
}

/* ---- point counts of an integer quartic mod p (plant mode + battery N2/N3) ----
 * returns 0 on bad reduction, else fills N1,N2,N3 (N2/N3 only if want23) */
typedef struct { uint32_t p; field_t F; prime_data_u16_t qd; pcd_t pd; uint64_t pinv; } tg_ctx_t;
static void tg_ctx_init(tg_ctx_t*C,uint32_t p){
    C->p=p; field_init(&C->F,p); prime_data_u16_init(&C->qd,p); pcd_init(&C->pd,p,1);
    C->pinv=b32_minv2(p);
}
static int tg_counts(const tg_ctx_t*C,const int64_t X[15],int want23,
                     long long*N1,long long*N2,long long*N3){
    uint32_t f[15]; long lf[15];
    for(int q=0;q<15;q++){ int64_t x=X[q]%(int64_t)C->p; if(x<0)x+=C->p; f[q]=(uint32_t)x; lf[q]=(long)f[q]; }
    if(!b32_plane_quartic_discriminant_nonzero(lf,C->p,C->pinv)) return 0;
    uint32_t P[256][3]; *N1=q_rational_points(f,&C->F,P);
    if(want23){
        if(C->p==3){ *N2=g3_n2_p3(f); *N3=g3_n3_p3(f,&C->F); }   /* kernels invalid at 3 */
        else {
            uint16_t fc[15]; for(int q=0;q<15;q++)fc[q]=(uint16_t)f[q];
            *N2=count_quartic_fp2_u16(fc,(prime_data_u16_t*)&C->qd);
            *N3=(long long)pcount_N3_simd(f,(pcd_t*)&C->pd);
        }
    }
    return 1;
}
#endif /* G3TARGET_H */
