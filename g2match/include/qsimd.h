/* qsimd.h - AVX-512 SIMD point counting (16 y0-lanes) for the f0=1 patch,
 * using the depressed-quartic root-count tables from qtables.h. */
#ifndef QSIMD_H
#define QSIMD_H
#include "simd512.h"   /* the AVX-512 intrinsics, or their AVX2/SSE2 versions */
#include "qtables.h"
#if SIMD512_AVX512
#include "quartic_simd.h"

static inline simd_base_t qsimd_base(const qtab_t*T){
    simd_base_t b;
    uint32_t p=T->p;
    uint32_t pinv32=(uint32_t)((((uint64_t)1)<<32)/p);
    b.p_vec=_mm512_set1_epi32((int)p);
    b.r_vec=_mm512_set1_epi32((int)T->F.r2);
    b.pinv32_vec=_mm512_set1_epi32((int)pinv32);
    b.zero_vec=_mm512_setzero_si512();
    b.mask_hi32x64=_mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    return b;
}
/* add broadcast constant (cst<p) to reduced vector (a<p) mod p */
static inline __m512i qv_addc(__m512i a,__m512i cst,__m512i p_vec){
    __m512i s=_mm512_add_epi32(a,cst);
    __mmask16 m=_mm512_cmpge_epu32_mask(s,p_vec);
    return _mm512_mask_sub_epi32(s,m,s,p_vec);
}
/* component-wise add/sub mod p (a,b reduced) */
static inline __m512i qv_addp(__m512i a,__m512i b,__m512i p){ __m512i s=_mm512_add_epi32(a,b); __mmask16 m=_mm512_cmpge_epu32_mask(s,p); return _mm512_mask_sub_epi32(s,m,s,p);}
static inline __m512i qv_subp(__m512i a,__m512i b,__m512i p){ __mmask16 m=_mm512_cmplt_epu32_mask(a,b); __m512i s=_mm512_sub_epi32(a,b); return _mm512_mask_add_epi32(s,m,s,p);}

/* SIMD N1 for an f0=1 curve (p<=16: one vector covers all y in F_p). tabFp. */
static uint32_t fast_N1_simd(const uint32_t f[15],const qtab_t*T,const simd_base_t*base){
    uint32_t p=T->p; simd_base_t*c=(simd_base_t*)base;
    __m512i p_vec=base->p_vec, bytemask=_mm512_set1_epi32(0xFF);
    __m512i c_3inv8=_mm512_set1_epi32((int)T->s_3inv8), c_inv2=_mm512_set1_epi32((int)T->s_inv2);
    __m512i c_inv8=_mm512_set1_epi32((int)T->s_inv8),  c_inv4=_mm512_set1_epi32((int)T->s_inv4);
    __m512i c_inv16=_mm512_set1_epi32((int)T->s_inv16),c_3inv256=_mm512_set1_epi32((int)T->s_3inv256);
    __m512i F1=_mm512_set1_epi32((int)f[1]),F2=_mm512_set1_epi32((int)f[2]),F3=_mm512_set1_epi32((int)f[3]);
    __m512i F4=_mm512_set1_epi32((int)f[4]),F5=_mm512_set1_epi32((int)f[5]),F6=_mm512_set1_epi32((int)f[6]);
    __m512i F7=_mm512_set1_epi32((int)f[7]),F8=_mm512_set1_epi32((int)f[8]),F9=_mm512_set1_epi32((int)f[9]);
    __m512i F10=_mm512_set1_epi32((int)f[10]),F11=_mm512_set1_epi32((int)f[11]),F12=_mm512_set1_epi32((int)f[12]);
    __m512i F13=_mm512_set1_epi32((int)f[13]),F14=_mm512_set1_epi32((int)f[14]);
    __m512i y=_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    __mmask16 mask=(__mmask16)((1u<<p)-1);
    __m512i y2=vmod_p(_mm512_mullo_epi32(y,y),c), y3=vmod_p(_mm512_mullo_epi32(y2,y),c), y4=vmod_p(_mm512_mullo_epi32(y2,y2),c);
    __m512i B=qv_addc(vmod_p(_mm512_mullo_epi32(y,F1),c),F2,p_vec);
    __m512i C=qv_addc(qv_addp(vmod_p(_mm512_mullo_epi32(y2,F3),c),vmod_p(_mm512_mullo_epi32(y,F4),c),p_vec),F5,p_vec);
    __m512i D=qv_addc(qv_addp(qv_addp(vmod_p(_mm512_mullo_epi32(y3,F6),c),vmod_p(_mm512_mullo_epi32(y2,F7),c),p_vec),vmod_p(_mm512_mullo_epi32(y,F8),c),p_vec),F9,p_vec);
    __m512i E=qv_addc(qv_addp(qv_addp(qv_addp(vmod_p(_mm512_mullo_epi32(y4,F10),c),vmod_p(_mm512_mullo_epi32(y3,F11),c),p_vec),vmod_p(_mm512_mullo_epi32(y2,F12),c),p_vec),vmod_p(_mm512_mullo_epi32(y,F13),c),p_vec),F14,p_vec);
    __m512i B2=vmod_p(_mm512_mullo_epi32(B,B),c), B3=vmod_p(_mm512_mullo_epi32(B2,B),c), B4=vmod_p(_mm512_mullo_epi32(B2,B2),c);
    __m512i P=qv_subp(C,vmod_p(_mm512_mullo_epi32(B2,c_3inv8),c),p_vec);
    __m512i BC=vmod_p(_mm512_mullo_epi32(B,C),c);
    __m512i Q=qv_addp(qv_subp(D,vmod_p(_mm512_mullo_epi32(BC,c_inv2),c),p_vec),vmod_p(_mm512_mullo_epi32(B3,c_inv8),c),p_vec);
    __m512i BD=vmod_p(_mm512_mullo_epi32(B,D),c), B2C=vmod_p(_mm512_mullo_epi32(B2,C),c);
    __m512i R=qv_subp(qv_addp(qv_subp(E,vmod_p(_mm512_mullo_epi32(BD,c_inv4),c),p_vec),vmod_p(_mm512_mullo_epi32(B2C,c_inv16),c),p_vec),vmod_p(_mm512_mullo_epi32(B4,c_3inv256),c),p_vec);
    __m512i idx=_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_mullo_epi32(P,p_vec),Q),p_vec),R);
    __m512i raw=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),mask,idx,T->tabFp,1);
    uint32_t total=(uint32_t)_mm512_reduce_add_epi32(_mm512_and_si512(raw,bytemask));
    total+=qlook_fp(T,f[1],f[3],f[6],f[10]);
    return total;
}

/* SIMD N2 for an f0=1 curve. Tables: tabFp2 (must be padded by >=4 bytes). */
static uint32_t fast_N2_simd(const uint32_t f[15],const qtab_t*T,const simd_base_t*base){
    uint32_t p=T->p, M=p*p;
    __m512i p_vec=base->p_vec, M_vec=_mm512_set1_epi32((int)M), bytemask=_mm512_set1_epi32(0xFF);
    __m512i c_3inv8=_mm512_set1_epi32((int)T->s_3inv8),  c_inv2=_mm512_set1_epi32((int)T->s_inv2);
    __m512i c_inv8=_mm512_set1_epi32((int)T->s_inv8),    c_inv4=_mm512_set1_epi32((int)T->s_inv4);
    __m512i c_inv16=_mm512_set1_epi32((int)T->s_inv16),  c_3inv256=_mm512_set1_epi32((int)T->s_3inv256);
    __m512i F1=_mm512_set1_epi32((int)f[1]),F2=_mm512_set1_epi32((int)f[2]),F3=_mm512_set1_epi32((int)f[3]);
    __m512i F4=_mm512_set1_epi32((int)f[4]),F5=_mm512_set1_epi32((int)f[5]),F6=_mm512_set1_epi32((int)f[6]);
    __m512i F7=_mm512_set1_epi32((int)f[7]),F8=_mm512_set1_epi32((int)f[8]),F9=_mm512_set1_epi32((int)f[9]);
    __m512i F10=_mm512_set1_epi32((int)f[10]),F11=_mm512_set1_epi32((int)f[11]),F12=_mm512_set1_epi32((int)f[12]);
    __m512i F13=_mm512_set1_epi32((int)f[13]),F14=_mm512_set1_epi32((int)f[14]);
    __m512i offs=_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    uint32_t total=0;
    for(uint32_t im=0;im<p;im++){
        for(uint32_t re=0;re<p;re+=16){
            uint32_t lanes=(re+16<=p)?16:(p-re);
            __mmask16 mask=(lanes==16)?(__mmask16)0xFFFF:(__mmask16)((1u<<lanes)-1);
            vfp2_t y; y.a=_mm512_add_epi32(_mm512_set1_epi32((int)re),offs); y.b=_mm512_set1_epi32((int)im);
            vfp2_t y2=vfp2_mul(y,y,(simd_base_t*)base), y3=vfp2_mul(y2,y,(simd_base_t*)base), y4=vfp2_mul(y2,y2,(simd_base_t*)base);
            vfp2_t B=vfp2_smul(y,F1,(simd_base_t*)base); B.a=qv_addc(B.a,F2,p_vec);
            vfp2_t C=vfp2_smul(y2,F3,(simd_base_t*)base);
            C=vfp2_add(C,vfp2_smul(y,F4,(simd_base_t*)base),(simd_base_t*)base); C.a=qv_addc(C.a,F5,p_vec);
            vfp2_t D=vfp2_smul(y3,F6,(simd_base_t*)base);
            D=vfp2_add(D,vfp2_smul(y2,F7,(simd_base_t*)base),(simd_base_t*)base);
            D=vfp2_add(D,vfp2_smul(y,F8,(simd_base_t*)base),(simd_base_t*)base); D.a=qv_addc(D.a,F9,p_vec);
            vfp2_t E=vfp2_smul(y4,F10,(simd_base_t*)base);
            E=vfp2_add(E,vfp2_smul(y3,F11,(simd_base_t*)base),(simd_base_t*)base);
            E=vfp2_add(E,vfp2_smul(y2,F12,(simd_base_t*)base),(simd_base_t*)base);
            E=vfp2_add(E,vfp2_smul(y,F13,(simd_base_t*)base),(simd_base_t*)base); E.a=qv_addc(E.a,F14,p_vec);
            vfp2_t B2=vfp2_mul(B,B,(simd_base_t*)base), B3=vfp2_mul(B2,B,(simd_base_t*)base), B4=vfp2_mul(B2,B2,(simd_base_t*)base);
            vfp2_t P=vfp2_sub(C,vfp2_smul(B2,c_3inv8,(simd_base_t*)base),(simd_base_t*)base);
            vfp2_t BC=vfp2_mul(B,C,(simd_base_t*)base);
            vfp2_t Q=vfp2_add(vfp2_sub(D,vfp2_smul(BC,c_inv2,(simd_base_t*)base),(simd_base_t*)base),vfp2_smul(B3,c_inv8,(simd_base_t*)base),(simd_base_t*)base);
            vfp2_t BD=vfp2_mul(B,D,(simd_base_t*)base), B2C=vfp2_mul(B2,C,(simd_base_t*)base);
            vfp2_t R=vfp2_sub(vfp2_add(vfp2_sub(E,vfp2_smul(BD,c_inv4,(simd_base_t*)base),(simd_base_t*)base),vfp2_smul(B2C,c_inv16,(simd_base_t*)base),(simd_base_t*)base),vfp2_smul(B4,c_3inv256,(simd_base_t*)base),(simd_base_t*)base);
            __m512i Pi=_mm512_add_epi32(_mm512_mullo_epi32(P.a,p_vec),P.b);
            __m512i Qi=_mm512_add_epi32(_mm512_mullo_epi32(Q.a,p_vec),Q.b);
            __m512i Ri=_mm512_add_epi32(_mm512_mullo_epi32(R.a,p_vec),R.b);
            __m512i idx=_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_mullo_epi32(Pi,M_vec),Qi),M_vec),Ri);
            __m512i raw=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),mask,idx,T->tabFp2,1);
            raw=_mm512_and_si512(raw,bytemask);
            total+=(uint32_t)_mm512_reduce_add_epi32(raw);
        }
    }
    total+=qlook_fp2(T,fp2_mk(f[1],0),fp2_mk(f[3],0),fp2_mk(f[6],0),fp2_mk(f[10],0));
    return total;
}

/* SIMD N2, dense 16-lane packing over the precomputed F_{p^2} y-list. */
static uint32_t fast_N2_simd2(const uint32_t f[15],const qtab_t*T,const simd_base_t*base){
    uint32_t p=T->p, M=p*p, NY=T->ny2;
    __m512i p_vec=base->p_vec, M_vec=_mm512_set1_epi32((int)M), bytemask=_mm512_set1_epi32(0xFF);
    __m512i c_3inv8=_mm512_set1_epi32((int)T->s_3inv8),  c_inv2=_mm512_set1_epi32((int)T->s_inv2);
    __m512i c_inv8=_mm512_set1_epi32((int)T->s_inv8),    c_inv4=_mm512_set1_epi32((int)T->s_inv4);
    __m512i c_inv16=_mm512_set1_epi32((int)T->s_inv16),  c_3inv256=_mm512_set1_epi32((int)T->s_3inv256);
    __m512i F1=_mm512_set1_epi32((int)f[1]),F2=_mm512_set1_epi32((int)f[2]),F3=_mm512_set1_epi32((int)f[3]);
    __m512i F4=_mm512_set1_epi32((int)f[4]),F5=_mm512_set1_epi32((int)f[5]),F6=_mm512_set1_epi32((int)f[6]);
    __m512i F7=_mm512_set1_epi32((int)f[7]),F8=_mm512_set1_epi32((int)f[8]),F9=_mm512_set1_epi32((int)f[9]);
    __m512i F10=_mm512_set1_epi32((int)f[10]),F11=_mm512_set1_epi32((int)f[11]),F12=_mm512_set1_epi32((int)f[12]);
    __m512i F13=_mm512_set1_epi32((int)f[13]),F14=_mm512_set1_epi32((int)f[14]);
    __m512i accum=_mm512_setzero_si512();
    for(uint32_t i=0;i<NY;i+=16){
        uint32_t lanes=(i+16<=NY)?16:(NY-i);
        __mmask16 mask=(lanes==16)?(__mmask16)0xFFFF:(__mmask16)((1u<<lanes)-1);
        vfp2_t y; y.a=_mm512_loadu_si512((const void*)(T->y2a+i)); y.b=_mm512_loadu_si512((const void*)(T->y2b+i));
        vfp2_t y2=vfp2_mul(y,y,(simd_base_t*)base), y3=vfp2_mul(y2,y,(simd_base_t*)base), y4=vfp2_mul(y2,y2,(simd_base_t*)base);
        vfp2_t B=vfp2_smul(y,F1,(simd_base_t*)base); B.a=qv_addc(B.a,F2,p_vec);
        vfp2_t C=vfp2_smul(y2,F3,(simd_base_t*)base);
        C=vfp2_add(C,vfp2_smul(y,F4,(simd_base_t*)base),(simd_base_t*)base); C.a=qv_addc(C.a,F5,p_vec);
        vfp2_t D=vfp2_smul(y3,F6,(simd_base_t*)base);
        D=vfp2_add(D,vfp2_smul(y2,F7,(simd_base_t*)base),(simd_base_t*)base);
        D=vfp2_add(D,vfp2_smul(y,F8,(simd_base_t*)base),(simd_base_t*)base); D.a=qv_addc(D.a,F9,p_vec);
        vfp2_t E=vfp2_smul(y4,F10,(simd_base_t*)base);
        E=vfp2_add(E,vfp2_smul(y3,F11,(simd_base_t*)base),(simd_base_t*)base);
        E=vfp2_add(E,vfp2_smul(y2,F12,(simd_base_t*)base),(simd_base_t*)base);
        E=vfp2_add(E,vfp2_smul(y,F13,(simd_base_t*)base),(simd_base_t*)base); E.a=qv_addc(E.a,F14,p_vec);
        vfp2_t B2=vfp2_mul(B,B,(simd_base_t*)base), B3=vfp2_mul(B2,B,(simd_base_t*)base), B4=vfp2_mul(B2,B2,(simd_base_t*)base);
        vfp2_t P=vfp2_sub(C,vfp2_smul(B2,c_3inv8,(simd_base_t*)base),(simd_base_t*)base);
        vfp2_t BC=vfp2_mul(B,C,(simd_base_t*)base);
        vfp2_t Q=vfp2_add(vfp2_sub(D,vfp2_smul(BC,c_inv2,(simd_base_t*)base),(simd_base_t*)base),vfp2_smul(B3,c_inv8,(simd_base_t*)base),(simd_base_t*)base);
        vfp2_t BD=vfp2_mul(B,D,(simd_base_t*)base), B2C=vfp2_mul(B2,C,(simd_base_t*)base);
        vfp2_t R=vfp2_sub(vfp2_add(vfp2_sub(E,vfp2_smul(BD,c_inv4,(simd_base_t*)base),(simd_base_t*)base),vfp2_smul(B2C,c_inv16,(simd_base_t*)base),(simd_base_t*)base),vfp2_smul(B4,c_3inv256,(simd_base_t*)base),(simd_base_t*)base);
        __m512i Pi=_mm512_add_epi32(_mm512_mullo_epi32(P.a,p_vec),P.b);
        __m512i Qi=_mm512_add_epi32(_mm512_mullo_epi32(Q.a,p_vec),Q.b);
        __m512i Ri=_mm512_add_epi32(_mm512_mullo_epi32(R.a,p_vec),R.b);
        __m512i idx=_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_mullo_epi32(Pi,M_vec),Qi),M_vec),Ri);
        __m512i raw=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),mask,idx,T->tabFp2,1);
        accum=_mm512_add_epi32(accum,_mm512_and_si512(raw,bytemask));
    }
    uint32_t total=(uint32_t)_mm512_reduce_add_epi32(accum);
    total+=qlook_fp2(T,fp2_mk(f[1],0),fp2_mk(f[3],0),fp2_mk(f[6],0),fp2_mk(f[10],0));
    return total;
}

/* ===== SIMD F_{p^3}: vfp3 = a0 + a1 w + a2 w^2, w^3 = c1 w + c0 ===== */
typedef struct { __m512i a0,a1,a2; } vfp3;
static inline vfp3 vfp3_addf(vfp3 x,vfp3 y,__m512i p){ return (vfp3){qv_addp(x.a0,y.a0,p),qv_addp(x.a1,y.a1,p),qv_addp(x.a2,y.a2,p)}; }
static inline vfp3 vfp3_subf(vfp3 x,vfp3 y,__m512i p){ return (vfp3){qv_subp(x.a0,y.a0,p),qv_subp(x.a1,y.a1,p),qv_subp(x.a2,y.a2,p)}; }
static inline vfp3 vfp3_smul(vfp3 x,__m512i s,simd_base_t*c){
    return (vfp3){vmod_p(_mm512_mullo_epi32(x.a0,s),c),vmod_p(_mm512_mullo_epi32(x.a1,s),c),vmod_p(_mm512_mullo_epi32(x.a2,s),c)};
}
static inline vfp3 vfp3_mul(vfp3 x,vfp3 y,simd_base_t*c,__m512i c0,__m512i c1){
    __m512i p0=_mm512_mullo_epi32(x.a0,y.a0);
    __m512i p1=_mm512_add_epi32(_mm512_mullo_epi32(x.a0,y.a1),_mm512_mullo_epi32(x.a1,y.a0));
    __m512i p2=_mm512_add_epi32(_mm512_add_epi32(_mm512_mullo_epi32(x.a0,y.a2),_mm512_mullo_epi32(x.a1,y.a1)),_mm512_mullo_epi32(x.a2,y.a0));
    __m512i p3=_mm512_add_epi32(_mm512_mullo_epi32(x.a1,y.a2),_mm512_mullo_epi32(x.a2,y.a1));
    __m512i p4=_mm512_mullo_epi32(x.a2,y.a2);
    __m512i p3r=vmod_p(p3,c), p4r=vmod_p(p4,c);
    __m512i r0=vmod_p(_mm512_add_epi32(p0,_mm512_mullo_epi32(c0,p3r)),c);
    __m512i r1=vmod_p(_mm512_add_epi32(_mm512_add_epi32(p1,_mm512_mullo_epi32(c1,p3r)),_mm512_mullo_epi32(c0,p4r)),c);
    __m512i r2=vmod_p(_mm512_add_epi32(p2,_mm512_mullo_epi32(c1,p4r)),c);
    return (vfp3){r0,r1,r2};
}

/* SIMD N3 for f0=1 curve (p such that p^9 < 2^31; safe for p<=7).  tabFp3 padded. */
static uint32_t fast_N3_simd(const uint32_t f[15],const qtab_t*T,const simd_base_t*base){
    uint32_t p=T->p, M=p*p*p;
    simd_base_t*c=(simd_base_t*)base;
    __m512i p_vec=base->p_vec, M_vec=_mm512_set1_epi32((int)M), pp_vec=_mm512_set1_epi32((int)(p*p)), bytemask=_mm512_set1_epi32(0xFF);
    __m512i C0=_mm512_set1_epi32((int)T->F.c0), C1=_mm512_set1_epi32((int)T->F.c1);
    __m512i c_3inv8=_mm512_set1_epi32((int)T->s_3inv8), c_inv2=_mm512_set1_epi32((int)T->s_inv2);
    __m512i c_inv8=_mm512_set1_epi32((int)T->s_inv8),  c_inv4=_mm512_set1_epi32((int)T->s_inv4);
    __m512i c_inv16=_mm512_set1_epi32((int)T->s_inv16),c_3inv256=_mm512_set1_epi32((int)T->s_3inv256);
    __m512i F1=_mm512_set1_epi32((int)f[1]),F2=_mm512_set1_epi32((int)f[2]),F3=_mm512_set1_epi32((int)f[3]);
    __m512i F4=_mm512_set1_epi32((int)f[4]),F5=_mm512_set1_epi32((int)f[5]),F6=_mm512_set1_epi32((int)f[6]);
    __m512i F7=_mm512_set1_epi32((int)f[7]),F8=_mm512_set1_epi32((int)f[8]),F9=_mm512_set1_epi32((int)f[9]);
    __m512i F10=_mm512_set1_epi32((int)f[10]),F11=_mm512_set1_epi32((int)f[11]),F12=_mm512_set1_epi32((int)f[12]);
    __m512i F13=_mm512_set1_epi32((int)f[13]),F14=_mm512_set1_epi32((int)f[14]);
    __m512i offs=_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    __m512i accum=_mm512_setzero_si512();
    for(uint32_t a2=0;a2<p;a2++)for(uint32_t a1=0;a1<p;a1++){
        for(uint32_t a0=0;a0<p;a0+=16){
            uint32_t lanes=(a0+16<=p)?16:(p-a0);
            __mmask16 mask=(lanes==16)?(__mmask16)0xFFFF:(__mmask16)((1u<<lanes)-1);
            vfp3 y={_mm512_add_epi32(_mm512_set1_epi32((int)a0),offs),_mm512_set1_epi32((int)a1),_mm512_set1_epi32((int)a2)};
            vfp3 y2=vfp3_mul(y,y,c,C0,C1), y3=vfp3_mul(y2,y,c,C0,C1), y4=vfp3_mul(y2,y2,c,C0,C1);
            vfp3 B=vfp3_smul(y,F1,c); B.a0=qv_addc(B.a0,F2,p_vec);
            vfp3 C=vfp3_smul(y2,F3,c); C=vfp3_addf(C,vfp3_smul(y,F4,c),p_vec); C.a0=qv_addc(C.a0,F5,p_vec);
            vfp3 D=vfp3_smul(y3,F6,c); D=vfp3_addf(D,vfp3_smul(y2,F7,c),p_vec); D=vfp3_addf(D,vfp3_smul(y,F8,c),p_vec); D.a0=qv_addc(D.a0,F9,p_vec);
            vfp3 E=vfp3_smul(y4,F10,c); E=vfp3_addf(E,vfp3_smul(y3,F11,c),p_vec); E=vfp3_addf(E,vfp3_smul(y2,F12,c),p_vec); E=vfp3_addf(E,vfp3_smul(y,F13,c),p_vec); E.a0=qv_addc(E.a0,F14,p_vec);
            vfp3 B2=vfp3_mul(B,B,c,C0,C1), B3=vfp3_mul(B2,B,c,C0,C1), B4=vfp3_mul(B2,B2,c,C0,C1);
            vfp3 P=vfp3_subf(C,vfp3_smul(B2,c_3inv8,c),p_vec);
            vfp3 BC=vfp3_mul(B,C,c,C0,C1);
            vfp3 Q=vfp3_addf(vfp3_subf(D,vfp3_smul(BC,c_inv2,c),p_vec),vfp3_smul(B3,c_inv8,c),p_vec);
            vfp3 BD=vfp3_mul(B,D,c,C0,C1), B2C=vfp3_mul(B2,C,c,C0,C1);
            vfp3 R=vfp3_subf(vfp3_addf(vfp3_subf(E,vfp3_smul(BD,c_inv4,c),p_vec),vfp3_smul(B2C,c_inv16,c),p_vec),vfp3_smul(B4,c_3inv256,c),p_vec);
            /* enc(x)=a0 + a1*p + a2*p^2 ; idx=((Pe*M+Qe)*M+Re) */
            __m512i Pe=_mm512_add_epi32(P.a0,_mm512_add_epi32(_mm512_mullo_epi32(P.a1,p_vec),_mm512_mullo_epi32(P.a2,pp_vec)));
            __m512i Qe=_mm512_add_epi32(Q.a0,_mm512_add_epi32(_mm512_mullo_epi32(Q.a1,p_vec),_mm512_mullo_epi32(Q.a2,pp_vec)));
            __m512i Re=_mm512_add_epi32(R.a0,_mm512_add_epi32(_mm512_mullo_epi32(R.a1,p_vec),_mm512_mullo_epi32(R.a2,pp_vec)));
            __m512i idx=_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_mullo_epi32(Pe,M_vec),Qe),M_vec),Re);
            __m512i raw=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),mask,idx,T->tabFp3,1);
            accum=_mm512_add_epi32(accum,_mm512_and_si512(raw,bytemask));
        }
    }
    uint32_t total=(uint32_t)_mm512_reduce_add_epi32(accum);
    total+=qlook_fp3(T,fp3_mk(f[1],0,0),fp3_mk(f[3],0,0),fp3_mk(f[6],0,0),fp3_mk(f[10],0,0));
    return total;
}
#endif
#endif
