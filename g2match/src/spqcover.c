/*
 * spqcover.c -- cover-form normalization for the Remark-5.26 cover-aware
 * Cartier-Manin algorithm (arXiv:2208.09890); implements the previously
 * spec-only spqbase.h interface (u32 variant).
 *
 * A smooth plane quartic in x-cover form is F = f0*x^4 + x^2*h(y,z) + G(y,z)
 * (all odd-x coefficients zero).  This routine detects a cover axis (x, y or
 * z), swaps it to x, and applies a GL2 substitution on (y,z) so that the
 * cover-algorithm preconditions hold:
 *
 *   g[10] != 0, g[14] != 0            <=>  G(dir) != 0 at both coordinate dirs
 *   g[3]^2-4 g[0] g[10] != 0,
 *   g[5]^2-4 g[0] g[14] != 0          <=>  D(dir) != 0 at both dirs,
 *                                          D := h^2 - 4 f0 G  (deg-4 form)
 *   theta(g[10..14]) != 0             theta = det of the 8x8 edge matrix
 *                                     A(G) that the tau build inverts
 *                                     (Sylvester-type in G and z*dG/dz;
 *                                     degree 8 in the coefficients of G).
 *
 * For a curve SMOOTH at p (G and D squarefree as binary quartics), a good
 * direction pair exists whenever the <= 8+8 projective roots of G*D do not
 * cover P^1(F_p) (always for p >= 17; can fail for tiny p), and theta != 0
 * is then automatic away from a measure-zero set of substitutions (we
 * verify it and retry other pairs).  Returns 1 on success (g filled, the
 * unused 7 odd-x slots zero), 0 if the input is in no cover form mod p or
 * no substitution works (caller falls back to the general algorithm or
 * treats the reduction as bad).
 *
 * The corner-block invariants (trace/det) and the center of the CM matrix
 * are GL2(y,z)-invariant and axis-swap-stable, so consumers may use the
 * normalized model's outputs directly.
 */

#include <stdint.h>
#include <string.h>
#include "b32.h"
#include "spqbase.h"

static inline uint32_t cov_pow(uint32_t a, uint32_t e, uint32_t p, uint64_t pinv){
  uint32_t r = 1;
  while (e) { if (e & 1) r = b32_mul(r, a, p, pinv); a = b32_mul(a, a, p, pinv); e >>= 1; }
  return r;
}

/* theta = det A(G), A = the 8x8 edge matrix of u_build_tau restricted to a
 * cover form (rows 2a: shifts of G; rows 2a+1: shifts of (t2*G_t2)). */
static uint32_t cov_theta(uint32_t G[5], uint32_t p, uint64_t pinv){
  uint32_t A[8][8];
  memset(A, 0, sizeof A);
  for (int a = 0; a < 4; ++a)
    for (int t2 = 0; t2 < 5; ++t2) {
      if (!G[t2]) continue;
      A[2*a][a+t2] = b32_add(A[2*a][a+t2], G[t2], p);
      if (t2)
        A[2*a+1][a+t2] = b32_add(A[2*a+1][a+t2],
                                 b32_red((uint64_t)t2 * G[t2], p, pinv), p);
    }
  uint32_t det = 1;
  for (int c = 0; c < 8; ++c) {
    int piv = -1;
    for (int r = c; r < 8; ++r) if (A[r][c]) { piv = r; break; }
    if (piv < 0) return 0;
    if (piv != c) {
      for (int j = c; j < 8; ++j) { uint32_t t = A[c][j]; A[c][j] = A[piv][j]; A[piv][j] = t; }
      det = b32_neg(det, p);
    }
    det = b32_mul(det, A[c][c], p, pinv);
    uint32_t inv = cov_pow(A[c][c], p - 2, p, pinv);
    for (int r = c + 1; r < 8; ++r) {
      if (!A[r][c]) continue;
      uint32_t fc = b32_mul(A[r][c], inv, p, pinv);
      for (int j = c; j < 8; ++j)
        A[r][j] = b32_sub(A[r][j], b32_mul(fc, A[c][j], p, pinv), p);
    }
  }
  return det;
}

/* homogeneous evaluation: sum G[k] * yv^{4-k} * zv^k */
static uint32_t cov_eval4(uint32_t G[5], uint32_t yv, uint32_t zv,
                          uint32_t p, uint64_t pinv){
  uint32_t yp[5], zp[5];
  yp[0] = zp[0] = 1;
  for (int i = 1; i < 5; ++i) {
    yp[i] = b32_mul(yp[i-1], yv, p, pinv);
    zp[i] = b32_mul(zp[i-1], zv, p, pinv);
  }
  uint64_t acc = 0;
  for (int k = 0; k < 5; ++k)
    acc += (uint64_t)G[k] * b32_mul(yp[4-k], zp[k], p, pinv);
  return b32_red(acc, p, pinv);
}
static uint32_t cov_eval2(uint32_t h[3], uint32_t yv, uint32_t zv,
                          uint32_t p, uint64_t pinv){
  uint64_t acc = (uint64_t)h[0] * b32_mul(yv, yv, p, pinv)
               + (uint64_t)h[1] * b32_mul(yv, zv, p, pinv)
               + (uint64_t)h[2] * b32_mul(zv, zv, p, pinv);
  return b32_red(acc, p, pinv);
}

/* coefficients of G((a y + b z), (c y + d z)); PRYM_BINOM-style expansion */
static void cov_sub4(uint32_t out[5], uint32_t G[5],
                     uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                     uint32_t p, uint64_t pinv){
  static const uint32_t binom[5][5] = {
    {1,0,0,0,0},{1,1,0,0,0},{1,2,1,0,0},{1,3,3,1,0},{1,4,6,4,1}};
  uint32_t pa[5], pb[5], pc[5], pd[5];
  pa[0]=pb[0]=pc[0]=pd[0]=1;
  for (int i = 1; i < 5; ++i) {
    pa[i]=b32_mul(pa[i-1],a,p,pinv); pb[i]=b32_mul(pb[i-1],b,p,pinv);
    pc[i]=b32_mul(pc[i-1],c,p,pinv); pd[i]=b32_mul(pd[i-1],d,p,pinv);
  }
  uint64_t acc[5] = {0,0,0,0,0};
  for (int k = 0; k < 5; ++k) {           /* G[k] * (ay+bz)^{4-k} (cy+dz)^k */
    if (!G[k]) continue;
    int e1 = 4 - k, e2 = k;
    for (int i = 0; i <= e1; ++i) {
      uint32_t t1 = b32_mul(b32_red((uint64_t)binom[e1][i]*G[k],p,pinv),
                            b32_mul(pa[e1-i], pb[i], p, pinv), p, pinv);
      for (int j = 0; j <= e2; ++j) {
        uint32_t t2 = b32_mul(b32_red((uint64_t)binom[e2][j],p,pinv),
                              b32_mul(pc[e2-j], pd[j], p, pinv), p, pinv);
        acc[i + j] += (uint64_t)b32_mul(t1, t2, p, pinv);
        /* z-degree of the term is i+j */
      }
    }
  }
  for (int k = 0; k < 5; ++k) out[k] = b32_red(acc[k], p, pinv);
}
static void cov_sub2(uint32_t out[3], uint32_t h[3],
                     uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                     uint32_t p, uint64_t pinv){
  /* h0 y^2 + h1 yz + h2 z^2 under (y,z) -> (ay+bz, cy+dz) */
  uint32_t aa=b32_mul(a,a,p,pinv), ab=b32_mul(a,b,p,pinv), bb=b32_mul(b,b,p,pinv);
  uint32_t ac=b32_mul(a,c,p,pinv), bd=b32_mul(b,d,p,pinv), cc=b32_mul(c,c,p,pinv);
  uint32_t cd=b32_mul(c,d,p,pinv), dd=b32_mul(d,d,p,pinv);
  uint32_t adbc=b32_add(b32_mul(a,d,p,pinv), b32_mul(b,c,p,pinv), p);
  uint64_t o0 = (uint64_t)h[0]*aa + (uint64_t)h[1]*ac + (uint64_t)h[2]*cc;
  uint64_t o1 = (uint64_t)h[0]*b32_red(2ull*ab,p,pinv) + (uint64_t)h[1]*adbc
              + (uint64_t)h[2]*b32_red(2ull*cd,p,pinv);
  uint64_t o2 = (uint64_t)h[0]*bb + (uint64_t)h[1]*bd + (uint64_t)h[2]*dd;
  out[0]=b32_red(o0,p,pinv); out[1]=b32_red(o1,p,pinv); out[2]=b32_red(o2,p,pinv);
}

/* try to normalize the x-cover arrangement (f0, h, G); fills g on success */
static int cov_try_axis(uint32_t g[15], uint32_t f0, uint32_t h[3], uint32_t G[5],
                        uint32_t p, uint64_t pinv){
  if (!f0) return 0;                       /* vertex on the curve: singular */
  uint32_t f04 = b32_red(4ull * f0, p, pinv);
  /* good directions: G(dir) != 0 and D(dir) = h(dir)^2 - 4 f0 G(dir) != 0 */
  uint32_t dy[130], dz[130]; int ngood = 0;
  for (uint32_t u = 0; u <= p; ++u) {
    uint32_t yv = (u < p) ? 1 : 0, zv = (u < p) ? u : 1;
    uint32_t Gv = cov_eval4(G, yv, zv, p, pinv);
    if (!Gv) continue;
    uint32_t hv = cov_eval2(h, yv, zv, p, pinv);
    uint32_t Dv = b32_sub(b32_mul(hv, hv, p, pinv), b32_mul(f04, Gv, p, pinv), p);
    if (!Dv) continue;
    dy[ngood] = yv; dz[ngood] = zv; ++ngood;
    if (ngood >= 130) break;
  }
  if (ngood < 2) return 0;
  /* fast path: identity substitution (dirs (1,0) and (0,1) both good) */
  if (dy[0] == 1 && dz[0] == 0 && dy[ngood-1] == 0 && dz[ngood-1] == 1
      && cov_theta(G, p, pinv)) {
    memset(g, 0, 15 * sizeof(uint32_t));
    g[0] = f0;
    g[3] = h[0]; g[4] = h[1]; g[5] = h[2];
    g[10] = G[0]; g[11] = G[1]; g[12] = G[2]; g[13] = G[3]; g[14] = G[4];
    return 1;
  }
  /* try direction pairs (i,j), i != j, until theta(G') != 0 */
  int tries = 0;
  for (int i = 0; i < ngood && tries < 64; ++i)
    for (int j = 0; j < ngood && tries < 64; ++j) {
      if (i == j) continue;
      ++tries;
      /* U columns: new-y image (a,c) = dir i, new-z image (b,d) = dir j */
      uint32_t a = dy[i], c = dz[i], b = dy[j], d = dz[j];
      uint32_t Gs[5], hs[3];
      cov_sub4(Gs, G, a, b, c, d, p, pinv);
      cov_sub2(hs, h, a, b, c, d, p, pinv);
      if (!cov_theta(Gs, p, pinv)) continue;
      memset(g, 0, 15 * sizeof(uint32_t));
      g[0] = f0;
      g[3] = hs[0]; g[4] = hs[1]; g[5] = hs[2];
      g[10] = Gs[0]; g[11] = Gs[1]; g[12] = Gs[2]; g[13] = Gs[3]; g[14] = Gs[4];
      return 1;
    }
  return 0;
}

/* Axis-explicit variant: normalize along the GIVEN cover axis (0/1/2 =
 * x/y/z), returning 0 if the curve is not in that cover form mod p.  This
 * matters for (Z/2)^2 multi-cover curves (all three axes covering, density
 * ~1/p^3): the three quotients have DIFFERENT Pryms, so a consumer matching
 * a specific quotient (e.g. the bielliptic family's y-quotient) must pin
 * the axis -- the corner invariants are GL2(non-cover-pair)-invariant but
 * NOT axis-invariant on multi-cover curves. */
int spq_cover_normalize_axis_u32(uint32_t g[15], long f[15], int axis,
                                 uint32_t p, uint64_t pinv){
  uint32_t fr[15];
  for (int i = 0; i < 15; ++i) {
    long r = f[i] % (long)p;
    fr[i] = (uint32_t)(r < 0 ? r + (long)p : r);
  }
  static const int oddx[6] = {1,2,6,7,8,9};
  static const int oddy[6] = {1,4,6,8,11,13};
  static const int oddz[6] = {2,4,7,9,11,13};
  const int *odd[3] = {oddx, oddy, oddz};
  if (axis < 0 || axis > 2) return 0;
  for (int k = 0; k < 6; ++k) if (fr[odd[axis][k]]) return 0;
  uint32_t f0, h[3], G[5];
  if (axis == 0) {        /* already x-cover */
    f0 = fr[0];
    h[0]=fr[3];  h[1]=fr[4];  h[2]=fr[5];
    G[0]=fr[10]; G[1]=fr[11]; G[2]=fr[12]; G[3]=fr[13]; G[4]=fr[14];
  } else if (axis == 1) { /* swap x<->y: (a,b,c)->(b,a,c) */
    f0 = fr[10];
    h[0]=fr[3];  h[1]=fr[7];  h[2]=fr[12];
    G[0]=fr[0];  G[1]=fr[2];  G[2]=fr[5];  G[3]=fr[9];  G[4]=fr[14];
  } else {                /* swap x<->z: (a,b,c)->(c,b,a) */
    f0 = fr[14];
    h[0]=fr[12]; h[1]=fr[8];  h[2]=fr[5];
    G[0]=fr[10]; G[1]=fr[6];  G[2]=fr[3];  G[3]=fr[1];  G[4]=fr[0];
  }
  return cov_try_axis(g, f0, h, G, p, pinv);
}

int spq_cover_normalize_u32(uint32_t g[15], long f[15], uint32_t p, uint64_t pinv){
  for (int axis = 0; axis < 3; ++axis)
    if (spq_cover_normalize_axis_u32(g, f, axis, p, pinv)) return 1;
  return 0;
}
