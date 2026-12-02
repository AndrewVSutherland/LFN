/*
 * spqbase.h - C core components of point-counting algorithm for smooth
 * plane quartics X:f(x,y,z) = 0 over Q and over Fp.
 *
 * Reference: E. Costa, D. Harvey, A. V. Sutherland, "Counting points on
 * smooth plane quartics" (arXiv:2208.09890), Algorithms 5.10/5.16/5.22.
 *
 * Form representation: 15 coefficients in lex string order
 *   f[0]=x^4, f[1]=x^3y, f[2]=x^3z, f[3]=x^2y^2, f[4]=x^2yz, f[5]=x^2z^2,
 *   f[6]=xy^3, f[7]=xy^2z, f[8]=xyz^2, f[9]=xz^3, f[10]=y^4, f[11]=y^3z,
 *   f[12]=y^2z^2, f[13]=yz^3, f[14]=z^4.
 *
 * All mod-p functions assume p > 3 is an odd prime.
 *
 * 32-bit versions use Barrett reduction (see b32.h) in [0,p-1].
 * 64-bit versions use Montgomery representation x -> x/2^64 % p in [0,p-1]
 *                 except for input f[15] and final output Ap[3][3]
 *                 (and f may contain negative entries)
 *
 * 32-bit versions require p < 2^30 and pinv = b32_minv(p) = floor(2^64/p).
 * 64-bit versions require p < 2^60 and pinv = m64_pinv(p) = -1/p % 2^64.
 *
 * Buffer layouts (caller-allocated arrays):
 *   M[16][16][3] : M[i][j][k] = coef of t^k in entry (i, j) of M(t),
 *                  translated/scaled by x -> -(x+2) as in 5.22(1)
 *                  so that Cp = M(0)M(1)M(2)...M(p-2)
 *   W[16][28]    : the matrix Pi (the 16-dim compression of the 28-dim
 *                  differential basis).
 *   Cp[16][16]   : M(0)M(1)M(2)...M(p-2) (modulo p).
 *   Ap[3][3]     : the Cartier-Manin matrix of X/Fp
 *
 * Returns: 1 on success, 0 on failure
 *
 * For mpz_t arrays the caller mpz_init's each entry beforehand and
 * mpz_clear's afterward.
 */

#pragma once

#include <stdint.h>
#include <gmp.h>
#include "mpzpolyutil.h"

/* ---------- Parsing ----------
 *
 * Parses string specifying homogeneous quartic f(x,y,z) into 15 coefficients
 * in lex order as defined above.
 *
 * E.g. on input "x^3*y + y^3*z + z^3*x" returns
 *   [0,1,0,0,0,0,0,0,0,1,0,1,0,0,0]
 *
 * Returns 0 on failure and 1 on success.
 */
int spq_parse_mpz(mpz_t f[15], char *curve);

/* In u32/u64 functions below p > 3 is prime, with p < 2^30 for u32 and
 * p < 2^60 for u64. */

/* ---------- Discriminant ----------
 *
 * Computes d = disc(f) over Z, or returns disc(f) mod p.  For mod-p versions,
 * inputs are signed integers that need not be reduced modulo p; outputs are 0 or 1
 */
static inline void spq_disc_mpz(mpz_t d, mpz_t f[15])
    { mpz_plane_quartic_discriminant(d,f); }
static inline int spq_disc_u32(long f[15], uint32_t p, uint64_t pinv)
    { return b32_plane_quartic_discriminant_nonzero(f,p,pinv); }
static inline int spq_disc_u64(long f[15], uint64_t p, uint64_t pinv)
    { return m64_plane_quartic_discriminant_nonzero(f,p,pinv); }

/* ---------- Normalization ----------
 *
 * For mpz: find U in GL_3(Z) such that g(x,y,z) = f(U.(x,y,z)^T) is
 * nondegenerate over Z.  Tries up to 10 random unimodular substitutions
 * with entries in {-1, 0, 1} (norm 1), then falls back to entries in
 * {-2, ..., 2} (norm 2) until success.  Aborts only if no norm-1 or
 * norm-2 substitution yields a nondegenerate form in 10 + 100000
 * attempts, which is extremely rare in practice (only for very special
 * f, e.g. some highly singular Z-orbits).
 *
 * For Fp versions: random U in GL_3(Fp), retry until nondegenerate (the
 * search is guaranteed to succeed for p > 3 on a smooth curve; an assertion
 * fires after 2^20 attempts).
 *
 * Input f signed integers (need not be reduced); output g has entries in                                                     
 * [0, p-1], in Montgomery rep for u64.
 */
void spq_normalize_mpz(mpz_t g[15], mpz_t f[15]);
void spq_normalize_u32(uint32_t g[15], long f[15], uint32_t p, uint64_t pinv);
void spq_normalize_u64(uint64_t g[15], long f[15], uint64_t p, uint64_t pinv);


/* ---------- Cover-form normalization ----------
 *
 * A smooth plane quartic is in "x-cover form" if x -> -x is an automorphism,
 * i.e. f = x^4 + x^2 h(y, z) + g(y, z); equivalently the coefficients of
 * monomials with odd x-power are all zero.  In this case the cover-aware
 * Cartier-Manin algorithm of Remark 5.26 (arXiv:2208.09890) computes the
 * matrix faster than the general algorithm.  Analogously there are
 * "y-cover" and "z-cover" forms; if a curve is in y-cover (resp. z-cover)
 * form, these functions transparently swap x with y (resp. z) to put it
 * in x-cover form.
 *
 * On success, returns 1 and fills g with a polynomial in x-cover form
 * satisfying all preconditions of the cover algorithm:
 *
 *   g[10] != 0,  g[14] != 0,
 *   g[3]^2 - 4*g[0]*g[10] != 0,  g[5]^2 - 4*g[0]*g[14] != 0,
 *   theta(g[10..14]) != 0  (the degree-8 invariant; otherwise the cover
 *                           M matrix is identically zero).
 *
 * Returns 0 if the input is not in any cover form, or if no GL_2 substitution
 * on (y, z) makes the preconditions hold over Z (this happens iff g(y, z)
 * reduces to a 4th power of a linear form, which forces theta to vanish on
 * all of GL_2; in this case caller must use the general algorithm).
 *
 * The mpz variant additionally sets D_out to the integer
 *
 *   D = g[10] * g[14] * (g[3]^2 - 4*g[0]*g[10]) * (g[5]^2 - 4*g[0]*g[14])
 *                                                              * theta(g).
 *
 * Any prime p dividing D will fail at least one mod-p precondition and must
 * be handled by renormalizing mod p (try the u32/u64 variant, which may
 * succeed with a different substitution) or by falling back to the general
 * algorithm.  On return 0, D_out is set to 0.
 *
 * Input f signed integers (need not be reduced); output g has entries in
 * [0, p-1], in Montgomery rep for u64.
 */
int spq_cover_normalize_mpz(mpz_t g[15], mpz_t D, mpz_t f[15]);
int spq_cover_normalize_u32(uint32_t g[15], long f[15], uint32_t p, uint64_t pinv);
int spq_cover_normalize_u64(uint64_t g[15], long f[15], uint64_t p, uint64_t pinv);

/* Axis-explicit variant (spqcover.c): normalize along the GIVEN cover axis
 * (0/1/2 = x/y/z); returns 0 if f is not in that cover form mod p.  On
 * (Z/2)^2 multi-cover curves (all three axes covering) the three quotients
 * have different Pryms, so consumers matching a specific quotient must pin
 * the axis; the auto variant above picks the first covering axis in x,y,z
 * order. */
int spq_cover_normalize_axis_u32(uint32_t g[15], long f[15], int axis,
                                 uint32_t p, uint64_t pinv);

/* ---------- Recurrence ----------
 *
 * Compute the SPQ recurrence.  On success, M, W, D contain the
 * polynomial-valued recurrence matrix (degree-2 in t), the 16x28 compression
 * matrix Pi, and the integer denominator D respectively.
 *
 * As in 5.22(1) we replace M(t) by M(-(t+2)) so Cp = M(0)M(1)...M(p-2).
 * For u32, inputs and outputs M, W are reduced to [0, p-1].
 * For u64, inputs and outputs are in Montgomery rep in [0, p-1].
 *
 * The mpz variant additionally returns lambda_6 (the scalar from
 * Lemma 3.13, a factor of D) so callers can apply Remark 5.24: remove a
 * factor of lambda_6 from each integer matrix product computed in the
 * RemainderForest, then divide once more by lambda_6 mod p to recover Cp.
 * This roughly halves the size of matrix coefficients at every level
 * above the leaves.
 *
 * Returns 1 on success, 0 on failure (for u32/u64 D=0 counts as failure).
 */
int spq_recurrence_mpz(mpz_t M[16][16][3], mpz_t W[16][28], mpz_t D, mpz_t lambda6, mpz_t f[15]);
int spq_recurrence_u32(uint32_t M[16][16][3], uint32_t W[16][28], uint32_t f[15], uint32_t p, uint64_t pinv);
int spq_recurrence_u64(uint64_t M[16][16][3], uint64_t W[16][28], uint64_t f[15], uint64_t p, uint64_t pinv);

/* ---------- Product ----------
 *
 * Cp = M(0)M(1)...M(p-2) (mod p), where M(t) is the recurrence matrix whose
 * entries are polynomials of degree at most 2.  Inputs and outputs in
 * [0, p-1] (Montgomery rep for u64).
 */
void spq_compute_Cp_u32(uint32_t Cp[16][16], uint32_t M[16][16][3], uint32_t p, uint64_t pinv);
void spq_compute_Cp_u64(uint64_t Cp[16][16], uint64_t M[16][16][3], uint64_t p, uint64_t pinv);

/* ---------- Final ----------
 *
 * Computes 3x3 Cartier-Manin matrix Ap using f, Cp, W (all reduced mod p).
 * For u64, inputs are in Montgomery rep but Ap output is not.
 */
void spq_final_u32(uint32_t Ap[3][3], uint32_t f[15], uint32_t Cp[16][16], uint32_t W[16][28], uint32_t p, uint64_t pinv);
void spq_final_u64(uint64_t Ap[3][3], uint64_t f[15], uint64_t Cp[16][16], uint64_t W[16][28], uint64_t p, uint64_t pinv);

/* ---------- Cartier-Manin matrix ----------
 *
 * Top-level pipeline: normalize -> recurrence -> compute_Cp -> final.
 * Output Ap entries in standard form [0, p).  Returns 1 on success, 0 on
 * failure (singular curve).
 */
int spq_cm_matrix_u32(uint32_t Ap[3][3], long f[15], uint32_t p);
int spq_cm_matrix_u64(uint64_t Ap[3][3], long f[15], uint64_t p);

/* ---------- Cartier-Manin matrices (bulk) ----------
 *
 * Compute Cartier-Manin matrices for every prime p in [5, B) coprime to
 * disc(f).  *matrices and *primes are allocated via malloc; caller must
 * free() both.
 *
 * On return:
 *   *matrices : array of 9 * (*n_primes) uint32_t (row-major 3x3 per prime).
 *   *primes   : array of (*n_primes) uint32_t, increasing.
 *
 * Returns 1 on success, 0 on singular curve.
 */
int spq_cm_matrices_mpz(uint32_t **matrices, uint32_t **primes, int *n_primes, mpz_t f[15], uint32_t B);

/* ---------- mpz reduction helpers ----------
 *
 * Reduce a single mpz (or array of 15) into uint32_t / uint64_t mod p.
 * For u64, output is in Montgomery rep.
 */
uint32_t spq_reduce_mpz_u32(mpz_t f, uint32_t p);
uint64_t spq_reduce_mpz_u64(mpz_t f, uint64_t p);
void spq_reduce_f_mpz_u32(uint32_t out[15], mpz_t f[15], uint32_t p);
void spq_reduce_f_mpz_u64(uint64_t out[15], mpz_t f[15], uint64_t p);

/* ---------- L-polynomial ----------
 *
 * Computes coefficients of L_p(T) = det(I - Ap T) mod p, omitting the
 * constant 1.  Returned as Lp[0]*T + Lp[1]*T^2 + Lp[2]*T^3.
 * Inputs and outputs in standard form (not Montgomery).
 */
void spq_cm_lpoly_u32(uint32_t Lp[3], uint32_t Ap[3][3], uint32_t p);
void spq_cm_lpoly_u64(uint64_t Lp[3], uint64_t Ap[3][3], uint64_t p);
