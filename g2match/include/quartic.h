/* quartic.h - Public interface for counting F_{p^2}-points on plane quartics.
 *
 * Given a smooth projective plane quartic
 *
 *     C : f(x, y, z) = 0   in P^2 over F_{p^2}
 *
 * with f a homogeneous degree-4 polynomial in F_p[x, y, z] and p a small
 * prime, this library returns #C(F_{p^2}).
 *
 * Two parallel implementations are provided:
 *
 *   _u8  variant: optimized for tiny primes (p <= QUARTIC_U8_PMAX = 251).
 *                 Polynomial coefficients are uint8_t.
 *                 Uses a precomputed F_{p^2} inverse table for maximum speed
 *                 in the per-curve inner loop.  Total per-prime footprint
 *                 ~200 KB at p = 251.
 *
 *   _u16 variant: supports moderately larger primes (p <= QUARTIC_U16_PMAX).
 *                 Polynomial coefficients are uint16_t.  Drops the F_{p^2}
 *                 inverse table (computed on the fly) and packs the cubic
 *                 table at 2 bits/entry to keep per-prime memory tractable.
 *                 [Not yet implemented in this revision.]
 *
 * Both variants require AVX-512F/BW/DQ/VL at compile and run time for p >= 5;
 * p = 2 and p = 3 use scalar brute-force enumeration.  No IFMA dependency.
 *
 * Build the implementation .c files as library objects with -DQUARTIC_NO_MAIN
 * to suppress their self-test drivers and expose only the public API.
 */

#ifndef QUARTIC_H
#define QUARTIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 *  u8 variant: p <= 251, uint8_t coefficients
 *  NOT CURRENTLY USED: it is faster than uint16_t at some primes but mostly not
 * ============================================================================ */

#define QUARTIC_U8_PMAX 251

/* Per-prime context for the u8 path.
 *
 * Allocate one per prime you intend to query, initialize via prime_data_u8_init,
 * use across many curves, and release via prime_data_u8_free.  The struct
 * fields are subject to change; treat as opaque and access only via the API.
 *
 * After initialization, the struct is read-only and safe to share across
 * threads without external synchronization.
 *
 * Heap footprint at p = 251:
 *   is_sq        ~7.9 KB   (p^2 bits, ceil-rounded to uint64_t words)
 *   cubic        62.8 KB   (p^2 bytes, 1 byte/entry for fast SIMD lookup)
 *   fp2_inv_tbl  125.5 KB  (2*p^2 bytes)
 *   total        ~196 KB per prime
 */
typedef struct {
    uint32_t p, r, p2;        /* p, a fixed quadratic nonresidue r mod p, p^2 */
    uint64_t pinv;            /* floor(2^64 / p); 0 when p == 2          */
    uint32_t pinv32;          /* floor(2^32 / p); used by SIMD Barrett   */
    uint64_t Kp_off;          /* 16 * p^4: offset for lazy-reduction in poly3_sq_mod_f */
    uint8_t  fp_inv[256];     /* fp_inv[a] = a^(-1) mod p for 1 <= a < p */
    uint64_t *is_sq;          /* bitmap: is_sq[idx] tests Fp^2 squareness*/
    uint8_t  *cubic;          /* root-count table for depressed cubics   */
    uint16_t *fp2_inv_tbl;    /* idx = a*p + b -> ((inv_a<<8) | inv_b)   */
} prime_data_u8_t;

void prime_data_u8_init(prime_data_u8_t *pd, uint32_t p);
void prime_data_u8_free(prime_data_u8_t *pd);

/* Count F_{p^2}-rational points on the plane quartic
 *
 *     f(x, y, z) = sum_{i+j+k=4} coeffs[idx(i,j,k)] * x^i * y^j * z^k = 0
 *
 * where the 15 coefficients are listed in graded-lex order with x > y > z:
 *
 *      0: x^4         5: x^2 z^2     10: y^4
 *      1: x^3 y       6: x y^3       11: y^3 z
 *      2: x^3 z       7: x y^2 z     12: y^2 z^2
 *      3: x^2 y^2     8: x y z^2     13: y z^3
 *      4: x^2 y z     9: x z^3       14: z^4
 *
 * Each coeffs[i] must already be reduced mod p (i.e. 0 <= coeffs[i] < p).
 * pd must point to a prime_data_u8_t initialized with the matching p.
 *
 * No smoothness check is performed: for a smooth curve the return value
 * lies in the Weil interval [p^2 + 1 - 6p, p^2 + 1 + 6p]; for singular
 * curves the count can fall outside this range.
 */
uint32_t count_quartic_fp2_u8(uint8_t coeffs[15], prime_data_u8_t *pd);

/* ============================================================================
 *  u16 variant: p < 32768, uint16_t coefficients
 * ============================================================================ */

#define QUARTIC_U16_PMAX (1<<15)

/* Per-prime context for the u16 path.
 *
 * Differs from prime_data_u8_t in three ways:
 *   - fp_inv is a heap-allocated array of uint16_t (size p, not the inline
 *     256-byte table the u8 path uses).
 *   - cubic is packed at 2 bits per entry instead of 1 byte, keeping per-prime
 *     memory tractable across many simultaneous primes (e.g. for smalljac).
 *   - No precomputed Fp^2 inverse table; inverses are computed on the fly via
 *     (a + bw)^-1 = (a - bw) / N(a + bw), using fp_inv for the Fp inverse.
 *
 * Heap footprint is (3/8*p^2 + 2p) bytes
 * Total over all p <= 2^8: 367.7KB
 *                     2^10: 19.3MB
 *                     2^12:  1.0GB
 *                     2^14: 54.7GB   
 */
typedef struct {
    uint32_t p, r, p2;
    uint64_t pinv;            /* floor(2^64 / p)                         */
    uint32_t pinv32;          /* floor(2^32 / p); used by SIMD Barrett   */
    uint64_t Kp_off;          /* 16 * p^4: offset for lazy-reduction in poly3_sq_mod_f */
    uint16_t *fp_inv;         /* fp_inv[a] = a^(-1) mod p for 1 <= a < p */
    uint64_t *is_sq;          /* bitmap: is_sq[idx] tests Fp^2 squareness */
    uint8_t  *cubic;          /* root-count table, 2-bit packed          */
} prime_data_u16_t;

void prime_data_u16_init(prime_data_u16_t *pd, uint32_t p);
void prime_data_u16_free(prime_data_u16_t *pd);

/* Count F_{p^2}-rational points on the plane quartic, with uint16_t
 * coefficients.  See count_quartic_fp2_u8 for the monomial layout and
 * semantics; the only difference is that each coeffs[i] must satisfy
 * 0 <= coeffs[i] < p and may use the full 16-bit range.
 */
uint32_t count_quartic_fp2_u16(uint16_t coeffs[15], prime_data_u16_t *pd);

#ifdef __cplusplus
}
#endif

#endif /* QUARTIC_H */
