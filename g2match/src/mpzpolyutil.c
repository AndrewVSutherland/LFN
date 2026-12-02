#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include <gmp.h>
#include "polyparse.h"
#include "mpzpolyutil.h"
#include "m61mod.h"
#include "b32.h"
#include "m64.h"
#include "cstd.h"

/*
    Copyright 2011-2019 Andrew V. Sutherland
    See LICENSE file for license details.
*/

int mpz_rational_function_init (mpz_rational_function_t f, char *expr)
{
    register char *s;
    register int d,i;
    
    for ( s = expr ; isspace(*s) ; s++ );
    if ( *s != '[' && *s != '(' ) {
        if ( strchr (s, '/') ) { printf ("Did not find expected leading parenthesis in rational expression -- please parenthesize numerator\n");  return 0; }       
    }
    d = poly_parse_max_degree (s);
    if ( d < -1 ) return 0;
    mpq_init (f->y); f->den = 0;
    if ( d == -1 ) { f->num = 0; f->d_num = -1; return 1; }
    f->num = mem_alloc ((d+1)*sizeof(*f->num));
    for ( i = 0 ; i <= d ; i++ ) mpz_init (f->num[i]);
    f->d_num = mpz_poly_parse (f->num, d, expr);
    if ( f->d_num < -1 ) { mpz_rational_function_clear(f); return 0; }
    for ( ; *s && *s != ']' && *s != ')' ; s++ );
    if ( ! *s ) return 1;
    for ( s++ ; isspace(*s) ; s++ );
    if ( *s != '/' ) return 1;
    for ( s++ ; isspace(*s); s++ );
    if ( *s != '[' && *s != '(' ) { printf ("Did not find expected parenthesis in rational expression -- please parenthesize denominmator\n"); mpz_rational_function_clear(f); return 0; }
    d = poly_parse_max_degree (s);
    if ( d < 0 )  { mpz_rational_function_clear(f); return 0; }
    f->den = mem_alloc ((d+1)*sizeof(*f->den));
    for ( i = 0 ; i <= d ; i++ ) mpz_init (f->den[i]);
    f->d_den = mpz_poly_parse (f->den, d, s);
    if ( f->d_den < 0 ) { mpz_rational_function_clear(f); return 0; }
    return 1;
}

void mpz_rational_function_clear (mpz_rational_function_t f)
{
    int i;
    
    mpq_clear (f->y);
    for ( i = 0 ; i <= f->d_num ; i++ ) mpz_clear (f->num[i]);
    if ( f->num ) mem_free (f->num);
    if ( f->den ) {
        for ( i = 0 ; i <= f->d_den ; i++ ) mpz_clear (f->den[i]);
        mem_free (f->den);
    }
}

void mpq_ws_make_integral (mpq_t W[5])  // does not necessarily minimize the coefficients
{
    mpz_t d, x;
    mpq_t z;
    
    mpz_init (d);  mpz_init (x);  mpq_init (z);
    mpz_lcm (d,mpq_denref(W[0]),mpq_denref(W[1])); mpz_lcm (d,d,mpq_denref(W[2])); mpz_lcm (d,d,mpq_denref(W[3])); mpz_lcm (d,d,mpq_denref(W[4]));
    if ( mpz_cmp_ui(d,1) == 0 ) return;
    mpq_set_z (z,d);  mpq_mul (W[0], W[0], z);
    mpz_mul(x,d,d); mpq_set_z (z,x);  mpq_mul (W[1], W[1], z);
    mpz_mul(x,x,d); mpq_set_z (z,x);  mpq_mul (W[2], W[2], z);
    mpz_mul(x,x,d); mpq_set_z (z,x);  mpq_mul (W[3], W[3], z);
    mpz_mul(x,x,d); mpz_mul(x,x,d); mpq_set_z (z,x);  mpq_mul (W[4], W[4], z);
}


void mpz_short_ws (mpz_t A, mpz_t B, mpz_t a1, mpz_t a2, mpz_t a3, mpz_t a4, mpz_t a6)
{
    mpz_t b2, b4, b6, t1, t2;
    
    if ( ! mpz_sgn(a1) && ! mpz_sgn(a2) && ! mpz_sgn(a3) ) { mpz_set (A,a4); mpz_set (B,a6); return; }
    mpz_init(b2);  mpz_init(b4);  mpz_init(b6);  mpz_init(t1); mpz_init(t2);
    mpz_mul(t1,a1,a1);  mpz_mul_2exp (b2,a2,2);  mpz_add(b2,t1,b2);         // b2 = a1^2 + 4a2, t1 = a1^2 (fix typo in Silverman p. 42!!!!)
    mpz_add(b4,a4,a4);  mpz_mul (t2,a1,a3); mpz_add(b4,b4,t2);              // b4 = 2a4 + a1a3, t2 = a1a3
    mpz_mul(t1,a3,a3);  mpz_mul_2exp (b6,a6,2); mpz_add(b6,t1,b6);          // b6 = a3^2 + 4a6
//  mpz_mul(b8,t1,a6); mpz_mul(t1,a2,b6); mpz_add(b8,b8,t1);                // b8 = a1^2a6 + a2b6
//  mpz_add(t2,t2,a4); mpz_mul(t1,t2,a4); mpz_sub(b8,b8,t1);                // b8 = a1^2a6 + a2b6 - a4(a1a3+a4)
    mpz_mul(t2,b2,b2); mpz_mul_ui(t1,b4,24); mpz_sub(A,t1,t2);              // A = -c4 = 24b4-b2^2, t2 = b2^2
    mpz_mul_ui(t1,b4,36);  mpz_sub(t2,t2,t1); mpz_mul(t1,t2,b2);            // t1 = b2^3 - 36b2b4
    mpz_mul_ui(t2,b6,216); mpz_add(B,t1,t2);                                // B = -c6 = b2^3 - 36b2b4 + 216b6
    mpz_mul_ui(A,A,27);  mpz_mul_ui(B,B,54);                                // A = -27c4, B=-54c6
    mpz_clear (b2); mpz_clear (b4); mpz_clear (b6); mpz_clear (t1); mpz_clear (t2);
}


static long cm_jinv[13] = { 0L, 1728L, -3375L, 8000L, -32768L, 54000L, -884736L, 287496L, -12288000L, 16581375L, -884736000L, -147197952000L, -262537412640768000L };

int mpz_jinv_has_cm (mpz_t J)
{
    register int i;
    
    if ( mpz_sizeinbase (J, 2) > 61 ) return 0;
    for ( i = 0 ; i < 13 ; i++ ) if ( mpz_cmp_si(J, cm_jinv[i]) == 0 ) return 1;
    return 0;
}


static void _mpq_coeff_clear (void *f, int i) { mpq_set_ui (((mpq_t*)f)[i], 0, 1); }
static int _mpq_coeff_addto (void *f, int i, mpq_t c, void *unused) { mpq_add (((mpq_t*)f)[i], ((mpq_t*)f)[i], c); return 1; }
static int _mpq_coeff_iszero (void *f, int i) { return ! mpq_sgn (((mpq_t*)f)[i]); }

int mpq_poly_parse (mpq_t f[], int maxd, char *expr) { return poly_parse (f, maxd, expr, _mpq_coeff_clear, _mpq_coeff_addto, _mpq_coeff_iszero, 0); }
int mpq_nf_poly_parse (mpq_t f[], int *df, mpq_t g[], int *dg, int maxd, int maxn, char *expr) { return nf_poly_parse (f, df, g, dg, maxd, maxn, expr, _mpq_coeff_clear, _mpq_coeff_addto, _mpq_coeff_iszero, 0); }

void _mpz_coeff_clear (void *f, int i) { mpz_set_ui (((mpz_t*)f)[i], 0); }
int _mpz_coeff_addto (void *f, int i, mpq_t c, void *unused) { if(  mpz_cmp_ui (mpq_denref(c),1) ) return 0;  mpz_add (((mpz_t*)f)[i], ((mpz_t*)f)[i], mpq_numref(c)); return 1; }
int _mpz_coeff_iszero (void *f, int i) { return ! mpz_sgn (((mpz_t*)f)[i]); }

int mpz_poly_parse (mpz_t f[], int maxd, char *expr) { return poly_parse (f, maxd, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_nf_poly_parse (mpz_t f[], int *df, mpz_t g[], int *dg, int maxd, int maxn, char *expr) { return nf_poly_parse (f, df, g, dg, maxd, maxn, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_poly_parse_hyperelliptic_curve (mpz_t f[], int *df, mpz_t h[], int *dh, int maxd, char *expr) { return poly_parse_hyperelliptic_curve (f, df, h, dh, maxd, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_poly_parse_superelliptic_curve (int *m, mpz_t f[], int *df, int maxd, char *expr) { return poly_parse_superelliptic_curve (m, f, df, maxd, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_nf_poly_parse_hyperelliptic_curve (mpz_t f[], int *df, mpz_t h[], int *dh, mpz_t g[], int *dg, int maxd, int maxn, char *expr)  { return nf_poly_parse_hyperelliptic_curve (f, df, h, dh, g, dg, maxd, maxn, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_poly_parse_conic_cover (mpz_t g[6], mpz_t f[], int d, char *expr) { return poly_parse_conic_cover (g, f, d, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_poly_parse_plane_conic (mpz_t f[6], char *expr) { return poly_parse_plane_conic (f, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_poly_parse_plane_cubic (mpz_t f[10], char *expr) { return poly_parse_plane_cubic (f, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_poly_parse_plane_quartic (mpz_t f[15], char *expr) { return poly_parse_plane_quartic (f, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_poly_parse_plane_curve (mpz_t f[], int d, char *expr) { return poly_parse_plane_curve (f, d, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_nf_poly_parse_plane_conic (mpz_t f[6], mpz_t g[], int *dg, int maxn, char *expr) { return nf_poly_parse_plane_conic (f, g, dg, maxn, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_nf_poly_parse_plane_cubic (mpz_t f[10],  mpz_t g[], int *dg, int maxn, char *expr) { return nf_poly_parse_plane_cubic (f, g, dg, maxn, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_nf_poly_parse_plane_quartic (mpz_t f[15], mpz_t g[], int *dg, int maxn, char *expr) { return nf_poly_parse_plane_quartic (f, g, dg, maxn, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }
int mpz_nf_poly_parse_plane_curve (mpz_t f[], int d, mpz_t g[], int *dg, int maxn, char *expr)  { return nf_poly_parse_plane_curve (f, d, g, dg, maxn, expr, _mpz_coeff_clear, _mpz_coeff_addto, _mpz_coeff_iszero, 0); }

void mpz_nf_poly_print_plane_curve (mpz_t f[], int d, mpz_t g[], int n);
int mpz_nf_poly_sprint_plane_curve (char *buf, mpz_t f[], int d, mpz_t g[], int n);

// discriminant and resultant code (such as it is) starts here

void mpz_print_matrix (mpz_t *M, int n)
{
    int i,j;
    
    for ( i = 0 ; i < n ; i++ ) { for ( j = 0 ; j < n ; j++ ) gmp_printf ("%4Zd  ", M[i*n+j]); puts (""); }
    puts ("");          
}

// compute the determinant of an integer n*n matrix using simple Bareiss algorithm
// no attempt is made to be clever about choosing pivots or to take advantage of sparseness
// M specifiies an array whose i*n+j entry holds the (i,j) entery of the matrix (indexed from zero).
// M is destroyed in the process
void mpz_destructive_determinant (mpz_t D, mpz_t *M, int n, mpz_t w[2])
{
    register int i, j, k, s;

    // the general code below works fine in these small cases, but its a little faster to hard wire them
    switch (n) {
    case 1: mpz_set(D,M[0]); return;
    case 2: mpz_mul(w[0],M[0],M[3]);  mpz_mul(w[1],M[1],M[2]);  mpz_sub(D,w[0],w[1]); return;
    case 3: mpz_mul(w[0],M[4],M[8]);  mpz_mul(w[1],M[5],M[7]);  mpz_sub(w[0],w[0],w[1]);  mpz_mul(M[0],M[0],w[0]);
             mpz_mul(w[0],M[1],M[8]);  mpz_mul(w[1],M[2],M[7]);  mpz_sub(w[0],w[0],w[1]);  mpz_mul(M[3],M[3],w[0]);
             mpz_mul(w[0],M[1],M[5]);  mpz_mul(w[1],M[2],M[4]);  mpz_sub(w[0],w[0],w[1]);  mpz_mul(M[6],M[6],w[0]);
             mpz_sub(D,M[0],M[3]);  mpz_add(D,D,M[6]);  return;
    }
    s = 1;
    for ( k = 0 ; k < n-1 ; k++ ) {
        if ( ! mpz_sgn(M[k*n+k]) ) {            // if next diagonal entry is zero, look for a row-swap
            for ( i = k+1 ; i < n ; i++ ) if ( mpz_sgn(M[i*n+k]) ) break;
            if ( i == n ) { mpz_set_ui(D,0); return; }
            for ( j = k ; j < n ; j++ ) mpz_swap (M[i*n+j], M[k*n+j]);
            s *= -1;
        }
        for ( i = k+1 ; i < n ; i++ ) {
            for ( j = k+1 ; j < n ; j++ ) {
                mpz_mul(w[0],M[i*n+j],M[k*n+k]);
                mpz_mul(w[1],M[i*n+k],M[k*n+j]);
                mpz_sub (w[0],w[0],w[1]);
                // note that divexact doesn't seem to like zero numerator (which it really should handle...)
                if ( k >= 1 && mpz_sgn(w[0]) ) mpz_divexact(M[i*n+j],w[0],M[(k-1)*n+(k-1)]); else mpz_set (M[i*n+j],w[0]);
            }
        }
    }
    if ( s > 0 ) mpz_set (D, M[n*n-1]); else mpz_neg (D, M[n*n-1]);
}

// compute the determinant of an integer n*n matrix using simple Bareiss algorithm
// no attempt is made to be clever about choosing pivots or to take advantage of sparseness
// m specifiies an array whose i*n+j entry holds the (i,j) entery of the matrix (indexed from zero).
// m is destroyed in the process
// overflow will easily cause the assert to fail if things are at all big
long i_destructive_determinant (long *m, int n)
{
    register int i, j, k, s;
    register int128_t x;


    // the general code below works fine in these small cases, but it's faster to hard wire them
    switch (n) {
    case 1: return m[0];
    case 2: return m[0]*m[3] - m[1]*m[2];
    case 3: return m[0]*(m[4]*m[8]-m[5]*m[7]) - m[3]*(m[1]*m[8]-m[2]*m[7]) + m[6]*(m[1]*m[5]-m[2]*m[4]);
    }
    s = 1;
    for ( k = 0 ; k < n-1 ; k++ ) {
        if ( ! m[k*n+k] ) {            // if next diagonal entry is zero, look for a row-swap
            for ( i = k+1 ; i < n ; i++ ) if ( m[i*n+k] ) break;
            if ( i == n ) return 0;
            for ( j = k ; j < n ; j++ ) { x = m[i*n+j]; m[i*n+j] = m[k*n+j]; m[k*n+j] = x; }
            s *= -1;
        }
        for ( i = k+1 ; i < n ; i++ ) {
            for ( j = k+1 ; j < n ; j++ ) {
                x = m[i*n+j]*m[k*n+k] - m[i*n+k]*m[k*n+j];
                if ( k ) softassert (x%m[(k-1)*(n+1)] == 0);
                m[i*n+j] = k ? x / m[(k-1)*(n+1)] : x;
            }
        }
    }
    return s*m[n*n-1];
}

int128_t i128_destructive_determinant (int128_t *m, int n)
{
    register int i, j, k, s;
    register int128_t x;


    // the general code below works fine in these small cases, but it's faster to hard wire them
    switch (n) {
    case 1: return m[0];
    case 2: return m[0]*m[3] - m[1]*m[2];
    case 3: return m[0]*(m[4]*m[8]-m[5]*m[7]) - m[3]*(m[1]*m[8]-m[2]*m[7]) + m[6]*(m[1]*m[5]-m[2]*m[4]);
    }
    s = 1;
    for ( k = 0 ; k < n-1 ; k++ ) {
        if ( ! m[k*n+k] ) {            // if next diagonal entry is zero, look for a row-swap
            for ( i = k+1 ; i < n ; i++ ) if ( m[i*n+k] ) break;
            if ( i == n ) return 0;
            for ( j = k ; j < n ; j++ ) { x = m[i*n+j]; m[i*n+j] = m[k*n+j]; m[k*n+j] = x; }
            s *= -1;
        }
        for ( i = k+1 ; i < n ; i++ ) {
            for ( j = k+1 ; j < n ; j++ ) {
                x = m[i*n+j]*m[k*n+k] - m[i*n+k]*m[k*n+j];
                if ( k ) softassert (x%m[(k-1)*(n+1)] == 0);
                m[i*n+j] = k ? x / m[(k-1)*(n+1)] : x;
            }
        }
    }
    return s*m[n*n-1];
}

// general discriminant code -- w shoule be null or point to d*d+2 initialized mpz_t's, this code is thread safe
// optimizations for d <= 4 mean w only needs to have 0,1,3,8 entries for d=1,2,3,4
void mpz_poly_discriminant (mpz_t D, mpz_t f[], int d, mpz_t *w)
{
    mpz_t *M, *m;
    register int i, k;
    
    assert ( mpz_sgn(f[d]) );
    if ( d < 1 ) { mpz_set_ui(D,0); return; }

    if ( ! w ) w = m = mpz_poly_alloc (d*d+1); else m = 0;
    switch (d) {
    case 1: mpz_set_ui(D,1); break;
    case 2: mpz_mul(D,f[1],f[1]);  mpz_mul(w[0],f[0],f[2]); mpz_mul_2exp(w[0],w[0],2); mpz_sub(D,D,w[0]); break;
    case 3: // this is about a 2x speedup
        mpz_mul(w[0],f[2],f[2]);
        mpz_mul(w[1],f[1],f[2]); mpz_mul_ui(w[1],w[1],18);
        mpz_mul(w[2],f[0],f[3]); mpz_mul_ui(w[2],w[2],27); mpz_sub(w[1],w[1],w[2]); mpz_mul(w[1],w[1],f[3]);
        mpz_mul(w[2],f[2],w[0]); mpz_mul_ui(w[2],w[2],4); mpz_sub(w[1],w[1],w[2]);
        mpz_mul(D,f[0],w[1]);
        mpz_mul(w[1],f[1],f[3]); mpz_mul_ui(w[1],w[1],4); mpz_sub(w[0],w[0],w[1]); mpz_mul(w[0],w[0],f[1]); mpz_mul(w[0],w[0],f[1]);
        mpz_add(D,D,w[0]);
        break;
    case 4: // this is about a 2x speedup
        mpz_mul(w[0],f[0],f[0]); mpz_mul(w[1],f[1],f[1]); mpz_mul(w[2],f[2],f[2]); mpz_mul(w[3],f[0],f[2]); mpz_mul(w[4],f[0],f[3]);
        mpz_mul_ui(w[5],w[3],144); mpz_submul_ui(w[5],w[1],27); mpz_mul(w[5],w[5],w[1]);                            // w5 := f1^2*(144*f0*f2 - 27*f1^2);
        mpz_mul(w[6],f[1],f[3]); mpz_mul_ui(w[6],w[6],192); mpz_addmul_ui(w[6],w[2],128);                           // w6 := 192*f1*f3 + 128*f2^2;
        mpz_mul(w[7],f[0],f[4]); mpz_mul_ui(w[7],w[7],256); mpz_sub(w[7],w[7],w[6]); mpz_addmul(w[5],w[7],w[0]);    // w5 := w5 + f0^2*(256*f0*f4 - w6);
        mpz_mul_ui(w[6],w[3],144); mpz_submul_ui(w[6],w[1],6); mpz_mul(w[6],w[6],w[4]);                             // w6 := f0*f3*(144*f0*f2 - 6*f1^2);
        mpz_mul_ui(w[7],w[3],80); mpz_submul_ui(w[7],w[1],18); mpz_mul(w[7],w[7],f[2]); mpz_submul(w[6],w[7],f[1]); // w6 := w6-f1*f2*(80*f0*f2 - 18*f1^2);
        mpz_mul(w[5],w[5],f[4]); mpz_addmul(w[5],f[3],w[6]);                                                        // w5 := f4*w5 + f3*w6;
        mpz_mul_ui(w[6],w[3],4); mpz_sub(w[6],w[6],w[1]); mpz_mul(w[6],w[6],w[2]); mpz_mul(w[6],w[6],f[2]);         // w6 := f2^3*(4*f0*f2 - f1^2);
        mpz_addmul_ui(w[5],w[6],4); mpz_mul(D,f[4],w[5]);                                                           // D := f4*(w5 + 4*w6);
        mpz_mul_ui(w[5],w[4],27); mpz_mul(w[6],f[1],f[2]); mpz_submul_ui(w[5],w[6],18); mpz_mul(w[5],w[5],f[0]);    // w5 := f0*(27*f0*f3 - 18*f1*f2);
        mpz_mul(w[6],f[1],w[1]); mpz_addmul_ui(w[5],w[6],4); mpz_mul(w[5],w[5],f[3]);                               // w5 := f3*(w5 + 4*f1^3);
        mpz_mul_ui(w[6],w[3],4); mpz_sub(w[6],w[6],w[1]); mpz_addmul(w[5],w[6],w[2]); mpz_mul(w[5],w[5],f[3]);      // w5 := f3*(w5 + f2^2*(4*f0*f2-f1^2));
        mpz_submul(D,f[3],w[5]);                                                                                    // D := D-f3*w5;
        break;
    }
    if ( d <= 4 ) { if ( m ) { mpz_poly_free (m,d*d+1); } return; }
    
    // row reduce the Sylvester matrix to a d x d matrix and then compute the determinant
    M = w+2;
        
    // reverse the order of the rows so that smaller coefficients are on top (also removes the need to adjust the sign at the end)
    for ( i = 0 ; i < d ; i++ ) mpz_mul_ui(M[i],f[d-i],d-i);            // first row is the derivative of f, with terms stored from high to low degree
    for ( i = 0 ; i < d-1 ; i++ )
        { mpz_mul_ui(w[0],f[d-i-1],d);  mpz_sub(M[d+i],M[i+1],w[0]); }  // second row is x*f'-d*f
    mpz_mul_ui(w[0],f[0],d);  mpz_neg(M[d+i],w[0]);
    for ( k = 2 ; k < d ; k++ ) {
        for ( i = 0 ; i < d-1 ; i++ ) {
            mpz_mul(w[0],f[d],M[(k-1)*d+i+1]);  mpz_mul(w[1],M[(k-1)*d],f[d-i-1]);
            mpz_sub (M[k*d+i],w[0],w[1]);
        }
        mpz_mul(w[0],M[(k-1)*d],f[0]);  mpz_neg (M[k*d+i],w[0]);
    }
    mpz_destructive_determinant (D, M, d, w);
    mpz_pow_ui (w[0], f[d], ((d-2)*(d-3))/2);
    mpz_divexact(D,D,w[0]);
    if ( m ) mpz_poly_free (m,d*d+1);
    return;
}


// computes discriminant of integer polynomial, no protection against overflow (if poly is monic, answer will be correct mod 2^64, but otherwise not nescessarily)
long i_poly_discriminant (long f[], int d)
{
    long m[d*d]; // we assume d is small enough to safely allocate d*d longs on the stack
    register long x;
    register int i, k;
    
    assert ( f[d] );
    if ( d < 1 ) return 0;
    switch (d) {
    case 1: return 1;
    case 2: return f[1]*f[1]-4*f[0]*f[2];
    case 3: x=f[2]*f[2]; return f[0]*(f[3]*(18*f[1]*f[2] - 27*f[0]*f[3]) - 4*f[2]*x) + f[1]*f[1]*(x - 4*f[1]*f[3]);
    case 4: {
        register long f0=f[0]; register long f1=f[1]; register long f2=f[2]; register long f3=f[3]; register long f4=f[4];
        register long f02=f0*f0; register long f12=f1*f1; register long f22=f2*f2; register long f0f2=f0*f2; register long f0f3=f0*f3;
        return f4*(f4*(f02*(256*f0*f4-(192*f1*f3+128*f22))+f12*(144*f0f2-27*f12)) + f3*(f0f3*(144*f0f2-6*f12)-f2*(f1*(80*f0f2-18*f12))) + 4*f2*f22*(4*f0f2-f12)) -
               f3*f3*(f3*(f0*(27*f0f3-18*f1*f2)+4*f1*f12) + f22*(4*f0f2-f12));
    }}

    // row reduce the Sylvester matrix to a d x d matrix and then compute the determinant
    // reverse the order of the rows so that smaller coefficients are on top (also removes the need to adjust the sign at then end)
    for ( i = 0 ; i < d ; i++ ) m[i] = f[d-i]*(d-i);             // first row is the derivative of f, with terms stored from high to low degree
    for ( i = 0 ; i < d-1 ; i++ ) m[d+i] = m[i+1] - d*f[d-i-1];  // second row is x*f'-d*f
    m[d+i] = -d*f[0];
    for ( k = 2 ; k < d ; k++ ) {
        for ( i = 0 ; i < d-1 ; i++ ) m[k*d+i] = f[d]*m[(k-1)*d+i+1] - m[(k-1)*d]*f[d-i-1];
        m[k*d+i] = -f[0]*m[(k-1)*d];
    }
    for ( x = f[d], i = 1 ; i < ((d-2)*(d-3))/2 ; i++ ) x *= f[d];
    return i_destructive_determinant (m, d) / x;
}


void mpz_fast_poly_discriminant (mpz_t D, mpz_t f[], int d)
{
    static int init;
    static mpz_t w1, w2, w3, w4, f02, f12, f22, f32, f33;
    static mpz_t *w;
    static int maxd;
    int i;

    // hack to free up statically allocated resources
    if ( ! D ) {
        if ( ! init ) return;
        mpz_clear (w1);  mpz_clear (w2);  mpz_clear(w3); mpz_clear (w4); mpz_clear (f02); mpz_clear (f12); mpz_clear (f22); mpz_clear (f32); mpz_clear (f33);
        if ( maxd ) for ( i = 0 ; i < maxd*maxd+2 ; i++ ) mpz_clear (w[i]);
        free (w); w = 0;
        init = maxd = 0;
        return;
    }
    if ( d <= 0 ) { mpz_set_ui(D,0); return; }
    
    // statically allocate -- this function needs to be as fast as we can make it, it may get called a lot (of course this is NOT thread safe)
    if ( ! init ) { mpz_init (w1);  mpz_init (w2);  mpz_init(w3); mpz_init (w4); mpz_init (f02); mpz_init (f12); mpz_init (f22); mpz_init (f32); mpz_init (f33); init = 1; }
    
    assert ( mpz_sgn(f[d]) );

    // if poly is monic and depressed and either quintic or trinomial
    if ( mpz_cmp_ui (f[d],1) == 0 && ! mpz_sgn(f[d-1]) ) {
        for ( i = d-1 ; i > 1 ; i-- ) if ( mpz_sgn(f[i]) ) break;
        if ( i == 1 ) {
            // optimized code for x^d+a*x+b case  D = s1*(d-1)^(d-1)*f1^d + s0*d^d*f0^(d-1), where s1 = 1 if (d-1)=0,1 mod 4 (s1=-1 ow) and s0 = 1 if d=0,1 mod 4 (s0=-1 ow)
            if ( mpz_sgn(f[1]) ) {
                mpz_ui_pow_ui (w1, (d-1), (d-1));
                mpz_pow_ui (D, f[1], d);
                mpz_mul (D, D, w1);
                if ( ((d-1)&3) >= 2 ) mpz_neg (D, D);
            } else {
                mpz_set_ui(D,0);
            }
            if ( mpz_sgn(f[0]) ) {
                mpz_ui_pow_ui (w1, d, d);
                mpz_pow_ui (w2, f[0], d-1);
                mpz_mul (w2, w2, w1);
                if ( (d&3) < 2) mpz_add (D, D, w2); else mpz_sub (D, D, w2);
            }
            return;
        } else if ( (d == 5)  ) {
            // optimized code for x^5+f3*x^3+f2*x^2+f1*x+f0
            mpz_mul(f02,f[0],f[0]);  mpz_mul(f12,f[1],f[1]);  mpz_mul(f22,f[2],f[2]);  mpz_mul(f32,f[3],f[3]);  mpz_mul(f33,f32,f[3]);
            // D := f0 * (f0*(f0*(3125*f0 - 3750*f2*f3) + f1*(2000*f1*f3 + 2250*f22 - 900*f33) + 825*f22*f32 + 108*f32*f33) + f2*(f1*(560*f1*f32 -1600*f12 - 630*f22*f3 - 72*f32^2) + f22*(108*f22 + 16*f33)))
            //        + f12 * (f1*(256*f12 - 128*f1*f32 + f3*(144*f22 + 16*f33)) - f22*(27*f22 + 4*f33));
            if ( mpz_sgn(f[0]) ) {
                mpz_mul_ui(w1,f[0],3125);  mpz_mul(w2,f[2],f[3]); mpz_mul_ui(w2,w2,3750); mpz_sub(w1,w1,w2); mpz_mul(w1,w1,f[0]);
                mpz_mul(w2,f[1],f[3]); mpz_mul_ui(w2,w2,2000); mpz_mul_ui(w3,f22,2250); mpz_add(w2,w2,w3); mpz_mul_ui(w3,f33,900); mpz_sub(w2,w2,w3); mpz_mul(w2,w2,f[1]);mpz_add(w1,w1,w2);
                mpz_mul(w2,f22,f32); mpz_mul_ui(w2,w2,825); mpz_add(w1,w1,w2); mpz_mul(w2,f32,f33); mpz_mul_ui(w2,w2,108); mpz_add(w1,w1,w2); mpz_mul(w1,w1,f02);
                mpz_mul(w2,f[1],f32); mpz_mul_ui(w2,w2,560); mpz_mul_ui(w3,f12,1600); mpz_sub(w2,w2,w3); mpz_mul(w3,f22,f[3]); mpz_mul_ui(w3,w3,630); mpz_sub(w2,w2,w3);
                mpz_mul(w3,f32,f32); mpz_mul_ui(w3,w3,72); mpz_sub(w2,w2,w3); mpz_mul(w2,w2,f[2]); mpz_mul(w2,w2,f[1]);
                mpz_mul_ui(w3,f22,108); mpz_mul_2exp(w4,f33,4); mpz_add(w3,w3,w4); mpz_mul(w3,w3,f22); mpz_mul(w3,w3,f[2]); mpz_add(w2,w2,w3); mpz_mul(w2,w2,f[0]); mpz_add(w1,w1,w2);
            } else {
                mpz_set_ui(w1,0);
            }
            if ( mpz_sgn(f[1]) ) {
                mpz_mul_2exp(w2,f12,8); mpz_mul(w3,f[1],f32); mpz_mul_2exp(w3,w3,7); mpz_sub(w2,w2,w3); mpz_mul_ui(w3,f22,144); mpz_mul_2exp(w4,f33,4); mpz_add(w3,w3,w4); mpz_mul(w3,w3,f[3]); mpz_add(w2,w2,w3);
                mpz_mul(w2,w2,f[1]); mpz_mul_ui(w3,f22,27); mpz_mul_2exp(w4,f33,2); mpz_add(w3,w3,w4); mpz_mul(w3,w3,f22); mpz_sub(w2,w2,w3); mpz_mul(w2,w2,f12);
            } else {
                mpz_set_ui(w2,0);
            }
            mpz_add (D,w1,w2);
            return;
        }
    }
    if ( d > maxd ) {
        w = realloc (w, (d*d+2)*sizeof(mpz_t));
        for ( i = maxd ? maxd*maxd+2 : 0 ; i < d*d+2 ; i++ ) mpz_init (w[i]);
        maxd = d;
    }
    // general case
     mpz_poly_discriminant(D,f,d,w);
}

// thread safe, we don't worry particularly about efficiency here
void mpz_poly_resultant (mpz_t R, mpz_t f[], int d_f, mpz_t g[], int d_g)
{
    mpz_t *M, w[2];
    register int i, j, n;
    
    // just create the Sylvester matrix and compute its determinant, don't try to be clever (currently this code is used only for testing)
    mpz_init (w[0]); mpz_init (w[1]);
    n = d_f+d_g;
    M = mem_alloc (n*n*sizeof(mpz_t));
    for ( i = 0 ; i < n*n ; i++ ) mpz_init(M[i]);
    for ( i = 0 ; i < d_g ; i++ ) for ( j = i ; j <= i+d_f ; j++ ) mpz_set (M[i*n+j], f[i+d_f-j]);
    for ( ; i < n ; i++ ) for ( j = i-d_g ; j <= i ; j++ ) mpz_set (M[i*n+j], g[i-j]);
    mpz_destructive_determinant (R, M, n, w);
    mpz_clear (w[0]); mpz_clear (w[1]);
    for ( i = 0 ; i < n*n ; i++ ) mpz_clear(M[i]);
    mem_free (M);
}


// computes the discriminant of the hyperelliptic curve y^2 + h(x)y = f(x)
// replacing y by (y-h/2) and multiply through by 4 gives the isomorphic curve y^2 = k(x) = 4*f(x)+h(x)^2 with genus = floor((deg(k)-1)/2)
// if k(x) has odd degree then the discriminant of the curve is lc(k)^2*disc(k) / 2^(4g+4)
// if k(x) has even degree then the discriminant of the curve is disc(k) / 2^(4g+4)
// This is taken from the Magma code and agrees with Lockhart's paper in the odd degree case
// w should be null or point to d*d+d+3 inited mpz's, where d=2g+2
void mpz_hyperelliptic_curve_discriminant (mpz_t D, mpz_t f[], int df, mpz_t h[], int dh, mpz_t *w)
{
    static mpz_t *_w;
    static int _maxd;

    if ( ! D ) { if ( _w ) { for ( int i = 0 ; i < _maxd*_maxd+_maxd+3 ; i++ ) mpz_clear(_w[i]); free(_w); _w = 0; _maxd = 0; } return; }

    assert(df>=0);
    
    int d = 2*dh > df ? 2*dh : df;
    if ( ! w ) {
        if ( ! (w=_w) || d > _maxd ) {
            w = _w = realloc (_w, (d*d+d+3)*sizeof(*_w));
            for ( int i = _maxd ? (_maxd*_maxd+_maxd+3) : 0 ; i < d*d+d+3 ; i++ ) mpz_init(w[i]);
            _maxd = d;
        }
    }
    for ( int i = 0 ; i <= d ; i++ ) mpz_set_ui(w[i],0);
    for ( int i = 0 ; i <= dh ; i++ ) for ( int j = 0 ; j <= dh ; j++ ) mpz_addmul (w[i+j], h[i], h[j]);
    for ( int i = 0 ; i <= df ; i++ ) mpz_addmul_ui (w[i], f[i], 4);
    while ( d >= 0 && !mpz_sgn(w[d]) ) d--;
    mpz_poly_discriminant (D, w, d, w+d+1);
    if ( (d&1) ) { mpz_mul (D, D, w[d]);  mpz_mul (D, D, w[d]); }
    mpz_div_2exp (D, D, 4*((d-1)/2)+4);
}

void i_hyperelliptic_curve_discriminant (mpz_t D, long f[], int df, long h[], int dh, mpz_t *w)
{
    static mpz_t *_w;
    static int _maxd;

    if ( ! D ) { if ( _w ) { for ( int i = 0 ; i < _maxd*_maxd+_maxd+3 ; i++ ) mpz_clear(_w[i]); free(_w); _w = 0; _maxd = 0; } return; }

    for ( int i = 0 ; i <= dh ; i++ ) assert(h[i]>=0 && !(h[i]>>31));

    assert(df>=0);
    
    int d = 2*dh > df ? 2*dh : df;
    if ( ! w ) {
        if ( ! (w=_w) || d > _maxd ) {
            w = _w = realloc (_w, (d*d+d+3)*sizeof(*_w));
            for ( int i = _maxd ? (_maxd*_maxd+_maxd+3) : 0 ; i < d*d+d+3 ; i++ ) mpz_init(w[i]);
            _maxd = d;
        }
    }
    for ( int i = 0 ; i <= d ; i++ ) mpz_set_ui(w[i],0);
    for ( int i = 0 ; i <= df ; i++ ) { mpz_set_si (w[i], f[i]); mpz_mul_2exp(w[i],w[i],2); }
    for ( int i = 0 ; i <= dh ; i++ ) for ( int j = 0 ; j <= dh ; j++ ) mpz_add_ui (w[i+j], w[i+j], h[i]*h[j]);
    while ( d >= 0 && !mpz_sgn(w[d]) ) d--;
    mpz_poly_discriminant (D, w, d, w+d+1);
    if ( (d&1) ) { mpz_mul (D, D, w[d]);  mpz_mul (D, D, w[d]); }
    mpz_div_2exp (D, D, 4*((d-1)/2)+4);
}

// sets g to 4*f+h^2, remove factor of 4 if possible.  g and f may overlap
int mpz_hyperelliptic_curve_normalize (mpz_t g[], mpz_t f[], int df, mpz_t h[], int dh)
{
    register int i;
    
    if ( dh < 0 ) { mpz_poly_copy (g, f, df); return df; }
    for ( i = 0 ; i <= df ; i++ ) mpz_mul_2exp (g[i], f[i], 2);
    while ( i <= 2*dh ) mpz_set_ui(g[i++], 0);
    for ( i = 0 ; i <= dh ; i++ ) for ( int j = 0 ; j <= dh ; j++ ) mpz_addmul (g[i+j],h[i],h[j]);
    int dg = ( 2*dh > df ? 2*dh : df );
    while ( dg >= 0 && !mpz_sgn(g[dg]) ) dg--;
    for ( i = 0 ; i <= dg ; i++ ) if ( ! mpz_divisible_2exp_p (g[i], 2) ) break;
    if ( i > dg ) for ( i = 0 ; i <= dg ; i++ ) mpz_div_2exp (g[i], g[i], 2);
    return dg;
}

// dynamically allocate buffer, it could be big
void _mpz_poly_print (mpz_t f[], int df, char x)
{
    char *buf;
    register int i, n;
    
    for ( n = 4, i = 0 ; i <= df ; i++ ) n += 16 + mpz_sizeinbase (f[i], 10);   // 16 bytes accounts for sign, space, x^, and exponent < 2^31
    assert ( n > 0 );
    buf = malloc (n);
    i = _mpz_poly_sprint (buf, f, df, x);
    assert ( i > 0 && i < n );
    puts (buf);
    free (buf);
}

int mpz_poly_sprint_coeffs (char *buf, mpz_t f[], int df)
{
    char *s = buf; *s++ = '[';
    for ( int i = 0 ; i <= df ; i++ ) { if ( i ) { *s++ = ','; } mpz_get_str(s,10,f[i]); while ( *s ) { s++; }; }
    *s++ = ']'; *s++ = '\0';
    return s-buf;
}

void mpz_poly_print_coeffs (mpz_t f[], int df)
{
    char *buf;
    int m, n;
    
    n = 3;
    for ( int i = 0 ; i <= df ; i++ ) n += 1 + mpz_sizeinbase (f[i], 10);
    assert ( n > 0 );
    buf = malloc (n);
    m = mpz_poly_sprint_coeffs (buf,f,df);
    assert (m<n);
    puts (buf);
    free (buf);
}

int _mpz_poly_sprint (char *s, mpz_t f[], int df, char x)
{
    register char *t;
    register int i;
    
    df = mpz_poly_degree (f, df);
    if ( df < 0 ) { strcpy (s, "[0]");  return strlen(s); }
    t = s;
    if ( df >= 2 ) {
        if ( mpz_cmp_ui (f[df],1) == 0 ) { t += gmp_sprintf (t, "[%c^%d", x, df); } else if ( mpz_cmp_si (f[df],-1) == 0 ) { t += gmp_sprintf (t, "[-%c^%d", x, df); } else { t += gmp_sprintf (t, "[%Zd*%c^%d", f[df], x, df); }
    } else if ( df == 1 ) {
        if ( mpz_cmp_ui (f[df],1) == 0 ) { t += gmp_sprintf (t, "[%c", x); } else if ( mpz_cmp_si(f[df],-1) == 0 ) { t += gmp_sprintf (t, "[-%c", x); } else { t += gmp_sprintf (t, "[%Zd*%c", f[df], x); }
    } else {
        t += gmp_sprintf (t, "[%Zd", f[df]);
    }
    for ( i = df-1 ; i >= 0 ; i-- ) {
        if ( mpz_cmp_ui (f[i],1) > 0 ) {
            t += gmp_sprintf (t, " + %Zd", f[i]); if ( i ) *t++ = '*';
        } else if ( mpz_cmp_ui(f[i],1) == 0 ) {
            t += gmp_sprintf (t, " + ");
        } else if ( mpz_cmp_si(f[i],-1) == 0 ) {
            t += gmp_sprintf (t, " - ");
        } else if ( mpz_cmp_si(f[i],-1) < 0 ) {
            mpz_neg (f[i], f[i]);
            t += gmp_sprintf (t, " - %Zd", f[i]); if ( i ) *t++ = '*';
            mpz_neg (f[i], f[i]);
        }
        if ( mpz_sgn(f[i]) ) {
            if ( i >= 2 ) {
                t += gmp_sprintf (t, "%c^%d", x, i);
            } else if ( i == 1 ) {
                t += gmp_sprintf (t, "%c", x);
            } else {
                if ( mpz_cmpabs_ui (f[i],1)==0 ) *t++ = '1';
            }
        }
    }
    *t++ = ']';
    *t= '\0';
    return t-s;
}

// dynamically allocate buffer, it could be big
void _mpz_nf_poly_print (mpz_t f[], int df, mpz_t g[], int dg, char x, char a)
{
    char *buf;
    register int i, n;

    assert ( dg >= 1 );
    for ( n = 4, i = 0 ; i < (df+1)*dg + dg + 1 ; i++ ) n += 16 + mpz_sizeinbase (f[i], 10);   // 16 bytes accounts for sign, space, x^, possible parens, and exponent < 10^7
    assert ( n > 0 );
    buf = malloc (n);
    i = _mpz_nf_poly_sprint (buf, f, df, g, dg, x, a);
    assert ( i > 0 && i < n );
    puts (buf);
    free (buf);
}


int _mpz_nf_poly_sprint (char *s, mpz_t f[], int df, mpz_t g[], int dg, char x, char a)
{
    char *t, *u;
    int d;

    assert ( dg >= 1 );
    while ( df >= 0 && mpz_poly_degree(f+df*dg,dg-1) < 0 ) df--;
    if ( df < 0 ) {
        strcpy (s, "[0]/"); t = s+4;
        u = t + _mpz_poly_sprint(t, g, dg, a);
        *t = '('; *(u-1) = ')';
        return u-s;
    }
    if ( df == 0 ) {
        d = mpz_poly_degree (f, dg-1);
        t = s + _mpz_poly_sprint(s, f, d, a);
        *t++ = '/';
        u = t + _mpz_poly_sprint(t, g, dg, a);
        *t = '('; *(u-1) = ')';
        return u-s;
    }
    t = s;
    *t++ = '[';
    for ( int i = df ; i >= 0 ; i -- ) {
        d = mpz_poly_degree (f+i*dg, dg-1);
        if ( d == -1 ) continue;
        if ( i < df ) t += sprintf(t, " + ");
        u = t + _mpz_poly_sprint(t, f+i*dg, d, a);
        if ( mpz_poly_terms (f+i*dg, d) == 1 ) {
            *(--u) = '\0';
            memmove(t, t+1, u-t);
            u--;
        } else {
            *t = '('; *(u-1) = ')';
        }
        t = u;
        if ( i > 0 ) { *t++ = '*';  *t++ = x; }
        if ( i > 1 ) t += sprintf(t,"^%d", i);
    }
    *t++ = ']';  *t++ = '/';
    u = t + _mpz_poly_sprint(t, g, dg, a);
    *t = '('; *(u-1) = ')';
    return u-s;
}


// dynamically allocate buffer, it could be big
void mpz_poly_print_plane_curve (mpz_t f[], int d)
{
    char *buf;
    register int i, n;
    
    for ( n = 4, i = 0 ; i < (d+1)*(d+2)/2 ; i++ ) n += 32 + mpz_sizeinbase (f[i], 10);   // 32 bytes accounts for sign, space, x^a*y^b*z^c, assuming a,b,c < 10^6
    buf = malloc(n);
    mpz_poly_sprint_plane_curve (buf, f, d);
    puts (buf);
    free (buf);
}

// coefficient orderding is lex monomial x...x, x...xy, ..., z...z (reverse lex order on exponent vectors)
int mpz_poly_sprint_plane_curve (char *s, mpz_t f[], int d)
{
    mpz_t w;
    register char *t;
    register int i, x, y, z;
    int first = 1;
    
    mpz_init (w);
    t = s;
    i = 0;
    *t++ = '[';
    for ( x = d ; x >= 0 ; x-- ) {
        for ( y = d-x ; y >= 0 ; y--, i++ ) {
            z = d-y-x;
            if ( mpz_cmp_ui(f[i],1) > 0) {
                t += gmp_sprintf (t, " + %Zd", f[i]); *t++ = '*';
            } else if ( mpz_cmp_ui(f[i],1) == 0 ) {
                t += sprintf (t, " + ");
            } else if ( mpz_cmp_si (f[i],-1) == 0 ) {
                t += sprintf (t, " - ");
            } else if ( mpz_cmp_si (f[i],-1) < 0 ) {
                mpz_neg(w, f[i]);
                t += gmp_sprintf (t, " - %Zd", w); *t++ = '*';
            }
            if ( mpz_sgn(f[i]) ) {
                if ( first ) { if ( mpz_sgn(f[i]) > 0 ) { memmove (s+1,s+4,t-s-3); t-=3; } else { s[1] = '-'; memmove(s+2,s+4,t-s-2); t-=2; } first = 0; }
                if ( x >= 2 ) {
                    t += sprintf (t, "x^%d", x);
                } else if ( x == 1 ) {
                    t += sprintf (t, "x");
                }
                if ( x && x < d ) *t++ = '*';
                if ( y >= 2 ) {
                    t += sprintf (t, "y^%d", y);
                } else if ( y == 1 ) {
                    t += sprintf (t, "y");
                }
                if ( y && x+y < d ) *t++ = '*';
                if ( z >= 2 ) {
                    t += sprintf (t, "z^%d", z);
                } else if ( z == 1 ) {
                    t += sprintf (t, "z");
                }
                first = 0;
            }
        }
    }
    *t++ = ']'; *t++ ='\0';
    mpz_clear (w);
    return t-s;
}


// dynamically allocate buffer, it could be big
void mpz_nf_poly_print_plane_curve (mpz_t f[], int d, mpz_t g[], int n)
{
    char *buf;
    register int i, m;

    m = 8;
    for ( i = 0 ; i < n ; i++ ) m += 32 + mpz_sizeinbase (g[i], 10);
    for ( i = 0 ; i < n*(d+1)*(d+2)/2 ; i++ ) m += 32 + mpz_sizeinbase (f[i], 10);   // 32 bytes accounts for sign, space, x^a*y^b*z^c, assuming a,b,c < 10^6
    buf = malloc(m);
    mpz_nf_poly_sprint_plane_curve (buf, f, d, g, n);
    puts (buf);
    free (buf);
}

    
// coefficient orderding is lex monomial x...x, x...xy, ..., z...z (reverse lex order on exponent vectors)
int mpz_nf_poly_sprint_plane_curve (char *s, mpz_t f[], int d, mpz_t g[], int n)
{
    register char *t, *u;
    register int i, c, x, y, z;
    mpz_t w;
    int first = 1;
    
    assert ( n >= 1 );
    
    mpz_init (w);
    t = s;
    i = 0;
    *t++ = '[';
    for ( x = d ; x >= 0 ; x-- ) {
        for ( y = d-x ; y >= 0 ; y--, i++ ) {
            z = d-y-x;
            
            c = mpz_poly_degree (f+i*n, n-1);
            if ( c == -1 ) continue;
            if ( c == 0 ) { 
                if ( mpz_cmp_si (f[i*n], 1) == 0 ) {
                    if ( ! first ) t += sprintf(t, " + ");
                } else if ( mpz_cmp_si (f[i*n], -1) == 0 ) {
                    if ( ! first ) t += sprintf(t, " - "); else *t++ = '-';
                } else if ( mpz_sgn (f[i*n]) < 0 ) {
                    if ( first ) t += gmp_sprintf (t, "%Zd*", f[i*n]); else { mpz_neg(w,f[i*n]); t += gmp_sprintf (t, " - %Zd*", w); }
                } else {
                    if ( first ) t += gmp_sprintf (t, "%Zd*", f[i*n]); else t += gmp_sprintf (t, " + %Zd*", f[i*n]);
                }
            } else {
                if ( ! first ) t += sprintf(t, " + ");
                u = t + _mpz_poly_sprint(t, f+i*n, c, 'a');
                if ( mpz_poly_terms (f+i*n, c) == 1 ) {
                    *(--u) = '\0';
                    memmove(t, t+1, u-t);
                    u--;
                } else {
                    *t = '('; *(u-1) = ')';
                }
                t = u;
                *t++ = '*';
            }
            if ( x >= 2 ) {
                t += sprintf (t, "x^%d", x);
            } else if ( x == 1 ) {
                t += sprintf (t, "x");
            }
            if ( x && x < d ) *t++ = '*';
            if ( y >= 2 ) {
                t += sprintf (t, "y^%d", y);
            } else if ( y == 1 ) {
                t += sprintf (t, "y");
            }
            if ( y && x+y < d ) *t++ = '*';
            if ( z >= 2 ) {
                t += sprintf (t, "z^%d", z);
            } else if ( z == 1 ) {
                t += sprintf (t, "z");
            }
            first = 0;
        }
    }
    *t++ = ']';  *t++ = '/';
    u = t + _mpz_poly_sprint(t, g, n, 'a');
    *t = '('; *(u-1) = ')';
    return u-s;
}

// dynamically allocate buffer, it could be big
void mpz_poly_print_conic_cover (mpz_t g[6], mpz_t f[], int d)
{
    char *s, *buf;
    register int i, n;
    
    for ( n = 8, i = 0 ; i < 6 ; i++ ) n += 32 + mpz_sizeinbase (g[i], 10);   // 32 bytes accounts for sign, space, x^a*y^b*z^c, assuming a,b,c < 10^6    
    for ( i = 0 ; i < (d+1)*(d+2)/2 ; i++ ) n += 32 + mpz_sizeinbase (f[i], 10);   // 32 bytes accounts for sign, space, x^a*y^b*z^c, assuming a,b,c < 10^6
    buf = malloc(n);
    mpz_poly_sprint_plane_curve (buf, g, 2);
    s = buf+strlen(buf)-1;
    *s = ',';
    mpz_poly_sprint_plane_curve (s+1, f, d);
    *(s+1) = ' ';
    puts (buf);
    free (buf);
}

int mpz_poly_sprint_conic_cover (char *buf, mpz_t g[6], mpz_t f[], int d)
{
    char *s;

    mpz_poly_sprint_plane_curve (buf, g, 2);
    s = buf+strlen(buf)-1;
    *s = ',';
    mpz_poly_sprint_plane_curve (s+1, f, d);
    *(s+1) = ' ';
    return strlen(buf);
}


// Discriminant matrix for plane quartic is 15x15 matrix over ZZ[f1,...,f15], where f1*x^4 + f2*x^3*y + ... + f15*z^4 is a general plane quartic
// For the first six rows each nonzero entry is a homogenous cubic polynomial in f1,...,f15
// Each of these rows is represented as a list of 15 zero-terminated lists of quadruples (c,i,j,k) denoting a term c*f_i*f_j*f_k
typedef long four_tuple_t[4];
static four_tuple_t plane_quartic_disc_matrix_top_six_rows[] = {
 {0,0,0,0},
 {0,0,0,0},
 {0,0,0,0},
 {64,0,10,14},{-4,0,11,13},{-4,1,6,14},{1,1,9,11},{1,2,6,13},{-4,2,9,10},{0,0,0,0},
 {48,0,11,14},{-8,0,12,13},{-4,1,7,14},{2,1,9,12},{1,2,7,13},{-3,2,9,11},{0,0,0,0},
 {32,0,12,14},{-12,0,13,13},{-4,1,8,14},{3,1,9,13},{1,2,8,13},{-2,2,9,12},{0,0,0,0},
 {48,1,10,14},{-3,1,11,13},{-8,3,6,14},{2,3,9,11},{1,4,6,13},{-4,4,9,10},{0,0,0,0},
 {36,1,11,14},{-6,1,12,13},{48,2,10,14},{-3,2,11,13},{-8,3,7,14},{4,3,9,12},{-4,4,6,14},{1,4,7,13},{-2,4,9,11},{2,5,6,13},{-8,5,9,10},{0,0,0,0},
 {24,1,12,14},{-9,1,13,13},{36,2,11,14},{-6,2,12,13},{-8,3,8,14},{6,3,9,13},{-4,4,7,14},{1,4,8,13},{2,5,7,13},{-6,5,9,11},{0,0,0,0},
 {24,2,12,14},{-9,2,13,13},{-4,4,8,14},{3,4,9,13},{2,5,8,13},{-4,5,9,12},{0,0,0,0},
 {32,3,10,14},{-2,3,11,13},{-12,6,6,14},{1,6,7,13},{3,6,9,11},{-4,7,9,10},{0,0,0,0},
 {24,3,11,14},{-4,3,12,13},{32,4,10,14},{-2,4,11,13},{-20,6,7,14},{2,6,8,13},{6,6,9,12},{1,7,7,13},{-1,7,9,11},{-8,8,9,10},{0,0,0,0},
 {16,3,12,14},{-6,3,13,13},{24,4,11,14},{-4,4,12,13},{32,5,10,14},{-2,5,11,13},{-16,6,8,14},{12,6,9,13},{-8,7,7,14},{3,7,8,13},{2,7,9,12},{-5,8,9,11},{-12,9,9,10},{0,0,0,0},
 {16,4,12,14},{-6,4,13,13},{24,5,11,14},{-4,5,12,13},{-12,7,8,14},{9,7,9,13},{2,8,8,13},{-2,8,9,12},{-9,9,9,11},{0,0,0,0},
 {16,5,12,14},{-6,5,13,13},{-4,8,8,14},{6,8,9,13},{-6,9,9,12},{0,0,0,0},
 {0,0,0,0},
 {0,0,0,0},
 {0,0,0,0},
 {48,0,10,13},{-8,0,11,12},{-3,1,6,13},{1,1,8,11},{2,2,6,12},{-4,2,8,10},{0,0,0,0},
 {64,0,10,14},{32,0,11,13},{-16,0,12,12},{-4,1,6,14},{-3,1,7,13},{2,1,8,12},{1,1,9,11},{1,2,6,13},{2,2,7,12},{-3,2,8,11},{-4,2,9,10},{0,0,0,0},
 {48,0,11,14},{-8,0,12,13},{-4,1,7,14},{2,1,9,12},{1,2,7,13},{-3,2,9,11},{0,0,0,0},
 {36,1,10,13},{-6,1,11,12},{-6,3,6,13},{2,3,8,11},{2,4,6,12},{-4,4,8,10},{0,0,0,0},
 {48,1,10,14},{24,1,11,13},{-12,1,12,12},{36,2,10,13},{-6,2,11,12},{-8,3,6,14},{-6,3,7,13},{4,3,8,12},{2,3,9,11},{-2,4,6,13},{2,4,7,12},{-2,4,8,11},{-4,4,9,10},{4,5,6,12},{-8,5,8,10},{0,0,0,0},
 {36,1,11,14},{-6,1,12,13},{48,2,10,14},{24,2,11,13},{-12,2,12,12},{-8,3,7,14},{4,3,9,12},{-4,4,6,14},{-2,4,7,13},{2,4,8,12},{-2,4,9,11},{2,5,6,13},{4,5,7,12},{-6,5,8,11},{-8,5,9,10},{0,0,0,0},
 {36,2,11,14},{-6,2,12,13},{-4,4,7,14},{2,4,9,12},{2,5,7,13},{-6,5,9,11},{0,0,0,0},
 {24,3,10,13},{-4,3,11,12},{-9,6,6,13},{2,6,7,12},{3,6,8,11},{-4,7,8,10},{0,0,0,0},
 {32,3,10,14},{16,3,11,13},{-8,3,12,12},{24,4,10,13},{-4,4,11,12},{-12,6,6,14},{-14,6,7,13},{10,6,8,12},{3,6,9,11},{2,7,7,12},{-1,7,8,11},{-4,7,9,10},{-8,8,8,10},{0,0,0,0},
 {24,3,11,14},{-4,3,12,13},{32,4,10,14},{16,4,11,13},{-8,4,12,12},{24,5,10,13},{-4,5,11,12},{-20,6,7,14},{-1,6,8,13},{12,6,9,12},{-5,7,7,13},{8,7,8,12},{-1,7,9,11},{-5,8,8,11},{-20,8,9,10},{0,0,0,0},
 {24,4,11,14},{-4,4,12,13},{32,5,10,14},{16,5,11,13},{-8,5,12,12},{-4,6,8,14},{3,6,9,13},{-8,7,7,14},{-1,7,8,13},{10,7,9,12},{2,8,8,12},{-14,8,9,11},{-12,9,9,10},{0,0,0,0},
 {24,5,11,14},{-4,5,12,13},{-4,7,8,14},{3,7,9,13},{2,8,9,12},{-9,9,9,11},{0,0,0,0},
 {0,0,0,0},
 {0,0,0,0},
 {0,0,0,0},
 {32,0,10,12},{-12,0,11,11},{-2,1,6,12},{1,1,7,11},{3,2,6,11},{-4,2,7,10},{0,0,0,0},
 {48,0,10,13},{-8,0,11,12},{-3,1,6,13},{1,1,8,11},{2,2,6,12},{-4,2,8,10},{0,0,0,0},
 {64,0,10,14},{-4,0,11,13},{-4,1,6,14},{1,1,9,11},{1,2,6,13},{-4,2,9,10},{0,0,0,0},
 {24,1,10,12},{-9,1,11,11},{-4,3,6,12},{2,3,7,11},{3,4,6,11},{-4,4,7,10},{0,0,0,0},
 {36,1,10,13},{-6,1,11,12},{24,2,10,12},{-9,2,11,11},{-6,3,6,13},{2,3,8,11},{1,4,7,11},{-4,4,8,10},{6,5,6,11},{-8,5,7,10},{0,0,0,0},
 {48,1,10,14},{-3,1,11,13},{36,2,10,13},{-6,2,11,12},{-8,3,6,14},{2,3,9,11},{-2,4,6,13},{1,4,8,11},{-4,4,9,10},{4,5,6,12},{-8,5,8,10},{0,0,0,0},
 {48,2,10,14},{-3,2,11,13},{-4,4,6,14},{1,4,9,11},{2,5,6,13},{-8,5,9,10},{0,0,0,0},
 {16,3,10,12},{-6,3,11,11},{-6,6,6,12},{6,6,7,11},{-4,7,7,10},{0,0,0,0},
 {24,3,10,13},{-4,3,11,12},{16,4,10,12},{-6,4,11,11},{-9,6,6,13},{-2,6,7,12},{9,6,8,11},{2,7,7,11},{-12,7,8,10},{0,0,0,0},
 {32,3,10,14},{-2,3,11,13},{24,4,10,13},{-4,4,11,12},{16,5,10,12},{-6,5,11,11},{-12,6,6,14},{-5,6,7,13},{2,6,8,12},{12,6,9,11},{3,7,8,11},{-16,7,9,10},{-8,8,8,10},{0,0,0,0},
 {32,4,10,14},{-2,4,11,13},{24,5,10,13},{-4,5,11,12},{-8,6,7,14},{-1,6,8,13},{6,6,9,12},{2,7,9,11},{1,8,8,11},{-20,8,9,10},{0,0,0,0},
 {32,5,10,14},{-2,5,11,13},{-4,6,8,14},{3,6,9,13},{1,8,9,11},{-12,9,9,10},{0,0,0,0},
 {0,0,0,0},
 {36,0,6,9},{-4,0,7,8},{-6,1,3,9},{2,1,5,7},{2,2,3,8},{-6,2,5,6},{0,0,0,0},
 {24,0,7,9},{-8,0,8,8},{-6,1,4,9},{4,1,5,8},{2,2,4,8},{-4,2,5,7},{0,0,0,0},
 {-4,0,8,11},{48,0,9,10},{2,1,5,11},{24,1,6,9},{-3,1,7,8},{-8,2,5,10},{1,2,6,8},{-12,3,3,9},{2,3,4,8},{4,3,5,7},{-6,4,5,6},{0,0,0,0},
 {48,0,6,14},{-4,0,7,13},{-8,0,8,12},{36,0,9,11},{-8,1,3,14},{4,1,5,12},{16,1,7,9},{-6,1,8,8},{2,2,3,13},{-6,2,5,11},{24,2,6,9},{-2,2,7,8},{-18,3,4,9},{12,3,5,8},{2,4,4,8},{-2,4,5,7},{-12,5,5,6},{0,0,0,0},
 {32,0,7,14},{-20,0,8,13},{24,0,9,12},{-8,1,4,14},{6,1,5,13},{-1,1,8,9},{2,2,4,13},{-4,2,5,12},{16,2,7,9},{-5,2,8,8},{-6,4,4,9},{8,4,5,8},{-8,5,5,7},{0,0,0,0},
 {-3,1,8,11},{36,1,9,10},{4,3,5,11},{-6,3,6,9},{-8,4,5,10},{1,4,6,8},{0,0,0,0},
 {64,0,10,14},{-4,0,11,13},{32,1,6,14},{-3,1,7,13},{-6,1,8,12},{28,1,9,11},{1,2,6,13},{-3,2,8,11},{32,2,9,10},{-16,3,3,14},{2,3,4,13},{8,3,5,12},{-4,3,7,9},{-4,4,5,11},{-6,4,6,9},{1,4,7,8},{-16,5,5,10},{2,5,6,8},{0,0,0,0},
 {48,0,11,14},{-8,0,12,13},{20,1,7,14},{-15,1,8,13},{20,1,9,12},{36,2,6,14},{-2,2,7,13},{-6,2,8,12},{24,2,9,11},{-24,3,4,14},{16,3,5,13},{-2,3,8,9},{2,4,4,13},{-4,4,7,9},{1,4,8,8},{-12,5,5,11},{-6,5,6,9},{2,5,7,8},{0,0,0,0},
 {32,0,12,14},{-12,0,13,13},{-4,1,8,14},{3,1,9,13},{24,2,7,14},{-14,2,8,13},{16,2,9,12},{-8,4,4,14},{10,4,5,13},{-1,4,8,9},{-8,5,5,12},{-4,5,7,9},{2,5,8,8},{0,0,0,0},
 {0,0,0,0},
 {48,1,10,14},{-3,1,11,13},{-8,3,6,14},{2,3,9,11},{1,4,6,13},{-4,4,9,10},{0,0,0,0},
 {36,1,11,14},{-6,1,12,13},{48,2,10,14},{-3,2,11,13},{-8,3,7,14},{4,3,9,12},{-4,4,6,14},{1,4,7,13},{-2,4,9,11},{2,5,6,13},{-8,5,9,10},{0,0,0,0},
 {24,1,12,14},{-9,1,13,13},{36,2,11,14},{-6,2,12,13},{-8,3,8,14},{6,3,9,13},{-4,4,7,14},{1,4,8,13},{2,5,7,13},{-6,5,9,11},{0,0,0,0},
 {24,2,12,14},{-9,2,13,13},{-4,4,8,14},{3,4,9,13},{2,5,8,13},{-4,5,9,12},{0,0,0,0},
 {0,0,0,0},
 {24,0,6,8},{-8,0,7,7},{-4,1,3,8},{2,1,4,7},{4,2,3,7},{-6,2,4,6},{0,0,0,0},
 {36,0,6,9},{-4,0,7,8},{-6,1,3,9},{2,1,5,7},{2,2,3,8},{-6,2,5,6},{0,0,0,0},
 {-8,0,7,11},{32,0,8,10},{2,1,4,11},{16,1,6,8},{-6,1,7,7},{-8,2,4,10},{2,2,6,7},{-8,3,3,8},{8,3,4,7},{-6,4,4,6},{0,0,0,0},
 {36,0,6,13},{-24,0,7,12},{20,0,8,11},{48,0,9,10},{-6,1,3,13},{4,1,4,12},{2,1,5,11},{24,1,6,9},{-4,1,7,8},{4,2,3,12},{-6,2,4,11},{-8,2,5,10},{16,2,6,8},{-4,2,7,7},{-12,3,3,9},{-2,3,4,8},{12,3,5,7},{2,4,4,7},{-18,4,5,6},{0,0,0,0},
 {48,0,6,14},{-4,0,7,13},{-8,0,8,12},{36,0,9,11},{-8,1,3,14},{4,1,5,12},{-2,1,7,9},{2,2,3,13},{-6,2,5,11},{24,2,6,9},{-2,2,7,8},{-6,3,4,9},{4,3,5,8},{2,4,5,7},{-12,5,5,6},{0,0,0,0},
 {-6,1,7,11},{24,1,8,10},{4,3,4,11},{-4,3,6,8},{-8,4,4,10},{2,4,6,7},{0,0,0,0},
 {48,0,10,13},{-8,0,11,12},{24,1,6,13},{-18,1,7,12},{16,1,8,11},{36,1,9,10},{2,2,6,12},{-6,2,7,11},{20,2,8,10},{-12,3,3,13},{12,3,4,12},{4,3,5,11},{-6,3,6,9},{-2,3,7,8},{-4,4,4,11},{-24,4,5,10},{-4,4,6,8},{2,4,7,7},{4,5,6,7},{0,0,0,0},
 {64,0,10,14},{32,0,11,13},{-16,0,12,12},{32,1,6,14},{-6,1,7,13},{-4,1,8,12},{28,1,9,11},{28,2,6,13},{-16,2,7,12},{12,2,8,11},{32,2,9,10},{-16,3,3,14},{-4,3,4,13},{16,3,5,12},{-4,3,7,9},{4,4,4,12},{-16,4,5,11},{-6,4,6,9},{-16,5,5,10},{-4,5,6,8},{4,5,7,7},{0,0,0,0},
 {48,0,11,14},{-8,0,12,13},{-4,1,7,14},{2,1,9,12},{36,2,6,14},{-2,2,7,13},{-6,2,8,12},{24,2,9,11},{-8,3,4,14},{4,3,5,13},{4,4,5,12},{-2,4,7,9},{-12,5,5,11},{-6,5,6,9},{2,5,7,8},{0,0,0,0},
 {0,0,0,0},
 {36,1,10,13},{-6,1,11,12},{-6,3,6,13},{2,3,8,11},{2,4,6,12},{-4,4,8,10},{0,0,0,0},
 {48,1,10,14},{24,1,11,13},{-12,1,12,12},{36,2,10,13},{-6,2,11,12},{-8,3,6,14},{-6,3,7,13},{4,3,8,12},{2,3,9,11},{-2,4,6,13},{2,4,7,12},{-2,4,8,11},{-4,4,9,10},{4,5,6,12},{-8,5,8,10},{0,0,0,0},
 {36,1,11,14},{-6,1,12,13},{48,2,10,14},{24,2,11,13},{-12,2,12,12},{-8,3,7,14},{4,3,9,12},{-4,4,6,14},{-2,4,7,13},{2,4,8,12},{-2,4,9,11},{2,5,6,13},{4,5,7,12},{-6,5,8,11},{-8,5,9,10},{0,0,0,0},
 {36,2,11,14},{-6,2,12,13},{-4,4,7,14},{2,4,9,12},{2,5,7,13},{-6,5,9,11},{0,0,0,0},
 {16,0,3,5},{-4,0,4,4},{-6,1,1,5},{6,1,2,4},{-6,2,2,3},{0,0,0,0},
 {-4,0,4,7},{24,0,5,6},{3,1,2,7},{-4,1,3,5},{-9,2,2,6},{2,2,3,4},{0,0,0,0},
 {24,0,3,9},{-12,0,4,8},{16,0,5,7},{-9,1,1,9},{9,1,2,8},{-2,1,4,5},{-6,2,2,7},{-4,2,3,5},{2,2,4,4},{0,0,0,0},
 {-4,0,4,11},{32,0,5,10},{3,1,2,11},{-2,1,5,6},{-12,2,2,10},{1,2,4,6},{0,0,0,0},
 {-8,0,4,12},{24,0,5,11},{36,0,6,9},{-4,0,7,8},{6,1,2,12},{-6,1,3,9},{-9,2,2,11},{2,2,3,8},{1,2,4,7},{-6,2,5,6},{0,0,0,0},
 {32,0,3,14},{-16,0,4,13},{16,0,5,12},{24,0,7,9},{-8,0,8,8},{-12,1,1,14},{12,1,2,13},{-5,1,4,9},{2,1,5,8},{-6,2,2,12},{-2,2,3,9},{3,2,4,8},{-4,2,5,7},{0,0,0,0},
 {0,0,0,0},
 {-4,0,8,11},{48,0,9,10},{2,1,5,11},{-3,1,6,9},{-8,2,5,10},{1,2,6,8},{0,0,0,0},
 {48,0,6,14},{-4,0,7,13},{-8,0,8,12},{36,0,9,11},{-8,1,3,14},{4,1,5,12},{-2,1,7,9},{2,2,3,13},{-6,2,5,11},{-3,2,6,9},{1,2,7,8},{0,0,0,0},
 {32,0,7,14},{-20,0,8,13},{24,0,9,12},{-8,1,4,14},{6,1,5,13},{-1,1,8,9},{2,2,4,13},{-4,2,5,12},{-2,2,7,9},{1,2,8,8},{0,0,0,0},
 {0,0,0,0},
 {0,0,0,0},
 {64,0,10,14},{-4,0,11,13},{-4,1,6,14},{1,1,9,11},{1,2,6,13},{-4,2,9,10},{0,0,0,0},
 {48,0,11,14},{-8,0,12,13},{-4,1,7,14},{2,1,9,12},{1,2,7,13},{-3,2,9,11},{0,0,0,0},
 {32,0,12,14},{-12,0,13,13},{-4,1,8,14},{3,1,9,13},{1,2,8,13},{-2,2,9,12},{0,0,0,0},
};

// Each nonzero entry in the last 9 rows is a monomial of degree one
typedef long two_tuple_t[2];
static two_tuple_t plane_quartic_disc_matrix_bottom_nine_rows[9*15] = {
{0,0},{0,0},{4,0},{0,0},{3,1},{3,2},{0,0},{2,3},{2,4},{2,5},{0,0},{1,6},{1,7},{1,8},{1,9},
{0,0},{4,0},{0,0},{3,1},{3,2},{0,0},{2,3},{2,4},{2,5},{0,0},{1,6},{1,7},{1,8},{1,9},{0,0},
{4,0},{3,1},{3,2},{2,3},{2,4},{2,5},{1,6},{1,7},{1,8},{1,9},{0,0},{0,0},{0,0},{0,0},{0,0},
{0,0},{0,0},{1,1},{0,0},{2,3},{1,4},{0,0},{3,6},{2,7},{1,8},{0,0},{4,10},{3,11},{2,12},{1,13},
{0,0},{1,1},{0,0},{2,3},{1,4},{0,0},{3,6},{2,7},{1,8},{0,0},{4,10},{3,11},{2,12},{1,13},{0,0},
{1,1},{2,3},{1,4},{3,6},{2,7},{1,8},{4,10},{3,11},{2,12},{1,13},{0,0},{0,0},{0,0},{0,0},{0,0},
{0,0},{0,0},{1,2},{0,0},{1,4},{2,5},{0,0},{1,7},{2,8},{3,9},{0,0},{1,11},{2,12},{3,13},{4,14},
{0,0},{1,2},{0,0},{1,4},{2,5},{0,0},{1,7},{2,8},{3,9},{0,0},{1,11},{2,12},{3,13},{4,14},{0,0},
{1,2},{1,4},{2,5},{1,7},{2,8},{3,9},{1,11},{2,12},{3,13},{4,14},{0,0},{0,0},{0,0},{0,0},{0,0},
};

// w should point to an array of 15*15+2 initialized mpz_t's
void mpz_plane_quartic_discriminant_w (mpz_t D, mpz_t f[15], mpz_t w[15*15+2])
{
    mpz_t *M, *m;
    four_tuple_t *s;
    two_tuple_t *t;
    int i,j,k;
    
    M = w+2;
    s = plane_quartic_disc_matrix_top_six_rows;
    for ( i = 0, m = M ; i < 6 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++ ) {
            mpz_set_ui (*m, 0);
            for ( ; (*s)[0] ; s++) {
                mpz_set_si (w[0], (*s)[0]);
                for ( k = 1 ; k <= 3 ; k++ ) { mpz_mul (w[0], w[0], f[(*s)[k]]); }
                mpz_add (*m, *m, w[0]);
            }
            s++;
        }
    }
    t = plane_quartic_disc_matrix_bottom_nine_rows;
    for ( ; i < 15 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++ ) {
            mpz_set_si (*m, (*t)[0]); 
            if ( (*t)[0] ) mpz_mul (*m, *m, f[(*t)[1]]);
            t++;
        }
    }
    mpz_destructive_determinant (D, M, 15, w);
    assert ( mpz_divisible_2exp_p (D, 14) );
    mpz_fdiv_q_2exp (D, D, 14);
    return;
}

/* does not check for overflow */
long i_plane_quartic_discriminant (long f[15])
{
    long M[15*15];
    four_tuple_t *s;
    two_tuple_t *t;
    long *m = M, x;
    int i, j, k;
    
    s = plane_quartic_disc_matrix_top_six_rows;
    for ( i = 0 ; i < 6 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, s++ ) {
            *m = 0;
            for ( ; (*s)[0] ; s++) {
                x = (*s)[0];
                for ( k = 1 ; k <= 3 ; k++ ) x *= f[(*s)[k]];
                *m += x;
            }
        }
    }
    t = plane_quartic_disc_matrix_bottom_nine_rows;
    for ( ; i < 15 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, t++ ) {
            *m = (*t)[0];
            *m *= f[(*t)[1]];
        }
    }
    x = i_destructive_determinant (M, 15);
    return x >> 14;
}

/* does not check for overflow */
int128_t i128_plane_quartic_discriminant (long f[15])
{
    int128_t M[15*15];
    four_tuple_t *s;
    two_tuple_t *t;
    int128_t *m = M, x;
    int i, j, k;
    
    s = plane_quartic_disc_matrix_top_six_rows;
    for ( i = 0 ; i < 6 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, s++ ) {
            *m = 0;
            for ( ; (*s)[0] ; s++) {
                x = (*s)[0];
                for ( k = 1 ; k <= 3 ; k++ ) x *= f[(*s)[k]];
                *m += x;
            }
        }
    }
    t = plane_quartic_disc_matrix_bottom_nine_rows;
    for ( ; i < 15 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, t++ ) {
            *m = (*t)[0];
            *m *= f[(*t)[1]];
        }
    }
    x = i128_destructive_determinant (M, 15);
    return x >> 14;
}

long m61_15x15_destructive_determinant (long M[15][15])
{
    long c = 1;
    int sign_swaps = 0;

    for ( int j = 0 ; j < 15 ; j++ ) {
        int pivot_row = j;
        while ( pivot_row < 15 && M[pivot_row][j] == 0 ) pivot_row++;
        if ( pivot_row == 15 ) return 0;

        // Swap rows to move the pivot to the diagonal
        if ( pivot_row != j ) {
            for (int k = j; k < 15; ++k) {
                long temp = M[j][k];
                M[j][k] = M[pivot_row][k];
                M[pivot_row][k] = temp;
            }
            sign_swaps++;
        }

        long pivot_val = M[j][j];

        // For each row below the pivot...
        for ( int i = j + 1 ; i < 15 ; i++ ) {
            long to_clear = M[i][j]; if ( !to_clear ) continue;
            c = m61mul(c, pivot_val);
            // New_Row_i = pivot_val * Row_i - elem_to_clear * Row_j
            for ( int k = j; k < 15; k++ ) M[i][k] = m61sub(m61mul(pivot_val, M[i][k]), m61mul(to_clear, M[j][k]));
        }
    }
    // The determinant of the now-upper-triangular matrix is the product of its diagonal
    long diagonal = 1;
    for ( int i = 0; i < 15; i++ ) diagonal = m61mul(diagonal, M[i][i]);

    long det = m61mul(diagonal, m61inv(c));
    return (sign_swaps&1) ? m61sub(0, det) : det;
}

long m61_plane_quartic_discriminant (long f[15])
{
    long M[15][15];
    four_tuple_t *s;
    two_tuple_t *t;
    long *m = (long *)M, x, g[15];
    int i, j, k;
    
    for ( i = 0 ; i < 15 ; i++ ) g[i] = m61mod_si(f[i]);
    s = plane_quartic_disc_matrix_top_six_rows;
    for ( i = 0 ; i < 6 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, s++ ) {
            *m = 0;
            for ( ; (*s)[0] ; s++) {
                x = m61mod_si((*s)[0]);
                for ( k = 1 ; k <= 3 ; k++ ) x = m61mul(x,g[(*s)[k]]);
                *m = m61add(*m,x);
            }
        }
    }
    t = plane_quartic_disc_matrix_bottom_nine_rows;
    for ( ; i < 15 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, t++ ) {
            *m = m61mod_si((*t)[0]);
            *m = m61mul(*m,g[(*t)[1]]);
        }
    }
    x = m61_15x15_destructive_determinant (M);
    return m61div2exp(x,14);
}


long b32_15x15_destructive_determinant_nonzero (uint32_t M[15][15],uint32_t p,uint64_t pinv)
{
    for ( int j = 0 ; j < 15 ; j++ ) {
        int pivot_row = j;
        while ( pivot_row < 15 && M[pivot_row][j] == 0 ) pivot_row++;
        if ( pivot_row == 15 ) return 0;

        // Swap rows to move the pivot to the diagonal
        if ( pivot_row != j ) {
            for (int k = j; k < 15; ++k) {
                uint32_t temp = M[j][k];
                M[j][k] = M[pivot_row][k];
                M[pivot_row][k] = temp;
            }
        }
        uint64_t pivot_val = M[j][j];
        // For each row below the pivot...
        for ( int i = j + 1 ; i < 15 ; i++ ) {
            uint64_t to_clear = b32_neg(M[i][j],p); if ( !to_clear ) continue;
            // New_Row_i = pivot_val * Row_i - elem_to_clear * Row_j
            for ( int k = j; k < 15; k++ ) M[i][k] = b32_red(pivot_val*M[i][k]+to_clear*M[j][k],p,pinv);
        }
    }
    return M[14][14];
}

// Smooth-plane-quartic-over-F_2 bitmap (10920 of 32768 smooth).  Bit `code` is set iff the
// ternary quartic with coefficients ((code>>i)&1), i=0..14 (quartic.h graded-lex layout),
// is smooth.  Used by the p=2 branch of {b32,m64}_plane_quartic_discriminant_nonzero,
// since det(M)=2^14*Delta vanishes identically mod 2.  Tabulated once as the parity of
// i128_plane_quartic_discriminant (which divides out 2^14) over all 2^15 vectors of {0,1} coeffs.
static const uint64_t plane_quartic_smooth_f2[512] = {
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x6a56cccca69accccULL, 0x3e7c5a96bc3eaa66ULL, 0x1e74cccc1eb8ccccULL, 0x4a16965a98a2aa66ULL,
    0x4ed43c3ce84e3c3cULL, 0x1a465a66a268aa96ULL, 0xcedc665aceecaa96ULL, 0x9a563c3c6aa63c3cULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x6c0ed6c21caecae6ULL, 0x347a5c9e36b06e2cULL, 0x5e2c5c0e9cae2c6eULL, 0x7a36d6c234bae0caULL,
    0x9c4e5c6e6c8c9eacULL, 0xc6c8763ac6e83ab6ULL, 0xdac65c4cc6eaac8eULL, 0x5e9c723a6cae323aULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x5e6ccad2ae9cc2caULL, 0x7a361c5cba36ac2eULL, 0x6c1e9e5c2c9c6eacULL, 0x3638cad6b836cae6ULL,
    0x5e8c0e5cae6c8c9eULL, 0xdac63276eac4b03aULL, 0xc4da6e5ce0c69e8cULL, 0x9c0e3276ae4c3ab6ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x7c38569a2c3ea66aULL, 0x0000000000000000ULL, 0x665a569a96aa6aa6ULL,
    0x0000000000000000ULL, 0x5a96566a66aaa69aULL, 0x0000000000000000ULL, 0x965a3c3c66aa3c3cULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x665accccaa96ccccULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x5a669a56aa96a66aULL,
    0x0000000000000000ULL, 0x965a6a56aa669aa6ULL, 0xdcc86a56ce8ca69aULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x1c6edac6ac8ec6e2ULL, 0x723a1e9cb6386caeULL, 0x5c2e9c4e9eac2caeULL, 0x763ac2da3ab4c6e8ULL,
    0x5c8e1e6cac6e8caeULL, 0xd6ca7a32e4ca36b8ULL, 0xd2ca6c4ec8e69caeULL, 0x4c9e367a2eac36b2ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x2e5cc6da9e2ccac6ULL, 0x38769c5c3ab4ae6cULL, 0x6c5c5e1cac9e2e6cULL, 0x3a76d2c6363aeac2ULL,
    0x9c5c4c5e6eac8e9cULL, 0xcad63672cac6ba32ULL, 0xc8d65c6ce4caae9cULL, 0x8e5c7a368c6e3a36ULL,
    0x0000000000000000ULL, 0x7834d6e232bac2daULL, 0x0000000000000000ULL, 0xb47874b672b07ab8ULL,
    0x0000000000000000ULL, 0x76b4743838ba327aULL, 0x0000000000000000ULL, 0xe6d274b8d2ea70b2ULL,
    0x0000000000000000ULL, 0x1c1e747a6e8cb638ULL, 0x0000000000000000ULL, 0xd2d25e2ee0e82e9eULL,
    0x0000000000000000ULL, 0x6e1cd6c81eaec2e2ULL, 0x0000000000000000ULL, 0x76784e0eb4ba2e2eULL,
    0xec9cb474a8d878b8ULL, 0xb478e2c6ba72dae2ULL, 0xdcace21602d8e29aULL, 0x78b4b674ba72b83aULL,
    0xe2d2ec9ce2d258e8ULL, 0xb436b874ba787ab2ULL, 0x46b4acdc9a78e802ULL, 0xd2e6b874cad2b27aULL,
    0xceca7874468eb4b8ULL, 0x1e1e3a748e6eb8b6ULL, 0xdc9c2e5202e82e9aULL, 0xd2d22e5ee8e69c2eULL,
    0x2e1e94d82e1eecacULL, 0x1e6ed8d6ac1ee2e2ULL, 0x56784e108ab4c6ceULL, 0x78369e4ebab42e2eULL,
    0x0000000000000000ULL, 0xc4e872b6e2da723aULL, 0xd4e8e0c6dae2d8eaULL, 0x0000000000000000ULL,
    0xd4e6c8e4e8cad2eaULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x36b0e4d87ab2d2eaULL,
    0xd0ca4e4ee8e69e2eULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x5e8e72326c8eb6b8ULL,
    0x0000000000000000ULL, 0x76784e9eb2b20eacULL, 0x1e6ed8c68c8ee4eaULL, 0x0000000000000000ULL,
    0xbc7cc4d478b8c8d8ULL, 0xc8d4b672cae2ba32ULL, 0xe8d4d6e4e0daead8ULL, 0x3c7c7292987aaa72ULL,
    0xe6d4c4d8dac8cad2ULL, 0x3272bc7c32b2b878ULL, 0x64d47c3ce85aba68ULL, 0xb276d8e4b27aead0ULL,
    0xdad44e4ee6e80e9eULL, 0x58d43e3ce8669e2aULL, 0x8c4e7c7c4c8eb4b8ULL, 0x8e5e72328c6eb836ULL,
    0x76584e96bc3c8a4eULL, 0x70769e4eb2b2ae4eULL, 0x6c1ed6c88c8eeae4ULL, 0x1e2ed8c43e3ee8c4ULL,
    0x0000000000000000ULL, 0x34b8e6d27ab2d2caULL, 0x0000000000000000ULL, 0x74b836b0b27a78baULL,
    0x0000000000000000ULL, 0x74b6b4383ab872baULL, 0x0000000000000000ULL, 0xc6e078b4e2da72baULL,
    0x0000000000000000ULL, 0x4e9e36782e2cb4baULL, 0x0000000000000000ULL, 0xd6d86e1ee2e20eacULL,
    0x0000000000000000ULL, 0x5e2ec2d22e9ce6e8ULL, 0x0000000000000000ULL, 0x703a1e1eb6b86e8eULL,
    0xecdc7434e8d83878ULL, 0x3874d2e6b23aeac2ULL, 0xccdc62d2da68aad2ULL, 0xb874b4767ab0ba78ULL,
    0xc2d2dcece2c2e8d8ULL, 0xb6747834387a3a72ULL, 0x9474ccdc5ab8ea98ULL, 0xe2d6b478dae2ba70ULL,
    0x4e8e3478ceceb834ULL, 0x9c4e38762e2cbab4ULL, 0xd658661eccec2a1eULL, 0xd0d61e6ee2e2ae1eULL,
    0x2c1edcdc2e1ce4e8ULL, 0x2e5ec2d29e2ce8c6ULL, 0x5874ccce96b86e8aULL, 0x7a741e1eb8b60e6eULL,
    0xbc6cd4e478a8d8e8ULL, 0xe4d836b2d2ea7ab2ULL, 0xd8e4d4e6d2eae8caULL, 0x7cac46b27802b26aULL,
    0xe4c6d4e8d8eadae2ULL, 0xb2726cbc72b258b8ULL, 0x16e47cacd86ab802ULL, 0x72b6d4e8723ae2daULL,
    0xd8c61e6ee4ea8e8eULL, 0x56d8401ee42a363eULL, 0x8e4e78644e8ebcacULL, 0x4e9e76784eacb2b2ULL,
    0x7c6c528eb8028e6aULL, 0x72725e8eb6b86c8eULL, 0x4e4ed4ca9e2ee8e6ULL, 0x3e3ad4d82e16e4e8ULL,
    0x0000000000000000ULL, 0xd8c4b276eac2327aULL, 0xe4d8e6d4e0d2dae8ULL, 0x0000000000000000ULL,
    0xd6e4c8d4eac8c2daULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xb672e8d4ba72d0e2ULL,
    0xd6d80e1eeae48e8eULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x9e4c3876ae4e32b2ULL,
    0x0000000000000000ULL, 0x72728e5eb8b08e6eULL, 0x4c4edad42c9ee6c8ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x6a9af0f056a6f0f0ULL, 0x0000000000000000ULL, 0x72e83c3cd4723c3cULL,
    0x0000000000000000ULL, 0x3636f0f05cacf0f0ULL, 0x0000000000000000ULL, 0xf2f25aaaf4f86696ULL,
    0x0000000000000000ULL, 0x3ebc66aa7c3e965aULL, 0x0000000000000000ULL, 0x268a66aa52685a96ULL,
    0x0000000000000000ULL, 0x62a496aa168a665aULL, 0x0000000000000000ULL, 0xa66a3c3c569a3c3cULL,
    0x0000000000000000ULL, 0x9a6af0f0a656f0f0ULL, 0xd2b8ccccd274ccccULL, 0x0000000000000000ULL,
    0xc6c6f0f0ac5cf0f0ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xf2f2aa5af8f49666ULL,
    0xa69acccc6a56ccccULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x92a4aa662a46965aULL,
    0x0000000000000000ULL, 0x862aaa9698525a66ULL, 0xceecaa96cedc665aULL, 0x0000000000000000ULL,
    0xf8a89c6cb4e45cacULL, 0xf2526c9ce2b25cacULL, 0xcacaf864c6c6b4e8ULL, 0x3a3a94f83636e4b8ULL,
    0xf402cacab8e416a6ULL, 0xf4023a3ab4e846a6ULL, 0x52a6b8e89c6cf402ULL, 0x56a272d26c9c04f2ULL,
    0x9caecae66c4ed2caULL, 0x36b22eac367a5c9eULL, 0x9caeac6e1e6c5c8eULL, 0x36b8e4ca7a36d6caULL,
    0x6cae9eac9c4e5c2eULL, 0xc6e83ab4c6da763aULL, 0xc6e2ac8edac65c6eULL, 0x6caeb63a1e9c723aULL,
    0xf8f84c1cf4f40c5cULL, 0xf2f28c2cf2f20c5cULL, 0xc8c2f4f8c0c6f8f4ULL, 0x3832f8f43630f8f4ULL,
    0xf2f4cacab4e88656ULL, 0xf2f43a3ab8e42656ULL, 0xa45678d86c9cf2f4ULL, 0xa654b2e29c6cf2f4ULL,
    0xae1cc6ca1e6ccad6ULL, 0xb836ac6e7a349c5cULL, 0xac9c6e2c6c5e1e5cULL, 0xba36cae2363ac2d6ULL,
    0xac6c8c9e5e9c4e5cULL, 0xeac6b23acac63276ULL, 0xe8c69eacc4da6c5cULL, 0xae4c3a369c4e3a76ULL,
    0x0000000000000000ULL, 0x5aaaf0f06696f0f0ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xf4f26a9ae0b056a6ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x96aa6aa6665a569aULL,
    0x0000000000000000ULL, 0x66aaa69a5a96566aULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0xaa5af0f09666f0f0ULL, 0x9af0cccc56f0ccccULL, 0x6af03c3cf0563c3cULL,
    0xa656f0f0ccccf0f0ULL, 0xa656f0f03c3cf0f0ULL, 0x02f46a9adc7ca656ULL, 0x0000000000000000ULL,
    0xaa96cccc665accccULL, 0x0000000000000000ULL, 0x9a3ccccc563cccccULL, 0xaa96a66a5a669a56ULL,
    0x6acc3c3ccc563c3cULL, 0xaa669aa6965a6a56ULL, 0x0000000000000000ULL, 0xaa663c3c5a963c3cULL,
    0xf8e85c2cf4e41c6cULL, 0x72f21cacb2f26c1cULL, 0xc2caf4e8c6c2f8e4ULL, 0x383af4d83634f4e8ULL,
    0xf0e64aaaf468c6c6ULL, 0xd6f05a2a64f83636ULL, 0x9466f0ea5cacf4a4ULL, 0x6496f07a5cacf2a2ULL,
    0x2c8ec6ea5c2edac2ULL, 0xb43a2cae72385e9cULL, 0x9e2c6c2e5c6e1c4eULL, 0x3ab6c2e87638c6d2ULL,
    0xac6e9cae5c8c5e6cULL, 0xc4ca36bad6ca7a36ULL, 0xcae69caed6ca6c4cULL, 0x6eac36325c9e367aULL,
    0xf8b88c5cb4f44c9cULL, 0xd2f2ac4cf2e29c4cULL, 0xc8ca78f4c4c6f4b8ULL, 0x323ab8f43236f8b4ULL,
    0x76f08a5af894c6c6ULL, 0xf0b6aa1a98f43636ULL, 0x6496baf0ac5cf4a4ULL, 0x9466daf0ac5cf2a2ULL,
    0x9eacc2c66e5cc6daULL, 0x3ab6ae6c3a769c1cULL, 0xac9eae6c2c5c5e9cULL, 0x343aeac63a76dac6ULL,
    0x6e8c8e9c9e5c4c1eULL, 0xcae6b832c8d63672ULL, 0xe4caae8cc8d25e6cULL, 0x8c2eba368e5c7a32ULL,
    0x0000000000000000ULL, 0x76bae2c278b4c6e2ULL, 0x0000000000000000ULL, 0x76ba32b0b07874b6ULL,
    0x0000000000000000ULL, 0x7838b67a36b474b8ULL, 0x0000000000000000ULL, 0xd0c87ab6e6d274b0ULL,
    0x0000000000000000ULL, 0x6eae34b81e1e743aULL, 0x0000000000000000ULL, 0xe6ea0e8cd2d05e2eULL,
    0x0000000000000000ULL, 0x1eace2e22c1ed6daULL, 0x0000000000000000ULL, 0xb4ba0e2e32705e9eULL,
    0xecdc7030ecdc3474ULL, 0xba36d2e23478e2d6ULL, 0xce9ce292dce8e256ULL, 0xb876b07278b4b674ULL,
    0xe0c0dcecc2d2ecdcULL, 0xb8787a36b4763874ULL, 0x98786cce56b4e4dcULL, 0xe8d0b678d2e6b874ULL,
    0xceceb030cece3874ULL, 0xac6eb8b41e1c7a74ULL, 0xceac2e1adcd82e56ULL, 0xeae28e0ed2d22e5eULL,
    0x2c1eecec0e0cdcdcULL, 0xae1ee2c21e2ecad6ULL, 0x9ab48ece5478cadcULL, 0xbab42e2e70721e5eULL,
    0xbc6cd0e07cacd4e4ULL, 0xe6da7232d4e872b6ULL, 0xdae6d0e2d4e0e4c6ULL, 0x5ebc72a2643c9672ULL,
    0xe8c8d6ead4e6d8e4ULL, 0xb0707c9c72b27cacULL, 0x58e87caed4663c68ULL, 0x78b0d6ea36b2e0d8ULL,
    0xe0e29eaed4ca4e0eULL, 0x64e83eb6d45a3c2aULL, 0x0e0ebcac4e8e7c6cULL, 0x4c8eb6ba5e8e7272ULL,
    0x3ca44eaa7c6e864eULL, 0xb2b04eac767a0e1eULL, 0x8e8ee4ea5e6ed8c4ULL, 0x363ee4e83a3ed0d0ULL,
    0x0000000000000000ULL, 0xcae6b272c8d4b672ULL, 0xe4dae2d0e8d4d6e4ULL, 0x0000000000000000ULL,
    0xd8e8cad6e6d4c4d8ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xb078ead4b276d8e4ULL,
    0xe2e08e9edad44e4eULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8e4eba368e5e7232ULL,
    0x0000000000000000ULL, 0xb2b2ae4e72761e0eULL, 0x8c8eeae46c5ed4d8ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x3ab6d2e27438e6d2ULL, 0x0000000000000000ULL, 0xb47a70b274b876b4ULL,
    0x0000000000000000ULL, 0x78b8763a74b63478ULL, 0x0000000000000000ULL, 0xe0d874bad6e278b4ULL,
    0x0000000000000000ULL, 0x2c2eb4ba5e9c7478ULL, 0x0000000000000000ULL, 0xe2e21eaed6d24e0eULL,
    0x0000000000000000ULL, 0x2e1ec6ea5e2ed2c2ULL, 0x0000000000000000ULL, 0xb2b06e2e747a1e1eULL,
    0xec9cb070acdc74b4ULL, 0xb67ac2d2b874d2e6ULL, 0x5eeca2d2cc9466d2ULL, 0x7ab6b270b074b436ULL,
    0xe0d06cdce2d2dcacULL, 0xb838ba76b67478b4ULL, 0x58b8aedc9674cc98ULL, 0xd8e0ba76e2c6b078ULL,
    0xc6ceb8b4ceca7070ULL, 0x2e2ebab49e5e7834ULL, 0xcca4aa1e9edc261eULL, 0xe2e0ac1edad60e4eULL,
    0x0e0eacec2e1edc9cULL, 0x1c2eeae62e5ed2d2ULL, 0x94b8e6ce5a74cc8aULL, 0xb0b2ae6e3a741e0eULL,
    0x0000000000000000ULL, 0xd6ea32b2e4d836b2ULL, 0xd6eae0c2d8e0d4e6ULL, 0x0000000000000000ULL,
    0xd8c8dae6e4c6d4e8ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7038e6da72b6d4e0ULL,
    0xe4ea8e0ed0c25e6eULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4eacb2b24e8c767aULL,
    0x0000000000000000ULL, 0xb6ba2c0e70725e8eULL, 0x9eaee8c44e4ed4caULL, 0x0000000000000000ULL,
    0xbc7cc0d07cbcc4d4ULL, 0xeac6b272d8c4b276ULL, 0xe8d6d2e0e4d8e6d4ULL, 0x3e6c62b2b87cb256ULL,
    0xe8d8c6dad6e4c8d4ULL, 0xb030bc7c7232bc7cULL, 0x68d83e9ce456b47cULL, 0xb870d8e6b672e8d4ULL,
    0xeae48e8ed2d04e5eULL, 0x6ae43e2ed8543a7cULL, 0x8c4ebcbc0c0e7c7cULL, 0xae4e32b28e4e3a76ULL,
    0x3eac4a8e787c8e56ULL, 0xbab20e2e72728e5eULL, 0xac9ee4e84c4edad4ULL, 0x3e3ec0e03e3ec8d4ULL
};

int b32_plane_quartic_discriminant_nonzero (long f[15], uint32_t p, uint64_t pinv)
{
    uint32_t M[15][15];
    four_tuple_t *s;
    two_tuple_t *t;
    uint32_t *m = (uint32_t *)M, x, g[15];
    int i, j, k;

    // det(M) = 2^14 * Delta (GKZ: the resultant of the partials carries a 4^7 factor), so
    // det(M) mod 2 is identically 0 and the mod-p test below cannot see p=2.  Over F_2 the
    // curve depends only on the 15 coefficients mod 2, so smoothness is a fixed 32768-bit
    // table -- a single O(1) bit lookup (see plane_quartic_smooth_f2 above).
    if ( p == 2 ) { uint32_t code=0; for ( i = 0 ; i < 15 ; i++ ) code |= (uint32_t)(f[i]&1)<<i;
        return (int)((plane_quartic_smooth_f2[code>>6]>>(code&63))&1); }
    for ( i = 0 ; i < 15 ; i++ ) g[i] = b32_red_si(f[i],p,pinv);
    s = plane_quartic_disc_matrix_top_six_rows;
    for ( i = 0 ; i < 6 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, s++ ) {
            *m = 0;
            for ( ; (*s)[0] ; s++) {
                x = b32_red_si((*s)[0],p,pinv);
                for ( k = 1 ; k <= 3 ; k++ ) x = b32_mul(x,g[(*s)[k]],p,pinv);
                *m = b32_add(*m,x,p);
            }
        }
    }
    t = plane_quartic_disc_matrix_bottom_nine_rows;
    for ( ; i < 15 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, t++ ) {
            *m = b32_red_si((*t)[0],p,pinv);
            *m = b32_mul(*m,g[(*t)[1]],p,pinv);
        }
    }
    return b32_15x15_destructive_determinant_nonzero (M,p,pinv);
}

// Clean det(M) mod p = 2^14 * Delta (= the discriminant up to the fixed constant 2^14).
// Suitable as an absolute iso-invariant denominator (the constant cancels in ratios/keys).
uint32_t b32_plane_quartic_disc_value (long f[15], uint32_t p, uint64_t pinv)
{
    uint32_t M[15][15];
    four_tuple_t *s; two_tuple_t *t;
    uint32_t *m = (uint32_t *)M, x, g[15];
    int i, j, k;
    if ( p == 2 ) return 0;
    for ( i = 0 ; i < 15 ; i++ ) g[i] = b32_red_si(f[i],p,pinv);
    s = plane_quartic_disc_matrix_top_six_rows;
    for ( i = 0 ; i < 6 ; i++ ) for ( j = 0 ; j < 15 ; j++, m++, s++ ) {
        *m = 0;
        for ( ; (*s)[0] ; s++) { x = b32_red_si((*s)[0],p,pinv);
            for ( k = 1 ; k <= 3 ; k++ ) x = b32_mul(x,g[(*s)[k]],p,pinv);
            *m = b32_add(*m,x,p); }
    }
    t = plane_quartic_disc_matrix_bottom_nine_rows;
    for ( ; i < 15 ; i++ ) for ( j = 0 ; j < 15 ; j++, m++, t++ ) {
        *m = b32_red_si((*t)[0],p,pinv); *m = b32_mul(*m,g[(*t)[1]],p,pinv);
    }
    // clean determinant via Gaussian elimination with modular division
    uint32_t det = 1 % p;
    for ( j = 0 ; j < 15 ; j++ ) {
        int piv = j; while ( piv < 15 && M[piv][j] == 0 ) piv++;
        if ( piv == 15 ) return 0;
        if ( piv != j ) { for ( k = j ; k < 15 ; k++ ) { uint32_t tmp=M[j][k]; M[j][k]=M[piv][k]; M[piv][k]=tmp; } det = b32_neg(det,p); }
        uint32_t pv = M[j][j]; det = b32_mul(det,pv,p,pinv);
        uint32_t e = p-2, base = pv, pvi = 1%p;       // pvi = pv^{-1} = pv^{p-2}
        while ( e ) { if ( e & 1 ) pvi = b32_mul(pvi,base,p,pinv); base = b32_sqr(base,p,pinv); e >>= 1; }
        for ( i = j+1 ; i < 15 ; i++ ) { uint32_t fi = M[i][j]; if ( !fi ) continue;
            uint32_t factor = b32_mul(fi,pvi,p,pinv);
            for ( k = j ; k < 15 ; k++ ) M[i][k] = b32_sub(M[i][k], b32_mul(factor,M[j][k],p,pinv), p); }
    }
    return det;
}


long m64_15x15_destructive_determinant_nonzero (uint64_t M[15][15], uint64_t p, uint64_t pinv)
{
    for ( int j = 0 ; j < 15 ; j++ ) {
        int pivot_row = j;
        while ( pivot_row < 15 && M[pivot_row][j] == 0 ) pivot_row++;
        if ( pivot_row == 15 ) return 0;

        // Swap rows to move the pivot to the diagonal
        if ( pivot_row != j ) {
            for (int k = j; k < 15; ++k) {
                uint64_t temp = M[j][k];
                M[j][k] = M[pivot_row][k];
                M[pivot_row][k] = temp;
            }
        }
        uint64_t pivot_val = M[j][j];
        // For each row below the pivot...
        for ( int i = j + 1 ; i < 15 ; i++ ) {
            uint64_t to_clear = m64_neg(M[i][j],p); if ( !to_clear ) continue;
            // New_Row_i = pivot_val * Row_i - elem_to_clear * Row_j
            for ( int k = j; k < 15; k++ ) M[i][k] = m64_dot2(pivot_val,M[i][k],to_clear,M[j][k],p,pinv);
        }
    }
    return M[14][14];
}

int m64_plane_quartic_discriminant_nonzero (long f[15], uint64_t p, uint64_t pinv)
{
    uint64_t M[15][15];
    four_tuple_t *s;
    two_tuple_t *t;
    uint64_t *m = (uint64_t *)M, x, g[15];
    int i, j, k;

    // det(M) = 2^14 * Delta vanishes identically mod 2; look up the p=2 smoothness table.
    if ( p == 2 ) { uint32_t code=0; for ( i = 0 ; i < 15 ; i++ ) code |= (uint32_t)(f[i]&1)<<i;
        return (int)((plane_quartic_smooth_f2[code>>6]>>(code&63))&1); }
    for ( i = 0 ; i < 15 ; i++ ) g[i] = m64_from_si(f[i],p);
    s = plane_quartic_disc_matrix_top_six_rows;
    for ( i = 0 ; i < 6 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, s++ ) {
            *m = 0;
            for ( ; (*s)[0] ; s++) {
                x = m64_from_si((*s)[0],p);
                for ( k = 1 ; k <= 3 ; k++ ) x = m64_mul(x,g[(*s)[k]],p,pinv);
                *m = m64_add(*m,x,p);
            }
        }
    }
    t = plane_quartic_disc_matrix_bottom_nine_rows;
    for ( ; i < 15 ; i++ ) {
        for ( j = 0 ; j < 15 ; j++, m++, t++ ) {
            *m = m64_from_si((*t)[0],p);
            *m = m64_mul(*m,g[(*t)[1]],p,pinv);
        }
    }
    return m64_15x15_destructive_determinant_nonzero (M,p,pinv);
}

// Given conic cover [q(x,y,z)=0,w^2=f(x,y,z)] puts it in the form x^2+q[3]y^2+q[5]*z^2=0, w^2 = x*(f[06*y^3+...+f[9]*z^3) + f[10]*y^4+...f[14]*z^4
int mpz_conic_cover_is_normalized (mpz_t q[6], mpz_t f[15])
{
    // TODO: implement this (for now just raise an error if the input is not already normalized)
    if ( mpz_cmp_ui(q[0],1) || mpz_sgn(q[1]) || mpz_sgn(q[2]) || mpz_sgn(q[4]) ) return 0;
    for ( int i = 0 ; i < 6 ; i++ ) if ( mpz_sgn(f[i]) ) return 0;
    return 1;
}

void mpz_conic_cover_discriminant_w (mpz_t D, mpz_t q[6], mpz_t f[15], mpz_t w[9+8*8+2]) // w should contain initialized mpz_t's
{
    mpz_t *g, *h, *t;
    int d, i;

    assert (mpz_conic_cover_is_normalized (q, f));

    g = f+6;  h = f+10;  t = w+9;
    
    // compute univariate degree 8 polynomial w = (q[3]+q[5]*z^2)*g(z)^2 + h(z)^2
    d = mpz_poly_degree(g,3);
    if ( d < 0 ) { mpz_set_ui(D,0); return; }
    d = mpz_poly_mul(t,g,d,g,d);
    for ( i = 0 ; i <= d ; i++ ) mpz_mul(w[i],t[i],q[3]); 
    if ( d < 1 ) mpz_set_ui(w[1],0);
    for ( i = 0 ; i <= d-2 ; i++ ) { mpz_mul(t[d+1],t[i],q[5]); mpz_add(w[i+2],w[i+2],t[d+1]); }
    for ( ; i <= d ; i++ ) mpz_mul(w[i+2],t[i],q[5]);
    if ( d >= 0 ) d += 2;
    for ( i = d+1 ; i <= 8 ; i++ ) mpz_set_ui(w[i],0);
    d = mpz_poly_degree(h,4);
    d = mpz_poly_mul(t,h,d,h,d);
    for ( i = 0 ; i <= d ; i++ ) mpz_add(w[i],w[i],t[i]);
    d = mpz_poly_degree(w,8);
    if ( d < 7 ) { mpz_set_ui(D,0); return; }

    // compute disc_8(w)
    mpz_poly_discriminant (D, w, d, w+9);
    if ( ! mpz_sgn(D) ) return;
    if ( d < 8 ) { mpz_mul (t[0],w[7],f[7]);  mpz_mul(D,D,t[0]); }

    // compute disc(q)*disc_8(w) / 2^8, where disc(q) = 4*q[3]^2*q[5]^2
    mpz_mul (t[0],q[3],q[3]);  mpz_mul(t[1],q[5],q[5]); mpz_mul (t[0],t[0],t[1]);
    mpz_mul (D,D,t[0]);
    assert (mpz_divisible_2exp_p (D, 4));
    mpz_fdiv_q_2exp (D, D, 4);
}
