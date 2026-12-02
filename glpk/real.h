/* real.h (configurable floating-point type REAL) */

/***********************************************************************
*  This file is part of a modified version of GLPK (GNU Linear
*  Programming Kit), made for the computations of "L-functions from
*  nothing"; see README.md in this directory.
*  Copyright (C) 2023-2024 Andrew R. Booker.
*
*  This file is free software: you can redistribute it and/or modify it
*  under the terms of the GNU General Public License as published by
*  the Free Software Foundation, either version 3 of the License, or
*  (at your option) any later version.
*
*  This file is distributed in the hope that it will be useful, but
*  WITHOUT ANY WARRANTY; without even the implied warranty of
*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
*  General Public License for more details.
*
*  You should have received a copy of the GNU General Public License
*  along with GLPK. If not, see <http://www.gnu.org/licenses/>.
***********************************************************************/

#ifndef REAL_H
#define REAL_H

// double = 53, long double = 64, dd_real = 106, __float128 = 113, qd_real = 212

#if BITS > 113
#include <qd/qd_real.h>
#include <mpfr.h>
typedef qd_real REAL;
#define EPSILON (DBL_EPSILON * DBL_EPSILON * DBL_EPSILON * DBL_EPSILON)
#define FABS fabs
#define FLOOR floor
#define CEIL ceil
#define SQRT sqrt
static inline REAL mpfr_get_real(const mpfr_t x,mpfr_rnd_t rnd) {
	REAL res;
	mpfr_t tmp;
	res.x[0] = mpfr_get_d(x,MPFR_RNDN);
	mpfr_init2(tmp,mpfr_get_prec(x));
	mpfr_sub_d(tmp,x,res.x[0],MPFR_RNDN);
	res.x[1] = mpfr_get_d(tmp,MPFR_RNDN);
	mpfr_sub_d(tmp,tmp,res.x[1],MPFR_RNDN);
	res.x[2] = mpfr_get_d(tmp,MPFR_RNDN);
	mpfr_sub_d(tmp,tmp,res.x[2],MPFR_RNDN);
	res.x[3] = mpfr_get_d(tmp,MPFR_RNDN);
	mpfr_clear(tmp);
	return res;
}
static inline void mpfr_set_real(mpfr_t res,REAL x,mpfr_rnd_t rnd) {
	mpfr_set_d(res,x.x[0],MPFR_RNDN);
	mpfr_add_d(res,res,x.x[1],MPFR_RNDN);
	mpfr_add_d(res,res,x.x[2],MPFR_RNDN);
	mpfr_add_d(res,res,x.x[3],MPFR_RNDN);
}

#elif BITS > 106
#include <quadmath.h>
#ifndef MPFR_WANT_FLOAT128
#define MPFR_WANT_FLOAT128
#endif
typedef __float128 REAL;
#define EPSILON FLT128_EPSILON
#define FABS fabsq
#define FLOOR floorq
#define CEIL ceilq
#define SQRT sqrtq
#define mpfr_get_real mpfr_get_float128
#define mpfr_set_real mpfr_set_float128
#define to_double(x) ((double)(x))
#define to_int(x) ((int)(x))

#elif BITS > 64
#include <qd/dd_real.h>
#ifndef MPFR_WANT_FLOAT128
#define MPFR_WANT_FLOAT128
#endif
#include <mpfr.h>
typedef dd_real REAL;
#define EPSILON (DBL_EPSILON * DBL_EPSILON)
#define FABS fabs
#define FLOOR floor
#define CEIL ceil
#define SQRT sqrt
static inline __float128 to_float128(const dd_real &a) {
	return (__float128)a.x[0] + (__float128)a.x[1];
}
static inline REAL mpfr_get_real(mpfr_srcptr x,mpfr_rnd_t rnd) {
	__float128 h = mpfr_get_float128(x,rnd);
	double hi = (double)h;
	return dd_real(hi,(double)(h-hi));
}
#define mpfr_set_real(res,dd,rnd) mpfr_set_float128(res,to_float128(dd),rnd)

#elif BITS > 53
typedef long double REAL;
#define EPSILON LDBL_EPSILON
#define FABS fabsl
#define FLOOR floorl
#define CEIL ceill
#define SQRT sqrtl
#define mpfr_get_real mpfr_get_ld
#define mpfr_set_real mpfr_set_ld
#define to_double(x) ((double)(x))
#define to_int(x) ((int)(x))

#else
typedef double REAL;
#define EPSILON DBL_EPSILON
#define FABS fabs
#define FLOOR floor
#define CEIL ceil
#define SQRT sqrt
#define mpfr_get_real mpfr_get_d
#define mpfr_set_real mpfr_set_d
#define to_double(x) (x)
#define to_int(x) ((int)(x))
#endif

#define EPS_RATIO (EPSILON / DBL_EPSILON)

#endif
