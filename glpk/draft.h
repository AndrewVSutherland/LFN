/* draft.h */

#ifndef DRAFT_H
#define DRAFT_H

#if 1 /* 28/III-2016 */
#define GLP_UNDOC 1
#endif
#include "glpk.h"
#ifdef __cplusplus
extern "C" {
#endif

#if 1 /* 28/XI-2009 */
int _glp_analyze_row(glp_prob *P, int len, const int ind[],
      const REAL val[], int type, REAL rhs, REAL eps, int *_piv,
      REAL *_x, REAL *_dx, REAL *_y, REAL *_dy, REAL *_dz);
/* simulate one iteration of dual simplex method */
#endif
#ifdef __cplusplus
}
#endif
#endif

/* eof */
