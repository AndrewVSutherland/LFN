#pragma once

/*
  Given a rows * cols integer matrix B computes its LLL-reduction L and sets T to the
  rows x rows transformation matrix for which L = T*B
*/
int fplll_wrapper(mpz_t *L, mpz_t *T, mpz_t *B, int rows, int cols);

// 0 < delta < 1, uses 0.99 if zero, 0 < eta < sqrt(delta), uses 0.51 if zero
// method can be 0=LM_WRAPPER (default?), 1=LM_PROVED, 2=LM_HEURISTIC, 3=LM_FAST
int fplll_full_wrapper(mpz_t *L, mpz_t *T, mpz_t *B, int rows, int cols, double delta, double eta, int method);
