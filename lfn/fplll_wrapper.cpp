#include <fplll.h>
#include <gmp.h>

using namespace fplll;

/*
  Given a rows * cols integer matrix B computes its LLL-reduction L and sets T to the
  rows x rows transformation matrix for which L = T*B
*/
// extern "C" int fplll_wrapper(mpz_t *L, mpz_t *T, mpz_t *B, int rows, int cols) {
int fplll_wrapper(mpz_t *L, mpz_t *T, mpz_t *B, int rows, int cols) {
    ZZ_mat<mpz_t> *ZZmatL = new ZZ_mat<mpz_t>(rows,cols);
    ZZ_mat<mpz_t> *ZZmatT = new ZZ_mat<mpz_t>(rows,rows);

#if 0
    for ( int j=0 ; j < cols ; j++) for ( int i=0 ; i < rows ; i++) (*ZZmatL)[i][j] = B[i*cols+j];
#else
    for ( int j=0 ; j < cols ; j++) for ( int i=0 ; i < rows ; i++) mpz_swap((*ZZmatL)[i][j].get_data(),B[i*cols+j]);
		if (T) for ( int j=0 ; j < rows ; j++) for ( int i=0 ; i < rows ; i++) mpz_swap(T[i*rows+j], (*ZZmatT)[i][j].get_data());
#endif

    lll_reduction(*ZZmatL,*ZZmatT);

#if 0
		if (L) for ( int j=0 ; j < cols ; j++) for ( int i=0 ; i < rows ; i++) mpz_set(L[i*cols+j], (*ZZmatL)[i][j].get_data());
#else
		if (L) for ( int j=0 ; j < cols ; j++) for ( int i=0 ; i < rows ; i++) mpz_swap(L[i*cols+j], (*ZZmatL)[i][j].get_data());
		if (T) for ( int j=0 ; j < rows ; j++) for ( int i=0 ; i < rows ; i++) mpz_swap(T[i*rows+j], (*ZZmatT)[i][j].get_data());
#endif

    delete ZZmatL; delete ZZmatT;
    return 1;
}

int fplll_full_wrapper(mpz_t *L, mpz_t *T, mpz_t *B, int rows, int cols, double delta, double eta, int method) {
    ZZ_mat<mpz_t> *ZZmatL = new ZZ_mat<mpz_t>(rows,cols);
    ZZ_mat<mpz_t> *ZZmatT = new ZZ_mat<mpz_t>(rows,rows);

    for ( int j=0 ; j < cols ; j++) for ( int i=0 ; i < rows ; i++) (*ZZmatL)[i][j] = B[i*cols+j];

    if (!delta) delta = LLL_DEF_DELTA;
    if (!eta) eta = LLL_DEF_ETA;
    lll_reduction(*ZZmatL,*ZZmatT,delta,eta,(LLLMethod)method);

		if (L) for ( int j=0 ; j < cols ; j++) for ( int i=0 ; i < rows ; i++) mpz_set(L[i*cols+j], (*ZZmatL)[i][j].get_data());

		if (T) for ( int j=0 ; j < rows ; j++) for ( int i=0 ; i < rows ; i++) mpz_set(T[i*rows+j], (*ZZmatT)[i][j].get_data());

    delete ZZmatL; delete ZZmatT;
    return 1;
}
