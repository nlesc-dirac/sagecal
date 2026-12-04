/*
 * test_myblas.c - BLAS/LAPACK wrappers in src/lib/Dirac/myblas.c.
 *
 * Every wrapper is compared against a naive loop or checked through an
 * algebraic identity (A = U S V^T, Q^T Q = I, A x = b ...). This catches
 * ABI mismatches (e.g. complex return values, 0- vs 1-based indices) when
 * switching BLAS vendors.
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

#define TOL 1e-12

/* complex normal random fill */
static void
fill_cnormal(tu_rng *r, complex double *x, int n) {
  int i;
  for (i = 0; i < n; i++) x[i] = tu_normal(r) + _Complex_I * tu_normal(r);
}

/* random symmetric positive definite matrix, column major N x N */
static void
random_spd(tu_rng *r, double *A, int N) {
  double *B = tu_calloc((size_t)N * N, sizeof(double));
  int i, j, k;
  tu_fill_normal(r, B, N * N);
  for (j = 0; j < N; j++)
    for (i = 0; i < N; i++) {
      double s = (i == j) ? (double)N : 0.0;
      for (k = 0; k < N; k++) s += B[i + k * N] * B[j + k * N];
      A[i + j * N] = s;
    }
  free(B);
}

/* ------------------------------------------------------ level 1, double */

static void
test_dcopy_unit_and_strided(void) {
  double x[12], y[12], z[12];
  int i;
  for (i = 0; i < 12; i++) x[i] = i + 1.0;

  memset(y, 0, sizeof(y));
  my_dcopy(12, x, 1, y, 1);
  CHECK_ARRAY_CLOSE(y, x, 12, 0.0, 0.0);

  /* every third element of x into every second slot of z */
  memset(z, 0, sizeof(z));
  my_dcopy(4, x, 3, z, 2);
  for (i = 0; i < 4; i++) CHECK_CLOSE(z[2 * i], x[3 * i], 0.0);
  for (i = 0; i < 4; i++) CHECK_CLOSE(z[2 * i + 1], 0.0, 0.0);
}

static void
test_dscal_and_inc(void) {
  double x[6] = {1, 2, 3, 4, 5, 6};
  my_dscal(6, -2.0, x);
  CHECK_CLOSE(x[0], -2.0, 0.0);
  CHECK_CLOSE(x[5], -12.0, 0.0);

  double y[6] = {1, 2, 3, 4, 5, 6};
  my_dscal_inc(3, 10.0, y, 2); /* scales y[0], y[2], y[4] */
  CHECK_CLOSE(y[0], 10.0, 0.0);
  CHECK_CLOSE(y[1], 2.0, 0.0);
  CHECK_CLOSE(y[2], 30.0, 0.0);
  CHECK_CLOSE(y[4], 50.0, 0.0);
  CHECK_CLOSE(y[5], 6.0, 0.0);
}

static void
test_ddot_nrm2_asum(void) {
  tu_rng r;
  enum { N = 101 };
  double x[N], y[N], dot = 0.0, nrm = 0.0, asum = 0.0, nrm_inc = 0.0;
  int i;
  tu_rng_seed(&r, 11);
  tu_fill_normal(&r, x, N);
  tu_fill_normal(&r, y, N);
  for (i = 0; i < N; i++) {
    dot += x[i] * y[i];
    nrm += x[i] * x[i];
    asum += fabs(x[i]);
  }
  for (i = 0; i < N; i += 4) nrm_inc += x[i] * x[i];

  CHECK_CLOSE_RTOL(my_ddot(N, x, y), dot, TOL, TOL);
  CHECK_CLOSE_RTOL(my_dnrm2(N, x), sqrt(nrm), TOL, TOL);
  CHECK_CLOSE_RTOL(my_dnrm2_inc((N + 3) / 4, x, 4), sqrt(nrm_inc), TOL, TOL);
  CHECK_CLOSE_RTOL(my_dasum(N, x), asum, TOL, TOL);
  CHECK_CLOSE(my_ddot(0, x, y), 0.0, 0.0);
  CHECK_CLOSE(my_dnrm2(0, x), 0.0, 0.0);
}

static void
test_daxpy_variants(void) {
  double x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  double y[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  int i;
  my_daxpy(8, x, 0.5, y);
  for (i = 0; i < 8; i++) CHECK_CLOSE(y[i], 1.0 + 0.5 * x[i], 0.0);

  double z[8] = {0};
  my_daxpy_inc(4, x, 2, 1.0, z, 2); /* z[0,2,4,6] += x[0,2,4,6] */
  CHECK_CLOSE(z[0], 1.0, 0.0);
  CHECK_CLOSE(z[1], 0.0, 0.0);
  CHECK_CLOSE(z[6], 7.0, 0.0);

  double w[4] = {0};
  my_daxpys(4, x, 2, -1.0, w, 1); /* w[i] -= x[2i] */
  CHECK_CLOSE(w[0], -1.0, 0.0);
  CHECK_CLOSE(w[3], -7.0, 0.0);
}

/* BLAS i?amax / i?amin return 1-based indices (myblas.c: "start from 1") */
static void
test_idamax_is_one_based(void) {
  double x[6] = {0.5, -3.0, 2.0, 1.0, -0.1, 2.5};
  CHECK_EQ_INT(my_idamax(6, x, 1), 2);     /* |-3.0| at position 2 */
  CHECK_EQ_INT(my_idamax(3, x, 2), 2);     /* x[0],x[2],x[4] -> 2.0 is 2nd */
  CHECK_EQ_INT(my_idamax(1, x, 1), 1);
}

static void
test_idamin_is_one_based(void) {
  double x[6] = {0.5, -3.0, 2.0, 1.0, -0.1, 2.5};
  /* |-0.1| at position 5 */
  CHECK_EQ_INT(my_idamin(6, x, 1), 5);
  /* min at first position */
  double y[3] = {0.01, 1.0, 2.0};
  CHECK_EQ_INT(my_idamin(3, y, 1), 1);
  /* strided: x[0],x[2],x[4] = 0.5, 2.0, -0.1 -> 3rd element */
  CHECK_EQ_INT(my_idamin(3, x, 2), 3);
  /* strided with element beyond N: x[0],x[3] = 0.5, 1.0 -> 1st */
  CHECK_EQ_INT(my_idamin(2, x, 3), 1);
}

/* ------------------------------------------------------ level 1, float */

static void
test_float_level1(void) {
  float x[5] = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f};
  float y[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  float z[10] = {0};

  CHECK_CLOSE(my_fasum(5, x), 10.5, 1e-6);
  CHECK_CLOSE(my_fnrm2(5, x), sqrt(1 + 4 + 9 + 16 + 0.25), 1e-6);
  CHECK_EQ_INT(my_isamax(5, x, 1), 4);

  my_saxpy(5, x, 2.0f, y);
  CHECK_CLOSE(y[1], -3.0, 1e-7);
  CHECK_CLOSE(y[4], 2.0, 1e-7);

  my_sscal(5, -1.0f, y);
  CHECK_CLOSE(y[1], 3.0, 1e-7);

  my_fcopy(5, x, 1, z, 2);
  CHECK_CLOSE(z[0], 1.0, 0.0);
  CHECK_CLOSE(z[1], 0.0, 0.0);
  CHECK_CLOSE(z[8], 0.5, 0.0);
}

/* ------------------------------------------------------ level 2/3 */

static void
test_dgemm_transposes(void) {
  tu_rng r;
  enum { M = 4, K = 3, N = 5 };
  double A[M * K], At[K * M], B[K * N], Bt[N * K], C[M * N], C0[M * N], Cref[M * N];
  int i, j;
  tu_rng_seed(&r, 21);
  tu_fill_normal(&r, A, M * K);
  tu_fill_normal(&r, B, K * N);
  tu_fill_normal(&r, C0, M * N);
  for (i = 0; i < M; i++)
    for (j = 0; j < K; j++) At[j + i * K] = A[i + j * M];
  for (i = 0; i < K; i++)
    for (j = 0; j < N; j++) Bt[j + i * N] = B[i + j * K];

  /* C = 2 A B + 0.5 C0 */
  tu_ref_matmul(M, N, K, A, B, Cref);
  for (i = 0; i < M * N; i++) Cref[i] = 2.0 * Cref[i] + 0.5 * C0[i];

  memcpy(C, C0, sizeof(C));
  my_dgemm('N', 'N', M, N, K, 2.0, A, M, B, K, 0.5, C, M);
  CHECK_ARRAY_CLOSE(C, Cref, M * N, TOL, TOL);

  memcpy(C, C0, sizeof(C));
  my_dgemm('T', 'T', M, N, K, 2.0, At, K, Bt, N, 0.5, C, M);
  CHECK_ARRAY_CLOSE(C, Cref, M * N, TOL, TOL);
}

static void
test_dgemv_n_and_t(void) {
  tu_rng r;
  enum { M = 5, N = 3 };
  double A[M * N], x[M], y[M], ref[M];
  int i, j;
  tu_rng_seed(&r, 22);
  tu_fill_normal(&r, A, M * N);
  tu_fill_normal(&r, x, M);

  /* y = A x(0:N) */
  for (i = 0; i < M; i++) {
    ref[i] = 0.0;
    for (j = 0; j < N; j++) ref[i] += A[i + j * M] * x[j];
  }
  memset(y, 0, sizeof(y));
  my_dgemv('N', M, N, 1.0, A, M, x, 1, 0.0, y, 1);
  CHECK_ARRAY_CLOSE(y, ref, M, TOL, TOL);

  /* y = A^T x */
  for (j = 0; j < N; j++) {
    ref[j] = 0.0;
    for (i = 0; i < M; i++) ref[j] += A[i + j * M] * x[i];
  }
  memset(y, 0, sizeof(y));
  my_dgemv('T', M, N, 1.0, A, M, x, 1, 0.0, y, 1);
  CHECK_ARRAY_CLOSE(y, ref, N, TOL, TOL);
}

/* ------------------------------------------------------ LAPACK, real */

static void
test_cholesky_solve(void) {
  tu_rng r;
  enum { N = 6 };
  double A[N * N], L[N * N], xtrue[N], b[N];
  tu_rng_seed(&r, 31);
  random_spd(&r, A, N);
  tu_fill_normal(&r, xtrue, N);
  my_dgemv('N', N, N, 1.0, A, N, xtrue, 1, 0.0, b, 1);

  memcpy(L, A, sizeof(A));
  CHECK_EQ_INT(my_dpotrf('U', N, L, N), 0);
  CHECK_EQ_INT(my_dpotrs('U', N, 1, L, N, b, N), 0);
  CHECK_ARRAY_CLOSE(b, xtrue, N, 1e-10, 1e-10);
}

static void
test_cholesky_rejects_indefinite(void) {
  double A[4] = {1.0, 2.0, 2.0, 1.0}; /* eigenvalues 3, -1 */
  CHECK(my_dpotrf('U', 2, A, 2) > 0);
}

static void
test_dgels_least_squares(void) {
  tu_rng r;
  enum { M = 8, N = 3 };
  double A[M * N], A0[M * N], b[M], b0[M], work[256], res[M], g[N];
  int i, j;
  tu_rng_seed(&r, 32);
  tu_fill_normal(&r, A0, M * N);
  tu_fill_normal(&r, b0, M);

  memcpy(A, A0, sizeof(A));
  memcpy(b, b0, sizeof(b));
  CHECK_EQ_INT(my_dgels('N', M, N, 1, A, M, b, M, work, 256), 0);
  /* optimality: A^T (A x - b) = 0 */
  for (i = 0; i < M; i++) {
    res[i] = -b0[i];
    for (j = 0; j < N; j++) res[i] += A0[i + j * M] * b[j];
  }
  for (j = 0; j < N; j++) {
    g[j] = 0.0;
    for (i = 0; i < M; i++) g[j] += A0[i + j * M] * res[i];
    CHECK_CLOSE(g[j], 0.0, 1e-10);
  }
}

static void
test_dgesvd_reconstructs(void) {
  tu_rng r;
  enum { M = 5, N = 4 };
  double A[M * N], A0[M * N], S[N], U[M * M], VT[N * N], work[512], R[M * N];
  int i, j, k;
  tu_rng_seed(&r, 33);
  tu_fill_normal(&r, A0, M * N);
  memcpy(A, A0, sizeof(A));
  CHECK_EQ_INT(my_dgesvd('A', 'A', M, N, A, M, S, U, M, VT, N, work, 512), 0);
  for (k = 1; k < N; k++) CHECK(S[k - 1] >= S[k]);
  /* R = U(:,0:N) diag(S) VT */
  for (j = 0; j < N; j++)
    for (i = 0; i < M; i++) {
      double s = 0.0;
      for (k = 0; k < N; k++) s += U[i + k * M] * S[k] * VT[k + j * N];
      R[i + j * M] = s;
    }
  CHECK_ARRAY_CLOSE(R, A0, M * N, 1e-10, 1e-10);
}

static void
test_qr_factorisation(void) {
  tu_rng r;
  enum { M = 6, N = 4 };
  double A[M * N], A0[M * N], Rm[N * N], tau[N], work[256], QR[M * N];
  int i, j, k;
  tu_rng_seed(&r, 34);
  tu_fill_normal(&r, A0, M * N);
  memcpy(A, A0, sizeof(A));
  CHECK_EQ_INT(my_dgeqrf(M, N, A, M, tau, work, 256), 0);
  memset(Rm, 0, sizeof(Rm));
  for (j = 0; j < N; j++)
    for (i = 0; i <= j; i++) Rm[i + j * N] = A[i + j * M];
  CHECK_EQ_INT(my_dorgqr(M, N, N, A, M, tau, work, 256), 0);

  /* Q^T Q = I */
  for (i = 0; i < N; i++)
    for (j = 0; j < N; j++) {
      double s = 0.0;
      for (k = 0; k < M; k++) s += A[k + i * M] * A[k + j * M];
      CHECK_CLOSE(s, (i == j) ? 1.0 : 0.0, 1e-12);
    }
  /* Q R = A0 */
  tu_ref_matmul(M, N, N, A, Rm, QR);
  CHECK_ARRAY_CLOSE(QR, A0, M * N, 1e-10, 1e-10);
}

static void
test_dtrtrs_upper(void) {
  enum { N = 4 };
  /* column major upper triangular */
  double U[N * N] = {2, 0, 0, 0, 1, 3, 0, 0, -1, 2, 4, 0, 0.5, 1, -2, 5};
  double xtrue[N] = {1, -2, 0.5, 3}, b[N];
  my_dgemv('N', N, N, 1.0, U, N, xtrue, 1, 0.0, b, 1);
  CHECK_EQ_INT(my_dtrtrs('U', 'N', 'N', N, 1, U, N, b, N), 0);
  CHECK_ARRAY_CLOSE(b, xtrue, N, 1e-13, 1e-13);
}

static void
test_dsyevx_eigenvalues(void) {
  enum { N = 3 };
  /* symmetric tridiagonal 2,-1 : eigenvalues 2 - 2cos(k pi/4), k=1..3 */
  double A[N * N] = {2, -1, 0, -1, 2, -1, 0, -1, 2};
  double W[N], Z[N * N], work[8 * N * 4];
  int iwork[5 * N], ifail[N], k;
  CHECK_EQ_INT(my_dsyevx('V', 'A', 'U', N, A, N, 0.0, 0.0, 0, 0, 0.0, N, W, Z, N,
                         work, 8 * N * 4, iwork, ifail),
               0);
  for (k = 0; k < N; k++) CHECK_CLOSE(W[k], 2.0 - 2.0 * cos((k + 1) * M_PI / 4.0), 1e-12);
}

/* ------------------------------------------------------ complex */

static void
test_complex_level1(void) {
  tu_rng r;
  enum { N = 7 };
  complex double x[N], y[N], y0[N], a = 0.3 - 1.2 * _Complex_I, dot = 0.0;
  double nrm = 0.0;
  int i;
  tu_rng_seed(&r, 41);
  fill_cnormal(&r, x, N);
  fill_cnormal(&r, y0, N);
  for (i = 0; i < N; i++) {
    dot += conj(x[i]) * y0[i];
    nrm += creal(x[i] * conj(x[i]));
  }

  /* x^H y : conjugates the first argument */
  CHECK_CLOSE_C(my_cdot(N, x, y0), dot, 1e-12);
  CHECK_CLOSE_RTOL(my_cnrm2(N, x), sqrt(nrm), TOL, TOL);

  memcpy(y, y0, sizeof(y));
  my_caxpy(N, x, a, y);
  for (i = 0; i < N; i++) CHECK_CLOSE_C(y[i], y0[i] + a * x[i], 1e-12);

  memcpy(y, y0, sizeof(y));
  my_cscal(N, a, y);
  for (i = 0; i < N; i++) CHECK_CLOSE_C(y[i], a * y0[i], 1e-12);

  complex double z[2 * N];
  memset(z, 0, sizeof(z));
  my_ccopy(N, x, 1, z, 2);
  for (i = 0; i < N; i++) {
    CHECK_CLOSE_C(z[2 * i], x[i], 0.0);
    CHECK_CLOSE_C(z[2 * i + 1], 0.0, 0.0);
  }
}

static void
test_zgemm_conjugate_transpose(void) {
  tu_rng r;
  enum { M = 3, K = 4, N = 2 };
  complex double A[K * M], B[K * N], C[M * N], Cref[M * N];
  int i, j, k;
  tu_rng_seed(&r, 42);
  fill_cnormal(&r, A, K * M); /* A is K x M, we use A^H (M x K) */
  fill_cnormal(&r, B, K * N);
  for (j = 0; j < N; j++)
    for (i = 0; i < M; i++) {
      complex double s = 0.0;
      for (k = 0; k < K; k++) s += conj(A[k + i * K]) * B[k + j * K];
      Cref[i + j * M] = s;
    }
  memset(C, 0, sizeof(C));
  my_zgemm('C', 'N', M, N, K, 1.0, A, K, B, K, 0.0, C, M);
  for (i = 0; i < M * N; i++) CHECK_CLOSE_C(C[i], Cref[i], 1e-12);
}

static void
test_zgesvd_singular_values(void) {
  tu_rng r;
  enum { N = 3 };
  complex double A[N * N], A0[N * N], U[N * N], VT[N * N], work[64];
  double S[N], rwork[5 * N];
  int i, j, k;
  tu_rng_seed(&r, 43);
  fill_cnormal(&r, A0, N * N);
  memcpy(A, A0, sizeof(A));
  CHECK_EQ_INT(my_zgesvd('A', 'A', N, N, A, N, S, U, N, VT, N, work, 64, rwork), 0);
  for (j = 0; j < N; j++)
    for (i = 0; i < N; i++) {
      complex double s = 0.0;
      for (k = 0; k < N; k++) s += U[i + k * N] * S[k] * VT[k + j * N];
      CHECK_CLOSE_C(s, A0[i + j * N], 1e-10);
    }
}

static void
test_zgels_consistent_system(void) {
  tu_rng r;
  enum { M = 6, N = 3 };
  complex double A[M * N], A0[M * N], xtrue[N], b[M], work[256];
  int i, j;
  tu_rng_seed(&r, 44);
  fill_cnormal(&r, A0, M * N);
  fill_cnormal(&r, xtrue, N);
  for (i = 0; i < M; i++) {
    b[i] = 0.0;
    for (j = 0; j < N; j++) b[i] += A0[i + j * M] * xtrue[j];
  }
  memcpy(A, A0, sizeof(A));
  CHECK_EQ_INT(my_zgels('N', M, N, 1, A, M, b, M, work, 256), 0);
  for (j = 0; j < N; j++) CHECK_CLOSE_C(b[j], xtrue[j], 1e-10);
}

static void
test_zher_rank1_update(void) {
  enum { N = 3 };
  complex double x[N] = {1.0 + 1.0 * _Complex_I, -2.0, 0.5 * _Complex_I};
  complex double A[N * N];
  int i, j;
  memset(A, 0, sizeof(A));
  my_zher('U', N, 2.0, x, 1, A, N);
  /* upper triangle (incl. diagonal) = 2 x x^H */
  for (j = 0; j < N; j++)
    for (i = 0; i <= j; i++) CHECK_CLOSE_C(A[i + j * N], 2.0 * x[i] * conj(x[j]), 1e-14);
}

SC_TEST_LIST = {
  SC_TEST(test_dcopy_unit_and_strided),
  SC_TEST(test_dscal_and_inc),
  SC_TEST(test_ddot_nrm2_asum),
  SC_TEST(test_daxpy_variants),
  SC_TEST(test_idamax_is_one_based),
  SC_TEST(test_idamin_is_one_based),
  SC_TEST(test_float_level1),
  SC_TEST(test_dgemm_transposes),
  SC_TEST(test_dgemv_n_and_t),
  SC_TEST(test_cholesky_solve),
  SC_TEST(test_cholesky_rejects_indefinite),
  SC_TEST(test_dgels_least_squares),
  SC_TEST(test_dgesvd_reconstructs),
  SC_TEST(test_qr_factorisation),
  SC_TEST(test_dtrtrs_upper),
  SC_TEST(test_dsyevx_eigenvalues),
  SC_TEST(test_complex_level1),
  SC_TEST(test_zgemm_conjugate_transpose),
  SC_TEST(test_zgesvd_singular_values),
  SC_TEST(test_zgels_consistent_system),
  SC_TEST(test_zher_rank1_update),
  SC_TEST_END
};

SC_TEST_MAIN()
