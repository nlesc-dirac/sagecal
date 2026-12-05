/*
 * test_harness.c - Phase 0 smoke test.
 *
 * Checks that the test helpers behave, and that a test executable can
 * include Dirac.h and link against libdirac + BLAS/LAPACK.
 * Real coverage of library code starts in Phase 1.
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

/* --------------------------------------------------------- helper tests */

static void
test_rng_is_deterministic(void) {
  tu_rng a, b;
  int i;
  tu_rng_seed(&a, 42);
  tu_rng_seed(&b, 42);
  for (i = 0; i < 100; i++) CHECK(tu_rng_next(&a) == tu_rng_next(&b));

  tu_rng_seed(&b, 43);
  CHECK(tu_rng_next(&a) != tu_rng_next(&b));
}

static void
test_rng_uniform_and_normal_moments(void) {
  tu_rng r;
  const int n = 200000;
  int i;
  double su = 0.0, sn = 0.0, sn2 = 0.0, umin = 1.0, umax = 0.0;
  tu_rng_seed(&r, 1234);
  for (i = 0; i < n; i++) {
    double u = tu_uniform(&r), z = tu_normal(&r);
    su += u;
    sn += z;
    sn2 += z * z;
    if (u < umin) umin = u;
    if (u > umax) umax = u;
  }
  CHECK(umin >= 0.0 && umax < 1.0);
  CHECK_CLOSE(su / n, 0.5, 0.01);
  CHECK_CLOSE(sn / n, 0.0, 0.01);
  CHECK_CLOSE(sn2 / n, 1.0, 0.02);
}

static void
test_close_semantics(void) {
  CHECK(sc_close(1.0, 1.0, 0.0, 0.0));
  CHECK(sc_close(1.0, 1.0 + 1e-13, 1e-12, 0.0));
  CHECK(!sc_close(1.0, 1.1, 1e-12, 0.0));
  CHECK(sc_close(1e6, 1e6 + 1.0, 0.0, 1e-5));
  CHECK(!sc_close(NAN, NAN, 1.0, 1.0));
  CHECK(sc_close(INFINITY, INFINITY, 0.0, 0.0));
}

static void
test_jones_roundtrip(void) {
  tu_rng r;
  const int N = 5;
  double p[8 * 5], q[8 * 5];
  int s;
  tu_rng_seed(&r, 7);
  tu_random_jones(&r, p, N, 0.1);
  for (s = 0; s < N; s++) {
    complex double J[4];
    tu_jones_get(p, s, J);
    tu_jones_set(q, s, J);
  }
  CHECK_ARRAY_CLOSE(p, q, 8 * N, 0.0, 0.0);
}

/* quadratic f = 0.5 sum a_i x_i^2 + sum b_i x_i, gradient a_i x_i + b_i */
typedef struct {
  double a[4], b[4];
  int wrong; /* if set, return a deliberately wrong gradient */
} quad_data_t;

static double
quad_cost(double *p, int m, void *adata) {
  quad_data_t *q = (quad_data_t *)adata;
  int i;
  double f = 0.0;
  for (i = 0; i < m; i++) f += 0.5 * q->a[i] * p[i] * p[i] + q->b[i] * p[i];
  return f;
}

static void
quad_grad(double *p, double *g, int m, void *adata) {
  quad_data_t *q = (quad_data_t *)adata;
  int i;
  for (i = 0; i < m; i++) g[i] = q->a[i] * p[i] + q->b[i] + (q->wrong ? 0.5 : 0.0);
}

static void
test_gradient_checker(void) {
  quad_data_t q = {{1.0, 2.0, 3.0, 4.0}, {0.5, -1.0, 0.0, 2.0}, 0};
  double p[4] = {0.3, -0.7, 1.5, -2.0};
  double p0[4];
  memcpy(p0, p, sizeof(p));

  CHECK(tu_gradient_error(quad_cost, quad_grad, p, 4, &q, 1e-6) < 1e-7);
  CHECK_ARRAY_CLOSE(p, p0, 4, 0.0, 0.0); /* parameters restored */

  q.wrong = 1; /* the checker must catch a broken gradient */
  CHECK(tu_gradient_error(quad_cost, quad_grad, p, 4, &q, 1e-6) > 0.1);
}

/* ------------------------------------------------- link smoke tests */

static void
test_link_libdirac_blas(void) {
  tu_rng r;
  enum { N = 37 };
  double x[N], y[N], ref = 0.0;
  int i;
  tu_rng_seed(&r, 99);
  tu_fill_normal(&r, x, N);
  tu_fill_normal(&r, y, N);
  for (i = 0; i < N; i++) ref += x[i] * y[i];

  CHECK_CLOSE_RTOL(my_ddot(N, x, y), ref, 1e-12, 1e-12);
  CHECK_CLOSE_RTOL(my_dnrm2(N, x), tu_norm2(x, N), 1e-12, 1e-12);
}

static void
test_link_libdirac_dgemm(void) {
  tu_rng r;
  enum { M = 4, K = 3, NN = 5 };
  double A[M * K], B[K * NN], C[M * NN], Cref[M * NN];
  tu_rng_seed(&r, 5);
  tu_fill_normal(&r, A, M * K);
  tu_fill_normal(&r, B, K * NN);
  tu_ref_matmul(M, NN, K, A, B, Cref);
  my_dgemm('N', 'N', M, NN, K, 1.0, A, M, B, K, 0.0, C, M);
  CHECK_ARRAY_CLOSE(C, Cref, M * NN, 1e-12, 1e-12);
}

SC_TEST_LIST = {
  SC_TEST(test_rng_is_deterministic),
  SC_TEST(test_rng_uniform_and_normal_moments),
  SC_TEST(test_close_semantics),
  SC_TEST(test_jones_roundtrip),
  SC_TEST(test_gradient_checker),
  SC_TEST(test_link_libdirac_blas),
  SC_TEST(test_link_libdirac_dgemm),
  SC_TEST_END
};

SC_TEST_MAIN()
