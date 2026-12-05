/*
 * test_manifold.c - unitary-ambiguity handling, src/lib/Dirac/manifold_average.c
 *
 * A set of N station Jones matrices is only determined up to a common 2x2
 * unitary U on the right: J -> J U. These routines align solutions:
 *   project_procrustes(N, J, J1): J1 <- J1 U, U = argmin ||J - J1 U||
 *   calculate_manifold_average:   each Y_f <- Y_f U_f, aligned to a common mean
 *   calculate_manifold_average_projectback: each Y_f <- mean U_f
 *
 * "8N format": per station 8 doubles = J00, J01, J10, J11 (re,im), see test_util.h
 * "2-col format": 2N x 2 complex column major, rows 2s,2s+1 = station s
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

/* random 2x2 unitary, row major: U = e^{i phi} [a -conj(b); b conj(a)] */
static void
random_unitary(tu_rng *r, complex double U[4]) {
  double x[4], n;
  int i;
  for (i = 0; i < 4; i++) x[i] = tu_normal(r);
  n = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  complex double a = (x[0] + _Complex_I * x[1]) / n, b = (x[2] + _Complex_I * x[3]) / n;
  complex double ph = cexp(_Complex_I * tu_uniform_range(r, 0, 2 * M_PI));
  U[0] = ph * a;
  U[1] = -ph * conj(b);
  U[2] = ph * b;
  U[3] = ph * conj(a);
}

/* p (8N format) <- p * U, U row major */
static void
right_multiply(double *p, int N, const complex double U[4]) {
  int s;
  for (s = 0; s < N; s++) {
    complex double J[4], K[4];
    tu_jones_get(p, s, J);
    K[0] = J[0] * U[0] + J[1] * U[2];
    K[1] = J[0] * U[1] + J[1] * U[3];
    K[2] = J[2] * U[0] + J[3] * U[2];
    K[3] = J[2] * U[1] + J[3] * U[3];
    tu_jones_set(p, s, K);
  }
}

/* G = J J^H (2N x 2N), invariant under J -> J U */
static void
gram_outer(const double *p, int N, complex double *G) {
  int a, b, s, t;
  for (s = 0; s < N; s++)
    for (t = 0; t < N; t++) {
      complex double Js[4], Jt[4];
      tu_jones_get(p, s, Js);
      tu_jones_get(p, t, Jt);
      for (a = 0; a < 2; a++)
        for (b = 0; b < 2; b++)
          G[(2 * s + a) + (2 * t + b) * 2 * N] =
            Js[2 * a] * conj(Jt[2 * b]) + Js[2 * a + 1] * conj(Jt[2 * b + 1]);
    }
}

static void
check_same_gram(const double *p, const double *q, int N, double tol) {
  complex double *G1 = tu_calloc((size_t)4 * N * N, sizeof(complex double));
  complex double *G2 = tu_calloc((size_t)4 * N * N, sizeof(complex double));
  int i;
  gram_outer(p, N, G1);
  gram_outer(q, N, G2);
  for (i = 0; i < 4 * N * N; i++) CHECK_CLOSE_C(G1[i], G2[i], tol);
  free(G1);
  free(G2);
}

static double
dist(const double *a, const double *b, int n) {
  double s = 0.0;
  int i;
  for (i = 0; i < n; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
  return sqrt(s);
}

/* ----------------------------------------------------- format conversion */

static void
test_copy_1col_2col_roundtrip(void) {
  enum { N = 3 };
  double x[8 * N], y[8 * N], x2[8 * N];
  complex double *Y = (complex double *)y;
  tu_rng r;
  int s;
  tu_rng_seed(&r, 1);
  tu_fill_normal(&r, x, 8 * N);
  copy_1col_2col(N, x, y);
  for (s = 0; s < N; s++) {
    complex double J[4];
    tu_jones_get(x, s, J);
    CHECK_CLOSE_C(Y[2 * s], J[0], 0.0);         /* (2s,0)   = J00 */
    CHECK_CLOSE_C(Y[2 * s + 1], J[2], 0.0);     /* (2s+1,0) = J10 */
    CHECK_CLOSE_C(Y[2 * N + 2 * s], J[1], 0.0); /* (2s,1)   = J01 */
    CHECK_CLOSE_C(Y[2 * N + 2 * s + 1], J[3], 0.0);
  }
  copy_2col_1col(N, y, x2);
  CHECK_ARRAY_CLOSE(x2, x, 8 * N, 0.0, 0.0);
}

/* ---------------------------------------------------- project_procrustes */

static void
test_procrustes_removes_known_unitary(void) {
  enum { N = 6 };
  double J[8 * N], J1[8 * N];
  complex double U[4];
  tu_rng r;
  int trial;
  tu_rng_seed(&r, 2);
  for (trial = 0; trial < 20; trial++) {
    tu_random_jones(&r, J, N, 0.5);
    memcpy(J1, J, sizeof(J));
    random_unitary(&r, U);
    right_multiply(J1, N, U);
    project_procrustes(N, J, J1);
    CHECK_ARRAY_CLOSE(J1, J, 8 * N, 1e-12, 1e-12);
  }
}

static void
test_procrustes_unrelated_is_optimal_unitary(void) {
  enum { N = 4 };
  double J[8 * N], J1[8 * N], J1orig[8 * N], Jt[8 * N];
  complex double U[4];
  tu_rng r;
  int k;
  tu_rng_seed(&r, 3);
  tu_random_jones(&r, J, N, 1.0);
  tu_random_jones(&r, J1orig, N, 1.0);
  memcpy(J1, J1orig, sizeof(J1));
  project_procrustes(N, J, J1);
  /* result is J1orig times a unitary */
  check_same_gram(J1, J1orig, N, 1e-12);
  /* and no random unitary does better */
  double best = dist(J, J1, 8 * N);
  for (k = 0; k < 200; k++) {
    memcpy(Jt, J1orig, sizeof(Jt));
    random_unitary(&r, U);
    right_multiply(Jt, N, U);
    CHECK(dist(J, Jt, 8 * N) >= best - 1e-12);
  }
}

static void
test_procrustes_block_matches_8n_version(void) {
  enum { N = 3 };
  double J[8 * N], J1[8 * N], X[8 * N], Y[8 * N], back[8 * N];
  tu_rng r;
  tu_rng_seed(&r, 4);
  tu_random_jones(&r, J, N, 1.0);
  tu_random_jones(&r, J1, N, 1.0);
  copy_1col_2col(N, J, X);
  copy_1col_2col(N, J1, Y);
  project_procrustes(N, J, J1);
  project_procrustes_block(N, (complex double *)X, (complex double *)Y);
  copy_2col_1col(N, Y, back);
  CHECK_ARRAY_CLOSE(back, J1, 8 * N, 1e-12, 1e-12);
}

/* -------------------------------------------------------- manifold average
 * Y layout: Y[f*8N*M + m*8N + (8N format)] */

static void
make_rotated_copies(tu_rng *r, double *Y, double *Jtrue, int N, int M, int Nf) {
  int f, m;
  complex double U[4];
  for (m = 0; m < M; m++) tu_random_jones(r, &Jtrue[8 * N * m], N, 0.6);
  for (f = 0; f < Nf; f++)
    for (m = 0; m < M; m++) {
      double *blk = &Y[f * 8 * N * M + m * 8 * N];
      memcpy(blk, &Jtrue[8 * N * m], sizeof(double) * 8 * N);
      random_unitary(r, U);
      right_multiply(blk, N, U);
    }
}

static void
test_manifold_average_aligns_rotated_copies(void) {
  enum { N = 4, M = 3, Nf = 5, L = 8 * N * M * Nf };
  double Y[L], Y0[L], Jtrue[8 * N * M];
  tu_rng r;
  int f, m, Nt;
  tu_rng_seed(&r, 5);
  make_rotated_copies(&r, Y0, Jtrue, N, M, Nf);
  for (Nt = 1; Nt <= 4; Nt++) {
    memcpy(Y, Y0, sizeof(Y));
    calculate_manifold_average(N, M, Nf, Y, 10, 0, Nt);
    for (m = 0; m < M; m++)
      for (f = 0; f < Nf; f++) {
        double *blk = &Y[f * 8 * N * M + m * 8 * N];
        /* all frequencies now identical ... */
        CHECK_ARRAY_CLOSE(blk, &Y[m * 8 * N], 8 * N, 1e-10, 1e-10);
        /* ... and each is still its input times a unitary */
        check_same_gram(blk, &Y0[f * 8 * N * M + m * 8 * N], N, 1e-10);
      }
  }
}

static void
test_manifold_average_noisy_input_only_rotates(void) {
  enum { N = 3, M = 2, Nf = 4, L = 8 * N * M * Nf };
  double Y[L], Y0[L], Y1[L], Jtrue[8 * N * M];
  tu_rng r;
  int i, f, m;
  tu_rng_seed(&r, 6);
  make_rotated_copies(&r, Y0, Jtrue, N, M, Nf);
  for (i = 0; i < L; i++) Y0[i] += 0.05 * tu_normal(&r);
  memcpy(Y, Y0, sizeof(Y));
  calculate_manifold_average(N, M, Nf, Y, 20, 0, 1);
  for (f = 0; f < Nf; f++)
    for (m = 0; m < M; m++)
      check_same_gram(&Y[f * 8 * N * M + m * 8 * N], &Y0[f * 8 * N * M + m * 8 * N], N, 1e-10);
  /* results do not depend on the thread count */
  memcpy(Y1, Y0, sizeof(Y1));
  calculate_manifold_average(N, M, Nf, Y1, 20, 0, 2);
  CHECK_ARRAY_CLOSE(Y1, Y, L, 1e-13, 1e-13);
}

static void
test_manifold_average_projectback(void) {
  enum { N = 3, M = 2, Nf = 4, L = 8 * N * M * Nf };
  double Y[L], Y0[L], Jtrue[8 * N * M];
  tu_rng r;
  int i, f, m;
  tu_rng_seed(&r, 7);
  /* consistent input: projecting the mean back reproduces the input */
  make_rotated_copies(&r, Y0, Jtrue, N, M, Nf);
  memcpy(Y, Y0, sizeof(Y));
  calculate_manifold_average_projectback(N, M, Nf, Y, 10, 0, 2);
  CHECK_ARRAY_CLOSE(Y, Y0, L, 1e-10, 1e-10);

  /* noisy input: every output is the same mean times a unitary,
     so Y_f Y_f^H is identical for all f */
  for (i = 0; i < L; i++) Y0[i] += 0.05 * tu_normal(&r);
  memcpy(Y, Y0, sizeof(Y));
  calculate_manifold_average_projectback(N, M, Nf, Y, 10, 0, 1);
  for (m = 0; m < M; m++)
    for (f = 1; f < Nf; f++) check_same_gram(&Y[f * 8 * N * M + m * 8 * N], &Y[m * 8 * N], N, 1e-10);
}

SC_TEST_LIST = {
  SC_TEST(test_copy_1col_2col_roundtrip),
  SC_TEST(test_procrustes_removes_known_unitary),
  SC_TEST(test_procrustes_unrelated_is_optimal_unitary),
  SC_TEST(test_procrustes_block_matches_8n_version),
  SC_TEST(test_manifold_average_aligns_rotated_copies),
  SC_TEST(test_manifold_average_noisy_input_only_rotates),
  SC_TEST(test_manifold_average_projectback),
  SC_TEST_END
};

SC_TEST_MAIN()
