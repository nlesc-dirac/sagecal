/*
 * test_fista.c - proximal solvers, src/lib/Dirac/fista.c
 *
 * update_spatialreg_fista minimises (Dirac.h)
 *   sum_k ||Zbar_k - Z Phi_k||^2 + lambda||Z||^2 + mu||Z||_1
 * given Phikk = sum_k Phi_k Phi_k^H + lambda I. Its gradient step uses
 *   g(Z) = Z Phikk - B,   B = sum_k Zbar_k Phi_k^H
 * and soft-thresholds real and imaginary parts separately, so the fixed point
 * solves  0 in Z Phikk - B + mu (sign(Re Z) + i sign(Im Z)).
 *   mu = 0          : Z = B Phikk^{-1}
 *   Phikk = c I     : Re/Im Z = soft(Re/Im B, mu) / c
 * The _with_diffconstraint variant adds Psi/2 + gamma/2 (Z - Z_diff).
 *
 * Shapes: Z (R x 2G), Zbar_k (R x 2), Phi_k (2G x 2), R = 2*Npoly*N.
 * Tests use G = 1 so the 2G x 2G inverse is a closed-form 2x2.
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

enum { N = 2, NPOLY = 1, G = 1, R = 2 * NPOLY * N, C = 2 * G, M = 4 };

static void
cfill(tu_rng *r, complex double *x, int n, double s) {
  int i;
  for (i = 0; i < n; i++) x[i] = s * (tu_normal(r) + _Complex_I * tu_normal(r));
}

/* B = sum_k Zbar_k Phi_k^H : R x C */
static void
rhs(const complex double *Zbar, const complex double *Phi, complex double *B) {
  int k, i, j, l;
  memset(B, 0, sizeof(complex double) * R * C);
  for (k = 0; k < M; k++)
    for (j = 0; j < C; j++)
      for (i = 0; i < R; i++)
        for (l = 0; l < 2; l++) B[i + j * R] += Zbar[k * R * 2 + i + l * R] * conj(Phi[k * C * 2 + j + l * C]);
}

/* Phikk = sum_k Phi_k Phi_k^H + lambda I */
static void
gram(const complex double *Phi, double lambda, complex double *P) {
  int k, i, j, l;
  memset(P, 0, sizeof(complex double) * C * C);
  for (k = 0; k < M; k++)
    for (j = 0; j < C; j++)
      for (i = 0; i < C; i++)
        for (l = 0; l < 2; l++) P[i + j * C] += Phi[k * C * 2 + i + l * C] * conj(Phi[k * C * 2 + j + l * C]);
  for (i = 0; i < C; i++) P[i + i * C] += lambda;
}

/* X = B A^{-1}, A 2x2 column major */
static void
solve_right(const complex double *B, const complex double *A, complex double *X) {
  complex double det = A[0] * A[3] - A[2] * A[1];
  complex double Ai[4] = {A[3] / det, -A[1] / det, -A[2] / det, A[0] / det};
  int i;
  for (i = 0; i < R; i++) {
    X[i] = B[i] * Ai[0] + B[i + R] * Ai[1];
    X[i + R] = B[i] * Ai[2] + B[i + R] * Ai[3];
  }
}

static double
soft(double x, double t) {
  return x > t ? x - t : (x < -t ? x + t : 0.0);
}

static void
test_fista_no_l1_is_least_squares(void) {
  complex double Zbar[M * R * 2], Phi[M * C * 2], Phikk[C * C], B[R * C], Z[R * C], Zref[R * C];
  tu_rng r;
  int i;
  tu_rng_seed(&r, 1);
  cfill(&r, Zbar, M * R * 2, 1.0);
  cfill(&r, Phi, M * C * 2, 1.0);
  gram(Phi, 5.0, Phikk);
  rhs(Zbar, Phi, B);
  solve_right(B, Phikk, Zref);
  update_spatialreg_fista(Z, Zbar, Phikk, Phi, N, M, NPOLY, G, 0.0, 3000);
  for (i = 0; i < R * C; i++) CHECK_CLOSE_C(Z[i], Zref[i], 1e-8);
}

static void
test_fista_l1_soft_thresholds(void) {
  /* Phi_k = a_k I so Phikk = (sum a_k^2 + lambda) I = c I */
  complex double Zbar[M * R * 2], Phi[M * C * 2], Phikk[C * C], B[R * C], Z[R * C];
  double a[M] = {1.0, 2.0, 1.5, 0.5}, lambda = 3.0, c = lambda, mu = 1.2;
  tu_rng r;
  int k, i;
  tu_rng_seed(&r, 2);
  cfill(&r, Zbar, M * R * 2, 1.0);
  memset(Phi, 0, sizeof(Phi));
  for (k = 0; k < M; k++) {
    Phi[k * C * 2 + 0] = a[k];
    Phi[k * C * 2 + 3] = a[k];
    c += a[k] * a[k];
  }
  gram(Phi, lambda, Phikk);
  rhs(Zbar, Phi, B);
  update_spatialreg_fista(Z, Zbar, Phikk, Phi, N, M, NPOLY, G, mu, 3000);
  int zeros = 0;
  for (i = 0; i < R * C; i++) {
    complex double want = (soft(creal(B[i]), mu) + _Complex_I * soft(cimag(B[i]), mu)) / c;
    CHECK_CLOSE_C(Z[i], want, 1e-8);
    zeros += (creal(want) == 0.0) + (cimag(want) == 0.0);
  }
  CHECK(zeros > 0); /* the threshold actually did something */
}

static void
test_fista_diffconstraint_no_l1(void) {
  complex double Zbar[M * R * 2], Phi[M * C * 2], Phikk[C * C], B[R * C], Z[R * C], Zref[R * C];
  complex double Zd[R * C], Psi[R * C], A[C * C], rhsv[R * C];
  double gamma = 4.0;
  tu_rng r;
  int i;
  tu_rng_seed(&r, 3);
  cfill(&r, Zbar, M * R * 2, 1.0);
  cfill(&r, Phi, M * C * 2, 1.0);
  cfill(&r, Zd, R * C, 1.0);
  cfill(&r, Psi, R * C, 0.5);
  gram(Phi, 5.0, Phikk);
  rhs(Zbar, Phi, B);
  /* Z (Phikk + gamma/2 I) = B - Psi/2 + gamma/2 Zd */
  memcpy(A, Phikk, sizeof(A));
  A[0] += 0.5 * gamma;
  A[3] += 0.5 * gamma;
  for (i = 0; i < R * C; i++) rhsv[i] = B[i] - 0.5 * Psi[i] + 0.5 * gamma * Zd[i];
  solve_right(rhsv, A, Zref);
  update_spatialreg_fista_with_diffconstraint(Z, Zbar, Phikk, Phi, Zd, Psi, N, M, NPOLY, G, 0.0, gamma, 3000);
  for (i = 0; i < R * C; i++) CHECK_CLOSE_C(Z[i], Zref[i], 1e-8);
}

/* ----------------------------------------------------- accel_proj_grad */

typedef struct {
  double target[5];
  double domain_max; /* gradient is NaN above this (e.g. log/sqrt domain) */
} quad_data_t;

static double
quad_cost(double *p, int m, void *adata) {
  quad_data_t *d = (quad_data_t *)adata;
  double f = 0.0;
  int i;
  for (i = 0; i < m; i++) f += (i + 1.0) * (p[i] - d->target[i]) * (p[i] - d->target[i]);
  return f;
}

static void
quad_grad(double *p, double *g, int m, void *adata) {
  quad_data_t *d = (quad_data_t *)adata;
  int i;
  for (i = 0; i < m; i++) g[i] = (p[i] > d->domain_max) ? NAN : 2.0 * (i + 1.0) * (p[i] - d->target[i]);
}

static void
test_accel_proj_grad_quadratic(void) {
  quad_data_t d = {{1.0, -2.0, 0.5, 3.0, 0.0}, INFINITY};
  double p[5] = {0, 0, 0, 0, 0};
  accel_proj_grad(quad_cost, quad_grad, p, 5, 500, &d);
  CHECK_ARRAY_CLOSE(p, d.target, 5, 1e-6, 0.0);
}

/* the initial step-size probe moves x by 0.1, 0.01, 0.001; the gradient is
   undefined 0.05 above the start, so the probe must back off to a finite one */
static void
test_accel_proj_grad_backs_off_from_nan_gradient(void) {
  quad_data_t d = {{0.2, 0.4, 0.6, 0.8, 0.9}, 1.05};
  double p[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
  int i;
  accel_proj_grad(quad_cost, quad_grad, p, 5, 500, &d);
  for (i = 0; i < 5; i++) CHECK(isfinite(p[i]));
  CHECK_ARRAY_CLOSE(p, d.target, 5, 1e-6, 0.0);
}

SC_TEST_LIST = {
  SC_TEST(test_fista_no_l1_is_least_squares),
  SC_TEST(test_fista_l1_soft_thresholds),
  SC_TEST(test_fista_diffconstraint_no_l1),
  SC_TEST(test_accel_proj_grad_quadratic),
  SC_TEST(test_accel_proj_grad_backs_off_from_nan_gradient),
  SC_TEST_END
};

SC_TEST_MAIN()
