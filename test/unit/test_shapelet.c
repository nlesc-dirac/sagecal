/*
 * test_shapelet.c - shapelet source model in the uv plane, src/lib/Radio/shapelet.c
 *
 * Properties that hold for any scale convention:
 *  - linear in the mode coefficients
 *  - a real image has a Hermitian transform: V(-u,-v) = conj(V(u,v))
 *  - the lowest mode is a circular Gaussian, so it does not depend on the
 *    position angle and only on |uv|
 *  - shapelet_contrib_vector (per-correlation complex modes) equals
 *    shapelet_contrib when all four correlations use the same real modes
 * Not covered: consistency with the image-domain basis of shapelet_modes(),
 * whose output layout/scale did not match its documentation.
 */
#include <Dirac_radio.h>

#include "sc_test.h"
#include "test_util.h"

static exinfo_shapelet
make_ex(int n0, double beta, double *modes) {
  exinfo_shapelet e;
  memset(&e, 0, sizeof(e));
  e.n0 = n0;
  e.beta = beta;
  e.modes = modes;
  e.eX = e.eY = 1.0;
  e.eP = 0.0;
  e.cxi = e.cphi = 1.0;
  e.use_projection = 0;
  return e;
}

static void
test_shapelet_linear_in_modes(void) {
  enum { n0 = 4, M = n0 * n0 };
  double a[M], b[M], ab[M];
  tu_rng r;
  int k, q;
  tu_rng_seed(&r, 1);
  tu_fill_normal(&r, a, M);
  tu_fill_normal(&r, b, M);
  for (k = 0; k < M; k++) ab[k] = 2.0 * a[k] - 0.5 * b[k];
  exinfo_shapelet ea = make_ex(n0, 0.02, a), eb = make_ex(n0, 0.02, b), eab = make_ex(n0, 0.02, ab);
  for (q = 0; q < 50; q++) {
    double u = tu_uniform_range(&r, -150, 150), v = tu_uniform_range(&r, -150, 150);
    complex double Va = shapelet_contrib(&ea, u, v, 0), Vb = shapelet_contrib(&eb, u, v, 0);
    CHECK_CLOSE_C(shapelet_contrib(&eab, u, v, 0), 2.0 * Va - 0.5 * Vb, 1e-12);
  }
}

static void
test_shapelet_hermitian(void) {
  enum { n0 = 5, M = n0 * n0 };
  double a[M];
  tu_rng r;
  int q;
  tu_rng_seed(&r, 2);
  tu_fill_normal(&r, a, M);
  exinfo_shapelet e = make_ex(n0, 0.015, a);
  e.eX = 1.3;
  e.eY = 0.8;
  e.eP = 0.4;
  for (q = 0; q < 50; q++) {
    double u = tu_uniform_range(&r, -200, 200), v = tu_uniform_range(&r, -200, 200);
    CHECK_CLOSE_C(shapelet_contrib(&e, -u, -v, 0), conj(shapelet_contrib(&e, u, v, 0)), 1e-12);
  }
}

static void
test_shapelet_lowest_mode_is_circular_gaussian(void) {
  double one[1] = {1.0};
  tu_rng r;
  int q;
  tu_rng_seed(&r, 3);
  exinfo_shapelet e0 = make_ex(1, 0.02, one), e1 = make_ex(1, 0.02, one);
  e1.eP = 1.1; /* rotation must not matter */
  complex double V0 = shapelet_contrib(&e0, 0, 0, 0);
  CHECK(cabs(V0) > 0);
  for (q = 0; q < 50; q++) {
    double u = tu_uniform_range(&r, -150, 150), v = tu_uniform_range(&r, -150, 150);
    double rho = sqrt(u * u + v * v), phi = tu_uniform_range(&r, 0, 2 * M_PI);
    complex double V = shapelet_contrib(&e0, u, v, 0);
    CHECK(fabs(cimag(V)) < 1e-14);
    CHECK_CLOSE_C(shapelet_contrib(&e1, u, v, 0), V, 1e-12);
    /* same |uv| in another direction gives the same value */
    CHECK_CLOSE_C(shapelet_contrib(&e0, rho * cos(phi), rho * sin(phi), 0), V, 1e-12);
    /* Gaussian in |uv|: log V is linear in rho^2 */
    double rho2 = 0.5 * rho;
    complex double Vh = shapelet_contrib(&e0, rho2, 0, 0);
    CHECK_CLOSE_RTOL(log(creal(V) / creal(V0)), 4.0 * log(creal(Vh) / creal(V0)), 1e-12, 1e-9);
  }
}

static void
test_shapelet_vector_matches_scalar(void) {
  enum { n0 = 4, M = n0 * n0 };
  double a[M];
  complex double modes4[4 * M], coh[4];
  tu_rng r;
  int k, q;
  tu_rng_seed(&r, 4);
  tu_fill_normal(&r, a, M);
  for (k = 0; k < M; k++) modes4[4 * k] = modes4[4 * k + 1] = modes4[4 * k + 2] = modes4[4 * k + 3] = a[k];
  exinfo_shapelet e = make_ex(n0, 0.02, a);
  for (q = 0; q < 30; q++) {
    double u = tu_uniform_range(&r, -150, 150), v = tu_uniform_range(&r, -150, 150);
    complex double S = shapelet_contrib(&e, u, v, 0);
    shapelet_contrib_vector(modes4, n0, 0.02, u, v, 0, coh);
    for (k = 0; k < 4; k++) CHECK_CLOSE_C(coh[k], S, 1e-12);
  }
}

SC_TEST_LIST = {
  SC_TEST(test_shapelet_linear_in_modes),
  SC_TEST(test_shapelet_hermitian),
  SC_TEST(test_shapelet_lowest_mode_is_circular_gaussian),
  SC_TEST(test_shapelet_vector_matches_scalar),
  SC_TEST_END
};

SC_TEST_MAIN()
