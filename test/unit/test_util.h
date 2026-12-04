/*
 * test_util.h - shared helpers for SAGECal unit tests (header-only, C99).
 *
 *  - deterministic random numbers (splitmix64), independent of libc rand()
 *  - array helpers and naive reference implementations
 *  - random Jones matrices in SAGECal's 8N parameter layout
 *  - finite-difference gradient checker for lbfgs-style cost/grad pairs
 */
#ifndef SC_TEST_UTIL_H
#define SC_TEST_UTIL_H

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------ RNG */

typedef struct {
  uint64_t s;
} tu_rng;

static inline void
tu_rng_seed(tu_rng *r, uint64_t seed) {
  r->s = seed;
}

static inline uint64_t
tu_rng_next(tu_rng *r) {
  uint64_t z = (r->s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/* uniform in [0,1) with 53 random bits */
static inline double
tu_uniform(tu_rng *r) {
  return (double)(tu_rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* uniform in [lo,hi) */
static inline double
tu_uniform_range(tu_rng *r, double lo, double hi) {
  return lo + (hi - lo) * tu_uniform(r);
}

/* standard normal (Box-Muller, one value per call) */
static inline double
tu_normal(tu_rng *r) {
  double u1, u2;
  do {
    u1 = tu_uniform(r);
  } while (u1 <= 0.0);
  u2 = tu_uniform(r);
  return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static inline void
tu_fill_normal(tu_rng *r, double *x, int n) {
  int i;
  for (i = 0; i < n; i++) x[i] = tu_normal(r);
}

static inline void
tu_fill_uniform(tu_rng *r, double *x, int n, double lo, double hi) {
  int i;
  for (i = 0; i < n; i++) x[i] = tu_uniform_range(r, lo, hi);
}

/* --------------------------------------------------------- array helpers */

/* calloc that aborts the process on failure (tests only) */
static inline void *
tu_calloc(size_t n, size_t size) {
  void *p = calloc(n ? n : 1, size);
  if (!p) abort();
  return p;
}

static inline double
tu_max_abs_diff(const double *a, const double *b, int n) {
  int i;
  double m = 0.0;
  for (i = 0; i < n; i++) {
    double d = fabs(a[i] - b[i]);
    if (d > m || isnan(d)) m = d;
  }
  return m;
}

static inline double
tu_norm2(const double *x, int n) {
  int i;
  double s = 0.0;
  for (i = 0; i < n; i++) s += x[i] * x[i];
  return sqrt(s);
}

/* naive reference: C = A*B, column-major A (m x k), B (k x n), C (m x n) */
static inline void
tu_ref_matmul(int m, int n, int k, const double *A, const double *B, double *C) {
  int i, j, l;
  for (j = 0; j < n; j++)
    for (i = 0; i < m; i++) {
      double s = 0.0;
      for (l = 0; l < k; l++) s += A[i + l * m] * B[l + j * k];
      C[i + j * m] = s;
    }
}

/* ---------------------------------------------------------- Jones matrices
 * SAGECal stores N station Jones matrices as 8N doubles; station s uses
 *   p[8s+0..1] = J(0,0) re,im   p[8s+2..3] = J(0,1) re,im
 *   p[8s+4..5] = J(1,0) re,im   p[8s+6..7] = J(1,1) re,im
 * (see e.g. admm_solve.c, G1[k] = pm[8*sta+2k] + i*pm[8*sta+2k+1]).
 */

static inline void
tu_jones_get(const double *p, int station, complex double J[4]) {
  int k;
  for (k = 0; k < 4; k++)
    J[k] = p[8 * station + 2 * k] + _Complex_I * p[8 * station + 2 * k + 1];
}

static inline void
tu_jones_set(double *p, int station, const complex double J[4]) {
  int k;
  for (k = 0; k < 4; k++) {
    p[8 * station + 2 * k] = creal(J[k]);
    p[8 * station + 2 * k + 1] = cimag(J[k]);
  }
}

/* N random Jones matrices close to identity: J = I + scale*(complex normal) */
static inline void
tu_random_jones(tu_rng *r, double *p, int N, double scale) {
  int s, k;
  for (s = 0; s < N; s++) {
    complex double J[4];
    for (k = 0; k < 4; k++)
      J[k] = scale * (tu_normal(r) + _Complex_I * tu_normal(r));
    J[0] += 1.0;
    J[3] += 1.0;
    tu_jones_set(p, s, J);
  }
}

/* -------------------------------------------------- gradient checking
 * Signatures match lbfgs_fit() in Dirac.h:
 *   double cost(double *p, int m, void *adata)
 *   void   grad(double *p, double *g, int m, void *adata)
 * Returns the largest error over all coordinates, measured as
 *   |g_analytic - g_fd| / max(1, |g_fd|)
 * using central differences with step h (relative to max(1,|p_i|)).
 * p is restored on return.
 */
typedef double (*tu_cost_fn)(double *p, int m, void *adata);
typedef void (*tu_grad_fn)(double *p, double *g, int m, void *adata);

static inline double
tu_gradient_error(tu_cost_fn cost, tu_grad_fn grad, double *p, int m, void *adata, double h) {
  double *g = (double *)tu_calloc((size_t)m, sizeof(double));
  int i;
  double maxerr = 0.0;
  grad(p, g, m, adata);
  for (i = 0; i < m; i++) {
    double pi = p[i];
    double step = h * fmax(1.0, fabs(pi));
    p[i] = pi + step;
    double fp = cost(p, m, adata);
    p[i] = pi - step;
    double fm = cost(p, m, adata);
    p[i] = pi;
    double gfd = (fp - fm) / (2.0 * step);
    double err = fabs(g[i] - gfd) / fmax(1.0, fabs(gfd));
    if (err > maxerr || isnan(err)) maxerr = err;
  }
  free(g);
  return maxerr;
}

#endif /* SC_TEST_UTIL_H */
