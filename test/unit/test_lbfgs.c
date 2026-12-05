/*
 * test_lbfgs.c - general-purpose optimisers, src/lib/Dirac/lbfgs.c and lbfgsb.c
 * (CPU API only: in CUDA builds lbfgs_fit has a different signature).
 *
 * Problems:
 *  - extended Rosenbrock, minimum at all ones (as in test/Dirac/demo.c)
 *  - the same with a box that excludes the optimum: x_{2i} <= 0.5 gives
 *    x_{2i} = 0.5, x_{2i+1} = 0.25
 *  - minibatch (stochastic) mode over pairs of terms
 * The active-bound tests failed before the get_cauchy_point fix in lbfgsb.c
 * (a variable sitting at a bound was never released again).
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

typedef struct {
  double alpha;
  persistent_data_t *pt; /* NULL in full-batch mode */
  int ncost, ngrad;
} rb_data_t;

static void
term_range(rb_data_t *d, int m, int *lo, int *hi) {
  if (d->pt) {
    *lo = d->pt->offset;
    *hi = d->pt->offset + d->pt->nlen;
  } else {
    *lo = 0;
    *hi = m / 2;
  }
}

static double
rosenbrock(double *p, int m, void *adata) {
  rb_data_t *d = (rb_data_t *)adata;
  int i, lo, hi;
  double f = 0.0;
  d->ncost++;
  term_range(d, m, &lo, &hi);
  for (i = lo; i < hi; i++) {
    double a = p[2 * i + 1] - p[2 * i] * p[2 * i], b = 1.0 - p[2 * i];
    f += d->alpha * a * a + b * b;
  }
  return f;
}

static void
rosenbrock_grad(double *p, double *g, int m, void *adata) {
  rb_data_t *d = (rb_data_t *)adata;
  int i, lo, hi;
  d->ngrad++;
  term_range(d, m, &lo, &hi);
  memset(g, 0, sizeof(double) * m);
  for (i = lo; i < hi; i++) {
    double a = p[2 * i + 1] - p[2 * i] * p[2 * i];
    g[2 * i] = -4.0 * d->alpha * p[2 * i] * a - 2.0 * (1.0 - p[2 * i]);
    g[2 * i + 1] = 2.0 * d->alpha * a;
  }
}

static void
fill(double *p, int m, double v) {
  int i;
  for (i = 0; i < m; i++) p[i] = v;
}

static void
test_rosenbrock_gradient_is_correct(void) {
  /* sanity check of the test problem itself */
  enum { m = 10 };
  rb_data_t d = {100.0, NULL, 0, 0};
  double p[m];
  tu_rng r;
  tu_rng_seed(&r, 1);
  tu_fill_uniform(&r, p, m, -1.5, 1.5);
  CHECK(tu_gradient_error(rosenbrock, rosenbrock_grad, p, m, &d, 1e-6) < 1e-6);
}

static void
test_lbfgs_rosenbrock(void) {
  enum { m = 20 };
  rb_data_t d = {100.0, NULL, 0, 0};
  double p[m], ones[m];
  fill(p, m, -1.0);
  fill(ones, m, 1.0);
  lbfgs_fit(rosenbrock, rosenbrock_grad, p, m, 200, 7, &d, NULL);
  CHECK_ARRAY_CLOSE(p, ones, m, 1e-4, 0.0);
  CHECK(rosenbrock(p, m, &d) < 1e-8);
}

static void
test_lbfgs_respects_itmax_and_improves(void) {
  enum { m = 20 };
  rb_data_t d = {100.0, NULL, 0, 0};
  double p[m];
  fill(p, m, -1.0);
  double f0 = rosenbrock(p, m, &d);
  d.ncost = d.ngrad = 0;
  lbfgs_fit(rosenbrock, rosenbrock_grad, p, m, 3, 5, &d, NULL);
  CHECK(rosenbrock(p, m, &d) < f0);
  /* 3 iterations: a handful of gradient evaluations, not hundreds */
  CHECK(d.ngrad <= 3 * 5);
}

static void
test_lbfgsb_rosenbrock_inactive_bounds(void) {
  enum { m = 20 };
  rb_data_t d = {100.0, NULL, 0, 0};
  double p[m], lo[m], hi[m], ones[m];
  fill(p, m, -1.0);
  fill(lo, m, -2.0);
  fill(hi, m, 2.0);
  fill(ones, m, 1.0);
  lbfgsb_fit(rosenbrock, rosenbrock_grad, p, lo, hi, m, 300, 7, &d, NULL);
  CHECK_ARRAY_CLOSE(p, ones, m, 1e-4, 0.0);
}

static void
test_lbfgsb_active_upper_bound(void) {
  enum { m = 20 };
  rb_data_t d = {100.0, NULL, 0, 0};
  double p[m], lo[m], hi[m];
  int i;
  fill(p, m, -1.0);
  fill(lo, m, -2.0);
  fill(hi, m, 0.5);
  lbfgsb_fit(rosenbrock, rosenbrock_grad, p, lo, hi, m, 300, 7, &d, NULL);
  for (i = 0; i < m; i++) {
    CHECK(p[i] >= lo[i] - 1e-12 && p[i] <= hi[i] + 1e-12);
    CHECK_CLOSE(p[i], (i % 2 == 0) ? 0.5 : 0.25, 1e-5);
  }
}

static void
test_lbfgsb_start_outside_box_is_projected(void) {
  enum { m = 4 };
  rb_data_t d = {100.0, NULL, 0, 0};
  double p[m] = {5.0, -5.0, 5.0, -5.0}, lo[m], hi[m];
  int i;
  fill(lo, m, -2.0);
  fill(hi, m, 2.0);
  lbfgsb_fit(rosenbrock, rosenbrock_grad, p, lo, hi, m, 300, 5, &d, NULL);
  for (i = 0; i < m; i++) {
    CHECK(p[i] >= -2.0 - 1e-12 && p[i] <= 2.0 + 1e-12);
    CHECK_CLOSE(p[i], 1.0, 1e-4);
  }
}

/* Stochastic LBFGS over 4 minibatches that touch disjoint variables.
   Regression: once a minibatch converged to machine precision, a step could
   round to zero and store a curvature pair s=y=0 (rho=inf). Its NaN scaling
   then blocked every later minibatch, which never moved again. Whether that
   happened depended on rounding (BLAS vendor, tiny changes of the start), so
   several starting points are tried; offsets 1e-12 and 1e-6 hit it here. */
static void
test_lbfgs_minibatch_converges(void) {
  enum { m = 40, Nmb = 4, Nepoch = 30 };
  static const double offsets[] = {0.0, 1e-12, 1e-6};
  int k, e, b, i;
  for (k = 0; k < 3; k++) {
    rb_data_t d = {100.0, NULL, 0, 0};
    persistent_data_t pt;
    double p[m];
    fill(p, m, -1.0);
    p[0] += offsets[k];
    double f0 = rosenbrock(p, m, &d);
    lbfgs_persist_init(&pt, Nmb, m, m / 2, 5, 2);
    if (k == 0) {
      /* the minibatches partition the m/2 terms */
      int total = 0;
      for (b = 0; b < Nmb; b++) {
        CHECK_EQ_INT(pt.offsets[b], total);
        total += pt.lengths[b];
      }
      CHECK_EQ_INT(total, m / 2);
    }
    d.pt = &pt;
    for (e = 0; e < Nepoch; e++)
      for (b = 0; b < Nmb; b++) {
        pt.offset = pt.offsets[b];
        pt.nlen = pt.lengths[b];
        lbfgs_fit(rosenbrock, rosenbrock_grad, p, m, 100, 5, &d, &pt);
      }
    lbfgs_persist_clear(&pt);
    d.pt = NULL;
    double f = rosenbrock(p, m, &d), worst = 0.0;
    for (i = 0; i < m; i++) worst = fmax(worst, fabs(p[i] - 1.0));
    fprintf(stderr, "  start offset %g: f/f0=%.2e max|p-1|=%.2e\n", offsets[k], f / f0, worst);
    /* every minibatch made progress (a stuck one leaves f/f0 >= 0.25) */
    CHECK(f < 1e-6 * f0);
    CHECK(worst < 0.05);
  }
}

static void
test_lbfgsb_minibatch_with_bounds(void) {
  enum { m = 40, Nmb = 4, Nepoch = 30 };
  rb_data_t d = {100.0, NULL, 0, 0};
  persistent_data_t pt;
  double p[m], lo[m], hi[m];
  int e, b, i;
  fill(p, m, -1.0);
  fill(lo, m, -2.0);
  fill(hi, m, 0.5);
  lbfgsb_persist_init(&pt, Nmb, m, m / 2, 5, 2);
  d.pt = &pt;
  for (e = 0; e < Nepoch; e++)
    for (b = 0; b < Nmb; b++) {
      pt.offset = pt.offsets[b];
      pt.nlen = pt.lengths[b];
      lbfgsb_fit(rosenbrock, rosenbrock_grad, p, lo, hi, m, 20, 5, &d, &pt);
    }
  lbfgsb_persist_clear(&pt);
  for (i = 0; i < m; i++) {
    CHECK(p[i] <= 0.5 + 1e-12);
    CHECK_CLOSE(p[i], (i % 2 == 0) ? 0.5 : 0.25, 1e-3);
  }
}

SC_TEST_LIST = {
  SC_TEST(test_rosenbrock_gradient_is_correct),
  SC_TEST(test_lbfgs_rosenbrock),
  SC_TEST(test_lbfgs_respects_itmax_and_improves),
  SC_TEST(test_lbfgsb_rosenbrock_inactive_bounds),
  SC_TEST(test_lbfgsb_active_upper_bound),
  SC_TEST(test_lbfgsb_start_outside_box_is_projected),
  SC_TEST(test_lbfgs_minibatch_converges),
  SC_TEST(test_lbfgsb_minibatch_with_bounds),
  SC_TEST_END
};

SC_TEST_MAIN()
