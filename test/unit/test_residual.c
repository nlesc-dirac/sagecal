/*
 * test_residual.c - residuals and corrected data, src/lib/Radio/residual.c
 *
 * Data are built with an independent model:
 *   V(b) = sum_m J_{m,p} C_m(b) J_{m,q}^H
 * with C_m from precalculate_coherencies() (tested in test_predict.c) and
 * Jones matrices in the 8N layout of test_util.h, one chunk per cluster.
 *
 * Checked:
 *  - residual of a perfect model is zero
 *  - correction with cluster ccid (rho=0): x <- J_p^{-1} x J_q^{-H}
 *  - multi-channel residual/prediction with one channel == single channel
 *  - predict_visibilities_multifreq: SIMUL_ONLY / SIMUL_ADD / SIMUL_SUB (= 1,2,3;
 *    the comment in Dirac_radio.h says 0,1,2)
 *  - predict_visibilities_multifreq_withsol honours the ignore list
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_sky.h"
#include "test_util.h"

#define F0 150e6

typedef struct {
  int N, Nbase, tilesz, nb, M;
  double *u, *v, *w;
  baseline_t *barr;
  clus_source_t c[2];
  double *p; /* 8 N M */
} prob_t;

static void
make_prob(prob_t *s, tu_rng *r, int N, int tilesz) {
  int k;
  memset(s, 0, sizeof(*s));
  s->N = N;
  s->Nbase = N * (N - 1) / 2;
  s->tilesz = tilesz;
  s->nb = s->Nbase * tilesz;
  s->M = 2;
  s->u = tu_calloc(s->nb, sizeof(double));
  s->v = tu_calloc(s->nb, sizeof(double));
  s->w = tu_calloc(s->nb, sizeof(double));
  s->barr = tu_calloc(s->nb, sizeof(baseline_t));
  generate_baselines(s->Nbase, tilesz, N, s->barr, 1);
  tu_fill_uniform(r, s->u, s->nb, -1000.0 / F0, 1000.0 / F0);
  tu_fill_uniform(r, s->v, s->nb, -1000.0 / F0, 1000.0 / F0);
  tu_fill_uniform(r, s->w, s->nb, -50.0 / F0, 50.0 / F0);
  test_source_t a[2] = {{0.01, 0.0, 2.0, 0.2, 0, 0, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0},
                        {0.0, 0.02, 1.0, 0, 0.3, -0.1, F0, 0, 0, 0, STYPE_GAUSSIAN, 1e-4, 1e-4, 0}};
  test_source_t b[1] = {{-0.03, 0.01, 4.0, 0, 0, 0, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0}};
  tsky_cluster(&s->c[0], 10, 1, a, 2, F0);
  tsky_cluster(&s->c[1], 20, 1, b, 1, F0);
  for (k = 0; k < s->M; k++) s->c[k].p[0] = 8 * N * k;
  s->p = tu_calloc(8 * (size_t)N * s->M, sizeof(double));
  tu_random_jones(r, s->p, N * s->M, 0.3);
}

static void
free_prob(prob_t *s) {
  free(s->u);
  free(s->v);
  free(s->w);
  free(s->barr);
  free(s->p);
  tsky_free(s->c, s->M);
}

static void
mat_jcj(const complex double *G1, const complex double *C, const complex double *G2, complex double *V) {
  complex double T[4];
  T[0] = G1[0] * C[0] + G1[1] * C[2];
  T[1] = G1[0] * C[1] + G1[1] * C[3];
  T[2] = G1[2] * C[0] + G1[3] * C[2];
  T[3] = G1[2] * C[1] + G1[3] * C[3];
  V[0] = T[0] * conj(G2[0]) + T[1] * conj(G2[1]);
  V[1] = T[0] * conj(G2[2]) + T[1] * conj(G2[3]);
  V[2] = T[2] * conj(G2[0]) + T[3] * conj(G2[1]);
  V[3] = T[2] * conj(G2[2]) + T[3] * conj(G2[3]);
}

static void
inv2(const complex double *A, complex double *B) {
  complex double d = A[0] * A[3] - A[1] * A[2];
  B[0] = A[3] / d;
  B[1] = -A[1] / d;
  B[2] = -A[2] / d;
  B[3] = A[0] / d;
}

/* model data with gains, only clusters with use[m] */
static void
model_with_gains(prob_t *s, const int *use, double *x) {
  complex double *coh = tu_calloc(4 * (size_t)s->M * s->nb, sizeof(complex double));
  int b, m, k;
  precalculate_coherencies(s->u, s->v, s->w, coh, s->N, s->nb, s->barr, s->c, s->M, F0, 0.0, 0.0, 0.0, 0.0, 1e9, 2);
  memset(x, 0, sizeof(double) * 8 * s->nb);
  for (b = 0; b < s->nb; b++)
    for (m = 0; m < s->M; m++) {
      if (use && !use[m]) continue;
      complex double G1[4], G2[4], V[4];
      tu_jones_get(&s->p[8 * s->N * m], s->barr[b].sta1, G1);
      tu_jones_get(&s->p[8 * s->N * m], s->barr[b].sta2, G2);
      mat_jcj(G1, &coh[4 * s->M * b + 4 * m], G2, V);
      for (k = 0; k < 4; k++) {
        x[8 * b + 2 * k] += creal(V[k]);
        x[8 * b + 2 * k + 1] += cimag(V[k]);
      }
    }
  free(coh);
}

static void
test_residual_of_perfect_model_is_zero(void) {
  prob_t s;
  tu_rng r;
  int Nt;
  tu_rng_seed(&r, 1);
  make_prob(&s, &r, 6, 3);
  double *x = tu_calloc(8 * (size_t)s.nb, sizeof(double));
  double *zero = tu_calloc(8 * (size_t)s.nb, sizeof(double));
  for (Nt = 1; Nt <= 4; Nt *= 2) {
    model_with_gains(&s, NULL, x);
    calculate_residuals(s.u, s.v, s.w, s.p, x, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, F0, 0.0, 0.0, 0.0, Nt, -99999,
                        0.0);
    CHECK_ARRAY_CLOSE(x, zero, 8 * s.nb, 1e-10, 0.0);
  }
  free(x);
  free(zero);
  free_prob(&s);
}

/* data = model + E; correcting with cluster id 20 (index 1, rho=0)
   must give J_p^{-1} E J_q^{-H} */
static void
test_residual_correction_with_cluster_gains(void) {
  prob_t s;
  tu_rng r;
  int b, k;
  tu_rng_seed(&r, 2);
  make_prob(&s, &r, 5, 2);
  double *x = tu_calloc(8 * (size_t)s.nb, sizeof(double));
  double *E = tu_calloc(8 * (size_t)s.nb, sizeof(double));
  model_with_gains(&s, NULL, x);
  tu_fill_normal(&r, E, 8 * s.nb);
  for (k = 0; k < 8 * s.nb; k++) x[k] += E[k];
  calculate_residuals(s.u, s.v, s.w, s.p, x, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, F0, 0.0, 0.0, 0.0, 2, 20, 0.0);
  for (b = 0; b < s.nb; b++) {
    complex double G1[4], G2[4], I1[4], I2[4], Eb[4], V[4];
    tu_jones_get(&s.p[8 * s.N * 1], s.barr[b].sta1, G1);
    tu_jones_get(&s.p[8 * s.N * 1], s.barr[b].sta2, G2);
    inv2(G1, I1);
    inv2(G2, I2);
    for (k = 0; k < 4; k++) Eb[k] = E[8 * b + 2 * k] + _Complex_I * E[8 * b + 2 * k + 1];
    /* I1 E I2^H : mat_jcj computes A C B^H */
    mat_jcj(I1, Eb, I2, V);
    for (k = 0; k < 4; k++) CHECK_CLOSE_C(x[8 * b + 2 * k] + _Complex_I * x[8 * b + 2 * k + 1], V[k], 1e-9);
  }
  free(x);
  free(E);
  free_prob(&s);
}

static void
test_multifreq_one_channel_matches_single(void) {
  prob_t s;
  tu_rng r;
  tu_rng_seed(&r, 3);
  make_prob(&s, &r, 5, 2);
  double *x1 = tu_calloc(8 * (size_t)s.nb, sizeof(double));
  double *x2 = tu_calloc(8 * (size_t)s.nb, sizeof(double));
  tu_fill_normal(&r, x1, 8 * s.nb);
  memcpy(x2, x1, sizeof(double) * 8 * s.nb);
  double f[1] = {F0};
  calculate_residuals(s.u, s.v, s.w, s.p, x1, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, F0, 0.0, 0.0, 0.0, 2, 20, 0.0);
  calculate_residuals_multifreq(s.u, s.v, s.w, s.p, x2, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, f, 1, 0.0, 0.0, 0.0,
                                2, 20, 0.0, 0);
  CHECK_ARRAY_CLOSE(x2, x1, 8 * s.nb, 1e-10, 1e-10);
  free(x1);
  free(x2);
  free_prob(&s);
}

static void
test_predict_multifreq_add_modes(void) {
  prob_t s;
  tu_rng r;
  int i;
  tu_rng_seed(&r, 4);
  make_prob(&s, &r, 5, 2);
  int n = 8 * s.nb;
  double f[1] = {F0};
  double *model = tu_calloc(n, sizeof(double)), *x = tu_calloc(n, sizeof(double)), *d = tu_calloc(n, sizeof(double));
  predict_visibilities(s.u, s.v, s.w, model, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, F0, 0.0, 0.0, 0.0, 2);
  tu_fill_normal(&r, d, n);
  memcpy(x, d, sizeof(double) * n);
  predict_visibilities_multifreq(s.u, s.v, s.w, x, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, f, 1, 0.0, 0.0, 0.0, 2, SIMUL_ONLY);
  CHECK_ARRAY_CLOSE(x, model, n, 1e-10, 1e-10);
  memcpy(x, d, sizeof(double) * n);
  predict_visibilities_multifreq(s.u, s.v, s.w, x, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, f, 1, 0.0, 0.0, 0.0, 2, SIMUL_ADD);
  for (i = 0; i < n; i++) CHECK_CLOSE(x[i], d[i] + model[i], 1e-10);
  memcpy(x, d, sizeof(double) * n);
  predict_visibilities_multifreq(s.u, s.v, s.w, x, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, f, 1, 0.0, 0.0, 0.0, 2, SIMUL_SUB);
  for (i = 0; i < n; i++) CHECK_CLOSE(x[i], d[i] - model[i], 1e-10);
  free(model);
  free(x);
  free(d);
  free_prob(&s);
}

static void
test_predict_withsol_ignore_list(void) {
  prob_t s;
  tu_rng r;
  tu_rng_seed(&r, 5);
  make_prob(&s, &r, 6, 2);
  int n = 8 * s.nb;
  double f[1] = {F0};
  double *x = tu_calloc(n, sizeof(double)), *want = tu_calloc(n, sizeof(double));
  int ignore[2] = {0, 1}; /* drop cluster index 1 */
  int use[2] = {1, 0};
  model_with_gains(&s, use, want);
  predict_visibilities_multifreq_withsol(s.u, s.v, s.w, s.p, x, ignore, s.N, s.Nbase, s.tilesz, s.barr, s.c, s.M, f, 1,
                                         0.0, 0.0, 0.0, 2, SIMUL_ONLY, -99999, 0.0, 0);
  CHECK_ARRAY_CLOSE(x, want, n, 1e-10, 1e-10);
  free(x);
  free(want);
  free_prob(&s);
}

SC_TEST_LIST = {
  SC_TEST(test_residual_of_perfect_model_is_zero),
  SC_TEST(test_residual_correction_with_cluster_gains),
  SC_TEST(test_multifreq_one_channel_matches_single),
  SC_TEST(test_predict_multifreq_add_modes),
  SC_TEST(test_predict_withsol_ignore_list),
  SC_TEST_END
};

SC_TEST_MAIN()
