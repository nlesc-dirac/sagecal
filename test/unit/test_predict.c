/*
 * test_predict.c - sky model prediction, src/lib/Radio/predict.c
 *
 * Every model is compared with an independent analytic expression:
 *  - point source: S exp(+2 pi i f (u l + v m + w (n-1))), u,v,w in seconds
 *  - Stokes -> coherency: XX=I+Q, XY=U+iV, YX=U-iV, YY=I-Q
 *  - Gaussian (sigma s): exp(-2 pi^2 s^2 rho^2), rho = |uv| in wavelengths
 *  - ring of radius R:   J0(2 pi R rho)
 *  - disk of radius R:   2 J1(x)/x, x = 2 pi R rho   (uniform disk, unit flux)
 *    (README: "Disk radius", "Ring radius"; readsky stores eX unchanged)
 *  - bandwidth smearing: mean of exp(i phi f) over [f0-df/2, f0+df/2]
 *  - spectrum: S(f) = S0 exp(a x + b x^2 + c x^3), x = ln(f/f0)
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_sky.h"
#include "test_util.h"

#define F0 150e6
#define C_LIGHT 299792458.0

typedef struct {
  int N, Nbase, tilesz, nb;
  double *u, *v, *w; /* seconds */
  baseline_t *barr;
} uvset_t;

/* baselines with |uv| up to maxlam wavelengths at F0 */
static void
make_uv(uvset_t *s, tu_rng *r, int N, int tilesz, double maxlam) {
  s->N = N;
  s->Nbase = N * (N - 1) / 2;
  s->tilesz = tilesz;
  s->nb = s->Nbase * tilesz;
  s->u = tu_calloc(s->nb, sizeof(double));
  s->v = tu_calloc(s->nb, sizeof(double));
  s->w = tu_calloc(s->nb, sizeof(double));
  s->barr = tu_calloc(s->nb, sizeof(baseline_t));
  generate_baselines(s->Nbase, tilesz, N, s->barr, 1);
  tu_fill_uniform(r, s->u, s->nb, -maxlam / F0, maxlam / F0);
  tu_fill_uniform(r, s->v, s->nb, -maxlam / F0, maxlam / F0);
  tu_fill_uniform(r, s->w, s->nb, -0.05 * maxlam / F0, 0.05 * maxlam / F0);
}

static void
free_uv(uvset_t *s) {
  free(s->u);
  free(s->v);
  free(s->w);
  free(s->barr);
}

/* predict with one cluster, return visibilities */
static double *
predict_one(uvset_t *s, clus_source_t *c, int M, double fdelta, int Nt) {
  double *x = tu_calloc(8 * (size_t)s->nb, sizeof(double));
  predict_visibilities(s->u, s->v, s->w, x, s->N, s->Nbase, s->tilesz, s->barr, c, M, F0, fdelta, 0.0, 0.0, Nt);
  return x;
}

static void
check_vis(const double *x, int b, const complex double C[4], double tol) {
  int k;
  for (k = 0; k < 4; k++) CHECK_CLOSE_C(x[8 * b + 2 * k] + _Complex_I * x[8 * b + 2 * k + 1], C[k], tol);
}

/* ------------------------------------------------------------ points */

static void
test_point_source_stokes_and_phase(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b;
  tu_rng_seed(&r, 1);
  make_uv(&s, &r, 6, 2, 2000.0);
  test_source_t src = {0.02, -0.03, 3.0, 0.5, -0.25, 0.1, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = predict_one(&s, &c, 1, 0.0, 2);
  for (b = 0; b < s.nb; b++) {
    complex double C[4];
    tsky_coherency(3.0, 0.5, -0.25, 0.1, tsky_phase(s.u[b], s.v[b], s.w[b], 0.02, -0.03, F0), C);
    check_vis(x, b, C, 1e-10);
  }
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

static void
test_phase_centre_source_is_constant(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b;
  tu_rng_seed(&r, 2);
  make_uv(&s, &r, 5, 3, 5000.0);
  test_source_t src = {0, 0, 7.5, 0, 0, 0, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = predict_one(&s, &c, 1, 0.0, 3);
  for (b = 0; b < s.nb; b++) {
    complex double C[4] = {7.5, 0, 0, 7.5};
    check_vis(x, b, C, 1e-12);
  }
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

static void
test_flagged_baselines_not_predicted(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b, k;
  tu_rng_seed(&r, 3);
  make_uv(&s, &r, 5, 2, 1000.0);
  for (b = 0; b < s.nb; b += 3) s.barr[b].flag = 1;
  test_source_t src = {0.01, 0.01, 1.0, 0, 0, 0, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = predict_one(&s, &c, 1, 0.0, 2);
  for (b = 0; b < s.nb; b += 3)
    for (k = 0; k < 8; k++) CHECK_CLOSE(x[8 * b + k], 0.0, 0.0);
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

/* --------------------------------------------------- bandwidth smearing */

static void
test_bandwidth_smearing_first_lobe(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b, k;
  const double df = 2e6, l = 0.05, m = 0.02;
  tu_rng_seed(&r, 4);
  make_uv(&s, &r, 6, 2, 3000.0);
  test_source_t src = {l, m, 1.0, 0, 0, 0, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = predict_one(&s, &c, 1, df, 2);
  int checked = 0;
  for (b = 0; b < s.nb; b++) {
    double n1 = sqrt(1.0 - l * l - m * m) - 1.0;
    double tau = s.u[b] * l + s.v[b] * m + s.w[b] * n1; /* delay (s) */
    if (fabs(M_PI * tau * df) >= M_PI) continue;      /* first lobe only */
    /* numerical band average */
    complex double avg = 0.0;
    const int K = 2001;
    for (k = 0; k < K; k++) {
      double f = F0 - 0.5 * df + df * (k + 0.5) / K;
      avg += cexp(2.0 * M_PI * _Complex_I * f * tau);
    }
    avg /= K;
    complex double C[4] = {avg, 0, 0, avg};
    check_vis(x, b, C, 1e-6);
    checked++;
  }
  CHECK(checked > s.nb / 2);
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

/* ------------------------------------------------------ extended sources */

static double
rho_lambda(const uvset_t *s, int b) {
  return sqrt(s->u[b] * s->u[b] + s->v[b] * s->v[b]) * F0;
}

static void
test_gaussian_circular(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b;
  const double sig = 2e-4; /* rad */
  tu_rng_seed(&r, 5);
  make_uv(&s, &r, 6, 2, 2000.0);
  for (b = 0; b < s.nb; b++) s.w[b] = 0.0;
  test_source_t src = {0, 0, 2.0, 0, 0, 0, F0, 0, 0, 0, STYPE_GAUSSIAN, sig, sig, 0.7};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = predict_one(&s, &c, 1, 0.0, 2);
  for (b = 0; b < s.nb; b++) {
    double rho = rho_lambda(&s, b);
    double V = 2.0 * exp(-2.0 * M_PI * M_PI * sig * sig * rho * rho);
    complex double C[4] = {V, 0, 0, V};
    check_vis(x, b, C, 1e-10);
  }
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

/* elliptical: rotating the position angle by 90 deg swaps the two axes */
static void
test_gaussian_position_angle_swaps_axes(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c1, c2;
  int b;
  tu_rng_seed(&r, 6);
  make_uv(&s, &r, 5, 2, 2000.0);
  for (b = 0; b < s.nb; b++) s.w[b] = 0.0;
  test_source_t a = {0, 0, 1.0, 0, 0, 0, F0, 0, 0, 0, STYPE_GAUSSIAN, 3e-4, 1e-4, 0.3};
  test_source_t bb = {0, 0, 1.0, 0, 0, 0, F0, 0, 0, 0, STYPE_GAUSSIAN, 1e-4, 3e-4, 0.3 + M_PI / 2};
  tsky_cluster(&c1, 0, 1, &a, 1, F0);
  tsky_cluster(&c2, 0, 1, &bb, 1, F0);
  double *x1 = predict_one(&s, &c1, 1, 0.0, 1);
  double *x2 = predict_one(&s, &c2, 1, 0.0, 1);
  CHECK_ARRAY_CLOSE(x1, x2, 8 * s.nb, 1e-12, 1e-10);
  free(x1);
  free(x2);
  tsky_free(&c1, 1);
  tsky_free(&c2, 1);
  free_uv(&s);
}

static void
test_ring_of_radius_R(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b;
  const double R = 3e-4;
  tu_rng_seed(&r, 7);
  make_uv(&s, &r, 6, 2, 3000.0);
  for (b = 0; b < s.nb; b++) s.w[b] = 0.0;
  test_source_t src = {0, 0, 1.5, 0, 0, 0, F0, 0, 0, 0, STYPE_RING, R, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = predict_one(&s, &c, 1, 0.0, 2);
  for (b = 0; b < s.nb; b++) {
    double V = 1.5 * j0(2.0 * M_PI * R * rho_lambda(&s, b));
    complex double C[4] = {V, 0, 0, V};
    check_vis(x, b, C, 1e-10);
  }
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

/* a uniform disk keeps its full flux on short baselines */
static void
test_disk_of_radius_R(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b;
  const double R = 3e-4;
  tu_rng_seed(&r, 8);
  make_uv(&s, &r, 6, 2, 3000.0);
  for (b = 0; b < s.nb; b++) s.w[b] = 0.0;
  s.u[0] = s.v[0] = 1e-12; /* ~zero spacing */
  test_source_t src = {0, 0, 1.5, 0, 0, 0, F0, 0, 0, 0, STYPE_DISK, R, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = predict_one(&s, &c, 1, 0.0, 2);
  CHECK_CLOSE(x[0], 1.5, 1e-6); /* total flux at zero spacing */
  for (b = 0; b < s.nb; b++) {
    double z = 2.0 * M_PI * R * rho_lambda(&s, b);
    double V = 1.5 * (z < 1e-8 ? 1.0 : 2.0 * j1(z) / z);
    complex double C[4] = {V, 0, 0, V};
    check_vis(x, b, C, 1e-8);
  }
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

/* ------------------------------------------- coherencies vs prediction */

static void
test_coherencies_match_prediction_and_threads(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c[2];
  int b, k, Nt;
  tu_rng_seed(&r, 9);
  make_uv(&s, &r, 7, 3, 2000.0);
  test_source_t s0[2] = {{0.01, 0.0, 2.0, 0.2, 0, 0, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0},
                         {0.0, 0.02, 1.0, 0, 0.3, -0.1, F0, 0, 0, 0, STYPE_GAUSSIAN, 1e-4, 1e-4, 0}};
  test_source_t s1[1] = {{-0.03, 0.01, 4.0, 0, 0, 0, F0, 0, 0, 0, STYPE_RING, 2e-4, 0, 0}};
  tsky_cluster(&c[0], 0, 1, s0, 2, F0);
  tsky_cluster(&c[1], 1, 1, s1, 1, F0);
  double *x = predict_one(&s, c, 2, 0.0, 2);
  complex double *coh = tu_calloc(4 * 2 * (size_t)s.nb, sizeof(complex double));
  for (Nt = 1; Nt <= 8; Nt *= 2) {
    memset(coh, 0, sizeof(complex double) * 8 * s.nb);
    precalculate_coherencies(s.u, s.v, s.w, coh, s.N, s.nb, s.barr, c, 2, F0, 0.0, 0.0, 0.0, 0.0, 1e9, Nt);
    for (b = 0; b < s.nb; b++)
      for (k = 0; k < 4; k++) {
        complex double sum = coh[8 * b + k] + coh[8 * b + 4 + k];
        CHECK_CLOSE_C(sum, x[8 * b + 2 * k] + _Complex_I * x[8 * b + 2 * k + 1], 1e-10);
      }
  }
  free(coh);
  free(x);
  tsky_free(c, 2);
  free_uv(&s);
}

static void
test_uv_cut_sets_flag_2(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b;
  tu_rng_seed(&r, 10);
  make_uv(&s, &r, 6, 2, 2000.0);
  s.barr[1].flag = 1; /* already flagged: must stay 1 */
  test_source_t src = {0, 0, 1.0, 0, 0, 0, F0, 0, 0, 0, STYPE_POINT, 0, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  complex double *coh = tu_calloc(4 * (size_t)s.nb, sizeof(complex double));
  const double uvmin = 500.0, uvmax = 1800.0;
  precalculate_coherencies(s.u, s.v, s.w, coh, s.N, s.nb, s.barr, &c, 1, F0, 0.0, 0.0, 0.0, uvmin, uvmax, 2);
  for (b = 0; b < s.nb; b++) {
    double rho = rho_lambda(&s, b);
    int want = (b == 1) ? 1 : ((rho < uvmin || rho > uvmax) ? 2 : 0);
    CHECK_EQ_INT(s.barr[b].flag, want);
  }
  free(coh);
  tsky_free(&c, 1);
  free_uv(&s);
}

/* ----------------------------------------------------- multi-frequency */

/* each channel must use the source spectrum at that channel's frequency */
static void
test_coherencies_multifreq_apply_spectrum(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b, ch;
  enum { Nchan = 3 };
  double freqs[Nchan] = {120e6, 150e6, 180e6};
  tu_rng_seed(&r, 11);
  make_uv(&s, &r, 5, 2, 1500.0);
  test_source_t src = {0.01, -0.02, 5.0, 1.0, 0.0, 0.0, 140e6, -0.7, 0.1, 0.0, STYPE_POINT, 0, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  complex double *coh = tu_calloc(4 * (size_t)s.nb * Nchan, sizeof(complex double));
  precalculate_coherencies_multifreq(s.u, s.v, s.w, coh, s.N, s.nb, s.barr, &c, 1, freqs, Nchan, 0.0, 0.0, 0.0, 0.0,
                                     1e9, 2);
  for (ch = 0; ch < Nchan; ch++) {
    double fI = tsky_flux(5.0, freqs[ch], &src), fQ = tsky_flux(1.0, freqs[ch], &src);
    for (b = 0; b < s.nb; b++) {
      complex double C[4];
      tsky_coherency(fI, fQ, 0, 0, tsky_phase(s.u[b], s.v[b], s.w[b], 0.01, -0.02, freqs[ch]), C);
      complex double *got = &coh[4 * s.nb * ch + 4 * b];
      CHECK_CLOSE_C(got[0], C[0], 1e-9);
      CHECK_CLOSE_C(got[3], C[3], 1e-9);
    }
  }
  free(coh);
  tsky_free(&c, 1);
  free_uv(&s);
}

/* residual.c's multi-channel prediction scales flux with the spectrum;
   curvature terms must apply even when the linear index is 0 */
static void
test_predict_multifreq_spectrum_terms(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b, ch, k;
  enum { Nchan = 2 };
  double freqs[Nchan] = {110e6, 190e6};
  tu_rng_seed(&r, 12);
  make_uv(&s, &r, 5, 2, 1000.0);
  test_source_t cases[2] = {
    {0.0, 0.0, 3.0, 0, 0, 0, 150e6, -0.8, 0.0, 0.0, STYPE_POINT, 0, 0, 0}, /* linear only */
    {0.0, 0.0, 3.0, 0, 0, 0, 150e6, 0.0, 0.5, 0.2, STYPE_POINT, 0, 0, 0},  /* curvature only */
  };
  for (k = 0; k < 2; k++) {
    tsky_cluster(&c, 0, 1, &cases[k], 1, F0);
    double *x = tu_calloc(8 * (size_t)s.nb * Nchan, sizeof(double));
    predict_visibilities_multifreq(s.u, s.v, s.w, x, s.N, s.Nbase, s.tilesz, s.barr, &c, 1, freqs, Nchan, 0.0, 0.0,
                                   0.0, 2, SIMUL_ONLY);
    for (ch = 0; ch < Nchan; ch++) {
      double fI = tsky_flux(3.0, freqs[ch], &cases[k]);
      for (b = 0; b < s.nb; b++) {
        CHECK_CLOSE(x[8 * s.nb * ch + 8 * b], fI, 1e-9);
        CHECK_CLOSE(x[8 * s.nb * ch + 8 * b + 6], fI, 1e-9);
      }
    }
    free(x);
    tsky_free(&c, 1);
  }
  free_uv(&s);
}

SC_TEST_LIST = {
  SC_TEST(test_point_source_stokes_and_phase),
  SC_TEST(test_phase_centre_source_is_constant),
  SC_TEST(test_flagged_baselines_not_predicted),
  SC_TEST(test_bandwidth_smearing_first_lobe),
  SC_TEST(test_gaussian_circular),
  SC_TEST(test_gaussian_position_angle_swaps_axes),
  SC_TEST(test_ring_of_radius_R),
  SC_TEST(test_disk_of_radius_R),
  SC_TEST(test_coherencies_match_prediction_and_threads),
  SC_TEST(test_uv_cut_sets_flag_2),
  SC_TEST(test_coherencies_multifreq_apply_spectrum),
  SC_TEST(test_predict_multifreq_spectrum_terms),
  SC_TEST_END
};

SC_TEST_MAIN()
