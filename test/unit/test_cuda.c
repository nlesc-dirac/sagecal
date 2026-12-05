/*
 * test_cuda.c - GPU code paths against the CPU code paths (HAVE_CUDA only)
 *
 * The CPU routines are covered against analytic results in test_predict.c,
 * test_residual.c and test_beams.c; here the GPU routines get the same inputs
 * and must give the same outputs.
 *
 * The GPU kernels work partly in single precision, so the comparison is
 * relative to the largest visibility: max|gpu-cpu| <= RTOL * max|cpu|.
 *
 * Sources have spectral indices and random-sign Q, U, V (this caught the GPU
 * using the sign of I for Q, U, V in compute_prodterm_multifreq).
 *
 * Covered (CPU reference in brackets):
 *  - predict_visibilities_multifreq_withbeam_gpu  (predict_visibilities_multifreq;
 *    SIMUL_ONLY/ADD/SUB, smearing)
 *  - calculate_residuals_multifreq_withbeam_gpu   (calculate_residuals_multifreq,
 *    with random Jones solutions)
 *  - precalculate_coherencies_multifreq_withbeam_gpu (precalculate_coherencies_multifreq)
 *  - the GPU uniform-disk model against 2 J1(x)/x (predict_model.cu)
 *  - select_work_gpu() returns an existing device (load_balance.c)
 *
 * All with the beam off (DOBEAM_NONE); beam models are compared in a later step.
 * Skips (exit 77) when no CUDA device is present.
 */
#include <Dirac.h>
#include <Dirac_radio.h>
#include <cuda_runtime_api.h>

#include "sc_test.h"
#include "test_sky.h"
#include "test_util.h"

#define F0 150e6
#define RTOL 1e-3
#define NT 4

static int
gpu_count(void) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
  return n;
}

static void
require_gpu(void) {
  if (gpu_count() < 1) SC_SKIP("no CUDA device");
}

typedef struct {
  int N, Nbase, tilesz, nb;
  double *u, *v, *w;
  baseline_t *barr;
} uvset_t;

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

/* M clusters, mixed source types, nchunk 1 or 2; returns total chunks */
static int
make_sky(clus_source_t *c, int M, tu_rng *r) {
  int m, k, off = 0;
  static const int types[] = {STYPE_POINT, STYPE_GAUSSIAN, STYPE_DISK, STYPE_RING, STYPE_POINT};
  for (m = 0; m < M; m++) {
    test_source_t src[5];
    for (k = 0; k < 5; k++) {
      test_source_t t = {tu_uniform_range(r, -0.05, 0.05), tu_uniform_range(r, -0.05, 0.05),
                         tu_uniform_range(r, 1.0, 5.0), tu_uniform_range(r, -0.5, 0.5), tu_uniform_range(r, -0.3, 0.3),
                         tu_uniform_range(r, -0.1, 0.1), 140e6, -0.7, 0.05, 0.0, types[k], 0, 0, 0};
      if (types[k] == STYPE_GAUSSIAN) {
        t.eX = 2e-4;
        t.eY = 1e-4;
        t.eP = 0.3;
      } else if (types[k] == STYPE_DISK || types[k] == STYPE_RING) {
        t.eX = 1.5e-4;
      }
      src[k] = t;
    }
    int nchunk = 1 + (m % 2);
    tsky_cluster(&c[m], m, nchunk, src, 5, F0);
    for (k = 0; k < nchunk; k++) c[m].p[k] = 0; /* filled by caller */
    off += nchunk;
  }
  return off;
}

static void
set_offsets(clus_source_t *c, int M, int N) {
  int m, k, off = 0;
  for (m = 0; m < M; m++)
    for (k = 0; k < c[m].nchunk; k++) c[m].p[k] = 8 * N * (off++);
}

static double
max_abs(const double *a, size_t n) {
  double mx = 0.0;
  size_t i;
  for (i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
  return mx;
}

static double
max_diff(const double *a, const double *b, size_t n) {
  double mx = 0.0;
  size_t i;
  for (i = 0; i < n; i++) {
    double d = fabs(a[i] - b[i]);
    if (!isfinite(d)) return INFINITY;
    mx = fmax(mx, d);
  }
  return mx;
}

/* CPU reference: with the beam off the application uses the plain CPU routines
   (the CPU *_withbeam variants are only called with a beam, and print
   "Invalid mode for beam calculation" for DOBEAM_NONE), while the GPU
   *_withbeam_gpu routines are called with any doBeam value */
static int
predict_cpu(uvset_t *s, double *x, clus_source_t *c, int M, double *freqs, int Nchan, double fdelta, int add) {
  return predict_visibilities_multifreq(s->u, s->v, s->w, x, s->N, s->Nbase, s->tilesz, s->barr, c, M, freqs, Nchan,
                                        fdelta, 0.0, 0.0, NT, add);
}

static int
predict_gpu(uvset_t *s, double *x, clus_source_t *c, int M, double *freqs, int Nchan, double fdelta, int add) {
  return predict_visibilities_multifreq_withbeam_gpu(s->u, s->v, s->w, x, s->N, s->Nbase, s->tilesz, s->barr, c, M,
                                                     freqs, Nchan, fdelta, 0.0, 0.0, STAT_NONE, 0, 0, 0, 0, F0, NULL,
                                                     NULL, NULL, NULL, NULL, NULL, NULL, NULL, DOBEAM_NONE, NT, add);
}

static void
compare_predict(double fdelta, int add_mode) {
  uvset_t s;
  tu_rng r;
  enum { M = 3, Nchan = 3 };
  clus_source_t c[M];
  double freqs[Nchan] = {140e6, 150e6, 160e6};
  require_gpu();
  tu_rng_seed(&r, 101 + add_mode);
  make_uv(&s, &r, 8, 3, 500.0);
  make_sky(c, M, &r);
  size_t n = 8 * (size_t)s.nb * Nchan;
  double *xc = tu_calloc(n, sizeof(double)), *xg = tu_calloc(n, sizeof(double));
  if (add_mode != SIMUL_ONLY) {
    tu_fill_uniform(&r, xc, n, -1.0, 1.0);
    memcpy(xg, xc, n * sizeof(double));
  }
  predict_cpu(&s, xc, c, M, freqs, Nchan, fdelta, add_mode);
  predict_gpu(&s, xg, c, M, freqs, Nchan, fdelta, add_mode);
  double scale = max_abs(xc, n);
  REQUIRE(scale > 0.0);
  double d = max_diff(xc, xg, n);
  CHECK(d <= RTOL * scale);
  if (!(d <= RTOL * scale)) fprintf(stderr, "  max|gpu-cpu|=%g, max|cpu|=%g\n", d, scale);
  free(xc);
  free(xg);
  tsky_free(c, M);
  free_uv(&s);
}

static void
test_predict_gpu_matches_cpu(void) {
  compare_predict(0.0, SIMUL_ONLY);
}

static void
test_predict_gpu_matches_cpu_add(void) {
  compare_predict(0.0, SIMUL_ADD);
}

static void
test_predict_gpu_matches_cpu_sub(void) {
  compare_predict(0.0, SIMUL_SUB);
}

static void
test_predict_gpu_matches_cpu_bandwidth_smearing(void) {
  compare_predict(3 * 0.2e6, SIMUL_ONLY);
}

static void
test_residuals_gpu_matches_cpu(void) {
  uvset_t s;
  tu_rng r;
  enum { M = 3, Nchan = 2 };
  clus_source_t c[M];
  double freqs[Nchan] = {145e6, 155e6};
  int k;
  require_gpu();
  tu_rng_seed(&r, 202);
  make_uv(&s, &r, 8, 4, 500.0);
  int Mt = make_sky(c, M, &r);
  set_offsets(c, M, s.N);
  double *p = tu_calloc(8 * (size_t)s.N * Mt, sizeof(double));
  for (k = 0; k < Mt; k++) tu_random_jones(&r, &p[8 * s.N * k], s.N, 0.3);
  size_t n = 8 * (size_t)s.nb * Nchan;
  double *xc = tu_calloc(n, sizeof(double)), *xg = tu_calloc(n, sizeof(double));
  tu_fill_uniform(&r, xc, n, -5.0, 5.0);
  memcpy(xg, xc, n * sizeof(double));
  calculate_residuals_multifreq(s.u, s.v, s.w, p, xc, s.N, s.Nbase, s.tilesz, s.barr, c, M, freqs, Nchan, 0.0, 0.0, 0.0,
                                NT, -99999, 0.0, 0);
  calculate_residuals_multifreq_withbeam_gpu(s.u, s.v, s.w, p, xg, s.N, s.Nbase, s.tilesz, s.barr, c, M, freqs, Nchan,
                                             0.0, 0.0, 0.0, STAT_NONE, 0, 0, 0, 0, F0, NULL, NULL, NULL, NULL, NULL,
                                             NULL, NULL, NULL, DOBEAM_NONE, NT, -99999, 0.0, 0);
  double scale = max_abs(xc, n);
  double d = max_diff(xc, xg, n);
  CHECK(d <= RTOL * scale);
  if (!(d <= RTOL * scale)) fprintf(stderr, "  max|gpu-cpu|=%g, max|cpu|=%g\n", d, scale);
  free(xc);
  free(xg);
  free(p);
  tsky_free(c, M);
  free_uv(&s);
}

static void
test_coherencies_gpu_matches_cpu(void) {
  uvset_t s;
  tu_rng r;
  enum { M = 2, Nchan = 2 };
  clus_source_t c[M];
  double freqs[Nchan] = {145e6, 155e6};
  int b;
  require_gpu();
  tu_rng_seed(&r, 303);
  make_uv(&s, &r, 7, 2, 500.0);
  make_sky(c, M, &r);
  baseline_t *barr_g = tu_calloc(s.nb, sizeof(baseline_t));
  memcpy(barr_g, s.barr, s.nb * sizeof(baseline_t));
  size_t n = 4 * (size_t)M * s.nb * Nchan;
  complex double *cc = tu_calloc(n, sizeof(complex double)), *cg = tu_calloc(n, sizeof(complex double));
  /* uv cut that flags some baselines: both paths must flag the same ones */
  double uvmin = 50.0, uvmax = 450.0;
  precalculate_coherencies_multifreq(s.u, s.v, s.w, cc, s.N, s.nb, s.barr, c, M, freqs, Nchan, 0.0, 0.0, 0.0, uvmin,
                                     uvmax, NT);
  precalculate_coherencies_multifreq_withbeam_gpu(s.u, s.v, s.w, cg, s.N, s.nb, barr_g, c, M, freqs, Nchan, 0.0, 0.0,
                                                  0.0, uvmin, uvmax, STAT_NONE, 0, 0, 0, 0, F0, NULL, NULL, NULL,
                                                  s.tilesz, NULL, NULL, NULL, NULL, NULL, DOBEAM_NONE, NT);
  int flag_mismatch = 0;
  for (b = 0; b < s.nb; b++) flag_mismatch += (s.barr[b].flag != barr_g[b].flag);
  CHECK_EQ_INT(flag_mismatch, 0);
  double d = max_diff((double *)cc, (double *)cg, 2 * n), scale = max_abs((double *)cc, 2 * n);
  REQUIRE(scale > 0.0);
  CHECK(d <= RTOL * scale);
  if (!(d <= RTOL * scale)) fprintf(stderr, "  max|gpu-cpu|=%g, max|cpu|=%g\n", d, scale);
  free(cc);
  free(cg);
  free(barr_g);
  tsky_free(c, M);
  free_uv(&s);
}

/* uniform disk of radius R at the phase centre: V = I * 2 J1(x)/x, x = 2 pi R rho.
   The GPU kernel used to return J1(x) (no 2/x), see predict_model.cu disk_contrib__ */
static void
test_gpu_disk_is_uniform_disk(void) {
  uvset_t s;
  tu_rng r;
  clus_source_t c;
  int b;
  double freqs[1] = {F0};
  const double R = 2e-4;
  require_gpu();
  tu_rng_seed(&r, 404);
  make_uv(&s, &r, 8, 2, 3000.0);
  test_source_t src = {0.0, 0.0, 2.0, 0.0, 0.0, 0.0, F0, 0, 0, 0, STYPE_DISK, R, 0, 0};
  tsky_cluster(&c, 0, 1, &src, 1, F0);
  double *x = tu_calloc(8 * (size_t)s.nb, sizeof(double));
  predict_gpu(&s, x, &c, 1, freqs, 1, 0.0, SIMUL_ONLY);
  for (b = 0; b < s.nb; b++) {
    double rho = sqrt(s.u[b] * s.u[b] + s.v[b] * s.v[b]) * F0;
    double a = 2.0 * M_PI * R * rho;
    double K = (a < 1e-8 ? 1.0 : 2.0 * j1(a) / a);
    complex double C[4];
    tsky_coherency(2.0, 0, 0, 0, K * tsky_phase(s.u[b], s.v[b], s.w[b], 0, 0, F0), C);
    CHECK_CLOSE_C(x[8 * b] + _Complex_I * x[8 * b + 1], C[0], 2e-4 * 2.0);
    CHECK_CLOSE_C(x[8 * b + 6] + _Complex_I * x[8 * b + 7], C[3], 2e-4 * 2.0);
  }
  free(x);
  tsky_free(&c, 1);
  free_uv(&s);
}

static void
test_select_work_gpu_returns_existing_device(void) {
  taskhist th;
  int k, ndev, bad = 0;
  require_gpu();
  ndev = gpu_count();
  init_task_hist(&th);
  for (k = 0; k < 50; k++) {
    int id = select_work_gpu(ndev - 1, &th);
    bad += (id < 0 || id >= ndev);
  }
  /* build-time MAX_GPU_ID may exceed the devices present on this machine */
  for (k = 0; k < 50; k++) {
    int id = select_work_gpu(MAX_GPU_ID, &th);
    bad += (id < 0 || id >= ndev);
  }
  CHECK_EQ_INT(bad, 0);
  CHECK_EQ_INT(select_work_gpu(0, &th), 0);
  destroy_task_hist(&th);
}

SC_TEST_LIST = {
  SC_TEST(test_predict_gpu_matches_cpu),
  SC_TEST(test_predict_gpu_matches_cpu_add),
  SC_TEST(test_predict_gpu_matches_cpu_sub),
  SC_TEST(test_predict_gpu_matches_cpu_bandwidth_smearing),
  SC_TEST(test_residuals_gpu_matches_cpu),
  SC_TEST(test_coherencies_gpu_matches_cpu),
  SC_TEST(test_gpu_disk_is_uniform_disk),
  SC_TEST(test_select_work_gpu_returns_existing_device),
  SC_TEST_END
};

SC_TEST_MAIN()
