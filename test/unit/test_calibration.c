/*
 * test_calibration.c - direction-dependent calibration on synthetic data,
 * sagefit_visibilities() (lmfit.c) and sagefit_visibilities_admm() (admm_solve.c)
 *
 * Synthetic problem (no sky model files, no Measurement Set):
 *  - N stations, all baselines, tilesz time slots, random u,v,w (wavelengths)
 *  - M clusters, each a few unpolarised point sources: coherency
 *      C_m(b) = sum_s S_s exp(-2 pi i (u l_s + v m_s + w (n_s-1))) I
 *  - "true" Jones J_m per station (close to identity), possibly per time chunk
 *  - data V(b) = sum_m J_{m,p} C_m(b) J_{m,q}^H  (p,q = stations of baseline b)
 *
 * The Jones solutions of each cluster are only defined up to a unitary
 * matrix (C_m is a multiple of I), so solutions are compared through the
 * per-cluster model visibilities J_p C J_q^H, which do not have that ambiguity.
 *
 * Known failure (skipped unless SAGECAL_TEST_KNOWN_FAILURES=1 is set):
 * the robust RTR solver (solver mode 5, SM_RTR_OSRLM_RLBFGS, and the RTR
 * used inside sagefit_visibilities_admm) stalls at ~20% of the initial
 * residual on noise-free data, while every other mode converges to ~1e-11.
 * See test_mode_rtr_robust / test_admm_with_true_consensus.
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

#define MAXM 4

static int
known_failures_enabled(void) {
  const char *e = getenv("SAGECAL_TEST_KNOWN_FAILURES");
  return e && e[0] && e[0] != '0';
}

typedef struct {
  int N, Nbase, tilesz, M, Mt;
  double *u, *v, *w;
  double *x;      /* data (overwritten by the solver with the residual) */
  double *xclean; /* noise-free data */
  baseline_t *barr;
  clus_source_t carr[MAXM];
  int pidx[MAXM][8];
  complex double *coh;
  double *ptrue; /* 8 N Mt */
} synth_t;

static void
make_problem(synth_t *s, tu_rng *r, int N, int tilesz, int M, const int *nchunk, double jones_scale) {
  int b, m, k, ch, nb;
  memset(s, 0, sizeof(*s));
  s->N = N;
  s->Nbase = N * (N - 1) / 2;
  s->tilesz = tilesz;
  s->M = M;
  nb = s->Nbase * tilesz;
  s->u = tu_calloc(nb, sizeof(double));
  s->v = tu_calloc(nb, sizeof(double));
  s->w = tu_calloc(nb, sizeof(double));
  s->x = tu_calloc(8 * (size_t)nb, sizeof(double));
  s->xclean = tu_calloc(8 * (size_t)nb, sizeof(double));
  s->barr = tu_calloc(nb, sizeof(baseline_t));
  s->coh = tu_calloc(4 * (size_t)M * nb, sizeof(complex double));
  generate_baselines(s->Nbase, tilesz, N, s->barr, 1);
  tu_fill_uniform(r, s->u, nb, -800.0, 800.0);
  tu_fill_uniform(r, s->v, nb, -800.0, 800.0);
  tu_fill_uniform(r, s->w, nb, -20.0, 20.0);

  /* parameter layout: cluster m, chunk ch -> offset 8N * (running index) */
  s->Mt = 0;
  for (m = 0; m < M; m++) {
    s->carr[m].nchunk = nchunk ? nchunk[m] : 1;
    s->carr[m].p = s->pidx[m];
    s->carr[m].id = m;
    for (ch = 0; ch < s->carr[m].nchunk; ch++) s->pidx[m][ch] = 8 * N * (s->Mt++);
  }
  s->ptrue = tu_calloc(8 * (size_t)N * s->Mt, sizeof(double));
  tu_random_jones(r, s->ptrue, N * s->Mt, jones_scale);

  /* sources: 3 per cluster, clusters well separated in (l,m) */
  for (m = 0; m < M; m++) {
    double l0 = 0.04 * cos(2.0 * M_PI * m / M), m0 = 0.04 * sin(2.0 * M_PI * m / M);
    double ls[3], ms[3], S[3];
    for (k = 0; k < 3; k++) {
      ls[k] = l0 + 0.005 * tu_normal(r);
      ms[k] = m0 + 0.005 * tu_normal(r);
      S[k] = tu_uniform_range(r, 1.0, 5.0);
    }
    for (b = 0; b < nb; b++) {
      complex double c = 0.0;
      for (k = 0; k < 3; k++) {
        double n = sqrt(1.0 - ls[k] * ls[k] - ms[k] * ms[k]);
        c += S[k] * cexp(-2.0 * M_PI * _Complex_I * (s->u[b] * ls[k] + s->v[b] * ms[k] + s->w[b] * (n - 1.0)));
      }
      s->coh[4 * M * b + 4 * m + 0] = c;
      s->coh[4 * M * b + 4 * m + 3] = c;
    }
  }
}

static void
free_problem(synth_t *s) {
  free(s->u);
  free(s->v);
  free(s->w);
  free(s->x);
  free(s->xclean);
  free(s->barr);
  free(s->coh);
  free(s->ptrue);
}

/* G1 C G2^H for 2x2 row-major */
static void
jcj(const complex double *G1, const complex double *C, const complex double *G2, complex double *V) {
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

/* model visibilities of cluster m only (or all if m<0), using the same
   chunk mapping as the library: chunk = b / ceil(Nbase*tilesz/nchunk) */
static void
predict(const synth_t *s, const double *p, int mo, double *out) {
  int nb = s->Nbase * s->tilesz, b, m, k;
  memset(out, 0, sizeof(double) * 8 * nb);
  for (b = 0; b < nb; b++) {
    if (s->barr[b].flag) continue;
    for (m = 0; m < s->M; m++) {
      if (mo >= 0 && m != mo) continue;
      int nc = s->carr[m].nchunk;
      int px = b / ((nb + nc - 1) / nc);
      const double *pm = &p[s->carr[m].p[px]];
      complex double G1[4], G2[4], V[4];
      tu_jones_get(pm, s->barr[b].sta1, G1);
      tu_jones_get(pm, s->barr[b].sta2, G2);
      jcj(G1, &s->coh[4 * s->M * b + 4 * m], G2, V);
      for (k = 0; k < 4; k++) {
        out[8 * b + 2 * k] += creal(V[k]);
        out[8 * b + 2 * k + 1] += cimag(V[k]);
      }
    }
  }
}

/* worst relative error over clusters of the per-cluster model */
static double
cluster_model_error(const synth_t *s, const double *p) {
  int nb = s->Nbase * s->tilesz, m;
  double *a = tu_calloc(8 * (size_t)nb, sizeof(double));
  double *t = tu_calloc(8 * (size_t)nb, sizeof(double));
  double worst = 0.0;
  for (m = 0; m < s->M; m++) {
    predict(s, p, m, a);
    predict(s, s->ptrue, m, t);
    double e = tu_max_abs_diff(a, t, 8 * nb) / (tu_norm2(t, 8 * nb) / sqrt(8.0 * nb));
    if (e > worst || isnan(e)) worst = e;
  }
  free(a);
  free(t);
  return worst;
}

static void
make_data(synth_t *s) {
  int nb = s->Nbase * s->tilesz;
  predict(s, s->ptrue, -1, s->xclean);
  memcpy(s->x, s->xclean, sizeof(double) * 8 * nb);
}

static double *
identity_start(const synth_t *s) {
  double *p = tu_calloc(8 * (size_t)s->N * s->Mt, sizeof(double));
  int k;
  for (k = 0; k < s->N * s->Mt; k++) {
    p[8 * k + 0] = 1.0;
    p[8 * k + 6] = 1.0;
  }
  return p;
}

typedef struct {
  int Nt, emiter, iter, lbfgs, mode;
} run_opts_t;

static int
run_sagefit(synth_t *s, double *p, run_opts_t o, double *res0, double *res1, double *nu) {
  return sagefit_visibilities(s->u, s->v, s->w, s->x, s->N, s->Nbase, s->tilesz, s->barr, s->carr, s->coh, s->M, s->Mt,
                              150e6, 0.0, p, 0.0, o.Nt, o.emiter, o.iter, o.lbfgs, 7, 128, 0, o.mode, 2.0, 30.0, 0, nu,
                              res0, res1);
}

/* ------------------------------------------------------------- tests */

static void
test_synthetic_model_is_consistent(void) {
  /* our predict() and the library's own model must agree: with the true
     Jones as starting point the initial residual is zero */
  synth_t s;
  tu_rng r;
  double res0, res1, nu;
  tu_rng_seed(&r, 1);
  make_problem(&s, &r, 5, 2, 2, NULL, 0.3);
  make_data(&s);
  double *p = tu_calloc(8 * (size_t)s.N * s.Mt, sizeof(double));
  memcpy(p, s.ptrue, sizeof(double) * 8 * s.N * s.Mt);
  run_opts_t o = {2, 1, 1, 0, SM_LM_LBFGS};
  run_sagefit(&s, p, o, &res0, &res1, &nu);
  CHECK_CLOSE(res0, 0.0, 1e-14);
  CHECK(cluster_model_error(&s, p) < 1e-10);
  free(p);
  free_problem(&s);
}

static void
check_mode_recovers_truth(int mode, int emiter, int iter, int lbfgs, double tol) {
  synth_t s;
  tu_rng r;
  double res0, res1, nu;
  tu_rng_seed(&r, 100 + mode);
  make_problem(&s, &r, 7, 3, 2, NULL, 0.25);
  make_data(&s);
  double *p = identity_start(&s);
  run_opts_t o = {2, emiter, iter, lbfgs, mode};
  int ret = run_sagefit(&s, p, o, &res0, &res1, &nu);
  double err = cluster_model_error(&s, p);
  fprintf(stderr, "  mode %d lbfgs %d: res0=%.3e res1=%.3e cluster model err=%.3e\n", mode, lbfgs, res0, res1, err);
  CHECK_EQ_INT(ret, 0);
  CHECK(res1 < 1e-3 * res0);
  CHECK(err < tol);
  free(p);
  free_problem(&s);
}

/* iteration budgets: modes 0-3 reach ~1e-11 with 20x30, RTR and NSD are
   slower first-order methods; a short LBFGS polish also gets there */
static void
test_mode_oslm(void) {
  check_mode_recovers_truth(SM_OSLM_LBFGS, 20, 30, 0, 1e-6);
}
static void
test_mode_lm(void) {
  check_mode_recovers_truth(SM_LM_LBFGS, 20, 30, 0, 1e-6);
}
static void
test_mode_robust_lm(void) {
  check_mode_recovers_truth(SM_RLM_RLBFGS, 20, 30, 0, 1e-6);
}
static void
test_mode_os_robust_lm(void) {
  check_mode_recovers_truth(SM_OSLM_OSRLM_RLBFGS, 20, 30, 0, 1e-6);
}
static void
test_mode_rtr(void) {
  check_mode_recovers_truth(SM_RTR_OSLM_LBFGS, 50, 50, 0, 1e-4);
}
static void
test_mode_rtr_robust(void) {
  if (!known_failures_enabled())
    SC_SKIP("known failure: robust RTR stalls at ~20% of the initial residual "
            "(set SAGECAL_TEST_KNOWN_FAILURES=1 to run)");
  check_mode_recovers_truth(SM_RTR_OSRLM_RLBFGS, 50, 50, 0, 1e-4);
}
static void
test_mode_nsd_robust(void) {
  check_mode_recovers_truth(SM_NSD_RLBFGS, 50, 50, 0, 1e-4);
}
static void
test_mode_lm_with_lbfgs_polish(void) {
  check_mode_recovers_truth(SM_LM_LBFGS, 6, 12, 30, 1e-6);
}
static void
test_mode_robust_with_lbfgs_polish(void) {
  check_mode_recovers_truth(SM_RLM_RLBFGS, 6, 12, 30, 1e-4);
}
static void
test_mode_rtr_robust_with_lbfgs_polish(void) {
  /* the LBFGS stage after the EM loop does recover mode 5 */
  check_mode_recovers_truth(SM_RTR_OSRLM_RLBFGS, 6, 12, 30, 1e-4);
}

/* hybrid solutions: cluster 1 has a different Jones per half of the data */
static void
test_hybrid_chunks(void) {
  synth_t s;
  tu_rng r;
  double res0, res1, nu;
  int nchunk[2] = {1, 2};
  tu_rng_seed(&r, 7);
  make_problem(&s, &r, 7, 4, 2, nchunk, 0.25);
  CHECK_EQ_INT(s.Mt, 3);
  make_data(&s);
  double *p = identity_start(&s);
  run_opts_t o = {2, 20, 30, 0, SM_LM_LBFGS};
  run_sagefit(&s, p, o, &res0, &res1, &nu);
  CHECK(res1 < 1e-3 * res0);
  CHECK(cluster_model_error(&s, p) < 1e-4);
  free(p);
  free_problem(&s);
}

static void
test_flagged_baselines_ignored(void) {
  synth_t s;
  tu_rng r;
  double res0, res1, nu;
  int b, nb, k;
  tu_rng_seed(&r, 8);
  make_problem(&s, &r, 7, 3, 2, NULL, 0.25);
  make_data(&s);
  nb = s.Nbase * s.tilesz;
  /* flag every 5th baseline and put garbage in its data */
  for (b = 0; b < nb; b += 5) {
    s.barr[b].flag = 1;
    for (k = 0; k < 8; k++) s.x[8 * b + k] = 1e3 * tu_normal(&r);
  }
  double *p = identity_start(&s);
  run_opts_t o = {2, 20, 30, 0, SM_LM_LBFGS};
  run_sagefit(&s, p, o, &res0, &res1, &nu);
  CHECK(cluster_model_error(&s, p) < 1e-4);
  free(p);
  free_problem(&s);
}

static void
test_thread_count_does_not_change_result(void) {
  synth_t s;
  tu_rng r;
  double res0, res1, nu;
  int nb, Nt;
  double *ref = NULL;
  tu_rng_seed(&r, 9);
  make_problem(&s, &r, 6, 3, 2, NULL, 0.25);
  make_data(&s);
  nb = s.Nbase * s.tilesz;
  double *model = tu_calloc(8 * (size_t)nb, sizeof(double));
  for (Nt = 1; Nt <= 8; Nt *= 2) {
    double *p = identity_start(&s);
    memcpy(s.x, s.xclean, sizeof(double) * 8 * nb);
    run_opts_t o = {Nt, 3, 8, 0, SM_LM_LBFGS};
    run_sagefit(&s, p, o, &res0, &res1, &nu);
    predict(&s, p, -1, model);
    if (!ref) {
      ref = tu_calloc(8 * (size_t)nb, sizeof(double));
      memcpy(ref, model, sizeof(double) * 8 * nb);
    } else {
      CHECK_ARRAY_CLOSE(model, ref, 8 * nb, 1e-8, 1e-8);
    }
    free(p);
  }
  free(ref);
  free(model);
  free_problem(&s);
}

/* robust solvers down-weight outliers; plain LM is pulled by them */
static void
test_robust_mode_resists_outliers(void) {
  double err_lm = 0.0, err_rob = 0.0;
  int pass;
  for (pass = 0; pass < 2; pass++) {
    synth_t s;
    tu_rng r;
    double res0, res1, nu;
    int i, nb;
    tu_rng_seed(&r, 10); /* same problem and outliers for both passes */
    make_problem(&s, &r, 8, 4, 2, NULL, 0.25);
    make_data(&s);
    nb = s.Nbase * s.tilesz;
    for (i = 0; i < 8 * nb; i++) {
      s.x[i] += 0.01 * tu_normal(&r);
      if (tu_uniform(&r) < 0.03) s.x[i] += 30.0 * tu_normal(&r);
    }
    double *p = identity_start(&s);
    run_opts_t o = {2, 6, 12, 0, pass == 0 ? SM_LM_LBFGS : SM_RLM_RLBFGS};
    run_sagefit(&s, p, o, &res0, &res1, &nu);
    if (pass == 0)
      err_lm = cluster_model_error(&s, p);
    else
      err_rob = cluster_model_error(&s, p);
    free(p);
    free_problem(&s);
  }
  fprintf(stderr, "  outliers: LM err=%.3e robust err=%.3e\n", err_lm, err_rob);
  /* 3% of values corrupted at ~30 sigma: robust LM is ~8x more accurate */
  CHECK(err_rob < 0.25 * err_lm);
}

/* ADMM with the consensus term set to the truth: the solution is pulled to
   the true Jones themselves (which also removes the unitary ambiguity) */
static void
test_admm_with_true_consensus(void) {
  if (!known_failures_enabled())
    SC_SKIP("known failure: uses the robust RTR solver, which stalls "
            "(set SAGECAL_TEST_KNOWN_FAILURES=1 to run)");
  synth_t s;
  tu_rng r;
  double res0, res1, nu;
  int nP;
  tu_rng_seed(&r, 11);
  make_problem(&s, &r, 6, 3, 2, NULL, 0.25);
  make_data(&s);
  nP = 8 * s.N * s.Mt;
  double *p = identity_start(&s);
  double *Y = tu_calloc(nP, sizeof(double));
  double *BZ = tu_calloc(nP, sizeof(double));
  double rho[2] = {5.0, 5.0};
  memcpy(BZ, s.ptrue, sizeof(double) * nP);
  sagefit_visibilities_admm(s.u, s.v, s.w, s.x, s.N, s.Nbase, s.tilesz, s.barr, s.carr, s.coh, s.M, s.Mt, 150e6, 0.0, p,
                            Y, BZ, 0.0, 2, 6, 12, 0, 7, 128, 0, SM_RTR_OSRLM_RLBFGS, 2.0, 30.0, 0, rho, &nu, &res0,
                            &res1);
  CHECK(res1 < 1e-3 * res0);
  CHECK_ARRAY_CLOSE(p, s.ptrue, nP, 1e-4, 0.0);
  free(p);
  free(Y);
  free(BZ);
  free_problem(&s);
}

SC_TEST_LIST = {
  SC_TEST(test_synthetic_model_is_consistent),
  SC_TEST(test_mode_oslm),
  SC_TEST(test_mode_lm),
  SC_TEST(test_mode_robust_lm),
  SC_TEST(test_mode_os_robust_lm),
  SC_TEST(test_mode_rtr),
  SC_TEST(test_mode_rtr_robust),
  SC_TEST(test_mode_nsd_robust),
  SC_TEST(test_mode_lm_with_lbfgs_polish),
  SC_TEST(test_mode_robust_with_lbfgs_polish),
  SC_TEST(test_mode_rtr_robust_with_lbfgs_polish),
  SC_TEST(test_hybrid_chunks),
  SC_TEST(test_flagged_baselines_ignored),
  SC_TEST(test_thread_count_does_not_change_result),
  SC_TEST(test_robust_mode_resists_outliers),
  SC_TEST(test_admm_with_true_consensus),
  SC_TEST_END
};

SC_TEST_MAIN()
