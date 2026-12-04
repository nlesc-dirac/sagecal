/*
 * test_baselines.c - threaded helpers in src/lib/Dirac/baseline_utils.c.
 *
 * All routines split work across Nt pthreads; every test is run for several
 * thread counts, including Nt=1 and Nt larger than the amount of work, and
 * the result must not depend on Nt.
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

static const int thread_counts[] = {1, 2, 3, 7, 64};
#define N_THREAD_COUNTS ((int)(sizeof(thread_counts) / sizeof(thread_counts[0])))

/* ---------------------------------------------------- generate_baselines */

static void
check_baseline_order(int N, int tilesz, int Nt) {
  int Nbase = N * (N - 1) / 2;
  baseline_t *barr = tu_calloc((size_t)Nbase * tilesz, sizeof(baseline_t));
  int t, b, s1, s2;
  generate_baselines(Nbase, tilesz, N, barr, Nt);
  for (t = 0; t < tilesz; t++) {
    b = 0;
    /* expected order: (0,1),(0,2),..,(0,N-1),(1,2),... */
    for (s1 = 0; s1 < N; s1++)
      for (s2 = s1 + 1; s2 < N; s2++) {
        CHECK_EQ_INT(barr[t * Nbase + b].sta1, s1);
        CHECK_EQ_INT(barr[t * Nbase + b].sta2, s2);
        b++;
      }
  }
  free(barr);
}

static void
test_generate_baselines_all_pairs_in_order(void) {
  int k;
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    check_baseline_order(5, 3, thread_counts[k]);
    check_baseline_order(2, 4, thread_counts[k]); /* single baseline */
    check_baseline_order(12, 1, thread_counts[k]);
  }
}

/* ------------------------------------------------- preset_flags_and_data */

static void
test_preset_flags_zeroes_flagged_data(void) {
  enum { Nbase = 23 };
  tu_rng r;
  int k, ci, j;
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    double flag[Nbase], x[8 * Nbase], x0[8 * Nbase];
    baseline_t barr[Nbase];
    tu_rng_seed(&r, 100 + k);
    tu_fill_normal(&r, x0, 8 * Nbase);
    memcpy(x, x0, sizeof(x));
    for (ci = 0; ci < Nbase; ci++) {
      flag[ci] = (ci % 3 == 0) ? 1.0 : 0.0;
      barr[ci].flag = 7; /* garbage, must be overwritten */
    }
    preset_flags_and_data(Nbase, flag, barr, x, thread_counts[k]);
    for (ci = 0; ci < Nbase; ci++) {
      if (ci % 3 == 0) {
        CHECK_EQ_INT(barr[ci].flag, 1);
        for (j = 0; j < 8; j++) CHECK_CLOSE(x[8 * ci + j], 0.0, 0.0);
      } else {
        CHECK_EQ_INT(barr[ci].flag, 0);
        CHECK_ARRAY_CLOSE(&x[8 * ci], &x0[8 * ci], 8, 0.0, 0.0);
      }
    }
  }
}

/* -------------------------------------------------- rearrange_* */

static void
test_rearrange_baselines_marks_flagged(void) {
  enum { N = 5, Nbase = 10 };
  int k, ci;
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    baseline_t barr[Nbase];
    short ddbase[2 * Nbase];
    generate_baselines(Nbase, 1, N, barr, 1);
    for (ci = 0; ci < Nbase; ci++) barr[ci].flag = (ci == 2 || ci == 9);
    rearrange_baselines(Nbase, barr, ddbase, thread_counts[k]);
    for (ci = 0; ci < Nbase; ci++) {
      if (barr[ci].flag) {
        CHECK_EQ_INT(ddbase[2 * ci], -1);
        CHECK_EQ_INT(ddbase[2 * ci + 1], -1);
      } else {
        CHECK_EQ_INT(ddbase[2 * ci], barr[ci].sta1);
        CHECK_EQ_INT(ddbase[2 * ci + 1], barr[ci].sta2);
      }
    }
  }
}

/* coh: per baseline ci, M directions of 4 complex values (8 doubles):
     realcoh[8*M*ci + 8*cj + 0..7]
   ddcoh: direction major: ddcoh[cj*Nbase*8 + 8*ci + 0..7] */
static void
test_rearrange_coherencies_layout(void) {
  enum { N = 4, Nbase = 6, M = 3 };
  int k, ci, cj, l;
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    baseline_t barr[Nbase];
    complex double coh[M * Nbase * 4];
    double *realcoh = (double *)coh;
    double *ddcoh = tu_calloc((size_t)M * Nbase * 8, sizeof(double));
    short ddbase[2 * Nbase];
    generate_baselines(Nbase, 1, N, barr, 1);
    for (ci = 0; ci < Nbase; ci++) barr[ci].flag = (ci == 4);
    for (l = 0; l < M * Nbase * 8; l++) realcoh[l] = 1000.0 + l;

    rearrange_coherencies(Nbase, barr, coh, ddcoh, ddbase, M, thread_counts[k]);

    for (ci = 0; ci < Nbase; ci++)
      for (cj = 0; cj < M; cj++)
        for (l = 0; l < 8; l++) {
          double got = ddcoh[cj * Nbase * 8 + 8 * ci + l];
          double want = barr[ci].flag ? 0.0 : realcoh[8 * M * ci + 8 * cj + l];
          CHECK_CLOSE(got, want, 0.0);
        }
    CHECK_EQ_INT(ddbase[2 * 4], -1);
    CHECK_EQ_INT(ddbase[2 * 0 + 1], 1);
    free(ddcoh);
  }
}

/* ------------------------------------------------------ type conversion */

static void
test_double_float_roundtrip(void) {
  static const int sizes[] = {0, 1, 5, 1000};
  tu_rng r;
  int k, s, i;
  for (s = 0; s < 4; s++)
    for (k = 0; k < N_THREAD_COUNTS; k++) {
      int n = sizes[s];
      double *d = tu_calloc((size_t)n, sizeof(double));
      double *d2 = tu_calloc((size_t)n, sizeof(double));
      float *f = tu_calloc((size_t)n, sizeof(float));
      tu_rng_seed(&r, 7 * s + k);
      for (i = 0; i < n; i++) d[i] = (double)(float)tu_normal(&r); /* exactly representable */
      double_to_float(f, d, n, thread_counts[k]);
      for (i = 0; i < n; i++) CHECK_CLOSE(f[i], d[i], 0.0);
      float_to_double(d2, f, n, thread_counts[k]);
      CHECK_ARRAY_CLOSE(d2, d, n, 0.0, 0.0);
      free(d);
      free(d2);
      free(f);
    }
}

/* ------------------------------------------------------------ setweights */

static void
test_setweights_fills_all(void) {
  enum { N = 101 };
  int k, i;
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    double b[N + 1];
    b[N] = -99.0; /* guard */
    setweights(N, b, 3.25, thread_counts[k]);
    for (i = 0; i < N; i++) CHECK_CLOSE(b[i], 3.25, 0.0);
    CHECK_CLOSE(b[N], -99.0, 0.0);
  }
}

/* -------------------------------------------------------- count_baselines */

/* iw[s] = (1/count_s) / max_s(1/count_s), i.e. min_count/count_s */
static void
test_count_baselines_inverse_weights(void) {
  enum { N = 4, Nbase = 6 };
  int k;
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    baseline_t barr[Nbase];
    short ddbase[2 * Nbase];
    float iw[N];
    int ci;
    generate_baselines(Nbase, 1, N, barr, 1);
    /* flag (0,1),(0,2),(0,3): station 0 has no baselines,
       stations 1,2,3 each have 2 */
    for (ci = 0; ci < Nbase; ci++) barr[ci].flag = (barr[ci].sta1 == 0);
    rearrange_baselines(Nbase, barr, ddbase, 1);
    count_baselines(Nbase, N, iw, ddbase, thread_counts[k]);
    CHECK_CLOSE(iw[0], 0.0, 0.0);
    CHECK_CLOSE(iw[1], 1.0, 1e-7);
    CHECK_CLOSE(iw[2], 1.0, 1e-7);
    CHECK_CLOSE(iw[3], 1.0, 1e-7);

    /* unflag (0,1): station 0 -> 1 baseline, station 1 -> 3 */
    barr[0].flag = 0;
    rearrange_baselines(Nbase, barr, ddbase, 1);
    count_baselines(Nbase, N, iw, ddbase, thread_counts[k]);
    CHECK_CLOSE(iw[0], 1.0, 1e-7);
    CHECK_CLOSE(iw[1], 1.0 / 3.0, 1e-7);
    CHECK_CLOSE(iw[2], 0.5, 1e-7);
  }
}

static void
test_count_baselines_all_flagged(void) {
  enum { N = 3, Nbase = 3 };
  short ddbase[2 * Nbase] = {-1, -1, -1, -1, -1, -1};
  float iw[N] = {5.0f, 5.0f, 5.0f};
  count_baselines(Nbase, N, iw, ddbase, 2);
  CHECK_CLOSE(iw[0], 0.0, 0.0);
  CHECK_CLOSE(iw[1], 0.0, 0.0);
  CHECK_CLOSE(iw[2], 0.0, 0.0);
}

/* ---------------------------------------- create_onezerovec / sumproduct */

static void
test_create_onezerovec(void) {
  enum { Nbase = 9 };
  int k, ci, j;
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    short ddbase[3 * Nbase];
    float x[8 * Nbase];
    for (j = 0; j < 8 * Nbase; j++) x[j] = 42.0f; /* must be cleared */
    for (ci = 0; ci < Nbase; ci++) {
      ddbase[3 * ci] = 0;
      ddbase[3 * ci + 1] = 1;
      ddbase[3 * ci + 2] = (short)(ci % 4 == 1);
    }
    create_onezerovec(Nbase, ddbase, x, thread_counts[k]);
    for (ci = 0; ci < Nbase; ci++)
      for (j = 0; j < 8; j++) CHECK_CLOSE(x[8 * ci + j], (ci % 4 == 1) ? 1.0 : 0.0, 0.0);
  }
}

static void
test_find_sumproduct(void) {
  enum { N = 257 };
  tu_rng r;
  float x[N], y[N];
  double s1 = 0.0, s2 = 0.0;
  int i, k;
  tu_rng_seed(&r, 55);
  for (i = 0; i < N; i++) {
    x[i] = (float)tu_normal(&r);
    y[i] = (float)tu_normal(&r);
    s1 += fabs((double)x[i]);
    s2 += fabs((double)x[i]) * fabs((double)y[i]);
  }
  for (k = 0; k < N_THREAD_COUNTS; k++) {
    float sum1 = -1.0f, sum2 = -1.0f;
    find_sumproduct(N, x, y, &sum1, &sum2, thread_counts[k]);
    CHECK_CLOSE_RTOL(sum1, s1, 0.0, 1e-5);
    CHECK_CLOSE_RTOL(sum2, s2, 0.0, 1e-5);
  }
}

SC_TEST_LIST = {
  SC_TEST(test_generate_baselines_all_pairs_in_order),
  SC_TEST(test_preset_flags_zeroes_flagged_data),
  SC_TEST(test_rearrange_baselines_marks_flagged),
  SC_TEST(test_rearrange_coherencies_layout),
  SC_TEST(test_double_float_roundtrip),
  SC_TEST(test_setweights_fills_all),
  SC_TEST(test_count_baselines_inverse_weights),
  SC_TEST(test_count_baselines_all_flagged),
  SC_TEST(test_create_onezerovec),
  SC_TEST(test_find_sumproduct),
  SC_TEST_END
};

SC_TEST_MAIN()
