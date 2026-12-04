/*
 * test_readsky.c - sky model / cluster / rho file readers, src/lib/Radio/readsky.c
 *
 * Fixtures live in test/unit/fixtures (tests run with test/unit as cwd).
 *
 * Conventions checked here (callers depend on them):
 *  - clusters come back in REVERSE file order (read_arho_fromfile also
 *    fills its arrays in reverse, so the two stay consistent)
 *  - l = cos(dec) sin(ra-ra0), m = sin(dec)cos(dec0) - cos(dec)sin(dec0)cos(ra-ra0),
 *    carr.nn stores n-1
 *  - flux is scaled to the data frequency: S = S0 exp(a x + b x^2 + c x^3), x = ln(f/f0)
 *  - "-0" in hours/degrees makes the whole angle negative
 */
#include <Dirac_radio.h>

#include "sc_test.h"
#include "test_util.h"

#define DEG (M_PI / 180.0)
#define FIX(name) "fixtures/" name

static const double freq0 = 140e6, ra0 = 0.0, dec0 = 51.0 * DEG;

static void
free_carr(clus_source_t *carr, int M) {
  int ci, cj;
  for (ci = 0; ci < M; ci++) {
    for (cj = 0; cj < carr[ci].N; cj++) {
      if (carr[ci].stype[cj] == STYPE_SHAPELET) free(((exinfo_shapelet *)carr[ci].ex[cj])->modes);
      free(carr[ci].ex[cj]);
    }
    free(carr[ci].ll);
    free(carr[ci].mm);
    free(carr[ci].nn);
    free(carr[ci].sI);
    free(carr[ci].sQ);
    free(carr[ci].sU);
    free(carr[ci].sV);
    free(carr[ci].stype);
    free(carr[ci].ex);
    free(carr[ci].sI0);
    free(carr[ci].sQ0);
    free(carr[ci].sU0);
    free(carr[ci].sV0);
    free(carr[ci].f0);
    free(carr[ci].spec_idx);
    free(carr[ci].spec_idx1);
    free(carr[ci].spec_idx2);
    free(carr[ci].ra);
    free(carr[ci].dec);
  }
  free(carr);
}

/* index of the source with the given RA in cluster ci (order inside a
   cluster is an implementation detail) */
static int
find_by_ra(const clus_source_t *c, double ra) {
  int j;
  for (j = 0; j < c->N; j++)
    if (fabs(c->ra[j] - ra) < 1e-12) return j;
  return -1;
}

static double
hms(double h, double m, double s) {
  return (h + m / 60.0 + s / 3600.0) * M_PI / 12.0;
}

static double
dms(double d, double m, double s) {
  return (d + m / 60.0 + s / 3600.0) * DEG;
}

static void
expect_lmn(const clus_source_t *c, int j, double ra, double dec) {
  double l = cos(dec) * sin(ra - ra0);
  double m = sin(dec) * cos(dec0) - cos(dec) * sin(dec0) * cos(ra - ra0);
  double n = sin(dec) * sin(dec0) + cos(dec) * cos(dec0) * cos(ra - ra0);
  CHECK_CLOSE(c->ll[j], l, 1e-14);
  CHECK_CLOSE(c->mm[j], m, 1e-14);
  CHECK_CLOSE(c->nn[j], n - 1.0, 1e-14);
}

/* ------------------------------------------------------ read_sky_cluster */

static void
test_clusters_reverse_order_and_chunks(void) {
  clus_source_t *carr = NULL;
  int M = 0;
  read_sky_cluster(FIX("sky_lsm.txt"), FIX("clusters.txt"), &carr, &M, freq0, ra0, dec0, 0);
  REQUIRE(M == 3);
  CHECK_EQ_INT(carr[0].id, 3);
  CHECK_EQ_INT(carr[1].id, -2);
  CHECK_EQ_INT(carr[2].id, 1);
  CHECK_EQ_INT(carr[0].nchunk, 1);
  CHECK_EQ_INT(carr[1].nchunk, 3);
  CHECK_EQ_INT(carr[2].nchunk, 1);
  CHECK_EQ_INT(carr[0].N, 2);
  CHECK_EQ_INT(carr[1].N, 1);
  CHECK_EQ_INT(carr[2].N, 2);
  free_carr(carr, M);
}

static void
test_positions_and_negative_zero_angles(void) {
  clus_source_t *carr = NULL;
  int M = 0, j;
  read_sky_cluster(FIX("sky_lsm.txt"), FIX("clusters.txt"), &carr, &M, freq0, ra0, dec0, 0);
  REQUIRE(M == 3);

  /* P1C1 at the phase centre */
  j = find_by_ra(&carr[2], 0.0);
  REQUIRE(j >= 0);
  CHECK_CLOSE(carr[2].dec[j], dec0, 1e-15);
  CHECK_CLOSE(carr[2].ll[j], 0.0, 1e-15);
  CHECK_CLOSE(carr[2].mm[j], 0.0, 1e-15);
  CHECK_CLOSE(carr[2].nn[j], 0.0, 1e-15);

  /* P2: Dec "-0 30 0" must be -0.5 deg */
  j = find_by_ra(&carr[2], hms(1, 0, 0));
  REQUIRE(j >= 0);
  CHECK_CLOSE(carr[2].dec[j], -dms(0, 30, 0), 1e-15);
  expect_lmn(&carr[2], j, hms(1, 0, 0), -dms(0, 30, 0));

  /* r5: RA "-0 10 0" must be negative */
  j = find_by_ra(&carr[0], -hms(0, 10, 0));
  REQUIRE(j >= 0);
  CHECK_CLOSE(carr[0].dec[j], dms(51, 10, 0), 1e-15);
  expect_lmn(&carr[0], j, -hms(0, 10, 0), dms(51, 10, 0));

  /* D4 near RA 24h */
  j = find_by_ra(&carr[0], hms(23, 59, 0));
  REQUIRE(j >= 0);
  expect_lmn(&carr[0], j, hms(23, 59, 0), dms(52, 0, 0));
  free_carr(carr, M);
}

static void
test_source_types_and_extents(void) {
  clus_source_t *carr = NULL;
  int M = 0, j;
  read_sky_cluster(FIX("sky_lsm.txt"), FIX("clusters.txt"), &carr, &M, freq0, ra0, dec0, 0);
  REQUIRE(M == 3);
  for (j = 0; j < carr[2].N; j++) CHECK_EQ_INT(carr[2].stype[j], STYPE_POINT);
  CHECK_EQ_INT(carr[1].stype[0], STYPE_GAUSSIAN);
  exinfo_gaussian *g = (exinfo_gaussian *)carr[1].ex[0];
  /* FWHM -> sigma */
  CHECK_CLOSE(g->eX, 0.01 / (2.0 * sqrt(2.0 * log(2.0))), 1e-15);
  CHECK_CLOSE(g->eY, 0.005 / (2.0 * sqrt(2.0 * log(2.0))), 1e-15);
  CHECK_CLOSE(g->eP, 0.3, 0.0);

  j = find_by_ra(&carr[0], hms(23, 59, 0));
  REQUIRE(j >= 0);
  CHECK_EQ_INT(carr[0].stype[j], STYPE_DISK);
  CHECK_CLOSE(((exinfo_disk *)carr[0].ex[j])->eX, 0.002, 0.0);
  j = find_by_ra(&carr[0], -hms(0, 10, 0));
  REQUIRE(j >= 0);
  CHECK_EQ_INT(carr[0].stype[j], STYPE_RING); /* lower-case 'r' */
  free_carr(carr, M);
}

static void
test_flux_scaled_to_data_frequency(void) {
  clus_source_t *carr = NULL;
  int M = 0, j;
  read_sky_cluster(FIX("sky_lsm.txt"), FIX("clusters.txt"), &carr, &M, freq0, ra0, dec0, 0);
  REQUIRE(M == 3);
  /* P1C1: no spectral index -> unchanged */
  j = find_by_ra(&carr[2], 0.0);
  CHECK_CLOSE(carr[2].sI[j], 10.0, 0.0);
  /* P2: I=5 Q=1 U=-2 V=0, si=-0.7, f0=120 MHz */
  j = find_by_ra(&carr[2], hms(1, 0, 0));
  REQUIRE(j >= 0);
  double s = pow(freq0 / 120e6, -0.7);
  CHECK_CLOSE_RTOL(carr[2].sI[j], 5.0 * s, 0.0, 1e-14);
  CHECK_CLOSE_RTOL(carr[2].sQ[j], 1.0 * s, 0.0, 1e-14);
  CHECK_CLOSE_RTOL(carr[2].sU[j], -2.0 * s, 0.0, 1e-14); /* sign kept */
  CHECK_CLOSE(carr[2].sV[j], 0.0, 0.0);
  /* originals kept for multi-channel prediction */
  CHECK_CLOSE(carr[2].sI0[j], 5.0, 0.0);
  CHECK_CLOSE(carr[2].sU0[j], -2.0, 0.0);
  CHECK_CLOSE(carr[2].f0[j], 120e6, 0.0);
  CHECK_CLOSE(carr[2].spec_idx[j], -0.7, 0.0);
  free_carr(carr, M);
}

static void
test_three_term_spectral_index(void) {
  clus_source_t *carr = NULL;
  int M = 0;
  read_sky_cluster(FIX("sky_3si.txt"), FIX("cluster_3si.txt"), &carr, &M, freq0, ra0, dec0, 1);
  REQUIRE(M == 1);
  CHECK_EQ_INT(carr[0].id, 7);
  CHECK_EQ_INT(carr[0].nchunk, 2);
  double x = log(freq0 / 150e6);
  CHECK_CLOSE_RTOL(carr[0].sI[0], 4.0 * exp(-0.8 * x + 0.1 * x * x - 0.02 * x * x * x), 0.0, 1e-14);
  CHECK_CLOSE(carr[0].spec_idx1[0], 0.1, 0.0);
  CHECK_CLOSE(carr[0].spec_idx2[0], -0.02, 0.0);
  free_carr(carr, M);
}

/* ------------------------------------------------------ update_ignorelist */

static void
test_update_ignorelist(void) {
  clus_source_t *carr = NULL;
  int M = 0, ign[3] = {0, 0, 0};
  read_sky_cluster(FIX("sky_lsm.txt"), FIX("clusters.txt"), &carr, &M, freq0, ra0, dec0, 0);
  REQUIRE(M == 3);
  update_ignorelist(FIX("ignore.txt"), ign, M, carr); /* ids -2 and 99 */
  CHECK_EQ_INT(ign[0], 0);
  CHECK_EQ_INT(ign[1], 1); /* carr[1].id == -2 */
  CHECK_EQ_INT(ign[2], 0);
  free_carr(carr, M);
}

/* ---------------------------------------------------- read_arho_fromfile */

static void
test_read_arho_reverse_and_hybrid(void) {
  /* clusters 1 (hybrid 1), -2 (hybrid 3), 3 (hybrid 1): M=3, Mt=5 */
  double arho[5], arhoslave[3];
  read_arho_fromfile(FIX("admm_rho.txt"), 5, arho, 3, arhoslave, 0, NULL);
  double want_slave[3] = {30.0, 20.0, 10.0};
  double want[5] = {30.0, 20.0, 20.0, 20.0, 10.0};
  CHECK_ARRAY_CLOSE(arhoslave, want_slave, 3, 0.0, 0.0);
  CHECK_ARRAY_CLOSE(arho, want, 5, 0.0, 0.0);
}

static void
test_read_arho_spatial(void) {
  double arho[5], arhoslave[3], alpha[5];
  read_arho_fromfile(FIX("admm_rho_spatial.txt"), 5, arho, 3, arhoslave, 1, alpha);
  double want_alpha[5] = {0.3, 0.2, 0.2, 0.2, 0.1};
  CHECK_ARRAY_CLOSE(alpha, want_alpha, 5, 0.0, 0.0);
  CHECK_CLOSE(arho[0], 30.0, 0.0);
}

/* ------------------------------------------------------- read_solutions */

static void
test_read_solutions_layout(void) {
  clus_source_t *carr = NULL;
  int M = 0, cn, ci, ck;
  read_sky_cluster(FIX("sky_lsm.txt"), FIX("clusters.txt"), &carr, &M, freq0, ra0, dec0, 0);
  REQUIRE(M == 3);
  /* N=1 station: 8 parameters per chunk; Mt = 1+3+1 = 5 */
  int p0[1] = {0}, p1[3] = {8, 16, 24}, p2[1] = {32};
  carr[0].p = p0;
  carr[1].p = p1;
  carr[2].p = p2;
  double p[40];
  for (cn = 0; cn < 40; cn++) p[cn] = -1.0;
  FILE *f = fopen(FIX("solutions.txt"), "r");
  REQUIRE(f != NULL);
  read_solutions(f, p, carr, 1, M);
  fclose(f);
  /* file columns: cluster M-1 (id 1), then cluster 1 (id -2) chunks 0..2,
     then cluster 0 (id 3); values encode cluster, row and chunk */
  for (cn = 0; cn < 8; cn++) {
    CHECK_CLOSE(p[carr[2].p[0] + cn], 300.0 + cn, 0.0);
    for (ck = 0; ck < 3; ck++) CHECK_CLOSE(p[carr[1].p[ck] + cn], 200.0 + 10 * cn + ck, 0.0);
    CHECK_CLOSE(p[carr[0].p[0] + cn], 100.0 + 10 * cn, 0.0);
  }
  for (ci = 0; ci < M; ci++) carr[ci].p = NULL;
  free_carr(carr, M);
}

SC_TEST_LIST = {
  SC_TEST(test_clusters_reverse_order_and_chunks),
  SC_TEST(test_positions_and_negative_zero_angles),
  SC_TEST(test_source_types_and_extents),
  SC_TEST(test_flux_scaled_to_data_frequency),
  SC_TEST(test_three_term_spectral_index),
  SC_TEST(test_update_ignorelist),
  SC_TEST(test_read_arho_reverse_and_hybrid),
  SC_TEST(test_read_arho_spatial),
  SC_TEST(test_read_solutions_layout),
  SC_TEST_END
};

SC_TEST_MAIN()
