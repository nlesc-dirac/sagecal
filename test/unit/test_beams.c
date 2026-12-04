/*
 * test_beams.c - station array factor and element beam,
 * src/lib/Radio/stationbeam.c and elementbeam.c
 *
 * arraybeam (STAT_SINGLE) is the normalised array factor
 *   |sum_k exp(-2 pi i / c (r . x_k))| / K,  r = f0 s0 - f s
 * so:  1 at the beam centre (f = f0), in [0,1] elsewhere, 0 below the
 * horizon, and for an evenly spaced linear array the Dirichlet kernel.
 */
#include <Dirac_radio.h>

#include "sc_test.h"
#include "test_util.h"

#define CL 299792458.0
#define DEG (M_PI / 180.0)

static const double JD = 2460676.25;      /* some UT */
static const double LON = 6.87 * DEG, LAT = 52.91 * DEG;

/* station layout pointers */
typedef struct {
  int K;
  double *x, *y, *z;
} station_t;

static void
random_station(tu_rng *r, station_t *s, int K, double size) {
  s->K = K;
  s->x = tu_calloc(K, sizeof(double));
  s->y = tu_calloc(K, sizeof(double));
  s->z = tu_calloc(K, sizeof(double));
  tu_fill_uniform(r, s->x, K, -size, size);
  tu_fill_uniform(r, s->y, K, -size, size);
}

static double
beam(station_t *s, double ra, double dec, double ra0, double dec0, double f, double f0, int wideband) {
  double lon = LON, lat = LAT, g = -1.0;
  int Nelem = s->K;
  arraybeam(ra, dec, STAT_SINGLE, 0, 0, ra0, dec0, f, f0, 1, &lon, &lat, JD, &Nelem, &s->x, &s->y, &s->z, &g, wideband);
  return g;
}

/* a direction that is well above the horizon at JD for the site */
static void
up_direction(double *ra, double *dec) {
  double gmst;
  jd2gmst(JD, &gmst);
  *ra = gmst * DEG + LON; /* on the meridian */
  *dec = 60.0 * DEG;
}

static void
test_arraybeam_unity_at_centre(void) {
  station_t s;
  tu_rng r;
  double ra0, dec0;
  tu_rng_seed(&r, 1);
  random_station(&r, &s, 24, 15.0);
  up_direction(&ra0, &dec0);
  CHECK_CLOSE(beam(&s, ra0, dec0, ra0, dec0, 60e6, 60e6, 0), 1.0, 1e-12);
  /* wideband: the beamformer follows f, so the centre stays at 1 */
  CHECK_CLOSE(beam(&s, ra0, dec0, ra0, dec0, 45e6, 60e6, 1), 1.0, 1e-12);
  free(s.x);
  free(s.y);
  free(s.z);
}

static void
test_arraybeam_bounded_and_decreasing_offaxis(void) {
  station_t s;
  tu_rng r;
  double ra0, dec0;
  int k;
  tu_rng_seed(&r, 2);
  random_station(&r, &s, 48, 15.0);
  up_direction(&ra0, &dec0);
  for (k = 0; k < 200; k++) {
    double g = beam(&s, ra0 + tu_uniform_range(&r, -0.5, 0.5), dec0 + tu_uniform_range(&r, -0.3, 0.3), ra0, dec0, 60e6,
                    60e6, 0);
    CHECK(g >= 0.0 && g <= 1.0 + 1e-12);
  }
  /* main lobe: small offsets lose gain monotonically */
  double g1 = beam(&s, ra0, dec0 + 0.5 * DEG, ra0, dec0, 60e6, 60e6, 0);
  double g2 = beam(&s, ra0, dec0 + 2.0 * DEG, ra0, dec0, 60e6, 60e6, 0);
  CHECK(g1 < 1.0 && g2 < g1);
  free(s.x);
  free(s.y);
  free(s.z);
}

static void
test_arraybeam_zero_below_horizon(void) {
  station_t s;
  tu_rng r;
  double ra0, dec0;
  tu_rng_seed(&r, 3);
  random_station(&r, &s, 16, 10.0);
  up_direction(&ra0, &dec0);
  /* the anti-meridian at dec -60 is below the horizon at lat +53 */
  CHECK_CLOSE(beam(&s, ra0 + M_PI, -60.0 * DEG, ra0, dec0, 60e6, 60e6, 0), 0.0, 0.0);
  free(s.x);
  free(s.y);
  free(s.z);
}

/* linear array along x with spacing d: |sin(K a/2)| / (K |sin(a/2)|),
   a = 2 pi d r_x / c, where r_x is the x component of f0 s0 - f s in the
   beam's own coordinates; we get r_x from a 2-element probe */
static void
test_arraybeam_linear_array_is_dirichlet(void) {
  enum { K = 9 };
  station_t s, p2;
  double ra0, dec0, d = 2.5;
  int k;
  s.K = K;
  s.x = tu_calloc(K, sizeof(double));
  s.y = tu_calloc(K, sizeof(double));
  s.z = tu_calloc(K, sizeof(double));
  for (k = 0; k < K; k++) s.x[k] = (k - (K - 1) / 2.0) * d;
  p2.K = 2;
  p2.x = tu_calloc(2, sizeof(double));
  p2.y = tu_calloc(2, sizeof(double));
  p2.z = tu_calloc(2, sizeof(double));
  p2.x[1] = d;
  up_direction(&ra0, &dec0);
  for (k = 0; k < 20; k++) {
    double ra = ra0 + 0.02 * k, dec = dec0 - 0.01 * k;
    /* two elements: gain = |cos(a/2)| */
    double g2 = beam(&p2, ra, dec, ra0, dec0, 60e6, 60e6, 0);
    double half = acos(fmin(1.0, g2)); /* |a|/2 in [0, pi/2] */
    double want = (half < 1e-9) ? 1.0 : fabs(sin(K * half) / (K * sin(half)));
    CHECK_CLOSE(beam(&s, ra, dec, ra0, dec0, 60e6, 60e6, 0), want, 1e-9);
  }
  free(s.x);
  free(s.y);
  free(s.z);
  free(p2.x);
  free(p2.y);
  free(p2.z);
}

/* ------------------------------------------------------------ element beam */

static void
test_element_beam_finite_and_peaks_near_zenith(void) {
  static const int types[2] = {ELEM_LBA, ELEM_HBA};
  static const double freqs[2] = {55e6, 150e6};
  int t, k;
  for (t = 0; t < 2; t++) {
    elementcoeff ec;
    REQUIRE(set_elementcoeffs(types[t], freqs[t], &ec) == 0);
    for (k = 0; k <= 18; k++) {
      double za = k * 5.0 * DEG; /* zenith angle 0..90 */
      elementval e = eval_elementcoeffs(za, 0.3, &ec, 0);
      CHECK(isfinite(creal(e.theta)) && isfinite(cimag(e.theta)));
      CHECK(isfinite(creal(e.phi)) && isfinite(cimag(e.phi)));
    }
    elementval z = eval_elementcoeffs(0.0, 0.3, &ec, 0);
    elementval h = eval_elementcoeffs(80.0 * DEG, 0.3, &ec, 0);
    double pz = cabs(z.theta) * cabs(z.theta) + cabs(z.phi) * cabs(z.phi);
    double ph = cabs(h.theta) * cabs(h.theta) + cabs(h.phi) * cabs(h.phi);
    CHECK(pz > ph); /* dipoles respond more at zenith than near the horizon */
    free_elementcoeffs(ec);
  }
}

static void
test_element_beam_wideband_matches_single(void) {
  double freqs[3] = {45e6, 55e6, 65e6};
  elementcoeff wb;
  int i, k;
  REQUIRE(set_elementcoeffs_wb(ELEM_LBA, freqs, 3, &wb) == 0);
  for (i = 0; i < 3; i++) {
    elementcoeff one;
    REQUIRE(set_elementcoeffs(ELEM_LBA, freqs[i], &one) == 0);
    for (k = 0; k < 10; k++) {
      double za = k * 8.0 * DEG, az = 0.7 * k;
      elementval a = eval_elementcoeffs(za, az, &one, 0), b = eval_elementcoeffs_wb(za, az, &wb, i);
      CHECK_CLOSE_C(b.theta, a.theta, 1e-12);
      CHECK_CLOSE_C(b.phi, a.phi, 1e-12);
    }
    free_elementcoeffs(one);
  }
  free_elementcoeffs(wb);
}

/* element_beam: X uses azimuth-45 deg, Y azimuth+45 deg (X rotated 90 deg),
   packed as [X.theta, X.phi, Y.theta, Y.phi] (re,im) per station */
static void
test_element_beam_packs_x_and_y(void) {
  elementcoeff ec;
  double lon = LON, lat = LAT, gmst, gx[8];
  REQUIRE(set_elementcoeffs(ELEM_LBA, 55e6, &ec) == 0);
  jd2gmst(JD, &gmst);
  double ra = gmst * DEG + LON - 0.4, dec = 40.0 * DEG;
  element_beam(ra, dec, 55e6, 55e6, 1, &lon, &lat, JD, &ec, gx, 0, 0);
  CHECK(isfinite(gx[0]) && isfinite(gx[7]));
  double az, el;
  radec2azel_gmst(ra, dec, lon, lat, gmst, &az, &el);
  elementval ex = eval_elementcoeffs(M_PI_2 - el, az - M_PI_4, &ec, 0);
  elementval ey = eval_elementcoeffs(M_PI_2 - el, az - M_PI_4 + M_PI_2, &ec, 0);
  CHECK_CLOSE(gx[0], creal(ex.theta), 1e-14);
  CHECK_CLOSE(gx[3], cimag(ex.phi), 1e-14);
  CHECK_CLOSE(gx[4], creal(ey.theta), 1e-14);
  CHECK_CLOSE(gx[7], cimag(ey.phi), 1e-14);
  free_elementcoeffs(ec);
}

SC_TEST_LIST = {
  SC_TEST(test_arraybeam_unity_at_centre),
  SC_TEST(test_arraybeam_bounded_and_decreasing_offaxis),
  SC_TEST(test_arraybeam_zero_below_horizon),
  SC_TEST(test_arraybeam_linear_array_is_dirichlet),
  SC_TEST(test_element_beam_finite_and_peaks_near_zenith),
  SC_TEST(test_element_beam_wideband_matches_single),
  SC_TEST(test_element_beam_packs_x_and_y),
  SC_TEST_END
};

SC_TEST_MAIN()
