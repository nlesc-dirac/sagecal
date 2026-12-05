/*
 * test_transforms.c - coordinate/time transforms, src/lib/Radio/transforms.c
 *
 * References used:
 *  - WGS84 ellipsoid, forward geodetic -> ECEF formula (exact), for xyz2llh
 *  - IAU 1982 GMST polynomial (Aoki et al. 1982):
 *      GMST[s] = 67310.54841 + (876600h + 8640184.812866) T
 *                + 0.093104 T^2 - 6.2e-6 T^3,   T = (JD - 2451545)/36525
 *  - spherical astronomy: alt/az from hour angle via local ENU unit vector
 *
 * precession() is not tested here: it is only used by the unused
 * precess_source_locations_deprecated(), see the Phase 1 notes.
 */
#include <Dirac_radio.h>

#include "sc_test.h"
#include "test_util.h"

#define DEG (M_PI / 180.0)

/* difference of two angles in degrees, wrapped to (-180,180] */
static double
angle_diff_deg(double a, double b) {
  double d = fmod(a - b, 360.0);
  if (d > 180.0) d -= 360.0;
  if (d <= -180.0) d += 360.0;
  return d;
}

static double
angle_diff_rad(double a, double b) {
  return angle_diff_deg(a / DEG, b / DEG) * DEG;
}

/* ------------------------------------------------------------- xyz2llh */

/* WGS84 forward: geodetic (lon,lat rad, h m) -> ECEF (m) */
static void
llh2xyz(double lon, double lat, double h, double *x, double *y, double *z) {
  const double a = 6378137.0, f = 1.0 / 298.257223563, e2 = 2 * f - f * f;
  double N = a / sqrt(1.0 - e2 * sin(lat) * sin(lat));
  *x = (N + h) * cos(lat) * cos(lon);
  *y = (N + h) * cos(lat) * sin(lon);
  *z = (N * (1.0 - e2) + h) * sin(lat);
}

static void
test_xyz2llh_on_equator(void) {
  double x = 6378137.0, y = 0.0, z = 0.0, lon, lat, h;
  xyz2llh(&x, &y, &z, &lon, &lat, &h, 1);
  CHECK_CLOSE(lon, 0.0, 1e-15);
  CHECK_CLOSE(lat, 0.0, 1e-15);
  CHECK_CLOSE(h, 0.0, 1e-6);
}

static void
test_xyz2llh_roundtrip_sites(void) {
  /* lon, lat (deg), height (m): LOFAR core, MWA/SKA-Low, VLA, Effelsberg,
     ALMA, a southern high-latitude point, and a point at sea level */
  static const double sites[][3] = {
    {6.869837, 52.915122, 49.3},   {116.67081, -26.70331, 377.0},
    {-107.6184, 34.0784, 2124.0},  {6.882778, 50.524722, 319.0},
    {-67.7552, -23.0234, 5058.7},  {-60.0, -75.0, 1200.0},
    {179.9, 0.1, 0.0},
  };
  enum { NS = sizeof(sites) / sizeof(sites[0]) };
  double x[NS], y[NS], z[NS], lon[NS], lat[NS], h[NS];
  int i;
  for (i = 0; i < NS; i++) llh2xyz(sites[i][0] * DEG, sites[i][1] * DEG, sites[i][2], &x[i], &y[i], &z[i]);

  xyz2llh(x, y, z, lon, lat, h, NS); /* vector call */
  for (i = 0; i < NS; i++) {
    CHECK_CLOSE(angle_diff_rad(lon[i], sites[i][0] * DEG), 0.0, 1e-12);
    CHECK_CLOSE(lat[i], sites[i][1] * DEG, 1e-10); /* ~0.6 mm */
    CHECK_CLOSE(h[i], sites[i][2], 1e-3);
  }
}

/* --------------------------------------------------------------- GMST */

static double
ref_gmst_deg(double jd) {
  double t = (jd - 2451545.0) / 36525.0;
  double s = 67310.54841 + t * ((876600.0 * 3600.0 + 8640184.812866) + t * (0.093104 - 6.2e-6 * t));
  return fmod(s / 240.0, 360.0);
}

static void
test_jd2gmst_at_j2000(void) {
  double g;
  jd2gmst(2451545.0, &g);
  /* 18h 41m 50.54841s */
  CHECK_CLOSE(g, 280.46061837504, 1e-9);
}

static void
test_jd2gmst_matches_iau1982(void) {
  /* 1900 .. 2100 */
  static const double t_cent[] = {-1.0, -0.5, -0.013, 0.0, 0.2603, 0.5, 1.0};
  int i;
  for (i = 0; i < (int)(sizeof(t_cent) / sizeof(t_cent[0])); i++) {
    double jd = 2451545.0 + 36525.0 * t_cent[i];
    double g;
    jd2gmst(jd, &g);
    CHECK(g > -360.0 && g < 360.0);
    /* 5e-8 deg = 12 microseconds of time */
    CHECK_CLOSE(angle_diff_deg(g, ref_gmst_deg(jd)), 0.0, 5e-8);
  }
}

static void
test_jd2gmst_sidereal_day(void) {
  /* one sidereal day = 0.99726956633 solar days -> same GMST */
  double jd = 2460676.25, g1, g2;
  jd2gmst(jd, &g1);
  jd2gmst(jd + 0.99726956633, &g2);
  CHECK_CLOSE(angle_diff_deg(g1, g2), 0.0, 1e-5);
}

/* ----------------------------------------------------------- alt / az */

/* reference: local East/North/Up unit vector of a source at hour angle H */
static void
ref_azel(double ha, double dec, double lat, double *az, double *el) {
  double e = -cos(dec) * sin(ha);
  double n = sin(dec) * cos(lat) - cos(dec) * cos(ha) * sin(lat);
  double u = sin(dec) * sin(lat) + cos(dec) * cos(ha) * cos(lat);
  *el = asin(u);
  *az = atan2(e, n);
  if (*az < 0) *az += 2.0 * M_PI;
}

/* gmst chosen so that the source has hour angle ha (rad) */
static double
gmst_for_ha(double ra, double lon, double ha) {
  return (ra + ha - lon) / DEG;
}

static void
test_radec2azel_gmst_geometric_cases(void) {
  const double lat = 52.915 * DEG, lon = 6.87 * DEG, ra = 1.0;
  double az, el;

  /* celestial pole: elevation = latitude */
  radec2azel_gmst(ra, M_PI / 2, lon, lat, 123.4, &az, &el);
  CHECK_CLOSE(el, lat, 1e-12);

  /* on the meridian, south of zenith */
  radec2azel_gmst(ra, 20.0 * DEG, lon, lat, gmst_for_ha(ra, lon, 0.0), &az, &el);
  CHECK_CLOSE(el, (90.0 - 52.915 + 20.0) * DEG, 1e-12);
  CHECK_CLOSE(az, M_PI, 1e-12);

  /* on the meridian, north of zenith */
  radec2azel_gmst(ra, 70.0 * DEG, lon, lat, gmst_for_ha(ra, lon, 0.0), &az, &el);
  CHECK_CLOSE(el, (90.0 - (70.0 - 52.915)) * DEG, 1e-12);
  CHECK_CLOSE(angle_diff_rad(az, 0.0), 0.0, 1e-12);

  /* equatorial observer, source 6h west on the equator: setting due west */
  radec2azel_gmst(ra, 0.0, 0.0, 0.0, gmst_for_ha(ra, 0.0, M_PI / 2), &az, &el);
  CHECK_CLOSE(el, 0.0, 1e-12);
  CHECK_CLOSE(az, 1.5 * M_PI, 1e-12);
}

static void
test_radec2azel_gmst_matches_reference(void) {
  tu_rng r;
  int i;
  tu_rng_seed(&r, 2024);
  for (i = 0; i < 500; i++) {
    double lat = tu_uniform_range(&r, -80, 80) * DEG;
    double lon = tu_uniform_range(&r, -180, 180) * DEG;
    double ra = tu_uniform_range(&r, 0, 360) * DEG;
    double dec = tu_uniform_range(&r, -89, 89) * DEG;
    double ha = tu_uniform_range(&r, -180, 180) * DEG;
    double az, el, raz, rel;
    radec2azel_gmst(ra, dec, lon, lat, gmst_for_ha(ra, lon, ha), &az, &el);
    ref_azel(ha, dec, lat, &raz, &rel);
    CHECK_CLOSE(el, rel, 1e-10);
    CHECK(az >= 0.0 && az < 2.0 * M_PI);
    /* azimuth is ill-defined at the zenith */
    if (rel < 89.0 * DEG) CHECK_CLOSE(angle_diff_rad(az, raz), 0.0, 1e-9);
  }
}

static void
test_radec2azel_consistent_with_gmst_variant(void) {
  const double ra = 2.1, dec = 0.4, lon = 0.12, lat = 0.92;
  double jd, az1, el1, az2, el2, g;
  for (jd = 2459000.3; jd < 2462000.0; jd += 271.7) {
    radec2azel(ra, dec, lon, lat, jd, &az1, &el1);
    jd2gmst(jd, &g);
    radec2azel_gmst(ra, dec, lon, lat, g, &az2, &el2);
    /* the two evaluate the GMST polynomial differently (Horner vs not);
       at ~1e9 s rounding is ~1e-11 rad */
    CHECK_CLOSE(el1, el2, 1e-10);
    CHECK_CLOSE(angle_diff_rad(az1, az2), 0.0, 1e-10);
  }
}

/* ------------------------------------------------------- precession matrix */

static void
test_precession_matrix_identity_at_j2000(void) {
  double Tr[9];
  int i;
  get_precession_params(2451545.0, Tr);
  for (i = 0; i < 9; i++) CHECK_CLOSE(Tr[i], (i % 4 == 0) ? 1.0 : 0.0, 1e-15);
}

static void
test_precession_matrix_is_rotation(void) {
  double Tr[9], jd;
  int i, j, k;
  for (jd = 2415020.0; jd <= 2488070.0; jd += 9131.25) { /* 1900 .. 2100 */
    get_precession_params(jd, Tr);
    for (i = 0; i < 3; i++)
      for (j = 0; j < 3; j++) {
        double s = 0.0;
        for (k = 0; k < 3; k++) s += Tr[3 * k + i] * Tr[3 * k + j];
        CHECK_CLOSE(s, (i == j) ? 1.0 : 0.0, 1e-14);
      }
    double det = Tr[0] * (Tr[4] * Tr[8] - Tr[5] * Tr[7]) - Tr[1] * (Tr[3] * Tr[8] - Tr[5] * Tr[6]) +
                 Tr[2] * (Tr[3] * Tr[7] - Tr[4] * Tr[6]);
    CHECK_CLOSE(det, 1.0, 1e-14);
  }
}

static void
test_precession_angle_rate(void) {
  /* general precession ~50.3"/yr: after 100 yr the pole moves by ~2004" in
     declination; the matrix angle is ~ 5029"/century along the ecliptic */
  double Tr[9];
  get_precession_params(2451545.0 + 36525.0, Tr);
  double cosang = (Tr[0] + Tr[4] + Tr[8] - 1.0) / 2.0;
  double ang_arcsec = acos(cosang) / DEG * 3600.0;
  CHECK_CLOSE(ang_arcsec, 5029.0, 25.0);
}

SC_TEST_LIST = {
  SC_TEST(test_xyz2llh_on_equator),
  SC_TEST(test_xyz2llh_roundtrip_sites),
  SC_TEST(test_jd2gmst_at_j2000),
  SC_TEST(test_jd2gmst_matches_iau1982),
  SC_TEST(test_jd2gmst_sidereal_day),
  SC_TEST(test_radec2azel_gmst_geometric_cases),
  SC_TEST(test_radec2azel_gmst_matches_reference),
  SC_TEST(test_radec2azel_consistent_with_gmst_variant),
  SC_TEST(test_precession_matrix_identity_at_j2000),
  SC_TEST(test_precession_matrix_is_rotation),
  SC_TEST(test_precession_angle_rate),
  SC_TEST_END
};

SC_TEST_MAIN()
