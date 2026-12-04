/*
 * test_updatenu.c - Student's t degrees-of-freedom update, src/lib/Dirac/updatenu.c
 *
 * update_nu() evaluates, on the grid nu_k = nulow + k*deltanu,
 *   deltanu = (nuhigh-nulow)/Nd, k = 0..Nd-1,
 * the function
 *   q(nu) = psi((nu_old+p)/2) - ln((nu_old+p)/2) - psi(nu/2) + ln(nu/2) + logsumw + 1
 * and returns the grid point where |q| is smallest.
 *
 * We choose logsumw so that the root lies exactly on a known grid point and
 * check that this point is returned (not its neighbour).
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

/* reference digamma: recurrence up to x>=10, then asymptotic series */
static double
ref_digamma(double x) {
  double r = 0.0;
  while (x < 10.0) {
    r -= 1.0 / x;
    x += 1.0;
  }
  double f = 1.0 / (x * x);
  return r + log(x) - 0.5 / x -
         f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
}

/* logsumw that puts the root of q() at nu_root */
static double
logsumw_for_root(double nu_root, double nu_old, int p) {
  double a = ref_digamma((nu_old + p) * 0.5) - log((nu_old + p) * 0.5);
  double b = -ref_digamma(nu_root * 0.5) + log(nu_root * 0.5);
  return -(a + b + 1.0);
}

static void
test_ref_digamma_known_values(void) {
  /* psi(1) = -gamma, psi(1/2) = -gamma - 2 ln 2 */
  const double euler = 0.57721566490153286;
  CHECK_CLOSE(ref_digamma(1.0), -euler, 1e-12);
  CHECK_CLOSE(ref_digamma(0.5), -euler - 2.0 * log(2.0), 1e-12);
  CHECK_CLOSE(ref_digamma(10.0) - ref_digamma(9.0), 1.0 / 9.0, 1e-13);
}

static void
check_root_on_grid(int Nd, int Nt, double nulow, double nuhigh, int k, int p) {
  double deltanu = (nuhigh - nulow) / (double)Nd;
  double nu_root = nulow + k * deltanu;
  double nu_old = 5.0;
  double lsw = logsumw_for_root(nu_root, nu_old, p);
  double nu = update_nu(lsw, Nd, Nt, nulow, nuhigh, p, nu_old);
  CHECK_CLOSE(nu, nu_root, 0.25 * deltanu);
}

static void
test_update_nu_returns_grid_root(void) {
  int Nt;
  for (Nt = 1; Nt <= 8; Nt *= 2) {
    check_root_on_grid(30, Nt, 2.0, 32.0, 10, 1);
    check_root_on_grid(30, Nt, 2.0, 32.0, 10, 8);
    check_root_on_grid(30, Nt, 2.0, 32.0, 1, 1);   /* near lower end */
    check_root_on_grid(30, Nt, 2.0, 32.0, 29, 1);  /* last grid point */
    check_root_on_grid(50, Nt, 2.0, 12.0, 25, 8);
  }
}

static void
test_update_nu_root_at_lower_bound(void) {
  /* grid point k=0 is nulow itself */
  check_root_on_grid(30, 1, 2.0, 32.0, 0, 1);
  check_root_on_grid(30, 4, 2.0, 32.0, 0, 8);
}

static void
test_update_nu_stays_in_range(void) {
  /* far-away roots clamp to the grid */
  double nu;
  nu = update_nu(-50.0, 30, 4, 2.0, 32.0, 1, 5.0);
  CHECK(nu >= 2.0 && nu < 32.0);
  nu = update_nu(+50.0, 30, 4, 2.0, 32.0, 1, 5.0);
  CHECK(nu >= 2.0 && nu < 32.0);
}

static void
test_update_nu_small_grid_single_thread(void) {
  /* Nt=1 with a tiny grid used to halve Nt to 0 and divide by zero */
  double nu = update_nu(logsumw_for_root(2.0, 5.0, 1), 2, 1, 2.0, 4.0, 1, 5.0);
  CHECK_CLOSE(nu, 2.0, 0.5);
}

SC_TEST_LIST = {
  SC_TEST(test_ref_digamma_known_values),
  SC_TEST(test_update_nu_returns_grid_root),
  SC_TEST(test_update_nu_root_at_lower_bound),
  SC_TEST(test_update_nu_stays_in_range),
  SC_TEST(test_update_nu_small_grid_single_thread),
  SC_TEST_END
};

SC_TEST_MAIN()
