/*
 * test_consensus_poly.c - frequency polynomials and consensus Z update,
 * src/lib/Dirac/consensus_poly.c
 *
 * Layouts (from Dirac.h / consensus_poly.c):
 *   B  : Npoly x Nf, column major; B[f*Npoly + k] = basis k at frequency f
 *   Bi : Npoly x Npoly (one per cluster for the *_full variants)
 *   rho: rho[k + f*M] for cluster k, frequency f
 *   z  : z[8N*m + np*8N*M + e]   (e = 0..8N-1, cluster m, poly np)
 *   Z  : Z[8N*Npoly*m + 8N*np + e]
 * and update_global_z computes Z_m(e,:) = z_m(e,:) * Bi.
 */
#include <Dirac.h>

#include "sc_test.h"
#include "test_util.h"

/* A = sum_f w_f B(:,f) B(:,f)^T, Npoly x Npoly column major */
static void
weighted_gram(const double *B, int Npoly, int Nf, const double *w, int wstride, double *A) {
  int f, i, j;
  memset(A, 0, sizeof(double) * Npoly * Npoly);
  for (f = 0; f < Nf; f++)
    for (j = 0; j < Npoly; j++)
      for (i = 0; i < Npoly; i++) A[i + j * Npoly] += w[f * wstride] * B[f * Npoly + i] * B[f * Npoly + j];
}

static void
check_is_inverse(const double *A, const double *Bi, int n, double tol) {
  double *P = tu_calloc((size_t)n * n, sizeof(double));
  int i, j;
  tu_ref_matmul(n, n, n, A, Bi, P);
  for (j = 0; j < n; j++)
    for (i = 0; i < n; i++) CHECK_CLOSE(P[i + j * n], (i == j) ? 1.0 : 0.0, tol);
  free(P);
}

static const double freqs_unsorted[] = {150e6, 115e6, 180e6, 130e6, 165e6, 121e6};
#define NF 6

/* ------------------------------------------------------ setup_polynomials */

static void
test_poly_type0_monomials(void) {
  enum { Npoly = 4 };
  double B[Npoly * NF], f0 = 140e6;
  int f, k;
  setup_polynomials(B, Npoly, NF, (double *)freqs_unsorted, f0, 0);
  for (f = 0; f < NF; f++) {
    double x = (freqs_unsorted[f] - f0) / f0;
    for (k = 0; k < Npoly; k++) CHECK_CLOSE(B[f * Npoly + k], pow(x, k), 1e-15);
  }
}

static void
test_poly_type1_unit_rows(void) {
  enum { Npoly = 3 };
  double B0[Npoly * NF], B1[Npoly * NF], f0 = 140e6;
  int f, k;
  setup_polynomials(B0, Npoly, NF, (double *)freqs_unsorted, f0, 0);
  setup_polynomials(B1, Npoly, NF, (double *)freqs_unsorted, f0, 1);
  for (k = 0; k < Npoly; k++) {
    double n0 = 0.0, n1 = 0.0;
    for (f = 0; f < NF; f++) {
      n0 += B0[f * Npoly + k] * B0[f * Npoly + k];
      n1 += B1[f * Npoly + k] * B1[f * Npoly + k];
    }
    CHECK_CLOSE(n1, 1.0, 1e-14);
    for (f = 0; f < NF; f++) CHECK_CLOSE(B1[f * Npoly + k], B0[f * Npoly + k] / sqrt(n0), 1e-14);
  }
}

/* Bernstein basis: non-negative, partition of unity, and at the lowest /
   highest frequency equal to the first / last unit vector. freqs are not
   sorted and the minimum is not first: this needs a 1-based my_idamin. */
static void
test_poly_type2_bernstein(void) {
  enum { Npoly = 4 };
  double B[Npoly * NF];
  int f, k, fmin = 1, fmax = 2; /* 115 MHz, 180 MHz */
  setup_polynomials(B, Npoly, NF, (double *)freqs_unsorted, 140e6, 2);
  for (f = 0; f < NF; f++) {
    double s = 0.0;
    for (k = 0; k < Npoly; k++) {
      CHECK(B[f * Npoly + k] >= 0.0);
      s += B[f * Npoly + k];
    }
    CHECK_CLOSE(s, 1.0, 1e-14);
  }
  for (k = 0; k < Npoly; k++) {
    CHECK_CLOSE(B[fmin * Npoly + k], (k == 0) ? 1.0 : 0.0, 1e-14);
    CHECK_CLOSE(B[fmax * Npoly + k], (k == Npoly - 1) ? 1.0 : 0.0, 1e-14);
  }
  /* binomial weights: middle of the band (x=0.5) -> C(3,k)/8 */
  double freqs2[3] = {115e6, 180e6, 147.5e6}, B2[Npoly * 3];
  setup_polynomials(B2, Npoly, 3, freqs2, 140e6, 2);
  CHECK_CLOSE(B2[2 * Npoly + 0], 1.0 / 8, 1e-14);
  CHECK_CLOSE(B2[2 * Npoly + 1], 3.0 / 8, 1e-14);
  CHECK_CLOSE(B2[2 * Npoly + 2], 3.0 / 8, 1e-14);
  CHECK_CLOSE(B2[2 * Npoly + 3], 1.0 / 8, 1e-14);
}

static void
test_poly_type3_mixed_terms(void) {
  enum { Npoly = 5 };
  double B[Npoly * NF], f0 = 140e6;
  int f;
  setup_polynomials(B, Npoly, NF, (double *)freqs_unsorted, f0, 3);
  for (f = 0; f < NF; f++) {
    double x = (freqs_unsorted[f] - f0) / f0, y = f0 / freqs_unsorted[f] - 1.0;
    CHECK_CLOSE(B[f * Npoly + 0], 1.0, 0.0);
    CHECK_CLOSE(B[f * Npoly + 1], x, 1e-15);
    CHECK_CLOSE(B[f * Npoly + 2], y, 1e-15);
    CHECK_CLOSE(B[f * Npoly + 3], x * x, 1e-15);
    CHECK_CLOSE(B[f * Npoly + 4], y * y, 1e-15);
  }
}

/* ------------------------------------------------------ find_prod_inverse */

static void
test_prod_inverse_full_rank(void) {
  enum { Npoly = 3 };
  double B[Npoly * NF], Bi[Npoly * Npoly], A[Npoly * Npoly];
  double w[NF] = {1.0, 0.5, 2.0, 1.0, 0.25, 1.5};
  setup_polynomials(B, Npoly, NF, (double *)freqs_unsorted, 140e6, 1);
  find_prod_inverse(B, Bi, Npoly, NF, w);
  weighted_gram(B, Npoly, NF, w, 1, A);
  check_is_inverse(A, Bi, Npoly, 1e-9);
}

/* fewer frequencies than terms: the result must be the pseudo-inverse */
static void
test_prod_inverse_rank_deficient(void) {
  enum { Npoly = 4, Nf = 2 };
  double freqs[Nf] = {120e6, 160e6}, w[Nf] = {1.0, 1.0};
  double B[Npoly * Nf], Bi[Npoly * Npoly], A[Npoly * Npoly], T[Npoly * Npoly], ABA[Npoly * Npoly];
  setup_polynomials(B, Npoly, Nf, freqs, 140e6, 1);
  find_prod_inverse(B, Bi, Npoly, Nf, w);
  weighted_gram(B, Npoly, Nf, w, 1, A);
  /* Moore-Penrose: A Bi A = A and Bi A Bi = Bi */
  tu_ref_matmul(Npoly, Npoly, Npoly, A, Bi, T);
  tu_ref_matmul(Npoly, Npoly, Npoly, T, A, ABA);
  CHECK_ARRAY_CLOSE(ABA, A, Npoly * Npoly, 1e-10, 1e-10);
  tu_ref_matmul(Npoly, Npoly, Npoly, Bi, A, T);
  tu_ref_matmul(Npoly, Npoly, Npoly, T, Bi, ABA);
  CHECK_ARRAY_CLOSE(ABA, Bi, Npoly * Npoly, 1e-8, 1e-8);
}

static void
test_prod_inverse_full_per_cluster(void) {
  enum { Npoly = 3, M = 5 };
  double B[Npoly * NF], Bi[M * Npoly * Npoly], Bref[Npoly * Npoly], rho[M * NF], col[NF];
  tu_rng r;
  int k, f, Nt;
  tu_rng_seed(&r, 3);
  tu_fill_uniform(&r, rho, M * NF, 0.5, 5.0);
  setup_polynomials(B, Npoly, NF, (double *)freqs_unsorted, 140e6, 0);
  for (Nt = 1; Nt <= 8; Nt *= 2) {
    memset(Bi, 0, sizeof(Bi));
    find_prod_inverse_full(B, Bi, Npoly, NF, M, rho, Nt);
    for (k = 0; k < M; k++) {
      for (f = 0; f < NF; f++) col[f] = rho[k + f * M];
      find_prod_inverse(B, Bref, Npoly, NF, col);
      CHECK_ARRAY_CLOSE(&Bi[k * Npoly * Npoly], Bref, Npoly * Npoly, 1e-9, 1e-9);
    }
  }
}

static void
test_prod_inverse_full_fed_adds_alpha(void) {
  enum { Npoly = 4, M = 3, Nf = 2 }; /* rank deficient: alpha makes it invertible */
  double freqs[Nf] = {120e6, 160e6};
  double B[Npoly * Nf], Bi[M * Npoly * Npoly], A[Npoly * Npoly], rho[M * Nf];
  double alpha[M] = {0.1, 1.0, 10.0};
  int k, i, Nt;
  for (i = 0; i < M * Nf; i++) rho[i] = 1.0 + i;
  setup_polynomials(B, Npoly, Nf, freqs, 140e6, 1);
  for (Nt = 1; Nt <= 4; Nt++) {
    find_prod_inverse_full_fed(B, Bi, Npoly, Nf, M, rho, alpha, Nt);
    for (k = 0; k < M; k++) {
      weighted_gram(B, Npoly, Nf, &rho[k], M, A);
      for (i = 0; i < Npoly; i++) A[i + i * Npoly] += alpha[k];
      check_is_inverse(A, &Bi[k * Npoly * Npoly], Npoly, 1e-9);
    }
  }
}

/* ------------------------------------------------------- update_global_z */

static void
ref_update_z(double *Z, int N, int M, int Npoly, const double *z, const double *Bi, int per_cluster) {
  int m, np, k, e;
  for (m = 0; m < M; m++) {
    const double *Bm = per_cluster ? &Bi[m * Npoly * Npoly] : Bi;
    for (np = 0; np < Npoly; np++)
      for (e = 0; e < 8 * N; e++) {
        double s = 0.0;
        for (k = 0; k < Npoly; k++) s += z[8 * N * m + k * 8 * N * M + e] * Bm[k + np * Npoly];
        Z[8 * N * Npoly * m + 8 * N * np + e] = s;
      }
  }
}

static void
test_update_global_z_matches_reference(void) {
  enum { N = 3, M = 2, Npoly = 3, L = 8 * N * M * Npoly };
  double z[L], Z[L], Zref[L], Bi[Npoly * Npoly];
  tu_rng r;
  tu_rng_seed(&r, 17);
  tu_fill_normal(&r, z, L);
  tu_fill_normal(&r, Bi, Npoly * Npoly);
  update_global_z(Z, N, M, Npoly, z, Bi);
  ref_update_z(Zref, N, M, Npoly, z, Bi, 0);
  CHECK_ARRAY_CLOSE(Z, Zref, L, 1e-13, 1e-13);
}

static void
test_update_global_z_multi_matches_reference(void) {
  enum { N = 2, M = 5, Npoly = 2, L = 8 * N * M * Npoly };
  double z[L], Z[L], Zref[L], Bi[M * Npoly * Npoly];
  tu_rng r;
  int Nt;
  tu_rng_seed(&r, 18);
  tu_fill_normal(&r, z, L);
  tu_fill_normal(&r, Bi, M * Npoly * Npoly);
  ref_update_z(Zref, N, M, Npoly, z, Bi, 1);
  for (Nt = 1; Nt <= 8; Nt++) {
    memset(Z, 0, sizeof(Z));
    update_global_z_multi(Z, N, M, Npoly, z, Bi, Nt);
    CHECK_ARRAY_CLOSE(Z, Zref, L, 1e-13, 1e-13);
  }
}

/* End-to-end consensus: J_f = sum_k B[f,k] Z_k for known Z, then
   z_k = sum_f w_f B[f,k] J_f and Z = z Bi must give back Z. */
static void
test_consensus_recovers_polynomial_solution(void) {
  enum { N = 2, M = 2, Npoly = 3, E = 8 * N };
  double B[Npoly * NF], Bi[Npoly * Npoly], w[NF];
  double Ztrue[E * Npoly * M], Z[E * Npoly * M], z[E * M * Npoly];
  tu_rng r;
  int f, m, k, e;
  tu_rng_seed(&r, 19);
  tu_fill_normal(&r, Ztrue, E * Npoly * M);
  tu_fill_uniform(&r, w, NF, 0.5, 1.5);
  setup_polynomials(B, Npoly, NF, (double *)freqs_unsorted, 140e6, 2);
  find_prod_inverse(B, Bi, Npoly, NF, w);

  memset(z, 0, sizeof(z));
  for (f = 0; f < NF; f++)
    for (m = 0; m < M; m++)
      for (e = 0; e < E; e++) {
        double J = 0.0;
        for (k = 0; k < Npoly; k++) J += B[f * Npoly + k] * Ztrue[E * Npoly * m + E * k + e];
        for (k = 0; k < Npoly; k++) z[E * m + k * E * M + e] += w[f] * B[f * Npoly + k] * J;
      }
  update_global_z(Z, N, M, Npoly, z, Bi);
  CHECK_ARRAY_CLOSE(Z, Ztrue, E * Npoly * M, 1e-8, 1e-8);
}

/* ------------------------------------------------------ soft_threshold_z */

static void
test_soft_threshold(void) {
  enum { N = 50 };
  double z0[N], z[N];
  tu_rng r;
  int i, Nt;
  tu_rng_seed(&r, 20);
  tu_fill_normal(&r, z0, N);
  z0[0] = 0.5;  /* exactly at threshold -> 0 */
  z0[1] = -0.5;
  for (Nt = 1; Nt <= 64; Nt *= 4) {
    memcpy(z, z0, sizeof(z));
    soft_threshold_z(z, N, 0.5, Nt);
    for (i = 0; i < N; i++) {
      double want = z0[i] > 0.5 ? z0[i] - 0.5 : (z0[i] < -0.5 ? z0[i] + 0.5 : 0.0);
      CHECK_CLOSE(z[i], want, 0.0);
    }
  }
}

SC_TEST_LIST = {
  SC_TEST(test_poly_type0_monomials),
  SC_TEST(test_poly_type1_unit_rows),
  SC_TEST(test_poly_type2_bernstein),
  SC_TEST(test_poly_type3_mixed_terms),
  SC_TEST(test_prod_inverse_full_rank),
  SC_TEST(test_prod_inverse_rank_deficient),
  SC_TEST(test_prod_inverse_full_per_cluster),
  SC_TEST(test_prod_inverse_full_fed_adds_alpha),
  SC_TEST(test_update_global_z_matches_reference),
  SC_TEST(test_update_global_z_multi_matches_reference),
  SC_TEST(test_consensus_recovers_polynomial_solution),
  SC_TEST(test_soft_threshold),
  SC_TEST_END
};

SC_TEST_MAIN()
