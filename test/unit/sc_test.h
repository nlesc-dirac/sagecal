/*
 * sc_test.h - minimal single-header unit test harness for SAGECal (C99).
 *
 * Usage (one test executable per .c file):
 *
 *   #include "sc_test.h"
 *
 *   static void test_something(void) {
 *     CHECK(1 + 1 == 2);
 *     CHECK_CLOSE(0.1 + 0.2, 0.3, 1e-12);
 *     REQUIRE(ptr != NULL);      // aborts this test on failure
 *   }
 *
 *   SC_TEST_LIST = {
 *     SC_TEST(test_something),
 *     SC_TEST_END
 *   };
 *   SC_TEST_MAIN()
 *
 * Command line of the resulting executable:
 *   ./test_x            run all tests
 *   ./test_x name ...   run only tests whose name contains one of the args
 *   ./test_x --list     list test names
 *
 * Exit status: 0 all passed, 1 any failure, SC_SKIP_CODE (77) if every test
 * that ran was skipped (CTest is configured to report that as "skipped").
 */
#ifndef SC_TEST_H
#define SC_TEST_H

#include <complex.h>
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SC_SKIP_CODE 77

typedef struct {
  const char *name;
  void (*fn)(void);
} sc_test_entry;

/* per-run state, one copy per test executable */
static int sc__failures_in_test;
static int sc__checks;
static int sc__skipped;
static jmp_buf sc__abort;

static void
sc__report(const char *file, int line, const char *fmt, ...)
#if defined(__GNUC__)
  __attribute__((format(printf, 3, 4)))
#endif
  ;

#include <stdarg.h>
static void
sc__report(const char *file, int line, const char *fmt, ...) {
  va_list ap;
  fprintf(stderr, "  %s:%d: ", file, line);
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
  fputc('\n', stderr);
  sc__failures_in_test++;
}

/* |a-b| <= atol + rtol*max(|a|,|b|) ; NaN never compares close */
static int
sc_close(double a, double b, double atol, double rtol) {
  if (isnan(a) || isnan(b)) return 0;
  if (a == b) return 1; /* also handles equal infinities */
  double d = fabs(a - b);
  double s = fmax(fabs(a), fabs(b));
  return d <= atol + rtol * s;
}

/* ------------------------------------------------------------------ checks */

#define CHECK(cond)                                                        \
  do {                                                                     \
    sc__checks++;                                                          \
    if (!(cond)) sc__report(__FILE__, __LINE__, "CHECK failed: %s", #cond); \
  } while (0)

#define REQUIRE(cond)                                                        \
  do {                                                                       \
    sc__checks++;                                                            \
    if (!(cond)) {                                                           \
      sc__report(__FILE__, __LINE__, "REQUIRE failed: %s", #cond);           \
      longjmp(sc__abort, 1);                                                 \
    }                                                                        \
  } while (0)

#define CHECK_EQ_INT(a, b)                                                   \
  do {                                                                       \
    long long sc_a_ = (long long)(a), sc_b_ = (long long)(b);                \
    sc__checks++;                                                            \
    if (sc_a_ != sc_b_)                                                      \
      sc__report(__FILE__, __LINE__, "CHECK_EQ_INT failed: %s == %s (%lld vs %lld)", \
                 #a, #b, sc_a_, sc_b_);                                      \
  } while (0)

/* absolute tolerance */
#define CHECK_CLOSE(a, b, tol) CHECK_CLOSE_RTOL(a, b, tol, 0.0)

/* absolute + relative tolerance */
#define CHECK_CLOSE_RTOL(a, b, atol, rtol)                                   \
  do {                                                                       \
    double sc_a_ = (double)(a), sc_b_ = (double)(b);                         \
    sc__checks++;                                                            \
    if (!sc_close(sc_a_, sc_b_, (atol), (rtol)))                             \
      sc__report(__FILE__, __LINE__,                                         \
                 "CHECK_CLOSE failed: %s ~ %s (%.17g vs %.17g, diff %.3g)",   \
                 #a, #b, sc_a_, sc_b_, fabs(sc_a_ - sc_b_));                 \
  } while (0)

#define CHECK_CLOSE_C(a, b, tol)                                             \
  do {                                                                       \
    complex double sc_a_ = (a), sc_b_ = (b);                                 \
    sc__checks++;                                                            \
    if (!(cabs(sc_a_ - sc_b_) <= (tol)))                                     \
      sc__report(__FILE__, __LINE__,                                         \
                 "CHECK_CLOSE_C failed: %s ~ %s ((%.12g%+.12gi) vs (%.12g%+.12gi))", \
                 #a, #b, creal(sc_a_), cimag(sc_a_), creal(sc_b_), cimag(sc_b_)); \
  } while (0)

/* element-wise, reports only the first mismatch */
#define CHECK_ARRAY_CLOSE(a, b, n, atol, rtol)                               \
  do {                                                                       \
    const double *sc_pa_ = (a), *sc_pb_ = (b);                               \
    long sc_n_ = (long)(n), sc_i_;                                           \
    sc__checks++;                                                            \
    for (sc_i_ = 0; sc_i_ < sc_n_; sc_i_++) {                                \
      if (!sc_close(sc_pa_[sc_i_], sc_pb_[sc_i_], (atol), (rtol))) {         \
        sc__report(__FILE__, __LINE__,                                       \
                   "CHECK_ARRAY_CLOSE failed: %s[%ld] ~ %s[%ld] (%.17g vs %.17g)", \
                   #a, sc_i_, #b, sc_i_, sc_pa_[sc_i_], sc_pb_[sc_i_]);      \
        break;                                                               \
      }                                                                      \
    }                                                                        \
  } while (0)

/* mark the current test as skipped and leave it */
#define SC_SKIP(msg)                                                         \
  do {                                                                       \
    fprintf(stderr, "  skipped: %s\n", (msg));                               \
    sc__skipped = 1;                                                         \
    longjmp(sc__abort, 2);                                                   \
  } while (0)

/* ---------------------------------------------------------------- registry */

#define SC_TEST(fn) { #fn, fn }
#define SC_TEST_END { NULL, NULL }
#define SC_TEST_LIST static const sc_test_entry sc__tests[]

static int
sc__selected(const char *name, int argc, char **argv) {
  int i, any = 0;
  for (i = 1; i < argc; i++) {
    if (argv[i][0] == '-') continue;
    any = 1;
    if (strstr(name, argv[i])) return 1;
  }
  return !any;
}

static int
sc__run(const sc_test_entry *tests, int argc, char **argv) {
  int i, ran = 0, failed = 0, skipped = 0;
  for (i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--list")) {
      const sc_test_entry *t;
      for (t = tests; t->name; t++) printf("%s\n", t->name);
      return 0;
    }
  }
  const sc_test_entry *t;
  for (t = tests; t->name; t++) {
    if (!sc__selected(t->name, argc, argv)) continue;
    sc__failures_in_test = 0;
    sc__skipped = 0;
    ran++;
    fprintf(stderr, "[ RUN  ] %s\n", t->name);
    if (setjmp(sc__abort) == 0) t->fn();
    if (sc__skipped && sc__failures_in_test == 0) {
      skipped++;
      fprintf(stderr, "[ SKIP ] %s\n", t->name);
    } else if (sc__failures_in_test) {
      failed++;
      fprintf(stderr, "[ FAIL ] %s (%d failed check(s))\n", t->name, sc__failures_in_test);
    } else {
      fprintf(stderr, "[  OK  ] %s\n", t->name);
    }
  }
  fprintf(stderr, "%d test(s) run, %d failed, %d skipped, %d check(s)\n",
          ran, failed, skipped, sc__checks);
  if (ran == 0) {
    fprintf(stderr, "no test matched the given filter\n");
    return 1;
  }
  if (failed) return 1;
  if (skipped == ran) return SC_SKIP_CODE;
  return 0;
}

#define SC_TEST_MAIN()                                                       \
  int main(int argc, char **argv) { return sc__run(sc__tests, argc, argv); }

#endif /* SC_TEST_H */
