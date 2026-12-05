# SAGECal unit tests

Unit tests for `libdirac` and `libdirac-radio`, run through CTest.

## Build and run

```console
cmake -S . -B build -DLIB_ONLY=ON        # LIB_ONLY skips casacore/wcslib, fastest
cmake --build build
ctest --test-dir build --output-on-failure
```

- Tests are built by default; pass `-DBUILD_TESTING=OFF` to skip them.
- Run a subset by label: `ctest --test-dir build -L unit` (labels: `unit`, `slow`, `cuda`, `integration`).
- Run one executable directly: `build/test/unit/test_harness`.
  - `--list` lists the test cases.
  - Any other argument runs only the cases whose name contains it, e.g. `test_harness dgemm`.
- Test binaries go to `build/test/unit/`, not `dist/bin`, so `make install` never installs them.

## Writing a test

1. Create `test/unit/test_<area>.c`:

   ```c
   #include <Dirac.h>
   #include "sc_test.h"
   #include "test_util.h"

   static void test_ddot_matches_loop(void) {
     tu_rng r; tu_rng_seed(&r, 1);
     double x[10], y[10], ref = 0.0;
     tu_fill_normal(&r, x, 10); tu_fill_normal(&r, y, 10);
     for (int i = 0; i < 10; i++) ref += x[i] * y[i];
     CHECK_CLOSE_RTOL(my_ddot(10, x, y), ref, 1e-12, 1e-12);
   }

   SC_TEST_LIST = { SC_TEST(test_ddot_matches_loop), SC_TEST_END };
   SC_TEST_MAIN()
   ```

2. Register it in `test/unit/CMakeLists.txt`:

   ```cmake
   sagecal_add_unit_test(test_<area>)                       # links libdirac
   sagecal_add_unit_test(test_readsky LIBS dirac-radio)     # also libdirac-radio
   sagecal_add_unit_test(test_solvers LABELS slow TIMEOUT 300)
   ```

Tests run with `test/unit/` as the working directory, so put small input files under `test/unit/fixtures/` and open them with relative paths.

## What's available

**`sc_test.h`** is a tiny built-in harness with no external dependency.

- `CHECK(cond)`, `CHECK_EQ_INT(a,b)`: record a failure and continue.
- `REQUIRE(cond)`: record a failure and stop the current test case.
- `CHECK_CLOSE(a,b,atol)`, `CHECK_CLOSE_RTOL(a,b,atol,rtol)`, `CHECK_CLOSE_C(za,zb,tol)`, `CHECK_ARRAY_CLOSE(a,b,n,atol,rtol)`: numeric comparisons. NaN never compares close.
- `SC_SKIP("reason")`: skip a case. If every case in an executable skips, it exits with 77, which CTest reports as *skipped* rather than failed.

**`test_util.h`** holds the shared helpers.

- `tu_rng`, `tu_uniform`, `tu_normal`, `tu_fill_*`: a seeded random generator, so the same seed gives the same numbers on every platform.
- `tu_ref_matmul`, `tu_norm2`, `tu_max_abs_diff`: naive reference implementations.
- `tu_random_jones`, `tu_jones_get`, `tu_jones_set`: Jones matrices in SAGECal's 8N layout, `p[8s+2k], p[8s+2k+1]` = re/im of element k of station s.
- `tu_gradient_error(cost, grad, p, m, adata, h)`: a central-difference gradient check for the `lbfgs_fit` cost/gradient signatures.

## Guidelines

- Use a fixed seed in every test; never call `time()` or `rand()`.
- Keep each executable under a few seconds. Mark anything longer with `LABELS slow`.
- For threaded routines, test with `Nt = 1` and with `Nt` larger than the work size.

## GPU, sanitizer and integration tests

- **`test_cuda`** (label `cuda`, built only with `-DHAVE_CUDA=ON`) runs the GPU prediction, residual and coherency routines on the same inputs as the CPU ones and requires agreement to `1e-3` of the largest visibility, since the kernels partly use single precision. It also checks the GPU disk model against `2 J1(x)/x` and that `select_work_gpu()` returns a device that exists. It skips (exit 77) on machines without a GPU, such as the hosted CI runners.

  ```console
  cmake -S . -B build-cuda -DHAVE_CUDA=ON && cmake --build build-cuda
  ctest --test-dir build-cuda -L cuda --output-on-failure
  ```

- **`test_barrier`** covers `barrier.c`. CPU builds compile the source into the test directly, because the library only includes it in CUDA builds.
- **`integration_sm_ms`** (label `integration`, full build only, i.e. `LIB_ONLY=OFF`) untars `test/Calibration/sm.ms.tar` into `<build>/test/integration`, runs `sagecal` (or `sagecal_gpu`) with the options from `dosage.sh`, and checks the residuals against the recorded run in `sm.ms.output`. It checks for finite residuals, a 10x drop on the first solve, no interval getting worse, and a median final residual below 0.02 (the reference is about 0.0065). The script lives in `integration/run_sm_ms.sh`.

  ```console
  ctest --test-dir build -L integration --output-on-failure
  ```

- **Sanitizers**: the CI `sanitizers` job builds with `LIB_ONLY=ON`, Debug, `-fsanitize=address,undefined`, and runs `ctest -L unit`. To do the same locally:

  ```console
  cmake -S . -B build-asan -DLIB_ONLY=ON -DCMAKE_BUILD_TYPE=Debug \
        -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
  cmake --build build-asan && ctest --test-dir build-asan -L unit
  ```
