# Unit tests for libdirac / libdirac-radio.
# Enabled from the top-level CMakeLists.txt when BUILD_TESTING is ON (default).
#
#   cmake -S . -B build -DLIB_ONLY=ON      # fastest: no casacore needed
#   cmake --build build
#   ctest --test-dir build --output-on-failure
#   ctest --test-dir build -L unit          # run by label
#
# Labels: unit (all), slow, cuda, integration.

message(STATUS "Configuring unit tests (test/unit)")

# Common include paths / link libraries for every test executable.
add_library(sagecal_test_common INTERFACE)
target_include_directories(sagecal_test_common INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/src/lib/Dirac
  ${CMAKE_SOURCE_DIR}/src/lib/Radio)

set(SAGECAL_TEST_LIBS
  dirac
  ${LAPACK_LIBRARIES}
  ${BLAS_LIBRARIES}
  Threads::Threads
  m)

if(HAVE_CUDA)
  target_include_directories(sagecal_test_common INTERFACE ${CUDA_INCLUDE_DIRS})
  list(APPEND SAGECAL_TEST_LIBS
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_cusolver_LIBRARY}
    ${CUDA_cudadevrt_LIBRARY}
    ${NVML_LIB_PATH})
endif()

target_link_libraries(sagecal_test_common INTERFACE ${SAGECAL_TEST_LIBS})

# Test binaries go to <build>/test/unit, NOT dist/bin (dist/ is installed).
set(SAGECAL_TEST_OUTPUT_DIR ${CMAKE_BINARY_DIR}/test/unit)

# sagecal_add_unit_test(<name>
#     SOURCES <files...>
#     [LIBS <extra libs...>]      e.g. dirac-radio
#     [LABELS <labels...>]        "unit" is always added
#     [TIMEOUT <seconds>])        default 60
function(sagecal_add_unit_test name)
  cmake_parse_arguments(T "" "TIMEOUT" "SOURCES;LIBS;LABELS" ${ARGN})
  if(NOT T_SOURCES)
    set(T_SOURCES ${name}.c)
  endif()
  if(NOT T_TIMEOUT)
    set(T_TIMEOUT 60)
  endif()

  add_executable(${name} ${T_SOURCES})
  target_link_libraries(${name} PRIVATE ${T_LIBS} sagecal_test_common)
  set_target_properties(${name} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${SAGECAL_TEST_OUTPUT_DIR}
    C_STANDARD 99
    C_EXTENSIONS ON)

  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES
    LABELS "unit;${T_LABELS}"
    TIMEOUT ${T_TIMEOUT}
    SKIP_RETURN_CODE 77
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

# ----------------------------------------------------------------- tests
sagecal_add_unit_test(test_harness)

# Phase 1: leaf functions
sagecal_add_unit_test(test_myblas)
sagecal_add_unit_test(test_baselines)
sagecal_add_unit_test(test_updatenu)
sagecal_add_unit_test(test_transforms LIBS dirac-radio)
sagecal_add_unit_test(test_textparse LIBS dirac-radio)

# Phase 2: maths building blocks and sky model reading
sagecal_add_unit_test(test_consensus_poly)
sagecal_add_unit_test(test_manifold)
sagecal_add_unit_test(test_fista)
if(GLIB_PKG_FOUND) # readsky.c is only built with glib
  sagecal_add_unit_test(test_readsky LIBS dirac-radio)
endif()

# Phase 3: solvers. CPU builds only: with CUDA, lmfit.c/lbfgs.c/lbfgsb.c are
# replaced by GPU versions (and lbfgs_fit has a different signature).
if(NOT HAVE_CUDA)
  sagecal_add_unit_test(test_lbfgs)
  sagecal_add_unit_test(test_calibration LABELS slow TIMEOUT 300)
endif()

# Phase 4: prediction, residuals, shapelets, beams (libdirac-radio, CPU code)
sagecal_add_unit_test(test_predict LIBS dirac-radio)
sagecal_add_unit_test(test_residual LIBS dirac-radio)
sagecal_add_unit_test(test_shapelet LIBS dirac-radio)
sagecal_add_unit_test(test_beams LIBS dirac-radio)
