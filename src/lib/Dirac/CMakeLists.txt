message("-------------------------------------")
message (STATUS "Configuring lib/Dirac")

# Common objects
set (objects
    admm_solve
    clmfit
    manifold_average
    mdl
    myblas
    rtr_solve
    rtr_solve_robust_admm
    updatenu
    fista
    baseline_utils
    pngoutput
)

if(HAVE_CUDA)
    message (STATUS "Compiling lib/Dirac with CUDA support.")

    # objects only for gpu version
    set (extra_objects
        barrier
        clmfit_fl
        consensus_poly
        load_balance
        rtr_solve_cuda
        rtr_solve_robust_admm_cuda
        rtr_solve_robust_cuda
        robustlm
    )

    set (extra_objects_cuda
        clmfit_cuda
        lbfgs_cuda
        lmfit_cuda
        manifold_fl
        mderiv
        mderiv_fl
        robust
        robust_fl
        oslmfit
	lbfgs_minibatch_cuda
	robust_batchmode_lbfgs_cuda
  lbfgs_multifreq
    )

    set(objects ${objects} ${extra_objects})

    message (STATUS "Extra CUDA objects ... = ${extra_objects_cuda}")

    message (STATUS "lib/Dirac objects --> ${objects}")

    #foreach (object ${objects})
    #    add_library(${object} SHARED ${object}.c)
    #    SET_TARGET_PROPERTIES(${object} PROPERTIES SOVERSION 0.0)
    #endforeach (object)

    #    foreach (object ${extra_objects_cuda})
    #    file(GLOB CUDA_SRC_FILE ${object}.*)
    #    CUDA_ADD_LIBRARY(${object} SHARED ${CUDA_SRC_FILE})
    #endforeach (object)

    set(objects ${objects} ${extra_objects_cuda})

    foreach (object ${objects})
        file(GLOB SRC_FILE ${object}.*)
        set(CUDA_SRC_FILES ${CUDA_SRC_FILES} ${SRC_FILE})
    endforeach (object)


    CUDA_INCLUDE_DIRECTORIES(${CMAKE_CURRENT_SOURCE_DIR})
    CUDA_ADD_LIBRARY(dirac ${CUDA_SRC_FILES} Dirac.h)
    # CUDA_ADD_LIBRARY makes a static library: record what it needs, so
    # anything linking it (e.g. the unit tests) gets LAPACK/BLAS/CUDA after it
    target_link_libraries(dirac
       ${LAPACK_LIBRARIES}
       ${BLAS_LIBRARIES}
       ${CUDA_CUBLAS_LIBRARIES}
       ${CUDA_cusolver_LIBRARY}
       ${CUDA_cudadevrt_LIBRARY}
       ${NVML_LIB_PATH}
       ${CMAKE_THREAD_LIBS_INIT}
       m)

    SET_TARGET_PROPERTIES(dirac PROPERTIES SOVERSION 0.0)
    SET_TARGET_PROPERTIES(dirac PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    if(${CMAKE_VERSION} VERSION_GREATER_EQUAL "3.18")
      SET_TARGET_PROPERTIES(dirac PROPERTIES CUDA_ARCHITECTURES native)
    endif()


else()
    # objects only for cpu version
    set (extra_objects
        lmfit
        consensus_poly
        lbfgs
        robust_batchmode_lbfgs
        robust_lbfgs
        robustlm
        rtr_solve_robust
        lbfgsb
    )
    set(objects ${objects} ${extra_objects})

    message (STATUS "lib/Dirac objects --> ${objects}")

    include_directories(${CMAKE_CURRENT_SOURCE_DIR})
    #foreach (object ${objects})
    #    file(GLOB SRC_FILE ${object}.*)
    #    add_library(${object} ${SRC_FILE})
    #    SET_TARGET_PROPERTIES(${object} PROPERTIES SOVERSION 0.0)
    #endforeach (object)

    add_library(dirac SHARED ${objects} Dirac.h)
    #add_library(dirac-static STATIC ${objects} Dirac.h)
    SET_TARGET_PROPERTIES(dirac PROPERTIES SOVERSION 0.0)
    # for newer cmake
    #target_link_options(dirac PRIVATE ${BLAS_LINKER_FLAGS})
    #target_link_options(dirac PRIVATE "LINKER:-as-needed")
    target_link_libraries(dirac PUBLIC m ${CMAKE_THREAD_LIBS_INIT}
       ${BLAS_LIBRARIES}
       ${LAPACK_LIBRARIES})

endif()

message("-------------------------------------")
