set(paper_datasets kitti eth3d nuscenes waymo modelnet40 all)
if(NOT FPCVO_PAPER_DATASET IN_LIST paper_datasets)
  message(FATAL_ERROR "Unknown FP-CVO paper dataset: ${FPCVO_PAPER_DATASET}")
endif()

set(paper_engine "${FPCVO_PAPER_DATASET}")
if(paper_engine STREQUAL "waymo" OR paper_engine STREQUAL "modelnet40")
  set(paper_engine adaptive)
endif()

set(paper_sources "${PROJECT_SOURCE_DIR}/src/paper")
include("${CMAKE_CURRENT_LIST_DIR}/PaperCudaFlags.cmake")

function(add_paper_runner engine backend entry)
  if(NOT paper_engine STREQUAL "all" AND NOT paper_engine STREQUAL engine)
    return()
  endif()

  if(NOT TARGET "fpcvo_${backend}_backend")
    if(backend STREQUAL "multi")
      add_registration_backend(multi)
    else()
      add_library(fpcvo_legacy_backend STATIC
        "${paper_sources}/legacy/engine/gpu_exact_knn_backend.cu")
      target_include_directories(fpcvo_legacy_backend PRIVATE
        "${paper_sources}/legacy" "${paper_sources}/shared")
      target_compile_definitions(fpcvo_legacy_backend PRIVATE ${FPCVO_PAPER_LEGACY_DEFINITIONS})
      target_compile_options(fpcvo_legacy_backend PRIVATE --expt-relaxed-constexpr)
      target_link_libraries(fpcvo_legacy_backend PRIVATE
        CUDA::cudart Eigen3::Eigen small_gicp::small_gicp)
    endif()
  endif()

  set(engine_sources "${paper_sources}/${engine}")
  set(main "${engine_sources}/${entry}")
  if(NOT EXISTS "${main}")
    set(main "${paper_sources}/shared/${entry}")
  endif()
  set(target "fpcvo_paper_${engine}")
  add_executable("${target}" "${main}")
  target_include_directories("${target}" PRIVATE "${engine_sources}" "${paper_sources}/shared")
  target_include_directories("${target}" SYSTEM PRIVATE ${PCL_INCLUDE_DIRS})
  target_compile_options("${target}" PRIVATE ${PCL_DEFINITIONS})
  target_compile_definitions("${target}" PRIVATE ${ARGN})
  target_link_libraries("${target}" PRIVATE
    "fpcvo_${backend}_backend" CUDA::cudart Eigen3::Eigen OpenMP::OpenMP_CXX
    small_gicp::small_gicp ${PCL_LIBRARIES})
endfunction()

include("${CMAKE_CURRENT_LIST_DIR}/PaperRunnerFlags.cmake")
