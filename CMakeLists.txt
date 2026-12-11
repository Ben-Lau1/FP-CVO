cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures to build")
endif()

project(FPCVO LANGUAGES C CXX CUDA)

option(FPCVO_BUILD_PCD "Build the PCD input adapters in addition to KITTI BIN" ON)
set(FPCVO_PAPER_DATASET "" CACHE STRING
  "Build a paper benchmark runner: kitti, eth3d, nuscenes, waymo, modelnet40, or all")
set_property(CACHE FPCVO_PAPER_DATASET PROPERTY STRINGS
  "" kitti eth3d nuscenes waymo modelnet40 all)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

find_package(CUDAToolkit 12 REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(small_gicp 1.0.1 CONFIG REQUIRED)
find_package(PCL 1.12 REQUIRED COMPONENTS common io filters kdtree)

include(cmake/FrozenFlags.cmake)

function(add_registration_backend mode)
  string(TOUPPER "${mode}" mode_upper)
  set(mode_sources "${PROJECT_SOURCE_DIR}/src/${mode}")
  set(common_sources "${PROJECT_SOURCE_DIR}/src/common")
  set(backend "fpcvo_${mode}_backend")

  add_library("${backend}" STATIC "${mode_sources}/engine/gpu_exact_knn_backend.cu")
  target_include_directories("${backend}" PRIVATE "${mode_sources}" "${common_sources}")
  target_compile_definitions("${backend}" PRIVATE ${FPCVO_${mode_upper}_CUDA_DEFINITIONS})
  target_compile_options("${backend}" PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  target_link_libraries("${backend}" PRIVATE CUDA::cudart Eigen3::Eigen small_gicp::small_gicp)
endfunction()

function(add_registration_mode mode)
  add_registration_backend("${mode}")
  string(TOUPPER "${mode}" mode_upper)
  set(mode_sources "${PROJECT_SOURCE_DIR}/src/${mode}")
  set(common_sources "${PROJECT_SOURCE_DIR}/src/common")
  set(formats bin)
  if(FPCVO_BUILD_PCD)
    list(APPEND formats pcd)
  endif()
  foreach(format IN LISTS formats)
    set(target "fpcvo_${mode}_${format}")
    add_executable("${target}" "${common_sources}/engine/multiresolution_fpn_csk_resident.cpp")
    target_include_directories("${target}" PRIVATE "${mode_sources}" "${common_sources}")
    target_include_directories("${target}" SYSTEM PRIVATE ${PCL_INCLUDE_DIRS})
    target_compile_options("${target}" PRIVATE ${PCL_DEFINITIONS})
    target_compile_definitions("${target}" PRIVATE ${FPCVO_${mode_upper}_HOST_DEFINITIONS})
    target_link_libraries("${target}" PRIVATE
      "fpcvo_${mode}_backend" CUDA::cudart Eigen3::Eigen OpenMP::OpenMP_CXX small_gicp::small_gicp
      ${PCL_LIBRARIES}
    )
    if(format STREQUAL "pcd")
      target_compile_definitions("${target}" PRIVATE GCVO_INPUT_PCD)
    endif()
  endforeach()
endfunction()

if(FPCVO_PAPER_DATASET)
  include(cmake/PaperBuilds.cmake)
else()
  add_registration_mode(single)
  add_registration_mode(multi)
endif()
