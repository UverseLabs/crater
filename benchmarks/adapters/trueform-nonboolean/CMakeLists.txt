cmake_minimum_required(VERSION 3.24)
project(boolcompute_trueform_nonboolean_adapter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(TRUEFORM_SOURCE_DIR "" CACHE PATH
    "Optional external Trueform 0.9.17 source checkout")
set(TRUEFORM_VERSION "0.9.17" CACHE STRING
    "Trueform version recorded in each result row")
set(TRUEFORM_REVISION "unreported" CACHE STRING
    "Pinned external Trueform source revision recorded in each result row")
set(BOOLCOMPUTE_ADAPTER_REVISION "unreported" CACHE STRING
    "BoolCompute revision containing this adapter")

if(NOT TRUEFORM_VERSION STREQUAL "0.9.17")
  message(FATAL_ERROR
    "This adapter is audited only for Trueform 0.9.17; got ${TRUEFORM_VERSION}")
endif()

find_package(TBB CONFIG REQUIRED)

if(TRUEFORM_SOURCE_DIR)
  if(NOT EXISTS "${TRUEFORM_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
      "TRUEFORM_SOURCE_DIR does not contain a CMakeLists.txt: ${TRUEFORM_SOURCE_DIR}")
  endif()
  add_subdirectory(
    "${TRUEFORM_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/trueform"
    EXCLUDE_FROM_ALL)
else()
  find_package(trueform 0.9.17 EXACT CONFIG REQUIRED)
endif()

if(NOT TARGET tf::trueform)
  message(FATAL_ERROR
    "The external Trueform package/source did not define tf::trueform")
endif()

add_executable(trueform_nonboolean_adapter main.cpp)
add_executable(trueform_refit_adapter refit.cpp)
add_executable(trueform_refit_f64_adapter refit.cpp)
target_compile_definitions(trueform_refit_f64_adapter PRIVATE BC_REFIT_DOUBLE)
add_executable(trueform_refit_probe refit_probe.cpp)
add_executable(trueform_neighborhood_probe neighborhood_probe.cpp)
add_executable(trueform_radius_neighborhood_bench radius_neighborhood_bench.cpp)
add_executable(trueform_distance_bench distance_bench.cpp)
add_executable(trueform_collision_pairs_bench collision_pairs_bench.cpp)
add_executable(trueform_knn_bench knn_bench.cpp)
add_executable(trueform_adjacency_probe adjacency_probe.cpp)
add_executable(trueform_domains_analytic_capture ../trueform-domains-analytic/capture.cpp)
add_executable(trueform_orientation_probe orientation_probe.cpp)
add_executable(trueform_orientation_poscomp_probe orientation_poscomp_probe.cpp)
add_executable(trueform_orientation_poscomp_screen orientation_poscomp_screen.cpp)
add_executable(trueform_orientation_poscomp_screen_tests orientation_poscomp_screen.cpp)
target_compile_definitions(trueform_orientation_poscomp_screen_tests PRIVATE TRUEFORM_ORIENTATION_SCREEN_SELF_TEST)
add_executable(trueform_smoothing_probe ../common/smoothing_probe.cpp)
add_executable(trueform_smoothing_bench ../common/smoothing_bench.cpp)
add_executable(trueform_rigid_fit_probe rigid_fit_probe.cpp)
add_executable(trueform_rigid_fit_bench rigid_fit_bench.cpp)
add_executable(trueform_similarity_fit_bench similarity_fit_bench.cpp)
add_executable(trueform_oriented_bounds_bench oriented_bounds_bench.cpp)
add_executable(trueform_point_clean_bench point_clean_bench.cpp)
add_executable(trueform_cube_probe cube_probe.cpp)
add_executable(trueform_plane_section_screen plane_section_screen.cpp)
add_executable(trueform_plane_split_screen plane_split_screen.cpp)
add_library(trueform_cube_bench_escape STATIC ../common/cube_bench_escape.cpp)
if(MSVC)
  target_compile_options(trueform_cube_bench_escape PRIVATE /GL-)
else()
  target_compile_options(trueform_cube_bench_escape PRIVATE -fno-lto)
endif()
target_link_libraries(trueform_cube_probe PRIVATE trueform_cube_bench_escape)
foreach(adapter_target IN ITEMS trueform_nonboolean_adapter trueform_refit_adapter trueform_refit_f64_adapter trueform_refit_probe trueform_neighborhood_probe trueform_radius_neighborhood_bench trueform_knn_bench trueform_collision_pairs_bench trueform_distance_bench trueform_adjacency_probe trueform_domains_analytic_capture trueform_orientation_probe trueform_orientation_poscomp_probe trueform_orientation_poscomp_screen trueform_orientation_poscomp_screen_tests trueform_smoothing_probe trueform_smoothing_bench trueform_rigid_fit_probe trueform_rigid_fit_bench trueform_similarity_fit_bench trueform_oriented_bounds_bench trueform_point_clean_bench trueform_cube_probe trueform_plane_section_screen trueform_plane_split_screen)
target_link_libraries(${adapter_target} PRIVATE tf::trueform TBB::tbb)
target_compile_definitions(${adapter_target} PRIVATE
  TF_BENCH_TRUEFORM_VERSION="${TRUEFORM_VERSION}"
  TF_BENCH_TRUEFORM_REVISION="${TRUEFORM_REVISION}"
  TF_BENCH_ADAPTER_REVISION="${BOOLCOMPUTE_ADAPTER_REVISION}"
  TF_BENCH_BUILD_CONFIGURATION="$<CONFIG>")

if(MSVC)
  target_compile_definitions(${adapter_target} PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN
    "$<$<CONFIG:Release>:TF_BENCH_BUILD_FLAGS=\"/O2 /Ob3 /GL /Gw /Gy /permissive- /EHsc /LTCG /OPT:REF /OPT:ICF\">"
    "$<$<NOT:$<CONFIG:Release>>:TF_BENCH_BUILD_FLAGS=\"toolchain-default (non-Release)\">")
  target_compile_options(${adapter_target} PRIVATE
    $<$<CONFIG:Release>:/O2>
    $<$<CONFIG:Release>:/Ob3>
    $<$<CONFIG:Release>:/GL>
    $<$<CONFIG:Release>:/Gw>
    $<$<CONFIG:Release>:/Gy>
    $<$<CONFIG:Release>:/permissive->
    $<$<CONFIG:Release>:/EHsc>)
  target_link_options(${adapter_target} PRIVATE
    $<$<CONFIG:Release>:/LTCG>
    $<$<CONFIG:Release>:/OPT:REF>
    $<$<CONFIG:Release>:/OPT:ICF>)
else()
  target_compile_definitions(${adapter_target} PRIVATE
    "$<$<CONFIG:Release>:TF_BENCH_BUILD_FLAGS=\"-O3 -march=native -flto\">"
    "$<$<NOT:$<CONFIG:Release>>:TF_BENCH_BUILD_FLAGS=\"toolchain-default (non-Release)\">")
  target_compile_options(${adapter_target} PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-march=native>
    $<$<CONFIG:Release>:-flto>)
  target_link_options(${adapter_target} PRIVATE
    $<$<CONFIG:Release>:-flto>)
endif()
endforeach()
