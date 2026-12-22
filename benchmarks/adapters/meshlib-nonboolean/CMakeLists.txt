cmake_minimum_required(VERSION 3.24)
project(boolcompute_meshlib_nonboolean_adapter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MESHLIB_SOURCE_DIR "" CACHE PATH
    "Optional external MeshLib checkout (headers only; never vendored)")
set(MESHLIB_BUILD_DIR "" CACHE PATH
    "Optional completed external MeshLib build directory")
set(MESHLIB_REVISION
    "9009f67556f9d24ef9747a9292d1a0383b54bd03" CACHE STRING
    "Pinned external MeshLib revision recorded in every result row")
set(BOOLCOMPUTE_ADAPTER_REVISION "unreported" CACHE STRING
    "BoolCompute revision containing this adapter")

set(_expected_meshlib_revision
    "9009f67556f9d24ef9747a9292d1a0383b54bd03")
if(NOT "${MESHLIB_REVISION}" STREQUAL "${_expected_meshlib_revision}")
  message(FATAL_ERROR
    "This adapter is audited only for MeshLib ${_expected_meshlib_revision}; got ${MESHLIB_REVISION}")
endif()

find_package(TBB CONFIG REQUIRED)

if(MESHLIB_SOURCE_DIR OR MESHLIB_BUILD_DIR)
  if(NOT MESHLIB_SOURCE_DIR OR NOT MESHLIB_BUILD_DIR)
    message(FATAL_ERROR
      "MESHLIB_SOURCE_DIR and MESHLIB_BUILD_DIR must be supplied together")
  endif()
  if(NOT EXISTS "${MESHLIB_SOURCE_DIR}/source/MRMesh/MRMesh.h")
    message(FATAL_ERROR
      "MESHLIB_SOURCE_DIR is not a MeshLib checkout: ${MESHLIB_SOURCE_DIR}")
  endif()
  find_package(Git QUIET)
  if(Git_FOUND AND EXISTS "${MESHLIB_SOURCE_DIR}/.git")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" -C "${MESHLIB_SOURCE_DIR}" rev-parse HEAD
      RESULT_VARIABLE _git_result
      OUTPUT_VARIABLE _meshlib_checkout_revision
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _git_result EQUAL 0 OR
       NOT "${_meshlib_checkout_revision}" STREQUAL
           "${_expected_meshlib_revision}")
      message(FATAL_ERROR
        "External MeshLib checkout must be exactly ${_expected_meshlib_revision}; got ${_meshlib_checkout_revision}")
    endif()
  endif()
  if(WIN32)
    add_library(boolcompute_meshlib_external SHARED IMPORTED)
    set_target_properties(boolcompute_meshlib_external PROPERTIES
      IMPORTED_LOCATION "${MESHLIB_BUILD_DIR}/bin/MRMesh.dll"
      IMPORTED_IMPLIB "${MESHLIB_BUILD_DIR}/bin/MRMesh.lib")
  else()
    add_library(boolcompute_meshlib_external UNKNOWN IMPORTED)
    find_library(_meshlib_library
      NAMES MRMesh libMRMesh
      PATHS "${MESHLIB_BUILD_DIR}/lib" "${MESHLIB_BUILD_DIR}/bin"
      NO_DEFAULT_PATH REQUIRED)
    set_target_properties(boolcompute_meshlib_external PROPERTIES
      IMPORTED_LOCATION "${_meshlib_library}")
  endif()
  target_include_directories(boolcompute_meshlib_external INTERFACE
    "${MESHLIB_SOURCE_DIR}/source")
  set(_meshlib_target boolcompute_meshlib_external)
else()
  find_package(MeshLib CONFIG REQUIRED)
  if(NOT TARGET MeshLib::MRMesh)
    message(FATAL_ERROR "The external MeshLib package did not define MeshLib::MRMesh")
  endif()
  # MeshLib's pinned Windows install exports its transitive link interface but
  # omits the public header directory from MeshLib::MRMesh. Locate that header
  # explicitly instead of relying on a machine-global include path.
  find_path(MESHLIB_INCLUDE_DIR
    NAMES MRMesh/MRMesh.h
    HINTS "${MeshLib_DIR}/../../../include/MeshLib"
    REQUIRED)
  set(_meshlib_target MeshLib::MRMesh)
endif()

add_executable(meshlib_nonboolean_adapter main.cpp)
add_executable(meshlib_refit_adapter refit.cpp)
add_executable(meshlib_refit_f64_adapter refit.cpp)
add_executable(meshlib_adjacency_probe adjacency_probe.cpp)
add_executable(meshlib_crease_probe crease_probe.cpp)
add_executable(meshlib_segmentation_axis_probe segmentation_axis_probe.cpp)
add_executable(meshlib_segmentation_screen segmentation_screen.cpp)
add_executable(meshlib_crease_bench crease_bench.cpp)
add_executable(meshlib_oriented_bounds_probe oriented_bounds_probe.cpp)
add_executable(meshlib_oriented_bounds_bench oriented_bounds_probe.cpp)
add_executable(meshlib_cube_probe cube_probe.cpp)
add_executable(meshlib_radius_outlier_probe radius_outlier_probe.cpp)
add_executable(meshlib_radius_outlier_bench radius_outlier_bench.cpp)
add_executable(meshlib_collision_probe collision_probe.cpp)
add_executable(meshlib_collision_moving collision_moving.cpp)
add_executable(meshlib_simplification_probe simplification_probe.cpp)
add_executable(meshlib_simplification_screen simplification_screen.cpp)
add_executable(meshlib_planar_thickening_screen planar_thickening_screen.cpp)
add_executable(meshlib_geodesic_probe geodesic_probe.cpp)
add_executable(meshlib_geodesic_screen geodesic_screen.cpp)
add_executable(meshlib_geodesic_field_bench geodesic_field_bench.cpp)
add_executable(meshlib_geodesic_surface_bench geodesic_surface_bench.cpp)
add_executable(meshlib_distance_map_screen distance_map_screen.cpp)
add_executable(meshlib_distance_grid_bench distance_grid_bench.cpp)
add_executable(meshlib_proximity_screen proximity_screen.cpp)
add_executable(meshlib_deformation_probe deformation_probe.cpp)
add_executable(meshlib_deformation_screen deformation_screen.cpp)
add_executable(meshlib_remesh_probe remesh_probe.cpp)
add_executable(meshlib_curvature_probe curvature_probe.cpp)
add_executable(meshlib_triangulation_probe triangulation_probe.cpp)
add_executable(meshlib_slicing_probe slicing_probe.cpp)
add_executable(meshlib_slicing_screen slicing_screen.cpp)
add_executable(meshlib_interchange_probe interchange_probe.cpp)
add_executable(meshlib_orientation_probe orientation_probe.cpp)
add_executable(meshlib_orientation_positive_components_probe orientation_positive_components_probe.cpp)
add_executable(meshlib_orientation_poscomp_probe orientation_poscomp_probe.cpp)
add_executable(meshlib_orientation_poscomp_integer_tests orientation_poscomp_probe.cpp)
target_compile_definitions(meshlib_orientation_poscomp_integer_tests PRIVATE PHOTONMESH_ORIENTATION_INTEGER_SELF_TEST)
add_executable(meshlib_orientation_poscomp_screen orientation_poscomp_screen.cpp)
add_executable(meshlib_orientation_poscomp_screen_tests orientation_poscomp_screen.cpp)
target_compile_definitions(meshlib_orientation_poscomp_screen_tests PRIVATE PHOTONMESH_ORIENTATION_SCREEN_SELF_TEST)
add_executable(meshlib_subset_probe subset_probe.cpp)
add_library(meshlib_cube_bench_escape STATIC ../common/cube_bench_escape.cpp)
if(MSVC)
  target_compile_options(meshlib_cube_bench_escape PRIVATE /GL-)
else()
  target_compile_options(meshlib_cube_bench_escape PRIVATE -fno-lto)
endif()
target_link_libraries(meshlib_cube_probe PRIVATE meshlib_cube_bench_escape)
target_link_libraries(meshlib_segmentation_axis_probe PRIVATE meshlib_cube_bench_escape)
add_executable(meshlib_smoothing_probe ../common/smoothing_probe.cpp)
add_executable(meshlib_smoothing_bench ../common/smoothing_bench.cpp)
target_compile_definitions(meshlib_smoothing_bench PRIVATE BC_SMOOTHING_MESHLIB)
target_compile_definitions(meshlib_smoothing_probe PRIVATE BC_SMOOTHING_MESHLIB)
target_compile_definitions(meshlib_refit_f64_adapter PRIVATE BC_REFIT_DOUBLE)
foreach(adapter_target IN ITEMS meshlib_remesh_probe meshlib_segmentation_axis_probe meshlib_segmentation_screen meshlib_nonboolean_adapter meshlib_refit_adapter meshlib_refit_f64_adapter meshlib_adjacency_probe meshlib_crease_probe meshlib_crease_bench meshlib_oriented_bounds_probe meshlib_oriented_bounds_bench meshlib_cube_probe meshlib_radius_outlier_probe meshlib_radius_outlier_bench meshlib_collision_probe meshlib_collision_moving meshlib_simplification_probe meshlib_simplification_screen meshlib_planar_thickening_screen meshlib_geodesic_probe meshlib_geodesic_screen meshlib_geodesic_field_bench meshlib_geodesic_surface_bench meshlib_distance_map_screen meshlib_distance_grid_bench meshlib_proximity_screen meshlib_deformation_probe meshlib_deformation_screen meshlib_curvature_probe meshlib_triangulation_probe meshlib_slicing_probe meshlib_slicing_screen meshlib_interchange_probe meshlib_orientation_probe meshlib_orientation_positive_components_probe meshlib_orientation_poscomp_probe meshlib_orientation_poscomp_integer_tests meshlib_orientation_poscomp_screen meshlib_orientation_poscomp_screen_tests meshlib_subset_probe meshlib_smoothing_probe meshlib_smoothing_bench)
target_link_libraries(${adapter_target} PRIVATE
  ${_meshlib_target}
  TBB::tbb)
if(MESHLIB_INCLUDE_DIR)
  target_include_directories(${adapter_target} PRIVATE
    "${MESHLIB_INCLUDE_DIR}")
endif()
target_compile_definitions(${adapter_target} PRIVATE
  MESHLIB_BENCH_REVISION="${MESHLIB_REVISION}"
  MESHLIB_BENCH_ADAPTER_REVISION="${BOOLCOMPUTE_ADAPTER_REVISION}"
  MESHLIB_BENCH_BUILD_CONFIGURATION="$<CONFIG>")

if(MSVC)
  target_compile_definitions(${adapter_target} PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN _ITERATOR_DEBUG_LEVEL=0
    MR_USE_CMAKE_CONFIGURE_FILE
    "$<$<CONFIG:Release>:MESHLIB_BENCH_BUILD_FLAGS=\"/O2 /Ob3 /GL /Gw /Gy /permissive- /EHsc /LTCG /OPT:REF /OPT:ICF\">"
    "$<$<NOT:$<CONFIG:Release>>:MESHLIB_BENCH_BUILD_FLAGS=\"toolchain-default (non-Release)\">")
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
    "$<$<CONFIG:Release>:MESHLIB_BENCH_BUILD_FLAGS=\"-O3 -march=native -flto\">"
    "$<$<NOT:$<CONFIG:Release>>:MESHLIB_BENCH_BUILD_FLAGS=\"toolchain-default (non-Release)\">")
  target_compile_options(${adapter_target} PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-march=native>
    $<$<CONFIG:Release>:-flto>)
  target_link_options(${adapter_target} PRIVATE
    $<$<CONFIG:Release>:-flto>)
endif()
endforeach()
