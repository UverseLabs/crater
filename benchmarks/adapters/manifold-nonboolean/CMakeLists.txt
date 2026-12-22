cmake_minimum_required(VERSION 3.24)
project(boolcompute_manifold_nonboolean_adapter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MANIFOLD_SOURCE_DIR "" CACHE PATH
    "Optional external Manifold source checkout at the audited revision")
set(MANIFOLD_INSTALL_REVISION "unreported" CACHE STRING
    "Revision attested for an external installed Manifold package")
set(BOOLCOMPUTE_ADAPTER_REVISION "unreported" CACHE STRING
    "BoolCompute revision containing this adapter")

set(MANIFOLD_EXPECTED_REVISION
    "0d9abcd72a95a7b3c0ee937e16b644ef4028d40f")
set(MANIFOLD_VERSION_LABEL "3.5.1-reported master")

if(MANIFOLD_SOURCE_DIR)
  if(NOT EXISTS "${MANIFOLD_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
      "MANIFOLD_SOURCE_DIR does not contain a CMakeLists.txt: ${MANIFOLD_SOURCE_DIR}")
  endif()
  find_package(Git REQUIRED)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${MANIFOLD_SOURCE_DIR}" rev-parse HEAD
    RESULT_VARIABLE MANIFOLD_GIT_RESULT
    OUTPUT_VARIABLE MANIFOLD_GIT_REVISION
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT MANIFOLD_GIT_RESULT EQUAL 0)
    message(FATAL_ERROR "Unable to verify the external Manifold checkout revision")
  endif()
  if(NOT MANIFOLD_GIT_REVISION STREQUAL MANIFOLD_EXPECTED_REVISION)
    message(FATAL_ERROR
      "Manifold checkout is ${MANIFOLD_GIT_REVISION}; expected ${MANIFOLD_EXPECTED_REVISION}")
  endif()
  set(MANIFOLD_PAR ON CACHE BOOL "" FORCE)
  set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
  set(MANIFOLD_CBIND OFF CACHE BOOL "" FORCE)
  set(MANIFOLD_PYBIND OFF CACHE BOOL "" FORCE)
  add_subdirectory(
    "${MANIFOLD_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/manifold"
    EXCLUDE_FROM_ALL)
else()
  if(NOT MANIFOLD_INSTALL_REVISION STREQUAL MANIFOLD_EXPECTED_REVISION)
    message(FATAL_ERROR
      "An installed package must be explicitly attested with -DMANIFOLD_INSTALL_REVISION=${MANIFOLD_EXPECTED_REVISION}")
  endif()
  find_package(manifold CONFIG REQUIRED)
endif()

if(TARGET manifold::manifold)
  set(MANIFOLD_ADAPTER_TARGET manifold::manifold)
elseif(TARGET manifold)
  set(MANIFOLD_ADAPTER_TARGET manifold)
else()
  message(FATAL_ERROR "The external Manifold dependency defined no supported target")
endif()
if(NOT TARGET TBB::tbb)
  find_package(TBB CONFIG REQUIRED)
endif()

add_executable(manifold_nonboolean_adapter main.cpp)
add_executable(manifold_refit_adapter refit.cpp)
add_executable(manifold_cube_probe cube_probe.cpp)
add_library(manifold_cube_bench_escape STATIC ../common/cube_bench_escape.cpp)
if(MSVC)
  target_compile_options(manifold_cube_bench_escape PRIVATE /GL-)
else()
  target_compile_options(manifold_cube_bench_escape PRIVATE -fno-lto)
endif()
target_link_libraries(manifold_cube_probe PRIVATE manifold_cube_bench_escape)
foreach(ADAPTER_TARGET IN ITEMS manifold_nonboolean_adapter manifold_refit_adapter manifold_cube_probe)
target_link_libraries(${ADAPTER_TARGET} PRIVATE
  ${MANIFOLD_ADAPTER_TARGET}
  TBB::tbb)
target_compile_definitions(${ADAPTER_TARGET} PRIVATE
  MANIFOLD_BENCH_VERSION_LABEL="${MANIFOLD_VERSION_LABEL}"
  MANIFOLD_BENCH_REVISION="${MANIFOLD_EXPECTED_REVISION}"
  MANIFOLD_BENCH_ADAPTER_REVISION="${BOOLCOMPUTE_ADAPTER_REVISION}"
  MANIFOLD_BENCH_BUILD_CONFIGURATION="$<CONFIG>")

if(MSVC)
  target_compile_definitions(${ADAPTER_TARGET} PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN
    "$<$<CONFIG:Release>:MANIFOLD_BENCH_BUILD_FLAGS=\"/O2 /Ob3 /GL /Gw /Gy /permissive- /EHsc /fp:strict /LTCG /OPT:REF /OPT:ICF\">"
    "$<$<NOT:$<CONFIG:Release>>:MANIFOLD_BENCH_BUILD_FLAGS=\"toolchain-default (non-Release)\">")
  target_compile_options(${ADAPTER_TARGET} PRIVATE
    $<$<CONFIG:Release>:/O2>
    $<$<CONFIG:Release>:/Ob3>
    $<$<CONFIG:Release>:/GL>
    $<$<CONFIG:Release>:/Gw>
    $<$<CONFIG:Release>:/Gy>
    $<$<CONFIG:Release>:/permissive->
    $<$<CONFIG:Release>:/EHsc>
    $<$<CONFIG:Release>:/fp:strict>)
  target_link_options(${ADAPTER_TARGET} PRIVATE
    $<$<CONFIG:Release>:/LTCG>
    $<$<CONFIG:Release>:/OPT:REF>
    $<$<CONFIG:Release>:/OPT:ICF>)
else()
  target_compile_definitions(${ADAPTER_TARGET} PRIVATE
    "$<$<CONFIG:Release>:MANIFOLD_BENCH_BUILD_FLAGS=\"-O3 -march=native -flto -fno-fast-math -ffp-contract=off\">"
    "$<$<NOT:$<CONFIG:Release>>:MANIFOLD_BENCH_BUILD_FLAGS=\"toolchain-default (non-Release)\">")
  target_compile_options(${ADAPTER_TARGET} PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-march=native>
    $<$<CONFIG:Release>:-flto>
    $<$<CONFIG:Release>:-fno-fast-math>
    $<$<CONFIG:Release>:-ffp-contract=off>)
  target_link_options(${ADAPTER_TARGET} PRIVATE
    $<$<CONFIG:Release>:-flto>)
endif()
endforeach()
