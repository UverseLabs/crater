cmake_minimum_required(VERSION 3.24)
project(crater_trueform_boolean_runner LANGUAGES CXX)

# Open Boolean Benchmark runner for Trueform 0.9.17 (tf::make_boolean).
# main.cpp is the OBB Trueform runner (MIT, Copyright (c) 2026 Solidean,
# adapter commit a41f0d6) with the moving-pose and untimed-geometry
# extensions used by BoolCompute's OBB harness; only the Trueform version
# it links changed. Configure against an ISOLATED copy of the Trueform
# source: add_subdirectory configures Trueform and rewrites its version.hpp.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(TRUEFORM_SOURCE_DIR "" CACHE PATH "Isolated copy of the Trueform 0.9.17 source")
set(RUNNERS_ROOT "C:/BoolComputeTrueformRunners" CACHE PATH
    "Open Boolean Benchmark runner repository (for _common/cpp)")

if(NOT EXISTS "${TRUEFORM_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "TRUEFORM_SOURCE_DIR must point at an isolated Trueform 0.9.17 copy")
endif()

find_package(TBB CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
add_subdirectory("${TRUEFORM_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/trueform" EXCLUDE_FROM_ALL)
if(NOT TARGET tf::trueform)
  message(FATAL_ERROR "The Trueform source did not define tf::trueform")
endif()

add_executable(trueform_boolean_runner main.cpp)
target_include_directories(trueform_boolean_runner PRIVATE "${RUNNERS_ROOT}/_common/cpp/include")
target_link_libraries(trueform_boolean_runner PRIVATE tf::trueform TBB::tbb nlohmann_json::nlohmann_json)
target_compile_definitions(trueform_boolean_runner PRIVATE CRATER_EXPECT_TRUEFORM_0_9_17)
include("${RUNNERS_ROOT}/_common/cpp/cmake/runner_simd.cmake")
runner_enable_simd(trueform_boolean_runner)
if(MSVC)
  target_compile_options(trueform_boolean_runner PRIVATE /bigobj /EHsc /permissive-)
endif()
add_custom_command(TARGET trueform_boolean_runner POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:trueform_boolean_runner>
          $<TARGET_FILE_DIR:trueform_boolean_runner>
  COMMAND_EXPAND_LISTS)
