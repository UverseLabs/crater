# Development screen against an installed Manifold package (the audited
# 0d9abcd72a95a7b3c0ee937e16b644ef4028d40f build): configure with
# -DCMAKE_PREFIX_PATH=<manifold install>.
cmake_minimum_required(VERSION 3.18)
# The installed static package uses the static runtime.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
cmake_policy(SET CMP0091 NEW)
project(manifold_subdivision_proxy LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(manifold CONFIG REQUIRED)
add_executable(manifold_subdivision_proxy main.cpp)
target_link_libraries(manifold_subdivision_proxy PRIVATE manifold::manifold)
if(MSVC)
  target_compile_options(manifold_subdivision_proxy PRIVATE /O2 /DNOMINMAX /fp:precise)
endif()
