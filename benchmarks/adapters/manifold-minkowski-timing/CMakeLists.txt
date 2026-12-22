cmake_minimum_required(VERSION 3.24)
project(manifold_minkowski_timing LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Prebuilt pinned Manifold (0d9abcd72a95a7b3c0ee937e16b644ef4028d40f, the
# manifold-minkowski-capability pin) and its TBB; nothing is fetched.
set(MANIFOLD_SOURCE_DIR "" CACHE PATH "Pinned Manifold checkout (headers)")
set(MANIFOLD_BUILD_DIR "" CACHE PATH "Build tree holding manifold/include and manifold/lib/Release/manifold.lib")
set(TBB_ROOT "" CACHE PATH "vcpkg x64-windows root holding include and lib/tbb12.lib")
add_executable(manifold_minkowski_timing main.cpp)
target_include_directories(manifold_minkowski_timing PRIVATE
  "${MANIFOLD_SOURCE_DIR}/include" "${MANIFOLD_BUILD_DIR}/manifold/include" "${TBB_ROOT}/include")
target_compile_definitions(manifold_minkowski_timing PRIVATE MANIFOLD_PAR=1 NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(manifold_minkowski_timing PRIVATE
  "${MANIFOLD_BUILD_DIR}/manifold/lib/Release/manifold.lib" "${TBB_ROOT}/lib/tbb12.lib")
