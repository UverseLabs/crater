cmake_minimum_required(VERSION 3.24)
project(boolcompute_meshlib_level_set LANGUAGES CXX)

# MeshLib's marching cubes lives in MRVoxels, whose library build requires
# OpenVDB. The pinned install used by the other MeshLib adapters ships only
# MRMesh, so this adapter compiles the pinned, unmodified-logic
# MRVoxels/MRMarchingCubes.cpp directly. Configuration copies the MRVoxels
# headers and that source into the build tree and removes only the OpenVDB
# (VdbVolume) overloads, which the dense SimpleVolume path never uses.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MESHLIB_SOURCE_DIR "" CACHE PATH "Pinned MeshLib checkout (sources are read, never modified)")
set(_expected_meshlib_revision "9009f67556f9d24ef9747a9292d1a0383b54bd03")
if(NOT EXISTS "${MESHLIB_SOURCE_DIR}/source/MRVoxels/MRMarchingCubes.cpp")
  message(FATAL_ERROR "MESHLIB_SOURCE_DIR must be the pinned MeshLib checkout")
endif()
find_package(Git QUIET)
if(Git_FOUND AND EXISTS "${MESHLIB_SOURCE_DIR}/.git")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${MESHLIB_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE _revision OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT "${_revision}" STREQUAL "${_expected_meshlib_revision}")
    message(FATAL_ERROR "MeshLib checkout must be ${_expected_meshlib_revision}; got ${_revision}")
  endif()
endif()

find_package(TBB CONFIG REQUIRED)
find_package(MeshLib CONFIG REQUIRED)
find_path(MESHLIB_INCLUDE_DIR NAMES MRMesh/MRMesh.h
  HINTS "${MeshLib_DIR}/../../../include/MeshLib" REQUIRED)

set(_voxels "${CMAKE_BINARY_DIR}/mrvoxels/MRVoxels")
file(GLOB _voxel_headers "${MESHLIB_SOURCE_DIR}/source/MRVoxels/*.h")
file(COPY ${_voxel_headers} DESTINATION "${_voxels}")

function(remove_between path begin end)
  file(READ "${path}" _text)
  string(FIND "${_text}" "${begin}" _first)
  string(FIND "${_text}" "${end}" _last)
  if(_first EQUAL -1 OR _last EQUAL -1 OR _last LESS _first)
    message(FATAL_ERROR "patch anchors not found in ${path}")
  endif()
  string(SUBSTRING "${_text}" 0 ${_first} _head)
  string(SUBSTRING "${_text}" ${_last} -1 _tail)
  file(WRITE "${path}" "${_head}${_tail}")
endfunction()

function(remove_line path line)
  file(READ "${path}" _text)
  string(FIND "${_text}" "${line}" _at)
  if(_at EQUAL -1)
    message(FATAL_ERROR "patch line not found in ${path}: ${line}")
  endif()
  string(REPLACE "${line}" "" _text "${_text}")
  file(WRITE "${path}" "${_text}")
endfunction()

remove_line("${_voxels}/MRVoxelsVolumeAccess.h" "#include \"MRVDBFloatGrid.h\"")
remove_between("${_voxels}/MRVoxelsVolumeAccess.h"
  "/// VoxelsVolumeAccessor specialization for VDB volume"
  "/// VoxelsVolumeAccessor specialization for simple volumes")
file(COPY "${MESHLIB_SOURCE_DIR}/source/MRVoxels/MRMarchingCubes.cpp" DESTINATION "${_voxels}")
remove_line("${_voxels}/MRMarchingCubes.cpp" "#include \"MRPch/MROpenVDB.h\"")
remove_between("${_voxels}/MRMarchingCubes.cpp"
  "Expected<TriMesh> marchingCubesAsTriMesh( const VdbVolume& volume"
  "Expected<TriMesh> marchingCubesAsTriMesh( const FunctionVolume& volume")

add_executable(meshlib_level_set_bench level_set_bench.cpp "${_voxels}/MRMarchingCubes.cpp")
target_compile_definitions(meshlib_level_set_bench PRIVATE MRVoxels_EXPORTS
  MESHLIB_BENCH_REVISION="${_expected_meshlib_revision}")
target_include_directories(meshlib_level_set_bench PRIVATE
  "${CMAKE_BINARY_DIR}/mrvoxels" "${_voxels}" "${MESHLIB_INCLUDE_DIR}")
target_link_libraries(meshlib_level_set_bench PRIVATE MeshLib::MRMesh TBB::tbb)
if(MSVC)
  target_compile_options(meshlib_level_set_bench PRIVATE /O2 /EHsc /permissive- /bigobj /utf-8)
endif()
