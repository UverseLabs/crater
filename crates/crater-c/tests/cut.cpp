// Includes the header in C++, cuts a mesh on the CPU and the GPU, reads
// everything that comes back, and frees it.
#include "crater.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static void check(bool good, const char *what) {
  if (!good) {
    std::printf("wrong: %s\n", what);
    std::exit(1);
  }
}

static void ok(CraterStatus status, const char *what) {
  if (status != CRATER_OK) {
    std::printf("%s: %d, %s\n", what, static_cast<int>(status), crater_last_error());
    std::exit(1);
  }
}

static void fails(CraterStatus status, CraterStatus expected, const char *text) {
  if (status != expected || !std::strstr(crater_last_error(), text)) {
    std::printf("expected %d with \"%s\", and got %d: %s\n", static_cast<int>(expected), text,
                static_cast<int>(status), crater_last_error());
    std::exit(1);
  }
}

static double number(const CraterValue *object, const char *name) {
  const CraterValue *value = crater_value_field(object, name);
  check(value != nullptr, name);
  return crater_value_number(value);
}

static double volume(const CraterMesh *mesh) {
  CraterResult *report = nullptr;
  ok(crater_inspect(mesh, &report), "inspect");
  const CraterValue *value = crater_result_value(report);
  check(number(value, "closed") == 1, "the result is closed");
  double own = number(value, "volume");
  crater_result_free(report);
  return own;
}

static bool near(double a, double b) { return std::fabs(a - b) < 1e-4; }

static void cut(const CraterMesh *wall, const CraterMesh *door) {
  // The door moves one unit up: 4 columns of 4 numbers.
  float places[32] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
                      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1};
  CraterSubtractSettings settings = CRATER_SUBTRACT_SETTINGS_INIT;
  settings.set = CRATER_SUBTRACT_PLACES | CRATER_SUBTRACT_REJECT;
  settings.places = places;
  settings.places_count = 2;
  settings.reject = CRATER_DEFECT_OPEN;

  CraterMesh *result = nullptr;
  ok(crater_subtract(wall, &door, 1, &settings, &result), "subtract");
  check(near(volume(result), 4 * 3 * 0.2 - 1 * 1.5 * 0.2), "the volume");

  CraterMeshArrays arrays;
  ok(crater_mesh_arrays(result, &arrays), "arrays");
  check(arrays.vertex_count > 8 && arrays.positions && arrays.normals, "the arrays");
  const uint32_t *operands = crater_mesh_operands(result);
  check(operands != nullptr && operands[arrays.triangle_count - 1] < 2, "a mesh for every triangle");
  crater_mesh_free(result);
}

static void bad_input(const CraterMesh *wall) {
  CraterMesh *result = nullptr;
  fails(crater_subtract(nullptr, &wall, 1, nullptr, &result), CRATER_ERROR_INVALID_INPUT,
        "mesh is NULL");
  fails(crater_subtract(wall, &wall, 1, nullptr, nullptr), CRATER_ERROR_INVALID_INPUT, "NULL");
  CraterSubtractSettings settings;
  std::memset(&settings, 0, sizeof settings);
  fails(crater_subtract(wall, &wall, 1, &settings, &result), CRATER_ERROR_INVALID_INPUT, "size");
  settings.struct_size = sizeof settings;
  settings.set = uint64_t(1) << 60;
  fails(crater_subtract(wall, &wall, 1, &settings, &result), CRATER_ERROR_INVALID_INPUT,
        "does not know");
  float positions[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  uint32_t indices[] = {0, 1, 3};
  CraterMeshArrays arrays;
  std::memset(&arrays, 0, sizeof arrays);
  arrays.positions = positions;
  arrays.vertex_count = 3;
  arrays.indices = indices;
  arrays.triangle_count = 1;
  fails(crater_mesh_new(&arrays, &result), CRATER_ERROR_INVALID_INPUT, "");
  indices[2] = 2;
  CraterMesh *open = nullptr;
  ok(crater_mesh_new(&arrays, &open), "an open mesh");
  fails(crater_subtract(wall, &open, 1, nullptr, &result), CRATER_ERROR_OPEN_MESH, "");
  crater_mesh_free(open);
  check(result == nullptr, "nothing comes back after an error");

  // Settings of a program that is older than the library.
  CraterSimplifySettings simplify = CRATER_SIMPLIFY_SETTINGS_INIT;
  simplify.struct_size = offsetof(CraterSimplifySettings, triangles);
  simplify.set = CRATER_SIMPLIFY_RATIO;
  simplify.ratio = 1;
  ok(crater_simplify(wall, &simplify, &result), "older settings");
  crater_mesh_free(result);
}

// What a game engine can do wrong. The C# tests share real buffers.
static void sharing() {
  CraterGpu *gpu = nullptr;
  fails(crater_gpu_new_shared(CRATER_GPU_SYSTEM_METAL, nullptr, &gpu),
        CRATER_ERROR_GPU_UNAVAILABLE, "null");
  fails(crater_gpu_new_shared(7, &gpu, &gpu), CRATER_ERROR_INVALID_INPUT, "graphics system");
  check(gpu == nullptr, "no GPU after an error");
  void *device = nullptr;
  fails(crater_vulkan_create_device(nullptr, &device, nullptr), CRATER_ERROR_INVALID_INPUT,
        "request");
  CraterVulkanRequest request = {};
  fails(crater_vulkan_create_device(&request, &device, nullptr), CRATER_ERROR_INVALID_INPUT, "");
  check(device == nullptr, "no device after an error");
}

static void on_gpu(const CraterMesh *wall, const CraterMesh *door) {
  CraterGpu *gpu = nullptr;
  CraterStatus started = crater_gpu_new(&gpu);
  if (started == CRATER_ERROR_GPU_UNAVAILABLE && !std::getenv("CRATER_NEEDS_GPU")) {
    std::printf("no GPU here: %s\n", crater_last_error());
    return;
  }
  ok(started, "gpu");
  std::printf("GPU: %s, %s\n", crater_gpu_text(gpu, CRATER_GPU_TEXT_NAME),
              crater_gpu_text(gpu, CRATER_GPU_TEXT_BACKEND));

  CraterMesh *result = nullptr;
  ok(crater_gpu_subtract(gpu, wall, &door, 1, nullptr, &result), "subtract on the GPU");
  check(near(volume(result), 4 * 3 * 0.2 - 1 * 2 * 0.2), "the volume from the GPU");
  crater_mesh_free(result);

  // This one stays there, and the next step takes it from there.
  CraterGpuMesh *kept = nullptr;
  ok(crater_gpu_keep_subtract(gpu, wall, &door, 1, nullptr, &kept), "subtract, kept");
  CraterGpuResult *normals = nullptr;
  ok(crater_gpu_chain_keep_vertex_normals(gpu, kept, nullptr, &normals), "normals, kept");
  CraterGpuMeshInfo size;
  ok(crater_gpu_mesh_info(kept, &size), "size");
  std::vector<float> positions(size.vertex_count * 3);
  std::vector<uint32_t> indices(size.triangle_count * 3);
  CraterMeshMemory memory;
  std::memset(&memory, 0, sizeof memory);
  memory.positions = positions.data();
  memory.vertex_count = size.vertex_count;
  memory.indices = indices.data();
  memory.triangle_count = size.triangle_count;
  ok(crater_gpu_mesh_read_into(kept, &memory), "read into");
  check(indices[0] != indices[1], "indices came");
  CraterResult *read = nullptr;
  ok(crater_gpu_result_read(normals, &read), "read normals");
  const CraterValue *value = crater_result_value(read);
  check(crater_value_kind(value) == CRATER_KIND_FLOATS && crater_value_columns(value) == 3 &&
            crater_value_count(value) == size.vertex_count * 3,
        "a normal for every vertex");
  crater_result_free(read);
  crater_gpu_result_free(normals);
  crater_gpu_mesh_free(kept);
  crater_gpu_free(gpu);
}

int main() {
  std::printf("Crater %s\n", crater_version());
  CraterMesh *wall = nullptr, *door = nullptr;
  ok(crater_box(4, 3, 0.2, &wall), "box");
  ok(crater_box(1, 2, 0.5, &door), "box");
  cut(wall, door);
  bad_input(wall);

  // Several threads with the same meshes.
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; i++) {
    threads.emplace_back([=] {
      for (int j = 0; j < 50; j++) cut(wall, door);
    });
  }
  for (std::thread &thread : threads) thread.join();

  sharing();
  on_gpu(wall, door);
  crater_mesh_free(wall);
  crater_mesh_free(door);
  std::printf("all good\n");
}
