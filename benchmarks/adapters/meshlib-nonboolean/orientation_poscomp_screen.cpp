// Native fresh-owned orientation timings. The shared core recomputes native
// topology and orientation on every call; external audits remain outside timing.
// Raw screen output is development evidence until independently certified.
#define PHOTONMESH_ORIENTATION_POSCOMP_SCREEN
#include "orientation_poscomp_probe.cpp"
#include <oneapi/tbb/global_control.h>
#include <chrono>
#include <sstream>
#include <thread>

namespace {
template <std::size_t Width>
bool same_channel_bits(const std::vector<std::array<float, Width>>& left,
                       const std::vector<std::array<float, Width>>& right) {
  if (left.size() != right.size()) return false;
  for (std::size_t row = 0; row < left.size(); ++row)
    for (std::size_t axis = 0; axis < Width; ++axis)
      if (std::bit_cast<std::uint32_t>(left[row][axis]) !=
          std::bit_cast<std::uint32_t>(right[row][axis])) return false;
  return true;
}
template <std::size_t Width>
bool same_optional_channel_bits(
    const std::optional<std::vector<std::array<float, Width>>>& left,
    const std::optional<std::vector<std::array<float, Width>>>& right) {
  return left.has_value() == right.has_value()
      && (!left || same_channel_bits(*left, *right));
}
bool same_sidecars(const Fixture& left, const Fixture& right) {
  return same_optional_channel_bits(left.normals, right.normals)
      && same_optional_channel_bits(left.tangents, right.tangents)
      && same_optional_channel_bits(left.uv, right.uv)
      && same_optional_channel_bits(left.colors, right.colors)
      && left.materials == right.materials;
}
bool same_result_bits(const OwnedResult& left, const OwnedResult& right) {
  if (!same_channel_bits(left.mesh.points, right.mesh.points)
      || left.mesh.faces != right.mesh.faces || !same_sidecars(left.mesh, right.mesh)
      || left.components.size() != right.components.size()) return false;
  for (std::size_t i = 0; i < left.components.size(); ++i) {
    const auto& a = left.components[i];
    const auto& b = right.components[i];
    if (a.source_triangles != b.source_triangles || a.flipped != b.flipped
        || std::bit_cast<std::uint64_t>(a.signed_volume_before) !=
           std::bit_cast<std::uint64_t>(b.signed_volume_before)
        || std::bit_cast<std::uint64_t>(a.signed_volume_after) !=
           std::bit_cast<std::uint64_t>(b.signed_volume_after)) return false;
  }
  return true;
}

// Reuse exact source admission exclusively as an external quality reference.
// No field from Domain enters compute_native, import, component discovery or
// sign selection. This audit allocates no geometry and checks all actual fields
// after the timer. The separate JS oracle certifies the complete cold envelope,
// including exact source signs and diagnostic native volumes independently.
void audit_owned_result(const Fixture& source, const Domain& domain,
                         const OwnedResult& output) {
  require(same_channel_bits(source.points, output.mesh.points),
          "timed output changed source vertex IDs/bits");
  require(same_sidecars(source, output.mesh),
          "timed output changed channel presence, payload bits or materials");
  require(output.mesh.faces.size() == source.faces.size(),
          "timed output changed face count");
  require(output.components.size() == domain.components.size(),
          "timed native component count differs from independent source domain");
  for (std::size_t i = 0; i < domain.components.size(); ++i) {
    const auto& native = output.components[i];
    require(native.source_triangles == domain.components[i],
            "timed native component source-face IDs differ from independent domain");
    require(std::isfinite(native.signed_volume_before) && native.signed_volume_before != 0.0
                && std::isfinite(native.signed_volume_after) && native.signed_volume_after > 0.0
                && native.flipped == (native.signed_volume_before < 0.0),
            "timed native component volume/flip record is invalid");
  }
  for (std::size_t id = 0; id < source.faces.size(); ++id) {
    const auto component = domain.face_component[id];
    require(component < output.components.size(), "external component index invalid");
    auto expected = source.faces[id];
    if (output.components[component].flipped) std::swap(expected[1], expected[2]);
    require(output.mesh.faces[id] == expected,
            "timed output changed face ID/membership or disagrees with actual native flip");
  }
}

std::string serialize_cold(const OwnedResult& result) {
  std::ostringstream body;
  auto* previous = std::cout.rdbuf(body.rdbuf());
  try { emit_result(result); }
  catch (...) { std::cout.rdbuf(previous); throw; }
  std::cout.rdbuf(previous);
  const auto text = body.str();
  require(text.size() >= 2 && text.substr(text.size() - 2) == "}\n",
          "native cold JSON envelope framing failed");
  return text;
}

void screen(int argc, char** argv) {
  require(argc == 4,
          "usage: meshlib_orientation_poscomp_screen INPUT.ofi SAMPLES NEW_TRACE.jsonl");
  const std::string count = argv[2];
  require(!count.empty() && count.find_first_not_of("0123456789") == std::string::npos,
          "invalid orientation sample count");
  const auto samples = std::stoull(count);
  require(samples >= 1 && samples <= 10000, "orientation sample count outside bounds");
  require(!std::filesystem::exists(argv[3]), "refusing to overwrite orientation trace");
  const auto source = read_fixture(argv[1]);
  const auto domain = admit_domain(source);
  // Source decoding/admission does not invoke MeshLib or initialize a scheduler.
  // In particular do not call compute_fixture as an untimed native warmup here.
  std::ofstream trace(argv[3], std::ios::binary);
  require(bool(trace), "cannot create orientation trace");
  std::optional<OwnedResult> reference;
  std::size_t checks = 0;
  const auto measure = [&]() {
    const auto start = std::chrono::steady_clock::now();
    auto output = compute_native(source);
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
    require(std::isfinite(elapsed) && elapsed > 0.0, "invalid native elapsed duration");
    // Internal native/input temporaries were destroyed before compute returned.
    // Full result auditing, cold retention, encoding and final result destruction
    // occur only after stop. The cold witness is never a computation input.
    audit_owned_result(source, domain, output);
    if (!reference) {
      trace << serialize_cold(output);
      reference.emplace(std::move(output));
    } else {
      require(same_result_bits(output, *reference),
              "complete native mesh/payload/component bits differ from cold result");
      trace << "{\"reference_exact\":true}\n";
    }
    require(bool(trace), "cannot append orientation witness trace");
    ++checks;
    return elapsed;
  };
  const double cold = measure();
  for (int i = 0; i < 20; ++i) (void)measure();
  std::vector<double> warm;
  warm.reserve(std::size_t(samples));
  for (unsigned long long i = 0; i < samples; ++i) warm.push_back(measure());
  trace.flush();
  require(bool(trace), "cannot finalize orientation witness trace");
  require(checks == samples + 21, "orientation full-result check count mismatch");

  // Query declared default capacity only after cold/timings. No cap is imposed;
  // neither budget nor hardware_concurrency means observed worker activity.
  const auto default_budget = oneapi::tbb::global_control::active_value(
      oneapi::tbb::global_control::max_allowed_parallelism);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "{\"schema\":\"photonmesh-orientation-poscomp-screen-1\","
               "\"evidence_status\":\"development-not-certified\","
               "\"library\":\"meshlib\",\"lane\":\"fresh-owned-cpu-mesh-with-reports\","
               "\"result_cache_hits\":0,\"driver_processes\":1,"
               "\"scheduler\":\"native-default-uncapped\",\"samples\":" << samples
            << ",\"warmups\":20,\"full_result_checks\":" << checks
            << ",\"trace_encoding\":\"cold-full-plus-per-call-exact-comparison\","
               "\"source_state\":";
  quoted(MESHLIB_BENCH_ADAPTER_REVISION);
  std::cout << ",\"library_revision\":";
  quoted(MESHLIB_BENCH_REVISION);
  std::cout << ",\"build_configuration\":";
  quoted(MESHLIB_BENCH_BUILD_CONFIGURATION);
  std::cout << ",\"build_flags\":";
  quoted(MESHLIB_BENCH_BUILD_FLAGS);
  std::cout << ",\"reported_default_tbb_budget\":" << default_budget
            << ",\"hardware_concurrency\":" << std::thread::hardware_concurrency()
            << ",\"one_shot_ms\":" << cold << ",\"warm_ms\":[";
  for (std::size_t i = 0; i < warm.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << warm[i];
  }
  std::cout << "]}\n";
}
} // namespace

#ifndef PHOTONMESH_ORIENTATION_SCREEN_SELF_TEST
int main(int argc, char** argv) {
  try { screen(argc, argv); return 0; }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
#else
// Compile this branch as a separate test executable. Synthetic owned records
// exercise typed equality only; they make no mesh-quality/performance claim and
// do not initialize a native mesh, scheduler, timer, file, or result cache.
int main() {
  std::size_t checks = 0;
  try {
    const auto check = [&](bool condition, const char* label) {
      if (!condition) throw std::runtime_error(std::string("screen comparison self-test: ") + label);
      ++checks;
    };
    OwnedResult reference;
    reference.mesh.points = {{-0.0f, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                             {4, 0, 0}, {5, 0, 0}, {4, 1, 0}, {4, 0, 1}};
    reference.mesh.faces = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3},
                            {4, 6, 5}, {4, 5, 7}, {4, 7, 6}, {5, 6, 7}};
    const auto count = reference.mesh.points.size();
    reference.mesh.normals.emplace(count);
    reference.mesh.tangents.emplace(count);
    reference.mesh.uv.emplace(count);
    reference.mesh.colors.emplace(count);
    reference.mesh.materials.emplace(reference.mesh.faces.size());
    for (std::size_t i = 0; i < count; ++i) {
      const auto value = float(i) * 0.125f;
      (*reference.mesh.normals)[i] = {value, -0.0f, 1.0f};
      (*reference.mesh.tangents)[i] = {1.0f, 0.0f, value, -1.0f};
      (*reference.mesh.uv)[i] = {value, -0.0f};
      (*reference.mesh.colors)[i] = {value, 0.5f, 0.25f, 1.0f};
    }
    for (std::size_t i = 0; i < reference.mesh.faces.size(); ++i)
      (*reference.mesh.materials)[i] = 0xf0000000u + std::uint32_t(i);
    reference.mesh.materials->back() = UINT32_MAX;
    reference.components = {{{0, 1, 2, 3}, -1.0 / 6.0, 1.0 / 6.0, true},
                            {{4, 5, 6, 7}, 1.0 / 6.0, 1.0 / 6.0, false}};
    const auto changed_float = [](float value) {
      return std::bit_cast<float>(std::bit_cast<std::uint32_t>(value) ^ 1u);
    };
    const auto different = [&](const OwnedResult& left, const OwnedResult& right,
                               const char* label) {
      check(!same_result_bits(left, right), label);
      check(!same_result_bits(right, left), label);
    };
    const auto mutation = [&](auto change, const char* label) {
      auto candidate = reference;
      change(candidate);
      different(reference, candidate, label);
    };
    check(same_result_bits(reference, reference), "self identity");
    check(same_result_bits(reference, OwnedResult(reference)), "deep copied identity");

    // Touch EVERY stored coordinate of EVERY row, not just one representative.
    for (std::size_t row = 0; row < count; ++row) {
      for (std::size_t axis = 0; axis < 3; ++axis) {
        mutation([&](auto& value) {
          value.mesh.points[row][axis] = changed_float(value.mesh.points[row][axis]);
        }, "position bits");
        mutation([&](auto& value) {
          auto& coordinate = (*value.mesh.normals)[row][axis];
          coordinate = changed_float(coordinate);
        }, "normal bits");
      }
      for (std::size_t axis = 0; axis < 4; ++axis) {
        mutation([&](auto& value) {
          auto& coordinate = (*value.mesh.tangents)[row][axis];
          coordinate = changed_float(coordinate);
        }, "tangent bits");
        mutation([&](auto& value) {
          auto& coordinate = (*value.mesh.colors)[row][axis];
          coordinate = changed_float(coordinate);
        }, "color bits");
      }
      for (std::size_t axis = 0; axis < 2; ++axis)
        mutation([&](auto& value) {
          auto& coordinate = (*value.mesh.uv)[row][axis];
          coordinate = changed_float(coordinate);
        }, "UV bits");
    }
    for (std::size_t face = 0; face < reference.mesh.faces.size(); ++face) {
      for (std::size_t corner = 0; corner < 3; ++corner)
        mutation([&](auto& value) { value.mesh.faces[face][corner] ^= 1u; }, "triangle index");
      mutation([&](auto& value) { (*value.mesh.materials)[face] ^= 1u; }, "material ID");
    }
    for (std::size_t component = 0; component < reference.components.size(); ++component) {
      for (std::size_t face = 0; face < reference.components[component].source_triangles.size(); ++face)
        mutation([&](auto& value) { value.components[component].source_triangles[face] ^= 1u; },
                 "native component source triangle ID");
      mutation([&](auto& value) { value.components[component].flipped = !value.components[component].flipped; },
               "native component flipped flag");
      mutation([&](auto& value) {
        auto& volume = value.components[component].signed_volume_before;
        volume = std::bit_cast<double>(std::bit_cast<std::uint64_t>(volume) ^ std::uint64_t(1));
      }, "native component before-volume bits");
      mutation([&](auto& value) {
        auto& volume = value.components[component].signed_volume_after;
        volume = std::bit_cast<double>(std::bit_cast<std::uint64_t>(volume) ^ std::uint64_t(1));
      }, "native component after-volume bits");
      mutation([&](auto& value) { value.components[component].source_triangles.pop_back(); },
               "component source triangle count");
      mutation([&](auto& value) { value.components[component].source_triangles.clear(); },
               "empty component source triangles");
      mutation([&](auto& value) {
        auto& triangles = value.components[component].source_triangles;
        std::reverse(triangles.begin(), triangles.end());
      }, "component source triangle order");
      auto positive_zero = reference;
      positive_zero.components[component].signed_volume_before = 0.0;
      auto negative_zero = positive_zero;
      negative_zero.components[component].signed_volume_before = -0.0;
      different(positive_zero, negative_zero, "before-volume signed zero bits");
      positive_zero = reference;
      positive_zero.components[component].signed_volume_after = 0.0;
      negative_zero = positive_zero;
      negative_zero.components[component].signed_volume_after = -0.0;
      different(positive_zero, negative_zero, "after-volume signed zero bits");
    }
    const auto channel_shape = [&](auto member, const char* label) {
      mutation([&](auto& value) { (value.mesh.*member).reset(); }, label);
      mutation([&](auto& value) { (value.mesh.*member)->pop_back(); }, label);
      mutation([&](auto& value) { (value.mesh.*member)->clear(); }, label);
      mutation([&](auto& value) {
        auto& rows = *(value.mesh.*member);
        std::swap(rows.front(), rows.back());
      }, label);
      auto absent = reference;
      (absent.mesh.*member).reset();
      check(same_result_bits(absent, OwnedResult(absent)), "absent optional copied identity");
      auto present_empty = absent;
      (present_empty.mesh.*member).emplace();
      different(absent, present_empty, "null versus present empty channel");
    };
    channel_shape(&Fixture::normals, "normal channel shape/presence/order");
    channel_shape(&Fixture::tangents, "tangent channel shape/presence/order");
    channel_shape(&Fixture::uv, "UV channel shape/presence/order");
    channel_shape(&Fixture::colors, "color channel shape/presence/order");
    channel_shape(&Fixture::materials, "material channel shape/presence/order");
    mutation([](auto& value) { value.mesh.points.pop_back(); }, "vertex count");
    mutation([](auto& value) { value.mesh.faces.pop_back(); }, "triangle count");
    mutation([](auto& value) { value.components.pop_back(); }, "component count");
    mutation([](auto& value) { value.mesh.points.clear(); }, "empty vertices");
    mutation([](auto& value) { value.mesh.faces.clear(); }, "empty triangles");
    mutation([](auto& value) { value.components.clear(); }, "empty components");
    mutation([](auto& value) { std::swap(value.mesh.points.front(), value.mesh.points.back()); },
             "vertex source order");
    mutation([](auto& value) { std::swap(value.mesh.faces.front(), value.mesh.faces.back()); },
             "triangle source order");
    mutation([](auto& value) { std::swap(value.components.front(), value.components.back()); },
             "component record order");
    mutation([](auto& value) { value.mesh.points[0][0] = +0.0f; }, "position signed zero");
    mutation([](auto& value) { (*value.mesh.normals)[0][0] = -0.0f; }, "normal signed zero");
    mutation([](auto& value) { (*value.mesh.tangents)[0][1] = -0.0f; }, "tangent signed zero");
    mutation([](auto& value) { (*value.mesh.uv)[0][1] = +0.0f; }, "UV signed zero");
    mutation([](auto& value) { (*value.mesh.colors)[0][0] = -0.0f; }, "color signed zero");
    check(same_result_bits(OwnedResult{}, OwnedResult{}), "fully empty typed identity");
    std::cout << "{\"schema\":\"photonmesh-orientation-screen-comparison-self-test-1\","
              << "\"checks\":" << checks << ",\"valid\":true,\"timed\":false}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cout << "{\"schema\":\"photonmesh-orientation-screen-comparison-self-test-1\","
              << "\"checks\":" << checks << ",\"valid\":false,\"timed\":false,\"message\":";
    quoted(error.what());
    std::cout << "}\n";
    return 1;
  }
}
#endif
