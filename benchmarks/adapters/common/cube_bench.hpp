#pragma once

#include "cube_probe_output.hpp"
#include "cube_bench_escape.hpp"
#include "cube_output_trace.hpp"

#include <charconv>
#include <chrono>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

namespace cube_probe {

template <class Build, class Extract>
int benchmark(std::string_view library, std::string_view revision,
              std::string_view samples_text, std::string_view size_text,
              Build build, Extract extract,
              std::string_view operations_text = "128") {
  unsigned samples = 0;
  const auto parsed = std::from_chars(samples_text.data(),
                                      samples_text.data() + samples_text.size(), samples);
  if (parsed.ec != std::errc{} ||
      parsed.ptr != samples_text.data() + samples_text.size() ||
      samples < 1 || samples > 10000)
    throw std::runtime_error("samples must be 1..10000");
  const float selected_size = size_text == "0.5" ? 0.5f
      : size_text == "1" ? 1.0f : size_text == "2" ? 2.0f : 0.0f;
  if (selected_size == 0.0f)
    throw std::runtime_error("size must be 0.5, 1, or 2");
  unsigned operations_per_tick = 0;
  const auto parsed_operations = std::from_chars(operations_text.data(),
      operations_text.data() + operations_text.size(), operations_per_tick);
  if (parsed_operations.ec != std::errc{} ||
      parsed_operations.ptr != operations_text.data() + operations_text.size() ||
      (operations_per_tick != 128 && operations_per_tick != 4096))
    throw std::runtime_error("operations per tick must be 128 or 4096");
  constexpr unsigned warmup = 20;
  const auto timed_scope = operations_per_tick == 128
      ? "fresh-native-cpu-indexed-mesh-construction-batch128-v1"
      : "fresh-native-cpu-indexed-mesh-construction-batch4096-v1";
  using clock = std::chrono::steady_clock;
  std::cout << std::setprecision(17)
            << "{\"schema\":\"photonmesh-cube-construction-screen-1\",\"library\":\""
            << library << "\",\"revision\":\"" << revision
            << "\",\"timed_scope\":\"" << timed_scope << "\","
               "\"samples\":" << samples << ",\"warmup\":" << warmup
            << ",\"operations_per_tick\":" << operations_per_tick
            << ",\"cases\":[";
  bool first_case = true;
  for (const float size : {selected_size}) {
    const auto timed = [&](unsigned count, const mesh_data* expected) {
      using native_type = decltype(build(size));
      std::vector<native_type> outputs;
      outputs.reserve(count);
      const auto start = clock::now();
      for (unsigned index = 0; index < count; ++index)
      {
        outputs.emplace_back(build(size));
        cube_bench_escape(static_cast<const void*>(&outputs.back()));
      }
      const auto elapsed = std::chrono::duration<double, std::milli>(clock::now() - start).count()
          / count;
      mesh_data first;
      auto trace = trace_offset;
      for (unsigned index = 0; index < count; ++index) {
        auto actual = extract(outputs[index]);
        if (expected && (actual.vertices != expected->vertices ||
                         actual.triangles != expected->triangles))
          throw std::runtime_error("native cube output changed between calls");
        trace_word(trace, mesh_trace(actual));
        if (index == 0) first = std::move(actual);
      }
      return std::tuple<double, mesh_data, std::string>{
          elapsed, std::move(first), trace_hex(trace)};
    };
    const auto [one_shot_ms, expected, one_shot_trace] = timed(1, nullptr);
    if (expected.vertices.size() != 8 || expected.triangles.size() != 12)
      throw std::runtime_error("native cube has unexpected topology");
    std::vector<std::string> warmup_traces;
    warmup_traces.reserve(warmup);
    for (unsigned index = 0; index < warmup; ++index)
      warmup_traces.push_back(std::get<2>(timed(operations_per_tick, &expected)));
    std::vector<double> warm_ms;
    std::vector<std::string> warm_traces;
    warm_ms.reserve(samples);
    warm_traces.reserve(samples);
    for (unsigned index = 0; index < samples; ++index) {
      const auto [elapsed, first, trace] = timed(operations_per_tick, &expected);
      warm_ms.push_back(elapsed);
      warm_traces.push_back(trace);
    }
    if (!first_case) std::cout << ',';
    first_case = false;
    std::cout << "{\"size\":" << size << ",\"one_shot_ms\":" << one_shot_ms
              << ",\"one_shot_trace\":\"" << one_shot_trace << "\""
              << ",\"warm_ms\":[";
    for (unsigned index = 0; index < samples; ++index) {
      if (index) std::cout << ',';
      std::cout << warm_ms[index];
    }
    std::cout << "],\"warmup_traces\":[";
    for (unsigned index = 0; index < warmup; ++index) {
      if (index) std::cout << ',';
      std::cout << '"' << warmup_traces[index] << '"';
    }
    std::cout << "],\"warm_traces\":[";
    for (unsigned index = 0; index < samples; ++index) {
      if (index) std::cout << ',';
      std::cout << '"' << warm_traces[index] << '"';
    }
    std::cout << "],\"outputs_checked\":"
              << 1 + (samples + warmup) * operations_per_tick << '}';
  }
  std::cout << "]}\n";
  return 0;
}

}  // namespace cube_probe
