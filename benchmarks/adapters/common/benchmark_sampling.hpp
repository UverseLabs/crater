#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace boolcompute_bench {

struct sampling_config {
  std::size_t samples = 11;
  std::optional<std::size_t> warmup;

  std::size_t warmups_or(std::size_t historical_default) const {
    return warmup.value_or(historical_default);
  }
};

inline std::size_t parse_sample_count(std::string_view text,
                                    std::string_view option, bool allow_zero) {
  constexpr std::size_t maximum = 1'000'000;
  const auto fail = [&]() -> std::size_t {
    throw std::runtime_error(std::string(option) +
                            " requires decimal digits in range " +
                            (allow_zero ? "0" : "1") + "..1000000");
  };
  if (text.empty()) return fail();
  std::size_t count = 0;
  for (const char digit : text) {
    if (digit < '0' || digit > '9') return fail();
    const auto value = static_cast<std::size_t>(digit - '0');
    if (count > (maximum - value) / 10) return fail();
    count = count * 10 + value;
  }
  if (!allow_zero && count == 0) return fail();
  return count;
}

// Options are trailing, leaving every historical positional invocation intact.
// Parse before input I/O or native initialization, and pass the immutable config
// through the timed harness; never consult the environment in timed operations.
inline sampling_config parse_sampling_options(int &argc, char **argv) {
  sampling_config config;
  int first_option = argc;
  for (int index = 1; index < argc; ++index) {
    if (std::string_view(argv[index]).substr(0, 2) == "--") {
      first_option = index;
      break;
    }
  }
  bool samples_seen = false;
  for (int index = first_option; index < argc; index += 2) {
    const std::string_view option = argv[index];
    if (option != "--samples" && option != "--warmup")
      throw std::runtime_error("unknown sampling option: " + std::string(option));
    if (index + 1 == argc)
      throw std::runtime_error("missing value for " + std::string(option));
    if (option == "--samples") {
      if (samples_seen) throw std::runtime_error("duplicate --samples");
      config.samples = parse_sample_count(argv[index + 1], option, false);
      samples_seen = true;
    } else {
      if (config.warmup.has_value())
        throw std::runtime_error("duplicate --warmup");
      config.warmup = parse_sample_count(argv[index + 1], option, true);
    }
  }
  argc = first_option;
  return config;
}

}  // namespace boolcompute_bench
