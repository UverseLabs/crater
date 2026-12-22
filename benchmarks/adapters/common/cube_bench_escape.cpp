#include "cube_bench_escape.hpp"

#include <atomic>

extern "C" void cube_bench_escape(const void* mesh) noexcept {
  static std::atomic<const void*> sink;
  sink.store(mesh, std::memory_order_relaxed);
  std::atomic_signal_fence(std::memory_order_seq_cst);
}
