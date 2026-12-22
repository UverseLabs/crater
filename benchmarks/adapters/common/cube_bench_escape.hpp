#pragma once

// Compiled as an ordinary non-LTO object so optimized adapters cannot prove
// that freshly constructed native meshes are unused before the timer stops.
extern "C" void cube_bench_escape(const void* mesh) noexcept;
