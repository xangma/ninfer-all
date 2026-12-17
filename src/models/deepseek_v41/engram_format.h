#pragma once

#include <cstdint>

namespace ninfer::models::deepseek_v41 {

// The two 256-value encodings have distinct strides. The loader checks the format
// against the stored tensor before passing the stride to the reader and executor.
inline constexpr std::uint32_t kEngramIq4RowBytes = 144;
inline constexpr std::uint32_t kEngramQ5RowBytes  = 176;

} // namespace ninfer::models::deepseek_v41
