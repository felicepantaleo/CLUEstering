/// @file GridBinning.hpp
/// @brief Binning of a coordinate in a regular grid, shared by the tiles and the spatial grid
/// @authors Felice Pantaleo

#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/internal/math/math.hpp"

#include <concepts>
#include <cstdint>
#include <alpaka/alpaka.hpp>

CLUE_NAMESPACE_BEGIN
namespace internal {

  /// @brief Wrap a coordinate into [0, period)
  template <std::floating_point TData>
  ALPAKA_FN_ACC inline constexpr TData wrap_coordinate(TData coord, TData period) {
    auto wrapped = coord - math::floor(coord / period) * period;
    if (wrapped >= period)
      wrapped -= period;
    return wrapped;
  }

  /// @brief Bin of a coordinate along one dimension of a regular grid
  ///
  /// The bin is (coord - min) / bin_size, truncated and clamped to [0, n_bins - 1]. A periodic
  /// coordinate is first wrapped into one period, max - min.
  template <std::floating_point TData>
  ALPAKA_FN_ACC inline constexpr int32_t grid_bin(
      TData coord, TData min, TData max, TData bin_size, int32_t n_bins, bool periodic) {
    const auto x = periodic ? wrap_coordinate(coord, max - min) : coord;
    auto bin = static_cast<int32_t>((x - min) / bin_size);
    bin = math::min(bin, n_bins - 1);
    return math::max(bin, int32_t{0});
  }

}  // namespace internal
CLUE_NAMESPACE_END
