/// @file SpatialGrid.hpp
/// @brief Read-only description of the spatial grid built by the Clusterer in its last run
/// @authors Simone Balducci

#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/data_structures/AssociationMap.hpp"
#include "CLUEstering/data_structures/AssociationMapView.hpp"
#include "CLUEstering/data_structures/internal/GridBinning.hpp"
#include "CLUEstering/detail/concepts.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

CLUE_NAMESPACE_BEGIN

/// @brief Geometry of the spatial grid built by the Clusterer
///
/// The grid is regular over the clustering space. The cells map each grid cell to the points it
/// contains, in CSR form: the points of cell `c` are the values in `[keys[c], keys[c + 1])`, and
/// the values are the positions of the points in the input given to `make_clusters`.
///
/// Geometry:
/// - along dimension `d` the grid covers `[min[d], max[d])` with `n_cells[d]` cells of size
///   `cell_size[d]`. A point goes in cell `(coord - min[d]) / cell_size[d]`, truncated and
///   clamped to `[0, n_cells[d] - 1]`, so points outside the range fall in the border cells.
/// - a periodic dimension covers one period, `[0, period)`, and its coordinates are wrapped into
///   that interval before binning.
/// - the global cell index is row-major: the last dimension varies fastest.
/// - in a batched run the grid is the same for all the batch items and the keys are concatenated,
///   so the cells of item `e` have global indexes from `e * total` to `(e + 1) * total - 1`,
///   where `total` is the product of `n_cells`.
/// - a point within rounding error of a cell edge can be in either of the two adjacent cells,
///   depending on how the compiler evaluates the division. `bin` and `cell` use the binning of
///   the Clusterer; other code that bins points again must not expect to reproduce the cells of
///   such points exactly.
///
/// @tparam Ndim The number of dimensions
/// @tparam TData The floating-point type of the coordinates
template <std::size_t Ndim, std::floating_point TData>
struct SpatialGridGeometry {
  /// @brief Lower edge of the grid along each dimension
  std::array<TData, Ndim> min;
  /// @brief Upper edge of the grid along each dimension
  std::array<TData, Ndim> max;
  /// @brief Size of the cells along each dimension
  std::array<TData, Ndim> cell_size;
  /// @brief Number of cells along each dimension
  std::array<std::int32_t, Ndim> n_cells;
  /// @brief Whether each dimension is periodic
  std::array<bool, Ndim> periodic;
  /// @brief Number of batch items in the last run, 1 for a run that is not batched
  std::size_t batch_size;

  /// @brief Number of cells of one batch item, the product of `n_cells`
  ALPAKA_FN_HOST_ACC constexpr std::int32_t cells_per_item() const {
    std::int32_t total = 1;
    for (auto dim = 0u; dim != Ndim; ++dim)
      total *= n_cells[dim];
    return total;
  }

  /// @brief Cell of a coordinate along one dimension, with the binning of the Clusterer
  ALPAKA_FN_ACC constexpr std::int32_t bin(TData coord, std::size_t dim) const {
    return internal::grid_bin(
        coord, min[dim], max[dim], cell_size[dim], n_cells[dim], periodic[dim]);
  }

  /// @brief Global index of the cell of a point
  ///
  /// @param coords The coordinates of the point
  /// @param item The batch item of the point, 0 for a run that is not batched
  ALPAKA_FN_ACC constexpr std::int32_t cell(const std::array<TData, Ndim>& coords,
                                            std::size_t item = 0) const {
    std::int32_t global = 0;
    for (auto dim = 0u; dim != Ndim; ++dim)
      global = global * n_cells[dim] + bin(coords[dim], dim);
    return global + static_cast<std::int32_t>(item) * cells_per_item();
  }
};

/// @brief View of a spatial grid that can be passed to kernels
///
/// It does not own the cells: it is valid as long as the grid it comes from.
///
/// @tparam Ndim The number of dimensions
/// @tparam TData The floating-point type of the coordinates
template <std::size_t Ndim, std::floating_point TData>
struct SpatialGridView : SpatialGridGeometry<Ndim, TData> {
  /// @brief Map from each global cell index to the indexes of the points it contains
  AssociationMapView cells;

  /// @brief Indexes of the points in a cell
  ALPAKA_FN_ACC std::span<const std::int32_t> points(std::int32_t cell) const {
    return cells[static_cast<std::size_t>(cell)];
  }
};

/// @brief Read-only description of the spatial grid built by the Clusterer in its last run
///
/// @tparam Ndim The number of dimensions
/// @tparam TData The floating-point type of the coordinates
/// @tparam TDev The device holding the cell associations
///
/// @note The object refers to the buffers of the Clusterer, which are overwritten by the next
/// `make_clusters` call and freed when the Clusterer is destroyed. Use
/// `Clusterer::releaseSpatialGrid` to take the grid out of the Clusterer.
/// @note The grid is filled asynchronously on the clustering queue. Copy it on that same queue,
/// or wait for it first.
/// @note Use `cells.extents()` for the number of keys and values: the underlying buffers can be
/// larger than the data they hold.
template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
struct SpatialGrid : SpatialGridGeometry<Ndim, TData> {
  /// @brief Map from each global cell index to the indexes of the points it contains
  const AssociationMap<TDev>& cells;

  /// @brief View of the grid that can be passed to kernels
  SpatialGridView<Ndim, TData> view() const { return {*this, cells.view()}; }
};

/// @brief Spatial grid taken out of a Clusterer, which owns the cell associations
///
/// It is returned by `Clusterer::releaseSpatialGrid`. The next clustering run of the Clusterer
/// does not change it.
///
/// @tparam Ndim The number of dimensions
/// @tparam TData The floating-point type of the coordinates
/// @tparam TDev The device holding the cell associations
///
/// @note The grid is filled asynchronously on the clustering queue. Read it on that same queue,
/// or wait for it first.
/// @note Use `cells.extents()` for the number of keys and values: the underlying buffers can be
/// larger than the data they hold.
template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
struct OwnedSpatialGrid : SpatialGridGeometry<Ndim, TData> {
  /// @brief Map from each global cell index to the indexes of the points it contains
  AssociationMap<TDev> cells;

  /// @brief View of the grid that can be passed to kernels
  SpatialGridView<Ndim, TData> view() const { return {*this, cells.view()}; }
};

CLUE_NAMESPACE_END
