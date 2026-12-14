#include "CLUEstering/CLUEstering.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

namespace {

  // Distance from a cell edge, in units of the cell size, below which the rounding of the
  // binning can put a point in either of the two adjacent cells
  constexpr double edge_tolerance = 1e-3;

  // Whether a coordinate can be in the given bin, computed as documented in SpatialGrid.
  // A coordinate within rounding error of a cell edge is accepted in both adjacent cells.
  template <typename TData>
  bool can_be_in_bin(TData coord, TData min, TData cell_size, int32_t n_bins, int32_t bin) {
    const auto position = (static_cast<double>(coord) - min) / cell_size;
    const auto clamp = [n_bins](double b) {
      return std::clamp(static_cast<int32_t>(std::floor(b)), 0, n_bins - 1);
    };
    return bin == clamp(position) || bin == clamp(position - edge_tolerance) ||
           bin == clamp(position + edge_tolerance);
  }

  // Whether a point can be in the given global cell. The global index is row-major, with the
  // last dimension varying fastest, and the cells of each batch item follow the previous ones.
  template <std::size_t Ndim, typename TData>
  bool can_be_in_cell(const clue::PointsHost<Ndim, float>& points,
                      const clue::SpatialGridGeometry<Ndim, TData>& grid,
                      int32_t point,
                      std::size_t event,
                      int32_t cell) {
    int32_t cells_per_event = 1;
    for (auto n : grid.n_cells)
      cells_per_event *= n;
    if (cell / cells_per_event != static_cast<int32_t>(event))
      return false;

    auto local_cell = cell % cells_per_event;
    for (int dim = Ndim - 1; dim >= 0; --dim) {
      const auto bin = local_cell % grid.n_cells[dim];
      local_cell /= grid.n_cells[dim];
      if (!can_be_in_bin(
              points.coords(dim)[point], grid.min[dim], grid.cell_size[dim], grid.n_cells[dim], bin))
        return false;
    }
    return true;
  }

  template <typename TDev>
  struct HostCells {
    std::vector<int32_t> keys;
    std::vector<int32_t> values;
  };

  // Copy the cells to the host with a plain memcpy of the CSR buffers
  template <typename TDev, typename TGrid>
  HostCells<TDev> copy_to_host(clue::Queue& queue, const TGrid& grid) {
    const auto extents = grid.cells.extents();
    const auto containers = grid.cells.extract();

    HostCells<TDev> host_cells{std::vector<int32_t>(extents.keys + 1),
                               std::vector<int32_t>(extents.values)};
    alpaka::memcpy(queue,
                   alpaka::createView(clue::host, host_cells.keys.data(), extents.keys + 1),
                   alpaka::createView(queue, containers.keys.data(), extents.keys + 1));
    alpaka::memcpy(queue,
                   alpaka::createView(clue::host, host_cells.values.data(), extents.values),
                   alpaka::createView(queue, containers.values.data(), extents.values));
    alpaka::wait(queue);
    return host_cells;
  }

  int32_t product(const auto& values) {
    return std::accumulate(values.begin(), values.end(), int32_t{1}, std::multiplies<>{});
  }

  // Whether two clusterings are the same partition of the points, up to the cluster labels
  bool same_partition(std::span<const int32_t> a, std::span<const int32_t> b) {
    if (a.size() != b.size())
      return false;
    std::map<int32_t, int32_t> a_to_b;
    std::map<int32_t, int32_t> b_to_a;
    for (auto i = 0u; i != a.size(); ++i) {
      const auto [ia, new_a] = a_to_b.try_emplace(a[i], b[i]);
      const auto [ib, new_b] = b_to_a.try_emplace(b[i], a[i]);
      if (ia->second != b[i] || ib->second != a[i])
        return false;
    }
    return true;
  }

  // Count the points that are not in the cell that the view computes for them
  struct KernelCountMisplaced {
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  clue::SpatialGridView<2, float> grid,
                                  const float* x,
                                  const float* y,
                                  int32_t n_points,
                                  int32_t item_size,
                                  int32_t* misplaced) const {
      for (auto i : alpaka::uniformElements(acc, n_points)) {
        const auto cell = grid.cell({x[i], y[i]}, static_cast<std::size_t>(i / item_size));
        bool found = false;
        for (auto point : grid.points(cell))
          found = found || point == static_cast<int32_t>(i);
        if (!found)
          alpaka::atomicAdd(acc, misplaced, 1, alpaka::hierarchy::Blocks{});
      }
    }
  };

  // Number of points that are not in the cell that the view computes for them, on the device
  int32_t count_misplaced(clue::Queue& queue,
                          const clue::SpatialGridView<2, float>& grid,
                          const clue::PointsHost<2>& h_points,
                          int32_t item_size) {
    const auto n_points = static_cast<clue::Idx>(h_points.size());
    const auto device = alpaka::getDev(queue);
    auto x = alpaka::allocBuf<float, clue::Idx>(device, n_points);
    auto y = alpaka::allocBuf<float, clue::Idx>(device, n_points);
    auto misplaced = alpaka::allocBuf<int32_t, clue::Idx>(device, clue::Idx{1});
    alpaka::memcpy(queue, x, alpaka::createView(clue::host, h_points.coords(0).data(), n_points));
    alpaka::memcpy(queue, y, alpaka::createView(clue::host, h_points.coords(1).data(), n_points));
    alpaka::memset(queue, misplaced, 0);

    const auto block_size = clue::Idx{256};
    const auto work_division = clue::make_workdiv<clue::internal::Acc>(
        clue::divide_up_by(n_points, block_size), block_size);
    alpaka::exec<clue::internal::Acc>(queue,
                                      work_division,
                                      KernelCountMisplaced{},
                                      grid,
                                      std::data(x),
                                      std::data(y),
                                      static_cast<int32_t>(n_points),
                                      item_size,
                                      std::data(misplaced));
    int32_t result = 0;
    alpaka::memcpy(queue, alpaka::createView(clue::host, &result, clue::Idx{1}), misplaced);
    alpaka::wait(queue);
    return result;
  }

}  // namespace

TEST_CASE("Test getSpatialGrid before clustering") {
  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  CHECK_THROWS_AS(algo.getSpatialGrid(), std::runtime_error);
}

TEST_CASE("Test spatial grid of a single run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);
  const auto n_points = h_points.size();

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  algo.make_clusters(queue, h_points);

  const auto grid = algo.getSpatialGrid();
  CHECK(grid.batch_size == 1);
  CHECK(grid.cells.extents().keys == static_cast<std::size_t>(product(grid.n_cells)));
  CHECK(grid.cells.extents().values == static_cast<std::size_t>(n_points));
  for (auto dim = 0u; dim != 2; ++dim) {
    CHECK_FALSE(grid.periodic[dim]);
    CHECK(grid.min[dim] < grid.max[dim]);
    CHECK(grid.n_cells[dim] >= 1);
    CHECK(grid.cell_size[dim] ==
          doctest::Approx((grid.max[dim] - grid.min[dim]) / grid.n_cells[dim]));
  }

  const auto host_cells = copy_to_host<clue::Device>(queue, grid);
  CHECK(host_cells.keys.front() == 0);
  CHECK(host_cells.keys.back() == n_points);

  // Every point is in exactly one cell, the one given by the exported geometry
  std::vector<int32_t> seen(n_points, 0);
  std::vector<int32_t> misplaced;
  for (auto cell = 0u; cell + 1 < host_cells.keys.size(); ++cell) {
    for (auto i = host_cells.keys[cell]; i != host_cells.keys[cell + 1]; ++i) {
      const auto point = host_cells.values[i];
      ++seen[point];
      if (!can_be_in_cell(h_points, grid, point, 0, static_cast<int32_t>(cell)))
        misplaced.push_back(point);
    }
  }
  CHECK(misplaced == std::vector<int32_t>{});
  CHECK(std::ranges::all_of(seen, [](auto count) { return count == 1; }));
}

TEST_CASE("Test spatial grid follow the user extremes") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  const std::pair<float, float> extremes[2] = {{-100.f, 100.f}, {-50.f, 50.f}};
  algo.setExtremes(extremes);
  algo.make_clusters(queue, h_points);

  const auto grid = algo.getSpatialGrid();
  CHECK(grid.min[0] == -100.f);
  CHECK(grid.max[0] == 100.f);
  CHECK(grid.min[1] == -50.f);
  CHECK(grid.max[1] == 50.f);

  // Changing the extremes after the run does not change the description of the built grid
  const std::pair<float, float> other_extremes[2] = {{0.f, 1.f}, {0.f, 1.f}};
  algo.setExtremes(other_extremes);
  const auto same_grid = algo.getSpatialGrid();
  CHECK(same_grid.min == grid.min);
  CHECK(same_grid.max == grid.max);
}

TEST_CASE("Test spatial grid of a periodic run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  algo.setWrappedCoordinates(0, 1);
  const float period = 2.f * std::numbers::pi_v<float>;
  const clue::PeriodicEuclideanMetric<2, float> metric{0.f, period};
  algo.make_clusters(queue, h_points, metric);

  const auto grid = algo.getSpatialGrid();
  CHECK_FALSE(grid.periodic[0]);
  CHECK(grid.periodic[1]);
  CHECK(grid.min[1] == 0.f);
  CHECK(grid.max[1] == doctest::Approx(period));
}

TEST_CASE("Test spatial grid of a batched run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/batched_data_1024.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);
  const auto n_points = h_points.size();

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  const std::size_t n_events = 10;
  const uint32_t event_size = 1024;
  std::vector<uint32_t> event_sizes(n_events, event_size);
  algo.make_clusters(queue, h_points, event_sizes);

  const auto grid = algo.getSpatialGrid();
  const auto n_cells_total = product(grid.n_cells);
  CHECK(grid.batch_size == n_events);
  CHECK(grid.cells.extents().keys == n_cells_total * n_events);
  CHECK(grid.cells.extents().values == static_cast<std::size_t>(n_points));

  const auto host_cells = copy_to_host<clue::Device>(queue, grid);
  std::vector<int32_t> misplaced;
  for (auto cell = 0u; cell + 1 < host_cells.keys.size(); ++cell) {
    for (auto i = host_cells.keys[cell]; i != host_cells.keys[cell + 1]; ++i) {
      const auto point = host_cells.values[i];
      const auto event = static_cast<std::size_t>(point) / event_size;
      if (!can_be_in_cell(h_points, grid, point, event, static_cast<int32_t>(cell)))
        misplaced.push_back(point);
    }
  }
  CHECK(misplaced == std::vector<int32_t>{});
}

TEST_CASE("Test releaseSpatialGrid before clustering") {
  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  CHECK_THROWS_AS(algo.releaseSpatialGrid(), std::runtime_error);
}

TEST_CASE("Test released spatial grid is not changed by the next run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);
  const auto other_file_path = std::string(TEST_DATA_DIR) + "/batched_data_1024.csv";
  clue::PointsHost<2> other_points = clue::read_csv<2, float>(queue, other_file_path);
  clue::PointsHost<2> fresh_points = clue::read_csv<2, float>(queue, other_file_path);

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  algo.make_clusters(queue, h_points);
  const auto before = copy_to_host<clue::Device>(queue, algo.getSpatialGrid());

  const auto grid = algo.releaseSpatialGrid();
  CHECK_THROWS_AS(algo.getSpatialGrid(), std::runtime_error);
  CHECK_THROWS_AS(algo.releaseSpatialGrid(), std::runtime_error);

  // The next run builds a new grid and gives the same clusters as a new Clusterer
  algo.make_clusters(queue, other_points);
  clue::Clusterer<2> fresh(1.3f, 10.f, 1.3f);
  fresh.make_clusters(queue, fresh_points);
  CHECK(same_partition(other_points.clusterIndexes(), fresh_points.clusterIndexes()));
  CHECK(algo.getSpatialGrid().cells.extents().values == other_points.size());

  // The released grid still holds the first run
  const auto after = copy_to_host<clue::Device>(queue, grid);
  CHECK(after.keys == before.keys);
  CHECK(after.values == before.values);
  CHECK(count_misplaced(queue, grid.view(), h_points, static_cast<int32_t>(h_points.size())) == 0);
}

TEST_CASE("Test spatial grid view finds the cell of each point") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);
  const auto n_points = static_cast<int32_t>(h_points.size());

  SUBCASE("Single run") {
    clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
    algo.make_clusters(queue, h_points);
    CHECK(count_misplaced(queue, algo.getSpatialGrid().view(), h_points, n_points) == 0);
  }

  SUBCASE("Periodic run") {
    clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
    algo.setWrappedCoordinates(0, 1);
    const clue::PeriodicEuclideanMetric<2, float> metric{0.f, 2.f * std::numbers::pi_v<float>};
    algo.make_clusters(queue, h_points, metric);
    CHECK(count_misplaced(queue, algo.getSpatialGrid().view(), h_points, n_points) == 0);
  }
}

TEST_CASE("Test released spatial grid of a batched run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/batched_data_1024.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);
  const auto n_points = h_points.size();

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  const std::size_t n_events = 10;
  const uint32_t event_size = 1024;
  std::vector<uint32_t> event_sizes(n_events, event_size);
  algo.make_clusters(queue, h_points, event_sizes);

  const auto grid = algo.releaseSpatialGrid();
  CHECK(grid.batch_size == n_events);
  CHECK(grid.cells.extents().keys == static_cast<std::size_t>(grid.cells_per_item()) * n_events);
  CHECK(grid.cells.extents().values == static_cast<std::size_t>(n_points));
  CHECK(count_misplaced(queue, grid.view(), h_points, static_cast<int32_t>(event_size)) == 0);
}
