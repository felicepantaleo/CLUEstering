#include "CLUEstering/CLUEstering.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

namespace {

  constexpr int kRuns = 20;

  // Dense blobs with weights of very different size, so that the order of the density sums
  // changes their rounding, plus copies of some points, so that some densities are exactly equal.
  template <std::size_t Ndim>
  struct Dataset {
    std::vector<float> coordinates;  // Ndim columns of n values
    std::vector<float> weights;
    std::vector<std::uint32_t> tags;
    int32_t n = 0;
  };

  template <std::size_t Ndim>
  Dataset<Ndim> make_dataset(int32_t n_blob_points, int32_t n_copies) {
    std::mt19937 generator(12345u);
    std::normal_distribution<float> spread(0.f, 1.f);
    std::uniform_real_distribution<float> log_weight(-3.f, 3.f);
    const float centres[4] = {0.f, 3.f, 6.f, 20.f};

    std::vector<std::array<float, Ndim>> points;
    std::vector<float> weights;
    for (auto i = 0; i < n_blob_points; ++i) {
      std::array<float, Ndim> p;
      for (auto dim = 0u; dim < Ndim; ++dim) {
        p[dim] = centres[i % 4] + spread(generator);
      }
      points.push_back(p);
      weights.push_back(std::exp(log_weight(generator)));
    }
    for (auto i = 0; i < n_copies; ++i) {
      points.push_back(points[i]);
      weights.push_back(weights[i]);
    }

    Dataset<Ndim> data;
    data.n = static_cast<int32_t>(points.size());
    data.coordinates.resize(Ndim * points.size());
    for (auto dim = 0u; dim < Ndim; ++dim) {
      for (auto i = 0u; i < points.size(); ++i) {
        data.coordinates[dim * points.size() + i] = points[i][dim];
      }
    }
    data.weights = weights;
    // the tags are a permutation of the indexes, as the identifiers of the points in a detector
    data.tags.resize(points.size());
    for (auto i = 0u; i < points.size(); ++i) {
      data.tags[i] = static_cast<std::uint32_t>((i * 7919u) % points.size());
    }
    return data;
  }

  struct Result {
    std::vector<float> rho;
    std::vector<int32_t> nearest_higher;
    std::vector<int32_t> is_seed;
    std::vector<int> cluster_index;

    bool operator==(const Result&) const = default;
  };

  template <typename T>
  std::vector<T> from_device(clue::Queue& queue, const T* data, int32_t n) {
    std::vector<T> out(n);
    alpaka::memcpy(queue,
                   alpaka::createView(clue::host, out.data(), n),
                   alpaka::createView(alpaka::getDev(queue), data, n));
    alpaka::wait(queue);
    return out;
  }

  template <std::size_t Ndim, typename TClusterer>
  Result run_once(clue::Queue& queue,
                  TClusterer& algo,
                  Dataset<Ndim>& data,
                  bool use_tags,
                  std::span<const uint32_t> batch_item_sizes = {}) {
    auto coordinates = data.coordinates;
    auto weights = data.weights;
    std::vector<int> output(data.n);
    clue::PointsHost<Ndim> h_points(queue,
                                    data.n,
                                    std::span<float>(coordinates),
                                    std::span<float>(weights),
                                    std::span<int>(output));
    if (use_tags) {
      h_points.set_tags(std::span<const std::uint32_t>(data.tags));
    }
    clue::PointsDevice<Ndim> d_points(queue, data.n);
    if (batch_item_sizes.empty()) {
      algo.make_clusters(queue, h_points, d_points);
    } else {
      algo.make_clusters(queue, h_points, d_points, batch_item_sizes);
    }
    const auto& view = d_points.view();
    return Result{
        from_device(queue, view.rho().data(), data.n),
        from_device(queue, view.nearest_higher().data(), data.n),
        from_device(queue, view.is_seed().data(), data.n),
        std::vector<int>(h_points.clusterIndexes().begin(), h_points.clusterIndexes().end())};
  }

  // The number of runs whose result differs from the first one
  template <std::size_t Ndim, typename TClusterer>
  int count_differing_runs(clue::Queue& queue,
                           TClusterer& algo,
                           Dataset<Ndim>& data,
                           bool use_tags,
                           std::span<const uint32_t> batch_item_sizes = {}) {
    const auto reference = run_once(queue, algo, data, use_tags, batch_item_sizes);
    REQUIRE(reference.rho.size() == static_cast<std::size_t>(data.n));
    int differing = 0;
    for (auto run = 1; run < kRuns; ++run) {
      differing += !(run_once(queue, algo, data, use_tags, batch_item_sizes) == reference);
    }
    return differing;
  }

}  // namespace

TEST_CASE("The reproducible mode gives the same result in every run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  SUBCASE("2D, with and without tags") {
    auto data = make_dataset<2>(40000, 4000);
    clue::ReproducibleClusterer<2> algo(0.3f, 5.f, 0.6f);
    CHECK(count_differing_runs(queue, algo, data, true) == 0);
    CHECK(count_differing_runs(queue, algo, data, false) == 0);
  }

  SUBCASE("3D") {
    auto data = make_dataset<3>(40000, 4000);
    clue::ReproducibleClusterer<3> algo(0.5f, 5.f, 1.f);
    CHECK(count_differing_runs(queue, algo, data, true) == 0);
  }

  SUBCASE("2D, batched") {
    auto data = make_dataset<2>(40000, 4000);
    const std::vector<uint32_t> sizes = {20000u, static_cast<uint32_t>(data.n) - 20000u};
    clue::ReproducibleClusterer<2> algo(0.3f, 5.f, 0.6f);
    CHECK(count_differing_runs(queue, algo, data, true, std::span<const uint32_t>(sizes)) == 0);
  }
}

TEST_CASE("The default mode on this backend (information only)") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);
  auto data = make_dataset<2>(40000, 4000);
  clue::Clusterer<2> algo(0.3f, 5.f, 0.6f);
  const auto reference = run_once(queue, algo, data, true);
  int rho = 0, nearest_higher = 0, seeds = 0, numbering = 0;
  for (auto run = 1; run < kRuns; ++run) {
    const auto r = run_once(queue, algo, data, true);
    rho += r.rho != reference.rho;
    nearest_higher += r.nearest_higher != reference.nearest_higher;
    seeds += r.is_seed != reference.is_seed;
    numbering += r.cluster_index != reference.cluster_index;
  }
  MESSAGE("default mode, runs that differ from the first one, of "
          << kRuns - 1 << ": rho " << rho << ", nearest higher " << nearest_higher << ", seeds "
          << seeds << ", cluster index " << numbering);
}
