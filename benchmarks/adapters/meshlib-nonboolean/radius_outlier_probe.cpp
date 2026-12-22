// Capability probe only. This is not a performance row or an equivalence
// certificate for arbitrary radii and point densities.
#include <MRMesh/MROutlierPoints.h>
#include <MRMesh/MRPointCloud.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

int main() {
  MR::PointCloud cloud;
  constexpr std::array<MR::Vector3f, 6> points{{
      {0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f},
      {0.5f, 0.0f, 0.0f},
      {2.0f, 0.0f, 0.0f},
      {2.25f, 0.0f, 0.0f},
      {10.0f, 0.0f, 0.0f},
  }};
  cloud.points.resize(points.size());
  for (std::size_t index = 0; index < points.size(); ++index)
    cloud.points[MR::VertId(index)] = points[index];
  cloud.validPoints.resize(points.size(), true);

  MR::OutliersDetector detector;
  constexpr auto mask = MR::OutlierTypeMask::WeaklyConnected;
  if (const auto result = detector.prepare(cloud, 0.75f, mask); !result)
    throw std::runtime_error(result.error());
  constexpr std::array<std::uint8_t, 6> expected_counts{{2, 2, 2, 1, 1, 0}};
  const auto &counts = detector.getWeaklyConnectedStat();
  if (counts.size() != expected_counts.size())
    throw std::runtime_error("MeshLib neighbor-count length changed");
  for (std::size_t index = 0; index < points.size(); ++index)
    if (counts[index] != expected_counts[index])
      throw std::runtime_error("MeshLib radius count differs from oracle");

  auto params = detector.getParams();
  params.maxNeighbors = 1;  // PhotonMesh minimum_neighbors=2: count < 2.
  detector.setParams(params);
  const auto result = detector.find(mask);
  if (!result)
    throw std::runtime_error(result.error());
  for (std::size_t index = 0; index < points.size(); ++index)
    if (result->test(MR::VertId(index)) != (index >= 3))
      throw std::runtime_error("MeshLib outlier classification differs from oracle");

  std::cout << "meshlib radius-outlier capability probe passed: six counts and six classifications\n";
}
