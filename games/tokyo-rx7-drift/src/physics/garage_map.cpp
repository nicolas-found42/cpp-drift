#include "physics/garage_map.hpp"

#include <array>

namespace rx7::phys {

GarageMap createTokyoGarageMap() {
  GarageMap map{};
  map.halfWidth = 42.0;
  map.halfLength = 56.0;
  map.ceilingHeight = 5.2;
  map.spawnPos = {0.0, 28.0};
  map.spawnYaw = 0.0;

  // Authentic Tokyo underground deck layout:
  // Wide central gymkhana plaza (X in [-18, 18], Z in [-18, 18]),
  // inner slalom/figure-8 structural columns, and outer bay columns with wide drift sweepers.
  constexpr std::array<double, 4> kColX = {-30.0, -16.0, 16.0, 30.0};
  constexpr std::array<double, 4> kColZ = {-38.0, -18.0, 18.0, 38.0};

  map.pillars.reserve(16);
  for (double cx : kColX) {
    for (double cz : kColZ) {
      map.pillars.push_back(PillarBox{
          .center = {cx, cz},
          .halfWidth = 0.85,
          .halfLength = 0.85,
      });
    }
  }

  return map;
}

}  // namespace rx7::phys
