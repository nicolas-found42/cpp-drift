#pragma once

#include "physics/math.hpp"

#include <vector>

namespace rx7::phys {

struct PillarBox {
  Vec2 center{};
  double halfWidth{0.75};
  double halfLength{0.75};
};

struct GarageMap {
  double halfWidth{42.0};   // X in [-42, +42] (84 m wide)
  double halfLength{56.0};  // Z in [-56, +56] (112 m long)
  double ceilingHeight{5.2};

  Vec2 spawnPos{0.0, 28.0};
  double spawnYaw{0.0};  // Facing -Z down the central drift straight

  std::vector<PillarBox> pillars{};
};

[[nodiscard]] GarageMap createTokyoGarageMap();

}  // namespace rx7::phys
