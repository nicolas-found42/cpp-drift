#pragma once

#include "physics/garage_map.hpp"
#include "physics/math.hpp"

#include <array>

namespace rx7::phys {

struct CarOBB {
  Vec2 center{};
  double yaw{0.0};
  double halfWidth{0.88};   // FD3S RX-7 width = 1.76 m
  double halfLength{2.14};  // FD3S RX-7 length = 4.28 m
};

struct CollisionContact {
  bool hit{false};
  Vec2 mtv{};          // Minimum translation vector pushing the car out of penetration
  Vec2 normal{};       // Unit normal pointing from obstacle toward car
  Vec2 contactPoint{}; // Approximate world-space contact point on the car
  double penetration{0.0};
};

struct CollisionResolution {
  bool collided{false};
  double maxImpactSpeed{0.0};
  Vec2 totalMtv{};
};

[[nodiscard]] std::array<Vec2, 4> computeOBBCorners(const CarOBB& obb) noexcept;

[[nodiscard]] CollisionContact detectCarPillarCollision(const CarOBB& car,
                                                        const PillarBox& pillar) noexcept;

[[nodiscard]] CollisionContact detectCarWallCollision(const CarOBB& car,
                                                      const GarageMap& map) noexcept;

[[nodiscard]] bool isCarCollidingAny(const CarOBB& car, const GarageMap& map) noexcept;

// Swept anti-tunneling substep mover + impulse deflection against pillars and perimeter walls.
[[nodiscard]] CollisionResolution moveAndCollideCar(Vec2& pos,
                                                    Vec2& vel,
                                                    double& yaw,
                                                    double& yawRate,
                                                    double halfWidth,
                                                    double halfLength,
                                                    double mass,
                                                    double yawInertia,
                                                    double dt,
                                                    const GarageMap& map) noexcept;

}  // namespace rx7::phys
