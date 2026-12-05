#include "physics/collision.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rx7::phys {

namespace {

void projectCorners(const std::array<Vec2, 4>& corners,
                    const Vec2& axis,
                    double& outMin,
                    double& outMax) noexcept {
  outMin = dot(corners[0], axis);
  outMax = outMin;
  for (std::size_t i = 1; i < 4; ++i) {
    const double p = dot(corners[i], axis);
    outMin = std::min(outMin, p);
    outMax = std::max(outMax, p);
  }
}

Vec2 findDeepestCorner(const std::array<Vec2, 4>& corners, const Vec2& normal) noexcept {
  // Deepest corner into the obstacle is the corner with minimum projection along normal
  std::size_t bestIdx = 0;
  double bestProj = dot(corners[0], normal);
  for (std::size_t i = 1; i < 4; ++i) {
    const double p = dot(corners[i], normal);
    if (p < bestProj) {
      bestProj = p;
      bestIdx = i;
    }
  }
  return corners[bestIdx];
}

void applyImpactImpulse(Vec2& vel,
                        double& yawRate,
                        const Vec2& carCenter,
                        const CollisionContact& contact,
                        double mass,
                        double yawInertia,
                        double& outImpactSpeed) noexcept {
  const Vec2 r = contact.contactPoint - carCenter;
  // 2D cross product for Y-up yawRate: omega x r = (-yawRate * r.z, +yawRate * r.x)
  // Wait: verify sign with right-handed +Y rotation:
  // forward = (-sin(yaw), -cos(yaw)), d(forward)/dt = (-cos(yaw), sin(yaw))*yawRate = -right*yawRate
  // For local point (rx, rz) rotated by yaw, v_rot = (yawRate * r.z, -yawRate * r.x).
  const Vec2 vRot{yawRate * r.z, -yawRate * r.x};
  const Vec2 vContact = vel + vRot;

  const double vn = dot(vContact, contact.normal);
  if (vn >= 0.0) {
    return;
  }

  outImpactSpeed = std::max(outImpactSpeed, -vn);

  // 2D cross r x n along +Y axis: (r.z * n.x - r.x * n.z) matches vRot = (w * r.z, -w * r.x)
  const double rCrossN = r.z * contact.normal.x - r.x * contact.normal.z;
  const double invMass = 1.0 / mass;
  const double invInertia = 1.0 / yawInertia;
  const double denomN = invMass + (rCrossN * rCrossN) * invInertia;

  constexpr double kRestitution = 0.24;
  const double jn = -(1.0 + kRestitution) * vn / std::max(1e-9, denomN);

  const Vec2 impulseN = contact.normal * jn;
  vel += impulseN * invMass;
  yawRate += (rCrossN * jn) * invInertia;

  // Tangential wall-scrape friction
  const Vec2 tangent{-contact.normal.z, contact.normal.x};
  const double vt = dot(vContact, tangent);
  const double rCrossT = r.z * tangent.x - r.x * tangent.z;
  const double denomT = invMass + (rCrossT * rCrossT) * invInertia;
  constexpr double kWallFriction = 0.20;
  const double jtRaw = -vt / std::max(1e-9, denomT);
  const double maxJt = kWallFriction * std::abs(jn);
  const double jt = std::clamp(jtRaw, -maxJt, maxJt);

  const Vec2 impulseT = tangent * jt;
  vel += impulseT * invMass;
  yawRate += (rCrossT * jt) * invInertia;
  yawRate = std::clamp(yawRate, -8.0, 8.0);
}

}  // namespace

std::array<Vec2, 4> computeOBBCorners(const CarOBB& obb) noexcept {
  const Vec2 r = rightFromYaw(obb.yaw) * obb.halfWidth;
  const Vec2 f = forwardFromYaw(obb.yaw) * obb.halfLength;
  return {
      obb.center + r + f,  // Front-Right
      obb.center - r + f,  // Front-Left
      obb.center - r - f,  // Rear-Left
      obb.center + r - f   // Rear-Right
  };
}

CollisionContact detectCarPillarCollision(const CarOBB& car, const PillarBox& pillar) noexcept {
  CollisionContact result{};

  // Broad-phase AABB radius reject
  const double carRad = std::hypot(car.halfWidth, car.halfLength);
  const double pilRad = std::hypot(pillar.halfWidth, pillar.halfLength);
  const Vec2 delta = car.center - pillar.center;
  if (lengthSq(delta) > (carRad + pilRad) * (carRad + pilRad)) {
    return result;
  }

  const std::array<Vec2, 4> carCorners = computeOBBCorners(car);
  const std::array<Vec2, 4> pillarCorners{
      Vec2{pillar.center.x + pillar.halfWidth, pillar.center.z + pillar.halfLength},
      Vec2{pillar.center.x - pillar.halfWidth, pillar.center.z + pillar.halfLength},
      Vec2{pillar.center.x - pillar.halfWidth, pillar.center.z - pillar.halfLength},
      Vec2{pillar.center.x + pillar.halfWidth, pillar.center.z - pillar.halfLength},
  };

  const std::array<Vec2, 4> axes{
      rightFromYaw(car.yaw),
      forwardFromYaw(car.yaw),
      Vec2{1.0, 0.0},
      Vec2{0.0, 1.0},
  };

  double minOverlap = std::numeric_limits<double>::max();
  Vec2 bestAxis{1.0, 0.0};

  for (const Vec2& axis : axes) {
    double cMin = 0.0;
    double cMax = 0.0;
    double pMin = 0.0;
    double pMax = 0.0;
    projectCorners(carCorners, axis, cMin, cMax);
    projectCorners(pillarCorners, axis, pMin, pMax);

    const double overlap = std::min(cMax, pMax) - std::max(cMin, pMin);
    if (overlap <= 0.0) {
      return result;  // Separating axis found
    }

    if (overlap < minOverlap) {
      minOverlap = overlap;
      bestAxis = axis;
    }
  }

  // Orient normal from pillar toward car
  if (dot(delta, bestAxis) < 0.0) {
    bestAxis = bestAxis * -1.0;
  }

  result.hit = true;
  result.normal = bestAxis;
  result.penetration = minOverlap;
  result.mtv = bestAxis * minOverlap;
  result.contactPoint = findDeepestCorner(carCorners, bestAxis);
  return result;
}

CollisionContact detectCarWallCollision(const CarOBB& car, const GarageMap& map) noexcept {
  CollisionContact result{};
  const std::array<Vec2, 4> corners = computeOBBCorners(car);

  double minX = corners[0].x;
  double maxX = corners[0].x;
  double minZ = corners[0].z;
  double maxZ = corners[0].z;
  for (std::size_t i = 1; i < 4; ++i) {
    minX = std::min(minX, corners[i].x);
    maxX = std::max(maxX, corners[i].x);
    minZ = std::min(minZ, corners[i].z);
    maxZ = std::max(maxZ, corners[i].z);
  }

  Vec2 mtv{0.0, 0.0};
  if (minX < -map.halfWidth) {
    mtv.x += (-map.halfWidth - minX);
  }
  if (maxX > map.halfWidth) {
    mtv.x += (map.halfWidth - maxX);
  }
  if (minZ < -map.halfLength) {
    mtv.z += (-map.halfLength - minZ);
  }
  if (maxZ > map.halfLength) {
    mtv.z += (map.halfLength - maxZ);
  }

  const double mag = length(mtv);
  if (mag <= 1e-12) {
    return result;
  }

  result.hit = true;
  result.mtv = mtv;
  result.penetration = mag;
  result.normal = mtv / mag;
  result.contactPoint = findDeepestCorner(corners, result.normal);
  return result;
}

bool isCarCollidingAny(const CarOBB& car, const GarageMap& map) noexcept {
  if (detectCarWallCollision(car, map).hit) {
    return true;
  }
  for (const PillarBox& pillar : map.pillars) {
    if (detectCarPillarCollision(car, pillar).hit) {
      return true;
    }
  }
  return false;
}

CollisionResolution moveAndCollideCar(Vec2& pos,
                                      Vec2& vel,
                                      double& yaw,
                                      double& yawRate,
                                      double halfWidth,
                                      double halfLength,
                                      double mass,
                                      double yawInertia,
                                      double dt,
                                      const GarageMap& map) noexcept {
  CollisionResolution res{};

  // Anti-tunneling subdivision: never translate more than 0.20 m per collision check
  const Vec2 fullDisp = vel * dt;
  const double dispLen = length(fullDisp);
  constexpr double kMaxStepDist = 0.20;
  const int rawSteps = static_cast<int>(std::ceil(dispLen / kMaxStepDist));
  const int substeps = std::clamp(rawSteps, 1, 128);
  const double subDt = dt / static_cast<double>(substeps);

  constexpr double kSeparationSlop = 1e-4;

  for (int step = 0; step < substeps; ++step) {
    pos += vel * subDt;
    yaw = wrapAngle(yaw + yawRate * subDt);

    // Resolve up to 3 iterations per substep so corner + pillar combos settle cleanly
    for (int iter = 0; iter < 3; ++iter) {
      bool anyHit = false;

      // 1. Structural pillars
      for (const PillarBox& pillar : map.pillars) {
        const CarOBB obb{pos, yaw, halfWidth, halfLength};
        const CollisionContact c = detectCarPillarCollision(obb, pillar);
        if (c.hit) {
          anyHit = true;
          res.collided = true;
          const Vec2 push = c.normal * (c.penetration + kSeparationSlop);
          pos += push;
          res.totalMtv += push;
          applyImpactImpulse(vel, yawRate, pos, c, mass, yawInertia, res.maxImpactSpeed);
        }
      }

      // 2. Perimeter walls
      {
        const CarOBB obb{pos, yaw, halfWidth, halfLength};
        const CollisionContact c = detectCarWallCollision(obb, map);
        if (c.hit) {
          anyHit = true;
          res.collided = true;
          const Vec2 push = c.normal * (c.penetration + kSeparationSlop);
          pos += push;
          res.totalMtv += push;
          applyImpactImpulse(vel, yawRate, pos, c, mass, yawInertia, res.maxImpactSpeed);
        }
      }

      if (!anyHit) {
        break;
      }
    }
  }

  return res;
}

}  // namespace rx7::phys
