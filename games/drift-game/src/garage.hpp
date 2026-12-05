#pragma once

#include "math_types.hpp"
#include <vector>

namespace rx7 {

// Explicit non-coplanar vertical layering constants to eliminate z-fighting.
namespace GarageLayers {
constexpr float kFloorY          = 0.000f;
constexpr float kMarkingY        = 0.014f; // Painted bay lines, arrows, zones
constexpr float kSkidY           = 0.026f; // Dynamic rubber skidmarks
constexpr float kCurbHeight      = 0.160f; // Raised concrete curb collars
constexpr float kCeilingY        = 4.700f; // Garage ceiling deck
constexpr float kWallHeight      = 1.350f; // Perimeter concrete parapet height
constexpr float kStripeOutset    = 0.016f; // Offset of hazard stripes from solid faces
constexpr float kClipNear        = 0.250f; // Tight depth buffer near plane
constexpr float kClipFar         = 320.0f; // Tight depth buffer far plane
} // namespace GarageLayers

struct BoxObstacle {
    Vec2 center;
    Vec2 halfSize;
    float height = 4.7f;
    bool isPillar = true; // Structural ceiling-to-floor column vs low curb island
};

struct CeilingLight {
    Vec2 pos;
    float length = 4.2f;
    bool warmTint = false;
};

struct ParkingMarking {
    Vec2 center;
    Vec2 size;
    float rotationDeg = 0.0f;
    bool isAccentYellow = false;
};

struct CollisionResult {
    bool hit = false;
    Vec2 correction{0.0f, 0.0f};
    Vec2 normal{0.0f, 0.0f};
    Vec2 contactPoint{0.0f, 0.0f};
    float penetration = 0.0f;
    bool hitPillar = false;
};

class TokyoGarage {
public:
    TokyoGarage();

    float HalfWidth() const { return halfWidth_; }
    float HalfLength() const { return halfLength_; }
    Vec2 SpawnPosition() const { return spawnPos_; }
    float SpawnYaw() const { return spawnYaw_; }

    const std::vector<BoxObstacle>& Obstacles() const { return obstacles_; }
    const std::vector<CeilingLight>& Lights() const { return lights_; }
    const std::vector<ParkingMarking>& Markings() const { return markings_; }

    CollisionResult ResolveCarFootprint(
        Vec2& pos,
        float yaw,
        float carHalfLength,
        float carHalfWidth) const;

    float NearestPillarClearance(const Vec2& pos, float carRadius) const;

private:
    float halfWidth_ = 46.0f;  // 92m total X span
    float halfLength_ = 32.0f; // 64m total Z span
    Vec2 spawnPos_{-31.0f, 18.0f};
    float spawnYaw_ = 0.0f;    // Facing +X down the main straightaway

    std::vector<BoxObstacle> obstacles_;
    std::vector<CeilingLight> lights_;
    std::vector<ParkingMarking> markings_;
};

} // namespace rx7

