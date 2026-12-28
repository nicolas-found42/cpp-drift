// drift/collision.hpp — oriented-box SAT, half-plane walls, MTV and impulse response.
#pragma once

#include <array>

#include "drift/math.hpp"

namespace drift {

struct OBB {
    Vec2 center{};
    Vec2 half{0.5, 0.5};  ///< half extents along local x / y
    double angle{0.0};    ///< rad CCW

    std::array<Vec2, 2> axes() const noexcept {
        if (angle == 0.0) return {Vec2{1.0, 0.0}, Vec2{0.0, 1.0}};
        const Vec2 ax = heading_vec(angle);
        return {ax, perp(ax)};
    }
    std::array<Vec2, 4> corners() const noexcept;
    double bounding_radius() const noexcept { return length(half); }
};

/// Half-plane wall: points p with dot(normal, p) >= offset are inside (drivable).
struct Wall {
    Vec2 normal{1.0, 0.0};  ///< unit, pointing into the drivable area
    double offset{0.0};
};

struct Contact {
    bool hit{false};
    Vec2 normal{};   ///< unit; translating the car by normal*depth separates it (MTV)
    double depth{0.0};
    Vec2 point{};    ///< world-space contact point (average of the penetrating features)
};

/// Separating-axis test between the car box and an obstacle box. On overlap, returns the minimum
/// translation vector that pushes the *car* out of the obstacle.
Contact collide_obb_obb(const OBB& car, const OBB& obstacle) noexcept;

/// Car box against a half-plane wall.
Contact collide_obb_wall(const OBB& car, const Wall& wall) noexcept;

struct RigidBody2D {
    Vec2 pos{};
    Vec2 vel{};
    double yaw_rate{0.0};
    double inv_mass{0.0};
    double inv_inertia{0.0};
};

struct ImpulseResult {
    double normal_impulse{0.0};   ///< N s (>= 0)
    double tangent_impulse{0.0};  ///< N s (signed)
    double normal_speed{0.0};     ///< positive incoming contact speed, m/s
};

/// Restitution + Coulomb-friction impulse at a contact against a static obstacle. Only applied
/// when the contact point approaches the obstacle (v_n < 0), so resting/separating contacts are
/// left alone.
ImpulseResult apply_contact_impulse(RigidBody2D& body, const Contact& c, double restitution,
                                    double friction) noexcept;

}  // namespace drift
