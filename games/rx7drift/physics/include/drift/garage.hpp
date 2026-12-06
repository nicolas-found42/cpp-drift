// drift/garage.hpp — the B2 level of a Tokyo parking garage: collision world + layout data
// shared by physics and the renderer (pillars, barriers, walls, paint, ceiling lights).
#pragma once

#include <cstdint>
#include <vector>

#include "drift/collision.hpp"

namespace drift {

enum class PaintColor : std::uint8_t { White, Yellow, Red };

struct Marking {
    Vec2 a{};            ///< segment start (or arrow tail)
    Vec2 b{};            ///< segment end (or arrow head)
    double width{0.12};  ///< m
    PaintColor color{PaintColor::White};
    bool arrow{false};
};

enum class ObstacleKind : std::uint8_t { Pillar, Barrier };

struct Obstacle {
    OBB box{};
    ObstacleKind kind{ObstacleKind::Pillar};
};

struct Garage {
    double min_x{-42.0};
    double max_x{42.0};
    double min_y{-26.0};
    double max_y{26.0};
    double ceiling_height{3.2};
    std::vector<Obstacle> obstacles;
    std::vector<Wall> walls;
    std::vector<Marking> markings;
    std::vector<Vec2> lights;  ///< ceiling fixture positions (x, y on plan)
    Vec2 spawn_pos{};
    double spawn_yaw{0.0};
    bool surface_variation{false};  ///< enable B2F epoxy stall & damp sheen grip map
};

/// Deterministic, procedurally laid-out garage.
Garage make_tokyo_garage();

/// Deterministic floor grip multiplier at world plan coordinates (1.0 on uniform test pads;
/// slightly lower in smooth painted parking bays and damp epoxy sheen patches in Tokyo B2F).
double surface_grip_at(const Garage& g, Vec2 world_pt) noexcept;

/// Deepest contact between the car box and any wall or obstacle (hit == false if none).
Contact deepest_contact(const Garage& g, const OBB& car) noexcept;

/// Gap in metres between the car box and the nearest pillar (0 when touching or overlapping;
/// +infinity in a garage without pillars). Jersey barriers and walls do not count.
double pillar_clearance(const Garage& g, const OBB& car) noexcept;

/// True when the box overlaps nothing and lies inside the perimeter.
inline bool is_clear(const Garage& g, const OBB& car) noexcept {
    return !deepest_contact(g, car).hit;
}

}  // namespace drift
