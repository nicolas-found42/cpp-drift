// drift/garage.hpp — level layouts shared by physics and the renderer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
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

/// Colour family of a light fixture; the renderer picks the actual tint. A Neon light is a
/// wall sign's glow (no ceiling fixture of its own).
enum class LightTone : std::uint8_t { Cool, Warm, Neon };

/// The playable levels, in the order the level key cycles through them.
enum class Level : std::uint8_t { TokyoB2, OpenDeck, Practice, Plaza, FigureEight, NightShift, Slalom, Count };

struct Garage {
    Level level{Level::TokyoB2};
    /// No ceiling slab: the renderer draws night sky and skyline above low parapets instead.
    bool open_air{false};
    double parapet_height{0.0};  ///< low perimeter on a covered, open-sided course; zero is enclosed
    double light_height{2.70};  ///< m, centre of the light fixtures above the floor
    double light_power{1.0};    ///< multiplier on the B2 tube intensity (higher fixtures need more)
    double min_x{-42.0};
    double max_x{42.0};
    double min_y{-26.0};
    double max_y{26.0};
    double ceiling_height{3.2};
    std::vector<Obstacle> obstacles;
    std::vector<Wall> walls;
    std::vector<Marking> markings;
    std::vector<Vec2> lights;  ///< light fixture positions (x, y on plan)
    std::vector<LightTone> light_tones;  ///< one per light; a missing entry reads as Cool
    Vec2 spawn_pos{};
    double spawn_yaw{0.0};
    double combo_crash_speed{4.2};  ///< incoming normal contact speed in m/s
    bool surface_variation{false};  ///< enable B2F epoxy stall & damp sheen grip map
};

/// Deterministic, procedurally laid-out garage.
Garage make_tokyo_garage();

/// The open roof deck: the same footprint under the night sky, ringed by a low parapet, with two
/// median islands, lamp posts to clip and a painted drift ring around the centre mast.
Garage make_open_deck();

/// The layout for a level (TokyoB2 for anything out of range).
Garage make_garage(Level level);

/// The level after `level`, wrapping round.
Level next_level(Level level) noexcept;

/// Short display name for the HUD and level signage.
const char* level_name(Level level) noexcept;

/// Tone of light `i` (Cool when the layout gives none).
LightTone light_tone(const Garage& g, std::size_t i) noexcept;

/// Deterministic floor grip multiplier at world plan coordinates (1.0 on uniform test pads;
/// slightly lower in smooth painted parking bays and damp epoxy sheen patches in Tokyo B2F).
double surface_grip_at(const Garage& g, Vec2 world_pt) noexcept;

/// Deepest contact between the car box and any wall or obstacle (hit == false if none).
Contact deepest_contact(const Garage& g, const OBB& car) noexcept;

/// Gap in metres between the car box and the nearest pillar (0 when touching or overlapping;
/// +infinity in a garage without pillars). Jersey barriers and walls do not count. Pass `within`
/// when only gaps up to that size matter: anything larger may then read as +infinity.
double pillar_clearance(const Garage& g, const OBB& car,
                        double within = std::numeric_limits<double>::infinity()) noexcept;

/// True when the box overlaps nothing and lies inside the perimeter.
inline bool is_clear(const Garage& g, const OBB& car) noexcept {
    return !deepest_contact(g, car).hit;
}

}  // namespace drift
