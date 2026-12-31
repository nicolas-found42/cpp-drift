// drift/garage.hpp — level layouts and connected multi-story parking tower shared by physics and rendering.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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

enum class ObstacleKind : std::uint8_t { Pillar, Barrier, LinkWall };

struct Obstacle {
    OBB box{};
    ObstacleKind kind{ObstacleKind::Pillar};
};

/// Colour family of a light fixture; the renderer picks the actual tint. A Neon light is a
/// wall sign's glow (no ceiling fixture of its own).
enum class LightTone : std::uint8_t { Cool, Warm, Neon };

/// The playable levels, in the order the level key cycles through them.
enum class Level : std::uint8_t { TokyoB2, OpenDeck, Practice, Plaza, FigureEight, NightShift, Slalom, Count };

/// Shared dimensions of the compact 7-story Tokyo parking structure.
inline constexpr double kTowerHalfX = 50.0;          ///< 100 m wide per floor
inline constexpr double kTowerHalfY = 44.0;          ///< 88 m deep per floor
inline constexpr double kRampInnerEdgeX = 41.5;      ///< 8.5 m wide East/West ramp galleries
inline constexpr double kRampDividerThick = 0.8;     ///< inner divider wall [40.7, 41.5] / [-41.5, -40.7]
inline constexpr double kRampHalfY = 18.0;           ///< 36 m long ramp chute (y in [-18, +18])
inline constexpr double kFloorSlabThickness = 0.60;  ///< structural deck slab thickness (m)

/// One vertical ramp connecting `lower_floor` (at y = low_y, z = low_z) to `upper_floor`
/// (at y = high_y, z = high_z) inside a 14 m wide walled ramp gallery.
struct Ramp {
    int lower_floor{0};
    int upper_floor{1};
    double min_x{0.0};
    double max_x{0.0};
    double low_y{0.0};
    double high_y{0.0};
    double low_z{0.0};
    double high_z{0.0};
    bool on_east{true};

    /// Normalized progress t in [0, 1] from lower_floor (0) to upper_floor (1); unclamped.
    double progress(double y) const noexcept;
    /// Smooth C1 road elevation z and slope dz/dy at plan coordinate y.
    void sample(double y, double& z_out, double& dz_dy_out) const noexcept;
    bool contains_xy(Vec2 p) const noexcept;
    Vec2 lower_portal() const noexcept { return {0.5 * (min_x + max_x), low_y}; }
    Vec2 upper_portal() const noexcept { return {0.5 * (min_x + max_x), high_y}; }
};

struct ParkingTower;

/// Compact L1-resident uniform 2D grid accelerating collision and pillar-clearance queries.
struct ObstacleGrid {
    static constexpr int kNx = 20;
    static constexpr int kNy = 18;
    double min_x{-50.0};
    double min_y{-44.0};
    double inv_cell_x{0.2};
    double inv_cell_y{0.20454545454545456};
    std::size_t obs_count{0};
    double first_x{0.0};
    double last_x{0.0};
    std::array<std::uint16_t, kNx * kNy + 1> cell_offsets{};
    std::vector<std::uint16_t> obs_indices;
    std::array<std::uint16_t, kNx * kNy + 1> pillar_offsets{};
    std::vector<std::uint16_t> pillar_indices;

    bool matches(const std::vector<Obstacle>& obs) const noexcept {
        if (obs.size() != obs_count) return false;
        if (obs_count == 0u) return true;
        return obs[0].box.center.x == first_x && obs[obs_count - 1u].box.center.x == last_x;
    }
};

struct Garage {
    Level level{Level::TokyoB2};
    /// No ceiling slab: the renderer draws night sky and skyline above low parapets instead.
    bool open_air{false};
    double parapet_height{0.0};  ///< low perimeter on a covered, open-sided course; zero is enclosed
    double light_height{2.70};   ///< m, centre of the light fixtures above the floor
    double light_power{1.0};     ///< multiplier on the B2 tube intensity (higher fixtures need more)
    double min_x{-42.0};
    double max_x{42.0};
    double min_y{-26.0};
    double max_y{26.0};
    double ceiling_height{3.2};
    double base_z{0.0};                      ///< floor deck elevation in the vertical tower (m)
    double slab_thickness{kFloorSlabThickness};
    int floor_index{0};                      ///< 0 = bottom (B2F) .. 6 = top (RF)
    bool connected_tower{false};             ///< true when part of the 7-floor connected tower
    std::shared_ptr<const ParkingTower> tower;  ///< owning handle on make_garage() copies (null on flat pads)
    const ParkingTower* tower_ref{nullptr};     ///< non-owning backpointer on tower-owned floors (avoids cycle)
    const ParkingTower* parking_tower() const noexcept {
        return tower != nullptr ? tower.get() : tower_ref;
    }
    std::vector<Obstacle> obstacles;
    std::shared_ptr<const ObstacleGrid> obstacle_grid;  ///< optional L1 spatial grid (size-validated)
    std::vector<Wall> walls;
    std::vector<Marking> markings;
    std::vector<Vec2> lights;            ///< light fixture positions (x, y on plan)
    std::vector<LightTone> light_tones;  ///< one per light; a missing entry reads as Cool
    Vec2 spawn_pos{};
    double spawn_yaw{0.0};
    double combo_crash_speed{4.2};  ///< incoming normal contact speed in m/s
    bool surface_variation{false};  ///< enable B2F epoxy stall & damp sheen grip map
};

/// Road surface elevation and world-plan gradient (dz/dx, dz/dy) at a point.
struct SurfaceSample {
    double z{0.0};
    double dz_dx{0.0};
    double dz_dy{0.0};
};

/// The complete 7-story vertically connected Tokyo parking structure.
struct ParkingTower {
    static constexpr int kFloorCount = static_cast<int>(Level::Count);
    std::array<Garage, kFloorCount> floors{};
    std::vector<Ramp> ramps;

    const Garage& floor(int idx) const noexcept;
    int floor_for_level(Level level) const noexcept;
    /// Ramp going UP from `floor_idx`, or -1 on the Roof Deck.
    int up_ramp_for_floor(int floor_idx) const noexcept;
    /// Ramp going DOWN from `floor_idx`, or -1 on B2F.
    int down_ramp_for_floor(int floor_idx) const noexcept;
    SurfaceSample surface_at(Vec2 pos, int floor_idx, int ramp_idx) const noexcept;
};

/// Singleton immutable 7-floor connected Tokyo parking structure.
std::shared_ptr<const ParkingTower> shared_parking_tower();

/// A run owns one immutable tower. Revisiting a floor retains its pillar walls.
std::shared_ptr<const ParkingTower> make_run_tower(std::uint64_t seed);
Garage make_garage(Level level, const std::shared_ptr<const ParkingTower>& tower);

/// Vertical floor index (0 = B2F bottom .. 6 = RF top) for a Level enum.
int floor_index_for_level(Level level) noexcept;

/// Level enum at vertical floor index (0..6).
Level level_for_floor_index(int floor_index) noexcept;

/// Short architectural floor code ("B2F", "B1F", "1F", "2F", "3F", "4F", "RF").
const char* floor_code(Level level) noexcept;

/// Deterministic, procedurally laid-out B2F floor (connected to the 7-story tower).
Garage make_tokyo_garage();

/// The open roof deck at the top of the 7-story tower (RF, connected via West ramp to 4F).
Garage make_open_deck();

/// The layout for a level (TokyoB2 for anything out of range), connected to the 7-story tower.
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

/// Evaluates surface_grip_at() for all 4 wheel contact points simultaneously (bit-exact).
std::array<double, 4> surface_grip_at_4(const Garage& g,
                                        const std::array<Vec2, 4>& world_pts) noexcept;

/// Deepest contact between the car box and any wall or obstacle (hit == false if none).
Contact deepest_contact(const Garage& g, const OBB& car) noexcept;

/// Deepest contact between the car box and the side chute walls of a connecting ramp.
Contact deepest_contact_on_ramp(const Ramp& ramp, const OBB& car) noexcept;

/// Gap in metres to the nearest pillar along with a stable pillar identifier (-1 if none).
struct PillarClearance {
    double gap{std::numeric_limits<double>::infinity()};
    int pillar_id{-1};
};

PillarClearance pillar_clearance_info(const Garage& g, const OBB& car,
                                      double within = std::numeric_limits<double>::infinity()) noexcept;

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
