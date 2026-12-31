#include "drift/garage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define DRIFT_GARAGE_HAS_NEON 1
#endif

namespace drift {

namespace {

constexpr double kRampEasement = 0.125;  // 6 m smooth vertical curve at each end of 48 m ramp

}  // namespace

double Ramp::progress(double y) const noexcept {
    const double span = high_y - low_y;
    if (std::abs(span) < 1e-9) return 0.0;
    return (y - low_y) / span;
}

void Ramp::sample(double y, double& z_out, double& dz_dy_out) const noexcept {
    const double span = high_y - low_y;
    const double dz = high_z - low_z;
    if (std::abs(span) < 1e-9) {
        z_out = low_z;
        dz_dy_out = 0.0;
        return;
    }
    const double t = (y - low_y) / span;
    if (t <= 0.0) {
        z_out = low_z;
        dz_dy_out = 0.0;
        return;
    }
    if (t >= 1.0) {
        z_out = high_z;
        dz_dy_out = 0.0;
        return;
    }
    constexpr double e = kRampEasement;
    constexpr double slope_mid = 1.0 / (1.0 - e);
    double s = 0.0;
    double ds_dt = 0.0;
    if (t < e) {
        s = 0.5 * slope_mid * t * t / e;
        ds_dt = slope_mid * (t / e);
    } else if (t <= 1.0 - e) {
        s = 0.5 * slope_mid * e + slope_mid * (t - e);
        ds_dt = slope_mid;
    } else {
        const double u = 1.0 - t;
        s = 1.0 - 0.5 * slope_mid * u * u / e;
        ds_dt = slope_mid * (u / e);
    }
    z_out = low_z + dz * s;
    dz_dy_out = dz * ds_dt / span;
}

bool Ramp::contains_xy(Vec2 p) const noexcept {
    const double y_lo = std::min(low_y, high_y);
    const double y_hi = std::max(low_y, high_y);
    return p.x >= min_x && p.x <= max_x && p.y >= y_lo && p.y <= y_hi;
}

const Garage& ParkingTower::floor(int idx) const noexcept {
    const int clamped = std::clamp(idx, 0, kFloorCount - 1);
    return floors[static_cast<std::size_t>(clamped)];
}

int ParkingTower::floor_for_level(Level level) const noexcept {
    return floor_index_for_level(level);
}

int ParkingTower::up_ramp_for_floor(int floor_idx) const noexcept {
    for (std::size_t i = 0; i < ramps.size(); ++i) {
        if (ramps[i].lower_floor == floor_idx) return static_cast<int>(i);
    }
    return -1;
}

int ParkingTower::down_ramp_for_floor(int floor_idx) const noexcept {
    for (std::size_t i = 0; i < ramps.size(); ++i) {
        if (ramps[i].upper_floor == floor_idx) return static_cast<int>(i);
    }
    return -1;
}

SurfaceSample ParkingTower::surface_at(Vec2 pos, int floor_idx, int ramp_idx) const noexcept {
    if (ramp_idx >= 0 && static_cast<std::size_t>(ramp_idx) < ramps.size()) {
        double z = 0.0;
        double dz_dy = 0.0;
        ramps[static_cast<std::size_t>(ramp_idx)].sample(pos.y, z, dz_dy);
        return {z, 0.0, dz_dy};
    }
    return {floor(floor_idx).base_z, 0.0, 0.0};
}

namespace {

void add_tower_perimeter_walls(Garage& g) {
    g.min_x = -kTowerHalfX;
    g.max_x = kTowerHalfX;
    g.min_y = -kTowerHalfY;
    g.max_y = kTowerHalfY;
    g.walls = {
        Wall{{1.0, 0.0}, g.min_x},    // west wall:  x >= -50
        Wall{{-1.0, 0.0}, -g.max_x},  // east wall:  x <= +50
        Wall{{0.0, 1.0}, g.min_y},    // south wall: y >= -44
        Wall{{0.0, -1.0}, -g.max_y},  // north wall: y <= +44
    };
}

// Adds collision barriers and floor guide markings for ramps connected to floor `g`.
void attach_ramps_to_floor(Garage& g, const std::vector<Ramp>& ramps) {
    auto add_line = [&g](Vec2 a, Vec2 b, PaintColor c, double w = 0.14) {
        g.markings.push_back({a, b, w, c, false});
    };
    for (const Ramp& r : ramps) {
        const bool is_lower = (r.lower_floor == g.floor_index);
        const bool is_upper = (r.upper_floor == g.floor_index);
        if (!is_lower && !is_upper) continue;

        const double inner_wall_x = r.on_east ? (kRampInnerEdgeX - 0.5 * kRampDividerThick)
                                              : -(kRampInnerEdgeX - 0.5 * kRampDividerThick);
        // Inner concrete divider/parapet wall along x in [69, 70] or [-70, -69], y in [-24, +24].
        g.obstacles.push_back(
            {OBB{{inner_wall_x, 0.0}, {0.5 * kRampDividerThick, kRampHalfY}, 0.0},
             ObstacleKind::Barrier});

        // Closed bulkhead/parapet on the non-entry end of the ramp gallery.
        const double closed_y = is_lower ? r.high_y : r.low_y;
        const double outward_sign = closed_y >= 0.0 ? 1.0 : -1.0;
        const double bulk_y = closed_y + outward_sign * 0.5;
        const double x_lo = r.on_east ? (kRampInnerEdgeX - kRampDividerThick) : (-kTowerHalfX + 0.05);
        const double x_hi = r.on_east ? (kTowerHalfX - 0.05) : -(kRampInnerEdgeX - kRampDividerThick);
        g.obstacles.push_back(
            {OBB{{0.5 * (x_lo + x_hi), bulk_y}, {0.5 * (x_hi - x_lo), 0.5}, 0.0},
             ObstacleKind::Barrier});

        // Guide paint & arrows leading cleanly into the open ramp portal.
        const double open_y = is_lower ? r.low_y : r.high_y;
        const double entry_dir = is_lower ? (r.high_y > r.low_y ? 1.0 : -1.0)
                                          : (r.low_y > r.high_y ? 1.0 : -1.0);
        const double cx = 0.5 * (r.min_x + r.max_x);
        const PaintColor arrow_col = is_lower ? PaintColor::Yellow : PaintColor::White;
        // Approach arrows outside the open portal.
        for (const double dist : {11.0, 4.5}) {
            const double y0 = open_y - entry_dir * (dist + 2.5);
            const double y1 = open_y - entry_dir * (dist - 1.2);
            g.markings.push_back({{cx, y0}, {cx, y1}, 1.15, arrow_col, true});
        }
        // Portal threshold line across the ramp entrance.
        add_line({r.min_x + 0.7, open_y}, {r.max_x - 0.7, open_y},
                 is_lower ? PaintColor::Yellow : PaintColor::Red, 0.28);
        // Approach lane edge stripes framing the entrance apron.
        const double apron_y0 = open_y - entry_dir * 13.0;
        add_line({r.min_x + 0.85, apron_y0}, {r.min_x + 0.85, open_y}, PaintColor::Yellow, 0.14);
        add_line({r.max_x - 0.85, apron_y0}, {r.max_x - 0.85, open_y}, PaintColor::Yellow, 0.14);
        // Hatched keep-clear zone outside the closed end.
        const double hatch_y0 = closed_y + outward_sign * 1.4;
        const double hatch_y1 = closed_y + outward_sign * 3.8;
        for (double hx = x_lo + 1.2; hx + 1.4 < x_hi - 0.6; hx += 2.2) {
            add_line({hx, hatch_y0}, {hx + 1.2, hatch_y1}, PaintColor::Red, 0.22);
        }
    }
}

Garage build_tokyo_b2_floor() {
    Garage g{};
    g.level = Level::TokyoB2;
    g.floor_index = 0;
    g.base_z = 0.0;
    g.ceiling_height = 3.2;
    g.light_height = 2.70;
    g.light_power = 1.0;
    add_tower_perimeter_walls(g);

    // Core Tokyo B2F structural columns (0.9 m square) on the tight 12 m grid.
    const Vec2 pillar_half{0.45, 0.45};
    for (const double x : {-30.0, -18.0, -6.0, 6.0, 18.0, 30.0}) {
        for (const double y : {-13.5, 13.5}) {
            g.obstacles.push_back({OBB{{x, y}, pillar_half, 0.0}, ObstacleKind::Pillar});
        }
    }
    for (const double x : {-24.0, -12.0, 0.0, 12.0, 24.0}) {
        g.obstacles.push_back({OBB{{x, 0.0}, pillar_half, 0.0}, ObstacleKind::Pillar});
    }
    // Tight outer north/south structural bay columns (12 m grid at y = +/-30 m).
    for (const double x : {-30.0, -18.0, -6.0, 6.0, 18.0, 30.0}) {
        for (const double y : {-30.0, 30.0}) {
            g.obstacles.push_back({OBB{{x, y}, pillar_half, 0.0}, ObstacleKind::Pillar});
        }
    }
    // Compact north/south concrete parking-bay islands eliminating long straight wall runs.
    for (const double x : {-18.0, 18.0}) {
        for (const double y : {-37.5, 37.5}) {
            g.obstacles.push_back({OBB{{x, y}, {5.0, 0.80}, 0.0}, ObstacleKind::Barrier});
        }
    }
    // Angled jersey barriers cutting the four compact structure corners.
    const Vec2 barrier_half{2.0, 0.35};
    g.obstacles.push_back({OBB{{-47.0, -41.0}, barrier_half, -kPi / 4.0}, ObstacleKind::Barrier});
    g.obstacles.push_back({OBB{{47.0, 41.0}, barrier_half, -kPi / 4.0}, ObstacleKind::Barrier});
    g.obstacles.push_back({OBB{{-47.0, 41.0}, barrier_half, kPi / 4.0}, ObstacleKind::Barrier});
    g.obstacles.push_back({OBB{{47.0, -41.0}, barrier_half, kPi / 4.0}, ObstacleKind::Barrier});

    // ---- floor paint ---------------------------------------------------------------------
    auto line = [&g](Vec2 a, Vec2 b, PaintColor c, double w = 0.12) {
        g.markings.push_back({a, b, w, c, false});
    };
    // Perimeter bays (5.5 m deep, 3 m wide) along north and south walls.
    for (int i = 0; i <= 26; ++i) {
        const double x = -39.0 + 3.0 * static_cast<double>(i);
        line({x, g.max_y - 5.5}, {x, g.max_y - 0.4}, PaintColor::White);
        line({x, g.min_y + 0.4}, {x, g.min_y + 5.5}, PaintColor::White);
    }
    line({-39.0, g.max_y - 5.5}, {39.0, g.max_y - 5.5}, PaintColor::White);
    line({-39.0, g.min_y + 5.5}, {39.0, g.min_y + 5.5}, PaintColor::White);
    // Mid-bay dividers along y = +/-24.5.
    line({-36.0, 24.5}, {36.0, 24.5}, PaintColor::White, 0.14);
    line({-36.0, -24.5}, {36.0, -24.5}, PaintColor::White, 0.14);
    // Central double-sided island with the pillar spine on its divider.
    for (int i = 0; i <= 22; ++i) {
        const double x = -27.5 + 2.5 * static_cast<double>(i);
        line({x, -5.0}, {x, 5.0}, PaintColor::White);
    }
    line({-27.5, 0.0}, {27.5, 0.0}, PaintColor::Yellow, 0.15);
    line({-27.5, 5.0}, {27.5, 5.0}, PaintColor::White);
    line({-27.5, -5.0}, {27.5, -5.0}, PaintColor::White);
    // Dashed yellow lane centre lines across inner and outer aisles.
    for (int i = 0; i < 14; ++i) {
        const double x = -35.0 + 5.0 * static_cast<double>(i);
        line({x, 9.25}, {x + 2.5, 9.25}, PaintColor::Yellow, 0.14);
        line({x, -9.25}, {x + 2.5, -9.25}, PaintColor::Yellow, 0.14);
        line({x, 33.8}, {x + 2.5, 33.8}, PaintColor::Yellow, 0.14);
        line({x, -33.8}, {x + 2.5, -33.8}, PaintColor::Yellow, 0.14);
    }
    for (int i = 0; i < 5; ++i) {
        const double y = -4.0 + 2.0 * static_cast<double>(i);
        line({-30.5, y - 1.0}, {-28.5, y + 1.0}, PaintColor::Yellow, 0.2);
        line({28.5, y - 1.0}, {30.5, y + 1.0}, PaintColor::Yellow, 0.2);
    }
    // Stop lines in red before the turn-arounds.
    line({-34.0, -20.5}, {-34.0, -15.5}, PaintColor::Red, 0.3);
    // Yellow spawn box round the start, closed ahead of the car.
    line({-35.6, -20.4}, {-30.2, -20.4}, PaintColor::Yellow, 0.14);
    line({-35.6, -17.6}, {-30.2, -17.6}, PaintColor::Yellow, 0.14);
    line({-30.2, -20.4}, {-30.2, -17.6}, PaintColor::Yellow, 0.14);
    line({34.0, 15.5}, {34.0, 20.5}, PaintColor::Red, 0.3);
    // Counter-clockwise flow arrows on inner and outer rings.
    for (const double x : {-24.0, 0.0, 24.0}) {
        g.markings.push_back({{x - 1.8, -18.0}, {x + 1.8, -18.0}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x + 1.8, 18.0}, {x - 1.8, 18.0}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x - 1.8, -33.8}, {x + 1.8, -33.8}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x + 1.8, 33.8}, {x - 1.8, 33.8}, 0.9, PaintColor::White, true});
    }
    for (const double y : {-16.0, 0.0, 16.0}) {
        g.markings.push_back({{36.0, y - 1.8}, {36.0, y + 1.8}, 0.85, PaintColor::White, true});
        g.markings.push_back({{-36.0, y + 1.8}, {-36.0, y - 1.8}, 0.85, PaintColor::White, true});
    }

    // ---- ceiling fluorescent fixtures (compact Tokyo hall grid) ----------------------------
    for (int ix = 0; ix < 10; ++ix) {
        for (const double y : {-19.0, -9.25, 9.25, 19.0}) {
            g.lights.push_back({-36.0 + 8.0 * static_cast<double>(ix), y});
            g.light_tones.push_back(LightTone::Cool);
        }
    }
    for (const double x : {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0}) {
        for (const double y : {-34.0, 34.0}) {
            g.lights.push_back({x, y});
            g.light_tones.push_back(LightTone::Cool);
        }
    }
    for (const double x : {-45.0, 45.0}) {
        for (const double y : {-28.0, 0.0, 28.0}) {
            g.lights.push_back({x, y});
            g.light_tones.push_back(LightTone::Cool);
        }
    }
    // The ROTARY CLUB neon on the north wall throws pink light over the north bays.
    g.lights.push_back({0.0, g.max_y - 0.4});
    g.light_tones.push_back(LightTone::Neon);

    g.spawn_pos = {-33.0, -19.0};
    g.spawn_yaw = 0.0;
    g.surface_variation = true;
    return g;
}

Garage build_open_deck_floor(double base_z) {
    Garage g{};
    g.level = Level::OpenDeck;
    g.floor_index = 6;
    g.base_z = base_z;
    g.open_air = true;
    g.ceiling_height = 12.0;  // nothing overhead: only caps how high tyre smoke climbs
    g.light_height = 6.2;
    g.light_power = 3.6;
    add_tower_perimeter_walls(g);

    // Core twin median islands + compact north/south rooftop landscaped planters.
    const Vec2 island_half{7.6, 0.9};
    for (const double x : {-18.0, 18.0}) {
        g.obstacles.push_back({OBB{{x, 0.0}, island_half, 0.0}, ObstacleKind::Barrier});
    }
    const Vec2 outer_island_half{8.5, 0.95};
    for (const double y : {-28.0, 28.0}) {
        g.obstacles.push_back({OBB{{0.0, y}, outer_island_half, 0.0}, ObstacleKind::Barrier});
    }
    for (const double x : {-26.0, 26.0}) {
        for (const double y : {-33.0, 33.0}) {
            g.obstacles.push_back({OBB{{x, y}, {3.8, 0.90}, 0.0}, ObstacleKind::Barrier});
        }
    }

    // Lamp posts count as pillars so clipping one mid-slide earns the pillar bonus.
    const Vec2 post_half{0.2, 0.2};
    for (const double x : {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0}) {
        for (const double y : {-37.5, 37.5}) {
            g.obstacles.push_back({OBB{{x, y}, post_half, 0.0}, ObstacleKind::Pillar});
            g.lights.push_back({x, y});
            g.light_tones.push_back(LightTone::Warm);
        }
    }
    for (const double x : {-36.0, 36.0}) {
        for (const double y : {-14.0, 14.0}) {
            g.obstacles.push_back({OBB{{x, y}, post_half, 0.0}, ObstacleKind::Pillar});
            g.lights.push_back({x, y});
            g.light_tones.push_back(LightTone::Warm);
        }
    }
    // Cool white posts on the islands and central mast.
    for (const double x : {-26.6, -9.4, 9.4, 26.6}) {
        g.obstacles.push_back({OBB{{x, 0.0}, post_half, 0.0}, ObstacleKind::Pillar});
        g.lights.push_back({x, 0.0});
        g.light_tones.push_back(LightTone::Cool);
    }
    for (const double y : {-28.0, 28.0}) {
        for (const double x : {-10.5, 10.5}) {
            g.obstacles.push_back({OBB{{x, y}, post_half, 0.0}, ObstacleKind::Pillar});
            g.lights.push_back({x, y});
            g.light_tones.push_back(LightTone::Cool);
        }
    }
    g.obstacles.push_back({OBB{{0.0, 0.0}, {0.3, 0.3}, 0.0}, ObstacleKind::Pillar});
    g.lights.push_back({0.0, 0.0});
    g.light_tones.push_back(LightTone::Cool);

    // ---- deck paint ------------------------------------------------------------------------
    auto line = [&g](Vec2 a, Vec2 b, PaintColor c, double w = 0.12) {
        g.markings.push_back({a, b, w, c, false});
    };
    // The drift ring round the mast: red and white kerb segments, 7.5 m radius.
    constexpr int kRingSegments = 48;
    constexpr double kRingRadius = 7.5;
    for (int i = 0; i < kRingSegments; ++i) {
        const double a0 = 2.0 * kPi * static_cast<double>(i) / kRingSegments;
        const double a1 = 2.0 * kPi * static_cast<double>(i + 1) / kRingSegments;
        line({kRingRadius * std::cos(a0), kRingRadius * std::sin(a0)},
             {kRingRadius * std::cos(a1), kRingRadius * std::sin(a1)},
             i % 2 == 0 ? PaintColor::Red : PaintColor::White, 0.35);
    }
    // Outer rooftop run-off boundary + inner core loop boundary.
    line({-39.0, -37.0}, {46.0, -37.0}, PaintColor::White, 0.18);
    line({-39.0, 37.0}, {46.0, 37.0}, PaintColor::White, 0.18);
    line({46.0, -37.0}, {46.0, 37.0}, PaintColor::White, 0.18);
    line({-39.0, -37.0}, {-39.0, 37.0}, PaintColor::White, 0.18);
    line({-34.0, -21.0}, {34.0, -21.0}, PaintColor::White, 0.14);
    line({-34.0, 21.0}, {34.0, 21.0}, PaintColor::White, 0.14);
    // Yellow keep-off hatching at island noses.
    for (const double cx : {-18.0, 18.0}) {
        for (const double side : {-1.0, 1.0}) {
            const double nose = cx + side * 7.6;
            for (int k = 0; k < 3; ++k) {
                const double x = nose + side * (0.6 + 0.6 * static_cast<double>(k));
                line({x, -0.9}, {x + side * 0.5, 0.9}, PaintColor::Yellow, 0.18);
            }
        }
    }
    // Counter-clockwise flow arrows across the compact rooftop deck.
    for (const double x : {-22.0, 0.0, 22.0}) {
        g.markings.push_back({{x - 1.6, -15.0}, {x + 1.6, -15.0}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x + 1.6, 15.0}, {x - 1.6, 15.0}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x - 1.8, -33.5}, {x + 1.8, -33.5}, 0.95, PaintColor::White, true});
        g.markings.push_back({{x + 1.8, 33.5}, {x - 1.8, 33.5}, 0.95, PaintColor::White, true});
    }
    g.markings.push_back({{40.0, -10.0}, {40.0, 10.0}, 1.0, PaintColor::White, true});
    g.markings.push_back({{-35.0, 10.0}, {-35.0, -10.0}, 1.0, PaintColor::White, true});
    // The start box the car spawns in.
    line({-36.0, -20.5}, {-30.0, -20.5}, PaintColor::Red, 0.2);
    line({-36.0, -17.5}, {-30.0, -17.5}, PaintColor::Red, 0.2);
    line({-36.0, -20.5}, {-36.0, -17.5}, PaintColor::Red, 0.2);
    line({-30.0, -20.5}, {-30.0, -17.5}, PaintColor::Red, 0.2);

    g.spawn_pos = {-33.0, -19.0};
    g.spawn_yaw = 0.0;
    g.surface_variation = false;  // dry, broom-finished deck: one grip everywhere
    return g;
}

}  // namespace

// Implemented in garage_courses.cpp for the five intermediate decks (B1F .. 4F).
namespace detail {
Garage build_practice_floor(double base_z);
Garage build_plaza_floor(double base_z);
Garage build_figure_eight_floor(double base_z);
Garage build_night_shift_floor(double base_z);
Garage build_slalom_floor(double base_z);
}  // namespace detail

namespace {

// Random priority per pair, with a separate stream per floor. Avoid implementation-
// dependent shuffle distributions so a seed is replayable in native and web builds.
void connect_pillars(Garage& g, std::uint64_t seed) {
    struct Link {
        OBB box;
        std::uint64_t priority;
        bool diagonal;
    };
    std::vector<Link> choices;
    seed ^= (static_cast<std::uint64_t>(g.floor_index) + 1) * 0xd1b54a32d192ed03ULL;
    auto next = [&] {
        auto z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    const auto count = g.obstacles.size();
    for (std::size_t i = 0; i < count; ++i) {
        if (g.obstacles[i].kind != ObstacleKind::Pillar) continue;
        for (std::size_t j = i + 1; j < count; ++j) {
            if (g.obstacles[j].kind != ObstacleKind::Pillar) continue;
            const Vec2 a = g.obstacles[i].box.center, b = g.obstacles[j].box.center;
            const Vec2 d = b - a;
            const double span = length(d);
            if (span < 7.0 || span > 32.0 || std::max(std::abs(a.x), std::abs(b.x)) > 36.0) continue;
            const OBB wall{(a + b) * 0.5, {span * 0.5, 0.22}, std::atan2(d.y, d.x)};
            // Keep a clear launch lane and room to rotate around both ends. Reject
            // links across islands, other columns and the ramp dividers.
            if (collide_obb_obb(wall, {g.spawn_pos + Vec2{2.0, 0.0}, {7.0, 4.0}, 0.0}).hit) continue;
            OBB lane = wall;
            // Roof light posts sit at the tips of planters. Allow the wall to
            // leave a post without extending through the planter behind it.
            lane.half += g.open_air ? Vec2{0.5, 2.8} : Vec2{4.8, 4.8};
            bool blocked = false;
            for (std::size_t n = 0; n < count; ++n) {
                if (n != i && n != j && collide_obb_obb(lane, g.obstacles[n].box).hit) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) choices.push_back({wall, next(), d.x != 0.0 && d.y != 0.0});
        }
    }
    std::sort(choices.begin(), choices.end(), [](const Link& a, const Link& b) {
        return a.priority < b.priority;
    });
    // Alternate cuts and straights. A pillar can only anchor one wall, preventing
    // closed loops. Keep a car-length buffer between independent walls.
    for (bool diagonal : {true, false, true, false, true, false}) {
        for (const auto& candidate : choices) {
            if (candidate.diagonal != diagonal) continue;
            OBB lane = candidate.box;
            lane.half += Vec2{7.5, 7.5};
            bool blocked = false;
            for (std::size_t n = count; n < g.obstacles.size(); ++n) {
                if (collide_obb_obb(lane, g.obstacles[n].box).hit) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                g.obstacles.push_back({candidate.box, ObstacleKind::LinkWall});
                break;
            }
        }
    }
}

std::shared_ptr<const ParkingTower> build_tower(bool randomize, std::uint64_t seed) {
    auto t = std::make_shared<ParkingTower>();
    double z = 0.0;
    t->floors[0] = build_tokyo_b2_floor();
    t->floors[0].base_z = z;
    t->floors[0].floor_index = 0;
    z += t->floors[0].ceiling_height + kFloorSlabThickness;

    t->floors[1] = detail::build_practice_floor(z);
    t->floors[1].floor_index = 1;
    z += t->floors[1].ceiling_height + kFloorSlabThickness;

    t->floors[2] = detail::build_plaza_floor(z);
    t->floors[2].floor_index = 2;
    z += t->floors[2].ceiling_height + kFloorSlabThickness;

    t->floors[3] = detail::build_figure_eight_floor(z);
    t->floors[3].floor_index = 3;
    z += t->floors[3].ceiling_height + kFloorSlabThickness;

    t->floors[4] = detail::build_night_shift_floor(z);
    t->floors[4].floor_index = 4;
    z += t->floors[4].ceiling_height + kFloorSlabThickness;

    t->floors[5] = detail::build_slalom_floor(z);
    t->floors[5].floor_index = 5;
    z += t->floors[5].ceiling_height + kFloorSlabThickness;

    t->floors[6] = build_open_deck_floor(z);
    t->floors[6].floor_index = 6;

    // 6 alternating East / West express ramps connecting all 7 floors vertically.
    t->ramps.reserve(ParkingTower::kFloorCount - 1);
    for (int f = 0; f + 1 < ParkingTower::kFloorCount; ++f) {
        const bool east = (f % 2 == 0);
        Ramp r{};
        r.lower_floor = f;
        r.upper_floor = f + 1;
        r.on_east = east;
        r.min_x = east ? kRampInnerEdgeX : -kTowerHalfX;
        r.max_x = east ? kTowerHalfX : -kRampInnerEdgeX;
        r.low_y = east ? -kRampHalfY : kRampHalfY;
        r.high_y = east ? kRampHalfY : -kRampHalfY;
        r.low_z = t->floors[static_cast<std::size_t>(f)].base_z;
        r.high_z = t->floors[static_cast<std::size_t>(f + 1)].base_z;
        t->ramps.push_back(r);
    }

    for (Garage& fl : t->floors) {
        fl.connected_tower = true;
        fl.tower_ref = t.get();
        attach_ramps_to_floor(fl, t->ramps);
        if (randomize) connect_pillars(fl, seed);
        // Build L1-resident 20x18 spatial grid once per floor (~1.7 KB).
        auto grid = std::make_shared<ObstacleGrid>();
        grid->min_x = fl.min_x;
        grid->min_y = fl.min_y;
        const double span_x = std::max(fl.max_x - fl.min_x, 1.0);
        const double span_y = std::max(fl.max_y - fl.min_y, 1.0);
        grid->inv_cell_x = static_cast<double>(ObstacleGrid::kNx) / span_x;
        grid->inv_cell_y = static_cast<double>(ObstacleGrid::kNy) / span_y;
        grid->obs_count = fl.obstacles.size();
        if (!fl.obstacles.empty()) {
            grid->first_x = fl.obstacles.front().box.center.x;
            grid->last_x = fl.obstacles.back().box.center.x;
        }
        constexpr int kCells = ObstacleGrid::kNx * ObstacleGrid::kNy;
        std::array<std::uint16_t, kCells> counts{};
        std::array<std::uint16_t, kCells> pcounts{};
        auto cell_bounds = [&](const OBB& b, int& x0, int& x1, int& y0, int& y1) noexcept {
            const double r = b.half.x + b.half.y;
            x0 = std::clamp(static_cast<int>(std::floor((b.center.x - r - grid->min_x) * grid->inv_cell_x)),
                            0, ObstacleGrid::kNx - 1);
            x1 = std::clamp(static_cast<int>(std::floor((b.center.x + r - grid->min_x) * grid->inv_cell_x)),
                            0, ObstacleGrid::kNx - 1);
            y0 = std::clamp(static_cast<int>(std::floor((b.center.y - r - grid->min_y) * grid->inv_cell_y)),
                            0, ObstacleGrid::kNy - 1);
            y1 = std::clamp(static_cast<int>(std::floor((b.center.y + r - grid->min_y) * grid->inv_cell_y)),
                            0, ObstacleGrid::kNy - 1);
        };
        for (std::size_t idx = 0; idx < fl.obstacles.size(); ++idx) {
            int x0, x1, y0, y1;
            cell_bounds(fl.obstacles[idx].box, x0, x1, y0, y1);
            const bool is_p = (fl.obstacles[idx].kind == ObstacleKind::Pillar);
            for (int cy = y0; cy <= y1; ++cy) {
                for (int cx = x0; cx <= x1; ++cx) {
                    const auto cell = static_cast<std::size_t>(cy * ObstacleGrid::kNx + cx);
                    ++counts[cell];
                    if (is_p) ++pcounts[cell];
                }
            }
        }
        std::uint16_t acc = 0, pacc = 0;
        for (int c = 0; c < kCells; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            grid->cell_offsets[cu] = acc;
            grid->pillar_offsets[cu] = pacc;
            acc = static_cast<std::uint16_t>(acc + counts[cu]);
            pacc = static_cast<std::uint16_t>(pacc + pcounts[cu]);
        }
        grid->cell_offsets[kCells] = acc;
        grid->pillar_offsets[kCells] = pacc;
        grid->obs_indices.resize(acc);
        grid->pillar_indices.resize(pacc);
        std::array<std::uint16_t, kCells> cursor = counts;
        std::array<std::uint16_t, kCells> pcursor = pcounts;
        for (int c = 0; c < kCells; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            cursor[cu] = grid->cell_offsets[cu];
            pcursor[cu] = grid->pillar_offsets[cu];
        }
        for (std::size_t idx = 0; idx < fl.obstacles.size(); ++idx) {
            int x0, x1, y0, y1;
            cell_bounds(fl.obstacles[idx].box, x0, x1, y0, y1);
            const bool is_p = (fl.obstacles[idx].kind == ObstacleKind::Pillar);
            for (int cy = y0; cy <= y1; ++cy) {
                for (int cx = x0; cx <= x1; ++cx) {
                    const auto cell = static_cast<std::size_t>(cy * ObstacleGrid::kNx + cx);
                    grid->obs_indices[cursor[cell]++] = static_cast<std::uint16_t>(idx);
                    if (is_p) {
                        grid->pillar_indices[pcursor[cell]++] = static_cast<std::uint16_t>(idx);
                    }
                }
            }
        }
        fl.obstacle_grid = std::move(grid);
    }
    return std::const_pointer_cast<const ParkingTower>(t);
}

}  // namespace

std::shared_ptr<const ParkingTower> make_run_tower(std::uint64_t seed) {
    return build_tower(true, seed);
}

std::shared_ptr<const ParkingTower> shared_parking_tower() {
    static const auto kTower = build_tower(false, 0);
    return kTower;
}

Garage make_tokyo_garage() { return make_garage(Level::TokyoB2); }

Garage make_open_deck() { return make_garage(Level::OpenDeck); }

LightTone light_tone(const Garage& g, std::size_t i) noexcept {
    return i < g.light_tones.size() ? g.light_tones[i] : LightTone::Cool;
}

namespace {

double fract_d(double x) noexcept { return x - std::floor(x); }

double smoothstep_d(double e0, double e1, double x) noexcept {
    const double t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}

double floor_hash_from_fract(double px, double py) noexcept {
    const double d = px * (px + 45.32) + py * (py + 45.32);
    return fract_d((px + d) * (py + d));
}

double floor_vnoise(double px, double py) noexcept {
    const double ix = std::floor(px);
    const double iy = std::floor(py);
    const double fx = px - ix;
    const double fy = py - iy;
    const double px0 = fract_d(ix * 123.34);
    const double px1 = fract_d((ix + 1.0) * 123.34);
    const double py0 = fract_d(iy * 456.21);
    const double py1 = fract_d((iy + 1.0) * 456.21);
    const double a = floor_hash_from_fract(px0, py0);
    const double b = floor_hash_from_fract(px1, py0);
    const double c = floor_hash_from_fract(px0, py1);
    const double d = floor_hash_from_fract(px1, py1);
    const double ux = fx * fx * (3.0 - 2.0 * fx);
    const double uy = fy * fy * (3.0 - 2.0 * fy);
    return lerp(lerp(a, b, ux), lerp(c, d, ux), uy);
}

double floor_fbm(double px, double py) noexcept {
    double s = 0.0;
    double a = 0.5;
    for (int i = 0; i < 4; ++i) {
        s += a * floor_vnoise(px, py);
        px = px * 2.03 + 17.1;
        py = py * 2.03 + 9.7;
        a *= 0.5;
    }
    return s;
}

#ifdef DRIFT_GARAGE_HAS_NEON
// Bit-exact 2-lane FP64 NEON evaluator for floor_fbm (no FMA -> identical rounding under -ffp-contract=off).
inline float64x2_t fract_d2(float64x2_t x) noexcept {
    return vsubq_f64(x, vrndmq_f64(x));
}

inline float64x2_t floor_hash_from_fract2(float64x2_t px, float64x2_t py) noexcept {
    const float64x2_t c45 = vdupq_n_f64(45.32);
    const float64x2_t d = vaddq_f64(vmulq_f64(px, vaddq_f64(px, c45)),
                                    vmulq_f64(py, vaddq_f64(py, c45)));
    return fract_d2(vmulq_f64(vaddq_f64(px, d), vaddq_f64(py, d)));
}

inline float64x2_t lerp_d2(float64x2_t a, float64x2_t b, float64x2_t t) noexcept {
    return vaddq_f64(a, vmulq_f64(vsubq_f64(b, a), t));
}

inline float64x2_t floor_vnoise2(float64x2_t px, float64x2_t py) noexcept {
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t ix = vrndmq_f64(px);
    const float64x2_t iy = vrndmq_f64(py);
    const float64x2_t fx = vsubq_f64(px, ix);
    const float64x2_t fy = vsubq_f64(py, iy);
    const float64x2_t kx = vdupq_n_f64(123.34);
    const float64x2_t ky = vdupq_n_f64(456.21);
    const float64x2_t px0 = fract_d2(vmulq_f64(ix, kx));
    const float64x2_t px1 = fract_d2(vmulq_f64(vaddq_f64(ix, one), kx));
    const float64x2_t py0 = fract_d2(vmulq_f64(iy, ky));
    const float64x2_t py1 = fract_d2(vmulq_f64(vaddq_f64(iy, one), ky));
    const float64x2_t a = floor_hash_from_fract2(px0, py0);
    const float64x2_t b = floor_hash_from_fract2(px1, py0);
    const float64x2_t c = floor_hash_from_fract2(px0, py1);
    const float64x2_t d = floor_hash_from_fract2(px1, py1);
    const float64x2_t three = vdupq_n_f64(3.0);
    const float64x2_t two = vdupq_n_f64(2.0);
    const float64x2_t ux = vmulq_f64(vmulq_f64(fx, fx), vsubq_f64(three, vmulq_f64(two, fx)));
    const float64x2_t uy = vmulq_f64(vmulq_f64(fy, fy), vsubq_f64(three, vmulq_f64(two, fy)));
    return lerp_d2(lerp_d2(a, b, ux), lerp_d2(c, d, ux), uy);
}

inline float64x2_t floor_fbm2(float64x2_t px, float64x2_t py) noexcept {
    float64x2_t s = vdupq_n_f64(0.0);
    float64x2_t a = vdupq_n_f64(0.5);
    const float64x2_t lac = vdupq_n_f64(2.03);
    const float64x2_t ox = vdupq_n_f64(17.1);
    const float64x2_t oy = vdupq_n_f64(9.7);
    const float64x2_t half = vdupq_n_f64(0.5);
    for (int i = 0; i < 4; ++i) {
        s = vaddq_f64(s, vmulq_f64(a, floor_vnoise2(px, py)));
        px = vaddq_f64(vmulq_f64(px, lac), ox);
        py = vaddq_f64(vmulq_f64(py, lac), oy);
        a = vmulq_f64(a, half);
    }
    return s;
}
#endif

}  // namespace

double surface_grip_at(const Garage& g, Vec2 world_pt) noexcept {
    if (!g.surface_variation || !is_finite(world_pt)) return 1.0;
    const double ay = std::abs(world_pt.y);
    const double ax = std::abs(world_pt.x);
    // Smooth painted parking bays: original core bays (|y| in [21, 26], |x| <= 35),
    // compact perimeter bays (|y| > 38.5, |x| <= 39), and center island (|y| < 5, |x| <= 28).
    const double core_bay =
        smoothstep_d(20.6, 21.4, ay) * (1.0 - smoothstep_d(25.6, 26.4, ay)) *
        (1.0 - smoothstep_d(35.0, 36.0, ax));
    const double outer_bay =
        smoothstep_d(38.1, 38.9, ay) * (1.0 - smoothstep_d(39.0, 40.0, ax));
    const double inner_bay =
        (1.0 - smoothstep_d(4.6, 5.4, ay)) * (1.0 - smoothstep_d(27.5, 28.5, ax));
    const double bay_factor = lerp(1.0, 0.93, std::max({core_bay, outer_bay, inner_bay}));

    // Match shader world mapping P.xz = (world.x, -world.y) for epoxy sheen / damp patches.
    const double n = floor_fbm(world_pt.x * 0.12 + 7.3, -world_pt.y * 0.12 + 1.9);
    const double sheen = smoothstep_d(0.50, 0.82, n);
    const double sheen_factor = lerp(1.0, 0.82, sheen);
    return bay_factor * sheen_factor;
}

std::array<double, 4> surface_grip_at_4(const Garage& g,
                                        const std::array<Vec2, 4>& world_pts) noexcept {
    std::array<double, 4> out{1.0, 1.0, 1.0, 1.0};
    if (!g.surface_variation) return out;
#ifdef DRIFT_GARAGE_HAS_NEON
    if (is_finite(world_pts[0]) && is_finite(world_pts[1]) &&
        is_finite(world_pts[2]) && is_finite(world_pts[3])) {
        const double px01[2] = {world_pts[0].x * 0.12 + 7.3, world_pts[1].x * 0.12 + 7.3};
        const double py01[2] = {-world_pts[0].y * 0.12 + 1.9, -world_pts[1].y * 0.12 + 1.9};
        const double px23[2] = {world_pts[2].x * 0.12 + 7.3, world_pts[3].x * 0.12 + 7.3};
        const double py23[2] = {-world_pts[2].y * 0.12 + 1.9, -world_pts[3].y * 0.12 + 1.9};
        double n_arr[4];
        vst1q_f64(n_arr, floor_fbm2(vld1q_f64(px01), vld1q_f64(py01)));
        vst1q_f64(n_arr + 2, floor_fbm2(vld1q_f64(px23), vld1q_f64(py23)));
        for (std::size_t w = 0; w < 4; ++w) {
            const double ay = std::abs(world_pts[w].y);
            const double ax = std::abs(world_pts[w].x);
            const double core_bay =
                smoothstep_d(20.6, 21.4, ay) * (1.0 - smoothstep_d(25.6, 26.4, ay)) *
                (1.0 - smoothstep_d(35.0, 36.0, ax));
            const double outer_bay =
                smoothstep_d(38.1, 38.9, ay) * (1.0 - smoothstep_d(39.0, 40.0, ax));
            const double inner_bay =
                (1.0 - smoothstep_d(4.6, 5.4, ay)) * (1.0 - smoothstep_d(27.5, 28.5, ax));
            const double bay_factor = lerp(1.0, 0.93, std::max({core_bay, outer_bay, inner_bay}));
            const double sheen = smoothstep_d(0.50, 0.82, n_arr[w]);
            out[w] = bay_factor * lerp(1.0, 0.82, sheen);
        }
        return out;
    }
#endif
    for (std::size_t w = 0; w < 4; ++w) out[w] = surface_grip_at(g, world_pts[w]);
    return out;
}

Contact deepest_contact(const Garage& g, const OBB& car) noexcept {
    Contact best{};
    const double car_reach = car.half.x + car.half.y;
    for (const Wall& w : g.walls) {
        if (dot(w.normal, car.center) - w.offset > car_reach) continue;
        const Contact c = collide_obb_wall(car, w);
        if (c.hit && (!best.hit || c.depth > best.depth)) best = c;
    }
    const ObstacleGrid* grid = g.obstacle_grid.get();
    if (grid != nullptr && grid->obs_count <= 256u && grid->matches(g.obstacles)) {
        const int x0 = std::clamp(
            static_cast<int>(std::floor((car.center.x - car_reach - grid->min_x) * grid->inv_cell_x)),
            0, ObstacleGrid::kNx - 1);
        const int x1 = std::clamp(
            static_cast<int>(std::floor((car.center.x + car_reach - grid->min_x) * grid->inv_cell_x)),
            0, ObstacleGrid::kNx - 1);
        const int y0 = std::clamp(
            static_cast<int>(std::floor((car.center.y - car_reach - grid->min_y) * grid->inv_cell_y)),
            0, ObstacleGrid::kNy - 1);
        const int y1 = std::clamp(
            static_cast<int>(std::floor((car.center.y + car_reach - grid->min_y) * grid->inv_cell_y)),
            0, ObstacleGrid::kNy - 1);
        std::array<std::uint64_t, 4> seen{};
        std::size_t best_idx = std::numeric_limits<std::size_t>::max();
        for (int cy = y0; cy <= y1; ++cy) {
            const int row_base = cy * ObstacleGrid::kNx;
            for (int cx = x0; cx <= x1; ++cx) {
                const auto cell = static_cast<std::size_t>(row_base + cx);
                const std::uint16_t beg = grid->cell_offsets[cell];
                const std::uint16_t end = grid->cell_offsets[cell + 1u];
                for (std::uint16_t k = beg; k < end; ++k) {
                    const std::size_t idx = grid->obs_indices[k];
                    const std::uint64_t bit = 1ULL << (idx & 63u);
                    if ((seen[idx >> 6u] & bit) != 0ULL) continue;
                    seen[idx >> 6u] |= bit;
                    const Obstacle& o = g.obstacles[idx];
                    const Vec2 d = car.center - o.box.center;
                    const double reach = car_reach + o.box.half.x + o.box.half.y;
                    if (std::abs(d.x) > reach || std::abs(d.y) > reach) continue;
                    const Contact c = collide_obb_obb(car, o.box);
                    if (c.hit && (!best.hit || c.depth > best.depth ||
                                  (c.depth == best.depth && idx < best_idx))) {
                        best = c;
                        best_idx = idx;
                    }
                }
            }
        }
        return best;
    }
    for (const Obstacle& o : g.obstacles) {
        const Vec2 d = car.center - o.box.center;
        const double reach = car_reach + o.box.half.x + o.box.half.y;
        if (std::abs(d.x) > reach || std::abs(d.y) > reach) continue;
        const Contact c = collide_obb_obb(car, o.box);
        if (c.hit && (!best.hit || c.depth > best.depth)) best = c;
    }
    return best;
}

Contact deepest_contact_on_ramp(const Ramp& ramp, const OBB& car) noexcept {
    Contact best{};
    const std::array<Wall, 2> walls{{
        Wall{{1.0, 0.0}, ramp.min_x},
        Wall{{-1.0, 0.0}, -ramp.max_x},
    }};
    const double car_reach = car.half.x + car.half.y;
    for (const Wall& w : walls) {
        if (dot(w.normal, car.center) - w.offset > car_reach) continue;
        const Contact c = collide_obb_wall(car, w);
        if (c.hit && (!best.hit || c.depth > best.depth)) best = c;
    }
    return best;
}

namespace {

double point_box_distance(Vec2 p, const OBB& b) noexcept {
    const Vec2 d = p - b.center;
    const Vec2 local = (b.angle == 0.0) ? d : rotate(d, -b.angle);
    const double dx = std::max(std::abs(local.x) - b.half.x, 0.0);
    const double dy = std::max(std::abs(local.y) - b.half.y, 0.0);
    return std::sqrt(dx * dx + dy * dy);
}

}  // namespace

PillarClearance pillar_clearance_info(const Garage& g, const OBB& car, double within) noexcept {
    PillarClearance result{};
    const double car_reach = car.half.x + car.half.y + within;
    bool have_car_pts = false;
    std::array<Vec2, 4> car_pts{};
    double c_car = 1.0, s_car = 0.0;

    auto check_pillar = [&](std::size_t idx) noexcept -> bool {
        const Obstacle& o = g.obstacles[idx];
        const Vec2 d = car.center - o.box.center;
        const double reach = car_reach + o.box.half.x + o.box.half.y;
        if (std::abs(d.x) > reach || std::abs(d.y) > reach) return false;
        const int pid = g.floor_index * 1024 + static_cast<int>(idx);
        if (collide_obb_obb(car, o.box).hit) {
            result = {0.0, pid};
            return true;
        }
        if (!have_car_pts) {
            c_car = std::cos(car.angle);
            s_car = std::sin(car.angle);
            const Vec2 ex{c_car * car.half.x, s_car * car.half.x};
            const Vec2 ey{-s_car * car.half.y, c_car * car.half.y};
            car_pts = {car.center + ex + ey, car.center - ex + ey,
                       car.center - ex - ey, car.center + ex - ey};
            have_car_pts = true;
        }
        double dist_o = std::numeric_limits<double>::infinity();
        for (const Vec2& c : car_pts) dist_o = std::min(dist_o, point_box_distance(c, o.box));
        for (const Vec2& c : o.box.corners()) {
            const Vec2 dd = c - car.center;
            const double lx = c_car * dd.x + s_car * dd.y;
            const double ly = -s_car * dd.x + c_car * dd.y;
            const double dx = std::max(std::abs(lx) - car.half.x, 0.0);
            const double dy = std::max(std::abs(ly) - car.half.y, 0.0);
            dist_o = std::min(dist_o, std::sqrt(dx * dx + dy * dy));
        }
        if (dist_o < result.gap || (dist_o == result.gap && pid < result.pillar_id)) {
            result.gap = dist_o;
            result.pillar_id = pid;
        }
        return false;
    };

    const ObstacleGrid* grid = g.obstacle_grid.get();
    if (grid != nullptr && std::isfinite(within) && grid->obs_count <= 256u &&
        grid->matches(g.obstacles)) {
        const int x0 = std::clamp(
            static_cast<int>(std::floor((car.center.x - car_reach - grid->min_x) * grid->inv_cell_x)),
            0, ObstacleGrid::kNx - 1);
        const int x1 = std::clamp(
            static_cast<int>(std::floor((car.center.x + car_reach - grid->min_x) * grid->inv_cell_x)),
            0, ObstacleGrid::kNx - 1);
        const int y0 = std::clamp(
            static_cast<int>(std::floor((car.center.y - car_reach - grid->min_y) * grid->inv_cell_y)),
            0, ObstacleGrid::kNy - 1);
        const int y1 = std::clamp(
            static_cast<int>(std::floor((car.center.y + car_reach - grid->min_y) * grid->inv_cell_y)),
            0, ObstacleGrid::kNy - 1);
        std::array<std::uint64_t, 4> seen{};
        for (int cy = y0; cy <= y1; ++cy) {
            const int row_base = cy * ObstacleGrid::kNx;
            for (int cx = x0; cx <= x1; ++cx) {
                const auto cell = static_cast<std::size_t>(row_base + cx);
                const std::uint16_t beg = grid->pillar_offsets[cell];
                const std::uint16_t end = grid->pillar_offsets[cell + 1u];
                for (std::uint16_t k = beg; k < end; ++k) {
                    const std::size_t idx = grid->pillar_indices[k];
                    const std::uint64_t bit = 1ULL << (idx & 63u);
                    if ((seen[idx >> 6u] & bit) != 0ULL) continue;
                    seen[idx >> 6u] |= bit;
                    if (check_pillar(idx)) return result;
                }
            }
        }
        return result;
    }

    for (std::size_t idx = 0; idx < g.obstacles.size(); ++idx) {
        if (g.obstacles[idx].kind != ObstacleKind::Pillar) continue;
        if (check_pillar(idx)) return result;
    }
    return result;
}

double pillar_clearance(const Garage& g, const OBB& car, double within) noexcept {
    return pillar_clearance_info(g, car, within).gap;
}

}  // namespace drift
