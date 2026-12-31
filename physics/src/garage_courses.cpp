#include "drift/garage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>

namespace drift {
namespace {

Garage covered_floor(Level level, double base_z, double ceiling, double parapet, Vec2 spawn) {
    Garage g{};
    g.level = level;
    g.base_z = base_z;
    g.min_x = -kTowerHalfX;
    g.max_x = kTowerHalfX;
    g.min_y = -kTowerHalfY;
    g.max_y = kTowerHalfY;
    g.ceiling_height = ceiling;
    g.parapet_height = parapet;
    g.light_height = ceiling - 0.45;
    g.light_power = (g.light_height / 2.70) * (g.light_height / 2.70);
    g.spawn_pos = spawn;
    g.walls = {{{1.0, 0.0}, -kTowerHalfX},
               {{-1.0, 0.0}, -kTowerHalfX},
               {{0.0, 1.0}, -kTowerHalfY},
               {{0.0, -1.0}, -kTowerHalfY}};
    return g;
}

void pillars(Garage& g, std::initializer_list<double> xs, std::initializer_list<double> ys, double half) {
    for (double x : xs) {
        for (double y : ys) g.obstacles.push_back({{{x, y}, {half, half}, 0.0}, ObstacleKind::Pillar});
    }
}

void lights(Garage& g, std::initializer_list<double> xs, std::initializer_list<double> ys,
            bool alternate_warm = false) {
    unsigned row = 0;
    for (double y : ys) {
        unsigned col = 0;
        for (double x : xs) {
            g.lights.push_back({x, y});
            g.light_tones.push_back(alternate_warm && (row + col) % 2 == 0 ? LightTone::Warm : LightTone::Cool);
            ++col;
        }
        ++row;
    }
}

void line(Garage& g, Vec2 a, Vec2 b, PaintColor col, double width = 0.12) {
    g.markings.push_back({a, b, width, col, false});
}

void ring_at(Garage& g, Vec2 center, double radius, double width, int segments, PaintColor first,
             PaintColor second) {
    for (int i = 0; i < segments; ++i) {
        const double a = 2.0 * kPi * i / segments;
        const double b = 2.0 * kPi * (i + 1) / segments;
        line(g, center + radius * Vec2{std::cos(a), std::sin(a)},
             center + radius * Vec2{std::cos(b), std::sin(b)}, i % 2 == 0 ? first : second, width);
    }
}

void bays(Garage& g, double end_x, double inner, double outer, double step) {
    for (double side : {-1.0, 1.0}) {
        line(g, {-end_x, side * inner}, {end_x, side * inner}, PaintColor::White);
        for (double x = -end_x; x <= end_x; x += step) {
            line(g, {x, side * inner}, {x, side * outer}, PaintColor::White);
        }
    }
}

void dashed_lane(Garage& g, double extent, double y, double step, double length) {
    for (double x = -extent; x + length <= extent; x += step) {
        line(g, {x, y}, {x + length, y}, PaintColor::White, 0.10);
    }
}

void spawn_box(Garage& g) {
    const Vec2 a = g.spawn_pos + Vec2{-2.5, -1.25};
    const Vec2 b = g.spawn_pos + Vec2{2.5, 1.25};
    line(g, a, {b.x, a.y}, PaintColor::Yellow);
    line(g, a, {a.x, b.y}, PaintColor::Yellow);
    line(g, {a.x, b.y}, b, PaintColor::Yellow);
    line(g, {b.x, a.y}, b, PaintColor::Yellow);
}

}  // namespace

namespace detail {

Garage build_practice_floor(double base_z) {
    // B1F: Tight compact Tokyo practice floor — keeps the iconic 5.56 m central practice zone
    // surrounded by dense 12 m concrete column bays and four tight corner drift rings.
    Garage g = covered_floor(Level::Practice, base_z, 3.6, 0.0, {-16.0, 0.0});
    // Core practice columns.
    pillars(g, {-14.0, -7.0, 0.0, 7.0, 14.0}, {-6.5, 6.5}, 0.35);
    // Compact surrounding structural column grid (12 m tight bays).
    pillars(g, {-30.0, -18.0, -6.0, 6.0, 18.0, 30.0}, {-32.0, -19.0, 19.0, 32.0}, 0.50);
    pillars(g, {-30.0, 30.0}, {-6.5, 6.5}, 0.50);
    lights(g, {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0},
           {-34.0, -20.0, -6.5, 6.5, 20.0, 34.0});
    bays(g, 38.0, 38.5, 43.2, 3.0);
    for (double y : {-2.5, 2.5}) line(g, {-36.0, y}, {36.0, y}, PaintColor::Yellow, 0.12);
    for (double y : {-25.5, 25.5}) dashed_lane(g, 38.0, y, 6.5, 3.0);
    ring_at(g, {0.0, 0.0}, 5.56, 0.14, 48, PaintColor::White, PaintColor::White);
    for (double cx : {-24.0, 24.0}) {
        for (double cy : {-25.5, 25.5}) {
            ring_at(g, {cx, cy}, 5.2, 0.22, 32, PaintColor::Yellow, PaintColor::White);
        }
    }
    for (double x : {-24.0, 0.0, 24.0}) {
        g.markings.push_back({{x - 1.8, -36.5}, {x + 1.8, -36.5}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x + 1.8, 36.5}, {x - 1.8, 36.5}, 0.9, PaintColor::White, true});
    }
    spawn_box(g);
    return g;
}

Garage build_plaza_floor(double base_z) {
    // 1F: Compact Gymkhana Hall — central 9.85 m drift ring framed tightly by dual column rows
    // and compact corner columns inside the 100 m x 88 m footprint.
    Garage g = covered_floor(Level::Plaza, base_z, 4.6, 0.0, {0.0, -28.0});
    g.combo_crash_speed = 3.2;
    // Core 16 gymkhana pillars + compact outer corner columns.
    pillars(g, {-30.0, -16.0, 16.0, 30.0}, {-38.0, -18.0, 18.0, 38.0}, 0.85);
    pillars(g, {-38.0, 38.0}, {-38.0, 38.0}, 0.75);
    lights(g, {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0},
           {-36.0, -18.0, 0.0, 18.0, 36.0});
    ring_at(g, {0.0, 0.0}, 9.85, 0.50, 32, PaintColor::Yellow, PaintColor::Red);
    bays(g, 38.0, 39.5, 43.2, 3.0);
    for (double y : {-14.0, 14.0, -34.0, 34.0}) dashed_lane(g, 38.0, y, 6.5, 2.8);
    for (double x : {-24.0, 0.0, 24.0}) {
        g.markings.push_back({{x - 1.8, -36.5}, {x + 1.8, -36.5}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x + 1.8, 36.5}, {x - 1.8, 36.5}, 0.9, PaintColor::White, true});
    }
    spawn_box(g);
    return g;
}

Garage build_figure_eight_floor(double base_z) {
    // 2F: Tight open-sided Figure-Eight deck with dual central median islands, outer apex
    // islands, and compact structural columns framing a crisp technical double loop.
    Garage g = covered_floor(Level::FigureEight, base_z, 4.4, 1.15, {-31.0, -18.0});
    // Core columns + central median islands.
    pillars(g, {-24.0, -8.0, 8.0, 24.0}, {-10.0, 10.0}, 0.85);
    for (double x : {-16.0, 16.0}) {
        g.obstacles.push_back({{{x, 0.0}, {3.2, 0.85}, 0.0}, ObstacleKind::Barrier});
    }
    // Compact outer structural columns + south/east sweeper islands.
    pillars(g, {-32.0, -16.0, 0.0, 16.0, 32.0}, {-32.0, 34.0}, 0.75);
    g.obstacles.push_back({{{0.0, -26.0}, {6.5, 0.85}, 0.0}, ObstacleKind::Barrier});
    g.obstacles.push_back({{{20.0, 26.0}, {5.5, 0.85}, 0.0}, ObstacleKind::Barrier});
    lights(g, {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0},
           {-34.0, -17.0, 0.0, 17.0, 34.0}, true);
    bays(g, 38.0, 38.5, 43.2, 3.6);
    for (double y : {-36.5, 36.5}) line(g, {-39.0, y}, {39.0, y}, PaintColor::Yellow, 0.20);
    for (double y : {-20.0, 20.0}) dashed_lane(g, 36.0, y, 6.0, 2.8);
    for (double y : {-6.2, 6.2}) line(g, {-6.0, y}, {6.0, y}, PaintColor::Yellow, 0.18);
    spawn_box(g);
    return g;
}

Garage build_night_shift_floor(double base_z) {
    // 3F: Tight open-sided P2 Night Shift deck with central north-south spine flanked by dense
    // technical column bays and east-wing apex columns.
    Garage g = covered_floor(Level::NightShift, base_z, 4.8, 1.16, {0.0, 0.0});
    // Core spine columns.
    pillars(g, {-28.0, -14.0, 14.0, 28.0}, {-28.0, 0.0, 28.0}, 0.70);
    // Tight east-wing & outer north/south columns (keeping the west handbrake & center spine clear).
    pillars(g, {18.0, 32.0}, {-14.0, 14.0}, 0.65);
    pillars(g, {-28.0, -14.0, 14.0, 28.0}, {36.0}, 0.65);
    pillars(g, {-28.0, 28.0}, {-36.0}, 0.65);
    lights(g, {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0},
           {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0});
    bays(g, 38.0, 39.5, 43.2, 3.2);
    for (double y : {-20.0, 20.0}) dashed_lane(g, 38.0, y, 6.0, 2.8);
    for (double y : {-24.0, 0.0, 24.0}) {
        g.markings.push_back({{0.0, y - 2.0}, {0.0, y + 2.0}, 0.95, PaintColor::White, true});
    }
    spawn_box(g);
    return g;
}

Garage build_slalom_floor(double base_z) {
    // 4F: Tight open-sided P3 Slalom deck — compact twin-row slalom corridor with tight return
    // loops and south apex barrier feeding the final climb to the Roof Deck.
    Garage g = covered_floor(Level::Slalom, base_z, 5.0, 1.80, {-28.0, 0.0});
    // Compact twin slalom rows (preserving the core 14 m central columns + tight ends).
    pillars(g, {-36.0, -28.0, -14.0, 0.0, 14.0, 28.0, 36.0}, {-16.0, 16.0}, 0.65);
    // Tight outer return-loop columns.
    pillars(g, {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0}, {-32.0, 34.0}, 0.65);
    g.obstacles.push_back({{{0.0, -24.5}, {5.0, 0.75}, 0.0}, ObstacleKind::Barrier});
    lights(g, {-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0},
           {-34.0, -16.0, 0.0, 16.0, 34.0}, true);
    bays(g, 38.0, 38.5, 43.2, 3.6);
    dashed_lane(g, 38.0, 0.0, 7.0, 3.0);
    for (double y : {-24.0, 24.0}) dashed_lane(g, 36.0, y, 7.0, 3.0);
    for (double x = -30.0; x <= 30.0; x += 12.0) {
        g.markings.push_back({{x - 0.8, 3.3}, {x + 2.0, 3.3}, 1.0, PaintColor::White, true});
    }
    spawn_box(g);
    return g;
}

}  // namespace detail

int floor_index_for_level(Level level) noexcept {
    switch (level) {
        case Level::TokyoB2: return 0;
        case Level::Practice: return 1;
        case Level::Plaza: return 2;
        case Level::FigureEight: return 3;
        case Level::NightShift: return 4;
        case Level::Slalom: return 5;
        case Level::OpenDeck: return 6;
        default: return 0;
    }
}

Level level_for_floor_index(int floor_index) noexcept {
    switch (floor_index) {
        case 0: return Level::TokyoB2;
        case 1: return Level::Practice;
        case 2: return Level::Plaza;
        case 3: return Level::FigureEight;
        case 4: return Level::NightShift;
        case 5: return Level::Slalom;
        case 6: return Level::OpenDeck;
        default: return Level::TokyoB2;
    }
}

const char* floor_code(Level level) noexcept {
    switch (level) {
        case Level::TokyoB2: return "B2F";
        case Level::Practice: return "B1F";
        case Level::Plaza: return "1F";
        case Level::FigureEight: return "2F";
        case Level::NightShift: return "3F";
        case Level::Slalom: return "4F";
        case Level::OpenDeck: return "RF";
        default: return "B2F";
    }
}

Garage make_garage(Level level) {
    return make_garage(level, shared_parking_tower());
}

Garage make_garage(Level level, const std::shared_ptr<const ParkingTower>& tower) {
    if (!tower) return make_garage(level);
    const int idx = floor_index_for_level(level);
    Garage g = tower->floor(idx);
    g.tower = tower;
    g.tower_ref = nullptr;  // callers own via `tower`, so `g.tower.reset()` detaches cleanly
    return g;
}

Level next_level(Level level) noexcept {
    const auto n = static_cast<std::uint8_t>(Level::Count);
    const auto i = static_cast<std::uint8_t>(level);
    return static_cast<Level>(i + 1u < n ? i + 1u : 0u);
}

const char* level_name(Level level) noexcept {
    switch (level) {
        case Level::OpenDeck: return "ROOF DECK";
        case Level::Practice: return "B2 PRACTICE";
        case Level::Plaza: return "GYMKHANA";
        case Level::FigureEight: return "FIGURE EIGHT";
        case Level::NightShift: return "P2 NIGHT SHIFT";
        case Level::Slalom: return "P3 SLALOM";
        default: return "B2 GARAGE";
    }
}

}  // namespace drift
