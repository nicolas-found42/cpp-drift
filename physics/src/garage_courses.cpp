#include "drift/garage.hpp"

#include <array>
#include <cmath>
#include <initializer_list>

namespace drift {
namespace {

Garage covered_course(Level level, double x, double y, double ceiling, double parapet, Vec2 spawn) {
    Garage g{};
    g.level = level;
    g.min_x = -x;
    g.max_x = x;
    g.min_y = -y;
    g.max_y = y;
    g.ceiling_height = ceiling;
    g.parapet_height = parapet;
    g.light_height = ceiling - 0.45;
    g.light_power = (g.light_height / 2.70) * (g.light_height / 2.70);
    g.spawn_pos = spawn;
    g.walls = {{{1.0, 0.0}, -x}, {{-1.0, 0.0}, -x}, {{0.0, 1.0}, -y}, {{0.0, -1.0}, -y}};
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

void ring(Garage& g, double radius, double width, int segments, PaintColor first, PaintColor second) {
    for (int i = 0; i < segments; ++i) {
        const double a = 2.0 * kPi * i / segments;
        const double b = 2.0 * kPi * (i + 1) / segments;
        line(g, radius * Vec2{std::cos(a), std::sin(a)}, radius * Vec2{std::cos(b), std::sin(b)},
             i % 2 == 0 ? first : second, width);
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

Garage practice() {
    // RX7 Garage: compact B2F parking floor with a 5.5 m ring.
    Garage g = covered_course(Level::Practice, 21.0, 13.0, 3.2, 0.0, {-16.0, 0.0});
    pillars(g, {-14.0, -7.0, 0.0, 7.0, 14.0}, {-6.5, 6.5}, 0.35);
    lights(g, {-15.0, -5.0, 5.0, 15.0}, {-9.0, 0.0, 9.0});
    bays(g, 19.0, 7.6, 12.8, 2.6);
    for (double y : {-2.5, 2.5}) line(g, {-19.5, y}, {19.5, y}, PaintColor::Yellow, 0.10);
    ring(g, 5.56, 0.12, 48, PaintColor::White, PaintColor::White);
    spawn_box(g);
    return g;
}

Garage plaza() {
    // Tokyo RX-7 Drift: two inner slalom rows and an unobstructed gymkhana ring.
    Garage g = covered_course(Level::Plaza, 42.0, 56.0, 5.2, 0.0, {0.0, -28.0});
    g.combo_crash_speed = 3.2;
    pillars(g, {-30.0, -16.0, 16.0, 30.0}, {-38.0, -18.0, 18.0, 38.0}, 0.85);
    lights(g, {-31.0, -15.5, 0.0, 15.5, 31.0}, {-42.0, -21.0, 0.0, 21.0, 42.0});
    ring(g, 9.85, 0.50, 32, PaintColor::Yellow, PaintColor::Red);
    bays(g, 37.0, 48.0, 55.0, 3.0);
    dashed_lane(g, 39.0, -14.0, 7.0, 3.0);
    dashed_lane(g, 39.0, 14.0, 7.0, 3.0);
    spawn_box(g);
    return g;
}

Garage figure_eight() {
    // Drift Game: covered perimeter sweepers and two low median islands.
    Garage g = covered_course(Level::FigureEight, 46.0, 32.0, 4.7, 1.15, {-31.0, -18.0});
    pillars(g, {-24.0, -8.0, 8.0, 24.0}, {-10.0, 10.0}, 0.85);
    for (double x : {-16.0, 16.0}) {
        g.obstacles.push_back({{{x, 0.0}, {3.2, 0.85}, 0.0}, ObstacleKind::Barrier});
    }
    lights(g, {-36.0, -22.0, -8.0, 8.0, 22.0, 36.0}, {-20.0, 0.0, 20.0}, true);
    bays(g, 38.0, 24.8, 29.6, 4.0);
    for (double y : {-29.8, 29.8}) line(g, {-43.5, y}, {43.5, y}, PaintColor::Yellow, 0.22);
    for (double x : {-43.8, 43.8}) line(g, {x, -29.9}, {x, 29.9}, PaintColor::Yellow, 0.22);
    for (double y : {-20.0, 20.0}) dashed_lane(g, 35.5, y, 6.5, 3.0);
    for (double y : {-6.2, 6.2}) line(g, {-6.0, y}, {6.0, y}, PaintColor::Yellow, 0.18);
    spawn_box(g);
    return g;
}

Garage night_shift() {
    // Tokyo Drift: P2, open-sided covered parking with a wide north-south spine.
    Garage g = covered_course(Level::NightShift, 42.0, 56.0, 5.65, 1.16, {0.0, 0.0});
    pillars(g, {-28.0, -14.0, 14.0, 28.0}, {-28.0, 0.0, 28.0}, 0.70);
    lights(g, {-28.0, -14.0, 0.0, 14.0, 28.0}, {-49.8, -33.8, -17.8, -1.8, 14.2, 30.2, 46.2});
    bays(g, 35.0, 42.0, 53.0, 3.5);
    for (double y : {-20.0, 20.0}) dashed_lane(g, 39.0, y, 6.0, 2.9);
    spawn_box(g);
    return g;
}

Garage slalom() {
    // Tokyo Drift Metal: P3, a covered long straight between two rows of columns.
    Garage g = covered_course(Level::Slalom, 44.0, 30.0, 6.325, 2.08, {-28.0, 0.0});
    pillars(g, {-28.0, -14.0, 0.0, 14.0, 28.0}, {-16.0, 16.0}, 0.65);
    lights(g, {-33.8, -21.8, -9.8, 2.2, 14.2, 26.2, 38.2}, {-23.0, -8.0, 8.0, 23.0}, true);
    bays(g, 36.9, 18.0, 28.0, 4.1);
    dashed_lane(g, 40.0, 0.0, 8.0, 3.2);
    for (double x = -38.0; x < 40.0; x += 8.0) {
        g.markings.push_back({{x - 0.6, 3.3}, {x + 1.7, 3.3}, 1.10, PaintColor::White, true});
    }
    spawn_box(g);
    return g;
}

}  // namespace

Garage make_garage(Level level) {
    switch (level) {
        case Level::OpenDeck: return make_open_deck();
        case Level::Practice: return practice();
        case Level::Plaza: return plaza();
        case Level::FigureEight: return figure_eight();
        case Level::NightShift: return night_shift();
        case Level::Slalom: return slalom();
        default: return make_tokyo_garage();
    }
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
