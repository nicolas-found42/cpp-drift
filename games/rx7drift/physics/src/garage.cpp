#include "drift/garage.hpp"

#include <array>
#include <limits>

namespace drift {

Garage make_tokyo_garage() {
    Garage g{};
    g.walls = {
        Wall{{1.0, 0.0}, g.min_x},    // west wall:  x >= min_x
        Wall{{-1.0, 0.0}, -g.max_x},  // east wall:  x <= max_x
        Wall{{0.0, 1.0}, g.min_y},    // south wall: y >= min_y
        Wall{{0.0, -1.0}, -g.max_y},  // north wall: y <= max_y
    };

    // Structural columns (0.9 m square) on a 12 m grid flanking the drive lanes, plus the
    // centre spine between the double-sided parking island.
    const Vec2 pillar_half{0.45, 0.45};
    for (const double x : {-30.0, -18.0, -6.0, 6.0, 18.0, 30.0}) {
        for (const double y : {-13.5, 13.5}) {
            g.obstacles.push_back({OBB{{x, y}, pillar_half, 0.0}, ObstacleKind::Pillar});
        }
    }
    for (const double x : {-24.0, -12.0, 0.0, 12.0, 24.0}) {
        g.obstacles.push_back({OBB{{x, 0.0}, pillar_half, 0.0}, ObstacleKind::Pillar});
    }
    // Angled jersey barriers cutting the four corners (oriented obstacles).
    const Vec2 barrier_half{1.6, 0.3};
    g.obstacles.push_back({OBB{{-39.4, -23.4}, barrier_half, -kPi / 4.0}, ObstacleKind::Barrier});
    g.obstacles.push_back({OBB{{39.4, 23.4}, barrier_half, -kPi / 4.0}, ObstacleKind::Barrier});
    g.obstacles.push_back({OBB{{-39.4, 23.4}, barrier_half, kPi / 4.0}, ObstacleKind::Barrier});
    g.obstacles.push_back({OBB{{39.4, -23.4}, barrier_half, kPi / 4.0}, ObstacleKind::Barrier});

    // ---- floor paint ---------------------------------------------------------------------
    auto line = [&g](Vec2 a, Vec2 b, PaintColor c, double w = 0.12) {
        g.markings.push_back({a, b, w, c, false});
    };
    // Perimeter bays (5 m deep, 2.5 m wide) along north and south walls.
    for (int i = 0; i <= 28; ++i) {
        const double x = -35.0 + 2.5 * static_cast<double>(i);
        line({x, g.max_y - 5.0}, {x, g.max_y - 0.3}, PaintColor::White);
        line({x, g.min_y + 0.3}, {x, g.min_y + 5.0}, PaintColor::White);
    }
    line({-35.0, g.max_y - 5.0}, {35.0, g.max_y - 5.0}, PaintColor::White);
    line({-35.0, g.min_y + 5.0}, {35.0, g.min_y + 5.0}, PaintColor::White);
    // Central double-sided island with the pillar spine on its divider.
    for (int i = 0; i <= 22; ++i) {
        const double x = -27.5 + 2.5 * static_cast<double>(i);
        line({x, -5.0}, {x, 5.0}, PaintColor::White);
    }
    line({-27.5, 0.0}, {27.5, 0.0}, PaintColor::Yellow, 0.15);
    line({-27.5, 5.0}, {27.5, 5.0}, PaintColor::White);
    line({-27.5, -5.0}, {27.5, -5.0}, PaintColor::White);
    // Dashed yellow lane centre lines and hatched no-parking zones at the island ends.
    for (int i = 0; i < 14; ++i) {
        const double x = -32.5 + 5.0 * static_cast<double>(i);
        line({x, 9.25}, {x + 2.5, 9.25}, PaintColor::Yellow, 0.14);
        line({x, -9.25}, {x + 2.5, -9.25}, PaintColor::Yellow, 0.14);
    }
    for (int i = 0; i < 5; ++i) {
        const double y = -4.0 + 2.0 * static_cast<double>(i);
        line({-30.5, y - 1.0}, {-28.5, y + 1.0}, PaintColor::Yellow, 0.2);
        line({28.5, y - 1.0}, {30.5, y + 1.0}, PaintColor::Yellow, 0.2);
    }
    // Stop lines in red before the turn-arounds.
    line({-34.0, -20.5}, {-34.0, -15.5}, PaintColor::Red, 0.3);
    line({34.0, 15.5}, {34.0, 20.5}, PaintColor::Red, 0.3);
    // Counter-clockwise one-way arrows.
    for (const double x : {-20.0, 0.0, 20.0}) {
        g.markings.push_back({{x - 1.5, -18.0}, {x + 1.5, -18.0}, 0.9, PaintColor::White, true});
        g.markings.push_back({{x + 1.5, 18.0}, {x - 1.5, 18.0}, 0.9, PaintColor::White, true});
    }
    g.markings.push_back({{37.0, -6.0}, {37.0, 6.0}, 0.9, PaintColor::White, true});
    g.markings.push_back({{-37.0, 6.0}, {-37.0, -6.0}, 0.9, PaintColor::White, true});

    // ---- ceiling fluorescent fixtures ------------------------------------------------------
    for (int ix = 0; ix < 10; ++ix) {
        for (const double y : {-19.0, -9.25, 9.25, 19.0}) {
            g.lights.push_back({-36.0 + 8.0 * static_cast<double>(ix), y});
        }
    }

    g.spawn_pos = {-33.0, -19.0};
    g.spawn_yaw = 0.0;
    g.surface_variation = true;
    return g;
}

namespace {

double fract_d(double x) noexcept { return x - std::floor(x); }

double smoothstep_d(double e0, double e1, double x) noexcept {
    const double t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}

// Mirrors game/shaders.hpp:64-94 floor sheen field so glossy damp concrete patches match physics.
double floor_hash21(double px, double py) noexcept {
    px = fract_d(px * 123.34);
    py = fract_d(py * 456.21);
    const double d = px * (px + 45.32) + py * (py + 45.32);
    px += d;
    py += d;
    return fract_d(px * py);
}

double floor_vnoise(double px, double py) noexcept {
    const double ix = std::floor(px);
    const double iy = std::floor(py);
    const double fx = px - ix;
    const double fy = py - iy;
    const double a = floor_hash21(ix, iy);
    const double b = floor_hash21(ix + 1.0, iy);
    const double c = floor_hash21(ix, iy + 1.0);
    const double d = floor_hash21(ix + 1.0, iy + 1.0);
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

}  // namespace

double surface_grip_at(const Garage& g, Vec2 world_pt) noexcept {
    if (!g.surface_variation || !is_finite(world_pt)) return 1.0;
    const double ay = std::abs(world_pt.y);
    const double ax = std::abs(world_pt.x);
    // Smooth painted parking bays along perimeter (|y| > 21) and center island (|y| < 5, |x| <= 28).
    const double outer_bay = smoothstep_d(20.6, 21.4, ay) * (1.0 - smoothstep_d(35.0, 36.0, ax));
    const double inner_bay =
        (1.0 - smoothstep_d(4.6, 5.4, ay)) * (1.0 - smoothstep_d(27.5, 28.5, ax));
    const double bay_factor = lerp(1.0, 0.93, std::max(outer_bay, inner_bay));

    // Match shader world mapping P.xz = (world.x, -world.y) for epoxy sheen / damp patches.
    const double n = floor_fbm(world_pt.x * 0.12 + 7.3, -world_pt.y * 0.12 + 1.9);
    const double sheen = smoothstep_d(0.50, 0.82, n);
    const double sheen_factor = lerp(1.0, 0.82, sheen);
    return bay_factor * sheen_factor;
}

Contact deepest_contact(const Garage& g, const OBB& car) noexcept {
    Contact best{};
    for (const Wall& w : g.walls) {
        const Contact c = collide_obb_wall(car, w);
        if (c.hit && (!best.hit || c.depth > best.depth)) best = c;
    }
    for (const Obstacle& o : g.obstacles) {
        const Contact c = collide_obb_obb(car, o.box);
        if (c.hit && (!best.hit || c.depth > best.depth)) best = c;
    }
    return best;
}

namespace {

double point_box_distance(Vec2 p, const OBB& b) noexcept {
    const Vec2 local = rotate(p - b.center, -b.angle);
    return std::hypot(std::max(std::abs(local.x) - b.half.x, 0.0),
                      std::max(std::abs(local.y) - b.half.y, 0.0));
}

}  // namespace

double pillar_clearance(const Garage& g, const OBB& car) noexcept {
    double best = std::numeric_limits<double>::infinity();
    for (const Obstacle& o : g.obstacles) {
        if (o.kind != ObstacleKind::Pillar) continue;
        if (collide_obb_obb(car, o.box).hit) return 0.0;
        // Two disjoint convex boxes are closest at a corner of one of them.
        for (const Vec2& c : car.corners()) best = std::min(best, point_box_distance(c, o.box));
        for (const Vec2& c : o.box.corners()) best = std::min(best, point_box_distance(c, car));
    }
    return best;
}

}  // namespace drift
