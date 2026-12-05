#include "drift/garage.hpp"

#include <array>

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
    return g;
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

}  // namespace drift
