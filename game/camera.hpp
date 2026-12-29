// camera.hpp — the player's camera rig. No SDL or Metal, so the test suite can drive it.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"
#include "mathx.hpp"

namespace gfx {

// --------------------------------------------------------------------------------------------
// Camera rig: chase (follows travel direction so drift angle reads and pulls back with speed),
// low drift, high wide, bonnet, TV and orbit cameras. Constrained under the beams, inside the walls and out
// of pillars.
// --------------------------------------------------------------------------------------------
class CameraRig {
public:
    enum Mode { Chase = 0, Low = 1, Wide = 2, Bonnet = 3, Tv = 4, Orbit = 5, ModeCount = 6 };

    void cycle() { mode_ = static_cast<Mode>((mode_ + 1) % ModeCount); snap_ = true; }
    void snap() { snap_ = true; }
    const char* name() const {
        switch (mode_) {
            case Chase: return "CHASE";
            case Low: return "LOW";
            case Wide: return "WIDE";
            case Bonnet: return "BONNET";
            case Tv: return "TV";
            case Orbit: return "ORBIT";
            default: return "?";
        }
    }
    Mode mode() const { return mode_; }
    void set_mode(Mode m) { mode_ = m; snap_ = true; }
    void add_shake(float s) { shake_ = std::min(1.0f, shake_ + s); }

    void update(float dt, const drift::CarState& c, const drift::Garage& g) {
        const float car_y = static_cast<float>(c.pos_z);
        const V3 car = gfx::from_plan(c.pos.x, c.pos.y, car_y);
        const float cp = static_cast<float>(std::cos(c.road_pitch));
        const float sp = static_cast<float>(std::sin(c.road_pitch));
        const V3 fwd{static_cast<float>(std::cos(c.yaw)) * cp, sp,
                     static_cast<float>(-std::sin(c.yaw)) * cp};
        const float speed = static_cast<float>(drift::length(c.vel));
        V3 travel = fwd;
        if (speed > 2.0f) {
            const float vy_plan = static_cast<float>(c.vel.y);
            const float vx_plan = static_cast<float>(c.vel.x);
            const drift::ParkingTower* tw = g.parking_tower();
            const float road_vy = (tw != nullptr && c.ramp_index >= 0)
                                      ? static_cast<float>(tw->surface_at(c.pos, c.floor_index, c.ramp_index).dz_dy * vy_plan)
                                      : 0.0f;
            travel = gfx::normalize(V3{vx_plan, road_vy, -vy_plan});
            if (gfx::dot(travel, fwd) < -0.2f) travel = fwd;  // reversing: stay behind the car
        }
        V3 desired_pos;
        V3 desired_look;
        float k_pos = 7.0f;
        float k_look = 12.0f;
        switch (mode_) {
            case Chase: {
                const float blend = std::clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.6f;
                const V3 dir = gfx::normalize(gfx::lerp(fwd, travel, blend));
                // Drops back up to 1.1 m by ~150 km/h so speed reads without losing the car.
                const float back = 6.0f + std::clamp(speed * 3.6f / 140.0f, 0.0f, 1.1f);
                desired_pos = car - dir * back + V3{0, 2.0f, 0};
                desired_look = car + fwd * 1.2f + V3{0, 0.8f, 0};
                break;
            }
            case Low: {
                // Low and close behind, looking well ahead: the drift angle and the floor rush.
                const float blend = std::clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.45f;
                const V3 dir = gfx::normalize(gfx::lerp(fwd, travel, blend));
                desired_pos = car - dir * 5.4f + V3{0, 1.38f, 0};
                desired_look = car + fwd * 4.0f + V3{0, 0.72f, 0};
                k_pos = 10.5f;
                break;
            }
            case Wide: {
                // Far back and as high as the beams allow, wide lens: the whole slide and its line.
                const float blend = std::clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.6f;
                const V3 dir = gfx::normalize(gfx::lerp(fwd, travel, blend));
                desired_pos = car - dir * 9.0f + V3{0, 2.5f, 0};
                desired_look = car + V3{0, 0.2f, 0};
                k_pos = 6.0f;
                break;
            }
            case Orbit: {
                // Slow showcase lap around the car, fixed to the world rather than to its heading.
                orbit_angle_ += 0.4f * dt;
                desired_pos = car + V3{7.0f * std::cos(orbit_angle_), 2.4f, 7.0f * std::sin(orbit_angle_)};
                desired_look = car + V3{0, 0.7f, 0};
                k_pos = 6.0f;
                break;
            }
            case Bonnet: {
                desired_pos = car + fwd * 0.35f + V3{0, 1.12f, 0};
                desired_look = car + fwd * 12.0f + V3{0, 0.85f, 0};
                k_pos = k_look = 1e4f;  // rigid
                break;
            }
            case Tv:
            default: {
                // Nearest of a ring of fixed security-camera spots on the active floor, with hysteresis.
                const float tv_y = static_cast<float>(g.base_z) + 2.5f;
                const float rx = std::max(8.0f, static_cast<float>(g.max_x) - 8.0f);
                const float rz = std::max(8.0f, static_cast<float>(g.max_y) - 8.0f);
                const std::array<V3, 10> spots{{{ -rx, tv_y,  rz}, {-0.35f * rx, tv_y,  rz},
                                                { 0.35f * rx, tv_y,  rz}, { rx, tv_y,  rz},
                                                { rx, tv_y, -rz}, { 0.35f * rx, tv_y, -rz},
                                                {-0.35f * rx, tv_y, -rz}, {-rx, tv_y, -rz},
                                                {0.0f, tv_y, 0.3f * rz}, {0.0f, tv_y, -0.3f * rz}}};
                std::size_t best = tv_spot_;
                float best_d = gfx::length(spots[tv_spot_] - car) - 4.0f;
                for (std::size_t i = 0; i < spots.size(); ++i) {
                    const float d = gfx::length(spots[i] - car);
                    if (d < best_d) { best_d = d; best = i; }
                }
                if (best != tv_spot_) { tv_spot_ = best; snap_ = true; }
                desired_pos = spots[tv_spot_];
                desired_look = car + V3{0, 0.6f, 0};
                k_pos = 1e4f;
                break;
            }
        }
        if (snap_) {
            pos_ = desired_pos;
            look_ = desired_look;
            snap_ = false;
        } else {
            pos_ = gfx::lerp(pos_, desired_pos, 1.0f - std::exp(-k_pos * dt));
            look_ = gfx::lerp(look_, desired_look, 1.0f - std::exp(-k_look * dt));
        }
        constrain(g, c);
        if ((mode_ == Chase || mode_ == Low || mode_ == Wide) && c.ramp_index < 0) {
            // A pillar between the lens and the car: move in along the sight line to just in front
            // of it, keeping the lens height.
            const float f = sight_fraction(g, look_, pos_, kSightPad);
            if (f < 1.0f) {
                const float len = std::hypot(pos_.x - look_.x, pos_.z - look_.z);
                const float k = std::max(0.0f, f - 0.02f / std::max(len, 1e-3f));
                pos_.x = look_.x + (pos_.x - look_.x) * k;
                pos_.z = look_.z + (pos_.z - look_.z) * k;
            }
        }
        shake_ *= std::exp(-6.0f * dt);
        time_ += dt;
        const float fov_target = 1.08f + 0.18f * std::clamp(speed / 30.0f, 0.0f, 1.0f);
        fov_ += (fov_target - fov_) * (1.0f - std::exp(-3.0f * dt));
    }

    V3 eye() const {
        const float s = shake_ * 0.12f;
        return pos_ + V3{s * std::sin(time_ * 61.0f), s * std::sin(time_ * 47.0f + 1.0f),
                         s * std::sin(time_ * 53.0f + 2.0f)};
    }
    V3 look() const { return look_; }
    float fov() const {
        if (mode_ == Bonnet) return fov_ + 0.12f;
        if (mode_ == Low) return fov_ + 0.06f;
        if (mode_ == Wide) return fov_ + 0.30f;
        return fov_;
    }

    static constexpr double kSightPad = 0.35;  ///< m of clearance kept around pillar faces

    /// Fraction of the plan line `from` -> `to` before it first enters a pillar grown by `pad`;
    /// 1 when the line is clear. Pillars the line starts inside are ignored.
    static float sight_fraction(const drift::Garage& g, V3 from, V3 to, double pad) {
        const drift::Vec2 a{from.x, -from.z};
        const drift::Vec2 b{to.x, -to.z};
        const double seg_min_x = std::min(a.x, b.x);
        const double seg_max_x = std::max(a.x, b.x);
        const double seg_min_y = std::min(a.y, b.y);
        const double seg_max_y = std::max(a.y, b.y);
        double best = 1.0;
        for (const drift::Obstacle& o : g.obstacles) {
            if (o.kind != drift::ObstacleKind::Pillar) continue;
            const double reach = o.box.half.x + o.box.half.y + pad;
            if (o.box.center.x + reach < seg_min_x || o.box.center.x - reach > seg_max_x ||
                o.box.center.y + reach < seg_min_y || o.box.center.y - reach > seg_max_y) {
                continue;
            }
            const drift::Vec2 raw_a = a - o.box.center;
            const drift::Vec2 raw_d = b - a;
            drift::Vec2 la = raw_a;
            drift::Vec2 d = raw_d;
            if (o.box.angle != 0.0) {
                const double c = std::cos(-o.box.angle);
                const double s = std::sin(-o.box.angle);
                la = {c * raw_a.x - s * raw_a.y, s * raw_a.x + c * raw_a.y};
                d = {c * raw_d.x - s * raw_d.y, s * raw_d.x + c * raw_d.y};
            }
            double t0 = 0.0;
            double t1 = 1.0;
            bool hit = true;
            const double p[2] = {la.x, la.y};
            const double v[2] = {d.x, d.y};
            const double h[2] = {o.box.half.x + pad, o.box.half.y + pad};
            for (int k = 0; k < 2 && hit; ++k) {
                if (std::abs(v[k]) < 1e-12) {
                    hit = std::abs(p[k]) < h[k];
                } else {
                    const double inv_v = 1.0 / v[k];
                    double ta = (-h[k] - p[k]) * inv_v;
                    double tb = (h[k] - p[k]) * inv_v;
                    if (ta > tb) std::swap(ta, tb);
                    t0 = std::max(t0, ta);
                    t1 = std::min(t1, tb);
                }
            }
            if (!hit || t0 > t1) continue;
            const bool starts_inside = std::abs(p[0]) < h[0] && std::abs(p[1]) < h[1];
            if (!starts_inside) best = std::min(best, t0);
        }
        return static_cast<float>(best);
    }

    /// True when a pillar (grown by the sight clearance) stands on the plan line.
    static bool view_blocked(const drift::Garage& g, V3 from, V3 to) {
        return sight_fraction(g, from, to, kSightPad - 0.01) < 1.0f;
    }

private:
    void constrain(const drift::Garage& g, const drift::CarState& c) {
        float road_y = static_cast<float>(g.base_z);
        float max_h = 2.6f;  // under the 2.75 m beams on B2F (and safe headroom on every floor)
        if (const drift::ParkingTower* tw = g.parking_tower();
            tw != nullptr && c.ramp_index >= 0 &&
            static_cast<std::size_t>(c.ramp_index) < tw->ramps.size()) {
            const drift::Ramp& r = tw->ramps[static_cast<std::size_t>(c.ramp_index)];
            pos_.x = std::clamp(pos_.x, static_cast<float>(r.min_x) + 0.35f,
                                static_cast<float>(r.max_x) - 0.35f);
            pos_.z = std::clamp(pos_.z, static_cast<float>(-g.max_y) + 0.35f,
                                static_cast<float>(-g.min_y) - 0.35f);
            double rz = c.pos_z;
            double dz_dy = 0.0;
            r.sample(-static_cast<double>(pos_.z), rz, dz_dy);
            road_y = static_cast<float>(rz);
            pos_.y = std::clamp(pos_.y, road_y + 0.45f, road_y + max_h);
            return;
        }
        pos_.y = std::clamp(pos_.y, road_y + 0.45f, road_y + max_h);
        pos_.x = std::clamp(pos_.x, static_cast<float>(g.min_x) + 0.35f, static_cast<float>(g.max_x) - 0.35f);
        pos_.z = std::clamp(pos_.z, static_cast<float>(-g.max_y) + 0.35f, static_cast<float>(-g.min_y) - 0.35f);
        for (const drift::Obstacle& o : g.obstacles) {
            if (o.kind != drift::ObstacleKind::Pillar) continue;
            const float cx = static_cast<float>(o.box.center.x);
            const float cz = static_cast<float>(-o.box.center.y);
            const float h = static_cast<float>(o.box.half.x) + 0.3f;
            const float dx = pos_.x - cx;
            const float dz = pos_.z - cz;
            if (std::abs(dx) < h && std::abs(dz) < h) {  // push to the nearest face
                if (h - std::abs(dx) < h - std::abs(dz)) pos_.x = cx + (dx < 0 ? -h : h);
                else pos_.z = cz + (dz < 0 ? -h : h);
            }
        }
    }

    Mode mode_{Chase};
    V3 pos_{};
    V3 look_{};
    bool snap_{true};
    float shake_{0.0f};
    float time_{0.0f};
    float fov_{1.08f};
    std::size_t tv_spot_{0};
    float orbit_angle_{0.0f};
};

}  // namespace gfx
