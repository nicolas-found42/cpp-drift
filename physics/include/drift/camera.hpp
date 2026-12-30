// drift/camera.hpp — canonical player camera rig shared by the renderer and the drift AI.
// Zero SDL or GPU dependencies. Enforces realistic ceiling, wall, pillar sight-line, rotation,
// and bounded zoom constraints so the AI sees through the exact same camera as a human player.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"

namespace drift {

struct Vec3f {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};

    constexpr Vec3f operator+(Vec3f o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3f operator-(Vec3f o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3f operator-() const noexcept { return {-x, -y, -z}; }
};

inline constexpr float dot3(Vec3f a, Vec3f b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr Vec3f cross3(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float length3(Vec3f v) noexcept { return std::sqrt(dot3(v, v)); }

inline Vec3f normalize3(Vec3f v) noexcept {
    const float l = length3(v);
    return l > 1e-8f ? v * (1.0f / l) : Vec3f{1.0f, 0.0f, 0.0f};
}

inline constexpr Vec3f lerp3(Vec3f a, Vec3f b, float t) noexcept { return a + (b - a) * t; }

inline Vec3f rotate_z3(Vec3f v, float rad) noexcept {
    if (rad == 0.0f) return v;
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    return {c * v.x - s * v.y, s * v.x + c * v.y, v.z};
}

/// Camera angle modes available to both human players (C / gamepad Y) and the drift AI.
enum class CameraMode : std::uint8_t {
    Chase = 0,
    Low = 1,
    Wide = 2,
    Bonnet = 3,
    Tv = 4,
    Orbit = 5,
    Count = 6,
};

inline const char* camera_mode_name(CameraMode m) noexcept {
    switch (m) {
        case CameraMode::Chase: return "CHASE";
        case CameraMode::Low: return "LOW";
        case CameraMode::Wide: return "WIDE";
        case CameraMode::Bonnet: return "BONNET";
        case CameraMode::Tv: return "TV";
        case CameraMode::Orbit: return "ORBIT";
        default: return "?";
    }
}

/// Snapshot of the active player camera viewpoint in physics coordinates (x east, y north, z up).
struct CameraView {
    Vec3f eye{};
    Vec3f look{};
    float fov_y{1.08f};
    float aspect{16.0f / 9.0f};
    CameraMode mode{CameraMode::Chase};
    float look_yaw{0.0f};  ///< current user look-around offset, rad (+ left, - right)
    float zoom{0.0f};      ///< current bounded zoom [-1 = max zoom out .. +1 = max zoom in]
};

/// Canonical player camera rig operating in physics space (x, y plan; z elevation).
/// Supports camera angle switching, right-stick look-around rotation, and strictly clamped
/// realistic zoom so neither a human player nor the AI can zoom out into a drone/overhead view.
class PlayerCamera {
public:
    static constexpr double kSightPad = 0.35;          ///< m of clearance kept around pillar faces
    static constexpr float kMaxCeilingClearance = 2.60f;  ///< under the 2.75 m B2F beams
    static constexpr float kMinHeightAboveRoad = 0.45f;
    static constexpr float kMaxChaseLookYaw = 1.85f;   ///< ~106 deg left/right orbit look-around
    static constexpr float kMaxBonnetLookYaw = 1.15f;  ///< ~66 deg cockpit head turn
    static constexpr float kMinChaseDistance = 3.80f;
    static constexpr float kMaxChaseDistance = 9.50f;  ///< hard cap: no unrealistic zoom-out
    static constexpr float kZoomInMeters = 0.80f;
    static constexpr float kZoomOutMeters = 1.00f;
    static constexpr float kZoomFovDelta = 0.08f;      ///< +/-4.6 deg vertical FOV trim
    static constexpr float kMinVerticalFov = 0.85f;
    static constexpr float kMaxVerticalFov = 1.42f;    ///< hard cap: ~114 deg horiz @ 16:9

    void cycle() noexcept {
        mode_ = static_cast<CameraMode>((static_cast<unsigned>(mode_) + 1u) %
                                        static_cast<unsigned>(CameraMode::Count));
        snap_ = true;
    }

    /// Cycles only drivable car-mounted views (Chase -> Low -> Wide -> Bonnet -> Chase).
    void cycle_driving_mode() noexcept {
        const unsigned cur = static_cast<unsigned>(mode_);
        mode_ = static_cast<CameraMode>((cur + 1u) % 4u);
        snap_ = true;
    }

    void snap() noexcept { snap_ = true; }

    void reset(CameraMode m = CameraMode::Chase) noexcept {
        mode_ = m;
        pos_ = {};
        look_ = {};
        snap_ = true;
        shake_ = 0.0f;
        time_ = 0.0f;
        fov_ = 1.08f;
        tv_spot_ = 0;
        orbit_angle_ = 0.0f;
        look_yaw_ = 0.0f;
        look_yaw_target_ = 0.0f;
        zoom_ = 0.0f;
        zoom_target_ = 0.0f;
    }

    const char* name() const noexcept { return camera_mode_name(mode_); }
    CameraMode mode() const noexcept { return mode_; }
    void set_mode(CameraMode m) noexcept {
        mode_ = (static_cast<unsigned>(m) < static_cast<unsigned>(CameraMode::Count))
                    ? m
                    : CameraMode::Chase;
        snap_ = true;
    }

    /// Sets user look-around rotation stick (`look_x` in [-1 left .. +1 right]) and zoom target
    /// (`zoom_y` in [-1 zoom out .. +1 zoom in], strictly bounded).
    void set_user_control(float look_x, float zoom_y) noexcept {
        const float lx = std::isfinite(look_x) ? std::clamp(look_x, -1.0f, 1.0f) : 0.0f;
        const float zy = std::isfinite(zoom_y) ? std::clamp(zoom_y, -1.0f, 1.0f) : 0.0f;
        const float max_yaw =
            (mode_ == CameraMode::Bonnet) ? kMaxBonnetLookYaw : kMaxChaseLookYaw;
        look_yaw_target_ = -lx * max_yaw;  // negative stick X = look left (+CCW yaw)
        zoom_target_ = zy;
    }

    /// Look-around response (1/s) for the camera's exponential yaw follow. The default 8.5/s is
    /// the canonical AI/player-camera dynamic used by training and evaluation; the game renderer
    /// lowers it on its display camera to damp the AI's small right-stick chatter into a calm pan.
    void set_look_response(float look_response) noexcept {
        if (std::isfinite(look_response) && look_response > 0.0f) look_response_ = look_response;
    }
    float look_response() const noexcept { return look_response_; }

    float look_yaw() const noexcept { return look_yaw_; }
    float zoom() const noexcept { return zoom_; }
    void add_shake(float s) noexcept { shake_ = std::min(1.0f, shake_ + s); }

    void update(float dt, const CarState& c, const Garage& g) noexcept {
        const float safe_dt = (std::isfinite(dt) && dt > 0.0f) ? dt : 0.0f;
        const float max_yaw =
            (mode_ == CameraMode::Bonnet) ? kMaxBonnetLookYaw : kMaxChaseLookYaw;
        look_yaw_target_ = std::clamp(look_yaw_target_, -max_yaw, max_yaw);
        zoom_target_ = std::clamp(zoom_target_, -1.0f, 1.0f);
        if (snap_) {
            look_yaw_ = look_yaw_target_;
            zoom_ = zoom_target_;
        } else {
            look_yaw_ += (look_yaw_target_ - look_yaw_) * (1.0f - std::exp(-look_response_ * safe_dt));
            zoom_ += (zoom_target_ - zoom_) * (1.0f - std::exp(-6.0f * safe_dt));
        }

        const float car_z = static_cast<float>(c.pos_z);
        const Vec3f car{static_cast<float>(c.pos.x), static_cast<float>(c.pos.y), car_z};
        const float cp = static_cast<float>(std::cos(c.road_pitch));
        const float sp = static_cast<float>(std::sin(c.road_pitch));
        const Vec3f fwd{static_cast<float>(std::cos(c.yaw)) * cp,
                        static_cast<float>(std::sin(c.yaw)) * cp, sp};
        const float speed = static_cast<float>(length(c.vel));
        Vec3f travel = fwd;
        if (speed > 2.0f) {
            const float vx_plan = static_cast<float>(c.vel.x);
            const float vy_plan = static_cast<float>(c.vel.y);
            const ParkingTower* tw = g.parking_tower();
            const float road_vz =
                (tw != nullptr && c.ramp_index >= 0)
                    ? static_cast<float>(
                          tw->surface_at(c.pos, c.floor_index, c.ramp_index).dz_dy * vy_plan)
                    : 0.0f;
            travel = normalize3({vx_plan, vy_plan, road_vz});
            if (dot3(travel, fwd) < -0.2f) travel = fwd;  // reversing: stay behind the car
        }

        const float zoom_dist_delta =
            (zoom_ >= 0.0f) ? (-zoom_ * kZoomInMeters) : (-zoom_ * kZoomOutMeters);
        const auto bounded_back = [&](float base_back) noexcept {
            return std::clamp(base_back + zoom_dist_delta, kMinChaseDistance, kMaxChaseDistance);
        };

        Vec3f desired_pos{};
        Vec3f desired_look{};
        float k_pos = 7.0f;
        float k_look = 12.0f;
        switch (mode_) {
            case CameraMode::Chase: {
                const float blend = std::clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.6f;
                const Vec3f dir = rotate_z3(normalize3(lerp3(fwd, travel, blend)), look_yaw_);
                const Vec3f look_fwd = rotate_z3(fwd, look_yaw_);
                // Drops back up to 1.1 m by ~150 km/h so speed reads without losing the car.
                const float base_back = 6.0f + std::clamp(speed * 3.6f / 140.0f, 0.0f, 1.1f);
                const float back = bounded_back(base_back);
                desired_pos = car - dir * back + Vec3f{0.0f, 0.0f, 2.0f};
                desired_look = car + look_fwd * 1.2f + Vec3f{0.0f, 0.0f, 0.8f};
                break;
            }
            case CameraMode::Low: {
                // Low and close behind, looking well ahead: the drift angle and the floor rush.
                const float blend = std::clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.45f;
                const Vec3f dir = rotate_z3(normalize3(lerp3(fwd, travel, blend)), look_yaw_);
                const Vec3f look_fwd = rotate_z3(fwd, look_yaw_);
                const float back = bounded_back(5.4f);
                desired_pos = car - dir * back + Vec3f{0.0f, 0.0f, 1.38f};
                desired_look = car + look_fwd * 4.0f + Vec3f{0.0f, 0.0f, 0.72f};
                k_pos = 10.5f;
                break;
            }
            case CameraMode::Wide: {
                // Far back and as high as the beams allow, wide lens: the whole slide and its line.
                const float blend = std::clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.6f;
                const Vec3f dir = rotate_z3(normalize3(lerp3(fwd, travel, blend)), look_yaw_);
                const float back = bounded_back(9.0f);
                desired_pos = car - dir * back + Vec3f{0.0f, 0.0f, 2.5f};
                desired_look = car + Vec3f{0.0f, 0.0f, 0.2f};
                k_pos = 6.0f;
                break;
            }
            case CameraMode::Orbit: {
                // Slow showcase lap around the car, fixed to the world rather than to its heading.
                orbit_angle_ += 0.4f * safe_dt;
                const float rad = std::clamp(7.0f + zoom_dist_delta, 5.8f, 8.2f);
                const float ang = orbit_angle_ - look_yaw_;
                desired_pos = car + Vec3f{rad * std::cos(ang), -rad * std::sin(ang), 2.4f};
                desired_look = car + Vec3f{0.0f, 0.0f, 0.7f};
                k_pos = 6.0f;
                break;
            }
            case CameraMode::Bonnet: {
                const Vec3f look_fwd = rotate_z3(fwd, look_yaw_);
                desired_pos = car + fwd * 0.35f + Vec3f{0.0f, 0.0f, 1.12f};
                desired_look = car + look_fwd * 12.0f + Vec3f{0.0f, 0.0f, 0.85f};
                k_pos = k_look = 1e4f;  // rigid
                break;
            }
            case CameraMode::Tv:
            default: {
                // Nearest of a ring of fixed security-camera spots on the active floor.
                const float tv_z = static_cast<float>(g.base_z) + 2.5f;
                const float rx = std::max(8.0f, static_cast<float>(g.max_x) - 8.0f);
                const float ry = std::max(8.0f, static_cast<float>(g.max_y) - 8.0f);
                const std::array<Vec3f, 10> spots{{
                    {-rx, -ry, tv_z},         {-0.35f * rx, -ry, tv_z},
                    {0.35f * rx, -ry, tv_z},  {rx, -ry, tv_z},
                    {rx, ry, tv_z},           {0.35f * rx, ry, tv_z},
                    {-0.35f * rx, ry, tv_z},  {-rx, ry, tv_z},
                    {0.0f, -0.3f * ry, tv_z}, {0.0f, 0.3f * ry, tv_z},
                }};
                std::size_t best = tv_spot_;
                float best_d = length3(spots[tv_spot_] - car) - 4.0f;
                for (std::size_t i = 0; i < spots.size(); ++i) {
                    const float d = length3(spots[i] - car);
                    if (d < best_d) {
                        best_d = d;
                        best = i;
                    }
                }
                if (best != tv_spot_) {
                    tv_spot_ = best;
                    snap_ = true;
                }
                desired_pos = spots[tv_spot_];
                desired_look = car + Vec3f{0.0f, 0.0f, 0.6f};
                k_pos = 1e4f;
                break;
            }
        }
        if (snap_) {
            pos_ = desired_pos;
            look_ = desired_look;
            snap_ = false;
        } else {
            pos_ = lerp3(pos_, desired_pos, 1.0f - std::exp(-k_pos * safe_dt));
            look_ = lerp3(look_, desired_look, 1.0f - std::exp(-k_look * safe_dt));
        }
        constrain(g, c);
        if ((mode_ == CameraMode::Chase || mode_ == CameraMode::Low || mode_ == CameraMode::Wide) &&
            c.ramp_index < 0) {
            // A pillar between the lens and the car: move in along the sight line to just in front
            // of it, keeping the lens height.
            const float f = sight_fraction(g, {look_.x, look_.y}, {pos_.x, pos_.y}, kSightPad);
            if (f < 1.0f) {
                const float len = std::hypot(pos_.x - look_.x, pos_.y - look_.y);
                const float k = std::max(0.0f, f - 0.02f / std::max(len, 1e-3f));
                pos_.x = look_.x + (pos_.x - look_.x) * k;
                pos_.y = look_.y + (pos_.y - look_.y) * k;
            }
        }
        shake_ *= std::exp(-6.0f * safe_dt);
        time_ += safe_dt;
        const float fov_target = 1.08f + 0.18f * std::clamp(speed / 30.0f, 0.0f, 1.0f);
        fov_ += (fov_target - fov_) * (1.0f - std::exp(-3.0f * safe_dt));
    }

    Vec3f eye() const noexcept {
        const float s = shake_ * 0.12f;
        return pos_ + Vec3f{s * std::sin(time_ * 61.0f),
                            -s * std::sin(time_ * 53.0f + 2.0f),
                            s * std::sin(time_ * 47.0f + 1.0f)};
    }
    Vec3f look() const noexcept { return look_; }

    float fov() const noexcept {
        float base = fov_;
        if (mode_ == CameraMode::Bonnet) base += 0.12f;
        else if (mode_ == CameraMode::Low) base += 0.06f;
        else if (mode_ == CameraMode::Wide) base += 0.30f;
        const float adjusted = base - zoom_ * kZoomFovDelta;
        return std::clamp(adjusted, kMinVerticalFov, kMaxVerticalFov);
    }

    CameraView view(float aspect = 16.0f / 9.0f) const noexcept {
        return {eye(), look(), fov(), aspect, mode_, look_yaw_, zoom_};
    }

    /// Fraction of plan segment `a` -> `b` before it first enters a pillar grown by `pad`;
    /// 1 when the line is clear. Pillars the line starts inside are ignored.
    static float sight_fraction(const Garage& g, Vec2 a, Vec2 b, double pad) noexcept {
        const double seg_min_x = std::min(a.x, b.x);
        const double seg_max_x = std::max(a.x, b.x);
        const double seg_min_y = std::min(a.y, b.y);
        const double seg_max_y = std::max(a.y, b.y);
        double best = 1.0;
        for (const Obstacle& o : g.obstacles) {
            if (o.kind != ObstacleKind::Pillar) continue;
            const double reach = o.box.half.x + o.box.half.y + pad;
            if (o.box.center.x + reach < seg_min_x || o.box.center.x - reach > seg_max_x ||
                o.box.center.y + reach < seg_min_y || o.box.center.y - reach > seg_max_y) {
                continue;
            }
            const Vec2 raw_a = a - o.box.center;
            const Vec2 raw_d = b - a;
            Vec2 la = raw_a;
            Vec2 d = raw_d;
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

    static bool view_blocked(const Garage& g, Vec2 a, Vec2 b) noexcept {
        return sight_fraction(g, a, b, kSightPad - 0.01) < 1.0f;
    }

private:
    void constrain(const Garage& g, const CarState& c) noexcept {
        float road_z = static_cast<float>(g.base_z);
        if (const ParkingTower* tw = g.parking_tower();
            tw != nullptr && c.ramp_index >= 0 &&
            static_cast<std::size_t>(c.ramp_index) < tw->ramps.size()) {
            const Ramp& r = tw->ramps[static_cast<std::size_t>(c.ramp_index)];
            pos_.x = std::clamp(pos_.x, static_cast<float>(r.min_x) + 0.35f,
                                static_cast<float>(r.max_x) - 0.35f);
            pos_.y = std::clamp(pos_.y, static_cast<float>(g.min_y) + 0.35f,
                                static_cast<float>(g.max_y) - 0.35f);
            double rz = c.pos_z;
            double dz_dy = 0.0;
            r.sample(static_cast<double>(pos_.y), rz, dz_dy);
            road_z = static_cast<float>(rz);
            pos_.z = std::clamp(pos_.z, road_z + kMinHeightAboveRoad, road_z + kMaxCeilingClearance);
            return;
        }
        pos_.z = std::clamp(pos_.z, road_z + kMinHeightAboveRoad, road_z + kMaxCeilingClearance);
        pos_.x = std::clamp(pos_.x, static_cast<float>(g.min_x) + 0.35f,
                            static_cast<float>(g.max_x) - 0.35f);
        pos_.y = std::clamp(pos_.y, static_cast<float>(g.min_y) + 0.35f,
                            static_cast<float>(g.max_y) - 0.35f);
        for (const Obstacle& o : g.obstacles) {
            if (o.kind != ObstacleKind::Pillar) continue;
            const float cx = static_cast<float>(o.box.center.x);
            const float cy = static_cast<float>(o.box.center.y);
            const float h = static_cast<float>(o.box.half.x) + 0.3f;
            const float dx = pos_.x - cx;
            const float dy = pos_.y - cy;
            if (std::abs(dx) < h && std::abs(dy) < h) {  // push to nearest face
                if (h - std::abs(dx) < h - std::abs(dy)) pos_.x = cx + (dx < 0.0f ? -h : h);
                else pos_.y = cy + (dy < 0.0f ? -h : h);
            }
        }
    }

    CameraMode mode_{CameraMode::Chase};
    Vec3f pos_{};
    Vec3f look_{};
    bool snap_{true};
    float shake_{0.0f};
    float time_{0.0f};
    float fov_{1.08f};
    std::size_t tv_spot_{0};
    float orbit_angle_{0.0f};
    float look_yaw_{0.0f};
    float look_yaw_target_{0.0f};
    float zoom_{0.0f};
    float zoom_target_{0.0f};
    float look_response_{8.5f};
};

}  // namespace drift
