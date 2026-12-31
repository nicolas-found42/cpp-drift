// effects.hpp — render-side effects driven by the simulation: per-wheel slide analysis, skid
// marks, tyre smoke and exhaust flames. No SDL or Metal, so the test suite can drive them.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "drift/simulation.hpp"
#include "drift/vehicle.hpp"
#include "mathx.hpp"
#include "meshgen.hpp"

namespace fx {

using gfx::M4;
using gfx::V3;

/// Body paint after a hit: blends toward a hot red-orange as `flash` (0..1, decaying after the
/// impact) rises, so a crash reads on the car as well as on the HUD (drift-game's hit flash).
/// Linear RGB; light taps below 0.05 leave the paint alone and the blend tops out at 80 %.
struct Paint {
    float r, g, b;
};
inline Paint impact_tint(Paint base, float flash) {
    constexpr Paint kHot{0.913f, 0.107f, 0.058f};  // sRGB (245, 92, 68)
    if (!std::isfinite(flash)) return base;
    const float t = std::clamp((flash - 0.05f) / 0.45f, 0.0f, 1.0f);
    const float k = 0.8f * t * t * (3.0f - 2.0f * t);
    return {base.r + (kHot.r - base.r) * k, base.g + (kHot.g - base.g) * k,
            base.b + (kHot.b - base.b) * k};
}

// --------------------------------------------------------------------------------------------
// Small cosmetic RNG (render-side effects only; physics never uses it).
// --------------------------------------------------------------------------------------------
struct FxRng {
    std::uint32_t s{0xC0FFEEu};
    float next01() {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / 16777216.0f;
    }
    float range(float a, float b) { return a + (b - a) * next01(); }
};

// --------------------------------------------------------------------------------------------
// Per-wheel sliding analysis shared by skids, smoke and screech.
// --------------------------------------------------------------------------------------------
struct WheelSlide {
    std::array<float, 4> intensity{};  ///< 0..1
    std::array<V3, 4> contact{};       ///< render-space contact points (includes elevation)
    V3 road_normal{0, 1, 0};           ///< surface normal under the car
    float screech{0.0f};
    float pitch{0.5f};
};

inline WheelSlide analyse_slide(const drift::CarState& c, const drift::VehicleParams& p) {
    WheelSlide out{};
    const double cy = std::cos(c.yaw);
    const double sy = std::sin(c.yaw);
    const double sp = std::sin(c.road_pitch);
    const double sr = std::sin(c.road_roll);
    const M4 road_rot = gfx::rotate_y(static_cast<float>(c.yaw)) *
                        gfx::rotate_z(static_cast<float>(c.road_pitch)) *
                        gfx::rotate_x(static_cast<float>(c.road_roll));
    out.road_normal = gfx::normalize(road_rot.transform_dir({0, 1, 0}));
    const drift::Vec2 vl{cy * c.vel.x + sy * c.vel.y, -sy * c.vel.x + cy * c.vel.y};
    const bool has_ack = std::abs(c.front_steer[0]) > 1e-9 || std::abs(c.front_steer[1]) > 1e-9;
    float rear = 0.0f;
    float front = 0.0f;
    for (std::size_t w = 0; w < 4; ++w) {
        const drift::Vec2 r = p.wheel_offset(w);
        drift::Vec2 vw = vl + drift::cross(c.yaw_rate, r);
        if (w < 2) {
            const double fs = has_ack ? c.front_steer[w] : c.steer_angle;
            vw = drift::rotate(vw, -fs);
        }
        const double dvx = c.wheel_omega[w] * p.wheel_radius - vw.x;
        const double slide = std::sqrt(dvx * dvx + vw.y * vw.y);
        // Combined slip grows monotonically past peak grip (1.0), unlike utilization which falls
        // toward sliding_ratio, so deep slides keep proportional smoke, skids, and screech.
        const float comb = static_cast<float>(c.combined_slip[w]);
        const float k = std::clamp((comb - 1.05f) / 1.25f, 0.0f, 1.0f) *
                        std::clamp(static_cast<float>(slide - 1.5) / 5.5f, 0.0f, 1.0f);
        out.intensity[w] = k;
        const drift::Vec2 wp{c.pos.x + cy * r.x - sy * r.y, c.pos.y + sy * r.x + cy * r.y};
        const float wy = static_cast<float>(c.pos_z + r.x * sp + r.y * sr);
        out.contact[w] = gfx::from_plan(wp.x, wp.y, wy);
        if (w < 2) front = std::max(front, k); else rear = std::max(rear, k);
    }
    out.screech = std::max(rear, 0.75f * front);
    out.pitch = std::clamp(static_cast<float>(std::sqrt(c.vel.x * c.vel.x + c.vel.y * c.vel.y)) / 30.0f, 0.0f, 1.0f);
    return out;
}

// --------------------------------------------------------------------------------------------
// Skid marks: persistent ring buffer of quads laid at the contact patches.
// --------------------------------------------------------------------------------------------
class SkidMarks {
public:
    static constexpr std::size_t kMaxSegments = 8192;  // rx7-garage's ring depth
    void update(const WheelSlide& ws) {
        const V3 lift = ws.road_normal * gfx::layer::kSkid;
        for (std::size_t w = 0; w < 4; ++w) {
            const float k = ws.intensity[w];
            const V3 p = ws.contact[w] + lift;
            if (k > 0.10f) {
                if (!active_[w]) {
                    active_[w] = true;
                    last_[w] = p;
                } else {
                    const V3 diff = p - last_[w];
                    if (gfx::dot(diff, diff) > 0.18f * 0.18f) {
                        add(last_[w], p, ws.road_normal, 0.55f * k + 0.15f);
                        last_[w] = p;
                    }
                }
            } else if (k < 0.05f) {
                active_[w] = false;
            }
        }
    }
    void reset_tracking() { active_.fill(false); }
    /// Wipes every mark (a reset puts the car back on a clean floor).
    void clear() {
        verts_.clear();
        head_ = 0;
        writes_ = 0;
        epoch_ = next_epoch();
        active_.fill(false);
    }
    const std::vector<gfx::Vertex>& vertices() const { return verts_; }
    std::uint64_t epoch() const noexcept { return epoch_; }
    std::uint64_t write_count() const noexcept { return writes_; }

private:
    static std::uint64_t next_epoch() noexcept {
        static std::atomic<std::uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }
    void add(V3 a, V3 b, V3 n, float alpha) {
        const V3 d = gfx::normalize(b - a);
        const V3 side = gfx::normalize(gfx::cross(d, n)) * 0.11f;
        const float m = gfx::mat::Skid;
        gfx::Vertex* dst = nullptr;
        if (verts_.size() < kMaxSegments * 6) {
            const std::size_t at = verts_.size();
            verts_.resize(at + 6);
            dst = verts_.data() + at;
        } else {
            dst = verts_.data() + head_ * 6;
            head_ = (head_ + 1) % kMaxSegments;
        }
        dst[0] = {a.x - side.x, a.y, a.z - side.z, n.x, n.y, n.z, -1, 0, alpha, m};
        dst[1] = {a.x + side.x, a.y, a.z + side.z, n.x, n.y, n.z, 1, 0, alpha, m};
        dst[2] = {b.x + side.x, b.y, b.z + side.z, n.x, n.y, n.z, 1, 0, alpha, m};
        dst[3] = dst[0];
        dst[4] = dst[2];
        dst[5] = {b.x - side.x, b.y, b.z - side.z, n.x, n.y, n.z, -1, 0, alpha, m};
        ++writes_;
    }
    std::vector<gfx::Vertex> verts_;
    std::size_t head_{0};
    std::uint64_t epoch_{next_epoch()};
    std::uint64_t writes_{0};
    std::array<bool, 4> active_{};
    std::array<V3, 4> last_{};
};

// --------------------------------------------------------------------------------------------
// Tyre smoke: camera-facing soft puffs, sorted back to front.
// --------------------------------------------------------------------------------------------
class Smoke {
public:
    void update(float dt, const WheelSlide& ws, const drift::CarState& c, float ceiling) {
        const V3 car_vel{static_cast<float>(c.vel.x), 0.0f, static_cast<float>(-c.vel.y)};
        for (std::size_t w = 2; w < 4; ++w) {  // driven (rear) wheels
            spawn_acc_[w] += dt * 28.0f * ws.intensity[w] * ws.intensity[w];
            while (spawn_acc_[w] >= 1.0f) {
                spawn_acc_[w] -= 1.0f;
                if (puffs_.size() >= kMax) puffs_.erase(puffs_.begin());
                Puff p{};
                p.pos = ws.contact[w] + V3{rng_.range(-0.14f, 0.14f), 0.16f, rng_.range(-0.14f, 0.14f)};
                p.vel = car_vel * 0.20f + V3{rng_.range(-0.45f, 0.45f), rng_.range(0.14f, 0.42f),
                                             rng_.range(-0.45f, 0.45f)};
                p.life = rng_.range(1.05f, 1.65f);
                p.size0 = rng_.range(0.24f, 0.38f);
                p.alpha = 0.09f + 0.16f * ws.intensity[w];
                puffs_.push_back(p);
            }
        }
        const float drag = std::exp(-2.0f * dt);
        for (Puff& p : puffs_) {
            p.age += dt;
            p.vel = p.vel * drag + V3{0, 0.08f * dt, 0};
            p.pos += p.vel * dt;
            p.pos.y = std::min(p.pos.y, ceiling - 0.4f);
        }
        puffs_.erase(std::remove_if(puffs_.begin(), puffs_.end(),
                                    [](const Puff& p) { return p.age >= p.life; }),
                     puffs_.end());
    }

    void build(V3 cam_pos, V3 right, V3 up) {
        if (puffs_.empty()) {
            verts_.clear();
            return;
        }
        for (Puff& p : puffs_) {
            const V3 d = p.pos - cam_pos;
            p.dist_sq = gfx::dot(d, d);
        }
        std::sort(puffs_.begin(), puffs_.end(),
                  [](const Puff& a, const Puff& b) { return a.dist_sq > b.dist_sq; });
        verts_.resize(puffs_.size() * 6);
        gfx::Vertex* dst = verts_.data();
        const float m = gfx::mat::Smoke;
        for (const Puff& p : puffs_) {
            const float t = p.age / p.life;
            const float dist = std::sqrt(p.dist_sq);
            const float cam_fade = std::clamp((dist - 1.2f) / 1.8f, 0.0f, 1.0f);
            const float fade = (1.0f - t) * (1.0f - t);
            const float a = p.alpha * std::min(1.0f, t * 7.0f) * fade * cam_fade;
            if (a < 0.003f) continue;
            const float size = p.size0 + 1.15f * std::sqrt(t);
            const V3 r = right * size;
            const V3 u = up * size;
            const V3 c0 = p.pos - r - u, c1 = p.pos + r - u, c2 = p.pos + r + u, c3 = p.pos - r + u;
            dst[0] = {c0.x, c0.y, c0.z, 0, 1, 0, -1, -1, a, m};
            dst[1] = {c1.x, c1.y, c1.z, 0, 1, 0, 1, -1, a, m};
            dst[2] = {c2.x, c2.y, c2.z, 0, 1, 0, 1, 1, a, m};
            dst[3] = dst[0];
            dst[4] = dst[2];
            dst[5] = {c3.x, c3.y, c3.z, 0, 1, 0, -1, 1, a, m};
            dst += 6;
        }
        verts_.resize(static_cast<std::size_t>(dst - verts_.data()));
    }
    void clear() { puffs_.clear(); }
    const std::vector<gfx::Vertex>& vertices() const { return verts_; }

private:
    struct Puff {
        V3 pos, vel;
        float age{0}, life{1.3f}, size0{0.25f}, alpha{0.12f}, dist_sq{0};
    };
    static constexpr std::size_t kMax = 260;
    std::vector<Puff> puffs_;
    std::vector<gfx::Vertex> verts_;
    std::array<float, 4> spawn_acc_{};
    FxRng rng_{};
};

// --------------------------------------------------------------------------------------------
// Exhaust flames: short pops at the twin tips on a high-rpm lift, on overrun and at each limiter
// cut, the visual half of the audio overrun crackle. Kept in car space so they stay on the tips.
// --------------------------------------------------------------------------------------------
class ExhaustFlames {
public:
    void update(float dt, const drift::CarState& c) {
        const float rpm = static_cast<float>(c.engine_rpm);
        const float thr = static_cast<float>(c.throttle);
        if (thr > 0.6f && rpm > 4500.0f) armed_ = true;
        if (thr < 0.08f) {
            if (armed_) {
                burst_ = 0.35f;
                pop(1.0f);
            }
            armed_ = false;
        }
        const bool cut = c.limiter_cut_timer > 0.0;
        if (cut && !was_cut_) pop(0.8f);
        was_cut_ = cut;

        float rate = 0.0f;
        if (thr < 0.08f && rpm > 3200.0f) {
            rate = burst_ > 0.0f ? 16.0f : 2.0f * std::clamp((rpm - 3200.0f) / 3000.0f, 0.0f, 1.0f);
        }
        burst_ = std::max(0.0f, burst_ - dt);
        pop_acc_ += dt * rate;
        while (pop_acc_ >= 1.0f) {
            pop_acc_ -= 1.0f;
            pop(rng_.range(0.45f, 0.9f));
        }
        for (Flame& f : flames_) f.age += dt;
        flames_.erase(std::remove_if(flames_.begin(), flames_.end(),
                                     [](const Flame& f) { return f.age >= f.life; }),
                      flames_.end());
    }

    void build(const M4& body, V3 right, V3 up) {
        if (flames_.empty()) {
            verts_.clear();
            return;
        }
        verts_.resize(flames_.size() * 18);
        gfx::Vertex* dst = verts_.data();
        const float m = gfx::mat::Flame;
        for (const Flame& f : flames_) {
            const float t = f.age / f.life;
            for (const float s : {0.15f, 0.5f, 0.85f}) {
                const V3 p = body.transform_point({f.x - s * f.len, f.y, f.z});
                const float size = (0.035f + 0.075f * s) * (1.0f - 0.4f * t);
                const float heat = f.heat * (1.0f - t) * (1.0f - 0.5f * s);
                const V3 r = right * size;
                const V3 u = up * size;
                const V3 c0 = p - r - u, c1 = p + r - u, c2 = p + r + u, c3 = p - r + u;
                dst[0] = {c0.x, c0.y, c0.z, 0, 1, 0, -1, -1, heat, m};
                dst[1] = {c1.x, c1.y, c1.z, 0, 1, 0, 1, -1, heat, m};
                dst[2] = {c2.x, c2.y, c2.z, 0, 1, 0, 1, 1, heat, m};
                dst[3] = dst[0];
                dst[4] = dst[2];
                dst[5] = {c3.x, c3.y, c3.z, 0, 1, 0, -1, 1, heat, m};
                dst += 6;
            }
        }
    }
    void clear() {
        flames_.clear();
        armed_ = false;
        burst_ = 0.0f;
        pop_acc_ = 0.0f;
    }
    bool active() const { return !flames_.empty(); }
    const std::vector<gfx::Vertex>& vertices() const { return verts_; }

private:
    struct Flame {
        float x{0}, y{0}, z{0}, age{0}, life{0.07f}, len{0.3f}, heat{1};
    };
    void pop(float heat) {
        // One flame per pop from each baked exhaust mouth (both on the right-hand side).
        for (const auto& tip : gfx::kExhaustTips) {
            if (flames_.size() >= kMax) flames_.erase(flames_.begin());
            flames_.push_back({tip[0], tip[1], tip[2], 0.0f, rng_.range(0.05f, 0.09f),
                               rng_.range(0.18f, 0.38f) * heat, heat});
        }
    }
    static constexpr std::size_t kMax = 48;
    std::vector<Flame> flames_;
    std::vector<gfx::Vertex> verts_;
    bool armed_{false};
    bool was_cut_{false};
    float burst_{0.0f};
    float pop_acc_{0.0f};
    FxRng rng_{};
};

// --------------------------------------------------------------------------------------------
// Floor collectibles (rotating neon gold drift beacons) and ramp bank gates (crimson-amber
// locked warning arches vs emerald-cyan open bank gates). Pure Vertex output shared across
// Metal, OpenGL, and headless renderers.
// --------------------------------------------------------------------------------------------
class FloorObjectiveProps {
public:
    void build(const drift::Garage& garage, std::span<const drift::FloorPickup> pickups,
               bool gate_open, float time_s) {
        verts_.clear();
        if (pickups.empty()) return;
        verts_.reserve(pickups.size() * 240 + 256);

        const float base_z = static_cast<float>(garage.base_z);
        const float pulse = 0.78f + 0.22f * std::sin(time_s * 5.0f);

        // 1. Uncollected floor pickups: glowing rotating crystal + ground ring + beacon spire.
        for (std::size_t idx = 0; idx < pickups.size(); ++idx) {
            if (pickups[idx].collected) continue;
            const double px = pickups[idx].pos.x;
            const double py = pickups[idx].pos.y;
            const float phase = time_s * 2.4f + static_cast<float>(idx) * 1.57f;
            const float bob = 0.16f * std::sin(time_s * 3.4f + static_cast<float>(idx) * 1.3f);
            const float cy = base_z + 1.15f + bob;
            const float r_crystal = 0.68f;
            const float h_crystal = 0.92f;
            const float r_col = 1.00f * pulse;
            const float g_col = 0.72f * pulse;
            const float b_col = 0.08f * pulse;

            // Rotating octahedron crystal (8 facets).
            const V3 top = gfx::from_plan(px, py, cy + h_crystal);
            const V3 bot = gfx::from_plan(px, py, cy - h_crystal * 0.72f);
            std::array<V3, 4> eq{};
            for (int k = 0; k < 4; ++k) {
                const float a = phase + static_cast<float>(k) * (3.14159265f * 0.5f);
                eq[static_cast<std::size_t>(k)] = gfx::from_plan(
                    px + static_cast<double>(std::cos(a) * r_crystal),
                    py + static_cast<double>(std::sin(a) * r_crystal), cy);
            }
            for (int k = 0; k < 4; ++k) {
                const V3& a = eq[static_cast<std::size_t>(k)];
                const V3& b = eq[static_cast<std::size_t>((k + 1) & 3)];
                const float shade = (k % 2 == 0) ? 1.0f : 0.78f;
                push_tri(top, a, b, r_col * shade, g_col * shade, b_col * shade, gfx::mat::Emissive);
                push_tri(bot, b, a, r_col * 0.62f, g_col * 0.48f, b_col * 0.55f, gfx::mat::Emissive);
            }

            // Ground beacon ring marking the pickup capture halo.
            constexpr int kSegs = 20;
            const float r_in = 1.55f;
            const float r_out = 1.98f;
            const float gz = base_z + 0.035f;
            for (int s = 0; s < kSegs; ++s) {
                const float a0 = 2.0f * 3.14159265f * static_cast<float>(s) / static_cast<float>(kSegs);
                const float a1 = 2.0f * 3.14159265f * static_cast<float>(s + 1) / static_cast<float>(kSegs);
                const V3 i0 = gfx::from_plan(px + std::cos(a0) * r_in, py + std::sin(a0) * r_in, gz);
                const V3 o0 = gfx::from_plan(px + std::cos(a0) * r_out, py + std::sin(a0) * r_out, gz);
                const V3 o1 = gfx::from_plan(px + std::cos(a1) * r_out, py + std::sin(a1) * r_out, gz);
                const V3 i1 = gfx::from_plan(px + std::cos(a1) * r_in, py + std::sin(a1) * r_in, gz);
                push_quad(i0, o0, o1, i1, r_col * 0.90f, g_col * 0.85f, b_col * 0.70f, gfx::mat::Emissive);
            }

            // Slim vertical light spire so pickups read clearly across pillars and ramps.
            const float sr = 0.075f;
            const float h_top = base_z + std::min(static_cast<float>(garage.ceiling_height) - 0.18f, 2.85f);
            for (int side = 0; side < 2; ++side) {
                const float ang = phase * 0.5f + static_cast<float>(side) * 1.5707963f;
                const double dx = std::cos(ang) * sr;
                const double dy = std::sin(ang) * sr;
                const V3 b0 = gfx::from_plan(px - dx, py - dy, base_z + 0.06f);
                const V3 b1 = gfx::from_plan(px + dx, py + dy, base_z + 0.06f);
                const V3 t1 = gfx::from_plan(px + dx, py + dy, h_top);
                const V3 t0 = gfx::from_plan(px - dx, py - dy, h_top);
                push_quad(b0, b1, t1, t0, 1.00f * pulse, 0.82f * pulse, 0.22f * pulse, gfx::mat::Emissive);
            }
        }

        // 2. Active floor ramp gates: crimson-amber locked warning vs emerald-cyan open bank gate.
        const drift::ParkingTower* tower = garage.parking_tower();
        if (tower == nullptr) return;
        const float gp = 0.74f + 0.26f * std::sin(time_s * (gate_open ? 6.0f : 3.5f));
        const float gr = gate_open ? (0.08f * gp) : (1.00f * gp);
        const float gg = gate_open ? (0.98f * gp) : (0.14f * gp);
        const float gb = gate_open ? (0.64f * gp) : (0.06f * gp);
        const float gate_h = std::min(static_cast<float>(garage.ceiling_height) - 0.15f, 3.05f);

        auto add_gate_for = [&](int ramp_idx, bool is_lower) {
            if (ramp_idx < 0 || static_cast<std::size_t>(ramp_idx) >= tower->ramps.size()) return;
            const drift::Ramp& r = tower->ramps[static_cast<std::size_t>(ramp_idx)];
            const double open_y = is_lower ? r.low_y : r.high_y;
            const double entry_dir =
                is_lower ? (r.high_y > r.low_y ? 1.0 : -1.0) : (r.low_y > r.high_y ? 1.0 : -1.0);
            const double x_l = r.min_x + 0.35;
            const double x_r = r.max_x - 0.35;
            const double cx = 0.5 * (x_l + x_r);

            // Left & right glowing gate pylons.
            for (const double px : {x_l, x_r}) {
                push_box(px, open_y, base_z, base_z + gate_h, 0.22, 0.22, gr, gg, gb, gfx::mat::Emissive);
            }
            // Overhead illuminated gate beam.
            push_box(cx, open_y, base_z + gate_h - 0.26f, base_z + gate_h,
                     0.5 * (x_r - x_l) + 0.22, 0.18, gr, gg, gb, gfx::mat::Emissive);
            // Glowing asphalt threshold bar.
            push_quad(gfx::from_plan(x_l, open_y - 0.24, base_z + 0.032f),
                      gfx::from_plan(x_r, open_y - 0.24, base_z + 0.032f),
                      gfx::from_plan(x_r, open_y + 0.24, base_z + 0.032f),
                      gfx::from_plan(x_l, open_y + 0.24, base_z + 0.032f),
                      gr, gg, gb, gfx::mat::Emissive);

            if (!gate_open) {
                // Visual warning laser bar at bumper height (non-colliding; signals -50% early penalty).
                push_box(cx, open_y, base_z + 0.88f, base_z + 1.08f,
                         0.5 * (x_r - x_l), 0.07, gr, gg, gb, gfx::mat::Emissive);
            } else {
                // Animated emerald-cyan approach chevrons drawing the driver into the bank gate.
                const float scroll = std::fmod(time_s * 3.0f, 3.0f);
                for (int c = 0; c < 3; ++c) {
                    const double d_ahead = 2.0 + static_cast<double>(c) * 3.0 - static_cast<double>(scroll);
                    if (d_ahead < 0.6 || d_ahead > 9.5) continue;
                    const double tip_y = open_y - entry_dir * d_ahead;
                    const double tail_y = tip_y - entry_dir * 1.4;
                    const float zc = base_z + 0.036f;
                    const double hw = 2.2;
                    const double w = 0.36;
                    push_quad(gfx::from_plan(cx, tip_y, zc),
                              gfx::from_plan(cx - hw, tail_y, zc),
                              gfx::from_plan(cx - hw, tail_y - entry_dir * w, zc),
                              gfx::from_plan(cx, tip_y - entry_dir * w, zc),
                              gr, gg, gb, gfx::mat::Emissive);
                    push_quad(gfx::from_plan(cx, tip_y, zc),
                              gfx::from_plan(cx, tip_y - entry_dir * w, zc),
                              gfx::from_plan(cx + hw, tail_y - entry_dir * w, zc),
                              gfx::from_plan(cx + hw, tail_y, zc),
                              gr, gg, gb, gfx::mat::Emissive);
                }
            }
        };
        add_gate_for(tower->up_ramp_for_floor(garage.floor_index), true);
        add_gate_for(tower->down_ramp_for_floor(garage.floor_index), false);
    }

    void clear() { verts_.clear(); }
    const std::vector<gfx::Vertex>& vertices() const noexcept { return verts_; }

private:
    void push_tri(V3 a, V3 b, V3 c, float r, float g, float bl, float m) {
        const V3 n = gfx::normalize(gfx::cross(b - a, c - a));
        verts_.push_back({a.x, a.y, a.z, n.x, n.y, n.z, r, g, bl, m});
        verts_.push_back({b.x, b.y, b.z, n.x, n.y, n.z, r, g, bl, m});
        verts_.push_back({c.x, c.y, c.z, n.x, n.y, n.z, r, g, bl, m});
    }
    void push_quad(V3 a, V3 b, V3 c, V3 d, float r, float g, float bl, float m) {
        push_tri(a, b, c, r, g, bl, m);
        push_tri(a, c, d, r, g, bl, m);
    }
    void push_box(double cx, double cy, float z0, float z1, double hx, double hy,
                  float r, float g, float bl, float m) {
        const V3 b0 = gfx::from_plan(cx - hx, cy - hy, z0);
        const V3 b1 = gfx::from_plan(cx + hx, cy - hy, z0);
        const V3 b2 = gfx::from_plan(cx + hx, cy + hy, z0);
        const V3 b3 = gfx::from_plan(cx - hx, cy + hy, z0);
        const V3 t0 = gfx::from_plan(cx - hx, cy - hy, z1);
        const V3 t1 = gfx::from_plan(cx + hx, cy - hy, z1);
        const V3 t2 = gfx::from_plan(cx + hx, cy + hy, z1);
        const V3 t3 = gfx::from_plan(cx - hx, cy + hy, z1);
        push_quad(b0, b1, t1, t0, r, g, bl, m);
        push_quad(b1, b2, t2, t1, r, g, bl, m);
        push_quad(b2, b3, t3, t2, r, g, bl, m);
        push_quad(b3, b0, t0, t3, r, g, bl, m);
        push_quad(t0, t1, t2, t3, r, g, bl, m);
        push_quad(b3, b2, b1, b0, r, g, bl, m);
    }

    std::vector<gfx::Vertex> verts_;
};

}  // namespace fx
