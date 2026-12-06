// main.cpp — RX-7 Tokyo garage drift: SDL2 window/input/audio + Metal (metal-cpp) rendering,
// fixed 240 Hz physics with clamped frame deltas and interpolated rendering.
#define SDL_MAIN_HANDLED
#include <SDL.h>
#include <SDL_metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <Foundation/Foundation.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include "audio.hpp"
#include "drift/simulation.hpp"
#include "drift/timestep.hpp"
#include "hud.hpp"
#include "mathx.hpp"
#include "meshgen.hpp"
#include "renderer.hpp"

namespace {

using gfx::M4;
using gfx::V3;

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

float frand_hash(float x) {
    const float s = std::sin(x * 12.9898f) * 43758.5453f;
    return s - std::floor(s);
}

// --------------------------------------------------------------------------------------------
// Per-wheel sliding analysis shared by skids, smoke and screech.
// --------------------------------------------------------------------------------------------
struct WheelSlide {
    std::array<float, 4> intensity{};  ///< 0..1
    std::array<V3, 4> contact{};       ///< render-space contact points
    float screech{0.0f};
    float pitch{0.5f};
};

WheelSlide analyse_slide(const drift::CarState& c, const drift::VehicleParams& p) {
    WheelSlide out{};
    const drift::Vec2 vl = drift::local_velocity(c);
    float rear = 0.0f;
    float front = 0.0f;
    for (std::size_t w = 0; w < 4; ++w) {
        const drift::Vec2 r = p.wheel_offset(w);
        drift::Vec2 vw = vl + drift::cross(c.yaw_rate, r);
        if (w < 2) {
            const double fs = (std::abs(c.front_steer[0]) > 1e-9 || std::abs(c.front_steer[1]) > 1e-9)
                                  ? c.front_steer[w]
                                  : c.steer_angle;
            vw = drift::rotate(vw, -fs);
        }
        const double slide = std::hypot(c.wheel_omega[w] * p.wheel_radius - vw.x, vw.y);
        // Combined slip grows monotonically past peak grip (1.0), unlike utilization which falls
        // toward sliding_ratio, so deep slides keep proportional smoke, skids, and screech.
        const float comb = static_cast<float>(c.combined_slip[w]);
        const float k = std::clamp((comb - 1.05f) / 1.25f, 0.0f, 1.0f) *
                        std::clamp(static_cast<float>(slide - 1.5) / 5.5f, 0.0f, 1.0f);
        out.intensity[w] = k;
        const drift::Vec2 wp = c.pos + drift::rotate(r, c.yaw);
        out.contact[w] = gfx::from_plan(wp.x, wp.y, 0.0f);
        if (w < 2) front = std::max(front, k); else rear = std::max(rear, k);
    }
    out.screech = std::max(rear, 0.75f * front);
    out.pitch = std::clamp(static_cast<float>(drift::length(c.vel)) / 30.0f, 0.0f, 1.0f);
    return out;
}

// --------------------------------------------------------------------------------------------
// Skid marks: persistent ring buffer of quads laid at the contact patches.
// --------------------------------------------------------------------------------------------
class SkidMarks {
public:
    void update(const WheelSlide& ws) {
        for (std::size_t w = 0; w < 4; ++w) {
            const float k = ws.intensity[w];
            const V3 p{ws.contact[w].x, 0.013f, ws.contact[w].z};
            if (k > 0.10f) {
                if (!active_[w]) {
                    active_[w] = true;
                    last_[w] = p;
                } else if (gfx::length(p - last_[w]) > 0.18f) {
                    add(last_[w], p, 0.55f * k + 0.15f);
                    last_[w] = p;
                }
            } else if (k < 0.05f) {
                active_[w] = false;
            }
        }
    }
    void reset_tracking() { active_.fill(false); }
    const std::vector<gfx::Vertex>& vertices() const { return verts_; }

private:
    static constexpr std::size_t kMaxSegments = 3000;
    void add(V3 a, V3 b, float alpha) {
        const V3 d = gfx::normalize(b - a);
        const V3 side = gfx::cross(d, V3{0, 1, 0}) * 0.11f;
        const V3 n{0, 1, 0};
        const float m = gfx::mat::Skid;
        const gfx::Vertex q[6] = {
            {a.x - side.x, a.y, a.z - side.z, n.x, n.y, n.z, -1, 0, alpha, m},
            {a.x + side.x, a.y, a.z + side.z, n.x, n.y, n.z, 1, 0, alpha, m},
            {b.x + side.x, b.y, b.z + side.z, n.x, n.y, n.z, 1, 0, alpha, m},
            {a.x - side.x, a.y, a.z - side.z, n.x, n.y, n.z, -1, 0, alpha, m},
            {b.x + side.x, b.y, b.z + side.z, n.x, n.y, n.z, 1, 0, alpha, m},
            {b.x - side.x, b.y, b.z - side.z, n.x, n.y, n.z, -1, 0, alpha, m},
        };
        if (verts_.size() < kMaxSegments * 6) {
            verts_.insert(verts_.end(), q, q + 6);
        } else {
            std::copy(q, q + 6, verts_.begin() + static_cast<std::ptrdiff_t>(head_ * 6));
            head_ = (head_ + 1) % kMaxSegments;
        }
    }
    std::vector<gfx::Vertex> verts_;
    std::size_t head_{0};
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
        verts_.clear();
        std::sort(puffs_.begin(), puffs_.end(), [&](const Puff& a, const Puff& b) {
            return gfx::length(a.pos - cam_pos) > gfx::length(b.pos - cam_pos);
        });
        for (const Puff& p : puffs_) {
            const float t = p.age / p.life;
            const float size = p.size0 + 1.15f * std::sqrt(t);
            const float dist = gfx::length(p.pos - cam_pos);
            const float cam_fade = std::clamp((dist - 1.2f) / 1.8f, 0.0f, 1.0f);
            const float fade = (1.0f - t) * (1.0f - t);
            const float a = p.alpha * std::min(1.0f, t * 7.0f) * fade * cam_fade;
            if (a < 0.003f) continue;
            const V3 r = right * size;
            const V3 u = up * size;
            const V3 c0 = p.pos - r - u, c1 = p.pos + r - u, c2 = p.pos + r + u, c3 = p.pos - r + u;
            const float m = gfx::mat::Smoke;
            const gfx::Vertex q[6] = {
                {c0.x, c0.y, c0.z, 0, 1, 0, -1, -1, a, m}, {c1.x, c1.y, c1.z, 0, 1, 0, 1, -1, a, m},
                {c2.x, c2.y, c2.z, 0, 1, 0, 1, 1, a, m},   {c0.x, c0.y, c0.z, 0, 1, 0, -1, -1, a, m},
                {c2.x, c2.y, c2.z, 0, 1, 0, 1, 1, a, m},   {c3.x, c3.y, c3.z, 0, 1, 0, -1, 1, a, m},
            };
            verts_.insert(verts_.end(), q, q + 6);
        }
    }
    void clear() { puffs_.clear(); }
    const std::vector<gfx::Vertex>& vertices() const { return verts_; }

private:
    struct Puff {
        V3 pos, vel;
        float age{0}, life{1.3f}, size0{0.25f}, alpha{0.12f};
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
        verts_.clear();
        for (const Flame& f : flames_) {
            const float t = f.age / f.life;
            for (const float s : {0.15f, 0.5f, 0.85f}) {
                const float tip_x = gfx::overhang_x((f.z < 0.48f) ? -2.082f : -2.068f);
                const V3 p = body.transform_point({tip_x - s * f.len, 0.228f, f.z});
                const float size = (0.035f + 0.075f * s) * (1.0f - 0.4f * t);
                const float heat = f.heat * (1.0f - t) * (1.0f - 0.5f * s);
                const V3 r = right * size;
                const V3 u = up * size;
                const V3 c0 = p - r - u, c1 = p + r - u, c2 = p + r + u, c3 = p - r + u;
                const float m = gfx::mat::Flame;
                const gfx::Vertex q[6] = {
                    {c0.x, c0.y, c0.z, 0, 1, 0, -1, -1, heat, m},
                    {c1.x, c1.y, c1.z, 0, 1, 0, 1, -1, heat, m},
                    {c2.x, c2.y, c2.z, 0, 1, 0, 1, 1, heat, m},
                    {c0.x, c0.y, c0.z, 0, 1, 0, -1, -1, heat, m},
                    {c2.x, c2.y, c2.z, 0, 1, 0, 1, 1, heat, m},
                    {c3.x, c3.y, c3.z, 0, 1, 0, -1, 1, heat, m},
                };
                verts_.insert(verts_.end(), q, q + 6);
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
        float z{0}, age{0}, life{0.07f}, len{0.3f}, heat{1};
    };
    void pop(float heat) {
        for (const float tz : {0.44f, 0.54f}) {  // twin tips, meshgen.cpp rear exhaust
            if (flames_.size() >= kMax) flames_.erase(flames_.begin());
            flames_.push_back({tz, 0.0f, rng_.range(0.05f, 0.09f), rng_.range(0.18f, 0.38f) * heat,
                               heat});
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
// Camera rig: chase (follows travel direction so drift angle reads), bonnet, and TV cameras.
// Constrained under the beams, inside the walls and out of pillars.
// --------------------------------------------------------------------------------------------
class CameraRig {
public:
    enum Mode { Chase = 0, Bonnet = 1, Tv = 2, ModeCount = 3 };

    void cycle() { mode_ = static_cast<Mode>((mode_ + 1) % ModeCount); snap_ = true; }
    void snap() { snap_ = true; }
    const char* name() const {
        switch (mode_) {
            case Chase: return "CHASE";
            case Bonnet: return "BONNET";
            case Tv: return "TV";
            default: return "?";
        }
    }
    void add_shake(float s) { shake_ = std::min(1.0f, shake_ + s); }

    void update(float dt, const drift::CarState& c, const drift::Garage& g) {
        const V3 car = gfx::from_plan(c.pos.x, c.pos.y, 0.0f);
        const V3 fwd{static_cast<float>(std::cos(c.yaw)), 0.0f, static_cast<float>(-std::sin(c.yaw))};
        const float speed = static_cast<float>(drift::length(c.vel));
        V3 travel = fwd;
        if (speed > 2.0f) {
            travel = gfx::normalize(V3{static_cast<float>(c.vel.x), 0.0f, static_cast<float>(-c.vel.y)});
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
                desired_pos = car - dir * 6.0f + V3{0, 2.0f, 0};
                desired_look = car + fwd * 1.2f + V3{0, 0.8f, 0};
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
                // Nearest of a ring of fixed security-camera spots, with hysteresis.
                static const std::array<V3, 10> spots{{{-38, 2.5f, 22}, {-12, 2.5f, 22}, {12, 2.5f, 22},
                                                       {38, 2.5f, 22}, {38, 2.5f, -22}, {12, 2.5f, -22},
                                                       {-12, 2.5f, -22}, {-38, 2.5f, -22}, {0, 2.5f, 7},
                                                       {0, 2.5f, -7}}};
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
        constrain(g);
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
    float fov() const { return mode_ == Bonnet ? fov_ + 0.12f : fov_; }

private:
    void constrain(const drift::Garage& g) {
        pos_.y = std::clamp(pos_.y, 0.45f, 2.6f);  // under the 2.75 m beams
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
};

// --------------------------------------------------------------------------------------------
// Input
// --------------------------------------------------------------------------------------------
struct PadState {
    SDL_GameController* pad{nullptr};
};

float deadzone(float v, float dz) {
    if (std::abs(v) < dz) return 0.0f;
    return (v - std::copysign(dz, v)) / (1.0f - dz);
}

drift::ControlInput sample_input(const PadState& pad) {
    const Uint8* k = SDL_GetKeyboardState(nullptr);
    drift::ControlInput in{};
    in.throttle = (k[SDL_SCANCODE_W] || k[SDL_SCANCODE_UP]) ? 1.0 : 0.0;
    in.brake = (k[SDL_SCANCODE_S] || k[SDL_SCANCODE_DOWN]) ? 1.0 : 0.0;
    const double left = (k[SDL_SCANCODE_A] || k[SDL_SCANCODE_LEFT]) ? 1.0 : 0.0;
    const double right = (k[SDL_SCANCODE_D] || k[SDL_SCANCODE_RIGHT]) ? 1.0 : 0.0;
    in.steer = left - right;
    in.handbrake = k[SDL_SCANCODE_SPACE] ? 1.0 : 0.0;
    in.clutch = (k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT]) ? 1.0 : 0.0;
    if (pad.pad != nullptr) {
        auto axis = [&](SDL_GameControllerAxis a) {
            return static_cast<float>(SDL_GameControllerGetAxis(pad.pad, a)) / 32767.0f;
        };
        const float sx = deadzone(axis(SDL_CONTROLLER_AXIS_LEFTX), 0.12f);
        if (std::abs(sx) > 0.0f) {
            in.steer = std::clamp(-static_cast<double>(sx), -1.0, 1.0);
            in.analog_steer = true;
        }
        in.throttle = std::max(in.throttle, static_cast<double>(deadzone(axis(SDL_CONTROLLER_AXIS_TRIGGERRIGHT), 0.05f)));
        in.brake = std::max(in.brake, static_cast<double>(deadzone(axis(SDL_CONTROLLER_AXIS_TRIGGERLEFT), 0.05f)));
        if (SDL_GameControllerGetButton(pad.pad, SDL_CONTROLLER_BUTTON_A) != 0) in.handbrake = 1.0;
        if (SDL_GameControllerGetButton(pad.pad, SDL_CONTROLLER_BUTTON_X) != 0) in.clutch = 1.0;
    }
    return in;
}

void copy_matrix(float dst[16], const M4& m) { std::memcpy(dst, m.m, sizeof(float) * 16); }

struct PaintPreset {
    const char* name;
    float r, g, b;
    float metallic;
};

constexpr std::array<PaintPreset, 5> kFactoryPaints{{
    {"VINTAGE RED", 0.52f, 0.024f, 0.020f, 0.16f},
    {"COMP YELLOW", 0.82f, 0.56f, 0.015f, 0.26f},
    {"INNOCENT BLUE", 0.022f, 0.145f, 0.52f, 0.34f},
    {"CHASTE WHITE", 0.76f, 0.77f, 0.75f, 0.06f},
    {"BRILLIANT BLK", 0.018f, 0.020f, 0.024f, 0.12f},
}};

M4 car_ground_matrix(const drift::CarState& car) {
    return gfx::translate(gfx::from_plan(car.pos.x, car.pos.y, 0.0f)) *
           gfx::rotate_y(static_cast<float>(car.yaw));
}

// Ground frame plus the cosmetic pitch and roll the body shell is drawn with.
M4 car_body_matrix(const drift::CarState& car) {
    const float pitch = std::clamp(static_cast<float>(car.accel_long) * 0.0045f, -0.05f, 0.05f);
    const float roll = std::clamp(static_cast<float>(car.accel_lat) * 0.0065f, -0.07f, 0.07f);
    return car_ground_matrix(car) * gfx::translate({0, 0.45f, 0}) * gfx::rotate_x(roll) *
           gfx::rotate_z(pitch) * gfx::translate({0, -0.45f, 0});
}

gfx::RenderFrame populate_render_frame(const drift::Garage& garage, const drift::VehicleParams& vp,
                                       const drift::CarState& car, V3 eye, V3 look, float fov,
                                       std::uint32_t dw, std::uint32_t dh, float time_s,
                                       float headlight_open, std::size_t paint_index,
                                       const std::vector<gfx::Vertex>* skids,
                                       const std::vector<gfx::Vertex>* smoke,
                                       const gfx::HudBatch* hud) {
    gfx::RenderFrame rf{};
    const float aspect = static_cast<float>(dw) / static_cast<float>(dh);
    const M4 viewm = gfx::look_at(eye, look, {0, 1, 0});
    const M4 proj = gfx::perspective_reverse_z(fov, aspect, 0.05f);
    copy_matrix(rf.frame.view_proj, proj * viewm);
    rf.frame.camera_pos[0] = eye.x;
    rf.frame.camera_pos[1] = eye.y;
    rf.frame.camera_pos[2] = eye.z;
    rf.frame.camera_pos[3] = time_s;
    rf.frame.fog[0] = 0.014f;
    rf.frame.fog[1] = 0.018f;
    rf.frame.fog[2] = 0.024f;
    rf.frame.fog[3] = 0.014f;

    const V3 car_pos = gfx::from_plan(car.pos.x, car.pos.y, 0.0f);
    const float yaw = static_cast<float>(car.yaw);
    const V3 fwd{std::cos(yaw), 0.0f, -std::sin(yaw)};
    const V3 nose = car_pos + fwd * gfx::overhang_x(2.1f) + V3{0, 0.62f, 0};
    rf.frame.head_pos[0] = nose.x;
    rf.frame.head_pos[1] = nose.y;
    rf.frame.head_pos[2] = nose.z;
    rf.frame.head_pos[3] = std::clamp(headlight_open, 0.0f, 1.0f);
    const V3 hd = gfx::normalize(fwd + V3{0, -0.13f, 0});
    rf.frame.head_dir[0] = hd.x;
    rf.frame.head_dir[1] = hd.y;
    rf.frame.head_dir[2] = hd.z;
    // Nose-to-tail distance for the brake-light glow.
    rf.frame.head_dir[3] = gfx::overhang_x(2.1f) - gfx::overhang_x(-2.15f);

    // Flickering tube (fixture 13): mostly on, with nervous dropouts.
    float flicker = 1.0f;
    if (time_s * 0.23f - std::floor(time_s * 0.23f) < 0.2f) {
        flicker = frand_hash(std::floor(time_s * 18.0f)) > 0.45f ? 1.0f : 0.07f;
    }
    const auto& lights = garage.lights;
    const V3 focus = gfx::lerp(eye, car_pos, 0.5f);
    std::vector<std::pair<float, std::size_t>> order;
    order.reserve(lights.size());
    for (std::size_t i = 0; i < lights.size(); ++i) {
        const V3 lp = gfx::from_plan(lights[i].x, lights[i].y, 2.70f);
        order.emplace_back(gfx::length(lp - focus), i);
    }
    std::sort(order.begin(), order.end());
    const std::size_t count = std::min<std::size_t>(order.size(), gfx::kMaxLights);
    for (std::size_t n = 0; n < count; ++n) {
        const std::size_t i = order[n].second;
        const V3 lp = gfx::from_plan(lights[i].x, lights[i].y, 2.70f);
        rf.frame.lights[n][0] = lp.x;
        rf.frame.lights[n][1] = lp.y;
        rf.frame.lights[n][2] = lp.z;
        // JIS Z 9110 contrast: brighter over main drive lanes (+/-9.25) than outer stalls (+/-19.0).
        const float lane_intensity = std::abs(lights[i].y) < 12.0 ? 27.0f : 19.0f;
        rf.frame.lights[n][3] = lane_intensity * (i == 13 ? flicker : 1.0f);
    }
    rf.frame.params[0] = static_cast<float>(count);
    rf.frame.params[1] = static_cast<float>(std::clamp(car.brake, 0.0, 1.0));
    rf.frame.params[2] = flicker;
    rf.frame.params[3] = 1.18f;
    rf.frame.extra[0] = car.gear < 0 ? 1.0f : 0.0f;
    const PaintPreset& pp = kFactoryPaints[paint_index % kFactoryPaints.size()];
    rf.frame.paint_color[0] = pp.r;
    rf.frame.paint_color[1] = pp.g;
    rf.frame.paint_color[2] = pp.b;
    rf.frame.paint_color[3] = pp.metallic;

    rf.car_ground = car_ground_matrix(car);
    rf.car_body = car_body_matrix(car);
    // Articulated pop-up headlight pods hinged flush on the sloping front fenders.
    const float pod_angle = std::clamp(headlight_open, 0.0f, 1.0f) * gfx::kHeadlightOpenRad;
    rf.headlight_pods[0] =
        rf.car_body *
        gfx::translate({gfx::kHeadlightHingeX, gfx::kHeadlightHingeY, -gfx::kHeadlightHingeZ}) *
        gfx::rotate_z(pod_angle);
    rf.headlight_pods[1] =
        rf.car_body *
        gfx::translate({gfx::kHeadlightHingeX, gfx::kHeadlightHingeY, gfx::kHeadlightHingeZ}) *
        gfx::rotate_z(pod_angle);
    for (std::size_t w = 0; w < 4; ++w) {
        const drift::Vec2 o = vp.wheel_offset(w);
        const V3 wp{static_cast<float>(o.x), static_cast<float>(vp.wheel_radius),
                    static_cast<float>(-o.y)};
        const double fs = (std::abs(car.front_steer[0]) > 1e-9 || std::abs(car.front_steer[1]) > 1e-9)
                              ? car.front_steer[w]
                              : car.steer_angle;
        const float steer = w < 2 ? static_cast<float>(fs) : 0.0f;
        const M4 hub = rf.car_ground * gfx::translate(wp) * gfx::rotate_y(steer);
        rf.calipers[w] = hub;
        rf.wheels[w] = hub * gfx::rotate_z(-static_cast<float>(car.wheel_angle[w]));
    }
    rf.skids = skids;
    rf.smoke = smoke;
    rf.hud = hud;
    return rf;
}

void fill_telemetry(gfx::HudState& hs, const drift::CarState& car) {
    for (std::size_t i = 0; i < drift::kWheelCount; ++i) {
        hs.wheels[i] = {car.load[i], car.utilization[i], car.combined_slip[i], car.slip_angle[i]};
    }
    hs.diff_lock_nm = car.diff_lock_nm;
    hs.steer_angle = car.steer_angle;
    hs.yaw_rate = car.yaw_rate;
    hs.forward_speed = car.vel.x * std::cos(car.yaw) + car.vel.y * std::sin(car.yaw);
}

int run_headless_capture(const std::string& out_dir) {
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create capture directory '%s': %s\n", out_dir.c_str(),
                     ec.message().c_str());
        return 1;
    }

    drift::Simulation sim;
    gfx::Renderer renderer;
    std::string err;
    {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        const bool ok = renderer.init_offscreen(sim.garage(), sim.params(), err);
        pool->release();
        if (!ok) {
            std::fprintf(stderr, "offscreen renderer init failed: %s\n", err.c_str());
            return 1;
        }
    }

    int captured = 0;
    auto capture = [&](const std::string& name, std::uint32_t w, std::uint32_t h,
                       const drift::CarState& car, V3 eye, V3 look, float fov, float headlight_open,
                       std::size_t paint_idx, float time_s, const std::vector<gfx::Vertex>* skids,
                       const std::vector<gfx::Vertex>* smoke, const gfx::HudBatch* hud) -> bool {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        const gfx::RenderFrame rf = populate_render_frame(sim.garage(), sim.params(), car, eye,
                                                          look, fov, w, h, time_s, headlight_open,
                                                          paint_idx, skids, smoke, hud);
        const bool ok = renderer.render_to_ppm(rf, w, h, out_dir + "/" + name, err);
        pool->release();
        if (!ok) {
            std::fprintf(stderr, "capture '%s' failed: %s\n", name.c_str(), err.c_str());
        } else {
            ++captured;
        }
        return ok;
    };

    const drift::CarState spawn_car = sim.state();
    const V3 sp = gfx::from_plan(spawn_car.pos.x, spawn_car.pos.y, 0.0f);
    gfx::HudBatch hud;
    gfx::HudState hs{};
    hs.rpm = spawn_car.engine_rpm;
    hs.boost = spawn_car.boost;
    hs.redline = sim.params().engine.redline_rpm;
    hs.gear = spawn_car.gear;
    hs.fps = 120.0;
    hs.physics_hz = static_cast<int>(drift::Simulation::kHz);
    hs.camera_name = "CHASE";
    hs.paint_name = kFactoryPaints[0].name;
    hs.diff_name = drift::diff_name(sim.params().diff.type);
    hs.engine_map_name = drift::engine_map_name(sim.params().engine.map);
    gfx::build_hud(hud, hs, 1280, 720);

    bool ok = true;
    ok = ok && capture("01_chase_spawn.ppm", 1280, 720, spawn_car, sp + V3{-6.0f, 2.0f, 0.0f},
                       sp + V3{1.2f, 0.8f, 0.0f}, 1.08f, 1.0f, 0, 1.5f, nullptr, nullptr, &hud);

    drift::CarState hero = drift::make_rest_state(sim.params(), {-12.0, -9.25}, 0.0);
    hero.steer_angle = 0.35;
    hero.front_steer = {0.35, 0.35};
    hero.brake = 1.0;
    drift::CarState hero_straight = drift::make_rest_state(sim.params(), {-12.0, -9.25}, 0.0);
    const V3 hp = gfx::from_plan(hero.pos.x, hero.pos.y, 0.0f);

    // Rear angles (right 3/4, straight, left 3/4, elevated top-3/4, tail/wing macro).
    ok = ok && capture("02_car_rear34_brake.ppm", 1280, 720, hero, hp + V3{-4.4f, 1.45f, 2.5f},
                       hp + V3{0.0f, 0.62f, 0.0f}, 0.85f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    drift::CarState rear_brk = hero_straight;
    rear_brk.brake = 1.0;
    ok = ok && capture("02b_car_rear_straight.ppm", 1280, 720, rear_brk, hp + V3{-4.6f, 1.12f, 0.0f},
                       hp + V3{0.0f, 0.58f, 0.0f}, 0.72f, 0.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("02c_car_rear34_left.ppm", 1280, 720, hero_straight,
                       hp + V3{-4.1f, 1.05f, -2.5f}, hp + V3{-0.2f, 0.58f, 0.0f}, 0.82f, 0.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("02d_car_rear_top34.ppm", 1280, 720, hero_straight,
                       hp + V3{-3.1f, 2.20f, -2.9f}, hp + V3{-0.2f, 0.68f, 0.0f}, 0.78f, 0.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("02e_rear_tail_wing_closeup.ppm", 1280, 720, hero_straight,
                       hp + V3{-3.45f, 1.05f, 1.35f}, hp + V3{-1.82f, 0.66f, 0.25f}, 0.68f, 0.0f,
                       0, 1.5f, nullptr, nullptr, nullptr);

    // Front angles (right 3/4 open & closed, straight closed & open, low left 3/4, macros).
    hero.brake = 0.0;
    ok = ok && capture("03_car_front34_lights.ppm", 1280, 720, hero, hp + V3{4.4f, 1.35f, 2.4f},
                       hp + V3{0.2f, 0.58f, 0.0f}, 0.85f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("03b_car_front34_closed.ppm", 1280, 720, hero, hp + V3{4.4f, 1.35f, 2.4f},
                       hp + V3{0.2f, 0.58f, 0.0f}, 0.85f, 0.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("03c_car_front_straight.ppm", 1280, 720, hero_straight,
                       hp + V3{4.5f, 0.98f, 0.0f}, hp + V3{0.0f, 0.55f, 0.0f}, 0.72f, 0.0f, 0, 1.5f,
                       nullptr, nullptr, nullptr);
    ok = ok && capture("03d_car_front_straight_open.ppm", 1280, 720, hero_straight,
                       hp + V3{4.5f, 0.98f, 0.0f}, hp + V3{0.0f, 0.55f, 0.0f}, 0.72f, 1.0f, 0, 1.5f,
                       nullptr, nullptr, nullptr);
    ok = ok && capture("03e_car_front34_low_left.ppm", 1280, 720, hero_straight,
                       hp + V3{4.1f, 1.02f, -2.45f}, hp + V3{0.25f, 0.56f, 0.0f}, 0.82f, 0.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("03f_front_popup_open_closeup.ppm", 1280, 720, hero_straight,
                       hp + V3{3.05f, 0.92f, 1.15f}, hp + V3{1.76f, 0.56f, 0.42f}, 0.68f, 1.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("03g_front_popup_closed_closeup.ppm", 1280, 720, hero_straight,
                       hp + V3{3.10f, 0.96f, 1.15f}, hp + V3{1.78f, 0.52f, 0.36f}, 0.68f, 0.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);

    // Side profiles (right open, left closed), elevated front top-3/4, overhead plan, cabin macro.
    ok = ok && capture("04_car_side.ppm", 1280, 720, hero_straight, hp + V3{0.0f, 0.95f, 4.7f},
                       hp + V3{0.0f, 0.62f, 0.0f}, 0.72f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("04b_car_top34.ppm", 1280, 720, hero_straight, hp + V3{3.2f, 2.25f, 3.1f},
                       hp + V3{-0.1f, 0.75f, 0.0f}, 0.78f, 0.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("04c_car_side_left.ppm", 1280, 720, hero_straight,
                       hp + V3{0.0f, 0.95f, -4.7f}, hp + V3{0.0f, 0.62f, 0.0f}, 0.72f, 0.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("04d_car_top_plan.ppm", 1280, 720, hero_straight,
                       hp + V3{0.05f, 2.66f, 0.85f}, hp + V3{0.0f, 0.55f, 0.0f}, 1.30f, 0.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("04e_greenhouse_cabin_closeup.ppm", 1280, 720, hero_straight,
                       hp + V3{0.95f, 1.18f, 2.15f}, hp + V3{-0.45f, 0.86f, 0.15f}, 0.68f, 0.0f, 0,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("05_garage_wide_west.ppm", 1280, 720, hero, {-14.0f, 1.85f, 13.5f},
                       {-42.0f, 1.25f, 2.0f}, 1.12f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("06_garage_wide_east.ppm", 1280, 720, hero, {-26.0f, 1.95f, 18.0f},
                       {10.0f, 1.15f, 6.0f}, 1.12f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("07_wheel_arch_closeup.ppm", 1280, 720, hero, hp + V3{1.55f, 0.52f, 2.05f},
                       hp + V3{1.05f, 0.42f, 0.65f}, 0.75f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("08_bonnet_cam.ppm", 1280, 720, hero, hp + V3{0.35f, 1.12f, 0.0f},
                       hp + V3{12.0f, 0.85f, 0.0f}, 1.20f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);

    // Competition Yellow Mica showcase + Reverse gear narrow portrait HUD check.
    ok = ok && capture("10_paint_yellow.ppm", 1280, 720, hero, hp + V3{4.4f, 1.35f, 2.4f},
                       hp + V3{0.2f, 0.58f, 0.0f}, 0.85f, 1.0f, 1, 1.5f, nullptr, nullptr, nullptr);
    drift::CarState rev_car = hero;
    rev_car.gear = -1;
    gfx::HudBatch hud_narrow;
    gfx::HudState hsn = hs;
    hsn.gear = -1;
    hsn.paint_name = kFactoryPaints[2].name;
    gfx::build_hud(hud_narrow, hsn, 560, 900);
    ok = ok && capture("11_reverse_blue_narrow.ppm", 560, 900, rev_car, hp + V3{-4.8f, 1.55f, 2.2f},
                       hp + V3{0.0f, 0.62f, 0.0f}, 0.95f, 1.0f, 2, 1.5f, nullptr, nullptr,
                       &hud_narrow);

    // Chaste White at full 0.64 rad steering lock, Brilliant Black from TV security camera,
    // and 400x300 tiny viewport HUD stress check (all 5 factory paints exercised).
    drift::CarState full_lock = hero;
    full_lock.steer_angle = sim.params().max_steer;
    full_lock.front_steer = {sim.params().max_steer, sim.params().max_steer};
    ok = ok && capture("12_paint_white_full_lock.ppm", 1280, 720, full_lock,
                       hp + V3{3.6f, 0.95f, 2.3f}, hp + V3{0.55f, 0.48f, 0.1f}, 0.82f, 0.5f, 3,
                       1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("13_paint_black_tv_cam.ppm", 1280, 720, hero, {-12.0f, 2.5f, 22.0f},
                       hp + V3{0.0f, 0.6f, 0.0f}, 1.08f, 1.0f, 4, 1.5f, nullptr, nullptr, nullptr);
    gfx::HudBatch hud_tiny;
    gfx::HudState hst = hs;
    hst.muted = true;
    hst.controller = true;
    hst.paint_name = kFactoryPaints[4].name;
    gfx::build_hud(hud_tiny, hst, 400, 300);
    ok = ok && capture("14_hud_tiny_400x300.ppm", 400, 300, hero, hp + V3{-5.5f, 1.85f, 0.0f},
                       hp + V3{1.2f, 0.75f, 0.0f}, 1.08f, 1.0f, 4, 1.5f, nullptr, nullptr,
                       &hud_tiny);

    // Scripted drift with real skids and tire smoke.
    SkidMarks dskids;
    Smoke dsmoke;
    const float ceil_h = static_cast<float>(sim.garage().ceiling_height);
    for (int step = 0; step < 240 * 3; ++step) {
        drift::ControlInput in{};
        if (step < 420) {
            in.throttle = 1.0;
        } else if (step < 540) {
            in.throttle = 1.0;
            in.steer = 0.85;
            in.handbrake = step < 455 ? 1.0 : 0.0;
        } else {
            in.throttle = 0.85;
            in.steer = -0.35;
        }
        sim.step(in);
        if (step % 4 == 0) {
            const WheelSlide ws = analyse_slide(sim.state(), sim.params());
            dskids.update(ws);
            dsmoke.update(4.0f / static_cast<float>(drift::Simulation::kHz), ws, sim.state(),
                          ceil_h);
        }
    }
    const drift::CarState dc = sim.state();
    const V3 dp = gfx::from_plan(dc.pos.x, dc.pos.y, 0.0f);
    const V3 dfwd{static_cast<float>(std::cos(dc.yaw)), 0.0f,
                  static_cast<float>(-std::sin(dc.yaw))};
    const V3 dvel = gfx::normalize(V3{static_cast<float>(dc.vel.x), 0.0f,
                                      static_cast<float>(-dc.vel.y)});
    const V3 ddir = gfx::normalize(gfx::lerp(dfwd, dvel, 0.6f));
    const V3 deye = dp - ddir * 6.0f + V3{0, 2.0f, 0};
    const V3 dlook = dp + dfwd * 1.2f + V3{0, 0.8f, 0};
    const M4 dview = gfx::look_at(deye, dlook, {0, 1, 0});
    dsmoke.build(deye, {dview.at(0, 0), dview.at(0, 1), dview.at(0, 2)},
                 {dview.at(1, 0), dview.at(1, 1), dview.at(1, 2)});
    ok = ok && capture("09_drift_chase.ppm", 1280, 720, dc, deye, dlook, 1.14f, 1.0f, 0, 3.0f,
                       &dskids.vertices(), &dsmoke.vertices(), nullptr);

    gfx::HudBatch hud_tele;
    gfx::HudState hdt = hs;
    hdt.speed_kmh = drift::length(dc.vel) * 3.6;
    hdt.rpm = dc.engine_rpm;
    hdt.boost = dc.boost;
    hdt.gear = dc.gear;
    hdt.drift_angle = sim.score().angle_deg;
    hdt.drifting = sim.score().drifting;
    hdt.combo = sim.score().combo;
    hdt.show_telemetry = true;
    fill_telemetry(hdt, dc);
    gfx::build_hud(hud_tele, hdt, 1280, 720);
    ok = ok && capture("15_drift_telemetry.ppm", 1280, 720, dc, deye, dlook, 1.14f, 1.0f, 0, 3.0f,
                       &dskids.vertices(), &dsmoke.vertices(), &hud_tele);

    // Full throttle from the spawn, then a lift at high revs: overrun flames at the twin tips.
    sim.reset();
    ExhaustFlames dflames;
    const float step_dt = 1.0f / static_cast<float>(drift::Simulation::kHz);
    for (int step = 0; step < 240 * 2; ++step) {
        sim.step({.throttle = 1.0});
        dflames.update(step_dt, sim.state());
    }
    for (int step = 0, lit = 0; step < 240 && lit < 3; ++step) {
        sim.step({});
        dflames.update(step_dt, sim.state());
        if (dflames.active()) ++lit;
    }
    const drift::CarState fc = sim.state();
    const M4 fground = car_ground_matrix(fc);
    const V3 feye = fground.transform_point({-4.2f, 0.95f, 2.4f});
    const V3 flook = fground.transform_point({-1.9f, 0.40f, 0.35f});
    const M4 fview = gfx::look_at(feye, flook, {0, 1, 0});
    dflames.build(car_body_matrix(fc), {fview.at(0, 0), fview.at(0, 1), fview.at(0, 2)},
                  {fview.at(1, 0), fview.at(1, 1), fview.at(1, 2)});
    ok = ok && capture("16_overrun_flames.ppm", 1280, 720, fc, feye, flook, 0.85f, 1.0f, 0, 3.0f,
                       nullptr, &dflames.vertices(), nullptr);

    {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        renderer.shutdown();
        pool->release();
    }
    if (ok) {
        std::printf("Captured %d headless Metal frames (%ux MSAA) to %s\n", captured,
                    renderer.sample_count(), out_dir.c_str());
    }
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        if (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
            if (argc != 2) {
                std::fprintf(stderr,
                             "unexpected argument '%s' after %s\n"
                             "usage: %s [--capture <output-dir>] [--help]\n",
                             argv[2], argv[1], argv[0]);
                return 2;
            }
            std::printf("usage: %s [--capture <output-dir>] [--help]\n", argv[0]);
            return 0;
        }
        if (std::strcmp(argv[1], "--capture") == 0) {
            if (argc != 3 || argv[2][0] == '\0' || argv[2][0] == '-') {
                std::fprintf(stderr, "usage: %s --capture <output-dir>\n", argv[0]);
                return 2;
            }
            return run_headless_capture(argv[2]);
        }
        std::fprintf(stderr, "unknown option '%s'\nusage: %s [--capture <output-dir>] [--help]\n",
                     argv[1], argv[0]);
        return 2;
    }
    SDL_SetMainReady();
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS | SDL_INIT_GAMECONTROLLER) != 0) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }
    const bool audio_ok = SDL_InitSubSystem(SDL_INIT_AUDIO) == 0;

    SDL_Window* window = SDL_CreateWindow(
        "RX-7 FD3S  -  Tokyo Garage Drift (B2F)", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        1280, 720, SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | SDL_WINDOW_METAL);
    if (window == nullptr) {
        std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }
    SDL_SetWindowMinimumSize(window, 320, 200);
    SDL_MetalView view = SDL_Metal_CreateView(window);
    if (view == nullptr) {
        std::fprintf(stderr, "SDL_Metal_CreateView failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    // SDL owns the CAMetalLayer; metal-cpp's CA::MetalLayer is a toll-free view of it.
    auto* layer = static_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(view));

    drift::Simulation sim;
    drift::FixedStepClock clock(drift::Simulation::kHz, 100'000'000ULL, 24);
    gfx::Renderer renderer;
    {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        std::string err;
        const bool ok = renderer.init(layer, sim.garage(), sim.params(), err);
        pool->release();
        if (!ok) {
            std::fprintf(stderr, "renderer init failed: %s\n", err.c_str());
            SDL_Metal_DestroyView(view);
            SDL_DestroyWindow(window);
            SDL_Quit();
            return 1;
        }
    }

    sfx::EngineAudio audio;
    if (audio_ok) audio.open();

    PadState pad{};
    CameraRig camera;
    SkidMarks skids;
    Smoke smoke;
    ExhaustFlames flames;
    std::vector<gfx::Vertex> fx_verts;
    gfx::HudBatch hud;
    gfx::HudState hud_state{};
    bool running = true;
    bool paused = false;
    bool headlights = true;
    float headlight_open = 1.0f;
    std::size_t paint_index = 0;
    std::size_t diff_index = 0;
    constexpr std::array<drift::DiffType, 4> kDiffCycle{
        drift::DiffType::TwoWayLsd, drift::DiffType::OnePointFiveWayLsd, drift::DiffType::Torsen,
        drift::DiffType::Spool};
    int pending_shift = 0;
    bool pending_toggle_auto = false;
    float impact_flash = 0.0f;
    double fps_avg = 60.0;
    double elapsed = 0.0;
    const Uint64 freq = SDL_GetPerformanceFrequency();
    Uint64 last = SDL_GetPerformanceCounter();

    std::printf("RX-7 garage drift — W/S throttle/brake, A/D steer, SPACE handbrake, SHIFT clutch, "
                "R reset, M mute, C camera, L lights, K paint, V diff, Q/E shift, T auto/manual, "
                "P pause, F fullscreen, H help\n");

    while (running) {
        // One autorelease pool per frame: drawables, render pass descriptors and command
        // buffers handed out autoreleased by Metal are drained here every iteration.
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

        SDL_Event e;
        while (SDL_PollEvent(&e) != 0) {
            switch (e.type) {
                case SDL_QUIT: running = false; break;
                case SDL_WINDOWEVENT:
                    if (e.window.event == SDL_WINDOWEVENT_FOCUS_LOST) paused = true;
                    break;
                case SDL_CONTROLLERDEVICEADDED:
                    if (pad.pad == nullptr) pad.pad = SDL_GameControllerOpen(e.cdevice.which);
                    break;
                case SDL_CONTROLLERDEVICEREMOVED:
                    if (pad.pad != nullptr &&
                        SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(pad.pad)) == e.cdevice.which) {
                        SDL_GameControllerClose(pad.pad);
                        pad.pad = nullptr;
                    }
                    break;
                case SDL_CONTROLLERBUTTONDOWN:
                    switch (e.cbutton.button) {
                        case SDL_CONTROLLER_BUTTON_Y: camera.cycle(); break;
                        case SDL_CONTROLLER_BUTTON_B:
                            sim.reset();
                            skids.reset_tracking();
                            smoke.clear();
                            flames.clear();
                            camera.snap();
                            break;
                        case SDL_CONTROLLER_BUTTON_LEFTSHOULDER: pending_shift = -1; break;
                        case SDL_CONTROLLER_BUTTON_RIGHTSHOULDER: pending_shift = 1; break;
                        case SDL_CONTROLLER_BUTTON_BACK: audio.toggle_mute(); break;
                        case SDL_CONTROLLER_BUTTON_START: paused = !paused; break;
                        default: break;
                    }
                    break;
                case SDL_KEYDOWN:
                    if (e.key.repeat != 0) break;
                    switch (e.key.keysym.sym) {
                        case SDLK_ESCAPE: running = false; break;
                        case SDLK_r:
                            sim.reset();
                            skids.reset_tracking();
                            smoke.clear();
                            flames.clear();
                            camera.snap();
                            break;
                        case SDLK_m: audio.toggle_mute(); break;
                        case SDLK_c: camera.cycle(); break;
                        case SDLK_q: pending_shift = -1; break;
                        case SDLK_e: pending_shift = 1; break;
                        case SDLK_t: pending_toggle_auto = true; break;
                        case SDLK_p: paused = !paused; break;
                        case SDLK_h: hud_state.show_help = !hud_state.show_help; break;
                        case SDLK_g: hud_state.show_telemetry = !hud_state.show_telemetry; break;
                        case SDLK_l: headlights = !headlights; break;
                        case SDLK_k: paint_index = (paint_index + 1) % kFactoryPaints.size(); break;
                        case SDLK_b:
                            sim.set_engine_map(sim.params().engine.map == drift::EngineMap::Stock
                                                   ? drift::EngineMap::StreetTune
                                                   : drift::EngineMap::Stock);
                            break;
                        case SDLK_v:
                            diff_index = (diff_index + 1) % kDiffCycle.size();
                            sim.set_diff(drift::make_diff_preset(kDiffCycle[diff_index]));
                            break;
                        case SDLK_f: {
                            const bool fs = (SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN_DESKTOP) != 0;
                            SDL_SetWindowFullscreen(window, fs ? 0u : static_cast<Uint32>(SDL_WINDOW_FULLSCREEN_DESKTOP));
                            break;
                        }
                        default: break;
                    }
                    break;
                default: break;
            }
        }

        // ---- frame timing (integer ns, clamped inside the fixed-step clock) ----------------
        const Uint64 now = SDL_GetPerformanceCounter();
        const Uint64 ticks = now - last;
        last = now;
        const std::uint64_t frame_ns = ticks / freq * 1'000'000'000ULL + (ticks % freq) * 1'000'000'000ULL / freq;
        const float frame_dt = std::min(static_cast<float>(frame_ns) * 1e-9f, 0.1f);
        if (frame_dt > 0.0f) fps_avg += (1.0 / static_cast<double>(frame_dt) - fps_avg) * 0.05;

        // ---- fixed-step physics -------------------------------------------------------------
        double max_impact = 0.0;
        if (!paused) {
            const drift::ControlInput sampled = sample_input(pad);
            const std::uint32_t steps = clock.advance(frame_ns);
            for (std::uint32_t i = 0; i < steps; ++i) {
                drift::ControlInput in = sampled;
                if (i == 0) {  // edge-triggered events apply to exactly one step
                    in.shift = pending_shift;
                    in.toggle_auto = pending_toggle_auto;
                    pending_shift = 0;
                    pending_toggle_auto = false;
                }
                sim.step(in);
                max_impact = std::max(max_impact, sim.last_impact_impulse());
            }
            elapsed += static_cast<double>(frame_dt);
        } else {
            // A shift pressed on the pause screen must not fire the moment play resumes.
            pending_shift = 0;
            pending_toggle_auto = false;
        }
        const drift::CarState car = sim.interpolated(paused ? 1.0 : clock.alpha());
        const drift::VehicleParams& vp = sim.params();

        // ---- effects ------------------------------------------------------------------------
        const float fx_dt = paused ? 0.0f : frame_dt;
        const float target_hl = headlights ? 1.0f : 0.0f;
        const float max_step = 4.2f * frame_dt;
        headlight_open += std::clamp(target_hl - headlight_open, -max_step, max_step);
        const WheelSlide slide = analyse_slide(car, vp);
        if (!paused) skids.update(slide);
        smoke.update(fx_dt, slide, car, static_cast<float>(sim.garage().ceiling_height));
        flames.update(fx_dt, car);
        if (max_impact > 0.5 * vp.mass) {
            const float strength = static_cast<float>(std::min(1.0, max_impact / (vp.mass * 10.0)));
            audio.trigger_impact(strength);
            camera.add_shake(strength);
            impact_flash = std::max(impact_flash, strength);
        }
        impact_flash *= std::exp(-3.0f * frame_dt);

        // ---- audio --------------------------------------------------------------------------
        const bool on_limiter =
            (car.limiter_cut_timer > 0.0 || car.engine_rpm >= vp.engine.limiter_rpm - 60.0) &&
            car.throttle > 0.1;
        audio.set_engine(static_cast<float>(car.engine_rpm), static_cast<float>(car.throttle),
                         on_limiter, static_cast<float>(car.boost));
        audio.set_tires(paused ? 0.0f : slide.screech, slide.pitch);

        // ---- camera & frame uniforms ------------------------------------------------------
        int dw = 0;
        int dh = 0;
        SDL_Metal_GetDrawableSize(window, &dw, &dh);  // pixels (Retina-aware)
        renderer.set_drawable_size(static_cast<std::uint32_t>(std::max(dw, 0)),
                                   static_cast<std::uint32_t>(std::max(dh, 0)));
        camera.update(std::max(fx_dt, 1e-4f), car, sim.garage());

        if (dw > 0 && dh > 0) {
            const V3 eye = camera.eye();
            const M4 viewm = gfx::look_at(eye, camera.look(), {0, 1, 0});
            const V3 cam_right{viewm.at(0, 0), viewm.at(0, 1), viewm.at(0, 2)};
            const V3 cam_up{viewm.at(1, 0), viewm.at(1, 1), viewm.at(1, 2)};
            smoke.build(eye, cam_right, cam_up);
            flames.build(car_body_matrix(car), cam_right, cam_up);
            fx_verts = smoke.vertices();
            fx_verts.insert(fx_verts.end(), flames.vertices().begin(), flames.vertices().end());

            // HUD.
            const drift::DriftScore& sc = sim.score();
            hud_state.speed_kmh = drift::length(car.vel) * 3.6;
            hud_state.rpm = car.engine_rpm;
            hud_state.boost = car.boost;
            hud_state.redline = vp.engine.redline_rpm;
            hud_state.gear = car.gear;
            hud_state.manual = car.manual;
            hud_state.combo = sc.combo;
            hud_state.multiplier = sc.multiplier;
            hud_state.total = sc.total;
            hud_state.best = sc.best_combo;
            hud_state.drift_angle = sc.angle_deg;
            hud_state.drifting = sc.drifting;
            hud_state.fps = fps_avg;
            hud_state.physics_hz = static_cast<int>(drift::Simulation::kHz);
            hud_state.muted = audio.muted() || !audio.is_open();
            hud_state.paused = paused;
            hud_state.controller = pad.pad != nullptr;
            hud_state.impact_flash = impact_flash;
            hud_state.time_s = elapsed;
            fill_telemetry(hud_state, car);
            hud_state.camera_name = camera.name();
            hud_state.paint_name = kFactoryPaints[paint_index].name;
            hud_state.diff_name = drift::diff_name(vp.diff.type);
            hud_state.engine_map_name = drift::engine_map_name(vp.engine.map);
            gfx::build_hud(hud, hud_state, static_cast<std::uint32_t>(dw), static_cast<std::uint32_t>(dh));

            const float time_s = static_cast<float>(std::fmod(elapsed, 3600.0));
            const gfx::RenderFrame rf = populate_render_frame(
                sim.garage(), vp, car, eye, camera.look(), camera.fov(),
                static_cast<std::uint32_t>(dw), static_cast<std::uint32_t>(dh), time_s,
                headlight_open, paint_index, &skids.vertices(), &fx_verts, &hud);
            renderer.render(rf);
        } else {
            SDL_Delay(16);  // minimised: no drawable to present
        }

        pool->release();
    }

    audio.close();
    {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        renderer.shutdown();
        pool->release();
    }
    if (pad.pad != nullptr) SDL_GameControllerClose(pad.pad);
    SDL_Metal_DestroyView(view);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
