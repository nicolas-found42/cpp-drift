// main.cpp — RX-7 Tokyo garage drift: SDL2 window/input/audio and a native renderer,
// fixed 240 Hz physics with clamped frame deltas and interpolated rendering.
#define SDL_MAIN_HANDLED
#include <SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "audio.hpp"
#include "camera.hpp"
#include "cli.hpp"
#include "controller.hpp"
#include "drift/descent.hpp"
#include "drift/drift_ai.hpp"
#include "drift/simulation.hpp"
#include "effects.hpp"
#include "drift/timestep.hpp"
#include "hud.hpp"
#include "mathx.hpp"
#include "meshgen.hpp"
#if defined(DRIFT_RENDER_OPENGL)
#include "opengl_renderer.hpp"
#else
#include "renderer.hpp"
#endif
#include "window_smoke.hpp"
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>

// Asyncify keeps the shared SDL session and frame state alive across browser frames.
EM_ASYNC_JS(void, wait_for_browser_frame, (), {
    await new Promise(resolve => requestAnimationFrame(resolve));
});
#endif


namespace {

using gfx::CameraRig;
// Search on a snapshot. Only the game thread advances the live car.
struct RouteJob {
    std::atomic_bool cancel{false};
    drift::DescentDriver driver;
    std::future<bool> result;

    void stop() {
        cancel.store(true);
        if (result.valid()) result.wait();
    }
    ~RouteJob() { stop(); }

    void start(const drift::Simulation& sim) {
        stop();
        cancel.store(false);
#if defined(__EMSCRIPTEN__)
        constexpr auto launch = std::launch::deferred;
#else
        constexpr auto launch = std::launch::async;
#endif
        result = std::async(launch, [this, sim] { return driver.plan(sim, &cancel); });
    }
};

using fx::ExhaustFlames;
using fx::SkidMarks;
using fx::Smoke;
using fx::WheelSlide;
using fx::analyse_slide;
using gfx::M4;
using gfx::V3;

float frand_hash(float x) {
    const float s = std::sin(x * 12.9898f) * 43758.5453f;
    return s - std::floor(s);
}

// --------------------------------------------------------------------------------------------
// Input
// --------------------------------------------------------------------------------------------
struct SdlSession {
    ~SdlSession() { SDL_Quit(); }
};

float deadzone(float v, float dz) {
    if (std::abs(v) < dz) return 0.0f;
    return (v - std::copysign(dz, v)) / (1.0f - dz);
}

drift::ControlInput sample_input(SDL_GameController* pad) {
    const Uint8* k = SDL_GetKeyboardState(nullptr);
    drift::ControlInput in{};
    in.throttle = (k[SDL_SCANCODE_W] || k[SDL_SCANCODE_UP]) ? 1.0 : 0.0;
    in.brake = (k[SDL_SCANCODE_S] || k[SDL_SCANCODE_DOWN]) ? 1.0 : 0.0;
    const double left = (k[SDL_SCANCODE_A] || k[SDL_SCANCODE_LEFT]) ? 1.0 : 0.0;
    const double right = (k[SDL_SCANCODE_D] || k[SDL_SCANCODE_RIGHT]) ? 1.0 : 0.0;
    in.steer = left - right;
    in.handbrake = k[SDL_SCANCODE_SPACE] ? 1.0 : 0.0;
    in.clutch = (k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT]) ? 1.0 : 0.0;
    if (pad != nullptr) {
        auto axis = [&](SDL_GameControllerAxis a) {
            return static_cast<float>(SDL_GameControllerGetAxis(pad, a)) / 32767.0f;
        };
        const float sx = deadzone(axis(SDL_CONTROLLER_AXIS_LEFTX), 0.12f);
        if (std::abs(sx) > 0.0f) {
            in.steer = std::clamp(-static_cast<double>(sx), -1.0, 1.0);
            in.analog_steer = true;
        }
        in.throttle = std::max(in.throttle, static_cast<double>(deadzone(axis(SDL_CONTROLLER_AXIS_TRIGGERRIGHT), 0.05f)));
        in.brake = std::max(in.brake, static_cast<double>(deadzone(axis(SDL_CONTROLLER_AXIS_TRIGGERLEFT), 0.05f)));
        if (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_A) != 0) in.handbrake = 1.0;
        if (SDL_GameControllerGetButton(pad, SDL_CONTROLLER_BUTTON_X) != 0) in.clutch = 1.0;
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
    return gfx::translate(gfx::from_plan(car.pos.x, car.pos.y, static_cast<float>(car.pos_z))) *
           gfx::rotate_y(static_cast<float>(car.yaw)) *
           gfx::rotate_z(static_cast<float>(car.road_pitch)) *
           gfx::rotate_x(static_cast<float>(car.road_roll));
}

// Ground frame plus the factory ride-height lift and cosmetic pitch/roll the body shell is drawn with.
M4 car_body_matrix(const drift::CarState& car, const M4& ground) {
    return gfx::car_body_transform(car, ground);
}

M4 car_body_matrix(const drift::CarState& car) {
    return car_body_matrix(car, car_ground_matrix(car));
}

gfx::RenderFrame populate_render_frame(const drift::Garage& garage, const drift::VehicleParams& vp,
                                       const drift::CarState& car, V3 eye, V3 look, float fov,
                                       std::uint32_t dw, std::uint32_t dh, float time_s,
                                       float headlight_open, std::size_t paint_index,
                                       const std::vector<gfx::Vertex>* skids,
                                       const std::vector<gfx::Vertex>* smoke,
                                       const gfx::HudBatch* hud, float hit_flash = 0.0f,
                                       std::uint32_t logical_height = 0,
                                       const std::vector<gfx::Vertex>* flames = nullptr,
                                       std::uint64_t skid_epoch = 0,
                                       std::uint64_t skid_writes = 0,
                                       const M4* precomputed_view = nullptr,
                                       const M4* precomputed_car_ground = nullptr,
                                       const M4* precomputed_car_body = nullptr,
                                       const std::vector<gfx::Vertex>* props = nullptr) {
    gfx::RenderFrame rf{};
    const float aspect = static_cast<float>(dw) / static_cast<float>(dh);
    const M4 viewm = precomputed_view ? *precomputed_view : gfx::look_at(eye, look, {0, 1, 0});
    const float screen_height = static_cast<float>(logical_height == 0 ? dh : logical_height);
    const M4 proj = gfx::scene_projection(fov, aspect, screen_height);
    copy_matrix(rf.frame.view_proj, proj * viewm);
    rf.frame.camera_pos[0] = eye.x;
    rf.frame.camera_pos[1] = eye.y;
    rf.frame.camera_pos[2] = eye.z;
    rf.frame.camera_pos[3] = time_s;
    if (garage.open_air || garage.parapet_height > 0.0) {
        // Night haze over the city: thinner than the garage's, tinted by the street glow, and the
        // same colour as the sky behind it so the skyline fades into the horizon.
        rf.frame.fog[0] = 0.030f;
        rf.frame.fog[1] = 0.024f;
        rf.frame.fog[2] = 0.034f;
        rf.frame.fog[3] = 0.0045f;
        rf.clear_rgb[0] = 0.030f;
        rf.clear_rgb[1] = 0.024f;
        rf.clear_rgb[2] = 0.034f;
        rf.frame.extra[1] = 1.0f;
    } else {
        rf.frame.fog[0] = 0.014f;
        rf.frame.fog[1] = 0.018f;
        rf.frame.fog[2] = 0.024f;
        rf.frame.fog[3] = 0.014f;
    }

    const M4 car_ground_mat = precomputed_car_ground ? *precomputed_car_ground : car_ground_matrix(car);
    const V3 car_pos = gfx::from_plan(car.pos.x, car.pos.y, static_cast<float>(car.pos_z));
    const V3 fwd = gfx::normalize(car_ground_mat.transform_dir({1.0f, 0.0f, 0.0f}));
    const V3 nose = car_ground_mat.transform_point({gfx::kCarNoseX, 0.62f + gfx::kCarRideHeightOffset, 0.0f});
    rf.frame.head_pos[0] = nose.x;
    rf.frame.head_pos[1] = nose.y;
    rf.frame.head_pos[2] = nose.z;
    rf.frame.head_pos[3] = std::clamp(headlight_open, 0.0f, 1.0f);
    const V3 hd = gfx::normalize(fwd + V3{0, -0.13f, 0});
    rf.frame.head_dir[0] = hd.x;
    rf.frame.head_dir[1] = hd.y;
    rf.frame.head_dir[2] = hd.z;
    // Nose-to-tail distance for the brake-light glow.
    rf.frame.head_dir[3] = gfx::kCarNoseX - gfx::kCarTailX;

    // Flickering tube (fixture 13): mostly on, with nervous dropouts.
    float flicker = 1.0f;
    if (time_s * 0.23f - std::floor(time_s * 0.23f) < 0.2f) {
        flicker = frand_hash(std::floor(time_s * 18.0f)) > 0.45f ? 1.0f : 0.07f;
    }
    struct LightCandidate {
        float dist2;
        V3 pos;
        float intensity;
        drift::LightTone tone;
    };
    const V3 focus = gfx::lerp(eye, car_pos, 0.5f);
    std::vector<LightCandidate> candidates;
    candidates.reserve(garage.lights.size() + 48);
    auto collect_floor_lights = [&](const drift::Garage& fl, bool allow_flicker) {
        const float ly = static_cast<float>(fl.base_z + fl.light_height);
        for (std::size_t i = 0; i < fl.lights.size(); ++i) {
            const V3 lp = gfx::from_plan(fl.lights[i].x, fl.lights[i].y, ly);
            const V3 d = lp - focus;
            const drift::LightTone tone = drift::light_tone(fl, i);
            float lane_intensity = fl.open_air ? 24.0f : (std::abs(fl.lights[i].y) < 12.0 ? 27.0f : 19.0f);
            if (tone == drift::LightTone::Neon) lane_intensity = 9.0f;
            const float power = lane_intensity * static_cast<float>(fl.light_power) *
                                (allow_flicker && i == 13 ? flicker : 1.0f);
            candidates.push_back({gfx::dot(d, d), lp, power, tone});
        }
    };
    collect_floor_lights(garage, true);
    if (const drift::ParkingTower* tw_ptr = garage.parking_tower(); tw_ptr != nullptr) {
        // Include nearby ramp lights & adjacent floor lights when approaching or driving a ramp.
        const drift::ParkingTower& tw = *tw_ptr;
        for (int df : {-1, 1}) {
            const int nf = car.floor_index + df;
            if (nf >= 0 && nf < drift::ParkingTower::kFloorCount) {
                if (car.ramp_index >= 0 || std::abs(car.pos.x) > 54.0) {
                    collect_floor_lights(tw.floor(nf), false);
                }
            }
        }
        for (const drift::Ramp& r : tw.ramps) {
            if (r.lower_floor != car.floor_index && r.upper_floor != car.floor_index) continue;
            const double cx = 0.5 * (r.min_x + r.max_x);
            for (const double frac : {0.15, 0.40, 0.65, 0.90}) {
                const double py = r.low_y + (r.high_y - r.low_y) * frac;
                double rz = 0.0, slope = 0.0;
                r.sample(py, rz, slope);
                const V3 lp = gfx::from_plan(cx, py, static_cast<float>(rz) + 2.85f);
                const V3 d = lp - focus;
                candidates.push_back({gfx::dot(d, d), lp, 30.0f, drift::LightTone::Cool});
            }
        }
    }
    const std::size_t count = std::min<std::size_t>(candidates.size(), gfx::kMaxLights);
    std::partial_sort(candidates.begin(),
                      candidates.begin() + static_cast<std::ptrdiff_t>(count),
                      candidates.end(),
                      [](const LightCandidate& a, const LightCandidate& b) {
                          return a.dist2 < b.dist2;
                      });
    for (std::size_t n = 0; n < count; ++n) {
        const LightCandidate& c = candidates[n];
        rf.frame.lights[n][0] = c.pos.x;
        rf.frame.lights[n][1] = c.pos.y;
        rf.frame.lights[n][2] = c.pos.z;
        rf.frame.lights[n][3] = c.intensity;
        const gfx::Color tint = gfx::light_rgb(c.tone);
        rf.frame.light_colors[n][0] = tint.r;
        rf.frame.light_colors[n][1] = tint.g;
        rf.frame.light_colors[n][2] = tint.b;
        rf.frame.light_colors[n][3] = 1.0f;
    }
    rf.frame.params[0] = static_cast<float>(count);
    rf.frame.params[1] = static_cast<float>(std::clamp(car.brake, 0.0, 1.0));
    rf.frame.params[2] = flicker;
    rf.frame.params[3] = 1.18f;
    rf.frame.extra[0] = car.gear < 0 ? 1.0f : 0.0f;
    rf.frame.extra[2] = static_cast<float>(car.pos_z);
    rf.frame.extra[3] = static_cast<float>(garage.ceiling_height);
    const PaintPreset& pp = kFactoryPaints[paint_index % kFactoryPaints.size()];
    const fx::Paint paint = fx::impact_tint({pp.r, pp.g, pp.b}, hit_flash);
    rf.frame.paint_color[0] = paint.r;
    rf.frame.paint_color[1] = paint.g;
    rf.frame.paint_color[2] = paint.b;
    rf.frame.paint_color[3] = pp.metallic;

    rf.car_ground = car_ground_mat;
    rf.car_body = precomputed_car_body ? *precomputed_car_body : car_body_matrix(car, rf.car_ground);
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
    const bool has_ack = std::abs(car.front_steer[0]) > 1e-9 || std::abs(car.front_steer[1]) > 1e-9;
    for (std::size_t w = 0; w < 4; ++w) {
        const V3 wp = gfx::visual_wheel_hub(vp, w);
        const double fs = has_ack ? car.front_steer[w] : car.steer_angle;
        const float steer = w < 2 ? static_cast<float>(fs) : 0.0f;
        const M4 hub = rf.car_ground * gfx::translate(wp) * gfx::rotate_y(steer);
        rf.calipers[w] = hub;
        rf.wheels[w] = hub * gfx::rotate_z(-static_cast<float>(car.wheel_angle[w]));
    }
    rf.props = props;
    rf.skids = skids;
    rf.skid_epoch = skid_epoch;
    rf.skid_writes = skid_writes;
    rf.smoke = smoke;
    rf.flames = flames;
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
        [[maybe_unused]] gfx::FrameScope frame_scope;
        const bool ok = renderer.init_offscreen(sim.garage(), sim.params(), err);
        if (!ok) {
            std::fprintf(stderr, "offscreen renderer init failed: %s\n", err.c_str());
            return 1;
        }
    }

    int captured = 0;
    auto capture = [&](const std::string& name, std::uint32_t w, std::uint32_t h,
                       const drift::CarState& car, V3 eye, V3 look, float fov, float headlight_open,
                       std::size_t paint_idx, float time_s, const std::vector<gfx::Vertex>* skids,
                       const std::vector<gfx::Vertex>* smoke, const gfx::HudBatch* hud,
                       float hit_flash = 0.0f) -> bool {
        [[maybe_unused]] gfx::FrameScope frame_scope;
        const gfx::RenderFrame rf = populate_render_frame(sim.garage(), sim.params(), car, eye,
                                                          look, fov, w, h, time_s, headlight_open,
                                                          paint_idx, skids, smoke, hud, hit_flash);
        const bool ok = renderer.render_to_ppm(rf, w, h, out_dir + "/" + name, err);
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
    hs.floor_code = drift::floor_code(sim.garage().level);
    hs.load_ref_n = sim.params().mass * 9.81 / 4.0;
    fill_telemetry(hs, spawn_car);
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
    // B2 signage: the ROTARY CLUB neon and its pink spill, the RX-7 ONLY stencil, DRIFT ZONE.
    ok = ok && capture("06b_garage_neon_north.ppm", 1280, 720, hero, {-9.0f, 1.6f, -33.0f},
                       {0.0f, 1.9f, -44.0f}, 1.0f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("06c_garage_rx7_only.ppm", 1280, 720, hero, {-39.0f, 1.6f, -16.0f},
                       {-50.0f, 1.6f, -19.0f}, 1.0f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("06d_garage_drift_zone.ppm", 1280, 720, hero, {38.3f, 2.6f, 17.5f},
                       {38.3f, 0.0f, 9.8f}, 1.0f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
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
    hdt.slip_deg = std::copysign(sim.score().angle_deg, drift::body_slip_angle(dc));
    hdt.drifting = sim.score().drifting;
    hdt.combo = sim.score().combo;
    hdt.multiplier = sim.score().multiplier;
    hdt.best = sim.score().combo;
    hdt.links = 1;  // the scripted run is a single drift: show the chain line as well
    hdt.accel_long_g = dc.accel_long / 9.81;
    hdt.accel_lat_g = dc.accel_lat / 9.81;
    hdt.load_ref_n = sim.params().mass * 9.81 / 4.0;
    hdt.show_telemetry = true;
    fill_telemetry(hdt, dc);
    gfx::build_hud(hud_tele, hdt, 1280, 720);
    ok = ok && capture("15_drift_telemetry.ppm", 1280, 720, dc, deye, dlook, 1.14f, 1.0f, 0, 3.0f,
                       &dskids.vertices(), &dsmoke.vertices(), &hud_tele);

    // Same drift paused, clipping a pillar, with the assist on and no audio device.
    gfx::HudBatch hud_pause;
    gfx::HudState hpa = hdt;
    hpa.show_telemetry = false;
    hpa.near_pillar = true;
    gfx::HudBatch hud_clip;
    gfx::build_hud(hud_clip, hpa, 1280, 720);
    ok = ok && capture("15b_drift_pillar_clip.ppm", 1280, 720, dc, deye, dlook, 1.14f, 1.0f, 0, 3.0f,
                       &dskids.vertices(), &dsmoke.vertices(), &hud_clip);
    hpa.paused = true;
    hpa.assist = true;
    hpa.audio_available = false;
    hpa.handbrake = true;
    gfx::build_hud(hud_pause, hpa, 1280, 720);
    ok = ok && capture("15c_paused_assist.ppm", 1280, 720, dc, deye, dlook, 1.14f, 1.0f, 0, 3.0f,
                       &dskids.vertices(), &dsmoke.vertices(), &hud_pause);
    // A hard hit a moment ago, on blue paint: the body glows hot and the banner says CRASH!.
    gfx::HudBatch hud_hit;
    gfx::HudState hhi = hdt;
    hhi.show_telemetry = false;
    hhi.impact_flash = 0.9;
    hhi.paint_name = kFactoryPaints[2].name;
    hhi.drifting = false;
    hhi.combo = 0.0;
    gfx::build_hud(hud_hit, hhi, 1280, 720);
    ok = ok && capture("15d_hit_flash.ppm", 1280, 720, dc, deye, dlook, 1.14f, 1.0f, 2, 3.0f,
                       &dskids.vertices(), &dsmoke.vertices(), &hud_hit, 0.9f);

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

    // The roof deck: the same car and setup moved upstairs under the night sky.
    sim = drift::Simulation(sim.params(), drift::make_open_deck());
    {
        [[maybe_unused]] gfx::FrameScope frame_scope;
        const bool swapped = renderer.set_garage(sim.garage());
        if (!swapped) {
            std::fprintf(stderr, "capture: could not build the roof deck mesh\n");
            ok = false;
        }
    }
    const drift::CarState deck_car = sim.state();
    const float deck_y = static_cast<float>(deck_car.pos_z);
    const V3 rp = gfx::from_plan(deck_car.pos.x, deck_car.pos.y, deck_y);
    ok = ok && capture("17_deck_spawn_chase.ppm", 1280, 720, deck_car, rp + V3{-6.2f, 2.1f, 1.6f},
                       rp + V3{4.0f, 0.9f, -1.0f}, 1.08f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    ok = ok && capture("17b_deck_wide_skyline.ppm", 1280, 720, deck_car,
                       {-38.5f, deck_y + 2.5f, 22.5f}, {8.0f, deck_y + 5.0f, -8.0f}, 1.15f, 1.0f,
                       0, 1.5f, nullptr, nullptr, nullptr);
    drift::CarState ring_car = deck_car;
    ring_car.pos = {-2.5, -7.6};
    ring_car.yaw = 0.3;
    const V3 ringp = gfx::from_plan(ring_car.pos.x, ring_car.pos.y, deck_y);
    ok = ok && capture("17c_deck_drift_ring.ppm", 1280, 720, ring_car, ringp + V3{-3.5f, 1.8f, 6.5f},
                       {0.0f, deck_y + 1.4f, 0.0f}, 1.10f, 1.0f, 3, 1.5f, nullptr, nullptr, nullptr);
    SkidMarks rskids;
    Smoke rsmoke;
    const float deck_ceil = deck_y + static_cast<float>(sim.garage().ceiling_height);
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
            rskids.update(ws);
            rsmoke.update(4.0f / static_cast<float>(drift::Simulation::kHz), ws, sim.state(),
                          deck_ceil);
        }
    }
    const drift::CarState rc = sim.state();
    const V3 rcp = gfx::from_plan(rc.pos.x, rc.pos.y, static_cast<float>(rc.pos_z));
    const V3 rfwd{static_cast<float>(std::cos(rc.yaw)), 0.0f, static_cast<float>(-std::sin(rc.yaw))};
    const V3 rvel = gfx::normalize(V3{static_cast<float>(rc.vel.x), 0.0f,
                                      static_cast<float>(-rc.vel.y)});
    const V3 rdir = gfx::normalize(gfx::lerp(rfwd, rvel, 0.6f));
    const V3 reye = rcp - rdir * 6.0f + V3{0, 2.0f, 0};
    const V3 rlook = rcp + rfwd * 1.2f + V3{0, 0.8f, 0};
    const M4 rview = gfx::look_at(reye, rlook, {0, 1, 0});
    rsmoke.build(reye, {rview.at(0, 0), rview.at(0, 1), rview.at(0, 2)},
                 {rview.at(1, 0), rview.at(1, 1), rview.at(1, 2)});
    gfx::HudBatch hud_deck;
    gfx::HudState hdk = hs;
    fill_telemetry(hdk, rc);
    hdk.accel_lat_g = rc.accel_lat / 9.81;
    hdk.accel_long_g = rc.accel_long / 9.81;
    hdk.floor_code = drift::floor_code(sim.garage().level);
    hdk.level_name = drift::level_name(sim.garage().level);
    hdk.speed_kmh = drift::length(rc.vel) * 3.6;
    hdk.rpm = rc.engine_rpm;
    hdk.boost = rc.boost;
    hdk.gear = rc.gear;
    hdk.drift_angle = sim.score().angle_deg;
    hdk.slip_deg = std::copysign(sim.score().angle_deg, drift::body_slip_angle(rc));
    hdk.drifting = sim.score().drifting;
    hdk.combo = sim.score().combo;
    hdk.multiplier = sim.score().multiplier;
    hdk.best = sim.score().combo;
    gfx::build_hud(hud_deck, hdk, 1280, 720);
    ok = ok && capture("17d_deck_drift_hud.ppm", 1280, 720, rc, reye, rlook, 1.14f, 1.0f, 0, 3.0f,
                       &rskids.vertices(), &rsmoke.vertices(), &hud_deck);

    constexpr const char* course_files[]{
        "18_practice.ppm", "19_gymkhana.ppm", "20_figure_eight.ppm", "21_night_shift.ppm", "22_slalom.ppm"};
    for (std::size_t i = 0; ok && i < std::size(course_files); ++i) {
        const auto level = static_cast<drift::Level>(i + static_cast<unsigned>(drift::Level::Practice));
        sim = drift::Simulation(sim.params(), drift::make_garage(level));
        {
            [[maybe_unused]] gfx::FrameScope frame_scope;
            ok = renderer.set_garage(sim.garage());
        }
        if (!ok) {
            std::fprintf(stderr, "capture: could not build the %s mesh\n", drift::level_name(level));
            break;
        }
        CameraRig course_camera;
        course_camera.update(0.01f, sim.state(), sim.garage());
        gfx::HudState state;
        state.rpm = sim.state().engine_rpm;
        state.redline = sim.params().engine.redline_rpm;
        state.gear = sim.state().gear;
        state.physics_hz = static_cast<int>(drift::Simulation::kHz);
        state.load_ref_n = hs.load_ref_n;
        fill_telemetry(state, sim.state());
        state.floor_code = drift::floor_code(level);
        state.level_name = drift::level_name(level);
        state.camera_name = course_camera.name();
        gfx::HudBatch overlay;
        gfx::build_hud(overlay, state, 1280, 720);
        ok = capture(course_files[i], 1280, 720, sim.state(), course_camera.eye(), course_camera.look(),
                     course_camera.fov(), 1.0f, 0, 3.0f, nullptr, nullptr, &overlay);
    }

    // Connected vertical ramp climb + full 7-story tower exterior views.
    if (ok) {
        sim = drift::Simulation(sim.params(), drift::make_tokyo_garage());
        const double ramp0_mid_x = 0.5 * (drift::kRampInnerEdgeX + drift::kTowerHalfX);
        drift::CarState ramp_car = drift::make_rest_state(sim.params(), {ramp0_mid_x, -4.0}, drift::kPi / 2.0);
        ramp_car.vel = {0.0, 16.0};
        ramp_car.floor_index = 0;
        ramp_car.ramp_index = 0;
        sim.set_state(ramp_car);
        const drift::CarState rc_state = sim.state();
        CameraRig ramp_cam;
        ramp_cam.update(0.01f, rc_state, sim.garage());
        gfx::HudState rstate;
        rstate.load_ref_n = hs.load_ref_n;
        fill_telemetry(rstate, rc_state);
        rstate.speed_kmh = drift::length(rc_state.vel) * 3.6;
        rstate.rpm = 6200.0;
        rstate.gear = 2;
        rstate.physics_hz = static_cast<int>(drift::Simulation::kHz);
        rstate.level_name = drift::level_name(sim.garage().level);
        rstate.floor_code = drift::floor_code(sim.garage().level);
        rstate.on_ramp = true;
        rstate.camera_name = ramp_cam.name();
        gfx::HudBatch rhud;
        gfx::build_hud(rhud, rstate, 1280, 720);
        ok = capture("23_ramp_climb.ppm", 1280, 720, rc_state, ramp_cam.eye(), ramp_cam.look(),
                     ramp_cam.fov(), 1.0f, 0, 3.0f, nullptr, nullptr, &rhud);

        // Exterior 3/4 view of the 7-story parking tower under the night skyline.
        sim = drift::Simulation(sim.params(), drift::make_open_deck());
        ok = ok && capture("24_tower_exterior.ppm", 1280, 720, sim.state(),
                           {86.0f, 40.0f, 76.0f}, {0.0f, 15.0f, 0.0f}, 1.05f, 1.0f, 0, 1.5f,
                           nullptr, nullptr, nullptr);
    }
    if (ok) {
        sim = drift::Simulation(sim.params(), drift::make_garage(drift::Level::TokyoB2,
                                                                 drift::make_run_tower(2027)));
        ok = renderer.set_garage(sim.garage()) &&
             capture("25_pillar_walls.ppm", 1280, 720, sim.state(), {-32.0f, 2.4f, 18.5f},
                     {-8.0f, 0.6f, 10.0f}, 1.08f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    }
    if (ok) {
        sim.set_floor(6);
        const float deck = static_cast<float>(sim.garage().base_z);
        ok = capture("26_roof_walls.ppm", 1280, 720, sim.state(), {-22.0f, deck + 45.0f, 37.0f},
                     {0.0f, deck, 0.0f}, 1.15f, 1.0f, 0, 1.5f, nullptr, nullptr, nullptr);
    }
    const auto samples = renderer.sample_count();
    {
        [[maybe_unused]] gfx::FrameScope frame_scope;
        renderer.shutdown();
    }
    if (ok) {
        std::printf("Captured %d reference frames (%ux MSAA) to %s\n", captured,
                    samples, out_dir.c_str());
    }
    return ok ? 0 : 1;
}

}  // namespace

int run_game(const app::Options& options);

int main(int argc, char** argv) {
    const app::Options options = app::parse_options(argc, argv);
    if (!options.error.empty()) {
        std::fprintf(stderr, "%s\n%s(--help lists the controls)\n", options.error.c_str(),
                     app::usage_line(argv[0]).c_str());
        return 2;
    }
    if (options.help) {
        std::fputs(app::usage(argv[0]).c_str(), stdout);
        return 0;
    }
    try {
        if (!options.capture_dir.empty()) return run_headless_capture(options.capture_dir);
        return run_game(options);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rx7drift: fatal: %s\n", ex.what());
    } catch (...) {
        std::fprintf(stderr, "rx7drift: fatal: unknown exception\n");
    }
    return 1;
}

int run_game(const app::Options& options) {
    SDL_SetMainReady();
    // A pad keeps working while the window is behind another app only if asked; don't.
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "0");
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS | SDL_INIT_GAMECONTROLLER) != 0) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }
    const SdlSession session;
    app::WindowSmoke window_smoke(options.smoke_dir);
    const bool audio_ok = SDL_InitSubSystem(SDL_INIT_AUDIO) == 0;

    gfx::Renderer::prepare_window();
    const std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> owned_window(SDL_CreateWindow(
        "RX-7 FD3S  -  Tokyo Garage Drift (B2F)", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        1280, 720, SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | gfx::Renderer::window_flags), SDL_DestroyWindow);
    SDL_Window* window = owned_window.get();
    if (window == nullptr) {
        std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        return 1;
    }
    SDL_SetWindowMinimumSize(window, 320, 200);
    auto run_seed = static_cast<std::uint64_t>(SDL_GetPerformanceCounter());
    auto layout = [&](drift::Level level) {
        if (window_smoke.enabled()) return drift::make_garage(level);
        return drift::make_garage(level, drift::make_run_tower(++run_seed));
    };
    const bool planned = options.ai && !options.neural_only;
    RouteJob route;
    drift::Simulation sim(drift::VehicleParams{}, layout(planned ? drift::Level::OpenDeck : drift::Level::TokyoB2));
    drift::DriftAiDriver ai_driver;
    drift::FixedStepClock clock(drift::Simulation::kHz, 100'000'000ULL, 24);
    gfx::Renderer renderer;
    {
        [[maybe_unused]] gfx::FrameScope frame_scope;
        std::string err;
        const bool ok = renderer.init(window, sim.garage(), sim.params(), err, window_smoke.enabled());
        if (!ok) {
            std::fprintf(stderr, "renderer init failed: %s\n", err.c_str());
            return 1;
        }
    }

    sfx::EngineAudio audio;
    audio.set_muted(options.mute);
    if (audio_ok) audio.open();

    app::Controller pad;
    pad.find_first();
    CameraRig camera;
    SkidMarks skids;
    Smoke smoke;
    ExhaustFlames flames;
    fx::FloorObjectiveProps obj_props;
    gfx::HudBatch hud;
    gfx::HudState hud_state{};
    bool running = true;
    bool paused = false;
    bool minimised = (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) != 0;
    int cached_dw = 0;
    int cached_dh = 0;
    int cached_logical_h = 0;
    bool size_dirty = true;
    bool headlights = true;
    float headlight_open = 1.0f;
    std::size_t paint_index = 0;
    std::size_t diff_index = 0;
    constexpr std::array<drift::DiffType, 4> kDiffCycle{
        drift::DiffType::TwoWayLsd, drift::DiffType::OnePointFiveWayLsd, drift::DiffType::Torsen,
        drift::DiffType::Spool};
    float key_cam_zoom = 0.0f;
    int pending_shift = 0;
    bool pending_toggle_auto = false;
    auto apply_ai_setup = [&] {
        if (!options.ai) return;
        const drift::DriverSetup& setup = ai_driver.setup();
        sim.set_diff(drift::make_diff_preset(setup.diff_type));
        sim.set_engine_map(setup.engine_map);
        for (std::size_t i = 0; i < kDiffCycle.size(); ++i) {
            if (kDiffCycle[i] == setup.diff_type) diff_index = i;
        }
        camera.reset(static_cast<CameraRig::Mode>(setup.camera_mode));
        camera.update(0.0f, sim.state(), sim.garage());
    };
    apply_ai_setup();
    float impact_flash = 0.0f;
    double best_this_session = 0.0;  // survives R; BEST rises live with the running combo
    double banked_points = 0.0;
    double banked_at = -1e9;
    double pickup_pts = 0.0;
    double pickup_at = -1e9;
    double gate_banked_pts = 0.0;
    double gate_banked_at = -1e9;
    double early_ramp_at = -1e9;
    double last_total = 0.0;
    const gfx::HudLayout* hud_layout = nullptr;
    double fps_avg = 60.0;
    double elapsed = 0.0;
    const Uint64 freq = SDL_GetPerformanceFrequency();
    const Uint64 started = SDL_GetPerformanceCounter();
    Uint64 last = started;
    if (!window_smoke.enabled()) {
        sim.set_pickup_seed(drift::Simulation::kDefaultPickupSeed ^ static_cast<std::uint64_t>(started));
    }

    std::printf("RX-7 garage drift — W/S throttle/brake, A/D steer, SPACE handbrake, SHIFT clutch, "
                "R reset, M mute, C camera, ,/. look, -/= zoom, L lights, K paint, V diff, "
                "B engine map, X assist, Q/E shift, T auto/manual, N level, P/Esc pause, "
                "F fullscreen, H help, Cmd+Q quit\n");

    if (planned) route.start(sim);
    auto start_run = [&](drift::Level level) {
        auto next = layout(level);
        if (!renderer.set_garage(next)) {
            std::fprintf(stderr, "rx7drift: could not build the %s mesh\n", drift::level_name(level));
            return;
        }
        sim = drift::Simulation(sim.params(), std::move(next));
        if (!window_smoke.enabled()) {
            sim.set_pickup_seed(sim.pickup_seed() ^
                                (static_cast<std::uint64_t>(SDL_GetPerformanceCounter()) * 0x9e3779b97f4a7c15ULL));
        }
        sim.reset();
        ai_driver.reset();
        hud_state.run_end = gfx::RunEnd::None;
        paused = false;
        skids.clear();
        smoke.clear();
        flames.clear();
        obj_props.clear();
        key_cam_zoom = 0.0f;
        camera.set_user_control(0.0f, 0.0f);
        if (options.ai) {
            apply_ai_setup();
            if (planned) route.start(sim);
        } else {
            camera.snap();
        }
        // Scripted course changes can happen inside a batch. Keep the smoke clock's remainder.
        if (!window_smoke.enabled()) clock.reset();
        pending_shift = 0;
        pending_toggle_auto = false;
        impact_flash = 0.0f;
        last_total = 0.0;
        banked_points = 0.0;
        banked_at = -1e9;
        pickup_pts = 0.0;
        pickup_at = -1e9;
        gate_banked_pts = 0.0;
        gate_banked_at = -1e9;
        early_ramp_at = -1e9;
    };
    auto toggle_assist = [&] { sim.set_stability_assist(sim.params().stability_assist > 0.0 ? 0.0 : 1.0); };
    // Next level: the car keeps its setup (diff, engine map, assist) and starts in the new
    // level's spawn box; the session best carries over, the run's score does not.
    auto switch_level = [&] {
        auto next = drift::next_level(sim.garage().level);
        if (planned && next == drift::Level::TokyoB2) next = drift::Level::OpenDeck;
        start_run(next);
    };
    auto reset_run = [&] { start_run(planned ? drift::Level::OpenDeck : sim.garage().level); };
    auto toggle_pause = [&] {
        if (hud_state.run_end != gfx::RunEnd::None) reset_run();
        else paused = !paused;
    };

    auto poll_events = [&] {
        SDL_Event e;
        while (SDL_PollEvent(&e) != 0) {
            switch (e.type) {
                case SDL_QUIT: running = false; break;
                case SDL_WINDOWEVENT:
                    if (e.window.event == SDL_WINDOWEVENT_MINIMIZED) {
                        minimised = true;
                    } else if (e.window.event == SDL_WINDOWEVENT_RESTORED ||
                               e.window.event == SDL_WINDOWEVENT_SHOWN) {
                        if (minimised) clock.reset();  // forget the time spent minimised
                        minimised = false;
                        size_dirty = true;
                    } else if (e.window.event == SDL_WINDOWEVENT_RESIZED ||
                               e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED ||
                               e.window.event == SDL_WINDOWEVENT_EXPOSED ||
                               e.window.event == SDL_WINDOWEVENT_MAXIMIZED ||
                               e.window.event == SDL_WINDOWEVENT_MOVED ||
                               e.window.event == SDL_WINDOWEVENT_DISPLAY_CHANGED) {
                        size_dirty = true;
                    }
                    if (e.window.event == SDL_WINDOWEVENT_LEAVE || e.window.event == SDL_WINDOWEVENT_FOCUS_LOST)
                        hud_state.hovered = gfx::HudButton::None;
                    if (e.window.event == SDL_WINDOWEVENT_FOCUS_LOST) {
                        // Keys held while focus leaves never send their key-up: drop them, and
                        // let the clock forget the time spent away.
                        if (!window_smoke.enabled()) paused = true;
                        SDL_ResetKeyboard();
                        clock.reset();
                    }
                    break;
                case SDL_MOUSEMOTION:
                case SDL_MOUSEBUTTONDOWN: {
                    const bool motion = e.type == SDL_MOUSEMOTION;
                    if (!hud_layout || (!motion && e.button.button != SDL_BUTTON_LEFT)) break;
                    int ww = 0;
                    int wh = 0;
                    int pw = 0;
                    int ph = 0;
                    SDL_GetWindowSize(window, &ww, &wh);
                    gfx::Renderer::drawable_size(window, &pw, &ph);
                    if (ww <= 0 || wh <= 0) break;
                    // SDL gives window points. The HUD uses drawable pixels.
                    const float x = static_cast<float>(motion ? e.motion.x : e.button.x);
                    const float y = static_cast<float>(motion ? e.motion.y : e.button.y);
                    const float px = x * static_cast<float>(pw) / static_cast<float>(ww);
                    const float py = y * static_cast<float>(ph) / static_cast<float>(wh);
                    hud_state.hovered = gfx::hud_hit(*hud_layout, px, py);
                    if (motion) break;
                    switch (hud_state.hovered) {
                        case gfx::HudButton::Mute: audio.toggle_mute(); break;
                        case gfx::HudButton::Reset: reset_run(); break;
                        case gfx::HudButton::Pause: toggle_pause(); break;
                        case gfx::HudButton::Camera: camera.cycle(); break;
                        case gfx::HudButton::NextFloor: switch_level(); break;
                        case gfx::HudButton::Controls: hud_state.show_help = !hud_state.show_help; break;
                        case gfx::HudButton::Telemetry: hud_state.show_telemetry = !hud_state.show_telemetry; break;
                        case gfx::HudButton::None: break;
                    }
                    break;
                }
                case SDL_CONTROLLERDEVICEADDED:
                    pad.added(e.cdevice.which);
                    break;
                case SDL_CONTROLLERDEVICEREMOVED:
                    pad.removed(e.cdevice.which);
                    break;
                case SDL_CONTROLLERBUTTONDOWN:
                    if (!pad.owns(e.cbutton.which)) break;
                    switch (e.cbutton.button) {
                        case SDL_CONTROLLER_BUTTON_Y: camera.cycle(); break;
                        case SDL_CONTROLLER_BUTTON_B: reset_run(); break;
                        case SDL_CONTROLLER_BUTTON_LEFTSHOULDER: pending_shift = -1; break;
                        case SDL_CONTROLLER_BUTTON_RIGHTSHOULDER: pending_shift = 1; break;
                        case SDL_CONTROLLER_BUTTON_BACK: audio.toggle_mute(); break;
                        case SDL_CONTROLLER_BUTTON_START: toggle_pause(); break;
                        case SDL_CONTROLLER_BUTTON_DPAD_UP: switch_level(); break;
                        default: break;
                    }
                    break;
                case SDL_KEYDOWN:
                    if (e.key.repeat != 0) break;
                    switch (e.key.keysym.sym) {
                        case SDLK_ESCAPE: toggle_pause(); break;
                        case SDLK_r: reset_run(); break;
                        case SDLK_m: audio.toggle_mute(); break;
                        case SDLK_c: camera.cycle(); break;
                        case SDLK_q:
                            if ((e.key.keysym.mod & (KMOD_GUI | KMOD_CTRL)) != 0) {
                                running = false;
                            } else {
                                pending_shift = -1;
                            }
                            break;
                        case SDLK_x: if (!planned) toggle_assist(); break;
                        case SDLK_e: pending_shift = 1; break;
                        case SDLK_t: pending_toggle_auto = true; break;
                        case SDLK_p: toggle_pause(); break;
                        case SDLK_h: hud_state.show_help = !hud_state.show_help; break;
                        case SDLK_g: hud_state.show_telemetry = !hud_state.show_telemetry; break;
                        case SDLK_l: headlights = !headlights; break;
                        case SDLK_k: paint_index = (paint_index + 1) % kFactoryPaints.size(); break;
                        case SDLK_n: switch_level(); break;
                        case SDLK_b:
                            if (planned) break;
                            sim.set_engine_map(sim.params().engine.map == drift::EngineMap::Stock
                                                   ? drift::EngineMap::StreetTune
                                                   : drift::EngineMap::Stock);
                            break;
                        case SDLK_v:
                            if (planned) break;
                            diff_index = (diff_index + 1) % kDiffCycle.size();
                            sim.set_diff(drift::make_diff_preset(kDiffCycle[diff_index]));
                            break;
                        case SDLK_MINUS:
                            key_cam_zoom = std::clamp(key_cam_zoom - 0.25f, -1.0f, 1.0f);
                            break;
                        case SDLK_EQUALS:
                            key_cam_zoom = std::clamp(key_cam_zoom + 0.25f, -1.0f, 1.0f);
                            break;
                        case SDLK_0:
                            key_cam_zoom = 0.0f;
                            break;
                        case SDLK_f: {
                            const bool fs = (SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN_DESKTOP) != 0;
                            SDL_SetWindowFullscreen(window, fs ? 0u : static_cast<Uint32>(SDL_WINDOW_FULLSCREEN_DESKTOP));
                            size_dirty = true;
                            break;
                        }
                        default: break;
                    }
                    break;
                default: break;
            }
        }
    };

    while (running) {
#if defined(__EMSCRIPTEN__)
        wait_for_browser_frame();
#endif
        // One autorelease pool per frame: drawables, render pass descriptors and command
        // buffers handed out autoreleased by Metal are drained here every iteration.
        [[maybe_unused]] gfx::FrameScope frame_scope;

        const Uint64 now = SDL_GetPerformanceCounter();
        const double wall_seconds = static_cast<double>(now - started) / static_cast<double>(freq);
        if (window_smoke.enabled()) {
            window_smoke.finish_if_due(renderer.gpu_errors(), wall_seconds);
            if (window_smoke.complete()) break;
        }

        poll_events();
        if (!running) break;

        // ---- frame timing (integer ns, clamped inside the fixed-step clock) ----------------
        const Uint64 ticks = now - last;
        last = now;
        const std::uint64_t frame_ns = ticks / freq * 1'000'000'000ULL + (ticks % freq) * 1'000'000'000ULL / freq;
        const float frame_dt = std::min(static_cast<float>(frame_ns) * 1e-9f, 0.1f);
        if (frame_dt > 0.0f) fps_avg += (1.0 / static_cast<double>(frame_dt) - fps_avg) * 0.05;

        if (minimised) {
            audio.set_suspended(true);
            pending_shift = 0;
            pending_toggle_auto = false;
            SDL_Delay(16);
            continue;
        }

        // ---- fixed-step physics -------------------------------------------------------------
        double max_impact = 0.0;
        if (route.result.valid() && route.result.wait_for(std::chrono::seconds(0)) != std::future_status::timeout) {
            if (!route.result.get()) {
                hud_state.run_end = gfx::RunEnd::NoRoute;
                paused = true;
            }
        }
        hud_state.planning = route.result.valid();
        if (!paused && !hud_state.planning) {
            const drift::ControlInput sampled =
                (window_smoke.enabled() || options.ai) ? drift::ControlInput{} : sample_input(pad.get());
            const std::uint32_t steps = clock.advance(frame_ns);
            for (std::uint32_t i = 0; i < steps; ++i) {
                if (window_smoke.enabled()) {
                    if (window_smoke.physics_complete()) break;
                    // Dispatch these keys before the next tick, even in the middle of a frame.
                    if (window_smoke.queue_controls(window)) {
                        poll_events();
                        if (!running) break;
                        window_smoke.check_course_change(sim, camera);
                        if (paused || minimised) break;
                    }
                }
                drift::ControlInput in =
                    window_smoke.enabled()
                        ? window_smoke.controls()
                        : planned ? route.driver.next_control()
                        : options.ai ? ai_driver.next_control(sim, camera.physics_camera()) : sampled;
                if (i == 0 && !options.ai) {  // edge-triggered events apply to exactly one step
                    in.shift = pending_shift;
                    in.toggle_auto = pending_toggle_auto;
                    pending_shift = 0;
                    pending_toggle_auto = false;
                }
                sim.step(in);
                if (window_smoke.enabled()) window_smoke.observe(sim);
                best_this_session = std::max(best_this_session, sim.score().combo);
                max_impact = std::max(max_impact, sim.last_impact_impulse());
                if (sim.score().pickup_collected_this_tick) {
                    pickup_pts = sim.score().last_pickup_pts;
                    pickup_at = elapsed;
                }
                if (sim.score().gate_banked_this_tick) {
                    gate_banked_pts = sim.score().last_gate_bank;
                    gate_banked_at = elapsed;
                }
                if (sim.score().early_ramp_penalty) {
                    early_ramp_at = elapsed;
                }
                // The scripted window test deliberately drives into a wall
                // before exercising its other inputs. Playable runs end here.
                if (!window_smoke.enabled()) {
                    if (sim.score().crashed) hud_state.run_end = gfx::RunEnd::Crash;
                    else if (planned && sim.state().floor_index == 0 && sim.score().gate_banked_this_tick)
                        hud_state.run_end = gfx::RunEnd::Finish;
                    else if (planned && route.driver.exhausted()) hud_state.run_end = gfx::RunEnd::NoRoute;
                    if (hud_state.run_end != gfx::RunEnd::None) {
                        paused = true;
                        break;
                    }
                }
            }
            elapsed += static_cast<double>(frame_dt);
        } else {
            // A shift pressed on the pause screen must not fire the moment play resumes.
            pending_shift = 0;
            pending_toggle_auto = false;
        }
        if (!running) break;
        const drift::CarState car = sim.interpolated(paused ? 1.0 : clock.alpha());
        const drift::VehicleParams& vp = sim.params();

        // ---- effects ------------------------------------------------------------------------
        const float fx_dt = paused ? 0.0f : frame_dt;
        const float target_hl = headlights ? 1.0f : 0.0f;
        const float max_step = 4.2f * frame_dt;
        headlight_open += std::clamp(target_hl - headlight_open, -max_step, max_step);
        const WheelSlide slide = analyse_slide(car, vp);
        if (!paused) skids.update(slide);
        const float smoke_ceil = static_cast<float>(
            car.ramp_index >= 0 ? (car.pos_z + 3.2) : (sim.garage().base_z + sim.garage().ceiling_height));
        smoke.update(fx_dt, slide, car, smoke_ceil);
        flames.update(fx_dt, car);
        if (max_impact > 0.5 * vp.mass) {
            const float strength = static_cast<float>(std::min(1.0, max_impact / (vp.mass * 10.0)));
            audio.trigger_impact(strength);
            camera.add_shake(strength);
            impact_flash = std::max(impact_flash, strength);
        }
        impact_flash *= std::exp(-3.0f * frame_dt);
        if (impact_flash < 1e-3f) impact_flash = 0.0f;

        // ---- audio --------------------------------------------------------------------------
        const double speed_ms = drift::length(car.vel);
        const bool on_limiter =
            (car.limiter_cut_timer > 0.0 || car.engine_rpm >= vp.engine.limiter_rpm - 60.0) &&
            car.throttle > 0.1;
        audio.set_engine(static_cast<float>(car.engine_rpm), static_cast<float>(car.throttle),
                         on_limiter, static_cast<float>(car.boost));
        audio.set_tires(paused ? 0.0f : slide.screech, slide.pitch);
        audio.set_motion(static_cast<float>(speed_ms), static_cast<float>(car.yaw_rate));
        audio.set_suspended(paused || hud_state.planning);

        // ---- camera & frame uniforms ------------------------------------------------------
        if (window_smoke.enabled()) {
            window_smoke.resize_if_due(window);
            size_dirty = true;
        }
#if defined(__EMSCRIPTEN__)
        size_dirty = true;
#endif
        if (size_dirty) {
            gfx::Renderer::drawable_size(window, &cached_dw, &cached_dh);  // pixels (Retina-aware)
            SDL_GetWindowSize(window, nullptr, &cached_logical_h);
            renderer.set_drawable_size(static_cast<std::uint32_t>(std::max(cached_dw, 0)),
                                       static_cast<std::uint32_t>(std::max(cached_dh, 0)));
            size_dirty = false;
        }
        const int dw = cached_dw;
        const int dh = cached_dh;
        if (!options.ai || planned) {
            const Uint8* ks = SDL_GetKeyboardState(nullptr);
            float cam_look_x = (ks[SDL_SCANCODE_PERIOD] ? 1.0f : 0.0f) -
                               (ks[SDL_SCANCODE_COMMA] ? 1.0f : 0.0f);
            float cam_zoom_y = key_cam_zoom;
            if (pad.get() != nullptr) {
                const float rx = deadzone(
                    static_cast<float>(SDL_GameControllerGetAxis(pad.get(), SDL_CONTROLLER_AXIS_RIGHTX)) / 32767.0f,
                    0.12f);
                const float ry = deadzone(
                    -static_cast<float>(SDL_GameControllerGetAxis(pad.get(), SDL_CONTROLLER_AXIS_RIGHTY)) / 32767.0f,
                    0.12f);
                if (std::abs(rx) > 0.0f) cam_look_x = rx;
                if (std::abs(ry) > 0.0f) cam_zoom_y = std::clamp(key_cam_zoom + ry, -1.0f, 1.0f);
            }
            camera.set_user_control(cam_look_x, cam_zoom_y);
            camera.update(std::max(fx_dt, 1e-4f), car, sim.garage());
        } else if (paused) {
            camera.update(1e-4f, car, sim.garage());
        }

        if (dw > 0 && dh > 0) {
            const V3 eye = camera.eye();
            const M4 viewm = gfx::look_at(eye, camera.look(), {0, 1, 0});
            const V3 cam_right{viewm.at(0, 0), viewm.at(0, 1), viewm.at(0, 2)};
            const V3 cam_up{viewm.at(1, 0), viewm.at(1, 1), viewm.at(1, 2)};
            const M4 car_ground = car_ground_matrix(car);
            const M4 car_body = car_body_matrix(car, car_ground);
            smoke.build(eye, cam_right, cam_up);
            flames.build(car_body, cam_right, cam_up);

            // HUD.
            const drift::DriftScore& sc = sim.score();
            hud_state.speed_kmh = speed_ms * 3.6;
            hud_state.rpm = car.engine_rpm;
            hud_state.boost = car.boost;
            hud_state.redline = vp.engine.redline_rpm;
            hud_state.gear = car.gear;
            hud_state.manual = car.manual;
            hud_state.combo = sc.combo;
            hud_state.multiplier = sc.multiplier;
            hud_state.total = sc.total;
            best_this_session = gfx::session_best(best_this_session, sc.best_combo, sc.combo);
            if (sc.total > last_total) {
                banked_points = sc.total - last_total;
                banked_at = elapsed;
            }
            last_total = sc.total;
            hud_state.best = best_this_session;
            hud_state.drift_angle = sc.angle_deg;
            hud_state.slip_deg = std::copysign(sc.angle_deg, drift::body_slip_angle(car));
            hud_state.drifting = sc.drifting;
            hud_state.near_pillar = sc.near_pillar;
            hud_state.scraping = sc.scraping;
            hud_state.circling = sc.circling;
            hud_state.zigzagging = sc.zigzagging;
            hud_state.links = sc.links;
            hud_state.floor_changes = sc.floor_changes;
            hud_state.pickups_collected = sc.pickups_collected;
            hud_state.pickups_total = static_cast<int>(sim.pickups().size());
            hud_state.floors_cleared = sc.floors_cleared;
            hud_state.gate_open = sc.gate_open;
            hud_state.pickup_pts = pickup_pts;
            hud_state.pickup_age = elapsed - pickup_at;
            hud_state.gate_banked = gate_banked_pts;
            hud_state.gate_banked_age = elapsed - gate_banked_at;
            hud_state.early_ramp_age = elapsed - early_ramp_at;
            hud_state.banked = banked_points;
            hud_state.banked_age = elapsed - banked_at;
            hud_state.assist = vp.stability_assist > 0.0;
            hud_state.handbrake = car.handbrake > 0.5;
            hud_state.accel_long_g = car.accel_long / 9.81;
            hud_state.accel_lat_g = car.accel_lat / 9.81;
            hud_state.load_ref_n = vp.mass * 9.81 / 4.0;
            for (std::size_t i = 0; i < drift::kWheelCount; ++i) {
                hud_state.wheels[i].load_n = car.load[i];
            }
            hud_state.fps = fps_avg;
            hud_state.physics_hz = static_cast<int>(drift::Simulation::kHz);
            hud_state.muted = audio.muted();
            hud_state.audio_available = audio.is_open();
            if (hud_state.paused != paused) hud_state.hovered = gfx::HudButton::None;
            hud_state.paused = paused;
            hud_state.controller = options.ai || pad.get() != nullptr;
            hud_state.impact_flash = impact_flash;
            hud_state.time_s = elapsed;
            if (hud_state.show_telemetry) fill_telemetry(hud_state, car);
            hud_state.camera_name = camera.name();
            hud_state.paint_name = kFactoryPaints[paint_index].name;
            hud_state.level_name = drift::level_name(sim.garage().level);
            hud_state.floor_code = drift::floor_code(sim.garage().level);
            hud_state.on_ramp = car.ramp_index >= 0;
            hud_state.diff_name = drift::diff_name(vp.diff.type);
            hud_state.engine_map_name = drift::engine_map_name(vp.engine.map);
            hud_layout = &gfx::build_hud_cached(hud, hud_state, static_cast<std::uint32_t>(dw), static_cast<std::uint32_t>(dh));

            const float time_s = static_cast<float>(std::fmod(elapsed, 3600.0));
            obj_props.build(sim.garage(), sim.pickups(), sim.ramp_gate_open(), time_s);
            const gfx::RenderFrame rf = populate_render_frame(
                sim.garage(), vp, car, eye, camera.look(), camera.fov(),
                static_cast<std::uint32_t>(dw), static_cast<std::uint32_t>(dh), time_s,
                headlight_open, paint_index, &skids.vertices(), &smoke.vertices(), &hud, impact_flash,
                static_cast<std::uint32_t>(std::max(0, cached_logical_h)), &flames.vertices(),
                skids.epoch(), skids.write_count(), &viewm, &car_ground, &car_body,
                &obj_props.vertices());
            if (window_smoke.enabled() && window_smoke.capture_due(window)) {
                std::string error;
                if (!renderer.render_window_to_ppm(rf, window_smoke.capture_path(), error)) {
                    throw std::runtime_error(error);
                }
                window_smoke.captured(dw, dh, sim.garage().level);
            } else if (!renderer.render(rf)) {
                SDL_Delay(4);  // no drawable: don't spin
            }
#if defined(__EMSCRIPTEN__)
            if (renderer.gpu_errors() != 0) throw std::runtime_error("WebGL failed to render the game");
#endif
        } else {
            SDL_Delay(16);  // the window has no drawable area yet
        }

    }

    audio.close();
    {
        [[maybe_unused]] gfx::FrameScope frame_scope;
        renderer.shutdown();
    }
    if (window_smoke.enabled() && !window_smoke.complete()) {
        std::fputs("window smoke test ended before completion\n", stderr);
        return 1;
    }
    return 0;
}
