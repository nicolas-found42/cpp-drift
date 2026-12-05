// drift/vehicle.hpp — rigid-body FD3S RX-7 model: weight transfer, wheel spin, rotary drivetrain.
#pragma once

#include <array>
#include <cstdint>

#include "drift/math.hpp"
#include "drift/tire.hpp"

namespace drift {

enum Wheel : std::size_t { FL = 0, FR = 1, RL = 2, RR = 3 };
inline constexpr std::size_t kWheelCount = 4;

struct EngineParams {
    double idle_rpm{950.0};
    double launch_rpm{4800.0};     ///< clutch-slip rpm at full throttle from standstill
    double redline_rpm{8000.0};
    double limiter_rpm{8400.0};
    double limiter_cut_time{0.025};   ///< s of soft-cut limiter pulse (~16-24 Hz cadence)
    double limiter_cut_scale{0.25};   ///< residual torque fraction during rotary cut (1-rotor cut)
    double upshift_rpm{7700.0};
    double downshift_rpm{3300.0};
    double shift_time{0.16};       ///< s of torque cut per shift
    double engine_brake_nm{45.0};
    double drivetrain_efficiency{0.86};
    std::array<double, 5> gears{3.483, 2.015, 1.391, 1.000, 0.762};  // FD3S 5-speed
    double reverse_gear{3.288};
    double final_drive{4.300};
    // Torque curve of a lightly built 13B-REW (rpm, Nm), linearly interpolated.
    std::array<double, 10> curve_rpm{0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000};
    std::array<double, 10> curve_nm{150, 185, 235, 290, 340, 375, 380, 360, 315, 260};
};

struct VehicleParams {
    double mass{1300.0};              ///< kg (FD3S ~1280 kg + driver)
    double yaw_inertia{1750.0};       ///< kg m^2
    double wheelbase{2.425};
    double cg_to_front{1.2125};       ///< 50:50 static distribution
    double cg_height{0.46};
    double track_front{1.460};
    double track_rear{1.460};
    double front_roll_share{0.56};    ///< share of lateral load transfer carried by front axle
    double load_lag{0.06};            ///< s, suspension time constant for load transfer
    double wheel_radius{0.32};
    double front_wheel_inertia{1.1};  ///< per wheel, kg m^2
    double rear_axle_inertia{3.2};    ///< both rear wheels + reflected driveline (locked diff)
    double max_steer{0.64};           ///< rad (~37 deg, drift lock)
    double steer_rate{3.4};           ///< rad/s road-wheel slew rate
    double high_speed_steer_scale{0.55}; ///< lock fraction available at 35+ m/s (keyboard aid)
    double countersteer_assist{0.55}; ///< 0..1 caster-like self-alignment toward travel direction
    double brake_front_nm{2400.0};    ///< per wheel
    double brake_rear_nm{1500.0};     ///< per wheel
    double handbrake_nm{3200.0};      ///< total, rear axle
    bool abs_enabled{true};           ///< ideal ABS on the foot brake (handbrake bypasses it)
    double drag_coeff{0.36};          ///< 0.5*rho*Cd*A
    double rolling_resistance{0.013};
    double half_length{2.143};        ///< collision OBB (4.285 m x 1.760 m)
    double half_width{0.880};
    TireParams tire_front{};
    TireParams tire_rear{.mu = 0.94,
                         .mu_long_scale = 1.05,
                         .shape_c = 1.39,
                         .shape_e = -0.55,
                         .kappa_peak = 0.11,
                         .tan_alpha_peak = 0.15,
                         .nominal_load = 3188.25,
                         .load_sensitivity = 0.15,
                         .mu_load_floor = 0.60,
                         .mu_load_ceil = 1.15,
                         .peak_slip_load_gain = 0.14,
                         .relax_length_y = 0.18,
                         .v_low = 0.6};
    EngineParams engine{};

    double cg_to_rear() const noexcept { return wheelbase - cg_to_front; }
    /// Wheel contact position in body frame (x forward, y left), relative to the CG.
    Vec2 wheel_offset(std::size_t w) const noexcept {
        const double x = (w < 2) ? cg_to_front : -cg_to_rear();
        const double t = (w < 2) ? track_front : track_rear;
        const double y = (w % 2 == 0) ? 0.5 * t : -0.5 * t;
        return {x, y};
    }
};

/// Driver controls after input shaping. All ranges are clamped by the simulation.
struct ControlInput {
    double throttle{0.0};   ///< 0..1
    double brake{0.0};      ///< 0..1 (also selects reverse at a standstill)
    double steer{0.0};      ///< -1 (right) .. +1 (left)
    double handbrake{0.0};  ///< 0..1
    int shift{0};           ///< +1 up / -1 down request (switches to manual)
    bool toggle_auto{false};
    bool operator==(const ControlInput&) const noexcept = default;
};

struct CarState {
    Vec2 pos{};
    double yaw{0.0};             ///< heading, rad CCW from +x
    Vec2 vel{};                  ///< world-frame velocity of the CG, m/s
    double yaw_rate{0.0};        ///< rad/s CCW
    double steer_angle{0.0};     ///< road-wheel angle, rad (+ left)
    std::array<double, kWheelCount> wheel_omega{};   ///< rad/s
    std::array<double, kWheelCount> wheel_angle{};   ///< accumulated spin (render), wrapped
    std::array<double, kWheelCount> load{};          ///< normal load, N
    std::array<double, kWheelCount> slip_ratio{};
    std::array<double, kWheelCount> slip_angle{};     ///< rad
    std::array<double, kWheelCount> utilization{};    ///< 0..1 friction use
    std::array<double, kWheelCount> combined_slip{};    ///< normalized combined slip (1 == peak)
    std::array<double, kWheelCount> tire_deflection_y{};///< m, lateral carcass deflection (SAE 950311)
    double accel_long{0.0};      ///< filtered body-frame accelerations used for load transfer
    double accel_lat{0.0};
    double engine_rpm{950.0};
    double clutch_rpm{950.0};
    double limiter_cut_timer{0.0};  ///< remaining fuel-cut window when rev limiter triggers
    double throttle{0.0};        ///< applied (shaped) controls, kept for audio/HUD
    double brake{0.0};
    double handbrake{0.0};
    int gear{1};                 ///< -1 reverse, 1..5
    bool manual{false};
    double shift_timer{0.0};
    bool operator==(const CarState&) const noexcept = default;
};

/// Static + transferred normal loads for the four wheels.
/// a_long: body-frame longitudinal acceleration (+ accelerating), a_lat: lateral (+ toward left).
/// Guarantees: every load >= 0, finite, and the sum equals m*g (conservation), even for NaN or
/// absurd accelerations.
std::array<double, kWheelCount> compute_wheel_loads(const VehicleParams& p, double a_long,
                                                    double a_lat) noexcept;

/// Engine torque at crankshaft for given rpm at full throttle (Nm).
double engine_torque_curve(const EngineParams& e, double rpm) noexcept;

/// Fresh car at rest at the given pose, with static loads and idle engine.
CarState make_rest_state(const VehicleParams& p, Vec2 pos, double yaw) noexcept;

/// Body-frame velocity (x forward, y left).
inline Vec2 local_velocity(const CarState& s) noexcept { return rotate(s.vel, -s.yaw); }

/// Body slip angle beta = atan2(v_lat, v_long); 0 below 0.5 m/s.
double body_slip_angle(const CarState& s) noexcept;

/// One fixed step of vehicle dynamics (no collision). Deterministic: identical inputs give
/// bit-identical outputs. `surface_grip` scales per-wheel road friction (1.0 on uniform concrete).
void step_vehicle(const VehicleParams& p, CarState& s, const ControlInput& in, double dt,
                  const std::array<double, kWheelCount>& surface_grip = {1.0, 1.0, 1.0,
                                                                         1.0}) noexcept;

/// Interpolate render-relevant fields between two physics states (alpha in [0,1]).
CarState interpolate(const CarState& a, const CarState& b, double alpha) noexcept;

}  // namespace drift
