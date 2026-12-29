// drift/vehicle.hpp — rigid-body FD3S RX-7 model: weight transfer, wheel spin, rotary drivetrain.
#pragma once

#include <array>
#include <cstdint>

#include "drift/math.hpp"
#include "drift/tire.hpp"

namespace drift {

enum Wheel : std::size_t { FL = 0, FR = 1, RL = 2, RR = 3 };
inline constexpr std::size_t kWheelCount = 4;

/// Full-boost engine calibration: the default light street tune or the factory Series 8 map.
enum class EngineMap : std::uint8_t { StreetTune = 0, Stock };

struct EngineParams {
    double idle_rpm{950.0};
    double launch_rpm{4600.0};        ///< clutch-slip rpm at full throttle from standstill
    double redline_rpm{8000.0};
    double limiter_rpm{8400.0};
    double limiter_cut_time{0.025};   ///< s of soft-cut limiter pulse (~16-24 Hz cadence)
    double limiter_cut_scale{0.25};   ///< residual torque fraction during rotary cut (1-rotor cut)
    double limiter_full_cut_rpm{100.0};  ///< overshoot past limiter_rpm where all fuel is cut
    double upshift_rpm{7700.0};
    double downshift_rpm{3300.0};
    double shift_time{0.16};          ///< s of torque cut per shift
    double engine_inertia{0.095};     ///< kg m^2, lightweight 13B-REW rotating assembly + flywheel
    double clutch_torque_nm{520.0};   ///< Nm, friction clutch torque capacity (~1.5x peak)
    double engine_brake_nm{28.0};     ///< Nm, authentic 1.3L Wankel low closed-throttle pumping drag
    double free_rev_drag_nm{23.5};    ///< Nm, closed-throttle friction + pumping at 0 rpm, clutch in
    double free_rev_drag_per_rpm{0.00296};  ///< Nm/rpm slope (docs/rotary-free-rev-research.md §4.4)
    double drivetrain_efficiency{0.86};
    double boost_spool_low{0.16};     ///< s, primary turbo spool time constant at low rpm
    double boost_spool_high{0.075};   ///< s, twin-turbo re-spool time constant above 5,000 rpm
    double boost_bov_tau{0.050};      ///< s, blow-off valve plenum dump time constant on lift
    std::array<double, 5> gears{3.483, 2.015, 1.391, 1.000, 0.762};  // FD3S Series 8 5-speed
    double reverse_gear{3.288};
    double final_drive{4.300};        // FD3S Type RS / Spirit R final drive
    // Lightly street-tuned Series 8 13B-REW (~325 PS @ 6800 rpm, 348 Nm @ 5000 rpm):
    // full-boost WOT curve and off-boost atmospheric base curve (linearly interpolated).
    std::array<double, 10> curve_rpm{0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000};
    std::array<double, 10> curve_nm{115, 155, 225, 290, 330, 348, 342, 326, 285, 235};
    std::array<double, 10> curve_na_nm{95, 115, 138, 155, 168, 175, 172, 162, 142, 115};
    EngineMap map{EngineMap::StreetTune};  ///< which calibration curve_nm holds
};

enum class DiffType : std::uint8_t { TwoWayLsd = 0, OnePointFiveWayLsd, Torsen, Spool, Open };

/// WOT torque on EngineParams::curve_rpm (the off-boost curve is the same for both maps).
std::array<double, 10> engine_map_curve(EngineMap map) noexcept;
const char* engine_map_name(EngineMap map) noexcept;

struct DiffParams {
    DiffType type{DiffType::TwoWayLsd};
    double preload_nm{75.0};   ///< static clutch-pack preload (Nm)
    double accel_lock{0.55};   ///< locking torque factor under positive drive torque
    double decel_lock{0.45};   ///< locking torque factor under overrun/engine braking
    double torsen_tbr{3.0};    ///< torque bias ratio for OEM FD3S Torsen T-1
};

DiffParams make_diff_preset(DiffType type) noexcept;
const char* diff_name(DiffType type) noexcept;

struct VehicleParams {
    double mass{1300.0};              ///< kg (FD3S ~1280 kg + driver)
    double yaw_inertia{1690.0};       ///< kg m^2 (front-midship FD3S Dynamic Index ~0.88)
    double wheelbase{2.425};
    double cg_to_front{1.2125};       ///< 50:50 static distribution
    double cg_height{0.46};
    double track_front{1.460};
    double track_rear{1.460};
    double front_roll_share{0.56};    ///< share of sprung lateral load transfer carried by front axle
    double rc_height_front{0.07};     ///< m, FD3S front double-wishbone roll center height
    double rc_height_rear{0.11};      ///< m, FD3S rear multi-link roll center height
    double roll_omega{11.0};          ///< rad/s, ~1.75 Hz FD3S double-wishbone sprung roll freq
    double roll_zeta{0.40};           ///< sprung roll damping ratio (~25% step overshoot)
    double pitch_omega{11.0};         ///< rad/s, ~1.75 Hz sprung pitch natural frequency
    double pitch_zeta{0.48};          ///< sprung pitch damping ratio
    double wheel_radius{0.32};
    double front_wheel_inertia{1.1};  ///< per wheel, kg m^2
    double rear_wheel_inertia{1.05};  ///< per forged 17" rear wheel + halfshaft, kg m^2
    double max_steer{0.72};           ///< rad (~41.3 deg, drift lock; >20 mm front liner clearance)
    double steer_rate{3.8};           ///< rad/s road-wheel slew rate (preserves ~0.19 s center-to-lock)
    double ackermann_factor{0.20};    ///< 0 = parallel, 1 = full Ackermann (mild drift knuckle)
    double caster_trail{0.032};       ///< m, FD3S +6 deg 40 min mechanical caster trail (net of offset)
    double high_speed_steer_scale{0.55}; ///< lock fraction available at 35+ m/s (keyboard aid)
    double countersteer_assist{0.48}; ///< 0..1 SAT/caster-weighted self-alignment toward travel direction
    double stability_assist{0.0};     ///< 0..1 opt-in arcade anti-spin: resists slip past 35 deg, caps yaw rate
    double brake_front_nm{2600.0};    ///< per wheel (67.5% front brake proportioning)
    double brake_rear_nm{1250.0};     ///< per wheel (32.5% rear brake proportioning)
    double handbrake_nm{3200.0};      ///< total, rear axle
    bool abs_enabled{true};           ///< ideal ABS on the foot brake (handbrake bypasses it)
    double drag_coeff{0.34};          ///< 0.5*rho*Cd*A (Series 8 RS Cd=0.31, A=1.79 m^2)
    double rolling_resistance{0.013};
    double half_length{2.143};        ///< collision OBB (4.285 m x 1.760 m)
    double half_width{0.880};
    /// Collision OBB centre, m forward of the CG. The FD3S overhangs are 0.815 m front and
    /// 1.045 m rear (docs/rx7-fd3s-reference-images.md, Q5), so the body's
    /// centre sits 0.115 m behind the 50:50 CG.
    double box_center_x{-0.115};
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
    DiffParams diff{};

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
    double clutch{0.0};     ///< 0..1 (1 = pedal depressed / disengaged for clutch kicks)
    int shift{0};           ///< +1 up / -1 down request (switches to manual)
    bool toggle_auto{false};
    bool analog_steer{false};  ///< true for analog stick: bypasses digital keyboard steer slew
    bool operator==(const ControlInput&) const noexcept = default;
};

struct CarState {
    Vec2 pos{};
    double yaw{0.0};             ///< heading, rad CCW from +x
    Vec2 vel{};                  ///< world-frame velocity of the CG, m/s
    double yaw_rate{0.0};        ///< rad/s CCW
    double steer_angle{0.0};     ///< center road-wheel angle, rad (+ left)
    std::array<double, 2> front_steer{};  ///< FL/FR Ackermann road-wheel angles, rad (+ left)
    std::array<double, kWheelCount> wheel_omega{};   ///< rad/s
    std::array<double, kWheelCount> wheel_angle{};   ///< accumulated spin (render), wrapped
    std::array<double, kWheelCount> load{};          ///< normal load, N
    std::array<double, kWheelCount> slip_ratio{};
    std::array<double, kWheelCount> slip_angle{};     ///< rad
    std::array<double, kWheelCount> utilization{};    ///< 0..1 friction use
    std::array<double, kWheelCount> combined_slip{};    ///< normalized combined slip (1 == peak)
    std::array<double, kWheelCount> tire_deflection_y{};///< m, lateral carcass deflection (SAE 950311)
    double accel_long{0.0};      ///< 2nd-order sprung pitch effective accel (m/s^2)
    double accel_lat{0.0};       ///< 2nd-order sprung roll effective accel (m/s^2)
    double accel_long_rate{0.0}; ///< d(accel_long)/dt (m/s^3)
    double accel_lat_rate{0.0};  ///< d(accel_lat)/dt (m/s^3)
    double inst_accel_lat{0.0};  ///< instantaneous lateral accel for geometric roll-center transfer
    double sat_nm{0.0};          ///< front steering self-aligning torque (pneumatic + caster, N m)
    double engine_rpm{950.0};
    double clutch_rpm{950.0};
    double boost{0.0};              ///< 0..1 sequential twin-turbo boost pressure
    double clutch_engage{1.0};      ///< 0..1 current clutch plate engagement
    double diff_lock_nm{0.0};       ///< Nm internal differential locking torque transfer
    double limiter_cut_timer{0.0};  ///< remaining fuel-cut window when rev limiter triggers
    double throttle{0.0};           ///< applied (shaped) controls, kept for audio/HUD
    double brake{0.0};
    double handbrake{0.0};
    int gear{1};                 ///< -1 reverse, 1..5
    bool manual{false};
    double shift_timer{0.0};
    double pos_z{0.0};           ///< road elevation in connected tower (m)
    double road_pitch{0.0};      ///< road slope along heading (+ = climbing, rad)
    double road_roll{0.0};       ///< road cross-slope along car left (+ = left higher, rad)
    int floor_index{0};          ///< active floor index (0 = B2F .. 6 = RF)
    int ramp_index{-1};          ///< active ramp index (0..5), or -1 on a flat floor
    bool operator==(const CarState&) const noexcept = default;
};

/// Static + transferred normal loads for the four wheels.
/// a_long: body-frame longitudinal acceleration (+ accelerating), a_lat: lateral (+ toward left).
/// Guarantees: every load >= 0, finite, and the sum equals m*g (conservation), even for NaN or
/// absurd accelerations.
std::array<double, kWheelCount> compute_wheel_loads(const VehicleParams& p, double a_long,
                                                    double a_lat) noexcept;

/// Dynamic normal loads combining instantaneous roll-center geometric transfer (a_lat_inst) with
/// 2nd-order sprung body pitch/roll elastic transfer (a_long_sprung, a_lat_sprung).
std::array<double, kWheelCount> compute_dynamic_wheel_loads(const VehicleParams& p,
                                                            double a_long_sprung,
                                                            double a_lat_sprung,
                                                            double a_lat_inst) noexcept;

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
/// `grade_accel` is world-plan gravitational acceleration on a sloped ramp ({0, 0} on flat floors).
void step_vehicle(const VehicleParams& p, CarState& s, const ControlInput& in, double dt,
                  const std::array<double, kWheelCount>& surface_grip = {1.0, 1.0, 1.0, 1.0},
                  Vec2 grade_accel = {}) noexcept;

/// Interpolate render-relevant fields between two physics states (alpha in [0,1]).
CarState interpolate(const CarState& a, const CarState& b, double alpha) noexcept;

}  // namespace drift
