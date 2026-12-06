// (2a) Tire slip computation, low-speed stability and friction-circle saturation.
#include <cmath>
#include <limits>

#include "scenarios.hpp"
#include "testing.hpp"

using namespace drift;

namespace {
const TireParams kT{};
}

TEST_CASE(tire_slip, longitudinal_and_lateral_slip_values) {
    const double denom = std::sqrt(20.0 * 20.0 + kT.v_low * kT.v_low);
    const Slip drive = compute_slip(20.0, 0.0, 22.0, kT);
    CHECK_NEAR(drive.kappa, 2.0 / denom, 1e-12);
    CHECK_NEAR(drive.tan_alpha, 0.0, 1e-15);
    const Slip locked = compute_slip(20.0, 0.0, 0.0, kT);
    CHECK_NEAR(locked.kappa, -20.0 / denom, 1e-12);
    CHECK(locked.kappa < -0.99);
    const Slip rolling = compute_slip(20.0, 0.0, 20.0, kT);
    CHECK(rolling.kappa == 0.0);
    const Slip side = compute_slip(20.0, 2.0, 20.0, kT);
    CHECK_NEAR(side.tan_alpha, 2.0 / denom, 1e-12);
    // Reversing: slip ratio keeps its physical sign (wheel faster backwards -> negative).
    const Slip rev = compute_slip(-10.0, 0.0, -11.0, kT);
    CHECK(rev.kappa < 0.0);
}

TEST_CASE(tire_slip, zero_velocity_is_exactly_zero_and_finite) {
    const Slip z = compute_slip(0.0, 0.0, 0.0, kT);
    CHECK(z.kappa == 0.0);
    CHECK(z.tan_alpha == 0.0);
    CHECK_NEAR(z.denom, kT.v_low, 1e-15);
    const TireForce f = compute_tire_force(z, 3000.0, kT);
    CHECK(f.fx == 0.0);
    CHECK(f.fy == 0.0);
    CHECK(std::isfinite(f.kx_secant));
    const double tiny = std::numeric_limits<double>::denorm_min();
    const Slip t = compute_slip(tiny, -tiny, tiny, kT);
    CHECK(std::isfinite(t.kappa));
    CHECK(std::isfinite(t.tan_alpha));
}

TEST_CASE(tire_slip, slip_is_lipschitz_continuous_through_standstill) {
    // Sweep vx across zero: without regularization kappa = (wr - vx)/|vx| explodes. Here
    // adjacent samples may differ by at most |dv| / v_low (denominator never below v_low).
    const double dv = 1e-4;
    Slip prev = compute_slip(-1.0, 0.3, 0.2, kT);
    double max_jump = 0.0;
    for (int i = 1; i <= 20000; ++i) {
        const double vx = -1.0 + dv * static_cast<double>(i);
        const Slip s = compute_slip(vx, 0.3, 0.2, kT);
        max_jump = std::max(max_jump, std::abs(s.kappa - prev.kappa));
        max_jump = std::max(max_jump, std::abs(s.tan_alpha - prev.tan_alpha));
        CHECK(std::abs(s.kappa) <= (1.2 + 0.2) / kT.v_low + 1e-12);
        prev = s;
    }
    CHECK(max_jump <= 2.0 * dv / kT.v_low);
}

TEST_CASE(tire_slip, magic_formula_peaks_at_unity_then_saturates_to_sliding_grip) {
    CHECK_NEAR(magic_formula(1.0, kT), 1.0, 1e-12);
    CHECK(magic_formula(0.0, kT) == 0.0);
    double prev = 0.0;
    for (int i = 1; i <= 100; ++i) {  // rising edge
        const double v = magic_formula(0.01 * static_cast<double>(i), kT);
        CHECK(v > prev);
        prev = v;
    }
    for (int i = 1; i <= 200; ++i) {  // falling edge, never below the sliding asymptote
        const double v = magic_formula(1.0 + 0.1 * static_cast<double>(i), kT);
        CHECK(v < prev + 1e-15);
        CHECK(v >= sliding_ratio(kT) - 1e-12);
        prev = v;
    }
    CHECK_NEAR(magic_formula(1e6, kT), sliding_ratio(kT), 1e-5);
    CHECK_NEAR(magic_formula(-0.7, kT), -magic_formula(0.7, kT), 1e-15);
    CHECK(sliding_ratio(kT) > 0.75);  // enough sliding grip to hold a controllable slide
    CHECK(sliding_ratio(kT) < 0.95);  // but a real drop past the peak (oversteer is possible)
}

TEST_CASE(tire_slip, force_never_exceeds_friction_circle) {
    scen::Lcg rng{};
    const double fz = 4000.0;
    const double cap_y = effective_mu(fz, kT) * fz;
    const double cap_x = cap_y * kT.mu_long_scale;
    double peak_ellipse = 0.0;
    for (int i = 0; i < 20000; ++i) {
        const Slip s{.kappa = (rng.next01() - 0.5) * 4.0, .tan_alpha = (rng.next01() - 0.5) * 3.0,
                     .denom = 1.0};
        const TireForce f = compute_tire_force(s, fz, kT);
        const double norm = std::hypot(f.fx / cap_x, f.fy / cap_y);
        CHECK(norm <= 1.0 + 1e-12);
        CHECK(f.utilization >= 0.0);
        CHECK(f.utilization <= 1.0);
        CHECK(f.kx_secant > 0.0);
        peak_ellipse = std::max(peak_ellipse, norm);
    }
    CHECK(peak_ellipse > 0.99);  // the friction ellipse boundary is actually reached
}

TEST_CASE(tire_slip, wheelspin_steals_lateral_grip) {
    const double fz = 3500.0;
    const double ta_peak = effective_tan_alpha_peak(fz, kT);
    const Slip corner{.kappa = 0.0, .tan_alpha = ta_peak, .denom = 1.0};
    const Slip spinning{.kappa = 0.6, .tan_alpha = ta_peak, .denom = 1.0};
    const TireForce a = compute_tire_force(corner, fz, kT);
    const TireForce b = compute_tire_force(spinning, fz, kT);
    CHECK_NEAR(std::abs(a.fy), effective_mu(fz, kT) * fz, 1e-6);  // pure lateral at peak
    CHECK(std::abs(b.fy) < 0.35 * std::abs(a.fy));  // power-oversteer mechanism
    CHECK(b.fx > 0.0);
    CHECK(a.fy < 0.0);  // opposes leftward sliding
}

TEST_CASE(tire_slip, degenerate_loads_and_nan_slip_give_zero_force) {
    const Slip s{.kappa = 0.2, .tan_alpha = 0.1, .denom = 1.0};
    for (double fz : {0.0, -100.0, std::numeric_limits<double>::quiet_NaN()}) {
        const TireForce f = compute_tire_force(s, fz, kT);
        CHECK(f.fx == 0.0);
        CHECK(f.fy == 0.0);
    }
    const Slip bad{.kappa = std::numeric_limits<double>::quiet_NaN(), .tan_alpha = 0.0,
                   .denom = 1.0};
    const TireForce f = compute_tire_force(bad, 3000.0, kT);
    CHECK(f.fx == 0.0);
    CHECK(f.fy == 0.0);
}

TEST_CASE(tire_slip, car_at_rest_stays_exactly_at_rest) {
    Simulation s(VehicleParams{}, scen::skidpad());
    const CarState start = s.state();
    scen::run(s, {}, 10.0);
    CHECK(s.state().pos == start.pos);
    CHECK(s.state().vel == Vec2{});
    CHECK(s.state().yaw == start.yaw);
    CHECK(s.state().yaw_rate == 0.0);
}

TEST_CASE(tire_slip, creeping_motion_decays_without_spikes) {
    Simulation s(VehicleParams{}, scen::skidpad());
    CarState c = s.state();
    c.vel = {1e-4, -2e-4};
    c.yaw_rate = 3e-4;
    s.set_state(c);
    double max_dv = 0.0;
    double max_speed = 0.0;
    double prev_speed = length(c.vel);
    for (int i = 0; i < static_cast<int>(8.0 * Simulation::kHz); ++i) {
        const Vec2 v0 = s.state().vel;
        s.step({});
        const double speed = length(s.state().vel);
        max_dv = std::max(max_dv, length(s.state().vel - v0));
        max_speed = std::max(max_speed, speed);
        CHECK(is_finite(s.state().vel));
        if (i > static_cast<int>(0.5 * Simulation::kHz)) CHECK(speed <= prev_speed);  // monotone
        prev_speed = speed;
    }
    CHECK(max_dv < 1e-3);
    CHECK(max_speed <= 3e-4);
    CHECK(length(s.state().vel) < 5e-6);
    CHECK(std::abs(s.state().yaw_rate) < 1e-9);
}

TEST_CASE(tire_slip, standing_start_wheelspin_is_bounded) {
    Simulation s(VehicleParams{}, scen::skidpad());
    double max_accel = 0.0;
    double max_kappa = 0.0;
    for (int i = 0; i < static_cast<int>(3.0 * Simulation::kHz); ++i) {
        const Vec2 v0 = s.state().vel;
        s.step({.throttle = 1.0});
        max_accel = std::max(max_accel, length(s.state().vel - v0) * Simulation::kHz);
        max_kappa = std::max(max_kappa, std::abs(s.state().slip_ratio[RL]));
        CHECK(is_finite(s.state().pos));
    }
    CHECK(max_accel < 1.2 * kGravity);  // traction-limited: no impulsive force spikes
    CHECK(max_kappa < 50.0);
    CHECK(s.state().vel.x > 8.0);       // and it actually launches
    CHECK(std::abs(s.state().vel.y) < 1e-9);
}

TEST_CASE(tire_slip, load_sensitivity_reduces_axle_grip_under_lateral_load_transfer) {
    const double fz0 = kT.nominal_load;
    CHECK(effective_mu(fz0 * 0.5, kT) > effective_mu(fz0, kT));
    CHECK(effective_mu(fz0, kT) > effective_mu(fz0 * 1.6, kT));

    // Quadratic grip-loss theorem: transferring dF across an equal-slip axle strictly reduces
    // total peak lateral capacity compared to symmetric loads.
    const double df = 1900.0;  // ~0.85 g front axle lateral transfer
    const auto peak_lat = [&](double fz) {
        const Slip s{.kappa = 0.0, .tan_alpha = effective_tan_alpha_peak(fz, kT), .denom = 1.0};
        return std::abs(compute_tire_force(s, fz, kT).fy);
    };
    const double symmetric_axle = 2.0 * peak_lat(fz0);
    const double transferred_axle = peak_lat(fz0 - df) + peak_lat(fz0 + df);
    CHECK_MSG(transferred_axle < symmetric_axle * 0.96,
              "load sensitivity axle loss too small: %.1f vs %.1f N", transferred_axle,
              symmetric_axle);
    // Larger transfer (higher roll share) incurs strictly greater axle grip loss.
    const double stiffer_axle = peak_lat(fz0 - 2300.0) + peak_lat(fz0 + 2300.0);
    CHECK(stiffer_axle < transferred_axle);
}

TEST_CASE(tire_slip, curvature_e_preserves_unity_peak_and_low_speed_accuracy) {
    for (const double e : {-0.85, -0.55, 0.0, 0.45}) {
        TireParams tp = kT;
        tp.shape_e = e;
        CHECK_NEAR(magic_formula(1.0, tp), 1.0, 1e-12);
        CHECK_NEAR(magic_formula(-0.6, tp), -magic_formula(0.6, tp), 1e-15);
        CHECK_NEAR(magic_formula(1e6, tp), sliding_ratio(tp), 1e-4);
    }
    // Slip attenuation at 4 m/s tight garage turn and 75 deg drift (vx=3.11) stays under 2.5%.
    const double atten_4 = 1.0 - 4.0 / compute_slip(4.0, 0.0, 4.0, kT).denom;
    const double atten_drift = 1.0 - 3.11 / compute_slip(3.11, -11.59, 3.11, kT).denom;
    CHECK(atten_4 < 0.02);
    CHECK(atten_drift < 0.025);

    // Transient lateral carcass deflection builds smoothly over relaxation length on turn-in.
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 10.0, 4.0);
    const double u0 = s.state().tire_deflection_y[FL];
    s.step({.throttle = 0.2, .steer = 0.8});
    const double u1 = s.state().tire_deflection_y[FL];
    scen::run(s, {.throttle = 0.2, .steer = 0.8}, 0.08);
    const double u_later = s.state().tire_deflection_y[FL];
    CHECK(std::abs(u0) < 1e-6);
    CHECK(std::abs(u1) < std::abs(u_later));
}

TEST_CASE(tire_slip, garage_surface_grip_map_is_bounded_and_deterministic) {
    const Garage pad = scen::skidpad();
    CHECK_NEAR(surface_grip_at(pad, {0.0, 0.0}), 1.0, 1e-12);
    CHECK_NEAR(surface_grip_at(pad, {15.0, 23.0}), 1.0, 1e-12);

    const Garage g = make_tokyo_garage();
    double min_grip = 2.0;
    double max_grip = 0.0;
    double lane_sum = 0.0;
    int lane_n = 0;
    double stall_sum = 0.0;
    int stall_n = 0;
    for (int ix = -32; ix <= 32; ix += 2) {
        for (int iy = -24; iy <= 24; iy += 2) {
            const Vec2 pt{static_cast<double>(ix), static_cast<double>(iy)};
            const double m = surface_grip_at(g, pt);
            CHECK(std::isfinite(m));
            CHECK(m >= 0.72 && m <= 1.0001);
            CHECK(m == surface_grip_at(g, pt));  // deterministic
            min_grip = std::min(min_grip, m);
            max_grip = std::max(max_grip, m);
            if (std::abs(iy) >= 7 && std::abs(iy) <= 19) {
                lane_sum += m;
                ++lane_n;
            } else if (std::abs(iy) >= 22 && std::abs(ix) <= 32) {
                stall_sum += m;
                ++stall_n;
            }
        }
    }
    CHECK(max_grip - min_grip > 0.12);  // real surface contrast across lanes, bays, and sheen
    CHECK(lane_sum / static_cast<double>(lane_n) > stall_sum / static_cast<double>(stall_n) + 0.04);
    CHECK_NEAR(surface_grip_at(g, {std::numeric_limits<double>::quiet_NaN(), 0.0}), 1.0, 1e-12);
}

TEST_CASE(tire_slip, pneumatic_trail_collapses_near_peak_slip_angle) {
    const double fz = kT.nominal_load;
    const TireForce f0 = compute_tire_force({.kappa = 0.0, .tan_alpha = 0.0, .denom = 10.0}, fz, kT);
    const TireForce f_small =
        compute_tire_force({.kappa = 0.0, .tan_alpha = -0.05, .denom = 10.0}, fz, kT);
    const TireForce f_peak =
        compute_tire_force({.kappa = 0.0, .tan_alpha = -kT.tan_alpha_peak, .denom = 10.0}, fz, kT);
    CHECK_NEAR(f0.pneumatic_trail_m, kT.pneumatic_trail, 1e-12);
    CHECK_NEAR(f0.mz, 0.0, 1e-12);
    // At small negative slip angle (leftward Fy > 0), trail is positive and Mz opposes steering (< 0).
    CHECK(f_small.fy > 0.0);
    CHECK(f_small.pneumatic_trail_m > 0.015);
    CHECK(f_small.mz < -15.0);
    // By peak slip angle (~8.5 deg), pneumatic trail has collapsed past zero.
    CHECK(f_peak.pneumatic_trail_m < 0.005);
}
