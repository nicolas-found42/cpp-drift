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
    const double cap = kT.mu * fz;
    double peak_seen = 0.0;
    for (int i = 0; i < 20000; ++i) {
        const Slip s{.kappa = (rng.next01() - 0.5) * 4.0, .tan_alpha = (rng.next01() - 0.5) * 3.0,
                     .denom = 1.0};
        const TireForce f = compute_tire_force(s, fz, kT);
        const double mag = std::hypot(f.fx, f.fy);
        CHECK(mag <= cap * (1.0 + 1e-12));
        CHECK(f.utilization >= 0.0);
        CHECK(f.utilization <= 1.0);
        CHECK(f.kx_secant > 0.0);
        peak_seen = std::max(peak_seen, mag);
    }
    CHECK(peak_seen > 0.99 * cap);  // the circle is actually reached
}

TEST_CASE(tire_slip, wheelspin_steals_lateral_grip) {
    const double fz = 3500.0;
    const Slip corner{.kappa = 0.0, .tan_alpha = kT.tan_alpha_peak, .denom = 1.0};
    const Slip spinning{.kappa = 0.6, .tan_alpha = kT.tan_alpha_peak, .denom = 1.0};
    const TireForce a = compute_tire_force(corner, fz, kT);
    const TireForce b = compute_tire_force(spinning, fz, kT);
    CHECK_NEAR(std::abs(a.fy), kT.mu * fz, 1e-6);  // pure lateral at peak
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
