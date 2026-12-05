// (2b) Drift behaviour: peak-grip saturation into oversteer, sustainable slides, counter-steer
// recovery, handbrake initiation and ABS.
#include <cmath>

#include "scenarios.hpp"
#include "testing.hpp"

using namespace drift;
using scen::deg;

namespace {

double rear_combined_slip(const VehicleParams& p, const CarState& c) {
    const auto comb = [&](std::size_t w) {
        return std::hypot(c.slip_ratio[w] / p.tire_rear.kappa_peak,
                          std::tan(c.slip_angle[w]) / p.tire_rear.tan_alpha_peak);
    };
    return 0.5 * (comb(RL) + comb(RR));
}

}  // namespace

TEST_CASE(drift, grip_cornering_stays_below_peak_then_power_saturates_rear) {
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 12.0);
    // Gentle, steady cornering: the rear stays on the rising (grip) side of the curve.
    scen::run(s, {.throttle = 0.2, .steer = 0.25}, 2.0);
    CHECK(rear_combined_slip(s.params(), s.state()) < 1.0);
    CHECK(std::abs(deg(body_slip_angle(s.state()))) < 6.0);
    CHECK(s.state().yaw_rate > 0.1);

    // Full throttle: rear passes peak (combined slip > 1) and the body slip angle builds.
    bool saturated = false;
    double min_beta = 0.0;
    for (int i = 0; i < static_cast<int>(1.5 * Simulation::kHz); ++i) {
        s.step({.throttle = 1.0, .steer = 0.6});
        saturated = saturated || rear_combined_slip(s.params(), s.state()) > 1.5;
        min_beta = std::min(min_beta, deg(body_slip_angle(s.state())));
    }
    CHECK(saturated);
    CHECK(s.state().utilization[RL] > 0.8);
    CHECK(min_beta < -15.0);  // tail out to the right in a left-hand corner = oversteer
}

TEST_CASE(drift, slide_is_sustainable_with_throttle_and_steering_modulation) {
    Simulation s = scen::establish_drift(2.0);
    double min_beta = 0.0;
    double max_beta = -180.0;
    double min_speed = 1e9;
    double yaw_travel = 0.0;
    for (int i = 0; i < static_cast<int>(6.0 * Simulation::kHz); ++i) {
        s.step(scen::drift_driver(s.state()));
        const double b = deg(body_slip_angle(s.state()));
        min_beta = std::min(min_beta, b);
        max_beta = std::max(max_beta, b);
        min_speed = std::min(min_speed, length(s.state().vel));
        yaw_travel += s.state().yaw_rate * Simulation::kDt;
    }
    CHECK_MSG(min_beta > -65.0, "min beta %.1f (spun)", min_beta);
    CHECK_MSG(max_beta < -12.0, "max beta %.1f (slide collapsed)", max_beta);
    CHECK(min_speed > 4.0);
    CHECK(yaw_travel > kPi);  // still rotating around the corner, i.e. a real drift
    CHECK(s.score().combo > 0.0 || s.score().total > 0.0);
}

TEST_CASE(drift, countersteer_and_lift_recovers_the_slide) {
    Simulation s = scen::establish_drift(3.0);
    REQUIRE(deg(body_slip_angle(s.state())) < -12.0);
    int recovered_at = -1;
    for (int i = 0; i < static_cast<int>(3.0 * Simulation::kHz); ++i) {
        s.step({.throttle = 0.0, .steer = -0.25});
        if (recovered_at < 0 && std::abs(deg(body_slip_angle(s.state()))) < 10.0) recovered_at = i;
        if (recovered_at >= 0) CHECK(std::abs(deg(body_slip_angle(s.state()))) < 12.0);
    }
    REQUIRE(recovered_at >= 0);
    CHECK(static_cast<double>(recovered_at) * Simulation::kDt < 1.5);
    CHECK(std::abs(s.state().yaw_rate) < 1.0);
    CHECK(length(s.state().vel) > 3.0);  // recovered while still driving, not by stopping
}

TEST_CASE(drift, holding_lock_and_full_throttle_spins_without_countersteer) {
    Simulation s = scen::establish_drift(3.0);
    double worst = 0.0;
    for (int i = 0; i < static_cast<int>(1.5 * Simulation::kHz); ++i) {
        s.step({.throttle = 1.0, .steer = 1.0});
        worst = std::max(worst, std::abs(deg(body_slip_angle(s.state()))));
    }
    CHECK_MSG(worst > 90.0, "worst |beta| %.1f", worst);  // counter-steer genuinely matters
}

TEST_CASE(drift, hands_off_caster_assist_self_aligns) {
    Simulation s = scen::establish_drift(3.0);
    scen::run(s, {.throttle = 0.15}, 2.5);
    CHECK(std::abs(deg(body_slip_angle(s.state()))) < 3.0);
    CHECK(std::abs(s.state().yaw_rate) < 0.2);
}

TEST_CASE(drift, handbrake_locks_rear_and_initiates_rotation) {
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 13.0);
    scen::run(s, {.steer = 0.6}, 0.15);
    const double yaw_rate_before = s.state().yaw_rate;
    scen::run(s, {.steer = 0.6, .handbrake = 1.0}, 0.5);
    CHECK(s.state().wheel_omega[RL] == 0.0);  // locked: handbrake bypasses ABS
    CHECK(s.state().yaw_rate > yaw_rate_before + 0.3);
    CHECK(deg(body_slip_angle(s.state())) < -10.0);
}

TEST_CASE(drift, abs_braking_keeps_fronts_rolling_and_steerable) {
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 20.0, 8.0);
    const Vec2 start = s.state().pos;
    double min_front_slip = 0.0;
    double yaw0 = s.state().yaw;
    int n = 0;
    while (length(s.state().vel) > 0.5 && n < static_cast<int>(6.0 * Simulation::kHz)) {
        s.step({.brake = 1.0, .steer = 0.3});
        if (length(s.state().vel) > 2.0) {
            min_front_slip = std::min(min_front_slip, s.state().slip_ratio[FL]);
        }
        ++n;
    }
    CHECK(min_front_slip > -0.2);  // never locked
    CHECK(length(s.state().pos - start) < 32.0);
    CHECK(std::abs(wrap_angle(s.state().yaw - yaw0)) > 0.15);  // steered while braking
}
