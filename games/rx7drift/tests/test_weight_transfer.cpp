// (1) Weight transfer: longitudinal + lateral load shift, conservation, clamping, NaN safety.
#include <cmath>
#include <limits>

#include "scenarios.hpp"
#include "testing.hpp"

using namespace drift;

namespace {

double sum4(const std::array<double, 4>& a) { return a[0] + a[1] + a[2] + a[3]; }

const VehicleParams kP{};
const double kWeight = kP.mass * kGravity;

}  // namespace

TEST_CASE(weight_transfer, static_loads_match_cg_position) {
    const auto load = compute_wheel_loads(kP, 0.0, 0.0);
    const double front_axle = kWeight * kP.cg_to_rear() / kP.wheelbase;
    CHECK_NEAR(load[FL] + load[FR], front_axle, 1e-9);
    CHECK_NEAR(load[RL] + load[RR], kWeight - front_axle, 1e-9);
    CHECK_NEAR(load[FL], load[FR], 1e-12);
    CHECK_NEAR(load[RL], load[RR], 1e-12);
    CHECK_NEAR(sum4(load), kWeight, 1e-9);
}

TEST_CASE(weight_transfer, braking_shifts_load_forward_by_m_a_h_over_l) {
    const double a = -9.0;  // ~0.92 g braking
    const auto st = compute_wheel_loads(kP, 0.0, 0.0);
    const auto load = compute_wheel_loads(kP, a, 0.0);
    const double expected = 0.5 * kP.mass * std::abs(a) * kP.cg_height / kP.wheelbase;
    CHECK(load[FL] > st[FL]);
    CHECK(load[RL] < st[RL]);
    CHECK_NEAR(load[FL] - st[FL], expected, 1e-9);
    CHECK_NEAR(st[RR] - load[RR], expected, 1e-9);
    CHECK_NEAR(load[FL], load[FR], 1e-12);  // no lateral component
    CHECK_NEAR(sum4(load), kWeight, 1e-9);
}

TEST_CASE(weight_transfer, acceleration_shifts_load_rearward) {
    const double a = 5.0;
    const auto st = compute_wheel_loads(kP, 0.0, 0.0);
    const auto load = compute_wheel_loads(kP, a, 0.0);
    const double expected = 0.5 * kP.mass * a * kP.cg_height / kP.wheelbase;
    CHECK(load[RL] > st[RL]);
    CHECK(load[FR] < st[FR]);
    CHECK_NEAR(load[RR] - st[RR], expected, 1e-9);
    CHECK_NEAR(sum4(load), kWeight, 1e-9);
}

TEST_CASE(weight_transfer, cornering_shifts_load_to_outer_wheels_by_roll_split) {
    const double a = 8.0;  // left turn: centripetal acceleration toward +y (left)
    const auto st = compute_wheel_loads(kP, 0.0, 0.0);
    const auto load = compute_wheel_loads(kP, 0.0, a);
    // Outer (right) wheels gain, inner (left) wheels lose.
    CHECK(load[FR] > st[FR]);
    CHECK(load[RR] > st[RR]);
    CHECK(load[FL] < st[FL]);
    CHECK(load[RL] < st[RL]);
    const double moment = kP.mass * a * kP.cg_height;
    const double d_front = kP.front_roll_share * moment / kP.track_front;
    const double d_rear = (1.0 - kP.front_roll_share) * moment / kP.track_rear;
    CHECK_NEAR(load[FR] - st[FR], d_front, 1e-9);
    CHECK_NEAR(st[FL] - load[FL], d_front, 1e-9);
    CHECK_NEAR(load[RR] - st[RR], d_rear, 1e-9);
    // The roll moment reacted by both axles equals m * a_y * h.
    CHECK_NEAR((load[FR] - load[FL]) * 0.5 * kP.track_front +
                   (load[RR] - load[RL]) * 0.5 * kP.track_rear,
               moment, 1e-6);
    CHECK_NEAR(sum4(load), kWeight, 1e-9);
    // Mirror: a right turn is the exact reflection.
    const auto mirror = compute_wheel_loads(kP, 0.0, -a);
    CHECK_NEAR(mirror[FL], load[FR], 1e-9);
    CHECK_NEAR(mirror[RL], load[RR], 1e-9);
}

TEST_CASE(weight_transfer, total_normal_load_is_conserved_over_input_grid) {
    for (int i = -30; i <= 30; ++i) {
        for (int j = -30; j <= 30; ++j) {
            const double ax = static_cast<double>(i);
            const double ay = static_cast<double>(j);
            const auto load = compute_wheel_loads(kP, ax, ay);
            CHECK_NEAR(sum4(load), kWeight, kWeight * 1e-12);
            for (double f : load) {
                CHECK(std::isfinite(f));
                CHECK(f >= 0.0);
            }
        }
    }
}

TEST_CASE(weight_transfer, extreme_lateral_load_clamps_inner_wheels_at_zero) {
    const auto load = compute_wheel_loads(kP, 0.0, 30.0);  // ~3 g: would lift the inner side
    CHECK(load[FL] == 0.0);
    CHECK(load[RL] == 0.0);
    CHECK(load[FR] > 0.0);
    CHECK(load[RR] > 0.0);
    CHECK_NEAR(sum4(load), kWeight, 1e-9);
    const auto brake = compute_wheel_loads(kP, -40.0, 0.0);  // stoppie territory
    CHECK(brake[RL] >= 0.0);
    CHECK(brake[RR] >= 0.0);
    CHECK_NEAR(sum4(brake), kWeight, 1e-9);
}

TEST_CASE(weight_transfer, nan_and_inf_inputs_fall_back_to_static_loads) {
    const auto st = compute_wheel_loads(kP, 0.0, 0.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const auto& [ax, ay] : {std::pair{nan, 0.0}, std::pair{0.0, nan}, std::pair{nan, nan}}) {
        const auto load = compute_wheel_loads(kP, ax, ay);
        for (std::size_t w = 0; w < 4; ++w) CHECK(load[w] == st[w]);
    }
    const auto big = compute_wheel_loads(kP, inf, -inf);
    for (double f : big) {
        CHECK(std::isfinite(f));
        CHECK(f >= 0.0);
    }
    CHECK_NEAR(sum4(big), kWeight, 1e-9);
}

TEST_CASE(weight_transfer, simulated_braking_and_launch_shift_load_dynamically) {
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 20.0, 8.0);
    scen::run(s, {.brake = 1.0}, 0.5);
    {
        const auto& l = s.state().load;
        CHECK(l[FL] + l[FR] > l[RL] + l[RR] + 1500.0);
        CHECK_NEAR(sum4(l), kWeight, 1e-6);
    }
    s.reset();
    scen::run(s, {.throttle = 1.0}, 1.0);
    {
        const auto& l = s.state().load;
        CHECK(l[RL] + l[RR] > l[FL] + l[FR] + 1000.0);
        CHECK_NEAR(sum4(l), kWeight, 1e-6);
    }
}

TEST_CASE(weight_transfer, simulated_cornering_loads_outer_side_and_conserves_each_step) {
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 12.0);
    const auto n = static_cast<int>(2.0 * Simulation::kHz);
    for (int i = 0; i < n; ++i) {
        s.step({.throttle = 0.25, .steer = 0.5});
        CHECK_NEAR(sum4(s.state().load), kWeight, 1e-6);
    }
    const auto& l = s.state().load;
    CHECK(s.state().yaw_rate > 0.2);  // turning left
    CHECK(l[FR] > l[FL]);
    CHECK(l[RR] > l[RL]);
}

TEST_CASE(weight_transfer, second_order_roll_overshoots_on_step_and_conserves_load) {
    // Steady-state geometric + sprung split matches exact roll moment m*a_y*h.
    const auto steady = compute_dynamic_wheel_loads(kP, 0.0, 8.0, 8.0);
    const double moment = kP.mass * 8.0 * kP.cg_height;
    CHECK_NEAR((steady[FR] - steady[FL]) * 0.5 * kP.track_front +
                   (steady[RR] - steady[RL]) * 0.5 * kP.track_rear,
               moment, 1e-6);
    CHECK_NEAR(sum4(steady), kWeight, 1e-9);

    // Pure instantaneous lateral acceleration (sprung roll still 0) still transfers roll-center load.
    const auto geo_only = compute_dynamic_wheel_loads(kP, 0.0, 0.0, 8.0);
    CHECK(geo_only[FR] > geo_only[FL] + 100.0);
    CHECK(geo_only[RR] > geo_only[RL] + 150.0);
    CHECK_NEAR(sum4(geo_only), kWeight, 1e-9);

    // Counter-phase feint-snap flick excites 2nd-order sprung roll past peak instantaneous
    // lateral acceleration (impossible for a 1st-order filter) while conserving total load.
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 15.0, 5.0);
    scen::run(s, {.throttle = 0.2, .steer = -0.7, .analog_steer = true}, 0.28);
    double peak_lat = 0.0;
    double peak_inst = 0.0;
    for (int i = 0; i < static_cast<int>(1.0 * Simulation::kHz); ++i) {
        s.step({.throttle = 0.2, .steer = 0.7, .analog_steer = true});
        CHECK_NEAR(sum4(s.state().load), kWeight, 1e-6);
        peak_lat = std::max(peak_lat, s.state().accel_lat);
        peak_inst = std::max(peak_inst, s.state().inst_accel_lat);
    }
    CHECK(peak_inst > 6.0);
    CHECK_MSG(peak_lat > peak_inst * 1.08,
              "2nd-order roll failed to overshoot input peak: sprung=%.2f inst=%.2f", peak_lat,
              peak_inst);
}
