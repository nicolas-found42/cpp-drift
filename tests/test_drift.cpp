// (2b) Drift behaviour: peak-grip saturation into oversteer, sustainable slides, counter-steer
// recovery, handbrake initiation and ABS.
#include <cmath>
#include <limits>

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

TEST_CASE(drift, handbrake_under_full_throttle_declutches_and_locks_rears) {
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 13.0, 5.0);
    scen::run(s, {.throttle = 1.0, .steer = 0.6}, 0.15);
    scen::run(s, {.throttle = 1.0, .steer = 0.6, .handbrake = 1.0}, 0.5);
    CHECK_MSG(std::abs(s.state().wheel_omega[RL]) < 1.0,
              "rear wheel failed to lock under WOT+handbrake: omega=%.2f",
              s.state().wheel_omega[RL]);
    CHECK_MSG(deg(body_slip_angle(s.state())) < -12.0,
              "WOT+handbrake failed to initiate rotation: beta=%.1f",
              deg(body_slip_angle(s.state())));
    CHECK(s.state().engine_rpm > 4500.0);  // stays spooled while declutched on throttle
    CHECK(s.state().combined_slip[RL] > 1.5);  // monotonic deep-slide signal stays high
}

TEST_CASE(drift, manual_mode_braking_to_stop_does_not_auto_reverse) {
    Simulation s(VehicleParams{}, scen::skidpad());
    s.step({.toggle_auto = true});
    REQUIRE(s.state().manual);
    scen::cruise_to(s, 8.0, 4.0);
    scen::run(s, {.brake = 1.0}, 3.0);
    CHECK(s.state().manual);
    CHECK(s.state().gear == 1);
    CHECK(std::abs(local_velocity(s.state()).x) < 0.05);

    // Explicit downshift at standstill enters reverse; W accelerates backward, S brakes.
    s.step({.shift = -1});
    CHECK(s.state().gear == -1);
    scen::run(s, {.throttle = 1.0}, 1.0);
    CHECK(local_velocity(s.state()).x < -2.0);
    scen::run(s, {.brake = 1.0}, 2.0);
    CHECK(std::abs(local_velocity(s.state()).x) < 0.1);
}

TEST_CASE(drift, countersteer_assist_is_continuous_across_deep_slide_vx_threshold) {
    const VehicleParams vp{};
    CarState above = make_rest_state(vp, {}, 0.0);
    above.vel = {2.05, -8.0};
    CarState below = make_rest_state(vp, {}, 0.0);
    below.vel = {1.95, -8.0};
    step_vehicle(vp, above, {.throttle = 0.5, .steer = 0.0}, 0.5);
    step_vehicle(vp, below, {.throttle = 0.5, .steer = 0.0}, 0.5);
    CHECK(above.steer_angle < -0.4);
    CHECK(below.steer_angle < -0.4);
    CHECK_MSG(std::abs(above.steer_angle - below.steer_angle) < 0.05,
              "countersteer cliff across vx=2.0: %.3f vs %.3f", above.steer_angle,
              below.steer_angle);

    // Reverse gear suppresses countersteer assist cleanly.
    CarState rev = make_rest_state(vp, {}, 0.0);
    rev.gear = -1;
    rev.vel = {-5.0, -2.0};
    step_vehicle(vp, rev, {.steer = 0.0}, 0.5);
    CHECK_NEAR(rev.steer_angle, 0.0, 1e-6);
}

TEST_CASE(drift, rev_limiter_cycles_at_clean_cadence_without_chatter) {
    Simulation s(VehicleParams{}, scen::skidpad());
    s.step({.toggle_auto = true});
    int rising_edges = 0;
    bool prev_cut = false;
    double max_rpm = 0.0;
    for (int i = 0; i < 4 * static_cast<int>(Simulation::kHz); ++i) {
        s.step({.throttle = 1.0});
        if (i >= 2 * static_cast<int>(Simulation::kHz)) {
            const bool cut = s.state().limiter_cut_timer > 0.0;
            if (cut && !prev_cut) ++rising_edges;
            prev_cut = cut;
            max_rpm = std::max(max_rpm, s.state().engine_rpm);
        }
    }
    const double hz = static_cast<double>(rising_edges) / 2.0;
    CHECK_MSG(hz >= 8.0 && hz <= 26.0, "rev limiter frequency %.1f Hz out of realistic range", hz);
    CHECK(max_rpm <= s.params().engine.limiter_rpm + 250.0 + 1e-6);
}

TEST_CASE(drift, rev_limiter_holds_an_unloaded_engine_below_the_hard_clamp) {
    Simulation s(VehicleParams{}, scen::skidpad());
    const EngineParams& e = s.params().engine;
    scen::run(s, {.throttle = 1.0, .clutch = 1.0}, 0.5);
    double min_rpm = 1e9;
    double max_rpm = 0.0;
    for (int i = 0; i < static_cast<int>(Simulation::kHz) / 2; ++i) {
        s.step({.throttle = 1.0, .clutch = 1.0});
        min_rpm = std::min(min_rpm, s.state().engine_rpm);
        max_rpm = std::max(max_rpm, s.state().engine_rpm);
    }
    CHECK_MSG(max_rpm < e.limiter_rpm + 150.0, "free-rev max %.0f rpm", max_rpm);
    CHECK_MSG(min_rpm > e.limiter_rpm - 600.0, "free-rev min %.0f rpm", min_rpm);
    CHECK(std::abs(local_velocity(s.state()).x) < 0.05);  // declutched: the car stays put
}

TEST_CASE(drift, declutched_engine_drops_from_redline_to_idle_in_about_two_seconds) {
    // Friction + pumping of a 13B has a large constant part (docs/rotary-free-rev-research.md),
    // so the engine does not hang above idle after a blip.
    Simulation s(VehicleParams{}, scen::skidpad());
    const EngineParams& e = s.params().engine;
    scen::run(s, {.throttle = 1.0, .clutch = 1.0}, 0.5);
    double t = 0.0;
    double t_8000 = -1.0;
    double t_1000 = -1.0;
    double rate_2000 = 0.0;
    double min_rpm = 1e9;
    double prev = s.state().engine_rpm;
    for (int i = 0; i < static_cast<int>(Simulation::kHz) * 4; ++i) {
        s.step({.clutch = 1.0});
        t += Simulation::kDt;
        const double rpm = s.state().engine_rpm;
        if (t_8000 < 0.0 && rpm <= 8000.0) t_8000 = t;
        if (rate_2000 == 0.0 && rpm <= 2000.0) rate_2000 = (prev - rpm) / Simulation::kDt;
        if (t_1000 < 0.0 && rpm <= 1000.0) t_1000 = t;
        min_rpm = std::min(min_rpm, rpm);
        prev = rpm;
    }
    REQUIRE(t_8000 >= 0.0);
    REQUIRE(t_1000 >= 0.0);
    CHECK_MSG(t_1000 - t_8000 > 1.5 && t_1000 - t_8000 < 2.6, "8000 -> 1000 rpm took %.2f s",
              t_1000 - t_8000);
    CHECK_MSG(rate_2000 > 2000.0, "only %.0f rpm/s at 2,000 rpm", rate_2000);
    CHECK_MSG(min_rpm > e.idle_rpm - 50.0, "undershot idle to %.0f rpm", min_rpm);
    CHECK(std::abs(s.state().engine_rpm - e.idle_rpm) < 30.0);
}

TEST_CASE(drift, braking_downshift_keeps_its_tuned_rpm_drop) {
    // The free-rev friction curve is for a declutched engine at rest in neutral; the auto box's
    // 160 ms shift window keeps its own lighter drag so braking downshifts do not chirp the rears.
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 25.0);
    REQUIRE(s.state().gear >= 2);
    const int start_gear = s.state().gear;
    double before = 0.0;
    double lowest = 1e9;
    bool shifted = false;
    for (int i = 0; i < static_cast<int>(Simulation::kHz) * 3 && !shifted; ++i) {
        const double rpm = s.state().engine_rpm;
        s.step({.brake = 0.6});
        if (s.state().gear < start_gear) {
            before = rpm;
            while (s.state().shift_timer > 0.0) {
                lowest = std::min(lowest, s.state().engine_rpm);
                s.step({.brake = 0.6});
            }
            shifted = true;
        }
    }
    REQUIRE(shifted);
    CHECK_MSG(before - lowest < 300.0, "engine fell %.0f rpm during the downshift",
              before - lowest);
}

TEST_CASE(drift, stock_engine_map_matches_factory_figures_and_pulls_less) {
    const EngineParams street{};
    CHECK(street.map == EngineMap::StreetTune);
    CHECK(street.curve_nm == engine_map_curve(EngineMap::StreetTune));

    auto peak = [&](EngineMap map, double& torque_nm, double& power_kw) {
        const auto curve = engine_map_curve(map);
        torque_nm = 0.0;
        power_kw = 0.0;
        for (std::size_t i = 0; i < curve.size(); ++i) {
            torque_nm = std::max(torque_nm, curve[i]);
            power_kw = std::max(power_kw, curve[i] * street.curve_rpm[i] * kPi / 30.0 / 1000.0);
        }
    };
    double stock_nm = 0.0;
    double stock_kw = 0.0;
    double street_nm = 0.0;
    double street_kw = 0.0;
    peak(EngineMap::Stock, stock_nm, stock_kw);
    peak(EngineMap::StreetTune, street_nm, street_kw);
    CHECK_NEAR(stock_nm, 314.0, 0.5);                // Mazda: 314 Nm @ 5,000 rpm
    CHECK_MSG(std::abs(stock_kw - 206.0) < 3.0, "stock peak %.1f kW", stock_kw);  // 280 PS
    CHECK_MSG(street_kw > 230.0, "street peak %.1f kW", street_kw);

    // From standstill both maps are traction-limited in 1st and 2nd, so compare a rolling pull
    // from 25 m/s, where the extra torque reaches the road.
    auto gain = [](EngineMap map) {
        Simulation s(VehicleParams{}, scen::skidpad());
        s.set_engine_map(map);
        scen::cruise_to(s, 25.0);
        const double v0 = local_velocity(s.state()).x;
        scen::run(s, {.throttle = 1.0}, 2.0);
        return local_velocity(s.state()).x - v0;
    };
    const double dv_stock = gain(EngineMap::Stock);
    const double dv_street = gain(EngineMap::StreetTune);
    CHECK_MSG(dv_stock < dv_street - 0.25, "stock +%.2f m/s vs street +%.2f m/s in 2 s", dv_stock,
              dv_street);
    CHECK(dv_stock > 2.0);
}

TEST_CASE(drift, holding_brake_at_rest_reverses_in_auto_and_throttle_returns_to_first) {
    Simulation s(VehicleParams{}, scen::skidpad());
    REQUIRE(!s.state().manual);
    scen::run(s, {.brake = 1.0}, 2.0);
    CHECK(s.state().gear == -1);
    CHECK_MSG(local_velocity(s.state()).x < -1.0, "reverse vx %.2f", local_velocity(s.state()).x);
    CHECK(s.state().engine_rpm < s.params().engine.limiter_rpm + 150.0);

    // W brakes the reversing car to a stop, then selects 1st and drives forward.
    scen::run(s, {.throttle = 1.0}, 3.0);
    CHECK(s.state().gear == 1);
    CHECK_MSG(local_velocity(s.state()).x > 1.0, "forward vx %.2f", local_velocity(s.state()).x);
}

TEST_CASE(drift, scoring_preserves_multiplier_across_s_turn_and_scores_high_angle_entry) {
    const VehicleParams vp{};
    DriftScore sc{};
    CarState left = make_rest_state(vp, {}, 0.0);
    left.vel = {10.0, -5.8};  // -30 deg left drift
    for (int i = 0; i < 720; ++i) update_drift_score(sc, left, Simulation::kDt, false);  // 3.0 s
    REQUIRE(sc.multiplier >= 1.5);
    const double combo_before = sc.combo;

    // 0.35 s straight cross-over (S-turn / manji transition within 1.2 s grace window).
    CarState straight = make_rest_state(vp, {}, 0.0);
    straight.vel = {11.0, 0.0};
    for (int i = 0; i < 84; ++i) update_drift_score(sc, straight, Simulation::kDt, false);
    CHECK(sc.combo == combo_before);
    CHECK(sc.multiplier >= 1.5);

    // Resume right drift: multiplier stays >= 1.5x instead of wiping to 1.0x.
    CarState right = make_rest_state(vp, {}, 0.0);
    right.vel = {10.0, 5.8};
    for (int i = 0; i < 24; ++i) update_drift_score(sc, right, Simulation::kDt, false);
    CHECK(sc.drifting);
    CHECK(sc.multiplier >= 1.5);
    CHECK(sc.combo > combo_before);

    // High-angle 82 deg entry at 12 m/s (vl.x = 1.67 < 4.0) must still score as drifting.
    DriftScore entry{};
    CarState hi = make_rest_state(vp, {}, 0.0);
    hi.vel = {1.67, -11.88};
    update_drift_score(entry, hi, Simulation::kDt, false);
    CHECK(entry.drifting);
    CHECK_NEAR(entry.angle_deg, 82.0, 0.5);

    // Full backward spin (150 deg) is not drifting.
    CarState spun = make_rest_state(vp, {}, 0.0);
    spun.vel = {-10.0, -5.8};
    update_drift_score(entry, spun, Simulation::kDt, false);
    CHECK(!entry.drifting);
}

TEST_CASE(drift, two_way_lsd_differentiates_in_tight_turns_and_locks_under_power) {
    auto tight_turn = [](DiffType dt) {
        VehicleParams p{};
        p.diff = make_diff_preset(dt);
        Simulation s(p, scen::skidpad());
        scen::cruise_to(s, 5.0, 4.0);
        // Coasting tight left turn: outer wheel RR travels a wider arc than inner wheel RL.
        scen::run(s, {.throttle = 0.0, .steer = 1.0}, 1.0);
        return s.state();
    };
    const CarState lsd = tight_turn(DiffType::TwoWayLsd);
    const CarState torsen = tight_turn(DiffType::Torsen);
    const CarState spool = tight_turn(DiffType::Spool);

    // 2-Way LSD and OEM Torsen allow RR > RL off-throttle and turn tighter than a welded spool.
    CHECK(lsd.wheel_omega[RR] > lsd.wheel_omega[RL] + 0.5);
    CHECK(torsen.wheel_omega[RR] > torsen.wheel_omega[RL] + 0.8);
    CHECK_NEAR(spool.wheel_omega[RR], spool.wheel_omega[RL], 1e-6);
    CHECK(lsd.yaw_rate > spool.yaw_rate + 0.05);
    CHECK(torsen.yaw_rate > spool.yaw_rate + 0.08);

    // Under full-throttle power-over, 2-Way LSD locks both rears tightly (unlike Open diff).
    auto power_turn = [](DiffType dt) {
        VehicleParams p{};
        p.diff = make_diff_preset(dt);
        Simulation s(p, scen::skidpad());
        scen::cruise_to(s, 12.0, 5.0);
        scen::run(s, {.throttle = 1.0, .steer = 0.75}, 0.8);
        return s.state();
    };
    const CarState lsd_pow = power_turn(DiffType::TwoWayLsd);
    const CarState open_pow = power_turn(DiffType::Open);
    CHECK(std::abs(lsd_pow.wheel_omega[RL] - lsd_pow.wheel_omega[RR]) < 1.5);
    CHECK(std::abs(open_pow.wheel_omega[RL] - open_pow.wheel_omega[RR]) > 5.0);
}

TEST_CASE(drift, sequential_twin_turbo_boost_spools_and_dumps_on_lift) {
    Simulation s(VehicleParams{}, scen::skidpad());
    CHECK_NEAR(s.state().boost, 0.0, 1e-9);
    // Cruise up in 2nd gear manually to ~5,500 rpm, verify boost spools progressively (not 1-tick).
    s.step({.toggle_auto = true});
    s.step({.shift = 1});
    CarState c = s.state();
    c.vel = {20.0, 0.0};
    for (double& w : c.wheel_omega) w = 20.0 / s.params().wheel_radius;
    c.engine_rpm = 5200.0;
    c.boost = 0.0;
    c.shift_timer = 0.0;
    s.set_state(c);

    s.step({.throttle = 1.0});
    const double b_1tick = s.state().boost;
    scen::run(s, {.throttle = 1.0}, 0.40);
    const double b_spooled = s.state().boost;
    CHECK(b_1tick < 0.15);      // real spool lag: not instantaneous
    CHECK(b_spooled > 0.80);    // full twin-turbo boost built cleanly

    // Lift off throttle: blow-off valve drops boost rapidly.
    scen::run(s, {.throttle = 0.0}, 0.25);
    CHECK(s.state().boost < 0.20);
}

TEST_CASE(drift, clutch_kick_revs_flywheel_and_breaks_rear_traction_on_release) {
    Simulation s(VehicleParams{}, scen::skidpad());
    s.step({.toggle_auto = true});
    s.step({.shift = 1});  // 2nd gear
    CarState c = s.state();
    c.vel = {13.0, 0.0};
    for (double& w : c.wheel_omega) w = 13.0 / s.params().wheel_radius;
    c.engine_rpm = 3400.0;
    c.shift_timer = 0.0;
    s.set_state(c);

    // Depress clutch + WOT + turn in: low-inertia 13B-REW revs freely above 6,000 rpm.
    scen::run(s, {.throttle = 1.0, .steer = 0.7, .clutch = 1.0}, 0.22);
    const double rpm_kicked = s.state().engine_rpm;
    const double omega_before = 0.5 * (s.state().wheel_omega[RL] + s.state().wheel_omega[RR]);
    CHECK(rpm_kicked > 5800.0);

    // Dump clutch: flywheel angular momentum spikes rear wheelspin and initiates drift rotation.
    scen::run(s, {.throttle = 1.0, .steer = 0.7, .clutch = 0.0}, 0.45);
    const double omega_after = 0.5 * (s.state().wheel_omega[RL] + s.state().wheel_omega[RR]);
    CHECK(omega_after > omega_before + 10.0);
    CHECK(deg(body_slip_angle(s.state())) < -12.0);
}

TEST_CASE(drift, ackermann_steers_inner_wheel_sharper_and_analog_steer_bypasses_digital_slew) {
    Simulation s(VehicleParams{}, scen::skidpad());
    scen::cruise_to(s, 6.0, 3.0);
    // Left turn: inner wheel FL must steer sharper than outer wheel FR, both within max_steer.
    scen::run(s, {.throttle = 0.15, .steer = 0.8}, 0.5);
    CHECK(s.state().front_steer[FL] > s.state().front_steer[FR] + 0.01);
    CHECK(s.state().front_steer[FL] <= s.params().max_steer + 1e-9);
    // Positive steer with leftward front Fy produces negative SAT opposing slip angle.
    CHECK(s.state().sat_nm < -20.0);

    // Analog stick input bypasses keyboard 5.0/s digital steer slew in shape_input.
    const ControlInput prev{};
    const ControlInput dig = shape_input(prev, {.steer = 1.0, .analog_steer = false}, Simulation::kDt);
    const ControlInput ana = shape_input(prev, {.steer = 1.0, .analog_steer = true}, Simulation::kDt);
    CHECK(dig.steer < 0.05);
    CHECK_NEAR(ana.steer, 1.0, 1e-9);
    const ControlInput ana_half =
        shape_input(prev, {.steer = 0.5, .analog_steer = true}, Simulation::kDt);
    CHECK(ana_half.steer > 0.35 && ana_half.steer < 0.45);  // cubic center precision
}

TEST_CASE(drift, trail_braking_and_scandinavian_flick_initiate_rotation) {
    // Trail-braking turn-in: forward load transfer + rear braking slip rotates tail cleanly.
    Simulation tb(VehicleParams{}, scen::skidpad());
    scen::cruise_to(tb, 16.0, 6.0);
    double peak_tb = 0.0;
    for (int i = 0; i < static_cast<int>(1.0 * Simulation::kHz); ++i) {
        tb.step({.brake = 0.75, .steer = 0.7});
        peak_tb = std::max(peak_tb, std::abs(deg(body_slip_angle(tb.state()))));
    }
    CHECK_MSG(peak_tb > 10.0, "trail-braking peak |beta| %.2f deg", peak_tb);

    // Scandinavian flick (feint right, snap left): 2nd-order roll rebound initiates rotation
    // without touching the handbrake and transfers more peak sprung roll than an overdamped body.
    auto run_flick = [](double roll_zeta) {
        VehicleParams p{};
        p.roll_zeta = roll_zeta;
        Simulation fk(p, scen::skidpad());
        scen::cruise_to(fk, 16.0, 6.0);
        scen::run(fk, {.throttle = 0.25, .steer = -0.8, .analog_steer = true}, 0.35);
        double peak_b = 0.0;
        double peak_roll = 0.0;
        for (int i = 0; i < static_cast<int>(1.2 * Simulation::kHz); ++i) {
            fk.step({.throttle = 0.85, .steer = 1.0, .analog_steer = true});
            peak_b = std::max(peak_b, std::abs(deg(body_slip_angle(fk.state()))));
            peak_roll = std::max(peak_roll, fk.state().accel_lat);
        }
        return std::pair{peak_b, peak_roll};
    };
    const auto [peak_fk, roll_fk] = run_flick(VehicleParams{}.roll_zeta);
    const auto [peak_od, roll_od] = run_flick(1.50);
    CHECK_MSG(peak_fk > 25.0, "Scandinavian flick peak |beta| %.2f deg", peak_fk);
    CHECK_MSG(roll_fk > roll_od + 0.5, "2nd-order flick roll %.2f vs overdamped %.2f", roll_fk,
              roll_od);
    CHECK(peak_fk > peak_od);
}

TEST_CASE(drift, lsd_variants_reverse_boost_valley_and_nan_surface_resilience) {
    // 1.5-Way LSD locks lighter under overrun deceleration than 2-Way LSD.
    auto decel_turn = [](DiffType dt) {
        VehicleParams p{};
        p.diff = make_diff_preset(dt);
        Simulation s(p, scen::skidpad());
        scen::cruise_to(s, 14.0, 5.0);
        scen::run(s, {.throttle = 0.0, .steer = 1.0, .analog_steer = true}, 0.8);
        return s.state();
    };
    const CarState lsd2 = decel_turn(DiffType::TwoWayLsd);
    const CarState lsd15 = decel_turn(DiffType::OnePointFiveWayLsd);
    CHECK(std::abs(lsd15.diff_lock_nm) < std::abs(lsd2.diff_lock_nm));

    // Split-mu (RL on 0.05 ice, RR on 1.0 concrete): 2-Way preload beats Torsen traction collapse.
    auto split_mu = [](DiffType dt) {
        VehicleParams p{};
        p.diff = make_diff_preset(dt);
        CarState s = make_rest_state(p, {}, 0.0);
        s.vel = {8.0, 0.0};
        for (double& w : s.wheel_omega) w = 8.0 / p.wheel_radius;
        s.engine_rpm = 3800.0;
        for (int i = 0; i < 60; ++i) {
            step_vehicle(p, s, {.throttle = 1.0}, Simulation::kDt, {1.0, 1.0, 0.05, 1.0});
        }
        return s;
    };
    CHECK(split_mu(DiffType::TwoWayLsd).vel.x > split_mu(DiffType::Torsen).vel.x + 0.05);

    // Reverse acceleration uses accel_lock (not decel_lock) and handbrake locks rears cleanly.
    {
        VehicleParams p{};
        p.diff = make_diff_preset(DiffType::OnePointFiveWayLsd);
        CarState c = make_rest_state(p, {}, 0.0);
        c.gear = -1;
        c.manual = true;
        c.vel = {-4.0, 0.0};
        for (double& w : c.wheel_omega) w = -4.0 / p.wheel_radius;
        c.engine_rpm = 3600.0;
        // Split-mu in reverse (RL=0.15, RR=1.0) under WOT forces diff to hit accel_lock cap.
        for (int i = 0; i < 30; ++i) {
            step_vehicle(p, c, {.throttle = 1.0}, Simulation::kDt, {1.0, 1.0, 0.15, 1.0});
        }
        // Reverse accel lock cap exceeds preload + decel_lock * |axle_torque|.
        CHECK(std::abs(c.diff_lock_nm) > 250.0);
        for (int i = 0; i < 120; ++i) {
            step_vehicle(p, c, {.throttle = 1.0, .handbrake = 1.0}, Simulation::kDt);
        }
        CHECK(std::abs(c.wheel_omega[RL]) < 0.5);
    }

    // Sequential 4,500 rpm transition valley (~13% dip between 3,500 and 5,800 rpm).
    auto steady_boost = [](double rpm) {
        VehicleParams p{};
        CarState c = make_rest_state(p, {}, 0.0);
        c.gear = 3;
        for (int i = 0; i < 480; ++i) {
            c.engine_rpm = rpm;
            step_vehicle(p, c, {.throttle = 1.0, .clutch = 1.0}, Simulation::kDt);
        }
        return c.boost;
    };
    const double b35 = steady_boost(3500.0);
    const double b45 = steady_boost(4500.0);
    const double b58 = steady_boost(5800.0);
    CHECK(b35 > b45 + 0.08 && b58 > b45 + 0.08);

    // NaN/Inf surface_grip and ControlInput stay strictly finite without resetting healthy motion.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    VehicleParams vp{};
    CarState st = make_rest_state(vp, {5.0, 2.0}, 0.3);
    st.vel = {6.0, 0.0};
    step_vehicle(vp, st, {.throttle = 0.5, .steer = 0.2, .analog_steer = true}, Simulation::kDt,
                 {nan, inf, -inf, 1.0});
    CHECK(is_finite(st.pos) && is_finite(st.vel) && std::isfinite(st.sat_nm) &&
          std::isfinite(st.boost) && length(st.vel) > 5.0);
}

namespace {

CarState drifting_state(double vx, double vy) {
    CarState c = make_rest_state(VehicleParams{}, {}, 0.0);
    c.vel = {vx, vy};
    return c;
}

}  // namespace

TEST_CASE(drift, a_drift_that_clips_a_pillar_scores_faster) {
    const CarState c = drifting_state(10.0, -5.8);
    DriftScore open{};
    DriftScore close{};
    DriftScore just_out{};
    for (int i = 0; i < 720; ++i) {  // 3 s
        update_drift_score(open, c, Simulation::kDt, false);
        update_drift_score(close, c, Simulation::kDt, false, 1.0);
        update_drift_score(just_out, c, Simulation::kDt, false, kPillarClipGap + 0.01);
    }
    CHECK(close.near_pillar);
    CHECK(!open.near_pillar);
    CHECK(!just_out.near_pillar);
    CHECK(just_out == open);
    // Faster rate and a faster-building multiplier: more than the bare rate bonus.
    CHECK_MSG(close.combo > open.combo * kPillarClipBonus, "clip %.0f vs open %.0f", close.combo, open.combo);
    CHECK(close.multiplier > open.multiplier);
    // Not drifting: a pillar alongside earns nothing and shows no clip.
    DriftScore straight{};
    update_drift_score(straight, drifting_state(12.0, 0.0), Simulation::kDt, false, 0.5);
    CHECK(!straight.near_pillar);
    CHECK(straight.combo == 0.0);
}

TEST_CASE(drift, scraping_pauses_the_score_without_cancelling_the_combo) {
    const CarState c = drifting_state(10.0, -5.8);
    DriftScore sc{};
    for (int i = 0; i < 480; ++i) update_drift_score(sc, c, Simulation::kDt, false);
    const DriftScore before = sc;
    REQUIRE(before.combo > 0.0);
    // Two seconds grinding a wall (longer than the 1.2 s bank-out grace): nothing earned, nothing lost.
    for (int i = 0; i < 480; ++i) update_drift_score(sc, c, Simulation::kDt, false, 0.0, true);
    CHECK(sc.scraping);
    CHECK(!sc.near_pillar);  // touching a pillar is not clipping it
    CHECK(sc.drifting);
    CHECK(sc.combo == before.combo);
    CHECK(sc.multiplier == before.multiplier);
    CHECK(sc.drift_time == before.drift_time);
    CHECK(sc.total == before.total);
    // Off the wall the combo grows again from where it stood.
    update_drift_score(sc, c, Simulation::kDt, false);
    CHECK(!sc.scraping);
    CHECK(sc.combo > before.combo);
    // A real impact still cancels everything.
    update_drift_score(sc, c, Simulation::kDt, true, 0.0, true);
    CHECK(sc.combo == 0.0);
    CHECK(sc.scraping);
    CHECK(!sc.near_pillar);
}

TEST_CASE(drift, the_simulation_reports_a_pillar_clip_and_a_scrape) {
    Simulation base = scen::establish_drift(1.0);
    const CarState c = base.state();
    REQUIRE(base.score().drifting);
    const OBB box = base.car_box(c);
    const double side = box.half.y + 0.45 + 1.0;
    Garage g = scen::skidpad();
    g.obstacles.push_back({OBB{box.center + rotate(Vec2{0.0, -side}, c.yaw), {0.45, 0.45}, 0.0},
                           ObstacleKind::Pillar});
    Simulation near(VehicleParams{}, g);
    near.set_state(c);
    Simulation open(VehicleParams{}, scen::skidpad());
    open.set_state(c);
    const ControlInput in = scen::drift_driver(c);
    near.step(in);
    open.step(in);
    CHECK(near.score().near_pillar);
    CHECK(!open.score().near_pillar);
    CHECK(near.score().combo > open.score().combo * (kPillarClipBonus - 0.01));

    // Grazing a wall sideways (too gently to count as an impact) reads as a scrape.
    CarState pushed = c;
    pushed.yaw = 0.0;
    pushed.yaw_rate = 0.0;
    pushed.vel = {0.4, 9.0};
    double nose = -1e9;
    for (const Vec2& k : base.car_box(pushed).corners()) nose = std::max(nose, k.x);
    Garage walled = scen::skidpad();
    walled.walls[1] = Wall{{-1.0, 0.0}, -(nose - 0.02)};
    walled.max_x = nose - 0.02;
    Simulation scrape(VehicleParams{}, walled);
    scrape.set_state(pushed);
    scrape.step({.throttle = 0.5});
    CHECK(scrape.score().scraping);
    CHECK(!scrape.score().crashed);
    CHECK(scrape.last_impact_impulse() < 1.0 * scrape.params().mass);
}

TEST_CASE(drift, stability_assist_catches_a_spin_and_caps_yaw_rate) {
    auto worst_slip = [](double assist, double& peak_rate) {
        VehicleParams p{};
        p.stability_assist = assist;
        Simulation s = scen::establish_drift(3.0, p);
        double worst = 0.0;
        peak_rate = 0.0;
        for (int i = 0; i < static_cast<int>(1.5 * Simulation::kHz); ++i) {
            s.step({.throttle = 1.0, .steer = 1.0});
            worst = std::max(worst, std::abs(deg(body_slip_angle(s.state()))));
            peak_rate = std::max(peak_rate, std::abs(s.state().yaw_rate));
        }
        return worst;
    };
    double rate_off = 0.0;
    double rate_on = 0.0;
    const double off = worst_slip(0.0, rate_off);
    const double on = worst_slip(1.0, rate_on);
    CHECK_MSG(off > 90.0, "assist off spins: worst %.1f deg", off);
    CHECK_MSG(on < 90.0, "assist on holds: worst %.1f deg", on);
    CHECK_MSG(rate_on <= 2.6 + 1e-9, "assisted yaw rate %.2f rad/s", rate_on);
}

TEST_CASE(drift, stability_assist_still_lets_the_car_drift) {
    VehicleParams p{};
    p.stability_assist = 1.0;
    Simulation s = scen::establish_drift(4.0, p);
    double held = 0.0;
    for (int i = 0; i < 2 * static_cast<int>(Simulation::kHz); ++i) {
        s.step(scen::drift_driver(s.state()));
        if (std::abs(deg(body_slip_angle(s.state()))) > 18.0) held += Simulation::kDt;
    }
    CHECK_MSG(held > 1.5, "assisted car held > 18 deg for %.2f of 2 s", held);
    CHECK(s.score().drifting);
}

TEST_CASE(drift, a_non_finite_or_out_of_range_assist_is_ignored_or_clamped) {
    auto run = [](double assist) {
        VehicleParams p{};
        p.stability_assist = assist;
        Simulation s = scen::establish_drift(1.0, p);
        scen::run(s, {.throttle = 1.0, .steer = 1.0}, 1.0);
        return s;
    };
    CHECK(run(std::numeric_limits<double>::quiet_NaN()) == run(0.0));
    CHECK(run(-3.0) == run(0.0));
    CHECK(run(7.0) == run(1.0));
    // The runtime toggle reaches the vehicle.
    Simulation s = scen::establish_drift(1.0);
    s.set_stability_assist(1.0);
    CHECK(s.params().stability_assist == 1.0);
}

TEST_CASE(drift, a_combo_counts_the_drifts_linked_into_it) {
    const CarState left = drifting_state(10.0, -5.8);
    const CarState right = drifting_state(10.0, 5.8);
    const CarState straight = drifting_state(11.0, 0.0);
    DriftScore sc{};
    auto hold = [&](const CarState& c, double seconds) {
        for (int i = 0; i < static_cast<int>(seconds * Simulation::kHz); ++i) {
            update_drift_score(sc, c, Simulation::kDt, false);
        }
    };
    hold(left, 1.0);
    CHECK(sc.links == 0);  // the first drift is not a link
    hold(straight, 0.3);
    hold(right, 1.0);
    CHECK(sc.links == 1);
    hold(straight, 0.3);
    hold(left, 1.0);
    CHECK(sc.links == 2);
    hold(straight, 1.5);  // banks
    CHECK(sc.combo == 0.0);
    CHECK(sc.links == 0);
    hold(right, 1.0);
    CHECK(sc.links == 0);
    update_drift_score(sc, right, Simulation::kDt, true);  // an impact clears the chain
    CHECK(sc.links == 0);
}

TEST_CASE(drift, moderate_contact_pauses_the_default_combo_but_cancels_the_gymkhana_combo) {
    for (const auto level : {Level::TokyoB2, Level::Plaza}) {
        Garage arena = scen::skidpad();
        arena.combo_crash_speed = make_garage(level).combo_crash_speed;
        arena.walls.push_back({{-1.0, 0.0}, -20.0});
        Simulation sim(VehicleParams{}, arena);
        auto car = drifting_state(3.7, 8.0);
        sim.set_state(car);
        sim.step({});
        const double earned = sim.score().combo;
        REQUIRE(earned > 0.0);
        car.pos.x = 20.0 - sim.params().half_length - sim.params().box_center_x + 0.002;
        sim.set_state(car);
        sim.step({});
        CHECK(sim.score().scraping);
        CHECK(sim.last_impact_impulse() > sim.params().mass);
        CHECK_NEAR(sim.score().combo, level == Level::Plaza ? 0.0 : earned, 1e-10);
    }
}

TEST_CASE(drift, opposite_steering_mirrors_the_trajectory) {
    const auto g = scen::skidpad();
    Simulation left(VehicleParams{}, g);
    Simulation right(VehicleParams{}, g);
    auto car = left.state();
    car.vel = {10.0, 0.0};
    car.wheel_omega.fill(10.0 / left.params().wheel_radius);
    left.set_state(car);
    right.set_state(car);
    for (int i = 0; i < 120; ++i) {
        left.step({.throttle = 0.2, .steer = 0.16});
        right.step({.throttle = 0.2, .steer = -0.16});
    }
    CHECK(left.state().yaw > 0.1);
    CHECK(right.state().yaw < -0.1);
    CHECK_NEAR(left.state().yaw, -right.state().yaw, 1e-8);
    CHECK_NEAR(left.state().pos.y, -right.state().pos.y, 1e-8);
    CHECK_NEAR(left.state().pos.x, right.state().pos.x, 1e-8);
}

TEST_CASE(drift, continuous_circling_and_pillar_camping_are_penalized_while_transitions_score) {
    const VehicleParams vp{};
    DriftScore donut{};
    double theta = 0.0;
    const double radius = 6.0;
    const double omega = 1.6;  // rad/s (~3.9 s per full circle)
    double peak_combo = 0.0;
    bool flagged_circling = false;
    for (int t = 0; t < static_cast<int>(10.0 * Simulation::kHz); ++t) {
        theta += omega * Simulation::kDt;
        CarState c = make_rest_state(vp, {radius * std::cos(theta), radius * std::sin(theta)},
                                     theta + kPi * 0.5 + 0.55);
        const Vec2 tang{-std::sin(theta), std::cos(theta)};
        c.vel = tang * (radius * omega);
        c.yaw_rate = omega;
        update_drift_score(donut, c, Simulation::kDt, false, 0.8, false, /*pillar_id=*/4);
        peak_combo = std::max(peak_combo, donut.combo);
        if (donut.circling) flagged_circling = true;
    }
    CHECK(flagged_circling);
    CHECK(donut.circle_penalty_rate > 0.9);
    CHECK_MSG(donut.combo < peak_combo * 0.5,
              "circling failed to bleed combo (end %.1f vs peak %.1f)", donut.combo, peak_combo);
    // Draining a positive combo all the way to zero via circling must NOT flag combo_lost_to_impact.
    for (int t = 0; t < static_cast<int>(10.0 * Simulation::kHz) && donut.combo > 0.0; ++t) {
        theta += omega * Simulation::kDt;
        CarState c = make_rest_state(vp, {radius * std::cos(theta), radius * std::sin(theta)},
                                     theta + kPi * 0.5 + 0.55);
        const Vec2 tang{-std::sin(theta), std::cos(theta)};
        c.vel = tang * (radius * omega);
        c.yaw_rate = omega;
        update_drift_score(donut, c, Simulation::kDt, false, 0.8, false, /*pillar_id=*/4);
        CHECK(!donut.combo_lost_to_impact);
    }
    CHECK(donut.combo == 0.0);
    // Whereas an actual collision wiping a positive combo MUST set combo_lost_to_impact.
    DriftScore crash_sc{};
    CarState slide = make_rest_state(vp, {0.0, 0.0}, 0.5);
    slide.vel = {14.0, 0.0};
    for (int t = 0; t < 120; ++t) update_drift_score(crash_sc, slide, Simulation::kDt, false);
    REQUIRE(crash_sc.combo > 0.0);
    update_drift_score(crash_sc, slide, Simulation::kDt, /*impact=*/true);
    CHECK(crash_sc.combo == 0.0);
    CHECK(crash_sc.combo_lost_to_impact);

    // Opposite-direction S-turn transitions sweeping across fresh concrete keep earning cleanly.
    DriftScore slalom{};
    Vec2 pos{0.0, 0.0};
    for (int leg = 0; leg < 4; ++leg) {
        const double sign = (leg % 2 == 0) ? 1.0 : -1.0;
        for (int t = 0; t < static_cast<int>(2.0 * Simulation::kHz); ++t) {
            pos += Vec2{16.0 * Simulation::kDt, sign * 5.0 * Simulation::kDt};
            CarState c = make_rest_state(vp, pos, sign * 1.0);
            c.vel = {16.0, sign * 5.0};
            c.yaw_rate = sign * 0.9;
            update_drift_score(slalom, c, Simulation::kDt, false, 0.9, false, /*pillar_id=*/leg);
            CHECK(!slalom.circling);
        }
    }
    CHECK_MSG(slalom.combo > 2000.0, "slalom combo=%.1f mult=%.1f", slalom.combo, slalom.multiplier);
    CHECK(slalom.multiplier >= 4.0);
}

TEST_CASE(drift, climbing_to_a_new_floor_awards_escalating_bonus_and_raises_multiplier_cap) {
    const VehicleParams vp{};
    DriftScore sc{};
    CarState c = make_rest_state(vp, {75.0, 0.0}, kPi * 0.5);
    c.vel = {-6.0, 12.0};
    c.yaw_rate = 1.2;
    c.floor_index = 0;
    // Build a 5.0x combo on the starting floor.
    for (int t = 0; t < static_cast<int>(18.0 * Simulation::kHz); ++t) {
        c.pos += c.vel * Simulation::kDt;
        c.yaw_rate = 0.0;  // straight-slip virtual progression without circling
        update_drift_score(sc, c, Simulation::kDt, false);
    }
    REQUIRE(sc.combo > 0.0);
    CHECK_NEAR(sc.multiplier, 5.0, 1e-9);
    sc.stale_heat = 0.75;
    sc.same_dir_turn_rad = 4.0;

    // 1st new floor: unlocks 5.5x cap, adds +1000 * 5.5 * 1.0 = +5500 pts, resets heat.
    const double before_f1 = sc.combo;
    c.floor_index = 1;
    update_drift_score(sc, c, Simulation::kDt, false);
    CHECK(sc.floor_changes == 1);
    CHECK_NEAR(sc.multiplier, 5.5, 1e-9);
    CHECK(sc.combo >= before_f1 + kFloorChangeBonus * 5.5);
    CHECK(sc.stale_heat == 0.0);
    CHECK(sc.same_dir_turn_rad == 0.0);

    // 2nd new floor in the same chain: unlocks 6.0x cap and escalates +50% (+1000 * 6.0 * 1.5 = +9000).
    const double before_f2 = sc.combo;
    c.floor_index = 2;
    update_drift_score(sc, c, Simulation::kDt, false);
    CHECK(sc.floor_changes == 2);
    CHECK_NEAR(sc.multiplier, 6.0, 1e-9);
    CHECK(sc.combo >= before_f2 + kFloorChangeBonus * 6.0 * 1.5);

    // Returning to an already-visited floor (floor 1) does NOT escalate floor_changes or cap,
    // and does NOT award another new-floor chain bonus.
    const double before_repeat = sc.combo;
    c.floor_index = 1;
    update_drift_score(sc, c, Simulation::kDt, false);
    CHECK(sc.floor_changes == 2);
    CHECK_NEAR(sc.multiplier, 6.0, 1e-9);
    CHECK(sc.combo < before_repeat + 100.0);

    // On a ramp, the link grace window extends past 1.2 s so floor-to-floor chains survive the climb.
    CarState straight = make_rest_state(vp, {75.0, 10.0}, kPi * 0.5);
    straight.vel = {0.0, 14.0};
    straight.floor_index = 1;
    straight.ramp_index = 1;
    for (int t = 0; t < static_cast<int>(1.8 * Simulation::kHz); ++t) {
        update_drift_score(sc, straight, Simulation::kDt, false);
    }
    CHECK(sc.combo > 0.0);

    // Banking out and immediately ping-ponging back to floor 2 within the revisit cooldown must
    // NOT farm another new-floor bonus (even with a short wheelspin).
    DriftScore pp{};
    pp.last_floor = 0;
    CarState d = make_rest_state(vp, {75.0, 0.0}, kPi * 0.5);
    d.vel = {-6.0, 12.0};
    d.floor_index = 0;
    for (int t = 0; t < static_cast<int>(2.0 * Simulation::kHz); ++t) {
        d.pos += d.vel * Simulation::kDt;
        update_drift_score(pp, d, Simulation::kDt, false);
    }
    d.floor_index = 1;
    update_drift_score(pp, d, Simulation::kDt, false);
    CHECK(pp.floor_changes == 1);
    // Bank out on floor 1.
    CarState idle = make_rest_state(vp, {75.0, 35.0}, kPi * 0.5);
    idle.floor_index = 1;
    for (int t = 0; t < static_cast<int>(1.5 * Simulation::kHz); ++t) {
        update_drift_score(pp, idle, Simulation::kDt, false);
    }
    CHECK(pp.combo == 0.0);
    // Short drift + immediate return to floor 0 within 25s cooldown: no new-floor bonus.
    d.floor_index = 1;
    for (int t = 0; t < static_cast<int>(1.5 * Simulation::kHz); ++t) {
        d.pos += d.vel * Simulation::kDt;
        update_drift_score(pp, d, Simulation::kDt, false);
    }
    const double before_back = pp.combo;
    d.floor_index = 0;
    update_drift_score(pp, d, Simulation::kDt, false);
    CHECK(pp.floor_changes == 0);
    CHECK(pp.combo < before_back + 100.0);
}

TEST_CASE(drift, straight_line_zigzag_and_ramp_fishtailing_are_penalized_while_committed_corners_score) {
    const VehicleParams vp{};

    // 1) Straight-line manji: rapid 0.7 s left-right-left reversals with low heading turn, even
    // crossing briefly through beta == 0 between flips, must flag zigzagging & bleed combo.
    DriftScore zz{};
    Vec2 pos{0.0, 0.0};
    double peak_combo = 0.0;
    bool saw_zigzag = false;
    for (int leg = 0; leg < 6; ++leg) {
        const double sign = (leg % 2 == 0) ? 1.0 : -1.0;
        for (int t = 0; t < static_cast<int>(0.70 * Simulation::kHz); ++t) {
            pos.x += 16.0 * Simulation::kDt;
            CarState c = make_rest_state(vp, pos, sign * 0.45);
            c.vel = {16.0, 0.0};
            c.yaw_rate = sign * 0.15;  // only ~6 deg turn per leg (straight-line wiggle)
            update_drift_score(zz, c, Simulation::kDt, false);
            peak_combo = std::max(peak_combo, zz.combo);
            if (zz.zigzagging) saw_zigzag = true;
            CHECK(!zz.combo_lost_to_impact);
        }
        // Brief 0.15 s zero-slip crossing between flips must NOT reset the anti-zigzag detector.
        for (int t = 0; t < static_cast<int>(0.15 * Simulation::kHz); ++t) {
            pos.x += 16.0 * Simulation::kDt;
            CarState c = make_rest_state(vp, pos, 0.0);
            c.vel = {16.0, 0.0};
            update_drift_score(zz, c, Simulation::kDt, false);
        }
    }
    CHECK(saw_zigzag);
    CHECK_MSG(zz.rapid_flips >= 4, "expected >= 4 rapid flips, got %d", zz.rapid_flips);
    CHECK_MSG(zz.combo < peak_combo * 0.5,
              "straight-line zigzag failed to bleed combo (end %.1f vs peak %.1f)", zz.combo,
              peak_combo);

    // 2) Fish-tailing inside a straight ramp chute flags zigzagging and blocks the floor bonus.
    DriftScore rzz{};
    CarState rc = make_rest_state(vp, {45.0, -15.0}, kPi * 0.5);
    rc.vel = {-6.0, 12.0};
    rc.floor_index = 0;
    rc.ramp_index = -1;
    for (int t = 0; t < static_cast<int>(3.0 * Simulation::kHz); ++t) {
        rc.pos += rc.vel * Simulation::kDt;
        rc.yaw_rate = 0.5;
        update_drift_score(rzz, rc, Simulation::kDt, false);
    }
    REQUIRE(rzz.combo > 100.0);
    rc.ramp_index = 0;
    // Flip direction inside the ramp chute.
    rc.vel = {6.0, 12.0};
    rc.yaw_rate = -0.2;
    for (int t = 0; t < static_cast<int>(0.5 * Simulation::kHz); ++t) {
        update_drift_score(rzz, rc, Simulation::kDt, false);
    }
    CHECK(rzz.zigzagging);
    CHECK(rzz.rapid_flips >= 1);
    const double pre_exit_combo = rzz.combo;
    rc.ramp_index = -1;
    rc.floor_index = 1;
    update_drift_score(rzz, rc, Simulation::kDt, false);
    CHECK(rzz.floor_changes == 0);
    CHECK(rzz.combo < pre_exit_combo + 100.0);

    // 3) Committed corner-to-corner S-turns (>= 1.8 s and >= 50 deg yaw per leg, even with a
    // clean 0.18 s transition through 0 deg) earn cleanly with zero rapid flips and no penalty.
    DriftScore clean{};
    Vec2 cpos{0.0, 0.0};
    for (int leg = 0; leg < 4; ++leg) {
        const double sign = (leg % 2 == 0) ? 1.0 : -1.0;
        for (int t = 0; t < static_cast<int>(1.8 * Simulation::kHz); ++t) {
            cpos += Vec2{15.0 * Simulation::kDt, sign * 6.0 * Simulation::kDt};
            CarState c = make_rest_state(vp, cpos, sign * 0.95);
            c.vel = {15.0, sign * 6.0};
            c.yaw_rate = sign * 0.70;  // ~72 deg real corner arc per leg
            update_drift_score(clean, c, Simulation::kDt, false, 0.9, false, /*pillar_id=*/leg);
            CHECK(!clean.zigzagging);
            CHECK(!clean.circling);
        }
        for (int t = 0; t < static_cast<int>(0.18 * Simulation::kHz); ++t) {
            cpos.x += 15.0 * Simulation::kDt;
            CarState c = make_rest_state(vp, cpos, 0.0);
            c.vel = {15.0, 0.0};
            update_drift_score(clean, c, Simulation::kDt, false);
        }
    }
    CHECK(clean.rapid_flips == 0);
    CHECK(clean.links == 3);
    CHECK_MSG(clean.combo > 1200.0, "clean S-turn combo=%.1f", clean.combo);
}

TEST_CASE(drift, floor_pickups_spawn_clear_across_all_floors_and_seeds) {
    const auto tower = shared_parking_tower();
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        const Garage& g = tower->floor(f);
        std::array<FloorPickup, kFloorPickupCount> first_seed{};
        std::array<FloorPickup, kFloorPickupCount> repeat_seed{};
        std::array<FloorPickup, kFloorPickupCount> other_seed{};

        const std::size_t n1 = generate_floor_pickups(g, 12345ULL, f, 0u, g.spawn_pos, first_seed);
        const std::size_t n2 = generate_floor_pickups(g, 12345ULL, f, 0u, g.spawn_pos, repeat_seed);
        const std::size_t n3 = generate_floor_pickups(g, 98765ULL, f, 0u, g.spawn_pos, other_seed);
        REQUIRE(n1 == kFloorPickupCount);
        REQUIRE(n2 == kFloorPickupCount);
        REQUIRE(n3 == kFloorPickupCount);

        bool any_diff = false;
        for (std::size_t i = 0; i < kFloorPickupCount; ++i) {
            CHECK(first_seed[i] == repeat_seed[i]);  // deterministic for identical seed
            if (length(first_seed[i].pos - other_seed[i].pos) > 1.0) any_diff = true;
        }
        CHECK_MSG(any_diff, "floor %d pickups did not vary across seeds", f);

        // Stress-test 50 seeds per floor for clearance, quadrant spread, and non-ramp placement.
        for (std::uint64_t seed = 1; seed <= 50; ++seed) {
            std::array<FloorPickup, kFloorPickupCount> pks{};
            const std::size_t n = generate_floor_pickups(g, seed * 0x9e3779b97f4a7c15ULL, f, 0u,
                                                         g.spawn_pos, pks);
            REQUIRE(n == kFloorPickupCount);
            std::uint8_t quad_mask = 0u;
            for (std::size_t i = 0; i < n; ++i) {
                CHECK(!pks[i].collected);
                CHECK(std::abs(pks[i].pos.x) <= kRampInnerEdgeX - 3.4);
                CHECK(is_clear(g, OBB{pks[i].pos, {2.0, 2.0}, 0.0}));
                const unsigned q = (pks[i].pos.x >= 0.0 ? 1u : 0u) | (pks[i].pos.y >= 0.0 ? 2u : 0u);
                quad_mask |= static_cast<std::uint8_t>(1u << q);
                for (std::size_t j = i + 1; j < n; ++j) {
                    CHECK_MSG(length(pks[i].pos - pks[j].pos) >= 10.0,
                              "floor %d seed %llu pickups %zu & %zu too close: %.2f m",
                              f, static_cast<unsigned long long>(seed), i, j,
                              length(pks[i].pos - pks[j].pos));
                }
            }
            CHECK_MSG(quad_mask == 0x0Fu, "floor %d seed %llu did not cover all 4 quadrants",
                      f, static_cast<unsigned long long>(seed));
        }
    }
}

TEST_CASE(drift, pickups_unlock_ramp_gate_bank_and_early_ramp_is_penalized) {
    const VehicleParams vp{};
    const Garage b2 = make_tokyo_garage();
    const ParkingTower* tower = b2.parking_tower();
    REQUIRE(tower != nullptr);
    const int up_r = tower->up_ramp_for_floor(0);
    REQUIRE(up_r >= 0);
    const Ramp& r = tower->ramps[static_cast<std::size_t>(up_r)];
    const double rx = 0.5 * (r.min_x + r.max_x);
    const double dir_y = (r.high_y > r.low_y) ? 1.0 : -1.0;

    // 1) Entering a ramp BEFORE collecting all floor pickups triggers the -50% early-ramp penalty
    //    and awards zero floor-clear bonus on arrival.
    {
        Simulation sim(vp, b2);
        REQUIRE(sim.pickups().size() == kFloorPickupCount);
        CHECK(!sim.ramp_gate_open());

        // Give the car a live combo right outside the locked UP ramp portal and drive into it.
        const std::array<FloorPickup, 2> two{{{{-20.0, -20.0}, false}, {{20.0, 20.0}, false}}};
        sim.set_pickups(two);
        CarState st = make_rest_state(vp, {rx, r.low_y - dir_y * 2.0}, dir_y > 0.0 ? 0.5 * kPi : -0.5 * kPi);
        st.vel = {0.0, dir_y * 14.0};
        st.gear = 2;
        st.engine_rpm = 5500.0;
        st.wheel_omega.fill(14.0 / vp.wheel_radius);
        sim.set_state(st);
        // Collect a temporary pickup nearby first to seed an active combo without clearing the floor.
        const std::array<FloorPickup, 2> near_one{{
            FloorPickup{{rx, r.low_y - dir_y * 1.5}, false},
            FloorPickup{{-25.0, -25.0}, false},
        }};
        sim.set_pickups(near_one);

        bool saw_early_pen = false;
        double combo_before_ramp = 0.0;
        double combo_after_ramp = 0.0;
        for (int t = 0; t < 240 * 5; ++t) {
            if (sim.state().ramp_index < 0 && sim.score().combo > 0.0) {
                combo_before_ramp = sim.score().combo;
            }
            sim.step({.throttle = 0.8});
            if (sim.score().early_ramp_penalty) {
                saw_early_pen = true;
                combo_after_ramp = sim.score().combo;
            }
            if (sim.state().floor_index == 1 && sim.state().ramp_index < 0) break;
        }
        CHECK(saw_early_pen);
        CHECK(sim.score().early_ramp_entries >= 1);
        CHECK(sim.score().floors_cleared == 0);
        CHECK_MSG(combo_before_ramp >= kPickupBasePoints && combo_after_ramp <= combo_before_ramp * 0.55,
                  "expected -50%% early-ramp combo penalty (before=%.1f after=%.1f)",
                  combo_before_ramp, combo_after_ramp);
        CHECK(sim.state().floor_index == 1);
        CHECK(sim.pickups().size() == kFloorPickupCount);  // fresh wave spawned on B1F
        CHECK(!sim.ramp_gate_open());
    }

    // 2) Collecting all floor pickups opens the ramp gate; crossing into the next floor banks the
    //    entire combo + floor-clear gate bonus into total and spawns fresh pickups on the next floor.
    {
        Simulation sim(vp, b2);
        const std::array<FloorPickup, 2> path_pks{{
            FloorPickup{{rx, r.low_y - dir_y * 6.0}, false},
            FloorPickup{{rx, r.low_y - dir_y * 2.5}, false},
        }};
        sim.set_pickups(path_pks);
        CarState st = make_rest_state(vp, {rx, r.low_y - dir_y * 9.0}, dir_y > 0.0 ? 0.5 * kPi : -0.5 * kPi);
        st.vel = {0.0, dir_y * 15.0};
        st.gear = 2;
        st.engine_rpm = 5500.0;
        st.wheel_omega.fill(15.0 / vp.wheel_radius);
        sim.set_state(st);

        bool saw_gate_open = false;
        bool saw_gate_bank = false;
        for (int t = 0; t < 240 * 5; ++t) {
            sim.step({.throttle = 0.85});
            if (sim.ramp_gate_open()) saw_gate_open = true;
            if (sim.score().gate_banked_this_tick) saw_gate_bank = true;
            if (sim.state().floor_index == 1 && sim.state().ramp_index < 0) break;
        }
        CHECK(saw_gate_open);
        CHECK(saw_gate_bank);
        CHECK(sim.score().early_ramp_entries == 0);
        CHECK(sim.score().floors_cleared == 1);
        CHECK(sim.score().total_pickups_collected == 2);
        CHECK_MSG(sim.score().total >= 2.0 * kPickupBasePoints + kFloorClearGateBonus,
                  "expected banked pickups + gate bonus >= %.0f, got %.1f",
                  2.0 * kPickupBasePoints + kFloorClearGateBonus, sim.score().total);
        CHECK(sim.score().combo == 0.0);  // cleanly banked into total!
        CHECK(sim.state().floor_index == 1);
        CHECK(sim.pickups().size() == kFloorPickupCount);
        CHECK(!sim.ramp_gate_open());
    }
}
