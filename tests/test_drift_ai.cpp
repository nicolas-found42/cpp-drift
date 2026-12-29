// (13) Drift AI: legal 16-bit gamepad adapter, determinism, safety, and headless score benchmarks.
#include <array>
#include <cmath>
#include <limits>

#include "drift/drift_ai.hpp"
#include "testing.hpp"

using namespace drift;

TEST_CASE(ai, controller_adapter_matches_game_deadzone_and_edges) {
    ControllerAdapter adapter{};

    // Inside the 12% stick deadzone and 5% trigger deadzone -> zero analog outputs.
    ControllerInput centered{};
    centered.left_stick_x = 3000;   // ~9.2% < 12%
    centered.right_trigger = 1200;  // ~3.7% < 5%
    centered.left_trigger = 1200;
    const ControlInput c0 = adapter.to_control_input(centered);
    CHECK(c0.steer == 0.0);
    CHECK(!c0.analog_steer);
    CHECK(c0.throttle == 0.0);
    CHECK(c0.brake == 0.0);
    CHECK(c0.handbrake == 0.0);
    CHECK(c0.clutch == 0.0);
    CHECK(c0.shift == 0);
    CHECK(!c0.toggle_auto);

    // Full left stick (-32767) steers +1.0 (left) with analog_steer = true; full triggers -> 1.0.
    ControllerInput full_left{};
    full_left.left_stick_x = -32767;
    full_left.right_trigger = 32767;
    full_left.left_trigger = 32767;
    full_left.button_a = true;
    full_left.button_x = true;
    full_left.button_rb = true;
    const ControlInput c1 = adapter.to_control_input(full_left);
    CHECK_NEAR(c1.steer, 1.0, 1e-5);
    CHECK(c1.analog_steer);
    CHECK_NEAR(c1.throttle, 1.0, 1e-5);
    CHECK_NEAR(c1.brake, 1.0, 1e-5);
    CHECK(c1.handbrake == 1.0);
    CHECK(c1.clutch == 1.0);
    CHECK(c1.shift == 1);

    // Holding RB on the next frame must NOT re-fire shift (rising-edge triggered like SDL2).
    const ControlInput c2 = adapter.to_control_input(full_left);
    CHECK(c2.shift == 0);

    // Releasing RB and pressing LB fires shift = -1 once; full right stick steers -1.0.
    ControllerInput full_right{};
    full_right.left_stick_x = 32767;
    full_right.button_lb = true;
    const ControlInput c3 = adapter.to_control_input(full_right);
    CHECK_NEAR(c3.steer, -1.0, 1e-5);
    CHECK(c3.analog_steer);
    CHECK(c3.shift == -1);
    CHECK(adapter.to_control_input(full_right).shift == 0);
}

TEST_CASE(ai, observation_and_policy_are_deterministic_and_nan_safe) {
    const PolicyWeights& weights = pretrained_drift_policy();
    for (float v : weights.data) {
        CHECK(std::isfinite(v));
    }

    // Two identical headless runs must produce bit-identical scores and final states.
    Simulation sim_a(VehicleParams{}, make_tokyo_garage());
    Simulation sim_b(VehicleParams{}, make_tokyo_garage());
    DriftAiDriver drv_a(weights);
    DriftAiDriver drv_b(weights);
    for (int t = 0; t < 240 * 5; ++t) {
        const ControlInput in_a = drv_a.next_control(sim_a);
        const ControlInput in_b = drv_b.next_control(sim_b);
        CHECK(in_a == in_b);
        // Every emitted control must stay strictly within legal gamepad bounds.
        CHECK(in_a.throttle >= 0.0 && in_a.throttle <= 1.0);
        CHECK(in_a.brake >= 0.0 && in_a.brake <= 1.0);
        CHECK(in_a.steer >= -1.0 && in_a.steer <= 1.0);
        CHECK(in_a.handbrake == 0.0 || in_a.handbrake == 1.0);
        CHECK(in_a.clutch == 0.0 || in_a.clutch == 1.0);
        CHECK(in_a.shift >= -1 && in_a.shift <= 1);
        CHECK(!in_a.toggle_auto);
        const ControllerInput pad = drv_a.last_controller();
        CHECK(pad.right_trigger >= 0);
        CHECK(pad.left_trigger >= 0);
        sim_a.step(in_a);
        sim_b.step(in_b);
    }
    CHECK(sim_a.state() == sim_b.state());
    CHECK(sim_a.score().combo == sim_b.score().combo);

    // Non-finite state fields must never produce NaN observations or policy outputs.
    Simulation corrupt(VehicleParams{}, make_tokyo_garage());
    CarState bad = corrupt.state();
    bad.pos = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()};
    bad.vel = {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    bad.yaw = std::numeric_limits<double>::quiet_NaN();
    bad.yaw_rate = std::numeric_limits<double>::infinity();
    bad.engine_rpm = std::numeric_limits<double>::quiet_NaN();
    corrupt.set_state(bad);

    std::array<float, kAiObsDim> obs{};
    std::array<float, kAiActDim> logits{};
    extract_observation(corrupt, ControllerInput{}, obs);
    for (float x : obs) CHECK(std::isfinite(x));
    evaluate_policy(weights, obs, logits);
    for (float y : logits) CHECK(std::isfinite(y));
}

TEST_CASE(ai, pretrained_policy_racks_up_drift_points_with_zero_impacts_on_tokyo_b2) {
    // Default VehicleParams (StreetTune, 2-Way LSD, stability_assist = 0), genuine Simulation::reset().
    const VehicleParams vp{};
    CHECK(vp.stability_assist == 0.0);

    const AiEvalMetrics m30 = evaluate_policy_headless(pretrained_drift_policy(), make_tokyo_garage(), 30.0, vp);
    CHECK_MSG(m30.impacts == 0, "expected 0 impacts on Tokyo B2F 30s, got %d", m30.impacts);
    CHECK_MSG(m30.max_multiplier >= 5.0, "expected 5.0x multiplier within 30s, got %.1fx", m30.max_multiplier);
    CHECK_MSG(m30.total_score >= 5000.0, "expected >= 5000 pts in 30s, got %.1f", m30.total_score);
    CHECK_MSG(m30.points_per_second >= 165.0, "expected >= 165 pts/s in 30s, got %.1f", m30.points_per_second);
    CHECK_MSG(m30.drift_fraction >= 0.85, "expected >= 85%% drift time, got %.1f%%", m30.drift_fraction * 100.0);
    CHECK_MSG(m30.clip_fraction >= 0.75, "expected >= 75%% pillar clip time, got %.1f%%", m30.clip_fraction * 100.0);
}

TEST_CASE(ai, pretrained_policy_generalizes_to_all_courses_and_perturbed_spawns) {
    const PolicyWeights& weights = pretrained_drift_policy();

    // Every playable course from its genuine spawn box: 0 impacts, 5.0x multiplier, high score.
    for (std::uint8_t i = 0; i < static_cast<std::uint8_t>(Level::Count); ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics m = evaluate_policy_headless(weights, make_garage(lv), 30.0);
        CHECK_MSG(m.impacts == 0, "%s: expected 0 impacts, got %d", level_name(lv), m.impacts);
        CHECK_MSG(m.max_multiplier >= 5.0, "%s: expected 5.0x multiplier, got %.1fx",
                  level_name(lv), m.max_multiplier);
        CHECK_MSG(m.total_score >= 4500.0, "%s: expected >= 4500 pts in 30s, got %.1f",
                  level_name(lv), m.total_score);
    }

    // Closed-loop reactivity: perturbed spawns (including rotated/shifted starts) still score cleanly.
    const std::array<std::pair<Vec2, double>, 3> perturbations{{
        {{2.0, -1.0}, 0.25},
        {{-2.0, 1.5}, -0.30},
        {{10.0, 5.0}, 1.50},
    }};
    for (const auto& [offset, dyaw] : perturbations) {
        Garage g = make_tokyo_garage();
        g.spawn_pos += offset;
        g.spawn_yaw = wrap_angle(g.spawn_yaw + dyaw);
        const AiEvalMetrics m = evaluate_policy_headless(weights, g, 30.0);
        CHECK_MSG(m.impacts == 0, "perturbed spawn (%.1f, %.1f): expected 0 impacts, got %d",
                  offset.x, offset.y, m.impacts);
        CHECK_MSG(m.total_score >= 4500.0, "perturbed spawn (%.1f, %.1f): expected >= 4500 pts, got %.1f",
                  offset.x, offset.y, m.total_score);
    }
}
