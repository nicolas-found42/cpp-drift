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

TEST_CASE(ai, mirror_observation_matches_mirrored_physics_across_all_80_dims) {
    auto make_skidpad = []() {
        Garage g = make_tokyo_garage();
        g.walls.clear();
        g.obstacles.clear();
        g.tower.reset();
        g.connected_tower = false;
        g.surface_variation = false;
        g.spawn_pos = {0.0, 0.0};
        g.spawn_yaw = 0.0;
        return g;
    };

    Simulation sim_l(VehicleParams{}, make_skidpad());
    Simulation sim_r(VehicleParams{}, make_skidpad());
    ControllerInput pad_l{};
    pad_l.right_trigger = 30000;
    pad_l.left_stick_x = -21000;  // left steer
    ControllerInput pad_r = pad_l;
    pad_r.left_stick_x = +21000;  // exact mirror right steer

    ControllerAdapter adp_l{};
    ControllerAdapter adp_r{};
    for (int t = 0; t < 240 * 2; ++t) {
        sim_l.step(adp_l.to_control_input(pad_l));
        sim_r.step(adp_r.to_control_input(pad_r));
    }

    std::array<float, kAiObsDim> obs_l{};
    std::array<float, kAiObsDim> obs_r{};
    extract_observation(sim_l, pad_l, obs_l);
    extract_observation(sim_r, pad_r, obs_r);
    mirror_observation(obs_r);

    for (std::size_t i = 0; i < kAiObsDim; ++i) {
        CHECK_MSG(std::abs(obs_l[i] - obs_r[i]) < 1e-3f,
                  "obs[%zu] symmetry mismatch: left=%.6f mirrored_right=%.6f", i,
                  static_cast<double>(obs_l[i]), static_cast<double>(obs_r[i]));
    }
}

TEST_CASE(ai, stale_pillar_skip_works_on_upper_floors) {
    // Regression test for floor-namespaced pillar IDs (floor_index * 1024 + idx): stale-pillar
    // skipping in extract_observation must fire on B1F..RF, not only B2F (floor_index == 0).
    for (Level lv : {Level::Practice, Level::OpenDeck}) {
        Garage g = make_garage(lv);
        REQUIRE(g.floor_index > 0);
        // Find an orbitable pillar on this story with clear room around it.
        int chosen = -1;
        for (std::size_t i = 0; i < g.obstacles.size(); ++i) {
            const Obstacle& o = g.obstacles[i];
            if (o.kind != ObstacleKind::Pillar) continue;
            bool clear_wall = true;
            for (const Wall& w : g.walls) {
                if (dot(w.normal, o.box.center) - w.offset < 6.0) clear_wall = false;
            }
            if (!clear_wall) continue;
            chosen = static_cast<int>(i);
            break;
        }
        REQUIRE(chosen >= 0);
        const Vec2 pcenter = g.obstacles[static_cast<std::size_t>(chosen)].box.center;

        Simulation sim(VehicleParams{}, g);
        CarState st = make_rest_state(sim.params(), pcenter + Vec2{-2.5, 0.0}, 0.0);
        st.floor_index = g.floor_index;
        st.pos_z = g.base_z;
        sim.set_state(st);

        std::array<float, kAiObsDim> obs_fresh{};
        extract_observation(sim, ControllerInput{}, obs_fresh);
        // Nearest pillar must be right in front (~2.5 m ahead -> high proximity > 0.4).
        CHECK_MSG(obs_fresh[48] > 0.4f, "%s: expected close pillar proximity, got %.3f",
                  level_name(lv), static_cast<double>(obs_fresh[48]));

        // Verify that floor-namespaced pillar IDs are produced on floor_index > 0 and skipped
        // in extract_observation once same_pillar_time exceeds 1.2 s.
        const OBB car_obb{st.pos + Vec2{sim.params().box_center_x, 0.0},
                          {sim.params().half_length, sim.params().half_width}, 0.0};
        const PillarClearance pc = pillar_clearance_info(sim.garage(), car_obb);
        CHECK_MSG(pc.pillar_id == g.floor_index * 1024 + chosen,
                  "%s: expected pillar_id=%d, got %d", level_name(lv),
                  g.floor_index * 1024 + chosen, pc.pillar_id);
        CHECK(pc.gap < kPillarClipGap);

        // Drive past the pillar for 1.5 s at constant state via set_state + step so score().last_pillar_id
        // and same_pillar_time accumulate strictly through Simulation::step().
        for (int t = 0; t < static_cast<int>(1.5 * Simulation::kHz); ++t) {
            CarState hold = st;
            hold.vel = {10.0, 5.0};
            hold.gear = 2;
            sim.set_state(hold);
            sim.step({.throttle = 0.2});
        }
        CHECK(sim.score().last_pillar_id == g.floor_index * 1024 + chosen);
        CHECK(sim.score().same_pillar_time > 1.2);

        std::array<float, kAiObsDim> obs_stale{};
        extract_observation(sim, ControllerInput{}, obs_stale);
        // Once stale, obs[48] must skip that pillar and point to a farther fresh pillar.
        CHECK_MSG(obs_stale[48] < obs_fresh[48] - 0.15f,
                  "%s: stale pillar was not skipped (fresh=%.3f stale=%.3f)", level_name(lv),
                  static_cast<double>(obs_fresh[48]), static_cast<double>(obs_stale[48]));
    }
}

TEST_CASE(ai, lidar_covers_obstacles_and_walls_beyond_stack_cache) {
    const VehicleParams vp{};
    auto make_empty_garage = []() {
        Garage g = make_tokyo_garage();
        g.walls.clear();
        g.obstacles.clear();
        g.tower.reset();
        g.connected_tower = false;
        g.spawn_pos = {0.0, 0.0};
        g.spawn_yaw = 0.0;
        return g;
    };

    const double origin_x = vp.box_center_x;
    const double front_face_x = 10.0;
    const double expected_clearance = std::max(0.0, (front_face_x - origin_x) - vp.half_length);
    const float expected_body0 = static_cast<float>(1.0 / (1.0 + expected_clearance / 6.0));
    const float expected_vel2 = static_cast<float>(1.0 / (1.0 + expected_clearance / 9.0));

    // Case 1: 128 distant barriers followed by a nearby barrier 10 m ahead (culled prefix).
    {
        Garage g = make_empty_garage();
        for (int i = 0; i < 128; ++i) {
            g.obstacles.push_back(
                Obstacle{{Vec2{300.0 + static_cast<double>(i) * 4.0, 0.0}, {1.0, 1.0}, 0.0},
                         ObstacleKind::Barrier});
        }
        g.obstacles.push_back(Obstacle{{Vec2{front_face_x + 1.0, 0.0}, {1.0, 2.0}, 0.0},
                                       ObstacleKind::Barrier});
        Simulation sim(vp, g);
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, ControllerInput{}, obs);
        CHECK_NEAR(obs[25], expected_body0, 1e-4f);
        CHECK_NEAR(obs[43], expected_vel2, 1e-4f);
    }

    // Case 2: >128 in-range obstacles filling the stack cache, followed by axis-aligned and
    // rotated barriers in the overflow range (ahead on +x and left on +y).
    {
        Garage g = make_empty_garage();
        for (int i = 0; i < 132; ++i) {
            const double x = -20.0 - static_cast<double>(i % 16) * 2.5;
            const double y = -35.0 + static_cast<double>(i / 16) * 8.0;
            g.obstacles.push_back(Obstacle{{Vec2{x, y}, {0.5, 0.5}, 0.0}, ObstacleKind::Barrier});
        }
        g.obstacles.push_back(Obstacle{{Vec2{front_face_x + 1.0, 0.0}, {1.0, 2.0}, 0.0},
                                       ObstacleKind::Barrier});
        const double left_face_y = 8.0;
        const double diag = std::sqrt(2.0);
        g.obstacles.push_back(Obstacle{{Vec2{origin_x, left_face_y + diag}, {1.0, 1.0}, kPi * 0.25},
                                       ObstacleKind::Barrier});
        Simulation sim(vp, g);
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, ControllerInput{}, obs);
        CHECK_NEAR(obs[25], expected_body0, 1e-4f);
        CHECK_NEAR(obs[43], expected_vel2, 1e-4f);
        const double left_clearance = std::max(0.0, left_face_y - vp.half_width);
        const float expected_left = static_cast<float>(1.0 / (1.0 + left_clearance / 6.0));
        CHECK_NEAR(obs[29], expected_left, 1e-4f);
    }

    // Case 3: >16 walls overflowing the stack wall cache, with the 17th wall 10 m ahead.
    {
        Garage g = make_empty_garage();
        for (int i = 0; i < 16; ++i) {
            g.walls.push_back(Wall{{-1.0, 0.0}, -75.0 - static_cast<double>(i)});
        }
        g.walls.push_back(Wall{{-1.0, 0.0}, -front_face_x});
        Simulation sim(vp, g);
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, ControllerInput{}, obs);
        CHECK_NEAR(obs[25], expected_body0, 1e-4f);
        CHECK_NEAR(obs[43], expected_vel2, 1e-4f);
    }
}

TEST_CASE(ai, pretrained_policy_racks_up_drift_points_with_zero_impacts_on_tokyo_b2) {
    // Default VehicleParams (StreetTune, 2-Way LSD, stability_assist = 0), genuine Simulation::reset().
    const VehicleParams vp{};
    CHECK(vp.stability_assist == 0.0);

    const AiEvalMetrics m60 = evaluate_policy_headless(pretrained_drift_policy(), make_tokyo_garage(), 60.0, vp);
    CHECK_MSG(m60.impacts == 0, "expected 0 impacts on Tokyo B2F 60s, got %d", m60.impacts);
    CHECK_MSG(m60.max_multiplier >= 6.0, "expected >= 6.0x multi-floor multiplier, got %.1fx",
              m60.max_multiplier);
    CHECK_MSG(m60.total_score >= 25000.0, "expected >= 25000 pts in 60s, got %.1f", m60.total_score);
    CHECK_MSG(m60.points_per_second >= 400.0, "expected >= 400 pts/s in 60s, got %.1f",
              m60.points_per_second);
    CHECK_MSG(m60.floors_visited >= 3, "expected >= 3 tower floors visited, got %d",
              m60.floors_visited);
    CHECK_MSG(m60.circle_fraction <= 0.03, "expected <= 3%% circling, got %.1f%%",
              m60.circle_fraction * 100.0);
    CHECK_MSG(m60.unique_cells >= 70, "expected >= 70 spatial cells covered, got %d",
              m60.unique_cells);
    CHECK_MSG(m60.mean_speed_ms * 3.6 >= 38.0, "expected >= 38 km/h mean speed, got %.1f",
              m60.mean_speed_ms * 3.6);
    CHECK_MSG(m60.steer_rms_dt <= 0.22, "expected smooth steering (<= 0.22 rms/step), got %.3f",
              m60.steer_rms_dt);
}

TEST_CASE(ai, pretrained_policy_generalizes_to_all_courses_and_perturbed_spawns) {
    const PolicyWeights& weights = pretrained_drift_policy();

    // Every playable course in the 7-story tower (including Roof Deck downhill!) from its genuine
    // standing spawn box: multi-floor climb/descent, near-zero circling, smooth wheel, and at most
    // one cross-compiler float-rounding graze across all 420 s of closed-loop driving (0 on B2F & RF).
    double sum_score = 0.0;
    int total_impacts = 0;
    for (std::uint8_t i = 0; i < static_cast<std::uint8_t>(Level::Count); ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics m = evaluate_policy_headless(weights, make_garage(lv), 60.0);
        sum_score += m.total_score;
        total_impacts += m.impacts;
        CHECK_MSG(m.impacts <= 1, "%s: expected <= 1 impact, got %d", level_name(lv), m.impacts);
        CHECK_MSG(m.max_multiplier >= 5.0, "%s: expected >= 5.0x multiplier, got %.1fx",
                  level_name(lv), m.max_multiplier);
        CHECK_MSG(m.total_score >= 6000.0, "%s: expected >= 6000 pts in 60s, got %.1f",
                  level_name(lv), m.total_score);
        CHECK_MSG(m.floors_visited >= 2, "%s: expected >= 2 stories visited, got %d",
                  level_name(lv), m.floors_visited);
        CHECK_MSG(m.circle_fraction <= 0.05, "%s: expected <= 5%% circling, got %.1f%%",
                  level_name(lv), m.circle_fraction * 100.0);
        CHECK_MSG(m.unique_cells >= 55, "%s: expected >= 55 unique cells, got %d",
                  level_name(lv), m.unique_cells);
        CHECK_MSG(m.steer_rms_dt <= 0.22, "%s: expected smooth steering (<= 0.22), got %.3f",
                  level_name(lv), m.steer_rms_dt);
        if (lv == Level::TokyoB2 || lv == Level::OpenDeck) {
            CHECK_MSG(m.impacts == 0, "%s: expected 0 impacts, got %d", level_name(lv), m.impacts);
        }
        if (lv == Level::OpenDeck) {
            CHECK_MSG(m.total_score >= 25000.0 && m.floors_visited >= 3,
                      "ROOF DECK downhill expected >= 25000 pts and >= 3 floors, got %.1f / %d",
                      m.total_score, m.floors_visited);
        }
    }
    CHECK_MSG(total_impacts <= 1, "expected <= 1 total impact across all 7 courses, got %d",
              total_impacts);
    const double mean_score = sum_score / static_cast<double>(Level::Count);
    CHECK_MSG(mean_score >= 22000.0, "expected >= 22000 7-course mean score, got %.1f", mean_score);

    // Closed-loop reactivity: perturbed starts (shifted & rotated) still chain cleanly with 0 impacts.
    const std::array<std::pair<Vec2, double>, 3> perturbations{{
        {{2.0, -1.0}, 0.25},
        {{-2.0, 1.5}, -0.30},
        {{3.5, -1.5}, -0.20},
    }};
    for (const auto& [offset, dyaw] : perturbations) {
        Garage g = make_tokyo_garage();
        g.spawn_pos += offset;
        g.spawn_yaw = wrap_angle(g.spawn_yaw + dyaw);
        const AiEvalMetrics m = evaluate_policy_headless(weights, g, 30.0);
        CHECK_MSG(m.impacts == 0, "perturbed spawn (%.1f, %.1f): expected 0 impacts, got %d",
                  offset.x, offset.y, m.impacts);
        CHECK_MSG(m.total_score >= 4000.0, "perturbed spawn (%.1f, %.1f): expected >= 4000 pts, got %.1f",
                  offset.x, offset.y, m.total_score);
        CHECK_MSG(m.circle_fraction <= 0.05, "perturbed spawn (%.1f, %.1f): circling=%.1f%%",
                  offset.x, offset.y, m.circle_fraction * 100.0);
    }
}
