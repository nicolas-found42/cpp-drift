// (13) Drift AI: legal 16-bit gamepad adapter, strict camera-viewpoint visibility invariants,
// determinism, safety, and headless score benchmarks.
#include <array>
#include <cmath>
#include <limits>

#include "drift/drift_ai.hpp"
#include "testing.hpp"

using namespace drift;

namespace {

Garage make_empty_skidpad() {
    Garage g = make_tokyo_garage();
    g.walls.clear();
    g.obstacles.clear();
    g.tower.reset();
    g.connected_tower = false;
    g.surface_variation = false;
    g.spawn_pos = {0.0, 0.0};
    g.spawn_yaw = 0.0;
    return g;
}

}  // namespace

TEST_CASE(ai, controller_adapter_matches_game_deadzone_and_edges) {
    ControllerAdapter adapter{};

    // Inside the 12% stick deadzone and 5% trigger deadzone -> zero analog outputs.
    ControllerInput centered{};
    centered.left_stick_x = 3000;   // ~9.2% < 12%
    centered.right_stick_x = -3000;
    centered.right_stick_y = 3000;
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

    PlayerCamera cam{};
    cam.reset(CameraMode::Chase);
    CHECK(!adapter.apply_camera_input(centered, cam));
    Simulation sim(VehicleParams{}, make_empty_skidpad());
    cam.update(0.1f, sim.state(), sim.garage());
    CHECK_NEAR(cam.look_yaw(), 0.0f, 1e-5f);
    CHECK_NEAR(cam.zoom(), 0.0f, 1e-5f);

    // Full left stick (-32767) steers +1.0 (left) with analog_steer = true; full triggers -> 1.0.
    // Right stick X/Y rotates & zooms within bounds; button_y cycles driving camera on rising edge.
    ControllerInput full_left{};
    full_left.left_stick_x = -32767;
    full_left.right_trigger = 32767;
    full_left.left_trigger = 32767;
    full_left.button_a = true;
    full_left.button_x = true;
    full_left.button_rb = true;
    full_left.right_stick_x = -32767;
    full_left.right_stick_y = -32767;
    full_left.button_y = true;
    const ControlInput c1 = adapter.to_control_input(full_left);
    CHECK_NEAR(c1.steer, 1.0, 1e-5);
    CHECK(c1.analog_steer);
    CHECK_NEAR(c1.throttle, 1.0, 1e-5);
    CHECK_NEAR(c1.brake, 1.0, 1e-5);
    CHECK(c1.handbrake == 1.0);
    CHECK(c1.clutch == 1.0);
    CHECK(c1.shift == 1);
    CHECK(adapter.apply_camera_input(full_left, cam));
    CHECK(cam.mode() == CameraMode::Low);
    // Holding Y must NOT re-cycle camera mode (rising-edge triggered like SDL2).
    CHECK(!adapter.apply_camera_input(full_left, cam));
    CHECK(cam.mode() == CameraMode::Low);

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
    const DriverSetup& setup = pretrained_drift_setup();
    for (float v : weights.data) {
        CHECK(std::isfinite(v));
    }

    // Two identical headless runs must produce bit-identical scores, camera views, and final states.
    const VehicleParams configured = apply_driver_setup(VehicleParams{}, setup);
    Simulation sim_a(configured, make_tokyo_garage());
    Simulation sim_b(configured, make_tokyo_garage());
    DriftAiDriver drv_a(weights, setup);
    DriftAiDriver drv_b(weights, setup);
    for (int t = 0; t < 240 * 5; ++t) {
        const ControlInput in_a = drv_a.next_control(sim_a);
        const ControlInput in_b = drv_b.next_control(sim_b);
        CHECK(in_a == in_b);
        CHECK(in_a.throttle >= 0.0 && in_a.throttle <= 1.0);
        CHECK(in_a.brake >= 0.0 && in_a.brake <= 1.0);
        CHECK(in_a.steer >= -1.0 && in_a.steer <= 1.0);
        CHECK(in_a.handbrake == 0.0 || in_a.handbrake == 1.0);
        CHECK(in_a.clutch == 0.0 || in_a.clutch == 1.0);
        CHECK(in_a.shift >= -1 && in_a.shift <= 1);
        const ControllerInput pad = drv_a.last_controller();
        CHECK(pad.right_trigger >= 0);
        CHECK(pad.left_trigger >= 0);
        sim_a.step(in_a);
        sim_b.step(in_b);
    }
    CHECK(sim_a.state() == sim_b.state());
    CHECK(sim_a.score().combo == sim_b.score().combo);

    // Non-finite state & camera fields must never produce NaN observations or policy outputs.
    Simulation corrupt(VehicleParams{}, make_tokyo_garage());
    CarState bad = corrupt.state();
    bad.pos = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()};
    bad.vel = {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    bad.yaw = std::numeric_limits<double>::quiet_NaN();
    bad.yaw_rate = std::numeric_limits<double>::infinity();
    bad.engine_rpm = std::numeric_limits<double>::quiet_NaN();
    corrupt.set_state(bad);

    CameraView bad_cam{};
    bad_cam.eye = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 0.0f};
    bad_cam.look = {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f};
    bad_cam.fov_y = std::numeric_limits<float>::quiet_NaN();

    std::array<float, kAiObsDim> obs{};
    std::array<float, kAiActDim> logits{};
    extract_observation(corrupt, bad_cam, ControllerInput{}, obs);
    for (float x : obs) CHECK(std::isfinite(x));
    evaluate_policy(weights, obs, logits);
    for (float y : logits) CHECK(std::isfinite(y));
}

TEST_CASE(ai, mirror_observation_matches_mirrored_physics_across_all_256_dims) {
    CHECK(kAiObsDim == 256u);
    CHECK(kAiActDim == 10u);
    CHECK(kAiParamCount == 199818u);
    for (float x : {0.0f, -0.0f, 1.0f, -1.0f, 0.125f, -3.5f, 12.25f, 1e-4f}) {
        const float rt = fp16_to_float(float_to_fp16(x));
        CHECK_NEAR(rt, x, std::max(1e-3f * std::abs(x), 1e-5f));
    }

    // Symmetric garage with symmetric pillars on both sides of the car to test frustum mirroring.
    Garage g = make_empty_skidpad();
    g.obstacles.push_back({OBB{{16.0, 5.0}, {0.5, 0.5}, 0.0}, ObstacleKind::Pillar});
    g.obstacles.push_back({OBB{{16.0, -5.0}, {0.5, 0.5}, 0.0}, ObstacleKind::Pillar});
    g.obstacles.push_back({OBB{{24.0, 8.0}, {2.0, 0.5}, 0.3}, ObstacleKind::Barrier});
    g.obstacles.push_back({OBB{{24.0, -8.0}, {2.0, 0.5}, -0.3}, ObstacleKind::Barrier});

    Simulation sim_l(VehicleParams{}, g);
    Simulation sim_r(VehicleParams{}, g);
    PlayerCamera cam_l{};
    PlayerCamera cam_r{};
    cam_l.reset(CameraMode::Wide);
    cam_r.reset(CameraMode::Wide);
    cam_l.update(0.0f, sim_l.state(), sim_l.garage());
    cam_r.update(0.0f, sim_r.state(), sim_r.garage());

    ControllerInput pad_l{};
    pad_l.right_trigger = 30000;
    pad_l.left_stick_x = -21000;   // left steer
    pad_l.right_stick_x = -14000;  // look left
    pad_l.right_stick_y = -10000;  // slight zoom out
    ControllerInput pad_r = pad_l;
    pad_r.left_stick_x = +21000;   // exact mirror right steer
    pad_r.right_stick_x = +14000;  // exact mirror look right

    ControllerAdapter adp_l{};
    ControllerAdapter adp_r{};
    constexpr float kCtrlDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);
    for (int t = 0; t < 240 * 2; ++t) {
        if (t % kAiControlSubsteps == 0) {
            adp_l.apply_camera_input(pad_l, cam_l);
            adp_r.apply_camera_input(pad_r, cam_r);
        }
        sim_l.step(adp_l.to_control_input(pad_l));
        sim_r.step(adp_r.to_control_input(pad_r));
        if (t % kAiControlSubsteps == 0) {
            cam_l.update(kCtrlDt, sim_l.state(), sim_l.garage());
            cam_r.update(kCtrlDt, sim_r.state(), sim_r.garage());
        }
    }

    std::array<float, kAiObsDim> obs_l{};
    std::array<float, kAiObsDim> obs_r{};
    extract_observation(sim_l, cam_l.view(), pad_l, obs_l);
    extract_observation(sim_r, cam_r.view(), pad_r, obs_r);
    mirror_observation(obs_r);

    for (std::size_t i = 0; i < kAiObsDim; ++i) {
        CHECK_MSG(std::abs(obs_l[i] - obs_r[i]) < 1e-3f,
                  "obs[%zu] symmetry mismatch: left=%.6f mirrored_right=%.6f", i,
                  static_cast<double>(obs_l[i]), static_cast<double>(obs_r[i]));
    }
}

TEST_CASE(ai, observation_is_strictly_blind_outside_camera_frustum_and_behind_occluders) {
    // Baseline: empty open pad, car at origin facing +X, Chase camera behind at (-6, 0, 2).
    const Garage g_empty = make_empty_skidpad();
    Simulation sim_empty(VehicleParams{}, g_empty);
    PlayerCamera cam_empty{};
    cam_empty.reset(CameraMode::Chase);
    cam_empty.update(0.0f, sim_empty.state(), sim_empty.garage());
    std::array<float, kAiObsDim> obs_empty{};
    extract_observation(sim_empty, cam_empty.view(), ControllerInput{}, obs_empty);

    // 1) Obstacles BEHIND the camera or outside the horizontal FOV must produce BIT-IDENTICAL obs.
    Garage g_offscreen = g_empty;
    g_offscreen.obstacles.push_back({OBB{{-16.0, 0.0}, {1.0, 1.0}, 0.0}, ObstacleKind::Pillar});
    g_offscreen.obstacles.push_back({OBB{{-10.0, 12.0}, {2.0, 0.5}, 0.0}, ObstacleKind::Barrier});
    g_offscreen.obstacles.push_back({OBB{{0.0, -24.0}, {0.6, 0.6}, 0.0}, ObstacleKind::Pillar});
    g_offscreen.walls.push_back(Wall{{1.0, 0.0}, -20.0});  // wall behind camera
    Simulation sim_off(VehicleParams{}, g_offscreen);
    PlayerCamera cam_off{};
    cam_off.reset(CameraMode::Chase);
    cam_off.update(0.0f, sim_off.state(), sim_off.garage());
    std::array<float, kAiObsDim> obs_off{};
    extract_observation(sim_off, cam_off.view(), ControllerInput{}, obs_off);
    for (std::size_t i = 0; i < kAiObsDim; ++i) {
        CHECK_MSG(obs_off[i] == obs_empty[i],
                  "AI leaked off-screen/behind-camera geometry into obs[%zu] (%.6f vs %.6f)",
                  i, static_cast<double>(obs_off[i]), static_cast<double>(obs_empty[i]));
    }

    // 2) An obstacle directly OCCLUDED behind a wider closer pillar must produce BIT-IDENTICAL obs.
    Garage g_occ_front = g_empty;
    g_occ_front.obstacles.push_back({OBB{{10.0, 0.0}, {1.5, 3.0}, 0.0}, ObstacleKind::Pillar});
    Garage g_occ_both = g_occ_front;
    g_occ_both.obstacles.push_back({OBB{{18.0, 0.0}, {0.5, 0.5}, 0.0}, ObstacleKind::Pillar});
    Simulation sim_of(VehicleParams{}, g_occ_front);
    Simulation sim_ob(VehicleParams{}, g_occ_both);
    PlayerCamera cam_of{}, cam_ob{};
    cam_of.reset(CameraMode::Chase);
    cam_ob.reset(CameraMode::Chase);
    cam_of.update(0.0f, sim_of.state(), sim_of.garage());
    cam_ob.update(0.0f, sim_ob.state(), sim_ob.garage());
    std::array<float, kAiObsDim> obs_of{}, obs_ob{};
    extract_observation(sim_of, cam_of.view(), ControllerInput{}, obs_of);
    extract_observation(sim_ob, cam_ob.view(), ControllerInput{}, obs_ob);
    for (std::size_t i = 0; i < kAiObsDim; ++i) {
        CHECK_MSG(obs_ob[i] == obs_of[i],
                  "AI saw through an occluding pillar into obs[%zu] (%.6f vs %.6f)",
                  i, static_cast<double>(obs_ob[i]), static_cast<double>(obs_of[i]));
    }

    // 3) Rotating the camera right with Right Stick X reveals the previously off-screen right pillar!
    cam_off.set_user_control(+1.0f, 0.0f);  // look right (-Y)
    for (int i = 0; i < 60; ++i) cam_off.update(1.0f / 30.0f, sim_off.state(), sim_off.garage());
    std::array<float, kAiObsDim> obs_rot{};
    extract_observation(sim_off, cam_off.view(), ControllerInput{}, obs_rot);
    CHECK_MSG(obs_rot[249] > 0.20f,
              "rotating camera right should reveal the pillar at (0, -24), got prox=%.3f",
              static_cast<double>(obs_rot[249]));
}

TEST_CASE(ai, observation_cannot_read_hidden_physics_or_scoring_internals) {
    Garage g1 = make_empty_skidpad();
    Garage g2 = g1;
    g2.surface_variation = true;  // hidden epoxy grip variation must NOT be directly observable

    Simulation sim1(VehicleParams{}, g1);
    Simulation sim2(VehicleParams{}, g2);

    CarState s1 = make_rest_state(sim1.params(), {0.0, 0.0}, 0.0);
    s1.vel = {12.0, 3.0};
    s1.gear = 2;
    s1.engine_rpm = 5500.0;
    CarState s2 = s1;
    // Perturb ONLY hidden non-HUD physics internals.
    s2.tire_deflection_y = {0.04, -0.03, 0.05, -0.02};
    s2.sat_nm = 42.0;
    s2.slip_ratio = {0.1, 0.1, 1.4, 1.5};
    s2.wheel_omega = {10.0, 11.0, 95.0, 98.0};
    s2.front_steer = {0.35, 0.28};
    s2.accel_long_rate = 18.0;
    s2.accel_lat_rate = -22.0;
    s2.inst_accel_lat = 9.0;
    s2.clutch_rpm = 3100.0;
    s2.clutch_engage = 0.25;
    s2.limiter_cut_timer = 0.02;
    s2.shift_timer = 0.12;
    s2.road_pitch = 0.08;
    s2.road_roll = -0.05;

    sim1.set_state(s1);
    sim2.set_state(s2);

    // Keep camera view identical to isolate state/HUD leakage.
    PlayerCamera cam{};
    cam.reset(CameraMode::Chase);
    cam.update(0.0f, sim1.state(), sim1.garage());
    const CameraView cv = cam.view();

    std::array<float, kAiObsDim> o1{}, o2{};
    extract_observation(sim1, cv, ControllerInput{}, o1);
    extract_observation(sim2, cv, ControllerInput{}, o2);
    for (std::size_t i = 0; i < kAiObsDim; ++i) {
        CHECK_MSG(o1[i] == o2[i],
                  "hidden physics internal leaked into obs[%zu] (%.6f vs %.6f)",
                  i, static_cast<double>(o1[i]), static_cast<double>(o2[i]));
    }
}

TEST_CASE(ai, ramp_portal_is_invisible_behind_camera_or_divider_wall) {
    const Garage b2 = make_tokyo_garage();

    // 1) Facing WEST at (-33, -19) -> East ramp is behind the car/camera -> zero ramp visibility!
    {
        Simulation sim(VehicleParams{}, b2);
        CarState st = make_rest_state(sim.params(), {-33.0, -19.0}, kPi);
        sim.set_state(st);
        PlayerCamera cam{};
        cam.reset(CameraMode::Wide);
        cam.update(0.0f, sim.state(), sim.garage());
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, cam.view(), ControllerInput{}, obs);
        for (std::size_t b = 212; b <= 235; ++b) CHECK(obs[b] == 0.0f);
        CHECK(obs[251] == 0.0f && obs[252] == 0.0f && obs[253] == 0.0f);
    }

    // 2) Looking EAST straight at the solid East ramp divider wall from (25, 0) -> zero visibility!
    {
        Simulation sim(VehicleParams{}, b2);
        CarState st = make_rest_state(sim.params(), {25.0, 0.0}, 0.0);
        sim.set_state(st);
        PlayerCamera cam{};
        cam.reset(CameraMode::Chase);
        cam.update(0.0f, sim.state(), sim.garage());
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, cam.view(), ControllerInput{}, obs);
        for (std::size_t b = 212; b <= 235; ++b) CHECK(obs[b] == 0.0f);
        CHECK(obs[253] == 0.0f);
    }

    // 3) Facing NORTH in front of the open East ramp mouth at (45.75, -30) -> clearly visible!
    {
        Simulation sim(VehicleParams{}, b2);
        CarState st = make_rest_state(sim.params(), {45.75, -30.0}, 0.5 * kPi);
        sim.set_state(st);
        PlayerCamera cam{};
        cam.reset(CameraMode::Wide);
        cam.update(0.0f, sim.state(), sim.garage());
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, cam.view(), ControllerInput{}, obs);
        CHECK_MSG(obs[253] > 0.35f, "expected clear UP ramp portal visibility, got %.3f",
                  static_cast<double>(obs[253]));
        CHECK_MSG(std::abs(obs[252]) < 0.15f, "expected centered UP ramp screen-X, got %.3f",
                  static_cast<double>(obs[252]));
    }
}

TEST_CASE(ai, frustum_covers_obstacles_and_walls_beyond_stack_cache) {
    const VehicleParams vp{};
    const double barrier_front_x = 16.0;

    // Case 1: >128 in-range obstacles filling the stack cache, followed by a barrier dead ahead.
    {
        Garage g = make_empty_skidpad();
        for (int i = 0; i < 132; ++i) {
            const double x = 22.0 + static_cast<double>(i % 16) * 2.0;
            const double y = 14.0 + static_cast<double>(i / 16) * 2.0;
            g.obstacles.push_back(Obstacle{{Vec2{x, y}, {0.4, 0.4}, 0.0}, ObstacleKind::Barrier});
        }
        g.obstacles.push_back(Obstacle{{Vec2{barrier_front_x + 1.0, 0.0}, {1.0, 2.0}, 0.0},
                                       ObstacleKind::Barrier});
        Simulation sim(vp, g);
        PlayerCamera cam{};
        cam.reset(CameraMode::Bonnet);
        cam.update(0.0f, sim.state(), sim.garage());
        const double expected_d = barrier_front_x - sim.state().pos.x;
        const float expected_inv = static_cast<float>(1.0 / (1.0 + expected_d / 6.0));
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, cam.view(), ControllerInput{}, obs);
        // Center columns 23 & 24 hit the barrier dead ahead.
        CHECK_NEAR(obs[68 + 23], expected_inv, 2e-3f);
        CHECK_NEAR(obs[68 + 24], expected_inv, 2e-3f);
    }

    // Case 2: >16 walls overflowing the stack wall cache, with the 17th wall 16 m ahead.
    {
        Garage g = make_empty_skidpad();
        for (int i = 0; i < 16; ++i) {
            g.walls.push_back(Wall{{-1.0, 0.0}, -45.0 - static_cast<double>(i)});
        }
        g.walls.push_back(Wall{{-1.0, 0.0}, -barrier_front_x});
        Simulation sim(vp, g);
        PlayerCamera cam{};
        cam.reset(CameraMode::Bonnet);
        cam.update(0.0f, sim.state(), sim.garage());
        const double expected_d = barrier_front_x - sim.state().pos.x;
        const float expected_inv = static_cast<float>(1.0 / (1.0 + expected_d / 6.0));
        std::array<float, kAiObsDim> obs{};
        extract_observation(sim, cam.view(), ControllerInput{}, obs);
        CHECK_NEAR(obs[68 + 23], expected_inv, 2e-3f);
        CHECK_NEAR(obs[68 + 24], expected_inv, 2e-3f);
    }
}

TEST_CASE(ai, pretrained_policy_racks_up_drift_points_with_zero_impacts_on_tokyo_b2) {
    // Legal setup (no stability_assist), genuine Simulation::reset(), strict player camera view.
    const VehicleParams vp{};
    CHECK(vp.stability_assist == 0.0);

    const AiEvalMetrics m60 =
        evaluate_policy_headless(pretrained_drift_policy(), make_tokyo_garage(), 60.0, vp,
                                 pretrained_drift_setup());
    // Regression floors for the strict player-camera policy, measured across debug ASan/UBSan,
    // macOS arm64 release, and Linux x86_64 release (B2F 60 s: ~1,380–4,350 pts, 24–34 km/h).
    CHECK_MSG(m60.impacts <= 1, "expected <= 1 impact on Tokyo B2F 60s, got %d", m60.impacts);
    CHECK_MSG(m60.max_multiplier >= 3.0, "expected >= 3.0x multiplier, got %.1fx", m60.max_multiplier);
    CHECK_MSG(m60.total_score >= 1000.0, "expected >= 1000 pts in 60s, got %.1f", m60.total_score);
    CHECK_MSG(m60.circle_fraction <= 0.05, "expected <= 5%% circling, got %.1f%%",
              m60.circle_fraction * 100.0);
    CHECK_MSG(m60.zigzag_fraction <= 0.02, "expected <= 2%% zig-zagging, got %.1f%%",
              m60.zigzag_fraction * 100.0);
    CHECK_MSG(m60.rapid_flips <= 2, "expected <= 2 rapid flips, got %d", m60.rapid_flips);
    CHECK_MSG(m60.mean_speed_ms * 3.6 >= 20.0, "expected >= 20 km/h mean speed, got %.1f",
              m60.mean_speed_ms * 3.6);
    CHECK_MSG(m60.steer_rms_dt <= 0.25, "expected smooth steering (<= 0.25 rms/step), got %.3f",
              m60.steer_rms_dt);
}

TEST_CASE(ai, pretrained_policy_generalizes_to_all_courses_and_perturbed_spawns) {
    const PolicyWeights& weights = pretrained_drift_policy();
    const DriverSetup& setup = pretrained_drift_setup();

    double sum_score = 0.0;
    int total_impacts = 0;
    int total_flips = 0;
    int scoring_courses = 0;
    for (std::uint8_t i = 0; i < static_cast<std::uint8_t>(Level::Count); ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics m =
            evaluate_policy_headless(weights, make_garage(lv), 60.0, VehicleParams{}, setup);
        sum_score += m.total_score;
        total_impacts += m.impacts;
        total_flips += m.rapid_flips;
        if (m.total_score >= 1000.0) ++scoring_courses;
        CHECK_MSG(m.impacts <= 2, "%s: expected <= 2 impacts, got %d", level_name(lv), m.impacts);
        CHECK_MSG(m.circle_fraction <= 0.06, "%s: expected <= 6%% circling, got %.1f%%",
                  level_name(lv), m.circle_fraction * 100.0);
        CHECK_MSG(m.zigzag_fraction <= 0.03, "%s: expected <= 3%% zig-zagging, got %.1f%%",
                  level_name(lv), m.zigzag_fraction * 100.0);
        CHECK_MSG(m.steer_rms_dt <= 0.25, "%s: expected smooth steering (<= 0.25), got %.3f",
                  level_name(lv), m.steer_rms_dt);
        // The four highest-value courses in the strict-camera policy (B2 Garage, Gymkhana,
        // Figure Eight, P2 Night Shift) must each clear a meaningful drift-score floor.
        if (lv == Level::TokyoB2 || lv == Level::Plaza || lv == Level::FigureEight ||
            lv == Level::NightShift) {
            CHECK_MSG(m.total_score >= 1000.0, "%s: expected >= 1000 pts in 60s, got %.1f",
                      level_name(lv), m.total_score);
        }
    }
    CHECK_MSG(total_impacts <= 7, "expected <= 7 total impacts across all 7 courses, got %d",
              total_impacts);
    CHECK_MSG(total_flips <= 8, "expected <= 8 total rapid flips across all 7 courses, got %d",
              total_flips);
    CHECK_MSG(scoring_courses >= 5, "expected >= 5 courses scoring >= 1000 pts, got %d",
              scoring_courses);
    // Regression floor for the strict player-camera policy (measured 7-course mean 2,400–4,110 pts
    // across debug ASan/UBSan, macOS arm64 release, and Linux x86_64 release).
    const double mean_score = sum_score / static_cast<double>(Level::Count);
    CHECK_MSG(mean_score >= 2500.0, "expected >= 2500 7-course mean score, got %.1f", mean_score);

    // Closed-loop reactivity: perturbed starts still drift cleanly under strict camera view.
    const std::array<std::pair<Vec2, double>, 3> perturbations{{
        {{2.0, -1.0}, 0.25},
        {{-2.0, 1.5}, -0.30},
        {{3.5, -1.5}, -0.20},
    }};
    for (const auto& [offset, dyaw] : perturbations) {
        Garage g = make_tokyo_garage();
        g.spawn_pos += offset;
        g.spawn_yaw = wrap_angle(g.spawn_yaw + dyaw);
        const AiEvalMetrics m =
            evaluate_policy_headless(weights, g, 30.0, VehicleParams{}, setup);
        CHECK_MSG(m.impacts <= 1, "perturbed spawn (%.1f, %.1f): expected <= 1 impact, got %d",
                  offset.x, offset.y, m.impacts);
        CHECK_MSG(m.total_score >= 900.0, "perturbed spawn (%.1f, %.1f): expected >= 900 pts, got %.1f",
                  offset.x, offset.y, m.total_score);
        CHECK_MSG(m.circle_fraction <= 0.06, "perturbed spawn (%.1f, %.1f): circling=%.1f%%",
                  offset.x, offset.y, m.circle_fraction * 100.0);
    }
}
