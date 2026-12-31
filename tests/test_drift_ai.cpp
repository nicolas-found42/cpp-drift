// (13) Drift AI: legal 16-bit gamepad adapter, strict camera-viewpoint visibility invariants,
// determinism, safety, and headless score benchmarks.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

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

TEST_CASE(ai, pickup_observation_is_camera_occluded_and_mirror_symmetric) {
    // 1) Behind-camera / off-screen / pillar-occluded pickups must produce BIT-IDENTICAL zero
    //    pickup retina channels [140..163] and [242..243].
    Garage g = make_empty_skidpad();
    g.obstacles.push_back({OBB{{10.0, 0.0}, {1.5, 3.0}, 0.0}, ObstacleKind::Pillar});
    Simulation sim_none(VehicleParams{}, g);
    Simulation sim_hidden(VehicleParams{}, g);
    const std::array<FloorPickup, 3> hidden_pks{{
        {{-14.0, 0.0}, false},   // behind camera
        {{0.0, -24.0}, false},   // outside horizontal FOV (right)
        {{18.0, 0.0}, false},    // directly occluded behind pillar at (10, 0)
    }};
    sim_hidden.set_pickups(hidden_pks);

    PlayerCamera cam{};
    cam.reset(CameraMode::Chase);
    cam.update(0.0f, sim_none.state(), sim_none.garage());
    std::array<float, kAiObsDim> o_none{}, o_hid{};
    extract_observation(sim_none, cam.view(), ControllerInput{}, o_none);
    extract_observation(sim_hidden, cam.view(), ControllerInput{}, o_hid);
    for (std::size_t b = 140; b <= 163; ++b) {
        CHECK(o_hid[b] == 0.0f);
        CHECK(o_hid[b] == o_none[b]);
    }
    CHECK(o_hid[242] == 0.0f && o_hid[243] == 0.0f);

    // Rotating the camera right reveals the previously off-screen pickup at (0, -24).
    cam.set_user_control(+1.0f, 0.0f);
    for (int i = 0; i < 60; ++i) cam.update(1.0f / 30.0f, sim_hidden.state(), sim_hidden.garage());
    std::array<float, kAiObsDim> o_rot{};
    extract_observation(sim_hidden, cam.view(), ControllerInput{}, o_rot);
    CHECK_MSG(o_rot[243] > 0.25f, "rotating camera right should reveal pickup at (0,-24), got %.3f",
              static_cast<double>(o_rot[243]));

    // 2) Exact mirror involution with symmetric visible pickups left/right of the nose.
    Garage g_sym = make_empty_skidpad();
    Simulation sim_l(VehicleParams{}, g_sym);
    Simulation sim_r(VehicleParams{}, g_sym);
    const std::array<FloorPickup, 2> pk_l{{{{16.0, 5.0}, false}, {{26.0, -7.0}, false}}};
    const std::array<FloorPickup, 2> pk_r{{{{16.0, -5.0}, false}, {{26.0, 7.0}, false}}};
    sim_l.set_pickups(pk_l);
    sim_r.set_pickups(pk_r);
    PlayerCamera cam_sym{};
    cam_sym.reset(CameraMode::Wide);
    cam_sym.update(0.0f, sim_l.state(), sim_l.garage());
    std::array<float, kAiObsDim> ol{}, or_{};
    extract_observation(sim_l, cam_sym.view(), ControllerInput{}, ol);
    extract_observation(sim_r, cam_sym.view(), ControllerInput{}, or_);
    mirror_observation(or_);
    for (std::size_t i = 0; i < kAiObsDim; ++i) {
        CHECK_MSG(std::abs(ol[i] - or_[i]) < 1e-4f,
                  "pickup obs[%zu] mirror mismatch: %.6f vs %.6f", i,
                  static_cast<double>(ol[i]), static_cast<double>(or_[i]));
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

TEST_CASE(ai, stick_decode_rounds_consistently_at_half_count) {
    // tanhf can round one ULP high on glibc at this 16-bit controller boundary.
    std::array<float, kAiActDim> logits{};
    logits[0] = logits[7] = 0x1.177decp-5f;
    logits[8] = -logits[7];
    int shift = 0;
    int camera = 0;
    const ControllerInput pad = decode_controller_action(logits, shift, camera);
    CHECK(pad.left_stick_x == 1117);
    CHECK(pad.right_stick_x == 1117);
    CHECK(pad.right_stick_y == -1117);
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
    CHECK_MSG(m60.steer_rms_dt <= 0.15, "expected human-smooth steering (<= 0.15 rms/step), got %.3f",
              m60.steer_rms_dt);
    CHECK_MSG(m60.steer_rms_dt < m60.raw_steer_rms_dt,
              "expected shaped steering (%.3f) smoother than raw policy output (%.3f)",
              m60.steer_rms_dt, m60.raw_steer_rms_dt);
    CHECK_MSG(m60.throttle_rms_dt <= 0.035,
              "expected smooth throttle (<= 0.035 rms/step), got %.3f", m60.throttle_rms_dt);
    CHECK_MSG(m60.throttle_reversals_per_s <= 6.0,
              "expected throttle reversals (<= 6.0/s), got %.2f", m60.throttle_reversals_per_s);
}

TEST_CASE(ai, pretrained_policy_generalizes_to_all_courses_and_perturbed_spawns) {
    const PolicyWeights& weights = pretrained_drift_policy();
    const DriverSetup& setup = pretrained_drift_setup();

    double sum_score = 0.0;
    int total_impacts = 0;
    int total_flips = 0;
    int scoring_courses = 0;
    int protected_scoring = 0;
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
        CHECK_MSG(m.steer_rms_dt <= 0.15, "%s: expected human-smooth steering (<= 0.15), got %.3f",
                  level_name(lv), m.steer_rms_dt);
        CHECK_MSG(m.steer_rms_dt < m.raw_steer_rms_dt,
                  "%s: shaped steering (%.3f) should be smoother than raw (%.3f)", level_name(lv),
                  m.steer_rms_dt, m.raw_steer_rms_dt);
        CHECK_MSG(m.throttle_rms_dt <= 0.035,
                  "%s: expected smooth throttle (<= 0.035 rms/step), got %.3f", level_name(lv),
                  m.throttle_rms_dt);
        CHECK_MSG(m.throttle_reversals_per_s <= 6.0,
                  "%s: expected throttle reversals (<= 6.0/s), got %.2f", level_name(lv),
                  m.throttle_reversals_per_s);
        // Three of the four protected high-value courses must clear a meaningful drift-score
        // floor. The closed-loop physics is chaotic, so a tiny platform libm difference can
        // collapse one single deterministic trajectory; the aggregate gates below still require
        // at least five scoring courses and a strong mean score.
        if ((lv == Level::TokyoB2 || lv == Level::Plaza || lv == Level::FigureEight ||
             lv == Level::NightShift) && m.total_score >= 1000.0) {
            ++protected_scoring;
        }
    }
    CHECK_MSG(protected_scoring >= 3,
              "expected >= 3 of 4 protected courses >= 1000 pts, got %d", protected_scoring);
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

TEST_CASE(ai, input_shaper_enforces_rates_deadband_dwells_and_symmetry) {
    constexpr double kDt = 1.0 / 30.0;
    constexpr double kQuant = 1.0 / 32767.0;

    // Fixed EMA coefficients keep the shaper bit-identical across platform libms.
    {
        const AiInputShaperConfig defaults{};
        CHECK(defaults.steer_ema_alpha == 0x1.edbc24p-1f);
        CHECK(defaults.pedal_ema_alpha == 0x1.3a75a2p-1f);
    }

    // Asymmetric steering slew: slow wind-on, faster return/countersteer, no EMA here.
    {
        AiInputShaperConfig cfg{};
        cfg.steer_wind_rate = 2.0;
        cfg.steer_return_rate = 6.0;
        cfg.steer_ema_alpha = 0.0f;
        AiInputShaper shaper(cfg);
        ControllerInput left{};
        left.left_stick_x = -32767;
        double prev = 0.0;
        double max_wind_step = 0.0;
        for (int i = 0; i < 30; ++i) {
            const double cur =
                static_cast<double>(shaper.apply(left).left_stick_x) / 32767.0;
            max_wind_step = std::max(max_wind_step, std::abs(cur - prev));
            prev = cur;
        }
        CHECK_MSG(max_wind_step <= cfg.steer_wind_rate * kDt + 2.0 * kQuant + 1e-9,
                  "wind-on step %.5f exceeded bound", max_wind_step);
        CHECK_MSG(prev < -0.99, "expected full left lock after wind-on, got %.4f", prev);
        ControllerInput right{};
        right.left_stick_x = 32767;
        const double first_return =
            static_cast<double>(shaper.apply(right).left_stick_x) / 32767.0;
        const double return_step = first_return - prev;
        CHECK_MSG(return_step > cfg.steer_wind_rate * kDt * 2.0,
                  "countersteer/return (%.4f) should be faster than wind-on (%.4f)",
                  return_step, max_wind_step);
        CHECK_MSG(return_step <= cfg.steer_return_rate * kDt + 2.0 * kQuant + 1e-9,
                  "return step %.5f exceeded bound", return_step);
    }

    // Trigger deadband ignores micro-jitter but passes deliberate changes.
    {
        AiInputShaperConfig cfg{};
        cfg.pedal_deadband = 0.04;
        cfg.pedal_ema_alpha = 0.0f;
        cfg.throttle_on_rate = 30.0;
        cfg.throttle_off_rate = 30.0;
        AiInputShaper shaper(cfg);
        ControllerInput pad{};
        pad.right_trigger = static_cast<std::int16_t>(std::lround(0.80 * 32767.0));
        const std::int16_t a = shaper.apply(pad).right_trigger;
        pad.right_trigger = static_cast<std::int16_t>(std::lround(0.82 * 32767.0));
        const std::int16_t b = shaper.apply(pad).right_trigger;
        pad.right_trigger = static_cast<std::int16_t>(std::lround(0.90 * 32767.0));
        const std::int16_t c = shaper.apply(pad).right_trigger;
        CHECK_MSG(a == b, "0.02 trigger jitter should be inside deadband (%d vs %d)", a, b);
        CHECK_MSG(c > b + static_cast<std::int16_t>(std::lround(0.07 * 32767.0)),
                  "deliberate throttle change was not applied");
    }

    // Pedal EMA lags a step then converges; release also decays smoothly.
    {
        AiInputShaperConfig cfg{};
        cfg.pedal_deadband = 0.0;
        cfg.pedal_ema_alpha = 0.5f;
        cfg.throttle_on_rate = 30.0;
        cfg.throttle_off_rate = 30.0;
        AiInputShaper shaper(cfg);
        ControllerInput pad{};
        pad.right_trigger = 32767;
        const double first =
            static_cast<double>(shaper.apply(pad).right_trigger) / 32767.0;
        CHECK_MSG(first > 0.3 && first < 0.7, "pedal EMA first step %.3f not rounded", first);
        for (int i = 0; i < 600; ++i) (void)shaper.apply(pad);
        const double settled =
            static_cast<double>(shaper.apply(pad).right_trigger) / 32767.0;
        CHECK_MSG(settled > 0.99, "pedal EMA did not converge to full throttle (%.3f)",
                  settled);
        const ControllerInput empty{};
        const double released =
            static_cast<double>(shaper.apply(empty).right_trigger) / 32767.0;
        CHECK_MSG(released < settled - 0.25, "pedal EMA release was abrupt (%.3f)", released);
    }

    // Optional pedal slew rates: bounded per frame and release faster than press.
    {
        AiInputShaperConfig cfg{};
        cfg.pedal_deadband = 0.0;
        cfg.pedal_ema_alpha = 0.0f;
        cfg.throttle_on_rate = 3.0;
        cfg.throttle_off_rate = 6.0;
        cfg.brake_on_rate = 4.0;
        cfg.brake_off_rate = 8.0;
        AiInputShaper shaper(cfg);
        ControllerInput gas{};
        gas.right_trigger = 32767;
        const double first_up =
            static_cast<double>(shaper.apply(gas).right_trigger) / 32767.0;
        CHECK_MSG(first_up <= cfg.throttle_on_rate * kDt + 2.0 * kQuant,
                  "throttle press slew %.4f exceeded bound", first_up);
        for (int i = 0; i < 15; ++i) (void)shaper.apply(gas);
        const double full =
            static_cast<double>(shaper.apply(gas).right_trigger) / 32767.0;
        CHECK_MSG(full > 0.99, "throttle slew did not reach full (%.4f)", full);
        ControllerInput none{};
        const double down =
            full - static_cast<double>(shaper.apply(none).right_trigger) / 32767.0;
        CHECK_MSG(down > first_up, "throttle release (%.4f) should be faster than press (%.4f)",
                  down, first_up);
        CHECK_MSG(down <= cfg.throttle_off_rate * kDt + 2.0 * kQuant,
                  "throttle release slew %.4f exceeded bound", down);
    }

    // Handbrake minimum on hold (0.2 s) and minimum off dwell (0.1 s) at 30 Hz.
    {
        AiInputShaperConfig cfg{};
        cfg.handbrake_min_on = 0.2;
        cfg.handbrake_min_off = 0.1;
        AiInputShaper shaper(cfg);
        ControllerInput on{};
        on.button_a = true;
        ControllerInput off{};
        CHECK(shaper.apply(on).button_a);
        for (int i = 0; i < 5; ++i) {
            CHECK_MSG(shaper.apply(off).button_a, "handbrake released before min-on on frame %d",
                      i + 1);
        }
        CHECK_MSG(!shaper.apply(off).button_a, "handbrake held past min-on");
        CHECK_MSG(!shaper.apply(on).button_a, "handbrake re-fired during min-off frame 1");
        CHECK_MSG(!shaper.apply(on).button_a, "handbrake re-fired during min-off frame 2");
        CHECK_MSG(shaper.apply(on).button_a, "handbrake did not re-apply after min-off");
    }

    // Camera stick slew bound (optional; default disables extra limiting).
    {
        AiInputShaperConfig cfg{};
        cfg.camera_rate = 3.0;
        cfg.camera_ema_alpha = 0.0f;
        AiInputShaper shaper(cfg);
        ControllerInput cam{};
        cam.right_stick_x = 32767;
        cam.right_stick_y = -32767;
        double prev_x = 0.0;
        double prev_y = 0.0;
        for (int i = 0; i < 30; ++i) {
            const ControllerInput out = shaper.apply(cam);
            const double x = static_cast<double>(out.right_stick_x) / 32767.0;
            const double y = static_cast<double>(out.right_stick_y) / 32767.0;
            CHECK_MSG(std::abs(x - prev_x) <= cfg.camera_rate * kDt + 2.0 * kQuant + 1e-9,
                      "camera X slew exceeded bound on frame %d", i);
            CHECK_MSG(std::abs(y - prev_y) <= cfg.camera_rate * kDt + 2.0 * kQuant + 1e-9,
                      "camera Y slew exceeded bound on frame %d", i);
            prev_x = x;
            prev_y = y;
        }
        CHECK_MSG(prev_x > 0.99 && prev_y < -0.99, "camera slew did not reach full lock");
    }

    // Camera slew + EMA together: the EMA filters the slew-limited target, not the raw input, so
    // the first frame cannot bypass the slew bound; with the default rate the EMA still filters.
    {
        AiInputShaperConfig cfg{};
        cfg.camera_rate = 3.0;
        cfg.camera_ema_alpha = 0.4866f;
        AiInputShaper shaper(cfg);
        ControllerInput cam{};
        cam.right_stick_x = 32767;
        cam.right_stick_y = -32767;
        double prev_x = 0.0;
        double prev_y = 0.0;
        for (int i = 0; i < 30; ++i) {
            const ControllerInput out = shaper.apply(cam);
            const double x = static_cast<double>(out.right_stick_x) / 32767.0;
            const double y = static_cast<double>(out.right_stick_y) / 32767.0;
            CHECK_MSG(std::abs(x - prev_x) <= cfg.camera_rate * kDt + 2.0 * kQuant + 1e-9,
                      "camera+EMA X slew exceeded bound on frame %d (step %.4f)", i,
                      std::abs(x - prev_x));
            CHECK_MSG(std::abs(y - prev_y) <= cfg.camera_rate * kDt + 2.0 * kQuant + 1e-9,
                      "camera+EMA Y slew exceeded bound on frame %d (step %.4f)", i,
                      std::abs(y - prev_y));
            prev_x = x;
            prev_y = y;
        }
        CHECK_MSG(prev_x > 0.99 && prev_y < -0.99,
                  "camera slew+EMA did not reach full lock (%.3f, %.3f)", prev_x, prev_y);

        AiInputShaperConfig default_rate{};
        default_rate.camera_rate = 100.0;
        default_rate.camera_ema_alpha = 0.5f;
        AiInputShaper soft_camera(default_rate);
        const ControllerInput first = soft_camera.apply(cam);
        const double first_x = static_cast<double>(first.right_stick_x) / 32767.0;
        CHECK_MSG(first_x > 0.25 && first_x < 0.75,
                  "camera EMA was bypassed at default rate (first frame %.3f)", first_x);

        shaper.reset();
        const ControllerInput neutral = shaper.apply(ControllerInput{});
        CHECK_MSG(neutral == ControllerInput{}, "camera shaper reset did not clear slew/EMA state");
    }

    // Left-right mirror equivariance across deadband, EMA and handbrake dwell.
    {
        AiInputShaperConfig cfg{};
        cfg.handbrake_min_on = 0.2;
        cfg.handbrake_min_off = 0.1;
        cfg.camera_rate = 3.0;
        cfg.camera_ema_alpha = 0.5f;
        AiInputShaper left_shaper(cfg);
        AiInputShaper right_shaper(cfg);
        const std::array<std::int16_t, 7> steer_vals{-32767, -20000, -8000, 0, 8000, 20000, 32767};
        const std::array<std::int16_t, 5> trig_vals{0, 4000, 14000, 24000, 32767};
        for (int i = 0; i < 240; ++i) {
            ControllerInput raw{};
            raw.left_stick_x = steer_vals[static_cast<std::size_t>((i * 3) % 7)];
            raw.right_stick_x = steer_vals[static_cast<std::size_t>((i * 5 + 1) % 7)];
            raw.right_stick_y = steer_vals[static_cast<std::size_t>((i + 2) % 7)];
            raw.right_trigger = trig_vals[static_cast<std::size_t>((i * 2) % 5)];
            raw.left_trigger = trig_vals[static_cast<std::size_t>((i * 3 + 2) % 5)];
            raw.button_a = (i % 13) < 4;
            raw.button_x = (i % 17) == 0;
            raw.button_y = (i % 29) == 0;
            ControllerInput mirrored = raw;
            mirrored.left_stick_x = static_cast<std::int16_t>(-raw.left_stick_x);
            mirrored.right_stick_x = static_cast<std::int16_t>(-raw.right_stick_x);
            const ControllerInput a = left_shaper.apply(raw);
            const ControllerInput b = right_shaper.apply(mirrored);
            CHECK_MSG(a.left_stick_x == -b.left_stick_x, "mirror steering mismatch at %d", i);
            CHECK_MSG(a.right_stick_x == -b.right_stick_x, "mirror camera X mismatch at %d", i);
            CHECK_MSG(a.right_stick_y == b.right_stick_y, "mirror camera Y mismatch at %d", i);
            CHECK_MSG(a.right_trigger == b.right_trigger, "mirror throttle mismatch at %d", i);
            CHECK_MSG(a.left_trigger == b.left_trigger, "mirror brake mismatch at %d", i);
            CHECK_MSG(a.button_a == b.button_a, "mirror handbrake mismatch at %d", i);
            CHECK_MSG(a.button_x == b.button_x, "mirror clutch mismatch at %d", i);
        }
    }

    // Edge buttons pass through; reset restores a clean neutral shaper.
    {
        AiInputShaper shaper;
        ControllerInput edges{};
        edges.button_x = true;
        edges.button_lb = true;
        edges.button_rb = true;
        edges.button_y = true;
        const ControllerInput out = shaper.apply(edges);
        CHECK(out.button_x && out.button_lb && out.button_rb && out.button_y);
        CHECK(!out.button_a);
        ControllerInput full{};
        full.left_stick_x = 20000;
        full.right_trigger = 32767;
        full.left_trigger = 32767;
        full.right_stick_x = 20000;
        full.right_stick_y = -20000;
        full.button_a = true;
        (void)shaper.apply(full);
        shaper.reset();
        const ControllerInput neutral = shaper.apply(ControllerInput{});
        CHECK(neutral == ControllerInput{});
    }
}

TEST_CASE(ai, sampled_15hz_input_trace_is_human_like) {
    // Mirrors the trainer's 15 Hz / 20 s demo trace sampling over the shipped policy.
    const PolicyWeights& weights = pretrained_drift_policy();
    const DriverSetup& setup = pretrained_drift_setup();
    Simulation sim(apply_driver_setup(VehicleParams{}, setup), make_tokyo_garage());
    DriftAiDriver driver(weights, setup);

    std::vector<double> steer;
    std::vector<double> throttle;
    std::vector<int> handbrake;
    const int total_ticks = static_cast<int>(std::llround(20.0 * Simulation::kHz));
    for (int t = 0; t < total_ticks; ++t) {
        const ControlInput in = driver.next_control(sim);
        sim.step(in);
        if (t % 16 != 0) continue;  // 240 / 16 = 15 Hz
        const ControllerInput pad = driver.last_controller();
        steer.push_back(static_cast<double>(pad.left_stick_x) / 32767.0);
        throttle.push_back(static_cast<double>(pad.right_trigger) / 32767.0);
        handbrake.push_back(pad.button_a ? 1 : 0);
    }
    REQUIRE(steer.size() >= 290);
    std::vector<double> steer_deltas;
    steer_deltas.reserve(steer.size() - 1);
    for (std::size_t i = 1; i < steer.size(); ++i) {
        steer_deltas.push_back(std::abs(steer[i] - steer[i - 1]));
    }
    std::sort(steer_deltas.begin(), steer_deltas.end());
    const std::size_t p95_idx =
        static_cast<std::size_t>(0.95 * static_cast<double>(steer_deltas.size() - 1));
    const double p95 = steer_deltas[p95_idx];
    const double max_steer_delta = steer_deltas.back();
    int reversals = 0;
    int throttle_dir = 0;
    for (std::size_t i = 1; i < throttle.size(); ++i) {
        const double d = throttle[i] - throttle[i - 1];
        if (std::abs(d) <= 0.01) continue;
        const int dir = (d > 0.0) ? 1 : -1;
        if (throttle_dir != 0 && dir != throttle_dir) ++reversals;
        throttle_dir = dir;
    }
    int hb_toggles = 0;
    for (std::size_t i = 1; i < handbrake.size(); ++i) {
        if (handbrake[i] != handbrake[i - 1]) ++hb_toggles;
    }
    const double duration_s = 20.0;
    CHECK_MSG(p95 <= 0.35, "15 Hz steering delta p95 %.3f > 0.35", p95);
    CHECK_MSG(max_steer_delta <= 0.60, "15 Hz steering delta max %.3f > 0.60", max_steer_delta);
    CHECK_MSG(static_cast<double>(reversals) / duration_s <= 5.0,
              "15 Hz throttle reversals %.2f/s > 5.0", static_cast<double>(reversals) / duration_s);
    CHECK_MSG(static_cast<double>(hb_toggles) / duration_s <= 0.60,
              "15 Hz handbrake toggles %.2f/s > 0.60", static_cast<double>(hb_toggles) / duration_s);
}
