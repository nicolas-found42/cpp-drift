// (10) The camera rig: every mode stays inside the garage, the chase cameras keep the car in
// sight past pillars, the chase pulls back with speed and the orbit circles the car.
#include <algorithm>
#include <cmath>
#include <set>
#include <string>

#include "camera.hpp"
#include "drift/drift_ai.hpp"
#include "scenarios.hpp"
#include "testing.hpp"

namespace {

using gfx::CameraRig;
using gfx::V3;

constexpr float kFrame = 1.0f / 60.0f;

/// One camera frame after `steps` physics steps, the way the game loop interleaves them.
void drive_and_track(drift::Simulation& s, CameraRig& cam, const drift::ControlInput& in, int frames) {
    for (int f = 0; f < frames; ++f) {
        for (int i = 0; i < 4; ++i) s.step(in);
        cam.update(kFrame, s.state(), s.garage());
    }
}

bool inside_a_pillar(const drift::Garage& g, V3 p) {
    for (const drift::Obstacle& o : g.obstacles) {
        if (o.kind != drift::ObstacleKind::Pillar) continue;
        const drift::Vec2 local = drift::rotate(drift::Vec2{p.x, -p.z} - o.box.center, -o.box.angle);
        if (std::abs(local.x) < o.box.half.x + 0.25 && std::abs(local.y) < o.box.half.y + 0.25) return true;
    }
    return false;
}

float plan_distance(V3 a, V3 b) { return std::hypot(a.x - b.x, a.z - b.z); }

}  // namespace

TEST_CASE(camera, cycling_visits_every_named_mode_and_wraps) {
    CameraRig cam;
    std::set<std::string> names;
    for (int i = 0; i < CameraRig::ModeCount; ++i) {
        names.insert(cam.name());
        cam.cycle();
    }
    CHECK(names.size() == static_cast<std::size_t>(CameraRig::ModeCount));
    CHECK(names.count("LOW") == 1);
    CHECK(names.count("ORBIT") == 1);
    CHECK(names.count("WIDE") == 1);
    CHECK(cam.mode() == CameraRig::Chase);
}

TEST_CASE(camera, every_mode_stays_inside_the_garage_through_a_drift) {
    for (int m = 0; m < CameraRig::ModeCount; ++m) {
        drift::Simulation s;
        CameraRig cam;
        cam.set_mode(static_cast<CameraRig::Mode>(m));
        const drift::Garage& g = s.garage();
        int bad = 0;
        for (int f = 0; f < 60 * 9; ++f) {
            const double t = f / 60.0;
            drift::ControlInput in{.throttle = t < 3.0 ? 0.9 : 0.7, .steer = t < 3.0 ? 0.0 : 0.8};
            in.handbrake = (t > 3.0 && t < 3.3) ? 1.0 : 0.0;
            drive_and_track(s, cam, in, 1);
            const V3 e = cam.eye();
            const bool ok = std::isfinite(e.x) && std::isfinite(e.y) && std::isfinite(e.z) &&
                            e.y <= 2.75f && e.y >= 0.3f && e.x > g.min_x && e.x < g.max_x &&
                            -e.z > g.min_y && -e.z < g.max_y && !inside_a_pillar(g, e);
            if (!ok) ++bad;
        }
        CHECK_MSG(bad == 0, "%s: %d frames outside the garage or inside a pillar", cam.name(), bad);
    }
}

TEST_CASE(camera, chase_pulls_back_as_speed_rises) {
    drift::Simulation s(drift::VehicleParams{}, scen::skidpad());
    CameraRig cam;
    cam.update(kFrame, s.state(), s.garage());
    for (int i = 0; i < 120; ++i) cam.update(kFrame, s.state(), s.garage());
    const V3 car0 = gfx::from_plan(s.state().pos.x, s.state().pos.y, 0.0f);
    const float slow = plan_distance(cam.eye(), car0);

    drift::CarState fast = drift::make_rest_state(s.params(), {0.0, 0.0}, 0.0);
    fast.vel = {45.0, 0.0};
    for (int i = 0; i < 240; ++i) cam.update(kFrame, fast, s.garage());
    const float quick = plan_distance(cam.eye(), car0);
    CHECK_MSG(slow > 5.8f && slow < 6.2f, "standing chase distance %.2f m", static_cast<double>(slow));
    CHECK_MSG(quick > slow + 0.9f, "chase at 162 km/h sits %.2f m back vs %.2f standing",
              static_cast<double>(quick), static_cast<double>(slow));
}

TEST_CASE(camera, low_camera_rides_below_the_chase) {
    drift::Simulation s(drift::VehicleParams{}, scen::skidpad());
    CameraRig chase;
    CameraRig low;
    low.set_mode(CameraRig::Low);
    for (int i = 0; i < 60; ++i) {
        chase.update(kFrame, s.state(), s.garage());
        low.update(kFrame, s.state(), s.garage());
    }
    CHECK(low.eye().y < chase.eye().y - 0.4f);
    CHECK(low.fov() > chase.fov());
    CHECK(std::string(low.name()) == "LOW");
}

TEST_CASE(camera, orbit_circles_the_car_at_a_steady_radius) {
    drift::Simulation s(drift::VehicleParams{}, scen::skidpad());
    CameraRig cam;
    cam.set_mode(CameraRig::Orbit);
    const V3 car = gfx::from_plan(s.state().pos.x, s.state().pos.y, 0.0f);
    double swept = 0.0;
    float prev = 0.0f;
    bool first = true;
    float rmin = 1e9f;
    float rmax = 0.0f;
    for (int i = 0; i < 60 * 20; ++i) {
        cam.update(kFrame, s.state(), s.garage());
        if (i < 120) continue;  // let the smoothing catch the orbit
        const V3 e = cam.eye();
        const float a = std::atan2(e.z - car.z, e.x - car.x);
        if (!first) swept += std::remainder(static_cast<double>(a - prev), 2.0 * drift::kPi);
        first = false;
        prev = a;
        rmin = std::min(rmin, plan_distance(e, car));
        rmax = std::max(rmax, plan_distance(e, car));
    }
    CHECK_MSG(std::abs(swept) > 1.5 * drift::kPi, "orbit swept %.2f rad in 18 s", swept);
    CHECK_MSG(rmin > 6.0f && rmax < 8.0f, "orbit radius %.2f..%.2f m", static_cast<double>(rmin),
              static_cast<double>(rmax));
}

TEST_CASE(camera, chase_slides_in_rather_than_film_a_pillar) {
    drift::Garage g = scen::skidpad();
    g.obstacles.push_back({drift::OBB{{-3.0, 0.0}, {0.45, 0.45}, 0.0}, drift::ObstacleKind::Pillar});
    const drift::CarState car = drift::make_rest_state(drift::VehicleParams{}, {0.0, 0.0}, 0.0);
    for (const CameraRig::Mode m : {CameraRig::Chase, CameraRig::Low, CameraRig::Wide}) {
        CameraRig cam;
        cam.set_mode(m);
        for (int i = 0; i < 90; ++i) cam.update(kFrame, car, g);
        CHECK_MSG(!CameraRig::view_blocked(g, cam.look(), cam.eye()), "%s films the pillar", cam.name());
        CHECK(cam.eye().x > -3.0f);  // in front of the pillar, between it and the car
    }
    // With the pillar moved off the sight line the chase sits at its full distance again.
    g.obstacles.back().box.center = {-3.0, 4.0};
    CameraRig cam;
    for (int i = 0; i < 120; ++i) cam.update(kFrame, car, g);
    CHECK(cam.eye().x < -5.5f);
}

TEST_CASE(camera, the_nearest_pillar_on_the_sight_line_wins_in_any_order) {
    drift::Garage g = scen::skidpad();
    const drift::Obstacle near{drift::OBB{{-3.0, 0.0}, {0.45, 0.45}, 0.0}, drift::ObstacleKind::Pillar};
    const drift::Obstacle far{drift::OBB{{-6.0, 0.0}, {0.45, 0.45}, 0.0}, drift::ObstacleKind::Pillar};
    const V3 car{0.0f, 1.0f, 0.0f};
    const V3 eye{-8.0f, 2.0f, 0.0f};
    g.obstacles = {far, near};
    const float a = CameraRig::sight_fraction(g, car, eye, 0.35);
    g.obstacles = {near, far};
    const float b = CameraRig::sight_fraction(g, car, eye, 0.35);
    CHECK_NEAR(a, (3.0 - 0.8) / 8.0, 1e-5);
    CHECK_NEAR(b, a, 1e-7);
    // A sight line that starts inside a pillar (car scraping it) is not clipped by that pillar.
    g.obstacles = {drift::Obstacle{drift::OBB{{0.0, 0.0}, {0.45, 0.45}, 0.0}, drift::ObstacleKind::Pillar}};
    CHECK_NEAR(CameraRig::sight_fraction(g, car, eye, 0.35), 1.0, 1e-7);
    // A rotated pillar beside the line is clear; barriers never block (they sit below the lens).
    g.obstacles = {drift::Obstacle{drift::OBB{{-4.0, 1.2}, {0.45, 0.45}, 0.7854}, drift::ObstacleKind::Pillar},
                   drift::Obstacle{drift::OBB{{-4.0, 0.0}, {1.0, 0.3}, 0.0}, drift::ObstacleKind::Barrier}};
    CHECK_NEAR(CameraRig::sight_fraction(g, car, eye, 0.35), 1.0, 1e-7);
}

TEST_CASE(camera, portrait_holds_horizontal_fov_and_short_windows_lift_the_vanishing_point) {
    const auto portrait = gfx::scene_projection(1.08f, 420.0f / 760.0f, 760.0f);
    const auto short_window = gfx::scene_projection(1.08f, 16.0f / 9.0f, 360.0f);
    CHECK_NEAR(2.0f * std::atan(1.0f / portrait.at(0, 0)), 1.10f, 1e-6f);
    CHECK_NEAR(portrait.at(1, 2), 0.0f, 1e-6f);
    CHECK_NEAR(short_window.at(1, 2), -0.24f, 1e-6f);
    const auto near = short_window.transform_point({0, 0, -gfx::kSceneNearPlane});
    const auto distant = short_window.transform_point({0, 0, -200.0f});
    CHECK_NEAR(near.z / gfx::kSceneNearPlane, 1.0f, 1e-6f);
    CHECK(distant.z / 200.0f < near.z / gfx::kSceneNearPlane);
}

TEST_CASE(camera, chase_keeps_the_spawn_visible_on_every_course_in_portrait) {
    for (auto level = drift::Level::TokyoB2; level != drift::Level::Count;
         level = static_cast<drift::Level>(static_cast<unsigned>(level) + 1)) {
        const auto g = drift::make_garage(level);
        const drift::Simulation sim(drift::VehicleParams{}, g);
        CameraRig camera;
        camera.update(kFrame, sim.state(), g);
        const V3 center = gfx::from_plan(g.spawn_pos.x, g.spawn_pos.y,
                                         static_cast<float>(sim.state().pos_z) + 0.65f);
        const auto view = gfx::look_at(camera.eye(), camera.look(), {0, 1, 0}).transform_point(center);
        const auto projected = gfx::scene_projection(camera.fov(), 420.0f / 760.0f, 760.0f).transform_point(view);
        REQUIRE(view.z < -gfx::kSceneNearPlane);
        CHECK(std::abs(projected.x / view.z) < 0.9f);
        CHECK(std::abs(projected.y / view.z) < 0.9f);
    }
}

TEST_CASE(camera, camera_stays_inside_ramp_chute_and_above_road_while_climbing) {
    const auto tower = drift::shared_parking_tower();
    const drift::Ramp& r0 = tower->ramps[0];
    for (const CameraRig::Mode m : {CameraRig::Chase, CameraRig::Low, CameraRig::Bonnet, CameraRig::Wide}) {
        drift::Simulation sim(drift::VehicleParams{}, drift::make_tokyo_garage());
        sim.set_floor(0, 0);
        drift::CarState c = drift::make_rest_state(sim.params(),
                                                   {0.5 * (r0.min_x + r0.max_x), r0.low_y + 4.0},
                                                   drift::kPi * 0.5);
        c.floor_index = 0;
        c.ramp_index = 0;
        c.vel = {0.0, 14.0};
        sim.set_state(c);
        CameraRig cam;
        cam.set_mode(m);
        for (int f = 0; f < 120; ++f) {
            for (int i = 0; i < 4; ++i) sim.step({.throttle = 0.7});
            cam.update(kFrame, sim.state(), sim.garage());
            const V3 e = cam.eye();
            CHECK(std::isfinite(e.x) && std::isfinite(e.y) && std::isfinite(e.z));
            if (sim.state().ramp_index == 0) {
                CHECK(e.x > static_cast<float>(r0.min_x) && e.x < static_cast<float>(r0.max_x));
                CHECK(e.y >= static_cast<float>(sim.state().pos_z) + 0.15f);
            }
            if (sim.state().floor_index == 1 && sim.state().ramp_index < 0) break;
        }
    }

    // Regression: after transitioning off the starting floor (B2F -> B1F), sim.garage() must still
    // expose parking_tower() so CameraRig::constrain() uses ramp-aware height on subsequent ramps.
    const drift::Ramp& r1 = tower->ramps[1];
    drift::Simulation sim(drift::VehicleParams{}, drift::make_tokyo_garage());
    sim.set_floor(1, 1);
    drift::CarState c = drift::make_rest_state(sim.params(),
                                               {0.5 * (r1.min_x + r1.max_x), r1.high_y + 4.0},
                                               -drift::kPi * 0.5);
    c.floor_index = 1;
    c.ramp_index = 1;
    c.vel = {0.0, -14.0};
    sim.set_state(c);
    REQUIRE(sim.garage().parking_tower() != nullptr);
    CameraRig cam;
    cam.update(kFrame, sim.state(), sim.garage());
    CHECK_MSG(cam.eye().y > static_cast<float>(sim.state().pos_z) + 0.4f,
              "camera dropped below B1F->1F ramp roadway (eye.y=%.3f car.z=%.3f)",
              static_cast<double>(cam.eye().y), sim.state().pos_z);
}

TEST_CASE(camera, user_rotation_and_zoom_stay_within_realistic_bounds) {
    drift::Garage g = scen::skidpad();
    const drift::CarState car = drift::make_rest_state(drift::VehicleParams{}, {0.0, 0.0}, 0.0);
    const V3 car_v3 = gfx::from_plan(car.pos.x, car.pos.y, 0.0f);

    // Extreme zoom-out attempts must NEVER detach into an overhead/drone or fish-eye view.
    for (const CameraRig::Mode m : {CameraRig::Chase, CameraRig::Low, CameraRig::Wide, CameraRig::Bonnet}) {
        CameraRig cam;
        cam.set_mode(m);
        cam.set_user_control(0.0f, -99.0f);  // attempt unrealistic zoom out
        for (int i = 0; i < 120; ++i) cam.update(kFrame, car, g);
        const float dist = plan_distance(cam.eye(), car_v3);
        CHECK_MSG(dist <= drift::PlayerCamera::kMaxChaseDistance + 0.05f,
                  "%s: unrealistic zoom-out distance %.2f m", cam.name(), static_cast<double>(dist));
        CHECK_MSG(cam.eye().y <= drift::PlayerCamera::kMaxCeilingClearance + 0.01f,
                  "%s: camera height %.2f m exceeded ceiling clearance", cam.name(),
                  static_cast<double>(cam.eye().y));
        CHECK_MSG(cam.fov() <= drift::PlayerCamera::kMaxVerticalFov + 1e-4f,
                  "%s: FOV %.3f exceeded realistic cap", cam.name(), static_cast<double>(cam.fov()));
        if (m == CameraRig::Bonnet) {
            CHECK_MSG(dist < 0.6f, "Bonnet camera detached from hood on zoom (dist=%.2f m)",
                      static_cast<double>(dist));
        }
    }

    // Left/right stick rotation orbits symmetrically around the car and respects pillar sightlines.
    CameraRig left_cam, right_cam;
    left_cam.set_mode(CameraRig::Chase);
    right_cam.set_mode(CameraRig::Chase);
    left_cam.set_user_control(-1.0f, 0.0f);   // look left (+CCW yaw)
    right_cam.set_user_control(+1.0f, 0.0f);  // look right (-CW yaw)
    for (int i = 0; i < 120; ++i) {
        left_cam.update(kFrame, car, g);
        right_cam.update(kFrame, car, g);
    }
    CHECK_NEAR(left_cam.look_yaw(), -right_cam.look_yaw(), 1e-4f);
    CHECK(left_cam.look_yaw() > 1.5f);
    CHECK_NEAR(left_cam.eye().x, right_cam.eye().x, 1e-3f);
    CHECK_NEAR(left_cam.eye().z, -right_cam.eye().z, 1e-3f);

    // Pillar blocking the rotated chase view still pulls the camera cleanly in front of it.
    g.obstacles.push_back({drift::OBB{{0.0, -3.0}, {0.45, 0.45}, 0.0}, drift::ObstacleKind::Pillar});
    for (int i = 0; i < 60; ++i) left_cam.update(kFrame, car, g);
    CHECK(!CameraRig::view_blocked(g, left_cam.look(), left_cam.eye()));
}

TEST_CASE(camera, render_look_response_damps_ai_stick_chatter_without_touching_default) {
    // The deterministic AI/eval camera and human play keep the canonical 8.5/s look response;
    // only apply_ai_setup() selects the slower display response for the --ai render camera.
    CHECK_NEAR(drift::PlayerCamera{}.look_response(), 8.5f, 1e-6f);
    CameraRig render;
    CHECK_NEAR(render.physics_camera().look_response(), 8.5f, 1e-6f);
    CHECK(CameraRig::kRenderLookResponse < 8.5f);
    render.physics_camera().set_look_response(CameraRig::kRenderLookResponse);
    CHECK_NEAR(render.physics_camera().look_response(), CameraRig::kRenderLookResponse, 1e-6f);

    const drift::Garage g = scen::skidpad();
    const drift::CarState car = drift::make_rest_state(drift::VehicleParams{}, {0.0, 0.0}, 0.0);
    drift::PlayerCamera ai_cam{};
    ai_cam.reset(drift::CameraMode::Chase);
    render.update(kFrame, car, g);
    ai_cam.update(kFrame, car, g);
    float rmin = 1e9f, rmax = -1e9f, amin = 1e9f, amax = -1e9f;
    for (int f = 0; f < 240; ++f) {
        if ((f % 2) == 0) {  // 30 Hz alternating small stick chatter, like the AI policy's
            const float stick = ((f / 2) % 2 == 0) ? 0.35f : -0.35f;
            render.set_user_control(stick, 0.0f);
            ai_cam.set_user_control(stick, 0.0f);
        }
        render.update(kFrame, car, g);
        ai_cam.update(kFrame, car, g);
        if (f >= 120) {
            rmin = std::min(rmin, render.look_yaw());
            rmax = std::max(rmax, render.look_yaw());
            amin = std::min(amin, ai_cam.look_yaw());
            amax = std::max(amax, ai_cam.look_yaw());
        }
    }
    const float render_pp = rmax - rmin;
    const float ai_pp = amax - amin;
    CHECK_MSG(render_pp < 0.4f * ai_pp, "render chatter %.4f rad vs AI %.4f rad",
              static_cast<double>(render_pp), static_cast<double>(ai_pp));
    CHECK_MSG(render_pp < 0.06f, "render look chatter %.4f rad stayed too large",
              static_cast<double>(render_pp));
}

TEST_CASE(camera, ai_render_camera_updates_every_frame_without_changing_driving) {
    const drift::DriverSetup setup = drift::pretrained_drift_setup();
    const drift::VehicleParams params = drift::apply_driver_setup(drift::VehicleParams{}, setup);

    // Old live path: the AI stepped the shared camera only at 30 Hz inside next_control().
    drift::Simulation shared_sim(params, drift::make_tokyo_garage());
    drift::DriftAiDriver shared_driver;
    drift::PlayerCamera shared_cam{};
    shared_cam.reset(setup.camera_mode);
    shared_cam.update(0.0f, shared_sim.state(), shared_sim.garage());

    // New live path: the AI owns its deterministic 30 Hz observation camera, while a separate
    // render CameraRig receives the same camera commands and updates every rendered frame.
    drift::Simulation split_sim(params, drift::make_tokyo_garage());
    drift::DriftAiDriver split_driver;
    CameraRig render_cam;
    render_cam.physics_camera().set_look_response(CameraRig::kRenderLookResponse);
    render_cam.reset(static_cast<CameraRig::Mode>(setup.camera_mode));
    render_cam.update(0.0f, split_sim.state(), split_sim.garage());
    drift::ControllerAdapter render_camera_adapter;

    int observed_frames = 0;
    int frozen_render_frames = 0;
    V3 prev_eye = render_cam.eye();
    for (int f = 0; f < 120; ++f) {  // 2 s at 60 Hz = 4 physics ticks per frame
        for (int i = 0; i < 4; ++i) {
            const drift::ControlInput a = shared_driver.next_control(shared_sim, shared_cam);
            const drift::ControlInput b = split_driver.next_control(split_sim);
            render_camera_adapter.apply_camera_input(split_driver.last_controller(),
                                                     render_cam.physics_camera());
            shared_sim.step(a);
            split_sim.step(b);
            CHECK(shared_sim.state() == split_sim.state());
            CHECK(shared_sim.score() == split_sim.score());
        }
        render_cam.update(kFrame, split_sim.state(), split_sim.garage());
        const V3 eye = render_cam.eye();
        if (f >= 30) {
            ++observed_frames;
            if (plan_distance(eye, prev_eye) < 1e-6f) ++frozen_render_frames;
        }
        prev_eye = eye;
    }
    CHECK_MSG(observed_frames > 0, "no render frames observed");
    CHECK_MSG(frozen_render_frames == 0, "%d/%d rendered AI camera frames were frozen",
              frozen_render_frames, observed_frames);
}
