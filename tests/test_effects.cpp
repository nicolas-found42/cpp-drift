// (9) Render-side effects driven by the simulation: skid marks, tyre smoke and exhaust flames.
#include "effects.hpp"
#include "scenarios.hpp"
#include "testing.hpp"

namespace {

constexpr float kStepDt = 1.0f / static_cast<float>(drift::Simulation::kHz);

}  // namespace

TEST_CASE(effects, a_straight_cruise_lays_no_skids_and_no_smoke) {
    drift::Simulation s(drift::VehicleParams{}, scen::skidpad());
    fx::SkidMarks skids;
    fx::Smoke smoke;
    for (int i = 0; i < 6 * static_cast<int>(drift::Simulation::kHz); ++i) {
        const double v = drift::length(s.state().vel);
        s.step({.throttle = v < 15.0 ? 0.5 : 0.1});
        const fx::WheelSlide ws = fx::analyse_slide(s.state(), s.params());
        skids.update(ws);
        smoke.update(kStepDt, ws, s.state(), 3.2f);
    }
    smoke.build({0, 2, 0}, {1, 0, 0}, {0, 1, 0});
    CHECK_MSG(skids.vertices().empty(), "%zu skid vertices on a straight", skids.vertices().size());
    CHECK_MSG(smoke.vertices().empty(), "%zu smoke vertices on a straight", smoke.vertices().size());
}

TEST_CASE(effects, a_held_drift_lays_skids_and_smoke) {
    drift::Simulation s = scen::establish_drift(1.0);
    fx::SkidMarks skids;
    fx::Smoke smoke;
    float rear_peak = 0.0f;
    for (int i = 0; i < 2 * static_cast<int>(drift::Simulation::kHz); ++i) {
        s.step(scen::drift_driver(s.state()));
        const fx::WheelSlide ws = fx::analyse_slide(s.state(), s.params());
        rear_peak = std::max({rear_peak, ws.intensity[2], ws.intensity[3]});
        skids.update(ws);
        smoke.update(kStepDt, ws, s.state(), 3.2f);
    }
    const gfx::V3 car = gfx::from_plan(s.state().pos.x, s.state().pos.y, 0.0f);
    smoke.build(car + gfx::V3{-6.0f, 2.0f, 0.0f}, {0, 0, 1}, {0, 1, 0});
    CHECK_MSG(rear_peak > 0.3f, "rear slide intensity peaked at %.2f", static_cast<double>(rear_peak));
    REQUIRE(!skids.vertices().empty());
    CHECK(skids.vertices().size() % 6 == 0);
    CHECK(!smoke.vertices().empty());
    for (const gfx::Vertex& v : skids.vertices()) {
        CHECK(v.mat == gfx::mat::Skid);
        CHECK(v.b > 0.0f && v.b <= 1.0f);  // alpha rides in the blue channel
    }
}

TEST_CASE(effects, skid_marks_stay_inside_their_ring_buffer) {
    fx::SkidMarks skids;
    fx::WheelSlide ws{};
    ws.intensity = {1.0f, 1.0f, 1.0f, 1.0f};
    for (int i = 0; i < 5000; ++i) {
        for (std::size_t w = 0; w < 4; ++w) {
            ws.contact[w] = {0.25f * static_cast<float>(i), 0.0f, static_cast<float>(w)};
        }
        skids.update(ws);
    }
    CHECK_MSG(skids.vertices().size() == fx::SkidMarks::kMaxSegments * 6,
              "%zu skid vertices", skids.vertices().size());
    // A reset wipes the floor and starts a fresh ring that does not join the old marks.
    skids.clear();
    CHECK(skids.vertices().empty());
    ws.contact = {};
    skids.update(ws);
    CHECK(skids.vertices().empty());  // the first contact after a clear only arms tracking
}

TEST_CASE(effects, a_high_rpm_lift_pops_flames_at_the_exhaust) {
    drift::Simulation s(drift::VehicleParams{}, scen::skidpad());
    fx::ExhaustFlames flames;
    for (int i = 0; i < 2 * static_cast<int>(drift::Simulation::kHz); ++i) {
        s.step({.throttle = 1.0});
        flames.update(kStepDt, s.state());
    }
    REQUIRE(s.state().engine_rpm > 4500.0);
    bool lit = false;
    for (int i = 0; i < static_cast<int>(drift::Simulation::kHz) / 4 && !lit; ++i) {
        s.step({});
        flames.update(kStepDt, s.state());
        lit = flames.active();
    }
    CHECK(lit);
    flames.clear();
    CHECK(!flames.active());
}

TEST_CASE(effects, a_hard_hit_tints_the_paint_hot_and_it_fades_back) {
    const fx::Paint blue{0.022f, 0.145f, 0.52f};
    const fx::Paint none = fx::impact_tint(blue, 0.0f);
    CHECK(none.r == blue.r && none.g == blue.g && none.b == blue.b);
    const fx::Paint tap = fx::impact_tint(blue, 0.04f);  // below the flash threshold
    CHECK(tap.r == blue.r && tap.b == blue.b);
    const fx::Paint nan = fx::impact_tint(blue, std::nanf(""));
    CHECK(nan.r == blue.r && nan.g == blue.g && nan.b == blue.b);

    const fx::Paint hit = fx::impact_tint(blue, 1.0f);
    CHECK_MSG(hit.r > 0.7f && hit.b < 0.2f, "hit paint %f %f %f", static_cast<double>(hit.r),
              static_cast<double>(hit.g), static_cast<double>(hit.b));
    const fx::Paint over = fx::impact_tint(blue, 7.0f);  // clamps, never past the hot colour
    CHECK(over.r == hit.r && over.g == hit.g && over.b == hit.b);

    // Fading flash: red falls back monotonically to the paint.
    float prev = hit.r;
    for (float f = 1.0f; f >= 0.0f; f -= 0.05f) {
        const float r = fx::impact_tint(blue, f).r;
        REQUIRE(r <= prev + 1e-6f);
        prev = r;
    }
    CHECK(prev == blue.r);
}

TEST_CASE(effects, floor_objective_props_render_uncollected_pickups_and_gate_states) {
    drift::Simulation sim(drift::VehicleParams{}, drift::make_tokyo_garage());
    REQUIRE(sim.pickups().size() == drift::kFloorPickupCount);

    fx::FloorObjectiveProps locked_props;
    locked_props.build(sim.garage(), sim.pickups(), /*gate_open=*/false, 1.0f);
    CHECK(locked_props.vertices().size() > 200u);
    CHECK(locked_props.vertices().size() % 3u == 0u);

    // Collecting all pickups removes the crystal vertices and flips the ramp gate to emerald green.
    std::array<drift::FloorPickup, drift::kFloorPickupCount> all_done{};
    for (std::size_t i = 0; i < sim.pickups().size(); ++i) {
        all_done[i] = sim.pickups()[i];
        all_done[i].collected = true;
    }
    fx::FloorObjectiveProps open_props;
    open_props.build(sim.garage(), all_done, /*gate_open=*/true, 1.0f);
    CHECK(open_props.vertices().size() > 0u);
    CHECK(open_props.vertices().size() < locked_props.vertices().size());
    bool has_emerald_gate = false;
    for (const gfx::Vertex& v : open_props.vertices()) {
        if (v.g > 0.6f && v.r < 0.2f && v.mat == gfx::mat::Emissive) {
            has_emerald_gate = true;
            break;
        }
    }
    CHECK(has_emerald_gate);
}
