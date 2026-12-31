#include <array>
#include <cmath>

#include "drift/descent.hpp"
#include "drift_ai_curriculum.hpp"
#include "drift_ai_validation.hpp"
#include "testing.hpp"

using namespace drift;

TEST_CASE(ai, recovery_only_continues_stalls_and_requires_a_real_escape) {
    CarState car{};
    car.gear = 1;
    double reward = -3.5;
    curriculum::Recovery r{};
    CHECK(r.terminate(car, true, false, false, false, reward));
    r.remaining = -1;
    CHECK(r.terminate(car, true, false, false, false, reward));
    CHECK(!r.terminate(car, false, true, false, false, reward));
    CHECK(r.terminate(car, true, false, false, false, reward));
    CHECK(r.remaining == 120);
    CHECK(!r.terminate(car, false, true, false, false, reward));
    car.vel = {6.0, 0.0};
    CHECK(!r.terminate(car, false, false, false, false, reward));
    CHECK(reward == -3.5);
    car.pos = {5.0, 0.0};
    car.gear = -1;
    CHECK(!r.terminate(car, false, false, false, false, reward));
    car.gear = 1;
    CHECK(!r.terminate(car, false, false, false, true, reward));
    CHECK(reward == -3.5);
    CHECK(!r.terminate(car, false, false, true, false, reward));
    CHECK(reward == -0.5);
    CHECK(r.remaining == 0);
    CHECK(r.terminate(car, false, true, false, false, reward));
    r.remaining = -1;
    CHECK(!r.terminate(car, false, true, false, false, reward));
    for (int i = 0; i < 119; ++i) CHECK(!r.terminate(car, false, true, false, false, reward));
    CHECK(r.terminate(car, false, true, false, false, reward));
    CHECK(reward == -10.5);
}

TEST_CASE(ai, drill_starts_face_rotated_obstacles_without_overlap) {
    const VehicleParams vp{};
    const OBB wall{{5.0, -8.0}, {7.0, 0.25}, kPi / 4.0};
    for (unsigned face = 0; face < 4; ++face) {
        const auto car = curriculum::drill_box(wall, vp, face, 0.4);
        const double extent = face % 2 ? wall.half.y : wall.half.x;
        const auto delta = wall.center - car.center;
        CHECK_NEAR(dot(delta, heading_vec(car.angle)) - car.half.x - extent, 0.4, 1e-8);
        CHECK_NEAR(dot(delta, perp(heading_vec(car.angle))), 0.0, 1e-8);
    }
}

TEST_CASE(ai, full_chain_bonus_requires_an_earned_downward_bank_and_next_pickup) {
    DriftScore last{}, bank{}, pickup{};
    last.pickup_collected_this_tick = last.gate_open = true;
    bank.gate_banked_this_tick = true;
    pickup.pickup_collected_this_tick = true;
    curriculum::Progress p{};
    CHECK(p.reward(last, false, false) == 6.0);
    CHECK(p.reward(bank, true, true) == 32.0);
    CHECK(p.reward(pickup, false, false) == 12.0);
    CHECK(p.reward(pickup, false, false) == 0.0);
    p.assisted = true;
    CHECK(p.reward(bank, true, true) == 8.0);
    CHECK(p.reward(pickup, false, false) == 0.0);
    CHECK(p.reward(bank, true, false) == 8.0);
    CHECK(p.reward({}, true, true) == 0.0);
    CHECK(p.reward(pickup, false, false) == 0.0);
}

TEST_CASE(ai, acceptance_requires_every_gate_in_descent_order) {
    DriftScore bank{}, early{};
    bank.gate_banked_this_tick = true;
    early.early_ramp_penalty = true;
    AiDescentProgress clean(6), skipped(6), premature(6), wrong_start(5), bounced(6);
    premature.observe(6, 6, early);
    bounced.observe(6, 5, bank);
    bounced.observe(5, 6, bank);
    for (int from = 6; from > 0; --from) {
        CHECK(!clean.complete);
        clean.observe(from, from - 1, bank);
        skipped.observe(from, from - 1, from == 4 ? DriftScore{} : bank);
        premature.observe(from, from - 1, bank);
        bounced.observe(from, from - 1, bank);
        if (from < 6) wrong_start.observe(from, from - 1, bank);
    }
    CHECK(clean.complete);
    CHECK(!skipped.complete);
    CHECK(!premature.complete);
    CHECK(!wrong_start.complete);
    CHECK(!bounced.complete);
}

TEST_CASE(ai, validation_penalizes_parking_and_credits_banks_not_shortcuts) {
    AiEvalMetrics base{};
    base.mean_speed_ms = 10.0;
    base.points_per_second = 50.0;
    const double reference = validation::driving_score(base);
    auto m = base;
    m.floors_visited = 5;
    CHECK(validation::driving_score(m) == reference);
    m.early_ramp_entries = 1;
    CHECK(validation::driving_score(m) < reference);
    m = base;
    m.floors_cleared = m.banked_descents = 1;
    CHECK(validation::driving_score(m) > reference);
    m = base;
    m.recovery_attempts = 1;
    CHECK(validation::driving_score(m) < reference);
    m.recoveries = 1;
    CHECK(validation::driving_score(m) == reference);
    m.stationary_fraction = 0.8;
    CHECK(validation::driving_score(m) < reference);
    validation::Score panel{};
    panel.add(base);
    panel.add(m);
    CHECK(panel.metric() < reference);
}

TEST_CASE(ai, descent_tracker_sees_every_real_downhill_gate) {
    const VehicleParams vp{};
    const auto tower = make_run_tower(94031);
    AiDescentProgress descent(ParkingTower::kFloorCount - 1);
    // Isolate each portal with a controlled approach and the last pickup
    // ahead of the bumper. Use the production transition and scoring code.
    for (int floor = ParkingTower::kFloorCount - 1; floor > 0; --floor) {
        Simulation sim(vp, make_garage(level_for_floor_index(floor), tower));
        const int index = tower->down_ramp_for_floor(floor);
        REQUIRE(index >= 0);
        const Ramp& ramp = tower->ramps[static_cast<std::size_t>(index)];
        const double dy = ramp.high_y > ramp.low_y ? -1.0 : 1.0;
        const double x = 0.5 * (ramp.min_x + ramp.max_x);
        auto car = make_rest_state(vp, {x, ramp.high_y - dy * 6.0}, dy * kPi * 0.5);
        car.floor_index = floor;
        car.vel = {0.0, dy * 14.0};
        car.gear = 2;
        car.engine_rpm = 5500.0;
        car.wheel_omega.fill(14.0 / vp.wheel_radius);
        sim.set_state(car);
        std::array<FloorPickup, kFloorPickupCount> pickups{};
        for (auto& pk : pickups) pk.collected = true;
        pickups.back() = {{x, ramp.high_y - dy * 2.5}, false};
        sim.set_pickups(pickups);
        for (unsigned tick = 0; tick < Simulation::kHz * 5 && sim.state().floor_index == floor; ++tick) {
            sim.step({.throttle = 0.8});
            descent.observe(floor, sim.state().floor_index, sim.score());
        }
        CHECK(sim.state().floor_index == floor - 1);
        CHECK(sim.score().gate_banked_this_tick);
        CHECK(sim.score().early_ramp_entries == 0);
        CHECK(!sim.ramp_gate_open());
    }
    CHECK(descent.complete);
}

TEST_CASE(ai, route_replays_six_earned_descents_from_a_fresh_roof) {
    Simulation sim(apply_driver_setup(VehicleParams{}, pretrained_drift_setup()),
                   make_garage(Level::OpenDeck, make_run_tower(97001)));
    sim.set_pickup_seed(97001);
    const auto spawn = sim;
    DescentDriver driver;
    const std::atomic_bool cancelled{true};
    CHECK(!driver.plan(sim, &cancelled));
    CHECK(driver.exhausted());
    REQUIRE(driver.plan(sim));
    CHECK(sim == spawn);
    AiDescentProgress run(sim.state().floor_index);
    while (!driver.exhausted() && !run.complete) {
        const int from = sim.state().floor_index;
        sim.step(driver.next_control());
        REQUIRE(!sim.score().crashed);
        REQUIRE(!sim.score().scraping);
        run.observe(from, sim.state().floor_index, sim.score());
    }
    CHECK(run.complete);
    CHECK(sim.state().floor_index == 0);
    CHECK(sim.score().total_pickups_collected == 24);
    CHECK(sim.score().floors_cleared == 6);
    CHECK(sim.score().early_ramp_entries == 0);
    CHECK(!driver.plan(sim));
    CHECK(driver.exhausted());
}
