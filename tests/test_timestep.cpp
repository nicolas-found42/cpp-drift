// Fixed-timestep accumulator, interpolation and frame-rate-independent determinism.
#include <cmath>
#include <cstdint>
#include <functional>

#include "drift/timestep.hpp"
#include "scenarios.hpp"
#include "testing.hpp"

using namespace drift;

namespace {

/// Exact partition of total_ns into n frames (Bresenham), like a real vsync'd display.
std::uint64_t frame_ns(std::uint64_t total_ns, std::uint64_t n, std::uint64_t i) {
    return (i + 1) * total_ns / n - i * total_ns / n;
}

/// Scripted input as a function of physics tick only.
ControlInput script(std::uint64_t tick) {
    const std::uint64_t phase = (tick / 300) % 4;
    switch (phase) {
        case 0: return {.throttle = 1.0};
        case 1: return {.throttle = 1.0, .steer = 1.0};
        case 2: return {.throttle = 0.6, .steer = -0.5, .handbrake = (tick % 300 < 40) ? 1.0 : 0.0};
        default: return {.brake = 0.5, .steer = 0.2};
    }
}

std::vector<CarState> run_display(std::uint64_t hz, double seconds, Simulation& sim) {
    FixedStepClock clock(Simulation::kHz);
    const auto frames = static_cast<std::uint64_t>(std::llround(static_cast<double>(hz) * seconds));
    const auto total = static_cast<std::uint64_t>(std::llround(seconds * 1e9));
    std::vector<CarState> samples;
    for (std::uint64_t f = 0; f < frames; ++f) {
        const std::uint32_t steps = clock.advance(frame_ns(total, frames, f));
        for (std::uint32_t k = 0; k < steps; ++k) sim.step(script(sim.ticks()));
        samples.push_back(sim.interpolated(clock.alpha()));
    }
    return samples;
}

}  // namespace

TEST_CASE(timestep, sixty_and_one_twenty_hz_produce_identical_step_counts) {
    for (const std::uint32_t hz : {60u, 120u, 144u, 90u}) {
        FixedStepClock clock(240);
        const std::uint64_t total = 10'000'000'000ULL;  // 10 s
        const std::uint64_t frames = 10ULL * hz;
        std::uint64_t steps = 0;
        for (std::uint64_t f = 0; f < frames; ++f) {
            steps += clock.advance(frame_ns(total, frames, f));
            CHECK(clock.alpha() >= 0.0);
            CHECK(clock.alpha() < 1.0);
            CHECK(!clock.last_frame_clamped());
        }
        CHECK(steps == 2400);
        CHECK(clock.total_steps() == 2400);
        CHECK_NEAR(clock.alpha(), 0.0, 1e-12);
    }
}

TEST_CASE(timestep, frame_hitch_is_clamped_without_spiral_of_death) {
    FixedStepClock clock(240, 100'000'000, 24);
    const std::uint32_t hitch = clock.advance(5'000'000'000ULL);  // 5 s stall (debugger, drag)
    CHECK(hitch <= 24);
    CHECK(clock.last_frame_clamped());
    CHECK(clock.alpha() < 1.0);
    const std::uint32_t next = clock.advance(16'666'667);  // the next normal frame recovers
    CHECK(next <= 5);
    CHECK(!clock.last_frame_clamped());
    CHECK(clock.advance(0) == 0);
}

TEST_CASE(timestep, interpolation_is_exact_at_endpoints_and_wraps_yaw_shortest_way) {
    CarState a{};
    CarState b{};
    a.pos = {1.0, 2.0};
    b.pos = {3.0, -2.0};
    a.yaw = 3.10;
    b.yaw = -3.10;  // 0.083 rad apart across the +-pi seam
    const CarState m = interpolate(a, b, 0.5);
    CHECK_NEAR(m.pos.x, 2.0, 1e-12);
    CHECK_NEAR(m.pos.y, 0.0, 1e-12);
    CHECK(std::abs(m.yaw) > 3.1);  // near +-pi, not swinging through 0
    CHECK(interpolate(a, b, 0.0) == a);
    CHECK(interpolate(a, b, 1.0) == b);
    CHECK(interpolate(a, b, std::nan("")) == b);
}

TEST_CASE(timestep, interpolation_blends_wheel_omega_slip_and_controls) {
    CarState a{};
    CarState b{};
    a.wheel_omega = {10.0, 12.0, 20.0, 22.0};
    b.wheel_omega = {30.0, 32.0, 60.0, 62.0};
    a.combined_slip = {0.4, 0.5, 1.0, 1.2};
    b.combined_slip = {0.8, 0.9, 3.0, 3.2};
    a.throttle = 0.2;
    b.throttle = 1.0;
    a.brake = 0.0;
    b.brake = 0.8;
    const CarState m = interpolate(a, b, 0.25);
    CHECK_NEAR(m.wheel_omega[FL], 15.0, 1e-12);
    CHECK_NEAR(m.wheel_omega[RL], 30.0, 1e-12);
    CHECK_NEAR(m.combined_slip[RL], 1.5, 1e-12);
    CHECK_NEAR(m.throttle, 0.4, 1e-12);
    CHECK_NEAR(m.brake, 0.2, 1e-12);
}

TEST_CASE(determinism, identical_inputs_replay_bit_identically) {
    Simulation a;
    Simulation b;
    scen::Lcg ra{};
    scen::Lcg rb{};
    for (int i = 0; i < static_cast<int>(40.0 * Simulation::kHz); ++i) {
        const ControlInput ia{.throttle = ra.next01(), .brake = 0.0, .steer = ra.next01() * 2 - 1};
        const ControlInput ib{.throttle = rb.next01(), .brake = 0.0, .steer = rb.next01() * 2 - 1};
        a.step(ia);
        b.step(ib);
    }
    CHECK(a == b);
    CHECK(a.ticks() == 9600);
}

TEST_CASE(determinism, physics_is_independent_of_display_refresh_rate) {
    Simulation s60;
    Simulation s120;
    const auto r60 = run_display(60, 8.0, s60);
    const auto r120 = run_display(120, 8.0, s120);
    CHECK(s60 == s120);  // identical physics after 8 s, bit for bit
    REQUIRE(r120.size() == 2 * r60.size());
    // Rendered (interpolated) transforms agree wherever the two displays share a timestamp.
    for (std::size_t i = 0; i < r60.size(); ++i) {
        const CarState& p = r60[i];
        const CarState& q = r120[2 * i + 1];
        CHECK_NEAR(p.pos.x, q.pos.x, 1e-9);
        CHECK_NEAR(p.pos.y, q.pos.y, 1e-9);
        CHECK_NEAR(wrap_angle(p.yaw - q.yaw), 0.0, 1e-9);
    }
}

TEST_CASE(determinism, jittered_display_frames_match_a_regular_timeline) {
    Simulation regular;
    Simulation jittered;
    run_display(120, 8.0, regular);
    FixedStepClock clock(Simulation::kHz);
    constexpr std::uint64_t total = 8'000'000'000ULL;
    std::uint64_t elapsed = 0;
    scen::Lcg rng{};
    while (elapsed < total) {
        const auto delta = 4'000'000ULL + static_cast<std::uint64_t>(rng.next01() * 24'000'000.0);
        const std::uint64_t actual = std::min<std::uint64_t>(delta, total - elapsed);
        const auto steps = clock.advance(actual);
        elapsed += actual;
        for (std::uint32_t i = 0; i < steps; ++i) jittered.step(script(jittered.ticks()));
    }
    CHECK(regular == jittered);
    CHECK(jittered.ticks() == 1920);
    CHECK_NEAR(clock.alpha(), 0.0, 1e-12);
}
