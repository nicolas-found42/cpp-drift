// scenarios.hpp — shared deterministic driving scenarios for the tests.
#pragma once

#include <algorithm>
#include <cstdint>

#include "drift/simulation.hpp"

namespace scen {

using namespace drift;

inline double deg(double rad) { return rad * 180.0 / kPi; }

/// A huge empty skid-pad (no pillars) so dynamics tests are not disturbed by collisions.
inline Garage skidpad() {
    Garage g{};
    g.min_x = g.min_y = -1.0e4;
    g.max_x = g.max_y = 1.0e4;
    g.walls = {Wall{{1.0, 0.0}, g.min_x}, Wall{{-1.0, 0.0}, -g.max_x},
               Wall{{0.0, 1.0}, g.min_y}, Wall{{0.0, -1.0}, -g.max_y}};
    g.spawn_pos = {0.0, 0.0};
    g.spawn_yaw = 0.0;
    return g;
}

inline void run(Simulation& s, const ControlInput& in, double seconds) {
    const auto n = static_cast<int>(seconds * Simulation::kHz);
    for (int i = 0; i < n; ++i) s.step(in);
}

/// Accelerate gently to roughly `speed` m/s in a straight line.
inline void cruise_to(Simulation& s, double speed, double seconds = 6.0) {
    const auto n = static_cast<int>(seconds * Simulation::kHz);
    for (int i = 0; i < n; ++i) {
        const double v = length(s.state().vel);
        s.step({.throttle = v < speed ? 0.7 : 0.1});
    }
}

/// Throttle/steer feedback "driver" that holds a left-hand drift near `target_beta_deg`
/// (negative = tail out to the right). Returns the controls for the current state.
inline ControlInput drift_driver(const CarState& c, double target_beta_deg = -30.0) {
    const double beta = deg(body_slip_angle(c));
    const double e = beta - target_beta_deg;  // < 0: over-rotated
    return {.throttle = std::clamp(0.55 + 0.05 * e, 0.0, 1.0),
            .steer = std::clamp(0.05 * e, -1.0, 1.0)};
}

/// Power-over initiation then `hold_seconds` of drift_driver. Returns a sim mid-drift.
inline Simulation establish_drift(double hold_seconds = 5.0, const VehicleParams& params = {}) {
    Simulation s(params, skidpad());
    cruise_to(s, 12.0);
    // Initiation: full lock + full throttle until the tail steps out.
    for (int i = 0; i < 3 * static_cast<int>(Simulation::kHz); ++i) {
        if (deg(body_slip_angle(s.state())) < -15.0) break;
        s.step({.throttle = 1.0, .steer = 1.0});
    }
    const auto n = static_cast<int>(hold_seconds * Simulation::kHz);
    for (int i = 0; i < n; ++i) s.step(drift_driver(s.state()));
    return s;
}

/// Small deterministic PRNG (no <random> distributions: those are implementation-defined).
struct Lcg {
    std::uint64_t state{0x9E3779B97F4A7C15ULL};
    double next01() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
};

}  // namespace scen
