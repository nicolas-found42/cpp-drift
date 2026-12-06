// Headless tuning bench: straight-line, braking, free-rev, lift turn-in and held-drift figures for
// every engine map and differential preset, so a physics change can be compared before and after.
// Usage: drift_bench [--csv]
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "scenarios.hpp"

namespace {

using namespace drift;

constexpr double kDt = Simulation::kDt;
constexpr double k100 = 100.0 / 3.6;

struct Row {
    double t100{NAN};      // s, 0-100 km/h at full throttle
    double t400{NAN};      // s, standing 400 m
    double v400{NAN};      // km/h at 400 m
    double brake_m{NAN};   // m, 100-0 km/h
    double free_rev{NAN};  // s, 8,000 rpm to idle with the clutch in
    double turn_in{NAN};   // deg/s, 1 s coasting at full lock; cruise_to(5 m/s) enters at 6.8 m/s
    double beta{NAN};      // deg, mean body slip over the last 2 s of a held drift
    double drift_kmh{NAN};
    bool held{false};
};

Simulation make_sim(EngineMap map, DiffType diff) {
    Simulation s(VehicleParams{}, scen::skidpad());
    s.set_engine_map(map);
    s.set_diff(make_diff_preset(diff));
    return s;
}

// Every row enters at the same speed and gear: cruise_to's bang-bang throttle overshoots by a
// different amount on each torque curve, so the approach always runs on the street map.
Simulation rolling_start(EngineMap map, DiffType diff, double speed, double seconds) {
    Simulation approach = make_sim(EngineMap::StreetTune, diff);
    scen::cruise_to(approach, speed, seconds);
    Simulation s = make_sim(map, diff);
    s.set_state(approach.state());
    return s;
}

void straight_line(EngineMap map, DiffType diff, Row& r) {
    Simulation s = make_sim(map, diff);
    double dist = 0.0;
    for (int i = 1; i <= 30 * static_cast<int>(Simulation::kHz); ++i) {
        s.step({.throttle = 1.0});
        const double v = length(s.state().vel);
        dist += v * kDt;
        if (std::isnan(r.t100) && v >= k100) r.t100 = i * kDt;
        if (dist >= 400.0) {
            r.t400 = i * kDt;
            r.v400 = v * 3.6;
            break;
        }
    }
}

void braking(EngineMap map, DiffType diff, Row& r) {
    Simulation s = make_sim(map, diff);
    const int limit = 30 * static_cast<int>(Simulation::kHz);
    for (int i = 0; i < limit && length(s.state().vel) < k100; ++i) s.step({.throttle = 1.0});
    if (length(s.state().vel) < k100) return;
    double dist = 0.0;
    // Stop at a crawl: holding the brake at a standstill selects reverse in auto mode.
    for (int i = 0; i < 20 * static_cast<int>(Simulation::kHz); ++i) {
        s.step({.brake = 1.0});
        const double v = length(s.state().vel);
        dist += v * kDt;
        if (v < 0.3) {
            r.brake_m = dist;
            return;
        }
    }
}

void free_rev(EngineMap map, DiffType diff, Row& r) {
    Simulation s = make_sim(map, diff);
    scen::run(s, {.throttle = 1.0, .clutch = 1.0}, 1.5);
    const EngineParams& e = s.params().engine;
    double t = -1.0;
    for (int i = 0; i < 10 * static_cast<int>(Simulation::kHz); ++i) {
        s.step({.clutch = 1.0});
        const double rpm = s.state().engine_rpm;
        if (t < 0.0 && rpm <= 8000.0) t = 0.0;
        if (t >= 0.0) t += kDt;
        if (t >= 0.0 && rpm <= e.idle_rpm + 50.0) {
            r.free_rev = t;
            return;
        }
    }
}

// Same coasting tight turn as the 2-way LSD test: a looser diff lets the car rotate more.
void lift_turn_in(EngineMap map, DiffType diff, Row& r) {
    Simulation s = rolling_start(map, diff, 5.0, 4.0);
    scen::run(s, {.throttle = 0.0, .steer = 1.0}, 1.0);
    r.turn_in = scen::deg(s.state().yaw_rate);
}

// Same initiation and driver as scen::establish_drift, on the chosen map and diff.
void held_drift(EngineMap map, DiffType diff, Row& r) {
    Simulation s = rolling_start(map, diff, 12.0, 6.0);
    for (int i = 0; i < 3 * static_cast<int>(Simulation::kHz); ++i) {
        if (scen::deg(body_slip_angle(s.state())) < -15.0) break;
        s.step({.throttle = 1.0, .steer = 1.0});
    }
    const int hold = 5 * static_cast<int>(Simulation::kHz);
    const int tail = 2 * static_cast<int>(Simulation::kHz);
    double beta_sum = 0.0;
    double speed_sum = 0.0;
    for (int i = 0; i < hold; ++i) {
        s.step(scen::drift_driver(s.state()));
        if (i >= hold - tail) {
            beta_sum += scen::deg(body_slip_angle(s.state()));
            speed_sum += length(s.state().vel);
        }
    }
    r.beta = beta_sum / tail;
    r.drift_kmh = speed_sum / tail * 3.6;
    r.held = std::abs(scen::deg(body_slip_angle(s.state()))) > 10.0 &&
             std::abs(r.beta + 30.0) < 15.0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool csv = argc > 1 && std::strcmp(argv[1], "--csv") == 0;
    if (argc > 2 || (argc == 2 && !csv)) {
        std::fprintf(stderr, "usage: %s [--csv]\n", argv[0]);
        return 2;
    }
    constexpr std::array maps{EngineMap::StreetTune, EngineMap::Stock};
    constexpr std::array diffs{DiffType::TwoWayLsd, DiffType::OnePointFiveWayLsd, DiffType::Torsen,
                               DiffType::Spool};
    const EngineParams defaults{};
    const DiffType default_diff = VehicleParams{}.diff.type;

    if (csv) {
        std::printf("map,diff,t_0_100_s,t_400m_s,v_400m_kmh,brake_100_0_m,free_rev_s,"
                    "turn_in_deg_s,drift_beta_deg,drift_kmh,drift_held\n");
    } else {
        std::printf("%-13s %-15s %7s %7s %7s %7s %8s %7s %7s %7s %s\n", "ENGINE MAP", "DIFF",
                    "0-100", "400m", "@400m", "100-0", "FREE-REV", "TURN-IN", "DRIFT", "@DRIFT",
                    "HELD");
        std::printf("%-13s %-15s %7s %7s %7s %7s %8s %7s %7s %7s\n", "", "", "s", "s", "km/h",
                    "m", "s", "deg/s", "deg", "km/h");
    }
    for (const EngineMap map : maps) {
        for (const DiffType diff : diffs) {
            Row r{};
            straight_line(map, diff, r);
            braking(map, diff, r);
            free_rev(map, diff, r);
            lift_turn_in(map, diff, r);
            held_drift(map, diff, r);
            const bool is_default = map == defaults.map && diff == default_diff;
            if (csv) {
                std::printf("%s,%s,%.2f,%.2f,%.1f,%.1f,%.2f,%.1f,%.1f,%.1f,%d\n",
                            engine_map_name(map), diff_name(diff), r.t100, r.t400, r.v400,
                            r.brake_m, r.free_rev, r.turn_in, r.beta, r.drift_kmh, r.held ? 1 : 0);
            } else {
                std::printf("%-13s %-15s %7.2f %7.2f %7.1f %7.1f %8.2f %7.1f %7.1f %7.1f %s%s\n",
                            engine_map_name(map), diff_name(diff), r.t100, r.t400, r.v400,
                            r.brake_m, r.free_rev, r.turn_in, r.beta, r.drift_kmh,
                            r.held ? "yes" : "NO", is_default ? "  (default)" : "");
            }
        }
    }
    return 0;
}
