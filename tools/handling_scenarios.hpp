// Repeatable driving fixtures. Case parameters describe the driver and starting state,
// while the production simulation owns the vehicle and course behavior.
#pragma once

#include "scenarios.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace benchmark {
using namespace drift;

enum class Action { Launch, Stop, Lane, Slalom, Arc, Trail, Reverse, Handbrake, Kick,
                    Grip, Drift, FullLock, Link, Catch };
struct Case {
    const char* title;
    Level level;
    Action action;
    Vec2 start;
    double yaw_deg;
    double speed_kmh;
    double duration;
    double amount;      // target speed, path amplitude or turn sign, depending on action
    double pace_kmh{0};
    double stability{0};
    DiffType diff{DiffType::TwoWayLsd};
    double approach_scale{1.0};
};

inline constexpr std::array<Case, 30> anchors{{
    {"South-lane standing launch", Level::TokyoB2, Action::Launch, {-33,-19}, 0, 0, 4.2, 46},
    {"65 km/h straight ABS stop", Level::TokyoB2, Action::Stop, {-19,-19}, 0, 65, 3.6, 1},
    {"Shallow lane change between parking rows", Level::TokyoB2, Action::Lane, {-34,-19}, 0, 30, 4.8, 2.4, 30},
    {"Braking into a right-hand arc", Level::TokyoB2, Action::Trail, {-15,-20}, 0, 42, 3.1, -1, 27},
    {"Grip mapping across the south bays", Level::TokyoB2, Action::Grip, {-34,-20.1}, 0, 23, 5.6, -3.1, 24},
    {"70 km/h ABS stop on the deck", Level::OpenDeck, Action::Stop, {-24,-15}, 0, 70, 3.8, 1},
    {"Perimeter double slalom", Level::OpenDeck, Action::Slalom, {-30,-15}, 0, 29, 5.7, 2.5, 29},
    {"Outer-lane left grip arc", Level::OpenDeck, Action::Arc, {-24,-16}, 0, 25, 2.6, 1, 25},
    {"Right handbrake entry between lamps", Level::OpenDeck, Action::Handbrake, {-15,14}, 0, 37, 4.1, -1, 31},
    {"Brake, reverse, then drive forward", Level::Practice, Action::Reverse, {-10,0}, 0, 11, 5.5, 1},
    {"Low-speed left turn by the practice ring", Level::Practice, Action::Arc, {-10,-1.8}, 0, 19, 2.65, 1, 19},
    {"Compact lane escape", Level::Practice, Action::Lane, {-17,-1.5}, 0, 20, 4.9, 2.6, 20},
    {"Compact left handbrake entry", Level::Practice, Action::Handbrake, {-13,-2.8}, 0, 25, 3.6, 1, 24},
    {"Power-over left drift and recovery", Level::Plaza, Action::Drift, {-32,-9}, 0, 0, 11, 1},
    {"Mirrored power-over right drift", Level::Plaza, Action::Drift, {-32,9}, 0, 0, 11, -1},
    {"Full lock and throttle spin probe", Level::Plaza, Action::FullLock, {-32,-9}, 0, 0, 11, 1},
    {"Left-to-right linked drift attempt", Level::Plaza, Action::Link, {-32,-9}, 0, 0, 11, 1},
    {"Full lock with arcade assist enabled", Level::Plaza, Action::FullLock, {-32,-9}, 0, 0, 11, 1, 0, 1},
    {"First median sweep with alternating steer", Level::FigureEight, Action::Slalom, {-37,-5.5}, 0, 25, 6, 2.0, 25},
    {"Trail braking in the north sweeper", Level::FigureEight, Action::Trail, {-29,18}, 0, 47, 3.4, 1, 30},
    {"Clutch-kick entry on the south sweeper", Level::FigureEight, Action::Kick, {-19,-19}, 0, 33, 4.4, 1, 27},
    {"Lift and catch a settled slide", Level::FigureEight, Action::Catch, {-22,18}, 0, 0, 3.2, 1},
    {"90 km/h ABS stop along the central spine", Level::NightShift, Action::Stop, {0,-32}, 90, 90, 4.6, 1},
    {"Longitudinal double lane change", Level::NightShift, Action::Slalom, {0,-40}, 90, 40, 6.8, 3.0, 40},
    {"Left handbrake entry onto the spine", Level::NightShift, Action::Handbrake, {0,-30}, 90, 42, 4.8, 1, 33},
    {"Torsen differential power-over", Level::NightShift, Action::Drift, {9,-34}, 90, 0, 11, 1, 0, 0, DiffType::Torsen},
    {"100 km/h emergency stop", Level::Slalom, Action::Stop, {-35,0}, 0, 100, 5, 1},
    {"Right grip turn across the central band", Level::Slalom, Action::Arc, {-23,0}, 0, 32, 2.8, -1, 32},
    {"High-speed obstacle-avoidance lane change", Level::Slalom, Action::Lane, {-37,0}, 0, 47, 4.5, -4.2, 47},
    {"1.5-way differential power-over", Level::Slalom, Action::Drift, {-32,-2}, 0, 0, 10.2, 1, 0, 0, DiffType::OnePointFiveWayLsd},
}};

inline const char* action_name(Action a) {
    switch (a) {
        case Action::Launch: return "launch";
        case Action::Stop: return "abs-stop";
        case Action::Lane: return "lane-change";
        case Action::Slalom: return "slalom";
        case Action::Arc: return "grip-turn";
        case Action::Trail: return "brake-turn";
        case Action::Reverse: return "reverse";
        case Action::Handbrake: return "handbrake";
        case Action::Kick: return "clutch-kick";
        case Action::Grip: return "surface-grip";
        case Action::Drift: return "power-drift";
        case Action::FullLock: return "full-lock";
        case Action::Link: return "linked-drift";
        case Action::Catch: return "recovery";
    }
    return "";
}

struct Tuning {
    std::optional<double> countersteer_assist;
    std::optional<double> steer_rate;
};

enum class Split { Canonical, Development, Holdout };

inline const char* split_name(Split split) {
    switch (split) {
        case Split::Canonical: return "canonical";
        case Split::Development: return "development";
        case Split::Holdout: return "holdout";
    }
    return "";
}

struct Scenario {
    unsigned id;
    unsigned anchor;
    unsigned variation;
    Split split;
    Case spec;
    double heading_error_deg{0.0};
    double steering_scale{1.0};
    double brake_scale{1.0};
    unsigned response_delay_ticks{0};
};

inline constexpr std::array<std::size_t, 9> holdout_anchors{3, 9, 11, 14, 15, 20, 24, 27, 30};
inline constexpr unsigned matrix_size = 500;

// Walk each factor through distinct bins within its anchor. Each multiplier is
// coprime to all of the possible per-anchor counts (13, 14, 16, 17).
inline double level_value(unsigned i, unsigned count, unsigned multiplier, unsigned offset) {
    return 2.0 * (static_cast<double>((i * multiplier + offset) % count) + 0.5)
           / static_cast<double>(count) - 1.0;
}

inline std::vector<Scenario> matrix() {
    std::vector<Scenario> out;
    out.reserve(matrix_size);
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        const auto id = static_cast<unsigned>(i + 1);
        out.push_back({id, id, 0, Split::Canonical, anchors[i]});
    }
    unsigned development = 0;
    unsigned holdout = 0;
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        const auto anchor = static_cast<unsigned>(i + 1);
        const bool reserved = std::ranges::find(holdout_anchors, anchor) != holdout_anchors.end();
        const unsigned count = reserved ? 13u + (holdout++ < 3) : 16u + (development++ < 14);
        const auto split = reserved ? Split::Holdout : Split::Development;
        const unsigned seed = reserved ? 109u + anchor * 19u : 47u + anchor * 11u;
        for (unsigned j = 0; j < count; ++j) {
            Case c = anchors[i];
            const double lane_room = c.level == Level::Practice ? 0.45 : 0.80;
            const double forward = 1.35 * level_value(j, count, 1, seed);
            const double lateral = lane_room * level_value(j, count, 3, seed >> 1);
            const double heading = 2.4 * level_value(j, count, 5, seed >> 2);
            const double pace = 1.0 + 0.12 * level_value(j, count, 9, seed >> 3);
            const double steer = 1.0 + 0.08 * level_value(j, count, 11, seed >> 4);
            const double brake = 1.0 + 0.07 * level_value(j, count, 19, seed >> 5);
            const double delay = 8.0 + 8.0 * level_value(j, count, 23, seed >> 6);
            c.start += rotate({forward, lateral}, c.yaw_deg * kPi / 180.0);
            c.speed_kmh *= pace;
            c.pace_kmh *= pace;
            c.approach_scale = pace;
            out.push_back({static_cast<unsigned>(out.size() + 1), anchor, j + 1, split, c,
                           heading, steer, brake, static_cast<unsigned>(std::lround(delay))});
        }
    }
    return out;
}

inline Simulation scenario(const Scenario& test, const Tuning& tuning) {
    const Case& spec = test.spec;
    auto g = make_garage(spec.level);
    g.spawn_pos = spec.start;
    g.spawn_yaw = (spec.yaw_deg + test.heading_error_deg) * kPi / 180;
    VehicleParams p;
    p.stability_assist = spec.stability;
    p.diff = make_diff_preset(spec.diff);
    if (tuning.countersteer_assist) p.countersteer_assist = *tuning.countersteer_assist;
    if (tuning.steer_rate) p.steer_rate = *tuning.steer_rate;
    Simulation sim(p, g);
    auto c = sim.state();
    if (spec.action == Action::Catch) {
        c = scen::establish_drift(3.0, p).state();
        c.vel = rotate(c.vel, g.spawn_yaw - c.yaw);
        c.pos = g.spawn_pos;
        c.yaw = g.spawn_yaw;
    } else if (spec.speed_kmh > 0) {
        const double speed = spec.speed_kmh / 3.6;
        c.vel = heading_vec(c.yaw) * speed;
        c.wheel_omega.fill(speed / p.wheel_radius);
        c.gear = spec.speed_kmh > 90 ? 3 : (spec.speed_kmh > 58 ? 2 : 1);
        c.clutch_rpm = c.wheel_omega[0] * p.engine.gears[static_cast<std::size_t>(c.gear - 1)]
                     * p.engine.final_drive * 60 / kTau;
        c.engine_rpm = std::max(p.engine.idle_rpm, c.clutch_rpm);
    }
    sim.set_state(c);
    return sim;
}

struct Step {
    ControlInput input{};
    const char* phase{"drive"};
    double reference{NAN};
};

struct Driver {
    explicit Driver(const Case& target) : c(target), yaw(c.yaw_deg * kPi / 180) {}
    const Case& c;
    double yaw{};
    int drift_start{-1};
    int link_started{-1};
    int stop_tick{-1};
    int gear_observed{-1};
    double previous_beta{};
    double beta_rate{};

    Step operator()(const CarState& s, int tick) {
        const double t = tick * Simulation::kDt;
        const double speed = length(s.vel);
        const Vec2 local = rotate(s.pos - c.start, -yaw);
        const double beta = scen::deg(body_slip_angle(s));
        beta_rate += (scen::deg(wrap_angle((beta - previous_beta) * kPi / 180)) *
            Simulation::kHz - beta_rate) * 0.093;
        previous_beta = beta;
        switch (c.action) {
            case Action::Launch:
                return {pace(speed, c.amount), "accelerate"};
            case Action::Stop:
                if (stop_tick < 0 && speed < .25) stop_tick = tick;
                return {{.brake = stop_tick < 0 ? c.amount : 0.0}, stop_tick < 0 ? "brake" : "stopped"};
            case Action::Lane:
            case Action::Slalom:
            case Action::Grip: {
                const bool slalom = c.action == Action::Slalom;
                const double span = slalom ? (c.pace_kmh >= 34 ? 25.0 : 18.0) : 24.0;
                const auto path = [&](double x) {
                    if (slalom) return c.amount * std::sin(kTau * x / span);
                    const double a = std::clamp(x / span, 0.0, 1.0) * kPi;
                    return c.amount * .5 * (1 - std::cos(a));
                };
                const double look = std::clamp(3.2 + speed * .29, 4.0, 7.2);
                const Vec2 target{local.x + look, path(local.x+look)};
                const double angle = wrap_angle(std::atan2(target.y-local.y, target.x-local.x) + yaw - s.yaw);
                auto in = pace(speed, c.pace_kmh);
                in.steer = std::clamp(std::atan2(2.0 * 2.425 * std::sin(angle), length(target-local)) / .72,
                                     -.6, .6);
                return {in, slalom ? "slalom" : "lane-change", path(local.x)};
            }
            case Action::Arc: {
                auto in=pace(speed,c.pace_kmh);
                in.steer = c.amount * (t < c.duration - .45 ? (speed < 6 ? .22 : .16) : 0.0);
                return {in,t < c.duration - .45 ? "arc" : "unwind"};
            }
            case Action::Trail:
                if (t < .5) return {{.throttle = .10,.steer=c.amount*.28},"turn"};
                if (speed > c.pace_kmh / 3.6 && t < 1.8) return {{.brake=.66,.steer=c.amount*.23},"trail-brake"};
                return {{.throttle=.10,.steer=t<2 ? c.amount*.10 : 0.0},"release"};
            case Action::Reverse:
                if (s.gear == -1 && gear_observed < 0) gear_observed=tick;
                if (gear_observed < 0 || tick - gear_observed < 250) return {{.brake=.64},"brake-and-reverse"};
                return {{.throttle=.30},s.gear == -1 ? "stop-reversing" : "forward"};
            case Action::Handbrake:
                if (t < .15) return {{.throttle=.20,.steer=c.amount*.55},"turn"};
                if (t < .40) return {{.throttle=.25,.steer=c.amount*.60,.handbrake=1},"handbrake"};
                if (t < 1.55) return {hold(c.amount,beta,speed,s.yaw_rate,23),"modulate"};
                if (t < 2.8) return {catch_slide(c.amount,beta),"recover"};
                return {pace(speed,c.pace_kmh*.78),"exit"};
            case Action::Kick:
                if (t < .23) return {{.throttle=.95,.steer=c.amount*.18,.clutch=1},"rev-with-clutch"};
                if (t < .49) return {{.throttle=.86,.steer=c.amount*.55},"release-clutch"};
                if (t < 1.6) return {hold(c.amount,beta,speed,s.yaw_rate,26),"modulate"};
                if (t < 3) return {catch_slide(c.amount,beta),"recover"};
                return {pace(speed,c.pace_kmh*.78),"exit"};
            case Action::Catch:
                if (t < 1.65) return {catch_slide(c.amount,beta),"recover"};
                return {pace(speed,25),"exit"};
            case Action::Drift:
            case Action::FullLock:
            case Action::Link:
                return drift_control(s, tick, local, beta, speed);
        }
        return {};
    }

    static ControlInput pace(double v, double kmh) {
        const double error = kmh / 3.6 - v;
        return {.throttle=std::clamp(.13+.42*error,0.0,.95),.brake=std::clamp(-error*.22-.15,0.0,.52)};
    }

    ControlInput hold(double side, double beta, double speed, double yaw_rate, double target) const {
        const double error = side*beta + target + .22 * side * beta_rate;
        return {.throttle=std::clamp(.48+.023*error+.09*(9.4-speed),.04,1.0),
                .steer=side*std::clamp(.10+.065*error-.55*(side*yaw_rate-.7),-1.0,1.0)};
    }

    static ControlInput catch_slide(double side, double beta) {
        return {.steer=side*std::clamp(-.25+.011*(side*beta+30),-.42,.08)};
    }

    Step drift_control(const CarState& s, int tick, Vec2 pos, double beta, double speed) {
        const double side = c.amount;
        if (drift_start < 0 && pos.x > 19 && side*beta < -17) drift_start=tick;
        if (drift_start < 0) {
            if (pos.x <= 19) return {{.throttle=std::clamp(.14+(11.0*c.approach_scale-speed)*.4,0.0,.95)},"approach"};
            return {{.throttle=.92,.steer=side*.8},"initiate"};
        }
        const int since = tick - drift_start;
        if (c.action == Action::Link && since >= 385 && since < 1000) {
            const double next = -side;
            if (link_started < 0 && next*beta < -16 && next*s.yaw_rate > .3) link_started=tick;
            if (link_started < 0) return {{.throttle=.72,.steer=next*.82},"transition"};
            return {hold(next,beta,speed,s.yaw_rate,28),"second-drift"};
        }
        if (since < 780) {
            if (c.action == Action::FullLock) return {{.throttle=1,.steer=side},"full-lock"};
            return {hold(side,beta,speed,s.yaw_rate,30),"hold"};
        }
        if (since < 1248) return {catch_slide(link_started >= 0 ? -side : side,beta),"recover"};
        return {{.throttle=speed<6?.16:.05,.brake=speed>9?.10:0.0},"exit"};
    }
};

}  // namespace benchmark
