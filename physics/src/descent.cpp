#include "drift/descent.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <deque>
#include <memory>
#include <queue>
#include <unordered_set>

namespace drift {
namespace {

// A metre grid estimates detours around barriers. Only the swept vehicle
// simulation decides if a move fits, including the turns at ramp mouths.
constexpr int kWidth = 105;
constexpr int kHeight = 93;
constexpr std::size_t kCells = kWidth * kHeight;
constexpr std::size_t kExit = kFloorPickupCount;
constexpr float kUnreachable = 1000.f;

std::size_t cell(Vec2 p) {
    const auto x = std::lround(p.x) + kWidth / 2;
    const auto y = std::lround(p.y) + kHeight / 2;
    return static_cast<std::size_t>(x + y * kWidth);
}

struct Routes {
    using Grid = std::array<float, kCells>;
    std::array<Grid, kExit + 1> distances;
    std::array<Vec2, kExit + 1> goals{};
    double exit_y{};

    explicit Routes(const Simulation& sim) {
        const auto& g = sim.garage();
        const auto& tower = *sim.tower();
        const auto& ramp = tower.ramps[static_cast<std::size_t>(tower.down_ramp_for_floor(g.floor_index))];
        exit_y = ramp.low_y;
        for (std::size_t i = 0; i < kExit; ++i) goals[i] = sim.pickups()[i].pos;
        // Inside the downhill chute, clear of the closed end on this deck.
        goals[kExit] = {(ramp.min_x + ramp.max_x) * 0.5, ramp.low_y * 0.7};
        Grid cost{};
        for (int y = -42; y <= 42; ++y) {
            for (int x = -48; x <= 48; ++x) {
                if (std::abs(x) >= 41 && std::abs(y) <= kRampHalfY && x * goals[kExit].x < 0) continue;
                cost[cell({double(x), double(y)})] = 1.f;
            }
        }
        for (const auto& obstacle : g.obstacles) {
            const auto& box = obstacle.box;
            const Vec2 axis = heading_vec(box.angle);
            const int radius = static_cast<int>(box.half.x + box.half.y) + 5;
            const int cx = static_cast<int>(box.center.x), cy = static_cast<int>(box.center.y);
            for (int y = std::max(-42, cy - radius); y <= std::min(42, cy + radius); ++y) {
                for (int x = std::max(-48, cx - radius); x <= std::min(48, cx + radius); ++x) {
                    const Vec2 p{double(x), double(y)};
                    const auto v = p - box.center;
                    const double gap = std::max(std::abs(dot(v, axis)) - box.half.x,
                                                std::abs(dot(v, perp(axis))) - box.half.y);
                    auto& weight = cost[cell(p)];
                    if (gap < 1.6) weight = 0.f;
                    else if (gap < 3 && weight > 0) weight = 1.25f;
                }
            }
        }
        for (std::size_t goal = 0; goal <= kExit; ++goal) {
            auto& d = distances[goal];
            d.fill(kUnreachable);
            std::priority_queue<std::pair<float, std::size_t>> open;
            const auto origin = cell(goals[goal]);
            open.emplace(0.f, origin);
            d[origin] = 0.f;
            while (!open.empty()) {
                const auto [neg, at] = open.top();
                open.pop();
                if (d[at] < -neg) continue;
                // The zero-cost perimeter surrounds every traversable cell.
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        const auto to = static_cast<std::size_t>(static_cast<int>(at) + dx + dy * kWidth);
                        const float next = -neg + cost[to] * (dx && dy ? 1.4142f : 1.f);
                        if (cost[to] > 0 && next < d[to]) {
                            d[to] = next;
                            open.emplace(-next, to);
                        }
                    }
                }
            }
        }
    }

    double distance(std::size_t goal, Vec2 p) const {
        if (std::abs(p.x) > 49 || std::abs(p.y) > 43) return kUnreachable;
        return distances[goal][cell(p)];
    }

    // At most four pickups, so compare every remaining order ending at the gate.
    double tour(unsigned mask, Vec2 p, std::size_t& first) const {
        first = kExit;
        if (!mask) return distance(kExit, p);
        double best = 1e4;
        for (std::size_t i = 0; i < kExit; ++i) {
            const unsigned bit = 1u << i;
            if (!(mask & bit)) continue;
            std::size_t next;
            const double length_m = distance(i, p) + tour(mask ^ bit, goals[i], next);
            if (length_m < best) {
                best = length_m;
                first = i;
            }
        }
        return best;
    }
};

unsigned remaining(const Simulation& sim) {
    unsigned mask = 0;
    for (std::size_t i = 0; i < sim.pickups().size(); ++i)
        if (!sim.pickups()[i].collected) mask |= 1u << i;
    return mask;
}

struct Move {
    std::size_t parent{};
    ControllerInput pad{};
    int frames{};
};

struct State {
    Simulation sim;
    AiInputShaper shaper{};
    ControllerAdapter adapter{};
    Move move{};

    bool drive(Move cmd) {
        const int floor = sim.state().floor_index;
        move = cmd;
        for (int frame = 0; frame < cmd.frames; ++frame) {
            const auto input = adapter.to_control_input(shaper.apply(cmd.pad));
            for (int t = 0; t < kAiControlSubsteps; ++t) {
                sim.step(input);
                const auto& score = sim.score();
                if (score.scraping || score.crashed || score.early_ramp_penalty) return false;
                if (sim.state().floor_index != floor) {
                    if (!score.gate_banked_this_tick || sim.state().floor_index != floor - 1) return false;
                    move.frames = frame + 1;
                    // Finish the controller frame before planning the next floor.
                    if (floor > 1) {
                        for (++t; t < kAiControlSubsteps; ++t) {
                            sim.step(input);
                            if (sim.score().scraping || sim.score().early_ramp_penalty) return false;
                        }
                    }
                    return true;
                }
            }
        }
        return true;
    }
};

struct Candidate {
    double priority{};
    std::size_t order{};
    Move move{};
    double congestion{};
    bool operator<(const Candidate& other) const {
        return priority == other.priority ? order < other.order : priority > other.priority;
    }
};

ControllerInput packet(double steer, double pedal) {
    ControllerInput pad{};
    pad.left_stick_x = static_cast<std::int16_t>(-steer * 32767);
    if (pedal > 0) pad.right_trigger = static_cast<std::int16_t>(pedal * 32767);
    else pad.left_trigger = static_cast<std::int16_t>(-pedal * 32767);
    return pad;
}

struct Search {
    int cruise_frames;
    double seconds_cost;
    int budget;
    bool agile = false;
};

bool solve_floor(State& start, const Routes& routes, Search search, std::vector<ControllerInput>& output,
                 const std::atomic_bool* cancel) {
    const int floor = start.sim.state().floor_index;
    std::priority_queue<Candidate> frontier;
    // Only keep full physics snapshots for expanded parents. Replaying a
    // chosen edge is much cheaper than retaining thousands of garage copies.
    std::deque<State> parents;
    std::unordered_set<std::size_t> closed;
    std::array<int, kCells> visits{};
    std::size_t order = 0;
    frontier.push({});
    while (!frontier.empty() && search.budget > 0) {
        if (cancel && cancel->load()) return false;
        auto choice = frontier.top();
        frontier.pop();
        State pose = choice.order ? parents[choice.move.parent] : start;
        if (choice.order && !pose.drive(choice.move)) continue;
        const auto& car = pose.sim.state();
        const double speed = length(car.vel);
        const auto angle = static_cast<std::size_t>(std::lround((car.yaw + 3.15) * 2));
        const auto velocity = static_cast<std::size_t>(std::lround(speed / 3));
        const auto key = ((remaining(pose.sim) * kCells + cell(car.pos * .48)) * 16 + angle) * 32 + velocity;
        if (closed.contains(key)) continue;
        // Deprioritize repeated attempts in one small neighbourhood. This
        // lets the frontier explore either side of a dead end.
        auto& seen = visits[cell(car.pos * .18)];
        if (seen > 8 && choice.congestion < seen * .9) {
            choice.priority += seen * .9 - choice.congestion;
            choice.congestion = seen * .9;
            frontier.push(choice);
            continue;
        }
        ++seen;
        --search.budget;
        closed.insert(key);
        parents.push_back(std::move(pose));
        const auto& parent = parents.back();
        const int frames = speed < 6 ? 24 : speed > 13 ? 14 : search.cruise_frames;
        for (double pedal : {1., .25, -.72}) {
            if ((speed < 5 && pedal < .5) || (speed > 16 && pedal > .5)) continue;
            const double fine = search.agile ? .34 : .32;
            const double medium = search.agile ? .62 : .6;
            for (double steer : {0., -fine, fine, -medium, medium, -1., 1.}) {
                if (speed < 8 && std::abs(steer) == fine) continue;
                State trial = parent;
                if (!trial.drive({parents.size() - 1, packet(steer, pedal), frames})) continue;
                const auto& c = trial.sim.state();
                const double v = length(c.vel);
                if (c.floor_index != floor) {
                    // Leave room and forward speed to steer out of the next gallery.
                    if (floor > 1 && (v < 7 || v > 14.5 ||
                                      std::abs(c.pos.x - routes.goals[kExit].x) > 1.75 ||
                                      std::abs(c.vel.x) > 2.5 || std::abs(c.yaw_rate) > .7)) continue;
                    const auto begin = output.size();
                    for (Move m = trial.move; m.frames; m = parents[m.parent].move)
                        output.insert(output.end(), static_cast<std::size_t>(m.frames), m.pad);
                    std::reverse(output.begin() + static_cast<std::ptrdiff_t>(begin), output.end());
                    trial.move = {};
                    start = std::move(trial);
                    return true;
                }
                const double slip = std::abs(body_slip_angle(c));
                if ((speed > 0 && v < (search.agile ? 2.9 : 2.)) || c.gear < 1 || slip > 1.1) continue;
                const unsigned mask = remaining(trial.sim);
                std::size_t goal;
                double cost = routes.tour(mask, c.pos, goal);
                if (c.ramp_index >= 0) {
                    cost = std::abs(c.pos.y - routes.exit_y) + 1.75 * std::abs(c.pos.x - routes.goals[kExit].x)
                           + std::abs(c.vel.x) + std::abs(c.yaw_rate) + std::max(0., v - 14) * 1.4 - 7;
                } else {
                    const double now = routes.distance(goal, c.pos);
                    if (now >= kUnreachable) continue;
                    const Vec2 forward = heading_vec(c.yaw + .22 * c.yaw_rate);
                    const double ahead = routes.distance(goal, c.pos + c.vel * .22 + forward * (1. + v * .16));
                    cost += 1.1 * (ahead >= kUnreachable ? 7. : ahead - now);
                }
                cost += (search.agile ? 1.1 : 2.) * std::abs(c.yaw_rate) + 1.5 * slip - .24 * std::min(v, 14.) +
                        .4 * std::max(0., v - 14) + .23 * frames / 15.;
                cost += static_cast<double>(trial.sim.ticks() - start.sim.ticks()) * Simulation::kDt *
                        search.seconds_cost + 18 * std::popcount(mask);
                frontier.push({cost, ++order, trial.move, 0.});
            }
        }
    }
    return false;
}
}  // namespace

bool DescentDriver::plan(const Simulation& start, const std::atomic_bool* cancel) {
    *this = {};
    if (!start.tower() || start.state().floor_index <= 0 || start.ticks() || start.state().manual) return false;
    State current{start};
    std::vector<ControllerInput> result;
    while (current.sim.state().floor_index > 0) {
        const auto& sim = current.sim;
        if (sim.pickups().size() != kFloorPickupCount || sim.state().ramp_index >= 0 ||
            sim.tower()->down_ramp_for_floor(sim.state().floor_index) < 0) return false;
        for (const auto& pk : sim.pickups()) {
            if (pk.collected || !is_finite(pk.pos) || std::abs(pk.pos.x) > kTowerHalfX ||
                std::abs(pk.pos.y) > kTowerHalfY) return false;
        }
        auto routes = std::make_unique<Routes>(current.sim);
        bool solved = false;
        // Try a faster line with more yaw first. If a tight passage
        // defeats that search, vary the action duration and allow slower
        // manoeuvres. All passes keep the same physics and contact limits.
        for (const auto search : {Search{17, 1.35, 420, true}, Search{18, .55, 1500},
                                  Search{16, 1.5, 2200}, Search{20, .8, 3500}}) {
            if (solve_floor(current, *routes, search, result, cancel)) {
                solved = true;
                break;
            }
        }
        if (!solved) return false;
    }
    commands_ = std::move(result);
    return true;
}

bool plan_floor_descent(const Simulation& start, const AiInputShaper& shaper,
                        std::vector<ControllerInput>& commands,
                        const std::atomic_bool* cancel,
                        int max_search_budget,
                        bool allow_down_ramp_start) {
    commands.clear();
    if (!start.tower() || start.state().floor_index <= 0 || start.state().manual) return false;
    if (start.score().crashed) return false;
    if (start.pickups().size() != kFloorPickupCount) return false;
    const int floor = start.state().floor_index;
    const int down_idx = start.tower()->down_ramp_for_floor(floor);
    if (down_idx < 0) return false;
    if (start.state().ramp_index >= 0) {
        if (!allow_down_ramp_start || start.state().ramp_index != down_idx) return false;
    }
    for (const auto& pk : start.pickups()) {
        if (pk.collected) continue;
        if (!is_finite(pk.pos) || std::abs(pk.pos.x) > kTowerHalfX ||
            std::abs(pk.pos.y) > kTowerHalfY) return false;
    }
    State current{start, shaper, {}, {}};
    auto routes = std::make_unique<Routes>(current.sim);
    const std::array<Search, 3> passes{{
        {17, 1.35, 420, true},
        {18, .55, 1100, false},
        {16, 1.5, 1600, false},
    }};
    for (Search search : passes) {
        if (max_search_budget > 0) search.budget = std::min(search.budget, max_search_budget);
        if (solve_floor(current, *routes, search, commands, cancel)) return true;
    }
    return false;
}

ControlInput DescentDriver::next_control() noexcept {
    if (!substep_) {
        if (exhausted()) return {};
        held_ = adapter_.to_control_input(shaper_.apply(commands_[frame_++]));
    }
    substep_ = (substep_ + 1) % kAiControlSubsteps;
    return held_;
}
}  // namespace drift
