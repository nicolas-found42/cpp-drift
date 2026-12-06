// Deterministic handling benchmark over the production 240 Hz simulation.
#include "handling_scenarios.hpp"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using namespace benchmark;
namespace fs = std::filesystem;

struct Options {
    fs::path directory;
    std::string_view split{"all"};
    Tuning tuning;
    std::set<unsigned> trace_ids;
    unsigned trace_hz{240};
    bool trace_all{false};
};

void usage(std::ostream& out) {
    out << "usage: handling_bench --out DIR [--split all|tuning|holdout]\n"
           "       [--trace CASE_ID|all] [--trace-hz HZ]\n"
           "       [--countersteer-assist 0..1] [--steer-rate 0.1..15]\n"
           "Trace rate must divide 240. Repeat --trace to record several cases.\n";
}

unsigned parse_unsigned(std::string_view value) {
    unsigned number = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (error != std::errc{} || end != value.data() + value.size()) {
        throw std::invalid_argument("expected an unsigned integer, got " + std::string(value));
    }
    return number;
}

double parse_tuning(std::string_view value, double lo, double hi) {
    std::size_t length = 0;
    const double number = std::stod(std::string(value), &length);
    if (length != value.size() || !std::isfinite(number) || number < lo || number > hi) {
        throw std::invalid_argument("tuning value is out of range: " + std::string(value));
    }
    return number;
}

Options parse(int argc, char* const argv[]) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (++i >= argc || std::string_view(argv[i]).starts_with("--")) {
            throw std::invalid_argument("missing value for " + std::string(key));
        }
        const std::string_view value = argv[i];
        if (key == "--out" && options.directory.empty() && !value.empty()) {
            options.directory = value;
        } else if (key == "--split" && (value == "all" || value == "tuning" || value == "holdout")) {
            options.split = value;
        } else if (key == "--trace") {
            if (value == "all") options.trace_all = true;
            else options.trace_ids.insert(parse_unsigned(value));
        } else if (key == "--trace-hz") {
            options.trace_hz = parse_unsigned(value);
            if (options.trace_hz == 0 || Simulation::kHz % options.trace_hz != 0) {
                throw std::invalid_argument("--trace-hz must divide 240");
            }
        } else if (key == "--countersteer-assist" && !options.tuning.countersteer_assist) {
            options.tuning.countersteer_assist = parse_tuning(value, 0.0, 1.0);
        } else if (key == "--steer-rate" && !options.tuning.steer_rate) {
            options.tuning.steer_rate = parse_tuning(value, 0.1, 15.0);
        } else {
            throw std::invalid_argument("invalid or repeated option: " + std::string(key));
        }
    }
    if (options.directory.empty()) throw std::invalid_argument("--out is required");
    return options;
}

struct Sense {
    double speed{};
    double beta{};
    Vec2 route{};
    double forward{};
};

Sense sense(const Case& spec, const CarState& car) {
    return {length(car.vel) * 3.6, scen::deg(body_slip_angle(car)),
            rotate(car.pos - spec.start, -spec.yaw_deg * kPi / 180.0),
            local_velocity(car).x};
}

std::array<double, kWheelCount> surface_grips(const Simulation& sim) {
    std::array<double, kWheelCount> output{};
    const auto& c = sim.state();
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = surface_grip_at(sim.garage(), c.pos + rotate(sim.params().wheel_offset(i), c.yaw));
    }
    return output;
}

struct Clearance {
    double pillar;
    double wall;
};

Clearance clearance(const Simulation& sim) {
    const auto box = sim.car_box(sim.state());
    double margin = std::numeric_limits<double>::infinity();
    for (const auto& wall : sim.garage().walls) {
        for (Vec2 p : box.corners()) margin = std::min(margin, dot(wall.normal, p) - wall.offset);
    }
    return {pillar_clearance(sim.garage(), box), margin};
}

struct Metrics {
    double initial_speed{};
    double peak_speed{};
    double exit_speed{};
    double peak_beta{};
    double exit_beta{};
    double peak_yaw_rate{};
    double net_yaw{};
    double yaw_travel{};
    double distance{};
    double progress{};
    double initial_recovery_speed{};
    double peak_impulse{};
    double min_clearance{std::numeric_limits<double>::infinity()};
    double start_rpm{};
    double kick_rise{};
    double min_grip{1.0};
    double max_grip{0.0};
    double path_squared_error{};
    double path_peak_error{};
    double reverse_distance{};
    double banked{};
    std::optional<double> stop_time;
    std::optional<double> stop_distance;
    std::optional<double> recovery_start;
    std::optional<double> recovery_time;
    std::optional<double> recovery_speed;
    std::optional<double> first_contact;
    unsigned contacts{};
    unsigned spins{};
    unsigned spin_ticks{};
    unsigned path_samples{};
    unsigned held_drift_ticks{};
    unsigned second_drift_ticks{};
    unsigned clean_recovery_ticks{};
    unsigned steer_saturation_ticks{};
    unsigned road_wheel_limit_ticks{};
    unsigned samples{};
    int links{};
    bool left_course{false};
    bool saw_reverse{false};
    bool forward_after_reverse{false};
};

void observe(Metrics& m, const Case& spec, const Simulation& sim, const Step& step, const Sense& v,
             const ControlInput& applied, const Clearance& margins,
             const std::array<double, kWheelCount>& grips, unsigned tick) {
    const auto& car = sim.state();
    const auto& score = sim.score();
    const std::string_view phase = step.phase;
    const double time = static_cast<double>(tick) * Simulation::kDt;
    const double abs_beta = std::abs(v.beta);
    const double abs_yaw_rate = std::abs(scen::deg(car.yaw_rate));
    if (tick == 0) {
        m.initial_speed = v.speed;
        m.start_rpm = car.engine_rpm;
    } else {
        m.distance += length(car.pos - sim.previous().pos);
        const double yaw_delta = scen::deg(wrap_angle(car.yaw - sim.previous().yaw));
        m.net_yaw += yaw_delta;
        m.yaw_travel += std::abs(yaw_delta);
    }
    m.progress = std::max(m.progress, v.route.x);
    if (std::abs(applied.steer) >= 0.98) ++m.steer_saturation_ticks;
    if (std::abs(car.steer_angle) >= 0.95 * sim.params().max_steer) ++m.road_wheel_limit_ticks;
    m.peak_speed = std::max(m.peak_speed, v.speed);
    m.exit_speed = v.speed;
    m.exit_beta = abs_beta;
    m.peak_yaw_rate = std::max(m.peak_yaw_rate, abs_yaw_rate);
    m.peak_impulse = std::max(m.peak_impulse, sim.last_impact_impulse());
    m.min_clearance = std::min({m.min_clearance, margins.pillar, margins.wall});
    m.left_course |= margins.wall < -0.02;
    if (score.scraping) {
        if (!m.first_contact) m.first_contact = time;
        ++m.contacts;
    }

    const bool moving_forward = v.speed >= 8.0 && car.gear > 0;
    if (moving_forward) m.peak_beta = std::max(m.peak_beta, abs_beta);
    if (moving_forward && abs_beta >= 90.0) {
        if (++m.spin_ticks == 24) ++m.spins;
    } else {
        m.spin_ticks = 0;
    }

    if (std::isfinite(step.reference)) {
        const double error = std::abs(v.route.y - step.reference);
        m.path_squared_error += error * error;
        m.path_peak_error = std::max(m.path_peak_error, error);
        ++m.path_samples;
    }
    if (spec.action == Action::Stop && v.speed < 0.9 && !m.stop_time) {
        m.stop_time = time;
        m.stop_distance = m.distance;
    }
    if (phase == "recover" && !m.recovery_start) m.recovery_start = time;
    if (m.recovery_start && !m.recovery_time) {
        if (abs_beta < 10.0 && abs_yaw_rate < 43.0 && v.speed > 10.0) {
            // Require 100 ms of continuous alignment before accepting the first crossing.
            if (m.clean_recovery_ticks == 0) m.initial_recovery_speed = v.speed;
            if (++m.clean_recovery_ticks == 24) {
                m.recovery_time = time - 23.0 * Simulation::kDt - *m.recovery_start;
                m.recovery_speed = m.initial_recovery_speed;
            }
        } else {
            m.clean_recovery_ticks = 0;
        }
    }
    if (car.gear == -1) {
        m.saw_reverse = true;
        m.reverse_distance += std::max(0.0, -v.forward) * Simulation::kDt;
    } else if (m.saw_reverse && v.forward > 0.30) {
        m.forward_after_reverse = true;
    }
    if (tick <= 64) m.kick_rise = std::max(m.kick_rise, car.engine_rpm - m.start_rpm);
    const auto [min_grip, max_grip] = std::ranges::minmax(grips);
    m.min_grip = std::min(m.min_grip, min_grip);
    m.max_grip = std::max(m.max_grip, max_grip);
    const double signed_beta = spec.amount * v.beta;
    if (phase == "hold" && score.drifting && signed_beta < -12.0 && signed_beta > -65.0) ++m.held_drift_ticks;
    if (phase == "second-drift" && score.drifting && signed_beta > 12.0 && signed_beta < 65.0) {
        ++m.second_drift_ticks;
    }
    m.links = std::max(m.links, score.links);
    m.banked = score.total;
    ++m.samples;
}

void trace_row(std::ostream& out, const Scenario& test, const Simulation& sim, const Step& step,
               const ControlInput& applied, const Sense& v, const Clearance& margins,
               const std::array<double, kWheelCount>& grips, unsigned tick) {
    const auto& c = sim.state();
    const auto& score = sim.score();
    out << test.id << ',' << tick << ',' << static_cast<double>(tick) * Simulation::kDt << ','
        << step.phase << ',' << c.pos.x << ',' << c.pos.y << ',' << v.route.x << ',' << v.route.y << ',';
    if (std::isfinite(step.reference)) out << step.reference;
    out << ',' << v.speed << ',' << scen::deg(c.yaw) << ',' << v.beta << ',' << scen::deg(c.yaw_rate)
        << ',' << step.input.steer << ',' << applied.steer << ',' << scen::deg(c.steer_angle)
        << ',' << step.input.throttle << ',' << applied.throttle << ',' << c.throttle
        << ',' << applied.brake << ',' << c.brake << ',' << c.handbrake
        << ',' << applied.clutch << ',' << c.clutch_engage << ',' << c.engine_rpm << ',' << c.gear
        << ',' << c.boost << ',' << c.accel_long / kGravity << ',' << c.inst_accel_lat / kGravity
        << ',' << c.diff_lock_nm << ',' << score.combo << ',' << score.total << ',' << score.links
        << ',' << score.scraping << ',' << sim.last_impact_impulse() << ',' << margins.pillar << ',' << margins.wall;
    for (double x : grips) out << ',' << x;
    for (double x : c.load) out << ',' << x;
    for (double x : c.utilization) out << ',' << x;
    for (double x : c.slip_angle) out << ',' << scen::deg(x);
    out << '\n';
}

Metrics run(const Scenario& test, const Options& options, std::ostream* trace) {
    auto sim = scenario(test, options.tuning);
    if (!is_clear(sim.garage(), sim.car_box(sim.state()))) {
        throw std::runtime_error("case starts in contact: " + std::to_string(test.id));
    }
    Driver driver(test.spec);
    std::vector<ControlInput> delay(test.response_delay_ticks);
    unsigned slot = 0;
    const auto ticks = static_cast<unsigned>(std::llround(test.spec.duration * Simulation::kHz));
    const unsigned stride = Simulation::kHz / options.trace_hz;
    Metrics result;
    for (unsigned tick = 0; tick <= ticks; ++tick) {
        const auto& car = sim.state();
        if (!is_finite(car.pos) || !is_finite(car.vel) || !is_finite(car.yaw)
            || !is_finite(car.yaw_rate) || !is_finite(car.engine_rpm)) {
            throw std::runtime_error("nonfinite vehicle state in case " + std::to_string(test.id)
                                     + " at tick " + std::to_string(tick));
        }
        auto step = driver(car, static_cast<int>(tick));
        step.input.steer = std::clamp(step.input.steer * test.steering_scale, -1.0, 1.0);
        step.input.brake = std::clamp(step.input.brake * test.brake_scale, 0.0, 1.0);
        ControlInput applied = step.input;
        if (!delay.empty()) {
            std::swap(delay[slot], applied);
            slot = (slot + 1) % test.response_delay_ticks;
        }
        const auto v = sense(test.spec, car);
        const auto margins = clearance(sim);
        const auto grips = surface_grips(sim);
        observe(result, test.spec, sim, step, v, applied, margins, grips, tick);
        if (trace != nullptr && (tick % stride == 0 || tick == ticks)) {
            trace_row(*trace, test, sim, step, applied, v, margins, grips, tick);
        }
        if (tick < ticks) sim.step(applied);
    }
    return result;
}

void optional(std::ostream& out, const std::optional<double>& value) {
    if (value) out << *value;
    out << ',';
}

void summary_row(std::ostream& out, const Scenario& test, const Metrics& m, const Options& options) {
    const auto& c = test.spec;
    out << "1," << test.id << ',' << test.anchor << ',' << test.variation << ',' << split_name(test.split) << ','
        << level_name(c.level) << ',' << std::quoted(c.title) << ',' << action_name(c.action) << ','
        << c.start.x << ',' << c.start.y << ',' << c.yaw_deg << ',' << test.heading_error_deg << ','
        << c.duration << ',' << c.speed_kmh << ',' << c.pace_kmh << ',' << c.amount << ',' << c.approach_scale
        << ',' << test.steering_scale << ',' << test.brake_scale << ',' << test.response_delay_ticks
        << ',' << c.stability << ',' << diff_name(c.diff) << ',';
    optional(out, options.tuning.countersteer_assist);
    optional(out, options.tuning.steer_rate);
    out << m.samples << ',' << m.initial_speed << ',' << m.peak_speed << ',' << m.exit_speed << ','
        << m.peak_beta << ',' << m.exit_beta << ',' << m.peak_yaw_rate << ',' << m.net_yaw
        << ',' << m.yaw_travel << ',' << m.distance << ',' << m.progress << ',' << m.contacts << ',' << m.spins
        << ',' << m.left_course << ',' << m.peak_impulse << ',' << m.min_clearance << ',';
    optional(out, m.first_contact);
    optional(out, m.stop_time);
    optional(out, m.stop_distance);
    optional(out, m.recovery_time);
    optional(out, m.recovery_speed);
    const auto rms = m.path_samples > 0
        ? std::optional<double>(std::sqrt(m.path_squared_error / m.path_samples)) : std::nullopt;
    optional(out, rms);
    out << m.path_peak_error << ',' << m.held_drift_ticks * Simulation::kDt << ','
        << m.second_drift_ticks * Simulation::kDt << ',' << m.links << ',' << m.banked
        << ',' << m.reverse_distance << ',' << m.forward_after_reverse << ',' << m.kick_rise
        << ',' << m.max_grip - m.min_grip << ',' << m.steer_saturation_ticks * Simulation::kDt
        << ',' << m.road_wheel_limit_ticks * Simulation::kDt << '\n';
}

bool included(const Scenario& test, std::string_view split) {
    if (split == "all") return true;
    if (split == "holdout") return test.split == Split::Holdout;
    return test.split != Split::Holdout;
}

std::ofstream output_file(const fs::path& path) {
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(8);
    if (!out) throw std::runtime_error("cannot create " + path.string());
    return out;
}

class OutputReservation {
public:
    explicit OutputReservation(const fs::path& directory) : lock(directory / ".handling-in-progress") {
        fs::create_directories(directory);
        if (!fs::create_directory(lock)) {
            throw std::runtime_error("another run reserved the output directory; use a fresh directory");
        }
    }

    ~OutputReservation() {
        std::error_code error;
        fs::remove(lock, error);
    }

    OutputReservation(const OutputReservation&) = delete;
    OutputReservation& operator=(const OutputReservation&) = delete;

private:
    fs::path lock;
};

int execute(const Options& options) {
    const auto tests = matrix();
    if (tests.size() != matrix_size) throw std::runtime_error("incorrect benchmark size");
    for (unsigned id : options.trace_ids) {
        if (id == 0 || id > tests.size() || !included(tests[id - 1], options.split)) {
            throw std::invalid_argument("trace case outside selected split: " + std::to_string(id));
        }
    }

    const OutputReservation reservation(options.directory);
    const auto summary = options.directory / "summary.csv";
    const auto partial = options.directory / "summary.partial.csv";
    const auto trace_path = options.directory / "trace.csv";
    if (fs::exists(summary) || fs::exists(partial) || fs::exists(trace_path)) {
        throw std::runtime_error("use a fresh output directory to preserve previous results");
    }

    auto results = output_file(partial);
    results << "version,id,anchor,variation,split,course,title,maneuver,x_m,y_m,nominal_heading_deg,"
               "heading_error_deg,duration_s,seed_speed_kmh,pace_kmh,parameter,approach_scale,"
               "steering_scale,brake_scale,response_delay_ticks,arcade_assist,differential,"
               "tuned_countersteer_assist,tuned_steer_rate,samples,initial_speed_kmh,peak_speed_kmh,exit_speed_kmh,"
               "peak_slip_deg,exit_slip_deg,peak_yaw_deg_s,net_yaw_deg,yaw_travel_deg,distance_m,progress_m,"
               "contact_ticks,spins,left_course,peak_impulse_ns,min_clearance_m,first_contact_s,stop_time_s,"
               "stop_distance_m,recovery_time_s,recovery_speed_kmh,path_rms_m,path_peak_m,hold_drift_s,"
               "second_drift_s,links,banked,reverse_distance_m,forward_after_reverse,kick_rpm_rise,surface_grip_span,steer_saturation_s,road_wheel_limit_s\n";
    std::ofstream trace;
    if (options.trace_all || !options.trace_ids.empty()) {
        trace = output_file(trace_path);
        trace << "id,tick,time_s,phase,x_m,y_m,route_x_m,route_y_m,target_y_m,speed_kmh,heading_deg,slip_deg,"
                 "yaw_rate_deg_s,requested_steer,applied_steer,road_wheel_deg,requested_throttle,applied_throttle,"
                 "throttle,applied_brake,brake,handbrake,applied_clutch,clutch_engage,rpm,gear,boost,long_g,lat_g,"
                 "diff_nm,combo,banked,links,contact,impulse_ns,pillar_margin_m,wall_margin_m,"
                 "surface_fl,surface_fr,surface_rl,surface_rr,load_fl_n,load_fr_n,load_rl_n,load_rr_n,"
                 "grip_fl,grip_fr,grip_rl,grip_rr,slip_fl_deg,slip_fr_deg,slip_rl_deg,slip_rr_deg\n";
    }
    unsigned count = 0;
    std::uint64_t samples = 0;
    for (const auto& test : tests) {
        if (!included(test, options.split)) continue;
        const bool traced = options.trace_all || options.trace_ids.contains(test.id);
        const auto metrics = run(test, options, traced ? &trace : nullptr);
        summary_row(results, test, metrics, options);
        samples += metrics.samples;
        ++count;
        if (count % 50 == 0) std::cerr << count << " cases completed\n";
    }
    if (trace.is_open()) {
        trace.close();
        if (!trace) throw std::runtime_error("failed writing trace.csv");
    }
    results.close();
    if (!results) throw std::runtime_error("failed writing summary CSV");
    fs::rename(partial, summary);
    std::cout << count << " cases, " << samples << " physics samples at " << Simulation::kHz << " Hz\n";
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    try {
        return execute(parse(argc, argv));
    } catch (const std::invalid_argument& error) {
        std::cerr << "handling_bench: " << error.what() << '\n';
        usage(std::cerr);
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "handling_bench: " << error.what() << '\n';
        return 1;
    }
}
