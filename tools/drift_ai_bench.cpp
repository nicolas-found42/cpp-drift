// Headless, muted evaluator for the trained drift AI policy.
// Runs strictly through the legal 30 Hz 16-bit gamepad ControllerInput pipeline from genuine
// Simulation::reset() on every course (zero SDL, zero audio, zero window dependencies).
// Usage: drift_ai_bench [--seconds S] [--csv] [--baseline]
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "drift/drift_ai.hpp"

namespace {

using namespace drift;

// Simple legal-gamepad baseline driver (launches straight, initiates a left drift, and countersteers
// with proportional feedback toward a 32-degree slip angle) for before/after comparison.
AiEvalMetrics run_scripted_baseline(const Garage& garage, double duration_s) noexcept {
    Simulation sim(VehicleParams{}, garage);
    ControllerAdapter adapter{};
    AiEvalMetrics m{};

    const int total_ticks =
        std::max(1, static_cast<int>(std::llround(std::max(duration_s, 0.0) * Simulation::kHz)));
    int drift_ticks = 0;
    int clip_ticks = 0;
    int scrape_ticks = 0;
    double speed_sum = 0.0;
    double drift_beta_sum = 0.0;
    ControlInput held{};

    for (int t = 0; t < total_ticks; ++t) {
        if (t % kAiControlSubsteps == 0) {
            const CarState& st = sim.state();
            const double beta_deg = body_slip_angle(st) * (180.0 / kPi);
            const double spd = length(st.vel);
            ControllerInput pad{};
            pad.right_trigger = 32767;
            if (spd > 8.0 && std::abs(beta_deg) < 15.0) {
                // Initiate left drift with stick left (negative axis).
                pad.left_stick_x = -32767;
            } else if (spd > 4.5) {
                const double err = beta_deg - (-32.0);
                const double steer = std::clamp(0.06 * err - 0.20 * st.yaw_rate, -1.0, 1.0);
                pad.left_stick_x = static_cast<std::int16_t>(std::lround(-steer * 32767.0));
            }
            held = adapter.to_control_input(pad);
        } else {
            held.shift = 0;
        }

        const double prev_combo = sim.score().combo;
        sim.step(held);
        const DriftScore& sc = sim.score();
        const CarState& st = sim.state();
        speed_sum += length(st.vel);
        if (st.gear > m.max_gear) m.max_gear = st.gear;
        if (sc.multiplier > m.max_multiplier) m.max_multiplier = sc.multiplier;
        if (sc.combo > m.best_combo) m.best_combo = sc.combo;
        if (sc.best_combo > m.best_combo) m.best_combo = sc.best_combo;
        if (sc.drifting) {
            ++drift_ticks;
            drift_beta_sum += sc.angle_deg;
        }
        if (sc.near_pillar) ++clip_ticks;
        if (sc.scraping) ++scrape_ticks;
        if (prev_combo > 0.0 && sc.combo == 0.0 && sc.total <= m.banked_score + 1e-9) {
            ++m.impacts;
        } else if (prev_combo == 0.0 &&
                   sim.last_impact_impulse() >
                       sim.params().mass * garage.combo_crash_speed * 0.5) {
            ++m.impacts;
        }
        m.banked_score = sc.total;
    }

    const DriftScore& final_sc = sim.score();
    m.banked_score = final_sc.total;
    m.final_combo = final_sc.combo;
    m.total_score = final_sc.total + final_sc.combo;
    m.best_combo = std::max({m.best_combo, final_sc.best_combo, final_sc.combo});
    const double actual_s = static_cast<double>(total_ticks) * Simulation::kDt;
    m.points_per_second = (actual_s > 0.0) ? (m.total_score / actual_s) : 0.0;
    m.drift_fraction = static_cast<double>(drift_ticks) / static_cast<double>(total_ticks);
    m.clip_fraction = static_cast<double>(clip_ticks) / static_cast<double>(total_ticks);
    m.scrape_fraction = static_cast<double>(scrape_ticks) / static_cast<double>(total_ticks);
    m.mean_speed_ms = speed_sum / static_cast<double>(total_ticks);
    m.mean_beta_deg = (drift_ticks > 0) ? (drift_beta_sum / static_cast<double>(drift_ticks)) : 0.0;
    return m;
}

double measure_inference_us(const PolicyWeights& w) noexcept {
    Simulation sim(VehicleParams{}, make_tokyo_garage());
    DriftAiDriver drv(w);
    constexpr int kIters = 10'000;
    const auto t0 = std::chrono::steady_clock::now();
    volatile std::int16_t sink = 0;
    for (int i = 0; i < kIters; ++i) {
        const ControllerInput pad = drv.sample_controller(sim);
        sink = pad.left_stick_x;
    }
    (void)sink;
    const double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return us / static_cast<double>(kIters);
}

}  // namespace

int main(int argc, char** argv) {
    double seconds = 60.0;
    bool csv = false;
    bool show_baseline = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--csv") {
            csv = true;
        } else if (a == "--baseline") {
            show_baseline = true;
        } else if (a == "--seconds" && i + 1 < argc) {
            seconds = std::atof(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: %s [--seconds S] [--csv] [--baseline]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "usage: %s [--seconds S] [--csv] [--baseline]\n", argv[0]);
            return 2;
        }
    }
    if (!(seconds > 0.0) || !std::isfinite(seconds)) {
        std::fprintf(stderr, "--seconds must be positive\n");
        return 2;
    }

    const PolicyWeights& policy = pretrained_drift_policy();
    const auto n_levels = static_cast<std::size_t>(Level::Count);

    if (csv) {
        std::printf("policy,course,seconds,score,points_per_s,max_mult,drift_pct,clip_pct,"
                    "mean_kmh,mean_beta_deg,impacts,shifts,max_gear\n");
    } else {
        const double infer_us = measure_inference_us(policy);
        std::printf("RX-7 Drift AI Headless Benchmark (%.0fs, 30 Hz 16-bit gamepad, %zu params, "
                    "%.2f us/decision)\n\n",
                    seconds, kAiParamCount, infer_us);
        std::printf("%-14s %9s %7s %5s %5s %5s %6s %6s %4s %4s\n", "COURSE", "SCORE", "PTS/S",
                    "MULT", "DRIFT", "CLIP", "KM/H", "BETA", "IMP", "GEAR");
    }

    double sum_pps = 0.0;
    int total_impacts = 0;
    for (std::size_t i = 0; i < n_levels; ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics m = evaluate_policy_headless(policy, make_garage(lv), seconds);
        sum_pps += m.points_per_second;
        total_impacts += m.impacts;
        if (csv) {
            std::printf("trained,%s,%.1f,%.1f,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d\n",
                        level_name(lv), seconds, m.total_score, m.points_per_second,
                        m.max_multiplier, m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                        m.mean_speed_ms * 3.6, m.mean_beta_deg, m.impacts, m.shifts, m.max_gear);
        } else {
            std::printf("%-14s %9.0f %7.1f %4.1fx %4.0f%% %4.0f%% %6.1f %5.1f° %4d %4d\n",
                        level_name(lv), m.total_score, m.points_per_second, m.max_multiplier,
                        m.drift_fraction * 100.0, m.clip_fraction * 100.0, m.mean_speed_ms * 3.6,
                        m.mean_beta_deg, m.impacts, m.max_gear);
        }
    }
    if (!csv) {
        std::printf("--------------------------------------------------------------------------\n");
        std::printf("%-14s %9.0f %7.1f   total impacts: %d\n", "7-COURSE MEAN",
                    sum_pps / static_cast<double>(n_levels) * seconds,
                    sum_pps / static_cast<double>(n_levels), total_impacts);
    }

    if (show_baseline) {
        if (!csv) {
            std::printf("\nScripted proportional-countersteer baseline (same 30 Hz gamepad):\n");
            std::printf("%-14s %9s %7s %5s %5s %5s %6s %6s %4s %4s\n", "COURSE", "SCORE", "PTS/S",
                        "MULT", "DRIFT", "CLIP", "KM/H", "BETA", "IMP", "GEAR");
        }
        double base_pps = 0.0;
        int base_imp = 0;
        for (std::size_t i = 0; i < n_levels; ++i) {
            const Level lv = static_cast<Level>(i);
            const AiEvalMetrics m = run_scripted_baseline(make_garage(lv), seconds);
            base_pps += m.points_per_second;
            base_imp += m.impacts;
            if (csv) {
                std::printf("baseline,%s,%.1f,%.1f,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d\n",
                            level_name(lv), seconds, m.total_score, m.points_per_second,
                            m.max_multiplier, m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                            m.mean_speed_ms * 3.6, m.mean_beta_deg, m.impacts, m.shifts,
                            m.max_gear);
            } else {
                std::printf("%-14s %9.0f %7.1f %4.1fx %4.0f%% %4.0f%% %6.1f %5.1f° %4d %4d\n",
                            level_name(lv), m.total_score, m.points_per_second, m.max_multiplier,
                            m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                            m.mean_speed_ms * 3.6, m.mean_beta_deg, m.impacts, m.max_gear);
            }
        }
        if (!csv) {
            std::printf("--------------------------------------------------------------------------\n");
            std::printf("%-14s %9.0f %7.1f   total impacts: %d\n", "BASELINE MEAN",
                        base_pps / static_cast<double>(n_levels) * seconds,
                        base_pps / static_cast<double>(n_levels), base_imp);
        }
    }
    return 0;
}
