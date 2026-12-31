#pragma once

#include "drift/drift_ai.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace drift::validation {

// Layouts 0..63 belong to the simulator. Reserve the next three for
// checkpoint selection. The odd stride is the simulator's full-period stride.
inline constexpr std::uint64_t layout_seed(std::uint64_t seed, unsigned index) noexcept {
    return seed + 0x9e3779b97f4a7c15ULL * index;
}

inline constexpr unsigned kSelectionTowers = 3;
inline constexpr std::array<std::uint64_t, 3> kDescentSeeds{93001, 93002, 93003};

inline constexpr bool reserved(std::uint64_t seed) noexcept {
    return std::find(kDescentSeeds.begin(), kDescentSeeds.end(), seed) != kDescentSeeds.end();
}

inline double driving_score(const AiEvalMetrics& m) noexcept {
    const double moving = 1.0 - m.stationary_fraction;
    const double activity = std::clamp(m.mean_speed_ms * 3.6 / 14.0, 0.0, 1.0);
    const double penalty = 1.0 + 0.55 * m.impacts + 1.5 * m.circle_fraction +
                           4.0 * m.zigzag_fraction + 0.40 * m.rapid_flips;
    // A recovery removes a penalty, never earns points for causing a crash.
    const double stranded = m.recovery_attempts > 0
        ? 12.0 * (1.0 - static_cast<double>(m.recoveries) / m.recovery_attempts) : 0.0;
    return m.points_per_second * activity * moving / penalty + 8.0 * m.drift_fraction +
           35.0 * m.floors_cleared + 25.0 * m.banked_descents - 18.0 * m.early_ramp_entries -
           25.0 * m.stationary_fraction - stranded - 6.0 * m.steer_rms_dt;
}

struct Score {
    double sum{};
    double worst{};
    int count{};
    int banks{};
    int descents{};
    int early{};
    int recoveries{};
    int attempts{};
    double stationary{};
    void add(const AiEvalMetrics& m) noexcept {
        const double value = driving_score(m);
        if (!count || value < worst) worst = value;
        sum += value;
        ++count;
        banks += m.floors_cleared;
        descents += m.banked_descents;
        early += m.early_ramp_entries;
        attempts += m.recovery_attempts;
        recoveries += m.recoveries;
        stationary += m.stationary_fraction;
    }
    double metric() const noexcept { return count ? 0.75 * sum / count + 0.25 * worst : 0.0; }
};

inline bool verify_descent(const PolicyWeights& weights, const DriverSetup& setup) {
    unsigned passed = 0;
    for (const auto seed : kDescentSeeds) {
        const Garage roof = make_garage(level_for_floor_index(ParkingTower::kFloorCount - 1),
                                        make_run_tower(seed));
        const auto m = evaluate_policy_headless(weights, roof, 180.0, VehicleParams{}, setup);
        if (m.completed_descent) ++passed;
        std::printf("Roof to B2 seed=%llu pickups=%d banked_down=%d early=%d stationary=%.1f%% "
                    "recoveries=%d/%d %s\n", static_cast<unsigned long long>(seed),
                    m.pickups_collected, m.banked_descents, m.early_ramp_entries,
                    100.0 * m.stationary_fraction, m.recoveries, m.recovery_attempts,
                    m.completed_descent ? "PASS" : "FAIL");
    }
    std::printf("Descent acceptance: %u/%zu complete\n", passed, kDescentSeeds.size());
    return passed == kDescentSeeds.size();
}

// Keep scratch exports available. Guard the game source before opening it
// for truncation, including when an existing file is addressed via a symlink.
inline bool is_bundled_driver(const std::filesystem::path& path) {
    if (path.empty()) return false;
    std::error_code error;
    const auto resolved = std::filesystem::weakly_canonical(path, error);
    const auto bundled = std::filesystem::path(__FILE__).parent_path().parent_path() /
                         "physics" / "src" / "drift_ai_weights.cpp";
    std::error_code equivalent_error;
    return std::filesystem::equivalent(path, bundled, equivalent_error) ||
           path.filename() == "drift_ai_weights.cpp" ||
           (!error && resolved.filename() == "drift_ai_weights.cpp");
}

}  // namespace drift::validation
