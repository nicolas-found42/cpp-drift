// drift/timestep.hpp — exact-integer fixed-timestep accumulator.
#pragma once

#include <cstdint>

namespace drift {

/// Fixed-step accumulator using exact integer arithmetic (units of ns * hz), so a 60 Hz and a
/// 120 Hz display both produce exactly `hz` steps per simulated second with no float drift.
/// Frame deltas are clamped (anti spiral-of-death) and the per-frame step count is capped.
class FixedStepClock {
public:
    explicit FixedStepClock(std::uint32_t hz = 240,
                            std::uint64_t max_frame_ns = 100'000'000,  // 100 ms
                            std::uint32_t max_steps_per_frame = 24) noexcept;

    /// Feed a measured frame delta; returns the number of fixed steps to simulate now.
    std::uint32_t advance(std::uint64_t frame_ns) noexcept;

    /// Interpolation factor in [0, 1) between previous and current physics state.
    double alpha() const noexcept;

    double step_seconds() const noexcept { return 1.0 / static_cast<double>(hz_); }
    std::uint32_t hz() const noexcept { return hz_; }
    bool last_frame_clamped() const noexcept { return clamped_; }
    std::uint64_t total_steps() const noexcept { return total_steps_; }
    void reset() noexcept;

private:
    static constexpr std::uint64_t kNsPerSecond = 1'000'000'000ULL;
    std::uint32_t hz_;
    std::uint64_t max_frame_ns_;
    std::uint32_t max_steps_;
    std::uint64_t accumulator_{0};  ///< ns * hz; one step == kNsPerSecond
    std::uint64_t total_steps_{0};
    bool clamped_{false};
};

}  // namespace drift
