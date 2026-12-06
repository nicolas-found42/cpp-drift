#include "drift/timestep.hpp"

#include <algorithm>

namespace drift {

FixedStepClock::FixedStepClock(std::uint32_t hz, std::uint64_t max_frame_ns,
                               std::uint32_t max_steps_per_frame) noexcept
    : hz_(std::max<std::uint32_t>(hz, 1)),
      max_frame_ns_(std::max<std::uint64_t>(max_frame_ns, 1)),
      max_steps_(std::max<std::uint32_t>(max_steps_per_frame, 1)) {}

std::uint32_t FixedStepClock::advance(std::uint64_t frame_ns) noexcept {
    clamped_ = frame_ns > max_frame_ns_;
    const std::uint64_t dt = std::min(frame_ns, max_frame_ns_);
    accumulator_ += dt * hz_;
    std::uint32_t steps = 0;
    while (accumulator_ >= kNsPerSecond && steps < max_steps_) {
        accumulator_ -= kNsPerSecond;
        ++steps;
    }
    if (accumulator_ >= kNsPerSecond) {
        // Could not catch up within the cap: drop the backlog instead of stalling next frame.
        accumulator_ %= kNsPerSecond;
        clamped_ = true;
    }
    total_steps_ += steps;
    return steps;
}

double FixedStepClock::alpha() const noexcept {
    return static_cast<double>(accumulator_) / static_cast<double>(kNsPerSecond);
}

void FixedStepClock::reset() noexcept {
    accumulator_ = 0;
    total_steps_ = 0;
    clamped_ = false;
}

}  // namespace drift
