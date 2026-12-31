#pragma once

#include <atomic>
#include <vector>

#include "drift/drift_ai.hpp"

namespace drift {

// Map-assisted driver. Separate from the camera-only neural policy and
// its promotion tests. Planning never modifies the live simulation.
class DescentDriver {
public:
    // From a fresh tower spawn, plan one legal 30 Hz stick/trigger stream.
    // A failed or cancelled search never returns a partial drive.
    bool plan(const Simulation& start, const std::atomic_bool* cancel = nullptr);
    bool exhausted() const noexcept { return frame_ == commands_.size() && substep_ == 0; }
    const std::vector<ControllerInput>& commands() const noexcept { return commands_; }
    ControlInput next_control() noexcept;

private:
    std::vector<ControllerInput> commands_;
    AiInputShaper shaper_{};
    ControllerAdapter adapter_{};
    ControlInput held_{};
    std::size_t frame_{};
    int substep_{};
};

// Plan a single-floor legal 30 Hz raw command stream from an arbitrary mid-run
// state (position, velocity, remaining pickups, shaper state) until the next
// earned downhill gate transition. Used for interactive DAgger labeling.
// Never modifies `start`.
bool plan_floor_descent(const Simulation& start, const AiInputShaper& shaper,
                        std::vector<ControllerInput>& commands,
                        const std::atomic_bool* cancel = nullptr,
                        int max_search_budget = 0,
                        bool allow_down_ramp_start = false);

}  // namespace drift
