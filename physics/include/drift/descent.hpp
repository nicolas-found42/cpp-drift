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
    ControlInput next_control() noexcept;

private:
    std::vector<ControllerInput> commands_;
    AiInputShaper shaper_{};
    ControllerAdapter adapter_{};
    ControlInput held_{};
    std::size_t frame_{};
    int substep_{};
};

}  // namespace drift
