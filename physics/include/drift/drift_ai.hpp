// drift/drift_ai.hpp — closed-loop neural drift policy constrained to legal gamepad controls.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "drift/simulation.hpp"

namespace drift {

/// Raw SDL2-equivalent game controller packet matching the exact controls wired in game/main.cpp:
/// left stick X (16-bit signed), right/left triggers (16-bit non-negative), A handbrake, X clutch,
/// and edge-triggered LB/RB manual shift buttons.
struct ControllerInput {
    std::int16_t left_stick_x{0};   ///< -32767 (left) .. +32767 (right), 12% deadzone
    std::int16_t right_trigger{0};  ///< 0 .. 32767, 5% deadzone (throttle)
    std::int16_t left_trigger{0};   ///< 0 .. 32767, 5% deadzone (brake)
    bool button_a{false};           ///< handbrake
    bool button_x{false};           ///< clutch
    bool button_lb{false};          ///< shift down (rising-edge triggered)
    bool button_rb{false};          ///< shift up (rising-edge triggered)

    bool operator==(const ControllerInput&) const noexcept = default;
};

/// Translates raw ControllerInput packets into drift::ControlInput using the exact deadzone,
/// axis mapping, and rising-edge button semantics of game/main.cpp::sample_input().
struct ControllerAdapter {
    static constexpr float kStickDeadzone = 0.12f;
    static constexpr float kTriggerDeadzone = 0.05f;

    bool prev_lb{false};
    bool prev_rb{false};

    void reset() noexcept {
        prev_lb = false;
        prev_rb = false;
    }

    /// Converts one controller frame into a ControlInput. Edge-triggered shift buttons fire only on
    /// rising edges (false -> true); callers holding one controller frame across multiple 240 Hz
    /// substeps should apply `shift` only on substep 0 (matching game/main.cpp).
    ControlInput to_control_input(const ControllerInput& pad) noexcept;
};

/// Controller sampling interval in 240 Hz physics ticks (8 ticks == 30 Hz gamepad control).
inline constexpr int kAiControlSubsteps = 8;

/// Compact ego-centric MLP dimensions (74.5 KB weights — comfortably L1D-resident on Apple Silicon,
/// ~5 us per 30 Hz decision).
inline constexpr std::size_t kAiObsDim = 80;
inline constexpr std::size_t kAiHidden1 = 128;
inline constexpr std::size_t kAiHidden2 = 64;
inline constexpr std::size_t kAiActDim = 7;

inline constexpr std::size_t kAiW1Size = kAiHidden1 * kAiObsDim;
inline constexpr std::size_t kAiB1Size = kAiHidden1;
inline constexpr std::size_t kAiW2Size = kAiHidden2 * kAiHidden1;
inline constexpr std::size_t kAiB2Size = kAiHidden2;
inline constexpr std::size_t kAiW3Size = kAiActDim * kAiHidden2;
inline constexpr std::size_t kAiB3Size = kAiActDim;

inline constexpr std::size_t kAiParamCount =
    kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size + kAiW3Size + kAiB3Size;

/// Flat parameter vector for the 2-hidden-layer tanh MLP policy.
struct PolicyWeights {
    std::array<float, kAiParamCount> data{};
};

/// Extracts purely ego-centric car kinematics, front/rear tire saturation, SAT feedback, drift HUD
/// state, previous gamepad axes/buttons, 360-degree + velocity-aligned lidar clearances, fresh
/// pillars, and ramp-portal alignment in car body frame. Deterministic, heap-free, and NaN-safe.
void extract_observation(const Simulation& sim, const ControllerInput& prev_pad,
                         std::span<float, kAiObsDim> out) noexcept;

/// Exact left-right physics reflection of an ego-centric observation vector (involution).
/// Used for PPO minibatch symmetry data augmentation (Mittal et al., ICRA 2024).
void mirror_observation(std::span<float, kAiObsDim> obs) noexcept;

/// Evaluates the MLP policy on a normalized observation vector. Outputs raw logits y[0..6].
void evaluate_policy(const PolicyWeights& weights, std::span<const float, kAiObsDim> obs,
                     std::span<float, kAiActDim> out) noexcept;

/// Decodes raw policy outputs into a legal 16-bit game controller packet (with shift debounce so
/// edge-triggered LB/RB presses release cleanly between shifts).
ControllerInput decode_controller_action(std::span<const float, kAiActDim> logits,
                                         int& shift_cooldown) noexcept;

/// Embedded pretrained policy optimized headlessly to maximize drift points per second using only
/// legal controller inputs.
const PolicyWeights& pretrained_drift_policy() noexcept;

/// Stateful 30 Hz AI driver that emits legal ControlInput ticks for a 240 Hz Simulation.
class DriftAiDriver {
public:
    explicit DriftAiDriver(const PolicyWeights& weights = pretrained_drift_policy()) noexcept
        : weights_(&weights) {}

    void set_weights(const PolicyWeights& weights) noexcept { weights_ = &weights; }
    const PolicyWeights& weights() const noexcept { return *weights_; }

    void reset() noexcept {
        adapter_.reset();
        last_pad_ = ControllerInput{};
        held_control_ = ControlInput{};
        substep_ = 0;
        shift_cooldown_ = 0;
    }

    /// Produces the legal ControlInput for the next 240 Hz physics step.
    /// Queries the neural network once every kAiControlSubsteps (30 Hz) and holds the resulting
    /// controller axes across the remaining substeps (firing shift on substep 0 only).
    ControlInput next_control(const Simulation& sim) noexcept;

    /// Evaluates one fresh 30 Hz controller decision directly (for live variable-fps loops like
    /// game/main.cpp where one controller frame is sampled per rendered frame).
    ControllerInput sample_controller(const Simulation& sim) noexcept;

    const ControllerInput& last_controller() const noexcept { return last_pad_; }

private:
    const PolicyWeights* weights_{nullptr};
    ControllerAdapter adapter_{};
    ControllerInput last_pad_{};
    ControlInput held_control_{};
    int substep_{0};
    int shift_cooldown_{0};
};

/// Summary statistics from a headless evaluation episode.
struct AiEvalMetrics {
    double total_score{0.0};        ///< banked total + live combo at end of episode
    double banked_score{0.0};       ///< score.total at end of episode
    double final_combo{0.0};        ///< score.combo at end of episode
    double best_combo{0.0};         ///< peak unbroken combo reached during the episode
    double points_per_second{0.0};  ///< total_score / duration_s
    double max_multiplier{1.0};
    double drift_fraction{0.0};     ///< fraction of ticks spent actively drifting
    double clip_fraction{0.0};      ///< fraction of ticks earning the 1.65x pillar-clip bonus
    double circle_fraction{0.0};    ///< fraction of ticks flagged as circling / donutting
    double scrape_fraction{0.0};    ///< fraction of ticks in wall/obstacle contact
    double mean_speed_ms{0.0};
    double mean_beta_deg{0.0};      ///< mean |beta| while drifting
    double steer_rms_dt{0.0};       ///< RMS 30 Hz steering delta (lower = smoother driving)
    double spatial_span_m{0.0};     ///< bounding-box diagonal of ground covered (m)
    int unique_cells{0};            ///< distinct 10 m x 10 m floor cells traversed
    int floors_visited{1};          ///< distinct tower stories visited during episode
    int floor_changes{0};           ///< vertical floor transitions made via ramps
    int impacts{0};                 ///< combo-wiping impacts (normal speed > combo_crash_speed)
    int links{0};                   ///< max drift links in a combo
    int shifts{0};                  ///< total manual LB/RB shifts executed
    int max_gear{1};
};

/// Runs a headless, muted evaluation of `weights` on `garage` for `duration_s` seconds starting
/// from `Simulation::reset()`, strictly through the legal 30 Hz ControllerInput pipeline.
AiEvalMetrics evaluate_policy_headless(const PolicyWeights& weights, const Garage& garage,
                                       double duration_s,
                                       const VehicleParams& params = VehicleParams{}) noexcept;

}  // namespace drift
