// drift/drift_ai.hpp — closed-loop neural drift policy constrained strictly to a gamer's
// controller, legal car/camera settings, HUD, and active 3D camera viewpoint.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "drift/camera.hpp"
#include "drift/simulation.hpp"

namespace drift {

/// Raw SDL2-equivalent game controller packet matching the exact controls wired in game/main.cpp:
/// left stick X (steer), right/left triggers (throttle/brake), A handbrake, X clutch,
/// rising-edge LB/RB manual shifts, right stick X/Y (camera rotation & bounded zoom), and
/// rising-edge Y (cycle camera angle).
struct ControllerInput {
    std::int16_t left_stick_x{0};   ///< -32767 (left) .. +32767 (right), 12% deadzone
    std::int16_t right_trigger{0};  ///< 0 .. 32767, 5% deadzone (throttle)
    std::int16_t left_trigger{0};   ///< 0 .. 32767, 5% deadzone (brake)
    bool button_a{false};           ///< handbrake
    bool button_x{false};           ///< clutch
    bool button_lb{false};          ///< shift down (rising-edge triggered)
    bool button_rb{false};          ///< shift up (rising-edge triggered)
    std::int16_t right_stick_x{0};  ///< -32767 (look left) .. +32767 (look right), 12% deadzone
    std::int16_t right_stick_y{0};  ///< -32767 (zoom out) .. +32767 (zoom in), 12% deadzone
    bool button_y{false};           ///< cycle camera angle (rising-edge triggered)

    bool operator==(const ControllerInput&) const noexcept = default;
};

/// Legal in-game car & camera setup accessible to every player via T (auto/manual),
/// V (diff preset), B (engine map), and C / Y (camera angle). Never enables stability assist.
struct DriverSetup {
    CameraMode camera_mode{CameraMode::Wide};
    DiffType diff_type{DiffType::TwoWayLsd};
    EngineMap engine_map{EngineMap::StreetTune};
    bool manual_transmission{false};

    bool operator==(const DriverSetup&) const noexcept = default;
};

/// Applies a legal DriverSetup (diff preset & engine map) to VehicleParams without altering
/// stability_assist or any physics constants.
VehicleParams apply_driver_setup(VehicleParams params, const DriverSetup& setup) noexcept;

/// Translates raw ControllerInput packets into drift::ControlInput & PlayerCamera controls using
/// the exact deadzone, axis mapping, and rising-edge button semantics of game/main.cpp.
struct ControllerAdapter {
    static constexpr float kStickDeadzone = 0.12f;
    static constexpr float kTriggerDeadzone = 0.05f;

    bool prev_lb{false};
    bool prev_rb{false};
    bool prev_y{false};

    void reset() noexcept {
        prev_lb = false;
        prev_rb = false;
        prev_y = false;
    }

    /// Converts one controller frame into a ControlInput. Edge-triggered shift buttons fire only on
    /// rising edges (false -> true); callers holding one controller frame across multiple 240 Hz
    /// substeps should apply `shift` only on substep 0 (matching game/main.cpp).
    ControlInput to_control_input(const ControllerInput& pad) noexcept;

    /// Applies the controller's right-stick camera rotation, bounded zoom, and rising-edge Y
    /// camera-angle button to a PlayerCamera. Returns true if the camera mode changed.
    bool apply_camera_input(const ControllerInput& pad, PlayerCamera& camera) noexcept;
};

/// Controller sampling interval in 240 Hz physics ticks (8 ticks == 30 Hz gamepad control).
inline constexpr int kAiControlSubsteps = 8;

/// Tuning for the AI-only 30 Hz human-input shaper. Rates are physical normalized controller
/// travel per second (or dwell times in seconds). EMA blend coefficients are fixed per-frame
/// literals instead of runtime `exp()` calls so the shaper emits bit-identical controller
/// packets across platforms (Windows libm ULP differences otherwise flip quantized bits and
/// diverge the chaotic drift trajectory). Defaults are UDR-tuned; see docs/ai-input-realism.md.
struct AiInputShaperConfig {
    double steer_wind_rate{5.0};    ///< full-lock travel/s when turning further into a steer
    double steer_return_rate{6.0};  ///< full-lock travel/s returning to centre or countersteering
    float steer_ema_alpha{0x1.edbc24p-1f};  ///< steering EMA per frame (≈10 ms); 0 disables
    double throttle_on_rate{30.0};  ///< trigger press travel/s (no extra slew at 30 Hz by default)
    double throttle_off_rate{30.0}; ///< trigger release travel/s
    double brake_on_rate{30.0};     ///< trigger press travel/s
    double brake_off_rate{30.0};    ///< trigger release travel/s
    float pedal_ema_alpha{0x1.3a75a2p-1f};  ///< trigger EMA per frame (≈35 ms); 0 disables
    double pedal_deadband{0.04};    ///< ignore raw trigger changes smaller than this
    double handbrake_min_on{0.0};   ///< minimum handbrake hold after a tap (0 disables)
    double handbrake_min_off{0.0};  ///< minimum release dwell before re-applying (0 disables)
    double camera_rate{100.0};      ///< camera stick travel/s (100 = no limiting at 30 Hz)
    float camera_ema_alpha{0.0f};   ///< camera stick EMA blend per frame; 0 disables
};

/// Stateful AI-only 30 Hz gamepad shaper shared by training, evaluation, the game driver and
/// recovery search. It enforces bounded asymmetric steering slew with light EMA smoothing,
/// trigger deadband/EMA smoothing (and optional pedal slew), optional handbrake minimum on/off
/// dwell, and optional camera-stick slew/low-pass. Human player input never passes through this
/// shaper, and `Simulation::shape_input` remains unchanged.
struct AiInputShaper {
    AiInputShaper() noexcept { reset(); }
    explicit AiInputShaper(const AiInputShaperConfig& config) noexcept : config_(config) {
        reset();
    }

    void reset() noexcept;
    ControllerInput apply(const ControllerInput& raw) noexcept;

    const ControllerInput& current() const noexcept { return current_; }
    const AiInputShaperConfig& config() const noexcept { return config_; }

private:
    AiInputShaperConfig config_{};
    ControllerInput current_{};
    float steer_goal_{0.0f};
    float steer_out_{0.0f};
    float throttle_{0.0f};
    float brake_{0.0f};
    float pedal_gas_ema_{0.0f};
    float pedal_brake_ema_{0.0f};
    float pedal_gas_cmd_{0.0f};
    float pedal_brake_cmd_{0.0f};
    float cam_goal_x_{0.0f};
    float cam_goal_y_{0.0f};
    float cam_x_{0.0f};
    float cam_y_{0.0f};
    bool handbrake_{false};
    float handbrake_on_elapsed_{0.0f};
    float handbrake_off_elapsed_{0.0f};
};

/// High-capacity player-viewpoint MLP dimensions (199,818 params — 256 strict camera+HUD inputs,
/// 10 legal gamepad outputs including camera rotation, bounded zoom, and camera angle toggle).
inline constexpr std::size_t kAiObsDim = 256;
inline constexpr std::size_t kAiHidden1 = 384;
inline constexpr std::size_t kAiHidden2 = 256;
inline constexpr std::size_t kAiActDim = 10;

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

/// Portable IEEE-754 binary16 (fp16) encode/decode used to embed ~200k-parameter policies compactly
/// in C++ source without compiler bloat or platform dependencies.
std::uint16_t float_to_fp16(float value) noexcept;
float fp16_to_float(std::uint16_t bits) noexcept;

/// Extracts STRICTLY player-visible observations from the active 3D camera viewpoint (frustum-
/// limited, line-of-sight occluded, fog-ranged ray scan from `cam_view.eye`), the visible in-game
/// HUD (including the toggleable G telemetry panel), legal car/camera settings, and previous
/// controller inputs. Nothing outside the camera frustum or behind solid walls/pillars is readable.
void extract_observation(const Simulation& sim, const CameraView& cam_view,
                         const ControllerInput& prev_pad,
                         std::span<float, kAiObsDim> out) noexcept;

/// Convenience overload constructing a default Chase CameraView from `sim` when no persistent
/// PlayerCamera is supplied (primarily for single-frame unit tests).
void extract_observation(const Simulation& sim, const ControllerInput& prev_pad,
                         std::span<float, kAiObsDim> out) noexcept;

/// Exact left-right physics reflection of a player-viewpoint observation vector (involution).
/// Mirrors steering, lateral kinematics, camera look-yaw, 4-corner wheel telemetry, and reverses
/// the horizontal camera frustum scanlines left <-> right.
void mirror_observation(std::span<float, kAiObsDim> obs) noexcept;

/// Evaluates the MLP policy's second hidden layer h2[0..kAiHidden2-1] using the exact same
/// SIMD/scalar kernels as evaluate_policy().
void evaluate_policy_hidden2(const PolicyWeights& weights, std::span<const float, kAiObsDim> obs,
                             std::span<float, kAiHidden2> out_h2) noexcept;

/// Evaluates the MLP policy output head y[0..9] from a cached second hidden layer h2.
void evaluate_policy_from_hidden2(const PolicyWeights& weights,
                                  std::span<const float, kAiHidden2> h2,
                                  std::span<float, kAiActDim> out) noexcept;

/// Evaluates the MLP policy on a normalized observation vector. Outputs raw logits y[0..9].
void evaluate_policy(const PolicyWeights& weights, std::span<const float, kAiObsDim> obs,
                     std::span<float, kAiActDim> out) noexcept;

/// Decodes raw policy outputs into a legal 16-bit game controller packet (including right-stick
/// camera rotation/zoom and debounced rising-edge LB/RB shifts & Y camera-angle switch).
ControllerInput decode_controller_action(std::span<const float, kAiActDim> logits,
                                         int& shift_cooldown, int& cam_cooldown) noexcept;

/// Backward-compatible 2-argument decode overload (uses a local zero camera cooldown).
inline ControllerInput decode_controller_action(std::span<const float, kAiActDim> logits,
                                                int& shift_cooldown) noexcept {
    int cam_cd = 0;
    return decode_controller_action(logits, shift_cooldown, cam_cd);
}

/// Embedded pretrained policy optimized headlessly under strict player-camera visibility.
const PolicyWeights& pretrained_drift_policy() noexcept;

/// Legal in-game car & camera setup paired with pretrained_drift_policy().
const DriverSetup& pretrained_drift_setup() noexcept;

/// Stateful 30 Hz AI driver that operates its own PlayerCamera (or shares the game's live camera)
/// and emits legal ControlInput ticks for a 240 Hz Simulation.
class DriftAiDriver {
public:
    explicit DriftAiDriver(const PolicyWeights& weights = pretrained_drift_policy(),
                           const DriverSetup& setup = pretrained_drift_setup(),
                           const AiInputShaperConfig& shaper_config = AiInputShaperConfig{}) noexcept
        : weights_(&weights), setup_(setup), shaper_(shaper_config) {
        camera_.reset(setup_.camera_mode);
    }

    void set_weights(const PolicyWeights& weights) noexcept { weights_ = &weights; }
    const PolicyWeights& weights() const noexcept { return *weights_; }
    void set_setup(const DriverSetup& setup) noexcept {
        setup_ = setup;
        camera_.reset(setup_.camera_mode);
    }
    const DriverSetup& setup() const noexcept { return setup_; }

    void reset() noexcept {
        adapter_.reset();
        camera_.reset(setup_.camera_mode);
        shaper_.reset();
        camera_initialized_ = false;
        last_pad_ = ControllerInput{};
        last_raw_pad_ = ControllerInput{};
        held_control_ = ControlInput{};
        substep_ = 0;
        shift_cooldown_ = 0;
        cam_cooldown_ = 0;
        trans_synced_ = false;
    }

    /// Produces the legal ControlInput for the next 240 Hz physics step using the internal
    /// PlayerCamera (stepped at 30 Hz from the AI's own right-stick & Y button controls).
    ControlInput next_control(const Simulation& sim) noexcept;

    /// Produces the legal ControlInput using an external live PlayerCamera (used by game/main.cpp
    /// so the 3D window displays the exact viewpoint the AI sees and controls).
    ControlInput next_control(const Simulation& sim, PlayerCamera& external_camera) noexcept;

    /// Evaluates one fresh 30 Hz controller decision directly using the internal camera.
    ControllerInput sample_controller(const Simulation& sim) noexcept;

    /// Evaluates one fresh 30 Hz controller decision from a specific external PlayerCamera.
    ControllerInput sample_controller(const Simulation& sim, PlayerCamera& external_camera) noexcept;

    const ControllerInput& last_controller() const noexcept { return last_pad_; }
    /// Raw policy decode before the human-input shaper (for raw-vs-shaped telemetry).
    const ControllerInput& last_raw_controller() const noexcept { return last_raw_pad_; }
    const PlayerCamera& camera() const noexcept { return camera_; }
    PlayerCamera& camera() noexcept { return camera_; }
    CameraView last_camera_view() const noexcept { return last_cam_view_; }

private:
    const PolicyWeights* weights_{nullptr};
    DriverSetup setup_{};
    ControllerAdapter adapter_{};
    AiInputShaper shaper_{};
    PlayerCamera camera_{};
    CameraView last_cam_view_{};
    bool camera_initialized_{false};
    bool trans_synced_{false};
    ControllerInput last_pad_{};
    ControllerInput last_raw_pad_{};
    ControlInput held_control_{};
    int substep_{0};
    int shift_cooldown_{0};
    int cam_cooldown_{0};
};

/// Tracks the first uninterrupted roof-to-B2 chain separately from incidental
/// level changes. A completed run stays successful after reaching the bottom.
struct AiDescentProgress {
    explicit AiDescentProgress(int start) noexcept : clean(start == ParkingTower::kFloorCount - 1) {}
    void observe(int from, int to, const DriftScore& score) noexcept {
        if (score.early_ramp_penalty) clean = false;
        if (from == to) return;
        const bool down = score.gate_banked_this_tick && from > 0 && from < ParkingTower::kFloorCount &&
                          to == from - 1;
        if (down) mask |= 1u << static_cast<unsigned>(from);
        clean = clean && down;
        if (clean && to == 0) complete = true;
    }
    unsigned mask{};
    bool clean;
    bool complete{};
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
    double zigzag_fraction{0.0};    ///< fraction of ticks flagged as straight-line zig-zagging
    double scrape_fraction{0.0};    ///< fraction of ticks in wall/obstacle contact
    double stationary_fraction{0.0};         ///< fraction below 1 m/s or out after a crash
    int recovery_attempts{0};                ///< sustained stops after launch
    int recoveries{0};                       ///< escaped by 4 m and resumed forward driving
    int banked_descents{0};                  ///< distinct downward gates banked
    bool completed_descent{false};           ///< roof to B2 through every gate in order
    double mean_speed_ms{0.0};
    double mean_beta_deg{0.0};               ///< mean |beta| while drifting
    double steer_rms_dt{0.0};                ///< RMS 30 Hz shaped steering delta (lower = smoother)
    double raw_steer_rms_dt{0.0};            ///< RMS 30 Hz raw policy steering delta before shaping
    double throttle_rms_dt{0.0};             ///< RMS 30 Hz shaped throttle delta
    double brake_rms_dt{0.0};                ///< RMS 30 Hz shaped brake delta
    double throttle_reversals_per_s{0.0};    ///< shaped throttle direction reversals per second
    double handbrake_toggles_per_s{0.0};     ///< shaped handbrake transitions per second
    double throttle_brake_overlap_fraction{0.0};  ///< fraction of 30 Hz frames with both pedals >5%
    double spatial_span_m{0.0};     ///< bounding-box diagonal of ground covered (m)
    int unique_cells{0};            ///< distinct 10 m x 10 m floor cells traversed
    int floors_visited{1};          ///< distinct tower stories visited during episode
    int floor_changes{0};           ///< vertical floor transitions made via ramps
    int pickups_collected{0};       ///< total floor collectible pickups gathered in episode
    int floors_cleared{0};          ///< floors cleared (all pickups collected) & banked at gate
    int early_ramp_entries{0};      ///< premature ramp entries penalized before floor clear
    int rapid_flips{0};             ///< rapid / shallow drift sign reversals (manji count)
    int impacts{0};                 ///< terminal impacts (normal speed > combo_crash_speed)
    int links{0};                   ///< max drift links in a combo
    int shifts{0};                  ///< total manual LB/RB shifts executed
    int max_gear{1};
};

/// Runs a headless, muted evaluation of `weights` on `garage` for `duration_s` seconds starting
/// from `Simulation::reset()`, strictly through the legal 30 Hz ControllerInput + PlayerCamera
/// pipeline and applying `setup` (diff, engine map, transmission, initial camera mode).
AiEvalMetrics evaluate_policy_headless(const PolicyWeights& weights, const Garage& garage,
                                       double duration_s,
                                       const VehicleParams& params = VehicleParams{},
                                       const DriverSetup& setup = pretrained_drift_setup()) noexcept;

}  // namespace drift
