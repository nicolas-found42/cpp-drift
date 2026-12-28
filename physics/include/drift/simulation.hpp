// drift/simulation.hpp — vehicle + garage collision + drift scoring at a fixed rate.
#pragma once

#include <cstdint>
#include <limits>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"

namespace drift {

struct DriftScore {
    double combo{0.0};
    double multiplier{1.0};
    double total{0.0};
    double best_combo{0.0};
    double drift_time{0.0};  ///< continuous seconds in the current drift
    double idle_time{0.0};   ///< seconds since the drift ended (combo banks after a grace period)
    double angle_deg{0.0};
    bool drifting{false};
    bool near_pillar{false};  ///< drifting within kPillarClipGap of a pillar ("PILLAR CLIP")
    bool scraping{false};     ///< touching a wall, pillar or barrier: the slide earns nothing
    int links{0};             ///< drifts chained into the running combo after the first
    bool operator==(const DriftScore&) const noexcept = default;
};

/// A drift with this much room or less to the nearest pillar scores, and builds its
/// multiplier, kPillarClipBonus times faster (drift-game's pillar clip).
inline constexpr double kPillarClipGap = 1.5;  ///< m, car box to pillar face
inline constexpr double kPillarClipBonus = 1.65;

/// Advances the score for one step. An impact cancels the running combo; `contact` (any touch
/// this step) pauses scoring without cancelling; `pillar_gap` is pillar_clearance() for the car.
void update_drift_score(DriftScore& score, const CarState& s, double dt, bool impact,
                        double pillar_gap = std::numeric_limits<double>::infinity(),
                        bool contact = false) noexcept;

/// Rate-limits raw (often digital keyboard) controls toward their targets.
ControlInput shape_input(const ControlInput& previous, const ControlInput& raw, double dt) noexcept;

class Simulation {
public:
    static constexpr std::uint32_t kHz = 240;
    static constexpr double kDt = 1.0 / static_cast<double>(kHz);
    static constexpr double kMaxSweepStep = 0.15;  ///< m of travel per collision sub-test
    static constexpr double kRestitution = 0.25;
    static constexpr double kWallFriction = 0.30;

    Simulation();
    Simulation(const VehicleParams& params, Garage garage);

    /// Back to the spawn point at rest: every field equals a freshly constructed simulation.
    void reset();

    /// One fixed step. `shift`/`toggle_auto` are edge events: pass them for one step only.
    void step(const ControlInput& raw) { step_dt(raw, kDt); }
    /// Variable-dt entry point (tests use large dt to exercise anti-tunneling).
    void step_dt(const ControlInput& raw, double dt);

    const CarState& state() const noexcept { return current_; }
    const CarState& previous() const noexcept { return previous_; }
    CarState interpolated(double alpha) const noexcept {
        return interpolate(previous_, current_, alpha);
    }
    /// Overwrite the dynamic state (tests / scripted scenarios). Previous is set equal.
    void set_state(const CarState& s) noexcept {
        current_ = s;
        previous_ = s;
    }

    OBB car_box(const CarState& s) const noexcept {
        return OBB{s.pos + rotate(Vec2{params_.box_center_x, 0.0}, s.yaw),
                   {params_.half_length, params_.half_width}, s.yaw};
    }

    const Garage& garage() const noexcept { return garage_; }
    const VehicleParams& params() const noexcept { return params_; }
    void set_diff(const DiffParams& diff) noexcept { params_.diff = diff; }
    void set_stability_assist(double amount) noexcept { params_.stability_assist = amount; }
    void set_engine_map(EngineMap map) noexcept {
        params_.engine.map = map;
        params_.engine.curve_nm = engine_map_curve(map);
    }
    const DriftScore& score() const noexcept { return score_; }
    const ControlInput& shaped_input() const noexcept { return shaped_; }
    double last_impact_impulse() const noexcept { return last_impact_; }
    std::uint64_t ticks() const noexcept { return ticks_; }

    void set_sweep_enabled(bool enabled) noexcept { sweep_enabled_ = enabled; }

    bool operator==(const Simulation& o) const noexcept {
        return current_ == o.current_ && previous_ == o.previous_ && shaped_ == o.shaped_ &&
               score_ == o.score_ && last_impact_ == o.last_impact_ && ticks_ == o.ticks_;
    }

private:
    struct Contacts {
        double max_impulse{0.0};
        double max_speed{0.0};
        bool touched{false};
    };
    Contacts resolve_contacts(CarState& s, const Contact* initial_contact = nullptr) const noexcept;

    VehicleParams params_;
    Garage garage_;
    CarState current_{};
    CarState previous_{};
    ControlInput shaped_{};
    DriftScore score_{};
    double last_impact_{0.0};
    std::uint64_t ticks_{0};
    bool sweep_enabled_{true};
};

}  // namespace drift
