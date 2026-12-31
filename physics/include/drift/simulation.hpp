// drift/simulation.hpp — vehicle + multi-floor garage collision + drift scoring at a fixed rate.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"

namespace drift {

/// Number of seeded random collectible pickups placed across the 4 floor quadrants on each
/// connected-tower story. Collecting all of them unlocks the ramp gate to bank points.
inline constexpr std::size_t kFloorPickupCount = 4;
inline constexpr double kPickupRadius = 3.2;            ///< m, car center to pickup center
inline constexpr double kPickupBasePoints = 600.0;      ///< base pts (x1.5 while drifting, x mult)
inline constexpr double kFloorClearGateBonus = 1500.0;  ///< bonus added & banked at unlocked gate
inline constexpr double kEarlyRampComboKeep = 0.50;     ///< combo kept on premature ramp rush (-50%)

struct FloorPickup {
    Vec2 pos{};
    bool collected{false};
    bool operator==(const FloorPickup&) const noexcept = default;
};

struct DriftScore {
    static constexpr std::size_t kTrailSize = 32;  ///< 16 s of spatial history at 0.5 s cadence

    double combo{0.0};
    double multiplier{1.0};
    double total{0.0};
    double best_combo{0.0};
    double drift_time{0.0};   ///< continuous seconds in the current drift
    double idle_time{0.0};    ///< seconds since the drift ended (combo banks after a grace period)
    double angle_deg{0.0};
    bool drifting{false};
    bool near_pillar{false};  ///< drifting within kPillarClipGap of a fresh pillar ("PILLAR CLIP")
    bool scraping{false};     ///< touching a wall, pillar or barrier: the slide earns nothing
    bool circling{false};     ///< going in circles / donutting in the same zone: penalized
    bool zigzagging{false};   ///< rapid straight-line fish-tailing ("manji"): penalized
    bool crashed{false};  ///< this tick exceeded the normal-speed impact threshold, even at zero combo
    bool combo_lost_to_impact{false};  ///< true only on the tick a collision wipes a running combo
    int links{0};             ///< drifts chained into the running combo after the first
    int floor_changes{0};     ///< distinct new floors reached / cleared during the tower run
    int rapid_flips{0};       ///< shallow/rapid left-right drift reversals detected in this run
    double circle_penalty_rate{0.0};  ///< 0 = fresh line, 1 = full anti-circle / anti-zigzag penalty

    // Floor collectible pickups & ramp-gate banking state:
    int pickups_collected{0};       ///< pickups collected on the active floor
    int total_pickups_collected{0}; ///< cumulative pickups collected across the entire run
    int floors_cleared{0};          ///< floors cleared (all pickups collected) and banked at gate
    int early_ramp_entries{0};      ///< premature ramp entries taken before clearing floor pickups
    double last_gate_bank{0.0};     ///< total banked by the most recent unlocked ramp gate
    double last_pickup_pts{0.0};    ///< points awarded by the most recent pickup
    bool gate_open{false};          ///< true when all pickups on the active floor are collected
    bool pickup_collected_this_tick{false};
    bool gate_banked_this_tick{false};
    bool early_ramp_penalty{false}; ///< true on the tick a premature ramp entry is penalized

    // Internal anti-circle / anti-zigzag / spatial-freshness state (value-typed for equality):
    double same_dir_turn_rad{0.0};    ///< accumulated signed yaw (rad) in current drift direction
    double same_dir_drift_time{0.0};  ///< continuous seconds drifting in current turn_sign
    double zigzag_heat{0.0};          ///< 0..1 heat from rapid/shallow drift direction reversals
    int turn_sign{0};                 ///< -1 (right), 0 (none), +1 (left)
    Vec2 last_track_pos{};
    bool has_track_pos{false};
    int last_floor{0};
    std::uint8_t visited_floors_mask{0};  ///< bitmask of stories touched in the active chain
    std::array<double, 7> floor_cooldown{};  ///< per-floor revisit cooldown (prevents ramp ping-pong)
    int last_pillar_id{-1};
    double same_pillar_time{0.0};
    double pillar_away_time{0.0};
    std::array<Vec2, kTrailSize> trail_pos{};
    std::array<std::int8_t, kTrailSize> trail_floor{};
    std::uint8_t trail_head{0};
    std::uint8_t trail_count{0};
    double trail_sample_timer{0.0};
    double stale_heat{0.0};
    bool operator==(const DriftScore&) const noexcept = default;
};

/// A drift with this much room or less to the nearest fresh pillar scores, and builds its
/// multiplier, kPillarClipBonus times faster (drift-game's pillar clip).
inline constexpr double kPillarClipGap = 1.5;  ///< m, car box to pillar face
inline constexpr double kPillarClipBonus = 1.65;
/// Base bonus awarded when an active drift chain reaches a new floor via a vertical ramp.
/// Scales by multiplier and escalates +50% per consecutive new floor in the same chain, while
/// also raising the combo multiplier cap by +0.5x per new floor (up to 8.0x).
inline constexpr double kFloorChangeBonus = 1000.0;
inline constexpr double kFloorMultiplierBoost = 0.5;
inline constexpr double kMaxTowerMultiplier = 8.0;
/// Extended combo link grace window while climbing/descending a ramp (vs 1.2 s on flat floors)
/// so a clean, straight ramp climb keeps the unbroken floor chain alive without ramp fish-tailing.
inline constexpr double kRampGraceSeconds = 4.5;

/// Advances the score for one step. An impact cancels the running combo; `contact` (any touch
/// this step) pauses scoring without cancelling; `pillar_gap` is pillar_clearance() for the car;
/// `pillar_id` identifies the clipped pillar (-1 for synthetic single-pillar/unit-test calls).
void update_drift_score(DriftScore& score, const CarState& s, double dt, bool impact,
                        double pillar_gap = std::numeric_limits<double>::infinity(),
                        bool contact = false, int pillar_id = -1,
                        bool pickup_gated = false) noexcept;

/// Rate-limits raw (often digital keyboard) controls toward their targets.
ControlInput shape_input(const ControlInput& previous, const ControlInput& raw, double dt) noexcept;

class Simulation {
public:
    static constexpr std::uint32_t kHz = 240;
    static constexpr double kDt = 1.0 / static_cast<double>(kHz);
    static constexpr double kMaxSweepStep = 0.15;  ///< m of travel per collision sub-test
    static constexpr double kRestitution = 0.25;
    static constexpr double kWallFriction = 0.30;
    static constexpr std::uint64_t kDefaultPickupSeed = 0x51A7C0DE1337BEEFULL;

    Simulation();
    Simulation(const VehicleParams& params, Garage garage);

    /// Back to the spawn point at rest: every field equals a freshly constructed simulation.
    void reset();

    /// Configure the deterministic PRNG seed for random floor pickups and respawn the active floor.
    void set_pickup_seed(std::uint64_t seed) noexcept;
    std::uint64_t pickup_seed() const noexcept { return pickup_seed_; }

    /// Active floor's collectible pickups (empty on non-tower flat pads unless set explicitly).
    std::span<const FloorPickup> pickups() const noexcept {
        return std::span<const FloorPickup>(pickups_.data(), pickup_count_);
    }
    /// Directly populate pickups on the active floor (for unit tests).
    void set_pickups(std::span<const FloorPickup> list) noexcept;

    /// True when the active floor's ramp gate is unlocked (all pickups collected, or disabled).
    bool ramp_gate_open() const noexcept {
        return pickup_count_ == 0u || score_.gate_open;
    }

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
    void set_state(const CarState& s) noexcept;
    /// Explicitly place the car on a given tower floor / ramp (for tests and tools).
    void set_floor(int floor_index, int ramp_index = -1) noexcept;

    OBB car_box(const CarState& s) const noexcept {
        return OBB{s.pos + rotate(Vec2{params_.box_center_x, 0.0}, s.yaw),
                   {params_.half_length, params_.half_width}, s.yaw};
    }

    /// Active floor's layout (tracks the car automatically as it drives up/down vertical ramps).
    const Garage& garage() const noexcept;
    const ParkingTower* tower() const noexcept { return garage_.parking_tower(); }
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
        if (!(current_ == o.current_ && previous_ == o.previous_ && shaped_ == o.shaped_ &&
              score_ == o.score_ && last_impact_ == o.last_impact_ && ticks_ == o.ticks_ &&
              pickup_count_ == o.pickup_count_ && pickup_seed_ == o.pickup_seed_ &&
              pickup_visit_nonce_ == o.pickup_visit_nonce_)) {
            return false;
        }
        for (std::size_t i = 0; i < pickup_count_; ++i) {
            if (!(pickups_[i] == o.pickups_[i])) return false;
        }
        return true;
    }

private:
    struct Contacts {
        double max_impulse{0.0};
        double max_speed{0.0};
        bool touched{false};
    };
    const Garage& floor_layout(int floor_idx) const noexcept;
    void spawn_floor_pickups(int floor_idx, Vec2 avoid_pos) noexcept;
    void sync_surface(CarState& s) const noexcept;
    void advance_surface_mode(Vec2 pos, int& floor_idx, int& ramp_idx) const noexcept;
    Contact probe_contact(const OBB& box, int floor_idx, int ramp_idx) const noexcept;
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
    std::array<FloorPickup, kFloorPickupCount> pickups_{};
    std::size_t pickup_count_{0};
    std::uint64_t pickup_seed_{kDefaultPickupSeed};
    std::uint32_t pickup_visit_nonce_{0};
};

/// Deterministically generates `kFloorPickupCount` well-spaced, collision-free random pickups
/// across the 4 quadrants of a floor layout (shared exact algorithm with GPU-Sim MSL).
std::size_t generate_floor_pickups(const Garage& g, std::uint64_t seed, int floor_index,
                                   std::uint32_t visit_nonce, Vec2 avoid_pos,
                                   std::span<FloorPickup, kFloorPickupCount> out) noexcept;

}  // namespace drift
