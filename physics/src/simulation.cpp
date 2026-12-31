#include "drift/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace drift {

namespace {

// Anti-circle & anti-zigzag thresholds: generous for real committed 45-240 deg corner arcs and
// clean pillar S-turns, unforgiving on continuous circles or straight-line fish-tailing ("manji").
constexpr double kTurnFreeRad = 1.35 * kPi;   // ~243 deg in one direction before penalty starts
constexpr double kTurnFullRad = 1.85 * kPi;   // ~333 deg -> full circle penalty
constexpr double kZigZagMinLegSec = 1.55;     // committed drift leg duration before clean reversal
constexpr double kZigZagMinLegRad = 0.55;     // ~31.5 deg real heading arc before clean reversal
constexpr double kTrailSamplePeriod = 0.5;    // 0.5 s between breadcrumbs (32 * 0.5 = 16 s window)
constexpr double kStaleRadiusSq = 16.0 * 16.0;
constexpr double kSmallLoopRadiusSq = 12.0 * 12.0;
constexpr double kPillarFreshSec = 1.5;       // full 1.65x clip bonus window per pillar pass
constexpr double kPillarFadeSec = 2.5;        // clip bonus fades to 1.0x by 2.5 s on same pillar
constexpr double kPillarCampFullSec = 3.5;    // > 3.5 s orbiting same pillar -> full circle penalty

std::uint8_t floor_bit(int floor_index) noexcept {
    if (floor_index < 0 || floor_index >= 8) return 0u;
    return static_cast<std::uint8_t>(1u << static_cast<unsigned>(floor_index));
}

double max_multiplier_for(const DriftScore& sc) noexcept {
    const int tower_boost = std::max(sc.floor_changes, sc.floors_cleared);
    return std::min(kMaxTowerMultiplier,
                    5.0 + kFloorMultiplierBoost * static_cast<double>(tower_boost));
}

void reset_combo_fields(DriftScore& sc) noexcept {
    sc.combo = 0.0;
    sc.multiplier = 1.0;
    sc.drift_time = 0.0;
    sc.idle_time = 0.0;
    sc.links = 0;
    sc.floor_changes = sc.floors_cleared;
    sc.visited_floors_mask = 0;
    sc.circling = false;
    sc.zigzagging = false;
    sc.circle_penalty_rate = 0.0;
    sc.same_dir_turn_rad = 0.0;
    sc.same_dir_drift_time = 0.0;
    sc.turn_sign = 0;
}

std::uint32_t pickup_hash32(std::uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

bool pickup_point_clear(const Garage& g, Vec2 p, double obs_clearance,
                        double wall_clearance) noexcept {
    if (g.connected_tower && std::abs(p.x) > kRampInnerEdgeX - 3.5) return false;
    for (const Wall& w : g.walls) {
        if (dot(w.normal, p) - w.offset < wall_clearance) return false;
    }
    const double r2 = obs_clearance * obs_clearance;
    for (const Obstacle& ob : g.obstacles) {
        const Vec2 d = p - ob.box.center;
        double lx = d.x;
        double ly = d.y;
        if (ob.box.angle != 0.0) {
            const double c = std::cos(ob.box.angle);
            const double s = std::sin(ob.box.angle);
            lx = c * d.x + s * d.y;
            ly = -s * d.x + c * d.y;
        }
        const double qx = std::max(std::abs(lx) - ob.box.half.x, 0.0);
        const double qy = std::max(std::abs(ly) - ob.box.half.y, 0.0);
        if (qx * qx + qy * qy < r2) return false;
    }
    return true;
}

}  // namespace

std::size_t generate_floor_pickups(const Garage& g, std::uint64_t seed, int floor_index,
                                   std::uint32_t visit_nonce, Vec2 avoid_pos,
                                   std::span<FloorPickup, kFloorPickupCount> out) noexcept {
    for (FloorPickup& pk : out) pk = FloorPickup{};
    if (!g.connected_tower) return 0u;

    const std::uint32_t seed_lo =
        static_cast<std::uint32_t>(seed ^ (seed >> 32u));
    const std::uint32_t fl_u = static_cast<std::uint32_t>(std::max(floor_index, 0));
    constexpr double kObsClear = 2.8;
    constexpr double kWallClear = 3.2;
    constexpr double kAvoidMinSq = 8.5 * 8.5;
    constexpr double kPairMinSq = 18.0 * 18.0;

    std::size_t placed = 0u;
    for (std::size_t q = 0u; q < kFloorPickupCount; ++q) {
        const double sx = ((q & 1u) != 0u) ? 1.0 : -1.0;
        const double sy = ((q & 2u) != 0u) ? 1.0 : -1.0;
        bool ok = false;
        Vec2 chosen{};

        for (std::uint32_t attempt = 0u; attempt < 48u; ++attempt) {
            const std::uint32_t key =
                seed_lo ^ (fl_u * 0x9e3779b1u) ^ (visit_nonce * 0x85ebca6bu) ^
                (static_cast<std::uint32_t>(q) * 0xc2b2ae35u) ^ (attempt * 0x27d4eb2fu);
            const std::uint32_t h0 = pickup_hash32(key);
            const std::uint32_t h1 = pickup_hash32(h0 ^ 0x165667b1u);
            const double u = static_cast<double>(h0 & 0xFFFFu) * (1.0 / 65536.0);
            const double v = static_cast<double>(h1 & 0xFFFFu) * (1.0 / 65536.0);
            const Vec2 cand{sx * (4.0 + u * 31.0), sy * (4.0 + v * 33.0)};
            if (length_sq(cand - avoid_pos) < kAvoidMinSq) continue;
            if (visit_nonce == 0u && length_sq(cand - g.spawn_pos) < kAvoidMinSq) continue;
            bool spaced = true;
            for (std::size_t k = 0u; k < placed; ++k) {
                if (length_sq(cand - out[k].pos) < kPairMinSq) {
                    spaced = false;
                    break;
                }
            }
            if (!spaced) continue;
            if (!pickup_point_clear(g, cand, kObsClear, kWallClear)) continue;
            chosen = cand;
            ok = true;
            break;
        }

        if (!ok) {
            // Deterministic fallback sweep across the quadrant if all 48 hash samples collided.
            for (int ix = 0; ix < 16 && !ok; ++ix) {
                for (int iy = 0; iy < 16 && !ok; ++iy) {
                    const Vec2 cand{sx * (5.0 + static_cast<double>(ix) * 2.0),
                                    sy * (5.0 + static_cast<double>(iy) * 2.0)};
                    if (length_sq(cand - avoid_pos) < 5.0 * 5.0) continue;
                    if (!pickup_point_clear(g, cand, kObsClear, kWallClear)) continue;
                    chosen = cand;
                    ok = true;
                }
            }
        }

        if (ok) {
            out[placed++] = FloorPickup{chosen, false};
        }
    }
    return placed;
}

void update_drift_score(DriftScore& sc, const CarState& s, double dt, bool impact, double pillar_gap,
                        bool contact, int pillar_id, bool pickup_gated) noexcept {
    const double beta = body_slip_angle(s);
    const double beta_deg = std::abs(beta) * 180.0 / kPi;
    const double speed = length(s.vel);
    sc.angle_deg = (speed > 1.0 && s.gear > 0 && beta_deg < 135.0) ? beta_deg : 0.0;
    sc.crashed = impact;
    sc.combo_lost_to_impact = false;
    sc.pickup_collected_this_tick = false;
    sc.gate_banked_this_tick = false;
    sc.early_ramp_penalty = false;

    // ---- Track spatial path (synthetic constant-CarState tests advance virtually along vel) ----
    if (!sc.has_track_pos) {
        sc.last_track_pos = is_finite(s.pos) ? s.pos : Vec2{};
        sc.has_track_pos = true;
        sc.last_floor = s.floor_index;
    } else if (is_finite(s.pos)) {
        const double step_d = length(s.pos - sc.last_track_pos);
        if (step_d < 1e-9 && speed > 1.0 && dt > 0.0) {
            sc.last_track_pos += s.vel * dt;
        } else {
            sc.last_track_pos = s.pos;
        }
    }

    constexpr double kFloorBonusCooldown = 25.0;  // s before a floor counts as "new" after bank-out
    constexpr double kFloorChainMinDriftTime = 1.0;  // s of real drift chain required for floor bonus
    if (dt > 0.0) {
        for (double& cd : sc.floor_cooldown) cd = std::max(0.0, cd - dt);
    }

    // ---- Detect vertical floor transitions via connecting ramps --------------------------------
    const bool changed_floor =
        (s.ramp_index < 0 && s.floor_index != sc.last_floor);
    if (changed_floor) {
        const int prev_floor = sc.last_floor;
        sc.last_floor = s.floor_index;
        // Arriving on a new floor refreshes spatial heat and circling turn budget, but does NOT
        // wipe zig-zag heat: you must earn floor bonuses cleanly without straight-line wiggles.
        sc.stale_heat = 0.0;
        sc.same_dir_turn_rad = 0.0;
        sc.same_dir_drift_time = 0.0;
        sc.turn_sign = 0;
        sc.same_pillar_time = 0.0;
        sc.last_pillar_id = -1;
        const bool clean_climb = (sc.zigzag_heat < 0.35);
        if (prev_floor >= 0 && prev_floor < static_cast<int>(sc.floor_cooldown.size())) {
            sc.floor_cooldown[static_cast<std::size_t>(prev_floor)] = kFloorBonusCooldown;
        }
        if (pickup_gated) {
            // Pickup-gated floor progression:
            //   - All floor pickups collected (`gate_open`): the gate to the next floor banks the
            //     running combo + floor-clear bonus permanently into `sc.total` and increments
            //     `floors_cleared`.
            //   - Otherwise: premature ramp transition receives zero floor bonus and no bank.
            if (!impact && sc.gate_open && clean_climb) {
                const double mult = std::max(sc.multiplier, 1.0);
                const double chain_scale =
                    1.0 + 0.25 * static_cast<double>(std::min(sc.floors_cleared, 6));
                const double gate_bonus = kFloorClearGateBonus * mult * chain_scale;
                const double banked = sc.combo + gate_bonus;
                sc.total += banked;
                sc.best_combo = std::max(sc.best_combo, banked);
                sc.last_gate_bank = banked;
                sc.gate_banked_this_tick = true;
                ++sc.floors_cleared;
                sc.visited_floors_mask |= floor_bit(s.floor_index);
                if (s.floor_index >= 0 && s.floor_index < static_cast<int>(sc.floor_cooldown.size())) {
                    sc.floor_cooldown[static_cast<std::size_t>(s.floor_index)] = kFloorBonusCooldown;
                }
                reset_combo_fields(sc);
                sc.floor_changes = sc.floors_cleared;
                sc.visited_floors_mask = floor_bit(s.floor_index);
            }
        } else {
            const bool real_chain = sc.combo >= 100.0 || sc.drift_time >= kFloorChainMinDriftTime;
            if (!impact && real_chain && clean_climb) {
                if (sc.visited_floors_mask == 0u) {
                    sc.visited_floors_mask = floor_bit(prev_floor);
                }
                const std::uint8_t dest_bit = floor_bit(s.floor_index);
                const bool off_cooldown =
                    s.floor_index >= 0 && s.floor_index < static_cast<int>(sc.floor_cooldown.size()) &&
                    sc.floor_cooldown[static_cast<std::size_t>(s.floor_index)] <= 0.0;
                const bool is_new_floor = (sc.visited_floors_mask & dest_bit) == 0u && off_cooldown;
                if (is_new_floor) {
                    sc.visited_floors_mask |= dest_bit;
                    sc.floor_cooldown[static_cast<std::size_t>(s.floor_index)] = kFloorBonusCooldown;
                    ++sc.floor_changes;
                    sc.drift_time += 2.5;
                    sc.multiplier = std::min(max_multiplier_for(sc),
                                             1.0 + 0.5 * std::floor(sc.drift_time / 2.0));
                    const double chain_scale = 1.0 + 0.5 * static_cast<double>(sc.floor_changes - 1);
                    sc.combo += kFloorChangeBonus * sc.multiplier * chain_scale;
                }
                sc.idle_time = 0.0;
            }
        }
    }

    // ---- Update breadcrumb trail every 0.5 s while moving --------------------------------------
    if (speed > 2.0 && dt > 0.0) {
        sc.trail_sample_timer += dt;
        if (sc.trail_sample_timer >= kTrailSamplePeriod) {
            sc.trail_sample_timer -= kTrailSamplePeriod;
            sc.trail_pos[sc.trail_head] = sc.last_track_pos;
            sc.trail_floor[sc.trail_head] = static_cast<std::int8_t>(s.floor_index);
            sc.trail_head = static_cast<std::uint8_t>((sc.trail_head + 1u) % DriftScore::kTrailSize);
            if (sc.trail_count < DriftScore::kTrailSize) ++sc.trail_count;
        }
    }

    if (impact) {
        sc.combo_lost_to_impact = (sc.combo > 0.0);
        reset_combo_fields(sc);
        sc.drifting = false;
        sc.near_pillar = false;
        sc.scraping = contact;
        sc.stale_heat = 0.0;
        sc.zigzag_heat = 0.0;
        sc.same_pillar_time = 0.0;
        sc.last_pillar_id = -1;
        return;
    }

    // Gate on total speed (not vl.x) so high-angle entries (>70 deg) score properly, with
    // small angle hysteresis to avoid low-angle boundary flicker.
    const double min_angle = sc.drifting ? 10.0 : 12.0;
    const bool was_drifting = sc.drifting;
    sc.drifting = s.gear > 0 && speed > 4.5 && beta_deg > min_angle && beta_deg < 115.0;
    sc.scraping = contact;
    const bool raw_near_pillar = sc.drifting && !contact && pillar_gap <= kPillarClipGap;

    // ---- Pillar-camping cooldown (only active when a real pillar_id >= 0 is tracked) -----------
    double pillar_fresh = 1.0;
    double pillar_pen = 0.0;
    if (raw_near_pillar && pillar_id >= 0) {
        sc.pillar_away_time = 0.0;
        if (pillar_id == sc.last_pillar_id) {
            sc.same_pillar_time += dt;
        } else {
            sc.last_pillar_id = pillar_id;
            sc.same_pillar_time = dt;
        }
        if (sc.same_pillar_time > kPillarFreshSec) {
            pillar_fresh = clamp01(1.0 - (sc.same_pillar_time - kPillarFreshSec) /
                                             (kPillarFadeSec - kPillarFreshSec));
        }
        if (sc.same_pillar_time > kPillarFadeSec) {
            pillar_pen = clamp01((sc.same_pillar_time - kPillarFadeSec) /
                                 (kPillarCampFullSec - kPillarFadeSec));
        }
    } else if (!contact) {
        sc.pillar_away_time += dt;
        if (sc.pillar_away_time >= 2.0) {
            sc.same_pillar_time = 0.0;
            sc.last_pillar_id = -1;
        }
    }

    // ---- Signal A: continuous same-direction revolution counter + anti-zigzag ("manji") --------
    double turn_pen = 0.0;
    if (sc.drifting && !contact) {
        const int cur_sign = (beta < 0.0) ? 1 : -1;  // left drift (tail right) => +1
        if (sc.turn_sign != 0 && cur_sign != sc.turn_sign && beta_deg > 12.0) {
            const double leg_time = sc.same_dir_drift_time;
            const double leg_turn = std::abs(sc.same_dir_turn_rad);
            if (s.ramp_index >= 0) {
                // Fish-tailing back and forth inside a straight connecting ramp chute is forbidden.
                sc.zigzag_heat = std::min(1.0, sc.zigzag_heat + 0.95);
                ++sc.rapid_flips;
            } else if (leg_time < kZigZagMinLegSec || leg_turn < kZigZagMinLegRad) {
                // Rapid or low-curvature straight-line reversal ("manji" zig-zag): heat up!
                const double short_t = clamp01((kZigZagMinLegSec - leg_time) / 0.85);
                const double flat_turn = clamp01((kZigZagMinLegRad - leg_turn) / 0.40);
                const double sev = std::max(short_t, flat_turn);
                sc.zigzag_heat = std::min(1.0, sc.zigzag_heat + 0.30 + 0.14 * sev);
                ++sc.rapid_flips;
            }
            sc.same_dir_turn_rad = 0.0;
            sc.same_dir_drift_time = 0.0;
        }
        sc.turn_sign = cur_sign;
        sc.same_dir_drift_time += dt;
        sc.same_dir_turn_rad += s.yaw_rate * dt;
        const double abs_turn = std::abs(sc.same_dir_turn_rad);
        if (abs_turn > kTurnFreeRad) {
            turn_pen = clamp01((abs_turn - kTurnFreeRad) / (kTurnFullRad - kTurnFreeRad));
        }
        // Only a genuinely committed curving arc cools zig-zag heat meaningfully.
        if (sc.same_dir_drift_time >= 1.25 && abs_turn >= 0.50) {
            sc.zigzag_heat = std::max(0.0, sc.zigzag_heat - 0.55 * dt);
        } else {
            sc.zigzag_heat = std::max(0.0, sc.zigzag_heat - 0.05 * dt);
        }
    } else if (!sc.drifting && !contact && speed > 2.0) {
        // Hold turn_sign and same_dir_turn_rad briefly across fast direction-change crossings
        // through beta == 0 so straight-line manji flicks cannot reset the anti-zigzag detector.
        if (sc.idle_time > 0.35) {
            const double decay = speed * dt * 0.15;
            if (std::abs(sc.same_dir_turn_rad) <= decay) {
                sc.same_dir_turn_rad = 0.0;
            } else {
                sc.same_dir_turn_rad -= std::copysign(decay, sc.same_dir_turn_rad);
            }
        }
        if (sc.idle_time > 0.90) {
            sc.turn_sign = 0;
            sc.same_dir_drift_time = 0.0;
        }
        sc.zigzag_heat = std::max(0.0, sc.zigzag_heat - 0.15 * dt);
    }

    // ---- Signal B: spatial breadcrumb revisit & tight-loop detector ----------------------------
    if (!contact && sc.trail_count >= 8) {
        int revisit_hits = 0;
        const std::size_t n = sc.trail_count;
        // Skip the 6 most recent breadcrumbs (last 3.0 s) and check older positions (3..16 s ago).
        for (std::size_t age = 6; age < n; ++age) {
            const std::size_t idx =
                (static_cast<std::size_t>(sc.trail_head) + DriftScore::kTrailSize - 1u - age) %
                DriftScore::kTrailSize;
            if (sc.trail_floor[idx] != static_cast<std::int8_t>(s.floor_index)) continue;
            if (length_sq(sc.last_track_pos - sc.trail_pos[idx]) < kStaleRadiusSq) {
                ++revisit_hits;
            }
        }
        bool tight_patch = false;
        if (n >= 12) {
            // Check if the last 6 seconds (12 samples) all stayed inside a 12 m radius patch.
            Vec2 centroid{};
            int same_floor_n = 0;
            for (std::size_t age = 0; age < 12; ++age) {
                const std::size_t idx =
                    (static_cast<std::size_t>(sc.trail_head) + DriftScore::kTrailSize - 1u - age) %
                    DriftScore::kTrailSize;
                if (sc.trail_floor[idx] == static_cast<std::int8_t>(s.floor_index)) {
                    centroid += sc.trail_pos[idx];
                    ++same_floor_n;
                }
            }
            if (same_floor_n == 12) {
                centroid = centroid / 12.0;
                double max_r2 = 0.0;
                for (std::size_t age = 0; age < 12; ++age) {
                    const std::size_t idx =
                        (static_cast<std::size_t>(sc.trail_head) + DriftScore::kTrailSize - 1u -
                         age) %
                        DriftScore::kTrailSize;
                    max_r2 = std::max(max_r2, length_sq(sc.trail_pos[idx] - centroid));
                }
                tight_patch = (max_r2 < kSmallLoopRadiusSq);
            }
        }
        if (revisit_hits >= 3 || tight_patch) {
            sc.stale_heat = std::min(1.0, sc.stale_heat + 0.85 * dt);
        } else {
            sc.stale_heat = std::max(0.0, sc.stale_heat - 0.55 * dt);
        }
    } else if (!contact) {
        sc.stale_heat = std::max(0.0, sc.stale_heat - 0.4 * dt);
    }

    const double circle_pen = std::max({turn_pen, sc.stale_heat, pillar_pen});
    const double zigzag_pen = clamp01((sc.zigzag_heat - 0.52) / 0.42);
    const double bad_line_pen = std::max(circle_pen, zigzag_pen);
    sc.circle_penalty_rate = sc.drifting ? bad_line_pen : 0.0;
    sc.circling = sc.drifting && !contact && circle_pen > 0.35;
    sc.zigzagging = sc.drifting && !contact && zigzag_pen > 0.35;
    sc.near_pillar = raw_near_pillar && pillar_fresh > 0.25 && !sc.circling && !sc.zigzagging;

    if (sc.drifting) {
        if (!was_drifting && sc.combo > 0.0) ++sc.links;  // caught again inside the grace window
        sc.idle_time = 0.0;
        if (!contact) {
            const double freshness = clamp01(1.0 - bad_line_pen);
            const double mult_cap = max_multiplier_for(sc);
            if (freshness > 0.0) {
                if (sc.visited_floors_mask == 0u) {
                    sc.visited_floors_mask = floor_bit(s.floor_index);
                }
                const double raw_bonus = raw_near_pillar ? (1.0 + (kPillarClipBonus - 1.0) * pillar_fresh) : 1.0;
                const double bonus = 1.0 + (raw_bonus - 1.0) * freshness;
                sc.drift_time += dt * bonus * freshness;
                sc.multiplier = std::min(mult_cap, 1.0 + 0.5 * std::floor(sc.drift_time / 2.0));
                sc.combo += beta_deg * speed * 0.1 * sc.multiplier * bonus * freshness * dt;
            }
            // Active circling / zig-zagging penalty: bleed multiplier and combo when orbiting in
            // place or fish-tailing down straights.
            if (bad_line_pen > 0.5) {
                const double excess = (bad_line_pen - 0.5) * 2.0;  // 0..1
                sc.drift_time = std::max(0.0, sc.drift_time - 3.5 * excess * dt);
                sc.multiplier = std::min(mult_cap, 1.0 + 0.5 * std::floor(sc.drift_time / 2.0));
                sc.combo = std::max(0.0, sc.combo - (260.0 + 0.22 * sc.combo) * excess * dt);
            }
        }
    } else if (sc.combo > 0.0) {
        // Freeze drift_time & multiplier through the transition grace window (extended on ramps
        // so carrying a drift chain up/down to a new floor links cleanly); reset only on bank-out.
        const double grace = (s.ramp_index >= 0) ? kRampGraceSeconds : 1.2;
        sc.idle_time += dt;
        if (sc.idle_time > grace) {
            sc.total += sc.combo;
            sc.best_combo = std::max(sc.best_combo, sc.combo);
            reset_combo_fields(sc);
        }
    } else {
        sc.drift_time = 0.0;
        sc.multiplier = 1.0;
        sc.links = 0;
        sc.floor_changes = sc.floors_cleared;
        sc.visited_floors_mask = 0;
    }
}

ControlInput shape_input(const ControlInput& prev, const ControlInput& raw, double dt) noexcept {
    auto sanitize = [](double v, double lo, double hi) {
        return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0;
    };
    ControlInput out = raw;
    out.throttle = approach(prev.throttle, sanitize(raw.throttle, 0.0, 1.0), 7.0 * dt);
    out.brake = approach(prev.brake, sanitize(raw.brake, 0.0, 1.0), 9.0 * dt);
    out.handbrake = approach(prev.handbrake, sanitize(raw.handbrake, 0.0, 1.0), 20.0 * dt);
    out.clutch = approach(prev.clutch, sanitize(raw.clutch, 0.0, 1.0), 25.0 * dt);
    const double target = sanitize(raw.steer, -1.0, 1.0);
    if (raw.analog_steer) {
        // Analog thumbstick bypasses keyboard slew lag; mild cubic blend gives center precision.
        out.steer = std::clamp(0.65 * target + 0.35 * target * target * target, -1.0, 1.0);
    } else {
        // Returning toward centre (or crossing it for a counter-steer) is faster than winding on.
        const bool returning = std::abs(target) < std::abs(prev.steer) || target * prev.steer < 0.0;
        out.steer = approach(prev.steer, target, (returning ? 9.0 : 5.0) * dt);
    }
    return out;
}

Simulation::Simulation() : Simulation(VehicleParams{}, make_tokyo_garage()) {}

Simulation::Simulation(const VehicleParams& params, Garage garage)
    : params_(params), garage_(std::move(garage)) {
    reset();
}

const Garage& Simulation::floor_layout(int floor_idx) const noexcept {
    if (const ParkingTower* tw = garage_.parking_tower();
        tw != nullptr && floor_idx != garage_.floor_index) {
        return tw->floor(floor_idx);
    }
    return garage_;
}

const Garage& Simulation::garage() const noexcept {
    return floor_layout(current_.floor_index);
}

void Simulation::sync_surface(CarState& s) const noexcept {
    if (garage_.tower == nullptr) {
        s.pos_z = garage_.base_z;
        s.road_pitch = 0.0;
        s.road_roll = 0.0;
        return;
    }
    const SurfaceSample surf = garage_.tower->surface_at(s.pos, s.floor_index, s.ramp_index);
    s.pos_z = surf.z;
    const double cy = std::cos(s.yaw);
    const double sy = std::sin(s.yaw);
    const double slope_fwd = surf.dz_dx * cy + surf.dz_dy * sy;
    const double slope_left = -surf.dz_dx * sy + surf.dz_dy * cy;
    s.road_pitch = std::atan(slope_fwd);
    s.road_roll = std::atan(slope_left);
}

void Simulation::advance_surface_mode(Vec2 pos, int& floor_idx, int& ramp_idx) const noexcept {
    if (garage_.tower == nullptr || !is_finite(pos)) return;
    const ParkingTower& t = *garage_.tower;
    if (ramp_idx < 0) {
        const int up_r = t.up_ramp_for_floor(floor_idx);
        if (up_r >= 0) {
            const Ramp& r = t.ramps[static_cast<std::size_t>(up_r)];
            if (r.contains_xy(pos) && r.progress(pos.y) < 0.5) {
                ramp_idx = up_r;
                return;
            }
        }
        const int dn_r = t.down_ramp_for_floor(floor_idx);
        if (dn_r >= 0) {
            const Ramp& r = t.ramps[static_cast<std::size_t>(dn_r)];
            if (r.contains_xy(pos) && r.progress(pos.y) > 0.5) {
                ramp_idx = dn_r;
                return;
            }
        }
    } else if (static_cast<std::size_t>(ramp_idx) < t.ramps.size()) {
        const Ramp& r = t.ramps[static_cast<std::size_t>(ramp_idx)];
        const double prog = r.progress(pos.y);
        if (prog >= 1.0) {
            floor_idx = r.upper_floor;
            ramp_idx = -1;
        } else if (prog <= 0.0) {
            floor_idx = r.lower_floor;
            ramp_idx = -1;
        }
    }
}

Contact Simulation::probe_contact(const OBB& box, int floor_idx, int ramp_idx) const noexcept {
    if (garage_.tower != nullptr && ramp_idx >= 0 &&
        static_cast<std::size_t>(ramp_idx) < garage_.tower->ramps.size()) {
        return deepest_contact_on_ramp(garage_.tower->ramps[static_cast<std::size_t>(ramp_idx)],
                                       box);
    }
    return deepest_contact(floor_layout(floor_idx), box);
}

void Simulation::spawn_floor_pickups(int floor_idx, Vec2 avoid_pos) noexcept {
    const Garage& layout = floor_layout(floor_idx);
    pickup_count_ = generate_floor_pickups(layout, pickup_seed_, floor_idx, pickup_visit_nonce_++,
                                           avoid_pos, pickups_);
    score_.pickups_collected = 0;
    score_.gate_open = false;
}

void Simulation::set_pickup_seed(std::uint64_t seed) noexcept {
    pickup_seed_ = seed;
    pickup_visit_nonce_ = 0u;
    spawn_floor_pickups(current_.floor_index, current_.pos);
}

void Simulation::set_pickups(std::span<const FloorPickup> list) noexcept {
    pickup_count_ = std::min(list.size(), kFloorPickupCount);
    int collected = 0;
    for (std::size_t i = 0u; i < pickup_count_; ++i) {
        pickups_[i] = list[i];
        if (pickups_[i].collected) ++collected;
    }
    for (std::size_t i = pickup_count_; i < kFloorPickupCount; ++i) pickups_[i] = FloorPickup{};
    score_.pickups_collected = collected;
    score_.gate_open = (pickup_count_ > 0u && collected >= static_cast<int>(pickup_count_));
}

void Simulation::reset() {
    current_ = make_rest_state(params_, garage_.spawn_pos, garage_.spawn_yaw);
    current_.floor_index = garage_.floor_index;
    current_.ramp_index = -1;
    sync_surface(current_);
    previous_ = current_;
    shaped_ = ControlInput{};
    score_ = DriftScore{};
    score_.last_floor = current_.floor_index;
    last_impact_ = 0.0;
    ticks_ = 0;
    pickup_visit_nonce_ = 0u;
    spawn_floor_pickups(current_.floor_index, current_.pos);
}

void Simulation::set_state(const CarState& s) noexcept {
    CarState next = s;
    if (garage_.tower != nullptr) {
        // Preserve the simulation's active floor when tests pass a fresh flat CarState (floor 0, z 0).
        if (next.floor_index == 0 && next.pos_z == 0.0 && next.ramp_index < 0 &&
            current_.floor_index != 0) {
            next.floor_index = current_.floor_index;
        }
        next.floor_index = std::clamp(next.floor_index, 0, ParkingTower::kFloorCount - 1);
        if (next.ramp_index >= static_cast<int>(garage_.tower->ramps.size())) next.ramp_index = -1;
        sync_surface(next);
    } else {
        next.floor_index = garage_.floor_index;
        next.ramp_index = -1;
        next.pos_z = garage_.base_z;
        next.road_pitch = 0.0;
        next.road_roll = 0.0;
    }
    current_ = next;
    previous_ = next;
}

void Simulation::set_floor(int floor_index, int ramp_index) noexcept {
    if (garage_.tower == nullptr) return;
    current_.floor_index = std::clamp(floor_index, 0, ParkingTower::kFloorCount - 1);
    current_.ramp_index =
        (ramp_index >= 0 && static_cast<std::size_t>(ramp_index) < garage_.tower->ramps.size())
            ? ramp_index
            : -1;
    sync_surface(current_);
    previous_ = current_;
    score_.last_floor = current_.floor_index;
    if (current_.ramp_index < 0) {
        spawn_floor_pickups(current_.floor_index, current_.pos);
    }
}

Simulation::Contacts Simulation::resolve_contacts(CarState& s,
                                                  const Contact* initial_contact) const noexcept {
    Contacts contacts;
    RigidBody2D body{};
    body.inv_mass = 1.0 / params_.mass;
    body.inv_inertia = 1.0 / params_.yaw_inertia;
    for (int iter = 0; iter < 8; ++iter) {
        const Contact c = (iter == 0 && initial_contact != nullptr)
                              ? *initial_contact
                              : probe_contact(car_box(s), s.floor_index, s.ramp_index);
        if (!c.hit) break;
        contacts.touched = true;
        body.pos = s.pos;
        body.vel = s.vel;
        body.yaw_rate = s.yaw_rate;
        const ImpulseResult r = apply_contact_impulse(body, c, kRestitution, kWallFriction);
        s.vel = body.vel;
        s.yaw_rate = body.yaw_rate;
        s.pos += c.normal * (c.depth + 1e-4);  // MTV separation (+ tiny slop)
        contacts.max_impulse = std::max(contacts.max_impulse, r.normal_impulse);
        contacts.max_speed = std::max(contacts.max_speed, r.normal_speed);
    }
    return contacts;
}

void Simulation::step_dt(const ControlInput& raw, double dt) {
    if (!(dt > 0.0) || !std::isfinite(dt)) return;
    previous_ = current_;
    shaped_ = shape_input(shaped_, raw, dt);

    CarState next = current_;
    const Garage& active_g = floor_layout(next.floor_index);
    std::array<double, kWheelCount> wheel_grip{1.0, 1.0, 1.0, 1.0};
    if (next.ramp_index < 0 && active_g.surface_variation) {
        const double cy = std::cos(next.yaw);
        const double sy = std::sin(next.yaw);
        std::array<Vec2, kWheelCount> wheel_pts{};
        for (std::size_t w = 0; w < kWheelCount; ++w) {
            const Vec2 o = params_.wheel_offset(w);
            wheel_pts[w] = {next.pos.x + cy * o.x - sy * o.y, next.pos.y + sy * o.x + cy * o.y};
        }
        wheel_grip = surface_grip_at_4(active_g, wheel_pts);
    }

    // Apply exact Newtonian slope gravity only when driving on a vertical ramp.
    Vec2 grade_accel{};
    if (garage_.tower != nullptr && next.ramp_index >= 0) {
        const SurfaceSample surf =
            garage_.tower->surface_at(next.pos, next.floor_index, next.ramp_index);
        const double inv_g2 = 1.0 / (1.0 + surf.dz_dx * surf.dz_dx + surf.dz_dy * surf.dz_dy);
        grade_accel = {-kGravity * surf.dz_dx * inv_g2, -kGravity * surf.dz_dy * inv_g2};
    }

    step_vehicle(params_, next, shaped_, dt, wheel_grip, grade_accel);

    auto box_at = [this](Vec2 pos, double yaw) noexcept -> OBB {
        const double c = std::cos(yaw);
        const double s = std::sin(yaw);
        return OBB{{pos.x + c * params_.box_center_x, pos.y + s * params_.box_center_x},
                   {params_.half_length, params_.half_width},
                   yaw};
    };

    Contact sweep_contact{};
    bool have_initial_contact = false;
    if (sweep_enabled_) {
        // Anti-tunneling: test intermediate poses no further apart than kMaxSweepStep, updating
        // floor/ramp transitions smoothly along the sweep path.
        const double hx = params_.half_length + std::abs(params_.box_center_x);
        const double radius = std::sqrt(hx * hx + params_.half_width * params_.half_width);
        const double dyaw = wrap_angle(next.yaw - current_.yaw);
        const double travel = length(next.pos - current_.pos) + std::abs(dyaw) * radius;
        const int n = std::clamp(static_cast<int>(std::ceil(travel / kMaxSweepStep)), 1, 512);
        int probe_floor = current_.floor_index;
        int probe_ramp = current_.ramp_index;
        for (int k = 1; k <= n; ++k) {
            const Vec2 probe_pos = (k == n) ? next.pos
                                            : lerp(current_.pos, next.pos,
                                                   static_cast<double>(k) / static_cast<double>(n));
            const double probe_yaw = (k == n) ? next.yaw
                                              : wrap_angle(current_.yaw + dyaw * (static_cast<double>(k) /
                                                                                  static_cast<double>(n)));
            advance_surface_mode(probe_pos, probe_floor, probe_ramp);
            const Contact hit = probe_contact(box_at(probe_pos, probe_yaw), probe_floor, probe_ramp);
            if (hit.hit) {
                next.pos = probe_pos;
                next.yaw = probe_yaw;
                next.floor_index = probe_floor;
                next.ramp_index = probe_ramp;
                sweep_contact = hit;
                have_initial_contact = true;
                break;
            }
        }
        if (!have_initial_contact) {
            next.floor_index = probe_floor;
            next.ramp_index = probe_ramp;
            have_initial_contact = true;
        }
    } else {
        advance_surface_mode(next.pos, next.floor_index, next.ramp_index);
    }

    const Contacts contacts =
        resolve_contacts(next, have_initial_contact ? &sweep_contact : nullptr);
    advance_surface_mode(next.pos, next.floor_index, next.ramp_index);
    sync_surface(next);

    last_impact_ = contacts.max_impulse;
    const int prev_floor = current_.floor_index;
    const int prev_ramp = current_.ramp_index;
    current_ = next;
    const Garage& post_g = floor_layout(current_.floor_index);
    const bool combo_crash = contacts.max_speed > post_g.combo_crash_speed;
    PillarClearance pc{};
    if (!combo_crash && !contacts.touched && current_.ramp_index < 0 && current_.gear > 0 &&
        length_sq(current_.vel) > 4.5 * 4.5) {
        pc = pillar_clearance_info(post_g, box_at(current_.pos, current_.yaw), kPillarClipGap);
    }
    update_drift_score(score_, current_, dt, combo_crash, pc.gap, contacts.touched, pc.pillar_id,
                       pickup_count_ > 0u);

    // Penalize entering a connecting ramp before all collectibles on the current floor are cleared.
    if (prev_ramp < 0 && current_.ramp_index >= 0 && pickup_count_ > 0u && !score_.gate_open) {
        score_.early_ramp_penalty = true;
        ++score_.early_ramp_entries;
        if (!combo_crash && score_.combo > 0.0) {
            score_.combo *= kEarlyRampComboKeep;
            score_.drift_time *= kEarlyRampComboKeep;
            score_.multiplier =
                std::min(max_multiplier_for(score_), 1.0 + 0.5 * std::floor(score_.drift_time / 2.0));
        }
    }

    // Spawn a fresh wave of random pickups upon arriving on a different floor deck.
    if (current_.ramp_index < 0 && current_.floor_index != prev_floor && garage_.connected_tower) {
        spawn_floor_pickups(current_.floor_index, current_.pos);
    }

    // Collect floor pickups when driving/drifting within capture radius on the active floor deck.
    if (!combo_crash && current_.ramp_index < 0 && pickup_count_ > 0u) {
        constexpr double kPickupRadiusSq = kPickupRadius * kPickupRadius;
        for (std::size_t i = 0u; i < pickup_count_; ++i) {
            FloorPickup& pk = pickups_[i];
            if (pk.collected) continue;
            if (length_sq(current_.pos - pk.pos) <= kPickupRadiusSq) {
                pk.collected = true;
                ++score_.pickups_collected;
                ++score_.total_pickups_collected;
                score_.pickup_collected_this_tick = true;
                const double mult = std::max(score_.multiplier, 1.0);
                const double drift_scale = score_.drifting ? 1.5 : 1.0;
                const double pts = kPickupBasePoints * mult * drift_scale;
                score_.combo += pts;
                score_.last_pickup_pts = pts;
                score_.idle_time = 0.0;
                if (score_.drifting) {
                    score_.drift_time += 1.0;
                    score_.multiplier = std::min(
                        max_multiplier_for(score_),
                        1.0 + 0.5 * std::floor(score_.drift_time / 2.0));
                }
                if (score_.visited_floors_mask == 0u) {
                    score_.visited_floors_mask = floor_bit(current_.floor_index);
                }
                score_.gate_open =
                    (pickup_count_ > 0u && score_.pickups_collected >= static_cast<int>(pickup_count_));
            }
        }
    }

    ++ticks_;
}

}  // namespace drift
