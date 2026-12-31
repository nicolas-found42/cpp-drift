#pragma once

#include "drift/drift_ai.hpp"

namespace drift::curriculum {

// One attempt per episode. Negative means eligible, zero means exhausted or
// disabled, positive counts the remaining 30 Hz decisions (four seconds).
struct Recovery {
    int remaining{};
    Vec2 origin{};

    void start(Vec2 pos) noexcept {
        remaining = 120;
        origin = pos;
    }

    bool terminate(const CarState& st, bool crash, bool stall, bool drifting, bool scraping,
                   double& reward) noexcept {
        if (crash) return true;
        if (remaining < 0 && stall) {
            start(st.pos);
            return false;
        }
        if (remaining <= 0) return stall;
        if (!scraping && st.gear > 0 && length(st.vel) >= 4.5 && length(st.pos - origin) >= 4.0) {
            // Less than the hit penalty, so hitting a wall to earn this loses points.
            reward += drifting ? 3.0 : 1.5;
            remaining = 0;
            return false;
        }
        if (--remaining > 0) return false;
        reward -= 10.0;
        return true;
    }
};

// Start nose-in against an obstacle face, including rotated link walls.
// The caller validates the whole car and its reversing space before use.
inline OBB drill_box(const OBB& obstacle, const VehicleParams& vp, unsigned face, double gap) {
    const double yaw = wrap_angle(obstacle.angle + static_cast<double>(face) * (kPi / 2.0));
    const double extent = (face & 1u) ? obstacle.half.y : obstacle.half.x;
    return {obstacle.center - heading_vec(yaw) * (extent + vp.half_length + gap),
            {vp.half_length, vp.half_width}, yaw};
}

struct Progress {
    bool assisted{};
    bool follow_through{};

    double reward(const DriftScore& score, bool changed, bool fresh_descent) noexcept {
        double bonus = 0.0;
        if (changed) {
            follow_through = score.gate_banked_this_tick && fresh_descent && !assisted;
            if (score.gate_banked_this_tick) bonus += follow_through ? 32.0 : 8.0;
            assisted = false;
        }
        if (score.pickup_collected_this_tick) {
            if (score.gate_open) bonus += 6.0;
            if (follow_through) bonus += 12.0;
            follow_through = false;
        }
        return bonus;
    }
};

}  // namespace drift::curriculum
