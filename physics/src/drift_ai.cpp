#include "drift/drift_ai.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <unordered_set>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define DRIFT_AI_HAS_NEON 1
#endif

namespace drift {

namespace {

constexpr float kAxisMax = 32767.0f;
constexpr std::size_t kFrustumCols = 48;
constexpr std::size_t kRampBins = 24;

float apply_deadzone(float v, float dz) noexcept {
    if (!std::isfinite(v) || std::abs(v) < dz) return 0.0f;
    return (v - std::copysign(dz, v)) / (1.0f - dz);
}

std::int16_t quantize_signed_axis(float v) noexcept {
    if (!std::isfinite(v)) return 0;
    const float clamped = std::clamp(v, -1.0f, 1.0f);
    return static_cast<std::int16_t>(std::lround(clamped * kAxisMax));
}

std::int16_t quantize_trigger_axis(float v) noexcept {
    if (!std::isfinite(v)) return 0;
    const float clamped = std::clamp(v, 0.0f, 1.0f);
    return static_cast<std::int16_t>(std::lround(clamped * kAxisMax));
}

float safe_clamp(double v, double lo, double hi) noexcept {
    if (!std::isfinite(v)) return 0.0f;
    return static_cast<float>(std::clamp(v, lo, hi));
}

float sigmoid_f(float x) noexcept {
    if (!std::isfinite(x)) return 0.5f;
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// Precomputed relative obstacle record shared across all 48 camera-frustum rays per observation.
struct PrecompRayObs {
    double to_x;
    double to_y;
    double r;
    double ro_x;
    double ro_y;
    double hx;
    double hy;
    double c;
    double s;
    bool rotated;
    bool is_pillar;
    bool blocks_upper;
};

double ray_precomp_obb(Vec2 dir, const PrecompRayObs& o) noexcept {
    const double rdx = o.rotated ? (o.c * dir.x + o.s * dir.y) : dir.x;
    const double rdy = o.rotated ? (-o.s * dir.x + o.c * dir.y) : dir.y;

    double tmin = -std::numeric_limits<double>::infinity();
    double tmax = std::numeric_limits<double>::infinity();

    if (std::abs(rdx) < 1e-12) {
        if (std::abs(o.ro_x) > o.hx) return std::numeric_limits<double>::infinity();
    } else {
        const double inv = 1.0 / rdx;
        double t1 = (-o.hx - o.ro_x) * inv;
        double t2 = (o.hx - o.ro_x) * inv;
        if (t1 > t2) std::swap(t1, t2);
        tmin = std::max(tmin, t1);
        tmax = std::min(tmax, t2);
        if (tmax < tmin) return std::numeric_limits<double>::infinity();
    }

    if (std::abs(rdy) < 1e-12) {
        if (std::abs(o.ro_y) > o.hy) return std::numeric_limits<double>::infinity();
    } else {
        const double inv = 1.0 / rdy;
        double t1 = (-o.hy - o.ro_y) * inv;
        double t2 = (o.hy - o.ro_y) * inv;
        if (t1 > t2) std::swap(t1, t2);
        tmin = std::max(tmin, t1);
        tmax = std::min(tmax, t2);
        if (tmax < tmin) return std::numeric_limits<double>::infinity();
    }

    if (tmax < 0.0) return std::numeric_limits<double>::infinity();
    return std::max(tmin, 0.0);
}

// Matches game/meshgen.cpp::add_ramp_barrier_wall(): ascending ramp divider walls on enclosed
// floors rise floor-to-ceiling (blocking eye-level sight), whereas low Jersey barriers and
// upper-deck stair parapets are ~0.95-1.15 m tall.
bool obstacle_blocks_upper_band(const Garage& g, const ParkingTower* tower,
                                const Obstacle& o, bool low_eye) noexcept {
    if (o.kind == ObstacleKind::Pillar) return true;
    if (low_eye) return true;  // Bonnet / low camera sits near barrier height
    if (!g.connected_tower || g.open_air || tower == nullptr) return false;
    if (std::abs(o.box.center.x) < kRampInnerEdgeX - 1.5 || std::abs(o.box.angle) >= 1e-4) {
        return false;
    }
    const int dn = tower->down_ramp_for_floor(g.floor_index);
    if (dn >= 0) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(dn)];
        const bool same_side = (r.on_east && o.box.center.x > 0.0) ||
                               (!r.on_east && o.box.center.x < 0.0);
        if (same_side) return false;  // down-ramp parapet is 1.15 m with open steel rail
    }
    return true;  // full-height ascending ramp enclosure wall
}

PrecompRayObs make_precomp_ray_obs(const Garage& g, const ParkingTower* tower,
                                   const Obstacle& ob, Vec2 origin, bool low_eye) noexcept {
    const OBB& b = ob.box;
    PrecompRayObs dst{};
    dst.to_x = b.center.x - origin.x;
    dst.to_y = b.center.y - origin.y;
    dst.r = b.half.x + b.half.y;
    dst.hx = b.half.x;
    dst.hy = b.half.y;
    dst.is_pillar = (ob.kind == ObstacleKind::Pillar);
    dst.blocks_upper = obstacle_blocks_upper_band(g, tower, ob, low_eye);
    if (b.angle != 0.0) {
        dst.rotated = true;
        dst.c = std::cos(b.angle);
        dst.s = std::sin(b.angle);
        const double ox = -dst.to_x;
        const double oy = -dst.to_y;
        dst.ro_x = dst.c * ox + dst.s * oy;
        dst.ro_y = -dst.s * ox + dst.c * oy;
    } else {
        dst.rotated = false;
        dst.c = 1.0;
        dst.s = 0.0;
        dst.ro_x = -dst.to_x;
        dst.ro_y = -dst.to_y;
    }
    return dst;
}

struct FrustumRayHit {
    double lower_dist{52.0};
    double upper_dist{52.0};
    std::uint8_t lower_kind{0};  // 0 = wall/none, 1 = pillar, 2 = barrier
    std::uint8_t upper_kind{0};  // 0 = wall/none, 1 = pillar, 2 = full-height ramp wall/barrier
};

// Tests whether a ramp's open entrance (or active ramp's exit doorway) is directly visible along
// camera frustum ray `dir` from `eye_xy` with strictly unobstructed line-of-sight (t < occ_dist)
// and within the camera's 3D vertical frustum. Returns +prox for UP ramp, -prox for DOWN ramp,
// or 0.0 when occluded or outside the camera's field of view.
double visible_ramp_portal_along_ray(const ParkingTower* tower, int floor_index,
                                     const Ramp* active_ramp, Vec3f eye, Vec2 car_pos, Vec3f cam_fwd,
                                     Vec3f cam_up, double tan_half_y, double road_z,
                                     Vec2 dir, double occ_dist, double max_vis) noexcept {
    if (tower == nullptr) return 0.0;
    const Vec2 eye_xy{static_cast<double>(eye.x), static_cast<double>(eye.y)};

    double best_t = occ_dist;
    double best_val = 0.0;

    auto check_portal = [&](const Ramp& r, double portal_y, double required_dir_y,
                            double sign_val, bool require_entry_side) noexcept {
        if (dir.y * required_dir_y <= 1e-6) return;
        if (require_entry_side && (eye_xy.y - portal_y) * required_dir_y > 0.5) return;
        const double t = (portal_y - eye_xy.y) / dir.y;
        if (t <= 0.25 || t >= best_t || t >= max_vis) return;
        const double hit_x = eye_xy.x + t * dir.x;
        if (hit_x < r.min_x + 0.20 || hit_x > r.max_x - 0.20) return;

        // Verify the portal doorway ([road_z .. road_z + 2.3 m]) overlaps the 3D vertical frustum.
        const float px = static_cast<float>(hit_x);
        const float py = static_cast<float>(portal_y);
        const Vec3f d_lo{px - eye.x, py - eye.y, static_cast<float>(road_z + 0.15) - eye.z};
        const Vec3f d_hi{px - eye.x, py - eye.y, static_cast<float>(road_z + 2.30) - eye.z};
        const float z_lo = dot3(d_lo, cam_fwd);
        const float z_hi = dot3(d_hi, cam_fwd);
        if (z_lo <= 0.05f && z_hi <= 0.05f) return;
        const float v_lo = (z_lo > 0.05f)
                               ? (dot3(d_lo, cam_up) / (z_lo * static_cast<float>(tan_half_y)))
                               : -2.0f;
        const float v_hi = (z_hi > 0.05f)
                               ? (dot3(d_hi, cam_up) / (z_hi * static_cast<float>(tan_half_y)))
                               : 2.0f;
        if (std::max(v_lo, v_hi) < -1.0f || std::min(v_lo, v_hi) > 1.0f) return;

        best_t = t;
        // Distance between the visible portal doorway pixel and the player's car on screen.
        const double pdx = hit_x - car_pos.x;
        const double pdy = portal_y - car_pos.y;
        const double d_car = std::sqrt(pdx * pdx + pdy * pdy);
        best_val = sign_val / (1.0 + d_car / 14.0);
    };

    if (active_ramp != nullptr) {
        const bool asc = (floor_index == active_ramp->lower_floor);
        const double exit_y = asc ? active_ramp->high_y : active_ramp->low_y;
        const double other_y = asc ? active_ramp->low_y : active_ramp->high_y;
        const double req_dir = (exit_y > other_y) ? 1.0 : -1.0;
        check_portal(*active_ramp, exit_y, req_dir, asc ? 1.0 : -1.0, false);
        return best_val;
    }

    const int up_r = tower->up_ramp_for_floor(floor_index);
    if (up_r >= 0) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(up_r)];
        const double entry_dir = (r.high_y > r.low_y) ? 1.0 : -1.0;
        check_portal(r, r.low_y, entry_dir, +1.0, true);
    }
    const int dn_r = tower->down_ramp_for_floor(floor_index);
    if (dn_r >= 0) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(dn_r)];
        const double entry_dir = (r.low_y > r.high_y) ? 1.0 : -1.0;
        check_portal(r, r.high_y, entry_dir, -1.0, true);
    }
    return best_val;
}

float diff_type_norm(DiffType t) noexcept {
    switch (t) {
        case DiffType::TwoWayLsd: return 0.0f;
        case DiffType::OnePointFiveWayLsd: return 0.33333334f;
        case DiffType::Torsen: return 0.66666669f;
        case DiffType::Spool: return 1.0f;
        case DiffType::Open: return -0.33333334f;
        default: return 0.0f;
    }
}

}  // namespace

VehicleParams apply_driver_setup(VehicleParams params, const DriverSetup& setup) noexcept {
    params.diff = make_diff_preset(setup.diff_type);
    params.engine.map = setup.engine_map;
    params.engine.curve_nm = engine_map_curve(setup.engine_map);
    return params;
}

std::uint16_t float_to_fp16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
    std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 128) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);  // saturate to max finite fp16
    }
    if (exp < -14) {
        if (exp < -24) return sign;
        mant |= 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp);
        const std::uint32_t sub = mant >> (shift + 13u);
        const std::uint32_t rem = mant & ((1u << (shift + 13u)) - 1u);
        const std::uint32_t half = 1u << (shift + 12u);
        const std::uint32_t round_up = (rem > half || (rem == half && (sub & 1u))) ? 1u : 0u;
        return static_cast<std::uint16_t>(sign | (sub + round_up));
    }
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t h_mant = mant >> 13u;
    const std::uint32_t rem = mant & 0x1FFFu;
    const std::uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) ? 1u : 0u;
    const std::uint32_t combined = (h_exp << 10u) + h_mant + round_up;
    return static_cast<std::uint16_t>(sign | std::min<std::uint32_t>(combined, 0x7BFFu));
}

float fp16_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16u;
    const std::uint32_t exp = static_cast<std::uint32_t>((bits >> 10u) & 0x1Fu);
    std::uint32_t mant = static_cast<std::uint32_t>(bits & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        std::uint32_t f_exp = 127u - 14u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1u;
            --f_exp;
        }
        mant &= 0x03FFu;
        return std::bit_cast<float>(sign | (f_exp << 23u) | (mant << 13u));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13u));
    }
    const std::uint32_t f_exp = exp + (127u - 15u);
    return std::bit_cast<float>(sign | (f_exp << 23u) | (mant << 13u));
}

void mirror_observation(std::span<float, kAiObsDim> o) noexcept {
    // 1) Odd-parity scalar channels (lateral kinematics, steer, G-ball lat, load L-R, stick X,
    //    camera look-yaw & relative yaw, and visible screen-X centroids).
    constexpr std::array<std::size_t, 15> kFlipIdx{
        2, 3, 6, 7, 13,              // v_lat, sin(beta), yaw_rate, steer_angle, accel_lat
        50, 51,                      // rear & front L-R load balance
        52, 57, 59, 61,              // prev left_stick_x, right_stick_x, cam look_yaw, sin(cam_rel_yaw)
        242, 248, 252, 254,          // screen-X of closest visible pickup, pillar, visible up/down ramp
    };
    for (std::size_t idx : kFlipIdx) o[idx] = -o[idx];

    // 2) 4-corner G telemetry [32..47]: swap FL[32..35] <-> FR[36..39] and RL[40..43] <-> RR[44..47].
    for (std::size_t k = 0; k < 4; ++k) {
        std::swap(o[32 + k], o[36 + k]);
        std::swap(o[40 + k], o[44 + k]);
    }

    // 3) 48-col camera frustum lower depth [68..115]: reverse left <-> right.
    for (std::size_t i = 0; i < kFrustumCols / 2; ++i) {
        std::swap(o[68 + i], o[68 + (kFrustumCols - 1 - i)]);
    }

    // 4a) 24-bin camera frustum upper depth [116..139]: reverse left <-> right.
    for (std::size_t i = 0; i < kRampBins / 2; ++i) {
        std::swap(o[116 + i], o[116 + (kRampBins - 1 - i)]);
    }

    // 4b) 24-bin camera frustum visible floor pickups [140..163]: reverse left <-> right.
    for (std::size_t i = 0; i < kRampBins / 2; ++i) {
        std::swap(o[140 + i], o[140 + (kRampBins - 1 - i)]);
    }

    // 5) 48-col camera frustum visible surface class [164..211]: reverse left <-> right.
    for (std::size_t i = 0; i < kFrustumCols / 2; ++i) {
        std::swap(o[164 + i], o[164 + (kFrustumCols - 1 - i)]);
    }

    // 6) 24-bin camera frustum visible ramp portals [212..235]: reverse left <-> right.
    for (std::size_t i = 0; i < kRampBins / 2; ++i) {
        std::swap(o[212 + i], o[212 + (kRampBins - 1 - i)]);
    }

    // 7) 4-strip screen min clearances [236..239]: reverse left <-> right.
    //    ([240..241] HUD pickup progress & gate-open, [243] pickup prox are even; [242] flipped above.)
    for (std::size_t i = 0; i < 2; ++i) {
        std::swap(o[236 + i], o[239 - i]);
    }

    // 8) Left/right screen half open-space averages [244] <-> [245].
    std::swap(o[244], o[245]);
}

ControlInput ControllerAdapter::to_control_input(const ControllerInput& pad) noexcept {
    ControlInput in{};
    const float raw_sx = static_cast<float>(pad.left_stick_x) / kAxisMax;
    const float sx = apply_deadzone(raw_sx, kStickDeadzone);
    if (std::abs(sx) > 0.0f) {
        in.steer = std::clamp(-static_cast<double>(sx), -1.0, 1.0);
        in.analog_steer = true;
    }

    const float raw_rt = static_cast<float>(std::max<std::int16_t>(pad.right_trigger, 0)) / kAxisMax;
    const float raw_lt = static_cast<float>(std::max<std::int16_t>(pad.left_trigger, 0)) / kAxisMax;
    in.throttle = std::clamp(static_cast<double>(apply_deadzone(raw_rt, kTriggerDeadzone)), 0.0, 1.0);
    in.brake = std::clamp(static_cast<double>(apply_deadzone(raw_lt, kTriggerDeadzone)), 0.0, 1.0);
    in.handbrake = pad.button_a ? 1.0 : 0.0;
    in.clutch = pad.button_x ? 1.0 : 0.0;

    const bool lb_edge = pad.button_lb && !prev_lb;
    const bool rb_edge = pad.button_rb && !prev_rb;
    prev_lb = pad.button_lb;
    prev_rb = pad.button_rb;
    if (rb_edge && !lb_edge) {
        in.shift = 1;
    } else if (lb_edge && !rb_edge) {
        in.shift = -1;
    }
    return in;
}

bool ControllerAdapter::apply_camera_input(const ControllerInput& pad,
                                           PlayerCamera& camera) noexcept {
    const float raw_rx = static_cast<float>(pad.right_stick_x) / kAxisMax;
    const float raw_ry = static_cast<float>(pad.right_stick_y) / kAxisMax;
    const float rx = apply_deadzone(raw_rx, kStickDeadzone);
    const float ry = apply_deadzone(raw_ry, kStickDeadzone);
    const bool y_edge = pad.button_y && !prev_y;
    prev_y = pad.button_y;
    if (y_edge) {
        camera.cycle_driving_mode();
    }
    camera.set_user_control(rx, ry);
    return y_edge;
}

void extract_observation(const Simulation& sim, const CameraView& cam_view,
                         const ControllerInput& prev_pad,
                         std::span<float, kAiObsDim> out) noexcept {
    std::fill(out.begin(), out.end(), 0.0f);

    const CarState& s = sim.state();
    const VehicleParams& vp = sim.params();
    const DriftScore& sc = sim.score();
    const Garage& g = sim.garage();

    const double yaw = std::isfinite(s.yaw) ? s.yaw : 0.0;
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    const double vx_w = std::isfinite(s.vel.x) ? s.vel.x : 0.0;
    const double vy_w = std::isfinite(s.vel.y) ? s.vel.y : 0.0;
    const double v_long = cy * vx_w + sy * vy_w;
    const double v_lat = -sy * vx_w + cy * vy_w;
    const double speed = std::sqrt(vx_w * vx_w + vy_w * vy_w);
    const double beta = body_slip_angle(s);
    const double beta_deg = std::abs(beta) * (180.0 / kPi);

    // [0..15] Visible speedometer, tachometer, gear, boost, slip bar, G-ball & car motion.
    out[0] = safe_clamp(speed / 25.0, 0.0, 2.0);
    out[1] = safe_clamp(v_long / 25.0, -2.0, 2.0);
    out[2] = safe_clamp(v_lat / 25.0, -2.0, 2.0);
    out[3] = safe_clamp(std::sin(beta), -1.0, 1.0);
    out[4] = safe_clamp(std::cos(beta), -1.0, 1.0);
    out[5] = safe_clamp(beta_deg / 115.0, 0.0, 1.5);
    out[6] = safe_clamp(s.yaw_rate / 4.0, -2.0, 2.0);
    out[7] = safe_clamp(s.steer_angle / std::max(vp.max_steer, 1e-3), -1.0, 1.0);
    out[8] = safe_clamp((s.engine_rpm - 4500.0) / 4000.0, -1.5, 1.5);
    out[9] = safe_clamp(s.boost, 0.0, 1.0);
    out[10] = safe_clamp(static_cast<double>(s.gear) / 5.0, -0.2, 1.0);
    out[11] = (std::isfinite(s.engine_rpm) && s.engine_rpm > vp.engine.redline_rpm) ? 1.0f : 0.0f;
    out[12] = safe_clamp(s.accel_long / (1.2 * 9.81), -2.0, 2.0);
    out[13] = safe_clamp(s.accel_lat / (1.2 * 9.81), -2.0, 2.0);
    out[14] = s.manual ? 1.0f : 0.0f;
    out[15] = (s.handbrake > 0.5) ? 1.0f : 0.0f;

    // [16..31] Visible HUD score panel & binary center banners (ZERO hidden heats/timers!).
    const double steer_deg = s.steer_angle * (180.0 / kPi);
    const bool hud_counter =
        (s.steer_angle * s.yaw_rate * v_long < 0.0) &&
        std::abs(steer_deg) > 1.0 && std::abs(s.yaw_rate) > 0.05 && std::abs(v_long) > 1.0;
    out[16] = sc.drifting ? 1.0f : 0.0f;
    out[17] = sc.near_pillar ? 1.0f : 0.0f;
    out[18] = sc.scraping ? 1.0f : 0.0f;
    out[19] = sc.circling ? 1.0f : 0.0f;
    out[20] = sc.zigzagging ? 1.0f : 0.0f;
    out[21] = (sc.combo > 0.0 && !sc.drifting) ? 1.0f : 0.0f;  // HUD "LINK IT"
    out[22] = safe_clamp(sc.multiplier / kMaxTowerMultiplier, 0.0, 1.2);
    out[23] = safe_clamp(std::log1p(std::max(0.0, sc.combo)) / 11.0, 0.0, 1.5);
    out[24] = safe_clamp(std::log1p(std::max(0.0, sc.total)) / 11.0, 0.0, 1.5);
    out[25] = safe_clamp(static_cast<double>(sc.links) / 10.0, 0.0, 1.5);
    out[26] = safe_clamp(static_cast<double>(sc.floor_changes) / 6.0, 0.0, 1.2);
    out[27] = (s.ramp_index >= 0) ? 1.0f : 0.0f;  // HUD "ON RAMP"
    out[28] = safe_clamp(static_cast<double>(s.floor_index) / 6.0, 0.0, 1.0);  // HUD "B2F..RF"
    out[29] = g.open_air ? 1.0f : 0.0f;  // Rooftop sky vs concrete ceiling
    out[30] = sc.combo_lost_to_impact ? 1.0f : 0.0f;  // HUD "CRASH!"
    out[31] = hud_counter ? 1.0f : 0.0f;  // HUD telemetry "COUNTER" vs "STEER"

    // [32..51] Visible G-key Telemetry overlay & always-on 4-pad LOAD widget (exact hud.cpp parity).
    const double nom_corner_load = std::max(0.25 * vp.mass * 9.81, 100.0);
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        const std::size_t wb = 32u + w * 4u;
        out[wb + 0] = safe_clamp(s.load[w] / nom_corner_load, 0.0, 2.5);
        out[wb + 1] = safe_clamp(s.utilization[w], 0.0, 1.0);
        out[wb + 2] = (s.combined_slip[w] > 1.0) ? 1.0f : 0.0f;  // red vs cyan/amber bar
        out[wb + 3] = safe_clamp(std::abs(s.slip_angle[w]) / 1.5, 0.0, 1.2);  // unsigned DEG
    }
    const double front_load_sum = std::max(s.load[FL] + s.load[FR], 100.0);
    const double rear_load_sum = std::max(s.load[RL] + s.load[RR], 100.0);
    const double total_load = std::max(front_load_sum + rear_load_sum, 100.0);
    out[48] = safe_clamp(std::abs(s.diff_lock_nm) / 400.0, 0.0, 1.5);  // HUD "LSD NNN NM"
    out[49] = safe_clamp((rear_load_sum - front_load_sum) / total_load, -1.0, 1.0);
    out[50] = safe_clamp((s.load[RR] - s.load[RL]) / rear_load_sum, -1.0, 1.0);
    out[51] = safe_clamp((s.load[FR] - s.load[FL]) / front_load_sum, -1.0, 1.0);

    // [52..67] Controller proprioception, active camera state, and in-game car settings.
    const Vec2 car_pos = is_finite(s.pos) ? s.pos : Vec2{};
    const double road_z = std::isfinite(s.pos_z) ? s.pos_z : g.base_z;
    const Vec3f eye{
        std::isfinite(cam_view.eye.x) ? cam_view.eye.x : static_cast<float>(car_pos.x - cy * 6.0),
        std::isfinite(cam_view.eye.y) ? cam_view.eye.y : static_cast<float>(car_pos.y - sy * 6.0),
        std::isfinite(cam_view.eye.z) ? cam_view.eye.z : static_cast<float>(road_z + 2.0),
    };
    const Vec3f look{
        std::isfinite(cam_view.look.x) ? cam_view.look.x : static_cast<float>(car_pos.x + cy * 1.2),
        std::isfinite(cam_view.look.y) ? cam_view.look.y : static_cast<float>(car_pos.y + sy * 1.2),
        std::isfinite(cam_view.look.z) ? cam_view.look.z : static_cast<float>(road_z + 0.8),
    };
    const Vec3f raw_fwd = look - eye;
    const Vec3f cam_fwd = (length3(raw_fwd) > 1e-5f)
                              ? normalize3(raw_fwd)
                              : Vec3f{static_cast<float>(cy), static_cast<float>(sy), 0.0f};
    Vec3f cam_right = cross3(cam_fwd, Vec3f{0.0f, 0.0f, 1.0f});
    if (length3(cam_right) > 1e-5f) {
        cam_right = normalize3(cam_right);
    } else {
        cam_right = {static_cast<float>(sy), static_cast<float>(-cy), 0.0f};
    }
    const Vec3f cam_up = normalize3(cross3(cam_right, cam_fwd));

    const double fwd_xy_len = std::hypot(static_cast<double>(cam_fwd.x), static_cast<double>(cam_fwd.y));
    const Vec2 fwd_xy = (fwd_xy_len > 1e-5)
                            ? Vec2{static_cast<double>(cam_fwd.x) / fwd_xy_len,
                                   static_cast<double>(cam_fwd.y) / fwd_xy_len}
                            : Vec2{cy, sy};
    const Vec2 right_xy{fwd_xy.y, -fwd_xy.x};  // screen right in plan coordinates

    const double fovy = std::clamp(
        std::isfinite(cam_view.fov_y) ? static_cast<double>(cam_view.fov_y) : 1.08,
        static_cast<double>(PlayerCamera::kMinVerticalFov),
        static_cast<double>(PlayerCamera::kMaxVerticalFov));
    const double aspect = std::clamp(
        std::isfinite(cam_view.aspect) ? static_cast<double>(cam_view.aspect) : (16.0 / 9.0),
        0.5, 3.0);
    const double tan_half_y = std::tan(0.5 * fovy);
    const double tan_half_x = tan_half_y * aspect;
    const double fov_horiz = 2.0 * std::atan(tan_half_x);

    const double cam_yaw = std::atan2(fwd_xy.y, fwd_xy.x);
    const double cam_rel_yaw = wrap_angle(cam_yaw - yaw);
    const double cam_dist = std::hypot(static_cast<double>(eye.x) - car_pos.x,
                                       static_cast<double>(eye.y) - car_pos.y);

    out[52] = safe_clamp(static_cast<double>(prev_pad.left_stick_x) / kAxisMax, -1.0, 1.0);
    out[53] = safe_clamp(static_cast<double>(prev_pad.right_trigger) / kAxisMax, 0.0, 1.0);
    out[54] = safe_clamp(static_cast<double>(prev_pad.left_trigger) / kAxisMax, 0.0, 1.0);
    out[55] = prev_pad.button_a ? 1.0f : 0.0f;
    out[56] = prev_pad.button_x ? 1.0f : 0.0f;
    out[57] = safe_clamp(static_cast<double>(prev_pad.right_stick_x) / kAxisMax, -1.0, 1.0);
    out[58] = safe_clamp(static_cast<double>(prev_pad.right_stick_y) / kAxisMax, -1.0, 1.0);
    out[59] = safe_clamp(static_cast<double>(cam_view.look_yaw) /
                             static_cast<double>(PlayerCamera::kMaxChaseLookYaw),
                         -1.0, 1.0);
    out[60] = safe_clamp(static_cast<double>(cam_view.zoom), -1.0, 1.0);
    out[61] = safe_clamp(std::sin(cam_rel_yaw), -1.0, 1.0);
    out[62] = safe_clamp(std::cos(cam_rel_yaw), -1.0, 1.0);
    out[63] = safe_clamp(cam_dist / 10.0, 0.0, 1.2);
    out[64] = safe_clamp(fov_horiz / 2.2, 0.0, 1.2);
    out[65] = safe_clamp((static_cast<double>(eye.z) - road_z) / 3.0, 0.0, 1.2);
    out[66] = diff_type_norm(vp.diff.type);
    out[67] = (vp.engine.map == EngineMap::StreetTune) ? 1.0f : 0.0f;

    // [68..255] STRICT 3D CAMERA-FRUSTUM RETINA (188 channels).
    // Every ray starts at `eye` and stays strictly inside [-fov_horiz/2, +fov_horiz/2].
    // Nothing behind the camera, outside the screen FOV, or behind walls/pillars can leak here.
    const Vec2 eye_xy{static_cast<double>(eye.x), static_cast<double>(eye.y)};
    const double max_vis = g.open_air ? 65.0 : 52.0;  // matches dark garage fog visibility
    const bool low_eye = (static_cast<double>(eye.z) <= road_z + 1.15);

    const ParkingTower* tower = sim.tower();
    const Ramp* active_ramp =
        (tower != nullptr && s.ramp_index >= 0 &&
         s.ramp_index < static_cast<int>(tower->ramps.size()))
            ? &tower->ramps[static_cast<std::size_t>(s.ramp_index)]
            : nullptr;

    std::array<double, 16> wall_sd_buf{};
    struct FrustumObsCand {
        PrecompRayObs o{};
        double min_t{0.0};
        std::uint8_t col_lo{0};
        std::uint8_t col_hi{static_cast<std::uint8_t>(kFrustumCols - 1u)};
    };
    std::array<FrustumObsCand, 128> obs_buf{};
    const std::size_t n_walls = std::min(g.walls.size(), wall_sd_buf.size());
    std::size_t n_obs = 0;
    std::size_t obs_overflow_start = g.obstacles.size();
    const double inv_tan_half_x = 1.0 / std::max(tan_half_x, 1e-6);

    auto project_disk_cols = [&](double to_x, double to_y, double r, double& min_t_out,
                                 std::uint8_t& c_lo, std::uint8_t& c_hi) noexcept -> bool {
        const double zf = to_x * fwd_xy.x + to_y * fwd_xy.y;
        if (zf + r <= 0.0) return false;
        const double xr = to_x * right_xy.x + to_y * right_xy.y;
        const double d2 = zf * zf + xr * xr;
        if (zf <= r || d2 <= r * r + 1e-9) {
            min_t_out = 0.0;
            c_lo = 0u;
            c_hi = static_cast<std::uint8_t>(kFrustumCols - 1u);
            return true;
        }
        const double d = std::sqrt(d2);
        min_t_out = std::max(0.0, d - r);
        if (min_t_out >= max_vis) return false;
        const double len_t = std::sqrt(d2 - r * r);
        const double tz_l = zf * len_t + xr * r;
        const double tx_l = xr * len_t - zf * r;
        const double u_lo = (tz_l <= 1e-9) ? -1.0 : ((tx_l / tz_l) * inv_tan_half_x);
        const double tz_r = zf * len_t - xr * r;
        const double tx_r = xr * len_t + zf * r;
        const double u_hi = (tz_r <= 1e-9) ? 1.0 : ((tx_r / tz_r) * inv_tan_half_x);
        if (u_hi < -1.0 || u_lo > 1.0) return false;
        constexpr double kColsF = static_cast<double>(kFrustumCols);
        const int ilo = std::clamp(
            static_cast<int>(std::floor((u_lo + 1.0) * 0.5 * kColsF - 0.5)) - 1,
            0, static_cast<int>(kFrustumCols) - 1);
        const int ihi = std::clamp(
            static_cast<int>(std::ceil((u_hi + 1.0) * 0.5 * kColsF - 0.5)) + 1,
            0, static_cast<int>(kFrustumCols) - 1);
        c_lo = static_cast<std::uint8_t>(ilo);
        c_hi = static_cast<std::uint8_t>(ihi);
        return true;
    };

    if (active_ramp == nullptr) {
        for (std::size_t wi = 0; wi < n_walls; ++wi) {
            wall_sd_buf[wi] = dot(g.walls[wi].normal, eye_xy) - g.walls[wi].offset;
        }
        for (std::size_t oi = 0; oi < g.obstacles.size(); ++oi) {
            const OBB& b = g.obstacles[oi].box;
            const double to_x = b.center.x - eye_xy.x;
            const double to_y = b.center.y - eye_xy.y;
            const double r = b.half.x + b.half.y;
            if (std::abs(to_x) > max_vis + r || std::abs(to_y) > max_vis + r) continue;
            double min_t = 0.0;
            std::uint8_t c_lo = 0u, c_hi = static_cast<std::uint8_t>(kFrustumCols - 1u);
            if (!project_disk_cols(to_x, to_y, r, min_t, c_lo, c_hi)) continue;
            if (n_obs == obs_buf.size()) {
                obs_overflow_start = oi;
                break;
            }
            obs_buf[n_obs++] = {make_precomp_ray_obs(g, tower, g.obstacles[oi], eye_xy, low_eye),
                                min_t, c_lo, c_hi};
        }
        // Front-to-back insertion sort on visible frustum candidates for early-Z occlusion culling.
        for (std::size_t i = 1; i < n_obs; ++i) {
            const FrustumObsCand key = obs_buf[i];
            std::size_t j = i;
            while (j > 0 && obs_buf[j - 1].min_t > key.min_t) {
                obs_buf[j] = obs_buf[j - 1];
                --j;
            }
            obs_buf[j] = key;
        }
    }

    // 1. Precompute 48 frustum column directions and initialize hits against perimeter/chute walls.
    std::array<double, kFrustumCols> col_u{};
    std::array<Vec2, kFrustumCols> col_dir{};
    std::array<FrustumRayHit, kFrustumCols> col_hits{};
    if (active_ramp != nullptr) {
        const std::array<Wall, 4> chute_walls{{
            {{1.0, 0.0}, active_ramp->min_x},
            {{-1.0, 0.0}, -active_ramp->max_x},
            {{0.0, 1.0}, -kTowerHalfY},
            {{0.0, -1.0}, -kTowerHalfY},
        }};
        std::array<double, 4> chute_sd{};
        for (std::size_t wi = 0; wi < 4u; ++wi) {
            chute_sd[wi] = dot(chute_walls[wi].normal, eye_xy) - chute_walls[wi].offset;
        }
        for (std::size_t i = 0; i < kFrustumCols; ++i) {
            const double u = -1.0 + 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(kFrustumCols);
            col_u[i] = u;
            const double ux = u * tan_half_x;
            const double rx = fwd_xy.x + ux * right_xy.x;
            const double ry = fwd_xy.y + ux * right_xy.y;
            const double inv_l = 1.0 / std::sqrt(rx * rx + ry * ry);
            const Vec2 dir{rx * inv_l, ry * inv_l};
            col_dir[i] = dir;
            double best = max_vis;
            for (std::size_t wi = 0; wi < 4u; ++wi) {
                const double sd = chute_sd[wi];
                if (sd <= 0.0) {
                    best = 0.0;
                    break;
                }
                const double denom = dot(chute_walls[wi].normal, dir);
                if (denom < -1e-9) {
                    const double t = sd / (-denom);
                    if (t < best) best = t;
                }
            }
            col_hits[i] = {best, best, 0u, 0u};
        }
    } else {
        for (std::size_t i = 0; i < kFrustumCols; ++i) {
            const double u = -1.0 + 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(kFrustumCols);
            col_u[i] = u;
            const double ux = u * tan_half_x;
            const double rx = fwd_xy.x + ux * right_xy.x;
            const double ry = fwd_xy.y + ux * right_xy.y;
            const double inv_l = 1.0 / std::sqrt(rx * rx + ry * ry);
            const Vec2 dir{rx * inv_l, ry * inv_l};
            col_dir[i] = dir;
            double best_wall = max_vis;
            for (std::size_t wi = 0; wi < n_walls; ++wi) {
                const double sd = wall_sd_buf[wi];
                if (sd <= 0.0) {
                    best_wall = 0.0;
                    break;
                }
                const double denom = dot(g.walls[wi].normal, dir);
                if (denom < -1e-9) {
                    const double t = sd / (-denom);
                    if (t < best_wall) best_wall = t;
                }
            }
            if (best_wall > 0.0) {
                for (std::size_t wi = n_walls; wi < g.walls.size(); ++wi) {
                    const double sd = dot(g.walls[wi].normal, eye_xy) - g.walls[wi].offset;
                    if (sd <= 0.0) {
                        best_wall = 0.0;
                        break;
                    }
                    const double denom = dot(g.walls[wi].normal, dir);
                    if (denom < -1e-9) {
                        const double t = sd / (-denom);
                        if (t < best_wall) best_wall = t;
                    }
                }
            }
            col_hits[i] = {best_wall, best_wall, 0u, 0u};
        }

        // 2. Angular-interval bucketed obstacle tests with front-to-back early-Z rejection.
        auto apply_obs = [&](const PrecompRayObs& o, double min_t, std::uint8_t c_lo,
                             std::uint8_t c_hi) noexcept {
            const std::uint8_t k = o.is_pillar ? 1u : 2u;
            for (std::size_t c = c_lo; c <= c_hi; ++c) {
                FrustumRayHit& hit = col_hits[c];
                const double max_need = o.blocks_upper ? hit.upper_dist : hit.lower_dist;
                if (min_t >= max_need) continue;
                const Vec2& dir = col_dir[c];
                const double proj = o.to_x * dir.x + o.to_y * dir.y;
                if (proj < -o.r || proj - o.r > max_need) continue;
                const double perp_d = std::abs(o.to_x * dir.y - o.to_y * dir.x);
                if (perp_d > o.r) continue;
                const double t = ray_precomp_obb(dir, o);
                if (t < hit.lower_dist) {
                    hit.lower_dist = t;
                    hit.lower_kind = k;
                }
                if (o.blocks_upper && t < hit.upper_dist) {
                    hit.upper_dist = t;
                    hit.upper_kind = k;
                }
            }
        };
        for (std::size_t oi = 0; oi < n_obs; ++oi) {
            apply_obs(obs_buf[oi].o, obs_buf[oi].min_t, obs_buf[oi].col_lo, obs_buf[oi].col_hi);
        }
        for (std::size_t oi = obs_overflow_start; oi < g.obstacles.size(); ++oi) {
            const OBB& b = g.obstacles[oi].box;
            const double to_x = b.center.x - eye_xy.x;
            const double to_y = b.center.y - eye_xy.y;
            const double r = b.half.x + b.half.y;
            if (std::abs(to_x) > max_vis + r || std::abs(to_y) > max_vis + r) continue;
            double min_t = 0.0;
            std::uint8_t c_lo = 0u, c_hi = static_cast<std::uint8_t>(kFrustumCols - 1u);
            if (!project_disk_cols(to_x, to_y, r, min_t, c_lo, c_hi)) continue;
            apply_obs(make_precomp_ray_obs(g, tower, g.obstacles[oi], eye_xy, low_eye),
                      min_t, c_lo, c_hi);
        }
    }

    // 3. Hoisted ramp portal projection: test ONLY the columns overlapping visible portal spans!
    std::array<double, kRampBins> bin_ramp_val{};
    bin_ramp_val.fill(0.0);
    if (tower != nullptr) {
        auto project_portal_cols = [&](const Ramp& r, double portal_y, std::uint8_t& c_lo,
                                       std::uint8_t& c_hi) noexcept -> bool {
            const double dx0 = (r.min_x + 0.20) - eye_xy.x;
            const double dy0 = portal_y - eye_xy.y;
            const double dx1 = (r.max_x - 0.20) - eye_xy.x;
            const double dy1 = dy0;
            const double z0 = dx0 * fwd_xy.x + dy0 * fwd_xy.y;
            const double z1 = dx1 * fwd_xy.x + dy1 * fwd_xy.y;
            if (z0 <= 0.05 && z1 <= 0.05) return false;
            if (z0 <= 0.05 || z1 <= 0.05) {
                c_lo = 0u;
                c_hi = static_cast<std::uint8_t>(kFrustumCols - 1u);
                return true;
            }
            const double u0 = ((dx0 * right_xy.x + dy0 * right_xy.y) / z0) * inv_tan_half_x;
            const double u1 = ((dx1 * right_xy.x + dy1 * right_xy.y) / z1) * inv_tan_half_x;
            const double u_lo = std::min(u0, u1);
            const double u_hi = std::max(u0, u1);
            if (u_hi < -1.0 || u_lo > 1.0) return false;
            constexpr double kColsF = static_cast<double>(kFrustumCols);
            c_lo = static_cast<std::uint8_t>(std::clamp(
                static_cast<int>(std::floor((u_lo + 1.0) * 0.5 * kColsF - 0.5)) - 1,
                0, static_cast<int>(kFrustumCols) - 1));
            c_hi = static_cast<std::uint8_t>(std::clamp(
                static_cast<int>(std::ceil((u_hi + 1.0) * 0.5 * kColsF - 0.5)) + 1,
                0, static_cast<int>(kFrustumCols) - 1));
            return true;
        };
        std::uint64_t portal_col_mask = 0ULL;
        auto mark_range = [&](std::uint8_t c_lo, std::uint8_t c_hi) noexcept {
            for (std::size_t c = c_lo; c <= c_hi; ++c) portal_col_mask |= (1ULL << c);
        };
        if (active_ramp != nullptr) {
            const bool asc = (s.floor_index == active_ramp->lower_floor);
            const double exit_y = asc ? active_ramp->high_y : active_ramp->low_y;
            std::uint8_t lo = 0u, hi = 0u;
            if (project_portal_cols(*active_ramp, exit_y, lo, hi)) mark_range(lo, hi);
        } else {
            const int up_r = tower->up_ramp_for_floor(s.floor_index);
            if (up_r >= 0) {
                const Ramp& r = tower->ramps[static_cast<std::size_t>(up_r)];
                std::uint8_t lo = 0u, hi = 0u;
                if (project_portal_cols(r, r.low_y, lo, hi)) mark_range(lo, hi);
            }
            const int dn_r = tower->down_ramp_for_floor(s.floor_index);
            if (dn_r >= 0) {
                const Ramp& r = tower->ramps[static_cast<std::size_t>(dn_r)];
                std::uint8_t lo = 0u, hi = 0u;
                if (project_portal_cols(r, r.high_y, lo, hi)) mark_range(lo, hi);
            }
        }
        while (portal_col_mask != 0ULL) {
            const std::size_t i = static_cast<std::size_t>(std::countr_zero(portal_col_mask));
            portal_col_mask &= (portal_col_mask - 1ULL);
            const double rv = visible_ramp_portal_along_ray(
                tower, s.floor_index, active_ramp, eye, car_pos, cam_fwd, cam_up, tan_half_y,
                road_z, col_dir[i], col_hits[i].lower_dist, max_vis);
            const std::size_t b = i >> 1u;
            if (std::abs(rv) > std::abs(bin_ramp_val[b])) {
                bin_ramp_val[b] = rv;
            }
        }
    }

    std::array<double, kFrustumCols> col_lower_d{};
    std::array<double, kFrustumCols> col_pillar_d{};
    std::array<float, kFrustumCols> col_upper_prox{};
    col_pillar_d.fill(max_vis + 1.0);

    double best_pillar_d = max_vis + 1.0;
    int pillar_cols_vis = 0;

    for (std::size_t i = 0; i < kFrustumCols; ++i) {
        const Vec2& dir = col_dir[i];
        const FrustumRayHit& hit = col_hits[i];

        // Measure visible surface-to-car separation strictly from the unoccluded hit point seen
        // by camera ray `i` (what a gamer gauges between their car and the visible wall/pillar
        // on screen, eliminating the chase-camera +9 m offset compression without leaking any
        // occluded or out-of-frustum geometry).
        auto vis_car_dist = [&](double ray_t) noexcept {
            if (ray_t >= max_vis) return max_vis;
            const double dx = (eye_xy.x + dir.x * ray_t) - car_pos.x;
            const double dy = (eye_xy.y + dir.y * ray_t) - car_pos.y;
            return std::min(max_vis, std::sqrt(dx * dx + dy * dy));
        };
        const double d_car_lo = vis_car_dist(hit.lower_dist);
        const double d_car_up = vis_car_dist(hit.upper_dist);
        col_lower_d[i] = d_car_lo;

        // [68..115] Lower-band visible proximity to car (occluded by walls, pillars, and barriers).
        out[68u + i] = static_cast<float>(1.0 / (1.0 + d_car_lo / 6.0));
        col_upper_prox[i] = static_cast<float>(1.0 / (1.0 + d_car_up / 6.0));

        // [164..211] Visible semantic surface class in column i (strictly unoccluded!).
        float surf_sig = 0.0f;
        if (hit.lower_kind == 2u && hit.lower_dist < hit.upper_dist - 0.05) {
            // Low concrete barrier visible in front of farther wall/pillar.
            surf_sig = -static_cast<float>(1.0 / (1.0 + d_car_lo / 6.0));
        } else if (hit.upper_kind == 1u) {
            // Hazard-striped structural pillar visible directly in column i.
            surf_sig = static_cast<float>(1.0 / (1.0 + d_car_up / 6.0));
            col_pillar_d[i] = d_car_up;
            ++pillar_cols_vis;
            if (d_car_up < best_pillar_d) best_pillar_d = d_car_up;
        } else if (hit.lower_kind == 2u) {
            // Full-height ramp divider wall / barrier blocking both bands.
            surf_sig = -static_cast<float>(1.0 / (1.0 + d_car_lo / 6.0));
        }
        out[164u + i] = surf_sig;
    }

    // [116..139] 24-bin upper-band visible proximity to car (max proximity per adjacent pair).
    for (std::size_t b = 0; b < kRampBins; ++b) {
        out[116u + b] = std::max(col_upper_prox[b * 2u], col_upper_prox[b * 2u + 1u]);
    }

    // [140..163] 24-bin strictly camera-visible, line-of-sight occluded floor pickup retina.
    // Nothing behind the camera, outside the 3D frustum, beyond fog range, or behind solid
    // walls/pillars can leak into these channels.
    double best_pk_prox = 0.0;
    double best_pk_u = 0.0;
    if (active_ramp == nullptr) {
        for (const FloorPickup& pk : sim.pickups()) {
            if (pk.collected) continue;
            const double dx = pk.pos.x - eye_xy.x;
            const double dy = pk.pos.y - eye_xy.y;
            const double d_eye = std::hypot(dx, dy);
            if (d_eye < 0.25 || d_eye >= max_vis) continue;
            const double zf = dx * fwd_xy.x + dy * fwd_xy.y;
            if (zf <= 0.25) continue;
            const double xr = dx * right_xy.x + dy * right_xy.y;
            const double u = xr / (zf * tan_half_x);
            if (std::abs(u) > 1.0) continue;

            // 3D vertical frustum check on the pickup beacon spire [road_z + 0.10 .. road_z + 2.40].
            const float px = static_cast<float>(pk.pos.x);
            const float py = static_cast<float>(pk.pos.y);
            const Vec3f d_lo{px - eye.x, py - eye.y, static_cast<float>(road_z + 0.10) - eye.z};
            const Vec3f d_hi{px - eye.x, py - eye.y, static_cast<float>(road_z + 2.40) - eye.z};
            const float z_lo = dot3(d_lo, cam_fwd);
            const float z_hi = dot3(d_hi, cam_fwd);
            if (z_lo <= 0.05f && z_hi <= 0.05f) continue;
            const float v_lo = (z_lo > 0.05f)
                                   ? (dot3(d_lo, cam_up) / (z_lo * static_cast<float>(tan_half_y)))
                                   : -2.0f;
            const float v_hi = (z_hi > 0.05f)
                                   ? (dot3(d_hi, cam_up) / (z_hi * static_cast<float>(tan_half_y)))
                                   : 2.0f;
            if (std::max(v_lo, v_hi) < -1.0f || std::min(v_lo, v_hi) > 1.0f) continue;

            // Exact line-of-sight occlusion test along ray from eye to pickup spire.
            const Vec2 dir{dx / d_eye, dy / d_eye};
            bool occluded = false;
            const double occ_lim = d_eye - 0.15;
            for (const Wall& w : g.walls) {
                const double denom = dot(w.normal, dir);
                if (denom >= -1e-9) continue;
                const double sd = dot(w.normal, eye_xy) - w.offset;
                const double t = -sd / denom;
                if (t > 0.0 && t < occ_lim) {
                    occluded = true;
                    break;
                }
            }
            if (!occluded) {
                for (const Obstacle& ob : g.obstacles) {
                    if (!obstacle_blocks_upper_band(g, tower, ob, low_eye)) continue;
                    const PrecompRayObs po = make_precomp_ray_obs(g, tower, ob, eye_xy, low_eye);
                    const double proj = po.to_x * dir.x + po.to_y * dir.y;
                    if (proj + po.r <= 0.0 || proj - po.r >= occ_lim) continue;
                    const double perp = po.to_x * dir.y - po.to_y * dir.x;
                    if (std::abs(perp) > po.r) continue;
                    const double t = ray_precomp_obb(dir, po);
                    if (t < occ_lim) {
                        occluded = true;
                        break;
                    }
                }
            }
            if (occluded) continue;

            const double d_car = std::hypot(pk.pos.x - car_pos.x, pk.pos.y - car_pos.y);
            const double prox = 1.0 / (1.0 + d_car / 14.0);
            const auto bin = static_cast<std::size_t>(std::clamp(
                static_cast<int>(std::floor((u + 1.0) * 0.5 * static_cast<double>(kRampBins))),
                0, static_cast<int>(kRampBins) - 1));
            out[140u + bin] = std::max(out[140u + bin], static_cast<float>(prox));
            if (prox > best_pk_prox) {
                best_pk_prox = prox;
                best_pk_u = u;
            }
        }
    }

    int ramp_bins_vis = 0;
    double up_u_sum = 0.0, up_w_sum = 0.0, up_peak = 0.0;
    double dn_u_sum = 0.0, dn_w_sum = 0.0, dn_peak = 0.0;
    for (std::size_t b = 0; b < kRampBins; ++b) {
        const double rv = bin_ramp_val[b];
        out[212u + b] = static_cast<float>(rv);
        const double ub = -1.0 + 2.0 * (static_cast<double>(b) + 0.5) / static_cast<double>(kRampBins);
        if (rv > 1e-6) {
            ++ramp_bins_vis;
            up_u_sum += ub * rv;
            up_w_sum += rv;
            if (rv > up_peak) up_peak = rv;
        } else if (rv < -1e-6) {
            ++ramp_bins_vis;
            const double mag = -rv;
            dn_u_sum += ub * mag;
            dn_w_sum += mag;
            if (mag > dn_peak) dn_peak = mag;
        }
    }

    // [236..239] 4 horizontal screen-strip minimum visible clearances (strictly from frustum rays).
    for (std::size_t st = 0; st < 4u; ++st) {
        double min_d = max_vis;
        for (std::size_t k = 0; k < 12u; ++k) {
            min_d = std::min(min_d, col_lower_d[st * 12u + k]);
        }
        out[236u + st] = static_cast<float>(1.0 / (1.0 + min_d / 5.0));
    }

    // [240..243] Visible HUD floor-pickup progress / gate-open badge & closest visible pickup.
    const std::size_t pk_total = sim.pickups().size();
    out[240] = (pk_total > 0u)
                   ? safe_clamp(static_cast<double>(sc.pickups_collected) /
                                    static_cast<double>(pk_total),
                                0.0, 1.0)
                   : 0.0f;
    out[241] = (pk_total > 0u && sc.gate_open) ? 1.0f : 0.0f;
    out[242] = safe_clamp(best_pk_u, -1.0, 1.0);
    out[243] = safe_clamp(best_pk_prox, 0.0, 1.0);

    // [244..247] Visible left/right/center screen open-space & strictly in-FOV velocity clearance.
    double left_sum = 0.0, right_sum = 0.0, center_sum = 0.0;
    for (std::size_t i = 0; i < 24u; ++i) left_sum += col_lower_d[i];
    for (std::size_t i = 24u; i < 48u; ++i) right_sum += col_lower_d[i];
    for (std::size_t i = 20u; i < 28u; ++i) center_sum += col_lower_d[i];
    out[244] = safe_clamp((left_sum / 24.0) / max_vis, 0.0, 1.0);
    out[245] = safe_clamp((right_sum / 24.0) / max_vis, 0.0, 1.0);
    out[246] = safe_clamp((center_sum / 8.0) / max_vis, 0.0, 1.0);

    // [247] Velocity-path visible clearance ONLY if travel direction lies inside camera FOV!
    const Vec2 vel_unit = (speed > 0.5) ? Vec2{vx_w / speed, vy_w / speed} : Vec2{cy, sy};
    const double vf = vel_unit.x * fwd_xy.x + vel_unit.y * fwd_xy.y;
    const double vr = vel_unit.x * right_xy.x + vel_unit.y * right_xy.y;
    float vel_vis_clr = 0.0f;
    if (vf > 0.05) {
        const double u_vel = vr / (vf * tan_half_x);
        if (std::abs(u_vel) <= 1.0) {
            const double fidx = std::clamp(
                (u_vel + 1.0) * 0.5 * static_cast<double>(kFrustumCols) - 0.5,
                0.0, static_cast<double>(kFrustumCols - 1u));
            const auto i0 = static_cast<std::size_t>(std::floor(fidx));
            const std::size_t i1 = std::min(i0 + 1u, kFrustumCols - 1u);
            const double frac = fidx - static_cast<double>(i0);
            const double d_interp = col_lower_d[i0] * (1.0 - frac) + col_lower_d[i1] * frac;
            vel_vis_clr = static_cast<float>(1.0 / (1.0 + d_interp / 6.0));
        }
    }
    out[247] = vel_vis_clr;

    // [248..251] Closest VISIBLE unoccluded pillar summary (derived strictly from frustum columns).
    if (best_pillar_d <= max_vis) {
        double pu_sum = 0.0;
        int pu_cnt = 0;
        for (std::size_t i = 0; i < kFrustumCols; ++i) {
            if (col_pillar_d[i] <= best_pillar_d + 0.35) {
                pu_sum += col_u[i];
                ++pu_cnt;
            }
        }
        out[248] = (pu_cnt > 0) ? safe_clamp(pu_sum / static_cast<double>(pu_cnt), -1.0, 1.0) : 0.0f;
        out[249] = static_cast<float>(1.0 / (1.0 + best_pillar_d / 6.0));
    } else {
        out[248] = 0.0f;
        out[249] = 0.0f;
    }
    out[250] = static_cast<float>(pillar_cols_vis) / static_cast<float>(kFrustumCols);
    out[251] = static_cast<float>(ramp_bins_vis) / static_cast<float>(kRampBins);

    // [252..255] Visible UP/DOWN ramp screen-X & proximity (strictly derived from visible bins).
    out[252] = (up_w_sum > 1e-6) ? safe_clamp(up_u_sum / up_w_sum, -1.0, 1.0) : 0.0f;
    out[253] = safe_clamp(up_peak, 0.0, 1.0);
    out[254] = (dn_w_sum > 1e-6) ? safe_clamp(dn_u_sum / dn_w_sum, -1.0, 1.0) : 0.0f;
    out[255] = safe_clamp(dn_peak, 0.0, 1.0);
}

void extract_observation(const Simulation& sim, const ControllerInput& prev_pad,
                         std::span<float, kAiObsDim> out) noexcept {
    PlayerCamera cam{};
    cam.set_mode(pretrained_drift_setup().camera_mode);
    cam.update(0.0f, sim.state(), sim.garage());
    extract_observation(sim, cam.view(), prev_pad, out);
}

namespace {

inline float dot_f32(const float* a, const float* b, std::size_t n) noexcept {
#ifdef DRIFT_AI_HAS_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + j), vld1q_f32(b + j));
        s1 = vfmaq_f32(s1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(s0, s1));
    for (; j < n; ++j) acc += a[j] * b[j];
    return acc;
#else
    // Independent accumulators let the portable compiler vectorize without
    // fast-math. A fixed pairwise reduction avoids a 384-term rounding chain.
    constexpr std::size_t lanes = 32;
    std::array<float, lanes> partial{};
    std::size_t j = 0;
    for (; j + lanes <= n; j += lanes) {
        for (std::size_t k = 0; k < lanes; ++k) partial[k] += a[j + k] * b[j + k];
    }
    for (std::size_t step = 1; step < lanes; step *= 2) {
        for (std::size_t k = 0; k < lanes; k += step * 2) partial[k] += partial[k + step];
    }
    float acc = partial[0];
    for (; j < n; ++j) acc += a[j] * b[j];
    return acc;
#endif
}

// 4-row-unrolled NEON GEMV + tanh: loads input vector x once for 4 weight rows simultaneously,
// delivering ~2.5x speedup on ~200k-parameter inference (<15 us per 30 Hz decision on Apple Silicon).
inline void matvec_tanh(const float* w, const float* b, const float* x, float* y,
                        std::size_t rows, std::size_t cols) noexcept {
    std::size_t i = 0;
#ifdef DRIFT_AI_HAS_NEON
    for (; i + 4 <= rows; i += 4) {
        const float* r0 = w + (i + 0) * cols;
        const float* r1 = w + (i + 1) * cols;
        const float* r2 = w + (i + 2) * cols;
        const float* r3 = w + (i + 3) * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f),
                    a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        std::size_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            const float32x4_t vx = vld1q_f32(x + j);
            a0 = vfmaq_f32(a0, vld1q_f32(r0 + j), vx);
            a1 = vfmaq_f32(a1, vld1q_f32(r1 + j), vx);
            a2 = vfmaq_f32(a2, vld1q_f32(r2 + j), vx);
            a3 = vfmaq_f32(a3, vld1q_f32(r3 + j), vx);
        }
        float32x4_t s = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
        alignas(16) float tmp[4];
        vst1q_f32(tmp, s);
        for (; j < cols; ++j) {
            const float xv = x[j];
            tmp[0] += r0[j] * xv;
            tmp[1] += r1[j] * xv;
            tmp[2] += r2[j] * xv;
            tmp[3] += r3[j] * xv;
        }
        y[i + 0] = std::tanh(b[i + 0] + tmp[0]);
        y[i + 1] = std::tanh(b[i + 1] + tmp[1]);
        y[i + 2] = std::tanh(b[i + 2] + tmp[2]);
        y[i + 3] = std::tanh(b[i + 3] + tmp[3]);
    }
#endif
    for (; i < rows; ++i) {
        y[i] = static_cast<float>(std::tanh(static_cast<double>(b[i] + dot_f32(w + i * cols, x, cols))));
    }
}

}  // namespace

void evaluate_policy_hidden2(const PolicyWeights& weights, std::span<const float, kAiObsDim> obs,
                             std::span<float, kAiHidden2> out_h2) noexcept {
    const float* p = weights.data.data();
    const float* w1 = p;
    p += kAiW1Size;
    const float* b1 = p;
    p += kAiB1Size;
    const float* w2 = p;
    p += kAiW2Size;
    const float* b2 = p;

    alignas(16) std::array<float, kAiHidden1> h1{};
    matvec_tanh(w1, b1, obs.data(), h1.data(), kAiHidden1, kAiObsDim);
    matvec_tanh(w2, b2, h1.data(), out_h2.data(), kAiHidden2, kAiHidden1);
}

void evaluate_policy_from_hidden2(const PolicyWeights& weights,
                                  std::span<const float, kAiHidden2> h2,
                                  std::span<float, kAiActDim> out) noexcept {
    const float* w3 = weights.data.data() + kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
    const float* b3 = w3 + kAiW3Size;
    for (std::size_t i = 0; i < kAiActDim; ++i) {
        const float acc = b3[i] + dot_f32(w3 + i * kAiHidden2, h2.data(), kAiHidden2);
        out[i] = std::isfinite(acc) ? acc : 0.0f;
    }
}

void evaluate_policy(const PolicyWeights& weights, std::span<const float, kAiObsDim> obs,
                     std::span<float, kAiActDim> out) noexcept {
    alignas(16) std::array<float, kAiHidden2> h2{};
    evaluate_policy_hidden2(weights, obs, h2);
    evaluate_policy_from_hidden2(weights, h2, out);
}

void AiInputShaper::reset() noexcept {
    current_ = ControllerInput{};
    steer_goal_ = 0.0f;
    steer_out_ = 0.0f;
    throttle_ = 0.0f;
    brake_ = 0.0f;
    pedal_gas_ema_ = 0.0f;
    pedal_brake_ema_ = 0.0f;
    pedal_gas_cmd_ = 0.0f;
    pedal_brake_cmd_ = 0.0f;
    cam_goal_x_ = 0.0f;
    cam_goal_y_ = 0.0f;
    cam_x_ = 0.0f;
    cam_y_ = 0.0f;
    handbrake_ = false;
    handbrake_on_elapsed_ = 0.0f;
    handbrake_off_elapsed_ = static_cast<float>(std::max(0.0, config_.handbrake_min_off));
}

ControllerInput AiInputShaper::apply(const ControllerInput& raw) noexcept {
    constexpr float kDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);
    const auto rate_delta = [&](double rate) noexcept {
        return static_cast<float>(std::max(0.0, rate) * static_cast<double>(kDt));
    };
    const auto approach_with_rates = [](float cur, float target, float up_step,
                                        float down_step) noexcept {
        if (target > cur) return std::min(target, cur + up_step);
        if (target < cur) return std::max(target, cur - down_step);
        return cur;
    };

    // Steering: slower wind-on, faster return/countersteer, then a short EMA for rounded onset.
    const float raw_steer =
        safe_clamp(static_cast<double>(raw.left_stick_x) / kAxisMax, -1.0, 1.0);
    const bool returning =
        (raw_steer * steer_goal_ < 0.0f) || (std::abs(raw_steer) < std::abs(steer_goal_));
    const float steer_step = rate_delta(returning ? config_.steer_return_rate
                                                   : config_.steer_wind_rate);
    const float steer_err = raw_steer - steer_goal_;
    if (steer_err > steer_step) {
        steer_goal_ += steer_step;
    } else if (steer_err < -steer_step) {
        steer_goal_ -= steer_step;
    } else {
        steer_goal_ = raw_steer;
    }
    steer_goal_ = std::clamp(steer_goal_, -1.0f, 1.0f);
    if (config_.steer_ema_alpha > 0.0f) {
        steer_out_ += config_.steer_ema_alpha * (steer_goal_ - steer_out_);
    } else {
        steer_out_ = steer_goal_;
    }
    steer_out_ = std::clamp(steer_out_, -1.0f, 1.0f);

    // Pedals: deadband ignores trigger micro-chatter, then a short EMA rounds the pedal trace;
    // optional press/release slew caps are applied afterward. Dual trail-braking is preserved
    // because the pretrained policy relies on it (exclusive pedal mixing requires retraining).
    float raw_gas =
        safe_clamp(static_cast<double>(raw.right_trigger) / kAxisMax, 0.0, 1.0);
    float raw_brake =
        safe_clamp(static_cast<double>(raw.left_trigger) / kAxisMax, 0.0, 1.0);
    const float deadband = static_cast<float>(std::max(0.0, config_.pedal_deadband));
    if (deadband > 0.0f) {
        if (std::abs(raw_gas - pedal_gas_cmd_) > deadband) pedal_gas_cmd_ = raw_gas;
        if (std::abs(raw_brake - pedal_brake_cmd_) > deadband) pedal_brake_cmd_ = raw_brake;
        raw_gas = pedal_gas_cmd_;
        raw_brake = pedal_brake_cmd_;
    } else {
        pedal_gas_cmd_ = raw_gas;
        pedal_brake_cmd_ = raw_brake;
    }
    if (config_.pedal_ema_alpha > 0.0f) {
        pedal_gas_ema_ += config_.pedal_ema_alpha * (raw_gas - pedal_gas_ema_);
        pedal_brake_ema_ += config_.pedal_ema_alpha * (raw_brake - pedal_brake_ema_);
        raw_gas = pedal_gas_ema_;
        raw_brake = pedal_brake_ema_;
    } else {
        pedal_gas_ema_ = raw_gas;
        pedal_brake_ema_ = raw_brake;
    }
    const float gas_target = raw_gas;
    const float brake_target = raw_brake;
    throttle_ = approach_with_rates(throttle_, gas_target, rate_delta(config_.throttle_on_rate),
                                    rate_delta(config_.throttle_off_rate));
    brake_ = approach_with_rates(brake_, brake_target, rate_delta(config_.brake_on_rate),
                                 rate_delta(config_.brake_off_rate));

    // Handbrake: minimum hold after a tap and minimum release dwell before re-applying.
    const bool want_handbrake = raw.button_a;
    if (want_handbrake != handbrake_) {
        if (want_handbrake) {
            if (handbrake_off_elapsed_ + 1e-5f >=
                static_cast<float>(std::max(0.0, config_.handbrake_min_off))) {
                handbrake_ = true;
                handbrake_on_elapsed_ = 0.0f;
            }
        } else if (handbrake_on_elapsed_ + 1e-5f >=
                   static_cast<float>(std::max(0.0, config_.handbrake_min_on))) {
            handbrake_ = false;
            handbrake_off_elapsed_ = 0.0f;
        }
    }
    if (handbrake_) {
        handbrake_on_elapsed_ = std::min(handbrake_on_elapsed_ + kDt, 10.0f);
    } else {
        handbrake_off_elapsed_ = std::min(handbrake_off_elapsed_ + kDt, 10.0f);
    }

    // Camera look stick: bounded slew targets plus a light low-pass on those targets so the view
    // does not twitch. Keep slew and EMA state separate (as in steering) so enabling slew does not
    // make the EMA filter the raw input or bypass the rate bound.
    const float raw_cam_x =
        safe_clamp(static_cast<double>(raw.right_stick_x) / kAxisMax, -1.0, 1.0);
    const float raw_cam_y =
        safe_clamp(static_cast<double>(raw.right_stick_y) / kAxisMax, -1.0, 1.0);
    const float cam_step = rate_delta(config_.camera_rate);
    cam_goal_x_ = approach_with_rates(cam_goal_x_, raw_cam_x, cam_step, cam_step);
    cam_goal_y_ = approach_with_rates(cam_goal_y_, raw_cam_y, cam_step, cam_step);
    cam_goal_x_ = std::clamp(cam_goal_x_, -1.0f, 1.0f);
    cam_goal_y_ = std::clamp(cam_goal_y_, -1.0f, 1.0f);
    if (config_.camera_ema_alpha > 0.0f) {
        cam_x_ += config_.camera_ema_alpha * (cam_goal_x_ - cam_x_);
        cam_y_ += config_.camera_ema_alpha * (cam_goal_y_ - cam_y_);
    } else {
        cam_x_ = cam_goal_x_;
        cam_y_ = cam_goal_y_;
    }
    cam_x_ = std::clamp(cam_x_, -1.0f, 1.0f);
    cam_y_ = std::clamp(cam_y_, -1.0f, 1.0f);

    current_.left_stick_x = quantize_signed_axis(steer_out_);
    current_.right_trigger = quantize_trigger_axis(throttle_);
    current_.left_trigger = quantize_trigger_axis(brake_);
    current_.button_a = handbrake_;
    current_.button_x = raw.button_x;
    current_.button_lb = raw.button_lb;
    current_.button_rb = raw.button_rb;
    current_.right_stick_x = quantize_signed_axis(cam_x_);
    current_.right_stick_y = quantize_signed_axis(cam_y_);
    current_.button_y = raw.button_y;
    return current_;
}

ControllerInput decode_controller_action(std::span<const float, kAiActDim> logits,
                                         int& shift_cooldown, int& cam_cooldown) noexcept {
    ControllerInput pad{};
    // A one-ULP tanhf difference can move a stick by one count at the
    // rounding boundary and feed back into every subsequent camera frame.
    const auto stick = [](float x) {
        return quantize_signed_axis(static_cast<float>(std::tanh(static_cast<double>(x))));
    };
    pad.left_stick_x = stick(logits[0]);
    pad.right_trigger = quantize_trigger_axis(sigmoid_f(logits[1]));
    pad.left_trigger = quantize_trigger_axis(sigmoid_f(logits[2]));
    pad.button_a = logits[3] > 0.0f;
    pad.button_x = logits[4] > 0.0f;

    if (shift_cooldown > 0) {
        --shift_cooldown;
    } else if (logits[5] > 0.0f && logits[5] >= logits[6]) {
        pad.button_rb = true;
        shift_cooldown = 7;  // ~0.23 s at 30 Hz (> 0.16 s shift_time)
    } else if (logits[6] > 0.0f && logits[6] > logits[5]) {
        pad.button_lb = true;
        shift_cooldown = 7;
    }

    pad.right_stick_x = stick(logits[7]);
    pad.right_stick_y = stick(logits[8]);

    if (cam_cooldown > 0) {
        --cam_cooldown;
    } else if (logits[9] > 0.0f) {
        pad.button_y = true;
        cam_cooldown = 30;  // ~1.0 s cooldown between camera-angle cycles
    }
    return pad;
}

ControllerInput DriftAiDriver::sample_controller(const Simulation& sim,
                                                 PlayerCamera& external_camera) noexcept {
    constexpr float kCtrlDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);
    if (!camera_initialized_) {
        external_camera.update(0.0f, sim.state(), sim.garage());
        camera_initialized_ = true;
    } else {
        external_camera.update(kCtrlDt, sim.state(), sim.garage());
    }
    last_cam_view_ = external_camera.view();

    std::array<float, kAiObsDim> obs{};
    std::array<float, kAiActDim> logits{};
    extract_observation(sim, last_cam_view_, last_pad_, obs);
#ifndef DRIFT_AI_HAS_NEON
    // Restrict rounding to live portable camera data. Generic policy evaluation
    // needs full precision to preserve observation normalization and weight folding.
    for (float& value : obs) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        value = std::bit_cast<float>((bits + 0x80u) & 0xffffff00u);
    }
#endif
    evaluate_policy(*weights_, obs, logits);
    last_raw_pad_ = decode_controller_action(logits, shift_cooldown_, cam_cooldown_);
    last_pad_ = shaper_.apply(last_raw_pad_);
    adapter_.apply_camera_input(last_pad_, external_camera);
    return last_pad_;
}

ControllerInput DriftAiDriver::sample_controller(const Simulation& sim) noexcept {
    return sample_controller(sim, camera_);
}

ControlInput DriftAiDriver::next_control(const Simulation& sim,
                                         PlayerCamera& external_camera) noexcept {
    if (substep_ == 0) {
        const ControllerInput pad = sample_controller(sim, external_camera);
        held_control_ = adapter_.to_control_input(pad);
        ControlInput first = held_control_;
        if (!trans_synced_) {
            trans_synced_ = true;
            if (setup_.manual_transmission != sim.state().manual) {
                first.toggle_auto = true;
            }
        }
        held_control_.shift = 0;  // edge-triggered shift applies only on substep 0
        held_control_.toggle_auto = false;
        substep_ = (kAiControlSubsteps > 1) ? 1 : 0;
        return first;
    }
    ++substep_;
    if (substep_ >= kAiControlSubsteps) substep_ = 0;
    return held_control_;
}

ControlInput DriftAiDriver::next_control(const Simulation& sim) noexcept {
    return next_control(sim, camera_);
}

AiEvalMetrics evaluate_policy_headless(const PolicyWeights& weights, const Garage& garage,
                                       double duration_s, const VehicleParams& params,
                                       const DriverSetup& setup) noexcept {
    const VehicleParams configured = apply_driver_setup(params, setup);
    Simulation sim(configured, garage);
    DriftAiDriver driver(weights, setup);
    AiEvalMetrics m{};

    const int total_ticks =
        std::max(1, static_cast<int>(std::llround(std::max(duration_s, 0.0) * Simulation::kHz)));
    int drift_ticks = 0;
    int clip_ticks = 0;
    int circle_ticks = 0;
    int zigzag_ticks = 0;
    int scrape_ticks = 0;
    double speed_sum = 0.0;
    double drift_beta_sum = 0.0;
    double prev_steer = 0.0;
    double raw_prev_steer = 0.0;
    double prev_throttle = 0.0;
    double prev_brake = 0.0;
    double steer_sq_sum = 0.0;
    double raw_steer_sq_sum = 0.0;
    double throttle_sq_sum = 0.0;
    double brake_sq_sum = 0.0;
    int steer_samples = 0;
    int throttle_dir = 0;
    int throttle_reversals = 0;
    bool prev_handbrake = false;
    int handbrake_toggles = 0;
    int overlap_samples = 0;
    double min_x = sim.state().pos.x, max_x = sim.state().pos.x;
    double min_y = sim.state().pos.y, max_y = sim.state().pos.y;
    std::uint32_t floor_mask = 1u << static_cast<unsigned>(std::clamp(sim.state().floor_index, 0, 15));
    int prev_floor = sim.state().floor_index;
    int stationary_ticks = 0;
    unsigned consecutive_slow = 0;
    bool recovering = false;
    Vec2 recovery_start{};
    AiDescentProgress descent(prev_floor);
    std::unordered_set<std::int64_t> cells;
    cells.reserve(256);

    auto cell_key = [](int fl, Vec2 p) noexcept -> std::int64_t {
        const auto cx = static_cast<std::int64_t>(std::floor(p.x / 10.0));
        const auto cy = static_cast<std::int64_t>(std::floor(p.y / 10.0));
        return (static_cast<std::int64_t>(fl) << 40) ^ ((cx & 0xFFFFFLL) << 20) ^ (cy & 0xFFFFFLL);
    };
    cells.insert(cell_key(sim.state().floor_index, sim.state().pos));

    for (int t = 0; t < total_ticks; ++t) {
        const double prev_combo = sim.score().combo;
        const ControlInput in = driver.next_control(sim);
        if (t % kAiControlSubsteps == 0) {
            const ControllerInput shaped_pad = driver.last_controller();
            const ControllerInput raw_pad = driver.last_raw_controller();
            const double cur_steer = static_cast<double>(shaped_pad.left_stick_x) / kAxisMax;
            const double raw_cur_steer = static_cast<double>(raw_pad.left_stick_x) / kAxisMax;
            const double cur_throttle =
                static_cast<double>(shaped_pad.right_trigger) / kAxisMax;
            const double cur_brake = static_cast<double>(shaped_pad.left_trigger) / kAxisMax;
            if (steer_samples > 0) {
                const double ds = cur_steer - prev_steer;
                const double raw_ds = raw_cur_steer - raw_prev_steer;
                const double dth = cur_throttle - prev_throttle;
                const double dbr = cur_brake - prev_brake;
                steer_sq_sum += ds * ds;
                raw_steer_sq_sum += raw_ds * raw_ds;
                throttle_sq_sum += dth * dth;
                brake_sq_sum += dbr * dbr;
                if (std::abs(dth) > 0.01) {
                    const int dir = (dth > 0.0) ? 1 : -1;
                    if (throttle_dir != 0 && dir != throttle_dir) ++throttle_reversals;
                    throttle_dir = dir;
                }
                if (shaped_pad.button_a != prev_handbrake) ++handbrake_toggles;
            }
            if (cur_throttle > 0.05 && cur_brake > 0.05) ++overlap_samples;
            prev_steer = cur_steer;
            raw_prev_steer = raw_cur_steer;
            prev_throttle = cur_throttle;
            prev_brake = cur_brake;
            prev_handbrake = shaped_pad.button_a;
            ++steer_samples;
        }
        if (in.shift != 0) ++m.shifts;
        sim.step(in);

        const DriftScore& sc = sim.score();
        const CarState& st = sim.state();
        const double spd = length(st.vel);
        speed_sum += spd;
        min_x = std::min(min_x, st.pos.x);
        max_x = std::max(max_x, st.pos.x);
        min_y = std::min(min_y, st.pos.y);
        max_y = std::max(max_y, st.pos.y);
        if (spd < 1.0) ++stationary_ticks;
        consecutive_slow = spd < 1.0 ? consecutive_slow + 1 : 0;
        descent.observe(prev_floor, st.floor_index, sc);
        if (st.floor_index != prev_floor) {
            ++m.floor_changes;
            prev_floor = st.floor_index;
        }
        floor_mask |= 1u << static_cast<unsigned>(std::clamp(st.floor_index, 0, 15));
        if ((t & 31) == 0) {
            cells.insert(cell_key(st.floor_index, st.pos));
        }

        if (st.gear > m.max_gear) m.max_gear = st.gear;
        if (sc.multiplier > m.max_multiplier) m.max_multiplier = sc.multiplier;
        if (sc.links > m.links) m.links = sc.links;
        if (sc.combo > m.best_combo) m.best_combo = sc.combo;
        if (sc.best_combo > m.best_combo) m.best_combo = sc.best_combo;
        if (sc.drifting) {
            ++drift_ticks;
            drift_beta_sum += sc.angle_deg;
        }
        if (sc.near_pillar) ++clip_ticks;
        if (sc.circling) ++circle_ticks;
        if (sc.zigzagging) ++zigzag_ticks;
        if (sc.scraping) ++scrape_ticks;
        const bool hit = sc.combo_lost_to_impact ||
                         (prev_combo == 0.0 && sim.last_impact_impulse() >
                             configured.mass * sim.garage().combo_crash_speed * 0.5);
        if (hit) ++m.impacts;
        if (!recovering && (hit || consecutive_slow >= 2 * Simulation::kHz)) {
            recovering = true;
            recovery_start = st.pos;
            ++m.recovery_attempts;
        } else if (recovering && !hit && !sc.scraping && st.gear > 0 && spd >= 4.5 &&
                   length(st.pos - recovery_start) >= 4.0) {
            ++m.recoveries;
            recovering = false;
        }
        m.banked_score = sc.total;
    }

    const DriftScore& final_sc = sim.score();
    m.banked_score = final_sc.total;
    m.final_combo = final_sc.combo;
    m.total_score = final_sc.total + final_sc.combo;
    m.best_combo = std::max({m.best_combo, final_sc.best_combo, final_sc.combo});
    const double actual_s = static_cast<double>(total_ticks) * Simulation::kDt;
    m.points_per_second = (actual_s > 0.0) ? (m.total_score / actual_s) : 0.0;
    m.drift_fraction = static_cast<double>(drift_ticks) / static_cast<double>(total_ticks);
    m.clip_fraction = static_cast<double>(clip_ticks) / static_cast<double>(total_ticks);
    m.circle_fraction = static_cast<double>(circle_ticks) / static_cast<double>(total_ticks);
    m.zigzag_fraction = static_cast<double>(zigzag_ticks) / static_cast<double>(total_ticks);
    m.scrape_fraction = static_cast<double>(scrape_ticks) / static_cast<double>(total_ticks);
    m.rapid_flips = final_sc.rapid_flips;
    m.pickups_collected = final_sc.total_pickups_collected;
    m.floors_cleared = final_sc.floors_cleared;
    m.early_ramp_entries = final_sc.early_ramp_entries;
    m.stationary_fraction = static_cast<double>(stationary_ticks) / static_cast<double>(total_ticks);
    m.banked_descents = std::popcount(descent.mask);
    m.completed_descent = descent.complete;
    m.mean_speed_ms = speed_sum / static_cast<double>(total_ticks);
    m.mean_beta_deg = (drift_ticks > 0) ? (drift_beta_sum / static_cast<double>(drift_ticks)) : 0.0;
    const double sample_denom =
        static_cast<double>(std::max(1, steer_samples - 1));
    m.steer_rms_dt = (steer_samples > 1) ? std::sqrt(steer_sq_sum / sample_denom) : 0.0;
    m.raw_steer_rms_dt =
        (steer_samples > 1) ? std::sqrt(raw_steer_sq_sum / sample_denom) : 0.0;
    m.throttle_rms_dt =
        (steer_samples > 1) ? std::sqrt(throttle_sq_sum / sample_denom) : 0.0;
    m.brake_rms_dt = (steer_samples > 1) ? std::sqrt(brake_sq_sum / sample_denom) : 0.0;
    m.throttle_reversals_per_s =
        (actual_s > 0.0) ? static_cast<double>(throttle_reversals) / actual_s : 0.0;
    m.handbrake_toggles_per_s =
        (actual_s > 0.0) ? static_cast<double>(handbrake_toggles) / actual_s : 0.0;
    m.throttle_brake_overlap_fraction =
        (steer_samples > 0) ? static_cast<double>(overlap_samples) /
                                  static_cast<double>(steer_samples)
                            : 0.0;
    m.spatial_span_m = std::hypot(max_x - min_x, max_y - min_y);
    m.unique_cells = static_cast<int>(cells.size());
    int fl_cnt = 0;
    for (unsigned b = 0; b < 16; ++b) {
        if ((floor_mask & (1u << b)) != 0u) ++fl_cnt;
    }
    m.floors_visited = std::max(1, fl_cnt);
    return m;
}

}  // namespace drift
